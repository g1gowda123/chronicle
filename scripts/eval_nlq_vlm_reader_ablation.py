#!/usr/bin/env python3
"""Ablate VLM reader accuracy P(hit | ret any_hit) and interval boundary grounding on cached PE-Core splits."""

from __future__ import annotations

import argparse
import base64
import json
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chronicle.perception.spore import _resize_max_width  # noqa: E402
from chronicle.perception.spore_parsing import extract_terms  # noqa: E402
from scripts.eval_nlq import _parse_vlm_span, _parse_vlm_timestamp, temporal_iou  # noqa: E402
from scripts.eval_nlq_baselines import _z_norm, cluster_bootstrap_delta  # noqa: E402
from scripts.eval_nlq_encoders_dev6 import _norm_rows  # noqa: E402
from scripts.spore_vlm_pareto import FramePayload, OllamaVLM  # noqa: E402

_RANGE_TILE_RE = re.compile(r"#(\d+)\s*(?:-|to|,|\s)\s*#(\d+)", re.IGNORECASE)


def _decode_frames_at(
    clip_path: Path,
    timestamps: list[float],
    *,
    max_width: int = 640,
    jpeg_quality: int = 82,
    cache: dict[int, bytes] | None = None,
) -> tuple[list[FramePayload], float]:
    """Decode JPEG payloads at exact timestamps, returning ``(payloads, clip_duration_s)``."""
    cap = cv2.VideoCapture(str(clip_path))
    if not cap.isOpened():
        return [], 0.0
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if fps <= 0:
            fps = 30.0
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        dur = n_frames / fps if n_frames > 0 else 0.0
        out: list[FramePayload] = []
        for ts in timestamps:
            fidx = min(max(0, n_frames - 1), max(0, int(round(ts * fps))))
            if cache is not None and fidx in cache:
                raw = cache[fidx]
            else:
                cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
                ok, frame = cap.read()
                if not ok or frame is None:
                    continue
                resized, _ = _resize_max_width(frame, max_width)
                ok_jpg, buf = cv2.imencode(
                    ".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)]
                )
                if not ok_jpg:
                    continue
                raw = buf.tobytes()
                if cache is not None:
                    cache[fidx] = raw
            out.append(FramePayload(timestamp=float(ts), jpeg_bytes=raw))
        return out, dur
    finally:
        cap.release()


def _build_clean_sheet_b64(
    frames: list[FramePayload],
    *,
    tile_w: int = 384,
    tile_h: int = 288,
    cols: int = 3,
    font_scale: float = 0.65,
) -> str:
    """Build a crisp labeled contact sheet with bold tile headers."""
    rows = max(1, (len(frames) + cols - 1) // cols)
    tiles: list[np.ndarray] = []
    for idx, frame in enumerate(frames):
        arr = np.frombuffer(frame.jpeg_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            img = np.zeros((tile_h, tile_w, 3), dtype=np.uint8)
        else:
            img = cv2.resize(img, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        bar_h = max(24, int(round(tile_h * 0.11)))
        cv2.rectangle(img, (0, 0), (min(tile_w, int(tile_w * 0.62)), bar_h), (0, 0, 0), -1)
        label = f"#{idx + 1} t={frame.timestamp:.1f}s"
        cv2.putText(
            img,
            label,
            (6, bar_h - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        tiles.append(img)
    while len(tiles) < rows * cols:
        tiles.append(np.zeros((tile_h, tile_w, 3), dtype=np.uint8))
    sheet = np.vstack([np.hstack(tiles[r * cols : (r + 1) * cols]) for r in range(rows)])
    ok, buf = cv2.imencode(".jpg", sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    return base64.b64encode(buf.tobytes() if ok else frames[0].jpeg_bytes).decode("ascii")


def _visual_continuity_span(
    frame_embs: np.ndarray,
    timestamps: list[float],
    anchor_t: float,
    *,
    min_half_s: float = 2.0,
    max_half_s: float = 18.0,
    frac_above_median: float = 0.5,
) -> tuple[float, float]:
    """Boundary expansion in intra-modal visual space using fixed pre-registered constants.

    Finds the nearest frame index to ``anchor_t``, computes cosine similarity to that anchor
    frame across the clip, and expands outward while similarity exceeds the clip's
    ``median + frac_above_median * (1 - median)`` threshold.
    """
    if len(timestamps) == 0 or len(frame_embs) == 0:
        return max(0.0, anchor_t - min_half_s), anchor_t + min_half_s
    ts_arr = np.asarray(timestamps, dtype=np.float32)
    a_idx = int(np.argmin(np.abs(ts_arr - float(anchor_t))))
    mat = _norm_rows(frame_embs.astype(np.float32))
    v_sim = mat @ mat[a_idx]
    med = float(np.median(v_sim))
    thresh = min(0.97, med + frac_above_median * max(0.05, 1.0 - med))

    pt = float(timestamps[a_idx])
    l_idx, r_idx = a_idx, a_idx
    while l_idx > 0 and (pt - float(timestamps[l_idx - 1])) <= max_half_s and float(v_sim[l_idx - 1]) >= thresh:
        l_idx -= 1
    while r_idx + 1 < len(timestamps) and (float(timestamps[r_idx + 1]) - pt) <= max_half_s and float(v_sim[r_idx + 1]) >= thresh:
        r_idx += 1
    return max(0.0, min(float(timestamps[l_idx]), pt - min_half_s)), max(float(timestamps[r_idx]), pt + min_half_s)


def _visual_otsu_span(
    frame_embs: np.ndarray,
    timestamps: list[float],
    anchor_t: float,
    *,
    min_half_s: float = 2.0,
    max_half_s: float = 18.0,
    local_window_s: float = 30.0,
) -> tuple[float, float]:
    """Local Otsu bimodal threshold on intra-modal visual similarity with fixed pre-registered constants."""
    if len(timestamps) == 0 or len(frame_embs) == 0:
        return max(0.0, anchor_t - min_half_s), anchor_t + min_half_s
    ts_arr = np.asarray(timestamps, dtype=np.float32)
    a_idx = int(np.argmin(np.abs(ts_arr - float(anchor_t))))
    mat = _norm_rows(frame_embs.astype(np.float32))
    v_sim = mat @ mat[a_idx]
    pt = float(timestamps[a_idx])
    local = v_sim[np.abs(ts_arr - pt) <= local_window_s]
    if len(local) < 6:
        return max(0.0, pt - min_half_s), pt + min_half_s
    best_t, best_var = float(np.median(local)), -1.0
    for q in np.linspace(0.2, 0.8, 13):
        thr = float(np.quantile(local, q))
        lo, hi = local[local < thr], local[local >= thr]
        if len(lo) == 0 or len(hi) == 0:
            continue
        var = float(len(lo) * len(hi) * (lo.mean() - hi.mean()) ** 2)
        if var > best_var:
            best_var, best_t = var, thr
    thresh = min(0.97, best_t)
    l_idx, r_idx = a_idx, a_idx
    while l_idx > 0 and (pt - float(timestamps[l_idx - 1])) <= max_half_s and float(v_sim[l_idx - 1]) >= thresh:
        l_idx -= 1
    while r_idx + 1 < len(timestamps) and (float(timestamps[r_idx + 1]) - pt) <= max_half_s and float(v_sim[r_idx + 1]) >= thresh:
        r_idx += 1
    return max(0.0, min(float(timestamps[l_idx]), pt - min_half_s)), max(float(timestamps[r_idx]), pt + min_half_s)


def _z_curve_for_query(
    frame_embs: np.ndarray,
    text_embs: dict[str, np.ndarray],
    query_text: str,
) -> np.ndarray:
    mat = _norm_rows(frame_embs.astype(np.float32))
    qv = text_embs.get(query_text.strip())
    terms = [text_embs[t] for t in extract_terms(query_text) if t in text_embs]
    z = np.zeros(len(mat), dtype=np.float32)
    if qv is not None:
        z += _z_norm(mat @ qv, 0.012)
    if terms:
        tmat = _norm_rows(np.stack(terms))
        tsims = mat @ tmat.T
        tz = (tsims - tsims.mean(axis=0, keepdims=True)) / np.maximum(0.012, tsims.std(axis=0, keepdims=True))
        z += 0.45 * tz.max(axis=1)
    return z


def _eval_intervals_on_anchor(
    pred_t: float | None,
    raw_span: tuple[float | None, float | None],
    gt_s: float,
    gt_e: float,
    frame_embs: np.ndarray,
    timestamps: list[float],
) -> dict[str, bool]:
    if pred_t is None:
        return {
            "hit": False,
            "iou03_pm2s": False,
            "iou05_pm2s": False,
            "iou03_pm4s": False,
            "iou05_pm4s": False,
            "iou03_vis_fwhm": False,
            "iou03_vis_loose": False,
            "iou05_vis_loose": False,
            "iou03_vis_otsu": False,
            "iou05_vis_otsu": False,
            "iou03_vlm_span": False,
            "iou03_oracle_w": False,
        }
    hit = (gt_s - 1.5) <= pred_t <= (gt_e + 1.5)
    g_w = max(0.5, gt_e - gt_s)
    vf_a, vf_b = _visual_continuity_span(frame_embs, timestamps, pred_t, frac_above_median=0.5)
    vl_a, vl_b = _visual_continuity_span(frame_embs, timestamps, pred_t, frac_above_median=0.35)
    vo_a, vo_b = _visual_otsu_span(frame_embs, timestamps, pred_t)
    vlm_a, vlm_b = raw_span
    iou_pm2 = temporal_iou(max(0.0, pred_t - 2.0), pred_t + 2.0, gt_s, gt_e)
    iou_pm4 = temporal_iou(max(0.0, pred_t - 4.0), pred_t + 4.0, gt_s, gt_e)
    iou_vl = temporal_iou(vl_a, vl_b, gt_s, gt_e)
    iou_vo = temporal_iou(vo_a, vo_b, gt_s, gt_e)
    return {
        "hit": bool(hit),
        "iou03_pm2s": iou_pm2 >= 0.3,
        "iou05_pm2s": iou_pm2 >= 0.5,
        "iou03_pm4s": iou_pm4 >= 0.3,
        "iou05_pm4s": iou_pm4 >= 0.5,
        "iou03_vis_fwhm": temporal_iou(vf_a, vf_b, gt_s, gt_e) >= 0.3,
        "iou03_vis_loose": iou_vl >= 0.3,
        "iou05_vis_loose": iou_vl >= 0.5,
        "iou03_vis_otsu": iou_vo >= 0.3,
        "iou05_vis_otsu": iou_vo >= 0.5,
        "iou03_vlm_span": (
            temporal_iou(float(vlm_a), float(vlm_b), gt_s, gt_e) >= 0.3
            if (vlm_a is not None and vlm_b is not None)
            else False
        ),
        "iou03_oracle_w": temporal_iou(max(0.0, pred_t - 0.5 * g_w), pred_t + 0.5 * g_w, gt_s, gt_e) >= 0.3,
    }


def _call_variant(
    variant: str,
    vlm: OllamaVLM,
    q_text: str,
    frames: list[FramePayload],
    clip_path: Path,
    clip_dur: float,
    raw_cache: dict[int, bytes],
) -> tuple[float | None, tuple[float | None, float | None], str, float]:
    cand_ts = [f.timestamp for f in frames]
    if variant == "r0_status_quo":
        prompt = (
            f"Which frame timestamp (in seconds, e.g. t=42.1s, or time range t=40.0-45.0s) "
            f"best answers: {q_text}"
        )
        reply, dt = vlm.answer(prompt, frames)
        pred_t, s_t, e_t = _parse_vlm_span(reply, cand_ts)
        return pred_t, (s_t, e_t), reply, dt

    order_frames = list(frames)
    if variant == "r4_reversed":
        order_frames = list(reversed(frames))
        cand_ts = [f.timestamp for f in order_frames]
    elif variant in {"r7_rank_order_384", "r7b_rank_order_soft"}:
        # Frames passed in must already be in retrieval-rank order if caller overrides;
        # otherwise _call_variant receives ranked frames via ranked_frames argument cleanly.
        cand_ts = [f.timestamp for f in order_frames]

    stamps = ", ".join(f"#{i + 1} (t={f.timestamp:.1f}s)" for i, f in enumerate(order_frames))
    tile_prompt = (
        f"You see {len(order_frames)} egocentric video keyframes labeled #1 to #{len(order_frames)}: {stamps}.\n"
        f"Query: {q_text}\n"
        f"Which single frame (#1 to #{len(order_frames)}) best answers or shows this moment? "
        f"Reply with only the frame tag like #3 (or 'none' if absent)."
    )
    forced_prompt = (
        f"You see {len(order_frames)} candidate egocentric video frames labeled #1 to #{len(order_frames)}: {stamps}.\n"
        f"Query: {q_text}\n"
        f"Choose the single best matching frame number (#1, #2, #3, #4, or #5). "
        f"You must pick the closest match even if partial — reply with ONLY #1, #2, #3, #4, or #5."
    )
    rank_prompt = (
        f"You see {len(order_frames)} candidate egocentric video frames sorted by visual similarity score "
        f"(#1 is highest score, #5 is fifth): {stamps}.\n"
        f"Query: {q_text}\n"
        f"Verify whether #1 answers the query, or pick a better frame (#2-#5) if one clearly shows it better. "
        f"Reply with ONLY #1, #2, #3, #4, or #5."
    )

    if variant == "r1_tile_prompt_256":
        sheet = vlm._build_contact_sheet(order_frames)
        reply, dt = vlm._call_ollama(tile_prompt, [sheet])
    elif variant in {"r2_sheet_384", "r2_clean_384_fb", "r4_reversed", "r5_burst_from_r2"}:
        sheet = _build_clean_sheet_b64(order_frames, tile_w=384, tile_h=288, cols=3, font_scale=0.65)
        reply, dt = vlm._call_ollama(tile_prompt, [sheet])
    elif variant == "r6_forced_384":
        sheet = _build_clean_sheet_b64(order_frames, tile_w=384, tile_h=288, cols=3, font_scale=0.65)
        reply, dt = vlm._call_ollama(forced_prompt, [sheet])
    elif variant == "r7_rank_order_384":
        sheet = _build_clean_sheet_b64(order_frames, tile_w=384, tile_h=288, cols=3, font_scale=0.65)
        reply, dt = vlm._call_ollama(rank_prompt, [sheet])
    elif variant == "r3_strip_320":
        sheet = _build_clean_sheet_b64(order_frames, tile_w=320, tile_h=240, cols=max(1, len(order_frames)), font_scale=0.55)
        reply, dt = vlm._call_ollama(tile_prompt, [sheet])
    elif variant == "r3b_per_frame_384":
        scores: list[tuple[int, int, str]] = []
        total_dt = 0.0
        for idx, f in enumerate(order_frames):
            arr = np.frombuffer(f.jpeg_bytes, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is None:
                scores.append((0, idx, "0"))
                continue
            resized, _ = _resize_max_width(img, 384)
            _, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            img_b64 = base64.b64encode(buf.tobytes()).decode("ascii")
            p_one = (
                f"Look at this single egocentric video frame (t={f.timestamp:.1f}s).\n"
                f"Query: {q_text}\n"
                f"Rate how clearly this frame shows the exact event described by the query, "
                f"from 0 (not shown / unrelated) to 9 (clearly shown). Reply with ONLY one digit 0-9."
            )
            r_one, dt_i = vlm._call_ollama(p_one, [img_b64])
            total_dt += dt_i
            if vlm._is_corrupted(r_one):
                vlm._unload()
                sc = 0
            else:
                m_dig = re.search(r"([0-9])", r_one)
                sc = int(m_dig.group(1)) if m_dig else 0
            scores.append((sc, idx, r_one))
        dt = total_dt
        best_sc, best_idx, _ = max(scores, key=lambda x: (x[0], -x[1]))
        if best_sc <= 1:
            reply = f"none ({[s[0] for s in scores]})"
            return None, (None, None), reply, dt
        pred_t = cand_ts[best_idx]
        reply = f"#{best_idx + 1} scores={[s[0] for s in scores]}"
        return pred_t, (max(0.0, pred_t - 2.0), pred_t + 2.0), reply, dt
    else:
        raise ValueError(f"Unknown variant: {variant}")

    if vlm._is_corrupted(reply):
        vlm._unload()
        reply = "not enough evidence"

    pred_t = _parse_vlm_timestamp(reply, cand_ts)
    if variant != "r5_burst_from_r2" or pred_t is None:
        _, s_t, e_t = _parse_vlm_span(reply, cand_ts)
        return pred_t, (s_t, e_t), reply, dt

    # Stage 2: dense local burst +-8s around anchor pred_t for explicit boundary selection
    offsets = (-8.0, -4.0, 0.0, 4.0, 8.0)
    burst_ts = sorted({round(min(max(0.0, pred_t + off), max(0.0, clip_dur - 0.1)), 2) for off in offsets})
    burst_frames, _ = _decode_frames_at(clip_path, burst_ts, max_width=640, jpeg_quality=82, cache=raw_cache)
    if len(burst_frames) < 2:
        return pred_t, (max(0.0, pred_t - 2.0), pred_t + 2.0), reply, dt
    b_stamps = ", ".join(f"#{i + 1} (t={f.timestamp:.1f}s)" for i, f in enumerate(burst_frames))
    b_sheet = _build_clean_sheet_b64(burst_frames, tile_w=384, tile_h=288, cols=3, font_scale=0.6)
    b_prompt = (
        f"You see {len(burst_frames)} consecutive frames around the target event ({b_stamps}).\n"
        f"Query: {q_text}\n"
        f"Which frame range from #1 to #{len(burst_frames)} covers the start and end of this event? "
        f"Reply like #2-#4 (or one frame #3 if momentary)."
    )
    b_reply, dt2 = vlm._call_ollama(b_prompt, [b_sheet])
    dt += dt2
    if vlm._is_corrupted(b_reply):
        vlm._unload()
        return pred_t, (max(0.0, pred_t - 2.0), pred_t + 2.0), f"{reply} | burst:corrupt", dt
    m_rng = _RANGE_TILE_RE.search(b_reply)
    if m_rng is not None:
        i1 = max(1, min(len(burst_frames), int(m_rng.group(1))))
        i2 = max(1, min(len(burst_frames), int(m_rng.group(2))))
        lo_i, hi_i = min(i1, i2) - 1, max(i1, i2) - 1
        a_t = burst_frames[lo_i].timestamp
        b_t = burst_frames[hi_i].timestamp
        if b_t - a_t < 2.0:
            mid = 0.5 * (a_t + b_t)
            a_t, b_t = max(0.0, mid - 2.0), mid + 2.0
        return 0.5 * (a_t + b_t), (a_t, b_t), f"{reply} | {b_reply}", dt
    return pred_t, (max(0.0, pred_t - 2.0), pred_t + 2.0), f"{reply} | {b_reply}", dt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows-json", type=Path, required=True)
    parser.add_argument("--cache-npz", type=Path, required=True)
    parser.add_argument("--clips-dir", type=Path, default=Path("/home/g1/data/ego4d/v2/clips"))
    parser.add_argument("--method", type=str, default="pecore_b16")
    parser.add_argument("--vlm-model", type=str, default="qwen2.5vl:3b")
    parser.add_argument(
        "--variants",
        type=str,
        default="r0_status_quo,r1_tile_prompt_256,r2_sheet_384,r3_strip_320,r3b_per_frame_384,r5_burst_from_r2",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    rows = json.loads(args.rows_json.read_text(encoding="utf-8"))["primary_k_rows"]
    npz = np.load(args.cache_npz, allow_pickle=True)
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]

    # Decode unique candidate timestamps per clip once
    by_clip_idxs: dict[str, list[int]] = {}
    for idx, row in enumerate(rows):
        by_clip_idxs.setdefault(row["clip_uid"], []).append(idx)

    raw_cache_by_clip: dict[str, dict[int, bytes]] = {c: {} for c in by_clip_idxs}
    clip_dur: dict[str, float] = {}
    payloads_by_row: dict[int, list[FramePayload]] = {}
    ranked_payloads_by_row: dict[int, list[FramePayload]] = {}
    for cuid, idxs in by_clip_idxs.items():
        cpath = args.clips_dir / f"{cuid}.mp4"
        for idx in idxs:
            ranked_ts = [float(x) for x in rows[idx]["selected_ts"][args.method]]
            ts_list = sorted(ranked_ts)
            pls, dur = _decode_frames_at(cpath, ts_list, cache=raw_cache_by_clip[cuid])
            payloads_by_row[idx] = pls
            r_pls, _ = _decode_frames_at(cpath, ranked_ts, cache=raw_cache_by_clip[cuid])
            ranked_payloads_by_row[idx] = r_pls
            clip_dur[cuid] = dur

    vlm = OllamaVLM(model=args.vlm_model, tile_width=256, tile_height=192, num_predict=32)
    ret_any = [bool(r["methods"][args.method]["any_hit"]) for r in rows]
    ret_r1 = [bool(r["methods"][args.method]["r1_hit"]) for r in rows]
    n_ret_any = sum(1 for x in ret_any if x)

    summaries: dict[str, Any] = {
        "queries": len(rows),
        "method": args.method,
        "ret_any_hit": round(n_ret_any / max(1, len(rows)), 4),
        "ret_r1_hit": round(sum(1 for x in ret_r1 if x) / max(1, len(rows)), 4),
        "variants": {},
    }
    all_var_rows: dict[str, list[dict[str, Any]]] = {}

    for var in variants:
        t0 = time.perf_counter()
        v_rows: list[dict[str, Any]] = []
        v_lats: list[float] = []
        abstain = 0
        for idx, row in enumerate(rows):
            cuid = row["clip_uid"]
            gt_s, gt_e = float(row["gt_window"][0]), float(row["gt_window"][1])
            frames = (
                ranked_payloads_by_row.get(idx, [])
                if var.startswith("r7_")
                else payloads_by_row.get(idx, [])
            )
            pred_t, raw_span, reply, dt = _call_variant(
                var, vlm, row["query"], frames, args.clips_dir / f"{cuid}.mp4", clip_dur.get(cuid, 0.0), raw_cache_by_clip[cuid]
            )
            if pred_t is None:
                abstain += 1
                if var in {"r2_clean_384_fb", "r6_forced_384", "r7_rank_order_384"} and rows[idx]["selected_ts"][args.method]:
                    pred_t = float(rows[idx]["selected_ts"][args.method][0])
            v_lats.append(dt)
            ts_arr = npz[f"{cuid}__ts"].tolist()
            emb_arr = npz[f"{cuid}__{args.method}"]
            metrics = _eval_intervals_on_anchor(pred_t, raw_span, gt_s, gt_e, emb_arr, ts_arr)
            v_rows.append(
                {
                    "clip_uid": cuid,
                    "query_id": row["query_id"],
                    "ret_any_hit": ret_any[idx],
                    "pred_t": round(pred_t, 2) if pred_t is not None else None,
                    "raw_span": [round(float(x), 2) for x in raw_span] if raw_span[0] is not None and raw_span[1] is not None else None,
                    "reply": reply,
                    "methods": {"cur": metrics},
                }
            )
            if (idx + 1) % 60 == 0:
                print(f"[{var}] progress {idx + 1}/{len(rows)} elapsed={time.perf_counter() - t0:.1f}s", flush=True)
        all_var_rows[var] = v_rows
        n = max(1, len(v_rows))
        cond_hits = sum(1 for r in v_rows if r["ret_any_hit"] and r["methods"]["cur"]["hit"])
        summary_entry = {
            "p_hit_given_any_hit": round(cond_hits / max(1, n_ret_any), 4),
            "hit": round(sum(1 for r in v_rows if r["methods"]["cur"]["hit"]) / n, 4),
            "iou03_pm2s": round(sum(1 for r in v_rows if r["methods"]["cur"]["iou03_pm2s"]) / n, 4),
            "iou05_pm2s": round(sum(1 for r in v_rows if r["methods"]["cur"]["iou05_pm2s"]) / n, 4),
            "iou03_pm4s": round(sum(1 for r in v_rows if r["methods"]["cur"]["iou03_pm4s"]) / n, 4),
            "iou03_vis_fwhm": round(sum(1 for r in v_rows if r["methods"]["cur"]["iou03_vis_fwhm"]) / n, 4),
            "iou03_vis_loose": round(sum(1 for r in v_rows if r["methods"]["cur"]["iou03_vis_loose"]) / n, 4),
            "iou05_vis_loose": round(sum(1 for r in v_rows if r["methods"]["cur"]["iou05_vis_loose"]) / n, 4),
            "iou03_vis_otsu": round(sum(1 for r in v_rows if r["methods"]["cur"]["iou03_vis_otsu"]) / n, 4),
            "iou05_vis_otsu": round(sum(1 for r in v_rows if r["methods"]["cur"]["iou05_vis_otsu"]) / n, 4),
            "iou03_vlm_span": round(sum(1 for r in v_rows if r["methods"]["cur"]["iou03_vlm_span"]) / n, 4),
            "iou03_oracle_w": round(sum(1 for r in v_rows if r["methods"]["cur"]["iou03_oracle_w"]) / n, 4),
            "abstain_rate": round(abstain / n, 4),
            "lat_s": round(statistics.mean(v_lats), 3) if v_lats else 0.0,
            "total_s": round(time.perf_counter() - t0, 1),
        }
        summaries["variants"][var] = summary_entry
        print(f"[{var}] {json.dumps(summary_entry)}", flush=True)

    # Pairwise cluster bootstrap deltas vs first variant if >=2 variants ran
    if len(variants) >= 2:
        base_v = variants[0]
        boot_rows = [
            {
                "clip_uid": all_var_rows[base_v][i]["clip_uid"],
                "methods": {v: all_var_rows[v][i]["methods"]["cur"] for v in variants},
            }
            for i in range(len(rows))
        ]
        summaries["bootstrap_vs_first"] = {
            f"{v}_minus_{base_v}": {
                m: cluster_bootstrap_delta(boot_rows, v, base_v, m, B=10000, seed=42)
                for m in ("hit", "iou03_pm2s", "iou05_pm2s", "iou03_vis_fwhm", "iou03_vis_loose", "iou05_vis_loose", "iou03_vis_otsu", "iou05_vis_otsu", "iou03_vlm_span")
            }
            for v in variants[1:]
        }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"summary": summaries, "rows": all_var_rows}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
