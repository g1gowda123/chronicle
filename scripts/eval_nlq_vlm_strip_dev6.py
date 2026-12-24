#!/usr/bin/env python3
"""Test Qwen2.5-VL-3B over dense PE-Core-L-14 Top-5/Top-8 chronological 3-frame temporal strips on nlq_dev6."""

from __future__ import annotations

import argparse
import base64
import json
import re
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.eval_nlq import load_nlq_queries, temporal_iou  # noqa: E402
from scripts.eval_nlq_baselines import nms_select_indices  # noqa: E402
from scripts.eval_nlq_vlm_reader_ablation import _visual_otsu_span, _z_curve_for_query  # noqa: E402

_CHOICE_RE = re.compile(r"#\s*([1-8])|\b([1-8])\b")


def _extract_filmstrip_grid_b64(
    cap: cv2.VideoCapture,
    fps: float,
    n_frames: int,
    cand_ts: list[float],
    *,
    offsets_s: tuple[float, ...] = (-1.5, 0.0, 1.5),
    tile_w: int = 288,
    tile_h: int = 216,
    frame_cache: dict[int, np.ndarray] | None = None,
) -> str:
    """Build a (K x len(offsets_s)) chronological temporal filmstrip JPEG."""
    rows: list[np.ndarray] = []
    label_w = 58
    for idx, ct in enumerate(cand_ts):
        row_tiles: list[np.ndarray] = []
        strip_tag = np.zeros((tile_h, label_w, 3), dtype=np.uint8)
        cv2.putText(
            strip_tag,
            f"#{idx + 1}",
            (8, tile_h // 2 + 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.05,
            (0, 230, 255),
            2,
            cv2.LINE_AA,
        )
        row_tiles.append(strip_tag)
        for dt in offsets_s:
            t_req = max(0.0, float(ct) + dt)
            fidx = min(max(0, n_frames - 1), max(0, int(round(t_req * fps))))
            if frame_cache is not None and fidx in frame_cache:
                img = frame_cache[fidx]
            else:
                cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
                ok, bgr = cap.read()
                if ok and bgr is not None:
                    img = cv2.resize(bgr, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
                else:
                    img = np.zeros((tile_h, tile_w, 3), dtype=np.uint8)
                if frame_cache is not None:
                    frame_cache[fidx] = img
            row_tiles.append(img)
        rows.append(np.hstack(row_tiles))
    grid = np.vstack(rows)
    ok, buf = cv2.imencode(".jpg", grid, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        raise RuntimeError("Failed to encode filmstrip grid")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _ask_ollama_choice(img_b64: str, query: str, n_cand: int, model: str = "qwen2.5vl:3b") -> tuple[int, str, float]:
    prompt = (
        f"You are shown {n_cand} candidate video moments labeled #1 to #{n_cand} on the left. "
        f"Each row is a 3-frame sequence in chronological order (before -> center -> after).\n"
        f'Which candidate row (#1 to #{n_cand}) best matches the exact event/state: "{query}"?\n'
        f"Answer ONLY with #{1}..#{n_cand} (for example: #2)."
    )
    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt, "images": [img_b64]}],
        "stream": False,
        "options": {"temperature": 0.0, "num_predict": 12},
    }).encode("utf-8")
    req = urllib.request.Request(
        "http://127.0.0.1:11434/api/chat",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    txt = str(data.get("message", {}).get("content", "")).strip()
    m = _CHOICE_RE.search(txt)
    if m:
        num = int(m.group(1) or m.group(2))
        if 1 <= num <= n_cand:
            return num - 1, txt, dt
    return 0, txt, dt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, default=Path("/home/g1/data/ego4d/nlq_dev6.json"))
    parser.add_argument("--clips-dir", type=Path, default=Path("/home/g1/data/ego4d/v2/clips"))
    parser.add_argument("--cache-l14", type=Path, default=Path("runs/nlq/cache/nlq_dev6_pel14_dense.npz"))
    parser.add_argument("--model", type=str, default="qwen2.5vl:3b")
    parser.add_argument("--out", type=Path, default=Path("runs/nlq/nlq_dev6_vlm_strip.json"))
    args = parser.parse_args()

    by_clip = load_nlq_queries(args.annotations)
    l14_npz = np.load(args.cache_l14, allow_pickle=True)
    tmap = {
        k: l14_npz["text_embs__pel14"].astype(np.float32)[i]
        for i, k in enumerate(l14_npz["text_keys__pel14"].tolist())
    }

    # Warmup Ollama once
    _ = urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=10).read()

    rows: list[dict[str, Any]] = []
    latencies: list[float] = []
    for cuid, qs in sorted(by_clip.items()):
        ts = l14_npz[f"{cuid}__ts"].astype(np.float32).tolist()
        emb = l14_npz[f"{cuid}__pel14"].astype(np.float32)
        span = ts[-1] - ts[0]
        g5 = max(0.75, min(6.0, span / (5 * 14.0)))
        cap = cv2.VideoCapture(str(args.clips_dir / f"{cuid}.mp4"))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if fps <= 0:
            fps = 30.0
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        frame_cache: dict[int, np.ndarray] = {}
        try:
            for q in qs:
                zl = _z_curve_for_query(emb, tmap, q.query)
                i5 = nms_select_indices(zl, ts, 5, min_gap_s=g5)
                cand_rel_ts = [float(ts[j]) for j in i5]
                # Present in chronological order to remove rank-1 anchor position bias, OR test rank order!
                cand_chron_ts = sorted(cand_rel_ts)

                b64_rel = _extract_filmstrip_grid_b64(cap, fps, n_frames, cand_rel_ts, frame_cache=frame_cache)
                pick_rel, raw_rel, dt_rel = _ask_ollama_choice(b64_rel, q.query, 5, model=args.model)
                t_rel = cand_rel_ts[pick_rel]

                b64_chr = _extract_filmstrip_grid_b64(cap, fps, n_frames, cand_chron_ts, frame_cache=frame_cache)
                pick_chr, raw_chr, dt_chr = _ask_ollama_choice(b64_chr, q.query, 5, model=args.model)
                t_chr = cand_chron_ts[pick_chr]

                gs, ge = float(q.gt_start_s), float(q.gt_end_s)
                t_r1 = cand_rel_ts[0]
                any5 = any((gs - 1.5) <= t <= (ge + 1.5) for t in cand_rel_ts)

                def _eval_t(
                    t_pred: float,
                    gs: float = gs,
                    ge: float = ge,
                    emb: np.ndarray = emb,
                    ts: list[float] = ts,
                ) -> tuple[int, int, int]:
                    hit = int((gs - 1.5) <= t_pred <= (ge + 1.5))
                    ao, bo = _visual_otsu_span(emb, ts, t_pred, local_window_s=30.0, max_half_s=18.0)
                    ti = temporal_iou(ao, bo, gs, ge)
                    return hit, int(ti >= 0.3), int(ti >= 0.5)

                h_r1, o3_r1, o5_r1 = _eval_t(t_r1)
                h_rel, o3_rel, o5_rel = _eval_t(t_rel)
                h_chr, o3_chr, o5_chr = _eval_t(t_chr)

                latencies.extend([dt_rel, dt_chr])
                rows.append({
                    "clip_uid": cuid,
                    "query": q.query,
                    "any5": any5,
                    "pick_rel_idx": pick_rel,
                    "pick_chr_idx": pick_chr,
                    "raw_rel": raw_rel,
                    "raw_chr": raw_chr,
                    "r1_hit": h_r1,
                    "r1_o3": o3_r1,
                    "r1_o5": o5_r1,
                    "vlm_rel_hit": h_rel,
                    "vlm_rel_o3": o3_rel,
                    "vlm_rel_o5": o5_rel,
                    "vlm_chr_hit": h_chr,
                    "vlm_chr_o3": o3_chr,
                    "vlm_chr_o5": o5_chr,
                })
        finally:
            cap.release()
        print(f"[vlm-strip] {cuid[:8]} done ({len(rows)}/89)", flush=True)

    n = float(len(rows))
    any5_n = max(1, sum(int(r["any5"]) for r in rows))
    rel_pos = {i: sum(1 for r in rows if r["pick_rel_idx"] == i) for i in range(5)}
    chr_pos = {i: sum(1 for r in rows if r["pick_chr_idx"] == i) for i in range(5)}
    summary = {
        "n": len(rows),
        "any_hit_5": round(any5_n / n, 4),
        "median_call_s": round(float(np.median(latencies)), 3),
        "dense_l14_r1": {
            "hit": round(sum(r["r1_hit"] for r in rows) / n, 4),
            "p_hit_given_any5": round(sum(r["r1_hit"] for r in rows) / any5_n, 4),
            "otsu_03": round(sum(r["r1_o3"] for r in rows) / n, 4),
            "otsu_05": round(sum(r["r1_o5"] for r in rows) / n, 4),
        },
        "vlm_strip_rel_order": {
            "hit": round(sum(r["vlm_rel_hit"] for r in rows) / n, 4),
            "p_hit_given_any5": round(sum(r["vlm_rel_hit"] for r in rows) / any5_n, 4),
            "otsu_03": round(sum(r["vlm_rel_o3"] for r in rows) / n, 4),
            "otsu_05": round(sum(r["vlm_rel_o5"] for r in rows) / n, 4),
            "pick_dist": rel_pos,
        },
        "vlm_strip_chron_order": {
            "hit": round(sum(r["vlm_chr_hit"] for r in rows) / n, 4),
            "p_hit_given_any5": round(sum(r["vlm_chr_hit"] for r in rows) / any5_n, 4),
            "otsu_03": round(sum(r["vlm_chr_o3"] for r in rows) / n, 4),
            "otsu_05": round(sum(r["vlm_chr_o5"] for r in rows) / n, 4),
            "pick_dist": chr_pos,
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
