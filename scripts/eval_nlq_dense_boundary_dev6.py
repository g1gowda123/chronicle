#!/usr/bin/env python3
"""Compare zero-decode text-gated multi-scale Otsu vs local 4 fps Top-1 boundary refinement on nlq_dev6."""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chronicle.perception.spore import SporeConfig  # noqa: E402
from scripts.eval_nlq import load_nlq_queries, temporal_iou  # noqa: E402
from scripts.eval_nlq_baselines import nms_select_indices  # noqa: E402
from scripts.eval_nlq_encoders_dev6 import _norm_rows  # noqa: E402
from scripts.eval_nlq_vlm_reader_ablation import _visual_otsu_span, _z_curve_for_query  # noqa: E402


def adaptive_med_span(
    emb: np.ndarray,
    ts: list[float],
    z: np.ndarray,
    anchor_idx: int,
    *,
    ratio: float = 0.50,
    lw_wide: float = 90.0,
    mh_wide: float = 60.0,
) -> tuple[float, float]:
    """Expand visual Otsu beyond +-18s on a side only if smoothed text relevance stays >= ratio*z_peak."""
    pt = float(ts[anchor_idx])
    ao30, bo30 = _visual_otsu_span(emb, ts, pt, local_window_s=30.0, max_half_s=18.0)
    ao90, bo90 = _visual_otsu_span(emb, ts, pt, local_window_s=lw_wide, max_half_s=mh_wide)
    z_pk = float(z[anchor_idx])
    if z_pk <= 0:
        return ao30, bo30
    z_sm = np.convolve(z, np.ones(3, dtype=np.float32) / 3.0, mode="same")
    ts_arr = np.asarray(ts, dtype=np.float32)
    l_mask = (ts_arr >= ao90) & (ts_arr <= ao30)
    r_mask = (ts_arr >= bo30) & (ts_arr <= bo90)
    a = ao90 if (np.any(l_mask) and float(np.median(z_sm[l_mask])) >= ratio * z_pk) else ao30
    b = bo90 if (np.any(r_mask) and float(np.median(z_sm[r_mask])) >= ratio * z_pk) else bo30
    return max(0.0, float(a)), float(b)


def _decode_local_windows(
    clip_path: Path,
    windows: list[tuple[float, float]],
    *,
    fps_target: float = 4.0,
    max_width: int = 640,
) -> dict[int, tuple[float, np.ndarray]]:
    """Decode local dense frames inside merged [a, b] windows via one seek per contiguous span + grab()."""
    cap = cv2.VideoCapture(str(clip_path))
    if not cap.isOpened():
        return {}
    out: dict[int, tuple[float, np.ndarray]] = {}
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if fps <= 0:
            fps = 30.0
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        step = max(1, int(round(fps / fps_target)))
        raw_spans = sorted((max(0.0, a), b) for a, b in windows)
        merged: list[list[float]] = []
        for a, b in raw_spans:
            if merged and a <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        for a, b in merged:
            f0 = max(0, int(round(a * fps)))
            f1 = min(max(0, n_frames - 1), int(round(b * fps)))
            cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
            for fidx in range(f0, f1 + 1):
                if (fidx - f0) % step == 0:
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        break
                    h, w = frame.shape[:2]
                    if w > max_width:
                        frame = cv2.resize(
                            frame, (max_width, max(1, int(round(h * (max_width / float(w)))))), interpolation=cv2.INTER_AREA
                        )
                    out[fidx] = (float(fidx / fps), frame)
                elif not cap.grab():
                    break
        return out
    finally:
        cap.release()


def _otsu_1d(vals: np.ndarray, ts_arr: np.ndarray, anchor_idx: int, *, min_half_s: float = 1.5, max_half_s: float = 12.0) -> tuple[float, float]:
    pt = float(ts_arr[anchor_idx])
    if len(vals) < 6:
        return max(0.0, pt - min_half_s), pt + min_half_s
    best_t, best_var = float(np.median(vals)), -1.0
    for q in np.linspace(0.2, 0.8, 13):
        thr = float(np.quantile(vals, q))
        lo, hi = vals[vals < thr], vals[vals >= thr]
        if len(lo) == 0 or len(hi) == 0:
            continue
        var = float(len(lo) * len(hi) * (lo.mean() - hi.mean()) ** 2)
        if var > best_var:
            best_var, best_t = var, thr
    l_idx = r_idx = anchor_idx
    while l_idx > 0 and (pt - float(ts_arr[l_idx - 1])) <= max_half_s and float(vals[l_idx - 1]) >= best_t:
        l_idx -= 1
    while r_idx + 1 < len(vals) and (float(ts_arr[r_idx + 1]) - pt) <= max_half_s and float(vals[r_idx + 1]) >= best_t:
        r_idx += 1
    return max(0.0, min(float(ts_arr[l_idx]), pt - min_half_s)), max(float(ts_arr[r_idx]), pt + min_half_s)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, default=Path("/home/g1/data/ego4d/nlq_dev6.json"))
    parser.add_argument("--cache-l14", type=Path, default=Path("runs/nlq/cache/nlq_dev6_pel14_dense.npz"))
    parser.add_argument("--clips-dir", type=Path, default=Path("/home/g1/data/ego4d/v2/clips"))
    parser.add_argument("--out", type=Path, default=Path("runs/nlq/nlq_dev6_dense_boundary.json"))
    args = parser.parse_args()

    by_clip = load_nlq_queries(args.annotations)
    npz = np.load(args.cache_l14, allow_pickle=True)
    tmap = {k: npz["text_embs__pel14"].astype(np.float32)[i] for i, k in enumerate(npz["text_keys__pel14"].tolist())}
    cfg = SporeConfig()

    q_items: list[dict[str, Any]] = []
    windows_by_clip: dict[str, list[tuple[float, float]]] = {}
    for cuid, qs in by_clip.items():
        ts = npz[f"{cuid}__ts"].tolist()
        emb = npz[f"{cuid}__pel14"].astype(np.float32)
        span = ts[-1] - ts[0]
        gap5 = max(0.75, min(6.0, span / (5 * 14.0)))
        for q in qs:
            z = _z_curve_for_query(emb, tmap, q.query)
            i5 = nms_select_indices(z, ts, 5, min_gap_s=gap5)
            p1 = float(ts[i5[0]])
            windows_by_clip.setdefault(cuid, []).append((max(0.0, p1 - 12.0), p1 + 12.0))
            q_items.append({
                "clip_uid": cuid,
                "query_id": q.query_id,
                "query": q.query,
                "gt_start_s": q.gt_start_s,
                "gt_end_s": q.gt_end_s,
                "ts": ts,
                "emb": emb,
                "z": z,
                "i5": i5,
                "p1": p1,
            })

    t_dec0 = time.perf_counter()
    local_frames = {
        cuid: _decode_local_windows(args.clips_dir / f"{cuid}.mp4", wins, fps_target=4.0, max_width=cfg.max_width)
        for cuid, wins in windows_by_clip.items()
    }
    dec_s = time.perf_counter() - t_dec0
    n_local_frames = sum(len(v) for v in local_frames.values())

    import open_clip
    import torch
    from PIL import Image

    model, _, prep = open_clip.create_model_and_transforms("PE-Core-L-14-336", pretrained="meta", device="cuda")
    model.eval()
    t_enc0 = time.perf_counter()
    local_embs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
        for cuid, fmap in local_frames.items():
            fnos = sorted(fmap.keys())
            ts_loc = np.array([fmap[f][0] for f in fnos], dtype=np.float32)
            chunks = []
            for i in range(0, len(fnos), 16):
                batch = [prep(Image.fromarray(cv2.cvtColor(fmap[f][1], cv2.COLOR_BGR2RGB))) for f in fnos[i : i + 16]]
                x = torch.stack(batch).to("cuda", non_blocking=True)
                feat = model.encode_image(x).float()
                feat = feat / feat.norm(dim=-1, keepdim=True)
                chunks.append(feat.cpu().numpy().astype(np.float32))
            local_embs[cuid] = (ts_loc, np.vstack(chunks))
    torch.cuda.synchronize()
    enc_s = time.perf_counter() - t_enc0
    del model, prep
    gc.collect()
    torch.cuda.empty_cache()

    methods: dict[str, list[dict[str, float]]] = {
        "vis_otsu_30_18": [],
        "adaptive_med_050": [],
        "local_4fps_vis_otsu": [],
        "local_4fps_text_otsu": [],
        "local_4fps_joint_otsu": [],
        "local_4fps_reanchor_adaptive": [],
    }
    for qi in q_items:
        cuid = qi["clip_uid"]
        ts, emb, z, i5, p1 = qi["ts"], qi["emb"], qi["z"], qi["i5"], qi["p1"]
        gs, ge = float(qi["gt_start_s"]), float(qi["gt_end_s"])
        ts_loc, mat_loc = local_embs[cuid]
        mask = (ts_loc >= p1 - 12.0) & (ts_loc <= p1 + 12.0)
        ts_w = ts_loc[mask]
        mat_w = _norm_rows(mat_loc[mask])
        qv = tmap[qi["query"].strip()]
        t_sim = mat_w @ qv

        a0, b0 = _visual_otsu_span(emb, ts, p1, local_window_s=30.0, max_half_s=18.0)
        a1, b1 = adaptive_med_span(emb, ts, z, int(i5[0]), ratio=0.50)

        aidx = int(np.argmin(np.abs(ts_w - p1)))
        v_sim = mat_w @ mat_w[aidx]
        a2, b2 = _otsu_1d(v_sim, ts_w, aidx)
        a3, b3 = _otsu_1d(t_sim, ts_w, aidx)
        joint = 0.5 * ((v_sim - v_sim.mean()) / max(0.02, v_sim.std())) + 0.5 * ((t_sim - t_sim.mean()) / max(0.02, t_sim.std()))
        a4, b4 = _otsu_1d(joint, ts_w, aidx)

        # Hybrid: if adaptive_med stays narrow (<=24s), sharpen with 4 fps re-anchor inside +-6s + 4 fps visual Otsu; else keep adaptive_med
        if (b1 - a1) <= 24.0:
            near = np.abs(ts_w - p1) <= 6.0
            n_idxs = np.where(near)[0]
            best_loc = int(n_idxs[int(np.argmax(t_sim[n_idxs]))]) if len(n_idxs) else aidx
            a5, b5 = _otsu_1d(mat_w @ mat_w[best_loc], ts_w, best_loc)
        else:
            a5, b5 = a1, b1

        for mname, (aa, bb) in (
            ("vis_otsu_30_18", (a0, b0)),
            ("adaptive_med_050", (a1, b1)),
            ("local_4fps_vis_otsu", (a2, b2)),
            ("local_4fps_text_otsu", (a3, b3)),
            ("local_4fps_joint_otsu", (a4, b4)),
            ("local_4fps_reanchor_adaptive", (a5, b5)),
        ):
            methods[mname].append({"iou": temporal_iou(aa, bb, gs, ge), "w": bb - aa})

    n = float(len(q_items))
    summary = {
        k: {
            "r1_03": round(sum(1 for r in v if r["iou"] >= 0.3) / n, 4),
            "r1_05": round(sum(1 for r in v if r["iou"] >= 0.5) / n, 4),
            "w_med": round(float(np.median([r["w"] for r in v])), 2),
            "w_mean": round(float(np.mean([r["w"] for r in v])), 2),
        }
        for k, v in methods.items()
    }
    out = {
        "queries": len(q_items),
        "unique_local_frames": n_local_frames,
        "decode_s": round(dec_s, 2),
        "encode_s": round(enc_s, 2),
        "est_per_query_local_4fps_s": round((dec_s + enc_s) / n, 3),
        "summary": summary,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({"unique_local_frames": n_local_frames, "decode_s": round(dec_s, 2), "encode_s": round(enc_s, 2), "est_per_query_s": out["est_per_query_local_4fps_s"]}))
    for k, v in summary.items():
        print(f"{k:30s}: {v}")


if __name__ == "__main__":
    main()
