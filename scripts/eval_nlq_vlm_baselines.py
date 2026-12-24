#!/usr/bin/env python3
"""Run equal-budget Qwen2.5-VL-3B on retrieval baselines from eval_nlq_baselines.py."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chronicle.perception.spore import SporeConfig, _resize_max_width  # noqa: E402
from scripts.eval_nlq import _parse_vlm_span, temporal_iou  # noqa: E402
from scripts.eval_nlq_baselines import cluster_bootstrap_delta  # noqa: E402
from scripts.spore_vlm_pareto import FramePayload, OllamaVLM  # noqa: E402


def _read_frames_at_timestamps(
    clip_path: Path,
    timestamps: list[float],
    *,
    max_width: int = 640,
    jpeg_quality: int = 82,
) -> list[FramePayload]:
    cap = cv2.VideoCapture(str(clip_path))
    if not cap.isOpened():
        return []
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if fps <= 0:
            fps = 30.0
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        payloads: list[FramePayload] = []
        for ts in sorted(timestamps):
            fidx = min(max(0, n_frames - 1), max(0, int(round(ts * fps))))
            cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            resized, _ = _resize_max_width(frame, max_width)
            ok_jpg, buf = cv2.imencode(
                ".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)]
            )
            if ok_jpg:
                payloads.append(FramePayload(timestamp=float(ts), jpeg_bytes=buf.tobytes()))
        return payloads
    finally:
        cap.release()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baselines-json", type=Path, required=True)
    parser.add_argument("--spore-vlm-json", type=Path, required=True)
    parser.add_argument("--clips-dir", type=Path, required=True)
    parser.add_argument("--method", type=str, default="unif_clip_znms")
    parser.add_argument("--vlm-model", type=str, default="qwen2.5vl:3b")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    base = json.loads(args.baselines_json.read_text(encoding="utf-8"))
    spore_vlm = json.loads(args.spore_vlm_json.read_text(encoding="utf-8"))
    base_rows = base["primary_k_rows"]
    spore_rows = spore_vlm["results"]
    assert len(base_rows) == len(spore_rows), (len(base_rows), len(spore_rows))

    cfg = SporeConfig()
    vlm = OllamaVLM(model=args.vlm_model, tile_width=256, tile_height=192)

    out_rows: list[dict[str, Any]] = []
    # Group by clip_uid so each mp4 is decoded cleanly
    by_clip_idx: dict[str, list[int]] = {}
    for i, r in enumerate(base_rows):
        by_clip_idx.setdefault(r["clip_uid"], []).append(i)

    payload_cache: dict[int, list[FramePayload]] = {}
    t_dec0 = time.perf_counter()
    for cuid, idxs in by_clip_idx.items():
        clip_path = args.clips_dir / f"{cuid}.mp4"
        cap = cv2.VideoCapture(str(clip_path))
        if not cap.isOpened():
            continue
        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            if fps <= 0:
                fps = 30.0
            n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            # Cache unique frame indices per clip to avoid redundant seeks
            frame_jpgs: dict[int, bytes] = {}
            for i in idxs:
                ts_list = sorted(base_rows[i]["selected_ts"][args.method])
                pls: list[FramePayload] = []
                for ts in ts_list:
                    fidx = min(max(0, n_frames - 1), max(0, int(round(ts * fps))))
                    if fidx not in frame_jpgs:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
                        ok, frame = cap.read()
                        if ok and frame is not None:
                            resized, _ = _resize_max_width(frame, cfg.max_width)
                            ok_jpg, buf = cv2.imencode(
                                ".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), int(cfg.context_quality)]
                            )
                            if ok_jpg:
                                frame_jpgs[fidx] = buf.tobytes()
                    if fidx in frame_jpgs:
                        pls.append(FramePayload(timestamp=float(ts), jpeg_bytes=frame_jpgs[fidx]))
                payload_cache[i] = pls
        finally:
            cap.release()
    print(f"[vlm-base] decoded {len(payload_cache)} query payloads in {time.perf_counter()-t_dec0:.1f}s", flush=True)

    t_vlm0 = time.perf_counter()
    for i, (brow, srow) in enumerate(zip(base_rows, spore_rows, strict=True)):
        payloads = payload_cache.get(i, [])
        q_text = brow["query"]
        gt_s, gt_e = float(brow["gt_window"][0]), float(brow["gt_window"][1])
        prompt = (
            f"Which frame timestamp (in seconds, e.g. t=42.1s, or time range t=40.0-45.0s) "
            f"best answers: {q_text}"
        )
        ans_text, vlm_dt = vlm.answer(prompt, payloads)
        pred_t, pred_s, pred_e = _parse_vlm_span(ans_text, [p.timestamp for p in payloads])
        hit = pred_t is not None and (gt_s - 1.5) <= pred_t <= (gt_e + 1.5)
        tiou = temporal_iou(pred_s, pred_e, gt_s, gt_e) if (pred_s is not None and pred_e is not None) else 0.0
        # Also evaluate dev6-derived +-4.0s fallback when VLM only emits a point
        if pred_t is not None and pred_s is not None and pred_e is not None and abs((pred_e - pred_s) - 4.0) <= 0.05:
            tiou_4s = temporal_iou(max(0.0, pred_t - 4.0), pred_t + 4.0, gt_s, gt_e)
        else:
            tiou_4s = tiou

        sp_v = srow["spore_vlm"]
        sp_pt = sp_v.get("pred_t")
        sp_span = sp_v.get("pred_span")
        if sp_pt is not None and sp_span is not None and abs((sp_span[1] - sp_span[0]) - 4.0) <= 0.05:
            sp_tiou_4s = temporal_iou(max(0.0, sp_pt - 4.0), sp_pt + 4.0, gt_s, gt_e)
        else:
            sp_tiou_4s = float(sp_v.get("tiou", 0.0))

        out_rows.append(
            {
                "clip_uid": brow["clip_uid"],
                "query_id": brow["query_id"],
                "query": q_text,
                "gt_window": brow["gt_window"],
                "methods": {
                    "spore_vlm": {
                        "hit": bool(sp_v["hit"]),
                        "iou_03": bool(sp_v["iou_03"]),
                        "iou_05": bool(sp_v["iou_05"]),
                        "iou_03_4s": bool(sp_tiou_4s >= 0.3),
                        "iou_05_4s": bool(sp_tiou_4s >= 0.5),
                    },
                    f"{args.method}_vlm": {
                        "hit": bool(hit),
                        "iou_03": bool(tiou >= 0.3),
                        "iou_05": bool(tiou >= 0.5),
                        "iou_03_4s": bool(tiou_4s >= 0.3),
                        "iou_05_4s": bool(tiou_4s >= 0.5),
                    },
                },
                "baseline_vlm": {
                    "reply": ans_text,
                    "pred_t": round(pred_t, 2) if pred_t is not None else None,
                    "pred_span": [round(pred_s, 2), round(pred_e, 2)] if (pred_s is not None and pred_e is not None) else None,
                    "hit": bool(hit),
                    "tiou": round(tiou, 4),
                    "iou_03": bool(tiou >= 0.3),
                    "iou_05": bool(tiou >= 0.5),
                    "elapsed_s": round(vlm_dt, 3),
                },
            }
        )
        if (i + 1) % 30 == 0 or (i + 1) == len(base_rows):
            cur_hit = sum(1 for r in out_rows if r["methods"][f"{args.method}_vlm"]["hit"]) / len(out_rows)
            cur_03 = sum(1 for r in out_rows if r["methods"][f"{args.method}_vlm"]["iou_03"]) / len(out_rows)
            print(f"[vlm-base] {i+1}/{len(base_rows)} hit={cur_hit:.4f} iou03={cur_03:.4f} elapsed={time.perf_counter()-t_vlm0:.1f}s", flush=True)

    b_key = f"{args.method}_vlm"
    n = max(1, len(out_rows))
    summary = {
        "queries": len(out_rows),
        "method": args.method,
        "spore_vlm": {
            "hit": round(sum(1 for r in out_rows if r["methods"]["spore_vlm"]["hit"]) / n, 4),
            "iou_03": round(sum(1 for r in out_rows if r["methods"]["spore_vlm"]["iou_03"]) / n, 4),
            "iou_05": round(sum(1 for r in out_rows if r["methods"]["spore_vlm"]["iou_05"]) / n, 4),
            "iou_03_4s": round(sum(1 for r in out_rows if r["methods"]["spore_vlm"]["iou_03_4s"]) / n, 4),
            "iou_05_4s": round(sum(1 for r in out_rows if r["methods"]["spore_vlm"]["iou_05_4s"]) / n, 4),
        },
        b_key: {
            "hit": round(sum(1 for r in out_rows if r["methods"][b_key]["hit"]) / n, 4),
            "iou_03": round(sum(1 for r in out_rows if r["methods"][b_key]["iou_03"]) / n, 4),
            "iou_05": round(sum(1 for r in out_rows if r["methods"][b_key]["iou_05"]) / n, 4),
            "iou_03_4s": round(sum(1 for r in out_rows if r["methods"][b_key]["iou_03_4s"]) / n, 4),
            "iou_05_4s": round(sum(1 for r in out_rows if r["methods"][b_key]["iou_05_4s"]) / n, 4),
            "lat_s": round(sum(r["baseline_vlm"]["elapsed_s"] for r in out_rows) / n, 3),
        },
        "bootstrap_spore_minus_baseline": {
            m: cluster_bootstrap_delta(out_rows, "spore_vlm", b_key, m, B=10000, seed=42)
            for m in ("hit", "iou_03", "iou_05", "iou_03_4s", "iou_05_4s")
        },
        "results": out_rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== VLM Summary ===", json.dumps({k: v for k, v in summary.items() if k != "results"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
