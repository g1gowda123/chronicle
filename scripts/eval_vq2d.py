#!/usr/bin/env python3
"""Ego4D-VQ2D evaluation harness for SPORE visual-crop localization.

Evaluates SPORE's label-free ``query_visual`` path against Ego4D-VQ2D
annotations (``vq_val.json``) or a local self-contained VQ2D-formatted probe.

Official Ego4D-VQ2D format:
  videos -> clips -> annotations -> query_sets -> {query_id: {
      "query_frame": int,
      "visual_crop": {"frame_number": int, "x": float, "y": float, "width": float, "height": float, ...},
      "response_track": [{"frame_number": int, "x": float, "y": float, "width": float, "height": float, ...}, ...]
  }}
Note: Ego4D VQ2D boxes may use (x, y, width, height) or (x1, y1, x2, y2);
``parse_vq_box`` normalises both to SPORE's resized frame coordinates.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chronicle.perception.capsules import CapsuleStore  # noqa: E402
from chronicle.perception.config import PerceptionConfig  # noqa: E402
from chronicle.perception.embedder import build_embedder  # noqa: E402
from chronicle.perception.hands import build_hands  # noqa: E402
from chronicle.perception.spore import (  # noqa: E402
    SporeConfig,
    SporePerceiver,
    SporeQueryEngine,
)
from chronicle.types import BBox  # noqa: E402


@dataclass(slots=True)
class VQ2DQuery:
    clip_uid: str
    query_id: str
    object_title: str
    query_frame: int
    crop_frame: int
    crop_box: BBox
    response_track: list[tuple[int, BBox]]
    original_width: int
    original_height: int


def parse_vq_box(entry: dict[str, Any], *, scale_x: float = 1.0, scale_y: float = 1.0) -> BBox:
    """Convert either (x, y, width, height) or (x1, y1, x2, y2) into scaled BBox."""
    if all(k in entry for k in ("x1", "y1", "x2", "y2")):
        x1, y1, x2, y2 = float(entry["x1"]), float(entry["y1"]), float(entry["x2"]), float(entry["y2"])
    else:
        x1 = float(entry.get("x", 0.0))
        y1 = float(entry.get("y", 0.0))
        x2 = x1 + float(entry.get("width", 0.0))
        y2 = y1 + float(entry.get("height", 0.0))
    return BBox(x1 * scale_x, y1 * scale_y, x2 * scale_x, y2 * scale_y)


def load_vq2d_queries(
    annotations_path: Path, *, max_queries: int | None = None
) -> dict[str, list[VQ2DQuery]]:
    """Parse Ego4D vq_val.json (or flattened query list) grouped by clip_uid."""
    raw = json.loads(annotations_path.read_text(encoding="utf-8"))
    by_clip: dict[str, list[VQ2DQuery]] = {}
    count = 0

    def _add(clip_uid: str, qid: str, item: dict[str, Any]) -> None:
        nonlocal count
        if max_queries is not None and count >= max_queries:
            return
        vc = item.get("visual_crop") or {}
        rt = item.get("response_track") or []
        if not vc or not rt:
            return
        orig_w = int(vc.get("original_width") or rt[0].get("original_width") or 0)
        orig_h = int(vc.get("original_height") or rt[0].get("original_height") or 0)
        query = VQ2DQuery(
            clip_uid=clip_uid,
            query_id=str(qid),
            object_title=str(item.get("object_title", "")),
            query_frame=int(item.get("query_frame", 0)),
            crop_frame=int(vc.get("frame_number", 0)),
            crop_box=parse_vq_box(vc),
            response_track=[
                (int(step["frame_number"]), parse_vq_box(step))
                for step in rt
            ],
            original_width=orig_w,
            original_height=orig_h,
        )
        by_clip.setdefault(clip_uid, []).append(query)
        count += 1

    if isinstance(raw, dict) and "videos" in raw:
        for video in raw.get("videos", []):
            for clip in video.get("clips", []):
                clip_uid = str(clip.get("clip_uid", ""))
                for ann in clip.get("annotations", []):
                    qset = ann.get("query_sets", {})
                    if isinstance(qset, dict):
                        for qid, qdata in qset.items():
                            _add(clip_uid, str(qid), qdata)
                    elif isinstance(qset, list):
                        for idx, qdata in enumerate(qset):
                            _add(clip_uid, str(qdata.get("query_idx", idx)), qdata)
                if "query_set" in clip:
                    for idx, qdata in enumerate(clip["query_set"]):
                        _add(clip_uid, str(qdata.get("query_idx", idx)), qdata)
    elif isinstance(raw, list):
        for idx, item in enumerate(raw):
            _add(str(item.get("clip_uid", "")), str(item.get("query_id", idx)), item)
    return by_clip


def _read_frame_at(clip_path: Path, frame_number: int) -> np.ndarray | None:
    cap = cv2.VideoCapture(str(clip_path))
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, frame_number))
        ok, frame = cap.read()
        return frame if ok else None
    finally:
        cap.release()


def _video_meta(clip_path: Path) -> tuple[float, int, int]:
    cap = cv2.VideoCapture(str(clip_path))
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        return fps, width, height
    finally:
        cap.release()


def _temporal_iou(pred_t: float, gt_start_t: float, gt_end_t: float, tol_s: float = 0.5) -> float:
    """Temporal overlap of a point/short-window prediction with response track."""
    p0, p1 = pred_t - tol_s, pred_t + tol_s
    g0, g1 = min(gt_start_t, gt_end_t) - 0.1, max(gt_start_t, gt_end_t) + 0.1
    inter = max(0.0, min(p1, g1) - max(p0, g0))
    union = max(1e-6, max(p1, g1) - min(p0, g0))
    return inter / union


def score_vq2d_prediction(
    *,
    pred_bbox: BBox | None,
    pred_time: float | None,
    response_track: list[tuple[int, BBox]],
    fps: float,
    scale_x: float,
    scale_y: float,
) -> dict[str, Any]:
    """Compute spatial IoU against the nearest GT response frame and temporal recovery."""
    if not response_track:
        return {"success_25": False, "success_50": False, "spatial_iou": 0.0, "temporal_hit": False}
    gt_times = [fn / max(1.0, fps) for fn, _ in response_track]
    gt_start, gt_end = min(gt_times), max(gt_times)
    if pred_bbox is None or pred_time is None:
        return {
            "success_25": False,
            "success_50": False,
            "spatial_iou": 0.0,
            "temporal_hit": False,
            "gt_window": [round(gt_start, 2), round(gt_end, 2)],
        }
    # Nearest GT frame in time, plus best IoU within +/- 0.5s (accounts for 4fps sampling).
    nearby = [
        (abs((fn / max(1.0, fps)) - pred_time), BBox(b.x1 * scale_x, b.y1 * scale_y, b.x2 * scale_x, b.y2 * scale_y))
        for fn, b in response_track
    ]
    nearest_dt, nearest_gt = min(nearby, key=lambda item: item[0])
    window_ious = [box.iou(pred_bbox) for dt, box in nearby if dt <= 0.5]
    best_iou = max(window_ious) if window_ious else nearest_gt.iou(pred_bbox)
    temporal_hit = (gt_start - 0.5) <= pred_time <= (gt_end + 0.5)
    return {
        "success_25": bool(temporal_hit and best_iou >= 0.25),
        "success_50": bool(temporal_hit and best_iou >= 0.50),
        "spatial_iou": round(float(best_iou), 4),
        "nearest_dt_s": round(float(nearest_dt), 3),
        "temporal_hit": bool(temporal_hit),
        "t_iou": round(_temporal_iou(pred_time, gt_start, gt_end), 4),
        "gt_window": [round(gt_start, 2), round(gt_end, 2)],
    }


def evaluate_vq2d(
    *,
    by_clip: dict[str, list[VQ2DQuery]],
    clips_dir: Path,
    store_dir: Path,
    candidate_frames: int = 8,
    min_similarity: float = 0.20,
    embedder_backend: str | None = None,
) -> dict[str, Any]:
    perception = PerceptionConfig()
    if embedder_backend is not None:
        perception.embedder.backend = embedder_backend
        perception.hands.backend = "color"
    embedder = build_embedder(perception)
    results: list[dict[str, Any]] = []

    for clip_uid, queries in by_clip.items():
        clip_path = clips_dir / f"{clip_uid}.mp4"
        if not clip_path.exists():
            continue
        fps, orig_w, orig_h = _video_meta(clip_path)
        scale = min(1.0, float(SporeConfig().max_width) / max(1, orig_w))
        store_path = store_dir / f"{clip_uid}_store/store.json"
        if store_path.exists():
            store = CapsuleStore.load(store_path)
            ingest_s = 0.0
        else:
            hands = build_hands(perception, source_name=str(clip_path))
            perceiver = SporePerceiver(
                SporeConfig(), perception, embedder=embedder, hands=hands
            )
            t0 = time.perf_counter()
            store = perceiver.ingest(str(clip_path))
            ingest_s = time.perf_counter() - t0
            hands.close()
            store_path.parent.mkdir(parents=True, exist_ok=True)
            store.save(
                store_path,
                split=True,
                include_view_images=False,
                include_scene_images=False,
            )

        engine = SporeQueryEngine(
            store,
            SporeConfig(late_binding=False),
            perception,
            embedder=embedder,
            source=str(clip_path),
        )
        for q in queries:
            frame = _read_frame_at(clip_path, q.crop_frame)
            if frame is None:
                continue
            f_h, f_w = frame.shape[:2]
            x1 = max(0, int(round(q.crop_box.x1)))
            y1 = max(0, int(round(q.crop_box.y1)))
            x2 = min(f_w, int(round(q.crop_box.x2)))
            y2 = min(f_h, int(round(q.crop_box.y2)))
            if x2 <= x1 or y2 <= y1:
                continue
            crop = frame[y1:y2, x1:x2]
            query_time = q.query_frame / max(1.0, fps)
            ans = engine.query_visual(
                crop,
                candidate_frames=candidate_frames,
                prefer_latest=True,
                at_time=query_time,
                max_timestamp=query_time,
                min_similarity=min_similarity,
            )
            best = ans.best
            metrics = score_vq2d_prediction(
                pred_bbox=best.bbox if best else None,
                pred_time=best.timestamp if best else None,
                response_track=q.response_track,
                fps=fps,
                scale_x=scale,
                scale_y=scale,
            )
            results.append(
                {
                    "clip_uid": clip_uid,
                    "query_id": q.query_id,
                    "object_title": q.object_title,
                    "query_time_s": round(query_time, 2),
                    "pred_time_s": round(best.timestamp, 2) if best else None,
                    "confidence": round(best.confidence, 4) if best else 0.0,
                    "evidence_kb": round(ans.evidence_bytes / 1024.0, 2),
                    "elapsed_s": round(ans.elapsed_s, 3),
                    "ingest_s": round(ingest_s, 2),
                    **metrics,
                }
            )

    embedder.close()
    n = max(1, len(results))
    return {
        "queries": len(results),
        "success_25": round(sum(1 for r in results if r["success_25"]) / n, 4),
        "success_50": round(sum(1 for r in results if r["success_50"]) / n, 4),
        "temporal_hit": round(sum(1 for r in results if r["temporal_hit"]) / n, 4),
        "mean_spatial_iou": round(sum(r["spatial_iou"] for r in results) / n, 4),
        "mean_t_iou": round(sum(r.get("t_iou", 0.0) for r in results) / n, 4),
        "mean_latency_s": round(sum(r["elapsed_s"] for r in results) / n, 3),
        "mean_evidence_kb": round(sum(r["evidence_kb"] for r in results) / n, 2),
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--clips-dir", type=Path, required=True)
    parser.add_argument("--store-dir", type=Path, default=Path("runs/vq2d/stores"))
    parser.add_argument("--max-queries", type=int, default=None)
    parser.add_argument("--candidate-frames", type=int, default=8)
    parser.add_argument("--min-similarity", type=float, default=0.20)
    parser.add_argument("--out", type=Path, default=Path("runs/vq2d/report.json"))
    args = parser.parse_args()

    by_clip = load_vq2d_queries(args.annotations, max_queries=args.max_queries)
    report = evaluate_vq2d(
        by_clip=by_clip,
        clips_dir=args.clips_dir,
        store_dir=args.store_dir,
        candidate_frames=args.candidate_frames,
        min_similarity=args.min_similarity,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"[vq2d] queries={report['queries']} success@0.25={report['success_25']:.3f} "
        f"success@0.50={report['success_50']:.3f} temporal_hit={report['temporal_hit']:.3f} "
        f"mean_iou={report['mean_spatial_iou']:.3f} mean_latency={report['mean_latency_s']:.3f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
