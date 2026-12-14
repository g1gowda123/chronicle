"""Tests for Ego4D-VQ2D annotation parsing, scoring, and end-to-end harness."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from chronicle.types import BBox
from scripts.eval_vq2d import (
    evaluate_vq2d,
    load_vq2d_queries,
    parse_vq_box,
    score_vq2d_prediction,
)


def test_parse_vq_box_supports_xywh_and_xyxy_with_scaling() -> None:
    box1 = parse_vq_box({"x": 100, "y": 50, "width": 200, "height": 100}, scale_x=0.5, scale_y=0.5)
    box2 = parse_vq_box({"x1": 100, "y1": 50, "x2": 300, "y2": 150}, scale_x=0.5, scale_y=0.5)
    assert box1.xyxy == (50.0, 25.0, 150.0, 75.0)
    assert box2.xyxy == (50.0, 25.0, 150.0, 75.0)


def test_load_vq2d_queries_and_score() -> None:
    payload = {
        "videos": [
            {
                "video_uid": "vid_1",
                "clips": [
                    {
                        "clip_uid": "clip_1",
                        "annotations": [
                            {
                                "query_sets": {
                                    "q0": {
                                        "query_frame": 90,
                                        "object_title": "mug",
                                        "visual_crop": {
                                            "frame_number": 10,
                                            "x": 20,
                                            "y": 20,
                                            "width": 40,
                                            "height": 40,
                                            "original_width": 640,
                                            "original_height": 480,
                                        },
                                        "response_track": [
                                            {
                                                "frame_number": 60,
                                                "x": 100,
                                                "y": 100,
                                                "width": 80,
                                                "height": 80,
                                            }
                                        ],
                                    }
                                }
                            }
                        ],
                    }
                ],
            }
        ]
    }
    tmp = Path("runs/test_vq2d_parse.json")
    tmp.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    try:
        by_clip = load_vq2d_queries(tmp)
        assert "clip_1" in by_clip
        q = by_clip["clip_1"][0]
        assert q.object_title == "mug"
        assert q.query_frame == 90
        scored = score_vq2d_prediction(
            pred_bbox=BBox(100, 100, 180, 180),
            pred_time=2.0,
            response_track=q.response_track,
            fps=30.0,
            scale_x=1.0,
            scale_y=1.0,
        )
        assert scored["success_50"] is True
        assert scored["temporal_hit"] is True
        assert scored["spatial_iou"] == 1.0
    finally:
        tmp.unlink(missing_ok=True)


def test_evaluate_vq2d_end_to_end_on_synthetic_clip(tmp_path: Path) -> None:
    clips_dir = tmp_path / "clips"
    clips_dir.mkdir()
    clip_path = clips_dir / "synthetic_clip.mp4"
    writer = cv2.VideoWriter(
        str(clip_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 120)
    )
    for i in range(42):  # 4.2s at 10 fps
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        if 5 <= i <= 12:
            frame[20:60, 20:60, 2] = 240  # red square top-left
        elif 24 <= i <= 38:
            frame[50:90, 95:135, 2] = 240  # red square moved bottom-right
        writer.write(frame)
    writer.release()

    ann = {
        "videos": [
            {
                "video_uid": "v0",
                "clips": [
                    {
                        "clip_uid": "synthetic_clip",
                        "annotations": [
                            {
                                "query_sets": {
                                    "0": {
                                        "query_frame": 40,
                                        "object_title": "red_box",
                                        "visual_crop": {
                                            "frame_number": 8,
                                            "x": 20,
                                            "y": 20,
                                            "width": 40,
                                            "height": 40,
                                            "original_width": 160,
                                            "original_height": 120,
                                        },
                                        "response_track": [
                                            {
                                                "frame_number": fn,
                                                "x": 95,
                                                "y": 50,
                                                "width": 40,
                                                "height": 40,
                                            }
                                            for fn in range(24, 39)
                                        ],
                                    }
                                }
                            }
                        ],
                    }
                ],
            }
        ]
    }
    ann_path = tmp_path / "vq_val.json"
    ann_path.write_text(json.dumps(ann), encoding="utf-8")

    report = evaluate_vq2d(
        by_clip=load_vq2d_queries(ann_path),
        clips_dir=clips_dir,
        store_dir=tmp_path / "stores",
        candidate_frames=8,
        min_similarity=0.20,
        embedder_backend="color",
    )
    assert report["queries"] == 1
    assert report["temporal_hit"] == 1.0
    assert report["success_25"] == 1.0


def test_add_context_min_gap_eviction_preserves_full_timeline() -> None:
    from chronicle.perception.capsules import CapsuleStore, ContextFrame

    store = CapsuleStore()
    for idx in range(50):
        store.add_context(
            ContextFrame(timestamp=float(idx), frame_index=idx * 4, image_jpeg=b"x"),
            max_frames=10,
        )
    assert len(store.contexts) == 10
    assert store.contexts[0].timestamp == 0.0
    assert store.contexts[-1].timestamp == 49.0
    # Interior coverage should still span the timeline rather than FIFO tail-only.
    assert any(10.0 <= c.timestamp <= 30.0 for c in store.contexts)


def test_box_from_heatmap_connected_component() -> None:
    from chronicle.perception.visual_match import box_from_heatmap

    hmap = np.full((10, 16), 0.1, dtype=np.float32)
    hmap[3:6, 6:10] = 0.85
    box = box_from_heatmap(hmap, 4, 7, 640, 400, query_aspect=1.0, thresh_ratio=0.78)
    assert 220.0 <= box.x1 <= 260.0
    assert 380.0 <= box.x2 <= 430.0
    assert 100.0 <= box.y1 <= 140.0
    assert 220.0 <= box.y2 <= 260.0
