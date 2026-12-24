"""Tests for Ego4D-NLQ parsing, retrieval scoring, and harness execution."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from scripts.eval_nlq import (
    _parse_vlm_span,
    evaluate_nlq,
    load_nlq_queries,
    score_nlq_retrieval,
)


def test_load_nlq_queries_and_scoring(tmp_path: Path) -> None:
    payload = {
        "videos": [
            {
                "video_uid": "v0",
                "clips": [
                    {
                        "clip_uid": "c0",
                        "annotations": [
                            {
                                "language_queries": [
                                    {
                                        "query": "Where did I put the pan?",
                                        "clip_start_sec": 10.0,
                                        "clip_end_sec": 14.0,
                                        "template": "Place: Where did I put X?",
                                    }
                                ]
                            }
                        ],
                    }
                ],
            }
        ]
    }
    p = tmp_path / "nlq.json"
    p.write_text(json.dumps(payload), encoding="utf-8")
    by_clip = load_nlq_queries(p)
    assert len(by_clip["c0"]) == 1
    q = by_clip["c0"][0]
    assert q.query == "Where did I put the pan?"
    scored = score_nlq_retrieval([12.0, 2.0], q.gt_start_s, q.gt_end_s)
    assert scored["any_hit"] is True
    assert scored["r1_hit"] is True
    assert scored["r1_iou_03"] is True


def test_evaluate_nlq_end_to_end_synthetic(tmp_path: Path) -> None:
    clips_dir = tmp_path / "clips"
    clips_dir.mkdir()
    clip_path = clips_dir / "nlq_clip.mp4"
    writer = cv2.VideoWriter(str(clip_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (120, 90))
    for i in range(40):
        frame = np.zeros((90, 120, 3), dtype=np.uint8)
        if 20 <= i <= 32:
            frame[20:60, 40:80, 2] = 220
        writer.write(frame)
    writer.release()

    ann = {
        "videos": [
            {
                "video_uid": "v0",
                "clips": [
                    {
                        "clip_uid": "nlq_clip",
                        "annotations": [
                            {
                                "language_queries": [
                                    {"query": "Where is the red bowl?", "clip_start_sec": 2.0, "clip_end_sec": 3.2}
                                ]
                            }
                        ],
                    }
                ],
            }
        ]
    }
    ann_path = tmp_path / "nlq.json"
    ann_path.write_text(json.dumps(ann), encoding="utf-8")
    report = evaluate_nlq(
        by_clip=load_nlq_queries(ann_path),
        clips_dir=clips_dir,
        store_dir=tmp_path / "stores",
        top_k=3,
        with_vlm=False,
        embedder_backend="color",
    )
    assert report["queries"] == 1
    assert report["results"][0]["spore_kb"] > 0
    assert report["results"][0]["uniform_kb"] > 0


def test_parse_vlm_span_and_timestamp() -> None:
    cands = [10.0, 25.0, 42.0, 60.0]
    mid, s, e = _parse_vlm_span("The pan appears from t=40.0s to t=46.0s (#3).", cands)
    assert mid == 43.0 and s == 40.0 and e == 46.0
    mid2, s2, e2 = _parse_vlm_span("#2 looks relevant", cands)
    assert mid2 == 25.0 and s2 == 23.0 and e2 == 27.0
    assert _parse_vlm_span("not enough evidence", cands) == (None, None, None)
    # #3 must select candidate #3 (42.0), not snap numerically to candidate #1 (2.1s)
    near_cands = [2.1, 25.0, 42.0, 60.0]
    assert _parse_vlm_span("#3", near_cands) == (42.0, 40.0, 44.0)
    assert _parse_vlm_span("#3 t=40.0-46.0s", near_cands) == (43.0, 40.0, 46.0)
    assert _parse_vlm_span("none", near_cands) == (None, None, None)
