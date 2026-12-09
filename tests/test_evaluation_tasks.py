from __future__ import annotations

import json
from pathlib import Path

from scripts.baseline_dense import CaptionEntry, FlatTextMemory, run_baseline
from scripts.eval_pipeline import run_evaluation, score_answer

ROOT = Path(__file__).resolve().parents[1]


def _test_video(tmp_path: Path) -> Path:
    candidate = ROOT / "data/real/cook/aria_cook_45s.mp4"
    if candidate.is_file() and candidate.stat().st_size > 1024:
        return candidate
    import cv2
    import numpy as np

    video = tmp_path / "synthetic.mp4"
    writer = cv2.VideoWriter(
        str(video), cv2.VideoWriter_fourcc(*"mp4v"), 4.0, (160, 120)
    )
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    for _ in range(6):
        writer.write(frame)
    writer.release()
    return video


def test_score_answer_variants() -> None:
    assert score_answer("The cup was last seen in the Kitchen.", "The cup is in the Kitchen.")[0]
    ok, value, reason = score_answer("", "The cup is in the Kitchen.")
    assert not ok
    assert value == 0.0
    assert reason == "empty prediction"
    assert score_answer("At t=4.5s the cup was touched.", "4.5 seconds")[0]
    assert score_answer("I don't have that in my memory.", "unknown")[0]
    assert not score_answer("I don't have that in my memory.", "The cup is in the Kitchen.")[0]
    assert not score_answer("The cup is in the kitchen.", "4.5 seconds")[0]
    assert score_answer("There are 2 cups on the table.", "2")[0]
    assert not score_answer("The joy-con was picked up at [t=21.8s].", "2")[0]


def test_flat_text_memory() -> None:
    memory = FlatTextMemory(
        [
            CaptionEntry(4.0, "The cup is in the kitchen on the counter."),
            CaptionEntry(43.4, "The plate is placed in the bowl."),
        ]
    )
    answer, hits = memory.answer("where is the cup?", 5.0)
    assert "kitchen" in answer.lower()
    assert hits and hits[0].t == 4.0

    answer, _ = memory.answer("when was the plate placed?", 50.0)
    assert "43.4" in answer

    answer, _ = memory.answer("where is the cup?", 3.0)
    assert "don't have" in answer.lower()

    answer, _ = memory.answer("how many bowls?", 50.0)
    assert "caption" in answer.lower()


def test_evaluation_writes_reports(tmp_path: Path) -> None:
    qa = tmp_path / "qa.json"
    qa.write_text(
        json.dumps(
            {
                "video_id": "aria_cook_45s",
                "questions": [
                    {
                        "query": "where are my keys?",
                        "answer": "I don't have that in my memory.",
                        "timestamp": 0.2,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    payload = run_evaluation(
        _test_video(tmp_path),
        qa,
        out_dir=tmp_path,
        overrides={
            "runtime": {"profile": "offline"},
            "perception": {"max_frames": 5},
            "paths": {"db_path": str(tmp_path / "eval.db")},
        },
        show_progress=False,
    )
    assert payload["total"] == 1
    assert payload["rows"][0]["correct"] is True
    assert (tmp_path / "results.json").is_file()
    assert (tmp_path / "summary_report.md").is_file()


def test_dense_baseline_writes_results(tmp_path: Path) -> None:
    qa = tmp_path / "qa.json"
    qa.write_text(
        json.dumps(
            {
                "video_id": "aria_cook_45s",
                "questions": [
                    {"query": "where are my keys?", "answer": "unknown", "timestamp": 1.0}
                ],
            }
        ),
        encoding="utf-8",
    )
    payload = run_baseline(
        _test_video(tmp_path),
        qa,
        out_dir=tmp_path,
        captioner_backend="stub",
        max_captions=2,
        show_progress=False,
    )
    assert payload["total"] == 1
    assert payload["metrics"]["vlm_calls"] == 2
    assert (tmp_path / "baseline_results.json").is_file()
    assert (tmp_path / "baseline_summary.md").is_file()
