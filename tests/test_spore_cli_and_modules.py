"""Tests for SPORE's modular split, Unix CLI pipes, and backend adapter."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from chronicle.perception import spore as facade
from chronicle.perception import (
    spore_cli,
    spore_engine,
    spore_models,
    spore_parsing,
    spore_perceiver,
    spore_utils,
)
from chronicle.perception.spore_backend import SporeBackend


def _write_synthetic_clip(path: Path, frames: int = 8) -> None:
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), 4.0, (160, 120)
    )
    for idx in range(frames):
        frame = np.full((120, 160, 3), 25, dtype=np.uint8)
        cv2.rectangle(frame, (20 + idx * 4, 30), (60 + idx * 4, 80), (40, 180, 220), -1)
        writer.write(frame)
    writer.release()


def test_modular_facade_exports_match_submodules() -> None:
    assert facade.SporeConfig is spore_models.SporeConfig
    assert facade.SporePerceiver is spore_perceiver.SporePerceiver
    assert facade.SporeQueryEngine is spore_engine.SporeQueryEngine
    assert facade.extract_terms is spore_parsing.extract_terms
    assert facade.view_iou_simple is spore_utils.view_iou_simple


def test_spore_cli_ingest_inspect_retrieve_and_stdin_ask(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    video = tmp_path / "clip.mp4"
    _write_synthetic_clip(video)
    store_path = tmp_path / "session" / "store.json"

    assert (
        spore_cli.main(
            [
                "ingest",
                str(video),
                "--out",
                str(store_path),
                "--hands",
                "color",
                "--embedder",
                "color",
            ]
        )
        == 0
    )
    ingest_out = json.loads(capsys.readouterr().out)
    assert ingest_out["contexts"] >= 1
    assert store_path.is_file()

    assert spore_cli.main(["inspect", str(store_path)]) == 0
    inspect_out = json.loads(capsys.readouterr().out)
    assert inspect_out["contexts"] == ingest_out["contexts"]

    assert (
        spore_cli.main(
            [
                "retrieve",
                str(store_path),
                "where is the cup?",
                "--top-k",
                "2",
                "--embedder",
                "color",
            ]
        )
        == 0
    )
    ret_out = json.loads(capsys.readouterr().out)
    assert ret_out["query"] == "where is the cup?"
    assert len(ret_out["contexts"]) >= 1

    monkeypatch.setattr(sys, "stdin", io.StringIO("where is my cup?\n\nwhere are my keys?\n"))
    assert (
        spore_cli.main(
            [
                "ask",
                str(store_path),
                "-",
                "--no-detector",
                "--embedder",
                "color",
            ]
        )
        == 0
    )
    lines = [json.loads(line) for line in capsys.readouterr().out.strip().splitlines()]
    assert len(lines) == 2
    assert all("answer" in row and "detector_calls" in row for row in lines)


def test_spore_backend_plugin_roundtrip(tmp_path: Path) -> None:
    from chronicle.perception.config import PerceptionConfig

    video = tmp_path / "clip.mp4"
    _write_synthetic_clip(video, frames=6)
    store_path = tmp_path / "backend_store" / "store.json"

    perception = PerceptionConfig()
    perception.detector.backend = "color"
    perception.hands.backend = "color"
    perception.embedder.backend = "color"

    backend = SporeBackend(
        store_path,
        config=spore_models.SporeConfig(late_binding=False),
        perception=perception,
    )
    try:
        summary = backend.ingest(video)
        assert summary["backend"] == "spore"
        assert store_path.is_file()
        refs = backend.retrieve("yellow box", top_k=2)
        assert len(refs) >= 1
        ans = backend.ask("where is the box?")
        assert ans.method == "spore"
    finally:
        backend.close()
