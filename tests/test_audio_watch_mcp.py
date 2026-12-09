"""Tests for audio/SRT transcription, enriched Obsidian export, folder watch, and MCP server."""

from __future__ import annotations

import io
import json
from pathlib import Path

import cv2
import numpy as np

from chronicle import cli
from chronicle.audio import discover_transcript_sidecar, transcribe_media
from chronicle.demo_data import demo_db_path
from chronicle.export import load_export_payload, write_markdown_vault
from chronicle.mcp import McpServer, serve_stdio
from chronicle.watch import scan_once


def _write_clip(path: Path, frames: int = 6) -> None:
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), 4.0, (160, 120)
    )
    for idx in range(frames):
        frame = np.full((120, 160, 3), 20, dtype=np.uint8)
        cv2.rectangle(frame, (20 + idx * 5, 30), (60 + idx * 5, 70), (30, 160, 220), -1)
        writer.write(frame)
    writer.release()


def test_srt_parsing_search_and_sidecar_discovery(tmp_path: Path) -> None:
    srt = tmp_path / "glasses_clip.srt"
    srt.write_text(
        "1\n"
        "00:00:01,500 --> 00:00:04,000\n"
        "Putting the spare key in the top drawer.\n\n"
        "2\n"
        "00:00:08,000 --> 00:00:10,500\n"
        "<i>Leaving the passport on the desk.</i>\n",
        encoding="utf-8",
    )
    video = tmp_path / "glasses_clip.mp4"
    video.write_bytes(b"video")

    assert discover_transcript_sidecar(video) == srt
    idx = transcribe_media(video)
    assert len(idx) == 2
    hits = idx.search("spare key drawer")
    assert hits and "spare key" in hits[0].text
    assert idx.at(9.0) is not None and "passport" in idx.at(9.0).text

    # Without sidecar or Whisper, transcribe_media degrades gracefully to empty.
    bare = tmp_path / "silent.mp4"
    bare.write_bytes(b"video")
    assert len(transcribe_media(bare, backend="none")) == 0


def test_obsidian_export_copies_evidence_and_writes_daily_and_transcript(tmp_path: Path) -> None:
    ep = tmp_path / "episode"
    ev_dir = ep / "evidence"
    ev_dir.mkdir(parents=True)
    img = ev_dir / "cup_strip.jpg"
    assert cv2.imwrite(str(img), np.zeros((16, 16, 3), dtype=np.uint8))
    (ev_dir / "index.jsonl").write_text(
        json.dumps({"file": "cup_strip.jpg", "t": 2.5, "kind": "interaction_strip", "label": "cup"})
        + "\n",
        encoding="utf-8",
    )
    db_copy = ep / "chronicle.db"
    db_copy.write_bytes(demo_db_path().read_bytes())
    (ep / "chronicle.srt").write_text(
        "1\n00:00:02,000 --> 00:00:04,500\nPlaced the cup on the counter.\n",
        encoding="utf-8",
    )

    payload = load_export_payload(db_copy)
    assert len(payload["evidence"]) == 1
    assert len(payload["transcript"]) == 1

    out = tmp_path / "obsidian"
    res = write_markdown_vault(payload, out, wikilinks=True, date_str="2026-12-09")
    assert res["assets"] == 1
    assert res["transcript_segments"] == 1
    assert (out / "assets" / "cup_strip.jpg").is_file()
    assert (out / "transcript.md").is_file()
    assert (out / "daily" / "2026-12-09.md").is_file()
    cup_md = (out / "entities" / "cup.md").read_text(encoding="utf-8")
    assert "![[assets/cup_strip.jpg]]" in cup_md
    assert "[[2026-12-09]]" in cup_md


def test_watch_scan_once_compiles_skips_processed_and_exports_obsidian(tmp_path: Path) -> None:
    from chronicle.perception.config import PerceptionConfig
    from chronicle.semantic.config import SemanticConfig

    inbox = tmp_path / "inbox"
    inbox.mkdir()
    clip = inbox / "morning_walk.mp4"
    _write_clip(clip)
    (inbox / "morning_walk.srt").write_text(
        "1\n00:00:00,500 --> 00:00:02,000\nKeys are on the hook.\n",
        encoding="utf-8",
    )
    vault_dir = tmp_path / "vaults"
    obs_dir = tmp_path / "obsidian"

    pcfg = PerceptionConfig()
    pcfg.detector.backend = "color"
    pcfg.hands.backend = "color"
    pcfg.embedder.backend = "color"
    scfg = SemanticConfig(llm_backend="template")

    first = scan_once(
        inbox,
        vault_dir=vault_dir,
        obsidian_dir=obs_dir,
        backend="chronicle",
        max_frames=4,
        backend_kwargs={"perception_config": pcfg, "semantic_config": scfg},
    )
    assert len(first) == 1
    assert Path(first[0].memory_path).is_file()
    assert first[0].transcript_segments == 1
    assert (obs_dir / "morning_walk" / "index.md").is_file()
    assert (obs_dir / "morning_walk" / "transcript.md").is_file()

    # Second scan skips unchanged clip.
    second = scan_once(
        inbox,
        vault_dir=vault_dir,
        obsidian_dir=obs_dir,
        backend="chronicle",
        max_frames=4,
        backend_kwargs={"perception_config": pcfg, "semantic_config": scfg},
    )
    assert second == []

    # CLI `watch --once --delete-source` works cleanly on a new clip.
    clip2 = inbox / "desk_check.mp4"
    _write_clip(clip2)
    assert (
        cli.main(
            [
                "watch",
                str(inbox),
                "--vault-dir",
                str(vault_dir),
                "--obsidian-dir",
                str(obs_dir),
                "--max-frames",
                "4",
                "--once",
                "--delete-source",
                "--detector",
                "color",
                "--hands",
                "color",
                "--embedder",
                "color",
                "--llm",
                "template",
            ]
        )
        == 0
    )
    assert not clip2.exists()
    assert (obs_dir / "desk_check" / "index.md").is_file()


def test_mcp_server_and_stdio_loop(tmp_path: Path) -> None:
    db_copy = tmp_path / "mem.db"
    db_copy.write_bytes(demo_db_path().read_bytes())
    (tmp_path / "mem.srt").write_text(
        "1\n00:00:01,000 --> 00:00:03,000\nSpare key is inside the blue box.\n",
        encoding="utf-8",
    )

    server = McpServer(db_copy)
    init = server.handle_message({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    assert init is not None and init["result"]["serverInfo"]["name"] == "chronicle-memory"

    tools = server.handle_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    names = {t["name"] for t in tools["result"]["tools"]}
    assert {"ask_memory", "retrieve_evidence", "search_transcript", "export_memory"} <= names

    requests = "\n".join(
        [
            json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {"name": "ask_memory", "arguments": {"question": "where is my cup?"}},
                }
            ),
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "tools/call",
                    "params": {"name": "search_transcript", "arguments": {"query": "blue box"}},
                }
            ),
        ]
    ) + "\n"
    out = io.StringIO()
    assert serve_stdio(db_copy, stdin=io.StringIO(requests), stdout=out) == 0
    responses = [json.loads(line) for line in out.getvalue().splitlines() if line.strip()]
    assert len(responses) == 2
    ask_payload = json.loads(responses[0]["result"]["content"][0]["text"])
    assert "kitchen counter" in ask_payload["answer"]
    tr_payload = json.loads(responses[1]["result"]["content"][0]["text"])
    assert len(tr_payload["segments"]) == 1
    assert "blue box" in tr_payload["segments"][0]["text"]
