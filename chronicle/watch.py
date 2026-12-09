"""Folder watcher that compiles smart-glasses / POV clips into Chronicle vaults."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from chronicle.audio import transcribe_media
from chronicle.backends import open_backend, resolve_backend_name
from chronicle.export import load_export_payload, write_markdown_vault

VIDEO_SUFFIXES = frozenset({".mp4", ".mov", ".webm", ".mkv", ".avi"})


@dataclass(frozen=True, slots=True)
class WatchResult:
    video: str
    backend: str
    memory_path: str
    obsidian_dir: str | None = None
    transcript_segments: int = 0
    deleted_source: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "video": self.video,
            "backend": self.backend,
            "memory_path": self.memory_path,
            "obsidian_dir": self.obsidian_dir,
            "transcript_segments": self.transcript_segments,
            "deleted_source": self.deleted_source,
        }


def _file_signature(path: Path) -> dict[str, int]:
    st = path.stat()
    return {"size": int(st.st_size), "mtime_ns": int(st.st_mtime_ns)}


def _load_state(state_path: Path) -> dict[str, dict[str, int]]:
    if not state_path.is_file():
        return {}
    try:
        raw = json.loads(state_path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except Exception:
        return {}


def _save_state(state_path: Path, state: dict[str, dict[str, int]]) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")


def _discover_videos(inbox: Path) -> list[Path]:
    if not inbox.is_dir():
        return []
    return sorted(
        path
        for path in inbox.rglob("*")
        if path.is_file() and path.suffix.lower() in VIDEO_SUFFIXES
    )


def process_clip(
    video: Path,
    *,
    vault_dir: Path,
    obsidian_dir: Path | None = None,
    backend: str = "auto",
    whisper_backend: str = "auto",
    max_frames: int | None = None,
    delete_source: bool = False,
    backend_kwargs: dict[str, Any] | None = None,
) -> WatchResult:
    """Compile one clip into a memory artifact (and optional Obsidian vault)."""

    chosen_backend = resolve_backend_name(None, requested=backend)
    clip_dir = vault_dir / video.stem
    clip_dir.mkdir(parents=True, exist_ok=True)
    ext = ".json" if chosen_backend == "spore" else ".db"
    memory_path = clip_dir / f"{video.stem}{ext}"

    transcript = transcribe_media(video, backend=whisper_backend)
    transcript_path: Path | None = None
    if transcript:
        transcript_path = transcript.save_json(clip_dir / f"{video.stem}.transcript.json")

    opts = dict(backend_kwargs or {})
    if chosen_backend == "chronicle":
        opts.setdefault("reset", True)
        if transcript:
            opts.setdefault("transcript", transcript)

    engine = open_backend(chosen_backend, memory_path, **opts)
    try:
        engine.ingest(video, max_frames=max_frames)
    finally:
        engine.close()

    exported_dir: str | None = None
    if obsidian_dir is not None:
        target_md = obsidian_dir / video.stem
        payload = load_export_payload(
            memory_path,
            backend=chosen_backend,
            transcript=transcript_path or transcript,
        )
        write_markdown_vault(payload, target_md, wikilinks=True)
        exported_dir = str(target_md)

    deleted = False
    if delete_source:
        video.unlink()
        deleted = True

    return WatchResult(
        video=str(video),
        backend=chosen_backend,
        memory_path=str(memory_path),
        obsidian_dir=exported_dir,
        transcript_segments=len(transcript),
        deleted_source=deleted,
    )


def scan_once(
    inbox_dir: str | Path,
    *,
    vault_dir: str | Path | None = None,
    obsidian_dir: str | Path | None = None,
    backend: str = "auto",
    whisper_backend: str = "auto",
    max_frames: int | None = None,
    delete_source: bool = False,
    backend_kwargs: dict[str, Any] | None = None,
    on_result: Callable[[WatchResult], None] | None = None,
) -> list[WatchResult]:
    """Scan ``inbox_dir`` once and compile any new or modified clips."""

    inbox = Path(inbox_dir).expanduser().resolve()
    out_vault = (
        Path(vault_dir).expanduser().resolve()
        if vault_dir is not None
        else inbox / "_vaults"
    )
    out_obsidian = (
        Path(obsidian_dir).expanduser().resolve() if obsidian_dir is not None else None
    )
    state_path = out_vault / ".chronicle_watch.json"
    state = _load_state(state_path)
    results: list[WatchResult] = []

    for video in _discover_videos(inbox):
        if out_vault in video.parents:
            continue
        if out_obsidian is not None and out_obsidian in video.parents:
            continue
        key = str(video.relative_to(inbox))
        sig = _file_signature(video)
        if state.get(key) == sig:
            continue
        result = process_clip(
            video,
            vault_dir=out_vault,
            obsidian_dir=out_obsidian,
            backend=backend,
            whisper_backend=whisper_backend,
            max_frames=max_frames,
            delete_source=delete_source,
            backend_kwargs=backend_kwargs,
        )
        if not result.deleted_source:
            state[key] = sig
            _save_state(state_path, state)
        results.append(result)
        if on_result is not None:
            on_result(result)
    return results


def watch_loop(
    inbox_dir: str | Path,
    *,
    interval_s: float = 2.0,
    max_iterations: int | None = None,
    **kwargs: Any,
) -> list[WatchResult]:
    """Poll ``inbox_dir`` until interrupted or ``max_iterations`` completes."""

    all_results: list[WatchResult] = []
    iterations = 0
    while max_iterations is None or iterations < max_iterations:
        all_results.extend(scan_once(inbox_dir, **kwargs))
        iterations += 1
        if max_iterations is not None and iterations >= max_iterations:
            break
        time.sleep(max(0.1, float(interval_s)))
    return all_results


__all__ = ["WatchResult", "process_clip", "scan_once", "watch_loop"]
