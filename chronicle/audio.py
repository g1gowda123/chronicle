"""Audio and transcript indexing for Chronicle episodic memory.

Supports loading pre-computed transcripts (``.json``, ``.srt``, ``.vtt``),
discovering sidecar transcripts beside video/vault files, searching spoken
segments, and optionally running local Whisper transcription (``faster-whisper``,
``openai-whisper``, or ``whisper-cli``) when available.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_SRT_TIME_RE = re.compile(
    r"(?:(\d{1,2}):)?(\d{2}):(\d{2})[,.](\d{3})\s*-->\s*"
    r"(?:(\d{1,2}):)?(\d{2}):(\d{2})[,.](\d{3})"
)
_WORD_RE = re.compile(r"[a-z0-9]+")


def _parse_clock(hours: str | None, minutes: str, seconds: str, millis: str) -> float:
    return (
        int(hours or 0) * 3600.0
        + int(minutes) * 60.0
        + int(seconds)
        + int(millis) / 1000.0
    )


@dataclass(frozen=True)
class TranscriptSegment:
    start: float
    end: float
    text: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "start": round(float(self.start), 3),
            "end": round(float(self.end), 3),
            "text": self.text,
        }


class TranscriptIndex:
    """Time-indexed speech segments with nearest-timestamp and keyword lookup."""

    def __init__(self, segments: Sequence[TranscriptSegment]) -> None:
        self.segments = tuple(sorted(segments, key=lambda segment: segment.start))

    def __len__(self) -> int:
        return len(self.segments)

    def __bool__(self) -> bool:
        return bool(self.segments)

    @classmethod
    def from_json(cls, path: str | Path) -> TranscriptIndex:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        rows = payload.get("segments", payload) if isinstance(payload, dict) else payload
        segments = [
            TranscriptSegment(
                start=float(row["start"]),
                end=float(row["end"]),
                text=str(row["text"]).strip(),
            )
            for row in rows
            if str(row.get("text", "")).strip()
        ]
        return cls(segments)

    @classmethod
    def from_srt(cls, path: str | Path) -> TranscriptIndex:
        """Parse ``.srt`` or ``.vtt`` subtitle files into a :class:`TranscriptIndex`."""
        raw = Path(path).read_text(encoding="utf-8", errors="ignore")
        blocks = re.split(r"\r?\n\r?\n+", raw.strip())
        segments: list[TranscriptSegment] = []
        for block in blocks:
            lines = [line.strip() for line in block.splitlines() if line.strip()]
            if not lines or lines[0].upper().startswith("WEBVTT"):
                continue
            timing_idx = next(
                (i for i, line in enumerate(lines) if _SRT_TIME_RE.search(line)),
                None,
            )
            if timing_idx is None:
                continue
            match = _SRT_TIME_RE.search(lines[timing_idx])
            assert match is not None
            start = _parse_clock(match.group(1), match.group(2), match.group(3), match.group(4))
            end = _parse_clock(match.group(5), match.group(6), match.group(7), match.group(8))
            text = re.sub(r"<[^>]+>", "", " ".join(lines[timing_idx + 1 :])).strip()
            if text:
                segments.append(TranscriptSegment(start=start, end=max(start, end), text=text))
        return cls(segments)

    @classmethod
    def from_file(cls, path: str | Path) -> TranscriptIndex:
        target = Path(path).expanduser()
        if target.suffix.lower() in {".srt", ".vtt"}:
            return cls.from_srt(target)
        return cls.from_json(target)

    def to_dicts(self) -> list[dict[str, Any]]:
        return [segment.to_dict() for segment in self.segments]

    def save_json(self, path: str | Path) -> Path:
        target = Path(path).expanduser()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps({"segments": self.to_dicts()}, indent=2) + "\n",
            encoding="utf-8",
        )
        return target

    def at(self, timestamp: float, *, tolerance: float = 10.0) -> TranscriptSegment | None:
        """Return the segment containing ``timestamp`` or the nearest one nearby."""
        if not self.segments:
            return None
        containing = [
            segment
            for segment in self.segments
            if segment.start <= timestamp <= segment.end
        ]
        if containing:
            return min(containing, key=lambda segment: segment.end - segment.start)
        nearest = min(
            self.segments,
            key=lambda segment: min(
                abs(segment.start - timestamp), abs(segment.end - timestamp)
            ),
        )
        distance = min(abs(nearest.start - timestamp), abs(nearest.end - timestamp))
        return nearest if distance <= tolerance else None

    def search(self, query: str, *, top_k: int = 5) -> list[TranscriptSegment]:
        """Rank transcript segments by token overlap with ``query``."""
        tokens = {tok for tok in _WORD_RE.findall(query.lower()) if len(tok) > 1}
        if not tokens or not self.segments or top_k <= 0:
            return []
        scored: list[tuple[int, float, TranscriptSegment]] = []
        for seg in self.segments:
            seg_tokens = set(_WORD_RE.findall(seg.text.lower()))
            overlap = len(tokens & seg_tokens)
            if overlap > 0:
                scored.append((overlap, -seg.start, seg))
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [seg for _, _, seg in scored[:top_k]]


def discover_transcript_sidecar(target: str | Path) -> Path | None:
    """Locate an adjacent ``.transcript.json``, ``.srt``, ``.vtt``, or ``transcript.json``."""
    path = Path(target).expanduser()
    parent = path if path.is_dir() else path.parent
    stem = path.stem if not path.is_dir() else ""
    candidates: list[Path] = []
    if stem:
        candidates.extend(
            [
                parent / f"{stem}.transcript.json",
                parent / f"{stem}.json",
                parent / f"{stem}.srt",
                parent / f"{stem}.vtt",
            ]
        )
    candidates.extend([parent / "transcript.json", parent / "transcript.srt"])
    for candidate in candidates:
        if not candidate.is_file():
            continue
        if candidate.name == "store.json" or candidate == path:
            continue
        if candidate.suffix.lower() == ".json":
            try:
                raw = json.loads(candidate.read_text(encoding="utf-8"))
            except Exception:
                continue
            rows = raw.get("segments", raw) if isinstance(raw, dict) else raw
            if not isinstance(rows, list) or (rows and "text" not in rows[0]):
                continue
        return candidate
    return None


def _transcribe_faster_whisper(
    media_path: Path, model_size: str, language: str | None
) -> TranscriptIndex:
    from faster_whisper import WhisperModel

    model = WhisperModel(model_size, device="auto", compute_type="int8")
    segments_iter, _ = model.transcribe(str(media_path), language=language)
    return TranscriptIndex(
        [
            TranscriptSegment(
                start=float(seg.start),
                end=float(seg.end),
                text=str(seg.text).strip(),
            )
            for seg in segments_iter
            if str(seg.text).strip()
        ]
    )


def _transcribe_openai_whisper(
    media_path: Path, model_size: str, language: str | None
) -> TranscriptIndex:
    import whisper

    model = whisper.load_model(model_size)
    result = model.transcribe(str(media_path), language=language)
    return TranscriptIndex(
        [
            TranscriptSegment(
                start=float(row["start"]),
                end=float(row["end"]),
                text=str(row["text"]).strip(),
            )
            for row in result.get("segments", [])
            if str(row.get("text", "")).strip()
        ]
    )


def _transcribe_whisper_cli(
    media_path: Path, model_size: str, language: str | None
) -> TranscriptIndex:
    exe = shutil.which("whisper-cli") or shutil.which("whisper")
    if not exe:
        raise RuntimeError("whisper CLI binary not found")
    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp)
        cmd = [exe, str(media_path), "--model", model_size, "--output_format", "json", "--output_dir", str(out_dir)]
        if language:
            cmd.extend(["--language", language])
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        json_files = sorted(out_dir.glob("*.json"))
        if not json_files:
            return TranscriptIndex([])
        return TranscriptIndex.from_json(json_files[0])


def transcribe_media(
    media_path: str | Path,
    *,
    backend: str = "auto",
    model_size: str = "base",
    language: str | None = None,
    use_sidecar: bool = True,
) -> TranscriptIndex:
    """Extract speech segments from ``media_path`` using sidecars or optional Whisper.

    Never raises if optional Whisper dependencies are absent when ``backend="auto"``;
    returns an empty :class:`TranscriptIndex` instead so ingest degrades gracefully.
    """
    target = Path(media_path).expanduser()
    if use_sidecar:
        sidecar = discover_transcript_sidecar(target)
        if sidecar is not None:
            return TranscriptIndex.from_file(sidecar)

    if not target.is_file() or backend == "none":
        return TranscriptIndex([])

    order = (
        ("faster-whisper", "whisper", "cli")
        if backend == "auto"
        else (backend,)
    )
    for choice in order:
        try:
            if choice == "faster-whisper":
                return _transcribe_faster_whisper(target, model_size, language)
            if choice == "whisper":
                return _transcribe_openai_whisper(target, model_size, language)
            if choice == "cli":
                return _transcribe_whisper_cli(target, model_size, language)
        except Exception:
            if backend != "auto":
                raise
            continue
    return TranscriptIndex([])


__all__ = [
    "TranscriptIndex",
    "TranscriptSegment",
    "discover_transcript_sidecar",
    "transcribe_media",
]
