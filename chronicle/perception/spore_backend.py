"""Plugin adapter exposing SPORE through Chronicle's ``MemoryBackend`` contract."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from chronicle.perception.capsules import CapsuleStore
from chronicle.perception.config import PerceptionConfig
from chronicle.perception.spore_engine import SporeQueryEngine
from chronicle.perception.spore_models import SporeConfig
from chronicle.perception.spore_perceiver import SporePerceiver


@dataclass(frozen=True, slots=True)
class SporeBackendAnswer:
    """Normalised answer returned by :class:`SporeBackend`."""

    question: str
    answer: str
    confidence: float = 0.0
    method: str = "spore"
    citations: tuple[dict[str, Any], ...] = ()
    evidence: tuple[dict[str, Any], ...] = ()
    abstained: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "answer": self.answer,
            "confidence": round(float(self.confidence), 4),
            "method": self.method,
            "citations": list(self.citations),
            "evidence": list(self.evidence),
            "abstained": self.abstained,
            "metadata": dict(self.metadata),
        }


class SporeBackend:
    """MemoryBackend-compatible wrapper around :class:`SporePerceiver` & :class:`SporeQueryEngine`."""

    name = "spore"

    def __init__(self, target: str | Path | None = None, **kwargs: Any) -> None:
        self._store_path: Path | None = None
        if target is not None:
            candidate = Path(target).expanduser()
            self._store_path = candidate / "store.json" if candidate.is_dir() else candidate
        self._config = kwargs.get("config") or SporeConfig()
        self._perception = kwargs.get("perception") or PerceptionConfig()
        self._store: CapsuleStore | None = None
        self._engine: SporeQueryEngine | None = None
        if self._store_path is not None and self._store_path.is_file():
            self._store = CapsuleStore.load(self._store_path)

    def _ensure_engine(self) -> SporeQueryEngine:
        if self._store is None:
            raise RuntimeError("SPORE store is empty; ingest a video or load a store.json first")
        if self._engine is None:
            self._engine = SporeQueryEngine(self._store, self._config, self._perception)
        return self._engine

    def ingest(self, source: str | Path, **kwargs: Any) -> dict[str, Any]:
        perceiver = SporePerceiver(self._config, self._perception)
        try:
            self._store = perceiver.ingest(str(source), max_frames=kwargs.get("max_frames"))
        finally:
            perceiver.close()
        self._engine = None
        if self._store_path is not None:
            self._store_path.parent.mkdir(parents=True, exist_ok=True)
            self._store.save(
                self._store_path,
                split=bool(kwargs.get("split", True)),
                include_view_images=False,
                include_scene_images=False,
            )
        return self.export_dict()

    def ask(self, question: str, **kwargs: Any) -> SporeBackendAnswer:
        engine = self._ensure_engine()
        ans = engine.answer(
            question,
            terms=kwargs.get("terms"),
            budget=kwargs.get("budget"),
            at_time=kwargs.get("at_time"),
        )
        best = ans.best
        conf = float(best.confidence) if best is not None else 0.0
        return SporeBackendAnswer(
            question=question,
            answer=ans.answer,
            confidence=conf,
            method="spore",
            citations=tuple(ans.citations),
            evidence=tuple(ans.citations),
            abstained=bool(ans.abstained),
            metadata={
                "detector_calls": ans.detector_calls,
                "capsules_considered": ans.capsules_considered,
                "evidence_bytes": ans.evidence_bytes,
                "elapsed_s": round(float(ans.elapsed_s), 3),
            },
        )

    def retrieve(self, query: str, *, top_k: int = 5, **kwargs: Any) -> list[dict[str, Any]]:
        engine = self._ensure_engine()
        contexts = engine.retrieve_contexts(
            query,
            top_k=top_k,
            terms=kwargs.get("terms"),
            at_time=kwargs.get("at_time"),
            chronological=bool(kwargs.get("chronological", False)),
        )
        return [item.as_dict() for item in contexts]

    def export_dict(self) -> dict[str, Any]:
        if self._store is None:
            return {"backend": self.name, "store_path": str(self._store_path) if self._store_path else None}
        return {
            "backend": self.name,
            "store_path": str(self._store_path) if self._store_path else None,
            "capsules": len(self._store.capsules),
            "actions": len(self._store.actions),
            "scenes": len(self._store.scenes),
            "contexts": len(self._store.contexts),
        }

    def close(self) -> None:
        if self._engine is not None:
            self._engine.close()
            self._engine = None


__all__ = ["SporeBackend", "SporeBackendAnswer"]
