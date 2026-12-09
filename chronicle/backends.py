"""Modular memory backend contract and registry for Chronicle.

Each backend implements the small :class:`MemoryBackend` protocol so new
perception/retrieval engines (such as SPORE) can plug into Chronicle's CLI,
exporters, and UI without modifying the core runtime.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import importlib.util
import sqlite3
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable


@dataclass(frozen=True, slots=True)
class EvidenceRef:
    """Portable evidence item returned by any Chronicle memory backend."""

    timestamp: float | None = None
    source: str = ""
    label: str = ""
    bbox: tuple[float, float, float, float] | None = None
    score: float | None = None
    caption: str = ""
    image_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "timestamp": round(float(self.timestamp), 3) if self.timestamp is not None else None,
            "source": self.source,
        }
        if self.label:
            payload["label"] = self.label
        if self.bbox is not None:
            payload["bbox"] = [round(float(v), 2) for v in self.bbox]
        if self.score is not None:
            payload["score"] = round(float(self.score), 4)
        if self.caption:
            payload["caption"] = self.caption
        if self.image_path:
            payload["image_path"] = self.image_path
        return payload


@dataclass(frozen=True, slots=True)
class BackendAnswer:
    """Normalised query response shared across all memory backends."""

    question: str
    answer: str
    confidence: float = 0.0
    method: str = "unknown"
    citations: tuple[dict[str, Any], ...] = ()
    evidence: tuple[EvidenceRef, ...] = ()
    abstained: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "answer": self.answer,
            "confidence": round(float(self.confidence), 4),
            "method": self.method,
            "citations": list(self.citations),
            "evidence": [item.to_dict() for item in self.evidence],
            "abstained": self.abstained,
            "metadata": dict(self.metadata),
        }


@runtime_checkable
class MemoryBackend(Protocol):
    """Minimal Unix-style interface for pluggable episodic memory engines."""

    name: str

    def ingest(self, source: str | Path, **kwargs: Any) -> dict[str, Any]:
        """Ingest a video or source into the backend's memory store."""

    def ask(self, question: str, **kwargs: Any) -> BackendAnswer:
        """Answer a natural-language question with grounded citations."""

    def retrieve(self, query: str, *, top_k: int = 5, **kwargs: Any) -> list[EvidenceRef]:
        """Retrieve relevant evidence references without requiring an LLM."""

    def export_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable summary of the memory store."""

    def close(self) -> None:
        """Release any open file handles or model resources."""


BackendFactory = Callable[..., MemoryBackend]
_REGISTRY: dict[str, BackendFactory] = {}


def register_backend(name: str, factory: BackendFactory, *, replace: bool = True) -> None:
    """Register a named :class:`MemoryBackend` factory."""

    key = name.strip().lower()
    if not key:
        raise ValueError("backend name must not be empty")
    if not replace and key in _REGISTRY:
        raise ValueError(f"backend already registered: {key!r}")
    _REGISTRY[key] = factory


def unregister_backend(name: str) -> bool:
    """Remove a registered backend factory if present."""

    return _REGISTRY.pop(name.strip().lower(), None) is not None


def _discover_entry_points() -> dict[str, BackendFactory]:
    discovered: dict[str, BackendFactory] = {}
    try:
        eps = importlib.metadata.entry_points(group="chronicle.backends")
    except Exception:
        return discovered
    for ep in eps:
        key = ep.name.strip().lower()
        if key and key not in _REGISTRY:
            discovered[key] = ep.load()
    return discovered


def list_backends() -> list[str]:
    """Return sorted registered and entry-point backend names."""

    names = set(_REGISTRY)
    names.update(_discover_entry_points())
    return sorted(names)


def _find_spec_safe(module_name: str) -> bool:
    try:
        return importlib.util.find_spec(module_name) is not None
    except Exception:
        return False


def backend_available(name: str) -> bool:
    """Check whether a backend is registered and its runtime module can load."""

    key = name.strip().lower()
    if key == "spore":
        return (
            _find_spec_safe("chronicle.perception.spore")
            or _find_spec_safe("spore_perception")
            or key in _discover_entry_points()
        )
    if key in _REGISTRY:
        return True
    return key in _discover_entry_points()


def get_backend_factory(name: str) -> BackendFactory:
    """Look up a backend factory by name (including Python entry points)."""

    key = name.strip().lower()
    if key in _REGISTRY:
        return _REGISTRY[key]
    discovered = _discover_entry_points()
    if key in discovered:
        _REGISTRY[key] = discovered[key]
        return discovered[key]
    known = ", ".join(sorted(set(_REGISTRY) | set(discovered))) or "none"
    raise KeyError(f"unknown memory backend {name!r} (available: {known})")


def resolve_backend_name(target: str | Path | None = None, requested: str = "auto") -> str:
    """Infer the right backend from ``requested`` or an existing target artifact."""

    choice = (requested or "auto").strip().lower()
    if choice != "auto":
        return choice
    if target is None:
        return "chronicle"
    path = Path(target).expanduser()
    if path.suffix.lower() == ".json" or (path.is_dir() and (path / "store.json").is_file()):
        return "spore"
    if path.is_file() and path.suffix.lower() in {".db", ".sqlite", ".sqlite3"}:
        if _is_vfm_sqlite(path):
            return "vfm"
    return "chronicle"


def _is_vfm_sqlite(path: Path) -> bool:
    try:
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    except sqlite3.Error:
        return False
    try:
        tables = {
            row[0]
            for row in con.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        return bool({"event_pack", "captions_blob", "caption_ledger", "qa_cache"} & tables)
    except sqlite3.Error:
        return False
    finally:
        con.close()


def open_backend(
    name: str = "auto",
    target: str | Path | None = None,
    **kwargs: Any,
) -> MemoryBackend:
    """Instantiate a :class:`MemoryBackend` for ``target``."""

    resolved = resolve_backend_name(target, requested=name)
    factory = get_backend_factory(resolved)
    return factory(target, **kwargs)


def _evidence_from_citation(raw: Any) -> EvidenceRef:
    if isinstance(raw, EvidenceRef):
        return raw
    if isinstance(raw, dict):
        ts = raw.get("timestamp", raw.get("t"))
        bbox_raw = raw.get("bbox")
        bbox = (
            (float(bbox_raw[0]), float(bbox_raw[1]), float(bbox_raw[2]), float(bbox_raw[3]))
            if isinstance(bbox_raw, Sequence) and len(bbox_raw) == 4
            else None
        )
        return EvidenceRef(
            timestamp=float(ts) if ts is not None else None,
            source=str(raw.get("source") or raw.get("kind") or ""),
            label=str(raw.get("label") or raw.get("entity") or raw.get("subject") or ""),
            bbox=bbox,
            score=float(raw["confidence"]) if raw.get("confidence") is not None else None,
            caption=str(raw.get("caption") or raw.get("text") or ""),
            image_path=raw.get("image_path") or raw.get("file"),
        )
    return EvidenceRef(caption=str(raw))


class ChronicleBackend:
    """Adapter exposing :class:`chronicle.integration.ChronicleRuntime` as a MemoryBackend."""

    name = "chronicle"

    def __init__(self, target: str | Path | None = None, **kwargs: Any) -> None:
        from chronicle.integration import ChronicleRuntime

        if target is None:
            raise ValueError("ChronicleBackend requires a SQLite database path")
        self._db_path = Path(target).expanduser()
        self._runtime = ChronicleRuntime(self._db_path, **kwargs)

    def ingest(self, source: str | Path, **kwargs: Any) -> dict[str, Any]:
        summary = self._runtime.ingest_video(
            source,
            max_frames=kwargs.get("max_frames"),
            fps_override=kwargs.get("fps_override"),
        )
        return summary.as_dict()

    def ask(self, question: str, **kwargs: Any) -> BackendAnswer:
        raw = self._runtime.ask(question).to_dict()
        citations = tuple(raw.get("citations") or ())
        evidence = tuple(_evidence_from_citation(c) for c in citations)
        return BackendAnswer(
            question=question,
            answer=str(raw.get("answer", "")),
            confidence=float(raw.get("confidence", 0.0) or 0.0),
            method=str(raw.get("method", "chronicle")),
            citations=citations,
            evidence=evidence,
            abstained="don't have" in str(raw.get("answer", "")).lower(),
            metadata={k: v for k, v in raw.items() if k not in {"question", "answer", "confidence", "method", "citations"}},
        )

    def retrieve(self, query: str, *, top_k: int = 5, **kwargs: Any) -> list[EvidenceRef]:
        answer = self.ask(query, **kwargs)
        return list(answer.evidence[: max(0, top_k)])

    def export_dict(self) -> dict[str, Any]:
        return self._runtime.snapshot()

    def close(self) -> None:
        self._runtime.close()


class VfmBackend:
    """Adapter exposing ``chronicle.vfm`` SQLite vaults without CV/UI dependencies."""

    name = "vfm"

    def __init__(self, target: str | Path | None = None, *, read_only: bool = True, **_: Any) -> None:
        if target is None:
            raise ValueError("VfmBackend requires a vault SQLite path")
        self._path = Path(target).expanduser()
        self._read_only = read_only
        self._con: sqlite3.Connection | None = None

    def _connect(self) -> sqlite3.Connection:
        if self._con is None:
            if not self._path.is_file():
                raise FileNotFoundError(f"VFM vault not found: {self._path}")
            if self._read_only:
                self._con = sqlite3.connect(f"file:{self._path}?mode=ro", uri=True)
            else:
                self._con = sqlite3.connect(self._path)
            self._con.row_factory = sqlite3.Row
        return self._con

    def ingest(self, source: str | Path, **kwargs: Any) -> dict[str, Any]:
        from chronicle.vfm.compile import compile_vault
        from chronicle.vfm.config import CompileConfig

        config = kwargs.get("config")
        if config is None and "window_s" in kwargs:
            config = CompileConfig(window_s=float(kwargs["window_s"]))
        return compile_vault(
            source_db=Path(source).expanduser(),
            out_db=self._path,
            title=kwargs.get("title"),
            episode_id=kwargs.get("episode_id"),
            config=config,
        )

    def ask(self, question: str, **kwargs: Any) -> BackendAnswer:
        from chronicle.vfm.query import answer as vfm_answer
        from chronicle.vfm.query import load_store

        con = self._connect()
        store = load_store(con)
        res = vfm_answer(
            store,
            question,
            now=kwargs.get("at_time"),
            use_cache=bool(kwargs.get("use_cache", not self._read_only)),
        )
        raw = res.to_dict()
        citations = tuple(raw.get("citations") or ())
        evidence = tuple(_evidence_from_citation(e) for e in (raw.get("evidence") or citations))
        return BackendAnswer(
            question=question,
            answer=res.answer,
            confidence=float(res.confidence),
            method=res.method,
            citations=citations,
            evidence=evidence,
            abstained="don't have" in res.answer.lower() or "not in" in res.answer.lower(),
            metadata={"cached": res.cached, "elapsed_ms": res.elapsed_ms},
        )

    def retrieve(self, query: str, *, top_k: int = 5, **kwargs: Any) -> list[EvidenceRef]:
        from chronicle.vfm.query import load_store

        store = load_store(self._connect())
        tokens = {tok for tok in query.lower().split() if len(tok) > 2}
        scored: list[tuple[int, EvidenceRef]] = []
        for event in store.events:
            hay = " ".join(
                str(event.get(k, "")) for k in ("subject", "relation", "object", "zone")
            ).lower()
            overlap = sum(1 for tok in tokens if tok in hay)
            if overlap:
                scored.append((overlap, _evidence_from_citation(event)))
        scored.sort(key=lambda item: (-item[0], -(item[1].timestamp or 0.0)))
        return [ref for _, ref in scored[: max(0, top_k)]]

    def export_dict(self) -> dict[str, Any]:
        from chronicle.vfm.query import load_store, stats

        store = load_store(self._connect())
        return {
            "backend": self.name,
            "path": str(self._path),
            "stats": stats(store, self._path),
            "entities": store.entities,
            "events": store.events,
            "captions": store.captions,
        }

    def close(self) -> None:
        if self._con is not None:
            self._con.close()
            self._con = None


def _import_spore_modules() -> tuple[Any, Any]:
    for mod_name, cap_mod_name in (
        ("chronicle.perception.spore", "chronicle.perception.capsules"),
        ("spore_perception.spore", "spore_perception.capsules"),
    ):
        try:
            spore_mod = importlib.import_module(mod_name)
            cap_mod = importlib.import_module(cap_mod_name)
            return spore_mod, cap_mod
        except ImportError:
            continue
    raise RuntimeError(
        "SPORE backend is not installed in this environment. "
        "Install/merge SPORE (`chronicle.perception.spore` or `spore_perception`) to enable `--backend spore`."
    )


class SporeBackend:
    """Plugin adapter for SPORE (`SporePerceiver`, `CapsuleStore`, `SporeQueryEngine`)."""

    name = "spore"

    def __init__(self, target: str | Path | None = None, **kwargs: Any) -> None:
        self._spore_mod, self._cap_mod = _import_spore_modules()
        self._store_path: Path | None = None
        if target is not None:
            candidate = Path(target).expanduser()
            self._store_path = candidate / "store.json" if candidate.is_dir() else candidate
        self._config = kwargs.get("config") or self._spore_mod.SporeConfig()
        self._store = None
        self._engine = None
        if self._store_path is not None and self._store_path.is_file():
            self._store = self._cap_mod.CapsuleStore.load(self._store_path)

    def _ensure_engine(self) -> Any:
        if self._store is None:
            raise RuntimeError("SPORE store is empty; ingest a video or load an existing store.json first")
        if self._engine is None:
            self._engine = self._spore_mod.SporeQueryEngine(self._store, self._config)
        return self._engine

    def ingest(self, source: str | Path, **kwargs: Any) -> dict[str, Any]:
        perceiver = self._spore_mod.SporePerceiver(self._config)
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

    def ask(self, question: str, **kwargs: Any) -> BackendAnswer:
        engine = self._ensure_engine()
        ans = engine.answer(
            question,
            terms=kwargs.get("terms"),
            budget=kwargs.get("budget"),
            at_time=kwargs.get("at_time"),
        )
        raw = ans.as_dict()
        citations = tuple(ans.citations)
        evidence = tuple(_evidence_from_citation(c) for c in citations)
        best = ans.best
        conf = float(best.confidence) if best is not None else 0.0
        return BackendAnswer(
            question=question,
            answer=ans.answer,
            confidence=conf,
            method="spore",
            citations=citations,
            evidence=evidence,
            abstained=bool(ans.abstained),
            metadata={
                "detector_calls": ans.detector_calls,
                "capsules_considered": ans.capsules_considered,
                "evidence_bytes": ans.evidence_bytes,
                "elapsed_s": raw.get("elapsed_s"),
            },
        )

    def retrieve(self, query: str, *, top_k: int = 5, **kwargs: Any) -> list[EvidenceRef]:
        engine = self._ensure_engine()
        contexts = engine.retrieve_contexts(
            query,
            top_k=top_k,
            terms=kwargs.get("terms"),
            at_time=kwargs.get("at_time"),
            chronological=bool(kwargs.get("chronological", False)),
        )
        refs: list[EvidenceRef] = []
        for item in contexts:
            info = item.as_dict()
            refs.append(
                EvidenceRef(
                    timestamp=info.get("timestamp"),
                    source="spore-context",
                    score=info.get("score"),
                    caption=", ".join(info.get("reasons") or ()),
                    image_path=getattr(item.context, "image_path", None),
                )
            )
        return refs

    def export_dict(self) -> dict[str, Any]:
        if self._store is None:
            return {"backend": self.name, "store_path": str(self._store_path) if self._store_path else None}
        return {
            "backend": self.name,
            "store_path": str(self._store_path) if self._store_path else None,
            "capsules": len(getattr(self._store, "capsules", ())),
            "actions": len(getattr(self._store, "actions", ())),
            "scenes": len(getattr(self._store, "scenes", ())),
            "contexts": len(getattr(self._store, "contexts", ())),
        }

    def close(self) -> None:
        if self._engine is not None:
            self._engine.close()
            self._engine = None


register_backend("chronicle", ChronicleBackend)
register_backend("vfm", VfmBackend)
register_backend("spore", SporeBackend)


__all__ = [
    "BackendAnswer",
    "ChronicleBackend",
    "EvidenceRef",
    "MemoryBackend",
    "SporeBackend",
    "VfmBackend",
    "backend_available",
    "get_backend_factory",
    "list_backends",
    "open_backend",
    "register_backend",
    "resolve_backend_name",
    "unregister_backend",
]
