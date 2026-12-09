"""Tests for modular memory backends, SPORE plugin seam, export, and Unix CLI pipes."""

from __future__ import annotations

import io
import json
import sys
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from chronicle import cli
from chronicle.backends import (
    BackendAnswer,
    EvidenceRef,
    MemoryBackend,
    backend_available,
    list_backends,
    open_backend,
    register_backend,
    resolve_backend_name,
    unregister_backend,
)
from chronicle.demo_data import demo_db_path
from chronicle.export import load_export_payload, write_markdown_vault


def test_registry_and_custom_backend_roundtrip(tmp_path: Path) -> None:
    class DummyBackend:
        name = "dummy"

        def __init__(self, target: str | Path | None = None, **_: Any) -> None:
            self.target = target

        def ingest(self, source: str | Path, **_: Any) -> dict[str, Any]:
            return {"source": str(source), "ok": True}

        def ask(self, question: str, **_: Any) -> BackendAnswer:
            return BackendAnswer(
                question=question,
                answer="dummy answer",
                confidence=0.9,
                method="dummy",
                evidence=(EvidenceRef(timestamp=1.5, source="dummy", label="cup"),),
            )

        def retrieve(self, query: str, *, top_k: int = 5, **_: Any) -> list[EvidenceRef]:
            return [EvidenceRef(timestamp=1.5, source="dummy", caption=query)][:top_k]

        def export_dict(self) -> dict[str, Any]:
            return {"backend": "dummy", "target": str(self.target)}

        def close(self) -> None:
            return None

    register_backend("dummy", DummyBackend)
    try:
        assert "dummy" in list_backends()
        assert backend_available("dummy")
        backend = open_backend("dummy", tmp_path / "x.db")
        assert isinstance(backend, MemoryBackend)
        assert backend.ingest("clip.mp4")["ok"] is True
        ans = backend.ask("where?")
        assert ans.answer == "dummy answer"
        assert backend.retrieve("cup", top_k=1)[0].caption == "cup"
        backend.close()
    finally:
        assert unregister_backend("dummy") is True


def test_resolve_backend_name_detects_spore_and_vfm(tmp_path: Path) -> None:
    spore_file = tmp_path / "store.json"
    spore_file.write_text("{}", encoding="utf-8")
    assert resolve_backend_name(spore_file) == "spore"
    assert resolve_backend_name(tmp_path) == "spore"
    assert resolve_backend_name(demo_db_path()) == "chronicle"
    assert resolve_backend_name(spore_file, requested="chronicle") == "chronicle"


def test_spore_backend_adapter_works_with_spore_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    @dataclass
    class FakeConfig:
        max_capsules: int = 300

    @dataclass
    class FakeBinding:
        confidence: float = 0.88

        def citation(self) -> dict[str, Any]:
            return {"timestamp": 4.2, "label": "cup", "confidence": 0.88, "bbox": [1, 2, 3, 4]}

    @dataclass
    class FakeAnswer:
        question: str
        answer: str = "cup on counter"
        abstained: bool = False
        bindings: list[FakeBinding] = field(default_factory=lambda: [FakeBinding()])
        detector_calls: int = 3
        capsules_considered: int = 5
        evidence_bytes: int = 2048

        @property
        def best(self) -> FakeBinding | None:
            return self.bindings[0] if self.bindings else None

        @property
        def citations(self) -> list[dict[str, Any]]:
            return [b.citation() for b in self.bindings]

        def as_dict(self) -> dict[str, Any]:
            return {"elapsed_s": 0.05}

    @dataclass
    class FakeRetrieved:
        score: float = 0.77
        context: Any = field(default_factory=lambda: types.SimpleNamespace(image_path="ctx_0.jpg"))

        def as_dict(self) -> dict[str, Any]:
            return {"timestamp": 4.2, "score": self.score, "reasons": ["contact"]}

    class FakeStore:
        capsules = [{"capsule_id": "c1"}]
        actions = [{"start_time": 4.0, "capsule_id": "c1"}]
        scenes = []
        contexts = [{"timestamp": 4.2}]

        @classmethod
        def load(cls, path: Path) -> FakeStore:
            assert path.is_file()
            return cls()

        def save(self, path: Path, **_: Any) -> None:
            path.write_text(json.dumps({"capsules": self.capsules, "actions": self.actions}), encoding="utf-8")

    class FakePerceiver:
        def __init__(self, _cfg: Any) -> None:
            pass

        def ingest(self, _source: str, **_: Any) -> FakeStore:
            return FakeStore()

        def close(self) -> None:
            pass

    class FakeEngine:
        def __init__(self, _store: Any, _cfg: Any) -> None:
            pass

        def answer(self, question: str, **_: Any) -> FakeAnswer:
            return FakeAnswer(question=question)

        def retrieve_contexts(self, _query: str, **_: Any) -> list[FakeRetrieved]:
            return [FakeRetrieved()]

        def close(self) -> None:
            pass

    fake_spore = types.ModuleType("chronicle.perception.spore")
    fake_spore.SporeConfig = FakeConfig
    fake_spore.SporePerceiver = FakePerceiver
    fake_spore.SporeQueryEngine = FakeEngine
    fake_caps = types.ModuleType("chronicle.perception.capsules")
    fake_caps.CapsuleStore = FakeStore

    monkeypatch.setitem(sys.modules, "chronicle.perception.spore", fake_spore)
    monkeypatch.setitem(sys.modules, "chronicle.perception.capsules", fake_caps)

    store_path = tmp_path / "spore" / "store.json"
    backend = open_backend("spore", store_path)
    summary = backend.ingest("clip.mp4")
    assert summary["capsules"] == 1
    assert store_path.is_file()

    ans = backend.ask("where is my cup?")
    assert ans.method == "spore"
    assert ans.answer == "cup on counter"
    assert ans.abstained is False
    assert ans.evidence[0].timestamp == 4.2

    refs = backend.retrieve("cup", top_k=3)
    assert len(refs) == 1
    assert refs[0].image_path == "ctx_0.jpg"
    backend.close()


def test_vfm_backend_and_exports(tmp_path: Path) -> None:
    from chronicle.vfm.compile import compile_vault

    vault_path = tmp_path / "vault.db"
    compile_vault(source_db=demo_db_path(), out_db=vault_path)
    assert resolve_backend_name(vault_path) == "vfm"

    backend = open_backend("auto", vault_path)
    try:
        ans = backend.ask("where is my cup?")
        assert "kitchen" in ans.answer.lower()
        assert backend.export_dict()["backend"] == "vfm"
    finally:
        backend.close()

    payload = load_export_payload(demo_db_path())
    assert payload["backend"] == "chronicle"
    assert payload["entities"]

    obsidian_dir = tmp_path / "obsidian"
    res = write_markdown_vault(payload, obsidian_dir, wikilinks=True)
    assert res["files"] >= 3
    index_text = (obsidian_dir / "index.md").read_text(encoding="utf-8")
    assert "[[" in index_text
    assert (obsidian_dir / "timeline.md").is_file()


def test_cli_backends_export_and_stdin_pipe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["backends", "--json"]) == 0
    backends = json.loads(capsys.readouterr().out)
    assert {item["name"] for item in backends} >= {"chronicle", "vfm", "spore"}

    out_dir = tmp_path / "md_vault"
    assert cli.main(["export", "--format", "obsidian", "--out", str(out_dir)]) == 0
    export_summary = json.loads(capsys.readouterr().out)
    assert export_summary["format"] == "obsidian"
    assert (out_dir / "index.md").is_file()

    monkeypatch.setattr(sys, "stdin", io.StringIO("where is my cup?\n\nwhere are my keys?\n"))
    assert cli.main(["ask", "-", "--llm", "template"]) == 0
    lines = [json.loads(line) for line in capsys.readouterr().out.strip().splitlines()]
    assert len(lines) == 2
    assert "kitchen counter" in lines[0]["answer"]
    assert "dining table" in lines[1]["answer"]
