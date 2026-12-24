"""Model-free tests for NLQ retrieval baselines (AKS, NMS, cluster bootstrap)."""

from __future__ import annotations

import numpy as np

from scripts.eval_nlq_baselines import (
    aks_select_indices,
    cluster_bootstrap_delta,
    nms_select_indices,
)


def test_aks_select_indices_returns_exact_k_unique_ordered() -> None:
    scores = np.array([0.1, 0.95, 0.92, 0.15, 0.2, 0.85, 0.12, 0.18, 0.7, 0.05], dtype=np.float32)
    picked = aks_select_indices(scores, top_k=5)
    assert len(picked) == 5
    assert len(set(picked)) == 5
    assert picked[0] == 1  # highest score first


def test_aks_select_indices_covers_flat_distribution() -> None:
    scores = np.linspace(0.0, 0.1, 32, dtype=np.float32)
    picked = aks_select_indices(scores, top_k=4)
    assert len(picked) == 4
    assert len(set(picked)) == 4
    # Flat ramp forces splits, spreading picks across segments rather than taking [31,30,29,28]
    assert min(picked) < 28


def test_nms_select_indices_enforces_gap_and_backfills() -> None:
    scores = np.array([0.9, 0.85, 0.8, 0.7], dtype=np.float32)
    timestamps = [10.0, 11.0, 25.0, 26.0]
    picked = nms_select_indices(scores, timestamps, top_k=3, min_gap_s=5.0)
    # First picks idx 0 (10.0), skips idx 1 (11.0), picks idx 2 (25.0), then backfills idx 1
    assert picked == [0, 2, 1]


def test_cluster_bootstrap_delta_deterministic() -> None:
    rows = [
        {"clip_uid": "c1", "methods": {"a": {"any_hit": True}, "b": {"any_hit": False}}},
        {"clip_uid": "c1", "methods": {"a": {"any_hit": True}, "b": {"any_hit": True}}},
        {"clip_uid": "c2", "methods": {"a": {"any_hit": True}, "b": {"any_hit": False}}},
        {"clip_uid": "c3", "methods": {"a": {"any_hit": False}, "b": {"any_hit": False}}},
    ]
    res = cluster_bootstrap_delta(rows, "a", "b", "any_hit", B=200, seed=42)
    assert res["delta"] == 0.5
    assert res["disc"] == "2/0"
    assert res["ci95"][0] <= res["delta"] <= res["ci95"][1]


def test_openclip_embedder_updates_dimension_from_visual_output_dim(monkeypatch) -> None:
    import sys
    import types

    from chronicle.perception.config import EmbedderConfig
    from chronicle.perception.embedder import OpenClipEmbedder

    class _DummyVisual:
        output_dim = 1024

    class _DummyModel:
        visual = _DummyVisual()

        def eval(self) -> None:
            return None

    fake_open_clip = types.SimpleNamespace(
        create_model_and_transforms=lambda *a, **kw: (_DummyModel(), None, object()),
        get_tokenizer=lambda *a, **kw: (lambda texts: texts),
        get_model_config=lambda *a, **kw: {"embed_dim": 1024},
    )
    fake_torch = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False))
    monkeypatch.setitem(sys.modules, "open_clip", fake_open_clip)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    embedder = OpenClipEmbedder(EmbedderConfig(model="PE-Core-B-16", pretrained="meta"), device="cpu")
    assert embedder.dimension == 512
    embedder.load()
    assert embedder.dimension == 1024


def test_visual_continuity_and_otsu_bound_coherent_segment() -> None:
    from scripts.eval_nlq_vlm_reader_ablation import _visual_continuity_span, _visual_otsu_span

    # 12 frames at 2s intervals: event frames [3..6] (t=6..12s) point along axis 0, background along axis 1
    ts = [float(i * 2) for i in range(12)]
    embs = np.zeros((12, 4), dtype=np.float32)
    for i in range(12):
        if 3 <= i <= 6:
            embs[i] = [1.0, 0.0, 0.0, 0.0]
        else:
            embs[i] = [0.0, 1.0, 0.0, 0.0]
    a_f, b_f = _visual_continuity_span(embs, ts, 8.0, min_half_s=1.0, max_half_s=18.0)
    a_o, b_o = _visual_otsu_span(embs, ts, 8.0, min_half_s=1.0, max_half_s=18.0)
    assert (a_f, b_f) == (6.0, 12.0)
    assert (a_o, b_o) == (6.0, 12.0)

