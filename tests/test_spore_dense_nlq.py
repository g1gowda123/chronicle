"""Tests for Chronicle zero-JPEG dense NLQ scene indexing and Otsu temporal localization."""

from __future__ import annotations

import numpy as np

from chronicle.perception.capsules import CapsuleStore, SceneCapsule
from chronicle.perception.config import EmbedderConfig, PerceptionConfig
from chronicle.perception.spore import (
    SporeConfig,
    SporePerceiver,
    SporeQueryEngine,
    TemporalMoment,
)
from chronicle.perception.spore_utils import causal_z_curve, temporal_nms_indices, visual_otsu_span
from tests.test_spore_retrieval import _StubEmbedder


def test_dense_nlq_presets_keep_expected_specs() -> None:
    emb_b16 = EmbedderConfig.pe_core_b16()
    emb_l14 = EmbedderConfig.pe_core_l14()
    pcfg = PerceptionConfig.dense_nlq()
    scfg = SporeConfig.dense_nlq(target_frames=400)

    assert emb_b16.model == "PE-Core-B-16"
    assert emb_b16.pretrained == "meta"
    assert emb_b16.dimension == 1024
    assert emb_l14.model == "PE-Core-L-14-336"
    assert emb_l14.pretrained == "meta"
    assert emb_l14.dimension == 1024
    assert pcfg.embedder.model == "PE-Core-L-14-336"
    assert scfg.dense_scene_only is True
    assert scfg.dense_scene_frames == 400
    assert scfg.store_context is False
    assert scfg.use_hands is False
    assert scfg.otsu_local_window_s == 30.0
    assert scfg.otsu_max_half_s == 18.0

    # Regression check: existing defaults remain strictly untouched (opt-in dense_nlq).
    def_pcfg = PerceptionConfig()
    def_scfg = SporeConfig()
    assert def_pcfg.embedder.model == "ViT-B-32"
    assert def_pcfg.embedder.dimension == 512
    assert def_scfg.dense_scene_only is False
    assert def_scfg.use_hands is True
    assert def_scfg.store_context is True


def test_dense_scene_ingest_and_localize_moments_without_jpegs() -> None:
    embedder = _StubEmbedder()
    # 20 frames across ~20s at 1 fps override; frames 8..12 contain strong red signal ("cup").
    frames: list[np.ndarray] = []
    for idx in range(20):
        frame = np.zeros((32, 48, 3), dtype=np.uint8)
        if 8 <= idx <= 12:
            frame[:, :, 2] = 240  # red
        else:
            frame[:, :, 0] = 200  # blue background
        frames.append(frame)

    cfg = SporeConfig.dense_nlq(target_frames=20)
    perceiver = SporePerceiver(cfg, PerceptionConfig(), embedder=embedder)  # type: ignore[arg-type]
    store = perceiver.ingest(frames, fps_override=1.0)
    perceiver.close()

    assert len(store.scenes) == 20
    assert len(store.contexts) == 0
    assert len(store.capsules) == 0
    assert all(scene.image is None and scene.embedding is not None for scene in store.scenes)

    engine = SporeQueryEngine(store, cfg, PerceptionConfig(), embedder=embedder)  # type: ignore[arg-type]
    moments = engine.localize_moments("Where did I put the red cup?", top_k=3)
    assert len(moments) >= 1
    assert isinstance(moments[0], TemporalMoment)
    assert 8.0 <= moments[0].peak <= 12.0
    assert moments[0].start < moments[0].peak < moments[0].end
    assert moments[0].reasons == ("dense_scene_z", "vis_otsu")


def test_localize_moments_matches_direct_otsu_utils_and_respects_max_timestamp() -> None:
    embedder = _StubEmbedder()
    store = CapsuleStore()
    rng = np.random.default_rng(7)
    base_bg = np.array([0.0, 0.2, 0.9, 0.1], dtype=np.float32)
    target_v = np.array([0.95, 0.1, 0.0, 0.1], dtype=np.float32)
    embs = []
    for i in range(40):
        vec = target_v.copy() if 14 <= i <= 18 else (base_bg + 0.02 * rng.normal(size=4).astype(np.float32))
        vec /= float(np.linalg.norm(vec))
        embs.append(vec)
        store.add_scene(SceneCapsule(timestamp=float(i * 2.0), frame_index=i, score=0.0, embedding=vec))

    cfg = SporeConfig.dense_nlq()
    engine = SporeQueryEngine(store, cfg, PerceptionConfig(), embedder=embedder)  # type: ignore[arg-type]
    moments = engine.localize_moments("red cup", top_k=5)
    assert moments
    mat = np.stack(embs)
    ts = [float(i * 2.0) for i in range(40)]
    qvec = embedder.embed_text("red cup")
    assert qvec is not None
    z = causal_z_curve(mat, qvec, [qvec])
    idxs = temporal_nms_indices(z, ts, 5, min_gap_s=max(0.75, min(6.0, 78.0 / 70.0)))
    expected_s, expected_e = visual_otsu_span(mat, ts, ts[idxs[0]], min_half_s=2.0, max_half_s=18.0, local_window_s=30.0)
    assert abs(moments[0].start - expected_s) < 1e-5
    assert abs(moments[0].end - expected_e) < 1e-5

    early = engine.localize_moments("red cup", top_k=3, max_timestamp=10.0)
    assert all(m.peak <= 10.0 for m in early)


def test_spore_cli_dense_ingest_and_localize_roundtrip(tmp_path, capsys) -> None:
    import json

    import cv2

    from chronicle.perception.spore_cli import main as spore_main

    video_path = tmp_path / "dense_demo.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, 2.0, (48, 32))
    assert writer.isOpened()
    for idx in range(16):
        frame = np.zeros((32, 48, 3), dtype=np.uint8)
        if 6 <= idx <= 9:
            frame[:, :, 2] = 230  # red moment
        else:
            frame[:, :, 0] = 200
        writer.write(frame)
    writer.release()

    store_path = tmp_path / "dense_store" / "store.json"
    rc = spore_main(
        [
            "ingest",
            str(video_path),
            "--dense",
            "--target-frames",
            "16",
            "--embedder",
            "color",
            "--out",
            str(store_path),
        ]
    )
    assert rc == 0
    ingest_out = json.loads(capsys.readouterr().out)
    assert ingest_out["scenes"] == 16
    assert ingest_out["contexts"] == 0
    assert ingest_out["capsules"] == 0

    rc2 = spore_main(
        [
            "localize",
            str(store_path),
            "red cup",
            "--top-k",
            "2",
            "--embedder",
            "color",
        ]
    )
    assert rc2 == 0
    loc_out = json.loads(capsys.readouterr().out)
    assert loc_out["query"] == "red cup"
    assert len(loc_out["moments"]) >= 1
    m0 = loc_out["moments"][0]
    assert m0["start"] <= m0["peak"] <= m0["end"]
    assert m0["reasons"] == ["dense_scene_z", "vis_otsu"]
