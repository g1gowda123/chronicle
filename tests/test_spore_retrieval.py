"""Tests for SPORE label-free context retrieval and visual-crop querying."""

from __future__ import annotations

import cv2
import numpy as np

from chronicle.perception.capsules import CapsuleStore, ContextFrame, SceneCapsule, SporeView
from chronicle.perception.config import PerceptionConfig
from chronicle.perception.embedder import BaseEmbedder
from chronicle.perception.spore import SporeConfig, SporeQueryEngine
from chronicle.types import BBox


class _StubEmbedder(BaseEmbedder):
    """Deterministic unit-vector embedder keyed by dominant channel / text token."""

    name = "stub"
    dimension = 4

    def embed_image(self, image: np.ndarray) -> np.ndarray:
        means = image.mean(axis=(0, 1)).astype(np.float32)  # BGR
        vec = np.array([means[2], means[1], means[0], 1.0], dtype=np.float32)  # R, G, B, bias
        return vec / max(1e-6, float(np.linalg.norm(vec)))

    def embed_text(self, text: str) -> np.ndarray | None:
        lower = text.lower()
        if "red" in lower or "cup" in lower:
            vec = np.array([1.0, 0.0, 0.0, 0.1], dtype=np.float32)
        elif "blue" in lower or "book" in lower:
            vec = np.array([0.0, 0.0, 1.0, 0.1], dtype=np.float32)
        else:
            vec = np.array([0.1, 1.0, 0.1, 0.1], dtype=np.float32)
        return vec / float(np.linalg.norm(vec))


def _encode_jpg(frame: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", frame)
    assert ok
    return buf.tobytes()


def test_retrieve_contexts_ranks_matching_capsule_with_zero_detector_calls() -> None:
    embedder = _StubEmbedder()
    store = CapsuleStore()

    red_frame = np.zeros((120, 160, 3), dtype=np.uint8)
    red_frame[20:70, 20:70, 2] = 240  # red patch
    blue_frame = np.zeros((120, 160, 3), dtype=np.uint8)
    blue_frame[30:80, 90:140, 0] = 240  # blue patch

    store.contexts.append(ContextFrame(timestamp=2.0, frame_index=8, image_jpeg=_encode_jpg(red_frame)))
    store.contexts.append(ContextFrame(timestamp=10.0, frame_index=40, image_jpeg=_encode_jpg(blue_frame)))

    red_view = SporeView(
        timestamp=2.0,
        frame_index=8,
        bbox=BBox(20, 20, 70, 70),
        score=0.9,
        embedding=embedder.embed_image(red_frame[20:70, 20:70]),
    )
    blue_view = SporeView(
        timestamp=10.0,
        frame_index=40,
        bbox=BBox(90, 30, 140, 80),
        score=0.9,
        embedding=embedder.embed_image(blue_frame[30:80, 90:140]),
    )
    store.add_capsule(2.0, red_view)
    store.add_capsule(10.0, blue_view)
    store.scenes.append(SceneCapsule(timestamp=2.0, frame_index=8, score=0.8, embedding=embedder.embed_image(red_frame)))
    store.scenes.append(SceneCapsule(timestamp=10.0, frame_index=40, score=0.8, embedding=embedder.embed_image(blue_frame)))

    engine = SporeQueryEngine(
        store,
        SporeConfig(late_binding=False),
        PerceptionConfig(),
        embedder=embedder,  # type: ignore[arg-type]
    )
    retrieved = engine.retrieve_contexts("Where is the red cup?", top_k=1)

    assert len(retrieved) == 1
    assert retrieved[0].context.frame_index == 8
    assert retrieved[0].evidence_bytes > 0
    assert engine.detector_calls == 0


def test_retrieve_contexts_chronological_and_fallback() -> None:
    store = CapsuleStore()
    blank = np.full((64, 64, 3), 128, dtype=np.uint8)
    for idx, ts in enumerate((1.0, 5.0, 9.0, 14.0)):
        store.contexts.append(ContextFrame(timestamp=ts, frame_index=idx, image_jpeg=_encode_jpg(blank)))

    engine = SporeQueryEngine(
        store,
        SporeConfig(late_binding=False),
        PerceptionConfig(),
        embedder=_StubEmbedder(),  # type: ignore[arg-type]
    )
    retrieved = engine.retrieve_contexts("What happened?", top_k=3, chronological=True)
    assert len(retrieved) == 3
    assert [item.context.timestamp for item in retrieved] == sorted(
        item.context.timestamp for item in retrieved
    )
    causal = engine.retrieve_contexts("What happened?", top_k=5, max_timestamp=6.0)
    assert causal and all(item.context.timestamp <= 6.0 for item in causal)


def test_query_visual_localises_latest_matching_crop() -> None:
    embedder = _StubEmbedder()
    store = CapsuleStore()

    early = np.zeros((160, 200, 3), dtype=np.uint8)
    early[20:70, 20:70, 2] = 240  # red object top-left at t=2s

    late = np.zeros((160, 200, 3), dtype=np.uint8)
    late[70:120, 120:170, 2] = 240  # same red object bottom-right at t=15s

    distractor = np.zeros((160, 200, 3), dtype=np.uint8)
    distractor[40:90, 60:110, 0] = 240  # blue distractor at t=8s

    store.contexts.append(ContextFrame(timestamp=2.0, frame_index=8, image_jpeg=_encode_jpg(early)))
    store.contexts.append(ContextFrame(timestamp=8.0, frame_index=32, image_jpeg=_encode_jpg(distractor)))
    store.contexts.append(ContextFrame(timestamp=15.0, frame_index=60, image_jpeg=_encode_jpg(late)))

    target_crop = late[70:120, 120:170].copy()
    store.add_capsule(
        2.0,
        SporeView(
            timestamp=2.0,
            frame_index=8,
            bbox=BBox(20, 20, 70, 70),
            score=0.8,
            embedding=embedder.embed_image(early[20:70, 20:70]),
        ),
    )
    store.add_capsule(
        15.0,
        SporeView(
            timestamp=15.0,
            frame_index=60,
            bbox=BBox(120, 70, 170, 120),
            score=0.9,
            embedding=embedder.embed_image(target_crop),
        ),
    )

    engine = SporeQueryEngine(
        store,
        SporeConfig(late_binding=False),
        PerceptionConfig(),
        embedder=embedder,  # type: ignore[arg-type]
    )
    answer = engine.query_visual(target_crop, prefer_latest=True, min_similarity=0.5)

    assert not answer.abstained
    assert answer.best is not None
    assert answer.best.provenance == "visual_clip"
    assert answer.best.timestamp == 15.0
    assert answer.best.bbox.iou(BBox(120, 70, 170, 120)) >= 0.5
    assert engine.detector_calls == 0
