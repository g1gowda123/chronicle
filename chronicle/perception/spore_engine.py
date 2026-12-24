"""Query routing, late-binding recognition, and retrieval (:class:`SporeQueryEngine`)."""

from __future__ import annotations

import logging
import math
import re
import sys
import time
from collections.abc import Sequence
from typing import Any

import cv2
import numpy as np

from chronicle.perception.capsules import (
    CapsuleStore,
    ContextFrame,
    ObjectCapsule,
    SceneCapsule,
    SporeView,
    _cosine,
)
from chronicle.perception.config import PerceptionConfig
from chronicle.perception.detector import BaseDetector
from chronicle.perception.detector import build_detector as _default_build_detector
from chronicle.perception.embedder import EmbeddingService
from chronicle.perception.embedder import build_embedder as _default_build_embedder
from chronicle.perception.spore_models import (
    _COLOUR_RANGES,
    _SUPPORT_ALIASES,
    Binding,
    RetrievedContext,
    SporeAnswer,
    SporeConfig,
    StateQuery,
    TemporalMoment,
    _DetectionTrack,
)
from chronicle.perception.spore_parsing import (
    _binding_matches_relation,
    _binding_matches_support,
    _canonical_support,
    _dominant_support,
    _label_matches,
    _query_synonyms,
    _support_aliases,
    _term_variants,
    extract_relation_qualifier,
    extract_state_query,
    extract_support_qualifier,
    extract_terms,
)
from chronicle.perception.spore_utils import (
    _descriptor_similarity,
    _hsv_descriptor,
    causal_z_curve,
    temporal_nms_indices,
    view_iou_simple,
    visual_otsu_span,
)
from chronicle.perception.surfaces import SurfaceSegmenter
from chronicle.types import BBox, Detection

LOGGER = logging.getLogger(__name__)


def build_detector(config: PerceptionConfig) -> BaseDetector:
    facade = sys.modules.get("chronicle.perception.spore")
    fn = getattr(facade, "build_detector", None) if facade is not None else None
    return fn(config) if callable(fn) and fn is not build_detector else _default_build_detector(config)


def build_embedder(config: PerceptionConfig) -> EmbeddingService:
    facade = sys.modules.get("chronicle.perception.spore")
    fn = getattr(facade, "build_embedder", None) if facade is not None else None
    return fn(config) if callable(fn) and fn is not build_embedder else _default_build_embedder(config)


# ---------------------------------------------------------------------------
# Query engine
# ---------------------------------------------------------------------------


class SporeQueryEngine:
    """Route questions to capsules and bind labels only where needed."""

    def __init__(
        self,
        store: CapsuleStore,
        config: SporeConfig | None = None,
        perception: PerceptionConfig | None = None,
        *,
        embedder: EmbeddingService | None = None,
        detector: BaseDetector | None = None,
        source: str | None = None,
    ) -> None:
        self.store = store
        self.config = config or SporeConfig()
        self.perception = perception or PerceptionConfig()
        self._embedder = embedder
        self._detector = detector
        self.source = source
        self._owns_embedder = embedder is None
        self._owns_detector = detector is None
        self._surface: SurfaceSegmenter | None = None
        self._fixed_verifier: Any = None
        self._visual_matcher: Any = None
        self._text_cache: dict[str, np.ndarray | None] = {}
        self._detection_cache: dict[tuple[Any, tuple[str, ...]], list[Detection]] = {}
        self._prefetch: dict[tuple[Any, tuple[str, ...]], list[Detection]] = {}
        self.detection_cache_hits = 0
        self.detector_calls = 0

    def close(self) -> None:
        if self._owns_embedder and self._embedder is not None:
            self._embedder.close()
        if self._owns_detector and self._detector is not None:
            self._detector.close()
        if self._surface is not None:
            self._surface.close()
        if self._visual_matcher is not None:
            self._visual_matcher.close()

    def __enter__(self) -> SporeQueryEngine:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _ensure_backends(self) -> None:
        if self._embedder is None:
            self._embedder = build_embedder(self.perception)
        if self._detector is None and self.config.late_binding:
            self._detector = build_detector(self.perception)

    def prefetch(self, vocabulary: Sequence[str]) -> int:
        """Run one detector pass per retained context for a shared vocabulary.

        A batch of questions usually shares support labels and often overlaps
        object terms.  Detecting the union once per keyframe lets every later
        question filter cached detections instead of paying one call per
        question and keyframe.  Returns the number of detector calls spent.
        """
        if not self.config.detect_cache or not self.store.contexts:
            return 0
        if self._detector is None:
            if not self.config.late_binding:
                return 0
            self._detector = build_detector(self.perception)
        labels = tuple(
            dict.fromkeys(
                str(label).strip().lower()
                for label in vocabulary
                if str(label).strip()
            )
        )
        if not labels:
            return 0
        self._detector.set_vocabulary(list(labels))
        self._prefetch.clear()
        calls = 0
        for context in self.store.contexts:
            frame = context.image()
            if frame is None:
                continue
            detections = self._detector.detect(
                frame,
                frame_index=context.frame_index,
                timestamp=context.timestamp,
            )
            self._prefetch[(context.frame_index, labels)] = detections
            self.detector_calls += 1
            calls += 1
        return calls

    def _detect_cached(
        self,
        frame: np.ndarray,
        vocabulary: Sequence[str],
        *,
        frame_index: int,
        timestamp: float,
        cache_tag: Any | None = None,
        confidence: float | None = None,
    ) -> list[Detection]:
        """Detect with a bounded cache over immutable keyframes.

        Repeated questions about the same moment (for example a location, a
        colour and an activity question at one timestamp) otherwise re-run the
        same detector pass.  Cache keys include the exact prompt set and
        confidence floor because either change is a different computation.
        """
        assert self._detector is not None

        def run_detector() -> list[Detection]:
            if confidence is None or getattr(self._detector, "config", None) is None:
                return self._detector.detect(
                    frame, frame_index=frame_index, timestamp=timestamp
                )
            detector_config = self._detector.config
            previous = detector_config.confidence
            detector_config.confidence = float(confidence)
            try:
                return self._detector.detect(
                    frame, frame_index=frame_index, timestamp=timestamp
                )
            finally:
                detector_config.confidence = previous

        if not self.config.detect_cache:
            self._detector.set_vocabulary(list(vocabulary))
            self.detector_calls += 1
            return run_detector()
        tag = frame_index if cache_tag is None else cache_tag
        key = (tag, tuple(vocabulary), confidence)
        cached = self._detection_cache.get(key)
        if cached is not None:
            self.detection_cache_hits += 1
            self._detection_cache[key] = self._detection_cache.pop(key)
            return cached
        if tag == frame_index and confidence is None:
            requested = {str(label).strip().lower() for label in vocabulary}
            for (index, prefetched_labels), detections in self._prefetch.items():
                if index != frame_index:
                    continue
                if requested.issubset(prefetched_labels):
                    self.detection_cache_hits += 1
                    return [
                        detection
                        for detection in detections
                        if any(
                            _label_matches(detection.label, term)
                            for term in vocabulary
                        )
                    ]
        self._detector.set_vocabulary(list(vocabulary))
        detections = run_detector()
        self.detector_calls += 1
        self._detection_cache[key] = detections
        while len(self._detection_cache) > max(1, self.config.detect_cache_entries):
            del self._detection_cache[next(iter(self._detection_cache))]
        return detections

    # -- routing -----------------------------------------------------------

    def _embed_text(self, text: str) -> np.ndarray | None:
        if text in self._text_cache:
            return self._text_cache[text]
        self._ensure_backends()
        assert self._embedder is not None
        vector = self._embedder.embed_text(text)
        self._text_cache[text] = vector
        return vector

    def _scene_text_vector(self, term: str) -> np.ndarray | None:
        """Average generic prompt variants for detector-free scene recall.

        CLIP text scores depend strongly on the prompt frame.  The ensemble
        costs one cached text encode per variant and no image work, so it is
        cheap relative to the scene scan itself.
        """
        vectors: list[np.ndarray] = []
        for template in self.config.scene_prompt_templates:
            try:
                text = template.format(term=term)
            except (KeyError, IndexError):
                continue
            vector = self._embed_text(text)
            if vector is not None:
                vectors.append(np.asarray(vector, dtype=np.float32))
        if not vectors:
            return None
        if len(vectors) == 1:
            return vectors[0]
        mean = np.mean(np.stack(vectors), axis=0)
        norm = float(np.linalg.norm(mean))
        return mean / norm if norm > 1e-9 else None

    def _capsule_relevance(
        self, capsule: ObjectCapsule, term_vectors: Sequence[np.ndarray | None]
    ) -> float:
        best = 0.0
        vectors = [view.embedding for view in capsule.best_views if view.embedding is not None]
        for term in term_vectors:
            if term is None:
                continue
            for vector in vectors:
                best = max(best, _cosine(term, vector))
        return best

    def scene_recall(
        self, term: str, *, top_k: int = 3
    ) -> list[tuple[SceneCapsule, float]]:
        """Rank stored scene keyframes by CLIP similarity to a text query.

        This is the detector-free complement to object binding: a long video
        can answer ``when did I see the stairs?`` from the scene index alone,
        without loading a vocabulary or paying a detector pass.  The caller
        receives scenes and scores; it decides whether the evidence is strong
        enough to answer.  Similarity calibration is deliberately left to the
        caller because CLIP thresholds are domain-dependent.
        """
        if not self.store.scenes or not term.strip():
            return []
        vector = self._scene_text_vector(term.strip())
        if vector is None:
            return []
        scored: list[tuple[SceneCapsule, float]] = []
        for scene in self.store.scenes:
            if scene.embedding is None:
                continue
            scored.append((scene, _cosine(vector, scene.embedding)))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[: max(1, top_k)]

    def _embed_image(self, image: np.ndarray) -> np.ndarray | None:
        if image is None or image.size == 0:
            return None
        self._ensure_backends()
        assert self._embedder is not None
        return self._embedder.embed_image(image)

    def _route_scored(
        self,
        query_vectors: Sequence[np.ndarray | None],
        *,
        budget: int | None = None,
        at_time: float | None = None,
        prefer_latest: bool = False,
        use_end_prior: bool = True,
    ) -> list[tuple[float, ObjectCapsule]]:
        """Score and diversity-select capsules for text or visual query vectors."""
        budget = budget or self.config.query_capsules
        if not self.store.capsules:
            return []
        end_time = max((capsule.last_seen for capsule in self.store.capsules.values()), default=0.0)
        target_time = at_time if at_time is not None else end_time
        scored: list[tuple[float, ObjectCapsule]] = []
        for capsule in self.store.capsules.values():
            relevance = self._capsule_relevance(capsule, query_vectors)
            prior = 0.0
            if capsule.contact_windows:
                if at_time is None:
                    prior += 0.04 if not use_end_prior else 0.10
                else:
                    gap = min(
                        max(start - at_time, 0.0, at_time - end)
                        for start, end in capsule.contact_windows
                    )
                    if gap <= 2.0:
                        prior += 0.14 * math.exp(-gap)
            if use_end_prior or at_time is not None:
                nearest = min(
                    (abs(view.timestamp - target_time) for view in capsule.best_views),
                    default=float("inf"),
                )
                if math.isfinite(nearest):
                    prior += 0.18 * math.exp(-nearest / 2.0)
                recency_weight = 0.12 if prefer_latest else 0.05
                prior += recency_weight * math.exp(-max(0.0, end_time - capsule.last_seen) / 60.0)
            scored.append((relevance + prior, capsule))
        scored.sort(key=lambda item: item[0], reverse=True)
        if not scored:
            return []
        threshold = self.config.query_min_relevance
        accepted = [item for item in scored if item[0] >= threshold]
        if len(accepted) < min(3, len(scored)):
            accepted = scored[: min(3, len(scored))]

        selected: list[tuple[float, ObjectCapsule]] = []
        remaining = list(accepted)
        while remaining and len(selected) < budget:
            best: tuple[float, float, ObjectCapsule] | None = None
            for score, capsule in remaining:
                diversity = 0.0
                if selected:
                    diversity = 1.0 - max(
                        max(0.0, capsule.similarity(other.prototype))
                        for _, other in selected
                    )
                utility = score + self.config.query_diversity * diversity
                if best is None or utility > best[0]:
                    best = (utility, score, capsule)
            if best is None:
                break
            selected.append((best[1], best[2]))
            remaining = [item for item in remaining if item[1].capsule_id != best[2].capsule_id]
        return selected

    def route(
        self, terms: Sequence[str], *, budget: int | None = None, at_time: float | None = None
    ) -> list[ObjectCapsule]:
        """Pick capsules worth a detector call, with greedy diversity."""
        if not self.store.capsules:
            return []
        term_vectors = [self._embed_text(term) for term in terms]
        return [
            capsule
            for _, capsule in self._route_scored(
                term_vectors, budget=budget, at_time=at_time
            )
        ]

    # -- binding -----------------------------------------------------------

    def _select_views(
        self,
        capsule: ObjectCapsule,
        term_vector: np.ndarray | None,
        at_time: float | None = None,
        *,
        require_image: bool = True,
    ) -> list[SporeView]:
        views = [
            view
            for view in capsule.best_views
            if not require_image or view.image is not None
        ]
        if term_vector is not None:
            views.sort(
                key=lambda view: view.score
                + 0.35 * _cosine(term_vector, view.embedding)
                + (
                    0.5 * math.exp(-abs(view.timestamp - at_time) / 1.5)
                    if at_time is not None
                    else 0.0
                ),
                reverse=True,
            )
        else:
            views.sort(
                key=lambda view: view.score
                + (
                    0.5 * math.exp(-abs(view.timestamp - at_time) / 1.5)
                    if at_time is not None
                    else 0.0
                ),
                reverse=True,
            )
        chosen: list[SporeView] = []
        for view in views:
            if all(view_iou_simple(view, other) < 0.6 for other in chosen):
                chosen.append(view)
            if len(chosen) >= self.config.query_views:
                break
        return chosen

    def _map_detection(self, view: SporeView, box: BBox) -> BBox:
        frame_size = view.metadata.get("frame_size") or [10000, 10000]
        width, height = int(frame_size[0]), int(frame_size[1])
        return BBox(
            view.bbox.x1 + box.x1,
            view.bbox.y1 + box.y1,
            view.bbox.x1 + box.x2,
            view.bbox.y1 + box.y2,
        ).clipped(width, height)

    def _view_binding_enabled(self) -> bool:
        """Crops are attention records; use them only when no keyframes exist.

        A retained context is a superset of every capsule crop at that moment,
        so running both is usually a second detector pass over the same scene.
        ``view_binding=True`` forces the old crop fallback for ablation.
        """
        return self.config.view_binding or not self.store.contexts

    def bind(
        self,
        term: str,
        *,
        budget: int | None = None,
        at_time: float | None = None,
    ) -> list[Binding]:
        """Attach ``term`` to the capsules that actually contain it."""
        term = term.strip().lower()
        if not term:
            return []
        self._ensure_backends()
        capsules = self.route([term], budget=budget, at_time=at_time)
        aliases = _query_synonyms(term) if self.config.synonym_binding else ()
        support_target = term.lower() in {
            label.lower() for label in self.config.support_labels
        }
        if not capsules and aliases:
            synonym_bindings = self._bind_synonyms(term, aliases, at_time=at_time)
            if synonym_bindings:
                return synonym_bindings
        if not capsules and not (support_target or self.config.context_fallback):
            return []
        if not capsules:
            # Support surfaces and opt-in open-world fallbacks are stored as
            # context detections, not object capsules.  They are still valid
            # targets: bind directly from the keyframe instead of treating the
            # term only as a predicate on another object.
            query_time = at_time
            if query_time is None and self.store.contexts:
                query_time = self.store.contexts[-1].timestamp
            bindings: list[Binding] = []
            if (
                query_time is not None
                and self._detector is not None
                and self.store.contexts
                and self.config.context_binding
            ):
                bindings = self._bind_context_fused(term, [], at_time=query_time)
                bindings.sort(key=lambda item: item.confidence, reverse=True)
            return bindings
        mode = self.config.binding_mode.lower()
        bindings: list[Binding] = []
        if (
            mode in {"detector", "hybrid"}
            and self._detector is not None
            and self.config.context_binding
            and self.store.contexts
        ):
            if at_time is not None and self.config.context_fusion:
                bindings = self._bind_context_fused(term, capsules, at_time=at_time)
            else:
                bindings = self._bind_context(term, capsules, at_time=at_time)
                if at_time is not None and self.config.context_sweep:
                    swept = self._bind_context_sweep(term, capsules, at_time=at_time)
                    bindings = self._merge_bindings(bindings, swept)
        if (
            mode in {"detector", "hybrid"}
            and self._detector is not None
            and self._view_binding_enabled()
            and not bindings
        ):
            bindings = self._bind_detector(term, capsules, at_time=at_time)
        if (
            mode in {"detector", "hybrid"}
            and self.config.rescan
            and at_time is not None
            and (not bindings or bindings[0].confidence < self.config.query_abstain_confidence)
        ):
            rescanned = self._rescan(term, at_time)
            if rescanned and (
                not bindings or rescanned[0].confidence > bindings[0].confidence
            ):
                bindings = rescanned
        if mode == "clip" or (
            mode == "hybrid"
            and (
                not bindings
                or bindings[0].confidence < self.config.query_abstain_confidence
            )
        ):
            clip_bindings = self._bind_clip(term, capsules, at_time=at_time)
            if clip_bindings and (
                not bindings or clip_bindings[0].confidence > bindings[0].confidence
            ):
                bindings = clip_bindings
        if (
            aliases
            and (
                not bindings
                or bindings[0].confidence < self.config.query_abstain_confidence
            )
        ):
            synonym_bindings = self._bind_synonyms(term, aliases, at_time=at_time)
            if synonym_bindings and (
                not bindings
                or synonym_bindings[0].confidence > bindings[0].confidence
            ):
                bindings = synonym_bindings
        if self.config.infer_support:
            for binding in bindings:
                if binding.provenance == "support_track":
                    continue
                self._infer_support(binding)
        bindings.sort(key=lambda item: item.confidence, reverse=True)
        if self.config.propagate_labels and bindings:
            bindings.extend(
                self._propagate(bindings[0], {item.capsule_id for item in bindings})
            )
        return bindings

    def _merge_bindings(
        self, existing: Sequence[Binding], extra: Sequence[Binding]
    ) -> list[Binding]:
        merged = list(existing)
        for candidate in extra:
            duplicate = False
            for current in merged:
                if current.capsule_id == candidate.capsule_id:
                    if current.bbox.iou(candidate.bbox) >= 0.5:
                        duplicate = True
                    if candidate.confidence > current.confidence:
                        current.confidence = candidate.confidence
                        current.timestamp = candidate.timestamp
                        current.bbox = candidate.bbox
                        current.support = candidate.support or current.support
                        current.provenance = candidate.provenance
                        current.detector_confidence = candidate.detector_confidence
                    break
            if not duplicate:
                merged.append(candidate)
        return merged

    def _bind_context_sweep(
        self,
        term: str,
        capsules: Sequence[ObjectCapsule],
        at_time: float,
    ) -> list[Binding]:
        """Ask the frames closest to the question time, not only routed capsules.

        Route ranks capsules by appearance; a moved object can be represented by
        an older capsule while the *current* moment has a much better view.  A
        tiny temporal sweep over retained keyframes runs the detector at the
        question time and attaches the result to the nearest capsule.
        """
        if not self.store.contexts or not capsules:
            return []
        assert self._detector is not None
        vocabulary = [term]
        if self.config.support_labels:
            vocabulary.extend(self.config.support_labels)
        support_set = {label.lower() for label in self.config.support_labels}
        window = self.config.context_sweep_window
        nearby = [
            context
            for context in self.store.contexts
            if abs(context.timestamp - at_time) <= window
        ]
        nearby.sort(key=lambda context: abs(context.timestamp - at_time))
        bindings: list[Binding] = []
        for context in nearby[: self.config.context_sweep_frames]:
            frame = context.image()
            if frame is None:
                continue
            detections = self._detect_cached(
                frame,
                vocabulary,
                frame_index=context.frame_index,
                timestamp=context.timestamp,
                cache_tag=context.frame_index,
            )
            term_detections = [
                detection
                for detection in detections
                if _label_matches(detection.label, term)
                and detection.confidence >= self.config.query_detector_confidence
            ]
            if not term_detections:
                continue
            detection = max(term_detections, key=lambda item: item.confidence)
            capsule = max(
                capsules,
                key=lambda item: max(
                    view.score - 0.12 * abs(view.timestamp - context.timestamp)
                    for view in item.best_views
                ),
            )
            binding = Binding(
                term=term,
                label=detection.label.strip().lower(),
                capsule_id=capsule.capsule_id,
                confidence=float(detection.confidence) * 0.88,
                timestamp=context.timestamp,
                bbox=detection.bbox,
                support=self._support_for(detections, detection.bbox, support_set),
                detector_confidence=float(detection.confidence),
                clip_similarity=0.0,
                views_agree=1,
                views_tried=1,
                provenance="context_sweep",
            )
            bindings.append(binding)
            self._attach(binding)
            if binding.confidence >= self.config.query_strong_confidence:
                break
        return bindings

    def _bind_context_fused(
        self,
        term: str,
        capsules: Sequence[ObjectCapsule],
        at_time: float,
    ) -> list[Binding]:
        """Fuse the same detection across nearby keyframes before naming it.

        A single keyframe can contain several instances of one class, and
        detector confidence flips between them as the camera moves.  Tracking
        detections across a short temporal window and scoring the *track*
        instead of the frame removes those one-frame coin flips.  Tracks are
        then attached to the capsule whose view actually covers them.
        """
        assert self._detector is not None
        vocabulary = [term]
        if self.config.support_labels:
            vocabulary.extend(self.config.support_labels)
        support_set = {label.lower() for label in self.config.support_labels}
        support_target = term.lower() in support_set
        term_aliases = _support_aliases(term) if support_target else (term,)

        contexts = [
            context
            for context in self.store.contexts
            if abs(context.timestamp - at_time) <= self.config.context_sweep_window
        ]
        contexts.sort(key=lambda context: abs(context.timestamp - at_time))
        contexts = contexts[: self.config.context_sweep_frames]
        if not contexts:
            nearest = self.store.context_at(
                at_time, max_gap=self.config.context_max_gap
            )
            contexts = [nearest] if nearest is not None else []
        contexts.sort(key=lambda context: context.timestamp)

        tracks: list[_DetectionTrack] = []
        for context in contexts:
            frame = context.image()
            if frame is None:
                continue
            detections = self._detect_cached(
                frame,
                vocabulary,
                frame_index=context.frame_index,
                timestamp=context.timestamp,
                cache_tag=context.frame_index,
            )
            frame_size = context.metadata.get("frame_size", [640, 480])
            frame_width, frame_height = int(frame_size[0]), int(frame_size[1])
            diagonal = math.hypot(frame_width, frame_height)
            for detection in detections:
                if not any(
                    _label_matches(detection.label, alias) for alias in term_aliases
                ):
                    continue
                if detection.confidence < self.config.query_detector_confidence:
                    continue
                support_info = self._support_with_box(
                    detections, detection.bbox, support_set
                )
                support = support_info[0] if support_info is not None else None
                support_box = support_info[1] if support_info is not None else None
                matched: _DetectionTrack | None = None
                matched_score = -1.0
                for track in tracks:
                    overlap = detection.bbox.iou(track.last_box)
                    dx = detection.bbox.centroid[0] - track.last_box.centroid[0]
                    dy = detection.bbox.centroid[1] - track.last_box.centroid[1]
                    distance = math.hypot(dx, dy) / max(1.0, diagonal)
                    area_ratio = detection.bbox.area / max(1.0, track.last_box.area)
                    close = (
                        distance <= self.config.context_fusion_center
                        and 0.4 <= area_ratio <= 2.5
                    )
                    if overlap < self.config.context_fusion_iou and not close:
                        continue
                    score = overlap + 0.2 * (1.0 - min(1.0, distance / 0.35))
                    if score > matched_score:
                        matched = track
                        matched_score = score
                if matched is None:
                    matched = _DetectionTrack()
                    tracks.append(matched)
                matched.add(detection, context.timestamp, support, support_box)

        if not tracks:
            return []

        scored: list[tuple[float, _DetectionTrack]] = []
        for track in tracks:
            persistence = 0.70 + 0.30 * min(1.0, len(track.stamps) / 2.0)
            score = track.temporal_score(at_time) * persistence
            scored.append((score, track))
        scored.sort(key=lambda item: item[0], reverse=True)

        bindings: list[Binding] = []
        for _score, track in scored[: self.config.context_fusion_max_tracks]:
            representative = self.config.context_fusion_box == "representative"

            if self.config.context_fusion_box == "adaptive":
                representative = track.mean_pair_iou() < self.config.context_fusion_spread
            if representative:
                best_index = max(
                    range(len(track.detections)),
                    key=lambda item: track.confidences[item]
                    * math.exp(-abs(track.stamps[item] - at_time) / 1.5),
                )
                box = track.boxes[best_index]
            else:
                best_index = max(
                    range(len(track.detections)),
                    key=lambda item: track.confidences[item],
                )
                box = track.mean_box()
            capsule: ObjectCapsule | None = None
            capsule_score = -1.0
            capsule_view: SporeView | None = None
            for candidate in capsules:
                for view in candidate.best_views:
                    coverage = view.bbox.intersection_area(box) / max(1.0, box.area)
                    # A huge background capsule "covers" every detection.  Weight
                    # coverage by how tightly the view bounds the object so
                    # provenance points at the object capsule, not the scene.
                    tightness = min(1.0, box.area / max(1.0, view.bbox.area))
                    fit = min(1.0, coverage) * (0.35 + 0.65 * tightness)
                    dx = view.bbox.centroid[0] - box.centroid[0]
                    dy = view.bbox.centroid[1] - box.centroid[1]
                    diagonal = math.hypot(*view.metadata.get("frame_size", [640, 480]))
                    proximity = max(
                        0.0,
                        1.0 - math.hypot(dx, dy) / max(1.0, 0.35 * diagonal),
                    )
                    utility = (
                        0.55 * fit
                        + 0.30 * proximity
                        + 0.15 * min(1.0, view.score)
                    )
                    if utility > capsule_score:
                        capsule = candidate
                        capsule_score = utility
                        capsule_view = view
            if capsule is None and not (
                support_target or self.config.context_fallback
            ):
                continue
            if any(binding.bbox.iou(box) >= 0.5 for binding in bindings):
                continue
            view_score = capsule_view.score if capsule_view else 0.0
            confidence = (
                track.temporal_score(at_time)
                * (0.70 + 0.30 * min(1.0, len(track.stamps) / 2.0))
                * (0.82 + 0.18 * view_score)
            )
            support: str | None = None
            support_box: BBox | None = None
            if not support_target:
                if representative:
                    support = track.supports[best_index]
                    support_box = track.support_boxes[best_index]
                else:
                    support_index = max(
                        range(len(track.detections)),
                        key=lambda item: track.confidences[item],
                    )
                    support = track.supports[support_index]
                    support_box = track.support_boxes[support_index]
                if (
                    self.config.infer_support
                    and self.config.support_remeasure
                    and self._support_is_distant(support_box, box)
                ):
                    context = min(
                        contexts,
                        key=lambda item: abs(item.timestamp - track.stamps[best_index]),
                    )
                    measured = self._support_from_context(context, box)
                    if measured is not None:
                        support = measured
            binding = Binding(
                term=term,
                label=track.detections[best_index].label.strip().lower(),
                capsule_id=capsule.capsule_id if capsule is not None else "",
                confidence=float(confidence),
                timestamp=track.stamps[best_index],
                bbox=box,
                support=support,
                detector_confidence=track.mean_confidence,
                clip_similarity=0.0,
                views_agree=len(track.stamps),
                views_tried=len(contexts),
                provenance="support_track" if support_target else "context_track",
            )
            bindings.append(binding)
            self._attach(binding)
        return bindings

    def _bind_context(
        self,
        term: str,
        capsules: Sequence[ObjectCapsule],
        at_time: float | None = None,
    ) -> list[Binding]:
        """Run the detector on a retained keyframe instead of a tight crop.

        A capsule crop is an attention record, not a detector input: held
        objects routinely extend past the crop boundary or are occluded by the
        hand.  The keyframe gives the detector the full scene at the same
        moment, while still spending zero detector calls during ingest.
        """
        assert self._detector is not None
        term_vector = self._embed_text(term)
        vocabulary = [term]
        if self.config.support_labels:
            vocabulary.extend(self.config.support_labels)
        support_set = {label.lower() for label in self.config.support_labels}
        binding_by_capsule: dict[str, Binding] = {}
        for capsule in capsules:
            best: Binding | None = None
            views_tried = 0
            views_agree = 0
            for view in self._select_views(
                capsule, term_vector, at_time=at_time, require_image=False
            ):
                context = self.store.context_at(
                    view.timestamp, max_gap=self.config.context_max_gap
                )
                if context is None:
                    continue
                frame = context.image()
                if frame is None:
                    continue
                detections = self._detect_cached(
                    frame,
                    vocabulary,
                    frame_index=context.frame_index,
                    timestamp=context.timestamp,
                    cache_tag=context.frame_index,
                )
                views_tried += 1
                term_detections = [
                    detection
                    for detection in detections
                    if _label_matches(detection.label, term)
                    and detection.confidence >= self.config.query_detector_confidence
                ]
                if not term_detections:
                    continue
                views_agree += 1
                detection = max(term_detections, key=lambda item: item.confidence)
                support = self._support_for(detections, detection.bbox, support_set)
                confidence = float(detection.confidence) * (
                    0.78 + 0.22 * min(1.0, view.score)
                )
                binding = Binding(
                    term=term,
                    label=detection.label.strip().lower(),
                    capsule_id=capsule.capsule_id,
                    confidence=confidence,
                    timestamp=context.timestamp,
                    bbox=detection.bbox,
                    support=support,
                    detector_confidence=float(detection.confidence),
                    clip_similarity=0.0,
                    views_agree=1,
                    views_tried=views_tried,
                    provenance="context",
                )
                if best is None or binding.confidence > best.confidence:
                    best = binding
                if binding.confidence >= self.config.query_strong_confidence and views_tried >= 2:
                    break
            if best is None:
                continue
            best.views_agree = views_agree
            best.views_tried = views_tried
            best.confidence *= 0.85 + 0.15 * (views_agree / max(1, views_tried))
            previous = binding_by_capsule.get(best.capsule_id)
            if previous is None or best.confidence > previous.confidence:
                binding_by_capsule[best.capsule_id] = best
        for binding in binding_by_capsule.values():
            self._attach(binding)
        return list(binding_by_capsule.values())

    def _bind_detector(
        self,
        term: str,
        capsules: Sequence[ObjectCapsule],
        at_time: float | None = None,
    ) -> list[Binding]:
        assert self._detector is not None
        term_vector = self._embed_text(term)
        vocabulary = [term]
        if self.config.support_labels:
            vocabulary.extend(self.config.support_labels)
        support_set = {label.lower() for label in self.config.support_labels}
        bindings: list[Binding] = []
        for capsule in capsules:
            best: Binding | None = None
            views_tried = 0
            views_agree = 0
            for view in self._select_views(
                capsule, term_vector, at_time=at_time, require_image=False
            ):
                if view.image is None:
                    continue
                views_tried += 1
                detections = self._detect_cached(
                    view.image,
                    vocabulary,
                    frame_index=view.frame_index,
                    timestamp=view.timestamp,
                    cache_tag=("view", id(view)),
                )
                term_detections = [
                    detection
                    for detection in detections
                    if _label_matches(detection.label, term)
                    and detection.confidence >= self.config.query_detector_confidence
                ]
                if not term_detections:
                    continue
                views_agree += 1
                detection = max(term_detections, key=lambda item: item.confidence)
                clip_similarity = self._clip_similarity(view, detection.bbox, term_vector)
                if (
                    term_vector is not None
                    and clip_similarity < self.config.query_clip_threshold
                ):
                    continue
                support = self._support_for(detections, detection.bbox, support_set)
                confidence = (
                    float(detection.confidence)
                    * (0.55 + 0.45 * max(0.0, clip_similarity))
                    * (0.70 + 0.30 * min(1.0, view.score))
                )
                binding = Binding(
                    term=term,
                    label=detection.label.strip().lower(),
                    capsule_id=capsule.capsule_id,
                    confidence=confidence,
                    timestamp=view.timestamp,
                    bbox=self._map_detection(view, detection.bbox),
                    support=support,
                    detector_confidence=float(detection.confidence),
                    clip_similarity=float(clip_similarity),
                    views_agree=1,
                    views_tried=views_tried,
                )
                if best is None or binding.confidence > best.confidence:
                    best = binding
                if binding.confidence >= self.config.query_strong_confidence and views_tried >= 2:
                    break
            if best is None:
                continue
            best.views_agree = views_agree
            best.views_tried = views_tried
            best.confidence *= 0.78 + 0.22 * (views_agree / max(1, views_tried))
            bindings.append(best)
            self._attach(best)
        return bindings

    def _bind_synonyms(
        self,
        term: str,
        aliases: Sequence[str],
        at_time: float | None = None,
    ) -> list[Binding]:
        """Ground a query through a detector synonym, with persistence.

        Open-vocabulary detectors often know an object only under a neighbouring
        label (``instant pot`` for a rice cooker).  A synonym binding is only
        accepted when the alias appears in at least two retained keyframes and
        the crop also agrees with the asked term under CLIP.  That keeps a
        one-frame mislabel from becoming stored evidence.
        """
        assert self._detector is not None
        alias_set = {label.strip().lower() for label in aliases}
        if not alias_set or not self.store.contexts:
            return []
        # Sample the whole store, including both endpoints.  A synonym can be
        # visible far from the query timestamp (the cutting board is at the
        # start and end of Cook, not at the queried 12 s), so nearest-only
        # sampling misses the persistence the check requires.
        count = min(len(self.store.contexts), max(2, self.config.synonym_contexts))
        indices = np.linspace(0, len(self.store.contexts) - 1, count, dtype=int)
        contexts = [self.store.contexts[int(index)] for index in indices]
        term_vector = self._embed_text(term)
        vocabulary = list(dict.fromkeys([term, *aliases]))
        support_set = {label.lower() for label in self.config.support_labels}
        best: Binding | None = None
        best_frame: np.ndarray | None = None
        best_context: ContextFrame | None = None
        hits = 0
        for context in contexts:
            frame = context.image()
            if frame is None:
                continue
            detections = self._detect_cached(
                frame,
                vocabulary,
                frame_index=context.frame_index,
                timestamp=context.timestamp,
                cache_tag=context.frame_index,
                confidence=self.config.synonym_detector_confidence,
            )
            alias_detections = [
                detection
                for detection in detections
                if detection.label.strip().lower() in alias_set
                and detection.confidence >= self.config.query_detector_confidence
            ]
            if not alias_detections:
                continue
            hits += 1
            for detection in alias_detections:
                clip_similarity = self._bbox_clip_similarity(
                    frame, detection.bbox, term_vector
                )
                if (
                    term_vector is not None
                    and clip_similarity < self.config.synonym_clip_threshold
                ):
                    continue
                confidence = float(detection.confidence) * (
                    0.55 + 0.45 * max(0.0, clip_similarity)
                )
                binding = Binding(
                    term=term,
                    label=term,
                    capsule_id="",
                    confidence=confidence,
                    timestamp=context.timestamp,
                    bbox=detection.bbox,
                    support=None,
                    detector_confidence=float(detection.confidence),
                    clip_similarity=float(clip_similarity),
                    views_agree=hits,
                    views_tried=len(contexts),
                    provenance="synonym_track",
                )
                if best is None or binding.confidence > best.confidence:
                    best = binding
                    best_frame = frame
                    best_context = context
        if best is None or hits < self.config.synonym_min_contexts:
            return []
        if best_frame is not None and best_context is not None and support_set:
            support_detections = self._detect_cached(
                best_frame,
                list(dict.fromkeys(self.config.support_labels)),
                frame_index=best_context.frame_index,
                timestamp=best_context.timestamp,
                cache_tag=best_context.frame_index,
            )
            best.support = self._support_for(
                support_detections, best.bbox, support_set
            )
        best.views_agree = hits
        best.views_tried = len(contexts)
        self._attach(best)
        return [best]

    def _bbox_clip_similarity(
        self,
        frame: np.ndarray,
        bbox: BBox,
        term_vector: np.ndarray | None,
    ) -> float:
        if term_vector is None or self._embedder is None:
            return 0.0
        height, width = frame.shape[:2]
        x1, y1, x2, y2 = bbox.clipped(width, height).int_xyxy
        if x2 <= x1 or y2 <= y1:
            return 0.0
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return 0.0
        return _cosine(term_vector, self._embedder.embed_image(crop))

    def _bind_clip(
        self,
        term: str,
        capsules: Sequence[ObjectCapsule],
        at_time: float | None = None,
    ) -> list[Binding]:
        """Detector-free binding with a prompt ensemble and negative calibration.

        YOLO-World only knows concepts from its training distribution, so a
        query for "red hex nut" can fail even when the capsule contains a
        perfect crop.  CLIP was trained on far broader image-text data; scoring
        the same crop against several verbalisations of the query (and against
        distractor prompts) recovers many of those misses at zero detector
        calls.
        """
        assert self._embedder is not None
        if not capsules:
            return []
        prompt_vectors = [
            vector
            for vector in (
                self._embed_text(template.format(term=term))
                for template in self.config.clip_prompt_templates
            )
            if vector is not None
        ]
        if not prompt_vectors:
            return []
        negative_vectors = [
            vector
            for vector in (
                self._embed_text(prompt) for prompt in self.config.clip_negative_prompts
            )
            if vector is not None
        ]
        bindings: list[Binding] = []
        for capsule in capsules:
            scored: list[tuple[float, float, float, SporeView]] = []
            for view in capsule.best_views:
                if view.embedding is None:
                    continue
                frame_size = view.metadata.get("frame_size") or [0, 0]
                frame_area = float(frame_size[0]) * float(frame_size[1])
                if frame_area > 0 and view.bbox.area / frame_area > self.config.clip_max_view_area:
                    continue
                positive = max(_cosine(vector, view.embedding) for vector in prompt_vectors)
                negative = (
                    max((_cosine(vector, view.embedding) for vector in negative_vectors), default=0.0)
                    if negative_vectors
                    else 0.0
                )
                margin = positive - self.config.clip_negative_weight * max(0.0, negative)
                rank = margin
                if at_time is not None:
                    rank += 0.15 * math.exp(-abs(view.timestamp - at_time) / 1.5)
                scored.append((rank, margin, positive, view))
            if not scored:
                continue
            support = sum(
                1
                for _, candidate_margin, _, _ in scored
                if candidate_margin >= self.config.clip_margin_center
            )
            if support < min(2, len(scored)):
                continue
            scored.sort(key=lambda item: item[0], reverse=True)
            _, margin, positive, view = scored[0]
            confidence = 1.0 / (
                1.0
                + math.exp(
                    -self.config.clip_margin_slope
                    * (margin - self.config.clip_margin_center)
                )
            )
            confidence *= 0.55 + 0.45 * (support / len(scored))
            binding = Binding(
                term=term,
                label=term,
                capsule_id=capsule.capsule_id,
                confidence=float(confidence),
                timestamp=view.timestamp,
                bbox=view.bbox,
                support=None,
                detector_confidence=0.0,
                clip_similarity=float(positive),
                views_agree=support,
                views_tried=len(scored),
                provenance="clip",
            )
            bindings.append(binding)
            self._attach(binding)
        return bindings

    def _clip_similarity(
        self, view: SporeView, detection: BBox, term_vector: np.ndarray | None
    ) -> float:
        if term_vector is None or view.image is None or self._embedder is None:
            return 0.0
        height, width = view.image.shape[:2]
        x1, y1, x2, y2 = detection.clipped(width, height).int_xyxy
        if x2 <= x1 or y2 <= y1:
            return 0.0
        crop = view.image[y1:y2, x1:x2]
        if crop.size == 0:
            return 0.0
        embedding = self._embedder.embed_image(crop)
        return _cosine(term_vector, embedding)

    def _rescan(self, term: str, at_time: float) -> list[Binding]:
        """Re-read the source video around a query time as a last evidence tier.

        Context frames are stored sparsely to keep memory bounded.  A short
        interaction can fall between two retained contexts, especially when the
        sampling rate changes the keyframe phase.  When the detector finds
        nothing on the retained evidence, a small foveal rescan of the original
        video recovers that interaction without paying to store every frame.
        """
        if (
            not self.config.rescan
            or not self.source
            or self._detector is None
            or at_time is None
        ):
            return []
        capture = cv2.VideoCapture(self.source)
        if not capture.isOpened():
            capture.release()
            return []
        try:
            fps = float(capture.get(cv2.CAP_PROP_FPS) or 30.0)
            if not math.isfinite(fps) or fps <= 0:
                fps = 30.0
            total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            start = max(0.0, at_time - self.config.rescan_window)
            end = at_time + self.config.rescan_window
            start_frame = max(0, int(round(start * fps)))
            capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
            step = max(1, int(round(fps / max(1.0, self.config.rescan_fps))))
            vocabulary = [term, *self.config.support_labels]
            support_set = {label.lower() for label in self.config.support_labels}
            tracks: list[_DetectionTrack] = []
            seen = 0
            detected = 0
            index = 0
            while detected < self.config.rescan_max_frames:
                ok, frame = capture.read()
                if not ok:
                    break
                frame_index = start_frame + index
                timestamp = frame_index / fps
                index += 1
                if total and frame_index >= total:
                    break
                if timestamp > end:
                    break
                if (index - 1) % step != 0:
                    continue
                seen += 1
                detections = self._detect_cached(
                    frame,
                    vocabulary,
                    frame_index=frame_index,
                    timestamp=timestamp,
                    cache_tag=("rescan", frame_index),
                )
                detected += 1
                height, width = frame.shape[:2]
                diagonal = math.hypot(width, height)
                for detection in detections:
                    if not _label_matches(detection.label, term):
                        continue
                    support = self._support_for(detections, detection.bbox, support_set)
                    match: _DetectionTrack | None = None
                    for track in tracks:
                        reference = track.mean_box()
                        overlap = reference.iou(detection.bbox)
                        dx = reference.centroid[0] - detection.bbox.centroid[0]
                        dy = reference.centroid[1] - detection.bbox.centroid[1]
                        distance = math.hypot(dx, dy)
                        area_ratio = reference.area / max(1.0, detection.bbox.area)
                        if (
                            overlap >= self.config.context_fusion_iou
                            or (
                                distance <= self.config.context_fusion_center * diagonal
                                and 0.4 <= area_ratio <= 2.5
                            )
                        ):
                            match = track
                            break
                    if match is None:
                        match = _DetectionTrack()
                        tracks.append(match)
                    match.add(detection, timestamp, support)
            if not tracks:
                return []
            best = max(
                tracks,
                key=lambda item: item.temporal_score(at_time)
                * (0.80 + 0.20 * min(1.0, len(item.stamps) / 2.0)),
            )
            box = best.mean_box()
            capsule_id = "rescan"
            best_fit = 0.0
            for capsule in self.store.capsules.values():
                for view in capsule.best_views:
                    coverage = view.bbox.intersection_area(box) / max(1.0, box.area)
                    tightness = min(1.0, box.area / max(1.0, view.bbox.area))
                    fit = min(1.0, coverage) * (0.35 + 0.65 * tightness)
                    if fit > best_fit:
                        best_fit = fit
                        capsule_id = capsule.capsule_id
            nearest = min(best.stamps, key=lambda stamp: abs(stamp - at_time))
            confidence = best.temporal_score(at_time) * (
                0.80 + 0.20 * min(1.0, len(best.stamps) / 2.0)
            )
            return [
                Binding(
                    term=term,
                    label=term,
                    capsule_id=capsule_id,
                    confidence=confidence,
                    timestamp=nearest,
                    bbox=box,
                    support=best.best_support(),
                    detector_confidence=best.mean_confidence,
                    views_agree=len(best.stamps),
                    views_tried=seen,
                    provenance="rescan",
                )
            ]
        finally:
            capture.release()

    @staticmethod
    def _inventory_question(question: str) -> str | None:
        """Return the place phrase in an inventory question, if present.

        This is deliberately narrow: it covers "what objects are on X" and
        "what is on X" without turning every ``what`` question into a scene
        inventory request.
        """
        text = " ".join(question.strip().split())
        patterns = (
            r"^(?:what|which)\s+(?:objects?|items?|things?)\s+(?:are|is)\s+"
            r"(?:on|at|in)\s+(?:the\s+)?(.+?)\s*\?*$",
            r"^what(?:'s| is)\s+(?:on|at|in)\s+(?:the\s+)?(.+?)\s*\?*$",
        )
        for pattern in patterns:
            match = re.match(pattern, text, flags=re.IGNORECASE)
            if match:
                place = match.group(1).strip(" ?.")
                return place or None
        return None

    @staticmethod
    def _scene_question(question: str) -> str | None:
        """Return the term in an explicit scene-visibility question.

        Kept narrow on purpose: "when did I see X?" and "when was X
        visible?" ask about scene evidence, while "when did I first touch X?"
        remains an object/action query.
        """
        text = " ".join(question.strip().split())
        patterns = (
            r"^when\s+(?:did|do)\s+(?:i|we)\s+(?:see|spot|notice)\s+(.+?)\s*\?*$",
            r"^when\s+(?:was|is)\s+(?:the\s+|a\s+|an\s+)?(.+?)\s+visible\s*\?*$",
        )
        for pattern in patterns:
            match = re.match(pattern, text, flags=re.IGNORECASE)
            if match:
                term = match.group(1).strip(" ?.\"'")
                term = re.sub(r"^(?:the|a|an)\s+", "", term, flags=re.IGNORECASE)
                if term and term.lower() not in {"it", "this", "that"}:
                    return term
        return None

    def _scene_frame(self, scene: SceneCapsule) -> np.ndarray | None:
        """Resolve a scene image, falling back to the nearest context frame.

        Compact stores omit scene thumbnails because a scene is always chosen
        within a fraction of a second of a retained context.  The embedding
        still ranks the hit; the context supplies the evidence pixels.
        """
        if scene.image is not None:
            return scene.image
        context = self.store.context_at(scene.timestamp, max_gap=0.6)
        return context.image() if context is not None else None

    def _answer_scene(self, question: str, term: str) -> SporeAnswer:
        """Answer a visibility question from the scene index, no detector."""
        start = time.perf_counter()
        calls_before = self.detector_calls
        hits = self.scene_recall(
            term, top_k=max(1, self.config.scene_recall_top_k)
        )
        answer = SporeAnswer(question=question, terms=[term])
        answer.capsules_considered = len(self.store.scenes)
        answer.stats["scene_recall"] = [
            {
                "timestamp": round(float(scene.timestamp), 2),
                "frame_index": int(scene.frame_index),
                "score": round(float(score), 4),
            }
            for scene, score in hits
        ]
        if hits:
            scene, score = hits[0]
            frame = self._scene_frame(scene)
            answer.abstained = score < self.config.scene_recall_min_score
            answer.bindings = [
                Binding(
                    term=term,
                    label=term,
                    capsule_id=f"scene:{scene.frame_index}",
                    confidence=score,
                    timestamp=scene.timestamp,
                    bbox=BBox(
                        0.0,
                        0.0,
                        float(frame.shape[1]) if frame is not None else 0.0,
                        float(frame.shape[0]) if frame is not None else 0.0,
                    ),
                    provenance="scene",
                )
            ]
            if not answer.abstained:
                answer.answer = (
                    f"saw {term} at {scene.timestamp:.1f}s "
                    f"(scene similarity {score:.2f})"
                )
            else:
                answer.answer = "not enough evidence"
            if frame is not None:
                ok, buffer = cv2.imencode(
                    ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 82]
                )
                answer.evidence_bytes = int(buffer.nbytes) if ok else int(frame.nbytes)
        else:
            answer.answer = "not enough evidence"
        answer.detector_calls = self.detector_calls - calls_before
        answer.elapsed_s = time.perf_counter() - start
        return answer

    # -- grounded state / absence -----------------------------------------

    def _placements(
        self,
        term: str,
        *,
        at_time: float | None = None,
        window: float | None = None,
        limit: int | None = None,
    ) -> tuple[list[Binding], int]:
        """Find supported detections of *term* in retained keyframes.

        A placement is a detector hit for the queried noun plus the surface it
        rests on.  The same pass supplies presence and state-change evidence;
        it does not change the store or the ordinary binding path.  When
        ``at_time``/``window`` are given only that temporal slice is scanned;
        otherwise contexts are sampled evenly across the clip.
        """
        if not self.store.contexts:
            return [], 0
        if self._detector is None:
            if not self.config.late_binding:
                return [], 0
            self._detector = build_detector(self.perception)
        contexts = list(self.store.contexts)
        if at_time is not None and window is not None:
            nearby = [
                context
                for context in contexts
                if abs(context.timestamp - at_time) <= max(0.0, window)
            ]
            if not nearby:
                nearby = [min(contexts, key=lambda c: abs(c.timestamp - at_time))]
            contexts = nearby
        else:
            sampled = max(1, int(limit or self.config.state_contexts))
            if len(contexts) > sampled:
                indices = np.linspace(0, len(contexts) - 1, sampled, dtype=int)
                contexts = [contexts[int(index)] for index in indices]
        vocabulary = tuple(dict.fromkeys((term, *self.config.support_labels)))
        support_set = {label.strip().lower() for label in self.config.support_labels}
        variants = _term_variants(term)
        min_confidence = float(self.config.state_min_confidence)
        placements: list[Binding] = []
        scanned = 0
        for context in contexts:
            frame = context.image()
            if frame is None:
                continue
            detections = self._detect_cached(
                frame,
                vocabulary,
                frame_index=context.frame_index,
                timestamp=context.timestamp,
                cache_tag=context.frame_index,
            )
            scanned += 1
            for detection in detections:
                if detection.confidence < min_confidence:
                    continue
                if not any(
                    _label_matches(detection.label, variant) for variant in variants
                ):
                    continue
                support = self._support_under(
                    detections,
                    detection.bbox,
                    support_set,
                    exclude_label=detection.label,
                )
                support_label = support[0] if support is not None else None
                if self.config.state_surface_support:
                    if self._surface is None:
                        self._surface = SurfaceSegmenter(self.config.surface_model)
                    override = self._surface.support(
                        frame,
                        detection.bbox,
                        detection.label,
                        support_label,
                        key=(context.frame_index, 1),
                    )
                    if override is not None:
                        support_label = override
                placements.append(
                    Binding(
                        term=term,
                        label=detection.label,
                        capsule_id="",
                        confidence=float(detection.confidence),
                        timestamp=float(context.timestamp),
                        bbox=detection.bbox,
                        support=support_label,
                        detector_confidence=float(detection.confidence),
                        provenance="state",
                    )
                )
        return placements, scanned

    def _supported_placement(
        self, placements: Sequence[Binding]
    ) -> Binding | None:
        """Pick the strongest placement, rejecting a one-frame low-confidence hit."""
        if not placements:
            return None
        strongest = max(placements, key=lambda item: item.confidence)
        if strongest.confidence >= self.config.inventory_persistent_confidence:
            return strongest
        stamps = {round(item.timestamp, 2) for item in placements}
        if len(stamps) >= max(1, int(self.config.state_min_observations)):
            return strongest
        return None

    def _fixed_label_check(
        self, term: str, at_time: float | None
    ) -> Any | None:
        """Lazy fixed-label (COCO) check for a state term.

        The verifier is constructed on first use so the default state path does
        not import or load a second detector.  ``None`` means the check is off.
        """
        if not self.config.state_fixed_verify:
            return None
        if self._fixed_verifier is None:
            from chronicle.perception.absence import FixedLabelVerifier

            self._fixed_verifier = FixedLabelVerifier(
                self.store,
                model=self.config.state_fixed_model,
                threshold=self.config.state_fixed_threshold,
                floor=self.config.state_fixed_floor,
            )
        return self._fixed_verifier.check(
            term,
            at_time=at_time,
            window=max(0.0, float(self.config.state_time_window)),
        )

    def _verify_placement(self, placement: Binding, term: str) -> dict[str, Any] | None:
        """Re-check a positive state placement against competing labels.

        A target-only prompt is poorly calibrated: YOLO-World can score a
        rice cooker as a kettle when only those two words differ in the prompt
        set.  Re-running the same crop with a generic label bank makes the
        labels compete directly.  If a different label beats the target in
        that pass, the positive answer is downgraded rather than silently
        trusted.
        """
        labels = tuple(
            str(label).strip().lower()
            for label in self.config.state_verify_labels
            if str(label).strip()
        )
        if not labels:
            return None
        context = self.store.context_at(placement.timestamp, max_gap=0.35)
        if context is None:
            return None
        frame = context.image()
        if frame is None:
            return None
        vocabulary = tuple(
            dict.fromkeys((*labels, term, *self.config.support_labels))
        )
        detections = self._detect_cached(
            frame,
            vocabulary,
            frame_index=context.frame_index,
            timestamp=context.timestamp,
            cache_tag=(context.frame_index, "state-verify"),
        )
        support_set = {
            label.strip().lower() for label in self.config.support_labels
        }
        variants = _term_variants(term)
        target_score = 0.0
        competitor: Detection | None = None
        for detection in detections:
            label = detection.label.strip().lower()
            if label in support_set:
                continue
            if detection.bbox.iou(placement.bbox) < 0.30:
                continue
            if any(_label_matches(detection.label, variant) for variant in variants):
                target_score = max(target_score, float(detection.confidence))
            elif competitor is None or detection.confidence > competitor.confidence:
                competitor = detection
        if competitor is None:
            return None
        margin = max(0.0, float(self.config.state_verify_margin))
        if competitor.confidence >= target_score + margin:
            return {
                "label": competitor.label,
                "confidence": round(float(competitor.confidence), 4),
                "target_confidence": round(float(target_score), 4),
            }
        return None

    def _state_answer(
        self, question: str, query: StateQuery, at_time: float | None
    ) -> SporeAnswer:
        """Answer an explicit presence, persistence, or movement question.

        The answer separates three cases that a detector-only system usually
        conflates: positive evidence, positive evidence *elsewhere*, and no
        evidence.  A negative verdict is always ``not_observed``; it never
        claims the object is absent from the world, only from the retained
        record.
        """
        started = time.perf_counter()
        calls_before = self.detector_calls
        answer = SporeAnswer(question=question, terms=[query.term])
        effective_time = query.at_time if query.at_time is not None else at_time
        info: dict[str, Any] = {
            "kind": query.kind,
            "term": query.term,
            "place": query.place,
            "at_time": (
                round(float(effective_time), 2)
                if effective_time is not None
                else None
            ),
        }
        window = max(0.0, float(self.config.state_time_window))
        scanned = 0
        verifier_time: float | None = None
        contexts = self.store.contexts

        if query.kind == "presence":
            # An existence question ("is there a toaster on the countertop?")
            # is a clip-level question.  Only an explicit time in the question
            # ("... at 22 seconds?") narrows the scan; the harness's evaluation
            # timestamp is not a state constraint.
            explicit_time = query.at_time is not None
            placements, scanned = self._placements(
                query.term,
                at_time=query.at_time if explicit_time else None,
                window=window if explicit_time else None,
            )
            info["scan"] = "window" if explicit_time else "clip"
            verifier_time = query.at_time if explicit_time else None
            matching = [
                item
                for item in placements
                if query.place is None
                or _binding_matches_support(item, query.place)
            ]
            verified = self._supported_placement(matching)
            conflict = (
                self._verify_placement(verified, query.term)
                if verified is not None
                else None
            )
            if verified is not None and conflict is None:
                answer.bindings = matching
                answer.verdict = "present"
                answer.abstained = False
                answer.answer = (
                    f"yes — {verified.label} on the {verified.support}"
                    f" at {verified.timestamp:.1f}s"
                )
            elif verified is not None and conflict is not None:
                answer.bindings = matching
                answer.verdict = "not_observed"
                answer.abstained = True
                info["conflict"] = conflict
                answer.answer = (
                    f"ambiguous evidence: {conflict['label']} outscores"
                    f" {query.term} on the {verified.support}"
                    f" at {verified.timestamp:.1f}s"
                )
            else:
                answer.verdict = "not_observed"
                answer.abstained = True
                answer.answer = (
                    f"no supported evidence of {query.term} on the {query.place}"
                )

        elif query.kind == "still":
            end_time = effective_time
            if end_time is None and contexts:
                end_time = max(context.timestamp for context in contexts)
            if end_time is None:
                answer.verdict = "unknown"
                answer.abstained = True
                answer.answer = "not enough evidence"
            else:
                info["at_time"] = round(float(end_time), 2)
                verifier_time = end_time
                late, scanned = self._placements(
                    query.term,
                    at_time=end_time,
                    window=max(0.0, float(self.config.state_still_window)),
                )
                matching_late = [
                    item
                    for item in late
                    if query.place is None
                    or _binding_matches_support(item, query.place)
                ]
                verified = self._supported_placement(matching_late)
                if verified is None and matching_late and query.place is not None:
                    # A single low-confidence hit near the end is not enough on
                    # its own, but it is credible when the same object/surface
                    # pair recurs across the clip.  This recovers a state answer
                    # when the detector's confidence dips at the final frame
                    # without accepting an isolated spurious detection.
                    nearest = min(
                        matching_late,
                        key=lambda item: abs(item.timestamp - end_time),
                    )
                    if nearest.support is not None:
                        whole, scanned_whole = self._placements(query.term)
                        scanned += scanned_whole
                        canonical = _canonical_support(nearest.support)
                        corroborating = [
                            item
                            for item in whole
                            if item.support is not None
                            and _canonical_support(item.support) == canonical
                        ]
                        observations = {
                            round(item.timestamp, 2) for item in corroborating
                        }
                        if len(observations) >= max(
                            1, int(self.config.state_min_observations)
                        ):
                            verified = nearest
                            info["corroborated"] = len(observations)
                conflict = (
                    self._verify_placement(verified, query.term)
                    if verified is not None
                    else None
                )
                if verified is not None and conflict is None:
                    answer.bindings = matching_late
                    answer.verdict = "present"
                    answer.abstained = False
                    answer.answer = (
                        f"yes — {verified.label} still on the {verified.support}"
                        f" at {verified.timestamp:.1f}s"
                    )
                elif verified is not None and conflict is not None:
                    answer.bindings = matching_late
                    answer.verdict = "not_observed"
                    answer.abstained = True
                    info["conflict"] = conflict
                    answer.answer = (
                        f"ambiguous evidence: {conflict['label']} outscores"
                        f" {query.term} on the {verified.support}"
                        f" at {verified.timestamp:.1f}s"
                    )
                else:
                    other = self._supported_placement(
                        [item for item in late if item.support]
                    )
                    if (
                        query.place is not None
                        and other is not None
                        and other.support is not None
                    ):
                        answer.bindings = [other]
                        answer.verdict = "moved"
                        answer.abstained = False
                        answer.answer = (
                            f"no — {other.label} is on the {other.support}"
                            f" at {other.timestamp:.1f}s, not the {query.place}"
                        )
                    else:
                        whole, scanned_whole = self._placements(query.term)
                        scanned += scanned_whole
                        matching_whole = [
                            item
                            for item in whole
                            if query.place is not None
                            and _binding_matches_support(item, query.place)
                        ]
                        earlier = self._supported_placement(matching_whole)
                        answer.verdict = "not_observed"
                        answer.abstained = True
                        if query.place is None:
                            answer.answer = (
                                f"{query.term} not observed at {end_time:.1f}s"
                            )
                        elif earlier is not None:
                            answer.bindings = matching_whole
                            answer.answer = (
                                f"{query.term} not observed on the {query.place}"
                                f" at {end_time:.1f}s; last supported on the"
                                f" {query.place} at {earlier.timestamp:.1f}s"
                            )
                        else:
                            answer.answer = (
                                f"no supported evidence of {query.term}"
                                f" on the {query.place}"
                            )

        elif query.kind == "moved":
            placements, scanned = self._placements(query.term)
            grounded = [item for item in placements if item.support]
            if not grounded:
                answer.verdict = "unknown"
                answer.abstained = True
                answer.answer = (
                    f"not enough evidence to tell whether {query.term} moved"
                )
            else:
                stamps = [item.timestamp for item in grounded]
                midpoint = (min(stamps) + max(stamps)) / 2.0
                early = [item for item in grounded if item.timestamp <= midpoint]
                late = [item for item in grounded if item.timestamp > midpoint]
                early_support, early_count = _dominant_support(early)
                late_support, late_count = _dominant_support(late)
                min_observations = max(1, int(self.config.state_min_observations))
                info.update(
                    {
                        "early_support": early_support,
                        "early_observations": early_count,
                        "late_support": late_support,
                        "late_observations": late_count,
                    }
                )
                answer.bindings = grounded
                if (
                    early_support is None
                    or late_support is None
                    or early_count < min_observations
                    or late_count < min_observations
                ):
                    answer.verdict = "unknown"
                    answer.abstained = True
                    answer.answer = (
                        f"not enough evidence to tell whether {query.term} moved"
                    )
                else:
                    changed = _canonical_support(early_support) != _canonical_support(
                        late_support
                    )
                    if query.place is not None:
                        source = _canonical_support(query.place)
                        starts_here = _canonical_support(early_support) == source
                        ends_here = _canonical_support(late_support) == source
                        if ends_here:
                            changed = False
                        elif starts_here:
                            changed = True
                    if changed:
                        answer.verdict = "moved"
                        answer.abstained = False
                        answer.answer = (
                            f"yes — {query.term} moved from the {early_support}"
                            f" to the {late_support}"
                            f" (last at {late[-1].timestamp:.1f}s)"
                        )
                    else:
                        answer.verdict = "stayed"
                        answer.abstained = False
                        answer.answer = (
                            f"no — {query.term} stayed on the {late_support}"
                            f" across {early_count + late_count} observations"
                        )

        if query.kind == "presence" and answer.verdict in {
            "present",
            "moved",
            "stayed",
        }:
            fixed = self._fixed_label_check(query.term, verifier_time)
            if fixed is not None:
                info["fixed_label"] = fixed.as_dict()
                if fixed.supported and fixed.verdict != "present":
                    answer.verdict = "not_observed"
                    answer.abstained = True
                    answer.answer = (
                        f"{answer.answer}; fixed-label verifier found no"
                        f" {query.term} at {fixed.threshold:.2f}"
                    )
        info["verdict"] = answer.verdict
        info["scanned_contexts"] = scanned
        if answer.bindings and answer.verdict in {"present", "moved", "stayed"}:
            supporting = _dominant_support(answer.bindings)
            if supporting[0] is not None:
                info["support"] = supporting[0]
                info["support_observations"] = supporting[1]
        elif answer.bindings and answer.verdict == "not_observed":
            supporting = _dominant_support(answer.bindings)
            if supporting[0] is not None:
                info["rejected_support"] = supporting[0]
                info["rejected_support_observations"] = supporting[1]
        answer.stats["state"] = info
        answer.capsules_considered = scanned
        answer.detector_calls = self.detector_calls - calls_before
        answer.evidence_bytes = self._evidence_bytes(answer.bindings)
        answer.elapsed_s = time.perf_counter() - started
        return answer

    def _inventory(
        self,
        place: str,
        at_time: float | None = None,
        labels: Sequence[str] | None = None,
        strict_place: bool = False,
        per_instance: bool = False,
    ) -> tuple[list[str], list[Binding], int]:
        """List object labels detected on a support surface.

        The caller supplies an open-vocabulary candidate set.  We sample
        retained keyframes across the whole clip, find a support detection
        (table/desk/shelf), and keep object detections that sit on it.  This is
        the missing complement to object binding: a scene can answer "what is
        here" without first routing to one capsule.
        """
        if self._detector is None:
            if not self.config.late_binding:
                return [], [], 0
            self._detector = build_detector(self.perception)
        labels = tuple(
            dict.fromkeys(
                str(label).strip().lower()
                for label in (labels or self.config.inventory_labels)
                if str(label).strip()
            )
        )
        support = {str(label).strip().lower() for label in self.config.support_labels}
        ignored = support | {"person", "hand", "arm"}
        objects = tuple(label for label in labels if label not in ignored)
        if not objects or not self.store.contexts:
            return [], [], 0
        vocabulary = tuple(dict.fromkeys((*objects, *self.config.support_labels)))
        contexts = list(self.store.contexts)
        place_lower = place.strip().lower()
        best: dict[str, tuple[float, Binding]] = {}
        observations: list[Binding] = []
        hit_contexts: dict[str, set[int]] = {}
        min_hits = max(1, int(self.config.inventory_min_hits))
        persistent_confidence = float(self.config.inventory_persistent_confidence)
        scanned = 0

        def scan_context(context: ContextFrame) -> None:
            nonlocal scanned
            frame = context.image()
            if frame is None:
                return
            detections = self._detect_cached(
                frame,
                vocabulary,
                frame_index=context.frame_index,
                timestamp=context.timestamp,
                cache_tag=context.frame_index,
            )
            scanned += 1
            anchors = [
                detection
                for detection in detections
                if detection.label.strip().lower() in support
                and detection.confidence >= self.config.inventory_min_confidence
            ]
            if strict_place:
                aliases = _support_aliases(place_lower)
                anchors = [
                    detection
                    for detection in anchors
                    if any(
                        alias in detection.label.strip().lower()
                        or detection.label.strip().lower() in alias
                        for alias in aliases
                    )
                ]
            if not anchors:
                return
            anchors.sort(
                key=lambda detection: (
                    place_lower in detection.label.lower()
                    or detection.label.lower() in place_lower,
                    detection.confidence,
                ),
                reverse=True,
            )
            anchor = anchors[0]
            pad = 0.02 * max(anchor.bbox.width, anchor.bbox.height)
            for detection in detections:
                label = detection.label.strip().lower()
                if label in ignored:
                    continue
                if detection.confidence < self.config.inventory_min_confidence:
                    continue
                inside = anchor.bbox.contains_point(detection.bbox.centroid, pad=pad)
                if not inside and detection.bbox.iou(anchor.bbox) <= 0.01:
                    continue
                hit_contexts.setdefault(label, set()).add(context.frame_index)
                binding = Binding(
                    term=label,
                    label=label,
                    capsule_id="",
                    confidence=detection.confidence,
                    timestamp=context.timestamp,
                    bbox=detection.bbox,
                    support=anchor.label,
                    detector_confidence=detection.confidence,
                    provenance="inventory",
                )
                if per_instance:
                    observations.append(binding)
                previous = best.get(label)
                if previous is not None and previous[0] >= detection.confidence:
                    continue
                best[label] = (detection.confidence, binding)

        limit = max(1, int(self.config.inventory_contexts))
        max_contexts = max(limit, int(self.config.inventory_max_contexts))
        limits: list[int] = []
        current = limit
        while current < min(len(contexts), max_contexts):
            limits.append(current)
            current = min(max_contexts, current * 2)
        limits.append(min(len(contexts), max_contexts))
        seen: set[int] = set()
        for batch_limit in limits:
            if batch_limit <= 0:
                break
            indices = np.linspace(0, len(contexts) - 1, batch_limit, dtype=int)
            batch = [contexts[int(index)] for index in indices]
            if at_time is not None:
                nearest = min(
                    self.store.contexts,
                    key=lambda context: abs(context.timestamp - at_time),
                )
                if nearest not in batch:
                    batch[-1] = nearest
            for context in batch:
                if context.frame_index in seen:
                    continue
                seen.add(context.frame_index)
                scan_context(context)
            if any(len(indices) >= min_hits for indices in hit_contexts.values()):
                break
        if per_instance:
            by_time: dict[float, list[Binding]] = {}
            for binding in observations:
                by_time.setdefault(binding.timestamp, []).append(binding)
            best_clusters: list[list[Binding]] = []
            for group in by_time.values():
                clusters: list[list[Binding]] = []
                for binding in sorted(
                    group, key=lambda item: item.confidence, reverse=True
                ):
                    for cluster in clusters:
                        if binding.bbox.iou(cluster[0].bbox) >= 0.25:
                            cluster.append(binding)
                            break
                    else:
                        clusters.append([binding])
                clusters = [
                    cluster
                    for cluster in clusters
                    if len(cluster) >= min_hits
                    or max(item.confidence for item in cluster)
                    >= persistent_confidence
                ]
                if len(clusters) > len(best_clusters):
                    best_clusters = clusters
            return (
                [cluster[0].label for cluster in best_clusters],
                [cluster[0] for cluster in best_clusters],
                scanned,
            )
        ordered = sorted(
            (
                (label, item)
                for label, item in best.items()
                if item[0] >= persistent_confidence
                or len(hit_contexts.get(label, ())) >= min_hits
            ),
            key=lambda item: item[1][0],
            reverse=True,
        )
        # Two kinds of duplicate: lexical prompts for the same object
        # ("joy-con" / "joy-con controllers"), and different labels firing on
        # the same box.  Merge the former by name; suppress the latter with
        # class-agnostic NMS so a high-confidence duplicate does not survive.
        kept: list[tuple[str, tuple[float, Binding]]] = []
        for label, (confidence, binding) in ordered:
            alias = next(
                (
                    index
                    for index, (other_label, _) in enumerate(kept)
                    if label in other_label or other_label in label
                ),
                None,
            )
            if alias is not None:
                other_label, (other_confidence, other_binding) = kept[alias]
                shorter = label if len(label) < len(other_label) else other_label
                chosen = binding if confidence > other_confidence else other_binding
                chosen.label = shorter
                chosen.term = shorter
                chosen.confidence = max(confidence, other_confidence)
                kept[alias] = (
                    shorter,
                    (chosen.confidence, chosen),
                )
                continue
            overlap = next(
                (
                    index
                    for index, (_, (_, other_binding)) in enumerate(kept)
                    if binding.bbox.iou(other_binding.bbox)
                    >= self.config.inventory_nms_iou
                ),
                None,
            )
            if overlap is None:
                kept.append((label, (confidence, binding)))
        ordered = kept[: max(1, int(self.config.inventory_max_items))]
        return (
            [label for label, _ in ordered],
            [item[1][1] for item in ordered],
            scanned,
        )

    def _infer_support(self, binding: Binding) -> None:
        """Fill in a support surface for CLIP-only bindings.

        Text-image bindings know *what* something is but not *where* it rests.
        One support-only detector pass over the retained keyframe supplies the
        missing relation without another full object-detection sweep.
        """
        if binding.support or not self.store.contexts:
            return
        context = self.store.context_at(
            binding.timestamp, max_gap=self.config.context_max_gap
        )
        if context is None:
            return
        frame = context.image()
        if frame is None or self._detector is None:
            return
        detections = self._detect_cached(
            frame,
            self.config.support_labels,
            frame_index=context.frame_index,
            timestamp=context.timestamp,
            cache_tag=context.frame_index,
        )
        binding.support = self._support_for(
            detections, binding.bbox, {label.lower() for label in self.config.support_labels}
        )

    def _dominant_colour(self, binding: Binding) -> str | None:
        """Read a colour attribute from the retained context around a binding.

        Attribute questions are evidence questions too.  Rather than captioning
        the whole frame, sample the central part of the bound box, ignore
        unsaturated pixels (hands, white table, shadows), and vote over coarse
        hue bins.  A low-chroma crop falls back to black/grey/white.
        """
        if not self.store.contexts:
            return None
        context = self.store.context_at(
            binding.timestamp, max_gap=self.config.context_max_gap
        )
        if context is None:
            return None
        frame = context.image()
        if frame is None:
            return None
        height, width = frame.shape[:2]
        x1, y1, x2, y2 = binding.bbox.clipped(width, height).int_xyxy
        if x2 <= x1 or y2 <= y1:
            return None
        inset_x = int((x2 - x1) * 0.15)
        inset_y = int((y2 - y1) * 0.15)
        crop = frame[y1 + inset_y : y2 - inset_y, x1 + inset_x : x2 - inset_x]
        if crop.size == 0:
            return None
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        hue = hsv[..., 0]
        saturation = hsv[..., 1]
        value = hsv[..., 2]
        chromatic = (saturation >= self.config.colour_min_saturation) & (
            value >= self.config.colour_min_value
        )
        total = float(chromatic.size)
        if total <= 0:
            return None
        if chromatic.mean() < self.config.colour_min_chromatic_fraction:
            grey_level = float(np.median(value))
            if grey_level >= 170.0:
                return "white"
            if grey_level <= 55.0:
                return "black"
            return "grey"
        votes: dict[str, int] = {}
        for name, low, high in _COLOUR_RANGES:
            if low < high:
                mask = chromatic & (hue >= low) & (hue < high)
            else:
                mask = chromatic & ((hue >= low) | (hue < high))
            votes[name] = votes.get(name, 0) + int(mask.sum())
        name, count = max(votes.items(), key=lambda item: item[1])
        if count < 0.30 * float(chromatic.sum()):
            return None
        return name

    @staticmethod
    def _support_for(
        detections: Sequence[Any], object_box: BBox, support_set: set[str]
    ) -> str | None:
        best = SporeQueryEngine._support_with_box(
            detections, object_box, support_set
        )
        return best[0] if best is not None else None

    @staticmethod
    def _support_with_box(
        detections: Sequence[Any], object_box: BBox, support_set: set[str]
    ) -> tuple[str, BBox] | None:
        best: tuple[float, str, BBox] | None = None
        for detection in detections:
            label = detection.label.strip().lower()
            if label not in support_set:
                continue
            overlap = detection.bbox.ios(object_box)
            if overlap > 0.02:
                score = 1.0 + overlap
            else:
                ox, oy = object_box.centroid
                sx, sy = detection.bbox.centroid
                distance = math.hypot(ox - sx, oy - sy)
                reach = max(detection.bbox.width, detection.bbox.height, object_box.width)
                if distance > 2.5 * reach:
                    continue
                score = max(0.0, 1.0 - distance / (2.5 * reach))
            if score > 0 and (best is None or score > best[0]):
                best = (score, label, detection.bbox)
        return (best[1], best[2]) if best is not None else None

    @staticmethod
    def _support_under(
        detections: Sequence[Any],
        object_box: BBox,
        support_set: set[str],
        *,
        exclude_label: str | None = None,
    ) -> tuple[str, BBox] | None:
        """Choose the surface an object rests on, rejecting supports above it.

        A detector can return a shelf/cabinet box above a counter but miss the
        counter itself.  Distance-only assignment then labels a toaster as
        "on the shelf".  The object's centre must either be inside a support
        box or the support must be below that centre; a purely above object
        support is rejected.  This is a geometric constraint, not a
        clip-specific rule.

        ``exclude_label`` prevents an object whose class is also a support
        label (``box``, ``basket``) from being used as its own support.
        """
        excluded = (exclude_label or "").strip().lower()
        candidates = [
            detection
            for detection in detections
            if detection.label.strip().lower() in support_set
            and (
                not excluded
                or detection.label.strip().lower() != excluded
            )
        ]
        if not candidates:
            return None
        pad = 0.02 * max(object_box.width, object_box.height)
        containing = [
            detection
            for detection in candidates
            if detection.bbox.contains_point(object_box.centroid, pad=pad)
        ]
        if containing:
            best = max(
                containing,
                key=lambda detection: (
                    detection.bbox.iou(object_box),
                    detection.confidence,
                ),
            )
            return best.label, best.bbox
        below = [
            detection
            for detection in candidates
            if detection.bbox.centroid[1]
            >= object_box.centroid[1] - 0.05 * object_box.height
        ]
        if not below:
            return None
        return SporeQueryEngine._support_with_box(below, object_box, support_set)

    @staticmethod
    def _support_is_distant(support_box: BBox | None, object_box: BBox) -> bool:
        if support_box is None:
            return False
        if support_box.iou(object_box) >= 0.02:
            return False
        ox, oy = object_box.centroid
        sx, sy = support_box.centroid
        distance = math.hypot(ox - sx, oy - sy)
        reach = max(support_box.width, support_box.height, object_box.width)
        return distance > 1.5 * reach

    def _support_from_context(
        self, context: ContextFrame, object_box: BBox
    ) -> str | None:
        """Measure support with a support-only vocabulary.

        Target and support labels in one prompt set compete for detector
        capacity: a target can suppress the very surface under it.  Re-running
        the selected keyframe with only support labels is one call and names
        the surface without changing the object detection.
        """
        if self._detector is None or not self.config.support_labels:
            return None
        frame = context.image()
        if frame is None:
            return None
        cropped = self._support_crop(frame, object_box)
        if cropped is None:
            detector_frame = frame
            detector_box = object_box
            cache_tag: tuple[Any, ...] = ("support", context.frame_index)
        else:
            detector_frame, detector_box, crop_box = cropped
            cache_tag = ("support-crop", context.frame_index, *crop_box.int_xyxy)
        detections = self._detect_cached(
            detector_frame,
            self.config.support_labels,
            frame_index=context.frame_index,
            timestamp=context.timestamp,
            cache_tag=cache_tag,
            confidence=self.config.query_detector_confidence,
        )
        support_set = {label.lower() for label in self.config.support_labels}
        return self._support_for(detections, detector_box, support_set)

    def _support_crop(
        self, frame: np.ndarray, object_box: BBox
    ) -> tuple[np.ndarray, BBox, BBox] | None:
        """Crop around an object, returning the crop, local box, and crop box."""
        margin = max(0.0, float(self.config.support_crop_margin))
        height, width = frame.shape[:2]
        box = object_box.clipped(width, height)
        if margin <= 0.0 or box.width <= 0 or box.height <= 0:
            return None
        pad_x = int(round(box.width * margin))
        pad_y = int(round(box.height * margin))
        x1 = max(0, int(box.x1) - pad_x)
        y1 = max(0, int(box.y1) - pad_y)
        x2 = min(width, int(box.x2) + pad_x)
        y2 = min(height, int(box.y2) + pad_y)
        if x2 <= x1 or y2 <= y1:
            return None
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return None
        local_box = BBox(
            box.x1 - x1,
            box.y1 - y1,
            box.x2 - x1,
            box.y2 - y1,
        )
        return crop, local_box, BBox(x1, y1, x2, y2)

    def _attach(self, binding: Binding) -> None:
        capsule = self.store.capsules.get(binding.capsule_id)
        if capsule is None:
            return
        row = binding.as_dict()
        history = capsule.metadata.setdefault("bindings", [])
        history.append(row)
        if len(history) > 12:
            del history[:-12]
        if binding.confidence >= capsule.label_confidence:
            capsule.label = binding.label
            capsule.label_confidence = binding.confidence
            capsule.label_views = binding.views_agree

    def _apply_surface_support(self, bindings: list[Binding]) -> int:
        """Refine wall/floor supports with an optional ADE20K pass.

        The detector is good at object identity but frequently cannot name the
        surface under an object (especially ``wall`` and ``floor``).  This is
        deliberately post-assembly: it changes only the support string, never
        the object label, confidence, or provenance.
        """

        if not self.config.surface_support or not bindings or not self.store.contexts:
            return 0
        if self._surface is None:
            self._surface = SurfaceSegmenter(self.config.surface_model)
        skip = {
            "support_track",
            "scene",
            "inventory",
            "temporal_scan",
            "count_peak",
            "count_track",
            "action_scan",
        }
        changed = 0
        for binding in bindings:
            if binding.provenance in skip:
                continue
            context = self.store.context_at(binding.timestamp, max_gap=1.0)
            if context is None:
                continue
            image = context.image()
            if image is None:
                continue
            support = self._surface.support(
                image,
                binding.bbox,
                binding.label,
                binding.support,
                key=(context.frame_index, 0),
            )
            if support is not None and support != binding.support:
                binding.support = support
                changed += 1
        return changed

    def _propagate(self, source: Binding, skip: set[str]) -> list[Binding]:
        origin = self.store.capsules.get(source.capsule_id)
        if origin is None:
            return []
        extra: list[Binding] = []
        for capsule in self.store.capsules.values():
            if capsule.capsule_id in skip:
                continue
            if abs(capsule.last_seen - source.timestamp) > self.config.propagate_max_gap:
                continue
            similarity = capsule.similarity(origin.prototype)
            if similarity < self.config.propagate_similarity:
                continue
            binding = Binding(
                term=source.term,
                label=source.label,
                capsule_id=capsule.capsule_id,
                confidence=source.confidence
                * self.config.propagate_confidence
                * max(0.0, similarity),
                timestamp=capsule.last_seen,
                bbox=capsule.last_bbox or source.bbox,
                support=source.support,
                detector_confidence=0.0,
                clip_similarity=similarity,
                provenance="propagation",
            )
            self._attach(binding)
            extra.append(binding)
        extra.sort(key=lambda item: item.confidence, reverse=True)
        return extra

    # -- question answering ------------------------------------------------

    def _scan_first(
        self,
        term: str,
        at_time: float | None,
    ) -> Binding | None:
        """Forward-scan retained keyframes for the first appearance of a term.

        A temporal question ("when did … first touch X") is not answered by the
        capsule nearest the question time: the event may be long past.  SPORE's
        compressed context frames form a sparse temporal index, so scanning
        them forward finds the first evidence at a fraction of dense-video cost.
        """
        if not self.config.action_scan or not self.store.contexts:
            return None
        contexts = sorted(self.store.contexts, key=lambda item: item.timestamp)
        if at_time is not None:
            contexts = [
                context
                for context in contexts
                if context.timestamp <= at_time + 0.5
            ]
        contexts = contexts[: self.config.temporal_scan_limit]
        if not contexts:
            return None
        assert self._detector is not None
        vocabulary = [term]
        if self.config.support_labels:
            vocabulary.extend(self.config.support_labels)
        support_set = {label.lower() for label in self.config.support_labels}
        for index, context in enumerate(contexts):
            frame = context.image()
            if frame is None:
                continue
            detections = self._detect_cached(
                frame,
                vocabulary,
                frame_index=context.frame_index,
                timestamp=context.timestamp,
                cache_tag=context.frame_index,
            )
            matches = [
                detection
                for detection in detections
                if _label_matches(detection.label, term)
                and detection.confidence >= self.config.query_detector_confidence
            ]
            if not matches:
                continue
            hands = [
                BBox.from_sequence(box)
                for box in (context.metadata.get("hand_boxes") or [])
            ]
            points = [
                point
                for group in (context.metadata.get("hand_points") or [])
                for point in group
            ]
            if points:
                # A palm-sized hand box can cover a whole shelf.  Fingertips are
                # the contact evidence: an object merely visible beside a hand
                # is not being touched.
                width, height = context.metadata.get("frame_size", [640, 480])
                pad = min(10.0, 0.02 * math.hypot(float(width), float(height)))
                matches = [
                    detection
                    for detection in matches
                    if any(detection.bbox.contains_point(point, pad=pad) for point in points)
                ]
                if not matches:
                    continue
            elif hands:
                # Seeing an object on a shelf is not touching it.  A first-touch
                # answer must have the hand and the detection at the same place.
                matches = [
                    detection
                    for detection in matches
                    if max((hand.ios(detection.bbox) for hand in hands), default=0.0)
                    >= 0.05
                ]
                if not matches:
                    continue
            detection = max(matches, key=lambda item: item.confidence)
            persistence = 0.0
            if index + 1 < len(contexts):
                following = contexts[index + 1]
                if following.timestamp - context.timestamp <= 1.5:
                    next_frame = following.image()
                    if next_frame is not None:
                        next_detections = self._detect_cached(
                            next_frame,
                            vocabulary,
                            frame_index=following.frame_index,
                            timestamp=following.timestamp,
                            cache_tag=following.frame_index,
                        )
                        if any(
                            _label_matches(item.label, term)
                            and item.confidence
                            >= self.config.query_detector_confidence
                            for item in next_detections
                        ):
                            persistence = 1.0
            confidence = float(detection.confidence) * (
                0.80 + 0.20 * persistence
            )
            capsule = max(
                self.store.capsules.values(),
                key=lambda item: max(
                    (view.bbox.iou(detection.bbox) for view in item.best_views),
                    default=0.0,
                ),
                default=None,
            )
            if capsule is None:
                return None
            binding = Binding(
                term=term,
                label=detection.label.strip().lower(),
                capsule_id=capsule.capsule_id,
                confidence=confidence,
                timestamp=context.timestamp,
                bbox=detection.bbox,
                support=self._support_for(detections, detection.bbox, support_set),
                detector_confidence=float(detection.confidence),
                clip_similarity=0.0,
                views_agree=1 + int(persistence),
                views_tried=index + 2,
                provenance="temporal_scan",
            )
            self._attach(binding)
            return binding
        return None

    def _count_contexts(self, at_time: float | None) -> list[ContextFrame]:
        """Choose contexts spread over the episode for lifetime counting.

        Counting must not depend on action segmentation: a better contact
        boundary should not change how many cups are reported.  Sample the
        retained contexts on a uniform temporal grid instead of action starts,
        then add the query-time keyframe.
        """
        limit = max(1, self.config.count_contexts)
        ordered = sorted(self.store.contexts, key=lambda item: item.timestamp)
        contexts: list[ContextFrame] = []
        if ordered:
            first, last = ordered[0].timestamp, ordered[-1].timestamp
            width = max(1e-6, last - first)
            for index in range(limit):
                target = first + (index + 0.5) * width / limit
                context = min(ordered, key=lambda item: abs(item.timestamp - target))
                if all(
                    abs(context.timestamp - found.timestamp) > 0.2
                    for found in contexts
                ):
                    contexts.append(context)
        if at_time is not None and self.store.contexts:
            nearest = self.store.context_at(at_time, max_gap=self.config.context_max_gap)
            if nearest is not None and all(
                abs(nearest.timestamp - found.timestamp) > 0.2 for found in contexts
            ):
                contexts.append(nearest)
        contexts.sort(key=lambda item: item.timestamp)
        return contexts

    def _cluster_tracks(
        self, tracks: Sequence[_DetectionTrack], frame_diagonal: float
    ) -> list[list[_DetectionTrack]]:
        """Group lifetime tracks that describe the same physical place.

        Sparse action-start contexts fragment one cup seen at 20 s and again at
        40 s into separate tracks.  Before counting, merge tracks whose mean
        boxes overlap or whose centres stay within a small fraction of the
        frame diagonal.  The highest-confidence track represents each cluster.
        """
        clusters: list[list[_DetectionTrack]] = []
        for track in sorted(tracks, key=lambda item: item.mean_confidence, reverse=True):
            box = track.mean_box()
            placed = False
            for cluster in clusters:
                representative = max(cluster, key=lambda item: item.mean_confidence)
                other = representative.mean_box()
                if box.iou(other) >= self.config.count_cluster_iou:
                    cluster.append(track)
                    placed = True
                    break
                dx = box.centroid[0] - other.centroid[0]
                dy = box.centroid[1] - other.centroid[1]
                if math.hypot(dx, dy) / max(1.0, frame_diagonal) <= self.config.count_cluster_distance:
                    cluster.append(track)
                    placed = True
                    break
            if not placed:
                clusters.append([track])
        return clusters

    def _count_term(
        self,
        term: str,
        at_time: float | None = None,
    ) -> tuple[int, list[Binding]]:
        """Count distinct detector-confirmed instances across the episode.

        Counting is not ``len(bindings)``: a single capsule can be matched by
        several views, and one physical object can produce several capsules.
        Detections from action-aligned keyframes are linked into tracks first;
        only persistent or high-confidence tracks are counted.
        """
        if self._detector is None:
            return 0, []
        vocabulary = [term]
        if self.config.support_labels:
            vocabulary.extend(self.config.support_labels)

        contexts = self._count_contexts(at_time)
        tracks: list[_DetectionTrack] = []
        peak = 0
        peak_hits: list[tuple[Any, ContextFrame]] = []
        frame_diagonal = math.hypot(640.0, 480.0)
        for context in contexts:
            frame = context.image()
            if frame is None:
                continue
            detections = self._detect_cached(
                frame,
                vocabulary,
                frame_index=context.frame_index,
                timestamp=context.timestamp,
                cache_tag=context.frame_index,
            )
            frame_size = context.metadata.get("frame_size", [640, 480])
            diagonal = math.hypot(float(frame_size[0]), float(frame_size[1]))
            frame_diagonal = diagonal
            frame_hits: list[Any] = []
            for detection in detections:
                if not _label_matches(detection.label, term):
                    continue
                if detection.confidence < self.config.count_min_confidence:
                    continue
                frame_hits.append(detection)
                matched: _DetectionTrack | None = None
                matched_score = -1.0
                for track in tracks:
                    if context.timestamp - track.stamps[-1] > self.config.count_track_gap:
                        continue
                    overlap = detection.bbox.iou(track.last_box)
                    dx = detection.bbox.centroid[0] - track.last_box.centroid[0]
                    dy = detection.bbox.centroid[1] - track.last_box.centroid[1]
                    distance = math.hypot(dx, dy) / max(1.0, diagonal)
                    area_ratio = detection.bbox.area / max(1.0, track.last_box.area)
                    close = (
                        distance <= self.config.context_fusion_center
                        and 0.4 <= area_ratio <= 2.5
                    )
                    if overlap < self.config.context_fusion_iou and not close:
                        continue
                    score = overlap + 0.2 * (1.0 - min(1.0, distance / 0.35))
                    if score > matched_score:
                        matched = track
                        matched_score = score
                if matched is None:
                    matched = _DetectionTrack()
                    tracks.append(matched)
                matched.add(detection, context.timestamp, None)
            if frame_hits:
                # Open-vocabulary detectors often emit overlapping boxes for
                # the same instance.  Deduplicate within the frame before using
                # peak occupancy as an instance count, and require reasonable
                # confidence so a single frame of low-confidence noise cannot
                # inflate the count.
                kept: list[Any] = []
                for detection in sorted(
                    frame_hits, key=lambda item: item.confidence, reverse=True
                ):
                    if detection.confidence < self.config.count_peak_confidence:
                        continue
                    if all(detection.bbox.iou(other.bbox) < 0.50 for other in kept):
                        kept.append(detection)
                frame_hits = kept
            if len(frame_hits) > peak:
                peak = len(frame_hits)
                peak_hits = [(detection, context) for detection in frame_hits]

        confirmed = [
            track
            for track in tracks
            if len(track.stamps) >= 2
            or max(track.confidences, default=0.0) >= self.config.count_single_confidence
        ]
        confirmed.sort(key=lambda track: track.mean_confidence, reverse=True)
        if peak >= 2:
            # When two or more instances are visible together, that is stronger
            # evidence than a lifetime track count: sparse action-start contexts
            # fragment one moving object into several tracks.  Report the
            # detections from the peak frame and use their count.
            peak_bindings: list[Binding] = []
            for detection, context in peak_hits:
                peak_bindings.append(
                    Binding(
                        term=term,
                        label=term,
                        capsule_id="",
                        confidence=min(0.95, 0.50 + 0.40 * detection.confidence),
                        timestamp=context.timestamp,
                        bbox=detection.bbox,
                        support=None,
                        detector_confidence=float(detection.confidence),
                        clip_similarity=None,
                        views_agree=1,
                        views_tried=len(contexts),
                        provenance="count_peak",
                    )
                )
            peak_bindings.sort(key=lambda item: item.confidence, reverse=True)
            return peak, peak_bindings
        bindings: list[Binding] = []
        clusters = self._cluster_tracks(confirmed, frame_diagonal)
        for cluster in clusters:
            track = max(cluster, key=lambda item: item.mean_confidence)
            box = track.mean_box()
            capsule_id = ""
            best_fit = 0.0
            for capsule in self.store.capsules.values():
                for view in capsule.best_views:
                    coverage = view.bbox.intersection_area(box) / max(1.0, box.area)
                    tightness = min(1.0, box.area / max(1.0, view.bbox.area))
                    fit = min(1.0, coverage) * (0.35 + 0.65 * tightness)
                    if fit > best_fit:
                        best_fit = fit
                        capsule_id = capsule.capsule_id
            confidence = min(
                0.95,
                0.45
                + 0.15 * min(4, len(track.stamps))
                + 0.20 * track.mean_confidence
                + 0.04 * min(3, len(cluster) - 1),
            )
            bindings.append(
                Binding(
                    term=term,
                    label=term,
                    capsule_id=capsule_id,
                    confidence=confidence,
                    timestamp=float(np.mean(track.stamps)),
                    bbox=box,
                    support=track.best_support(),
                    detector_confidence=track.mean_confidence,
                    clip_similarity=None,
                    views_agree=sum(len(item.stamps) for item in cluster),
                    views_tried=len(contexts),
                    provenance="count_track",
                )
            )
        return len(clusters), bindings

    def _scan_actions(
        self,
        term: str,
        question: str,
        at_time: float | None,
    ) -> Binding | None:
        """Use hand-object contact events as an index into retained keyframes.

        Temporal questions ("when did … first pick up X") and activity
        questions ("what did … do with X") are poorly served by the capsule
        closest to the question time: the object may already be in hand or out
        of frame.  Action capsules record *when* a hand touched something, so
        scanning their start frames finds the first interaction directly.
        """
        if not self.config.action_scan or not self.store.actions:
            return None
        text = question.lower()
        temporal = "when did" in text or "when was" in text
        activity = text.startswith("what did") or "what did the person" in text
        if not (temporal or activity):
            return None
        actions = [
            action
            for action in self.store.actions.values()
            if action.duration >= self.config.action_scan_min_duration
            and math.hypot(*action.displacement)
            >= self.config.action_scan_min_displacement
        ]
        if not actions:
            return None
        if temporal:
            actions.sort(key=lambda action: action.start)
        else:
            target = at_time if at_time is not None else actions[-1].end
            actions.sort(
                key=lambda action: abs(0.5 * (action.start + action.end) - target)
            )
        assert self._detector is not None
        vocabulary = [term]
        if self.config.support_labels:
            vocabulary.extend(self.config.support_labels)
        support_set = {label.lower() for label in self.config.support_labels}
        for attempts, action in enumerate(
            actions[: self.config.action_scan_limit], start=1
        ):
            timestamp = action.start
            context = self.store.context_at(timestamp, max_gap=1.0)
            if context is None:
                context = self.store.context_at(
                    0.5 * (action.start + action.end), max_gap=1.0
                )
            if context is None:
                continue
            frame = context.image()
            if frame is None:
                continue
            detections = self._detect_cached(
                frame,
                vocabulary,
                frame_index=context.frame_index,
                timestamp=context.timestamp,
                cache_tag=context.frame_index,
            )
            matches = [
                detection
                for detection in detections
                if _label_matches(detection.label, term)
                and detection.confidence >= self.config.query_detector_confidence
            ]
            if not matches:
                continue
            detection = max(matches, key=lambda item: item.confidence)
            capsule_id = action.capsule_ids[0] if action.capsule_ids else ""
            capsule = self.store.capsules.get(capsule_id)
            if capsule is None:
                capsule = max(
                    self.store.capsules.values(),
                    key=lambda item: max(
                        (
                            view.bbox.iou(detection.bbox)
                            for view in item.best_views
                        ),
                        default=0.0,
                    ),
                )
            confidence = float(detection.confidence) * (
                0.70 + 0.30 * min(1.0, action.duration / 0.5)
            )
            binding = Binding(
                term=term,
                label=detection.label.strip().lower(),
                capsule_id=capsule.capsule_id,
                confidence=confidence,
                timestamp=action.start,
                bbox=detection.bbox,
                support=self._support_for(detections, detection.bbox, support_set),
                detector_confidence=float(detection.confidence),
                clip_similarity=0.0,
                views_agree=1,
                views_tried=attempts,
                provenance="action_scan",
            )
            self._attach(binding)
            return binding
        return None

    def _evidence_bytes(self, bindings: Sequence[Binding]) -> int:
        """Unique JPEG bytes attached to an answer's provenance chain.

        Counts the best capsule view and the retained context frame used by
        each binding, without double-counting evidence shared by bindings.
        This is the amount a downstream reader would need to fetch from the
        split evidence directory, not the whole store.
        """
        def blob_size(blob: Any) -> int:
            if blob is None:
                return 0
            if isinstance(blob, (bytes, bytearray)):
                return len(blob)
            if isinstance(blob, np.ndarray):
                ok, buffer = cv2.imencode(
                    ".jpg", blob, [int(cv2.IMWRITE_JPEG_QUALITY), 82]
                )
                return int(buffer.nbytes) if ok else int(blob.nbytes)
            return int(getattr(blob, "nbytes", 0))

        seen: set[tuple[str, int, int]] = set()
        total = 0
        for binding in bindings:
            capsule = self.store.capsules.get(binding.capsule_id)
            if capsule is not None:
                view = capsule.best_view
                size = blob_size(view.image) if view is not None else 0
                if size:
                    key = ("view", id(capsule), int(view.timestamp * 1000))
                    if key not in seen:
                        seen.add(key)
                        total += size
            context = self.store.context_at(
                binding.timestamp, max_gap=self.config.context_max_gap
            )
            size = blob_size(context.image_jpeg) if context is not None else 0
            if size:
                key = ("context", 0, int(context.timestamp * 1000))
                if key not in seen:
                    seen.add(key)
                    total += size
        return total

    def answer(
        self,
        question: str,
        *,
        terms: Sequence[str] | None = None,
        budget: int | None = None,
        at_time: float | None = None,
    ) -> SporeAnswer:
        start = time.perf_counter()
        calls_before = self.detector_calls
        inventory_place = self._inventory_question(question)
        if inventory_place and self.config.inventory_labels:
            labels, bindings, scanned = self._inventory(inventory_place, at_time)
            answer = SporeAnswer(question=question, terms=[inventory_place])
            answer.bindings = bindings
            answer.abstained = not labels
            answer.answer = (
                f"{', '.join(labels)} on the {inventory_place}"
                if labels
                else "not enough evidence"
            )
            answer.capsules_considered = scanned
            answer.detector_calls = self.detector_calls - calls_before
            answer.evidence_bytes = self._evidence_bytes(bindings)
            answer.stats["inventory"] = labels
            answer.elapsed_s = time.perf_counter() - start
            return answer
        scene_term = self._scene_question(question)
        if scene_term and self.config.scene_recall and self.store.scenes:
            return self._answer_scene(question, scene_term)
        state_query = (
            extract_state_query(question) if self.config.state_queries else None
        )
        if state_query is not None:
            return self._state_answer(question, state_query, at_time)
        resolved = list(terms) if terms else extract_terms(question)
        answer = SporeAnswer(question=question, terms=resolved)
        if not resolved:
            answer.elapsed_s = time.perf_counter() - start
            return answer
        total_budget = budget or self.config.query_capsules
        shared = max(2, int(math.ceil(total_budget / max(1, len(resolved)))))
        lowered_question = question.lower()
        support_qualifier = extract_support_qualifier(question)
        relation = extract_relation_qualifier(question)
        action_binding = None
        if "how many" in lowered_question and len(resolved) == 1:
            if support_qualifier:
                labels, bindings, scanned = self._inventory(
                    support_qualifier,
                    at_time,
                    labels=(resolved[0],),
                    strict_place=True,
                    per_instance=True,
                )
                matches = [
                    binding
                    for binding in bindings
                    if _label_matches(binding.label, resolved[0])
                ]
                answer.count = len(matches)
                answer.bindings = matches
                answer.abstained = not matches
                unit = resolved[0]
                if (
                    len(matches) == 1
                    and unit.endswith("s")
                    and not unit.endswith("ss")
                ):
                    unit = unit[:-1]
                answer.answer = (
                    f"{len(matches)} {unit} on the {support_qualifier}"
                    if matches
                    else "not enough evidence"
                )
                answer.capsules_considered = scanned
                answer.detector_calls = self.detector_calls - calls_before
                answer.evidence_bytes = self._evidence_bytes(matches)
                answer.stats["inventory"] = labels
                answer.stats["support_qualifier"] = support_qualifier
                answer.elapsed_s = time.perf_counter() - start
                return answer
            answer.count, answer.bindings = self._count_term(resolved[0], at_time)
        else:
            for term in resolved:
                answer.bindings.extend(self.bind(term, budget=shared, at_time=at_time))
            if len(resolved) == 1:
                if "when did" in lowered_question or "when was" in lowered_question:
                    action_binding = self._scan_first(resolved[0], at_time)
                    if action_binding is None:
                        action_binding = self._scan_actions(
                            resolved[0], question, at_time
                        )
                else:
                    action_binding = self._scan_actions(
                        resolved[0], question, at_time
                    )
        answer.bindings.sort(key=lambda item: item.confidence, reverse=True)
        if action_binding is not None:
            answer.bindings = [action_binding] + [
                item for item in answer.bindings if item is not action_binding
            ]
        surface_overrides = self._apply_surface_support(answer.bindings)
        if surface_overrides:
            answer.stats["surface_overrides"] = surface_overrides
        if support_qualifier and answer.count is None:
            before = len(answer.bindings)
            answer.bindings = [
                item
                for item in answer.bindings
                if _binding_matches_support(item, support_qualifier)
            ]
            answer.stats["support_qualifier"] = support_qualifier
            answer.stats["support_filtered"] = before - len(answer.bindings)
        if relation is not None and answer.count is None:
            anchor_bindings = self.bind(
                relation[2], budget=shared, at_time=at_time
            )
            before = len(answer.bindings)
            answer.bindings = [
                item
                for item in answer.bindings
                if _binding_matches_relation(item, anchor_bindings, relation[1])
            ]
            answer.stats["relation"] = {
                "target": relation[0],
                "relation": relation[1],
                "anchor": relation[2],
                "anchor_bindings": len(anchor_bindings),
                "filtered": before - len(answer.bindings),
            }
        answer.capsules_considered = len(
            self.route(resolved, budget=total_budget, at_time=at_time)
        )
        answer.detector_calls = self.detector_calls - calls_before
        answer.evidence_bytes = self._evidence_bytes(answer.bindings)
        answer.abstained = (
            (not answer.bindings and answer.count in (None, 0))
            or (
                answer.count is None
                and bool(answer.bindings)
                and answer.bindings[0].confidence < self.config.query_abstain_confidence
            )
        )
        colour = None
        if ("colour" in lowered_question or "color" in lowered_question) and answer.bindings:
            best_bound = next(
                (item for item in answer.bindings if item.bbox.area > 0.0), None
            )
            if best_bound is not None:
                colour = self._dominant_colour(best_bound)
        answer.answer = self._compose(
            question,
            answer.bindings,
            answer.abstained,
            count=answer.count,
            colour=colour,
        )
        if relation is not None and not answer.abstained:
            answer.answer = (
                f"{answer.answer} ({relation[1]} the {relation[2]})"
            )
        answer.elapsed_s = time.perf_counter() - start
        return answer

    def retrieve_contexts(
        self,
        question: str,
        *,
        top_k: int = 5,
        terms: Sequence[str] | None = None,
        at_time: float | None = None,
        max_timestamp: float | None = None,
        budget: int | None = None,
        min_gap_s: float = 0.75,
        chronological: bool = False,
    ) -> list[RetrievedContext]:
        """Select up to ``top_k`` retained context keyframes with zero detector calls.

        Combines label-free capsule routing (OpenCLIP term-to-crop similarity,
        contact windows, and recency/time priors) with scene-level CLIP recall.
        Intended for feeding sparse, evidence-grounded frames to a downstream
        reader such as a VLM.
        """
        if not self.store.contexts or top_k <= 0:
            return []
        resolved = list(terms) if terms else extract_terms(question)
        lowered = question.lower()
        action_focused = any(
            token in lowered
            for token in ("what did", "when did", "when was", "first", "after", "before", "next", "doing")
        )
        candidates: dict[int, RetrievedContext] = {}

        def _add_candidate(
            context: ContextFrame | None,
            score: float,
            *,
            capsule_id: str | None = None,
            reason: str,
        ) -> None:
            if context is None or not context.image_jpeg:
                return
            if max_timestamp is not None and context.timestamp > max_timestamp:
                return
            entry = candidates.get(context.frame_index)
            if entry is None:
                entry = RetrievedContext(
                    context=context,
                    score=float(score),
                    capsule_ids=[],
                    reasons=[],
                    evidence_bytes=len(context.image_jpeg),
                )
                candidates[context.frame_index] = entry
            else:
                entry.score = max(entry.score, float(score))
            if capsule_id and capsule_id not in entry.capsule_ids:
                entry.capsule_ids.append(capsule_id)
            if reason not in entry.reasons:
                entry.reasons.append(reason)

        elig_scenes = [
            scene
            for scene in self.store.scenes
            if scene.embedding is not None
            and (max_timestamp is None or scene.timestamp <= max_timestamp)
        ]
        elig_ctxs = [
            ctx
            for ctx in self.store.contexts
            if ctx.image_jpeg and (max_timestamp is None or ctx.timestamp <= max_timestamp)
        ]
        span = (
            (elig_ctxs[-1].timestamp - elig_ctxs[0].timestamp)
            if len(elig_ctxs) >= 2
            else 0.0
        )
        if span > 90.0 and len(elig_scenes) >= 12 and at_time is None:
            ctx_by_fidx = {ctx.frame_index: ctx for ctx in elig_ctxs}
            eff_gap = (
                max(min_gap_s, min(6.0, span / (max(1, top_k) * 14.0)))
                if top_k >= 3
                else min_gap_s
            )
            cleaned_q = question.strip()
            q_vec = self._embed_text(cleaned_q) if cleaned_q else None
            term_vecs = [v for t in resolved if (v := self._embed_text(t)) is not None]

            def _norm_vec(v: np.ndarray) -> np.ndarray:
                arr = np.asarray(v, dtype=np.float32).reshape(-1)
                nrm = float(np.linalg.norm(arr))
                return arr / nrm if nrm > 1e-8 else arr

            def _add_z(ctx: ContextFrame | None, delta: float, reason: str, cid: str | None = None) -> None:
                if ctx is None or not ctx.image_jpeg:
                    return
                entry = candidates.get(ctx.frame_index)
                if entry is None:
                    candidates[ctx.frame_index] = RetrievedContext(
                        context=ctx,
                        score=float(delta),
                        capsule_ids=[cid] if cid else [],
                        reasons=[reason],
                        evidence_bytes=len(ctx.image_jpeg),
                    )
                else:
                    entry.score += float(delta)
                    if cid and cid not in entry.capsule_ids:
                        entry.capsule_ids.append(cid)
                    if reason not in entry.reasons:
                        entry.reasons.append(reason)

            sc_pairs = [
                (s, c)
                for s in elig_scenes
                if (c := self.store.context_at(s.timestamp, max_gap=self.config.context_max_gap)) is not None
                and c.image_jpeg
                and (max_timestamp is None or c.timestamp <= max_timestamp)
            ]
            if sc_pairs and (q_vec is not None or term_vecs):
                sc_mat = np.stack([_norm_vec(s.embedding) for s, _ in sc_pairs])
                if q_vec is not None:
                    sims = sc_mat @ _norm_vec(q_vec)
                    z_q = (sims - sims.mean()) / max(0.012, float(sims.std()))
                    for idx, (_, ctx) in enumerate(sc_pairs):
                        _add_z(ctx, float(z_q[idx]), "scene_q_z")
                if term_vecs:
                    t_mat = np.stack([_norm_vec(tv) for tv in term_vecs])
                    tsims = sc_mat @ t_mat.T
                    tz = (tsims - tsims.mean(axis=0, keepdims=True)) / np.maximum(
                        0.012, tsims.std(axis=0, keepdims=True)
                    )
                    tbest = tz.max(axis=1)
                    for idx, (_, ctx) in enumerate(sc_pairs):
                        _add_z(ctx, 0.45 * float(tbest[idx]), "scene_term_z")

            cap_items = [
                (cap, v)
                for cap in self.store.capsules.values()
                for v in cap.best_views
                if v.embedding is not None
                and (max_timestamp is None or v.timestamp <= max_timestamp)
            ]
            if cap_items and (q_vec is not None or term_vecs):
                v_mat = np.stack([_norm_vec(v.embedding) for _, v in cap_items])
                acc_z = np.zeros(len(cap_items), dtype=np.float32)
                if q_vec is not None:
                    qs_ = v_mat @ _norm_vec(q_vec)
                    acc_z += 0.85 * (qs_ - qs_.mean()) / max(0.015, float(qs_.std()))
                if term_vecs:
                    t_mat = np.stack([_norm_vec(tv) for tv in term_vecs])
                    ts_ = v_mat @ t_mat.T
                    tz_ = (ts_ - ts_.mean(axis=0, keepdims=True)) / np.maximum(
                        0.015, ts_.std(axis=0, keepdims=True)
                    )
                    acc_z += 0.65 * tz_.max(axis=1)
                for idx, (cap, v) in enumerate(cap_items):
                    ctx = self.store.context_at(v.timestamp, max_gap=self.config.context_max_gap)
                    if ctx is not None and ctx.frame_index in ctx_by_fidx:
                        _add_z(ctx, 0.55 * float(acc_z[idx]), f"capsule:{cap.capsule_id}", cap.capsule_id)
            min_gap_s = eff_gap
        else:
            if resolved and self.store.capsules:
                term_vectors = [self._embed_text(term) for term in resolved]
                cap_budget = budget or max(self.config.query_capsules, top_k * 3)
                for _cap_score, capsule in self._route_scored(
                    term_vectors,
                    budget=cap_budget,
                    at_time=at_time,
                    use_end_prior=at_time is not None,
                ):
                    for view in capsule.best_views:
                        if max_timestamp is not None and view.timestamp > max_timestamp:
                            continue
                        context = self.store.context_at(
                            view.timestamp, max_gap=self.config.context_max_gap
                        )
                        view_sim = max(
                            (_cosine(vec, view.embedding) for vec in term_vectors if vec is not None),
                            default=0.0,
                        )
                        time_bonus = (
                            0.20 * math.exp(-abs(view.timestamp - at_time) / 3.0)
                            if at_time is not None
                            else 0.0
                        )
                        contact_bonus = 0.04 if (action_focused and capsule.contact_windows) else 0.0
                        score = float(view_sim) + 0.03 * float(view.score) + time_bonus + contact_bonus
                        _add_candidate(
                            context,
                            score,
                            capsule_id=capsule.capsule_id,
                            reason=f"capsule:{capsule.capsule_id}",
                        )

            if self.store.scenes:
                scene_vectors: list[np.ndarray] = []
                for term in resolved:
                    vec = self._scene_text_vector(term)
                    if vec is not None:
                        scene_vectors.append(vec)
                cleaned_q = question.strip()
                if cleaned_q:
                    q_vec = self._embed_text(cleaned_q)
                    if q_vec is not None:
                        scene_vectors.append(q_vec)
                for s_vec in scene_vectors:
                    for scene in elig_scenes:
                        sim = _cosine(s_vec, scene.embedding)
                        time_bonus = (
                            0.20 * math.exp(-abs(scene.timestamp - at_time) / 3.0)
                            if at_time is not None
                            else 0.0
                        )
                        context = self.store.context_at(
                            scene.timestamp, max_gap=self.config.context_max_gap
                        )
                        _add_candidate(
                            context,
                            float(sim) + time_bonus,
                            reason="scene_recall",
                        )

        if not candidates:
            # Uniform fallback over stored contexts when no capsule/scene hit exists.
            eligible = [
                ctx
                for ctx in self.store.contexts
                if max_timestamp is None or ctx.timestamp <= max_timestamp
            ]
            total = len(eligible)
            if total == 0:
                return []
            indices = sorted(
                {min(total - 1, int(round(i * (total - 1) / max(1, top_k - 1)))) for i in range(min(top_k, total))}
            )
            selected = [
                RetrievedContext(
                    context=eligible[idx],
                    score=0.0,
                    reasons=["uniform_fallback"],
                    evidence_bytes=len(eligible[idx].image_jpeg),
                )
                for idx in indices
            ]
            return selected

        ranked = sorted(candidates.values(), key=lambda item: item.score, reverse=True)
        chosen: list[RetrievedContext] = []
        for item in ranked:
            if all(abs(item.context.timestamp - prev.context.timestamp) >= min_gap_s for prev in chosen):
                chosen.append(item)
            if len(chosen) >= top_k:
                break
        if len(chosen) < top_k:
            seen_ids = {item.context.frame_index for item in chosen}
            for item in ranked:
                if item.context.frame_index in seen_ids:
                    continue
                chosen.append(item)
                seen_ids.add(item.context.frame_index)
                if len(chosen) >= top_k:
                    break
        if chronological:
            chosen.sort(key=lambda item: item.context.timestamp)
        return chosen

    def localize_moments(
        self,
        question: str,
        *,
        top_k: int = 5,
        terms: Sequence[str] | None = None,
        max_timestamp: float | None = None,
        min_gap_s: float = 0.75,
    ) -> list[TemporalMoment]:
        """Localize temporal [start, end] windows directly from indexed scene embeddings.

        Works without stored JPEGs by running causal intra-clip z-normalized
        query+term scoring, temporal NMS, and local intra-modal visual Otsu
        boundary refinement (``vis_otsu_30_18``).
        """
        if top_k <= 0 or not self.store.scenes:
            return []
        elig = [
            scene
            for scene in self.store.scenes
            if scene.embedding is not None
            and (max_timestamp is None or scene.timestamp <= max_timestamp)
        ]
        if not elig:
            return []
        elig.sort(key=lambda scene: scene.timestamp)
        ts = [float(scene.timestamp) for scene in elig]
        sc_mat = np.stack([np.asarray(scene.embedding, dtype=np.float32) for scene in elig])

        cleaned_q = question.strip()
        q_vec = self._embed_text(cleaned_q) if cleaned_q else None
        resolved = list(terms) if terms else extract_terms(question)
        term_vecs = [v for term in resolved if (v := self._embed_text(term)) is not None]
        scores = causal_z_curve(sc_mat, q_vec, term_vecs)

        span = (ts[-1] - ts[0]) if len(ts) >= 2 else 0.0
        eff_gap = (
            max(float(min_gap_s), min(6.0, span / (max(1, top_k) * 14.0)))
            if top_k >= 3 and span > 0.0
            else float(min_gap_s)
        )
        chosen_idxs = temporal_nms_indices(scores, ts, int(top_k), min_gap_s=eff_gap)
        moments: list[TemporalMoment] = []
        for idx in chosen_idxs:
            peak_t = float(ts[idx])
            start_s, end_s = visual_otsu_span(
                sc_mat,
                ts,
                peak_t,
                min_half_s=float(self.config.otsu_min_half_s),
                max_half_s=float(self.config.otsu_max_half_s),
                local_window_s=float(self.config.otsu_local_window_s),
            )
            moments.append(
                TemporalMoment(
                    start=start_s,
                    end=end_s,
                    peak=peak_t,
                    score=float(scores[idx]),
                    frame_index=int(elig[idx].frame_index),
                    reasons=("dense_scene_z", "vis_otsu"),
                )
            )
        return moments

    def _use_dense_visual_matcher(self) -> bool:
        mode = str(getattr(self.config, "visual_matcher", "auto")).lower()
        if mode == "clip":
            return False
        if mode == "dinov2":
            return True
        if self.perception.embedder.backend in {"stub", "color"}:
            return False
        if self._embedder is not None and any(
            tok in type(self._embedder).__name__.lower() for tok in ("stub", "color")
        ):
            return False
        from chronicle.perception.visual_match import is_available

        return is_available()

    def _get_visual_matcher(self) -> Any:
        if self._visual_matcher is None:
            from chronicle.perception.visual_match import DenseVisualMatcher

            self._visual_matcher = DenseVisualMatcher(
                model_name=self.config.visual_dino_model,
            )
        return self._visual_matcher

    def _route_visual_contexts(
        self,
        query_vec: np.ndarray,
        *,
        candidate_frames: int,
        max_timestamp: float | None,
    ) -> list[tuple[float, ContextFrame, list[ObjectCapsule]]]:
        """Rank retained contexts via unbiased capsule-view + scene cosine similarity."""
        context_scores: dict[int, tuple[float, ContextFrame, list[ObjectCapsule]]] = {}
        for capsule in self.store.capsules.values():
            for view in capsule.best_views:
                if view.embedding is None:
                    continue
                if max_timestamp is not None and view.timestamp > max_timestamp:
                    continue
                context = self.store.context_at(
                    view.timestamp, max_gap=self.config.context_max_gap
                )
                if context is None or not context.image_jpeg:
                    continue
                if max_timestamp is not None and context.timestamp > max_timestamp:
                    continue
                score = float(_cosine(query_vec, view.embedding))
                prev = context_scores.get(context.frame_index)
                if prev is None:
                    context_scores[context.frame_index] = (score, context, [capsule])
                else:
                    caps = prev[2] if capsule in prev[2] else prev[2] + [capsule]
                    context_scores[context.frame_index] = (max(prev[0], score), context, caps)

        for scene in self.store.scenes:
            if scene.embedding is None:
                continue
            if max_timestamp is not None and scene.timestamp > max_timestamp:
                continue
            context = self.store.context_at(
                scene.timestamp, max_gap=self.config.context_max_gap
            )
            if context is None or not context.image_jpeg:
                continue
            if max_timestamp is not None and context.timestamp > max_timestamp:
                continue
            score = float(_cosine(query_vec, scene.embedding))
            prev = context_scores.get(context.frame_index)
            if prev is None:
                context_scores[context.frame_index] = (score, context, [])
            else:
                context_scores[context.frame_index] = (max(prev[0], score), context, prev[2])

        if not context_scores and self.store.contexts:
            eligible = [
                ctx
                for ctx in self.store.contexts
                if ctx.image_jpeg and (max_timestamp is None or ctx.timestamp <= max_timestamp)
            ]
            for context in eligible[-min(candidate_frames, len(eligible)) :]:
                context_scores[context.frame_index] = (0.0, context, [])

        k_target = max(1, candidate_frames)
        ordered = sorted(
            context_scores.values(), key=lambda item: item[0], reverse=True
        )
        # First pass enforces temporal diversity (min 1.0s gap) so one burst
        # cannot consume all slots; backfill remaining highest-scoring contexts.
        ranked: list[tuple[float, ContextFrame, list[ObjectCapsule]]] = []
        picked_ids: set[int] = set()
        for item in ordered:
            ts = item[1].timestamp
            if all(abs(ts - prev[1].timestamp) >= 1.0 for prev in ranked):
                ranked.append(item)
                picked_ids.add(item[1].frame_index)
                if len(ranked) >= k_target:
                    break
        if len(ranked) < k_target:
            for item in ordered:
                if item[1].frame_index not in picked_ids:
                    ranked.append(item)
                    picked_ids.add(item[1].frame_index)
                    if len(ranked) >= k_target:
                        break
        ranked.sort(key=lambda item: item[1].timestamp)
        return ranked

    def expand_visual_track(
        self,
        query_crop: np.ndarray,
        seed_time: float,
        seed_box: BBox,
        seed_score: float,
        *,
        max_timestamp: float,
        ann_fps: float,
        video_fps: float,
        scale: float,
        max_steps: int = 25,
    ) -> tuple[list[tuple[int, BBox]], int]:
        """Expand a winning ``query_visual`` detection into a 5 fps response track."""
        center_fno = max(0, int(round(seed_time * ann_fps)))
        max_fno = max(center_fno, int(round(max_timestamp * ann_fps)))
        if not self.source or not self._use_dense_visual_matcher():
            return [(center_fno, seed_box)], 0
        matcher = self._get_visual_matcher()
        return matcher.expand_track(
            self.source,
            query_crop,
            center_fno,
            seed_box,
            seed_score,
            max_fno=max_fno,
            ann_fps=ann_fps,
            video_fps=video_fps,
            scale=scale,
            max_steps=max_steps,
            thresh_ratio=self.config.visual_heatmap_thresh,
        )

    def query_visual(
        self,
        query_crop: np.ndarray,
        *,
        candidate_frames: int | None = None,
        prefer_latest: bool = True,
        at_time: float | None = None,
        max_timestamp: float | None = None,
        min_similarity: float = 0.22,
    ) -> SporeAnswer:
        """Localise a visual object crop without class labels (e.g. Ego4D-VQ2D).

        Embeds ``query_crop`` with OpenCLIP, routes unbiasedly to retained
        context frames via capsules and scenes, and matches either via DINOv2
        dense patch-token Chamfer matching or multi-scale sliding crops.
        """
        start = time.perf_counter()
        self._ensure_backends()
        answer = SporeAnswer(question="<visual_query>", terms=["<visual_query>"])
        if query_crop is None or query_crop.size == 0 or not self.store.contexts:
            answer.elapsed_s = time.perf_counter() - start
            return answer

        k_frames = (
            int(candidate_frames)
            if candidate_frames is not None
            else int(self.config.visual_candidate_frames)
        )

        if self._use_dense_visual_matcher():
            matcher = self._get_visual_matcher()
            q_center, q_hsv, q_aspect, topk_k = matcher.encode_query(query_crop)
            routed_contexts = matcher.route_contexts(
                self.store.contexts,
                q_center,
                candidate_frames=k_frames,
                max_timestamp=max_timestamp,
            )
            scored_frames: list[tuple[float, BBox, ContextFrame]] = []
            for context in routed_contexts:
                frame = context.image()
                if frame is None:
                    continue
                sc, bx = matcher.score_frame(
                    frame,
                    q_center,
                    q_hsv,
                    q_aspect,
                    topk_k,
                    frame_index=context.frame_index,
                    thresh_ratio=self.config.visual_heatmap_thresh,
                )
                if bx is not None:
                    scored_frames.append((sc, bx, context))

            answer.stats["accessed_frames"] = len(scored_frames)
            if scored_frames:
                raw_scores = np.array([item[0] for item in scored_frames], dtype=np.float32)
                mean_sc = float(raw_scores.mean())
                std_sc = max(0.02, float(raw_scores.std()))
                peak = float(raw_scores.max())
                margin = float(self.config.visual_latest_margin)
                if prefer_latest:
                    eligible = [
                        item
                        for item in scored_frames
                        if item[0] >= max(min_similarity, peak - margin)
                    ]
                    chosen = (
                        max(eligible, key=lambda item: (item[2].timestamp, item[0]))
                        if eligible
                        else max(scored_frames, key=lambda item: item[0])
                    )
                else:
                    chosen = max(scored_frames, key=lambda item: item[0])
                win_sc, best_box, win_ctx = chosen
                if win_sc >= min_similarity:
                    score_z = (win_sc - mean_sc) / std_sc
                    answer.stats["raw_score"] = float(win_sc)
                    answer.stats["score_z"] = float(score_z)
                    answer.bindings.append(
                        Binding(
                            term="<visual_query>",
                            label="visual_target",
                            capsule_id="",
                            confidence=float(win_sc),
                            timestamp=float(win_ctx.timestamp),
                            bbox=best_box,
                            clip_similarity=float(win_sc),
                            views_agree=1,
                            views_tried=len(routed_contexts),
                            provenance="visual_dino",
                        )
                    )
            answer.evidence_bytes = self._evidence_bytes(answer.bindings)
            answer.abstained = not answer.bindings
            if answer.bindings:
                best = answer.bindings[0]
                answer.answer = f"<visual_query> at {best.timestamp:.1f}s (conf {best.confidence:.2f})"
            else:
                answer.answer = "Not observed in memory."
            answer.elapsed_s = time.perf_counter() - start
            return answer

        query_vec = self._embed_image(query_crop)
        if query_vec is None:
            answer.elapsed_s = time.perf_counter() - start
            return answer

        ranked_contexts = self._route_visual_contexts(
            query_vec,
            candidate_frames=k_frames,
            max_timestamp=max_timestamp,
        )
        answer.capsules_considered = sum(len(caps) for _, _, caps in ranked_contexts)

        # Fallback: OpenCLIP / stub sliding-window crop matcher
        query_hsv = _hsv_descriptor(query_crop)
        q_h, q_w = query_crop.shape[:2]
        q_aspect = float(q_w) / max(1.0, float(q_h))

        # 2. Score aspect-matched spatial proposals + capsule boxes on each frame.
        assert self._embedder is not None
        tracks: list[_DetectionTrack] = []
        for _ctx_prior, context, ctx_capsules in ranked_contexts:
            frame = context.image()
            if frame is None:
                continue
            f_h, f_w = frame.shape[:2]
            proposals: list[BBox] = []
            for capsule in ctx_capsules:
                for view in capsule.best_views:
                    if abs(view.timestamp - context.timestamp) <= self.config.context_max_gap:
                        proposals.append(view.bbox.clipped(f_w, f_h))
                        proposals.append(view.bbox.expanded(0.2 * max(view.bbox.width, view.bbox.height), bounds=(f_w, f_h)))
            min_dim = float(min(f_w, f_h))
            for frac in (0.42, 0.26, 0.16):
                box_h = max(24.0, min_dim * frac)
                box_w = max(24.0, min(float(f_w) * 0.85, box_h * min(2.5, max(0.4, q_aspect))))
                step_x = max(16.0, box_w * 0.65)
                step_y = max(16.0, box_h * 0.65)
                y = 0.0
                while y + box_h <= f_h + 1.0:
                    x = 0.0
                    while x + box_w <= f_w + 1.0:
                        proposals.append(BBox(x, y, x + box_w, y + box_h).clipped(f_w, f_h))
                        x += step_x
                    y += step_y
            # Deduplicate near-identical proposal boxes before batch embedding.
            deduped: list[BBox] = []
            for box in proposals:
                if box.width < 16 or box.height < 16:
                    continue
                if all(box.iou(existing) < 0.85 for existing in deduped):
                    deduped.append(box)
                if len(deduped) >= 96:
                    break
            if not deduped:
                continue
            embeddings = self._embedder.embed_crops(frame, deduped)
            best_box: BBox | None = None
            best_sim = -1.0
            for box, vec in zip(deduped, embeddings, strict=False):
                clip_sim = _cosine(query_vec, vec)
                crop = frame[int(box.y1) : int(box.y2), int(box.x1) : int(box.x2)]
                hsv_sim = _descriptor_similarity(query_hsv, _hsv_descriptor(crop))
                sim = 0.85 * clip_sim + 0.15 * hsv_sim
                if sim > best_sim:
                    best_sim = sim
                    best_box = box
            if best_box is None or best_sim < min_similarity:
                continue
            det = Detection(
                label="visual_target",
                bbox=best_box,
                confidence=float(best_sim),
                source="visual_clip",
            )
            matched: _DetectionTrack | None = None
            for track in tracks:
                if best_box.iou(track.last_box) >= 0.25:
                    matched = track
                    break
            if matched is None:
                matched = _DetectionTrack()
                tracks.append(matched)
            matched.add(det, context.timestamp, None, None)

        if tracks:
            if prefer_latest:
                global_peak = max(max(track.confidences) for track in tracks)
                eligible_floor = max(min_similarity, global_peak - 0.03)

                def _track_rank(track: _DetectionTrack) -> tuple[int, float, float]:
                    peak = max(track.confidences)
                    return (
                        1 if peak >= eligible_floor else 0,
                        track.stamps[-1],
                        peak,
                    )
            else:
                def _track_rank(track: _DetectionTrack) -> tuple[int, float, float]:
                    peak = max(track.confidences)
                    persistence = 0.85 + 0.15 * min(1.0, len(track.stamps) / 2.0)
                    return (1, peak * persistence, track.stamps[-1])

            tracks.sort(key=_track_rank, reverse=True)
            for track in tracks[: self.config.context_fusion_max_tracks]:
                latest_idx = len(track.boxes) - 1 if prefer_latest else max(
                    range(len(track.confidences)), key=lambda i: track.confidences[i]
                )
                best_box = track.boxes[latest_idx]
                best_time = track.stamps[latest_idx]
                best_conf = max(track.confidences)
                cap_id = ""
                if self.store.capsules:
                    best_cap = max(
                        self.store.capsules.values(),
                        key=lambda cap: max(
                            (view.bbox.iou(best_box) for view in cap.best_views),
                            default=0.0,
                        ),
                    )
                    cap_id = best_cap.capsule_id
                answer.bindings.append(
                    Binding(
                        term="<visual_query>",
                        label="visual_target",
                        capsule_id=cap_id,
                        confidence=float(best_conf),
                        timestamp=float(best_time),
                        bbox=best_box,
                        clip_similarity=float(best_conf),
                        views_agree=len(track.stamps),
                        views_tried=len(ranked_contexts),
                        provenance="visual_clip",
                    )
                )

        answer.evidence_bytes = self._evidence_bytes(answer.bindings)
        answer.abstained = not answer.bindings
        if answer.bindings:
            best = answer.bindings[0]
            answer.answer = f"visual_target at {best.timestamp:.1f}s"
        else:
            answer.answer = "not enough evidence"
        answer.elapsed_s = time.perf_counter() - start
        return answer

    @staticmethod
    def _compose(
        question: str,
        bindings: Sequence[Binding],
        abstained: bool,
        *,
        count: int | None = None,
        colour: str | None = None,
    ) -> str:
        lowered = question.lower()
        if lowered.startswith("how many") and count is not None and bindings:
            return f"{count} {bindings[0].term}"
        if abstained or not bindings:
            return "not enough evidence"
        best = bindings[0]
        label = best.term if best.provenance == "support_track" else best.label
        if colour and ("colour" in lowered or "color" in lowered):
            return f"{label} is {colour} at {best.timestamp:.1f}s"
        location = ""
        if best.support:
            alias = _SUPPORT_ALIASES.get(best.support)
            location = f" on the {best.support}"
            if alias and alias not in best.support:
                location += f" ({alias})"
        if lowered.startswith("where"):
            return f"{label}{location} at {best.timestamp:.1f}s"
        if lowered.startswith("how many"):
            return f"{len(bindings)} candidate(s) for {best.term} at {best.timestamp:.1f}s"
        if lowered.startswith("when did") or lowered.startswith("when was"):
            return f"first interaction with {best.label} at {best.timestamp:.1f}s"
        if lowered.startswith("what did"):
            return f"picked up or moved {best.label} at {best.timestamp:.1f}s"
        if lowered.startswith("what") and " do" in lowered:
            return f"{best.label} at {best.timestamp:.1f}s"
        return f"{best.label}{location} ({best.confidence:.2f}) at {best.timestamp:.1f}s"

