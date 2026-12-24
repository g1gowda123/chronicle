"""Sparse causal ingest and capsule creation (:class:`SporePerceiver`)."""

from __future__ import annotations

import logging
import math
import os
import sys
import time
from collections.abc import Sequence
from typing import Any

import cv2
import numpy as np

from chronicle.perception.capsules import (
    ActionCapsule,
    CapsuleStore,
    ContextFrame,
    ObjectCapsule,
    SceneCapsule,
    SporeView,
)
from chronicle.perception.config import PerceptionConfig
from chronicle.perception.embedder import EmbeddingService
from chronicle.perception.embedder import build_embedder as _default_build_embedder
from chronicle.perception.hands import BaseHands
from chronicle.perception.hands import build_hands as _default_build_hands
from chronicle.perception.motion import AffineMotionEstimator
from chronicle.perception.sources import VideoSource
from chronicle.perception.spore_models import (
    SporeConfig,
    SporeStats,
    _Candidate,
    _OpenAction,
)
from chronicle.perception.spore_utils import (
    _box_hand_overlap,
    _center_prior,
    _coverage_top,
    _gray,
    _hsv_descriptor_from_hsv,
    _integral_mean_box,
    _nms,
    _norm_percentile,
    _resize_max_width,
    _stored_descriptor,
    _warp_to_current,
)
from chronicle.types import BBox, HandObservation, MotionEstimate

LOGGER = logging.getLogger(__name__)


def build_embedder(config: PerceptionConfig, *, source_name: str = "") -> EmbeddingService:
    facade = sys.modules.get("chronicle.perception.spore")
    fn = getattr(facade, "build_embedder", None) if facade is not None else None
    return (
        fn(config, source_name=source_name)
        if callable(fn) and fn is not build_embedder
        else _default_build_embedder(config, source_name=source_name)
    )


def build_hands(config: PerceptionConfig, *, source_name: str = "") -> BaseHands:
    facade = sys.modules.get("chronicle.perception.spore")
    fn = getattr(facade, "build_hands", None) if facade is not None else None
    return (
        fn(config, source_name=source_name)
        if callable(fn) and fn is not build_hands
        else _default_build_hands(config, source_name=source_name)
    )



class SporePerceiver:
    """Build a label-free capsule store from a video source.

    Example::

        perceiver = SporePerceiver()
        store = perceiver.ingest("data/real/holoassist_switch_34s.mp4")
        print(perceiver.stats.as_dict())
    """

    def __init__(
        self,
        config: SporeConfig | None = None,
        perception: PerceptionConfig | None = None,
        *,
        embedder: EmbeddingService | None = None,
        hands: BaseHands | None = None,
        motion: AffineMotionEstimator | None = None,
    ) -> None:
        self.config = config or SporeConfig()
        self.perception = perception or PerceptionConfig()
        self._embedder = embedder
        self._hands = hands
        self._motion = motion or AffineMotionEstimator(self.perception.motion)
        self._owns_embedder = embedder is None
        self._owns_hands = hands is None
        self.store = CapsuleStore()
        self.stats = SporeStats()
        self._previous_gray: np.ndarray | None = None
        self._last_keyframe_t = -1e9
        self._last_capsule_t = -1e9
        self._last_interaction_t = -1e9
        self._last_scene_t = -1e9
        self._last_compact_t = -1e9
        self._open_actions: dict[str, _OpenAction] = {}
        self._frame_size = (640, 480)
        self._center_cache: tuple[tuple[int, int, float], np.ndarray] | None = None

    # -- lifecycle ---------------------------------------------------------

    def _ensure_backends(self, source_name: str) -> None:
        if self._embedder is None:
            self._embedder = build_embedder(self.perception, source_name=source_name)
        if self._hands is None and self.config.use_hands:
            self._hands = build_hands(self.perception, source_name=source_name)

    def close(self) -> None:
        if self._owns_embedder and self._embedder is not None:
            self._embedder.close()
        if self._owns_hands and self._hands is not None:
            self._hands.close()
        self._embedder = None
        self._hands = None

    def __enter__(self) -> SporePerceiver:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    # -- ingest ------------------------------------------------------------

    def ingest(
        self,
        source: Any,
        *,
        max_frames: int | None = None,
        fps_override: float | None = None,
        source_name: str = "",
    ) -> CapsuleStore:
        """Consume ``source`` and return the capsule store.

        ``source`` accepts everything :class:`VideoSource` accepts: a path, a
        camera index, or an iterable of frames.
        """
        start_time = time.perf_counter()
        self._ensure_backends(source_name)
        if self.config.dense_scene_only:
            return self._ingest_dense_scenes(
                source,
                start_time=start_time,
                max_frames=max_frames,
                fps_override=fps_override,
            )
        stream = VideoSource(source, fps_override=fps_override)
        fps = float(stream.fps or 0.0)
        stride = max(1, int(round(fps / max(0.1, self.config.sample_fps)))) if fps else 1
        stream._stride = stride
        try:
            for frame, timestamp, raw_index in stream:
                if max_frames is not None and raw_index >= max_frames:
                    break
                if raw_index % stride:
                    continue
                self.stats.frames_decoded = raw_index + 1
                if os.environ.get("SPORE_PROGRESS") and self.stats.frames_decoded % 200 == 0:
                    print(
                        f"[spore] decoded={self.stats.frames_decoded}"
                        f" sampled={self.stats.frames_sampled}"
                        f" keyframes={self.stats.keyframes}"
                        f" capsules={len(self.store.capsules)}"
                        f" t={float(timestamp):.1f}s",
                        flush=True,
                    )
                self._consume_frame(frame, float(timestamp), raw_index)
        finally:
            stream.close()
        self._close_all_actions()
        self.store.consolidate_actions(self.config.action_merge_gap)
        # Compaction is a batch cleanup, not a per-frame operation.  Running
        # it inside the ingest loop made long clips quadratic in capsule count.
        self._compact(0.0, force=True)
        self.stats.elapsed_s = time.perf_counter() - start_time
        return self.store

    def _ingest_dense_scenes(
        self,
        source: Any,
        *,
        start_time: float,
        max_frames: int | None = None,
        fps_override: float | None = None,
    ) -> CapsuleStore:
        """Fast uniform scene-index ingest (no hands, motion, capsules, or JPEGs)."""
        stream = VideoSource(source, fps_override=fps_override)
        target_n = max(1, int(self.config.dense_scene_frames))
        total_f = int(stream.frame_count or 0)
        if max_frames is not None and total_f > 0:
            total_f = min(total_f, int(max_frames))
        if total_f > 0:
            wanted_set = set(np.linspace(0, total_f - 1, min(target_n, total_f), dtype=int).tolist())
            sampled_frames = []
            sampled_ts = []
            sampled_idx = []
            try:
                idx = 0
                fps = float(stream.fps or 30.0)
                if stream._capture is not None:
                    while True:
                        if idx >= total_f:
                            break
                        if idx not in wanted_set:
                            if not stream._capture.grab():
                                break
                            idx += 1
                            continue
                        ok, frame = stream._capture.read()
                        if not ok or frame is None:
                            break
                        pos_ms = float(stream._capture.get(cv2.CAP_PROP_POS_MSEC))
                        ts = pos_ms / 1000.0 if pos_ms > 0 else idx / max(1e-3, fps)
                        resized, _ = _resize_max_width(frame, self.config.scene_max_width)
                        sampled_frames.append(resized)
                        sampled_ts.append(float(ts))
                        sampled_idx.append(int(idx))
                        self.stats.frames_decoded = idx + 1
                        if len(sampled_frames) >= len(wanted_set):
                            break
                        idx += 1
                else:
                    for frame, timestamp, raw_index in stream:
                        if max_frames is not None and raw_index >= max_frames:
                            break
                        self.stats.frames_decoded = raw_index + 1
                        if raw_index in wanted_set:
                            resized, _ = _resize_max_width(frame, self.config.scene_max_width)
                            sampled_frames.append(resized)
                            sampled_ts.append(float(timestamp))
                            sampled_idx.append(int(raw_index))
            finally:
                stream.close()
        else:
            fps = float(stream.fps or 0.0)
            stride = max(1, int(round(fps / max(0.1, self.config.sample_fps)))) if fps else 1
            stream._stride = stride
            sampled_frames = []
            sampled_ts = []
            sampled_idx = []
            try:
                for frame, timestamp, raw_index in stream:
                    if max_frames is not None and raw_index >= max_frames:
                        break
                    self.stats.frames_decoded = raw_index + 1
                    resized, _ = _resize_max_width(frame, self.config.scene_max_width)
                    sampled_frames.append(resized)
                    sampled_ts.append(float(timestamp))
                    sampled_idx.append(int(raw_index))
            finally:
                stream.close()

        self.stats.frames_sampled = len(sampled_frames)
        self.stats.keyframes = len(sampled_frames)
        embeddings: np.ndarray | None = None
        if sampled_frames and self.config.scene_embedding and self._embedder is not None:
            if hasattr(self._embedder, "embed_scenes"):
                embeddings = self._embedder.embed_scenes(
                    sampled_frames, batch_size=int(self.config.dense_scene_batch)
                )
            elif hasattr(self._embedder, "embed_images"):
                embeddings = self._embedder.embed_images(sampled_frames)
            else:
                embeddings = np.stack([self._embedder.embed_image(f) for f in sampled_frames])
            self.stats.scene_embeddings = len(sampled_frames)

        for idx, (ts, fidx) in enumerate(zip(sampled_ts, sampled_idx, strict=True)):
            vec = embeddings[idx] if embeddings is not None else None
            self.store.add_scene(
                SceneCapsule(
                    timestamp=ts,
                    frame_index=fidx,
                    score=0.0,
                    embedding=vec,
                    image=None,
                    metadata={"mode": "dense_scene_only"},
                )
            )
        self.stats.elapsed_s = time.perf_counter() - start_time
        return self.store

    def _consume_frame(
        self,
        frame: np.ndarray,
        timestamp: float,
        frame_index: int,
    ) -> None:
        frame, _ = _resize_max_width(frame, self.config.max_width)
        height, width = frame.shape[:2]
        self._frame_size = (width, height)
        self.stats.frames_sampled += 1

        hands: list[HandObservation] = []
        if self._hands is not None and self.config.use_hands:
            try:
                hands = self._hands.detect(frame, frame_index, timestamp)
            except Exception as exc:  # pragma: no cover - backend guard
                LOGGER.debug("hand detection failed: %s", exc)
                hands = []

        hand_boxes = [hand.bbox for hand in hands]
        motion = self._motion.estimate(frame, exclude=hand_boxes, timestamp=timestamp)
        gray = _gray(frame)
        residual, change = self._change_signal(gray, motion)

        keyframe = self._is_keyframe(timestamp, change, hands, motion, frame_index)
        if keyframe:
            self.stats.keyframes += 1
            self._last_keyframe_t = timestamp
            self._extract_frame(frame, gray, residual, motion, hands, timestamp, frame_index)

        self._update_actions(hands, timestamp)
        self._maybe_scene(frame, timestamp, frame_index, change)
        self._previous_gray = gray

    def _grid_boxes(
        self,
        saliency: np.ndarray,
        bounds: tuple[int, int],
    ) -> list[BBox]:
        """One tight box per grid cell around its most object-like blob."""
        width, height = bounds
        cell = max(24, int(self.config.grid_cell))
        boxes: list[BBox] = []
        for y0 in range(0, height, cell):
            for x0 in range(0, width, cell):
                patch = saliency[y0 : min(height, y0 + cell), x0 : min(width, x0 + cell)]
                if patch.size == 0:
                    continue
                peak = float(patch.max())
                if peak < self.config.grid_min_saliency:
                    continue
                mask = patch >= peak * 0.62
                ys, xs = np.nonzero(mask)
                if len(xs) < 12:
                    continue
                bx1, bx2 = int(xs.min()) + x0, int(xs.max()) + x0 + 1
                by1, by2 = int(ys.min()) + y0, int(ys.max()) + y0 + 1
                pad = 0.10 * max(bx2 - bx1, by2 - by1) + 2
                box = BBox(bx1 - pad, by1 - pad, bx2 + pad, by2 + pad).clipped(width, height)
                if box.width < self.config.min_patch_px * 0.6 or box.height < self.config.min_patch_px * 0.6:
                    continue
                if box.area > 0.09 * width * height:
                    continue
                boxes.append(box)
        return boxes

    def _region_boxes(
        self, detail: np.ndarray, bounds: tuple[int, int], *, threshold: float | None = None
    ) -> list[BBox]:
        """Tight boxes around compact high-detail blobs."""
        width, height = bounds
        if detail.size == 0:
            return []
        thresh = (
            float(threshold)
            if threshold is not None
            else float(np.percentile(detail[::2, ::2], self.config.region_percentile))
        )
        mask = (detail >= thresh).astype(np.uint8)
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (self.config.region_kernel, self.config.region_kernel)
        )
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        count, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        boxes: list[BBox] = []
        frame_area = float(width * height)
        for index in range(1, count):
            x, y, w, h, area = stats[index]
            if area < max(60, 0.0006 * frame_area):
                continue
            if area > 0.10 * frame_area or w < 10 or h < 10:
                continue
            aspect = w / max(1.0, h)
            if aspect < 0.22 or aspect > 4.5:
                continue
            pad = 0.16 * max(w, h)
            boxes.append(
                BBox.from_xywh(x - pad, y - pad, w + 2 * pad, h + 2 * pad).clipped(width, height)
            )
        boxes.sort(key=lambda box: box.area, reverse=True)
        return boxes[: self.config.region_max]

    def _change_signal(
        self, gray: np.ndarray, motion: MotionEstimate
    ) -> tuple[np.ndarray | None, float]:
        if self._previous_gray is None:
            return None, 0.0
        warped = _warp_to_current(self._previous_gray, gray.shape[:2], motion)
        reference = warped if warped is not None else self._previous_gray
        if reference.shape[:2] != gray.shape[:2]:
            reference = cv2.resize(reference, (gray.shape[1], gray.shape[0]))
        difference = cv2.absdiff(gray, reference)
        # Erode one pixel to suppress resampling sparkle along edges.
        difference = cv2.erode(difference, np.ones((3, 3), np.uint8))
        change = float(np.mean(difference)) / 255.0
        return difference, change

    def _is_keyframe(
        self,
        timestamp: float,
        change: float,
        hands: Sequence[HandObservation],
        motion: MotionEstimate,
        frame_index: int,
    ) -> bool:
        if frame_index == 0 or self._previous_gray is None:
            return True
        if timestamp - self._last_keyframe_t < self.config.keyframe_min_gap:
            return False
        if not self.config.change_gate:
            return True
        if change >= self.config.change_threshold:
            return True
        if timestamp - self._last_keyframe_t >= self.config.keyframe_max_gap:
            return True
        if (
            self.config.pan_end_keyframe
            and motion.transition == "pan_end"
            and timestamp - self._last_keyframe_t >= self.config.keyframe_min_gap
        ):
            return True
        if self.config.hand_keyframe and hands:
            height, width = self._frame_size[1], self._frame_size[0]
            area = max(hand.bbox.area for hand in hands) / max(1.0, width * height)
            if (
                area >= self.config.hand_min_area
                and timestamp - self._last_interaction_t >= self.config.keyframe_min_gap
            ):
                self._last_interaction_t = timestamp
                return True
        return False

    # -- proposals ---------------------------------------------------------

    def _extract_frame(
        self,
        frame: np.ndarray,
        gray: np.ndarray,
        residual: np.ndarray | None,
        motion: MotionEstimate,
        hands: Sequence[HandObservation],
        timestamp: float,
        frame_index: int,
    ) -> None:
        if self.config.store_context and (hands or not self.config.context_hand_only):
            last_context = (
                self.store.contexts[-1].timestamp if self.store.contexts else -1e9
            )
            if self.config.context_adaptive_gap:
                min_gap = (
                    self.config.context_active_gap
                    if self._open_actions
                    else self.config.context_idle_gap
                )
            else:
                min_gap = self.config.context_min_gap
            if timestamp - last_context >= min_gap:
                ok, buffer = cv2.imencode(
                    ".jpg",
                    frame,
                    [int(cv2.IMWRITE_JPEG_QUALITY), int(self.config.context_quality)],
                )
                if ok:
                    height, width = frame.shape[:2]
                    self.store.add_context(
                        ContextFrame(
                            timestamp=timestamp,
                            frame_index=frame_index,
                            image_jpeg=buffer.tobytes(),
                            metadata={
                                "frame_size": [width, height],
                                "hands": len(hands),
                                "hand_boxes": [
                                    [
                                        int(hand.bbox.x1),
                                        int(hand.bbox.y1),
                                        int(hand.bbox.x2),
                                        int(hand.bbox.y2),
                                    ]
                                    for hand in hands
                                ],
                                "hand_points": [
                                    [
                                        [int(point[0]), int(point[1])]
                                        for point in hand.fingertips()
                                    ]
                                    for hand in hands
                                ],
                            },
                        ),
                        max_frames=self.config.context_max_frames,
                    )
        if timestamp - self._last_capsule_t < float(self.config.capsule_min_gap):
            return
        self._last_capsule_t = timestamp
        candidates = self._proposals(frame, gray, residual, hands)
        self.stats.patches_considered += len(candidates)
        if not candidates:
            return
        selected = _coverage_top(
            candidates,
            self.config.patches_per_keyframe,
            self.config.grid_cell,
            hand_slots=self.config.hand_slots,
        )
        boxes = [candidate.bbox for candidate in selected]
        assert self._embedder is not None
        embeddings = self._embedder.embed_crops(frame, boxes)
        self.stats.embed_calls += 1
        self.stats.patches_embedded += len(boxes)
        height, width = frame.shape[:2]
        diagonal = math.hypot(width, height)

        for candidate, embedding in zip(selected, embeddings, strict=False):
            if embedding is None or float(np.linalg.norm(embedding)) <= 1e-9:
                continue
            view = SporeView(
                timestamp=timestamp,
                frame_index=frame_index,
                bbox=candidate.bbox,
                score=candidate.score,
                embedding=np.asarray(embedding, dtype=np.float32),
                image=self._crop(frame, candidate.bbox),
                source=candidate.source,
                sharpness=candidate.detail,
                hand_overlap=candidate.hand_overlap,
                motion=candidate.motion,
                novelty=candidate.novelty,
                metadata={"frame_size": [width, height], "change": round(float(candidate.motion), 4)},
            )
            capsule = self.store.match(
                view.embedding,
                timestamp,
                view.bbox,
                threshold=self.config.match_threshold,
                spatial_gate=self.config.match_spatial_gate,
                max_gap=self.config.match_max_gap,
                frame_diagonal=diagonal,
            )
            if capsule is None:
                capsule = self.store.add_capsule(
                    timestamp, view, max_views=self.config.max_views
                )
                self.stats.capsules_created += 1
            else:
                retained = capsule.add_view(view)
                if retained:
                    self.stats.views_retained += 1
            self._update_descriptor(capsule, candidate.descriptor)
        if (
            self.config.max_capsules > 0
            and len(self.store.capsules) > self.config.max_capsules + 80
        ):
            self.store.evict_to(self.config.max_capsules)

    def _proposals(
        self,
        frame: np.ndarray,
        gray: np.ndarray,
        residual: np.ndarray | None,
        hands: Sequence[HandObservation],
    ) -> list[_Candidate]:
        height, width = gray.shape[:2]
        bounds = (width, height)
        detail = self._detail_map(gray)
        hsv_full = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        saturation = hsv_full[:, :, 1].astype(np.float32) / 255.0
        detail_scale = _norm_percentile(detail[::2, ::2])
        detail_norm = np.clip(detail / detail_scale, 0.0, 2.0) / 2.0
        cache_key = (width, height, float(self.config.center_prior_y))
        if self._center_cache is not None and self._center_cache[0] == cache_key:
            center = self._center_cache[1]
        else:
            center = _center_prior(width, height, self.config.center_prior_y)
            self._center_cache = (cache_key, center)
        saliency = (0.65 * detail_norm + 0.35 * saturation) * (0.55 + 0.45 * center)
        detail_int = cv2.integral(detail)
        sat_int = cv2.integral(saturation)
        res_int = cv2.integral(residual) if residual is not None else None
        boxes: list[tuple[BBox, str]] = []

        if self.config.use_hands:
            for hand in hands:
                extent = max(hand.bbox.width, hand.bbox.height)
                for scale in self.config.hand_pad_scales:
                    pad = self.config.hand_pad * scale * extent
                    boxes.append((hand.bbox.expanded(pad, bounds=bounds), f"hand:pad{scale:g}"))
                # A held object usually extends to one side of the palm (a
                # knife, a spatula, a bottle).  Sample a small polar lattice
                # around the hand so the object gets its own tight-ish crop
                # instead of hiding inside one enormous hand box.
                cx, cy = hand.bbox.centroid
                side = self.config.hand_lattice_scale * extent
                for angle in self.config.hand_lattice_angles:
                    radians = math.radians(angle)
                    offset = self.config.hand_lattice_radius * extent
                    shifted = BBox.from_xywh(
                        cx + offset * math.cos(radians) - side / 2.0,
                        cy + offset * math.sin(radians) - side / 2.0,
                        side,
                        side,
                    ).clipped(width, height)
                    boxes.append((shifted, f"hand:{int(angle)}"))

        if self.config.use_motion and residual is not None:
            for box in self._motion_boxes(residual, bounds):
                boxes.append((box, "motion"))

        if self.config.use_saliency:
            for box in self._saliency_boxes(saliency, bounds):
                boxes.append((box, "saliency"))

        if self.config.use_regions:
            reg_thresh = (
                detail_scale
                if abs(self.config.region_percentile - 95.0) < 1e-6
                else None
            )
            for box in self._region_boxes(detail, bounds, threshold=reg_thresh):
                boxes.append((box, "region"))

        if self.config.use_grid:
            for box in self._grid_boxes(saliency, bounds):
                boxes.append((box, "grid"))

        candidates: list[_Candidate] = []
        for box, source in boxes:
            box = box.clipped(width, height)
            if box.width < self.config.min_patch_px or box.height < self.config.min_patch_px:
                continue
            detail_value = _integral_mean_box(detail_int, bounds, box) / detail_scale
            saturation_value = _integral_mean_box(sat_int, bounds, box)
            motion_value = (
                _integral_mean_box(res_int, bounds, box) / 255.0 if res_int is not None else 0.0
            )
            hand_value = _box_hand_overlap(box, hands)
            cx, cy = box.centroid
            center_value = max(
                0.0,
                1.0
                - math.hypot(
                    cx - width / 2.0,
                    cy - self.config.center_prior_y * height,
                )
                / (math.hypot(width, height) / 2.0),
            )
            size_value = min(1.0, box.area / max(1.0, 0.12 * width * height))
            score = (
                self.config.w_detail * min(2.0, detail_value)
                + self.config.w_hand * hand_value
                + self.config.w_motion * min(3.0, motion_value * 12.0)
                + self.config.w_saturation * saturation_value
                + self.config.w_center * center_value
                + self.config.w_size * size_value
            )
            candidate = _Candidate(
                bbox=box,
                source=source,
                score=float(score),
                detail=float(detail_value),
                hand_overlap=float(hand_value),
                motion=float(motion_value),
                saturation=float(saturation_value),
            )
            candidates.append(candidate)

        candidates = _nms(candidates, self.config.proposal_nms_iou)[: self.config.candidate_limit]
        for candidate in candidates:
            x1, y1, x2, y2 = candidate.bbox.clipped(width, height).int_xyxy
            candidate.descriptor = _hsv_descriptor_from_hsv(hsv_full[y1:y2, x1:x2])
        self._annotate_novelty(candidates)
        # Novelty is a tie-breaker, not a reason to ignore contact.
        candidates.sort(key=lambda item: item.score + 0.10 * item.novelty, reverse=True)
        return candidates

    def _motion_boxes(self, residual: np.ndarray, bounds: tuple[int, int]) -> list[BBox]:
        width, height = bounds
        threshold = max(14.0, float(np.percentile(residual, self.config.motion_patch_percentile)))
        mask = (residual >= threshold).astype(np.uint8) * 255
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        ranked = sorted(contours, key=cv2.contourArea, reverse=True)
        boxes: list[BBox] = []
        for contour in ranked[: self.config.motion_components]:
            x, y, w, h = cv2.boundingRect(contour)
            if w * h < self.config.min_patch_px**2:
                continue
            pad = 0.18 * max(w, h)
            boxes.append(
                BBox.from_xywh(x - pad, y - pad, w + 2 * pad, h + 2 * pad).clipped(width, height)
            )
        return boxes

    def _saliency_boxes(
        self,
        saliency: np.ndarray,
        bounds: tuple[int, int],
    ) -> list[BBox]:
        width, height = bounds
        saliency = cv2.GaussianBlur(saliency.astype(np.float32), (5, 5), 0)
        peak_radius = max(6, int(round(min(width, height) * 0.07)))
        work = saliency.copy()
        boxes: list[BBox] = []
        for _ in range(self.config.saliency_peaks):
            _, value, _, location = cv2.minMaxLoc(work)
            if value <= 1e-6:
                break
            cx, cy = location
            for scale in self.config.proposal_scales:
                side = scale * min(width, height)
                for aspect in self.config.proposal_aspects:
                    box_width = side * aspect
                    box_height = side / max(1e-6, math.sqrt(aspect))
                    boxes.append(
                        BBox.from_xywh(
                            cx - box_width / 2.0,
                            cy - box_height / 2.0,
                            box_width,
                            box_height,
                        ).clipped(width, height)
                    )
            cv2.circle(work, (cx, cy), peak_radius, 0.0, -1)
        return boxes

    def _annotate_novelty(self, candidates: list[_Candidate]) -> None:
        if not candidates:
            return
        stored = [
            descriptor
            for capsule in self.store.candidates()
            if (descriptor := _stored_descriptor(capsule)) is not None
        ]
        if not stored:
            for candidate in candidates:
                candidate.novelty = 1.0
            return
        valid = [candidate for candidate in candidates if candidate.descriptor is not None]
        if not valid:
            return
        memory = np.stack(stored).astype(np.float32)
        query = np.stack(
            [np.asarray(candidate.descriptor, dtype=np.float32) for candidate in valid]
        )
        memory_norm = np.linalg.norm(memory, axis=1, keepdims=True)
        query_norm = np.linalg.norm(query, axis=1, keepdims=True)
        similarity = (query @ memory.T) / np.maximum(1e-12, query_norm * memory_norm.T)
        best = np.clip(similarity.max(axis=1), 0.0, 1.0)
        for candidate, value in zip(valid, best, strict=True):
            candidate.novelty = float(1.0 - value)

    def _update_descriptor(self, capsule: ObjectCapsule, descriptor: np.ndarray | None) -> None:
        if descriptor is None:
            return
        current = _stored_descriptor(capsule)
        if current is None:
            capsule.metadata["descriptor"] = [round(float(v), 5) for v in descriptor]
            return
        blended = 0.7 * current + 0.3 * descriptor
        norm = float(np.linalg.norm(blended))
        if norm > 0:
            blended /= norm
        capsule.metadata["descriptor"] = [round(float(v), 5) for v in blended]

    @staticmethod
    def _detail_map(gray: np.ndarray) -> np.ndarray:
        laplacian = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
        return cv2.GaussianBlur(np.abs(laplacian), (5, 5), 0)

    @staticmethod
    def _crop(frame: np.ndarray, box: BBox) -> np.ndarray | None:
        height, width = frame.shape[:2]
        x1, y1, x2, y2 = box.clipped(width, height).int_xyxy
        if x2 <= x1 or y2 <= y1:
            return None
        crop = frame[y1:y2, x1:x2]
        return crop.copy() if crop.size else None

    # -- actions -----------------------------------------------------------

    def _find_contact_capsule(
        self, hand: HandObservation, timestamp: float
    ) -> ObjectCapsule | None:
        if not self.store.capsules:
            return None
        best: tuple[float, ObjectCapsule] | None = None
        palm = hand.palm_center
        for capsule in self.store.capsules.values():
            evidence = 0.0
            for view in capsule.best_views:
                if timestamp - view.timestamp > 2.0:
                    continue
                overlap = view.bbox.ios(hand.bbox)
                if overlap > 0.05:
                    evidence = max(evidence, 0.6 + 0.4 * min(1.0, overlap * 3.0))
                elif view.bbox.contains_point(palm, pad=0.15 * max(view.bbox.width, view.bbox.height)):
                    evidence = max(evidence, 0.55)
            if capsule.last_bbox is not None and timestamp - capsule.last_seen <= 1.0:
                overlap = capsule.last_bbox.ios(hand.bbox)
                if overlap > 0.05:
                    evidence = max(evidence, 0.5 + 0.4 * min(1.0, overlap * 3.0))
            if evidence > 0.0 and (best is None or evidence > best[0]):
                best = (evidence, capsule)
        return best[1] if best is not None else None

    def _update_actions(self, hands: Sequence[HandObservation], timestamp: float) -> None:
        touched: set[str] = set()
        for index, hand in enumerate(hands):
            hand_id = f"hand-{index}"
            capsule = self._find_contact_capsule(hand, timestamp)
            if capsule is None:
                continue
            touched.add(hand_id)
            capsule.add_contact(timestamp, merge_gap=0.6)
            center = hand.palm_center
            action = self._open_actions.get(hand_id)
            if action is not None and action.capsule_id == capsule.capsule_id:
                action.path_length += math.hypot(
                    center[0] - action.last_center[0], center[1] - action.last_center[1]
                )
                action.last_center = center
                action.last_contact = timestamp
            else:
                if action is not None:
                    self._close_action(hand_id, timestamp)
                self._open_actions[hand_id] = _OpenAction(
                    capsule_id=capsule.capsule_id,
                    hand_id=hand_id,
                    start=timestamp,
                    start_center=center,
                    last_center=center,
                    last_contact=timestamp,
                )
        for hand_id, action in list(self._open_actions.items()):
            if hand_id in touched:
                continue
            if timestamp - action.last_contact > self.config.action_close_grace:
                self._close_action(hand_id, action.last_contact)

    def _close_action(self, hand_id: str, timestamp: float) -> None:
        action = self._open_actions.pop(hand_id, None)
        if action is None:
            return
        duration = max(0.0, timestamp - action.start)
        if duration < self.config.action_min_duration:
            return
        displacement = (
            action.last_center[0] - action.start_center[0],
            action.last_center[1] - action.start_center[1],
        )
        capsule = ActionCapsule(
            action_id=self.store.new_action_id(),
            start=action.start,
            end=timestamp,
            hand_id=action.hand_id,
            capsule_ids=[action.capsule_id],
            displacement=displacement,
            hand_speed=action.path_length / max(1e-6, duration),
            metadata={"path_length": round(action.path_length, 2)},
        )
        self.store.add_action(capsule)

    def _close_all_actions(self) -> None:
        for hand_id, action in list(self._open_actions.items()):
            self._close_action(hand_id, action.last_contact)

    # -- scenes and compaction --------------------------------------------

    def _maybe_scene(
        self, frame: np.ndarray, timestamp: float, frame_index: int, change: float
    ) -> None:
        if timestamp - self._last_scene_t < self.config.scene_interval and change < self.config.scene_min_change:
            return
        if timestamp - self._last_scene_t < self.config.keyframe_min_gap:
            return
        self._last_scene_t = timestamp
        image, _ = _resize_max_width(frame, self.config.scene_max_width)
        embedding = None
        if self.config.scene_embedding and self._embedder is not None:
            try:
                embedding = self._embedder.embed_scene(image)
                self.stats.scene_embeddings += 1
            except Exception as exc:  # pragma: no cover - backend guard
                LOGGER.debug("scene embedding failed: %s", exc)
        self.store.add_scene(
            SceneCapsule(
                timestamp=timestamp,
                frame_index=frame_index,
                score=change,
                embedding=embedding,
                image=image,
                metadata={"change": round(float(change), 4)},
            )
        )

    def _compact(self, timestamp: float, *, force: bool = False) -> None:
        if len(self.store.capsules) <= self.config.max_capsules:
            return
        if not force and timestamp - self._last_compact_t < self.config.compact_interval:
            return
        self._last_compact_t = timestamp
        capsules = list(self.store.capsules.values())
        best_pair: tuple[float, ObjectCapsule, ObjectCapsule] | None = None
        for index, first in enumerate(capsules):
            for second in capsules[index + 1 :]:
                if first.last_bbox is None or second.last_bbox is None:
                    continue
                # Cheap spatial gate before the 512-D similarity scan.  On
                # long clips most pairs are disjoint, so this turns an
                # O(n^2) embedding comparison into an O(n^2) box test.
                if first.last_bbox.iou(second.last_bbox) < 0.2:
                    continue
                similarity = first.similarity(second.prototype)
                if similarity < self.config.propagate_similarity:
                    continue
                if best_pair is None or similarity > best_pair[0]:
                    best_pair = (similarity, first, second)
        if best_pair is not None:
            _, first, second = best_pair
            for view in second.best_views:
                first.add_view(view)
            for start, end in second.contact_windows:
                first.contact_windows.append((start, end))
            first.contact_windows.sort()
            first.observations += second.observations
            first.last_seen = max(first.last_seen, second.last_seen)
            if first.last_bbox is None:
                first.last_bbox = second.last_bbox
            del self.store.capsules[second.capsule_id]
        # Merging alone cannot bound a long clip: background patches rarely
        # overlap, so the store would stay above the cap.  Evict by retained
        # interaction evidence instead of silently growing without limit.
        self.store.evict_to(self.config.max_capsules)


