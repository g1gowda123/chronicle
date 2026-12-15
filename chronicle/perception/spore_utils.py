"""Stateless image, geometry, NMS, and descriptor helpers for SPORE."""

from __future__ import annotations

import math
from collections.abc import Sequence

import cv2
import numpy as np

from chronicle.perception.capsules import ObjectCapsule, SporeView, _cosine
from chronicle.perception.spore_models import _Candidate
from chronicle.types import BBox, HandObservation, MotionEstimate


def _resize_max_width(frame: np.ndarray, max_width: int) -> tuple[np.ndarray, float]:
    height, width = frame.shape[:2]
    if max_width <= 0 or width <= max_width:
        return frame, 1.0
    scale = max_width / float(width)
    resized = cv2.resize(
        frame,
        (max_width, max(1, int(round(height * scale)))),
        interpolation=cv2.INTER_AREA,
    )
    return resized, scale


def _gray(frame: np.ndarray) -> np.ndarray:
    if frame.ndim == 2:
        return frame
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def _center_prior(width: int, height: int, cy_ratio: float = 0.62) -> np.ndarray:
    ys, xs = np.mgrid[0:height, 0:width].astype(np.float32)
    cx, cy = width / 2.0, cy_ratio * height
    diagonal = math.hypot(cx, cy) + 1e-6
    distance = np.hypot(xs - cx, ys - cy) / diagonal
    return np.clip(1.0 - distance, 0.0, 1.0)


def _warp_to_current(
    previous_gray: np.ndarray,
    current_shape: tuple[int, int],
    motion: MotionEstimate,
) -> np.ndarray | None:
    """Warp the previous gray frame into the current camera pose."""
    if not motion.valid or previous_gray.shape[:2] != current_shape:
        return None
    height, width = current_shape
    matrix = cv2.getRotationMatrix2D(
        (width / 2.0, height / 2.0), -math.degrees(motion.theta), 1.0
    )
    matrix[0, 2] += float(motion.dx)
    matrix[1, 2] += float(motion.dy)
    return cv2.warpAffine(
        previous_gray,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def _hsv_descriptor_from_hsv(
    hsv_crop: np.ndarray, bins: tuple[int, int, int] = (8, 4, 4)
) -> np.ndarray:
    if hsv_crop is None or hsv_crop.size == 0:
        return np.zeros(int(np.prod(bins)), dtype=np.float32)
    histogram = cv2.calcHist(
        [hsv_crop],
        [0, 1, 2],
        None,
        list(bins),
        [0, 180, 0, 256, 0, 256],
    ).reshape(-1)
    norm = float(np.linalg.norm(histogram))
    if norm > 0:
        histogram /= norm
    return histogram.astype(np.float32)


def _hsv_descriptor(image: np.ndarray, bins: tuple[int, int, int] = (8, 4, 4)) -> np.ndarray:
    if image is None or image.size == 0:
        return np.zeros(int(np.prod(bins)), dtype=np.float32)
    return _hsv_descriptor_from_hsv(cv2.cvtColor(image, cv2.COLOR_BGR2HSV), bins=bins)



def _hand_priority(candidates: Sequence[_Candidate], limit: int) -> list[_Candidate]:
    """Choose hand crops that cover object directions, not just high scores.

    The palm box is small and a held object (knife, spatula, bottle) extends
    to one side.  A plain top-k over hand crops collapses onto the same side,
    so reserve one crop per cardinal direction plus the widest context crop.
    """
    hand_candidates = [candidate for candidate in candidates if candidate.source.startswith("hand")]
    priority: list[_Candidate] = []
    pads = [candidate for candidate in hand_candidates if candidate.source.startswith("hand:pad")]
    if pads:
        priority.append(max(pads, key=lambda candidate: candidate.bbox.area))
    for angle in (0, 90, 180, 270):
        options = [
            candidate for candidate in hand_candidates if candidate.source == f"hand:{angle}"
        ]
        if options:
            priority.append(max(options, key=lambda candidate: candidate.score))
    for candidate in sorted(hand_candidates, key=lambda item: item.score, reverse=True):
        if all(candidate is not existing for existing in priority):
            priority.append(candidate)
    return priority[:limit]


def _coverage_top(
    candidates: Sequence[_Candidate],
    limit: int,
    cell: int,
    min_distance: float | None = None,
    hand_slots: int = 5,
) -> list[_Candidate]:
    """Spread the patch budget over the frame.

    One candidate per grid cell is not enough: a strong horizontal edge can
    win several adjacent cells with near-identical boxes.  Enforce a minimum
    centre distance as well so eight patches cover eight *places*, not eight
    scales of the same texture.

    Hand boxes get reserved slots: a held object usually extends well beyond
    the palm box (a knife, a spatula), so the hand context is sampled at
    several scales instead of competing with crisp static regions.
    """
    selected: list[_Candidate] = []
    used: set[tuple[int, int]] = set()
    cell = max(1, cell)
    spacing = 1.8 * cell if min_distance is None else min_distance
    hand_priority = _hand_priority(candidates, hand_slots)
    selected_ids: set[int] = set()
    for candidate in hand_priority:
        if len(selected) >= limit:
            return selected
        if any(candidate.bbox.iou(other.bbox) >= 0.65 for other in selected):
            continue
        cx, cy = candidate.bbox.centroid
        used.add((int(cx) // cell, int(cy) // cell))
        selected.append(candidate)
        selected_ids.add(id(candidate))
    for candidate in candidates:
        if id(candidate) in selected_ids or candidate.source.startswith("hand"):
            continue
        if len(selected) >= limit:
            return selected
        cx, cy = candidate.bbox.centroid
        key = (int(cx) // cell, int(cy) // cell)
        if key in used:
            continue
        if any(
            math.hypot(cx - other.bbox.centroid[0], cy - other.bbox.centroid[1]) < spacing
            for other in selected
        ):
            continue
        # A repeated texture (brick line, window frame, tiled floor) produces
        # many high-detail boxes with identical appearance.  Embedding each
        # one wastes the budget on a single capsule.
        if candidate.descriptor is not None and any(
            other.descriptor is not None
            and _descriptor_similarity(candidate.descriptor, other.descriptor) >= 0.985
            for other in selected
        ):
            continue
        used.add(key)
        selected.append(candidate)
        if len(selected) >= limit:
            return selected
    if len(selected) < limit:
        for candidate in candidates:
            if candidate in selected:
                continue
            selected.append(candidate)
            if len(selected) >= limit:
                break
    return selected


def _nms(candidates: list[_Candidate], threshold: float) -> list[_Candidate]:
    if not candidates:
        return []
    boxes = np.array(
        [
            [candidate.bbox.x1, candidate.bbox.y1, candidate.bbox.x2, candidate.bbox.y2]
            for candidate in candidates
        ],
        dtype=np.float32,
    )
    scores = np.array([candidate.score for candidate in candidates], dtype=np.float32)
    order = np.argsort(-scores, kind="stable")
    areas = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(
        0.0, boxes[:, 3] - boxes[:, 1]
    )
    kept: list[int] = []
    while order.size:
        current = int(order[0])
        kept.append(current)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(boxes[current, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[current, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[current, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[current, 3], boxes[rest, 3])
        intersection = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[current] + areas[rest] - intersection
        iou = np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)
        order = rest[iou < threshold]
    return [candidates[index] for index in kept]


def _norm_percentile(values: np.ndarray, percentile: float = 95.0) -> float:
    if values.size == 0:
        return 1.0
    return max(1e-6, float(np.percentile(values, percentile)))


def _mean_box(values: np.ndarray, bbox: BBox) -> float:
    height, width = values.shape[:2]
    x1, y1, x2, y2 = bbox.clipped(width, height).int_xyxy
    if x2 <= x1 or y2 <= y1:
        return 0.0
    return float(np.mean(values[y1:y2, x1:x2]))


def _integral_mean_box(integral: np.ndarray, bounds: tuple[int, int], bbox: BBox) -> float:
    width, height = bounds
    x1, y1, x2, y2 = bbox.clipped(width, height).int_xyxy
    area = (x2 - x1) * (y2 - y1)
    if area <= 0:
        return 0.0
    total = float(integral[y2, x2] - integral[y1, x2] - integral[y2, x1] + integral[y1, x1])
    return total / float(area)


def _box_hand_overlap(box: BBox, hands: Sequence[HandObservation]) -> float:
    best = 0.0
    for hand in hands:
        best = max(best, box.ios(hand.bbox))
    return best


def _descriptor_similarity(first: np.ndarray | None, second: np.ndarray | None) -> float:
    if first is None or second is None:
        return 0.0
    return _cosine(first, second)


def _stored_descriptor(capsule: ObjectCapsule) -> np.ndarray | None:
    payload = capsule.metadata.get("descriptor")
    if not payload:
        return None
    try:
        return np.asarray(payload, dtype=np.float32)
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Perceiver
# ---------------------------------------------------------------------------



def view_iou_simple(first: SporeView, second: SporeView) -> float:
    return first.bbox.iou(second.bbox)


