"""Configuration, constants, and data models for SPORE."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from chronicle.perception.capsules import ContextFrame
from chronicle.types import BBox, Detection

# Words that carry no object identity in an egocentric question.  Keeping this
# list small is deliberate: query terms are supposed to come from the user, not
# from a closed vocabulary.
_STOPWORDS = frozenset(
    """
    a an the this that these those there here is are was were be been being am
    do does did doing done have has had having i you he she it we they me him
    her us them my your his its our their what which who whom whose when where
    why how many much more most some any all both each few other another such
    no nor not only own same so than too very can will just don should now
    of in on at to from by with about into over after before between under
    above below up down out off again further then once and or but if while
    person people user someone somebody thing things object objects
    """.split()
)

_PERSON_QUERY_TERMS = frozenset({"person", "persons", "people"})

_VERBS = frozenset(
    """
    pick picked picking put putting place placed placing move moved moving
    take took taken taking hold holding grab grabbed grabbing use used using
    open opened opening close closed closing press pressed pressing turn turned
    turning insert inserted inserting remove removed removing cut cutting fold
    folding unfold write wrote writing read reading switch switched switching
    lift lifted lifting drop dropped dropping hand hands arm attach attached
    attaching replace replaced replacing rotate rotated rotating slide slid
    sliding handle handled handling
    """.split()
)

_SUPPORT_LABELS = (
    "table",
    "work table",
    "countertop",
    "desk",
    "shelf",
    "floor",
    "tray",
    "box",
    "basket",
)

_SUPPORT_ALIASES = {
    "desk": "work table",
    "work table": "desk",
    "countertop": "counter top",
    "table": "countertop",
}

# Support surfaces are detector labels, not a strict ontology.  A question
# about "the table" should find the desk/work-table/countertop detection that
# actually exists in the scene instead of silently abstaining.
_SUPPORT_QUERY_ALIASES = {
    "table": ("table", "work table", "desk", "countertop", "counter top"),
    "work table": ("work table", "desk", "table"),
    "desk": ("desk", "work table", "table"),
    "countertop": ("countertop", "counter top", "table"),
    "counter": ("counter", "countertop", "counter top", "table"),
}

# Conservative lexical bridges between common query nouns and the labels an
# open-vocabulary detector actually emits.  These are not asserted as truth;
# synonym binding still requires repeated detections and CLIP agreement.
_DETECTOR_SYNONYMS = {
    "rice cooker": ("instant pot", "pressure cooker", "slow cooker"),
    "cutting board": ("chopping board", "wooden board"),
    "sofa": ("couch",),
    "couch": ("sofa",),
    "television": ("tv", "monitor"),
    "tv": ("television", "monitor"),
    "refrigerator": ("fridge",),
    "fridge": ("refrigerator",),
}

# OpenCV hue is 0..179.  Ranges are deliberately coarse: the point is a
# verifiable attribute answer from retained pixels, not a colour taxonomy.
_COLOUR_RANGES = (
    ("red", 0, 8),
    ("red", 170, 180),
    ("orange", 8, 20),
    ("yellow", 20, 35),
    ("green", 35, 85),
    ("cyan", 85, 102),
    ("blue", 102, 130),
    ("purple", 130, 158),
    ("magenta", 158, 170),
)


# ---------------------------------------------------------------------------
# Configuration and result types
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class SporeConfig:
    """Knobs for the perceiver and the query engine.

    Defaults are tuned for a 640px-wide egocentric stream on a laptop GPU.  The
    ablation switches (``use_hands``/``use_motion``/``use_saliency``,
    ``change_gate``, ``late_binding``, ``propagate_labels``) exist so each claim
    can be measured rather than asserted.
    """

    # Sampling and gating.
    sample_fps: float = 4.0
    max_width: int = 640
    change_gate: bool = True
    change_threshold: float = 0.035
    keyframe_max_gap: float = 1.2
    keyframe_min_gap: float = 0.20
    capsule_min_gap: float = 0.0
    hand_keyframe: bool = True
    hand_min_area: float = 0.004
    pan_end_keyframe: bool = True

    # Proposal sources.
    use_hands: bool = True
    hand_pad: float = 0.9
    hand_pad_scales: tuple[float, ...] = (1.0, 2.0, 3.5)
    hand_lattice_radius: float = 1.5
    hand_lattice_scale: float = 2.2
    hand_lattice_angles: tuple[float, ...] = (0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0)
    hand_slots: int = 5
    use_motion: bool = True
    motion_patch_percentile: float = 92.0
    motion_components: int = 3
    use_saliency: bool = True
    use_regions: bool = True
    use_grid: bool = True
    grid_cell: int = 48
    grid_min_saliency: float = 0.08
    region_percentile: float = 95.0
    region_kernel: int = 11
    region_max: int = 8
    saliency_peaks: int = 9
    proposal_scales: tuple[float, ...] = (0.05, 0.08, 0.12, 0.18, 0.28)
    proposal_aspects: tuple[float, ...] = (1.0, 1.5)
    candidate_limit: int = 260
    proposal_nms_iou: float = 0.38
    patches_per_keyframe: int = 8
    min_patch_px: int = 28

    # Cheap proposal ranking (no CLIP yet).
    w_detail: float = 0.30
    w_hand: float = 0.28
    w_motion: float = 0.22
    w_saturation: float = 0.10
    w_center: float = 0.16
    w_size: float = 0.06
    # Egocentric objects sit below the horizon; a small downward bias keeps
    # posters, windows and ceiling lights from eating the patch budget.
    center_prior_y: float = 0.62

    # Capsule identity.
    match_threshold: float = 0.90
    match_spatial_gate: float = 0.12
    match_max_gap: float = 2.5
    max_views: int = 5
    max_capsules: int = 300
    compact_interval: float = 1.0

    # Actions and scenes.
    action_min_duration: float = 0.15
    action_close_grace: float = 0.40
    action_merge_gap: float = 0.40
    action_scan: bool = True
    action_scan_limit: int = 12
    action_scan_min_displacement: float = 15.0
    action_scan_min_duration: float = 0.20
    temporal_scan_limit: int = 16
    scene_interval: float = 4.0
    scene_min_change: float = 0.08
    scene_max_width: int = 480
    scene_embedding: bool = True
    # Fast dense scene-index mode (zero MediaPipe / zero JPEGs for moment retrieval).
    dense_scene_only: bool = False
    dense_scene_frames: int = 400
    dense_scene_batch: int = 16
    otsu_local_window_s: float = 30.0
    otsu_min_half_s: float = 2.0
    otsu_max_half_s: float = 18.0

    # Deferred wide-field evidence: a compressed keyframe lets the query-time
    # detector see context that a tight capsule crop may have cut away.
    store_context: bool = True
    context_quality: int = 82
    context_max_frames: int = 400
    context_max_gap: float = 1.5
    context_binding: bool = True
    # If late binding routes no capsule, still look for the object directly in
    # retained keyframes.  This is useful for open-world objects that were seen
    # but never became capsules; it is opt-in because it can add detector calls.
    context_fallback: bool = False
    context_fusion: bool = True
    context_fusion_iou: float = 0.20
    context_fusion_center: float = 0.06
    context_fusion_max_tracks: int = 3
    context_fusion_box: str = "adaptive"  # "mean", "representative" or "adaptive"
    context_fusion_spread: float = 0.4
    context_sweep: bool = True
    context_sweep_frames: int = 5
    context_sweep_window: float = 2.0
    context_hand_only: bool = False
    context_min_gap: float = 0.75
    context_adaptive_gap: bool = False
    context_active_gap: float = 0.25
    context_idle_gap: float = 1.50

    # Query-time binding.
    query_capsules: int = 8
    query_views: int = 2
    query_detector_confidence: float = 0.22
    query_clip_threshold: float = 0.18
    query_strong_confidence: float = 0.72
    query_abstain_confidence: float = 0.24
    query_diversity: float = 0.28
    query_min_relevance: float = 0.10
    # Detector-free place memory.  ``scene_recall`` ranks stored scene
    # keyframes by CLIP similarity.  It is opt-in: absolute CLIP scores do not
    # separate present from absent terms, so it must not answer open-ended
    # visibility questions without external verification.
    scene_recall: bool = False
    scene_recall_top_k: int = 3
    scene_recall_min_score: float = 0.15
    # A single bare term is a poorly conditioned CLIP prompt.  Averaging a
    # small generic ensemble is free at query time (text vectors are cached)
    # and raises present/absent separation on the outdoor probe; see SPORE.md.
    scene_prompt_templates: tuple[str, ...] = (
        "{term}",
        "a photo of {term}",
        "a close-up photo of {term}",
        "the {term} in a first-person video",
        "a scene containing {term}",
        "a view of {term}",
    )
    count_contexts: int = 32
    count_min_confidence: float = 0.30
    count_single_confidence: float = 0.50
    count_peak_confidence: float = 0.45
    count_track_gap: float = 20.0
    count_cluster_distance: float = 0.12
    count_cluster_iou: float = 0.15
    colour_min_saturation: int = 45
    colour_min_value: int = 35
    colour_min_chromatic_fraction: float = 0.10
    support_labels: tuple[str, ...] = _SUPPORT_LABELS
    infer_support: bool = True
    # Re-measure a distant support with a support-only vocabulary.  The target
    # and support prompts compete for detector capacity, so a shelf can suppress
    # the countertop under an object.  Off by default: it costs one extra call
    # only on the affected binding, but is still a small post-hoc validation.
    support_remeasure: bool = False
    # Re-measure support on a crop around the object instead of the full frame.
    # The crop keeps the surface under the object while removing distant
    # surfaces that compete for detector capacity.  Zero disables cropping.
    support_crop_margin: float = 0.75
    # Optional dense surface segmentation for wall/floor support relations.
    # Off by default: it adds a small ADE20K model and a query-time forward
    # pass, but no effect when the detector already names the surface.
    surface_support: bool = False
    surface_model: str = "nvidia/segformer-b0-finetuned-ade-512-512"
    inventory_labels: tuple[str, ...] = ()
    inventory_contexts: int = 12
    inventory_max_contexts: int = 48
    inventory_min_confidence: float = 0.25
    inventory_min_hits: int = 2
    inventory_persistent_confidence: float = 0.5
    inventory_nms_iou: float = 0.7
    inventory_max_items: int = 4
    # Grounded state/absence queries.  These reuse the inventory detector but
    # ask a different question: is the named object supported by the named
    # surface at this time, did it move, and what can be said when it is not
    # observed?  A negative verdict is always "not observed", never proof of
    # absence: the detector may simply have missed the object.  Opt-in until
    # the calibration experiment is complete; the default answer path is
    # unchanged.
    state_queries: bool = False
    state_contexts: int = 32
    state_time_window: float = 2.5
    state_still_window: float = 1.5
    state_min_confidence: float = 0.30
    state_min_observations: int = 2
    # Competing labels for a query-time prompt-competition check.  YOLO-World's
    # text-conditioned features let a target-only prompt inflate a label that a
    # richer vocabulary would reject (a rice cooker scored as a kettle).  When
    # this bank is non-empty, a positive state answer is re-checked on the same
    # crop and downgraded if another label wins by ``state_verify_margin``.
    state_verify_labels: tuple[str, ...] = ()
    state_verify_margin: float = 0.05
    # Optional ADE20K surface fallback for state placements.  When the box
    # detector cannot name the surface under an object, the segmentation head
    # supplies floor/table/shelf/wall.  Off by default; it adds a forward pass
    # per scanned context and is validated post hoc.
    state_surface_support: bool = False
    # Optional fixed-label (COCO) veto for positive state answers.  An
    # open-vocabulary prompt can hallucinate a confusable object across several
    # frames; a fixed-label detector on its own classes does not.  When the
    # verifier covers the term and finds nothing above its high-precision
    # threshold, the positive answer is downgraded to not_observed.
    state_fixed_verify: bool = False
    state_fixed_model: str = "yolov8s.pt"
    state_fixed_threshold: float = 0.50
    state_fixed_floor: float = 0.05
    view_binding: bool = False
    # Detector vocabularies disagree on names for the same household object
    # (a rice cooker may only fire as ``instant pot``).  Synonym binding is an
    # opt-in last resort: it requires repeated detections in keyframes and a
    # CLIP check against the asked term, so a single spurious alias cannot
    # create evidence.
    synonym_binding: bool = False
    synonym_contexts: int = 32
    synonym_min_contexts: int = 2
    synonym_clip_threshold: float = 0.22
    # The detector's global threshold is tuned for precision on a fixed prompt
    # set.  A synonym pass can use a lower floor because persistence and CLIP
    # still gate every binding; None keeps the detector default.  The Cook
    # ablation showed that a prompt-set calibration bank was only a proxy for
    # this lower floor.
    synonym_detector_confidence: float | None = 0.22
    rescan: bool = False
    rescan_window: float = 1.0
    rescan_fps: float = 12.0
    rescan_max_frames: int = 16
    detect_cache: bool = True
    detect_cache_entries: int = 256
    late_binding: bool = True
    binding_mode: str = "detector"  # detector | clip | hybrid
    clip_prompt_templates: tuple[str, ...] = (
        "{term}",
        "a photo of a {term}",
        "a close-up photo of a {term}",
    )
    clip_negative_prompts: tuple[str, ...] = (
        "a person's hand",
        "a wooden table",
        "a blank wall",
        "a blurry image",
        "the background",
    )
    clip_negative_weight: float = 0.35
    clip_margin_center: float = 0.16
    clip_margin_slope: float = 11.0
    clip_max_view_area: float = 0.30
    propagate_labels: bool = False
    propagate_similarity: float = 0.93
    propagate_max_gap: float = 20.0
    propagate_confidence: float = 0.72
    # Visual-crop localizer (Ego4D-VQ2D).  "auto" uses DINOv2 dense patch
    # matching when timm is available with a real embedder, falling back to
    # sliding-window CLIP/stub crops otherwise.
    visual_matcher: str = "auto"  # auto | dinov2 | clip
    visual_dino_model: str = "vit_small_patch14_dinov2.lvd142m"
    visual_candidate_frames: int = 16
    visual_heatmap_thresh: float = 0.78
    visual_latest_margin: float = 0.03

    @classmethod
    def dense_nlq(cls, *, target_frames: int = 400) -> SporeConfig:
        """Zero-JPEG dense scene-index preset matching validated NLQ Phase-1a (vis_otsu_30_18)."""
        return cls(
            use_hands=False,
            use_motion=False,
            use_saliency=False,
            use_regions=False,
            use_grid=False,
            action_scan=False,
            store_context=False,
            dense_scene_only=True,
            dense_scene_frames=int(target_frames),
            scene_max_width=640,
            scene_embedding=True,
            late_binding=False,
        )


@dataclass(slots=True)
class SporeStats:
    frames_decoded: int = 0
    frames_sampled: int = 0
    keyframes: int = 0
    patches_considered: int = 0
    patches_embedded: int = 0
    capsules_created: int = 0
    views_retained: int = 0
    scene_embeddings: int = 0
    embed_calls: int = 0
    elapsed_s: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "frames_decoded": self.frames_decoded,
            "frames_sampled": self.frames_sampled,
            "keyframes": self.keyframes,
            "patches_considered": self.patches_considered,
            "patches_embedded": self.patches_embedded,
            "capsules_created": self.capsules_created,
            "views_retained": self.views_retained,
            "scene_embeddings": self.scene_embeddings,
            "embed_calls": self.embed_calls,
            "elapsed_s": round(float(self.elapsed_s), 3),
        }


@dataclass(slots=True)
class Binding:
    """One query-time label attached to a capsule when a query needs it."""

    term: str
    label: str
    capsule_id: str
    confidence: float
    timestamp: float
    bbox: BBox
    support: str | None = None
    detector_confidence: float = 0.0
    clip_similarity: float = 0.0
    views_agree: int = 0
    views_tried: int = 0
    provenance: str = "detector"

    def as_dict(self) -> dict[str, Any]:
        return {
            "term": self.term,
            "label": self.label,
            "capsule_id": self.capsule_id,
            "confidence": round(float(self.confidence), 4),
            "timestamp": round(float(self.timestamp), 3),
            "bbox": [round(float(v), 1) for v in self.bbox.xyxy],
            "support": self.support,
            "detector_confidence": round(float(self.detector_confidence), 4),
            "clip_similarity": round(float(self.clip_similarity), 4),
            "views_agree": int(self.views_agree),
            "views_tried": int(self.views_tried),
            "provenance": self.provenance,
        }

    def citation(self) -> dict[str, Any]:
        """Host-facing evidence record without host-specific types."""
        return {
            "timestamp": round(float(self.timestamp), 3),
            "capsule_id": self.capsule_id,
            "label": self.label,
            "support": self.support,
            "confidence": round(float(self.confidence), 4),
            "bbox": [round(float(value), 1) for value in self.bbox.xyxy],
            "provenance": self.provenance,
        }


@dataclass(slots=True)
class _DetectionTrack:
    """A same-class detection followed across retained keyframes."""

    boxes: list[BBox] = field(default_factory=list)
    stamps: list[float] = field(default_factory=list)
    confidences: list[float] = field(default_factory=list)
    detections: list[Detection] = field(default_factory=list)
    supports: list[str | None] = field(default_factory=list)
    support_boxes: list[BBox | None] = field(default_factory=list)

    def add(
        self,
        detection: Detection,
        timestamp: float,
        support: str | None,
        support_box: BBox | None = None,
    ) -> None:
        self.boxes.append(detection.bbox)
        self.stamps.append(float(timestamp))
        self.confidences.append(float(detection.confidence))
        self.detections.append(detection)
        self.supports.append(support)
        self.support_boxes.append(support_box)

    @property
    def last_box(self) -> BBox:
        return self.boxes[-1]

    @property
    def mean_confidence(self) -> float:
        return sum(self.confidences) / max(1, len(self.confidences))

    def mean_box(self) -> BBox:
        total = sum(self.confidences) or 1.0
        return BBox(
            sum(box.x1 * conf for box, conf in zip(self.boxes, self.confidences, strict=False)) / total,
            sum(box.y1 * conf for box, conf in zip(self.boxes, self.confidences, strict=False)) / total,
            sum(box.x2 * conf for box, conf in zip(self.boxes, self.confidences, strict=False)) / total,
            sum(box.y2 * conf for box, conf in zip(self.boxes, self.confidences, strict=False)) / total,
        )

    def best_support(self) -> str | None:
        if not self.detections:
            return None
        index = max(range(len(self.detections)), key=lambda item: self.confidences[item])
        return self.supports[index]

    def mean_pair_iou(self) -> float:
        if len(self.boxes) < 2:
            return 1.0
        total = 0.0
        count = 0
        for i, box in enumerate(self.boxes):
            for other in self.boxes[i + 1 :]:
                total += box.iou(other)
                count += 1
        return total / max(1, count)

    def temporal_score(self, at_time: float) -> float:
        weights = [math.exp(-abs(stamp - at_time) / 1.5) for stamp in self.stamps]
        total = max(1e-6, sum(weights))
        log_sum = sum(
            weight * math.log(max(1e-6, conf))
            for conf, weight in zip(self.confidences, weights, strict=False)
        )
        return math.exp(log_sum / total)


@dataclass(slots=True)
class SporeAnswer:
    question: str
    terms: list[str]
    bindings: list[Binding] = field(default_factory=list)
    answer: str = ""
    abstained: bool = True
    count: int | None = None
    verdict: str | None = None
    detector_calls: int = 0
    capsules_considered: int = 0
    evidence_bytes: int = 0
    elapsed_s: float = 0.0
    stats: dict[str, Any] = field(default_factory=dict)

    @property
    def best(self) -> Binding | None:
        return self.bindings[0] if self.bindings else None

    @property
    def citations(self) -> list[dict[str, Any]]:
        """Portable evidence rows for a host runtime (e.g. Chronicle)."""
        return [binding.citation() for binding in self.bindings]

    def as_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "terms": list(self.terms),
            "answer": self.answer,
            "abstained": self.abstained,
            "count": self.count,
            "verdict": self.verdict,
            "bindings": [binding.as_dict() for binding in self.bindings],
            "detector_calls": self.detector_calls,
            "capsules_considered": self.capsules_considered,
            "evidence_bytes": self.evidence_bytes,
            "elapsed_s": round(float(self.elapsed_s), 3),
            "stats": self.stats,
        }


@dataclass(slots=True)
class StateQuery:
    """A parsed presence/absence or state-change question.

    ``kind`` is ``presence`` ("is there an X on Y"), ``still`` ("is X still on
    Y"), or ``moved`` ("did X move").  ``place`` is only set for a known support
    surface; an unknown place falls back to the ordinary binding path.
    """

    kind: str
    term: str
    place: str | None = None
    at_time: float | None = None


@dataclass(slots=True)
class RetrievedContext:
    """A retained context keyframe selected by SPORE for downstream reading."""

    context: ContextFrame
    score: float
    capsule_ids: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    evidence_bytes: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "timestamp": round(float(self.context.timestamp), 3),
            "frame_index": int(self.context.frame_index),
            "score": round(float(self.score), 4),
            "capsule_ids": list(self.capsule_ids),
            "reasons": list(self.reasons),
            "evidence_bytes": int(self.evidence_bytes),
        }


@dataclass(slots=True)
class TemporalMoment:
    """A localized temporal window [start, end] over an indexed scene stream."""

    start: float
    end: float
    peak: float
    score: float
    frame_index: int = 0
    reasons: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "start": round(float(self.start), 3),
            "end": round(float(self.end), 3),
            "peak": round(float(self.peak), 3),
            "score": round(float(self.score), 4),
            "frame_index": int(self.frame_index),
            "reasons": list(self.reasons),
        }


@dataclass(slots=True)
class _Candidate:
    bbox: BBox
    source: str
    score: float
    detail: float
    hand_overlap: float
    motion: float
    saturation: float
    novelty: float = 0.0
    descriptor: np.ndarray | None = None


@dataclass(slots=True)
class _OpenAction:
    capsule_id: str
    hand_id: str
    start: float
    start_center: tuple[float, float]
    last_center: tuple[float, float]
    last_contact: float
    path_length: float = 0.0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


