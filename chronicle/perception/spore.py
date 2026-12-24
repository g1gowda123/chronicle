"""SPORE: label-free perception with query-time semantic binding.

This module is a thin public facade over the modular SPORE submodules:

- :mod:`chronicle.perception.spore_models`: config, stats, answer & binding dataclasses
- :mod:`chronicle.perception.spore_utils`: geometry, cropping, HSV, and NMS helpers
- :mod:`chronicle.perception.spore_parsing`: query parsing & spatial relation matching
- :mod:`chronicle.perception.spore_perceiver`: sparse causal ingest (:class:`SporePerceiver`)
- :mod:`chronicle.perception.spore_engine`: late-binding query engine (:class:`SporeQueryEngine`)
- :mod:`chronicle.perception.spore_cli`: composable Unix CLI (``spore``)
"""

from __future__ import annotations

from chronicle.perception.detector import build_detector
from chronicle.perception.embedder import build_embedder
from chronicle.perception.hands import build_hands
from chronicle.perception.spore_engine import SporeQueryEngine
from chronicle.perception.spore_models import (
    _COLOUR_RANGES,  # noqa: F401
    _DETECTOR_SYNONYMS,  # noqa: F401
    _PERSON_QUERY_TERMS,  # noqa: F401
    _STOPWORDS,  # noqa: F401
    _SUPPORT_ALIASES,  # noqa: F401
    _SUPPORT_LABELS,  # noqa: F401
    _SUPPORT_QUERY_ALIASES,  # noqa: F401
    _VERBS,  # noqa: F401
    Binding,
    RetrievedContext,
    SporeAnswer,
    SporeConfig,
    SporeStats,
    StateQuery,
    TemporalMoment,
    _Candidate,  # noqa: F401
    _DetectionTrack,  # noqa: F401
    _OpenAction,  # noqa: F401
)
from chronicle.perception.spore_parsing import (
    _binding_gap,  # noqa: F401
    _binding_matches_relation,  # noqa: F401
    _binding_matches_support,  # noqa: F401
    _canonical_support,  # noqa: F401
    _clean_phrase,  # noqa: F401
    _dominant_support,  # noqa: F401
    _known_place,  # noqa: F401
    _label_matches,  # noqa: F401
    _normalise_surface,  # noqa: F401
    _query_synonyms,  # noqa: F401
    _support_aliases,  # noqa: F401
    _term_variants,  # noqa: F401
    extract_relation_qualifier,
    extract_state_query,
    extract_support_qualifier,
    extract_terms,
)
from chronicle.perception.spore_perceiver import SporePerceiver
from chronicle.perception.spore_utils import (
    _box_hand_overlap,  # noqa: F401
    _center_prior,  # noqa: F401
    _coverage_top,  # noqa: F401
    _descriptor_similarity,  # noqa: F401
    _gray,  # noqa: F401
    _hand_priority,  # noqa: F401
    _hsv_descriptor,  # noqa: F401
    _mean_box,  # noqa: F401
    _nms,  # noqa: F401
    _norm_percentile,  # noqa: F401
    _resize_max_width,  # noqa: F401
    _stored_descriptor,  # noqa: F401
    _warp_to_current,  # noqa: F401
    view_iou_simple,
)

__all__ = [
    "Binding",
    "RetrievedContext",
    "SporeAnswer",
    "SporeConfig",
    "SporePerceiver",
    "SporeQueryEngine",
    "SporeStats",
    "StateQuery",
    "TemporalMoment",
    "build_detector",
    "build_embedder",
    "build_hands",
    "extract_relation_qualifier",
    "extract_state_query",
    "extract_support_qualifier",
    "extract_terms",
    "view_iou_simple",
]


if __name__ == "__main__":  # pragma: no cover
    from chronicle.perception.spore_cli import main

    raise SystemExit(main())
