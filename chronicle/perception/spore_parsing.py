"""Stateless question parsing, alias expansion, and spatial relation matching."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence

from chronicle.perception.spore_models import (
    _DETECTOR_SYNONYMS,
    _PERSON_QUERY_TERMS,
    _STOPWORDS,
    _SUPPORT_LABELS,
    _SUPPORT_QUERY_ALIASES,
    _VERBS,
    Binding,
    StateQuery,
)
from chronicle.types import BBox


def _label_matches(predicted: str, term: str) -> bool:
    predicted = predicted.strip().lower()
    term = term.strip().lower()
    if predicted == term:
        return True
    # Open-vocabulary models sometimes return the prompt with a qualifier
    # ("blue hex nut" for "hex nut"); accept that without accepting "cup" for
    # "cupboard" (require the term to be a meaningful substring).
    return len(term) >= 4 and term in predicted


def _support_aliases(term: str) -> tuple[str, ...]:
    """Detector labels that can satisfy a support-surface question."""
    lowered = term.strip().lower()
    return _SUPPORT_QUERY_ALIASES.get(lowered, (lowered,))


def _normalise_surface(term: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", term.strip().lower())


def extract_support_qualifier(question: str) -> str | None:
    """Extract a trailing ``on/at/in the <surface>`` qualifier.

    Only known support surfaces are returned.  This keeps phrases such as
    "on the left" from silently filtering a binding, while allowing the
    detector's surface aliases (table/work table/desk/countertop) to match.
    """
    text = re.sub(r"\s+", " ", question.strip().lower())
    if not re.search(r"\b(?:where|which|what|is|are|was|were)\b", text):
        return None
    match = re.search(
        r"\b(?:on|at|in)\s+(?:(?:the|a|an)\s+)?([a-z][a-z0-9 _-]*?)\s*[?.!]*$",
        text,
    )
    if match is None:
        return None
    surface = match.group(1).strip()
    known = set(_SUPPORT_LABELS) | set(_SUPPORT_QUERY_ALIASES)
    return surface if surface in known else None


_STATE_TIME_RE = re.compile(
    r"\b(?:at|around|near)\s+(\d+(?:\.\d+)?)\s*(?:s|sec|secs|second|seconds)\b"
)


def _known_place(phrase: str | None) -> str | None:
    """Normalise a place phrase and accept it only if the detector knows it."""
    if not phrase:
        return None
    place = phrase.strip().strip(" ?.!,")
    place = re.sub(r"^(?:the|a|an)\s+", "", place)
    known = set(_SUPPORT_LABELS) | set(_SUPPORT_QUERY_ALIASES)
    return place if place in known else None


def extract_state_query(question: str) -> StateQuery | None:
    """Parse a grounded presence/absence or state-change question.

    This deliberately covers a small, explicit set of yes/no forms so ordinary
    location, counting, and temporal questions keep their existing path.  A
    place that is not in the support ontology returns ``None`` rather than
    guessing: an unfiltered "is X everywhere" answer would be misleading.
    """
    text = re.sub(r"\s+", " ", question.strip().lower())
    if not text:
        return None
    at_time: float | None = None
    time_match = _STATE_TIME_RE.search(text)
    if time_match:
        at_time = float(time_match.group(1))
        text = (text[: time_match.start()] + " " + text[time_match.end() :]).strip()
    text = text.strip(" ?.!")
    if not text:
        return None

    moved = re.match(
        r"^(?:did|does|has|had)\s+(?:the\s+|a\s+|an\s+)?(.+?)\s+"
        r"(?:move|moved|shift|shifted)\b"
        r"(?:\s+(?:from|off)\s+(?:the\s+|a\s+|an\s+)?(.+))?$",
        text,
    )
    if moved is not None:
        term = _clean_phrase(moved.group(1))
        raw_place = moved.group(2)
        place = _known_place(raw_place) if raw_place else None
        if term and (raw_place is None or place is not None):
            return StateQuery("moved", term, place, at_time)

    still = re.match(
        r"^(?:is|are|was|were)\s+(?:the\s+|a\s+|an\s+)?(.+?)\s+still\s+"
        r"(?:(?:on|at|in)\s+(?:the\s+|a\s+|an\s+)?(.+)|there)$",
        text,
    )
    if still is not None:
        term = _clean_phrase(still.group(1))
        raw_place = still.group(2)
        place = _known_place(raw_place) if raw_place else None
        if term and (raw_place is None or place is not None):
            return StateQuery("still", term, place, at_time)

    presence = re.match(
        r"^(?:is|are|was|were)\s+(?:there\s+)?"
        r"(?:a\s+|an\s+|the\s+|any\s+)?(.+?)\s+"
        r"(?:on|at|in)\s+(?:the\s+|a\s+|an\s+)?(.+)$",
        text,
    )
    if presence is not None:
        term = _clean_phrase(presence.group(1))
        place = _known_place(presence.group(2))
        if term and place is not None:
            return StateQuery("presence", term, place, at_time)

    return None


def _term_variants(term: str) -> tuple[str, ...]:
    """Singular/plural variants used when matching a query noun to a label."""
    lowered = term.strip().lower()
    variants = [lowered]
    if len(lowered) > 3 and lowered.endswith("s") and not lowered.endswith("ss"):
        variants.append(lowered[:-1])
    return tuple(dict.fromkeys(variants))


def _canonical_support(label: str) -> str:
    """Collapse detector surface aliases to one comparison key."""
    normalised = _normalise_surface(label)
    for canonical, aliases in _SUPPORT_QUERY_ALIASES.items():
        if normalised in {_normalise_surface(alias) for alias in aliases}:
            return canonical
    return normalised


def _dominant_support(bindings: Sequence[Binding]) -> tuple[str | None, int]:
    """Return the most frequent support label and its observation count."""
    counts: dict[str, int] = {}
    raw_labels: dict[str, dict[str, int]] = {}
    for binding in bindings:
        if not binding.support:
            continue
        canonical = _canonical_support(binding.support)
        counts[canonical] = counts.get(canonical, 0) + 1
        bucket = raw_labels.setdefault(canonical, {})
        raw = binding.support.strip().lower()
        bucket[raw] = bucket.get(raw, 0) + 1
    if not counts:
        return None, 0
    canonical, count = max(counts.items(), key=lambda item: item[1])
    raw = max(raw_labels[canonical].items(), key=lambda item: item[1])[0]
    return raw, count


_RELATION_RE = re.compile(
    r"\bwhere\s+(?:is|are|was|were)\s+(?:(?:the|a|an)\s+)?"
    r"(?P<target>.+?)\s+"
    r"(?P<relation>next\s+to|near|beside|left\s+of|right\s+of|above|below)\s+"
    r"(?:(?:the|a|an)\s+)?(?P<anchor>.+?)\s*[?.!]*$"
)


def extract_relation_qualifier(question: str) -> tuple[str, str, str] | None:
    """Extract a spatial relation from ``where is <target> <rel> <anchor>``.

    Returns ``(target, relation, anchor)`` or ``None``.  This deliberately
    handles only explicit spatial phrasing; a trailing ``on the table`` is
    still handled by :func:`extract_support_qualifier`.
    """
    text = re.sub(r"\s+", " ", question.strip().lower())
    text = re.sub(r"\bwhere's\b", "where is", text)
    match = _RELATION_RE.search(text)
    if match is None:
        return None
    target = _clean_phrase(match.group("target"))
    anchor = _clean_phrase(match.group("anchor"))
    relation = re.sub(r"\s+", " ", match.group("relation")).strip()
    if not target or not anchor:
        return None
    return target, relation, anchor


def _binding_matches_support(binding: Binding, surface: str) -> bool:
    if not binding.support:
        return False
    aliases = {
        _normalise_surface(alias) for alias in _support_aliases(surface)
    }
    return _normalise_surface(binding.support) in aliases


def _binding_gap(box: BBox, other: BBox) -> float:
    """Shortest edge-to-edge distance between two boxes, in pixels."""
    dx = max(0.0, max(box.x1 - other.x2, other.x1 - box.x2))
    dy = max(0.0, max(box.y1 - other.y2, other.y1 - box.y2))
    return math.hypot(dx, dy)


def _binding_matches_relation(
    binding: Binding,
    anchors: Sequence[Binding],
    relation: str,
) -> bool:
    """Cheap geometric test for a target binding against anchor bindings.

    This is intentionally frame-relative: no camera calibration is available,
    and the feature is only used when the question explicitly names a spatial
    relation.  ``near``/``next to`` use edge distance relative to the larger
    object; directional relations additionally require the correct side.
    """
    if not anchors:
        return False
    box = binding.bbox
    anchor = min(anchors, key=lambda item: _binding_gap(box, item.bbox))
    other = anchor.bbox
    scale = max(box.width, box.height, other.width, other.height, 1.0)
    gap = _binding_gap(box, other)
    if relation == "near":
        return gap <= 1.25 * scale
    if relation in {"next to", "beside"}:
        return gap <= 0.75 * scale
    dx = box.centroid[0] - other.centroid[0]
    dy = box.centroid[1] - other.centroid[1]
    if relation == "left of":
        return dx <= -0.25 * other.width and gap <= 1.5 * scale
    if relation == "right of":
        return dx >= 0.25 * other.width and gap <= 1.5 * scale
    if relation == "above":
        return dy <= -0.25 * other.height and gap <= 1.5 * scale
    if relation == "below":
        return dy >= 0.25 * other.height and gap <= 1.5 * scale
    return False


def _query_synonyms(term: str) -> tuple[str, ...]:
    """Detector labels that may denote the queried object under another name."""
    lowered = term.strip().lower()
    return _DETECTOR_SYNONYMS.get(lowered, ())


# ---------------------------------------------------------------------------
# Question parsing
# ---------------------------------------------------------------------------


def extract_terms(question: str) -> list[str]:
    """Extract candidate object phrases from an egocentric question.

    This is intentionally a *parser*, not a vocabulary: it never maps a phrase
    onto a fixed label set.  It handles the patterns that dominate Chronicle's
    QA sets ("Where is the X?", "What did I do with the X?") and falls back to
    the last content nouns.
    """
    text = question.strip().lower()
    text = re.sub(r"[^a-z0-9\-\s']", " ", text)
    text = re.sub(r"\b(where|what|who|how)'s\b", r"\1 is", text)
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    relation = extract_relation_qualifier(question)
    if relation is not None:
        return [relation[0]]
    colour_of = re.search(
        r"\b(?:what (?:is|was) the (?:colour|color) of"
        r"|what (?:colour|color) (?:is|was)) (?:the |a |an )?(.+)$",
        text,
    )
    if colour_of:
        phrase = _clean_phrase(colour_of.group(1))
        owner = re.match(r"^([a-z]+)'s\b", phrase)
        if owner and owner.group(1) in _PERSON_QUERY_TERMS:
            phrase = owner.group(1)
        if phrase:
            return [phrase]
    patterns = (
        r"\b(?:can|could|would) you (?:please )?tell me where (?:the |a |an )?(.+?) (?:is|are|was|were)\b",
        r"\bwhere (?:is|are|was|were) (?:the |a |an )?(.+?) located\b",
        r"\bwhat (?:is|was) the (?:colour|color) of (?:the |a |an )?(.+)$",
        r"\bwhen did .*?(?:see|notice|spot|observe) (?:the |a |an )?(.+)$",
        r"\bwhen (?:was|were) (?:the |a |an )?(.+?) (?:first )?(?:touched|used|picked up|grabbed|held)\b",
        r"\bwhere did (?:the |a |an )?(.+?) end up\b",
        r"\bwhere (?:is|are|was|were) (?:the |a |an )?(.+)$",
        r"\b(?:which|what) (?:surface|place|location) (?:is|are|was|were) (?:the |a |an )?(.+?) (?:on|at|in)$",
        r"\b(?:which|what) (.+?) (?:is|are|was|were) (?:on|at|in) (?:the |a |an )?[a-z][a-z0-9 _-]*$",
        r"\b(?:is|are|was|were) (?:the |a |an )?(.+?) (?:on|at|in) (?:the |a |an )?[a-z][a-z0-9 _-]*$",
        r"\bwhere (?:did|does|do) (?:the |a |an )?(.+?) go\b",
        r"\bwhere did .*?\b(?:put|place|attach|insert|remove|open|press|replace|use|handle)\b (?:the |a |an )?(.+?)(?: at | in | on | into | after | before | with | from |$)",
        r"\bwhat did .*?\b(?:put|place|attach|insert|remove|open|press|replace|use|handle)\b (?:the |a |an )?(.+?)(?: to | into | on | after | before | at | with | from |$)",
        r"\bwhen did .*?(?:touch|pick up|grab|use|hold|open|close) (?:the |a |an )?(.+)$",
        r"\bhow many times did .*?\b(?:press|use|attach|insert|remove|open|close) (?:the |a |an )?(.+)$",
        r"\bhow many (.+?)(?: did| does| do| were| are| was| is| has| have)\b",
        r"\bhow many (.+?) (?:are|is|were|was)\b",
        r"\bwhat (?:colour|color) (?:is|are|was|were) (?:the |a |an )?(.+)$",
        r"\b(?:what|which) (?:did|do|does|is|are|was|were).*?\b(?:with|on|at|in|from|using) (?:the |a |an )?(.+)$",
        r"\b(?:pick up|picked up|put|placed|hold|holding|grab|grabbed|use|used) (?:the |a |an )?(.+)$",
        r"\b(?:find|locate|show me) (?:the |a |an )?(.+)$",
    )
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            phrase = _clean_phrase(match.group(1))
            if phrase:
                return [phrase]
            # ``person`` is deliberately a stopword for object queries: it
            # rarely identifies a specific object.  When it is the entire
            # target phrase ("Where is the person?"), however, it is a valid
            # people query and late binding can ground it like any other term.
            if any(
                word in _PERSON_QUERY_TERMS
                for word in re.findall(r"[a-z]+", match.group(1).lower())
            ):
                return ["person"]
    tokens = [token for token in text.split() if token not in _STOPWORDS and token not in _VERBS]
    if not tokens:
        return []
    # Prefer the last two content tokens: in English questions the object tends
    # to be the final noun phrase ("blue hex nut", "sd card").
    phrase = " ".join(tokens[-2:])
    return [phrase]


def _clean_phrase(phrase: str) -> str:
    phrase = phrase.strip(" ?.!,'\"")
    phrase = re.split(
        r"\b(?:at|in|on|into|after|before|with|from|to|for|during)\b", phrase
    )[0]
    phrase = re.sub(r"\b(?:start|beginning|end|first|last|initially)$", "", phrase)
    phrase = re.sub(r"\b(?:the|a|an)$", "", phrase).strip()
    tokens = [token for token in phrase.split() if token not in _STOPWORDS]
    if not tokens:
        return ""
    # Drop leading determiners/pronouns that survived.
    while tokens and tokens[0] in {"it", "them", "that", "this"}:
        tokens.pop(0)
    return " ".join(tokens[:3]).strip()
