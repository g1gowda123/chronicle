# SPORE status

**Branch:** `research/spore-perception`  
**Updated:** 2026-12-04  
**Branch point:** `1200f84`. `main` has since advanced to `b86f5aa`; this branch has not been rebased.

This page is the short status view. The experiment log is
[`research/SPORE.md`](research/SPORE.md), the paper draft is
[`research/SPORE_PAPER.md`](research/SPORE_PAPER.md), and the full history is
[`research/HANDOFF.md`](research/HANDOFF.md).

## What is implemented

- Label-free capsule store: objects, actions, scenes, text and speech capsules.
- Motion, hand and visual-change gating for sparse frame retention.
- Budgeted query-time routing and late semantic binding.
- Context-frame retention and context-first binding.
- Fused detection tracks, temporal/action scans, counting and inventory.
- Compact split stores for long clips.
- Detector-free scene recall (opt-in).
- Optional support-surface head and support remeasurement (opt-in).
- Grounded state answers (opt-in).
- Absence/presence calibration probes (diagnostic, not a verifier).

Entry points:

| Component | Location |
|---|---|
| Capsule store | `chronicle/perception/capsules.py` |
| SPORE perceiver and query engine | `chronicle/perception/spore.py` |
| Real-clip benchmark | `scripts/spore_real_bench.py` |
| Domain benchmark | `scripts/spore_domains.py` |
| Absence probes | `scripts/spore_absence*.py` |

## Headline results

These numbers come from dense YOLO-World pseudo-GT. They measure whether SPORE
retains and routes the evidence needed to recover those detections; they are
not independent open-world accuracy.

| Clip | Semantic | loc@.30 | Mean IoU | Detector calls/query | Compact store |
|---|---:|---:|---:|---:|---:|
| Cook 45 s | .70 (7/10) | 1.00 | .826 | 7.9 (dense 150) | 3.11 MB |
| Switch 34 s | .875 (7/8) | .75 | .611 | 7.4 (dense 128) | 1.95 MB |
| Play 45 s | 1.00 (4/4) | .667 | .475 | — | 3.11 MB |
| HoloAssist z210 257 s | .05 | 1.00 | .77 | 12.65 | 7.55 MB |

The z210 semantic score is intentionally low: fine objects such as game cards,
SD cards and wrist straps are not recovered reliably by YOLO-World even on hand
crops. The long-video diagnostic remains hard.

Held-out Aria domains (four 45 s windows, twelve automatic questions each):

| Metric | Value |
|---|---:|
| Semantic agreement | 1.000 (48/48) |
| loc@.30 | .875 |
| Mean IoU | .681 |
| Detector calls/query | 4.46 |

Those questions and reference boxes are generated from dense YOLO-World, so this
is a retention/routing result. The independent Aria scene boxes are not yet
usable as strict ground truth.

Operational measurements:

- Ingest: roughly 19–27 s for a 34–45 s clip.
- First-touch cup: 4.6 s, against an annotated 4.5 s.
- Steady-state query latency: ~201 ms mean / 151 ms median at 7.9 calls after
  warmup.
- Compact stores: 4.7–7.7 MB for the tested clips.

## What the results mean

SPORE is **not an accuracy improvement** over the base perception path in the
current comparison. On the hand-written QA it scores Cook 7/10 and Switch 7/8;
the base path scores Cook 8/10 and Switch 7/8. Play is new on this branch.

Its measured advantage is compute and storage: roughly 5–8 detector calls per
query instead of 128–150 dense calls, with a small capsule store. Ingest is not
free.

## Known limitations and negative results

- All headline clip numbers use dense pseudo-GT, not human annotation.
- The held-out Aria checks are not independent; the scene-box projection is not
  verified against the preview stream.
- Fine-object detection remains unsolved for the HoloAssist diagnostic.
- The Cook failures are a shelf/countertop support error and a plate-destination
  tracking error; do not tune on Cook.
- A post-hoc Cook audit found two silver-label errors. The original .70 stays
  the comparable headline; the audited diagnostic is .90, including a genuine
  action-grounding miss for “what is the person slicing?”.
- Absence verification is not solved: absolute CLIP scores do not separate
  absent from present terms reliably.
- Scene recall is opt-in and only ranks a term assumed present.
- The support-surface head is opt-in; it fixes some wall/floor cases but
  overrides a truncated TV on `play_3`.
- No real annotated subset or second detector has been added yet.

## Source of truth

- Design and experiments: [`research/SPORE.md`](research/SPORE.md)
- Paper draft: [`research/SPORE_PAPER.md`](research/SPORE_PAPER.md)
- State answers: [`research/STATE.md`](research/STATE.md)
- Held-out domains: [`research/DOMAINS.md`](research/DOMAINS.md)
- Absence probes: [`research/ABSENCE.md`](research/ABSENCE.md)
- QA audit: [`research/QA_AUDIT.md`](research/QA_AUDIT.md)
- History and environment: [`research/HANDOFF.md`](research/HANDOFF.md)
