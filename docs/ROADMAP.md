# Roadmap

**Branch:** `research/spore-perception`  
**Updated:** 2026-12-04

The immediate goal is to turn SPORE from a promising efficiency result into a
defensible, general perception layer: independent evidence, transfer across
domains, and honest negative results.

## Next experiments

In priority order:

1. **Paper-grade evidence.** Add a real annotated subset or a second detector so
   the headline is not purely pseudo-GT. Report variance over seeds.
2. **Multi-domain transfer.** Extend beyond Cook, Switch and Play without tuning
   to HoloAssist z210. The four held-out Aria windows are the starting point;
   verify or fix the scene-box alignment, or add a small human-checked subset.
   Do not quote the current .061 loc@.30 as accuracy.
3. **Activity questions.** Synthesize a verb from hand motion and contact, rather
   than returning only an action-start timestamp.
4. **Fine-object detection.** Add a stronger detector path for game cards, SD
   cards, wrist straps and comfort grips, which YOLO-World misses even on hand
   crops.
5. **Evidence-byte budget.** Add an explicit budget for long video. The split
   index fixes LLM readability, but context blobs still scale with duration.

## Maintenance

- Update [`research/SPORE.md`](research/SPORE.md) and
  [`research/SPORE_PAPER.md`](research/SPORE_PAPER.md) with every experiment
  that changes a default or a headline number.
- Keep negative results and threats to validity in the record.
- Move only stable, general improvements to `main` through a clean PR or
  cherry-pick. Never force-push `main`.
- Keep the base contracts additive: [`INTEGRATION.md`](INTEGRATION.md),
  [`PERCEPTION.md`](PERCEPTION.md), [`MEMORY.md`](MEMORY.md),
  [`SEMANTICS.md`](SEMANTICS.md).
- Run the model-free test suite and the product evaluation before proposing a
  change for `main`.

## Completed on this branch

- Label-free capsule store and sparse gating.
- Query router with a hard detector budget.
- Foveal late binding and fused detection tracks.
- Context-frame retention and context-first binding.
- Temporal/action scans, counting and inventory.
- Compact split stores and evidence-byte tracking.
- Detector-free scene recall (opt-in).
- Optional support-surface head and support remeasurement.
- Grounded state answers and held-out state replications.
- Unseen-domain presence/absence calibration probes.
- Post-hoc Cook QA audit.

## Guardrails

- Do not tune prompts or thresholds to the 40 z210 questions.
- Do not copy HoloAssist annotations into the runtime graph.
- Do not add a large VLM to every frame.
- Do not replace the graph/query engine with a generic VLM.
- Do not quote 60/60, 7/40 or 5/40 as general video understanding.
- Do not push unstable experiments to `main`.
