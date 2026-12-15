# Roadmap

**Branch:** `research/spore-perception`  
**Updated:** 2026-12-15 (`spore-eval-v3`)

The immediate goal is to turn SPORE from a promising efficiency result into a
defensible, general perception layer: independent evidence, transfer across
domains, and honest negative results.

## Next experiments

In priority order:

1. **Modularize `spore_engine.py`:** Split the ~3,800-line query engine into dedicated VLM retrieval, VQ2D localization, and late-binding detection modules, and remove remaining hackathon identifiers (`RoleDEventRecorder`, `test_role_a_*`).
2. **Real-time ingest (~`1.7–3×` -> `>=5×`):** Replace sequential OpenCV FFmpeg decoding with hardware NVDEC / PyAV keyframe seek, and offer a MediaPipe-free uniform VQ2D ingest preset (`task-594` showed gating is neutral on VQ2D).
3. **Full Ego4D val & multi-seed NLQ:** Scale from the 50 VQ2D / 30 NLQ splits to full validation splits and test temporal multi-hop prompts beyond single-turn CLIP lookup.
4. **Rolling TTL & privacy controls:** Enforce bounded 24h rolling retention over `_evidence/` JPEGs (`183.0 MB/hr`).
5. **Chronicle (`main`) upstreaming:** Sync stable ingest speedups (`F.interpolate` GPU FP16, `cap.grab()`, hysteresis `evict_to`) and `densest-gap` eviction cleanly to `main` without force-pushing `main`.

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
- Pre-registered Ego4D-NLQ (`n=359` held-out) equal-budget VLM benchmark (`3.1×` point-hit, `8.0×` `tIoU>=0.3`, `27.0%` `Any-Hit@5`).
- Ego4D-VQ2D (`n=209` held-out) DINOv2-224 localization + falsification of hand/affine keyframe gating (`delta -0.0019`).
- Vectorized GPU FP16 ingest (`~1.7–3×` real-time, `O(1)`/min) + causal z-fusion (`70.6 ms/q`).

## Guardrails

- Do not tune prompts or thresholds to the 40 z210 questions.
- Do not copy HoloAssist annotations into the runtime graph.
- Do not add a large VLM to every frame.
- Do not replace the graph/query engine with a generic VLM.
- Do not quote 60/60, 7/40 or 5/40 as general video understanding.
- Do not push unstable experiments to `main`.
