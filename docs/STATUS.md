# SPORE Status

- **Branch:** `research/spore-perception` (`spore-perception` mirror)
- **Frozen Evaluation Tag & Commit:** `spore-eval-v1` (`5c704525476b05b6529ef5baef7517fcc45b80c6`)
- **Updated:** 2026-12-15
- **Single Paper Draft:** [`research/SPORE_PAPER_SUBMISSION.md`](research/SPORE_PAPER_SUBMISSION.md)
- **Ego4D Report & Manifests:** [`research/EGO4D_EVAL.md`](research/EGO4D_EVAL.md), [`research/manifests/`](research/manifests/)

## Public Ego4D Headline Summary

- **Ego4D-NLQ Equal-Budget VLM (`nlq_heldout24`, `24` unseen videos, `n=359`, `k=5`, `Qwen2.5-VL-3B`):**
  - `SPORE-5 + Qwen` point-hit: **`0.0919`** `[0.0606, 0.1250]` vs. `Raw-Uniform-5 + Qwen`: **`0.0279`** `[0.0113, 0.0461]` (clip-cluster paired delta **`+0.0641` `95% CI [+0.0316, +0.0997]`**).
  - `SPORE-5 + Qwen` `R@1 (tIoU >= 0.3)`: **`0.0390`** vs. `Raw-Uniform-5`: **`0.0056`** (`+0.0334 [+0.0088, +0.0620]`).
  - Retrieval `Any-Hit@5`: **`0.1922`** vs. **`0.1226`** (`+0.0696 [+0.0221, +0.1183]`); `k=8` (`333.1 KB`) matches `Raw-Uniform k=12` (`515.3 KB`, `-35%` evidence bytes).
- **Ego4D-VQ2D (`heldout35` cross-split validation, `35` unseen videos, `n=209` valid of 210):**
  - `SPORE+DINOv2` (`P0+P1`, dev-motivated fixes): `tAP@0.25 = 0.0927`, `stAP@0.25 = 0.0450`, `Recovery@0.50 = 16.25%` (`+4.19% [+1.93%, +6.40%]` over pre-patch `12.06%`), `Success = 24.88%`, `85.79%` query-time search efficiency (`3.60 s/q`).
  - Store-only OVQ2D (`0` MP4 seeks): `tAP@0.25 = 0.0554`, `0.593 s/q`, `92.60%` efficiency.
  - **Key Negative Result:** At equal `k=16` JPEG q82 + DINOv2 + Stage-3 tracking, SPORE hand+affine gating ties equal-budget uniform sampling (`tAP@0.25`: `0.0980` vs. `0.0999`, `delta = -0.0019 [-0.0429, +0.0332]`).

## Re-Verified Local Systems Results (YOLO-World-S Pseudo-GT)

Re-run cleanly on `spore-eval-v1`:

| Clip | Semantic | `loc@.30` | Mean IoU | Calls/Q (Dense) | Compact Store | Evidence/Q |
|---|---:|---:|---:|---:|---:|---:|
| Cook 45 s (10 Qs) | .700 | 1.000 | .826 | 7.90 (150) | 2.98 MB | 80.5 KB |
| Switch 34 s (8 Qs) | .875 | .750 | .611 | 7.38 (128) | 1.89 MB | 45.6 KB |
| Play 45 s (4 Qs) | 1.000 | .667 | .475 | 4.75 (150) | 2.99 MB | 91.7 KB |

On HoloAssist `switch_34s` human action annotations (12 events), action-capsule consolidation gets `1.00` recall at `tIoU>=0.1` (`0.917` at `0.2–0.3`). Local 8-clip `Qwen2.5-VL-3B` Pareto check (`94` Qs) re-measured `SPORE+VLM 32/94 (.340)` vs. `Uniform+VLM 30/94 (.319)` — small-N noise compared to `nlq_heldout24`. Failure diagnostics (`z210` fine-object `.025`/`.125` and self-consistent Aria sanity check) remain in [`research/SPORE_PAPER.md`](research/SPORE_PAPER.md) and [`research/DOMAINS.md`](research/DOMAINS.md).

## Key Known Boundaries

1. Ingest runs at `~0.8–1.1×` real-time (`14,197.6 s` across 35 held-out clips), limiting deployment to offline-ingest until CPU decoding/MediaPipe is bypassed or downscaled.
2. `183.0 MB/hr` compact storage requires rolling retention eviction for multi-day wearable capture and carries on-device home/face JPEG privacy considerations ([`research/SPORE_PAPER_SUBMISSION.md`](research/SPORE_PAPER_SUBMISSION.md) §6).
3. Physical absence verification ([`research/ABSENCE.md`](research/ABSENCE.md)) and 2D spatial states ([`research/STATE.md`](research/STATE.md)) remain unreliable without a VLM reader.
