# SPORE Status

- **Branch:** `research/spore-perception` (`spore-perception` mirror)
- **Frozen Evaluation Tag & Commit:** `spore-eval-v3` (`f1eaad229b3e6ce55318f21e8e8dda9ae2d2c36b`)
- **Updated:** 2026-12-15
- **Single Paper Draft:** [`research/SPORE_PAPER_SUBMISSION.md`](research/SPORE_PAPER_SUBMISSION.md)
- **Ego4D Report & Manifests:** [`research/EGO4D_EVAL.md`](research/EGO4D_EVAL.md), [`research/manifests/`](research/manifests/)

## Public Ego4D Headline Summary

- **Ego4D-NLQ Equal-Budget VLM (`nlq_heldout24`, `24` unseen videos, `n=359`, `k=5`, `Qwen2.5-VL-3B`):**
  - `SPORE-5 v3 + Qwen` point-hit: **`0.0864`** `[0.0597, 0.1130]` vs. `Raw-Uniform-5 + Qwen`: **`0.0279`** `[0.0111, 0.0457]` (clip-cluster paired delta **`+0.0585` `95% CI [+0.0314, +0.0858]`**).
  - `SPORE-5 v3 + Qwen` `R@1 (tIoU >= 0.3)`: **`0.0446`** `[0.0282, 0.0616]` vs. **`0.0056`** (`+0.0390 [+0.0198, +0.0580]`, `8.0×`).
  - Retrieval `Any-Hit@5` (`0.0706 s/q`, `2.3×` faster): **`0.2702`** vs. **`0.1226`** (`+0.1476 [+0.0838, +0.2131]`; `+7.80 pp` over `v1` `0.1922`, `95% CI [+3.19, +11.96]`); `SPORE k=5` (`206.1 KB`) beats `Raw-Uniform k=12` (`0.2618`, `515.3 KB`, `-60%` bytes).
- **Ego4D-VQ2D (`heldout35` cross-split validation, `35` unseen videos, `n=209` valid of 210):**
  - `SPORE v3` (`DINOv2-224` patch routing, zero OpenCLIP in `query_visual`): `tAP@0.25 = 0.0971` (`+0.0044 [-0.0319, +0.0405]` over `v1 P0+P1 0.0927`), `stAP@0.25 = 0.0494`, `Recovery@0.50 = 16.52%`, `Success = 26.32%`, `85.90%` search efficiency (`4.80 s/q`).
  - Store-only OVQ2D (`0` MP4 seeks): `tAP@0.25 = 0.0554`, `0.593 s/q`, `92.60%` efficiency.
  - **Key Negative Result:** At equal `k=16` JPEG q82 + DINOv2 + Stage-3 tracking, SPORE hand+affine gating ties equal-budget uniform sampling (`tAP@0.25`: `0.0980` vs. `0.0999`, `delta = -0.0019 [-0.0429, +0.0332]`).

## Re-Verified Local Systems Results (YOLO-World-S Pseudo-GT)

Re-run cleanly on `spore-eval-v3`:

| Clip | Semantic | `loc@.30` | Mean IoU | Calls/Q (Dense) | Compact Store | Ingest Time |
|---|---:|---:|---:|---:|---:|---:|
| Cook 45 s (10 Qs) | .700 | 1.000 | .826 | 7.90 (150) | 2.94 MB | 16.09 s (`~2.8×` rt) |
| Switch 34 s (8 Qs) | .750 | .750 | .611 | 7.38 (128) | 1.88 MB | 8.50 s (`~4.0×` rt) |
| Play 45 s (4 Qs) | 1.000 | .667 | .475 | 4.75 (150) | 3.02 MB | 15.62 s (`~2.9×` rt) |

On HoloAssist `switch_34s` human action annotations (12 events), action-capsule consolidation gets `1.00` recall at `tIoU>=0.1` (`0.917` at `0.2–0.3`). Local 8-clip `Qwen2.5-VL-3B` Pareto check (`94` Qs) measured `SPORE+VLM 30/94 (.319)` (`cook_45s .700 vs .600`, `z210 .100 vs .075`) vs. `Uniform+VLM 30/94 (.319)` and `SPORE+Det 25/94 (.266)` — reinforcing why multi-minute `nlq_heldout24` (`n=359`) is our primary VLM signal. Failure diagnostics (`z210` fine-object `.025`/`.125` and self-consistent Aria sanity check) remain in [`research/SPORE_PAPER.md`](research/SPORE_PAPER.md) and [`research/DOMAINS.md`](research/DOMAINS.md).

## Key Known Boundaries

1. Ingest runs at `~1.7–3×` real-time (`20.8–23.1 s/min` flat `O(1)` on 4-min video; `nlq_dev6` cut `50m -> 28m`), still limiting deployment to offline/batched ingest until CPU decode/MediaPipe is bypassed or lowered to 360p/NVDEC.
2. `183.0 MB/hr` compact storage requires rolling retention eviction for multi-day wearable capture and carries on-device home/face JPEG privacy considerations ([`research/SPORE_PAPER_SUBMISSION.md`](research/SPORE_PAPER_SUBMISSION.md) §6).
3. Physical absence verification ([`research/ABSENCE.md`](research/ABSENCE.md)) and 2D spatial states ([`research/STATE.md`](research/STATE.md)) remain unreliable without a VLM reader.
