# SPORE Status

- **Branch:** `research/spore-perception` (`spore-perception` mirror)
- **Frozen Evaluation Tag & Commit:** `spore-eval-v3` (`f1eaad229b3e6ce55318f21e8e8dda9ae2d2c36b`)
- **Updated:** 2026-12-15
- **Single Paper Draft:** [`research/SPORE_PAPER_SUBMISSION.md`](research/SPORE_PAPER_SUBMISSION.md)
- **Ego4D Report & Manifests:** [`research/EGO4D_EVAL.md`](research/EGO4D_EVAL.md), [`research/manifests/`](research/manifests/)

## Public Ego4D Headline Summary

- **Ego4D-NLQ Equal-Budget VLM (`nlq_heldout24`, `24` unseen videos, `n=359`, `k=5`, `Qwen2.5-VL-3B`):**
  - `SPORE-5 v3 + Qwen` point-hit: **`0.0864`** `[0.0597, 0.1130]` vs. `Raw-Uniform-5 + Qwen`: **`0.0279`** `[0.0111, 0.0457]` (`+0.0585 [+0.0314, +0.0858]`) vs. `Uniform-OpenCLIP-zNMS + Qwen`: **`0.1198`** (`-0.0334 [-0.0710, +0.0028]`).
  - `SPORE-5 v3 + Qwen` `R@1 (tIoU >= 0.3)`: **`0.0446`** `[0.0282, 0.0616]` vs. `Raw-Uniform-5`: **`0.0056`** (`+0.0390 [+0.0198, +0.0580]`) vs. `Uniform-OpenCLIP-zNMS`: **`0.0446`** (`0.0000 [-0.0225, +0.0233]`). With `dev6`-derived `±4s` fallback: `0.0529` SPORE / `0.0641` Uniform-OpenCLIP.
  - Retrieval `Any-Hit@5` (`0.0706 s/q`, `2.3×` faster): **`0.2702`** vs. `Raw-Uniform` **`0.1226`** (`+14.76 pp [+8.38, +21.31]`), `Store-Uniform` `0.1532` (`+11.70 pp`), `AKS` `0.2563`, `SPORE Scene-Only` `0.2758`, and `Uniform-OpenCLIP-zNMS` **`0.3008`** (`-3.06 pp [-8.96, +2.56]`); `+7.80 pp` over `v1` `0.1922` (`95% CI [+3.19, +11.96]`). `SPORE k=5` (`206.1 KB`) beats `Raw-Uniform k=12` (`0.2618`, `515.3 KB`, `-60%` bytes vs. unindexed uniform).
  - Pre-registered encoder/boundary + `dev6`-selected Stage-2 rerank (`400` uniform frames, `29.55×` rt): `ViT-B-16-SigLIP2` reaches **`0.3649`** `Any-Hit@5` (`+6.41 pp [+2.03, +10.80]`); **`PE-Core-B-16`** (`5.95 MiB/hr` index, `8.25 ms/q` CPU w/ `vis_otsu`) reaches **`0.4150`** FP32 (`0.4095` FP16 cache, `+11.42 pp [+5.82, +17.49]`; **`0.5961`** `@16`; `Rank-1 Hit 0.1699`). Fixed **`±4 s`** explains almost all `R@1@0.3` gain over `±2 s` (`0.0836`; `vis_otsu` NS at `0.3`, `+1.95 pp [+0.29, +3.45]` at `0.5`), while `Qwen2.5-VL-3B` adds nothing over Rank-1 (`0.1504–0.1560`, `P=0.362–0.376`). `dev6`-selected primary **`k5_pe_l14_plus_b16`** (`PE-Core-L-14-336` rerank) hits `0.4095 / 0.2312` (`+6.13 pp` Hit), **`0.1170` `R@1@0.3`** (`±4s`; `0.1142` `otsu`, `+6.96 pp` vs `SPORE v3+VLM (±2 s)`), and `0.0557` `R@1@0.5` in `0.696 s/q` (Mode A prior single-run `.mp4` seek). Interleaved NVMe `btrfs` Mode B (`POSIX_FADV_DONTNEED` cache-drop, excl. `8.25 ms` `B16` stage -> `~0.163 s/q` E2E at `k5`) achieves `0.155 s/q` cold (`0.152 s/q` warm) for `JPEG q=82` (est. `131.8 MiB/hr`: `0.2173 / 0.1058`), `0.253 s/q` at the exploratory `k=8` knee (`0.4429 / 0.2284 / 0.1142`, NS vs MP4 `k5`), and `0.160 s/q` cold (`0.157 s/q` warm) for `WebP q=70` (est. `69.8 MiB/hr`: `0.2145 / 0.1114`; exploratory `k16_l14`: `0.527 s`/`2.118 s/q` -> `0.1393`/`0.1226` `0.3`, `0.0864`/`0.0724` `0.5`).
  - Locked single-shot **Dense `PE-Core-L-14-336`** (`400` uniform frames FP16, `1024-D`, **`5.95 MiB/hr`** index, `0` JPEGs, `0` MP4 seeks; heavier ingest **`17.93×` rt** at `3,465.2 MB` peak VRAM vs `B16`'s `~29.55×` rt; **`8.80 ms/q` warm**): `dev6`-selected `dense_l14_adapt50` (`0.1309 R@1@0.3 / 0.0780 R@1@0.5`) did not beat simpler `dense_l14_otsu30` (`-0.28 pp [-1.18, +0.56]`, `1/2`, zero post-hoc tuning), so per pre-registered fallback rule we keep **`dense_l14_otsu30`** (`vis_otsu_30_18`). Same-pipeline `L14` vs `dense_b16_otsu30` (`0.4095 / 0.1699 / 0.0808 / 0.0446`) is a clear upgrade across every metric (`+6.69 pp` Any5, `+5.85 pp [+1.14, +10.77]` Hit, `+5.29 pp [+1.45, +9.30]` `@0.3`, `+3.62 pp [+0.82, +6.84]` `@0.5`); vs Stage-2 `k5_pe_l14_plus_b16`, it trades a tied `Rank-1 Hit` (`0.2284` vs `0.2312`, `-0.28 pp` NS) and NS `R@1@0.3` (`0.1337` [`±4s 0.1365`] vs `0.1142`, `+1.95 pp [-1.18, +5.46]`) for **`+6.69 pp [+1.36, +12.26]` `Any-Hit@5`** (`0.4763`; `0.6713` `@16`, `0.7382` `@32`) and **`+2.51 pp [+0.28, +5.06]` `R@1@0.5`** (`0.0808`, `±4s 0.0669`, `16/7`), while eliminating the `131.8 MiB/hr` archive and `.mp4` seek path (`24`-clip subset; full official `nlq_val.json` v2.0 has `303` videos / `415` clips / `4,554` total / `4,552` non-empty queries).
- **Ego4D-VQ2D (`heldout35` cross-split validation, `35` unseen videos, `n=209` valid of 210):**
  - `SPORE v3` (`DINOv2-224` patch routing, zero OpenCLIP in `query_visual`): `tAP@0.25 = 0.0971` (`+0.0044 [-0.0319, +0.0405]` over `v1 P0+P1 0.0927`), `stAP@0.25 = 0.0494`, `Recovery@0.50 = 16.52%`, `Success = 26.32%`, `85.90%` search efficiency (`4.80 s/q`).
  - Store-only OVQ2D (`0` MP4 seeks): `tAP@0.25 = 0.0554`, `0.593 s/q`, `92.60%` efficiency.
  - **Double Negative Finding:** At equal `k=16` JPEG q82 + DINOv2 + Stage-3 tracking on VQ2D, SPORE hand+affine gating ties uniform sampling (`tAP@0.25`: `0.0980` vs. `0.0999`, `-0.19 pp [-4.29, +3.32]`); likewise on NLQ, SPORE ties plain Uniform-OpenCLIP (`-3.06 pp [-8.96, +2.56]`) and `Scene-Only` (`-0.56 pp [-3.53, +2.37]`).

## Re-Verified Local Systems Microbenchmark (YOLO-World-S Pseudo-GT)

Re-run cleanly on `spore-eval-v3` (scoped strictly as a query-latency and detector-call microbenchmark):

| Clip | Semantic | `loc@.30` | Mean IoU | Calls/Q (Dense) | Compact Store | Ingest Time |
|---|---:|---:|---:|---:|---:|---:|
| Cook 45 s (10 Qs) | .700 | 1.000 | .826 | 7.90 (150) | 2.94 MB | 16.09 s (`~2.8×` rt) |
| Switch 34 s (8 Qs) | .750 | .750 | .611 | 7.38 (128) | 1.88 MB | 8.50 s (`~4.0×` rt) |
| Play 45 s (4 Qs) | 1.000 | .667 | .475 | 4.75 (150) | 3.02 MB | 15.62 s (`~2.9×` rt) |

On HoloAssist `switch_34s` human action annotations (12 events), action-capsule consolidation gets `1.00` recall at `tIoU>=0.1` (`0.917` at `0.2–0.3`). Local 8-clip `Qwen2.5-VL-3B` Pareto check (`94` Qs) measured `SPORE+VLM 30/94 (.319)` (`cook_45s .700 vs .600`, `z210 .100 vs .075`) vs. `Uniform+VLM 30/94 (.319)` and `SPORE+Det 25/94 (.266)` — reinforcing why multi-minute `nlq_heldout24` (`n=359`) is our primary VLM signal. Failure diagnostics (`z210` fine-object `.025`/`.125` and self-consistent Aria sanity check) remain in [`research/SPORE_PAPER.md`](research/SPORE_PAPER.md) and [`research/DOMAINS.md`](research/DOMAINS.md).

## Key Known Boundaries

1. Full capsule ingest runs at `~1.7–3×` real-time (`205.1 s -> 135.7 s` on 450s clip without MediaPipe, vs. `19.1 s` / `~23.6×` rt for 400-frame uniform OpenCLIP), scoping deployment to offline/batched episode indexing rather than always-on live wearable capture.
2. `150.0–183.0 MiB/hr` compact storage (`~25–26 MiB/hr` JSON index + `~125–157 MiB/hr` JPEGs) requires rolling retention eviction for multi-day capture and carries on-device home/face JPEG privacy considerations ([`research/SPORE_PAPER_SUBMISSION.md`](research/SPORE_PAPER_SUBMISSION.md) §6).
3. Physical absence verification ([`research/ABSENCE.md`](research/ABSENCE.md)) and 2D spatial states ([`research/STATE.md`](research/STATE.md)) remain unreliable without a VLM reader.
