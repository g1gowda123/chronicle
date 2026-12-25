# SPORE: Sparse Perception with Open-vocabulary Retrieval and Evidence

> **Status:** Canonical v1 preprint draft (`research/spore-perception`, checkpoint `662dee0` + preprint artifacts).  
> **Target:** TechRxiv v1 preprint (single canonical paper PDF DOI); Zenodo reserved separately for software/manifest artifact archive.  
> **Legacy anchor:** `spore-eval-v3` (`f1eaad229b3e6ce55318f21e8e8dda9ae2d2c36b`) retained as comparator.  
> **Extended logs:** Negative experiments & design notes are archived in [SPORE_PAPER.md](SPORE_PAPER.md) and [SPORE.md](SPORE.md); Ego4D manifests & paired bootstrap CIs are in [EGO4D_EVAL.md](EGO4D_EVAL.md) and [`manifests/`](manifests/).

---

## Abstract

Long-horizon egocentric video indexing on consumer hardware (`8 GB` VRAM) exposes a tension between dense open-vocabulary or vision-language model (VLM) compute, storage growth, and temporal localization quality. We present an empirical systems and diagnostic study of **SPORE** (*Sparse Perception with Open-vocabulary Retrieval and Evidence*), a training-free, offline-ingest episodic indexing framework designed around **perceive less, name later**. We evaluate both a full two-tier capsule architecture (`spore-eval-v3`: MediaPipe hand/affine gating, saliency `ObjectCapsule`s, and `640 px` JPEG `q=82` contexts at `150.0–183.0 MiB/hr`) and an opt-in zero-JPEG dense single-encoder index (**`dense_l14_otsu30`**: `400` uniform frames/clip encoded directly with `PE-Core-L-14-336` FP16 at **`5.95 MiB/hr`** raw index bytes, zero JPEGs, zero query-time `.mp4` seeks).

On held-out **Ego4D-NLQ** (**24 unseen videos, `n=359` queries**; a subset rather than full `nlq_val`), **`dense_l14_otsu30`** (locked single-shot, parameter-free `vis_otsu_30_18` boundary head, retained via our pre-registered fallback rule after `dev6`-selected `adaptive_med_050` lost by `1` query: `-0.28 pp [-1.18, +0.56]`) achieves **`0.4763` `Any-Hit@5`**, **`0.6713` `@16`**, **`0.7382` `@32`**, **`0.2284` `Rank-1 Hit`**, **`0.1337` `R@1 (tIoU>=0.3)`** (`±4s` comparator `0.1365`), and **`0.0808` `R@1 (tIoU>=0.5)`** at **`17.93×` real-time ingest** (`3,465.2 MB` peak VRAM) and **`8.80 ms/q` warm** query latency (`6.14 ms` warm text + `2.66 ms` CPU). Compared against the same-pipeline `PE-Core-B-16` index (`dense_b16_otsu30`), `L14` improves `Rank-1 Hit` by **`+5.85 pp [+1.14, +10.77]`**, `R@1@0.3` by **`+5.29 pp [+1.45, +9.30]`**, and `R@1@0.5` by **`+3.62 pp [+0.82, +6.84]`**. Compared against `dev6`-selected Stage-2 reranking (`k5_pe_l14_plus_b16`, `0.696 s/q` MP4 seek / `0.155 s/q` cold NVMe JPEG), `dense_l14_otsu30` ties `Rank-1 Hit` (`0.2284` vs `0.2312`, `-0.28 pp` NS) while gaining **`+6.69 pp [+1.36, +12.26]` `Any-Hit@5`** and **`+2.51 pp [+0.28, +5.06]` `R@1@0.5`** with zero pixel cache. Compared against legacy `SPORE v3 + Qwen2.5-VL-3B`, it improves `R@1@0.3` by **`+8.91 pp [+4.57, +13.81]`** (`disc 40/8`).

On held-out **Ego4D-VQ2D** (**35 unseen videos, `n=209` valid queries**), DINOv2-224 routing achieves `tAP@0.25 = 0.0971` (`Recovery = 16.52%`, `Success = 26.32%`) touching `14.1%` of frames (`0.0554` store-only in `0.593 s/q`). Equally important, we report four controlled falsifications and a strictly scoped `dev6` integration-recipe screening table: (i) MediaPipe+affine keyframe gating ties uniform sampling on VQ2D (`-0.19 pp [-4.29, +3.32]`), (ii) `SPORE v3` capsule/gating complexity does not beat equal-budget `Uniform-OpenCLIP-zNMS` on NLQ (`-3.06 pp [-8.96, +2.56]` `Any-Hit@5`; `0.00 pp` on VLM `R@1@0.3`), (iii) `dev6`-selected `adaptive_med_050` fails to beat `vis_otsu_30_18`, and (iv) our tested zero-shot integration recipes for `Qwen2.5-VL-3B` contact sheets/filmstrips (`#1`-collapse `87/89`), pointwise binary logprobs (`+4.49 pp` Hit NS at `46.6 s/q`), `V-JEPA 2` query-agnostic scalar fusion (`49` un-bootstrapped `dev6` variants), and `VideoCLIP-XL-v2` single-weight fusion (order-insensitive reversed control) do not yield significant `r1`/`otsu` gains at consumer budgets. Together, these measurements isolate **compact single-encoder indexing, z-normalized scoring, and late binding** as the load-bearing components on an `8 GB` GPU, leaving a sharp `Rank-1 (0.2284) -> Any-Hit@32 (0.7382)` ranking gap as the central open problem.

---

## 1. Introduction & Positioning

Long-horizon wearable and robotic video streams confront consumer hardware (`8 GB` VRAM) with three coupled bottlenecks: fixed-vocabulary commit at ingest, VLM context limits (`k` keyframes per prompt), and unbounded pixel storage. SPORE separates **offline/batched label-free indexing** from **budgeted query-time binding**. Rather than claiming parity with supervised dense trackers (`VQLoC`), 3D trajectory memory (`LTE`), or live always-on wearable memory, we frame SPORE as an **empirical consumer-GPU systems and diagnostic study** answering four falsifiable questions:

1. **Zero-JPEG Dense Single-Encoder Index (`Ego4D-NLQ`):** Can a `5.95 MiB/hr` `PE-Core-L-14-336` FP16 index with zero stored JPEGs and zero query-time `.mp4` seeks match or exceed Stage-2 two-tier reranking and legacy `SPORE v3 + Qwen2.5-VL-3B`? **Yes vs. `dense_b16_otsu30` (`+5.29 pp [+1.45, +9.30]` `R@1@0.3`) and `SPORE v3+VLM` (`+8.91 pp [+4.57, +13.81]` `R@1@0.3`); ties Stage-2 `k5` on Rank-1 (`-0.28 pp` NS) while beating it on `Any-Hit@5` (`+6.69 pp`) and `R@1@0.5` (`+2.51 pp`).**
2. **Capsule/Gating Complexity vs. Uniform-FPS OpenCLIP (`Ego4D-NLQ`):** Do MediaPipe gating and saliency-proposal `ObjectCapsule`s beat equal-budget Uniform-FPS OpenCLIP (`~0.83 fps`) or `SceneCapsule`-only retrieval? **No (`-3.06 pp [-8.96, +2.56]` vs. `Uniform-OpenCLIP-zNMS`; `-0.56 pp [-3.53, +2.37]` vs. `Scene-Only`; `0.00 pp [-2.25, +2.33]` on VLM `R@1@0.3`).**
3. **Visual-Crop Gating (`Ego4D-VQ2D`):** Does MediaPipe hand + affine motion keyframe gating improve instance-crop localization over equal-budget uniform keyframes? **No (`-0.19 pp [-4.29, +3.32]`).**
4. **Tested Plug-In Temporal & VLM Reranking Recipes (`nlq_dev6`):** Do our tested zero-shot wrapper recipes for `V-JEPA 2`, `VideoCLIP-XL-v2`, or `Qwen2.5-VL-3B` close the `Rank-1 -> Any-Hit@16/32` gap at consumer latency? **No — strictly scoped to the tested recipes (§4.2).**

### Contributions
1. **Zero-JPEG Dense `PE-Core-L-14-336` Pareto Result (`nlq_heldout24`, `n=359`, 24 unseen videos):** Establishes `5.95 MiB/hr`, `8.80 ms/q` warm, `17.93×` rt (`3,465.2 MB` VRAM) indexing reaching `0.4763 Any-Hit@5` (`0.7382 @32`), `0.2284 Rank-1 Hit`, `0.1337 R@1@0.3`, and `0.0808 R@1@0.5` — cleanly dominating legacy `SPORE v3 + VLM` and `dense_b16_otsu30`, with exact clip-cluster bootstrap CIs (`B=10,000`) and full oracle ceilings (`oracle_anchor_otsu30 = 0.7131 @0.3 / 0.4903 @0.5`).
2. **Legacy Retrieval-Baseline Audit & Double Gating Falsification (`NLQ n=359`, `VQ2D n=209`):** Shows across both tasks that compact frame embeddings + z-normalized scoring + densest-gap eviction drive accuracy, not MediaPipe hand/affine gating or saliency `ObjectCapsule` proposals.
3. **Two-Tier Archive Economics & Local Late-Binding Ablations:** Measures exact split-store bytes (`150.0–183.0 MiB/hr`: `25–26 MiB/hr` index + `125–157 MiB/hr` JPEGs), interleaved NVMe `btrfs` `JPEG q=82` vs. `WebP q=70` Stage-2 tradeoffs (`131.8` vs. `69.8 MiB/hr`), and three open-vocab detector findings (`full context >> tight crops`, `~15×` `set_classes` caching, `C2fAttn` non-compositionality).
4. **Scoped Phase-2 Diagnostic Map (`nlq_dev6`, `n=89`):** Documents exact failure modes (contact-sheet/filmstrip `#1` ordinal collapse `87/89`, `--image-min-tokens 1024` latency blowup to `46.6 s/q`, `VideoCLIP-XL-v2` reversed-frame order insensitivity, and `V-JEPA 2` query-agnostic screening limits) without overclaiming beyond the tested integration recipes.

---

## 2. Related Work & Positioning

| System Family | Representative Methods | Indexing / Memory Model | Published Benchmarks vs. SPORE | Key Difference in SPORE |
|---|---|---|---|---|
| **Long-Video VLM Selection & Caching** | **AKS** (CVPR 2025), **ReKV** (ICLR 2025), **EgoRAG / EgoLife** (CVPR 2025) | Relevance+coverage splitting (`AKS`), VLM KV-cache offload (`ReKV`), or eager hourly VLM/ASR captions (`EgoRAG`) | On `nlq_heldout24` (`k=5`), `AKS` over OpenCLIP `ViT-B-32` scores `0.2563` `Any-Hit@5` (vs. `0.2702` `SPORE v3`, `0.3008` `Unif-zNMS`, `0.4763` `dense_l14`) | **VLM-agnostic `5.95 MiB/hr` index (zero JPEGs) or `150–183 MiB/hr` split store:** No eager captioning or VLM-locked KV-caches; serves `8.80 ms/q` warm retrieval or late-binding `YOLO-World`/DINOv2 |
| **Unified Embodied Trajectory Memory** | **LTE** (`arXiv:2609.04802`, NeurIPS 2026) | Object-centric linguistic motion phases + sparse 3D anchors + octree spatial pruning | **`28.75% R@1 / 55.10% R@5`** zero-shot Ego4D-NLQ (`@0.3`), `0.43 s/q` on 24h SMB (*full-val, `protocol-reconcile-pending`*: `nlq_val` v2.0 `4,554` vs. LTE `5,462`) | **Zero 3D anchors, octree, or domain-trained trajectory encoders:** Evaluates single-encoder FP16 indexing on a `24`-clip subset (`13.37%` `R@1@0.3`); `LTE` represents a richer spatial-trajectory system class |
| **Training-Free & Streaming VQ2D** | **RELOCATE** (CVPR 2025), **ESOM** (WACV 2026 OVQ2D) | **SAM / SAM 2 + DINOv2** region memory (`RELOCATE`); online discovery + EgoStark SOT tubes (`ESOM`) | `RELOCATE`: **`0.41 tAP@0.25`, `0.33 stAP@0.25`, `58.0% Success`** (`vq_val`). `ESOM`: **`4.02% Success`** non-oracular streaming OVQ2D | **Multi-task 8 GB consumer footprint:** Skips SAM2 at ingest (`0.0971` VQ2D `tAP@0.25`, `26.32% Success`; `0.0554` store-only in `0.593 s/q`) while also serving NLQ & `YOLO-World` |
| **Supervised Dense VQ2D** | **SiamRCNN** (Ego4D baseline), **VQLoC** (NeurIPS 2023) | Task-trained (`vq_train`) Siamese/query-conditioned dense 5 fps scanners | **`0.22–0.31 tAP@0.25`**, `0.15–0.22 stAP@0.25`, `43.2%–55.9% Success` (full `vq_val`) | Zero `vq_train` supervision; quantifies the accuracy-vs-generality gap across tasks |

---

## 3. Architecture

SPORE provides two compatible indexing modes sharing `SporeQueryEngine`:

1. **Opt-In Zero-JPEG Dense NLQ Index (`SporeConfig.dense_nlq`):** Decodes `400` uniform frames/clip (`<= 640 px`), embeds them once with GPU FP16 `PE-Core-L-14-336` (`1024-D`, `5.95 MiB/hr`, `0` JPEGs, `0` `.mp4` seeks), and serves `localize_moments()` via `causal_z_curve` + `temporal_nms_indices` + parameter-free `visual_otsu_span` (`vis_otsu_30_18`). Total ingest runs at `17.93×` real-time (`340.07 s` decode + `292.73 s` encode across `11,343.2 s`; `3,465.2 MB` peak VRAM); warm queries take **`8.80 ms/q`** (`6.14 ms` warm text encode + `2.66 ms` CPU; `426.55 ms` cold text).
2. **Legacy Two-Tier Sparse Capsule Store (`spore-eval-v3`, default config preserved):** Decodes `4 fps` (`640 px`), runs CPU affine motion compensation + MediaPipe hand landmarking + saliency `ObjectCapsule` extraction (`OpenCLIP ViT-B-32`, `~1.7–3.3×` real-time, flat `O(1)` per minute), and stores compressed `ContextFrame` JPEGs (`q=82`, `max_frames=400`, densest-interior-gap eviction bounding worst-case gaps `<= 1.9 s` across 8-min clips) alongside `index.json` at **`150.0–183.0 MiB/hr`** (`~25–26 MiB/hr` index + `~125–157 MiB/hr` JPEGs). Serves:
   - `retrieve_contexts`: causal intra-clip z-normalized dual-channel fusion (`0.0706 s/q`, `206.1 KB/q` at `k=5`).
   - `answer`: budgeted late-binding `YOLOWorld` detection with in-place text-feature caching (`0.11–0.14 s` vs. `2.1 s` rebuild).
   - `query_visual`: unified cached DINOv2 (`vit_small_patch14_dinov2.lvd142m`) routing + bidirectional Chamfer localization + optional 5 fps Stage-3 track expansion.

---

## 4. Public Benchmarks: Ego4D-NLQ & Ego4D-VQ2D

All Ego4D splits (`vq_dev15`, `vq_heldout35`, `nlq_dev6`, `nlq_heldout24`) are strictly `video_uid`-disjoint (manifests in `docs/research/manifests/`).

### 4.1 Ego4D-NLQ Held-Out Progression (`nlq_heldout24`, 24 unseen clips, `n=359`)

![NLQ Pareto](figures/nlq_pareto.png)
![NLQ Ceiling and Ranking Progression](figures/nlq_ceiling_and_ranking.png)

**Important scope note:** `nlq_heldout24` is a `24`-clip (`359`-query) held-out subset, **not** full official `nlq_val` (`v2.0` `230105`: `303` videos, `415` clips, `4,554` total / `4,552` non-empty queries; currently blocked on `LAB22_API_KEY`). All deltas report paired clip-cluster bootstrap `95% CIs` (`B=10,000`, `24` clips).

| System (`nlq_heldout24`, `n=359`) | Index Bytes (`MiB/hr`) | Query Lat. | `Any-Hit@5` | `Rank-1 Hit` | `R@1@0.3` | `R@1@0.5` | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| `Raw-Uniform-5` + `Qwen2.5-VL-3B` | `0` | `0.232 s` | `0.1226` | `0.0279` | `0.0056` | `0.0000` | Unindexed `.mp4` baseline |
| `SPORE v3` (`k=5`) + `Qwen2.5-VL-3B` | `150.0` (split) | `1.473 s` (`0.071` ret) | `0.2702` | `0.0864` | `0.0446` | `0.0195` | `±2s` fallback (`0.0529` w/ `±4s`) |
| `Unif-OpenCLIP-B32-zNMS` + `Qwen2.5-VL-3B` | `2.98` (+JPEGs) | `1.742 s` | `0.3008` | `0.1198` | `0.0446` | `0.0195` | `0.0641` w/ `±4s`; ties `SPORE v3` |
| `ViT-B-16-SigLIP2` (`webli`, 768-D) | `4.47` (FP16) | — | `0.3649` | — | — | — | `+6.41 pp [+2.03, +10.80]` vs `B-32` |
| `dense_b16_otsu30` (`PE-Core-B-16`, 1024-D) | `5.95` (FP16) | `~8.3 ms` | `0.4095` | `0.1699` | `0.0808` | `0.0446` | Same-pipeline `B-16`, `29.55×` rt |
| `k5_pe_l14_plus_b16` (Stage-2 Mode A `.mp4`) | `5.95` (FP16) | `0.696 s` | `0.4095` | `0.2312` | `0.1142` | `0.0557` | `0.1170` `±4s`; `dev6`-selected |
| `k5_pe_l14_plus_b16` (Mode B NVMe `JPEG q82`) | `131.8` total | `0.155 s` cold | `0.4095` | `0.2173` | `0.1058` | `0.0529` | Interleaved `btrfs` (`3×` repeats) |
| `k5_pe_l14_plus_b16` (Mode B NVMe `WebP q70`) | `69.8` total | `0.160 s` cold | `0.4095` | `0.2145` | `0.1142` | `0.0585` | `21.44 KB` mean frame vs `42.28 KB` |
| **`dense_l14_otsu30` (`PE-Core-L-14-336`)** | **`5.95` (0 JPEGs)** | **`8.80 ms` warm** | **`0.4763`** | **`0.2284`** | **`0.1337`** | **`0.0808`** | **Locked fallback (`±4s`: `0.1365`)** |
| `dense_l14_adapt50` (pre-reg primary, reverted) | `5.95` (0 JPEGs) | `8.80 ms` warm | `0.4763` | `0.2284` | `0.1309` | `0.0780` | `-0.28 pp [-1.18, +0.56]` vs `otsu30` |

**Key paired clip-cluster bootstrap comparisons (`B=10,000`):**
- `dense_l14_otsu30 - dense_b16_otsu30`: `Any-Hit@5 +6.69 pp [+1.36, +12.26]` (`56/32`), `Rank-1 Hit +5.85 pp [+1.14, +10.77]` (`50/29`), `R@1@0.3 +5.29 pp [+1.45, +9.30]` (`29/10`), `R@1@0.5 +3.62 pp [+0.82, +6.84]` (`20/7`).
- `dense_l14_otsu30 - k5_pe_l14_plus_b16`: `Any-Hit@5 +6.69 pp [+1.36, +12.26]` (`56/32`), `Rank-1 Hit -0.28 pp [-5.00, +4.71]` (`33/34`, NS tie), `R@1@0.3 +1.95 pp [-1.18, +5.46]` (`20/13`, NS), **`R@1@0.5 +2.51 pp [+0.28, +5.06]`** (`16/7`).
- `dense_l14_otsu30 - spore_v3_vlm`: `Rank-1 Hit +14.21 pp [+9.33, +19.54]` (`67/16`), `R@1@0.3 +8.91 pp [+4.57, +13.81]` (`40/8`), `R@1@0.5 +6.13 pp [+2.59, +9.83]` (`27/5`).
- `dense_l14_adapt50 - dense_l14_otsu30`: `R@1@0.3 -0.28 pp [-1.18, +0.56]` (`1/2`), `R@1@0.5 -0.28 pp [-1.70, +1.13]` (`4/5`), `R@5@0.3 -1.11 pp [-3.16, +0.84]` (`4/8`) — reverted to simpler `vis_otsu_30_18` under our pre-registered fallback rule.
- **Ceilings on `dense_l14` (`400` uniform frames/clip):** `sampled_400f_covers_gt_exact = 0.961` (`tol15 = 1.0`), `nms_any_hit_k = {1: 0.2284, 5: 0.4763, 8: 0.5571, 16: 0.6713, 32: 0.7382, 64: 0.8635, 128: 0.9638, 256: 1.0}`, `oracle_anchor_otsu30 = {0.3: 0.7131, 0.5: 0.4903}` (vs. `pm4`: `0.6100 / 0.3259`).
- **Legacy retrieval ablation (`k=5`, `n=359`, `ViT-B-32`):** `Store-Uniform 0.1532` (isolates `+11.70 pp` ranking lift inside `SPORE v3`), `Raw-Top-k 0.2702`, `NMS 0.2841`, `zNMS 0.3008`, `AKS 0.2563`, `SPORE Scene-Only 0.2758`, `SPORE Capsule-Only 0.1978`, `SPORE v3 0.2702`.
- **Why legacy VLM `R@1@0.3` collapsed (`0.1170 -> 0.0446`, `2.6×`):** `Qwen2.5-VL-3B` returned a single timestamp on `88/89` `dev6` queries, triggering `_parse_vlm_span`'s fixed `±2.0 s` box (structurally unable to reach `tIoU>=0.3` on any GT `>13.33 s`).

### 4.2 Scoped Negative & Recipe-Screening Table (`nlq_dev6`, `n=89`, unless noted)

Per our methodological discipline, every negative below is **strictly scoped to the tested integration recipe**, not a general verdict on the underlying model family or temporal paradigm. Reference on `nlq_dev6`: `dense_l14_otsu30` = **`0.3146` Hit / `0.5955` Any5 (`0.5730` in `g16` pool) / `0.1910` `otsu@0.3` / `0.1124` `otsu@0.5`**.

| Tested Recipe / Heuristic | Split (`n`) | Key Metric vs. Ref | Cost / Provenance | Scoped Conclusion |
|---|---|---|---|---|
| `SPORE v3` MediaPipe+saliency vs `Unif-CLIP-zNMS` | `heldout24` (`359`) | `Any5 -3.06 pp [-8.96, +2.56]`; VLM `@0.3 0.00 pp` | `~1.7–3.3×` vs `~23.6×` rt | Capsule/gating complexity does not beat uniform OpenCLIP |
| MediaPipe+affine gating vs equal-budget Uniform | `vq_heldout35` (`209`) | `tAP@0.25 -0.19 pp [-4.29, +3.32]` | CPU gating overhead | Null as VQ2D keyframe-selection policy |
| `adaptive_med_050` boundary head vs `vis_otsu_30_18` | `heldout24` (`359`) | `R@1@0.3 -0.28 pp [-1.18, +0.56]` (`1/2`) | `dev6`-selected | Reverted to simpler `vis_otsu_30_18` |
| `Qwen2.5-VL-3B` `5×3` filmstrip (`#1–#5` pick) | `dev6` (`89`) | Rel `0.3034/0.1798`; Chron `0.2697/0.1461` | `1.338 s/q` | Severe `#1` ordinal collapse (`87/89` rel, `86/89` chron) |
| `Qwen2.5-VL-3B` pointwise binary logprobs (`1f`/`3f`) | `dev6` (`89`) | `k16_3f+zl_z`: `0.3596 Hit` (`+4.49 pp [-2.13, +12.00]`), `0.2022 @0.3` (`+1.12 pp`) | **`46.6 s/q`**, `4,044 MB`, `--image-min-tokens 1024` | Modest calibration gap (`3f` GT `+0.0729` vs `-0.2383`), NS & `~5,300×` slower than `8.8 ms/q`; `k16_3f_pure` hurt `@0.5` (`-5.62 pp`); `1f` hurt Hit (`-8.99 pp`) |
| `V-JEPA 2` (`vitl-fpc64-256`, `16`-frame causal windows) scalar fusion | `dev6` (`89`) | Best `rk16__ctx_tgt_diff__w0.25`: `0.3034/0.1798` (`ctx_tgt_diff` GT `+0.5265` vs `-0.0019`) | `9.91×` rt, `1,275.9 MB`, `2.20 MiB/hr`, MIT | **Screen only:** `49` query-agnostic scalar variants, **no CIs in JSON**; native query-conditioned projection untested |
| `VideoCLIP-XL-v2` single-weight fusion (`w=0.5`, `8`-frame `4 s` bursts) | `dev6` (`89`) | `vcxl`: `0.2360 Hit` (`-7.87 pp [-14.63, -2.27]`); reversed ctrl identical (`0.2360`); fusion `0.2584 Hit / 0.2022 @0.3` | `11.63×` rt (`5.42 s/q` on-demand), `3,810 MB`, `cc-by-nc-sa-4.0` | Single-recipe test; order-insensitive under reversed-frame control; v2 data delta unenumerated |

### 4.3 Ego4D-VQ2D Cross-Split Validation & Gating Ablation (`heldout35`, `n=209`)

![VQ2D Efficiency Trade-off & Null Gating Delta](figures/vq2d_pareto.png)

| System (Unseen 35 clips, `n=209` valid of 210) | `tAP@0.25` | `stAP@0.25` | `Rec@0.50` | `Success` | Search Eff. | Query Lat. |
|---|---:|---:|---:|---:|---:|---:|
| SPORE Pre-P0+P1 | 0.0789 | 0.0358 | 12.06% | 25.84% | 89.32% | 0.643 s |
| SPORE `v1` P0+P1 (`dev15`-derived fixes) | 0.0927 | 0.0450 | 16.25% | 24.88% | 85.79% | 3.602 s |
| **SPORE `v3` DINOv2-224 routing (0 OpenCLIP)** | **0.0971** | **0.0494** | **16.52%** | **26.32%** | 85.90% | 4.795 s |
| SPORE Store-Only (`0` MP4 seeks) | 0.0554 | — | — | — | **92.60%** | **0.593 s** |
| Equal-Budget `SPORE Gated + DINOv2` (q82) | 0.0980 | 0.0575 | 14.07% | 25.36% | 85.99% | 3.227 s |
| Equal-Budget `Uniform + DINOv2` (q82) | 0.0999 | 0.0621 | 14.10% | 26.32% | 86.42% | 3.276 s |
| *SiamRCNN\* (published sup., `vq_train`, full val)* | *0.22* | *0.15* | *32.92%* | *43.24%* | *0% (5 fps)* | *dense* |
| *VQLoC\* (published sup., `vq_train`, full val)* | *0.31* | *0.22* | *47.05%* | *55.89%* | *0% (5 fps)* | *dense* |

Equal-budget `SPORE - Uniform` differences all cross zero (`tAP@0.25 -0.0019 [-0.0429, +0.0332]`, `stAP@0.25 -0.0047 [-0.0348, +0.0242]`). `dev15`-motivated P0+P1 eviction fixes lifted `heldout35` `Recovery@0.50` by **`+4.19% [+1.93%, +6.40%]`**. Online causal snapshots (`n=18`) confirmed zero offline future leakage (`thit=0.1111` both).

---

## 5. Local Systems Microbenchmark (Latency & Call Reduction)

Evaluated on 3 short clips (`22` queries vs. `YOLO-World-S` pseudo-GT, `spore-eval-v3`) strictly as a **query-latency, detector-call, and architectural ablation microbenchmark**:

| Local Session | Semantic | `loc@.3` | `loc@.5` | Mean IoU | Compact Store | Detector Calls/Q | Dense Calls | Ingest Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Aria `cook_45s` (10 Qs) | .700 | 1.000 | 1.000 | .826 | 2.94 MB | 7.90 | 150 | 16.09 s (`~2.8×` rt) |
| HoloAssist `switch_34s` (8 Qs) | .750 | .750 | .750 | .611 | 1.88 MB | 7.38 | 128 | 8.50 s (`~4.0×` rt) |
| Aria `play_45s` (4 Qs) | 1.000 | .667 | .667 | .475 | 3.02 MB | 4.75 | 150 | 15.62 s (`~2.9×` rt) |

Three systems findings: (1) **Full Context >> Tight Crops** (dropping context cuts `cook` `loc@0.3` `1.00 -> 0.25` and `switch` `0.75 -> 0.00`; context-first cuts detector calls `42–57%`); (2) **In-place `YOLOWorld` caching (`~15×`)** (`0.11–0.14 s` vs. `~2.1 s` `set_classes`); (3) **`C2fAttn` cross-prompt interference** (appending support labels alters text-conditioned features, `cutting board` `1 -> 0`).

---

## 6. Privacy, Model Licenses, and Limitations

- **Privacy & Retention:** `dense_l14_otsu30` retains **zero raw pixels** (`5.95 MiB/hr` FP16 vectors only, substantially reducing bystander-face/text exposure compared to JPEG archives, though embedding-inversion risks remain non-zero). Legacy split stores (`150.0–183.0 MiB/hr`) preserve `640 px` JPEGs locally and should enforce a rolling TTL (or `WebP q=70` at `69.8 MiB/hr` total for Mode B).
- **Non-Commercial & Pretraining Disclosures:** Chronicle/SPORE code is **MIT**. Pretrained backbones evaluated are web-pretrained (zero Ego4D training claimed, subject to standard web-scale overlap caveats): **`PE-Core-B-16` / `PE-Core-L-14-336`** use Meta's license with a gated Hugging Face model card (verify before commercial use); **`VideoCLIP-XL-v2`** is **`cc-by-nc-sa-4.0`** (non-commercial) with an unenumerated v2 data delta; `V-JEPA 2` is MIT; `SigLIP 2` and `DINOv2` are Apache-2.0; `OpenCLIP` is MIT.
- **Threats to Validity & Open Work:** `nlq_heldout24` (`24` clips) and `vq_heldout35` (`35` clips) are disjoint subsets, not full `nlq_val`/`vq_val` (no SOTA claims). Reconciling `nlq_val` v2.0 (`4,554` queries) against `LTE` (`5,462`), evaluating native query-conditioned temporal encoders, and developing transductive ranking mechanisms (`M1`) to close the **`Rank-1 (0.2284) -> Any-Hit@32 (0.7382)`** gap remain planned v2 work once full `nlq_val` access is available.

---

## 7. Conclusion

On an `8 GB` consumer laptop GPU, **zero-JPEG `PE-Core-L-14-336` indexing (`dense_l14_otsu30`)** at **`5.95 MiB/hr`**, **`17.93×` rt ingest**, and **`8.80 ms/q` warm** achieves **`0.4763 Any-Hit@5` (`0.7382 @32`), `0.2284 Rank-1 Hit`, `0.1337 R@1@0.3`, and `0.0808 R@1@0.5`** on `nlq_heldout24` (`n=359`), beating same-pipeline `PE-Core-B-16` (`+5.29 pp` `@0.3`), Stage-2 `k5` (`+6.69 pp` `Any-Hit@5`, `+2.51 pp` `@0.5`), and legacy `SPORE v3 + Qwen2.5-VL-3B` (`+8.91 pp` `@0.3`) with zero pixel storage or `.mp4` seeks. Paired with our VQ2D/NLQ gating falsifications and scoped Phase-2 integration-recipe table, the evidence establishes compact single-encoder indexing + z-normalized scoring + late binding as the cleanest consumer-GPU foundation—while pinpointing Rank-1 disambiguation across the `0.7382` `Any-Hit@32` ceiling as the next algorithmic frontier.
