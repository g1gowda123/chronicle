# SPORE: Sparse Perception with Open-vocabulary Retrieval and Evidence

> **Status:** Single canonical paper draft (`research/spore-perception` / `spore-perception` mirror).  
> **Frozen evaluation anchor:** Tag `spore-eval-v3` (commit `f1eaad229b3e6ce55318f21e8e8dda9ae2d2c36b`, superseding `v1` `5c70452` and `v2` `e54c6c1`).  
> **Extended logs:** Negative experiments & design notes are archived in [SPORE_PAPER.md](SPORE_PAPER.md) (Appendix/Log) and [SPORE.md](SPORE.md) (History); Ego4D manifests & paired bootstrap CIs are in [EGO4D_EVAL.md](EGO4D_EVAL.md) and [`manifests/`](manifests/).

---

## Abstract

Building queryable episodic memory for multi-hour egocentric video on consumer hardware (`8 GB` VRAM) involves a stark trade-off: running open-vocabulary detectors or vision-language models (VLMs) densely commits to a fixed prompt vocabulary and heavy compute per frame, whereas saving raw compressed video leaves memory opaque to language queries. We present an empirical systems study and architecture evaluation of **SPORE** (*Sparse Perception with Open-vocabulary Retrieval and Evidence*), a training-free, offline-ingest sparse episodic indexing layer implementing **perceive less, name later**. During ingest (`~1.7–3×` real-time with MediaPipe, `~3.3×` without MediaPipe, flat `O(1)` per minute), SPORE builds object-agnostic interaction capsules and compressed context keyframes in a two-tier split store (`150.0–183.0 MiB/hr`: `~25–26 MiB/hr` JSON index + `~125–157 MiB/hr` `640 px` JPEG `q=82` contexts, bounded by densest-gap eviction). At query time, SPORE supports zero-detector-call VLM frame retrieval (`retrieve_contexts`), budgeted open-vocabulary detection (`answer`), and cached DINOv2 `ViT-S/14` visual-crop localization (`query_visual`, skipping OpenCLIP cleanly on visual queries).

We report both what SPORE accelerates and where its ingest complexity fails to outperform simpler retrieval baselines. On **Ego4D-NLQ** held-out (**24 unseen videos, 359 queries**), supplying `Qwen2.5-VL-3B` with `k=5` SPORE-retrieved keyframes (`206.1 KB/query`, **`0.0706 s`** retrieval via causal intra-clip z-normalized dual-channel fusion) lifts end-to-end point localization by **`+5.85 pp`** over equal-resolution `Raw-Uniform-5` (`0.0864` vs. `0.0279`, `95% CI [+3.14, +8.58]`, `disc 28/7`), lifts `VLM R@1 (tIoU >= 0.3)` by **`+3.90 pp`** (`0.0446` vs. `0.0056`, `95% CI [+1.98, +5.80]`, `disc 16/2`), and boosts retrieval `Any-Hit@5` by **`+14.76 pp`** (`0.2702` vs. `0.1226`, `95% CI [+8.38, +21.31]`; `+7.80 pp` over `v1` `0.1922`, `95% CI [+3.19, +11.96]`). However, an equal-budget Uniform-FPS OpenCLIP baseline (`~0.83 fps` + z-norm + episode NMS, `14–21 s` ingest per 8-min clip) matches or slightly exceeds full SPORE in both retrieval (`0.3008` vs. `0.2702`, `-3.06 pp [-8.96, +2.56]`; vs. `AKS` `0.2563`; vs. `SPORE Scene-Only` `0.2758`) and downstream VLM `R@1 (tIoU >= 0.3)` (`0.0446` vs. `0.0446`, `0.00 pp [-2.25, +2.33]`). Likewise, on **Ego4D-VQ2D** (**35 unseen validation videos, 209 queries**), DINOv2-224 routing achieves `tAP@0.25 = 0.0971` (`Recovery = 16.52%`, `Success = 26.32%`) while touching `14.1%` of clip frames (`0.0554` store-only with zero MP4 reads), and an equal-budget ablation shows SPORE's hand+affine keyframe gating **ties** uniform sampling (`0.0980` vs. `0.0999`, `-0.19 pp [-4.29, +3.32]`). Alongside three mechanistic findings on open-vocabulary detection (context frames vs. tight crops, `~15×` `set_classes` caching, and `C2fAttn` prompt non-compositionality), these paired positive and negative results isolate what drives performance—**compact frame indexing + z-normalized scoring + late binding**, rather than MediaPipe or saliency-crop gating—and position SPORE as an offline indexing and assisted-scrubbing layer.

---

## 1. Introduction & Positioning

Long-horizon wearable and robotic video streams confront consumer hardware (`8 GB` VRAM) with three coupled bottlenecks: fixed-vocabulary commit at ingest, VLM context limits (`k` keyframes per prompt), and unbounded pixel storage. SPORE separates **offline/batched label-free indexing** from **budgeted query-time binding**. Rather than claiming parity with supervised dense trackers (`VQLoC`), 3D trajectory memory (`LTE`), or live always-on wearable memory, we frame SPORE as an **empirical systems evaluation** asking three falsifiable questions:

1. **Semantic VLM Front-End vs. Unindexed Uniform (`Ego4D-NLQ`):** Does a training-free OpenCLIP episodic index improve open-ended VLM localization over raw uniform frames at matched byte/frame budgets? **Yes (`+5.85 pp` VLM point-hit, `disc 28/7`; `+3.90 pp` `R@1@0.3`, `disc 16/2`; `+14.76 pp` retrieval `Any-Hit@5`, `disc 77/24`).**
2. **Capsule/Gating Contribution vs. Uniform-FPS OpenCLIP (`Ego4D-NLQ`):** Do MediaPipe gating and saliency-proposal `ObjectCapsule`s beat equal-budget Uniform-FPS OpenCLIP (`~0.83 fps`) or `SceneCapsule`-only retrieval? **No (`-3.06 pp [-8.96, +2.56]` vs. `Uniform-OpenCLIP-zNMS`; `-0.56 pp [-3.53, +2.37]` vs. `Scene-Only`; `0.00 pp [-2.25, +2.33]` on VLM `R@1@0.3`).**
3. **Visual-Crop Gating (`Ego4D-VQ2D`):** Does MediaPipe hand + affine motion keyframe gating improve instance-crop localization over equal-budget uniform keyframes? **No (`-0.19 pp`, 95% CI `[-4.29, +3.32]`).**

### Contributions
1. **Ego4D-NLQ Pareto & Retrieval-Baseline Audit (`n=359`, 24 unseen videos):** `SPORE v3` beats unindexed uniform sampling across `k = 1..16` (`0.2702` at `k=5`, `206.1 KB`, beating `Raw-Uniform k=12` `0.2618` at `515.3 KB`, `-60%` evidence bytes), while an equal-budget comparison against `Uniform-OpenCLIP` (`0.2702–0.3008`) and `AKS` (`0.2563`) isolates frame-level OpenCLIP + z-norm + episode NMS as the true NLQ driver and diagnoses the `0.1170 → 0.0446` (`2.6×`) VLM interval-emission cliff.
2. **Ego4D-VQ2D validation & double keyframe-gating falsification (`n=209`, 35 unseen videos):** Quantifies the ~3× gap vs. supervised VQLoC and demonstrates across both VQ2D and NLQ that DINOv2/OpenCLIP frame matching, densest-gap eviction, and intra-query `score_z`—not MediaPipe hand/affine gating—drive localization.
3. **Two-tier split store with densest-interior-gap eviction & exact byte accounting:** Prevents silent erasure of early video (`t = 0..159 s` FIFO failure fixed, lifting VQ2D Recovery by `+4.19% [+1.93%, +6.40%]`) at **`150.0–183.0 MiB/hr`** (`~25–26 MiB/hr` JSON index + `~125–157 MiB/hr` JPEGs).
4. **Mechanistic open-vocabulary systems analysis:** Documents full-context vs. tight-crop necessity, `~15×` in-place `YOLOWorld` text-feature caching, and `C2fAttn` cross-prompt interference.

---

## 2. Related Work & Positioning

| System Family | Representative Methods | Indexing / Memory Model | Published Benchmarks vs. SPORE | Key Difference in SPORE |
|---|---|---|---|---|
| **Long-Video VLM Selection & Caching** | **AKS** (CVPR 2025), **ReKV** (ICLR 2025), **EgoRAG / EgoLife** (CVPR 2025) | Relevance+coverage splitting (`AKS`), VLM KV-cache offload (`ReKV`), or eager hourly VLM/ASR captions (`EgoRAG`) | On `nlq_heldout24` (`k=5`), `AKS` over uniform OpenCLIP scores gets `0.2563` `Any-Hit@5` (`0.2702` SPORE / `0.3008` Unif-zNMS) | **VLM-agnostic `150–183 MiB/hr` index:** Avoids eager captioning or VLM-locked KV-caches; feeds `206 KB/q` JPEGs (`70.6 ms/q` retrieval) to any downstream VLM, detector, or crop matcher |
| **Unified Embodied Trajectory Memory** | **LTE** (`arXiv:2609.04802`, NeurIPS 2026) | Object-centric linguistic motion phases + sparse 3D anchors + octree spatial pruning | **`28.75% R@1 / 55.10% R@5`** zero-shot Ego4D-NLQ (`@0.3`), `0.43 s/q` on 24h SMB | **Zero 3D anchors / octree / domain-trained trajectory encoders:** Evaluates a lightweight 3B VLM over 5 retrieved JPEGs (`4.46%` `R@1@0.3`); `LTE` represents the ceiling of a richer spatial-trajectory architecture |
| **Training-Free & Streaming VQ2D** | **RELOCATE** (CVPR 2025), **ESOM** (WACV 2026 OVQ2D) | **SAM / SAM 2 + DINOv2** region memory + query expansion (`RELOCATE`); online YOLO discovery + EgoStark SOT tubes (`ESOM`) | `RELOCATE`: **`0.41 tAP@0.25`, `0.33 stAP@0.25`, `58.0% Success`** (`vq_val`). `ESOM`: **`4.02% Success`** non-oracular streaming OVQ2D (`31.91%–81.92%` with oracle tracker/detector) | **Multi-task 8 GB consumer footprint:** Skips SAM2 at ingest (`0.0971` VQ2D `tAP@0.25`, `26.32% Success`; `0.0554` store-only in `0.59 s/q`) while also serving NLQ & `YOLO-World` |
| **Supervised Dense VQ2D** | **SiamRCNN** (Ego4D baseline), **VQLoC** (NeurIPS 2023) | Task-trained (`vq_train`) Siamese/query-conditioned dense 5 fps frame scanners (`VQLoC` ~36 fps) | **`0.22–0.31 tAP@0.25`**, `0.15–0.22 stAP@0.25`, `43.2%–55.9% Success` (full `vq_val`) | Zero `vq_train` supervision; exposes the accuracy-vs-generality trade-off across NLQ, VQ2D, and open-vocab detection |

---

## 3. Architecture

### 3.1 Sparse Causal Ingest (~`1.7–3×` Real-Time, `O(1)` per Minute)
Frames decode at `4 fps` (`640 px` max width, skipping intermediate `7/8` frames with `cap.grab()`). After CPU affine camera-motion compensation and MediaPipe hand landmarking, keyframes trigger on visual change (`change_threshold=0.035`), hand presence, pan end, or `keyframe_max_gap=1.2 s`. Proposals (single-pass saliency, `O(1)` integral boxes, post-NMS HSV histograms) are embedded with GPU `F.interpolate` + FP16 OpenCLIP `ViT-B-32` (`laion2b_s34b_b79k`) into `ObjectCapsule` instances bounded by hysteresis eviction (`evict_to(max_capsules)` above `max_capsules + 80`, maintaining flat `O(1)` ingest cost per minute: `20.8–23.1 s/min` on 4-min video and `15.0–16.1 s` for `45 s` clips).

### 3.2 Two-Tier Store & Densest-Gap Eviction
Compressed full keyframes (`ContextFrame`, JPEG quality `82`, `0.75–1.5 s` target spacing, capped at `max_frames=400`) are stored alongside `index.json` via `CapsuleStore.save(..., split=True)`. Rather than FIFO deletion—which erases early episodes in long recordings—`add_context` evicts the interior frame with minimum `ts[i+1] - ts[i-1]`, bounding worst-case temporal gaps across 8-minute clips to `<= 1.9 s` at `183.0 MB/hr`.

### 3.3 Three Query-Time Binding Paths (`SporeQueryEngine`)
1. **VLM Context Retrieval (`retrieve_contexts`, `0` detector calls):** On multi-minute streams (`span > 90 s`, `>= 12` scenes), applies causal intra-clip z-normalized dual-channel fusion (`SceneCapsule` + `ObjectCapsule` peaks) and adaptive episode NMS (`min(6.0, span / (k * 14))`) in `0.071 s/query`, while short clips (`<= 90 s`) preserve the direct max-score path (`top-k` chronological keyframes, `~42 KB/frame`).
2. **Late-Binding Open-Vocabulary Detection (`answer`):** Routes top capsules/contexts, updates `YOLOWorld` text features in place (`0.11–0.14 s` vs. `2.1 s` rebuild), and fuses multi-frame tracks.
3. **Dense Visual-Crop Localization (`query_visual`):** Uses a unified cached DINOv2 (`vit_small_patch14_dinov2.lvd142m`, 88 MB) backbone at both routing (`224x224` CLS + patch similarity, skipping OpenCLIP completely) and Stage-2 localization (bidirectional Chamfer maps + HSV histograms, `score_z` normalization), plus bidirectional 5 fps Stage-3 track expansion (`--expand-track`).

---

## 4. Public Benchmarks: Ego4D-NLQ & Ego4D-VQ2D

All Ego4D splits (`vq_dev15`, `vq_heldout35`, `nlq_dev6`, `nlq_heldout24`) are strictly `video_uid`-disjoint (manifests in `docs/research/manifests/`).

### 4.1 Ego4D-NLQ Equal-Budget VLM Benchmark (`nlq_heldout24`, 24 unseen clips, `n=359`)

![NLQ Pareto & Equal-Budget VLM Results](figures/nlq_pareto.png)

Both policies supply identical image count (`k=5`), resolution (`640 px` JPEG `q=82`, $2\times 3$ contact sheet `256x192`/tile), prompt, and `Qwen2.5-VL-3B` weights; `Raw-Uniform-5` decodes directly from raw `.mp4` with zero SPORE ingest (`24` clip-cluster bootstrap CIs, `B=10,000`):

| Metric | SPORE-5 (`v3`, `95% CI`) | Uniform-OpenCLIP-zNMS | Raw-Uniform-5 (`95% CI`) | Delta vs. Raw-Uniform (`95% CI`) |
|---|---:|---:|---:|---:|
| **VLM Point-Hit** (`±1.5 s` tol) | **0.0864** `[0.0597, 0.1130]` | **0.1198** | 0.0279 `[0.0111, 0.0457]` | **`+0.0585`** `[+0.0314, +0.0858]` |
| **VLM `R@1 (tIoU >= 0.3)`** (`±2s` fallback) | **0.0446** `[0.0282, 0.0616]` | **0.0446** | 0.0056 `[0.0000, 0.0172]` | **`+0.0390`** `[+0.0198, +0.0580]` |
| **VLM `R@1 (tIoU >= 0.3)`** (`dev6`-derived `±4s`) | 0.0529 | **0.0641** | — | — |
| **VLM `R@1 (tIoU >= 0.5)`** | **0.0195** `[0.0057, 0.0355]` | **0.0195** | 0.0000 `[0.0000, 0.0000]` | **`+0.0195`** `[+0.0057, +0.0355]` |
| **Retrieval `Any-Hit@5`** | **0.2702** `[0.2117, 0.3261]` | **0.3008** | 0.1226 `[0.0881, 0.1543]` | **`+0.1476`** `[+0.0838, +0.2131]` |
| **Retrieval `Rank-1 Hit`** | **0.0975** `[0.0669, 0.1282]` | **0.1142** | 0.0306 `[0.0144, 0.0483]` | **`+0.0669`** `[+0.0377, +0.0951]` |
| **Retrieval `R@5 (tIoU >= 0.3)`** | **0.1170** `[0.0805, 0.1563]` | **0.1198** | 0.0223 `[0.0083, 0.0386]` | **`+0.0947`** `[+0.0557, +0.1369]` |

- **Retrieval Baselines & Component Ablations (`k=5`, `n=359`):** Across equal-budget (`400` frames, `640 px` `q=82`) OpenCLIP baselines, `Uniform-OpenCLIP` reaches `0.2702` (`Raw Top-k`, `delta = 0.0000 [-0.0466, +0.0469]`), `0.2841` (`+ Episode NMS`, `-1.39 pp`), **`0.3008`** (`+ z-norm + Episode NMS`, `-3.06 pp [-8.96, +2.56]` vs. `SPORE v3`), and `0.2563` (`AKS` CVPR 2025, `+1.39 pp [-3.27, +6.12]`). Within SPORE, `Store-Uniform` (`0.1532` on `heldout24`, `0.1124` vs. `0.2247` on `dev6`) isolates the `+11.70 pp` gain of `v3` ranking on `heldout24`, while `Scene-Only` (`0.2758`, `-0.56 pp [-3.53, +2.37]`) matches full `SPORE v3` (`0.2702`), showing `ObjectCapsule` proposals do not lift NLQ retrieval beyond frame-level OpenCLIP.
- **VLM Boundary Cliff (`0.1170 → 0.0446`, `2.6×`):** Both `SPORE v3` (`0.1170 → 0.0446`) and `Uniform-OpenCLIP-zNMS` (`0.1198 → 0.0446`, `2.7×`; `VLM Point-Hit 0.1198`, `-3.34 pp [-7.10, +0.28]` vs. SPORE) lose ~60–63% of retrieval `R@5@0.3` at the VLM stage (similar to `Raw-Uniform`'s `0.0223 → 0.0056`, `4.0×`) because `Qwen2.5-VL-3B` emitted a single timestamp on `88/89` `dev6` queries, triggering `_parse_vlm_span`'s fixed `±2.0s` box (`±4.0s` derived on `dev6` raises `dev6` `0.0899 → 0.1236` and `heldout24` `0.0446 → 0.0529` / `0.0641`).
- **Pareto Sweep (`k=1..16`):** `SPORE v3` (`k=5`, `0.2702` at `206.1 KB`) beats `Raw-Uniform k=12` (`0.2618` at `515.3 KB`, `-60%` bytes), while `SPORE Scene-Only` (`0.4958`) and `Uniform-OpenCLIP-zNMS` (`0.4847`) match `SPORE v3` (`0.4819`) at `k=16`. Compared against `v1` (`0.1922`), `v3` z-fusion lifted `Any-Hit@5` by **`+7.80 pp` (`95% CI [+3.19, +11.96]`)** and cut retrieval latency `2.3×` (`0.165 s` -> `0.071 s/q`).
- **Pre-Registered Next-Gen Encoder & Boundary Check, plus `dev6`-Selected Stage-2 Reranking (`dev6` → `heldout24`, `400` uniform frames/clip):** Swapping `ViT-B-32` (`2.98 MiB/hr`, `0.3008` `Any-Hit@5`) for `ViT-B-16-SigLIP2` (`webli`, 768-D, `48.1 s`) lifts `nlq_heldout24` `Any-Hit@5` to **`0.3649`** (`+6.41 pp [+2.03, +10.80]`; `k=16` `0.5487`), and `PE-Core-B-16` (`meta`, 1024-D, `5.95 MiB/hr`, `46.8 s`, `29.55×` rt across `11,343.2 s`) reaches **`0.4150`** FP32 (`0.4095` FP16 cache, `+11.42 pp [+5.82, +17.49]`; `k=8` `0.4930`, `k=16` **`0.5961`**, `8.25 ms/q` CPU w/ `vis_otsu`). Over `PE-Core-B-16` (`±2 s` `0.0529–0.0585`), a trivial fixed **`±4 s`** box recovers almost all `R@1@0.3` gain (`0.0752–0.0836`; pre-registered `vis_otsu` is NS vs `±4 s` at `0.3` and significantly positive on `baseline_pe_b16` `+1.95 pp [+0.29, +3.45]` at `tIoU>=0.5`), while `Qwen2.5-VL-3B` contact sheets stay flat (`P=0.362–0.376`, `0.1504–0.1560`). Selecting **`k5_pe_l14_plus_b16`** on `dev6` (`0.2584` Hit, among 5 Stage-2 variants; secondary variants exploratory) as our `dev6`-selected primary `PE-Core-L-14-336` reranker reaches **`0.2312` `Rank-1 Hit`** (`+6.13 pp [+2.83, +9.57]` vs `PE-B16`, `+8.08 pp [+2.75, +13.87]` vs `r2fb` VLM), **`0.1170` `R@1@0.3`** (`±4s`; `0.1142` `vis_otsu`, `+6.96 pp [+3.48, +10.61]` vs `SPORE v3+VLM (±2 s)`), and **`0.0557` `R@1@0.5`** (`vis_otsu`, `+1.95 pp [+0.28, +3.68]` over `±4s`) at **`0.696 s/q`** (prior single-run `.mp4` seek Mode A, `0` frame bytes, uncontrolled cache/no warmup). Interleaved NVMe `btrfs` Mode B (`3×` repeats after warmup; `POSIX_FADV_DONTNEED` OS cache-drop / warm; incl. `L14` text encode, excl. `8.25 ms` `B16` stage -> `~0.163 s/q` cold E2E) drops `k5_plus_b16` to **`0.155 s/q` cold (`0.152 s/q` warm)** under `JPEG q=82` (`42.28 KB` mean over `3,043` union frames / est. `131.8 MiB/hr` total: `0.4095 / 0.2173 / 0.1058`), or **`0.160 s/q` cold (`0.157 s/q` warm)** under `WebP q=70` (`21.44 KB` union / est. `69.8 MiB/hr` total: `0.4095 / 0.2145 / 0.1114`, NS Hit/`otsu@0.3` vs JPEG/MP4, `otsu@0.5 +0.56 pp [0.00, +1.42]`). Within the exploratory `JPEG q=82` sweep, `k=8` (`0.253 s/q` cold NVMe) hits `0.4429 / 0.2284 / 0.1142` (NS vs MP4 `k5` Hit/`otsu@0.3` w/ `+3.34 pp` Any5); exploratory `k16_l14` (`0.527 s/q` JPEG / `2.118 s/q` MP4 single-run) scores `0.1393`/`0.1226` `0.3` and `0.0864`/`0.0724` `0.5` (NS/touching-zero vs MP4).
- **Dense `PE-Core-L-14-336` Confirmatory Result (`dev6` → `heldout24`, locked single-shot, zero JPEGs/seeks):** Indexing `400` uniform frames directly with `PE-Core-L-14-336` (`1024-D`, identical **`5.95 MiB/hr`** FP16 index bytes, trading heavier **`17.93×` rt ingest** at `3,465.2 MB` peak VRAM vs `B16`'s `~29.55×` rt for `0` JPEGs, `0` MP4 seeks, and **`8.80 ms/q` warm** retrieval) removes the frame archive and query seeks altogether (`24`-clip subset). Pre-registered `dense_l14_adapt50` (`0.1309 R@1@0.3 / 0.0780 R@1@0.5`) lost by 1 query to simpler `dense_l14_otsu30` (`-0.28 pp [-1.18, +0.56]` at `0.3`, `disc 1/2`), so **`dense_l14_otsu30`** (`vis_otsu_30_18`) is retained strictly via our pre-registered fallback rule (zero held-out retuning). Same-pipeline `L14` cleanly outperforms `dense_b16_otsu30` (`0.2284/0.1337/0.0808` vs `0.1699/0.0808/0.0446`, `Any-Hit@5 0.4763 vs 0.4095`; `+5.85 pp [+1.14, +10.77]` Hit, `+5.29 pp [+1.45, +9.30]` `@0.3`, `+3.62 pp [+0.82, +6.84]` `@0.5`); against Stage-2 `k5_pe_l14_plus_b16`, `Rank-1 Hit` ties (`0.2284` vs `0.2312`, `-0.28 pp` NS) and `R@1@0.3` is NS (`0.1337` [`±4s 0.1365`] vs `0.1142`, `+1.95 pp [-1.18, +5.46]`), trading a tied Rank-1 for **`+6.69 pp [+1.36, +12.26]` `Any-Hit@5`** (`0.6713` `@16`, `0.7382` `@32`) and **`+2.51 pp [+0.28, +5.06]` `R@1@0.5`** (`0.0808` vs `±4s 0.0669`, `16/7`). Official Ego4D v2.0 `nlq_val.json` (`230105`, `303` videos / `415` clips / `4,554` total / `4,552` non-empty queries) vs LTE `5,462` remains `full-val, protocol-reconcile-pending`.

### 4.2 Ego4D-VQ2D Cross-Split Validation & Gating Ablation (`heldout35`, 35 clips, `n=209`)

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

- **Null Gating Delta:** Equal-budget `SPORE - Uniform` differences all cross zero (`tAP@0.25 -0.0019 [-0.0429, +0.0332]`, `stAP@0.25 -0.0047 [-0.0348, +0.0242]`). Thus MediaPipe+affine gating can be bypassed or simplified for pure VQ2D without losing accuracy.
- **Eviction & Tracking Delta:** `dev15`-motivated P0+P1 fixes improved `heldout35` `Recovery@0.50` by **`+4.19%` (`95% CI [+1.93%, +6.40%]`)**. Online causal snapshots (`n=18`) confirmed zero offline future leakage (`thit=0.1111` both).

---

## 5. Local Systems Microbenchmark (Latency & Call Reduction)

Evaluated on 3 short clips (`22` queries against `YOLO-World-S` pseudo-GT, re-run on **`spore-eval-v3`**) strictly as a **query-latency, detector-call, and architectural ablation microbenchmark** (not a general accuracy benchmark):

| Local Session | Semantic | `loc@.3` | `loc@.5` | Mean IoU | Compact Store | Detector Calls/Q | Dense Calls | Ingest Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Aria `cook_45s` (10 Qs) | .700 | 1.000 | 1.000 | .826 | 2.94 MB | 7.90 | 150 | 16.09 s (`~2.8×` rt) |
| HoloAssist `switch_34s` (8 Qs) | .750 | .750 | .750 | .611 | 1.88 MB | 7.38 | 128 | 8.50 s (`~4.0×` rt) |
| Aria `play_45s` (4 Qs) | 1.000 | .667 | .667 | .475 | 3.02 MB | 4.75 | 150 | 15.62 s (`~2.9×` rt) |

On HoloAssist `switch_34s` real human action annotations (12 events), action-capsule consolidation recovers `1.00` recall at `tIoU>=0.1` (`0.917` at `0.2–0.3`). On local un-timestamped `Qwen2.5-VL-3B` Pareto checks (`n=94` across 8 local clips; `cook_45s` `0.700 vs 0.600`, `z210_257s` `0.100 vs 0.075`), `SPORE+VLM` (`30/94 = 0.319`) matches `Uniform+VLM` (`30/94 = 0.319`) inside small-N noise while `SPORE+Det` climbs to `25/94 = 0.266`—reinforcing why multi-minute **Ego4D-NLQ (`n=359`)** is our load-bearing VLM evidence.

Three core systems findings (`SPORE_PAPER.md` §5):
1. **Full Context Frames >> Tight Crops:** Removing context frames drops Cook `loc@0.3` from `1.00` to `0.25` and Switch from `0.75` to `0.00`; context-first binding cuts detector calls by `42–57%`.
2. **In-Place `YOLOWorld` Caching (`~15×`):** Updating live predictor embeddings cut prompt switches from `~2.1 s` (`set_classes`) to `0.11–0.14 s`.
3. **Non-Compositionality in `C2fAttn`:** Appending support labels in one prompt alters text-conditioned `C2fAttn` features (`cutting board` hits `1 -> 0`), motivating single-term detection + VLM reading.

---

## 6. Privacy Threat Model, Retention Policy, and Limitations

### 6.1 Privacy Threat Model & Bounded Retention
Storing persistent compressed `640 px` JPEG keyframes (`ContextFrame`) of homes, faces, screens, and bystander interactions introduces privacy risk if exfiltrated:
- **What is exposed vs. not recoverable:** Retained JPEGs preserve coarse room layout, readable large text, and nearby faces; skipped inter-frames and cropped-out transient motions are unrecoverable once discarded.
- **Trust boundary:** `SporePerceiver`, `CapsuleStore`, YOLO-World, DINOv2, and local CUDA `Qwen2.5-VL` all execute strictly **on-device**. If a cloud VLM is plugged into `retrieve_contexts`, **only** the `top-k` JPEGs (`~210 KB`/query) leave the device—never the continuous stream or unqueried hours.
- **Retention control:** At **`150.0–183.0 MiB/hr`** (`NLQ`: `125.0 MiB/hr` JPEGs + `25.0 MiB/hr` JSON index; `VQ2D`: `156.7 MiB/hr` JPEGs + `26.3 MiB/hr` JSON index; `~3.6–4.4 GiB/day` unbounded), deployments should enforce a bounded rolling TTL (e.g., 24 h / `max_frames` LRU-gap purge) and can halve storage immediately via `WebP q=70` (`53.8%` of JPEG bytes) and binary `int8` embeddings; because `_evidence/` files are content-addressed in `index.json`, deleting expired evidence files unlinks those moments without rebuilding embeddings.

### 6.2 Technical Limitations & Threats to Validity
1. **Ingest Throughput (`1.7–3.3×` Full SPORE vs. `~23×` Scene-Only OpenCLIP):** Profiling `11aa6710` (`450 s`) shows `SporePerceiver` takes `205.08 s` with MediaPipe (`1,790` keyframes) and **`135.74 s`** without MediaPipe (`1,453` keyframes, **`1.51×` faster**), while uniform `400`-frame decode + OpenCLIP embedding takes **`19.07 s`** (**`~23.6×` real-time**; `13.4–21.2 s` across all 24 held-out clips). Because full-capsule ingest still takes `20–40 s/min`, SPORE is scoped as an **offline/batched indexing and assisted-scrubbing layer** rather than always-on live wearable memory.
2. **Model & Dataset Overlap Caveat:** OpenCLIP (`laion2b`), DINOv2 (`LVD-142M`), and YOLO-World are web-pretrained backbones; "training-free on Ego4D" is stated with the standard web-scale visual pretraining caveat.
3. **Evaluation Scope & Dev-to-Heldout Gap:** Ego4D runs evaluate 50 VQ2D clips and 30 NLQ clips (`0` overlap) rather than full `vq_val`/`nlq_val`. On VQ2D, `v3` `tAP@0.25` drops from `0.2580` on `dev15` (`n=93`) to `0.0971` on `heldout35` (`n=209`, `+0.0044 [-0.0319, +0.0405]` vs `v1`), reflecting harder/longer held-out clips and `dev15` selection bias. Pure 2D detectors remain unreliable for physical-absence verification ([ABSENCE.md](ABSENCE.md)) and spatial states ([STATE.md](STATE.md)).

---

## 7. Conclusion

On consumer hardware (`8 GB` VRAM), SPORE establishes both positive and negative architectural boundaries. Direct uniform **`PE-Core-L-14-336`** indexing (`5.95 MiB/hr` FP16 index, `17.93×` rt ingest at `3,465.2 MB` peak VRAM, `0` JPEGs, `0` MP4 seeks, **`8.80 ms/q` warm**) paired with parameter-free `vis_otsu_30_18` reaches **`0.4763` `Any-Hit@5`** (`0.6713` `@16`, `0.7382` `@32`), **`0.2284` `Rank-1 Hit`**, **`0.1337` `R@1@0.3`**, and **`0.0808` `R@1@0.5`** (`+2.51 pp [+0.28, +5.06]` over Mode A Stage-2 `k5_pe_l14_plus_b16`), eliminating the Stage-2 pixel cache (`131.8 MiB/hr` / `0.155 s/q`) and MP4 seek overhead (`0.696 s/q`) altogether while falsifying `dev6`-selected `adaptive_med_050` (`-0.28 pp` NS vs `otsu30`). At the same time, four falsification tests pinpoint what actually drives performance: neither MediaPipe+affine gating on **Ego4D-VQ2D** (`-0.19 pp`), MediaPipe gating + `ObjectCapsule` proposals on **Ego4D-NLQ** (`-3.06 pp` vs. `Uniform-OpenCLIP-zNMS`), nor a `Qwen2.5-VL-3B` contact-sheet reader over `PE-Core` (`-8.08 pp [-13.87, -2.75]` Hit vs `k5_pe_l14_plus_b16`) improve timestamp localization. The cleanest architecture stores compact single-encoder `PE-Core-L-14-336` / DINOv2 indices for offline mining (`17.93×` rt), reserves temporal/state-order reranking (`Any32 = 0.7382` ceiling) to close the `Rank-1 -> Any32` gap, uses late-binding detectors for spatial queries, and reserves VLMs for open-ended semantic QA.
