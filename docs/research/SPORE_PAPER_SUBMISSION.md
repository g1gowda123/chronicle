# SPORE: Sparse Perception with Open-vocabulary Retrieval and Evidence

> **Status:** Single canonical paper draft (`research/spore-perception` / `spore-perception` mirror).  
> **Frozen evaluation anchor:** Tag `spore-eval-v3` (commit `f1eaad229b3e6ce55318f21e8e8dda9ae2d2c36b`, superseding `v1` `5c70452` and `v2` `e54c6c1`).  
> **Extended logs:** Negative experiments & design notes are archived in [SPORE_PAPER.md](SPORE_PAPER.md) (Appendix/Log) and [SPORE.md](SPORE.md) (History); Ego4D manifests & paired bootstrap CIs are in [EGO4D_EVAL.md](EGO4D_EVAL.md) and [`manifests/`](manifests/).

---

## Abstract

Building queryable episodic memory for multi-hour egocentric video on consumer hardware involves a stark trade-off: running open-vocabulary detectors or vision-language models (VLMs) densely commits to a fixed prompt vocabulary and heavy compute per frame, whereas saving raw compressed video leaves memory opaque to language queries. We present an empirical systems study and architecture evaluation of **SPORE** (*Sparse Perception with Open-vocabulary Retrieval and Evidence*), a training-free, offline-ingest sparse episodic memory layer implementing **perceive less, name later**. During ingest (~`1.7–3×` real-time after GPU FP16/hysteresis optimization, flat `O(1)` per minute), SPORE builds object-agnostic interaction capsules and compressed full context keyframes in a two-tier split store (`183.0 MB/hr`, bounded by densest-gap eviction). At query time, SPORE supports zero-detector-call VLM frame retrieval (`retrieve_contexts`), budgeted open-vocabulary detection (`answer`), and cached DINOv2 `ViT-S/14` visual-crop localization (`query_visual`, skipping OpenCLIP cleanly on visual queries).

We report both what SPORE accelerates and where its ingest complexity fails to generalize. On **Ego4D-NLQ** held-out (**24 unseen videos, 359 queries**), supplying `Qwen2.5-VL-3B` with `k=5` SPORE-retrieved keyframes (`206.1 KB/query`, **`0.0706 s`** retrieval via causal intra-clip z-normalized dual-channel fusion) triples end-to-end point localization over equal-resolution `Raw-Uniform-5` (`0.0864` vs. `0.0279`, clip-cluster paired `+5.85 pp`, `95% CI [+3.14, +8.58]`), lifts `VLM R@1 (tIoU >= 0.3)` by `8.0×` (`0.0446` vs. `0.0056`, `+3.90 pp [+1.98, +5.80]`), and boosts retrieval `Any-Hit@5` to **`0.2702`** (`2.2×` over `0.1226` uniform; `+7.80 pp` over `v1` `0.1922`, `95% CI [+3.19, +11.96]`). Conversely, on **Ego4D-VQ2D** (**35 unseen validation videos, 209 queries**), DINOv2-224 routing achieves `tAP@0.25 = 0.0971` (`Recovery = 16.52%`, `Success = 26.32%`) while touching `14.1%` of clip frames (`0.0554` store-only with zero MP4 reads) — roughly `1/3` of supervised dense models (`VQLoC 0.31`, different setting) — and a controlled equal-budget ablation shows SPORE's hand+affine keyframe gating **ties** uniform frame sampling (`0.0980` vs. `0.0999`, `delta = -0.0019 [-0.0429, +0.0332]`). Alongside three mechanistic findings on open-vocabulary deployment (context frames vs. tight crops, `~15×` `set_classes` caching, and `C2fAttn` prompt non-compositionality), these paired positive and negative results define clear engineering boundaries for consumer egocentric memory.

---

## 1. Introduction & Positioning

Long-horizon wearable video streams confront consumer hardware (`8 GB` VRAM) with three coupled bottlenecks: fixed-vocabulary commit at ingest, VLM context limits (`k` keyframes per prompt), and unbounded pixel storage. SPORE separates **offline/streaming label-free indexing** from **budgeted query-time binding**. Rather than claiming parity with supervised dense trackers (`SiamRCNN`, `VQLoC`) or zero-cost "always-on" ingest (~`0.8–1.1×` real-time remains a first-class bottleneck today), we frame SPORE as an **empirical systems evaluation** asking two falsifiable questions:

1. **Semantic VLM Front-End (`Ego4D-NLQ`):** Does a training-free OpenCLIP + capsule episodic index improve open-ended VLM localization over raw uniform frames at matched byte/frame budgets? **Yes (`+5.85 pp` VLM point-hit, `3.1×`, `p_disc = 28/7`; `+14.76 pp` retrieval `Any-Hit@5`, `p_disc = 77/24`).**
2. **Visual-Crop Gating (`Ego4D-VQ2D`):** Does MediaPipe hand + affine motion keyframe gating improve instance-crop localization over equal-budget uniform keyframes? **No (`delta = -0.0019`, 95% CI `[-0.0429, +0.0332]`).**

### Contributions
1. **Ego4D-NLQ VLM Pareto evaluation (`n=359`, 24 unseen videos):** SPORE `v3` strictly dominates raw uniform sampling across `k = 1..16` (achieving `0.2702` at `k=5`, beating `Raw-Uniform k=12` `0.2618` with **60% fewer evidence bytes**) and delivers `3.1×`–`8.0×` higher downstream VLM localization accuracy at `k=5`.
2. **Honest Ego4D-VQ2D validation & keyframe-gating falsification (`n=209`, 35 unseen videos):** Quantifies the ~3× gap vs. supervised VQLoC and demonstrates with paired bootstrap CIs that DINOv2 patch matching, densest-gap eviction, and intra-query `score_z`—not hand gating—drive VQ2D localization.
3. **Two-tier split store with densest-interior-gap eviction:** Prevents silent erasure of early video (`t = 0..159 s` FIFO failure fixed, lifting VQ2D Recovery by `+4.19% [+1.93%, +6.40%]`) while compressing queryable episodic memory to `183.0 MB/hr`.
4. **Mechanistic open-vocabulary systems analysis:** Documents full-context vs. tight-crop necessity, `~15×` in-place `YOLOWorld` text-feature caching, and `C2fAttn` cross-prompt interference.

---

## 2. Related Work & Positioning

| System Family | Representative Methods | Indexing / Memory Model | Strengths vs. SPORE | Key Difference in SPORE |
|---|---|---|---|---|
| **Long-Video VLM RAG & Caching** | **AKS** (CVPR 2025), **ReKV** (ICLR 2025), **EgoRAG / EgoLife** (CVPR 2025) | Prompt-time optimization (`AKS`), VLM transformer KV-cache offload (`ReKV`), or eager hourly VLM/ASR text captions (`EgoRAG`) | Multi-day text narrative reasoning (`EgoRAG`) or frozen MLLM feature retention (`ReKV`) without a compact visual object index | **Model-agnostic `183 MB/hr` index:** Avoids eager VLM captioning or VLM-locked KV-caches; feeds `206 KB/q` JPEGs (`70.6 ms/q` retrieval) to any downstream VLM (`Qwen2.5-VL-3B`), open-vocab detector, or crop localizer |
| **Training-Free & Streaming VQ2D** | **RELOCATE** (CVPR 2025), **ESOM** (WACV 2026 OVQ2D) | **SAM / SAM 2 + DINOv2** region memory (`RELOCATE`), or single-pass online object discovery + SOT tubes (`ESOM`) | Tighter instance spatial masks (`RELOCATE`) or dedicated streaming tube tracking (`ESOM`, `~0.5–3.1 s/q`) | **Multi-task lightweight consumer 8 GB footprint:** Skips SAM2 at ingest; achieves `0.0971 tAP@0.25` (`0.0554` store-only in `0.59 s/q`) alongside NLQ retrieval (`0.2702 R@5`) and `YOLO-World` QA |
| **Supervised Dense VQ2D** | **SiamRCNN** (Ego4D baseline), **VQLoC** (NeurIPS 2023) | Task-trained (`vq_train`) Siamese/query-conditioned dense 5 fps frame scanners (`VQLoC` ~36 fps) | **`0.22–0.31 tAP@0.25`** on full `vq_val` (~`2.3–3.2×` higher accuracy than zero-shot SPORE) | Zero `vq_train` supervision; exposes the accuracy-vs-generality trade-off across NLQ, VQ2D, and open-vocab detection |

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

| Metric | SPORE-5 (`v3`, `95% CI`) | Raw-Uniform-5 (`95% CI`) | Delta (`95% CI`) |
|---|---:|---:|---:|
| **VLM Point-Hit** (`±1.5 s` tol) | **0.0864** `[0.0597, 0.1130]` | 0.0279 `[0.0111, 0.0457]` | **`+0.0585` `[+0.0314, +0.0858]`** |
| **VLM `R@1 (tIoU >= 0.3)`** | **0.0446** `[0.0282, 0.0616]` | 0.0056 `[0.0000, 0.0172]` | **`+0.0390` `[+0.0198, +0.0580]`** |
| **VLM `R@1 (tIoU >= 0.5)`** | **0.0195** `[0.0057, 0.0355]` | 0.0000 `[0.0000, 0.0000]` | **`+0.0195` `[+0.0057, +0.0355]`** |
| **Retrieval `Any-Hit@5`** | **0.2702** `[0.2117, 0.3261]` | 0.1226 `[0.0881, 0.1543]` | **`+0.1476` `[+0.0838, +0.2131]`** |
| **Retrieval `Rank-1 Hit`** | **0.0975** `[0.0669, 0.1282]` | 0.0306 `[0.0144, 0.0483]` | **`+0.0669` `[+0.0377, +0.0951]`** |
| **Retrieval `R@5 (tIoU >= 0.3)`** | **0.1170** `[0.0805, 0.1563]` | 0.0223 `[0.0083, 0.0386]` | **`+0.0947` `[+0.0557, +0.1369]`** |

Across $k \in \{1, 2, 4, 5, 8, 12, 16\}$, SPORE `v3` strictly Pareto-dominates raw uniform sampling (`k=5` reaches `0.2702` at `206.1 KB`, exceeding `Raw-Uniform k=12` `0.2618` at `515.3 KB`, `-60%` bytes; `k=16` reaches `0.4819` vs. `0.3370`). Compared against `v1` (`0.1922`), `nlq_dev6`-designed causal z-fusion improved `Any-Hit@5` on `heldout24` by **`+7.80 pp` (`95% CI [+3.19, +11.96]`)** while halving retrieval latency (`0.165 s` -> `0.071 s/q`).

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

## 5. Re-Verified Local Systems Benchmarks & Findings

All local numbers below were re-run cleanly on frozen **`spore-eval-v3`** (spanning the 94-question 8-clip Pareto check and `spore_real_bench.py` detector verification; no stale Dec-4 copies):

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
- **Retention control:** At `183.0 MB/hr` (`~4.4 GB/day` unbounded), deployments should enforce a bounded rolling TTL (e.g., 24 h / `max_frames` LRU-gap purge) rather than indefinite disk archival; because `_evidence/` JPEGs are content-addressed in `index.json`, deleting expired evidence files cryptographically unlinks those moments without rebuilding embeddings.

### 6.2 Technical Limitations & Threats to Validity
1. **Ingest Throughput (~`1.7–3×` Real-Time after `v3` Speedup):** GPU `F.interpolate`+FP16 embedding, `cap.grab()` decode skip, and hysteresis capsule eviction reduced `nlq_dev6` ingest from `50m 05s` to `27m 55s` and flattened 4-min clip runtime to `O(1)` (`20.8–23.1 s/min`). Remaining CPU FFmpeg inter-frame decode + MediaPipe (~`20–40 s/min` on 8-min clips) still bounds SPORE to **offline/batched ingest, query-time sparse** until 360p/NVDEC or uniform VQ2D paths are adopted.
2. **Model & Dataset Overlap Caveat:** OpenCLIP (`laion2b`), DINOv2 (`LVD-142M`), and YOLO-World are web-pretrained backbones; "training-free on Ego4D" is stated with the standard web-scale visual pretraining caveat.
3. **Evaluation Scope & Constant Sensitivity:** Ego4D runs evaluate 50 VQ2D clips and 30 NLQ clips (`0` overlap) rather than full `vq_val`/`nlq_val`. Keyframe thresholds (`change_threshold=0.035`, `max_capsules=300`) were set on short local clips (`dev15`), and pure 2D detectors remain unreliable for physical-absence verification ([ABSENCE.md](ABSENCE.md)) and spatial states ([STATE.md](STATE.md)).

---

## 7. Conclusion

On consumer hardware (`8 GB` VRAM), SPORE shows that an offline sparse episodic index substantially improves open-ended **Ego4D-NLQ VLM reasoning** (`+5.85 pp`, `3.1×` over uniform at matched `k=5`, `8.0×` at `tIoU>=0.3`, and `27.02%` retrieval `Any-Hit@5` vs `12.26%`) while exposing an equally important negative boundary: for **visual-crop queries (VQ2D)**, hand/motion gating offers no advantage over uniform temporal coverage. Reporting both sides honestly yields a clearer foundation for hybrid sparse memory systems.
