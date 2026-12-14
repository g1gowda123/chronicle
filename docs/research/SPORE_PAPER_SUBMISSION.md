# SPORE: Sparse Perception with Open-vocabulary Retrieval and Evidence

> **Status:** Single canonical paper draft (`research/spore-perception` / `spore-perception` mirror).  
> **Frozen evaluation anchor:** Tag `spore-eval-v1` (commit `5c704525476b05b6529ef5baef7517fcc45b80c6`).  
> **Extended logs:** Negative experiments & design notes are archived in [SPORE_PAPER.md](SPORE_PAPER.md) (Appendix/Log) and [SPORE.md](SPORE.md) (History); Ego4D manifests & paired bootstrap CIs are in [EGO4D_EVAL.md](EGO4D_EVAL.md) and [`manifests/`](manifests/).

---

## Abstract

Building queryable episodic memory for multi-hour egocentric video on consumer hardware involves a stark trade-off: running open-vocabulary detectors or vision-language models (VLMs) densely commits to a fixed prompt vocabulary and heavy compute per frame, whereas saving raw compressed video leaves memory opaque to language queries. We present an empirical systems study and architecture evaluation of **SPORE** (*Sparse Perception with Open-vocabulary Retrieval and Evidence*), a training-free, offline-ingest sparse episodic memory layer implementing **perceive less, name later**. During ingest (~`0.8–1.1×` real-time), SPORE builds object-agnostic interaction capsules and compressed full context keyframes in a two-tier split store (`183.0 MB/hr`, bounded by densest-gap eviction). At query time, SPORE supports zero-detector-call VLM frame retrieval (`retrieve_contexts`), budgeted open-vocabulary detection (`answer`), and dense visual-crop localization (`query_visual`).

We report both what SPORE accelerates and where its ingest complexity fails to generalize. On a pre-registered, untouched **Ego4D-NLQ** held-out split (**24 unseen videos, 359 queries**), supplying `Qwen2.5-VL-3B` with `k=5` SPORE-retrieved keyframes (~210 KB/query) more than triples end-to-end point localization accuracy over equal-resolution `Raw-Uniform-5` (`0.0919` vs. `0.0279`, clip-cluster paired `+6.41 pp`, `95% CI [+3.16, +9.97]`) and lifts `R@1 (tIoU >= 0.3)` by `7.0×` (`0.0390` vs. `0.0056`, `+3.34 pp [+0.88, +6.20]`). Conversely, on **Ego4D-VQ2D** (**35 unseen validation videos, 209 queries**), SPORE+DINOv2 achieves `tAP@0.25 = 0.0927` (`Recovery = 16.25%`) while touching `14.2%` of clip frames (`0.0554` store-only with zero MP4 reads) — roughly `1/3–1/4` of supervised dense models (`VQLoC 0.31`, different setting) — and a controlled equal-budget ablation shows SPORE's hand+affine keyframe gating **ties** uniform frame sampling (`0.0980` vs. `0.0999`, `delta = -0.0019 [-0.0429, +0.0332]`). Alongside three mechanistic findings on open-vocabulary deployment (context frames vs. tight crops, `~15×` `set_classes` caching, and `C2fAttn` prompt non-compositionality), these paired positive and negative results define clear engineering boundaries for consumer egocentric memory.

---

## 1. Introduction & Positioning

Long-horizon wearable video streams confront consumer hardware (`8 GB` VRAM) with three coupled bottlenecks: fixed-vocabulary commit at ingest, VLM context limits (`k` keyframes per prompt), and unbounded pixel storage. SPORE separates **offline/streaming label-free indexing** from **budgeted query-time binding**. Rather than claiming parity with supervised dense trackers (`SiamRCNN`, `VQLoC`) or zero-cost "always-on" ingest (~`0.8–1.1×` real-time remains a first-class bottleneck today), we frame SPORE as an **empirical systems evaluation** asking two falsifiable questions:

1. **Semantic VLM Front-End (`Ego4D-NLQ`):** Does a training-free OpenCLIP + capsule episodic index improve open-ended VLM localization over raw uniform frames at matched byte/frame budgets? **Yes (`+6.41 pp` VLM point-hit, `3.3×`, `p_disc = 31/8`).**
2. **Visual-Crop Gating (`Ego4D-VQ2D`):** Does MediaPipe hand + affine motion keyframe gating improve instance-crop localization over equal-budget uniform keyframes? **No (`delta = -0.0019`, 95% CI `[-0.0429, +0.0332]`).**

### Contributions
1. **Pre-registered Ego4D-NLQ VLM Pareto evaluation (`n=359`, 24 unseen videos):** SPORE strictly dominates raw uniform sampling across `k = 1..16` (saving `29–35%` evidence bytes at matched recall) and triples downstream VLM hit rate at `k=5`.
2. **Honest Ego4D-VQ2D validation & keyframe-gating falsification (`n=209`, 35 unseen videos):** Quantifies the ~3× gap vs. supervised VQLoC and demonstrates with paired bootstrap CIs that DINOv2 patch matching, densest-gap eviction, and intra-query `score_z`—not hand gating—drive VQ2D localization.
3. **Two-tier split store with densest-interior-gap eviction:** Prevents silent erasure of early video (`t = 0..159 s` FIFO failure fixed, lifting VQ2D Recovery by `+4.19% [+1.93%, +6.40%]`) while compressing queryable episodic memory to `183.0 MB/hr`.
4. **Mechanistic open-vocabulary systems analysis:** Documents full-context vs. tight-crop necessity, `~15×` in-place `YOLOWorld` text-feature caching, and `C2fAttn` cross-prompt interference.

---

## 2. Related Work

- **Query-conditioned & streaming episodic memory:** Recent OVQ2D and streaming memory systems (`ESOM`, training-free `RELOCATE`) share SPORE's goal of compact one-pass indexing amortized across queries (~`0.5–3.1 s/query`), contrasting with dense query-conditioned VQ2D scanners (`SiamRCNN`, `VQLoC`). Supervised dense scanners achieve much higher accuracy on VQ2D (`0.22–0.31 tAP@0.25`) under full-dataset training on `vq_train`.
- **Open-vocabulary detectors & VLM front-ends:** Single-stage promptable detectors (`YOLO-World`) support fast coordinate grounding when vocabulary is scoped, while VLMs (`Qwen2.5-VL`) resolve verbs and spatial prepositions over small multi-frame budgets. SPORE pairs an episodic index with either path.

---

## 3. Architecture

### 3.1 Sparse Causal Ingest (~`0.8–1.1×` Real-Time)
Frames decode at `4 fps` (`640 px` max width). After CPU affine camera-motion compensation and MediaPipe hand landmarking, keyframes trigger on visual change (`change_threshold=0.035`), hand presence, pan end, or `keyframe_max_gap=1.2 s`. Proposals from padded hand lattices, motion components, saliency peaks, and a `48 px` grid are embedded with OpenCLIP `ViT-B-32` (`laion2b_s34b_b79k`) into up to `max_capsules=300` `ObjectCapsule` instances.

### 3.2 Two-Tier Store & Densest-Gap Eviction
Compressed full keyframes (`ContextFrame`, JPEG quality `82`, `0.75–1.5 s` target spacing, capped at `max_frames=400`) are stored alongside `index.json` via `CapsuleStore.save(..., split=True)`. Rather than FIFO deletion—which erases early episodes in long recordings—`add_context` evicts the interior frame with minimum `ts[i+1] - ts[i-1]`, bounding worst-case temporal gaps across 8-minute clips to `<= 1.9 s` at `183.0 MB/hr`.

### 3.3 Three Query-Time Binding Paths (`SporeQueryEngine`)
1. **VLM Context Retrieval (`retrieve_contexts`, `0` detector calls):** Ranks retained contexts with OpenCLIP similarity + capsule/recency priors (`min_gap_s=0.75 s`) and supplies top-`k` chronological keyframes (`~42 KB/frame`) to a VLM.
2. **Late-Binding Open-Vocabulary Detection (`answer`):** Routes top capsules/contexts, updates `YOLOWorld` text features in place (`0.11–0.14 s` vs. `2.1 s` rebuild), and fuses multi-frame tracks.
3. **Dense Visual-Crop Localization (`query_visual`):** Routes `k=16` contexts via OpenCLIP/DINOv2 (`vit_small_patch14_dinov2.lvd142m`, 88 MB), scores dense patch-token bidirectional Chamfer maps + HSV histograms, normalizes candidate track scores intra-query (`score_z`), and expands local tracks at 5 fps (`--expand-track`).

---

## 4. Public Benchmarks: Ego4D-NLQ & Ego4D-VQ2D

All Ego4D splits (`vq_dev15`, `vq_heldout35`, `nlq_dev6`, `nlq_heldout24`) are strictly `video_uid`-disjoint (manifests in `docs/research/manifests/`).

### 4.1 Ego4D-NLQ Equal-Budget VLM Benchmark (`nlq_heldout24`, 24 unseen clips, `n=359`)

![NLQ Pareto & Equal-Budget VLM Results](figures/nlq_pareto.png)

Both policies supply identical image count (`k=5`), resolution (`640 px` JPEG `q=82`, $2\times 3$ contact sheet `256x192`/tile), prompt, and `Qwen2.5-VL-3B` weights; `Raw-Uniform-5` decodes directly from raw `.mp4` with zero SPORE ingest (`24` clip-cluster bootstrap CIs, `B=10,000`):

| Metric | SPORE-5 (`95% CI`) | Raw-Uniform-5 (`95% CI`) | Delta (`95% CI`) |
|---|---:|---:|---:|
| **VLM Point-Hit** (`±1.5 s` tol) | **0.0919** `[0.0606, 0.1250]` | 0.0279 `[0.0113, 0.0461]` | **`+0.0641` `[+0.0316, +0.0997]`** |
| **VLM `R@1 (tIoU >= 0.3)`** | **0.0390** `[0.0168, 0.0665]` | 0.0056 `[0.0000, 0.0173]` | **`+0.0334` `[+0.0088, +0.0620]`** |
| **VLM `R@1 (tIoU >= 0.5)`** | **0.0167** `[0.0057, 0.0282]` | 0.0000 `[0.0000, 0.0000]` | **`+0.0167` `[+0.0057, +0.0282]`** |
| **Retrieval `Any-Hit@5`** | **0.1922** `[0.1445, 0.2407]` | 0.1226 `[0.0885, 0.1549]` | **`+0.0696` `[+0.0221, +0.1183]`** |
| **Retrieval `Rank-1 Hit`** | **0.0808** `[0.0537, 0.1077]` | 0.0306 `[0.0145, 0.0479]` | **`+0.0501` `[+0.0175, +0.0817]`** |

Across $k \in \{1, 2, 4, 5, 8, 12, 16\}$, SPORE Pareto-dominates raw uniform at matched evidence bytes (e.g., `k=8` achieves `0.2646` recall at `333.1 KB`, beating `Raw-Uniform k=12` at `515.3 KB`, `-35%` bytes).

### 4.2 Ego4D-VQ2D Cross-Split Validation & Gating Ablation (`heldout35`, 35 clips, `n=209`)

![VQ2D Efficiency Trade-off & Null Gating Delta](figures/vq2d_pareto.png)

| System (Unseen 35 clips, `n=209` valid of 210) | `tAP@0.25` | `stAP@0.25` | `Rec@0.50` | `Success` | Search Eff. | Query Lat. |
|---|---:|---:|---:|---:|---:|---:|
| SPORE Pre-P0+P1 | 0.0789 | 0.0358 | 12.06% | 25.84% | 89.32% | 0.643 s |
| **SPORE P0+P1 (`dev15`-derived fixes)** | **0.0927** | **0.0450** | **16.25%** | 24.88% | 85.79% | 3.602 s |
| SPORE Store-Only (`0` MP4 seeks) | 0.0554 | — | — | — | **92.60%** | **0.593 s** |
| Equal-Budget `SPORE Gated + DINOv2` (q82) | 0.0980 | 0.0575 | 14.07% | 25.36% | 85.99% | 3.227 s |
| Equal-Budget `Uniform + DINOv2` (q82) | 0.0999 | 0.0621 | 14.10% | 26.32% | 86.42% | 3.276 s |
| *SiamRCNN\* (published sup., `vq_train`, full val)* | *0.22* | *0.15* | *32.92%* | *43.24%* | *0% (5 fps)* | *dense* |
| *VQLoC\* (published sup., `vq_train`, full val)* | *0.31* | *0.22* | *47.05%* | *55.89%* | *0% (5 fps)* | *dense* |

- **Null Gating Delta:** Equal-budget `SPORE - Uniform` differences all cross zero (`tAP@0.25 -0.0019 [-0.0429, +0.0332]`, `stAP@0.25 -0.0047 [-0.0348, +0.0242]`). Thus MediaPipe+affine gating can be bypassed or simplified for pure VQ2D without losing accuracy.
- **Eviction & Tracking Delta:** `dev15`-motivated P0+P1 fixes improved `heldout35` `Recovery@0.50` by **`+4.19%` (`95% CI [+1.93%, +6.40%]`)**. Online causal snapshots (`n=18`) confirmed zero offline future leakage (`thit=0.1111` both).

---

## 5. Re-Verified Local Systems Benchmarks & Findings

All local numbers below were re-run cleanly after the `spore-eval-v1` code freeze (no stale Dec-4 copies):

| Local Session | Semantic | `loc@.3` | `loc@.5` | Mean IoU | Compact Store | Detector Calls/Q | Dense Calls | Evidence/Q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Aria `cook_45s` (10 Qs) | .700 | 1.000 | 1.000 | .826 | 2.98 MB | 7.90 | 150 | 80.5 KB |
| HoloAssist `switch_34s` (8 Qs) | .875 | .750 | .750 | .611 | 1.89 MB | 7.38 | 128 | 45.6 KB |
| Aria `play_45s` (4 Qs) | 1.000 | .667 | .667 | .475 | 2.99 MB | 4.75 | 150 | 91.7 KB |

On HoloAssist `switch_34s` real human action annotations (12 events), action-capsule consolidation recovers `1.00` recall at `tIoU>=0.1` (`0.917` at `0.2–0.3`). On local un-timestamped `Qwen2.5-VL-3B` Pareto checks (`n=94` across 8 local clips; detailed per-clip failure diagnostics such as `z210` fine-object recall `.025` / `.125` and `aria_multi_225s` `.643 vs .571` in [SPORE_PAPER.md](SPORE_PAPER.md)), `SPORE+VLM` (`32/94 = 0.340`) slightly edges `Uniform+VLM` (`30/94 = 0.319`) inside small-N noise—reinforcing why multi-minute **Ego4D-NLQ (`n=359`)** is our load-bearing VLM evidence.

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
1. **Ingest Throughput (~`0.8–1.1×` Real-Time):** CPU video decode + MediaPipe Hands + full-frame affine warps spend roughly 1 GPU-hour per video-hour before the first query (`14,197.6 s` over `35` clips). SPORE is currently an **offline-ingest, query-time sparse** architecture; future live deployment needs 360p gating, PyAV/NVDEC decode, or uniform VQ2D paths.
2. **Model & Dataset Overlap Caveat:** OpenCLIP (`laion2b`), DINOv2 (`LVD-142M`), and YOLO-World are web-pretrained backbones; "training-free on Ego4D" is stated with the standard web-scale visual pretraining caveat.
3. **Evaluation Scope & Constant Sensitivity:** Ego4D runs evaluate 50 VQ2D clips and 30 NLQ clips (`0` overlap) rather than full `vq_val`/`nlq_val`. Keyframe thresholds (`change_threshold=0.035`, `max_capsules=300`) were set on short local clips (`dev15`), and pure 2D detectors remain unreliable for physical-absence verification ([ABSENCE.md](ABSENCE.md)) and spatial states ([STATE.md](STATE.md)).

---

## 7. Conclusion

On consumer hardware (`8 GB` VRAM), SPORE shows that an offline sparse episodic index dramatically improves open-ended **Ego4D-NLQ VLM reasoning** (`+6.41 pp`, `3.3×` over uniform at matched `k=5`) while exposing an equally important negative boundary: for **visual-crop queries (VQ2D)**, hand/motion gating offers no advantage over uniform temporal coverage. Reporting both sides honestly yields a clearer foundation for hybrid sparse memory systems.
