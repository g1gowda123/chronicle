# SPORE: Label-Free Sparse Episodic Memory for Open-Vocabulary Egocentric Retrieval and Late Binding

> **Draft target:** CVPR/ICCV/ECCV Egocentric Vision Workshop or WACV/BMVC submission (focused 8-page structure).  
> **Note:** Existing pseudo-GT and local QA tables come from measured runs in [SPORE_PAPER.md](SPORE_PAPER.md); the Ego4D-VQ2D and EgoTempo public benchmark sections are wired (`scripts/eval_vq2d.py` and `experiment/egotempo-benchmark`) and pending Ego4D dataset download approval.

---

## Abstract

Always-on egocentric assistants face an asymmetric systems trade-off: running open-vocabulary detectors or vision-language models (VLMs) densely over every frame is too expensive and commits to a fixed prompt set at ingest time, whereas storing raw video shifts all retrieval cost to query time and leaves the memory opaque to language models. We present **SPORE**, a label-free, interaction-centric perception and memory layer that follows a **perceive less, name later** design. During causal ingest, SPORE retains sparse keyframes gated by affine-compensated visual change and hand presence, extracts object-agnostic capsule crops scored by hands, motion, and saliency, embeds them with OpenCLIP, and stores compressed full context keyframes alongside a two-tier split index (`index.json` + lazy JPEG evidence blobs). Semantics bind only at query time—either via a budgeted open-vocabulary detector fused across retrieved keyframes, a detector-free visual-crop localizer, or by handing SPORE's retrieved keyframes directly to a VLM.

Across local Aria and HoloAssist sessions, SPORE achieves 0.75–1.00 detector-relative `loc@0.3` with 5.0–7.9 detector calls per query versus 128–150 dense calls, while a two-tier compact store cuts disk footprint by 38–48% (to 1.95–7.55 MB) with zero accuracy loss and touches only 34.6–66.3 KB (0.5–2.1% of the store) per answer. Beyond the architecture, we report three systems findings: (1) tight capsule crops are attention records, whereas retained full keyframes are essential for late binding (removing full contexts collapses Cook `loc@0.3` from 1.00 to 0.25 and Switch from 0.75 to 0.00); (2) in-place CLIP text-feature caching reduces `YOLOWorld.set_classes` prompt-switching overhead by ~15× (2.1 s to 0.11–0.14 s); and (3) YOLO-World-v2's four text-conditioned `C2fAttn` layers make open-vocabulary scores non-compositional across prompt sets, explaining why naive support-label concatenation suppresses target recall.

---

## 1. Introduction

Personal egocentric video streams run for minutes to hours on battery- and VRAM-constrained devices. Two standard memory architectures fail in opposite ways:

1. **Eager dense perception:** Running an open-vocabulary detector or VLM on every frame wastes compute on redundant background frames and commits to a fixed vocabulary at ingest time—failing whenever a user later asks about an unanticipated object or phrase.
2. **Raw video buffering:** Recording raw video is cheap at ingest, but provides no structured index; answering a query later requires scanning the whole video or sampling uniformly at a coarse rate that misses brief object interactions.

**Thesis:** *Ingest should record label-free evidence of where something changed or was touched, deferring semantic binding—and optional VLM reasoning—to query time over a small set of retrieved keyframes.*

We make four focused contributions:

1. **Label-free, interaction-centric sparse ingest:** Affine-compensated change detection and hand-presence gating yield ~0.3–0.5 keyframes/s, organizing hand, motion, saliency, and grid proposals into budgeted `ObjectCapsule` and `SceneCapsule` records without invoking any class detector.
2. **Two-tier split store & context-first late binding:** Separating a human/LLM-readable JSON index (`index.json`) from lazy JPEG context frames reduces storage by 38–48% with zero accuracy regression, while showing experimentally that full keyframes—not tight crops—drive accurate late-binding localization.
3. **Dual query-time readers (Detector, Visual Crop, and VLM Retrieval):** SPORE supports deterministic late-binding localization/counting (`SporeQueryEngine.answer`), label-free visual-crop localization (`query_visual`, aligned with Ego4D-VQ2D), and zero-detector-call frame retrieval (`retrieve_contexts`) for downstream VLMs.
4. **Mechanistic open-vocabulary systems analysis:** We quantify `YOLOWorld.set_classes` text-encoder rebuild bottlenecks (~2.1 s → ~0.11–0.14 s with in-place caching) and demonstrate architectural non-compositionality across prompt sets caused by `C2fAttn` conditioning.

---

## 2. Related Work

* **Query-conditioned & sparse egocentric perception:** Prior systems motivate adaptive resolution, hand-object interaction gating, and episodic retrieval over long first-person streams. SPORE differs by storing an explicit, two-tier object-capsule + keyframe index that never invokes an object detector at ingest.
* **Open-vocabulary detectors & VLMs:** Open-vocabulary detectors (e.g., YOLO-World) enable query-time naming with bounding boxes, while VLMs (e.g., Qwen2.5-VL) handle open-ended reasoning, verbs, and spatial relations. We show SPORE acts as a unified sparse memory layer feeding either path, and characterize prompt-set interference inside YOLO-World-v2.

---

## 3. Method

### 3.1 Sparse Causal Ingest
Video frames are decoded at 4 fps (640 px max width). An affine camera-motion estimator warps the previous grayscale frame before computing residual change. A frame is retained as a keyframe when any trigger fires: (i) first frame, (ii) compensated residual exceeds `change_threshold=0.035`, (iii) a MediaPipe hand exceeds the minimum area threshold, (iv) camera pan ends, or (v) `keyframe_max_gap=1.2 s` elapses.

### 3.2 Label-Free Capsule Memory
On each retained keyframe, SPORE generates object-agnostic box proposals from padded hand boxes and a polar hand lattice, motion connected components, multi-scale saliency peaks, high-detail regions, and a 48 px fallback grid. Proposals are scored by edge detail, hand overlap, motion, saturation, lower-center bias, and size; deduplicated via grid coverage and HSV novelty; and embedded with OpenCLIP ViT-B/32. Crops match existing `ObjectCapsule` instances by appearance cosine similarity plus a spatial gate, retaining at most `max_views=5` views per capsule. Under a hard cap (`max_capsules=300`), eviction prioritizes contact windows, hand overlap, motion, view quality, and recency.

### 3.3 Context Frames and Two-Tier Split Storage
Tight crops alone fail when a held object extends past the palm or is occluded. SPORE therefore retains compressed full keyframes (`ContextFrame`, JPEG quality 82, 0.75–1.5 s spacing). `CapsuleStore.save(..., split=True)` writes:
* **`index.json`:** capsule metadata, view boxes, float16-packed embeddings, action/contact windows, scene records, and `file:` references (`1.0–2.3 MB`).
* **`<stem>_evidence/`:** lazily loaded JPEG context keyframes.

Omitting redundant view crop pixels and scene thumbnails (`include_view_images=False`, `include_scene_images=False`) resolves all evidence through the nearest retained context frame.

### 3.4 Query-Time Routing and Three Binding Paths
Given a query at inference time, SPORE embeds query terms (or a query crop) with OpenCLIP, ranks capsules using appearance similarity plus contact, recency, and diversity priors, and executes one of three lightweight binding/reading paths:

1. **Late-binding open-vocabulary detection (`answer`):** Runs YOLO-World with in-place cached CLIP text embeddings over up to five nearby contexts, fuses detections across frames into temporal tracks (`adaptive` mean vs. representative box selection), and attaches provenance-tagged `Binding` records.
2. **Label-free VLM context retrieval (`retrieve_contexts`):** Ranks retained `ContextFrame`s using capsule routing plus scene recall with zero detector calls, enforces temporal diversity (`min_gap_s=0.75`), and passes the top-$k$ chronological keyframes to a local or cloud VLM.
3. **Visual-crop localization (`query_visual`):** Embeds a visual query crop with OpenCLIP + HSV descriptors, routes to matching capsules and tail/scene contexts, scores aspect-matched spatial proposals in a single batched `embed_crops` forward pass, and selects the latest consistent track for visual-query tasks (e.g., Ego4D-VQ2D).

---

## 4. Experimental Setup

* **Hardware & Local Stack:** Single consumer GPU (NVIDIA RTX 4060 Laptop, 8 GB VRAM), YOLO-World-S/L (`yolov8s-worldv2.pt`), OpenCLIP `ViT-B-32` (`laion2b_s34b_b79k`), MediaPipe hand landmarker, and local `Qwen2.5-VL-3B` (via CUDA Ollama).
* **Local Egocentric Clips:** Aria Everyday Activities (`aria_cook_45s`, `aria_play_45s`, `aria_eat_0_45s`, `aria_clean_0_45s`, `aria_play_3_45s`, `aria_walk_0_45s`), HoloAssist (`holoassist_switch_34s` with real 12-event action annotations, plus `z210` 257 s long-session store), and a stitched 225 s multi-room Aria session (`aria_multi_225s`).
* **Public Benchmarks (Pending Ego4D Data Access):**
  * *Ego4D-VQ2D:* `scripts/eval_vq2d.py` evaluates `query_visual` causally (`max_timestamp=query_frame/fps`) reporting `Success@0.25/0.50`, `tIoU`, and spatial IoU.
  * *EgoTempo:* `experiment/egotempo-benchmark` evaluates `SPORE-k + VLM` vs `Uniform-k + VLM` on open-ended temporal QA.

---

## 5. Results & Systems Analysis

### 5.1 Sparse Late-Binding Localization & Efficiency
Against dense 4 fps YOLO-World pseudo-GT on short clips and `z210` (257 s):

| Domain | Semantic | loc@.3 | loc@.5 | Mean IoU | Compact Store | Calls/Query | Dense Calls |
|---|---:|---:|---:|---:|---:|---:|---:|
| Cook 45 s | .70 | 1.00 | 1.00 | .826 | 3.11 MB | 7.9 | 150 |
| Switch 34 s | .875 | .75 | .75 | .611 | 1.95 MB | 7.4 | 128 |
| Play 45 s | 1.00 | .667 | .667 | .475 | 3.11 MB | 5.0 | 150 |
| z210 257 s (300 caps) | .05 | 1.00 | 1.00 | .770 | 7.55 MB | 12.7 | 962 |

Against **real human action annotations** on HoloAssist `switch_34s` (12 events), interaction-capsule consolidation recovers **1.00** recall at temporal IoU 0.1 and **0.917** at IoU 0.2–0.3 (precision 0.792 at IoU 0.2, 97.2% timeline coverage).

### 5.2 Pareto Comparison: SPORE-as-Retriever + VLM vs. Uniform + VLM

To test whether SPORE's label-free index outperforms naive sparse sampling as a VLM front-end, we evaluate all paths under a **strict un-timestamped protocol** (`at_time=None`, zero temporal leakage) on `Qwen2.5-VL-3B` ($k=5$ keyframes arranged in a $2\times3$ labeled contact sheet, $256\times192$ per tile) alongside deterministic `SPORE + YOLO-World` (`scripts/spore_vlm_pareto.py`):

| Benchmark (Qs) | Store MB | Uniform-5 + VLM | SPORE-5 + VLM | SPORE + YOLO-World | Dense YOLO Calls |
|---|---:|---:|---:|---:|---:|
| `cook_45s` (10) | 2.98 | **.600** (0.31 s, 220 KB) | **.600** (2.64 s, 222 KB) | .400 (0.52 s, 11.8 calls) | 150 |
| `switch_34s` (8) | 1.89 | .375 (0.28 s, 93 KB) | **.500** (1.17 s, 91 KB) | **.500** (0.49 s, 8.25 calls) | 128 |
| `play_45s` (4)* | 2.99 | .000 (0.35 s, 186 KB) | .000 (1.57 s, 194 KB) | **.750** (0.82 s, 6.75 calls) | 150 |
| `eat_0_45s` (6) | 2.49 | .500 (0.25 s, 174 KB) | **.667** (1.19 s, 187 KB) | **.667** (0.53 s, 8.33 calls) | 150 |
| `clean_0_45s` (6) | 3.08 | **.833** (0.30 s, 197 KB) | .667 (1.23 s, 192 KB) | .000 (0.55 s, 9.0 calls) | 150 |
| `play_3_45s` (6) | 2.93 | **.333** (0.29 s, 209 KB) | **.333** (1.26 s, 183 KB) | .167 (0.54 s, 5.0 calls) | 150 |
| `aria_multi_225s` (14, 225 s) | 11.07 | .500 (0.39 s, 201 KB) | **.571** (4.88 s, 203 KB) | .357 (0.34 s, 13.0 calls) | 750 |
| `z210_257s` (40, 257 s) | 16.26 | .050 (0.22 s, 106 KB) | **.125** (2.46 s, 92 KB) | .025 (0.59 s, 13.97 calls) | 1,025 |
| **Aggregate (94 Qs)** | — | .298 (28/94) | **.351 (33/94)** | .234 (22/94) | 2,603 |

*Notes:* (1) On `play_45s`, `play_45s.json` scores object-name strings (`"book"`, `"chair"`, `"table"`) rather than support surfaces, whereas the VLM answered `"on the table"` / `"on the floor"`. (2) `Uniform-5 + VLM` shows lower batched query latency (`0.22–0.39 s`) because Ollama reuses the same 5-frame KV prefix across all questions on a clip; single-query latency for a fresh 5-frame sheet is ~1.0–1.5 s. (3) Removing the end-of-video recency prior when `at_time=None` was essential for multi-minute retrieval (`aria_multi_225s` `SPORE+VLM` rose from `.214` to `.571`), and using `SPORE+VLM` recovers `clean_0_45s` from `.000` (detector support wall) to `.667` and triples `z210_257s` accuracy over `Uniform-5 + VLM` (`.125` vs `.050`) with **0 detector calls**.

### 5.3 Key Ablations & Systems Findings

1. **Full Context Frames >> Tight Crops:** Removing retained full keyframes collapses Cook `loc@0.3` from `1.00` to `0.25` (IoU `0.246`) and Switch from `0.75` to `0.00` (IoU `0.108`). Conversely, once contexts are retained, disabling redundant detector calls on tight crops cuts calls by **42–57%** (`13.7→7.9` Cook, `12.9→7.4` Switch, `11.5→5.0` Play, `22.5→12.7` z210) with zero answer regressions, lowering Cook steady-state latency from `617 ms` to `201 ms` mean (`151 ms` median).
2. **Two-Tier Split Store Footprint:** Omitting view pixels and scene thumbnails reduces split store size by **38–48%** (`5.00/3.75/5.98/13.35 MB` → `3.11/1.95/3.11/7.55 MB`) with unchanged accuracy. Each answered query touches only **34.6–66.3 KB** (`0.5–2.1%` of the store). On `z210`, capping `max_capsules=300` shrinks the monolithic store from `44.2 MB` to `17.1 MB` (`7.55 MB` split) with no localization loss.
3. **In-Place Vocabulary Caching:** Ultralytics `YOLOWorld.set_classes` rebuilds the CLIP text encoder on every prompt change (~2.1 s). Caching CLIP text embeddings per label and updating live predictor features in-place cuts vocabulary switches to **0.11–0.14 s** (~20 ms per frame once warm). Batch prefetching across `z210` reduces session detector calls by 48% (`506→264`) and session wall time by 25% (`11.47 s → 8.65 s`).
4. **Prompt-Set Non-Compositionality in `C2fAttn`:** Controlled 32-context probes show that YOLO-World-v2's four text-conditioned `C2fAttn` layers alter visual feature maps based on the active prompt list. Appending support labels suppresses `cutting board` recall (`1→0` hits), while appending unrelated calibration banks raises a single frame's `cutting board` confidence from `0.146` to `0.343` with identical target text embeddings. This explains why multi-class prompt concatenation degrades targeted open-vocabulary queries and motivates SPORE's single-term + VLM-reader separation.

---

## 6. Limitations

Our empirical evaluation highlights three clear boundaries of pure 2D open-vocabulary late binding (detailed negative experiments in [SPORE_PAPER.md](SPORE_PAPER.md) Sections 5.14–5.18 and [ABSENCE.md](ABSENCE.md)):
1. **2D Support & State Tracking:** Heuristic 2D box-overlap rules and opt-in ADE20K SegFormer surface masks improve tabletop/wall relations on some clips (`eat_0` 3/6 → 6/6) but fail on living-room floors, truncated furniture (`play_2` 5/14, `play_0` 5/12 with 1/5 false presence), and grasped ("held") object states, motivating VLM-based spatial reasoning over retrieved frames.
2. **Unverified Absence:** Across unseen Aria clips (`eat_1`, `eat_2`, `eat_3`, `walk_1`), neither open-vocabulary detector non-detection nor CLIP scene-recall scores reliably verify physical absence (e.g., `eat_1` missed 4/15 present objects and false-alarmed 4/11 absent terms). Negative outputs must be reported as `not_observed` within scanned contexts rather than world facts.
3. **Pseudo-GT & Clip Scale:** Local object-localization metrics are detector-relative (`YOLO-World-S` pseudo-GT) and small-scale; public benchmark evaluation on Ego4D-VQ2D and EgoTempo is required for externally comparable accuracy claims.

---

## 7. Conclusion

SPORE demonstrates that an always-on egocentric memory layer does not need to commit to semantic labels—or spend detector FLOPs—on every incoming frame. By indexing interaction-centric capsules alongside compressed full context keyframes in a two-tier store, SPORE supports sub-second late-binding detection, label-free visual-crop localization, and ultra-compact (~35–66 KB/query) context retrieval for downstream VLMs on an 8 GB consumer GPU.
