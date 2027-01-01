# SPORE Perception

> **Published Preprint & Release:** [**Preprint v1 (Zenodo DOI: `10.5281/zenodo.25632068`)**](https://doi.org/10.5281/zenodo.25632068) · [**Code & Manifests (`v1.0.0-preprint`, DOI: `10.5281/zenodo.25631726`)**](https://doi.org/10.5281/zenodo.25631726) · [PDF](paper/spore_preprint.pdf)  
> **Canonical branch:** `research/spore-perception` on [`g1gowda123/chronicle`](https://github.com/g1gowda123/chronicle.git).

**Training-free, offline egocentric video indexing on an 8 GB consumer GPU.**

[![Python](https://img.shields.io/badge/python-3.11%E2%80%933.13-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Preprint DOI](https://img.shields.io/badge/Preprint-10.5281%2Fzenodo.25632068-blue)](https://doi.org/10.5281/zenodo.25632068)
[![Code DOI](https://img.shields.io/badge/Code-10.5281%2Fzenodo.25631726-blue)](https://doi.org/10.5281/zenodo.25631726)

### Headline Result (`dense_l14_otsu30`, `nlq_heldout24`, `n=359`)

- **5.95 MiB/hr** persistent FP16 index (`400` uniform frames/clip with `PE-Core-L-14-336`, **0 stored JPEGs**, **0 query-time MP4 seeks**).
- **17.93× real-time** ingest (`3,465.2 MB` peak VRAM) and **8.80 ms/query** warm latency.
- **0.4763 Any-Hit@5** (**0.6713@16**, **0.7382@32**), **0.2284 Rank-1 Hit**, **0.1337 R@1 (tIoU ≥ 0.3)**, **0.0808 R@1 (tIoU ≥ 0.5)** via causal z-normalization + local Otsu (`vis_otsu_30_18`) boundary estimation.

```bash
# 1. Index a video into a zero-JPEG dense store (5.95 MiB/hr FP16)
spore ingest clip.mp4 --dense --out runs/session/store.json

# 2. Localize [start, end] moments in milliseconds
spore localize runs/session/store.json "where did I put the cup?" --top-k 5
```

---

## Legacy Two-Tier Architecture (`spore-eval-v3`)

The original **SPORE** (*Sparse Perception with Open-vocabulary Retrieval and Evidence*) two-tier capsule store (`150.0–183.0 MiB/hr`, retained for VQ2D visual-crop routing and late-binding `YOLO-World` QA) follows a **perceive less, name later** design:

1. **Offline ingest once, label-free (`~1.7–3×` real-time, `~3.3×` without MediaPipe, `O(1)`/min):** Retain compressed keyframes (`640 px`, JPEG `q=82`), build object-agnostic interaction capsules (`ObjectCapsule`, `ActionCapsule`, `SceneCapsule`) with GPU FP16 OpenCLIP + hysteresis eviction, and persist a compact two-tier split index (`index.json` + lazy `_evidence/` JPEGs at **`150.0–183.0 MiB/hr`**: `~25–26 MiB/hr` index + `~125–157 MiB/hr` JPEGs, bounded by densest-gap eviction).
2. **Bind semantics at query time:** Feed `top-k` retrieved frames directly to a VLM with **zero detector calls** (`SporeQueryEngine.retrieve_contexts`, `0.071 s/q` via causal intra-clip z-fusion on multi-minute streams), run a budgeted open-vocabulary detector with cached text embeddings (`answer`), or localize arbitrary visual crops (`query_visual` with DINOv2 `ViT-S/14`, skipping OpenCLIP cleanly).
   - *Best fit:* Offline episode indexing and human-in-the-loop assisted scrubbing/review over existing footage (`~48–60%` `Any-Hit@16`; **`59.6%`** w/ `PE-Core-B-16`), rather than always-on live wearable capture.

---

## Architecture

```mermaid
flowchart LR
  V[Egocentric Video<br/>4 fps, 640px] --> G[Causal Gate & Capsules<br/>Affine residual · MediaPipe hands · OpenCLIP]
  G --> S[Two-Tier Split Store<br/>index.json + lazy JPEG contexts · 183 MB/hr]
  S --> R[VLM Context Reader<br/>retrieve_contexts · 0 det calls]
  S --> D[Late-Binding Detector<br/>answer · cached YOLO-World]
  S --> Q[Visual-Crop Localizer<br/>query_visual · DINOv2 ViT-S/14]
```

| Stage | Implementation | Purpose |
|---|---|---|
| Causal ingest & capsules | [`SporePerceiver`](chronicle/perception/spore_perceiver.py) | Affine motion compensation, MediaPipe hands, proposals, OpenCLIP embeddings |
| Two-tier split store | [`CapsuleStore`](chronicle/perception/capsules.py) | Metadata + float16 embeddings in `index.json`; densest-gap eviction over lazy JPEGs |
| VLM frame retriever | [`SporeQueryEngine.retrieve_contexts`](chronicle/perception/spore_engine.py) | Causal z-normalized dual-channel fusion (`span > 90s`), `~206 KB/query` at `k=5`, `0.071 s/q`, 0 det calls |
| Late-binding detector | [`SporeQueryEngine.answer`](chronicle/perception/spore_engine.py) | Budgeted YOLO-World detection with in-place CLIP text-feature caching (`~15×`) |
| Visual-crop query | [`SporeQueryEngine.query_visual`](chronicle/perception/spore_engine.py) + [`visual_match`](chronicle/perception/visual_match.py) | DINOv2 `ViT-S/14` Chamfer heatmap matching + 5 fps local track expansion |

---

## Measured Results (`spore-eval-v3` · Commit `f1eaad2`)

Full protocol, paired clip-cluster bootstrap 95% CIs, manifests, and negative results live in [docs/research/SPORE_PAPER_SUBMISSION.md](docs/research/SPORE_PAPER_SUBMISSION.md) and [docs/research/EGO4D_EVAL.md](docs/research/EGO4D_EVAL.md).

### 1. Ego4D-NLQ Equal-Budget VLM & Retrieval Baselines (`nlq_heldout24`, 24 unseen videos, `n=359`)

Under equal frame budget (`k=5`), resolution (`640 px` q82, $2\times 3$ contact sheet), prompt, and model (`Qwen2.5-VL-3B`), **SPORE-5 `v3`** (causal z-fusion, `0.071 s/query`) lifts retrieval `Any-Hit@5` by **`+14.76 pp`** over **Raw-Uniform-5** (`+7.80 pp` over `v1` `0.1922`) and improves downstream VLM point localization by **`+5.85 pp`** (`R@1@0.3`: **`+3.90 pp`**). Crucially, comparing against equal-budget **Uniform-FPS OpenCLIP (`~0.83 fps`)** (`0.3008` `Any-Hit@5` with z-norm + NMS; `0.2563` with `AKS` CVPR 2025) and **`SPORE Scene-Only`** (`0.2758`) shows that SPORE ties plain Uniform-OpenCLIP (`-3.06 pp [-8.96, +2.56]`, `0.00 pp [-2.25, +2.33]` on VLM `R@1@0.3`)—proving frame-level OpenCLIP + z-norm + episode NMS drives the NLQ gain rather than MediaPipe gating or `ObjectCapsule` proposals (cluster-paired bootstrap `B=10,000`):

![Ego4D-NLQ Pareto & VLM Results](docs/research/figures/nlq_pareto.png)

| Metric | SPORE-5 (`v3`, `95% CI`) | Uniform-OpenCLIP-zNMS | Raw-Uniform-5 (`95% CI`) | Paired Delta vs. RawUnif (`95% CI`) |
|---|---:|---:|---:|---:|
| **VLM Point-Hit** (`±1.5 s` tol) | **0.0864** `[0.0597, 0.1130]` | **0.1198** | 0.0279 `[0.0111, 0.0457]` | **`+0.0585` `[+0.0314, +0.0858]`** |
| **VLM `R@1 (tIoU >= 0.3)`** (`±2s` / `±4s`) | **0.0446** / `0.0529` | **0.0446** / `0.0641` | 0.0056 `[0.0000, 0.0172]` | **`+0.0390` `[+0.0198, +0.0580]`** |
| **Retrieval `Any-Hit@5`** | **0.2702** `[0.2117, 0.3261]` | **0.3008** (`AKS 0.2563`) | 0.1226 `[0.0881, 0.1543]` | **`+0.1476` `[+0.0838, +0.2131]`** |
| **Retrieval `Rank-1 Hit`** | **0.0975** `[0.0669, 0.1282]` | **0.1142** | 0.0306 `[0.0144, 0.0483]` | **`+0.0669` `[+0.0377, +0.0951]`** |
| **Retrieval `R@5 (tIoU >= 0.3)`** | **0.1170** `[0.0805, 0.1563]` | **0.1198** | 0.0223 `[0.0083, 0.0386]` | **`+0.0947` `[+0.0557, +0.1369]`** |

Across $k=1..16$, `SPORE k=5` (`0.2702` recall, `206.1 KB`) beats `Raw-Uniform k=12` (`0.2618`, `515.3 KB`, **60% fewer evidence bytes than unindexed uniform sampling**); `SPORE Scene-Only` (`0.4958`) and `Uniform-OpenCLIP-zNMS` (`0.4847`) match `SPORE k=16` (`0.4819`). On the same stored frames, `Store-Uniform` reaches `0.1532` (`+11.70 pp` ranking lift on `heldout24`, though `0.1124` vs `0.2247` on `dev6`).

- **Encoder, Boundary & `dev6`-Selected Stage-2 Reranking (`nlq_heldout24`, `n=359`):** Swapping `ViT-B-32` (`2.98 MiB/hr`, `0.3008` `Any-Hit@5`) for `ViT-B-16-SigLIP2` (`768-D`) hits **`0.3649`** (`+6.41 pp [+2.03, +10.80]`), and **`PE-Core-B-16`** (`1024-D`, `5.95 MiB/hr` index, `29.55×` rt, `8.25 ms/q` CPU w/ `vis_otsu`) hits **`0.4150`** FP32 (`0.4095` FP16 cache, `+11.42 pp [+5.82, +17.49]`; **`0.5961`** at `k=16`). Fixed **`±4 s`** captures nearly all `R@1@0.3` gain over `±2 s` (`0.0529 -> 0.0836` Rank-1; pre-registered `vis_otsu` is NS vs `±4 s` at `0.3`, `+1.95 pp [+0.29, +3.45]` at `0.5` on `PE-B16`), while `Qwen2.5-VL-3B` contact sheets add no timestamp gain (`0.1504–0.1560`). On Stage-2 reranking, `dev6`-selected primary **`k5_pe_l14_plus_b16`** (`PE-Core-L-14-336`, `2.50 GiB` VRAM) reaches `0.4095` `Any-Hit@5`, **`0.2312` `Rank-1 Hit`** (`+6.13 pp [+2.83, +9.57]` vs `PE-B16`), **`0.1170` `R@1@0.3`** (`±4s`; `0.1142` `vis_otsu`, `+6.96 pp [+3.48, +10.61]` vs `SPORE v3+VLM (±2 s)`), and **`0.0557` `R@1@0.5`** (`+1.95 pp [+0.28, +3.68]` over `±4s`) under Mode A (prior single-run `.mp4` seek, `0` frame bytes, **`0.696 s/q`**). On NVMe `btrfs` Mode B (`3×` interleaved medians; OS-cache-dropped `POSIX_FADV_DONTNEED` / warm; incl. `L14` text encode, excl. `8.25 ms` `B16` stage -> `~0.163 s/q` cold at `k5`), `k5` takes **`0.155 s/q`** (`JPEG q=82`, est. `131.8 MiB/hr`: `0.2173 / 0.1058`), exploratory `k=8` reaches **`0.253 s/q`** (`0.4429` Any5, `0.2284` Hit, `0.1142` `otsu@0.3`, NS vs MP4 `k5` Hit/`otsu@0.3`), and `WebP q=70` (`0.160 s/q`, est. `69.8 MiB/hr`: `0.2145 / 0.1114`) matches `JPEG` within noise at ~half the archive bytes (exploratory `k16_l14`: `0.527 s`/`2.118 s/q` -> `0.1393`/`0.1226` `0.3`, `0.0864`/`0.0724` `0.5`). Replacing `PE-Core-B-16` + Stage-2 reranking altogether with direct **Dense `PE-Core-L-14-336`** (`400` frames FP16, `1024-D`, identical **`5.95 MiB/hr`** index bytes with heavier **`17.93×` rt ingest** at `3,465.2 MB` VRAM vs `B16` `~29.55×` rt, `0` JPEGs, `0` MP4 seeks, **`8.80 ms/q` warm**; locked single-shot [`eval_nlq_dense_l14_heldout.py`](scripts/eval_nlq_dense_l14_heldout.py)) eliminates the frame archive and query seeks: `dev6`-selected `dense_l14_adapt50` (`0.1309 / 0.0780`) did not beat simpler `dense_l14_otsu30` (`-0.28 pp [-1.18, +0.56]` at `0.3`, `1/2`, zero post-hoc retuning), so per pre-registered fallback rule we retain **`dense_l14_otsu30`** (`vis_otsu_30_18`). Same-pipeline `L14` cleanly outperforms `dense_b16_otsu30` (`0.2284/0.1337/0.0808` vs `0.1699/0.0808/0.0446`, `Any-Hit@5 0.4763 vs 0.4095`; `+5.85 pp` Hit, `+5.29 pp [+1.45, +9.30]` `@0.3`, `+3.62 pp [+0.82, +6.84]` `@0.5`); vs Stage-2 `k5_pe_l14_plus_b16`, it trades a tied `Rank-1 Hit` (`0.2284` vs `0.2312`, `-0.28 pp` NS) and NS `R@1@0.3` (`0.1337` [`±4s 0.1365`] vs `0.1142`, `+1.95 pp`) for **`+6.69 pp [+1.36, +12.26]` `Any-Hit@5`** (`0.6713` `@16`, `0.7382` `@32`) and **`+2.51 pp [+0.28, +5.06]` `R@1@0.5`** (`0.0808` vs `±4s 0.0669`) on the `24`-clip subset.

### 2. Ego4D-VQ2D Cross-Split Validation & Gating Ablation (`heldout35`, 35 unseen videos, `n=209`)

On visual-crop localization (`query_visual`, official `EGO4D/episodic-memory` VQ2D metrics):
- **SPORE `v3` DINOv2-224 Routing (zero OpenCLIP in `query_visual`):** `tAP@0.25 = 0.0971` (vs. `v1` `0.0927`, delta `+0.0044 [-0.0319, +0.0405]`), `stAP@0.25 = 0.0494`, `Recovery@0.50 = 16.52%`, `Success = 26.32%`, `85.90%` query-time search efficiency (`4.80 s/q`). With zero `.mp4` reads (`store-only`): `tAP@0.25 = 0.0554`, `0.593 s/q`, `92.60%` efficiency. Published supervised baselines (`vq_train`, different setting): `SiamRCNN` `0.22 / 0.15`, `VQLoC` `0.31 / 0.22`.
- **Important Negative Finding (Equal-Budget Gating Ablation):** At identical `k=16` JPEG q82 DINOv2+tracking on `heldout35`, SPORE's MediaPipe+affine gating **ties** equal-budget uniform sampling (`tAP@0.25`: `0.0980` vs. `0.0999`, `delta = -0.0019 [-0.0429, +0.0332]`; `stAP@0.25`: `0.0575` vs. `0.0621`, `delta = -0.0047 [-0.0348, +0.0242]`). Thus keyframe gating is not what lifts VQ2D; DINOv2 patch matching, densest-gap eviction, `score_z` calibration, and 5 fps local tracking do.

### 3. Re-Verified Local Systems Microbenchmark (`spore-eval-v3`)

Evaluated on 3 short clips (`22` queries against `YOLO-World-S` pseudo-GT) as a **latency, detector-call, and context-ablation microbenchmark** (not a general accuracy benchmark):

| Local Session | Semantic | `loc@0.3` | `loc@0.5` | Mean IoU | Compact Store | Detector Calls/Q | Dense Calls | Ingest Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Aria `cook_45s` (10 Qs) | .700 | 1.000 | 1.000 | .826 | 2.94 MB | 7.90 | 150 | 16.09 s (`28.1s -> 15–16s`) |
| HoloAssist `switch_34s` (8 Qs) | .750 | .750 | .750 | .611 | 1.88 MB | 7.38 | 128 | 8.50 s |
| Aria `play_45s` (4 Qs) | 1.000 | .667 | .667 | .475 | 3.02 MB | 4.75 | 150 | 15.62 s |

Three core architectural findings:
1. **Full Context Frames >> Tight Crops:** Removing context frames drops `cook_45s` `loc@0.3` from `1.00` to `0.25` and `switch_34s` from `0.75` to `0.00`.
2. **In-Place Vocabulary Caching (`~15×`):** Updating live `YOLOWorld` text embeddings cuts prompt switching from `~2.1 s` to `0.11–0.14 s`.
3. **`C2fAttn` Non-Compositionality:** Multi-class prompt concatenation alters visual features in YOLO-World-v2 (`cutting board` hits `1 -> 0`), favoring single-term binding + VLM reading.

### 4. Positioning vs. Related Systems ([Full Comparison](docs/research/SPORE_PAPER_SUBMISSION.md#2-related-work--positioning))

| System | Task Focus | Method vs. SPORE | Honest Trade-Off |
|---|---|---|---|
| **AKS / ReKV / EgoRAG** | Long-video VLM QA / NLQ | `AKS` (`0.2563` on `nlq_heldout24`) splits frame scores for coverage; `ReKV` offloads VLM KV-caches; `EgoRAG` generates eager VLM/ASR captions | SPORE stays VLM-agnostic (`150–183 MiB/hr` JPEGs + FP16 OpenCLIP, `70.6 ms/q` retrieval) without locking to one VLM KV-cache or eager captioning; lacks multi-day text summaries (`EgoRAG`) |
| **LTE** (`arXiv:2609.04802`) | Unified NLQ + spatial memory | Object-centric linguistic trajectories + sparse 3D anchors + octrees (`28.75% R@1 / 55.10% R@5` zero-shot Ego4D-NLQ) | SPORE needs zero 3D anchors/octrees/domain-trained encoders, but a 3B VLM over 5 JPEGs trails at `4.46%` `R@1@0.3` |
| **ESOM / RELOCATE** | Streaming OVQ2D / Training-free VQ2D | `ESOM` (`4.02% Success` non-oracular streaming OVQ2D) tracks online object tubes; `RELOCATE` (`0.41 tAP@0.25`, `58.0% Success`) pairs SAM2 + DINOv2 | SPORE skips SAM2 at ingest to fit 8 GB consumer GPUs (`0.0971` VQ2D `tAP@0.25`, `0.59 s/q` store-only) while also serving NLQ & `YOLO-World` |
| **VQLoC / SiamRCNN** | Supervised Ego4D-VQ2D | Trained end-to-end on `vq_train` (`0.31` / `0.22 tAP@0.25`, full `vq_val`) | Supervised dense scanners get **`~2.3–3.2×` higher VQ2D accuracy** than zero-shot SPORE, but do not index for open-ended NLQ |

---

## Quickstart & Testing

```bash
git clone https://github.com/g1gowda123/spore-perception.git
cd spore-perception
python -m venv .venv
source .venv/bin/activate

# Core + dev tools (runs all 127 model-free unit tests cleanly offline)
pip install -e ".[dev]"
pytest tests/test_eval_nlq.py tests/test_eval_vq2d.py tests/test_spore*.py

# Optional GPU perception stack (YOLO-World, MediaPipe, OpenCLIP, DINOv2/timm)
pip install -e ".[perception,dev]"
```

```bash
# Public Ego4D evaluations (requires Ego4D clips + annotations)
python scripts/eval_nlq.py --annotations /path/to/nlq_val.json --clips-dir /path/to/clips --with-vlm
python scripts/eval_vq2d.py --annotations /path/to/vq_val.json --clips-dir /path/to/clips --expand-track

# Re-run local benchmarks (after scripts/fetch_lfs_clips.py)
python scripts/spore_vlm_pareto.py --suite all --model qwen2.5vl:3b --k 5
python scripts/spore_real_bench.py --clip data/real/aria_cook_45s.mp4 --qa data/qa/cook_45s.json
```

---

## Limitations & Privacy

- **Offline Ingest Throughput (`1.7–3.3×` Full vs. `~23×` Scene-Only OpenCLIP):** Profiling `11aa6710` (`450 s`) shows MediaPipe accounts for `33.8%` of ingest (`205.08 s -> 135.74 s` without MediaPipe = `1.51×` faster), while uniform `400`-frame decode + OpenCLIP takes **`19.07 s`** (`~23.6×` real-time). Full capsule ingest still scopes deployment to offline/batched episode indexing rather than live wearable capture.
- **Bounded Rolling Storage & Privacy:** **`150.0–183.0 MiB/hr`** (`~25–26 MiB/hr` JSON index + `~125–157 MiB/hr` `640 px` JPEGs; `~3.6–4.4 GiB/day` unbounded) requires rolling TTL eviction (`WebP q=70` cuts JPEGs to `53.8%`). Retained `640 px` JPEGs capture rooms, text, and bystander faces, so perception/local VLM inference runs strictly on-device with only `top-k` JPEGs sent if routed to an external VLM.
- **2D Support & Absence Boundaries:** Open-vocabulary detectors do not reliably verify physical object absence ([docs/research/ABSENCE.md](docs/research/ABSENCE.md)) or complex spatial states without VLM reading ([docs/research/STATE.md](docs/research/STATE.md)).

## License

MIT — see [LICENSE](LICENSE). Ego4D videos and third-party weights keep their respective licenses.
