# SPORE Perception

> **Branch note:** `research/spore-perception` (also mirrored at [`g1gowda123/spore-perception`](https://github.com/g1gowda123/spore-perception.git)) hosts active perception research built on top of [`g1gowda123/chronicle`](https://github.com/g1gowda123/chronicle.git) (`main`).

**Training-free, label-free sparse episodic memory for open-vocabulary egocentric VLM retrieval and late binding.**

[![Python](https://img.shields.io/badge/python-3.11%E2%80%933.13-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Paper Draft](https://img.shields.io/badge/paper-SPORE_SUBMISSION-informational)](docs/research/SPORE_PAPER_SUBMISSION.md)
[![Ego4D Benchmark](https://img.shields.io/badge/ego4d-NLQ%20%2B%20VQ2D-success)](docs/research/EGO4D_EVAL.md)

**SPORE** (*Sparse Perception with Open-vocabulary Retrieval and Evidence*) follows a **perceive less, name later** design:

1. **Offline ingest once, label-free (`~0.8–1.1×` real-time):** Retain compressed keyframes (`640 px`, JPEG `q=82`), build object-agnostic interaction capsules (`ObjectCapsule`, `ActionCapsule`, `SceneCapsule`) embedded with OpenCLIP, and persist a compact two-tier split index (`index.json` + lazy `_evidence/` JPEGs at **`183.0 MB/hr`** bounded by densest-gap eviction).
2. **Bind semantics at query time:** Feed `top-k` retrieved frames directly to a VLM with **zero detector calls** (`SporeQueryEngine.retrieve_contexts`), run a budgeted open-vocabulary detector with cached text embeddings (`answer`), or localize arbitrary visual crops (`query_visual` with DINOv2 `ViT-S/14`).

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
| VLM frame retriever | [`SporeQueryEngine.retrieve_contexts`](chronicle/perception/spore_engine.py) | Top-`k` chronologically ordered keyframes (`~210 KB/query` at `k=5`, 0 detector calls) |
| Late-binding detector | [`SporeQueryEngine.answer`](chronicle/perception/spore_engine.py) | Budgeted YOLO-World detection with in-place CLIP text-feature caching (`~15×`) |
| Visual-crop query | [`SporeQueryEngine.query_visual`](chronicle/perception/spore_engine.py) + [`visual_match`](chronicle/perception/visual_match.py) | DINOv2 `ViT-S/14` Chamfer heatmap matching + 5 fps local track expansion |

---

## Measured Results (`spore-eval-v1` · Commit `5c70452`)

Full protocol, paired clip-cluster bootstrap 95% CIs, manifests, and negative results live in [docs/research/SPORE_PAPER_SUBMISSION.md](docs/research/SPORE_PAPER_SUBMISSION.md) and [docs/research/EGO4D_EVAL.md](docs/research/EGO4D_EVAL.md).

### 1. Ego4D-NLQ Pre-Registered Equal-Budget VLM Benchmark (`nlq_heldout24`, 24 unseen videos, `n=359`)

Under equal frame budget (`k=5`), resolution (`640 px` q82, $2\times 3$ contact sheet), prompt, and model (`Qwen2.5-VL-3B`), **SPORE-5** triples end-to-end point accuracy over **Raw-Uniform-5** sampled directly from raw `.mp4` (cluster-paired bootstrap `B=10,000`):

![Ego4D-NLQ Pareto & VLM Results](docs/research/figures/nlq_pareto.png)

| Metric | SPORE-5 (`95% CI`) | Raw-Uniform-5 (`95% CI`) | Paired Delta (`95% CI`) |
|---|---:|---:|---:|
| **VLM Point-Hit** (`±1.5 s` tol) | **0.0919** `[0.0606, 0.1250]` | 0.0279 `[0.0113, 0.0461]` | **`+0.0641` `[+0.0316, +0.0997]`** |
| **VLM `R@1 (tIoU >= 0.3)`** | **0.0390** `[0.0168, 0.0665]` | 0.0056 `[0.0000, 0.0173]` | **`+0.0334` `[+0.0088, +0.0620]`** |
| **Retrieval `Any-Hit@5`** | **0.1922** `[0.1445, 0.2407]` | 0.1226 `[0.0885, 0.1549]` | **`+0.0696` `[+0.0221, +0.1183]`** |
| **Retrieval `Rank-1 Hit`** | **0.0808** `[0.0537, 0.1077]` | 0.0306 `[0.0145, 0.0479]` | **`+0.0501` `[+0.0175, +0.0817]`** |

Across $k=1..16$, `SPORE k=8` (`0.2646` recall, `333.1 KB`) matches `Raw-Uniform k=12` (`0.2618`, `515.3 KB`, **35% fewer evidence bytes**).

### 2. Ego4D-VQ2D Cross-Split Validation & Gating Ablation (`heldout35`, 35 unseen videos, `n=209`)

On visual-crop localization (`query_visual`, official `EGO4D/episodic-memory` VQ2D metrics):
- **SPORE+DINOv2 (`P0+P1`, dev-derived fixes):** `tAP@0.25 = 0.0927`, `stAP@0.25 = 0.0450`, `Recovery@0.50 = 16.25%` (`+4.19%` over pre-patch, `95% CI [+1.93%, +6.40%]`), `Success = 24.88%`, `85.79%` query-time search efficiency (`3.60 s/q`). With zero `.mp4` reads (`store-only`): `tAP@0.25 = 0.0554`, `0.593 s/q`, `92.60%` efficiency. Published supervised baselines (`vq_train`, different setting): `SiamRCNN` `0.22 / 0.15`, `VQLoC` `0.31 / 0.22`.
- **Important Negative Finding (Equal-Budget Gating Ablation):** At identical `k=16` JPEG q82 DINOv2+tracking on `heldout35`, SPORE's MediaPipe+affine gating **ties** equal-budget uniform sampling (`tAP@0.25`: `0.0980` vs. `0.0999`, `delta = -0.0019 [-0.0429, +0.0332]`; `stAP@0.25`: `0.0575` vs. `0.0621`, `delta = -0.0047 [-0.0348, +0.0242]`). Thus keyframe gating is not what lifts VQ2D; DINOv2 patch matching, densest-gap eviction, `score_z` calibration, and 5 fps local tracking do.

### 3. Re-Verified Local Systems Benchmarks (`spore-eval-v1`)

Re-evaluated directly against current code (`YOLO-World-S` pseudo-GT):

| Local Session | Semantic | `loc@0.3` | `loc@0.5` | Mean IoU | Compact Store | Detector Calls/Q | Dense Calls | Evidence/Q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Aria `cook_45s` (10 Qs) | .700 | 1.000 | 1.000 | .826 | 2.98 MB | 7.90 | 150 | 80.5 KB |
| HoloAssist `switch_34s` (8 Qs) | .875 | .750 | .750 | .611 | 1.89 MB | 7.38 | 128 | 45.6 KB |
| Aria `play_45s` (4 Qs) | 1.000 | .667 | .667 | .475 | 2.99 MB | 4.75 | 150 | 91.7 KB |

Key architectural findings:
1. **Full Context Frames >> Tight Crops:** Removing context frames drops `cook_45s` `loc@0.3` from `1.00` to `0.25` and `switch_34s` from `0.75` to `0.00`.
2. **In-Place Vocabulary Caching (`~15×`):** Updating live `YOLOWorld` text embeddings cuts prompt switching from `~2.1 s` to `0.11–0.14 s`.
3. **`C2fAttn` Non-Compositionality:** Multi-class prompt concatenation alters visual features in YOLO-World-v2 (`cutting board` hits `1 -> 0`), favoring single-term binding + VLM reading.

---

## Quickstart & Testing

```bash
git clone https://github.com/g1gowda123/spore-perception.git
cd spore-perception
python -m venv .venv
source .venv/bin/activate

# Core + dev tools (runs all 126 model-free unit tests cleanly offline)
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

- **Offline Ingest Throughput (`~0.8–1.1×` real-time):** Current ingest takes ~1 GPU-hour per video-hour (`14,197.6 s` over 35 held-out clips) due to CPU MediaPipe/affine work and FFmpeg frame decode; live always-on ingest remains future engineering (360p/uniform VQ2D or NVDEC).
- **Bounded Rolling Storage & Privacy:** `183.0 MB/hr` (~`4.4 GB/day` if left unbounded) requires rolling TTL eviction; retained `640 px` JPEGs capture rooms, text, and bystander faces, so all perception/local VLM inference runs strictly on-device with only `top-k` JPEGs sent if routed to an external VLM.
- **2D Support & Absence Boundaries:** Open-vocabulary detectors do not reliably verify physical object absence ([docs/research/ABSENCE.md](docs/research/ABSENCE.md)) or complex spatial states without VLM reading ([docs/research/STATE.md](docs/research/STATE.md)).

## License

MIT — see [LICENSE](LICENSE). Ego4D videos and third-party weights keep their respective licenses.
