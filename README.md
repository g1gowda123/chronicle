# SPORE Perception

> **Branch note:** `research/spore-perception` (also mirrored at [`g1gowda123/spore-perception`](https://github.com/g1gowda123/spore-perception.git)) hosts active perception research built on top of [`g1gowda123/chronicle`](https://github.com/g1gowda123/chronicle.git) (`main`).

**Training-free, label-free sparse episodic memory for open-vocabulary egocentric VLM retrieval and late binding.**

[![Python](https://img.shields.io/badge/python-3.11%E2%80%933.13-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Paper Draft](https://img.shields.io/badge/paper-SPORE_SUBMISSION-informational)](docs/research/SPORE_PAPER_SUBMISSION.md)
[![Ego4D Benchmark](https://img.shields.io/badge/ego4d-NLQ%20%2B%20VQ2D-success)](docs/research/EGO4D_EVAL.md)

**SPORE** (*Sparse Perception with Open-vocabulary Retrieval and Evidence*) follows a **perceive less, name later** design:

1. **Offline ingest once, label-free (`~1.7–3×` real-time, `O(1)`/min):** Retain compressed keyframes (`640 px`, JPEG `q=82`), build object-agnostic interaction capsules (`ObjectCapsule`, `ActionCapsule`, `SceneCapsule`) with GPU FP16 OpenCLIP + hysteresis eviction, and persist a compact two-tier split index (`index.json` + lazy `_evidence/` JPEGs at **`183.0 MB/hr`** bounded by densest-gap eviction).
2. **Bind semantics at query time:** Feed `top-k` retrieved frames directly to a VLM with **zero detector calls** (`SporeQueryEngine.retrieve_contexts`, `0.071 s/q` via causal intra-clip z-fusion on multi-minute streams), run a budgeted open-vocabulary detector with cached text embeddings (`answer`), or localize arbitrary visual crops (`query_visual` with DINOv2 `ViT-S/14`, skipping OpenCLIP cleanly).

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

### 1. Ego4D-NLQ Equal-Budget VLM Benchmark (`nlq_heldout24`, 24 unseen videos, `n=359`)

Under equal frame budget (`k=5`), resolution (`640 px` q82, $2\times 3$ contact sheet), prompt, and model (`Qwen2.5-VL-3B`), **SPORE-5 `v3`** (causal z-fusion, `0.071 s/query`) lifts retrieval `Any-Hit@5` to **`2.2×`** (`+7.80 pp` over `v1` `0.1922`) and triples end-to-end VLM point accuracy over **Raw-Uniform-5** sampled directly from raw `.mp4` (cluster-paired bootstrap `B=10,000`):

![Ego4D-NLQ Pareto & VLM Results](docs/research/figures/nlq_pareto.png)

| Metric | SPORE-5 (`v3`, `95% CI`) | Raw-Uniform-5 (`95% CI`) | Paired Delta (`95% CI`) |
|---|---:|---:|---:|
| **VLM Point-Hit** (`±1.5 s` tol) | **0.0864** `[0.0597, 0.1130]` | 0.0279 `[0.0111, 0.0457]` | **`+0.0585` `[+0.0314, +0.0858]`** |
| **VLM `R@1 (tIoU >= 0.3)`** | **0.0446** `[0.0282, 0.0616]` | 0.0056 `[0.0000, 0.0172]` | **`+0.0390` `[+0.0198, +0.0580]`** |
| **Retrieval `Any-Hit@5`** | **0.2702** `[0.2117, 0.3261]` | 0.1226 `[0.0881, 0.1543]` | **`+0.1476` `[+0.0838, +0.2131]`** |
| **Retrieval `Rank-1 Hit`** | **0.0975** `[0.0669, 0.1282]` | 0.0306 `[0.0144, 0.0483]` | **`+0.0669` `[+0.0377, +0.0951]`** |
| **Retrieval `R@5 (tIoU >= 0.3)`** | **0.1170** `[0.0805, 0.1563]` | 0.0223 `[0.0083, 0.0386]` | **`+0.0947` `[+0.0557, +0.1369]`** |

Across $k=1..16$, `SPORE k=5` (`0.2702` recall, `206.1 KB`) already beats `Raw-Uniform k=12` (`0.2618`, `515.3 KB`, **60% fewer evidence bytes**); `SPORE k=8` (`0.3538`, `332.4 KB`) beats `Raw-Uniform k=16` (`0.3370`, `704.0 KB`).

### 2. Ego4D-VQ2D Cross-Split Validation & Gating Ablation (`heldout35`, 35 unseen videos, `n=209`)

On visual-crop localization (`query_visual`, official `EGO4D/episodic-memory` VQ2D metrics):
- **SPORE `v3` DINOv2-224 Routing (zero OpenCLIP in `query_visual`):** `tAP@0.25 = 0.0971` (vs. `v1` `0.0927`, delta `+0.0044 [-0.0319, +0.0405]`), `stAP@0.25 = 0.0494`, `Recovery@0.50 = 16.52%`, `Success = 26.32%`, `85.90%` query-time search efficiency (`4.80 s/q`). With zero `.mp4` reads (`store-only`): `tAP@0.25 = 0.0554`, `0.593 s/q`, `92.60%` efficiency. Published supervised baselines (`vq_train`, different setting): `SiamRCNN` `0.22 / 0.15`, `VQLoC` `0.31 / 0.22`.
- **Important Negative Finding (Equal-Budget Gating Ablation):** At identical `k=16` JPEG q82 DINOv2+tracking on `heldout35`, SPORE's MediaPipe+affine gating **ties** equal-budget uniform sampling (`tAP@0.25`: `0.0980` vs. `0.0999`, `delta = -0.0019 [-0.0429, +0.0332]`; `stAP@0.25`: `0.0575` vs. `0.0621`, `delta = -0.0047 [-0.0348, +0.0242]`). Thus keyframe gating is not what lifts VQ2D; DINOv2 patch matching, densest-gap eviction, `score_z` calibration, and 5 fps local tracking do.

### 3. Re-Verified Local Systems Benchmarks (`spore-eval-v3`)

Re-evaluated directly against current code (`YOLO-World-S` pseudo-GT) with GPU FP16 ingest (`~2.8–4.0×` real-time on short clips):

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
| **AKS / ReKV / EgoRAG** | Long-video VLM QA / NLQ | `AKS` optimizes per-query frame selection; `ReKV` offloads VLM KV-caches; `EgoRAG` generates eager VLM/ASR text captions | SPORE stays VLM-agnostic (`183 MB/hr` JPEGs + FP16 OpenCLIP, `70.6 ms/q` retrieval) without locking to one VLM KV-cache or eager captioning; lacks multi-day text summaries (`EgoRAG`) |
| **ESOM / RELOCATE** | Streaming OVQ2D / Training-free VQ2D | `ESOM` discovers + tracks object tubes online; `RELOCATE` pairs SAM/SAM2 masks + DINOv2 regions | SPORE skips SAM2 at ingest to fit multi-task 8 GB consumer GPUs (`0.0971` VQ2D `tAP@0.25`, `0.59 s/q` store-only) while also serving NLQ & `YOLO-World` |
| **VQLoC / SiamRCNN** | Supervised Ego4D-VQ2D | Trained end-to-end on `vq_train` (`0.31` / `0.22 tAP@0.25`, full `vq_val`) | Supervised dense scanners get **`~2.3–3.2×` higher VQ2D accuracy** than zero-shot SPORE, but do not index for open-ended NLQ (`0.2702 R@5`) |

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

- **Offline Ingest Throughput (`~1.7–3×` real-time, `O(1)`/min):** GPU FP16 crop embedding, `cap.grab()` decode skipping, and hysteresis eviction cut ingest time ~`2–3×` (`50m 05s -> 27m 55s` on `nlq_dev6`; `20.8–23.1 s/min` flat on 4-min video); remaining CPU decode + MediaPipe (~`20–40 s/min`) still scopes deployment to offline/batched ingest rather than zero-cost mobile capture.
- **Bounded Rolling Storage & Privacy:** `183.0 MB/hr` (~`4.4 GB/day` if left unbounded) requires rolling TTL eviction; retained `640 px` JPEGs capture rooms, text, and bystander faces, so all perception/local VLM inference runs strictly on-device with only `top-k` JPEGs sent if routed to an external VLM.
- **2D Support & Absence Boundaries:** Open-vocabulary detectors do not reliably verify physical object absence ([docs/research/ABSENCE.md](docs/research/ABSENCE.md)) or complex spatial states without VLM reading ([docs/research/STATE.md](docs/research/STATE.md)).

## License

MIT — see [LICENSE](LICENSE). Ego4D videos and third-party weights keep their respective licenses.
