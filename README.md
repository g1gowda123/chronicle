# SPORE Perception

**Label-free, interaction-centric sparse episodic memory for open-vocabulary egocentric retrieval and late binding.**

[![Python](https://img.shields.io/badge/python-3.11%E2%80%933.13-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Paper Draft](https://img.shields.io/badge/paper-SPORE_SUBMISSION-informational)](docs/research/SPORE_PAPER_SUBMISSION.md)
[![Parent Project](https://img.shields.io/badge/built%20with-chronicle-lightgrey)](https://github.com/g1gowda123/chronicle)

**SPORE** (*Sparse Perception & Object Retrieval Engine*) is an experimental perception and episodic memory layer built on the [Chronicle](https://github.com/g1gowda123/chronicle) framework. Instead of running an open-vocabulary detector or vision-language model (VLM) densely on every video frame, SPORE follows a **perceive less, name later** design:

1. **Ingest once, label-free:** Retain sparse keyframes gated by affine-compensated visual change and hand presence, build object-agnostic interaction capsules (`ObjectCapsule`, `ActionCapsule`, `SceneCapsule`) embedded with OpenCLIP, and store compressed context keyframes in a two-tier split index (`index.json` + lazy JPEG evidence blobs).
2. **Bind semantics only at query time:** Answer queries via a budgeted open-vocabulary detector (`SporeQueryEngine.answer`), a label-free visual-crop localizer (`SporeQueryEngine.query_visual`, aligned with Ego4D-VQ2D), or zero-detector-call keyframe retrieval for downstream VLMs (`SporeQueryEngine.retrieve_contexts`).

---

## Architecture

```mermaid
flowchart LR
  V[Egocentric Video<br/>4 fps, 640px] --> G[Sparse Causal Gate<br/>Affine residual · MediaPipe hands]
  G --> C[Label-Free Capsules<br/>Proposals · OpenCLIP · Contacts]
  C --> S[Two-Tier Split Store<br/>index.json + lazy JPEG contexts]
  S --> D[Late-Binding Detector<br/>answer · cached YOLO-World]
  S --> R[VLM Context Reader<br/>retrieve_contexts · 0 det calls]
  S --> Q[Visual-Crop Localizer<br/>query_visual · Ego4D-VQ2D]
```

| Stage | Implementation | Purpose |
|---|---|---|
| Sparse causal ingest | `SporePerceiver` (`chronicle/perception/spore.py`) | Affine camera-motion compensation, change/hand/pan/max-gap triggers (~0.3–0.5 keyframes/s) |
| Label-free capsules | `CapsuleStore` (`chronicle/perception/capsules.py`) | Hand-lattice, motion, saliency & grid proposals; OpenCLIP embeddings; 300-capsule eviction budget |
| Two-tier split store | `CapsuleStore.save(..., split=True)` | Separates metadata/packed float16 embeddings (`index.json`) from lazy JPEG context keyframes (`_evidence/`) |
| Late-binding detector | `SporeQueryEngine.answer` | Routes to top capsules/contexts and runs YOLO-World with in-place cached CLIP text features |
| VLM frame retriever | `SporeQueryEngine.retrieve_contexts` | Selects chronologically diverse keyframes (`RetrievedContext`) with **0 detector calls** |
| Visual-crop query | `SporeQueryEngine.query_visual` | Batched OpenCLIP + HSV crop matching for label-free visual localization (Ego4D-VQ2D harness) |

---

## Quickstart

### Installation

```bash
git clone https://github.com/g1gowda123/spore-perception.git
cd spore-perception
python -m venv .venv
source .venv/bin/activate

# Core + dev tools (runs all unit tests without GPU weights)
pip install -e ".[dev]"

# Optional GPU perception stack (YOLO-World, MediaPipe, OpenCLIP, PyTorch)
pip install -e ".[perception]"
```

### Python API

```python
from pathlib import Path
from chronicle.perception.capsules import CapsuleStore
from chronicle.perception.spore import SporeConfig, SporePerceiver, SporeQueryEngine

# 1. Label-free sparse ingest (no object detector invoked)
perceiver = SporePerceiver(SporeConfig(max_capsules=300))
store = perceiver.ingest("path/to/egocentric_video.mp4")

# Save as two-tier split store (index.json + lazy JPEG evidence directory)
store.save(Path("runs/session/store.json"), split=True)

# 2. Query with budgeted late binding or label-free VLM retrieval
loaded = CapsuleStore.load(Path("runs/session/store.json"))
engine = SporeQueryEngine(loaded, SporeConfig())

# Path A: Late-binding open-vocabulary localization
ans = engine.answer("Where is my cup?")
print(ans.answer, ans.evidence_bytes, engine.detector_calls)

# Path B: Zero-detector-call keyframe retrieval for a downstream VLM
contexts = engine.retrieve_contexts("What is the person slicing?", top_k=5, chronological=True)
print([c.as_dict() for c in contexts])
```

For visual-crop localization without class labels:

```python
# Path C: Visual-crop query (e.g., Ego4D-VQ2D)
visual_ans = engine.query_visual(query_crop_bgr, candidate_frames=8, prefer_latest=True)
```

---

## Measured Results & Systems Findings

Full details, ablations, and protocols are documented in [docs/research/SPORE_PAPER_SUBMISSION.md](docs/research/SPORE_PAPER_SUBMISSION.md) and [docs/research/SPORE_PAPER.md](docs/research/SPORE_PAPER.md).

### 1. Sparse Late-Binding Localization & Efficiency

Evaluated on consumer hardware (NVIDIA RTX 4060 Laptop, 8 GB VRAM) against dense 4 fps `YOLO-World-S` pseudo-ground-truth:

| Session | Semantic | `loc@0.3` | `loc@0.5` | Mean IoU | Compact Store | Calls / Query | Dense Calls |
|---|---:|---:|---:|---:|---:|---:|---:|
| Aria Cook (45 s) | .70 | 1.00 | 1.00 | .826 | 3.11 MB | 7.9 | 150 |
| HoloAssist Switch (34 s) | .875 | .75 | .75 | .611 | 1.95 MB | 7.4 | 128 |
| Aria Play (45 s) | 1.00 | .667 | .667 | .475 | 3.11 MB | 5.0 | 150 |
| HoloAssist `z210` (257 s, 300 caps) | .05 | 1.00 | 1.00 | .770 | 7.55 MB | 12.7 | 962 |

- **Real human action annotations** (HoloAssist `switch_34s`, 12 events): **1.00** recall at temporal IoU `0.1`, **0.917** recall at IoU `0.2–0.3` (precision `0.792` at IoU `0.2`).
- **Evidence touched per query:** `34.6–66.3 KB` (`0.5–2.1%` of the compact split store).

### 2. Pareto Comparison: `SPORE + VLM` vs. `Uniform + VLM`

Strict un-timestamped protocol (`at_time=None`, zero temporal leakage) using `Qwen2.5-VL-3B` ($k=5$ keyframes on a $2\times 3$ contact sheet) via [`scripts/spore_vlm_pareto.py`](scripts/spore_vlm_pareto.py):

| Benchmark (Questions) | Uniform-5 + VLM | SPORE-5 + VLM | SPORE + YOLO-World | Dense YOLO Calls |
|---|---:|---:|---:|---:|
| `cook_45s` (10) | **.600** | **.600** | .400 (11.8 calls) | 150 |
| `switch_34s` (8) | .375 | **.500** | **.500** (8.25 calls) | 128 |
| `eat_0_45s` (6) | .500 | **.667** | **.667** (8.33 calls) | 150 |
| `clean_0_45s` (6) | **.833** | .667 | .000 (9.0 calls) | 150 |
| `play_3_45s` (6) | **.333** | **.333** | .167 (5.0 calls) | 150 |
| `play_45s` (4) | .000 | .000 | **.750** (6.75 calls) | 150 |
| `aria_multi_225s` (14, 225 s) | .500 | **.571** | .357 (13.0 calls) | 750 |
| `z210_257s` (40, 257 s) | .050 | **.125** | .025 (13.97 calls) | 1,025 |
| **Aggregate (94 Qs)** | .298 (28/94) | **.351 (33/94)** | .234 (22/94) | 2,603 |

### 3. Key Systems Findings

1. **Full Context Frames >> Tight Crops:** Removing retained full context frames collapses Cook `loc@0.3` from `1.00` to `0.25` and Switch from `0.75` to `0.00`; context-first binding cuts detector calls by **42–57%** with zero answer regressions.
2. **In-Place Vocabulary Caching (~15× speedup):** Updating live `YOLOWorld` predictor text embeddings in-place cuts prompt-switching overhead from `~2.1 s` (`set_classes`) to `0.11–0.14 s`.
3. **Prompt-Set Non-Compositionality in `C2fAttn`:** Controlled probes show YOLO-World-v2's four text-conditioned `C2fAttn` layers alter visual features across active prompt lists, explaining why naive multi-class prompt concatenation degrades single-target recall.

---

### Unix CLI (`spore`)

```bash
spore ingest path/to/egocentric_video.mp4 --out runs/session/store.json
spore inspect runs/session/store.json
spore retrieve runs/session/store.json "what is the person slicing?" --top-k 5
printf "where is my cup?\nwhere are my keys?\n" | spore ask runs/session/store.json -
```

## Running Tests & Benchmarks

### Unit Tests (model-free, no GPU required)

```bash
# SPORE perception, retrieval, VQ2D, and calibration tests
pytest tests/test_spore*.py tests/test_eval_vq2d.py
```

### Evaluation Harnesses

```bash
# Restore sample LFS-tracked local video clips (no git-lfs binary required)
python scripts/fetch_lfs_clips.py

# Run 4-way Pareto benchmark (Uniform+VLM vs SPORE+VLM vs SPORE+Detector)
python scripts/spore_vlm_pareto.py --suite all --model qwen2.5vl:3b --k 5

# Run causal Ego4D-VQ2D visual-crop evaluation (requires Ego4D annotations + clips)
python scripts/eval_vq2d.py --annotations /path/to/vq_val.json --clips-dir /path/to/clips

# Run dense-pseudo-GT late-binding benchmark on a single clip
python scripts/spore_real_bench.py --clip data/real/aria_cook_45s.mp4 --qa data/qa/cook_45s.json
```

---

## Repository Layout

```text
chronicle/perception/
  spore.py              Thin public facade re-exporting SPORE submodules
  spore_models.py       SporeConfig, SporeAnswer, Binding, RetrievedContext, StateQuery
  spore_utils.py        Stateless image, geometry, HSV, and NMS helpers
  spore_parsing.py      Stateless query parsing, aliases, and spatial relation matching
  spore_perceiver.py    SporePerceiver (sparse causal ingest + capsule eviction)
  spore_engine.py       SporeQueryEngine (late binding, retrieve_contexts, query_visual)
  spore_cli.py          Composable Unix CLI (`spore ingest|inspect|retrieve|ask`)
  spore_backend.py      Chronicle MemoryBackend plugin adapter
  capsules.py           CapsuleStore, ObjectCapsule, ContextFrame, split store I/O
  detector.py           YOLO-World wrapper with in-place CLIP text feature caching
  embedder.py           OpenCLIP ViT-B/32 image/text embedder + color fallback
  hands.py              MediaPipe hand landmarker + skin fallback
  motion.py             Affine camera-motion estimator
scripts/
  eval_vq2d.py          Ego4D-VQ2D causal visual-crop evaluation harness
  spore_vlm_pareto.py   4-way Pareto benchmark (Uniform+VLM, SPORE+VLM, SPORE+Detector)
  spore_real_bench.py   Local clip pseudo-GT & ablation benchmark
  fetch_lfs_clips.py    Pure-Python Git LFS clip fetcher with SHA-256 verification
docs/research/
  SPORE_PAPER_SUBMISSION.md   Focused 8-page paper draft
  SPORE_PAPER.md              Extended technical report & negative experiments
  SPORE.md                    Design log & iteration history
  STATE.md, DOMAINS.md, ABSENCE.md, HANDOFF.md
tests/
  test_spore*.py, test_eval_vq2d.py
```

---

## Limitations

- **Pseudo-GT & local clip scale:** Local object-localization tables use dense `YOLO-World-S` pseudo-GT rather than independent human bounding-box annotations; public Ego4D-VQ2D / EgoTempo evaluation scripts are wired and pending dataset access.
- **Unverified physical absence:** Neither open-vocabulary detector non-detection nor CLIP scene-recall scores reliably prove physical absence (`eat_1`–`eat_3`, `walk_1` studies in [docs/research/ABSENCE.md](docs/research/ABSENCE.md)).
- **2D spatial state boundaries:** Heuristic 2D overlap and optional SegFormer surface masks do not reliably resolve floor/truncated-furniture support or held states without VLM reading ([docs/research/STATE.md](docs/research/STATE.md)).

## License

MIT — see [LICENSE](LICENSE). Third-party datasets and model weights retain their respective licenses; Ego4D videos are not redistributed in this repository.
