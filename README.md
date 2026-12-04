# Chronicle

**Grounded, auditable episodic memory for egocentric video.**

[![Python](https://img.shields.io/badge/python-3.11%E2%80%933.13-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Status: research](https://img.shields.io/badge/status-research-orange)](docs/RESEARCH_RESULTS.md)

Chronicle turns a first-person video into a compact, queryable memory: an
event-gated object/state graph with timestamps, spatial relations, lifecycle
states, and evidence. Questions are answered from that memory, not by
re-watching the video.

The Python distribution is **`chronicle-memory`**; the import package and
command remain **`chronicle`**. This avoids the unrelated `chronicle` package
already on PyPI.

The design goal is **not** another video chatbot. It is a memory substrate that
can answer grounded questions deterministically, cite its evidence, and call a
vision-language model only when it adds value.

## Why Chronicle

- **Compile once, query many.** A 15-minute video becomes a small memory.
  Repeated questions do not re-decode the video or re-run a video model.
- **Auditable answers.** Every answer carries a timestamp, a relation, and a
  citation. Unknown entities return an explicit “I don’t have that in my
  memory” instead of a plausible guess.
- **VLM optional.** On the grounded QA suite, Florence-2 captions can be
  disabled without changing accuracy. The deterministic semantic verifier still
  runs; see the research notes for the exact distinction.
- **Built for egocentric video.** Motion gating suppresses redundant frames,
  hands and objects are tracked through occlusion, and object state is modelled
  over time rather than per frame.

## What it does

```text
video ──► perception ──► event graph ──► query planner ──► answer
          motion gate    9-state lifecycle   intent + graph    text + timestamp
          YOLO-World     dual graph         2-hop GraphRAG    + citation + frame
          hands/tracks   SQLite projection  optional VLM
```

Given a question such as *“Where are my keys?”*, Chronicle returns the last
known location, the time it was observed, and the evidence used. For
event-centric questions it can count instances, resolve aliases, and answer
first-touch / destination / inventory queries from graph structure.

## Architecture

```mermaid
flowchart LR
  V[Egocentric video] --> P[Perception<br/>motion gate · YOLO-World · hands]
  P --> G[Event graph<br/>9-state lifecycle · dual graph]
  G --> Q[Query engine<br/>planner · 2-hop GraphRAG]
  Q --> A[Answer<br/>timestamp · citation · frame]
  G -. optional .-> S[Semantic verifier<br/>Florence-2 / Qwen]
  S -. evidence .-> G
```

| Layer | What it does |
|---|---|
| Perception | Background-masked motion, open-vocabulary detection, hand landmarks, tracking with re-ID, appearance attributes |
| Memory | Nine-state object lifecycle, support/containment relations, background anchors + foreground events, SQLite projection |
| Semantics | Event-triggered clip verification, action/state evidence, optional captioning |
| Query | Deterministic planner, 2-hop GraphRAG retrieval, alias-aware entity resolution, explicit abstention |
| Interface | CLI, Python API, NiceGUI dashboard, JSON/CSV/ZIP exports |

## Try it in 60 seconds

The first-run path is deliberately model-free. You do **not** need a GPU, a
video file, YOLO weights, Florence-2, or the dashboard:

```bash
python -m venv .venv
source .venv/bin/activate
pip install "git+https://github.com/g1gowda123/chronicle.git@main"

chronicle doctor
chronicle demo
chronicle ask "where is my cup?"
chronicle ask "what did I do?"
chronicle ask "what did I do at 5 seconds?"
chronicle ask "what did I do between 5 and 8 seconds?"
chronicle ask "where was the cup at 3 seconds?"
chronicle ask "what did I pick up?"
chronicle ask "is the cup on the kitchen counter?"
chronicle ask "how many cups are there?"
chronicle eval
```

Until the first PyPI release, install the current release from `main`. To work
on the code, clone the repository and run `pip install -e ".[dev]"` (see
[Development](#development)).

`chronicle demo` generates a 10.6-second synthetic pick-and-place scene, compiles
it into SQLite, runs location/event queries, and reopens the database to prove
that the answer survives a process restart. `chronicle ask` without `--db`
loads the same memory bundled with the package.

`chronicle doctor` checks the core install, optional feature layers, CUDA, model
weights, and the bundled memory. It exits non-zero only when something required
is missing.

`chronicle eval` runs 60 deterministic checks against the bundled demo memory:
locations, support surfaces, events, first/last-seen timestamps, counts,
appearance, surface inventories, interaction summaries, yes/no questions, and
honest abstentions.
It prints a score and exits non-zero on failure. This is a product smoke suite,
not a research benchmark; it deliberately uses no model, judge, or network, and
its score tests CLI behavior rather than perception or reasoning accuracy.

The same memory is available as a Python object:

```python
from chronicle import ChronicleMemory
from chronicle.demo_data import demo_db_path

with ChronicleMemory(demo_db_path(), read_only=True) as memory:
    result = memory.query("where is my cup?")
    print(result.fallback_answer())
```

| Command | Models required | Purpose |
|---|---|---|
| `chronicle demo` | none | Generate and query a synthetic memory |
| `chronicle ask` | none (template answerer) | Query the bundled or persisted memory |
| `chronicle eval` | none | Run the 60-case deterministic product suite |
| `chronicle doctor` | none | Diagnose install, CUDA, weights, demo data |
| `chronicle sources` | none | List bundled/demo video sources |
| `chronicle run` | perception extra | Ingest a real video |
| `chronicle serve` | UI extra | Launch the optional dashboard |

### Optional feature layers

The core install contains the memory, graph, query engine, CLI, and demo. Add
only the layer you need:

From a source checkout:

```bash
pip install ".[perception]"       # YOLO-World, MediaPipe, OpenCLIP, torch
pip install ".[semantic-models]"  # Florence-2 / local transformer models
pip install ".[ui]"               # NiceGUI dashboard (`chronicle serve`)
```

If you installed the package from GitHub instead, use the same extras on the
distribution name, for example:

```bash
pip install "chronicle-memory[perception] @ git+https://github.com/g1gowda123/chronicle.git@main"
```

The UI is intentionally not a core dependency. `chronicle run`, `ask`, `demo`,
`sources`, and `doctor` all work without NiceGUI, FastAPI, or a browser.

Event-clip verification additionally uses `ffmpeg` to extract the pre/contact/
post audit frames. Install it at the system level; `chronicle demo` does not
need it.

### Perception demo

```bash
pip install ".[perception]"
python scripts/fetch_assets.py
python scripts/make_demo.py
python -m chronicle.perception data/demo/chronicle_demo.mp4 \
  --detector color --hands color --embedder color \
  --jsonl runs/demo.jsonl --clips-dir runs/demo_clips
```

### Dashboard (optional)

```bash
pip install ".[ui]"
./chronicle.sh preflight
chronicle serve --source synthetic --auto-run
# open http://127.0.0.1:8080
```

### Semantic + GraphRAG evaluation

```bash
pip install ".[semantic-models]"
ollama pull qwen2.5:7b-instruct
python -m chronicle.semantic.evaluation
python scripts/benchmark_llm.py --backend all
```

### Development

```bash
pip install -e ".[dev]"
python -m pytest
```

## What the evaluation numbers mean

Chronicle has several different evaluation sets. They are deliberately kept
separate because they measure different things:

| Suite | Cases | Where it lives | What it measures |
|---|---:|---|---|
| `chronicle eval` product suite | 60 | `main` | Deterministic CLI behavior on the bundled 10.6 s demo memory |
| GraphRAG answer path | 13 | `main` | Citation-grounded answers over handcrafted text contexts |
| Research video QA | 18 | `research/vfm-merged` | End-to-end questions on two short egocentric clips |
| HoloAssist long-video diagnostic | 40 | `research/long-video-qa` | One 257 s session; **5/40 (12.5%)**, a diagnostic, not a benchmark result |

The 60-case product suite is a smoke test that we wrote against our own demo.
A score of 60/60 is useful for catching CLI regressions, but it is **not**
evidence of general video understanding or reasoning accuracy. The research
numbers below use separate, much smaller question sets and are reported with
their limitations. The product suite was last verified at 60/60 on Python 3.12
and 3.13 from a built wheel on 2026-10-30.

## Benchmarks

GraphRAG answer path on the repository’s 13 handcrafted text cases
(location, last-seen time, action, multi-hop, appearance, unknown):

| Answer path | Model | Pass | Citation precision | Latency (mean) | Tokens |
|---|---|---:|---:|---:|---:|
| Deterministic template | — | **100%** | **100%** | 0.00 s | 0 |
| Local LLM | `qwen2.5:7b-instruct` | 77% | **100%** | 0.53 s | 4,546 |
| Cloud LLM | `gemini-2.5-flash-lite` | 77% | **100%** | 1.63 s | 4,835 |

The template path is the evaluation reference, so its 100% is by construction.
Both LLM paths produced **zero crash/hallucinated citations**; missed cases were
scoring-strictness issues, not fabricated facts. See
[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) for per-family results and the
15-minute-video baseline.

### Research evidence

Controlled results from the research branch (`research/vfm-merged`) on two
egocentric clips:

| System | Cook 45 s | HoloAssist 34 s | Pooled | VLM calls |
|---|---:|---:|---:|---:|
| **Chronicle, event planner** | **80.0%** (8/10) | **87.5%** (7/8) | **83.3%** (15/18) | 26 / 13 |
| Dense 1 FPS baseline | 40.0% (4/10) | 12.5% (1/8) | 27.8% (5/18) | 45 / 34 |
| Leak-free baseline | 40.0% (4/10) | 62.5% (5/8) | 50.0% (9/18) | 53 / 35 |

These are **small, custom diagnostic suites**, not a standard benchmark. The
official zone-token matcher is lenient; a strict support audit gives Cook
location **1/6** rather than 6/6. Full methodology, confidence intervals,
ablations, and caveats are in
[`docs/RESEARCH_RESULTS.md`](docs/RESEARCH_RESULTS.md). EgoTempo and Ego4D
evaluation harnesses live on `experiment/egotempo-benchmark`.

### Experimental: SPORE perception layer

[`research/spore-perception`](https://github.com/g1gowda123/chronicle/tree/research/spore-perception)
tests a different perception strategy: **perceive less, name later**. Instead
of running YOLO-World on every sampled frame, SPORE keeps a small label-free
capsule store (hands, motion, contact proposals, scene embeddings) and runs
open-vocabulary detection only on the best views selected for a query. It is a
research branch, not part of `main`.

On the same hand-written QA used above:

| System | Cook | Switch | Play | Detector calls/query |
|---|---:|---:|---:|---:|
| `main` research path | **8/10** | **7/8** | n/a | dense (one per frame) |
| SPORE | 7/10 | 7/8 | 4/4 | **5.0–7.9** |

SPORE is **not an accuracy improvement** over the current path in this
comparison: it is one question worse on Cook and equal on Switch. Its measured
advantage is compute and storage—roughly 5–8 detector calls per query instead
of 128–150 dense calls, with 4.7–7.7 MB capsule stores. Ingest is not free:
building the store takes about 19–27 s for a 34–45 s clip. The Cook regressions
are a shelf/countertop support error and a plate-destination tracking error,
not a reason to tune on Cook.

A separate four-domain held-out check (eating, cleaning, social, outdoor Aria
Gen 2 windows) produced 48 automatic questions at semantic 1.000, loc@.30
.875, mean IoU .681, and 4.46 detector calls/query. Those questions and
reference boxes both come from dense YOLO-World, so they measure retention and
routing, not independent accuracy. See
[`docs/research/DOMAINS.md`](docs/research/DOMAINS.md) and
[`docs/research/SPORE.md`](docs/research/SPORE.md) for caveats and negative
results.

## Repository layout

```text
chronicle/
  perception/     motion gating, detection, hands, tracking, clips
  graph/          lifecycle, dual graph, planner, query, memory
  semantic/       verification, calibration, GraphRAG, evaluation
  storage/        SQLite schema + persistence
  ui/             NiceGUI dashboard (optional extra)
  demo.py         model-free synthetic scene and bundled-memory generator
  demo_data/      bundled SQLite memory used by `chronicle ask`
  evaluation_data/ deterministic product suite used by `chronicle eval`
  doctor.py       environment diagnostics (`chronicle doctor`)
docs/             architecture, contracts, benchmarks, calibration
scripts/          demos, asset fetch, LLM benchmark, evidence fixtures
tests/            model-free unit + integration suite
```

## Documentation

- [Documentation guide: current vs historical](docs/README.md)
- [Integration and runtime contract](docs/INTEGRATION.md)
- [Perception contract](docs/PERCEPTION.md)
- [Memory and graph contract](docs/MEMORY.md)
- [Semantic verification contract](docs/SEMANTICS.md)
- [GraphRAG benchmarks](docs/BENCHMARKS.md)
- [Action calibration](docs/CALIBRATION.md)
- [Demo preflight](docs/DEMO_PREFLIGHT.md)
- [Research results and audit](docs/RESEARCH_RESULTS.md)
- [SPORE perception design](docs/research/SPORE.md)
- [Held-out egocentric domains](docs/research/DOMAINS.md)
- [Contributing](CONTRIBUTING.md)
- [Code of conduct](CODE_OF_CONDUCT.md)
- [Security policy](SECURITY.md)
- [Changelog](CHANGELOG.md)

## Status and limitations

Chronicle is a **research framework**, not a production service.

- The controlled QA suites are small (two clips, 18 questions); standard
  benchmark results are still in progress.
- Official location scores are inflated by zone/state answers. The strict
  support audit is reported alongside them.
- Action semantics are limited to the events the geometry/verifier can
  recognise (pickup, placement, containment); fine-grained verbs such as
  slicing or assembling are future work.
- The deterministic semantic verifier matters even when captions are disabled;
  “VLM optional” refers to caption content on grounded questions, not to
  removing the verifier.
- SPORE is an experimental branch. It demonstrates a large query-time compute
  reduction, but not an accuracy improvement over `main`; its independent
  annotation check is still unresolved.
- APIs may change before a stable release.

## Citation

If you use Chronicle in research, cite the repository:

```bibtex
@software{chronicle2026,
  title   = {Chronicle: Grounded Egocentric Episodic Memory},
  author  = {{Chronicle contributors}},
  year    = {2026},
  url     = {https://github.com/g1gowda123/chronicle}
}
```

## License

MIT. See [LICENSE](LICENSE). Third-party datasets and model weights retain their
own licenses; Ego4D videos are not redistributed here.
