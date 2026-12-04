# Documentation guide

This directory contains both current documentation and historical design notes.
They are not all describing the same version of Chronicle. Use the table below
before quoting a number from a document.

## Current

These documents describe the code on `main` today.

| Document | Scope |
|---|---|
| [`../README.md`](../README.md) | Install, quickstart, CLI, architecture, evaluation summary |
| [`BENCHMARKS.md`](BENCHMARKS.md) | 13 handcrafted GraphRAG text cases and LLM baselines |
| [`RESEARCH_RESULTS.md`](RESEARCH_RESULTS.md) | Research video QA, ablations and caveats |
| [`INTEGRATION.md`](INTEGRATION.md) | Runtime integration contract |
| [`PERCEPTION.md`](PERCEPTION.md) | Perception contract |
| [`MEMORY.md`](MEMORY.md) | Memory and graph contract |
| [`SEMANTICS.md`](SEMANTICS.md) | Semantic verification contract |
| [`CALIBRATION.md`](CALIBRATION.md) | Action calibration notes |
| [`DEMO_PREFLIGHT.md`](DEMO_PREFLIGHT.md) | Demo environment checks |
| [`RELEASING.md`](RELEASING.md) | Release checklist |
| [`EVENT_CLIPS.md`](EVENT_CLIPS.md) | Event clip evidence format |
| [`REAL_FOOTAGE.md`](REAL_FOOTAGE.md) | Real-footage task notes |

The authoritative evaluation summary is in the root README under **What the
evaluation numbers mean**. In short:

| Suite | Cases | Where it lives |
|---|---:|---|
| `chronicle eval` product checks | 60 | `main` |
| GraphRAG text cases | 13 | `main` |
| Research video QA | 18 | `research/vfm-merged` |
| HoloAssist long-video diagnostic | 40 | `research/long-video-qa` |

The 60-case product suite is a deterministic smoke test over the bundled demo
memory. It is **not** a general video-understanding benchmark.

## Historical prototype material

These documents describe the earlier VFM / 30-question prototype or record
project history. They are kept for context, but their evaluation numbers and
architecture claims must not be presented as current results.

| Document | Why it is historical |
|---|---|
| [`PROTOTYPE_NOTES.md`](PROTOTYPE_NOTES.md) | 30-question prototype, 95 KB memory, older latency numbers |
| [`CHRONICLE_LEARNING_GUIDE.tex`](CHRONICLE_LEARNING_GUIDE.tex) | Combined VFM architecture guide with the 30-question suite |
| [`CHRONICLE_SHORT.tex`](CHRONICLE_SHORT.tex) | Short VFM guide with the 30-question suite |
| [`VFM_ARCHITECTURE.tex`](VFM_ARCHITECTURE.tex) | VFM architecture note and 30-question cost table |
| [`chronicle-spec-condensed.tex`](chronicle-spec-condensed.tex) | Condensed VFM/graph specification |
| [`BACKLOG.md`](BACKLOG.md) | Historical task board and commit log |
| [`PROGRESS.md`](PROGRESS.md) | Historical progress log |
| [`SUGGESTIONS.txt`](SUGGESTIONS.txt) | Historical semantic-engine notes |

The committed PDFs were generated from these TeX sources before the current
product suite existed. They are intentionally left in place as a record; the
source files now carry a historical-note banner.
