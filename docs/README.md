# Documentation guide

This directory contains the engineering contracts, setup notes, and benchmark
audits for Chronicle.

## Current

| Document | Scope |
|---|---|
| [`../README.md`](../README.md) | Install, quickstart, CLI, modular backends, evaluation summary |
| [`BENCHMARKS.md`](BENCHMARKS.md) | 13 handcrafted GraphRAG text cases and LLM baselines |
| [`RESEARCH_RESULTS.md`](RESEARCH_RESULTS.md) | Research video QA, ablations and caveats |
| [`INTEGRATION.md`](INTEGRATION.md) | Runtime integration contract |
| [`PERCEPTION.md`](PERCEPTION.md) | Perception contract |
| [`ROLE_B.md`](ROLE_B.md) | Memory and graph contract |
| [`ROLE_C.md`](ROLE_C.md) | Semantic verification contract |
| [`CALIBRATION.md`](CALIBRATION.md) | Action calibration notes |
| [`LOCAL_SETUP.md`](LOCAL_SETUP.md) | Reproducible CUDA evaluation setup |
| [`RELEASING.md`](RELEASING.md) | Release checklist |
| [`EVENT_CLIPS.md`](EVENT_CLIPS.md) | Event clip evidence format |

The authoritative evaluation summary is in the root README under **What the
evaluation numbers mean**. In short:

| Suite | Cases | Where it lives | What it measures |
|---|---:|---|---|
| `chronicle eval` product checks | 60 | `main` | Deterministic CLI behavior on the bundled demo memory |
| GraphRAG text cases | 13 | `main` | Citation-grounded answers over handcrafted text contexts |
| Research video QA | 18 | `main` | End-to-end questions on two short egocentric clips |
| HoloAssist long-video diagnostic | 40 | `main` | One 257 s session; **5/40 (12.5%)**, a diagnostic, not a benchmark result |

The 60-case product suite is a deterministic smoke test over the bundled demo
memory. It is **not** a general video-understanding benchmark.
