# Documentation Guide

Chronicle (`main`) hosts the stable product system; `research/spore-perception` (and the `spore-perception` mirror) hosts active **SPORE** (*Sparse Perception with Open-vocabulary Retrieval and Evidence*) research.

## Start Here

| Document | Scope |
|---|---|
| [`../README.md`](../README.md) | Overview, quickstart, frozen `spore-eval-v1` headline results |
| [`research/SPORE_PAPER_SUBMISSION.md`](research/SPORE_PAPER_SUBMISSION.md) | **Canonical paper draft:** NLQ & VQ2D methodology, systems findings, privacy threat model, limitations |
| [`research/EGO4D_EVAL.md`](research/EGO4D_EVAL.md) | Full Ego4D-NLQ (`n=359`) & VQ2D (`n=209`) tables, bootstrap 95% CIs, Pareto figures, provenance |
| [`STATUS.md`](STATUS.md) | Concise benchmark & boundary summary aligned with `spore-eval-v1` |
| [`ARCHITECTURE.md`](ARCHITECTURE.md) | How Chronicle base runtime and SPORE perception layer connect |
| [`ROADMAP.md`](ROADMAP.md) | Engineering bottlenecks & next research priorities |

## Research Archive & Artifacts (`research/spore-perception`)

| Artifact / Doc | Role |
|---|---|
| [`research/manifests/`](research/manifests/) | Committed Ego4D UID splits + `benchmark_summary.json` (`spore-eval-v1`) |
| [`research/figures/`](research/figures/) | Generated `nlq_pareto.png` and `vq2d_pareto.png` |
| [`../scripts/eval_nlq.py`](../scripts/eval_nlq.py) | Ego4D-NLQ retrieval & equal-budget VLM benchmark harness |
| [`../scripts/eval_vq2d.py`](../scripts/eval_vq2d.py) | Ego4D-VQ2D causal visual-crop & track evaluation harness |
| [`research/SPORE_PAPER.md`](research/SPORE_PAPER.md) | Extended appendix / negative experiment log (Nov 2026) |
| [`research/SPORE.md`](research/SPORE.md) | Early design & iteration history (Nov 2026) |
| [`research/STATE.md`](research/STATE.md) | Grounded spatial state study |
| [`research/DOMAINS.md`](research/DOMAINS.md) | Local Aria sanity checks (circular dense-pseudo-GT retention) |
| [`research/ABSENCE.md`](research/ABSENCE.md) | Absence calibration probes |
| [`research/QA_AUDIT.md`](research/QA_AUDIT.md) | Post-hoc Cook QA audit |
| [`research/HANDOFF.md`](research/HANDOFF.md) | Early session handoff & environment notes |

## Base System Contracts

Shared Chronicle contracts (`main` & `research/spore-perception`): [`INTEGRATION.md`](INTEGRATION.md), [`PERCEPTION.md`](PERCEPTION.md), [`MEMORY.md`](MEMORY.md), [`SEMANTICS.md`](SEMANTICS.md), [`BENCHMARKS.md`](BENCHMARKS.md), [`CALIBRATION.md`](CALIBRATION.md), [`EVENT_CLIPS.md`](EVENT_CLIPS.md), [`DEMO_PREFLIGHT.md`](DEMO_PREFLIGHT.md), [`REAL_FOOTAGE.md`](REAL_FOOTAGE.md).
