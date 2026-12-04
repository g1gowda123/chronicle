# Documentation guide

Chronicle has a stable base system and an active research branch. Markdown is
the source of truth; generated PDFs are no longer kept in the repository.

## Start here

| Document | Scope |
|---|---|
| [`../README.md`](../README.md) | Install, quickstart, CLI, architecture summary, current results |
| [`ARCHITECTURE.md`](ARCHITECTURE.md) | How the base pipeline and the SPORE perception layer fit together |
| [`STATUS.md`](STATUS.md) | Current SPORE results, caveats and known negative results |
| [`ROADMAP.md`](ROADMAP.md) | Next experiments and maintenance priorities |
| [`research/SPORE.md`](research/SPORE.md) | SPORE design, experiments and benchmark details |
| [`research/SPORE_PAPER.md`](research/SPORE_PAPER.md) | Paper draft with methodology, threats to validity and related work |

## Research records

These documents live on `research/spore-perception` and describe that branch:

| Document | Scope |
|---|---|
| [`research/SPORE.md`](research/SPORE.md) | Main SPORE experiment log and design |
| [`research/SPORE_PAPER.md`](research/SPORE_PAPER.md) | Paper draft and consolidated results |
| [`research/STATE.md`](research/STATE.md) | Grounded state answers and replication results |
| [`research/DOMAINS.md`](research/DOMAINS.md) | Held-out egocentric domain checks |
| [`research/ABSENCE.md`](research/ABSENCE.md) | Absence verification and calibration probes |
| [`research/QA_AUDIT.md`](research/QA_AUDIT.md) | Post-hoc Cook QA audit |
| [`research/HANDOFF.md`](research/HANDOFF.md) | Detailed experiment history and environment notes |

## Base system contracts

These documents describe the shared Chronicle implementation. They apply to
both `main` and this branch.

| Document | Scope |
|---|---|
| [`INTEGRATION.md`](INTEGRATION.md) | Runtime façade and component contracts |
| [`PERCEPTION.md`](PERCEPTION.md) | Base perception pipeline and its evaluation |
| [`MEMORY.md`](MEMORY.md) | Lifecycle state machine, graphs, storage and retrieval |
| [`SEMANTICS.md`](SEMANTICS.md) | Semantic verification, calibration and GraphRAG |
| [`BENCHMARKS.md`](BENCHMARKS.md) | GraphRAG text benchmarks and LLM baselines |
| [`CALIBRATION.md`](CALIBRATION.md) | Action-threshold calibration |
| [`EVENT_CLIPS.md`](EVENT_CLIPS.md) | Event clip evidence format |
| [`DEMO_PREFLIGHT.md`](DEMO_PREFLIGHT.md) | Demo environment checks |
| [`REAL_FOOTAGE.md`](REAL_FOOTAGE.md) | Real-footage annotation workflow |

## Evaluation sets

Chronicle deliberately keeps its evaluation sets separate:

| Suite | Cases | Where it lives | What it measures |
|---|---:|---|---|
| `chronicle eval` product suite | 60 | `main` | Deterministic CLI behavior on the bundled demo memory |
| GraphRAG answer path | 13 | `main` | Citation-grounded answers over handcrafted text contexts |
| SPORE clip QA | 22 | `research/spore-perception` | Cook, Switch and Play questions against dense pseudo-GT |
| Held-out Aria domains | 48 | `research/spore-perception` | Retention and routing on four unseen windows |
| HoloAssist long-video diagnostic | 40 | `research/spore-perception` | One 257 s session; a diagnostic, not a benchmark |

The product suite is a smoke test, not evidence of general video understanding.
SPORE’s held-out checks use dense YOLO-World pseudo-GT; they measure retention
and routing, not independent open-world accuracy. See
[`STATUS.md`](STATUS.md) for the current numbers and caveats.
