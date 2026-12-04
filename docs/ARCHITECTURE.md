# Architecture

Chronicle is a temporal memory system for egocentric video. It compiles video
into grounded, timestamped facts and answers questions from that memory instead
of re-watching the video for every query.

## Base pipeline

```text
video
  │
  ▼
PerceptionPipeline
  │  FrameResult: detections, hands, tracks, motion, clips
  ▼
ChronicleMemory
  │  nine-state lifecycle, dual graph, SQLite projection
  ▼
SemanticEngine
  │  action verification, calibration, GraphRAG
  ▼
ChronicleRuntime
  │  snapshot(), ask(), export/import
  ▼
CLI, dashboard, demos
```

| Layer | Responsibility | Contract |
|---|---|---|
| Perception | Decode video, gate motion, detect objects and hands, track identities, emit interaction clips | [`PERCEPTION.md`](PERCEPTION.md) |
| Memory | Track object state over time, maintain foreground/background graphs, persist to SQLite, consolidate duplicates, serve 2-hop retrieval | [`MEMORY.md`](MEMORY.md) |
| Semantic | Recognize places, verify actions, calibrate thresholds, answer GraphRAG questions with citations | [`SEMANTICS.md`](SEMANTICS.md) |
| Runtime | Wire the layers together behind one façade and expose a serializable snapshot | [`INTEGRATION.md`](INTEGRATION.md) |

The runtime façade is deliberately thin. Behaviour belongs in the layer that
owns it, and `chronicle/integration.py` only coordinates.

## SPORE perception layer

SPORE is an experimental perception path on `research/spore-perception`. It is
not part of the stable base pipeline.

> **Perceive less, name later.**

Instead of running an open-vocabulary detector on every sampled frame, SPORE:

1. keeps a small label-free capsule store during ingest;
2. gates frames by motion, hands and visual change;
3. retrieves candidate capsules for a query;
4. runs open-vocabulary detection only on the best retained views;
5. fuses detections across time into instance tracks; and
6. writes only grounded facts, preserving provenance and abstaining when a fact
   is unsupported.

| Component | Location |
|---|---|
| Capsule store | `chronicle/perception/capsules.py` |
| SPORE perceiver and query engine | `chronicle/perception/spore.py` |
| Benchmarks | `scripts/spore_*.py` |
| Design and results | [`research/SPORE.md`](research/SPORE.md) |

The memory, semantic and runtime layers are unchanged. SPORE changes when
perception spends compute, not what a grounded answer looks like.

## Evidence rules

- Every accepted answer should cite a timestamp, relation and fact.
- Unsupported entities return an explicit abstention, not a plausible guess.
- Stored evidence frames are preferred over re-decoding the video.
- Model-generated output is validated before it enters the graph.
- Research numbers are reported with their evaluation set and caveats; see
  [`STATUS.md`](STATUS.md) and [`research/SPORE_PAPER.md`](research/SPORE_PAPER.md).

## Reading order

1. [`../README.md`](../README.md) for install and quickstart.
2. This page for the system shape.
3. [`STATUS.md`](STATUS.md) and [`ROADMAP.md`](ROADMAP.md) for the current
   research state.
4. The layer contract for the code you are changing.
