# Integration runtime (`chronicle.integration`)

`ChronicleRuntime` is the single façade the dashboard, CLI and demos use. It
wires the three pipeline layers together without changing their public APIs:

```text
video ──► PerceptionPipeline (perception layer)
            │ FrameResult
            ▼
       ChronicleMemory (memory layer) ◄── InteractionClip ──┐
            │ transitions                              │
            ▼                                          │
       SemanticEngine (semantic layer) ── verified actions ────┘
            │ GraphContext / QueryAnswer
            ▼
       ChronicleRuntime.snapshot() / .ask() ──► NiceGUI (dashboard layer)
```

## Quick start

```python
from chronicle.integration import ChronicleRuntime

runtime = ChronicleRuntime("data/demo/chronicle.db", zone_label="Synthetic Scene")
summary = runtime.ingest_video("data/demo/chronicle_demo.mp4")
print(summary.as_dict())

answer = runtime.ask("where are my keys?")
print(answer.answer, answer.citations)

snapshot = runtime.snapshot()  # JSON-safe graph + tables + stats
runtime.close()
```

The CLI wraps the same object:

```bash
chronicle sources
chronicle run data/demo/chronicle_demo.mp4 --max-frames 120
chronicle ask "where are my keys?" --db data/demo/chronicle.db
chronicle serve --source synthetic
./chronicle.sh preflight        # demo readiness: PASS/WARN/FAIL table
```

`docs/DEMO_PREFLIGHT.md` explains each preflight check and the stage-day
checklist; `--json` gives the same result to CI.

## Two dashboards, one canonical entry point

The repository ships two deliberately separate surfaces. They share the event
contract but not a process, port, or purpose:

| Entry point | Default port | Purpose | Use for the demo? |
| --- | ---: | --- | --- |
| `./chronicle.sh start [source]` / `chronicle serve` | 8080 | **Operator dashboard.** Live perception→memory→semantic ingestion, source dropdown, graph/timeline/tables, GraphRAG chat, export/import. | **Yes — canonical.** |
| `./chronicle.sh mission` / `python run_dashboard.py` | 8081 | **Zine mission control.** Standalone dashboard demo/replay surface (`dashboard/`) with demo replay, JSONL replay, SQLite producer or live `POST /api/ingest`. | Optional second screen; never required for the operator walkthrough. |

`chronicle serve` is the single entry point for the spec’s ten-minute script. It
is the only dashboard backed directly by `ChronicleRuntime` and the only one
whose `./chronicle.sh preflight` checks cover. `run_dashboard.py` is a
standalone mission-control view for the bundled demo and for producers that
speak the event contract; use it when you specifically want the zine layout or
live-ingest endpoint, not as a replacement for the operator dashboard.

## Responsibilities

| Concern | Layer | Runtime behaviour |
| --- | --- | --- |
| Frames, detections, hands, clips | Perception | `PerceptionPipeline.iter_results()` |
| Lifecycle, anchors, persistence | Memory | `ChronicleMemory.observe_result()` / `query()` |
| Action verification, GraphRAG | Semantic engine | `SemanticEngine.verify_interaction()` / `answer_query()` |
| Rendering, interaction | Dashboard | reads `snapshot()` and subscribes to `runtime.bus` |

The runtime does **not** re-implement any layer logic. If a behaviour belongs to
the perception, memory and semantic packages, fix it in that package and keep the façade thin.

## Ingestion lifecycle

1. `PerceptionPipeline` emits a `FrameResult`.
2. `runtime._observe_result()` calls `memory.observe_result()`.
3. The pipeline's `on_clip` callback queues an `InteractionClip`.
4. The queue is drained **after** the frame is observed, so the entity exists
   before `record_action()` resolves `clip.track_id`.
5. `SemanticEngine.verify_interaction()` returns a strict `ActionVerification`.
6. Accepted actions become `USER -> entity` action edges in memory.
7. `snapshot()` is safe to call from the UI thread at any time.

`on_clip` fires before the matching `FrameResult` is yielded. Do not remove the
queue/drain ordering in `_verify_clip()` unless the pipeline contract changes.

## Snapshot schema

`runtime.snapshot()` returns a plain dictionary:

```python
{
  "nodes": [{"id", "label", "group", "zone_id", "title"}],  # memory graph
  "edges": [{"from", "to", "label", "arrows"}],
  "entities": [{"id", "label", "state", "zone", "anchor", "colour",
                "colour_hex", "attributes", "appearance", ...}],
  "actions": [{"id", "timestamp", "action", "entity", ...}],
  "transitions": [{"id", "entity_id", "from_state", "to_state", ...}],
  "furniture": [{"anchor_id", "label", "zone_id", "bbox", ...}],
  "stats": {...},
  "summary": {...} | None,
  "running": bool,
  "error": str | None,
  "video": str | None,
  "backends": {"detector", "hands", "embedder", "attributes", "llm"},
}
```

`entities[].attributes` holds the perception appearance facts (dominant colour,
swatch, shape, size, texture, brightness, position). `nodes[].attributes` and
`nodes[].colour_hex` mirror the same facts for the graph, and the entity CSV
export appends `colour`, `colour_hex` and a JSON `attributes` column.

The dashboard only consumes this schema. Adding a field is backward-compatible;
renaming one requires updating `chronicle/ui/app.py` in the same change.

`nodes[].zone_id` is the namespaced `zone:<id>` anchor for entities, furniture
and zone nodes (a zone points at itself). The dashboard uses it to cluster the
force graph by room; the field is additive and safe for older consumers.

## Graph payload helpers

`chronicle/ui/graph_view.py` owns the ECharts option builders (`graph_options`,
`timeline_options`). It imports no NiceGUI or FastAPI code, so the visual payload
is covered by model-free tests without the optional `ui` extra
(`tests/test_graph_view.py`).

## Snapshot import

The dashboard's **Import** button accepts an exported
`chronicle_snapshot.json`, stops the current ingestion, and calls
`runtime.load_snapshot_json()` with the parsed payload. Validation lives in
`chronicle/ui/snapshot_io.py` (`parse_snapshot`): the file must be UTF-8 (BOM
allowed), a JSON object, and contain `nodes` and `entities` lists. Invalid files
surface a notification and leave the current graph untouched.

## Query normalization

Memory returns `QueryResult.edges` with `src`/`dst`/`t_start`. The semantic engine expects
`GraphContext` facts with `subject`/`relation`/`object_label`/`timestamp`.
`runtime.graph_context()` performs that translation and de-duplicates facts.
Keep this adapter here rather than teaching either layer about the other's edge
shape.

Appearance facts are folded into `GraphContext.attributes`, so GraphRAG can
answer "what colour is the cup?", "how big is it?" and "describe the backpack"
without an LLM. The template path cites the entity's `last_seen` timestamp;
`GraphContext.from_mapping` also accepts attributes nested inside the entity
object for older exports. Broad colour filters ("what red objects did you see?")
are answered by `ChronicleRuntime._colour_inventory_answer()` before entity
ranking, so they list every matching object instead of arbitrarily picking one.

## Static furniture

Perception's open-vocabulary detector emits sofas, tables and TVs as ordinary
tracks. `ChronicleMemory._route_furniture()` moves labels in
`STATIC_FURNITURE_LABELS` into `FurnitureRegistry`:

- label + zone prior;
- motion-compensated IoU / centre distance;
- appearance embedding when available;
- a confirmation window (`FurnitureConfig.min_hits`);
- re-entry after a pan or track loss reuses the same `anchor:<label>-<n>`.

The anchor is also offered to the lifecycle engine as a support surface, so
`RESTING_ON` works without a separate surface detector. Two co-visible sofas
stay two anchors. See `chronicle/graph/furniture.py` and
`tests/test_furniture.py`.

Known gap: **legacy** duplicate nodes created before this routing (or by a
detector that changed labels) are not merged yet. Memory owns the graph-level
consolidation sweep; see `docs/PROGRESS.md`.

## Answer evidence frames

A grounded answer can carry a supporting still image. `ChronicleRuntime._answer_frame()`
now resolves it in this order:

1. **Stored evidence** beside the episode database:
   ```
   data/real/hololens/chronicle.db
   data/real/hololens/evidence/index.jsonl
   data/real/hololens/evidence/ev_0001_interaction_strip.jpg
   ```
   Each JSONL row carries `file`, `t`, `kind`, and optional `label`,
   `entity_id`, `zone_id`, `action`, `caption`, `clip_sim` and `bbox`.
   Stored images are ranked by kind, entity/label match, citation time and
   playhead (`chronicle/frames.py: pick_stored_evidence`).
2. **Video-frame extraction** at the newest citation when no stored image fits.
   This keeps working for uploaded clips with no evidence folder.

Stored images are returned as self-contained `data:image/...;base64,...` URLs,
so the CLI and UI need no extra media route. The bundled fixtures cover all five
sources (`5/5` in `./chronicle.sh preflight`) and are regenerated with:

```bash
.venv/bin/python scripts/build_evidence_fixtures.py
```

The synthetic clip reuses the interaction strips/crops in `data/`, HoloAssist
reuses the real interaction strips, and the Aria clips get three zone keyframes
each. The builder is idempotent and only replaces `ev_*.jpg` files; other files
in an evidence folder are left alone.

## Adding a source

Add a `ClipSource` to `chronicle/sources.py` with a unique key, video path,
SQLite path, zone label, vocabulary and suggested questions. Both the CLI and
the dashboard pick it up automatically. Missing videos are shown as unavailable
instead of failing at startup.

## VFM memory panel

The dashboard can compile a **video-free memory** from the current run and expose it next to the
existing graph. It does not replace the upload button, player or Export menu.

- Package: `chronicle/vfm/` (copied from the experiment prototype; no `sys.path`).
- Trigger: `DashboardState.on_ingest_done` after a successful ingest, or the Memory-tab
  **Compile** button, or `POST /vfm/compile/<source-key>`.
- Output: `vault.db`, `memory.html`, `memory_pack.md/json`, `events.csv`, `windows.csv`,
  480 px WebP `evidence/` and `memory.zip` under `<data-dir>/uploads/<run>/vfm/` (uploads) or
  `<data-dir>/vfm/<source-key>/` (bundled sources).
- Routes: `GET /vfm/status|report|download|evidence/<source-key>...`,
  `POST /vfm/ask/<source-key>`.
- Ask: deterministic `query.answer` by default; `--qwen` or the Memory-tab toggle uses
  `nlq.answer_nl` over the memory pack. Qwen never receives frames.
- Playback: the source video is kept by default. `--vfm-delete-video` is opt-in and refuses paths
  outside `<data-dir>/uploads/`.

```bash
chronicle serve --source synthetic --qwen
chronicle serve --no-vfm
chronicle serve --vfm-window-s 20 --vfm-frames-per-window 3 --vfm-max-snapshots 40
```

Tests: `tests/test_vfm.py` and `tests/test_dashboard_smoke.py`. Full details and measurements:
`experiments/video-free-memory/docs/MAIN_UI_INTEGRATION.md`.

## Tests

```bash
python -m pytest
python -m unittest discover -s tests -v
ruff check chronicle tests
```

The runtime/furniture tests are model-free. The dashboard smoke test is:

```bash
chronicle serve --source synthetic --port 8765 &
curl -sf http://127.0.0.1:8765/ >/dev/null
curl -sf http://127.0.0.1:8765/source-video >/dev/null
```
