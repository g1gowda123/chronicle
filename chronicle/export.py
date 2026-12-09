"""Single-purpose memory exporter for JSON, Markdown, and Obsidian vaults.

Reads a persisted Chronicle SQLite database (Role B), VFM SQLite vault, or
SPORE ``store.json`` without importing perception models or UI frameworks.
When stored evidence images or transcript sidecars sit next to the memory,
they are included in JSON output and copied/linked into Obsidian notes.
"""

from __future__ import annotations

import json
import re
import shutil
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

from chronicle.audio import TranscriptIndex, discover_transcript_sidecar
from chronicle.backends import resolve_backend_name

_SLUG_RE = re.compile(r"[^a-z0-9]+")


def _slug(value: str, fallback: str = "item") -> str:
    cleaned = _SLUG_RE.sub("-", value.strip().lower()).strip("-")
    return cleaned or fallback


def _safe_json(raw: Any, default: Any) -> Any:
    if isinstance(raw, (dict, list)):
        return raw
    if not raw:
        return default
    try:
        return json.loads(str(raw))
    except Exception:
        return default


def _load_evidence_sidecar(base_dir: Path) -> list[dict[str, Any]]:
    index_path = base_dir / "evidence" / "index.jsonl"
    if not index_path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in index_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except Exception:
            continue
        rel = str(row.get("file") or "").strip()
        if not rel:
            continue
        img_path = index_path.parent / rel
        rows.append(
            {
                "t": float(row.get("t", 0.0) or 0.0),
                "kind": str(row.get("kind") or "evidence"),
                "label": str(row.get("label") or ""),
                "file": rel,
                "path": str(img_path) if img_path.is_file() else "",
            }
        )
    rows.sort(key=lambda item: float(item.get("t") or 0.0))
    return rows


def _load_transcript(
    target: Path, transcript: TranscriptIndex | str | Path | None = None
) -> list[dict[str, Any]]:
    if isinstance(transcript, TranscriptIndex):
        return transcript.to_dicts()
    if transcript is not None:
        tpath = Path(transcript).expanduser()
        if tpath.is_file():
            return TranscriptIndex.from_file(tpath).to_dicts()
    sidecar = discover_transcript_sidecar(target)
    if sidecar is not None:
        return TranscriptIndex.from_file(sidecar).to_dicts()
    return []


def _load_chronicle_db(path: Path) -> dict[str, Any]:
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        zones = [
            {
                "id": row["id"],
                "label": row["label"],
                "visit_count": int(row["visit_count"]),
                "created_at": float(row["created_at"]),
                "last_seen": float(row["last_seen"]),
            }
            for row in con.execute(
                "SELECT id, label, visit_count, created_at, last_seen FROM zones ORDER BY created_at"
            )
        ]
        zone_labels = {z["id"]: z["label"] for z in zones}
        furniture_labels = {
            row["id"]: row["label"]
            for row in con.execute("SELECT id, label FROM furniture")
        }
        terminal_anchors: dict[str, dict[str, Any]] = {}
        for row in con.execute(
            "SELECT entity_id, anchor_id, relation, t_start, confidence "
            "FROM anchors WHERE is_terminal = 1 ORDER BY t_start DESC"
        ):
            eid = row["entity_id"]
            if eid not in terminal_anchors:
                aid = row["anchor_id"]
                terminal_anchors[eid] = {
                    "anchor_id": aid,
                    "anchor": furniture_labels.get(aid) or zone_labels.get(aid) or aid,
                    "relation": row["relation"],
                    "t_start": float(row["t_start"]),
                    "confidence": float(row["confidence"]),
                }
        entities = []
        for row in con.execute(
            "SELECT id, label, state, first_seen, last_seen, zone_id, attrs "
            "FROM entities ORDER BY first_seen, label"
        ):
            eid = row["id"]
            anchor = terminal_anchors.get(eid, {})
            entities.append(
                {
                    "id": eid,
                    "label": row["label"],
                    "state": row["state"],
                    "first_seen": float(row["first_seen"]),
                    "last_seen": float(row["last_seen"]),
                    "zone": zone_labels.get(row["zone_id"], row["zone_id"] or ""),
                    "anchor": anchor.get("anchor", ""),
                    "relation": anchor.get("relation", ""),
                    "attributes": _safe_json(row["attrs"], {}),
                }
            )
        events = []
        for row in con.execute(
            "SELECT t.t_event, e.label, t.from_state, t.to_state, t.clip_ref "
            "FROM state_transitions t LEFT JOIN entities e ON e.id = t.entity_id "
            "ORDER BY t.t_event"
        ):
            events.append(
                {
                    "t": float(row["t_event"]),
                    "kind": "transition",
                    "subject": row["label"] or "",
                    "relation": f"{row['from_state']}->{row['to_state']}",
                    "object": "",
                    "clip_ref": row["clip_ref"] or "",
                }
            )
        for row in con.execute(
            "SELECT t_start, src, relation, dst FROM edges ORDER BY COALESCE(t_start, 0.0)"
        ):
            if row["t_start"] is None:
                continue
            events.append(
                {
                    "t": float(row["t_start"]),
                    "kind": "edge",
                    "subject": row["src"],
                    "relation": row["relation"],
                    "object": row["dst"],
                }
            )
        events.sort(key=lambda item: float(item.get("t") or 0.0))
        return {
            "backend": "chronicle",
            "source": str(path),
            "zones": zones,
            "entities": entities,
            "events": events,
            "evidence": _load_evidence_sidecar(path.parent),
        }
    finally:
        con.close()


def _load_vfm_db(path: Path) -> dict[str, Any]:
    from chronicle.vfm.query import load_store, stats

    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        store = load_store(con)
        zone_names = sorted(
            {
                str(item.get("zone") or "").strip()
                for item in (*store.entities, *store.events)
                if str(item.get("zone") or "").strip()
            }
        )
        evidence_rows = []
        for ev in store.evidence:
            rel = str(ev.get("rel_path") or ev.get("file") or "").strip()
            img_path = path.parent / rel if rel else None
            evidence_rows.append(
                {
                    "t": float(ev.get("t", 0.0) or 0.0),
                    "kind": str(ev.get("kind") or "vfm"),
                    "label": str(ev.get("label") or ""),
                    "file": Path(rel).name if rel else "",
                    "path": str(img_path) if img_path is not None and img_path.is_file() else "",
                }
            )
        return {
            "backend": "vfm",
            "source": str(path),
            "stats": stats(store, path),
            "zones": [{"id": f"zone:{_slug(z)}", "label": z} for z in zone_names],
            "entities": store.entities,
            "events": store.events,
            "captions": store.captions,
            "evidence": evidence_rows or _load_evidence_sidecar(path.parent),
        }
    finally:
        con.close()


def _load_spore_store(path: Path) -> dict[str, Any]:
    store_file = path / "store.json" if path.is_dir() else path
    raw = json.loads(store_file.read_text(encoding="utf-8"))
    capsules = raw.get("capsules", [])
    actions = raw.get("actions", [])
    scenes = raw.get("scenes", [])
    contexts = raw.get("contexts", [])
    entities = [
        {
            "id": str(cap.get("capsule_id", f"cap:{idx}")),
            "label": str(cap.get("label") or cap.get("capsule_id") or f"capsule-{idx}"),
            "state": "CONTACT" if cap.get("contact_count", 0) else "OBSERVED",
            "first_seen": float(cap.get("first_seen", 0.0) or 0.0),
            "last_seen": float(cap.get("last_seen", 0.0) or 0.0),
            "zone": "",
            "anchor": "",
            "views": len(cap.get("views", [])),
        }
        for idx, cap in enumerate(capsules)
    ]
    events = [
        {
            "t": float(act.get("start_time", 0.0) or 0.0),
            "kind": "action",
            "subject": str(act.get("hand_id", "hand")),
            "relation": "INTERACTED",
            "object": str(act.get("capsule_id", "")),
        }
        for act in actions
    ]
    evidence_rows: list[dict[str, Any]] = []
    for ctx in contexts:
        rel = str(ctx.get("image_path") or ctx.get("file") or "").strip()
        if not rel:
            continue
        img_path = Path(rel)
        if not img_path.is_absolute():
            img_path = store_file.parent / rel
        evidence_rows.append(
            {
                "t": float(ctx.get("timestamp", 0.0) or 0.0),
                "kind": "spore-context",
                "label": "",
                "file": img_path.name,
                "path": str(img_path) if img_path.is_file() else "",
            }
        )
    return {
        "backend": "spore",
        "source": str(store_file),
        "zones": [],
        "entities": entities,
        "events": events,
        "scenes": len(scenes),
        "contexts": len(contexts),
        "evidence": evidence_rows,
    }


def load_export_payload(
    target: str | Path,
    *,
    backend: str = "auto",
    transcript: TranscriptIndex | str | Path | None = None,
) -> dict[str, Any]:
    """Load a normalized, JSON-serializable memory payload from ``target``."""

    path = Path(target).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"memory source not found: {path}")
    kind = resolve_backend_name(path, requested=backend)
    if kind == "spore":
        payload = _load_spore_store(path)
    elif kind == "vfm":
        payload = _load_vfm_db(path)
    else:
        payload = _load_chronicle_db(path)
    payload["transcript"] = _load_transcript(path, transcript=transcript)
    return payload


def _link(label: str, *, wikilinks: bool) -> str:
    clean = label.strip()
    if not clean:
        return ""
    return f"[[{clean}]]" if wikilinks else clean


def _embed(filename: str, *, wikilinks: bool, alt: str = "evidence") -> str:
    if wikilinks:
        return f"![[assets/{filename}]]"
    return f"![{alt}](assets/{filename})"


def _copy_evidence_assets(
    evidence: list[dict[str, Any]], assets_dir: Path
) -> list[dict[str, Any]]:
    copied: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    for item in evidence:
        raw_path = str(item.get("path") or "").strip()
        if not raw_path:
            continue
        src = Path(raw_path)
        if not src.is_file():
            continue
        assets_dir.mkdir(parents=True, exist_ok=True)
        dest_name = src.name
        if dest_name in seen_names:
            dest_name = f"{len(seen_names)}_{src.name}"
        seen_names.add(dest_name)
        shutil.copy2(src, assets_dir / dest_name)
        copied.append({**item, "asset_name": dest_name})
    return copied


def write_markdown_vault(
    payload: dict[str, Any],
    out_dir: str | Path,
    *,
    wikilinks: bool = True,
    date_str: str | None = None,
) -> dict[str, Any]:
    """Write ``payload`` as Markdown notes (Obsidian-ready when ``wikilinks=True``)."""

    root = Path(out_dir).expanduser()
    entities_dir = root / "entities"
    zones_dir = root / "zones"
    daily_dir = root / "daily"
    assets_dir = root / "assets"
    entities_dir.mkdir(parents=True, exist_ok=True)
    zones_dir.mkdir(parents=True, exist_ok=True)
    daily_dir.mkdir(parents=True, exist_ok=True)

    entities = payload.get("entities", [])
    zones = payload.get("zones", [])
    events = payload.get("events", [])
    transcript = payload.get("transcript", [])
    copied_evidence = _copy_evidence_assets(payload.get("evidence", []), assets_dir)

    source_path = Path(str(payload.get("source") or ""))
    if date_str is None:
        if source_path.exists():
            date_str = datetime.fromtimestamp(source_path.stat().st_mtime).strftime("%Y-%m-%d")
        else:
            date_str = datetime.now().strftime("%Y-%m-%d")

    written: list[str] = []

    index_lines = [
        "---",
        f"backend: {payload.get('backend', 'chronicle')}",
        f"date: {date_str}",
        f"entities: {len(entities)}",
        f"zones: {len(zones)}",
        f"events: {len(events)}",
        f"transcript_segments: {len(transcript)}",
        f"evidence_assets: {len(copied_evidence)}",
        "---",
        "",
        "# Chronicle Memory Vault",
        "",
        f"- **Date:** {_link(date_str, wikilinks=wikilinks)}",
        f"- **Source:** `{payload.get('source', '')}`",
        "",
        "## Zones",
    ]
    if zones:
        for z in zones:
            label = str(z.get("label") or z.get("id") or "zone")
            index_lines.append(f"- {_link(label, wikilinks=wikilinks)}")
    else:
        index_lines.append("- _(none)_")

    index_lines.extend(["", "## Entities"])
    if entities:
        for ent in entities:
            label = str(ent.get("label") or ent.get("id") or "entity")
            state = str(ent.get("state") or "")
            anchor = str(ent.get("anchor") or "")
            zone = str(ent.get("zone") or "")
            parts = [f"- {_link(label, wikilinks=wikilinks)}"]
            if state:
                parts.append(f"(`{state}`)")
            if anchor:
                parts.append(f"on {_link(anchor, wikilinks=wikilinks)}")
            if zone:
                parts.append(f"in {_link(zone, wikilinks=wikilinks)}")
            index_lines.append(" ".join(parts))
    else:
        index_lines.append("- _(none)_")

    nav = [_link("timeline", wikilinks=wikilinks)]
    if transcript:
        nav.append(_link("transcript", wikilinks=wikilinks))
    index_lines.extend(["", f"See also: {' · '.join(nav)}"])
    index_path = root / "index.md"
    index_path.write_text("\n".join(index_lines) + "\n", encoding="utf-8")
    written.append(str(index_path))

    for idx, z in enumerate(zones):
        label = str(z.get("label") or z.get("id") or f"zone-{idx}")
        z_path = zones_dir / f"{_slug(label, f'zone-{idx}')}.md"
        zone_entities = [e for e in entities if str(e.get("zone") or "") == label]
        lines = [
            "---",
            "type: zone",
            f"label: {json.dumps(label)}",
            f"date: {date_str}",
            "---",
            "",
            f"# {label}",
            "",
            "## Entities observed here",
        ]
        if zone_entities:
            for ent in zone_entities:
                lines.append(
                    f"- {_link(str(ent.get('label') or ent.get('id')), wikilinks=wikilinks)}"
                )
        else:
            lines.append("- _(none)_")
        z_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        written.append(str(z_path))

    for idx, ent in enumerate(entities):
        label = str(ent.get("label") or ent.get("id") or f"entity-{idx}")
        e_path = entities_dir / f"{_slug(label, f'entity-{idx}')}.md"
        lines = [
            "---",
            "type: entity",
            f"id: {json.dumps(str(ent.get('id', '')))}",
            f"label: {json.dumps(label)}",
            f"state: {json.dumps(str(ent.get('state', '')))}",
            f"first_seen: {float(ent.get('first_seen', 0.0) or 0.0):.3f}",
            f"last_seen: {float(ent.get('last_seen', 0.0) or 0.0):.3f}",
            f"date: {date_str}",
            "---",
            "",
            f"# {label}",
            "",
            f"- **Date:** {_link(date_str, wikilinks=wikilinks)}",
            f"- **State:** `{ent.get('state', '')}`",
            f"- **First seen:** `t={float(ent.get('first_seen', 0.0) or 0.0):.2f}s`",
            f"- **Last seen:** `t={float(ent.get('last_seen', 0.0) or 0.0):.2f}s`",
        ]
        if ent.get("zone"):
            lines.append(f"- **Zone:** {_link(str(ent['zone']), wikilinks=wikilinks)}")
        if ent.get("anchor"):
            lines.append(f"- **Anchor:** {_link(str(ent['anchor']), wikilinks=wikilinks)}")
        matched_assets = [
            ev
            for ev in copied_evidence
            if label.lower() in str(ev.get("label") or "").lower()
        ][:2]
        if matched_assets:
            lines.extend(["", "## Evidence"])
            for ev in matched_assets:
                lines.append(f"- `t={float(ev['t']):.2f}s` ({ev['kind']})")
                lines.append(f"  {_embed(ev['asset_name'], wikilinks=wikilinks, alt=label)}")
        e_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        written.append(str(e_path))

    tl_lines = [
        "---",
        "type: timeline",
        f"date: {date_str}",
        f"events: {len(events)}",
        "---",
        "",
        "# Timeline",
        "",
    ]
    for ev in events:
        t_val = float(ev.get("t", 0.0) or 0.0)
        subj = str(ev.get("subject") or "")
        rel = str(ev.get("relation") or "")
        obj = str(ev.get("object") or "")
        subj_fmt = _link(subj, wikilinks=wikilinks) if subj else "scene"
        obj_fmt = f" → {_link(obj, wikilinks=wikilinks)}" if obj else ""
        tl_lines.append(f"- `t={t_val:.2f}s` **{rel}** {subj_fmt}{obj_fmt}")
    if copied_evidence:
        tl_lines.extend(["", "## Keyframes"])
        for ev in copied_evidence[:8]:
            tl_lines.append(f"- `t={float(ev['t']):.2f}s` {ev.get('label') or ev['kind']}")
            tl_lines.append(f"  {_embed(ev['asset_name'], wikilinks=wikilinks)}")
    tl_path = root / "timeline.md"
    tl_path.write_text("\n".join(tl_lines) + "\n", encoding="utf-8")
    written.append(str(tl_path))

    if transcript:
        tr_lines = [
            "---",
            "type: transcript",
            f"date: {date_str}",
            f"segments: {len(transcript)}",
            "---",
            "",
            "# Spoken Transcript",
            "",
        ]
        for seg in transcript:
            tr_lines.append(
                f"- `t={float(seg['start']):.2f}s–{float(seg['end']):.2f}s` {seg['text']}"
            )
        tr_path = root / "transcript.md"
        tr_path.write_text("\n".join(tr_lines) + "\n", encoding="utf-8")
        written.append(str(tr_path))

    daily_lines = [
        "---",
        "type: daily-memory",
        f"date: {date_str}",
        "---",
        "",
        f"# {date_str} — Episodic Memory",
        "",
        f"Vault index: {_link('index', wikilinks=wikilinks)} · {_link('timeline', wikilinks=wikilinks)}",
        "",
        "## Objects & Locations",
    ]
    if entities:
        for ent in entities:
            label = str(ent.get("label") or ent.get("id") or "entity")
            anchor = str(ent.get("anchor") or "")
            loc = f" (on {_link(anchor, wikilinks=wikilinks)})" if anchor else ""
            daily_lines.append(f"- {_link(label, wikilinks=wikilinks)}{loc}")
    else:
        daily_lines.append("- _(none)_")
    if transcript:
        daily_lines.extend(["", "## Spoken Notes"])
        for seg in transcript[:10]:
            daily_lines.append(f"- `t={float(seg['start']):.2f}s` \"{seg['text']}\"")
    daily_path = daily_dir / f"{date_str}.md"
    daily_path.write_text("\n".join(daily_lines) + "\n", encoding="utf-8")
    written.append(str(daily_path))

    return {
        "out_dir": str(root),
        "files": len(written),
        "index": str(index_path),
        "daily": str(daily_path),
        "assets": len(copied_evidence),
        "transcript_segments": len(transcript),
    }


__all__ = ["load_export_payload", "write_markdown_vault"]
