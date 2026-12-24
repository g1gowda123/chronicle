#!/usr/bin/env python3
"""Ego4D-NLQ episodic retrieval & VLM temporal grounding benchmark for SPORE."""

from __future__ import annotations

import argparse
import gc
import json
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chronicle.perception.capsules import CapsuleStore  # noqa: E402
from chronicle.perception.config import PerceptionConfig  # noqa: E402
from chronicle.perception.embedder import build_embedder  # noqa: E402
from chronicle.perception.hands import build_hands  # noqa: E402
from chronicle.perception.spore import (  # noqa: E402
    SporeConfig,
    SporePerceiver,
    SporeQueryEngine,
    _resize_max_width,
)
from scripts.spore_vlm_pareto import FramePayload, OllamaVLM  # noqa: E402

_TIME_RE = re.compile(r"(\d+(?:\.\d+)?)")
_TILE_RE = re.compile(r"(?:#|\bframe\s+)(\d+)\b", re.IGNORECASE)


@dataclass(slots=True)
class NLQQuery:
    clip_uid: str
    query_id: str
    query: str
    gt_start_s: float
    gt_end_s: float
    template: str = ""


def load_nlq_queries(
    annotations_path: Path, *, max_queries: int | None = None
) -> dict[str, list[NLQQuery]]:
    """Parse Ego4D nlq_val.json grouped by clip_uid."""
    raw = json.loads(annotations_path.read_text(encoding="utf-8"))
    by_clip: dict[str, list[NLQQuery]] = {}
    count = 0
    for video in raw.get("videos", []):
        for clip in video.get("clips", []):
            clip_uid = str(clip.get("clip_uid", ""))
            for ann_idx, ann in enumerate(clip.get("annotations", [])):
                for q_idx, item in enumerate(ann.get("language_queries", [])):
                    if max_queries is not None and count >= max_queries:
                        return by_clip
                    q_text = str(item.get("query") or "").strip()
                    if not q_text:
                        continue
                    s_t = float(item.get("clip_start_sec", 0.0))
                    e_t = float(item.get("clip_end_sec", s_t))
                    by_clip.setdefault(clip_uid, []).append(
                        NLQQuery(
                            clip_uid=clip_uid,
                            query_id=f"{ann_idx}:{q_idx}",
                            query=q_text,
                            gt_start_s=min(s_t, e_t),
                            gt_end_s=max(s_t, e_t),
                            template=str(item.get("template") or ""),
                        )
                    )
                    count += 1
    return by_clip


def temporal_iou(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    inter = max(0.0, min(a_end, b_end) - max(a_start, b_start))
    union = max(1e-6, max(a_end, b_end) - min(a_start, b_start))
    return inter / union


def score_nlq_retrieval(
    timestamps: list[float],
    gt_start_s: float,
    gt_end_s: float,
    *,
    half_window_s: float = 2.0,
    tol_s: float = 1.5,
) -> dict[str, Any]:
    """Score top-k retrieved context timestamps against an NLQ interval."""
    if not timestamps:
        return {
            "any_hit": False,
            "r1_hit": False,
            "r1_tiou": 0.0,
            "rk_tiou": 0.0,
            "r1_iou_03": False,
            "rk_iou_03": False,
            "best_dt_s": None,
        }
    any_hit = any((gt_start_s - tol_s) <= t <= (gt_end_s + tol_s) for t in timestamps)
    r1_t = float(timestamps[0])
    r1_hit = (gt_start_s - tol_s) <= r1_t <= (gt_end_s + tol_s)
    r1_tiou = temporal_iou(r1_t - half_window_s, r1_t + half_window_s, gt_start_s, gt_end_s)
    rk_tiou = max(
        temporal_iou(t - half_window_s, t + half_window_s, gt_start_s, gt_end_s)
        for t in timestamps
    )
    mid_gt = 0.5 * (gt_start_s + gt_end_s)
    best_dt = min(
        0.0 if gt_start_s <= t <= gt_end_s else min(abs(t - gt_start_s), abs(t - gt_end_s), abs(t - mid_gt))
        for t in timestamps
    )
    return {
        "any_hit": bool(any_hit),
        "r1_hit": bool(r1_hit),
        "r1_tiou": round(float(r1_tiou), 4),
        "rk_tiou": round(float(rk_tiou), 4),
        "r1_iou_03": bool(r1_tiou >= 0.3),
        "rk_iou_03": bool(rk_tiou >= 0.3),
        "best_dt_s": round(float(best_dt), 3),
    }


def _uniform_timestamps(store: CapsuleStore, top_k: int) -> list[tuple[float, bytes]]:
    ctxs = [c for c in store.contexts if c.image_jpeg]
    if not ctxs or top_k <= 0:
        return []
    n = len(ctxs)
    idxs: list[int] = []
    for i in range(min(top_k, n)):
        pos = int(round(i * (n - 1) / max(1, min(top_k, n) - 1)))
        if pos not in idxs:
            idxs.append(pos)
    return [(float(ctxs[idx].timestamp), ctxs[idx].image_jpeg) for idx in idxs]


def _raw_uniform_timestamps(
    clip_path: Path,
    top_k: int,
    *,
    context_max_width: int = 640,
    jpeg_quality: int = 82,
) -> list[tuple[float, bytes]]:
    """Sample ``top_k`` midpoint-uniform frames directly from video at equal JPEG resolution."""
    if top_k <= 0 or not clip_path.exists():
        return []
    cap = cv2.VideoCapture(str(clip_path))
    if not cap.isOpened():
        return []
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if fps <= 0:
            fps = 30.0
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if n_frames <= 0:
            return []
        dur = n_frames / fps
        out: list[tuple[float, bytes]] = []
        seen: set[int] = set()
        for i in range(top_k):
            ts = ((i + 0.5) / top_k) * dur
            fidx = min(n_frames - 1, max(0, int(round(ts * fps))))
            if fidx in seen:
                continue
            seen.add(fidx)
            cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            resized, _ = _resize_max_width(frame, context_max_width)
            ok_jpg, buf = cv2.imencode(
                ".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)]
            )
            if ok_jpg:
                out.append((float(fidx / fps), buf.tobytes()))
        return out
    finally:
        cap.release()


def _parse_vlm_timestamp(reply: str, candidate_times: list[float]) -> float | None:
    low = reply.strip().lower()
    if not candidate_times or "not enough evidence" in low or low in {"none", "none.", "n/a"}:
        return None
    # Explicit tile index (#1..#k or Frame 1..k) takes priority over numeric distance to timestamps
    tile_match = _TILE_RE.search(reply)
    if tile_match is not None:
        tile_idx = int(tile_match.group(1))
        if 1 <= tile_idx <= len(candidate_times):
            return candidate_times[tile_idx - 1]
    cleaned = _TILE_RE.sub(" ", reply)
    nums = [float(m) for m in _TIME_RE.findall(cleaned)]
    if not nums:
        return None
    # Snap to nearest candidate frame timestamp if multiple numbers appear
    for val in nums:
        if any(abs(val - ct) <= 2.0 for ct in candidate_times):
            return min(candidate_times, key=lambda ct: abs(ct - val))
    idx_cand = int(round(nums[0]))
    if 1 <= idx_cand <= len(candidate_times):
        return candidate_times[idx_cand - 1]
    return min(candidate_times, key=lambda ct: abs(ct - nums[0]))


def _parse_vlm_span(
    reply: str, candidate_times: list[float]
) -> tuple[float | None, float | None, float | None]:
    """Return ``(mid_t, start_t, end_t)`` from a VLM reply, snapping to candidates when needed."""
    pred_t = _parse_vlm_timestamp(reply, candidate_times)
    if pred_t is None:
        return None, None, None
    # Check if VLM supplied an explicit [t_start, t_end] range around candidate timestamps
    max_t = max(candidate_times) + 15.0
    cleaned = _TILE_RE.sub(" ", reply)
    times = [
        float(m)
        for m in _TIME_RE.findall(cleaned)
        if 0.0 <= float(m) <= max_t
        and any(abs(float(m) - ct) <= 15.0 for ct in candidate_times)
    ]
    if len(times) >= 2 and 0.5 <= abs(times[1] - times[0]) <= 60.0:
        a, b = min(times[0], times[1]), max(times[0], times[1])
        return 0.5 * (a + b), a, b
    return pred_t, max(0.0, pred_t - 2.0), pred_t + 2.0


def evaluate_nlq(
    *,
    by_clip: dict[str, list[NLQQuery]],
    clips_dir: Path,
    store_dir: Path,
    top_k: int = 5,
    with_vlm: bool = False,
    vlm_model: str = "qwen2.5vl:3b",
    vlm_tile_width: int = 256,
    vlm_tile_height: int = 192,
    embedder_backend: str | None = None,
) -> dict[str, Any]:
    perception = PerceptionConfig()
    if embedder_backend is not None:
        perception.embedder.backend = embedder_backend
        perception.hands.backend = "color"
    embedder = build_embedder(perception)
    cfg = SporeConfig()

    rows: list[dict[str, Any]] = []
    vlm_jobs: list[tuple[int, str, list[FramePayload], NLQQuery]] = []
    for clip_uid, queries in by_clip.items():
        clip_path = clips_dir / f"{clip_uid}.mp4"
        if not clip_path.exists():
            continue
        store_path = store_dir / f"{clip_uid}_store/store.json"
        meta_path = store_dir / f"{clip_uid}_store/eval_meta.json"
        if store_path.exists():
            store = CapsuleStore.load(store_path)
            ingest_s = (
                float(json.loads(meta_path.read_text(encoding="utf-8")).get("ingest_s", 0.0))
                if meta_path.exists()
                else 0.0
            )
        else:
            hands = build_hands(perception, source_name=str(clip_path))
            perceiver = SporePerceiver(cfg, perception, embedder=embedder, hands=hands)
            t0 = time.perf_counter()
            store = perceiver.ingest(str(clip_path))
            ingest_s = time.perf_counter() - t0
            hands.close()
            store_path.parent.mkdir(parents=True, exist_ok=True)
            store.save(store_path, split=True, include_view_images=False, include_scene_images=False)
            meta_path.write_text(json.dumps({"ingest_s": round(ingest_s, 3)}, indent=2), encoding="utf-8")

        engine = SporeQueryEngine(store, cfg, perception, embedder=embedder)
        raw_unif = _raw_uniform_timestamps(
            clip_path,
            top_k,
            context_max_width=cfg.max_width,
            jpeg_quality=cfg.context_quality,
        )
        store_unif = _uniform_timestamps(store, top_k)
        ru_times = [t for t, _ in raw_unif]
        ru_kb = sum(len(b) for _, b in raw_unif) / 1024.0
        su_times = [t for t, _ in store_unif]
        su_kb = sum(len(b) for _, b in store_unif) / 1024.0

        print(
            f"[nlq] clip={clip_uid} queries={len(queries)} ingest={ingest_s:.1f}s "
            f"contexts={len(store.contexts)} capsules={len(store.capsules)}",
            flush=True,
        )
        try:
            for q in queries:
                t_s0 = time.perf_counter()
                sp_ctxs = engine.retrieve_contexts(q.query, top_k=top_k, chronological=False)
                sp_dt = time.perf_counter() - t_s0
                sp_times = [float(item.context.timestamp) for item in sp_ctxs]
                sp_kb = sum(item.evidence_bytes for item in sp_ctxs) / 1024.0
                sp_scores = score_nlq_retrieval(sp_times, q.gt_start_s, q.gt_end_s)
                ru_scores = score_nlq_retrieval(ru_times, q.gt_start_s, q.gt_end_s)
                su_scores = score_nlq_retrieval(su_times, q.gt_start_s, q.gt_end_s)

                row_idx = len(rows)
                row: dict[str, Any] = {
                    "clip_uid": clip_uid,
                    "query_id": q.query_id,
                    "query": q.query,
                    "gt_window": [round(q.gt_start_s, 2), round(q.gt_end_s, 2)],
                    "ingest_s": round(ingest_s, 2),
                    "spore_retrieval_s": round(sp_dt, 4),
                    "spore_kb": round(sp_kb, 2),
                    "uniform_kb": round(ru_kb, 2),
                    "store_uniform_kb": round(su_kb, 2),
                    "spore": sp_scores,
                    "uniform": ru_scores,
                    "store_uniform": su_scores,
                }
                rows.append(row)
                if with_vlm:
                    sp_payloads = [
                        FramePayload(
                            timestamp=float(it.context.timestamp),
                            jpeg_bytes=it.context.image_jpeg,
                        )
                        for it in sorted(sp_ctxs, key=lambda x: x.context.timestamp)
                    ]
                    ru_payloads = [FramePayload(timestamp=t, jpeg_bytes=b) for t, b in raw_unif]
                    vlm_jobs.append((row_idx, "spore_vlm", sp_payloads, q))
                    vlm_jobs.append((row_idx, "uniform_vlm", ru_payloads, q))
        finally:
            engine.close()

    embedder.close()
    del embedder
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass

    if with_vlm and vlm_jobs:
        vlm = OllamaVLM(
            model=vlm_model,
            tile_width=vlm_tile_width,
            tile_height=vlm_tile_height,
        )
        total_jobs = len(vlm_jobs)
        for job_idx, (row_idx, tag, payloads, q) in enumerate(vlm_jobs, 1):
            prompt = (
                f"Which frame timestamp (in seconds, e.g. t=42.1s, or time range t=40.0-45.0s) "
                f"best answers: {q.query}"
            )
            ans_text, vlm_dt = vlm.answer(prompt, payloads)
            pred_t, pred_s, pred_e = _parse_vlm_span(ans_text, [p.timestamp for p in payloads])
            hit = pred_t is not None and (q.gt_start_s - 1.5) <= pred_t <= (q.gt_end_s + 1.5)
            tiou = (
                temporal_iou(pred_s, pred_e, q.gt_start_s, q.gt_end_s)
                if pred_s is not None and pred_e is not None
                else 0.0
            )
            rows[row_idx][tag] = {
                "reply": ans_text,
                "pred_t": round(pred_t, 2) if pred_t is not None else None,
                "pred_span": [round(pred_s, 2), round(pred_e, 2)] if pred_s is not None and pred_e is not None else None,
                "hit": bool(hit),
                "tiou": round(tiou, 4),
                "iou_03": bool(tiou >= 0.3),
                "iou_05": bool(tiou >= 0.5),
                "elapsed_s": round(vlm_dt, 3),
            }
            if job_idx % 40 == 0 or job_idx == total_jobs:
                print(f"[nlq-vlm] progress={job_idx}/{total_jobs}", flush=True)

    n = max(1, len(rows))
    summary: dict[str, Any] = {
        "queries": len(rows),
        "top_k": top_k,
        "spore_any_hit": round(sum(1 for r in rows if r["spore"]["any_hit"]) / n, 4),
        "spore_r1_hit": round(sum(1 for r in rows if r["spore"]["r1_hit"]) / n, 4),
        "spore_rk_iou_03": round(sum(1 for r in rows if r["spore"]["rk_iou_03"]) / n, 4),
        "spore_mean_kb": round(sum(r["spore_kb"] for r in rows) / n, 2),
        "spore_mean_retrieval_s": round(sum(r["spore_retrieval_s"] for r in rows) / n, 4),
        "uniform_any_hit": round(sum(1 for r in rows if r["uniform"]["any_hit"]) / n, 4),
        "uniform_r1_hit": round(sum(1 for r in rows if r["uniform"]["r1_hit"]) / n, 4),
        "uniform_rk_iou_03": round(sum(1 for r in rows if r["uniform"]["rk_iou_03"]) / n, 4),
        "uniform_mean_kb": round(sum(r["uniform_kb"] for r in rows) / n, 2),
        "store_uniform_any_hit": round(sum(1 for r in rows if r["store_uniform"]["any_hit"]) / n, 4),
        "store_uniform_r1_hit": round(sum(1 for r in rows if r["store_uniform"]["r1_hit"]) / n, 4),
        "results": rows,
    }
    if with_vlm:
        for tag in ("spore_vlm", "uniform_vlm"):
            summary[f"{tag}_hit"] = round(sum(1 for r in rows if r[tag]["hit"]) / n, 4)
            summary[f"{tag}_iou_03"] = round(sum(1 for r in rows if r[tag]["iou_03"]) / n, 4)
            summary[f"{tag}_iou_05"] = round(sum(1 for r in rows if r[tag]["iou_05"]) / n, 4)
            summary[f"{tag}_lat_s"] = round(sum(r[tag]["elapsed_s"] for r in rows) / n, 3)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--clips-dir", type=Path, required=True)
    parser.add_argument("--store-dir", type=Path, default=Path("runs/nlq/stores"))
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--max-queries", type=int, default=None)
    parser.add_argument("--with-vlm", action="store_true")
    parser.add_argument("--vlm-model", type=str, default="qwen2.5vl:3b")
    parser.add_argument("--vlm-tile-width", type=int, default=256)
    parser.add_argument("--vlm-tile-height", type=int, default=192)
    parser.add_argument("--out", type=Path, default=Path("runs/nlq/report.json"))
    args = parser.parse_args()

    by_clip = load_nlq_queries(args.annotations, max_queries=args.max_queries)
    report = evaluate_nlq(
        by_clip=by_clip,
        clips_dir=args.clips_dir,
        store_dir=args.store_dir,
        top_k=args.top_k,
        with_vlm=args.with_vlm,
        vlm_model=args.vlm_model,
        vlm_tile_width=args.vlm_tile_width,
        vlm_tile_height=args.vlm_tile_height,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"[nlq] queries={report['queries']} k={args.top_k} "
        f"spore_any_hit={report['spore_any_hit']:.3f} uniform_any_hit={report['uniform_any_hit']:.3f} "
        f"spore_r1={report['spore_r1_hit']:.3f} uniform_r1={report['uniform_r1_hit']:.3f}",
        flush=True,
    )
    if args.with_vlm and report["queries"] > 0:
        print(
            f"[nlq-vlm] spore_hit={report['spore_vlm_hit']:.3f} unif_hit={report['uniform_vlm_hit']:.3f} "
            f"spore_iou03={report['spore_vlm_iou_03']:.3f} unif_iou03={report['uniform_vlm_iou_03']:.3f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
