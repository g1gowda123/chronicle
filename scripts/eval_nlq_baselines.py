#!/usr/bin/env python3
"""Equal-budget OpenCLIP, AKS, and component ablations for Ego4D-NLQ."""

from __future__ import annotations

import argparse
import gc
import heapq
import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chronicle.perception.capsules import CapsuleStore  # noqa: E402
from chronicle.perception.config import PerceptionConfig  # noqa: E402
from chronicle.perception.embedder import build_embedder  # noqa: E402
from chronicle.perception.spore import (  # noqa: E402
    SporeConfig,
    SporeQueryEngine,
    _resize_max_width,
)
from chronicle.perception.spore_parsing import extract_terms  # noqa: E402
from scripts.eval_nlq import (  # noqa: E402
    NLQQuery,
    _uniform_timestamps,
    load_nlq_queries,
    score_nlq_retrieval,
)


def _norm_vec(v: np.ndarray) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float32).reshape(-1)
    nrm = float(np.linalg.norm(arr))
    return arr / nrm if nrm > 1e-8 else arr


def _aks_meanstd(
    dic_scores: list[dict[str, Any]],
    n: int,
    fns: list[list[int]],
    t1: float,
    t2: float,
    all_depth: int,
) -> tuple[list[dict[str, Any]], list[list[int]]]:
    """Exact recursive judge-and-split from Tang et al. (AKS, CVPR 2025)."""
    split_scores: list[dict[str, Any]] = []
    split_fn: list[list[int]] = []
    no_split_scores: list[dict[str, Any]] = []
    no_split_fn: list[list[int]] = []
    for dic_score, fn in zip(dic_scores, fns, strict=True):
        score = dic_score["score"]
        depth = dic_score["depth"]
        mean = float(np.mean(score))
        std = float(np.std(score))
        top_n = heapq.nlargest(min(n, len(score)), range(len(score)), score.__getitem__)
        top_score = [score[t] for t in top_n]
        mean_diff = float(np.mean(top_score)) - mean
        if mean_diff > t1 and std > t2:
            no_split_scores.append(dic_score)
            no_split_fn.append(fn)
        elif depth < all_depth and len(score) >= 2:
            mid = len(score) // 2
            split_scores.append({"score": score[:mid], "depth": depth + 1})
            split_scores.append({"score": score[mid:], "depth": depth + 1})
            split_fn.append(fn[:mid])
            split_fn.append(fn[mid:])
        else:
            no_split_scores.append(dic_score)
            no_split_fn.append(fn)
    if split_scores:
        sub_s, sub_f = _aks_meanstd(split_scores, n, split_fn, t1, t2, all_depth)
    else:
        sub_s, sub_f = [], []
    return no_split_scores + sub_s, no_split_fn + sub_f


def aks_select_indices(
    scores: np.ndarray,
    top_k: int,
    *,
    t1: float = 0.8,
    t2: float = -100.0,
    all_depth: int = 5,
) -> list[int]:
    """Select ``top_k`` frame indices via AKS (CVPR 2025), ordered by score descending.

    Follows ``ncTimTang/AKS`` ``frame_select.py`` min-max normalization + ``meanstd``
    recursive split, and backfills from highest-scoring remaining frames when
    ``int(k / 2**depth)`` yields fewer than ``k`` frames at small ``k`` (e.g. ``k=5``).
    """
    n_frames = len(scores)
    if n_frames == 0 or top_k <= 0:
        return []
    if n_frames <= top_k:
        return sorted(range(n_frames), key=lambda i: float(scores[i]), reverse=True)
    s_min = float(np.min(scores))
    s_max = float(np.max(scores))
    if s_max - s_min > 1e-12:
        norm = ((scores - s_min) / (s_max - s_min)).tolist()
    else:
        norm = [0.0] * n_frames
    fn = list(range(n_frames))
    # Cap recursion depth so leaf segments receive >= 1 frame (int(k / 2**depth) >= 1);
    # at k=64 this equals AKS's default all_depth=5, while preventing empty leaves at small k.
    eff_depth = min(all_depth, max(0, int(np.floor(np.log2(max(1, top_k))))))
    segs, seg_fns = _aks_meanstd(
        [{"score": norm, "depth": 0}], top_k, [fn], t1, t2, eff_depth
    )
    chosen: list[int] = []
    seen: set[int] = set()
    for seg, sfn in zip(segs, seg_fns, strict=True):
        f_num = int(top_k / (2 ** seg["depth"]))
        if f_num <= 0:
            continue
        topk = heapq.nlargest(min(f_num, len(seg["score"])), range(len(seg["score"])), seg["score"].__getitem__)
        for pos in topk:
            idx = sfn[pos]
            if idx not in seen:
                chosen.append(idx)
                seen.add(idx)
    if len(chosen) > top_k:
        chosen.sort(key=lambda i: float(scores[i]), reverse=True)
        chosen = chosen[:top_k]
    elif len(chosen) < top_k:
        ranked = sorted(range(n_frames), key=lambda i: float(scores[i]), reverse=True)
        for idx in ranked:
            if idx not in seen:
                chosen.append(idx)
                seen.add(idx)
                if len(chosen) >= top_k:
                    break
    chosen.sort(key=lambda i: float(scores[i]), reverse=True)
    return chosen


def nms_select_indices(
    scores: np.ndarray,
    timestamps: list[float] | np.ndarray,
    top_k: int,
    *,
    min_gap_s: float = 0.75,
) -> list[int]:
    """Select ``top_k`` indices by descending score with temporal episode NMS + backfill."""
    n = len(scores)
    if n == 0 or top_k <= 0:
        return []
    ranked = sorted(range(n), key=lambda i: float(scores[i]), reverse=True)
    chosen: list[int] = []
    seen: set[int] = set()
    for idx in ranked:
        ts = float(timestamps[idx])
        if all(abs(ts - float(timestamps[p])) >= min_gap_s for p in chosen):
            chosen.append(idx)
            seen.add(idx)
            if len(chosen) >= top_k:
                break
    if len(chosen) < top_k:
        for idx in ranked:
            if idx not in seen:
                chosen.append(idx)
                seen.add(idx)
                if len(chosen) >= top_k:
                    break
    return chosen


def extract_uniform_frames(
    clip_path: Path,
    n_budget: int,
    *,
    max_width: int = 640,
    jpeg_quality: int = 82,
) -> tuple[list[float], list[bytes], list[np.ndarray]]:
    """Decode ``n_budget`` uniformly spaced frames via sequential ``cap.grab()`` at equal JPEG q82."""
    if n_budget <= 0 or not clip_path.exists():
        return [], [], []
    cap = cv2.VideoCapture(str(clip_path))
    if not cap.isOpened():
        return [], [], []
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if fps <= 0:
            fps = 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total_frames <= 0:
            return [], [], []
        targets = sorted(
            {
                int(round(i * (total_frames - 1) / max(1, n_budget - 1)))
                for i in range(min(n_budget, total_frames))
            }
        )
        target_set = set(targets)
        max_target = targets[-1]
        timestamps: list[float] = []
        jpegs: list[bytes] = []
        bgrs: list[np.ndarray] = []
        fidx = 0
        while fidx <= max_target:
            if fidx in target_set:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                resized, _ = _resize_max_width(frame, max_width)
                ok_jpg, buf = cv2.imencode(
                    ".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)]
                )
                if ok_jpg:
                    raw = buf.tobytes()
                    dec = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                    if dec is not None:
                        timestamps.append(float(fidx / fps))
                        jpegs.append(raw)
                        bgrs.append(dec)
            else:
                if not cap.grab():
                    break
            fidx += 1
        return timestamps, jpegs, bgrs
    finally:
        cap.release()


def _z_norm(arr: np.ndarray, floor: float) -> np.ndarray:
    return (arr - float(arr.mean())) / max(floor, float(arr.std()))


def _score_store_ablation(
    *,
    store: CapsuleStore,
    q_text: str,
    q_vec: np.ndarray | None,
    term_vecs: list[np.ndarray],
    top_k: int,
    use_scenes: bool,
    use_capsules: bool,
    min_gap_s: float = 0.75,
) -> list[float]:
    """Run ``v3`` dual-channel z-fusion (or single-channel ablation) over ``store``."""
    elig_ctxs = [ctx for ctx in store.contexts if ctx.image_jpeg]
    if not elig_ctxs or top_k <= 0:
        return []
    span = (elig_ctxs[-1].timestamp - elig_ctxs[0].timestamp) if len(elig_ctxs) >= 2 else 0.0
    eff_gap = max(min_gap_s, min(6.0, span / (max(1, top_k) * 14.0))) if top_k >= 3 else min_gap_s
    ctx_by_fidx = {ctx.frame_index: ctx for ctx in elig_ctxs}
    scores: dict[int, float] = {}
    ctx_map: dict[int, Any] = {}

    def _add(ctx: Any, delta: float) -> None:
        if ctx is None or not ctx.image_jpeg:
            return
        ctx_map[ctx.frame_index] = ctx
        scores[ctx.frame_index] = scores.get(ctx.frame_index, 0.0) + float(delta)

    if use_scenes:
        sc_pairs = [
            (s, c)
            for s in store.scenes
            if s.embedding is not None
            and (c := store.context_at(s.timestamp, max_gap=SporeConfig().context_max_gap)) is not None
            and c.image_jpeg
        ]
        if sc_pairs and (q_vec is not None or term_vecs):
            sc_mat = np.stack([_norm_vec(s.embedding) for s, _ in sc_pairs])
            if q_vec is not None:
                sims = sc_mat @ _norm_vec(q_vec)
                zq = _z_norm(sims, 0.012)
                for idx, (_, ctx) in enumerate(sc_pairs):
                    _add(ctx, float(zq[idx]))
            if term_vecs:
                t_mat = np.stack([_norm_vec(tv) for tv in term_vecs])
                tsims = sc_mat @ t_mat.T
                tz = (tsims - tsims.mean(axis=0, keepdims=True)) / np.maximum(
                    0.012, tsims.std(axis=0, keepdims=True)
                )
                tbest = tz.max(axis=1)
                for idx, (_, ctx) in enumerate(sc_pairs):
                    _add(ctx, 0.45 * float(tbest[idx]))

    if use_capsules:
        cap_items = [
            v
            for cap in store.capsules.values()
            for v in cap.best_views
            if v.embedding is not None
        ]
        if cap_items and (q_vec is not None or term_vecs):
            v_mat = np.stack([_norm_vec(v.embedding) for v in cap_items])
            acc_z = np.zeros(len(cap_items), dtype=np.float32)
            if q_vec is not None:
                qs_ = v_mat @ _norm_vec(q_vec)
                acc_z += 0.85 * _z_norm(qs_, 0.015)
            if term_vecs:
                t_mat = np.stack([_norm_vec(tv) for tv in term_vecs])
                ts_ = v_mat @ t_mat.T
                tz_ = (ts_ - ts_.mean(axis=0, keepdims=True)) / np.maximum(
                    0.015, ts_.std(axis=0, keepdims=True)
                )
                acc_z += 0.65 * tz_.max(axis=1)
            for idx, v in enumerate(cap_items):
                ctx = store.context_at(v.timestamp, max_gap=SporeConfig().context_max_gap)
                if ctx is not None and ctx.frame_index in ctx_by_fidx:
                    _add(ctx, 0.55 * float(acc_z[idx]))

    if not scores:
        return [t for t, _ in _uniform_timestamps(store, top_k)]

    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    chosen: list[int] = []
    seen: set[int] = set()
    for fidx, _ in ranked:
        ts = ctx_map[fidx].timestamp
        if all(abs(ts - ctx_map[p].timestamp) >= eff_gap for p in chosen):
            chosen.append(fidx)
            seen.add(fidx)
            if len(chosen) >= top_k:
                break
    if len(chosen) < top_k:
        for fidx, _ in ranked:
            if fidx not in seen:
                chosen.append(fidx)
                seen.add(fidx)
                if len(chosen) >= top_k:
                    break
    return [float(ctx_map[fidx].timestamp) for fidx in chosen]


def cluster_bootstrap_delta(
    rows: list[dict[str, Any]],
    method_a: str,
    method_b: str,
    metric: str,
    *,
    B: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Clip-cluster paired bootstrap 95% CI comparing ``method_a - method_b``."""
    by_clip: dict[str, list[tuple[float, float]]] = {}
    for row in rows:
        va = float(row["methods"][method_a][metric])
        vb = float(row["methods"][method_b][metric])
        by_clip.setdefault(row["clip_uid"], []).append((va, vb))
    clips = sorted(by_clip.keys())
    n_clips = len(clips)
    clip_arrs = [np.array(by_clip[c], dtype=np.float64) for c in clips]
    all_a = np.concatenate([a[:, 0] for a in clip_arrs])
    all_b = np.concatenate([a[:, 1] for a in clip_arrs])
    obs_a = float(all_a.mean())
    obs_b = float(all_b.mean())
    obs_d = obs_a - obs_b
    disc_ab = int(np.sum(all_a > all_b))
    disc_ba = int(np.sum(all_b > all_a))

    rng = np.random.default_rng(seed)
    deltas = np.empty(B, dtype=np.float64)
    for b in range(B):
        idx = rng.integers(0, n_clips, size=n_clips)
        sa = np.concatenate([clip_arrs[i][:, 0] for i in idx])
        sb = np.concatenate([clip_arrs[i][:, 1] for i in idx])
        deltas[b] = float(sa.mean() - sb.mean())
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return {
        "a": round(obs_a, 4),
        "b": round(obs_b, 4),
        "delta": round(obs_d, 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "disc": f"{disc_ab}/{disc_ba}",
    }


def _embed_bgr_batch(embedder: Any, bgrs: list[np.ndarray], batch_size: int = 64) -> np.ndarray:
    if not bgrs:
        return np.zeros((0, 512), dtype=np.float32)
    chunks = []
    embed_arrays = getattr(embedder, "_embed_arrays", None)
    for i in range(0, len(bgrs), batch_size):
        sub = bgrs[i : i + batch_size]
        if callable(embed_arrays):
            chunks.append(embed_arrays(sub))
        else:
            chunks.append(np.stack([embedder.embed_image(img) for img in sub]))
    return np.vstack(chunks).astype(np.float32)


def evaluate_baselines(
    *,
    by_clip: dict[str, list[NLQQuery]],
    clips_dir: Path,
    store_dir: Path,
    ks: tuple[int, ...] = (1, 2, 4, 5, 8, 12, 16),
    primary_k: int = 5,
    embedder_backend: str | None = None,
) -> dict[str, Any]:
    perception = PerceptionConfig()
    if embedder_backend is not None:
        perception.embedder.backend = embedder_backend
        perception.hands.backend = "color"
    embedder = build_embedder(perception)
    cfg = SporeConfig()

    method_names = [
        "raw_uniform",
        "store_uniform",
        "unif_clip_raw",
        "unif_clip_nms",
        "unif_clip_znms",
        "unif_clip_aks",
        "spore_scene_only",
        "spore_capsule_only",
        "spore_v3",
    ]
    rows_by_k: dict[int, list[dict[str, Any]]] = {k: [] for k in ks}
    latencies: dict[str, list[float]] = {m: [] for m in method_names}

    try:
        for clip_idx, (clip_uid, queries) in enumerate(by_clip.items(), 1):
            clip_path = clips_dir / f"{clip_uid}.mp4"
            store_path = store_dir / f"{clip_uid}_store/store.json"
            if not clip_path.exists() or not store_path.exists():
                continue
            store = CapsuleStore.load(store_path)
            engine = SporeQueryEngine(store, cfg, perception, embedder=embedder)

            n_budget = max(1, len([c for c in store.contexts if c.image_jpeg]))
            t_dec0 = time.perf_counter()
            u_times, _u_jpegs, u_bgrs = extract_uniform_frames(
                clip_path,
                n_budget,
                max_width=cfg.max_width,
                jpeg_quality=cfg.context_quality,
            )
            u_embs = _embed_bgr_batch(embedder, u_bgrs)
            if len(u_embs) > 0:
                u_embs = np.stack([_norm_vec(v) for v in u_embs])
            u_span = (u_times[-1] - u_times[0]) if len(u_times) >= 2 else 0.0
            dec_dt = time.perf_counter() - t_dec0

            cap_ru = cv2.VideoCapture(str(clip_path))
            raw_unif_by_k: dict[int, list[float]] = {k: [] for k in ks}
            if cap_ru.isOpened():
                try:
                    ru_fps = float(cap_ru.get(cv2.CAP_PROP_FPS) or 30.0)
                    if ru_fps <= 0:
                        ru_fps = 30.0
                    ru_nframes = int(cap_ru.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                    if ru_nframes > 0:
                        ru_dur = ru_nframes / ru_fps
                        for k in ks:
                            seen_f: set[int] = set()
                            for i in range(k):
                                ts = ((i + 0.5) / k) * ru_dur
                                fidx = min(ru_nframes - 1, max(0, int(round(ts * ru_fps))))
                                if fidx not in seen_f:
                                    seen_f.add(fidx)
                                    raw_unif_by_k[k].append(float(fidx / ru_fps))
                finally:
                    cap_ru.release()
            store_unif_by_k = {k: [t for t, _ in _uniform_timestamps(store, k)] for k in ks}

            print(
                f"[nlq-base {clip_idx}/{len(by_clip)}] clip={clip_uid} q={len(queries)} "
                f"n_budget={n_budget} dec+clip={dec_dt:.2f}s",
                flush=True,
            )

            try:
                for q in queries:
                    cleaned_q = q.query.strip()
                    q_vec = engine._embed_text(cleaned_q) if cleaned_q else None
                    resolved = extract_terms(q.query)
                    term_vecs = [v for t in resolved if (v := engine._embed_text(t)) is not None]

                    # Compute frame similarity once per query for uniform-CLIP methods
                    t0 = time.perf_counter()
                    if len(u_embs) > 0 and q_vec is not None:
                        u_q_sims = u_embs @ _norm_vec(q_vec)
                    else:
                        u_q_sims = np.zeros(len(u_times), dtype=np.float32)
                    clip_sim_dt = time.perf_counter() - t0

                    if len(u_embs) > 0:
                        u_z_scores = np.zeros(len(u_times), dtype=np.float32)
                        if q_vec is not None:
                            u_z_scores += _z_norm(u_q_sims, 0.012)
                        if term_vecs:
                            t_mat = np.stack([_norm_vec(tv) for tv in term_vecs])
                            tsims = u_embs @ t_mat.T
                            tz = (tsims - tsims.mean(axis=0, keepdims=True)) / np.maximum(
                                0.012, tsims.std(axis=0, keepdims=True)
                            )
                            u_z_scores += 0.45 * tz.max(axis=1)
                    else:
                        u_z_scores = np.zeros(len(u_times), dtype=np.float32)

                    for k in ks:
                        eff_gap = max(0.75, min(6.0, u_span / (max(1, k) * 14.0))) if k >= 3 else 0.75
                        t_r0 = time.perf_counter()
                        raw_idxs = sorted(
                            range(len(u_q_sims)),
                            key=lambda i: float(u_q_sims[i]),
                            reverse=True,
                        )[:k]
                        dt_raw = (time.perf_counter() - t_r0) + clip_sim_dt

                        t_n0 = time.perf_counter()
                        nms_idxs = nms_select_indices(u_q_sims, u_times, k, min_gap_s=eff_gap)
                        dt_nms = (time.perf_counter() - t_n0) + clip_sim_dt

                        t_z0 = time.perf_counter()
                        znms_idxs = nms_select_indices(u_z_scores, u_times, k, min_gap_s=eff_gap)
                        dt_znms = (time.perf_counter() - t_z0) + clip_sim_dt

                        t_a0 = time.perf_counter()
                        aks_idxs = aks_select_indices(u_q_sims, k, t1=0.8, t2=-100.0, all_depth=5)
                        dt_aks = (time.perf_counter() - t_a0) + clip_sim_dt

                        t_so0 = time.perf_counter()
                        sc_only_ts = _score_store_ablation(
                            store=store,
                            q_text=q.query,
                            q_vec=q_vec,
                            term_vecs=term_vecs,
                            top_k=k,
                            use_scenes=True,
                            use_capsules=False,
                        )
                        dt_so = time.perf_counter() - t_so0

                        t_co0 = time.perf_counter()
                        cap_only_ts = _score_store_ablation(
                            store=store,
                            q_text=q.query,
                            q_vec=q_vec,
                            term_vecs=term_vecs,
                            top_k=k,
                            use_scenes=False,
                            use_capsules=True,
                        )
                        dt_co = time.perf_counter() - t_co0

                        t_sp0 = time.perf_counter()
                        sp_ctxs = engine.retrieve_contexts(q.query, top_k=k, chronological=False)
                        sp_ts = [float(item.context.timestamp) for item in sp_ctxs]
                        dt_sp = time.perf_counter() - t_sp0

                        ts_map = {
                            "raw_uniform": raw_unif_by_k[k],
                            "store_uniform": store_unif_by_k[k],
                            "unif_clip_raw": [u_times[i] for i in raw_idxs],
                            "unif_clip_nms": [u_times[i] for i in nms_idxs],
                            "unif_clip_znms": [u_times[i] for i in znms_idxs],
                            "unif_clip_aks": [u_times[i] for i in aks_idxs],
                            "spore_scene_only": sc_only_ts,
                            "spore_capsule_only": cap_only_ts,
                            "spore_v3": sp_ts,
                        }
                        if k == primary_k:
                            latencies["raw_uniform"].append(0.0)
                            latencies["store_uniform"].append(0.0)
                            latencies["unif_clip_raw"].append(dt_raw)
                            latencies["unif_clip_nms"].append(dt_nms)
                            latencies["unif_clip_znms"].append(dt_znms)
                            latencies["unif_clip_aks"].append(dt_aks)
                            latencies["spore_scene_only"].append(dt_so)
                            latencies["spore_capsule_only"].append(dt_co)
                            latencies["spore_v3"].append(dt_sp)

                        scored = {
                            m: score_nlq_retrieval(ts_list, q.gt_start_s, q.gt_end_s)
                            for m, ts_list in ts_map.items()
                        }
                        rows_by_k[k].append(
                            {
                                "clip_uid": clip_uid,
                                "query_id": q.query_id,
                                "query": q.query,
                                "gt_window": [round(q.gt_start_s, 2), round(q.gt_end_s, 2)],
                                "selected_ts": {m: [round(t, 2) for t in ts_list] for m, ts_list in ts_map.items()},
                                "methods": scored,
                            }
                        )
            finally:
                engine.close()
    finally:
        embedder.close()
        del embedder
        gc.collect()

    pareto: dict[str, dict[int, dict[str, float]]] = {m: {} for m in method_names}
    for k in ks:
        rows = rows_by_k[k]
        n = max(1, len(rows))
        for m in method_names:
            pareto[m][k] = {
                "any_hit": round(sum(1 for r in rows if r["methods"][m]["any_hit"]) / n, 4),
                "r1_hit": round(sum(1 for r in rows if r["methods"][m]["r1_hit"]) / n, 4),
                "rk_iou_03": round(sum(1 for r in rows if r["methods"][m]["rk_iou_03"]) / n, 4),
                "r1_iou_03": round(sum(1 for r in rows if r["methods"][m]["r1_iou_03"]) / n, 4),
            }

    primary_rows = rows_by_k[primary_k]
    bootstrap_vs_spore: dict[str, Any] = {}
    for m in method_names:
        if m == "spore_v3":
            continue
        bootstrap_vs_spore[m] = {
            metric: cluster_bootstrap_delta(primary_rows, "spore_v3", m, metric, B=10000, seed=42)
            for metric in ("any_hit", "r1_hit", "rk_iou_03")
        }

    return {
        "queries": len(primary_rows),
        "clips": len({r["clip_uid"] for r in primary_rows}),
        "primary_k": primary_k,
        "pareto": pareto,
        "primary_k_summary": {
            m: {
                **pareto[m][primary_k],
                "mean_lat_s": round(float(np.mean(latencies[m])), 5) if latencies[m] else 0.0,
            }
            for m in method_names
        },
        "cluster_bootstrap_95ci_vs_spore_v3": bootstrap_vs_spore,
        "primary_k_rows": primary_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--clips-dir", type=Path, required=True)
    parser.add_argument("--store-dir", type=Path, default=Path("runs/nlq/stores"))
    parser.add_argument("--primary-k", type=int, default=5)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    by_clip = load_nlq_queries(args.annotations)
    report = evaluate_baselines(
        by_clip=by_clip,
        clips_dir=args.clips_dir,
        store_dir=args.store_dir,
        primary_k=args.primary_k,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n=== Summary (n={report['queries']}, k={args.primary_k}) ===")
    for m, stats in report["primary_k_summary"].items():
        print(
            f"  {m:20s} any_hit={stats['any_hit']:.4f} r1_hit={stats['r1_hit']:.4f} "
            f"rk_iou03={stats['rk_iou_03']:.4f} lat={stats['mean_lat_s']:.4f}s"
        )


if __name__ == "__main__":
    main()
