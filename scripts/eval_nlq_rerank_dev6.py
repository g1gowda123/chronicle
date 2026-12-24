#!/usr/bin/env python3
"""Pre-register Stage-2 query-conditioned reranking over Top-5 / Top-16 PE-Core-B-16 candidates on nlq_dev6."""

from __future__ import annotations

import argparse
import gc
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

from chronicle.perception.spore import SporeConfig  # noqa: E402
from chronicle.perception.spore_parsing import extract_terms  # noqa: E402
from scripts.eval_nlq import load_nlq_queries, temporal_iou  # noqa: E402
from scripts.eval_nlq_baselines import nms_select_indices  # noqa: E402
from scripts.eval_nlq_encoders_dev6 import _norm_rows  # noqa: E402
from scripts.eval_nlq_vlm_reader_ablation import _visual_otsu_span, _z_curve_for_query  # noqa: E402


def _decode_needed_indices(
    clip_path: Path, ts: list[float], indices: list[int], max_width: int = 640
) -> dict[int, np.ndarray]:
    """Decode only the unique candidate indices via sequential seeks."""
    out: dict[int, np.ndarray] = {}
    cap = cv2.VideoCapture(str(clip_path))
    if not cap.isOpened():
        return out
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if fps <= 0:
            fps = 30.0
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        for idx in sorted(set(indices)):
            fidx = min(max(0, n_frames - 1), max(0, int(round(float(ts[idx]) * fps))))
            cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            h, w = frame.shape[:2]
            if w > max_width:
                nh = max(1, int(round(h * (max_width / float(w)))))
                frame = cv2.resize(frame, (max_width, nh), interpolation=cv2.INTER_AREA)
            out[idx] = frame
        return out
    finally:
        cap.release()


def _embed_candidates(
    model_name: str,
    pretrained: str,
    cand_bgrs: dict[str, dict[int, np.ndarray]],
    uniq_texts: list[str],
    *,
    batch_size: int = 16,
) -> tuple[dict[str, dict[int, np.ndarray]], dict[str, np.ndarray], float]:
    """Encode unique candidate frames + query texts on CUDA FP16 for Stage-2 reranking."""
    import open_clip
    import torch
    from PIL import Image

    m, _, prep = open_clip.create_model_and_transforms(model_name, pretrained=pretrained, device="cuda")
    m.eval()
    tok = open_clip.get_tokenizer(model_name)

    t0 = time.perf_counter()
    text_map: dict[str, np.ndarray] = {}
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
        for i in range(0, len(uniq_texts), 64):
            sub = uniq_texts[i : i + 64]
            tf = m.encode_text(tok(sub).to("cuda")).float()
            tf = tf / tf.norm(dim=-1, keepdim=True)
            for txt, vec in zip(sub, tf.cpu().numpy().astype(np.float32), strict=True):
                text_map[txt] = vec

        frame_map: dict[str, dict[int, np.ndarray]] = {c: {} for c in cand_bgrs}
        for cuid, fmap in cand_bgrs.items():
            idx_sorted = sorted(fmap.keys())
            if not idx_sorted:
                continue
            chunks = []
            for i in range(0, len(idx_sorted), batch_size):
                sub_idxs = idx_sorted[i : i + batch_size]
                batch = [prep(Image.fromarray(cv2.cvtColor(fmap[idx], cv2.COLOR_BGR2RGB))) for idx in sub_idxs]
                x = torch.stack(batch).to("cuda", non_blocking=True)
                f = m.encode_image(x).float()
                f = f / f.norm(dim=-1, keepdim=True)
                chunks.append(f.cpu().numpy().astype(np.float32))
            mat = np.vstack(chunks)
            for pos, idx in enumerate(idx_sorted):
                frame_map[cuid][idx] = mat[pos]

    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    del m, prep, tok
    gc.collect()
    torch.cuda.empty_cache()
    return frame_map, text_map, dt


def _pool_z_norm(arr: np.ndarray) -> np.ndarray:
    return (arr - float(arr.mean())) / max(0.02, float(arr.std()))


def _cand_raw_scores(
    pool: list[int],
    frame_map: dict[int, np.ndarray],
    text_map: dict[str, np.ndarray],
    query_text: str,
) -> np.ndarray:
    qv = text_map.get(query_text.strip())
    terms = [text_map[t] for t in extract_terms(query_text) if t in text_map]
    tm = _norm_rows(np.stack(terms)) if terms else None
    out = np.zeros(len(pool), dtype=np.float32)
    for pos, idx in enumerate(pool):
        vec = frame_map[int(idx)]
        sc = float(vec @ qv) if qv is not None else 0.0
        if tm is not None:
            sc += 0.45 * float(np.max(tm @ vec))
        out[pos] = sc
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, default=Path("/home/g1/data/ego4d/nlq_dev6.json"))
    parser.add_argument("--cache-npz", type=Path, default=Path("runs/nlq/cache/nlq_dev6_pecore.npz"))
    parser.add_argument("--clips-dir", type=Path, default=Path("/home/g1/data/ego4d/v2/clips"))
    parser.add_argument("--out", type=Path, default=Path("runs/nlq/nlq_dev6_rerank_large.json"))
    args = parser.parse_args()

    by_clip = load_nlq_queries(args.annotations)
    npz = np.load(args.cache_npz, allow_pickle=True)
    tkeys = npz["text_keys__pecore_b16"].tolist()
    tembs = npz["text_embs__pecore_b16"].astype(np.float32)
    tmap_pe = {k: tembs[i] for i, k in enumerate(tkeys)}
    cfg = SporeConfig()

    queries_data: list[dict[str, Any]] = []
    needed_by_clip: dict[str, set[int]] = {}
    ts_by_clip: dict[str, list[float]] = {}
    all_texts: set[str] = set()
    for cuid, qs in by_clip.items():
        ts = npz[f"{cuid}__ts"].tolist()
        ts_by_clip[cuid] = ts
        emb = npz[f"{cuid}__pecore_b16"]
        span = (ts[-1] - ts[0]) if len(ts) >= 2 else 0.0
        gap5 = max(0.75, min(6.0, span / (5 * 14.0)))
        gap16 = max(0.75, min(6.0, span / (16 * 14.0)))
        needed_by_clip.setdefault(cuid, set())
        for q in qs:
            z = _z_curve_for_query(emb, tmap_pe, q.query)
            idx5 = nms_select_indices(z, ts, 5, min_gap_s=gap5)
            idx16 = nms_select_indices(z, ts, 16, min_gap_s=gap16)
            for idx in (*idx5, *idx16):
                needed_by_clip[cuid].add(int(idx))
            all_texts.add(q.query.strip())
            all_texts.update(extract_terms(q.query))
            queries_data.append(
                {
                    "clip_uid": cuid,
                    "query_id": q.query_id,
                    "query": q.query,
                    "gt_start_s": q.gt_start_s,
                    "gt_end_s": q.gt_end_s,
                    "ts": ts,
                    "emb": emb,
                    "z": z,
                    "idx5": idx5,
                    "idx16": idx16,
                }
            )

    uniq_texts = sorted(t for t in all_texts if t)
    t_dec0 = time.perf_counter()
    cand_bgrs: dict[str, dict[int, np.ndarray]] = {
        cuid: _decode_needed_indices(args.clips_dir / f"{cuid}.mp4", ts_by_clip[cuid], sorted(idxs), max_width=cfg.max_width)
        for cuid, idxs in needed_by_clip.items()
    }
    dec_s = time.perf_counter() - t_dec0
    n_unique = sum(len(v) for v in cand_bgrs.values())

    fmap_pel, tmap_pel, dt_pel = _embed_candidates("PE-Core-L-14-336", "meta", cand_bgrs, uniq_texts, batch_size=16)
    fmap_sgl, tmap_sgl, dt_sgl = _embed_candidates("ViT-L-16-SigLIP2-384", "webli", cand_bgrs, uniq_texts, batch_size=16)

    variants = [
        "baseline_pe_b16",
        "k5_pe_l14",
        "k5_siglip2_l16",
        "k5_pe_l14_plus_b16",
        "k5_dual_l14_sgl16",
        "k16_pe_l14",
        "k16_siglip2_l16",
        "k16_pe_l14_plus_b16",
        "k16_dual_l14_sgl16",
    ]
    results: dict[str, dict[str, float]] = {}
    for vname in variants:
        pool_k16 = vname.startswith("k16_")
        any5 = r1 = pm4 = otsu = otsu05 = 0
        for qd in queries_data:
            cuid = qd["clip_uid"]
            ts = qd["ts"]
            z = qd["z"]
            pool = qd["idx16"] if pool_k16 else qd["idx5"]
            if vname == "baseline_pe_b16":
                ordered = list(pool)
            else:
                z_b16 = _pool_z_norm(np.array([float(z[i]) for i in pool], dtype=np.float32))
                z_pel = _pool_z_norm(_cand_raw_scores(pool, fmap_pel[cuid], tmap_pel, qd["query"]))
                z_sgl = _pool_z_norm(_cand_raw_scores(pool, fmap_sgl[cuid], tmap_sgl, qd["query"]))
                if vname.endswith("_pe_l14"):
                    comb = z_pel
                elif vname.endswith("_siglip2_l16"):
                    comb = z_sgl
                elif vname.endswith("_pe_l14_plus_b16"):
                    comb = 0.5 * z_b16 + 1.0 * z_pel
                else:
                    comb = 0.5 * z_b16 + 0.75 * z_pel + 0.75 * z_sgl
                ordered = [pool[i] for i in sorted(range(len(pool)), key=lambda i: float(comb[i]), reverse=True)]
            top5 = ordered[:5]
            gs, ge = qd["gt_start_s"], qd["gt_end_s"]
            p1 = float(ts[top5[0]])
            r1 += int((gs - 1.5) <= p1 <= (ge + 1.5))
            any5 += int(any((gs - 1.5) <= float(ts[i]) <= (ge + 1.5) for i in top5))
            pm4 += int(temporal_iou(max(0.0, p1 - 4.0), p1 + 4.0, gs, ge) >= 0.3)
            ao, bo = _visual_otsu_span(qd["emb"], ts, p1)
            ti = temporal_iou(ao, bo, gs, ge)
            otsu += int(ti >= 0.3)
            otsu05 += int(ti >= 0.5)
        n = len(queries_data)
        results[vname] = {
            "any_hit_5": round(any5 / n, 4),
            "r1_hit": round(r1 / n, 4),
            "r1_pm4_03": round(pm4 / n, 4),
            "r1_otsu_03": round(otsu / n, 4),
            "r1_otsu_05": round(otsu05 / n, 4),
        }
        print(f"[{vname:22s}] {results[vname]}", flush=True)

    payload = {
        "queries": len(queries_data),
        "unique_candidates_encoded": n_unique,
        "decode_cand_s": round(dec_s, 2),
        "pe_l14_336_encode_s": round(dt_pel, 2),
        "siglip2_l16_384_encode_s": round(dt_sgl, 2),
        "ms_per_cand_pe_l14": round(1000.0 * dt_pel / max(1, n_unique), 2),
        "ms_per_cand_siglip2_l16": round(1000.0 * dt_sgl / max(1, n_unique), 2),
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
