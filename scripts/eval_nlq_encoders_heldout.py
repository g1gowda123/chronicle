#!/usr/bin/env python3
"""Held-out nlq_heldout24 A/B evaluation of ViT-B-32 vs SigLIP2 vs PE-Core-B-16 on identical cached frames."""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chronicle.perception.capsules import CapsuleStore  # noqa: E402
from chronicle.perception.spore import SporeConfig  # noqa: E402
from chronicle.perception.spore_parsing import extract_terms  # noqa: E402
from scripts.eval_nlq import load_nlq_queries, score_nlq_retrieval, temporal_iou  # noqa: E402
from scripts.eval_nlq_baselines import (  # noqa: E402
    _z_norm,
    cluster_bootstrap_delta,
    extract_uniform_frames,
    nms_select_indices,
)
from scripts.eval_nlq_encoders_dev6 import _norm_rows  # noqa: E402


def _continuous_interval(
    scores: np.ndarray,
    timestamps: list[float],
    peak_idx: int,
    *,
    rel_drop: float = 0.5,
    min_half_s: float = 2.5,
    max_half_s: float = 18.0,
) -> tuple[float, float]:
    pt = float(timestamps[peak_idx])
    peak_val = float(scores[peak_idx])
    l_idx, r_idx = peak_idx, peak_idx
    while l_idx > 0 and (pt - float(timestamps[l_idx - 1])) <= max_half_s and float(scores[l_idx - 1]) >= peak_val - rel_drop:
        l_idx -= 1
    while r_idx + 1 < len(timestamps) and (float(timestamps[r_idx + 1]) - pt) <= max_half_s and float(scores[r_idx + 1]) >= peak_val - rel_drop:
        r_idx += 1
    return max(0.0, min(float(timestamps[l_idx]), pt - min_half_s)), max(float(timestamps[r_idx]), pt + min_half_s)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, default=Path("/home/g1/data/ego4d/nlq_heldout24.json"))
    parser.add_argument("--clips-dir", type=Path, default=Path("/home/g1/data/ego4d/v2/clips"))
    parser.add_argument("--store-dir", type=Path, default=Path("runs/nlq/stores"))
    parser.add_argument("--out", type=Path, default=Path("runs/nlq/nlq_heldout24_encoders.json"))
    parser.add_argument("--only-pecore", action="store_true", help="Run only PE-Core-B-16 instead of all 3 encoders.")
    parser.add_argument("--save-rows", type=Path, default=None, help="Optional JSON path for primary_k_rows (eval_nlq_vlm_baselines schema).")
    parser.add_argument("--save-cache", type=Path, default=None, help="Optional NPZ path for FP16 frame/text embeddings and timestamps.")
    args = parser.parse_args()

    import cv2
    import open_clip
    import torch
    from PIL import Image

    by_clip = load_nlq_queries(args.annotations)
    cfg = SporeConfig()
    clip_times: dict[str, list[float]] = {}
    all_texts_set: set[str] = set()
    for queries in by_clip.values():
        for q in queries:
            all_texts_set.add(q.query.strip())
            all_texts_set.update(extract_terms(q.query))
    uniq_texts = sorted(t for t in all_texts_set if t)

    encoders = [
        ("clip_b32", "ViT-B-32", "laion2b_s34b_b79k"),
        ("siglip2_b16", "ViT-B-16-SigLIP2", "webli"),
        ("pecore_b16", "PE-Core-B-16", "meta"),
    ]
    if args.only_pecore:
        encoders = [("pecore_b16", "PE-Core-B-16", "meta")]
    ks = (1, 2, 4, 5, 8, 12, 16)
    primary_k = 5

    loaded: dict[str, tuple[Any, Any, Any]] = {}
    text_embs_map: dict[str, dict[str, np.ndarray]] = {}
    encode_times: dict[str, float] = {k: 0.0 for k, _, _ in encoders}
    frame_embs_map: dict[str, dict[str, np.ndarray]] = {k: {} for k, _, _ in encoders}

    for key, mname, pretrained in encoders:
        t0 = time.perf_counter()
        m, _, prep = open_clip.create_model_and_transforms(mname, pretrained=pretrained, device="cuda")
        m.eval()
        tok = open_clip.get_tokenizer(mname)
        t_embs: dict[str, np.ndarray] = {}
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            for i in range(0, len(uniq_texts), 64):
                sub = uniq_texts[i : i + 64]
                tf = m.encode_text(tok(sub).to("cuda")).float()
                tf = tf / tf.norm(dim=-1, keepdim=True)
                for txt, vec in zip(sub, tf.cpu().numpy().astype(np.float32), strict=True):
                    t_embs[txt] = vec
        encode_times[key] += time.perf_counter() - t0
        loaded[key] = (m, prep, tok)
        text_embs_map[key] = t_embs

    dec_dt = 0.0
    for c_idx, cuid in enumerate(by_clip.keys(), 1):
        store = CapsuleStore.load(args.store_dir / f"{cuid}_store/store.json")
        n_budget = max(1, len([c for c in store.contexts if c.image_jpeg]))
        td0 = time.perf_counter()
        ts, _jpegs, bgrs = extract_uniform_frames(
            args.clips_dir / f"{cuid}.mp4",
            n_budget,
            max_width=cfg.max_width,
            jpeg_quality=cfg.context_quality,
        )
        dec_dt += time.perf_counter() - td0
        clip_times[cuid] = ts
        pil_imgs = [Image.fromarray(cv2.cvtColor(b, cv2.COLOR_BGR2RGB)) for b in bgrs]
        del bgrs

        for key, _, _ in encoders:
            m, prep, _ = loaded[key]
            te0 = time.perf_counter()
            chunks = []
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
                for i in range(0, len(pil_imgs), 64):
                    x = torch.stack([prep(im) for im in pil_imgs[i : i + 64]]).to("cuda", non_blocking=True)
                    f = m.encode_image(x).float()
                    f = f / f.norm(dim=-1, keepdim=True)
                    chunks.append(f.cpu().numpy().astype(np.float32))
            frame_embs_map[key][cuid] = np.vstack(chunks) if chunks else np.zeros((0, 512), dtype=np.float32)
            encode_times[key] += time.perf_counter() - te0
        del pil_imgs
        if c_idx % 6 == 0 or c_idx == len(by_clip):
            print(f"[heldout24-enc] {c_idx}/{len(by_clip)} dec={dec_dt:.1f}s", flush=True)

    for key in list(loaded.keys()):
        del loaded[key]
        encode_times[key] = round(encode_times[key], 2)
    gc.collect()
    torch.cuda.empty_cache()

    method_keys = ["pecore_b16"] if args.only_pecore else ["clip_b32", "siglip2_b16", "pecore_b16", "fusion_siglip2_pecore"]
    rows_by_k: dict[int, list[dict[str, Any]]] = {k: [] for k in ks}

    def _score_query(mkey: str, cuid: str, q: Any) -> np.ndarray:
        if mkey == "fusion_siglip2_pecore":
            return 0.5 * _score_query("siglip2_b16", cuid, q) + 0.5 * _score_query("pecore_b16", cuid, q)
        mat = _norm_rows(frame_embs_map[mkey][cuid])
        te = text_embs_map[mkey]
        qv = te.get(q.query.strip())
        terms = [te[t] for t in extract_terms(q.query) if t in te]
        z = np.zeros(len(mat), dtype=np.float32)
        if qv is not None:
            z += _z_norm(mat @ qv, 0.012)
        if terms:
            tmat = _norm_rows(np.stack(terms))
            tsims = mat @ tmat.T
            tz = (tsims - tsims.mean(axis=0, keepdims=True)) / np.maximum(
                0.012, tsims.std(axis=0, keepdims=True)
            )
            z += 0.45 * tz.max(axis=1)
        return z

    for cuid, queries in by_clip.items():
        ts = clip_times[cuid]
        span = (ts[-1] - ts[0]) if len(ts) >= 2 else 0.0
        for q in queries:
            z_by_m = {mkey: _score_query(mkey, cuid, q) for mkey in method_keys}
            for k in ks:
                eff_gap = max(0.75, min(6.0, span / (max(1, k) * 14.0))) if k >= 3 else 0.75
                methods_res: dict[str, dict[str, Any]] = {}
                selected_ts_res: dict[str, list[float]] = {}
                for mkey in method_keys:
                    z = z_by_m[mkey]
                    idxs = nms_select_indices(z, ts, k, min_gap_s=eff_gap)
                    picked_ts = [round(float(ts[i]), 3) for i in idxs]
                    selected_ts_res[mkey] = picked_ts
                    sc = score_nlq_retrieval(picked_ts, q.gt_start_s, q.gt_end_s)
                    p1 = picked_ts[0]
                    sc["r1_pm2s_iou03"] = temporal_iou(max(0.0, p1 - 2.0), p1 + 2.0, q.gt_start_s, q.gt_end_s) >= 0.3
                    sc["r1_pm4s_iou03"] = temporal_iou(max(0.0, p1 - 4.0), p1 + 4.0, q.gt_start_s, q.gt_end_s) >= 0.3
                    a, b = _continuous_interval(z, ts, idxs[0])
                    tiou_c = temporal_iou(a, b, q.gt_start_s, q.gt_end_s)
                    sc["r1_curve_iou03"] = tiou_c >= 0.3
                    sc["r1_curve_iou05"] = tiou_c >= 0.5
                    methods_res[mkey] = sc
                row_obj: dict[str, Any] = {
                    "clip_uid": cuid,
                    "query_id": q.query_id,
                    "methods": methods_res,
                }
                if k == primary_k:
                    row_obj["query"] = q.query
                    row_obj["gt_window"] = [round(q.gt_start_s, 3), round(q.gt_end_s, 3)]
                    row_obj["selected_ts"] = selected_ts_res
                rows_by_k[k].append(row_obj)

    pareto: dict[str, dict[int, dict[str, float]]] = {m: {} for m in method_keys}
    for k in ks:
        rows = rows_by_k[k]
        n = max(1, len(rows))
        for m in method_keys:
            pareto[m][k] = {
                metric: round(sum(1 for r in rows if r["methods"][m][metric]) / n, 4)
                for metric in ("any_hit", "r1_hit", "rk_iou_03", "r1_pm2s_iou03", "r1_pm4s_iou03", "r1_curve_iou03", "r1_curve_iou05")
            }

    p_rows = rows_by_k[primary_k]
    boot = {}
    for m in ("siglip2_b16", "pecore_b16", "fusion_siglip2_pecore"):
        if m not in method_keys or "clip_b32" not in method_keys:
            continue
        boot[f"{m}_minus_clip_b32"] = {
            metric: cluster_bootstrap_delta(p_rows, m, "clip_b32", metric, B=10000, seed=42)
            for metric in ("any_hit", "r1_hit", "rk_iou_03", "r1_pm4s_iou03", "r1_curve_iou03", "r1_curve_iou05")
        }

    out = {
        "queries": len(p_rows),
        "clips": len(clip_times),
        "decode_s": round(dec_dt, 2),
        "encode_s": encode_times,
        "pareto": pareto,
        "k5_summary": {m: pareto[m][primary_k] for m in method_keys},
        "bootstrap_vs_clip_b32_k5": boot,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    if args.save_rows is not None:
        args.save_rows.parent.mkdir(parents=True, exist_ok=True)
        args.save_rows.write_text(
            json.dumps({"queries": len(p_rows), "primary_k": primary_k, "primary_k_rows": p_rows}, indent=2),
            encoding="utf-8",
        )
    if args.save_cache is not None:
        args.save_cache.parent.mkdir(parents=True, exist_ok=True)
        npz_payload: dict[str, Any] = {}
        for cuid, ts in clip_times.items():
            npz_payload[f"{cuid}__ts"] = np.asarray(ts, dtype=np.float32)
            for mkey in frame_embs_map:
                if cuid in frame_embs_map[mkey]:
                    npz_payload[f"{cuid}__{mkey}"] = frame_embs_map[mkey][cuid].astype(np.float16)
        for mkey, tmap in text_embs_map.items():
            keys_sorted = sorted(tmap.keys())
            npz_payload[f"text_keys__{mkey}"] = np.asarray(keys_sorted, dtype=object)
            npz_payload[f"text_embs__{mkey}"] = np.stack([tmap[k] for k in keys_sorted]).astype(np.float16)
        np.savez_compressed(args.save_cache, **npz_payload)
    print("\n=== heldout24 Encoder Summary (k=5, n=359) ===")
    for m, stats in out["k5_summary"].items():
        print(f"  {m:24s} {stats}")
    print("\n=== Cluster Bootstrap vs ViT-B-32 (k=5) ===")
    for kname, bm in boot.items():
        print(f"  {kname}: any_hit={bm['any_hit']['delta']:+.4f} {bm['any_hit']['ci95']} | r1={bm['r1_hit']['delta']:+.4f} {bm['r1_hit']['ci95']} | curve_iou03={bm['r1_curve_iou03']['delta']:+.4f} {bm['r1_curve_iou03']['ci95']}")


if __name__ == "__main__":
    main()
