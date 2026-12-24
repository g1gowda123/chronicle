#!/usr/bin/env python3
"""Pre-registered nlq_dev6 experiment: SigLIP2, PE-Core, and VLM-free temporal interval grounding."""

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
    extract_uniform_frames,
    nms_select_indices,
)


def _norm_rows(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=-1, keepdims=True)
    return mat / np.maximum(1e-8, norms)


def _embed_openclip_encoder(
    model_name: str,
    pretrained: str,
    clip_frames: dict[str, list[np.ndarray]],
    queries_text: list[str],
    *,
    batch_size: int = 64,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], float]:
    """Encode all clip frames + query/term strings on CUDA FP16 and return embeddings + total encode s."""
    import cv2
    import open_clip
    import torch
    from PIL import Image

    t0 = time.perf_counter()
    model, _, preprocess = open_clip.create_model_and_transforms(
        model_name, pretrained=pretrained, device="cuda"
    )
    model.eval()
    tokenizer = open_clip.get_tokenizer(model_name)

    frame_embs: dict[str, np.ndarray] = {}
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
        for cuid, bgrs in clip_frames.items():
            chunks = []
            for i in range(0, len(bgrs), batch_size):
                batch_imgs = [
                    preprocess(Image.fromarray(cv2.cvtColor(b, cv2.COLOR_BGR2RGB)))
                    for b in bgrs[i : i + batch_size]
                ]
                x = torch.stack(batch_imgs).to("cuda", non_blocking=True)
                feats = model.encode_image(x).float()
                feats = feats / feats.norm(dim=-1, keepdim=True)
                chunks.append(feats.cpu().numpy().astype(np.float32))
            frame_embs[cuid] = np.vstack(chunks) if chunks else np.zeros((0, 512), dtype=np.float32)

        text_embs: dict[str, np.ndarray] = {}
        uniq_texts = sorted({t for t in queries_text if t})
        for i in range(0, len(uniq_texts), batch_size):
            sub = uniq_texts[i : i + batch_size]
            toks = tokenizer(sub).to("cuda")
            tfeats = model.encode_text(toks).float()
            tfeats = tfeats / tfeats.norm(dim=-1, keepdim=True)
            arr = tfeats.cpu().numpy().astype(np.float32)
            for txt, vec in zip(sub, arr, strict=True):
                text_embs[txt] = vec

    dt = time.perf_counter() - t0
    del model, tokenizer, preprocess
    gc.collect()
    torch.cuda.empty_cache()
    return frame_embs, text_embs, dt


def _smooth_1d(arr: np.ndarray, kernel: tuple[float, ...] = (0.15, 0.2, 0.3, 0.2, 0.15)) -> np.ndarray:
    if len(arr) < len(kernel):
        return arr.copy()
    k = np.asarray(kernel, dtype=np.float32)
    k = k / k.sum()
    pad = len(k) // 2
    padded = np.pad(arr, (pad, pad), mode="edge")
    return np.convolve(padded, k, mode="valid").astype(np.float32)


def _continuous_interval_from_curve(
    scores: np.ndarray,
    timestamps: list[float],
    peak_idx: int,
    *,
    rel_drop: float = 0.5,
    min_half_s: float = 2.5,
    max_half_s: float = 18.0,
) -> tuple[float, float]:
    """Expand contiguous interval around ``peak_idx`` while z-score stays within ``rel_drop`` of peak."""
    pt = float(timestamps[peak_idx])
    peak_val = float(scores[peak_idx])
    l_idx, r_idx = peak_idx, peak_idx
    while l_idx > 0 and (pt - float(timestamps[l_idx - 1])) <= max_half_s and float(scores[l_idx - 1]) >= peak_val - rel_drop:
        l_idx -= 1
    while r_idx + 1 < len(timestamps) and (float(timestamps[r_idx + 1]) - pt) <= max_half_s and float(scores[r_idx + 1]) >= peak_val - rel_drop:
        r_idx += 1
    a = max(0.0, min(float(timestamps[l_idx]), pt - min_half_s))
    b = max(float(timestamps[r_idx]), pt + min_half_s)
    return a, b


def _eval_score_curves(
    by_clip: dict[str, list[Any]],
    clip_times: dict[str, list[float]],
    score_fn: Any,
    *,
    top_k: int = 5,
) -> dict[str, float]:
    n = 0
    any_hit = 0
    r1_hit = 0
    rk_03 = 0
    r1_2s_03 = 0
    r1_4s_03 = 0
    r1_curve_03 = 0
    r1_curve_05 = 0
    for cuid, queries in by_clip.items():
        ts = clip_times[cuid]
        span = (ts[-1] - ts[0]) if len(ts) >= 2 else 0.0
        eff_gap = max(0.75, min(6.0, span / (max(1, top_k) * 14.0))) if top_k >= 3 else 0.75
        for q in queries:
            n += 1
            raw_s, smooth_s = score_fn(cuid, q)
            idxs = nms_select_indices(smooth_s, ts, top_k, min_gap_s=eff_gap)
            picked_ts = [ts[i] for i in idxs]
            sc = score_nlq_retrieval(picked_ts, q.gt_start_s, q.gt_end_s)
            any_hit += int(sc["any_hit"])
            r1_hit += int(sc["r1_hit"])
            rk_03 += int(sc["rk_iou_03"])
            p1_t = picked_ts[0]
            r1_2s_03 += int(temporal_iou(max(0.0, p1_t - 2.0), p1_t + 2.0, q.gt_start_s, q.gt_end_s) >= 0.3)
            r1_4s_03 += int(temporal_iou(max(0.0, p1_t - 4.0), p1_t + 4.0, q.gt_start_s, q.gt_end_s) >= 0.3)
            a, b = _continuous_interval_from_curve(smooth_s, ts, idxs[0])
            tiou_c = temporal_iou(a, b, q.gt_start_s, q.gt_end_s)
            r1_curve_03 += int(tiou_c >= 0.3)
            r1_curve_05 += int(tiou_c >= 0.5)
    return {
        "any_hit_5": round(any_hit / max(1, n), 4),
        "r1_hit": round(r1_hit / max(1, n), 4),
        "rk_iou_03": round(rk_03 / max(1, n), 4),
        "r1_pm2s_iou03": round(r1_2s_03 / max(1, n), 4),
        "r1_pm4s_iou03": round(r1_4s_03 / max(1, n), 4),
        "r1_curve_iou03": round(r1_curve_03 / max(1, n), 4),
        "r1_curve_iou05": round(r1_curve_05 / max(1, n), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, default=Path("/home/g1/data/ego4d/nlq_dev6.json"))
    parser.add_argument("--clips-dir", type=Path, default=Path("/home/g1/data/ego4d/v2/clips"))
    parser.add_argument("--store-dir", type=Path, default=Path("runs/nlq/stores"))
    parser.add_argument("--out", type=Path, default=Path("runs/nlq/nlq_dev6_encoders.json"))
    args = parser.parse_args()

    by_clip = load_nlq_queries(args.annotations)
    cfg = SporeConfig()
    clip_times: dict[str, list[float]] = {}
    clip_bgrs: dict[str, list[np.ndarray]] = {}
    all_texts: list[str] = []

    for cuid, queries in by_clip.items():
        store = CapsuleStore.load(args.store_dir / f"{cuid}_store/store.json")
        n_budget = max(1, len([c for c in store.contexts if c.image_jpeg]))
        ts, _jpegs, bgrs = extract_uniform_frames(
            args.clips_dir / f"{cuid}.mp4",
            n_budget,
            max_width=cfg.max_width,
            jpeg_quality=cfg.context_quality,
        )
        clip_times[cuid] = ts
        clip_bgrs[cuid] = bgrs
        for q in queries:
            all_texts.append(q.query.strip())
            all_texts.extend(extract_terms(q.query))

    encoders = [
        ("ViT-B-32", "laion2b_s34b_b79k"),
        ("ViT-B-16-SigLIP2", "webli"),
        ("PE-Core-B-16", "meta"),
    ]
    results: dict[str, Any] = {}
    all_frame_embs: dict[str, dict[str, np.ndarray]] = {}
    all_text_embs: dict[str, dict[str, np.ndarray]] = {}

    for mname, pretrained in encoders:
        tag = f"{mname}:{pretrained}"
        f_embs, t_embs, enc_dt = _embed_openclip_encoder(mname, pretrained, clip_bgrs, all_texts)
        all_frame_embs[tag] = f_embs
        all_text_embs[tag] = t_embs

        def _make_scorer(fe: dict[str, np.ndarray], te: dict[str, np.ndarray], smooth: bool) -> Any:
            def _score(cuid: str, q: Any) -> tuple[np.ndarray, np.ndarray]:
                mat = _norm_rows(fe[cuid])
                qv = te.get(q.query.strip())
                terms = [te[t] for t in extract_terms(q.query) if t in te]
                z = np.zeros(len(mat), dtype=np.float32)
                if qv is not None:
                    sims = mat @ qv
                    z += _z_norm(sims, 0.012)
                if terms:
                    tmat = _norm_rows(np.stack(terms))
                    tsims = mat @ tmat.T
                    tz = (tsims - tsims.mean(axis=0, keepdims=True)) / np.maximum(
                        0.012, tsims.std(axis=0, keepdims=True)
                    )
                    z += 0.45 * tz.max(axis=1)
                return z, (_smooth_1d(z) if smooth else z)

            return _score

        res_znms = _eval_score_curves(by_clip, clip_times, _make_scorer(f_embs, t_embs, False))
        res_smooth = _eval_score_curves(by_clip, clip_times, _make_scorer(f_embs, t_embs, True))
        results[tag] = {
            "encode_s": round(enc_dt, 2),
            "znms": res_znms,
            "smooth_znms": res_smooth,
        }
        print(f"[{tag}] encode={enc_dt:.1f}s | znms={res_znms} | smooth={res_smooth}", flush=True)

    # Late z-score fusion of SigLIP2 + PE-Core
    s_tag = "ViT-B-16-SigLIP2:webli"
    p_tag = "PE-Core-B-16:meta"

    def _fused_score(cuid: str, q: Any) -> tuple[np.ndarray, np.ndarray]:
        z_tot = np.zeros(len(clip_times[cuid]), dtype=np.float32)
        for tname in (s_tag, p_tag):
            mat = _norm_rows(all_frame_embs[tname][cuid])
            qv = all_text_embs[tname].get(q.query.strip())
            terms = [all_text_embs[tname][t] for t in extract_terms(q.query) if t in all_text_embs[tname]]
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
            z_tot += 0.5 * z
        return z_tot, _smooth_1d(z_tot)

    results["fusion_siglip2_pecore_smooth"] = _eval_score_curves(by_clip, clip_times, _fused_score)
    print(f"[fusion_siglip2_pecore_smooth] {results['fusion_siglip2_pecore_smooth']}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
