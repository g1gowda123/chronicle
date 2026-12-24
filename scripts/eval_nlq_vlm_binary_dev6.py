#!/usr/bin/env python3
"""Position-debiased pointwise binary VLM logprob verifier over dense PE-Core-L-14 Top-16 on nlq_dev6."""

from __future__ import annotations

import argparse
import base64
import json
import math
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chronicle.perception.spore_parsing import extract_terms  # noqa: E402
from chronicle.perception.spore_utils import (  # noqa: E402
    causal_z_curve,
    temporal_nms_indices,
    visual_otsu_span,
)
from scripts.eval_nlq import load_nlq_queries, temporal_iou  # noqa: E402
from scripts.eval_nlq_baselines import cluster_bootstrap_delta  # noqa: E402


def _template_bucket(query: str) -> str:
    low = query.lower()
    if re.search(r"\b(before|after)\b", low):
        return "before_after"
    if re.search(r"\b(put|pick|place|take|drop|remove|pour)\b", low):
        return "put_take"
    if re.search(r"\bhow many\b", low):
        return "count"
    return "other"


def _gpu_vram_mb() -> float:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
        return float(out.splitlines()[0])
    except Exception:
        return -1.0


def _read_resized_b64(
    cap: cv2.VideoCapture,
    fidx: int,
    *,
    width: int,
    height: int,
    cache: dict[tuple[int, int, int], str],
) -> str:
    key = (fidx, width, height)
    if key in cache:
        return cache[key]
    cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
    ok, bgr = cap.read()
    if ok and bgr is not None:
        img = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_AREA)
    else:
        img = np.zeros((height, width, 3), dtype=np.uint8)
    ok_j, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
    b64 = base64.b64encode(buf.tobytes() if ok_j else b"").decode("ascii")
    cache[key] = b64
    return b64


def _logsumexp(xs: list[float]) -> float:
    if not xs:
        return -30.0
    m = max(xs)
    return m + math.log(sum(math.exp(x - m) for x in xs))


def _vlm_yes_minus_no(imgs_b64: list[str], prompt: str, model: str = "qwen2.5vl:3b") -> tuple[float, float]:
    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt, "images": imgs_b64}],
        "stream": False,
        "logprobs": True,
        "top_logprobs": 12,
        "options": {"temperature": 0.0, "num_predict": 1},
    }).encode("utf-8")
    req = urllib.request.Request(
        "http://127.0.0.1:11434/api/chat",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    lps = data.get("logprobs", [{}])[0].get("top_logprobs", [])
    yes_lps: list[float] = []
    no_lps: list[float] = []
    for entry in lps:
        tok = str(entry.get("token", "")).strip().lower()
        lp = float(entry.get("logprob", -30.0))
        if tok in {"yes", "y"}:
            yes_lps.append(lp)
        elif tok in {"no", "n"}:
            no_lps.append(lp)
    return _logsumexp(yes_lps) - _logsumexp(no_lps), dt


def _z_vec(x: np.ndarray, min_std: float = 0.05) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    if arr.size == 0:
        return arr
    return (arr - float(arr.mean())) / max(min_std, float(arr.std()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, default=Path("/home/g1/data/ego4d/nlq_dev6.json"))
    parser.add_argument("--clips-dir", type=Path, default=Path("/home/g1/data/ego4d/v2/clips"))
    parser.add_argument("--cache-l14", type=Path, default=Path("runs/nlq/cache/nlq_dev6_pel14_dense.npz"))
    parser.add_argument("--model", type=str, default="qwen2.5vl:3b")
    parser.add_argument("--out", type=Path, default=Path("runs/nlq/nlq_dev6_vlm_binary.json"))
    args = parser.parse_args()

    by_clip = load_nlq_queries(args.annotations)
    l14_npz = np.load(args.cache_l14, allow_pickle=True)
    tmap = {
        k: l14_npz["text_embs__pel14"].astype(np.float32)[i]
        for i, k in enumerate(l14_npz["text_keys__pel14"].tolist())
    }

    prompt_1f_tpl = 'Does this first-person video frame directly show the event/answer to: "{qtxt}"? Reply Yes or No.'
    prompt_3f_tpl = (
        "You see 3 chronological frames (before, center, after) from an egocentric video. "
        'Does this 3-second moment directly show the event/answer to: "{qtxt}"? Reply Yes or No.'
    )

    _ = urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=10).read()
    _ = _vlm_yes_minus_no([], "Reply Yes or No: ready?", model=args.model)
    vram_after_warmup_mb = _gpu_vram_mb()

    lat_1f: list[float] = []
    lat_3f: list[float] = []
    dec_1f: list[float] = []
    dec_3f: list[float] = []
    records: list[dict[str, Any]] = []

    for cuid, qs in sorted(by_clip.items()):
        ts = l14_npz[f"{cuid}__ts"].astype(np.float32).tolist()
        emb = l14_npz[f"{cuid}__pel14"].astype(np.float32)
        span = ts[-1] - ts[0]
        g16 = max(0.75, min(6.0, span / (16 * 14.0)))

        cap = cv2.VideoCapture(str(args.clips_dir / f"{cuid}.mp4"))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if fps <= 0:
            fps = 30.0
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        f_cache: dict[tuple[int, int, int], str] = {}

        try:
            for q in qs:
                qtxt = q.query.strip()
                tvecs = [tmap[t] for t in extract_terms(qtxt) if t in tmap]
                zl = causal_z_curve(emb, tmap.get(qtxt), tvecs)
                cand_idxs = temporal_nms_indices(zl, ts, 16, min_gap_s=g16)
                cand_ts = [float(ts[j]) for j in cand_idxs]
                cand_zl = [float(zl[j]) for j in cand_idxs]

                prompt_1f = prompt_1f_tpl.format(qtxt=qtxt)
                prompt_3f = prompt_3f_tpl.format(qtxt=qtxt)

                scores_1f: list[float] = []
                scores_3f: list[float] = []
                td1_0 = time.perf_counter()
                imgs_1f = [
                    _read_resized_b64(
                        cap, min(max(0, n_frames - 1), max(0, int(round(t * fps)))), width=448, height=336, cache=f_cache
                    )
                    for t in cand_ts
                ]
                dec_1f.append(time.perf_counter() - td1_0)

                td3_0 = time.perf_counter()
                imgs_3f_list = [
                    [
                        _read_resized_b64(
                            cap,
                            min(max(0, n_frames - 1), max(0, int(round((t + dt) * fps)))),
                            width=320,
                            height=240,
                            cache=f_cache,
                        )
                        for dt in (-1.5, 0.0, 1.5)
                    ]
                    for t in cand_ts
                ]
                dec_3f.append(time.perf_counter() - td3_0)

                for b1 in imgs_1f:
                    sc, dt = _vlm_yes_minus_no([b1], prompt_1f, model=args.model)
                    scores_1f.append(sc)
                    lat_1f.append(dt)
                for b3 in imgs_3f_list:
                    sc, dt = _vlm_yes_minus_no(b3, prompt_3f, model=args.model)
                    scores_3f.append(sc)
                    lat_3f.append(dt)

                records.append({
                    "clip_uid": cuid,
                    "query": qtxt,
                    "bucket": _template_bucket(qtxt),
                    "gs": float(q.gt_start_s),
                    "ge": float(q.gt_end_s),
                    "ts": ts,
                    "emb": emb,
                    "cand_ts": cand_ts,
                    "cand_zl": cand_zl,
                    "scores_1f": scores_1f,
                    "scores_3f": scores_3f,
                })
        finally:
            cap.release()
        print(f"[vlm-bin] {cuid[:8]} done ({len(records)}/89)", flush=True)

    rows_out: list[dict[str, Any]] = [{"clip_uid": r["clip_uid"], "methods": {}} for r in records]
    n = float(len(records))

    def _eval_selector(name: str, k_pool: int, score_fn: Any) -> dict[str, Any]:
        r1 = any5 = o3 = o5 = oracle_r1 = oracle_o3 = oracle_o5 = 0
        flips = improved_h = worsened_h = improved_o3 = worsened_o3 = 0
        by_bucket: dict[str, dict[str, int]] = {}
        for idx, rec in enumerate(records):
            cts = rec["cand_ts"][:k_pool]
            czl = np.asarray(rec["cand_zl"][:k_pool], dtype=np.float32)
            s1 = np.asarray(rec["scores_1f"][:k_pool], dtype=np.float32)
            s3 = np.asarray(rec["scores_3f"][:k_pool], dtype=np.float32)
            sc = score_fn(czl, s1, s3)
            order = np.argsort(sc)[::-1]
            top5_ts = [cts[int(j)] for j in order[:5]]
            p1 = top5_ts[0]
            base_p1 = cts[0]
            gs, ge = rec["gs"], rec["ge"]

            oracle_r1 += int(any((gs - 1.5) <= t <= (ge + 1.5) for t in cts))
            cand_ious = [
                temporal_iou(*visual_otsu_span(rec["emb"], rec["ts"], t, local_window_s=30.0, max_half_s=18.0), gs, ge)
                for t in cts
            ]
            oracle_o3 += int(any(ci >= 0.3 for ci in cand_ious))
            oracle_o5 += int(any(ci >= 0.5 for ci in cand_ious))

            h1 = int((gs - 1.5) <= p1 <= (ge + 1.5))
            a5 = int(any((gs - 1.5) <= t <= (ge + 1.5) for t in top5_ts))
            ao, bo = visual_otsu_span(rec["emb"], rec["ts"], p1, local_window_s=30.0, max_half_s=18.0)
            ti = temporal_iou(ao, bo, gs, ge)
            v3 = int(ti >= 0.3)
            v5 = int(ti >= 0.5)

            bh1 = int((gs - 1.5) <= base_p1 <= (ge + 1.5))
            bo_s, bo_e = visual_otsu_span(rec["emb"], rec["ts"], base_p1, local_window_s=30.0, max_half_s=18.0)
            bv3 = int(temporal_iou(bo_s, bo_e, gs, ge) >= 0.3)
            if int(order[0]) != 0:
                flips += 1
                improved_h += int(h1 > bh1)
                worsened_h += int(h1 < bh1)
                improved_o3 += int(v3 > bv3)
                worsened_o3 += int(v3 < bv3)

            b = by_bucket.setdefault(rec["bucket"], {"n": 0, "r1_hit": 0, "r1_03": 0})
            b["n"] += 1
            b["r1_hit"] += h1
            b["r1_03"] += v3

            r1 += h1
            any5 += a5
            o3 += v3
            o5 += v5
            rows_out[idx]["methods"][name] = {"r1_hit": h1, "any_hit_5": a5, "r1_03": v3, "r1_05": v5}
        return {
            "r1_hit": round(r1 / n, 4),
            "any_hit_5": round(any5 / n, 4),
            "r1_otsu_03": round(o3 / n, 4),
            "r1_otsu_05": round(o5 / n, 4),
            "pool_oracle_hit": round(oracle_r1 / n, 4),
            "pool_oracle_o3": round(oracle_o3 / n, 4),
            "pool_oracle_o5": round(oracle_o5 / n, 4),
            "flips_from_top1": flips,
            "flip_hit_win_loss": f"{improved_h}/{worsened_h}",
            "flip_o3_win_loss": f"{improved_o3}/{worsened_o3}",
            "buckets": by_bucket,
        }

    variants = {
        "dense_l14_otsu30_ref": _eval_selector("dense_l14_otsu30_ref", 16, lambda zl, s1, s3: zl),
        "pointwise_l14_k8_ctrl": _eval_selector("pointwise_l14_k8_ctrl", 8, lambda zl, s1, s3: _z_vec(zl)),
        "k8_1f_pure": _eval_selector("k8_1f_pure", 8, lambda zl, s1, s3: s1),
        "k8_1f_plus_zl_znorm": _eval_selector("k8_1f_plus_zl_znorm", 8, lambda zl, s1, s3: _z_vec(zl) + _z_vec(s1)),
        "k8_1f_plus_zl_raw": _eval_selector("k8_1f_plus_zl_raw", 8, lambda zl, s1, s3: zl + s1),
        "k8_3f_pure": _eval_selector("k8_3f_pure", 8, lambda zl, s1, s3: s3),
        "k8_3f_plus_zl_znorm": _eval_selector("k8_3f_plus_zl_znorm", 8, lambda zl, s1, s3: _z_vec(zl) + _z_vec(s3)),
        "k8_3f_plus_zl_raw": _eval_selector("k8_3f_plus_zl_raw", 8, lambda zl, s1, s3: zl + s3),
        "k16_1f_pure": _eval_selector("k16_1f_pure", 16, lambda zl, s1, s3: s1),
        "k16_1f_plus_zl_znorm": _eval_selector("k16_1f_plus_zl_znorm", 16, lambda zl, s1, s3: _z_vec(zl) + _z_vec(s1)),
        "k16_3f_pure": _eval_selector("k16_3f_pure", 16, lambda zl, s1, s3: s3),
        "k16_3f_plus_zl_znorm": _eval_selector("k16_3f_plus_zl_znorm", 16, lambda zl, s1, s3: _z_vec(zl) + _z_vec(s3)),
    }
    bootstrap = {
        f"{k}_minus_ref": {
            m: cluster_bootstrap_delta(rows_out, k, "dense_l14_otsu30_ref", m, B=10000)
            for m in ("r1_hit", "any_hit_5", "r1_03", "r1_05")
        }
        for k in variants
        if k not in {"dense_l14_otsu30_ref", "pointwise_l14_k8_ctrl"}
    }

    gt_1f, ngt_1f, gt_3f, ngt_3f = [], [], [], []
    for rec in records:
        gs, ge = rec["gs"], rec["ge"]
        for t, v1, v3 in zip(rec["cand_ts"], rec["scores_1f"], rec["scores_3f"], strict=True):
            is_gt = (gs - 1.5) <= t <= (ge + 1.5)
            (gt_1f if is_gt else ngt_1f).append(v1)
            (gt_3f if is_gt else ngt_3f).append(v3)
    calibration = {
        "1f_gt_mean_log_odds": round(float(np.mean(gt_1f)), 4),
        "1f_nongt_mean_log_odds": round(float(np.mean(ngt_1f)), 4),
        "1f_gt_frac_yes_gt_no": round(float(np.mean(np.asarray(gt_1f) > 0.0)), 4),
        "1f_nongt_frac_yes_gt_no": round(float(np.mean(np.asarray(ngt_1f) > 0.0)), 4),
        "3f_gt_mean_log_odds": round(float(np.mean(gt_3f)), 4),
        "3f_nongt_mean_log_odds": round(float(np.mean(ngt_3f)), 4),
        "3f_gt_frac_yes_gt_no": round(float(np.mean(np.asarray(gt_3f) > 0.0)), 4),
        "3f_nongt_frac_yes_gt_no": round(float(np.mean(np.asarray(ngt_3f) > 0.0)), 4),
    }

    timing = {
        "vram_after_qwen_warmup_mb": round(vram_after_warmup_mb, 1),
        "k16_1f_decode_median_s": round(float(np.median(dec_1f)), 4),
        "k16_3f_decode_median_s": round(float(np.median(dec_3f)), 4),
        "call_1f_gpu_median_ms": round(float(np.median(lat_1f)) * 1000.0, 1),
        "call_3f_gpu_median_ms": round(float(np.median(lat_3f)) * 1000.0, 1),
        "est_k8_1f_gpu_s": round(float(np.median(lat_1f)) * 8.0, 3),
        "est_k8_3f_gpu_s": round(float(np.median(lat_3f)) * 8.0, 3),
        "est_k16_1f_gpu_s": round(float(np.median(lat_1f)) * 16.0, 3),
        "est_k16_3f_gpu_s": round(float(np.median(lat_3f)) * 16.0, 3),
    }
    compact_records = [
        {k: v for k, v in rec.items() if k not in {"ts", "emb"}}
        for rec in records
    ]
    out = {
        "provenance": {
            "model": args.model,
            "runtime": "ollama 0.40.21 logprobs",
            "pretraining": "web-pretrained MLLM (zero Ego4D)",
            "prompt_1f": prompt_1f_tpl,
            "prompt_3f": prompt_3f_tpl,
            "seed_deterministic": "temperature=0.0, num_predict=1, logsumexp(yes/y) - logsumexp(no/n)",
            "split": "nlq_dev6_only",
        },
        "timing": timing,
        "calibration": calibration,
        "variants": variants,
        "bootstrap": bootstrap,
        "cand_records": compact_records,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print("[timing]", json.dumps(timing))
    print("[calib]", json.dumps(calibration))
    for k, v in variants.items():
        print(f"  {k:24s}: hit={v['r1_hit']} any5={v['any_hit_5']} o3={v['r1_otsu_03']} o5={v['r1_otsu_05']} flips={v['flips_from_top1']}({v['flip_hit_win_loss']})")


if __name__ == "__main__":
    main()
