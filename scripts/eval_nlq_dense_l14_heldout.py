#!/usr/bin/env python3
"""Confirmatory single-shot benchmark of frozen dense PE-Core-L-14-336 + adaptive_med_050 on nlq_heldout24."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import subprocess
import sys
import time
from datetime import UTC, datetime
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
from scripts.eval_nlq_baselines import (  # noqa: E402
    cluster_bootstrap_delta,
    extract_uniform_frames,
    nms_select_indices,
)
from scripts.eval_nlq_dense_boundary_dev6 import adaptive_med_span  # noqa: E402
from scripts.eval_nlq_vlm_reader_ablation import _visual_otsu_span, _z_curve_for_query  # noqa: E402


def _git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def _sha256_short(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def _write_freeze_manifest(freeze_path: Path, args: argparse.Namespace) -> dict[str, Any]:
    """Persist frozen pre-run configuration before any held-out evaluation runs."""
    freeze = {
        "frozen_at_utc": datetime.now(UTC).isoformat(),
        "git_head": _git_head(),
        "script": "scripts/eval_nlq_dense_l14_heldout.py",
        "script_sha256_16": _sha256_short(Path(__file__)),
        "split": "nlq_heldout24",
        "clips_expected": 24,
        "queries_expected": 359,
        "model": "PE-Core-L-14-336",
        "pretrained": "meta",
        "cache_dtype": "float16",
        "target_frames": 400,
        "max_width": 640,
        "primary_variant": "dense_l14_adapt50",
        "adaptive_med_params": {"ratio": 0.50, "lw_wide": 90.0, "mh_wide": 60.0, "dev6_selected": True},
        "comparators": ["dense_l14_otsu30", "dense_l14_pm4", "dense_b16_otsu30", "k5_pe_l14_plus_b16", "spore_v3_vlm"],
        "annotations": str(args.annotations),
    }
    freeze_path.parent.mkdir(parents=True, exist_ok=True)
    freeze_path.write_text(json.dumps(freeze, indent=2) + "\n", encoding="utf-8")
    return freeze


def _encode_dense_l14(
    by_clip: dict[str, list[Any]],
    clips_dir: Path,
    cache_out: Path,
    all_texts: list[str],
    *,
    max_width: int,
) -> tuple[Any, dict[str, Any]]:
    """Decode 400 uniform frames per clip and encode via PE-Core-L-14-336 CUDA FP16."""
    import open_clip
    import torch
    from PIL import Image

    t_load0 = time.perf_counter()
    model, _, preprocess = open_clip.create_model_and_transforms("PE-Core-L-14-336", pretrained="meta", device="cuda")
    model.eval()
    tok = open_clip.get_tokenizer("PE-Core-L-14-336")
    load_s = time.perf_counter() - t_load0

    # Benchmark cold vs warm query text encode latency on CUDA
    torch.cuda.reset_peak_memory_stats()
    sample_qs = [t for t in all_texts[:30]]
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
        t_c0 = time.perf_counter()
        _ = model.encode_text(tok(sample_qs[:1]).to("cuda"))
        torch.cuda.synchronize()
        text_cold_s = time.perf_counter() - t_c0

        warm_times = []
        for s in sample_qs[:20]:
            tw0 = time.perf_counter()
            _ = model.encode_text(tok([s]).to("cuda"))
            torch.cuda.synchronize()
            warm_times.append(time.perf_counter() - tw0)

    tmap_l14: dict[str, np.ndarray] = {}
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
        for i in range(0, len(all_texts), 64):
            sub = all_texts[i : i + 64]
            tf = model.encode_text(tok(sub).to("cuda")).float()
            tf = tf / tf.norm(dim=-1, keepdim=True)
            for txt, vec in zip(sub, tf.cpu().numpy().astype(np.float32), strict=True):
                tmap_l14[txt] = vec

    save_dict: dict[str, Any] = {
        "text_keys__pel14": np.array(all_texts, dtype=object),
        "text_embs__pel14": np.stack([tmap_l14[t] for t in all_texts]).astype(np.float16),
    }

    tot_dec_s = 0.0
    tot_enc_s = 0.0
    tot_dur_s = 0.0
    tot_frames = 0
    dim = 0
    clip_uids = sorted(by_clip.keys())
    for c_i, cuid in enumerate(clip_uids, 1):
        td0 = time.perf_counter()
        ts, _, frames = extract_uniform_frames(clips_dir / f"{cuid}.mp4", 400, max_width=max_width)
        tot_dec_s += time.perf_counter() - td0
        tot_dur_s += float(ts[-1] - ts[0]) if len(ts) >= 2 else 0.0
        tot_frames += len(frames)

        te0 = time.perf_counter()
        chunks = []
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            for i in range(0, len(frames), 16):
                batch = [preprocess(Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))) for f in frames[i : i + 16]]
                x = torch.stack(batch).to("cuda", non_blocking=True)
                feat = model.encode_image(x).float()
                feat = feat / feat.norm(dim=-1, keepdim=True)
                chunks.append(feat.cpu().numpy().astype(np.float16))
        torch.cuda.synchronize()
        tot_enc_s += time.perf_counter() - te0

        mat = np.vstack(chunks)
        dim = int(mat.shape[1])
        save_dict[f"{cuid}__pel14"] = mat
        save_dict[f"{cuid}__ts"] = np.asarray(ts, dtype=np.float32)
        if c_i % 6 == 0 or c_i == len(clip_uids):
            print(f"[dense-l14] encoded {c_i}/{len(clip_uids)} clips ({tot_frames} frames)", flush=True)

    peak_vram_mb = round(float(torch.cuda.max_memory_allocated()) / (1024**2), 1)
    raw_fp16_mib_hr = round((tot_frames * dim * 2) / (1024**2) / (tot_dur_s / 3600.0), 2)
    meta = {
        "model_load_s": round(load_s, 2),
        "text_encode_cold_ms": round(text_cold_s * 1000.0, 2),
        "text_encode_warm_ms": round(float(np.median(warm_times)) * 1000.0, 2),
        "total_clip_s": round(tot_dur_s, 1),
        "total_frames": tot_frames,
        "embed_dim": dim,
        "decode_s": round(tot_dec_s, 2),
        "encode_s": round(tot_enc_s, 2),
        "total_ingest_s": round(tot_dec_s + tot_enc_s, 2),
        "realtime_factor": round(tot_dur_s / max(0.01, tot_dec_s + tot_enc_s), 2),
        "encode_only_rt": round(tot_dur_s / max(0.01, tot_enc_s), 2),
        "peak_vram_mb": peak_vram_mb,
        "raw_fp16_mib_per_hr": raw_fp16_mib_hr,
    }
    save_dict["meta_json"] = np.array(json.dumps(meta), dtype=object)
    cache_out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_out, **save_dict)
    del model, preprocess, tok
    gc.collect()
    torch.cuda.empty_cache()
    return np.load(cache_out, allow_pickle=True), meta


def _summarize_method(rows: list[dict[str, Any]], mkey: str) -> dict[str, Any]:
    n = float(len(rows))
    short_rows = [r for r in rows if float(r["gt_dur"]) <= 8.0]
    long_rows = [r for r in rows if float(r["gt_dur"]) > 8.0]
    ws = [float(r["methods"][mkey]["width_s"]) for r in rows if "width_s" in r["methods"][mkey]]
    out: dict[str, Any] = {
        "r1_hit": round(sum(1 for r in rows if r["methods"][mkey]["r1_hit"]) / n, 4),
        "r1_03": round(sum(1 for r in rows if r["methods"][mkey]["r1_03"]) / n, 4),
        "r1_05": round(sum(1 for r in rows if r["methods"][mkey]["r1_05"]) / n, 4),
    }
    for k_ext in ("any_hit_5", "any_hit_8", "any_hit_16", "any_hit_32", "r5_03", "r5_05"):
        if k_ext in rows[0]["methods"][mkey]:
            out[k_ext] = round(sum(1 for r in rows if r["methods"][mkey][k_ext]) / n, 4)
    if ws:
        out["w_med"] = round(float(np.median(ws)), 2)
        out["w_mean"] = round(float(np.mean(ws)), 2)
    if short_rows:
        out["short_le8s_n"] = len(short_rows)
        out["short_le8s_r1_03"] = round(sum(1 for r in short_rows if r["methods"][mkey]["r1_03"]) / len(short_rows), 4)
    if long_rows:
        out["long_gt8s_n"] = len(long_rows)
        out["long_gt8s_r1_03"] = round(sum(1 for r in long_rows if r["methods"][mkey]["r1_03"]) / len(long_rows), 4)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, default=Path("/home/g1/data/ego4d/nlq_heldout24.json"))
    parser.add_argument("--clips-dir", type=Path, default=Path("/home/g1/data/ego4d/v2/clips"))
    parser.add_argument("--cache-b16", type=Path, default=Path("runs/nlq/cache/nlq_heldout24_pecore.npz"))
    parser.add_argument("--cache-l14", type=Path, default=Path("runs/nlq/cache/nlq_heldout24_pel14_dense.npz"))
    parser.add_argument("--rerank-json", type=Path, default=Path("runs/nlq/nlq_heldout24_rerank_large.json"))
    parser.add_argument("--spore-vlm-json", type=Path, default=Path("runs/nlq/nlq_heldout24_v2_vlm.json"))
    parser.add_argument("--freeze-out", type=Path, default=Path("runs/nlq/nlq_heldout24_dense_l14_freeze.json"))
    parser.add_argument("--out", type=Path, default=Path("runs/nlq/nlq_heldout24_dense_l14.json"))
    args = parser.parse_args()

    freeze = _write_freeze_manifest(args.freeze_out, args)
    by_clip = load_nlq_queries(args.annotations)
    cfg = SporeConfig()

    all_texts = sorted(
        {t for qs in by_clip.values() for q in qs for t in (q.query.strip(), *extract_terms(q.query)) if t}
    )

    if args.cache_l14.exists():
        npz_l14 = np.load(args.cache_l14, allow_pickle=True)
        ingest_meta = json.loads(str(npz_l14["meta_json"].item()))
    else:
        npz_l14, ingest_meta = _encode_dense_l14(
            by_clip, args.clips_dir, args.cache_l14, all_texts, max_width=cfg.max_width
        )

    tmap_l14 = {
        k: npz_l14["text_embs__pel14"].astype(np.float32)[i]
        for i, k in enumerate(npz_l14["text_keys__pel14"].tolist())
    }

    npz_b16 = np.load(args.cache_b16, allow_pickle=True)
    tmap_b16 = {
        k: npz_b16["text_embs__pecore_b16"].astype(np.float32)[i]
        for i, k in enumerate(npz_b16["text_keys__pecore_b16"].tolist())
    }

    rerank_payload = json.loads(args.rerank_json.read_text(encoding="utf-8"))
    rerank_rows = {(r["clip_uid"], r["query_id"]): r for r in rerank_payload["rows"]}
    vlm_rows = {
        (r["clip_uid"], r["query_id"]): r["spore_vlm"]
        for r in json.loads(args.spore_vlm_json.read_text(encoding="utf-8"))["results"]
    }

    ks_diag = (1, 5, 8, 16, 32, 64, 128, 256, 400)
    nms_any_l14 = {k: 0 for k in ks_diag}
    cov_exact = cov_tol15 = orc_pm4_03 = orc_pm4_05 = orc_o30_03 = orc_o30_05 = orc_a50_03 = orc_a50_05 = 0

    boot_rows: list[dict[str, Any]] = []
    cpu_times_l14: list[float] = []

    for cuid, qs in by_clip.items():
        ts = npz_l14[f"{cuid}__ts"].tolist()
        ts_arr = np.asarray(ts, dtype=np.float32)
        el = npz_l14[f"{cuid}__pel14"].astype(np.float32)
        eb = npz_b16[f"{cuid}__pecore_b16"].astype(np.float32)
        span = (ts[-1] - ts[0]) if len(ts) >= 2 else 0.0
        gaps = {k: max(0.75, min(6.0, span / (max(1, k) * 14.0))) for k in ks_diag}

        for q in qs:
            gs, ge = float(q.gt_start_s), float(q.gt_end_s)
            gdur = max(0.0, ge - gs)

            # Time pure CPU query path (z_curve + NMS + adaptive_med_050)
            tc0 = time.perf_counter()
            zl = _z_curve_for_query(el, tmap_l14, q.query)
            i5_l = nms_select_indices(zl, ts, 5, min_gap_s=gaps[5])
            a_ad50, b_ad50 = adaptive_med_span(el, ts, zl, int(i5_l[0]), ratio=0.50, lw_wide=90.0, mh_wide=60.0)
            cpu_times_l14.append(time.perf_counter() - tc0)

            i8_l = nms_select_indices(zl, ts, 8, min_gap_s=gaps[8])
            i16_l = nms_select_indices(zl, ts, 16, min_gap_s=gaps[16])
            i32_l = nms_select_indices(zl, ts, 32, min_gap_s=gaps[32])
            for k in ks_diag:
                ik = nms_select_indices(zl, ts, k, min_gap_s=gaps[k])
                if any((gs - 1.5) <= float(ts[idx]) <= (ge + 1.5) for idx in ik):
                    nms_any_l14[k] += 1

            # Ceiling check on L14 features
            in_ex = np.where((ts_arr >= gs) & (ts_arr <= ge))[0]
            in_tol = np.where((ts_arr >= gs - 1.5) & (ts_arr <= ge + 1.5))[0]
            cov_exact += int(len(in_ex) > 0)
            cov_tol15 += int(len(in_tol) > 0)
            b_pm4 = b_o30 = b_a50 = 0.0
            for idx in in_tol:
                pt = float(ts[int(idx)])
                b_pm4 = max(b_pm4, temporal_iou(max(0.0, pt - 4.0), pt + 4.0, gs, ge))
                ao30, bo30 = _visual_otsu_span(el, ts, pt, local_window_s=30.0, max_half_s=18.0)
                b_o30 = max(b_o30, temporal_iou(ao30, bo30, gs, ge))
                ao50, bo50 = adaptive_med_span(el, ts, zl, int(idx), ratio=0.50, lw_wide=90.0, mh_wide=60.0)
                b_a50 = max(b_a50, temporal_iou(ao50, bo50, gs, ge))
            orc_pm4_03 += int(b_pm4 >= 0.3)
            orc_pm4_05 += int(b_pm4 >= 0.5)
            orc_o30_03 += int(b_o30 >= 0.3)
            orc_o30_05 += int(b_o30 >= 0.5)
            orc_a50_03 += int(b_a50 >= 0.3)
            orc_a50_05 += int(b_a50 >= 0.5)

            p1_l = float(ts[i5_l[0]])
            hit1_l = (gs - 1.5) <= p1_l <= (ge + 1.5)
            any5_l = any((gs - 1.5) <= float(ts[i]) <= (ge + 1.5) for i in i5_l)
            any8_l = any((gs - 1.5) <= float(ts[i]) <= (ge + 1.5) for i in i8_l)
            any16_l = any((gs - 1.5) <= float(ts[i]) <= (ge + 1.5) for i in i16_l)
            any32_l = any((gs - 1.5) <= float(ts[i]) <= (ge + 1.5) for i in i32_l)

            # L14 interval heads across top-5
            a_o30, b_o30 = _visual_otsu_span(el, ts, p1_l, local_window_s=30.0, max_half_s=18.0)
            ious_ad50 = [temporal_iou(*adaptive_med_span(el, ts, zl, int(i), ratio=0.50, lw_wide=90.0, mh_wide=60.0), gs, ge) for i in i5_l]
            ious_o30 = [temporal_iou(*_visual_otsu_span(el, ts, float(ts[int(i)]), local_window_s=30.0, max_half_s=18.0), gs, ge) for i in i5_l]
            ious_pm4 = [temporal_iou(max(0.0, float(ts[int(i)]) - 4.0), float(ts[int(i)]) + 4.0, gs, ge) for i in i5_l]

            # Dense B16 comparator on same 400 uniform frames
            zb = _z_curve_for_query(eb, tmap_b16, q.query)
            i5_b = nms_select_indices(zb, ts, 5, min_gap_s=gaps[5])
            p1_b = float(ts[i5_b[0]])
            hit1_b = (gs - 1.5) <= p1_b <= (ge + 1.5)
            b_o30_a, b_o30_b = _visual_otsu_span(eb, ts, p1_b, local_window_s=30.0, max_half_s=18.0)
            ti_b_o30 = temporal_iou(b_o30_a, b_o30_b, gs, ge)

            # Reference Stage-2 primary (k5_pe_l14_plus_b16) + SPORE v3+VLM
            row_rr = rerank_rows[(cuid, q.query_id)]
            rr = row_rr["variants"]["k5_pe_l14_plus_b16"]
            vr = vlm_rows[(cuid, q.query_id)]

            boot_rows.append({
                "clip_uid": cuid,
                "query_id": q.query_id,
                "gt_window": [gs, ge],
                "gt_dur": round(gdur, 3),
                "l14_i5": [int(i) for i in i5_l],
                "l14_ts5": [round(float(ts[int(i)]), 3) for i in i5_l],
                "methods": {
                    "dense_l14_adapt50": {
                        "pred_t": round(p1_l, 3),
                        "span": [round(a_ad50, 3), round(b_ad50, 3)],
                        "width_s": round(b_ad50 - a_ad50, 3),
                        "r1_hit": hit1_l,
                        "any_hit_5": any5_l,
                        "any_hit_8": any8_l,
                        "any_hit_16": any16_l,
                        "any_hit_32": any32_l,
                        "r1_03": ious_ad50[0] >= 0.3,
                        "r1_05": ious_ad50[0] >= 0.5,
                        "r5_03": max(ious_ad50) >= 0.3,
                        "r5_05": max(ious_ad50) >= 0.5,
                    },
                    "dense_l14_otsu30": {
                        "pred_t": round(p1_l, 3),
                        "span": [round(a_o30, 3), round(b_o30, 3)],
                        "width_s": round(b_o30 - a_o30, 3),
                        "r1_hit": hit1_l,
                        "any_hit_5": any5_l,
                        "r1_03": ious_o30[0] >= 0.3,
                        "r1_05": ious_o30[0] >= 0.5,
                        "r5_03": max(ious_o30) >= 0.3,
                        "r5_05": max(ious_o30) >= 0.5,
                    },
                    "dense_l14_pm4": {
                        "pred_t": round(p1_l, 3),
                        "width_s": round(min(p1_l + 4.0, span) - max(0.0, p1_l - 4.0), 3),
                        "r1_hit": hit1_l,
                        "any_hit_5": any5_l,
                        "r1_03": ious_pm4[0] >= 0.3,
                        "r1_05": ious_pm4[0] >= 0.5,
                        "r5_03": max(ious_pm4) >= 0.3,
                        "r5_05": max(ious_pm4) >= 0.5,
                    },
                    "dense_b16_otsu30": {
                        "pred_t": round(p1_b, 3),
                        "width_s": round(b_o30_b - b_o30_a, 3),
                        "r1_hit": hit1_b,
                        "any_hit_5": any((gs - 1.5) <= float(ts[int(i)]) <= (ge + 1.5) for i in i5_b),
                        "r1_03": ti_b_o30 >= 0.3,
                        "r1_05": ti_b_o30 >= 0.5,
                    },
                    "k5_pe_l14_plus_b16": {
                        "r1_hit": bool(rr["r1_hit"]),
                        "any_hit_5": bool(rr["any_hit_5"]),
                        "r1_03": bool(rr["r1_otsu_03"]),
                        "r1_05": bool(rr["r1_otsu_05"]),
                        "r1_pm4_03": bool(rr["r1_pm4_03"]),
                    },
                    "spore_v3_vlm": {
                        "r1_hit": bool(vr["hit"]),
                        "r1_03": bool(vr["iou_03"]),
                        "r1_05": bool(vr["iou_05"]),
                    },
                },
            })

    nq = len(boot_rows)
    summary = {
        mkey: _summarize_method(boot_rows, mkey)
        for mkey in ("dense_l14_adapt50", "dense_l14_otsu30", "dense_l14_pm4", "dense_b16_otsu30", "k5_pe_l14_plus_b16")
    }
    ceilings = {
        "sampled_400f_covers_gt_exact": round(cov_exact / nq, 4),
        "sampled_400f_covers_gt_tol15": round(cov_tol15 / nq, 4),
        "nms_any_hit_k": {str(k): round(nms_any_l14[k] / nq, 4) for k in ks_diag},
        "oracle_anchor_pm4_03": round(orc_pm4_03 / nq, 4),
        "oracle_anchor_pm4_05": round(orc_pm4_05 / nq, 4),
        "oracle_anchor_otsu30_03": round(orc_o30_03 / nq, 4),
        "oracle_anchor_otsu30_05": round(orc_o30_05 / nq, 4),
        "oracle_anchor_adapt50_03": round(orc_a50_03 / nq, 4),
        "oracle_anchor_adapt50_05": round(orc_a50_05 / nq, 4),
    }

    bootstrap = {}
    for pair_a, pair_b, metrics in (
        ("dense_l14_adapt50", "k5_pe_l14_plus_b16", ("any_hit_5", "r1_hit", "r1_03", "r1_05")),
        ("dense_l14_otsu30", "k5_pe_l14_plus_b16", ("any_hit_5", "r1_hit", "r1_03", "r1_05")),
        ("dense_l14_adapt50", "dense_l14_otsu30", ("r1_03", "r1_05", "r5_03", "r5_05")),
        ("dense_l14_adapt50", "dense_l14_pm4", ("r1_03", "r1_05")),
        ("dense_l14_adapt50", "dense_b16_otsu30", ("any_hit_5", "r1_hit", "r1_03", "r1_05")),
        ("dense_l14_adapt50", "spore_v3_vlm", ("r1_hit", "r1_03", "r1_05")),
    ):
        bootstrap[f"{pair_a}_minus_{pair_b}"] = {
            m: cluster_bootstrap_delta(boot_rows, pair_a, pair_b, m, B=10000, seed=42) for m in metrics
        }

    cpu_ms = round(float(np.median(cpu_times_l14)) * 1000.0, 2)
    payload = {
        "freeze": freeze,
        "provenance": {
            "git_head": _git_head(),
            "script": "scripts/eval_nlq_dense_l14_heldout.py",
            "script_sha256_16": _sha256_short(Path(__file__)),
        },
        "queries": nq,
        "clips": len(by_clip),
        "ingest": ingest_meta,
        "query_latency": {
            "cpu_curve_nms_adapt50_median_ms": cpu_ms,
            "warm_text_encode_ms": ingest_meta["text_encode_warm_ms"],
            "total_warm_e2e_ms": round(cpu_ms + float(ingest_meta["text_encode_warm_ms"]), 2),
        },
        "summary": summary,
        "ceilings": ceilings,
        "bootstrap": bootstrap,
        "rows": boot_rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("[summary]", json.dumps(summary, indent=2), flush=True)
    print("[ceilings]", json.dumps(ceilings, indent=2), flush=True)
    print("[bootstrap]", json.dumps(bootstrap, indent=2), flush=True)


if __name__ == "__main__":
    main()
