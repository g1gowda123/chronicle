#!/usr/bin/env python3
"""Pre-registered single-shot evaluation of Stage-2 PE-Core-L-14-336 reranking on nlq_heldout24.

Primary dev6-selected variant: ``k5_pe_l14_plus_b16`` (highest dev6 r1_hit=0.2584 and r1_pm4_03=0.1348).
Measures both defined frame-access modes per query (source MP4 seeks vs stored 640px JPEG q=82 archive),
and persists full per-query rows plus B=10,000 clip-cluster paired bootstrap CIs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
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
from scripts.eval_nlq_baselines import cluster_bootstrap_delta, nms_select_indices  # noqa: E402
from scripts.eval_nlq_rerank_dev6 import (  # noqa: E402
    _cand_raw_scores,
    _decode_needed_indices,
    _embed_candidates,
    _pool_z_norm,
)
from scripts.eval_nlq_vlm_reader_ablation import _visual_otsu_span, _z_curve_for_query  # noqa: E402


def _git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def _sha256_short(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def _benchmark_per_query_e2e(
    queries_data: list[dict[str, Any]],
    cand_jpegs: dict[str, dict[int, bytes]],
    clips_dir: Path,
    tmap_pe: dict[str, np.ndarray],
    sample_per_clip: int = 2,
) -> dict[str, Any]:
    """Measure uncached end-to-end single-query latency for both MP4-seek and stored-JPEG modes."""
    import open_clip
    import torch
    from PIL import Image

    m_pel, _, prep_pel = open_clip.create_model_and_transforms("PE-Core-L-14-336", pretrained="meta", device="cuda")
    m_pel.eval()
    tok_pel = open_clip.get_tokenizer("PE-Core-L-14-336")

    # Select up to `sample_per_clip` queries per clip (48 total across 24 clips) for real per-query timing
    seen_clip: dict[str, int] = {}
    bench_qs: list[dict[str, Any]] = []
    for qd in queries_data:
        c = qd["clip_uid"]
        if seen_clip.get(c, 0) < sample_per_clip:
            seen_clip[c] = seen_clip.get(c, 0) + 1
            bench_qs.append(qd)

    out_stats: dict[str, Any] = {"sampled_queries": len(bench_qs)}
    for k_mode in (5, 16):
        t_mp4_dec = 0.0
        t_jpg_dec = 0.0
        t_gpu_enc = 0.0
        t_cpu_score = 0.0
        for qd in bench_qs:
            cuid = qd["clip_uid"]
            ts = qd["ts"]
            emb = qd["emb"]
            # Base CPU score + NMS
            tc0 = time.perf_counter()
            z = _z_curve_for_query(emb, tmap_pe, qd["query"])
            span = (ts[-1] - ts[0]) if len(ts) >= 2 else 0.0
            gap = max(0.75, min(6.0, span / (max(1, k_mode) * 14.0)))
            pool = nms_select_indices(z, ts, k_mode, min_gap_s=gap)
            t_cpu_score += time.perf_counter() - tc0

            # Mode A: cold per-query MP4 seek+decode (0 extra storage bytes at rest)
            tm0 = time.perf_counter()
            _decode_needed_indices(clips_dir / f"{cuid}.mp4", ts, pool, max_width=640)
            t_mp4_dec += time.perf_counter() - tm0

            # Mode B: stored 640px JPEG q=82 decode (0 MP4 seeks)
            tj0 = time.perf_counter()
            imgs_bgr = []
            for idx in pool:
                raw = cand_jpegs[cuid][int(idx)]
                arr = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
                if arr is not None:
                    imgs_bgr.append(arr)
            t_jpg_dec += time.perf_counter() - tj0

            # Stage-2 PE-Core-L-14-336 GPU text + k-candidate batch encode (per query, no batching across queries)
            tg0 = time.perf_counter()
            q_strs = [qd["query"].strip(), *extract_terms(qd["query"])]
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
                _ = m_pel.encode_text(tok_pel([s for s in q_strs if s]).to("cuda"))
                if imgs_bgr:
                    batch = torch.stack([prep_pel(Image.fromarray(cv2.cvtColor(b, cv2.COLOR_BGR2RGB))) for b in imgs_bgr]).to("cuda")
                    f = m_pel.encode_image(batch).float()
                    _ = (f / f.norm(dim=-1, keepdim=True)).cpu()
            torch.cuda.synchronize()
            t_gpu_enc += time.perf_counter() - tg0

            # Pool fusion + vis_otsu CPU overhead
            tc1 = time.perf_counter()
            _visual_otsu_span(emb, ts, float(ts[pool[0]]))
            t_cpu_score += time.perf_counter() - tc1

        nq = max(1, len(bench_qs))
        mp4_q = t_mp4_dec / nq
        jpg_q = t_jpg_dec / nq
        gpu_q = t_gpu_enc / nq
        cpu_q = t_cpu_score / nq
        out_stats[f"k{k_mode}"] = {
            "base_plus_vis_otsu_cpu_s": round(cpu_q, 4),
            "mp4_seek_decode_s": round(mp4_q, 4),
            "stored_jpeg_imdecode_s": round(jpg_q, 4),
            "pe_l14_gpu_encode_s": round(gpu_q, 4),
            "e2e_mp4_mode_s_per_query": round(cpu_q + mp4_q + gpu_q, 4),
            "e2e_stored_jpeg_mode_s_per_query": round(cpu_q + jpg_q + gpu_q, 4),
        }

    del m_pel, prep_pel, tok_pel
    torch.cuda.empty_cache()
    return out_stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, default=Path("/home/g1/data/ego4d/nlq_heldout24.json"))
    parser.add_argument("--cache-npz", type=Path, default=Path("runs/nlq/cache/nlq_heldout24_pecore.npz"))
    parser.add_argument("--clips-dir", type=Path, default=Path("/home/g1/data/ego4d/v2/clips"))
    parser.add_argument("--spore-v3-json", type=Path, default=Path("runs/nlq/nlq_heldout24_v2_vlm.json"))
    parser.add_argument("--clip-b32-vlm-json", type=Path, default=Path("runs/nlq/nlq_heldout24_vlm_unif_clip_znms.json"))
    parser.add_argument("--pecore-vlm-json", type=Path, default=Path("runs/nlq/nlq_heldout24_vlm_pecore_ablation.json"))
    parser.add_argument("--out", type=Path, default=Path("runs/nlq/nlq_heldout24_rerank_large.json"))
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
    total_clip_s = 0.0
    total_index_frames = 0
    for cuid, qs in by_clip.items():
        ts = npz[f"{cuid}__ts"].tolist()
        ts_by_clip[cuid] = ts
        total_clip_s += float(ts[-1]) if ts else 0.0
        total_index_frames += len(ts)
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
    cand_bgrs: dict[str, dict[int, np.ndarray]] = {}
    cand_jpegs: dict[str, dict[int, bytes]] = {}
    cand_webp: dict[str, dict[int, bytes]] = {}
    for c_i, (cuid, idxs) in enumerate(needed_by_clip.items(), 1):
        decoded = _decode_needed_indices(
            args.clips_dir / f"{cuid}.mp4", ts_by_clip[cuid], sorted(idxs), max_width=cfg.max_width
        )
        cand_bgrs[cuid] = decoded
        cand_jpegs[cuid] = {}
        cand_webp[cuid] = {}
        for idx, bgr in decoded.items():
            ok_j, buf_j = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(cfg.context_quality)])
            if ok_j:
                cand_jpegs[cuid][idx] = buf_j.tobytes()
            ok_w, buf_w = cv2.imencode(".webp", bgr, [int(cv2.IMWRITE_WEBP_QUALITY), 70])
            if ok_w:
                cand_webp[cuid][idx] = buf_w.tobytes()
        if c_i % 6 == 0 or c_i == len(needed_by_clip):
            print(f"[heldout24-rerank] decoded {c_i}/{len(needed_by_clip)} clips", flush=True)
    dec_s = time.perf_counter() - t_dec0
    n_unique = sum(len(v) for v in cand_bgrs.values())
    mean_jpg_bytes = float(np.mean([len(b) for m in cand_jpegs.values() for b in m.values()]))
    mean_webp_bytes = float(np.mean([len(b) for m in cand_webp.values() for b in m.values()]))
    hours = total_clip_s / 3600.0
    est_jpeg_archive_mib_hr = (total_index_frames * mean_jpg_bytes) / (1024.0 * 1024.0) / hours
    est_webp_archive_mib_hr = (total_index_frames * mean_webp_bytes) / (1024.0 * 1024.0) / hours

    # End-to-end single-query timing across both defined frame sources (48 queries across 24 clips)
    e2e_timing = _benchmark_per_query_e2e(queries_data, cand_jpegs, args.clips_dir, tmap_pe, sample_per_clip=2)
    print(f"[e2e-timing] {json.dumps(e2e_timing)}", flush=True)

    fmap_pel, tmap_pel, dt_pel = _embed_candidates("PE-Core-L-14-336", "meta", cand_bgrs, uniq_texts, batch_size=16)

    variants = ["baseline_pe_b16", "k5_pe_l14_plus_b16", "k5_pe_l14", "k16_pe_l14", "k16_pe_l14_plus_b16"]
    sp3 = json.loads(args.spore_v3_json.read_text(encoding="utf-8"))["results"]
    b32 = json.loads(args.clip_b32_vlm_json.read_text(encoding="utf-8"))["results"]
    pec_vlm = json.loads(args.pecore_vlm_json.read_text(encoding="utf-8"))["rows"]["r2_clean_384_fb"]

    boot_rows: list[dict[str, Any]] = []
    persisted_rows: list[dict[str, Any]] = []
    for qi, qd in enumerate(queries_data):
        cuid = qd["clip_uid"]
        ts = qd["ts"]
        z = qd["z"]
        gs, ge = qd["gt_start_s"], qd["gt_end_s"]
        t_r2 = pec_vlm[qi]["pred_t"]
        r2_pm4 = temporal_iou(max(0.0, t_r2 - 4.0), t_r2 + 4.0, gs, ge) if t_r2 is not None else 0.0
        methods_dict: dict[str, dict[str, bool]] = {
            "spore_v3_vlm": {
                "r1_hit": bool(sp3[qi]["spore_vlm"]["hit"]),
                "r1_pm4_03": False,
                "r1_otsu_03": bool(sp3[qi]["spore_vlm"]["iou_03"]),
                "r1_otsu_05": bool(sp3[qi]["spore_vlm"]["iou_05"]),
            },
            "clip_b32_vlm": {
                "r1_hit": bool(b32[qi]["methods"]["unif_clip_znms_vlm"]["hit"]),
                "r1_pm4_03": False,
                "r1_otsu_03": bool(b32[qi]["methods"]["unif_clip_znms_vlm"]["iou_03"]),
                "r1_otsu_05": bool(b32[qi]["methods"]["unif_clip_znms_vlm"]["iou_05"]),
            },
            "pecore_vlm_r2fb_otsu": {
                "r1_hit": bool(pec_vlm[qi]["methods"]["cur"]["hit"]),
                "r1_pm4_03": r2_pm4 >= 0.3,
                "r1_otsu_03": bool(pec_vlm[qi]["methods"]["cur"]["iou03_vis_otsu"]),
                "r1_otsu_05": bool(pec_vlm[qi]["methods"]["cur"]["iou05_vis_otsu"]),
            },
        }
        any16_flag = any((gs - 1.5) <= float(ts[i]) <= (ge + 1.5) for i in qd["idx16"])
        per_var_detail: dict[str, Any] = {}
        for vname in variants:
            pool_k16 = vname.startswith("k16_")
            pool = qd["idx16"] if pool_k16 else qd["idx5"]
            if vname == "baseline_pe_b16":
                ordered = list(pool)
            else:
                z_b16 = _pool_z_norm(np.array([float(z[i]) for i in pool], dtype=np.float32))
                z_pel = _pool_z_norm(_cand_raw_scores(pool, fmap_pel[cuid], tmap_pel, qd["query"]))
                comb = z_pel if vname.endswith("_pe_l14") else (0.5 * z_b16 + 1.0 * z_pel)
                ordered = [pool[i] for i in sorted(range(len(pool)), key=lambda i: float(comb[i]), reverse=True)]
            top5 = ordered[:5]
            p1 = float(ts[top5[0]])
            t2 = temporal_iou(max(0.0, p1 - 2.0), p1 + 2.0, gs, ge)
            t4 = temporal_iou(max(0.0, p1 - 4.0), p1 + 4.0, gs, ge)
            ao, bo = _visual_otsu_span(qd["emb"], ts, p1)
            to = temporal_iou(ao, bo, gs, ge)
            flags = {
                "any_hit_5": any((gs - 1.5) <= float(ts[i]) <= (ge + 1.5) for i in top5),
                "any_hit_16": any16_flag,
                "r1_hit": (gs - 1.5) <= p1 <= (ge + 1.5),
                "r1_pm2_03": t2 >= 0.3,
                "r1_pm4_03": t4 >= 0.3,
                "r1_pm4_05": t4 >= 0.5,
                "r1_otsu_03": to >= 0.3,
                "r1_otsu_05": to >= 0.5,
                "rk_iou_03": any(temporal_iou(max(0.0, float(ts[i]) - 2.0), float(ts[i]) + 2.0, gs, ge) >= 0.3 for i in top5),
            }
            methods_dict[vname] = flags
            per_var_detail[vname] = {
                "selected_indices": [int(i) for i in top5],
                "selected_ts": [round(float(ts[i]), 3) for i in top5],
                "pred_t": round(p1, 3),
                "vis_otsu_span": [round(float(ao), 3), round(float(bo), 3)],
                **flags,
            }
        boot_rows.append({"clip_uid": cuid, "query_id": qd["query_id"], "methods": methods_dict})
        persisted_rows.append(
            {
                "clip_uid": cuid,
                "query_id": qd["query_id"],
                "gt_window": [round(gs, 3), round(ge, 3)],
                "variants": per_var_detail,
            }
        )

    n = max(1, len(boot_rows))
    summary = {
        v: {
            m: round(sum(1 for r in boot_rows if r["methods"][v][m]) / n, 4)
            for m in ("any_hit_5", "any_hit_16", "r1_hit", "r1_pm2_03", "r1_pm4_03", "r1_pm4_05", "r1_otsu_03", "r1_otsu_05", "rk_iou_03")
        }
        for v in variants
    }
    boot: dict[str, Any] = {}
    for v in variants[1:]:
        boot[f"{v}_minus_baseline_pe_b16"] = {
            m: cluster_bootstrap_delta(boot_rows, v, "baseline_pe_b16", m, B=10000, seed=42)
            for m in ("any_hit_5", "r1_hit", "r1_pm4_03", "r1_pm4_05", "r1_otsu_03", "r1_otsu_05")
        }
        if v != "k5_pe_l14_plus_b16":
            boot[f"{v}_minus_primary_k5_pe_l14_plus_b16"] = {
                m: cluster_bootstrap_delta(boot_rows, v, "k5_pe_l14_plus_b16", m, B=10000, seed=42)
                for m in ("any_hit_5", "r1_hit", "r1_pm4_03", "r1_otsu_03", "r1_otsu_05")
            }
    for v in variants:
        # Wrap otsu vs pm4 deltas directly for each variant
        otsu_pm4_rows = [
            {
                "clip_uid": r["clip_uid"],
                "methods": {
                    "otsu": {"iou03": r["methods"][v]["r1_otsu_03"], "iou05": r["methods"][v]["r1_otsu_05"]},
                    "pm4": {"iou03": r["methods"][v]["r1_pm4_03"], "iou05": r["methods"][v]["r1_pm4_05"]},
                },
            }
            for r in boot_rows
        ]
        boot[f"{v}_otsu_minus_pm4"] = {
            m: cluster_bootstrap_delta(otsu_pm4_rows, "otsu", "pm4", m, B=10000, seed=42)
            for m in ("iou03", "iou05")
        }
    for v in variants[1:]:
        for ref in ("spore_v3_vlm", "clip_b32_vlm", "pecore_vlm_r2fb_otsu"):
            boot[f"{v}_minus_{ref}"] = {
                m: cluster_bootstrap_delta(boot_rows, v, ref, m, B=10000, seed=42)
                for m in ("r1_hit", "r1_otsu_03", "r1_otsu_05")
            }

    ms_cand = 1000.0 * dt_pel / max(1, n_unique)
    payload = {
        "primary_variant": "k5_pe_l14_plus_b16",
        "provenance": {
            "git_head": _git_head(),
            "script": "scripts/eval_nlq_rerank_heldout.py",
            "script_sha256_16": _sha256_short(Path(__file__)),
            "cache_npz": str(args.cache_npz),
        },
        "storage_400_frames_per_clip": {
            "total_clip_s": round(total_clip_s, 1),
            "total_frames": total_index_frames,
            "pecore_b16_fp16_mib_per_hr": round((total_index_frames * 1024 * 2) / (1024.0 * 1024.0) / hours, 2),
            "mean_jpeg_q82_kb": round(mean_jpg_bytes / 1024.0, 2),
            "mean_webp_q70_kb": round(mean_webp_bytes / 1024.0, 2),
            "est_jpeg_q82_archive_mib_per_hr": round(est_jpeg_archive_mib_hr, 2),
            "est_webp_q70_archive_mib_per_hr": round(est_webp_archive_mib_hr, 2),
        },
        "queries": n,
        "unique_candidates_encoded": n_unique,
        "decode_cand_s": round(dec_s, 2),
        "pe_l14_336_encode_s": round(dt_pel, 2),
        "ms_per_cand_pe_l14_batched": round(ms_cand, 2),
        "e2e_single_query_timing": e2e_timing,
        "summary": summary,
        "bootstrap": boot,
        "rows": persisted_rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("\n=== heldout24 PE-Core-L-14-336 Rerank Summary (n=359) ===")
    for v, st in summary.items():
        print(f"  {v:22s} {st}")
    print("\n=== Single-Query End-to-End Timing ===")
    print(json.dumps(e2e_timing, indent=2))


if __name__ == "__main__":
    main()
