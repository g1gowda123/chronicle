#!/usr/bin/env python3
"""Verify Mode B (disk-stored JPEG q=82 & WebP q=70) accuracy, I/O latency, and k=5..16 knee on nlq_heldout24."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import statistics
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


def _read_nvme_bytes(path: Path, *, cold_cache: bool) -> bytes:
    """Read file bytes from NVMe, optionally dropping OS page cache via POSIX_FADV_DONTNEED."""
    with open(path, "rb") as f:
        if cold_cache and hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
            os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        return f.read()


def _bench_disk_archive_timing(
    queries_data: list[dict[str, Any]],
    file_paths_by_codec: dict[str, dict[str, dict[int, Path]]],
    tmap_pe: dict[str, np.ndarray],
    ks_sweep: tuple[int, ...] = (5, 6, 8, 12, 16),
    sample_per_clip: int = 2,
    repeats: int = 3,
) -> dict[str, Any]:
    """Measure warm-up-calibrated, interleaved NVMe read (warm & cold cache) + imdecode + L-14 GPU + CPU timing."""
    import open_clip
    import torch
    from PIL import Image

    m_pel, _, prep_pel = open_clip.create_model_and_transforms("PE-Core-L-14-336", pretrained="meta", device="cuda")
    m_pel.eval()
    tok_pel = open_clip.get_tokenizer("PE-Core-L-14-336")

    seen: dict[str, int] = {}
    bench_qs: list[dict[str, Any]] = []
    for qd in queries_data:
        c = qd["clip_uid"]
        if seen.get(c, 0) < sample_per_clip:
            seen[c] = seen.get(c, 0) + 1
            bench_qs.append(qd)

    # Explicit CUDA/PyTorch + codec warmup (discarded) before interleaved timing
    for w_i, qd in enumerate(bench_qs[:4]):
        cuid = qd["clip_uid"]
        pool = qd["pools"][8]
        codec = "jpeg_q82" if w_i % 2 == 0 else "webp_q70"
        imgs_bgr = [
            cv2.imdecode(np.frombuffer(file_paths_by_codec[codec][cuid][int(idx)].read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
            for idx in pool
        ]
        imgs_bgr = [im for im in imgs_bgr if im is not None]
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            _ = m_pel.encode_text(tok_pel([qd["query"].strip()]).to("cuda"))
            if imgs_bgr:
                batch = torch.stack([prep_pel(Image.fromarray(cv2.cvtColor(b, cv2.COLOR_BGR2RGB))) for b in imgs_bgr]).to("cuda")
                f = m_pel.encode_image(batch).float()
                _ = (f / f.norm(dim=-1, keepdim=True)).cpu()
        torch.cuda.synchronize()

    codecs = list(file_paths_by_codec.keys())
    raw_runs: dict[str, dict[int, list[dict[str, float]]]] = {c: {k: [] for k in ks_sweep} for c in codecs}

    for rep in range(repeats):
        codec_order = codecs if rep % 2 == 0 else list(reversed(codecs))
        for k_val in ks_sweep:
            for codec in codec_order:
                path_map = file_paths_by_codec[codec]
                t_io_cold = 0.0
                t_io_warm = 0.0
                t_gpu = 0.0
                t_cpu = 0.0
                for qd in bench_qs:
                    cuid = qd["clip_uid"]
                    ts = qd["ts"]
                    emb = qd["emb"]
                    tc0 = time.perf_counter()
                    z = _z_curve_for_query(emb, tmap_pe, qd["query"])
                    span = (ts[-1] - ts[0]) if len(ts) >= 2 else 0.0
                    gap = max(0.75, min(6.0, span / (max(1, k_val) * 14.0)))
                    pool = nms_select_indices(z, ts, k_val, min_gap_s=gap)
                    t_cpu += time.perf_counter() - tc0

                    # Cold page-cache NVMe read + imdecode
                    td_c0 = time.perf_counter()
                    imgs_bgr = []
                    for idx in pool:
                        raw = _read_nvme_bytes(path_map[cuid][int(idx)], cold_cache=True)
                        arr = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
                        if arr is not None:
                            imgs_bgr.append(arr)
                    t_io_cold += time.perf_counter() - td_c0

                    # Warm page-cache NVMe read + imdecode
                    td_w0 = time.perf_counter()
                    for idx in pool:
                        raw = _read_nvme_bytes(path_map[cuid][int(idx)], cold_cache=False)
                        _ = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
                    t_io_warm += time.perf_counter() - td_w0

                    tg0 = time.perf_counter()
                    q_strs = [qd["query"].strip(), *extract_terms(qd["query"])]
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
                        _ = m_pel.encode_text(tok_pel([s for s in q_strs if s]).to("cuda"))
                        if imgs_bgr:
                            batch = torch.stack(
                                [prep_pel(Image.fromarray(cv2.cvtColor(b, cv2.COLOR_BGR2RGB))) for b in imgs_bgr]
                            ).to("cuda")
                            f = m_pel.encode_image(batch).float()
                            _ = (f / f.norm(dim=-1, keepdim=True)).cpu()
                    torch.cuda.synchronize()
                    t_gpu += time.perf_counter() - tg0

                    tc1 = time.perf_counter()
                    _visual_otsu_span(emb, ts, float(ts[pool[0]]))
                    t_cpu += time.perf_counter() - tc1

                nq = max(1, len(bench_qs))
                raw_runs[codec][k_val].append({
                    "nvme_cold_read_imdecode_s": t_io_cold / nq,
                    "nvme_warm_read_imdecode_s": t_io_warm / nq,
                    "pe_l14_gpu_encode_s": t_gpu / nq,
                    "cpu_score_plus_otsu_s": t_cpu / nq,
                    "e2e_nvme_cold_s_per_query": (t_io_cold + t_gpu + t_cpu) / nq,
                    "e2e_nvme_warm_s_per_query": (t_io_warm + t_gpu + t_cpu) / nq,
                })

    timing: dict[str, Any] = {
        "sampled_queries": len(bench_qs),
        "repeats_interleaved": repeats,
        "scope": "Warm PE-Core-L-14-336 in VRAM (incl. Stage-2 L-14 query text encode); uses precomputed PE-Core-B-16 text embeddings (excl. 8.25 ms Stage-1 B16 text+CPU); NVMe btrfs SSD; excludes one-time model load, archive write, and unique candidate pre-encode.",
        "codecs": {},
    }
    for codec in codecs:
        timing["codecs"][codec] = {}
        for k_val in ks_sweep:
            runs = raw_runs[codec][k_val]
            timing["codecs"][codec][f"k{k_val}"] = {
                key: round(float(statistics.median([r[key] for r in runs])), 4) for key in runs[0]
            }
            timing["codecs"][codec][f"k{k_val}"]["gpu_runs_s"] = [round(r["pe_l14_gpu_encode_s"], 4) for r in runs]
            timing["codecs"][codec][f"k{k_val}"]["e2e_cold_runs_s"] = [
                round(r["e2e_nvme_cold_s_per_query"], 4) for r in runs
            ]
    del m_pel, prep_pel, tok_pel
    torch.cuda.empty_cache()
    return timing


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, default=Path("/home/g1/data/ego4d/nlq_heldout24.json"))
    parser.add_argument("--cache-npz", type=Path, default=Path("runs/nlq/cache/nlq_heldout24_pecore.npz"))
    parser.add_argument("--clips-dir", type=Path, default=Path("/home/g1/data/ego4d/v2/clips"))
    parser.add_argument("--mp4-rerank-json", type=Path, default=Path("runs/nlq/nlq_heldout24_rerank_large.json"))
    parser.add_argument("--archive-dir", type=Path, default=Path("runs/nlq/cache/mode_b_nvme_tmp"))
    parser.add_argument("--out", type=Path, default=Path("runs/nlq/nlq_heldout24_mode_b_archive.json"))
    args = parser.parse_args()

    by_clip = load_nlq_queries(args.annotations)
    npz = np.load(args.cache_npz, allow_pickle=True)
    tkeys = npz["text_keys__pecore_b16"].tolist()
    tembs = npz["text_embs__pecore_b16"].astype(np.float32)
    tmap_pe = {k: tembs[i] for i, k in enumerate(tkeys)}
    cfg = SporeConfig()

    ks_sweep = (5, 6, 8, 12, 16)
    queries_data: list[dict[str, Any]] = []
    needed_by_clip: dict[str, set[int]] = {}
    ts_by_clip: dict[str, list[float]] = {}
    all_texts: set[str] = set()
    for cuid, qs in by_clip.items():
        ts = npz[f"{cuid}__ts"].tolist()
        ts_by_clip[cuid] = ts
        emb = npz[f"{cuid}__pecore_b16"]
        span = (ts[-1] - ts[0]) if len(ts) >= 2 else 0.0
        needed_by_clip.setdefault(cuid, set())
        for q in qs:
            z = _z_curve_for_query(emb, tmap_pe, q.query)
            pools = {k: nms_select_indices(z, ts, k, min_gap_s=max(0.75, min(6.0, span / (k * 14.0)))) for k in ks_sweep}
            for pl in pools.values():
                for idx in pl:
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
                    "pools": pools,
                }
            )

    uniq_texts = sorted(t for t in all_texts if t)
    tmp_dir = args.archive_dir
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    fs_type = subprocess.check_output(["df", "-T", str(tmp_dir)], text=True).splitlines()[-1].split()[1]
    try:
        dec_bgrs_jpg: dict[str, dict[int, np.ndarray]] = {}
        dec_bgrs_wbp: dict[str, dict[int, np.ndarray]] = {}
        disk_paths: dict[str, dict[str, dict[int, Path]]] = {"jpeg_q82": {}, "webp_q70": {}}
        jpg_bytes_list: list[int] = []
        wbp_bytes_list: list[int] = []

        for c_i, (cuid, idxs) in enumerate(needed_by_clip.items(), 1):
            decoded = _decode_needed_indices(
                args.clips_dir / f"{cuid}.mp4", ts_by_clip[cuid], sorted(idxs), max_width=cfg.max_width
            )
            dec_bgrs_jpg[cuid] = {}
            dec_bgrs_wbp[cuid] = {}
            disk_paths["jpeg_q82"][cuid] = {}
            disk_paths["webp_q70"][cuid] = {}
            cdir_j = tmp_dir / "jpg" / cuid
            cdir_w = tmp_dir / "webp" / cuid
            cdir_j.mkdir(parents=True, exist_ok=True)
            cdir_w.mkdir(parents=True, exist_ok=True)
            for idx, bgr in decoded.items():
                ok_j, buf_j = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(cfg.context_quality)])
                if ok_j:
                    jp = cdir_j / f"{idx}.jpg"
                    raw_j = buf_j.tobytes()
                    with open(jp, "wb") as jf:
                        jf.write(raw_j)
                        jf.flush()
                        os.fsync(jf.fileno())
                    disk_paths["jpeg_q82"][cuid][idx] = jp
                    jpg_bytes_list.append(len(raw_j))
                    img_j = cv2.imdecode(np.frombuffer(raw_j, dtype=np.uint8), cv2.IMREAD_COLOR)
                    if img_j is not None:
                        dec_bgrs_jpg[cuid][idx] = img_j
                ok_w, buf_w = cv2.imencode(".webp", bgr, [int(cv2.IMWRITE_WEBP_QUALITY), 70])
                if ok_w:
                    wp = cdir_w / f"{idx}.webp"
                    raw_w = buf_w.tobytes()
                    with open(wp, "wb") as wf:
                        wf.write(raw_w)
                        wf.flush()
                        os.fsync(wf.fileno())
                    disk_paths["webp_q70"][cuid][idx] = wp
                    wbp_bytes_list.append(len(raw_w))
                    img_w = cv2.imdecode(np.frombuffer(raw_w, dtype=np.uint8), cv2.IMREAD_COLOR)
                    if img_w is not None:
                        dec_bgrs_wbp[cuid][idx] = img_w
            if c_i % 6 == 0 or c_i == len(needed_by_clip):
                print(f"[mode-b] prepared disk archive {c_i}/{len(needed_by_clip)} clips", flush=True)

        # Measure real warm-model cold-query disk read + imdecode + L-14 GPU encode latency
        disk_timing = _bench_disk_archive_timing(queries_data, disk_paths, tmap_pe, ks_sweep=ks_sweep, sample_per_clip=2)
        print(f"[mode-b-timing] {json.dumps(disk_timing)}", flush=True)

        # Evaluate full n=359 accuracy under BOTH JPEG q=82 and WebP q=70 recompressed pixels
        mp4_rows = json.loads(args.mp4_rerank_json.read_text(encoding="utf-8"))["rows"]
        codec_results: dict[str, Any] = {}
        boot_rows: list[dict[str, Any]] = [
            {
                "clip_uid": r["clip_uid"],
                "query_id": r["query_id"],
                "gt_window": r["gt_window"],
                "methods": {
                    "mp4_k5_plus_b16": {
                        "any_hit_5": bool(r["variants"]["k5_pe_l14_plus_b16"]["any_hit_5"]),
                        "r1_hit": bool(r["variants"]["k5_pe_l14_plus_b16"]["r1_hit"]),
                        "r1_pm4_03": bool(r["variants"]["k5_pe_l14_plus_b16"]["r1_pm4_03"]),
                        "r1_otsu_03": bool(r["variants"]["k5_pe_l14_plus_b16"]["r1_otsu_03"]),
                        "r1_otsu_05": bool(r["variants"]["k5_pe_l14_plus_b16"]["r1_otsu_05"]),
                    },
                    "mp4_k16_plus_b16": {
                        "any_hit_5": bool(r["variants"]["k16_pe_l14_plus_b16"]["any_hit_5"]),
                        "r1_hit": bool(r["variants"]["k16_pe_l14_plus_b16"]["r1_hit"]),
                        "r1_pm4_03": bool(r["variants"]["k16_pe_l14_plus_b16"]["r1_pm4_03"]),
                        "r1_otsu_03": bool(r["variants"]["k16_pe_l14_plus_b16"]["r1_otsu_03"]),
                        "r1_otsu_05": bool(r["variants"]["k16_pe_l14_plus_b16"]["r1_otsu_05"]),
                    },
                    "mp4_k16_l14": {
                        "any_hit_5": bool(r["variants"]["k16_pe_l14"]["any_hit_5"]),
                        "r1_hit": bool(r["variants"]["k16_pe_l14"]["r1_hit"]),
                        "r1_pm4_03": bool(r["variants"]["k16_pe_l14"]["r1_pm4_03"]),
                        "r1_otsu_03": bool(r["variants"]["k16_pe_l14"]["r1_otsu_03"]),
                        "r1_otsu_05": bool(r["variants"]["k16_pe_l14"]["r1_otsu_05"]),
                    },
                },
            }
            for r in mp4_rows
        ]

        for cname, bgr_map in (("jpeg_q82", dec_bgrs_jpg), ("webp_q70", dec_bgrs_wbp)):
            fmap_pel, tmap_pel, enc_s = _embed_candidates("PE-Core-L-14-336", "meta", bgr_map, uniq_texts, batch_size=16)
            sweep_variants = [f"k{k}_plus_b16" for k in ks_sweep] + ["k16_l14"]
            c_summary: dict[str, Any] = {}
            for vname in sweep_variants:
                is_l14_only = vname == "k16_l14"
                k_val = 16 if is_l14_only else int(vname.split("_")[0][1:])
                mkey = f"{cname}_{vname}"
                for qi, qd in enumerate(queries_data):
                    cuid = qd["clip_uid"]
                    ts = qd["ts"]
                    z = qd["z"]
                    pool = qd["pools"][k_val]
                    z_b16 = _pool_z_norm(np.array([float(z[i]) for i in pool], dtype=np.float32))
                    z_pel = _pool_z_norm(_cand_raw_scores(pool, fmap_pel[cuid], tmap_pel, qd["query"]))
                    comb = z_pel if is_l14_only else (0.5 * z_b16 + 1.0 * z_pel)
                    sorted_pos = sorted(range(len(pool)), key=lambda i: float(comb[i]), reverse=True)
                    ordered = [pool[i] for i in sorted_pos]
                    margin_12 = (
                        float(comb[sorted_pos[0]] - comb[sorted_pos[1]]) if len(sorted_pos) >= 2 else 0.0
                    )
                    top5 = ordered[:5]
                    gs, ge = qd["gt_start_s"], qd["gt_end_s"]
                    p1 = float(ts[top5[0]])
                    t4 = temporal_iou(max(0.0, p1 - 4.0), p1 + 4.0, gs, ge)
                    ao, bo = _visual_otsu_span(qd["emb"], ts, p1)
                    to = temporal_iou(ao, bo, gs, ge)
                    boot_rows[qi]["methods"][mkey] = {
                        "any_hit_5": any((gs - 1.5) <= float(ts[i]) <= (ge + 1.5) for i in top5),
                        "r1_hit": (gs - 1.5) <= p1 <= (ge + 1.5),
                        "r1_pm4_03": t4 >= 0.3,
                        "r1_otsu_03": to >= 0.3,
                        "r1_otsu_05": to >= 0.5,
                        "pred_t": round(p1, 3),
                        "margin_12": round(margin_12, 4),
                    }
                nq = len(queries_data)
                c_summary[vname] = {
                    m: round(sum(1 for r in boot_rows if r["methods"][mkey][m]) / nq, 4)
                    for m in ("any_hit_5", "r1_hit", "r1_pm4_03", "r1_otsu_03", "r1_otsu_05")
                }
            codec_results[cname] = {"encode_unique_s": round(enc_s, 2), "summary": c_summary}
            print(f"[{cname}] {json.dumps(c_summary)}", flush=True)

        boot_deltas = {}
        for pair_a, pair_b in (
            ("jpeg_q82_k5_plus_b16", "mp4_k5_plus_b16"),
            ("webp_q70_k5_plus_b16", "mp4_k5_plus_b16"),
            ("webp_q70_k5_plus_b16", "jpeg_q82_k5_plus_b16"),
            ("jpeg_q82_k16_plus_b16", "mp4_k16_plus_b16"),
            ("jpeg_q82_k16_l14", "mp4_k16_l14"),
            ("jpeg_q82_k16_plus_b16", "jpeg_q82_k5_plus_b16"),
            ("jpeg_q82_k8_plus_b16", "jpeg_q82_k5_plus_b16"),
            ("jpeg_q82_k8_plus_b16", "mp4_k5_plus_b16"),
        ):
            boot_deltas[f"{pair_a}_minus_{pair_b}"] = {
                m: cluster_bootstrap_delta(boot_rows, pair_a, pair_b, m, B=10000, seed=42)
                for m in ("any_hit_5", "r1_hit", "r1_pm4_03", "r1_otsu_03", "r1_otsu_05")
            }

        payload = {
            "provenance": {
                "git_head": _git_head(),
                "script": "scripts/eval_nlq_mode_b_archive.py",
                "script_sha256_16": _sha256_short(Path(__file__)),
            },
            "archive_filesystem": fs_type,
            "unique_candidates": sum(len(v) for v in needed_by_clip.values()),
            "mean_jpeg_q82_kb_over_unique": round(float(np.mean(jpg_bytes_list)) / 1024.0, 2),
            "mean_webp_q70_kb_over_unique": round(float(np.mean(wbp_bytes_list)) / 1024.0, 2),
            "disk_e2e_timing": disk_timing,
            "codecs": codec_results,
            "bootstrap_deltas": boot_deltas,
            "rows": boot_rows,
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
