#!/usr/bin/env python3
"""Pre-registered VideoCLIP-XL-v2 Stage-2 & fusion probe on nlq_dev6 (zero Ego4D, no grid sweep)."""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
import types
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import packaging.version
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

VCXL_DIR = Path("/home/g1/.cache/videoclip_xl")

from chronicle.perception.spore_parsing import extract_terms  # noqa: E402
from chronicle.perception.spore_utils import (  # noqa: E402
    causal_z_curve,
    temporal_nms_indices,
    visual_otsu_span,
)
from scripts.eval_nlq import load_nlq_queries, temporal_iou  # noqa: E402
from scripts.eval_nlq_baselines import cluster_bootstrap_delta  # noqa: E402

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 1, 3)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 1, 3)


def _load_videoclip_xl(weights_path: Path, device: str = "cuda") -> tuple[Any, Any]:
    if "pkg_resources" not in sys.modules:
        pkg_res = types.ModuleType("pkg_resources")
        pkg_res.packaging = packaging  # type: ignore[attr-defined]
        sys.modules["pkg_resources"] = pkg_res
    if str(VCXL_DIR) not in sys.path:
        sys.path.insert(0, str(VCXL_DIR))
    from modeling import VideoCLIP_XL  # type: ignore[import-not-found]
    from utils.text_encoder import text_encoder  # type: ignore[import-not-found]

    model = VideoCLIP_XL()
    state = torch.load(str(weights_path), map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model = model.eval().to(device=device)
    return model, text_encoder


def _decode_rgb_fps(mp4_path: Path, target_fps: float = 2.0, size: int = 224) -> tuple[np.ndarray, np.ndarray]:
    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open {mp4_path}")
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if src_fps <= 0:
        src_fps = 30.0
    step = max(1, int(round(src_fps / target_fps)))
    frames: list[np.ndarray] = []
    ts_list: list[float] = []
    idx = 0
    try:
        while True:
            if not cap.grab():
                break
            if idx % step == 0:
                ok, bgr = cap.retrieve()
                if ok and bgr is not None:
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    frames.append(cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA))
                    ts_list.append(idx / src_fps)
            idx += 1
    finally:
        cap.release()
    return np.asarray(frames, dtype=np.uint8), np.asarray(ts_list, dtype=np.float32)


def _encode_burst_windows(
    model: Any,
    frames_rgb: np.ndarray,
    starts: list[int],
    *,
    win_len: int = 8,
    batch_size: int = 16,
    reverse_order: bool = False,
) -> np.ndarray:
    chunks: list[np.ndarray] = []
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
        for i in range(0, len(starts), batch_size):
            sub_s = starts[i : i + batch_size]
            if reverse_order:
                vid = np.stack([frames_rgb[s : s + win_len][::-1] for s in sub_s], axis=0).astype(np.float32)
            else:
                vid = np.stack([frames_rgb[s : s + win_len] for s in sub_s], axis=0).astype(np.float32)
            vid = (vid / 255.0 - MEAN) / STD
            vid_t = torch.from_numpy(np.transpose(vid, (0, 1, 4, 2, 3))).to("cuda", dtype=torch.float16)
            vf = model.vision_model.get_vid_features(vid_t).float()
            vf = vf / (vf.norm(dim=-1, keepdim=True) + 1e-8)
            chunks.append(vf.cpu().numpy().astype(np.float16))
    torch.cuda.synchronize()
    return np.vstack(chunks)


def _measure_ondemand_burst_latency(
    model: Any,
    txt_enc: Any,
    mp4_path: Path,
    cand_ts: list[float],
    query: str,
    *,
    win_len: int = 8,
    span_s: float = 4.0,
) -> dict[str, float]:
    """Benchmark on-demand MP4 burst decode + GPU forward for top-K (16) windows."""
    cap = cv2.VideoCapture(str(mp4_path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if fps <= 0:
        fps = 30.0
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    td0 = time.perf_counter()
    bursts: list[np.ndarray] = []
    try:
        for ct in cand_ts:
            t0 = max(0.0, float(ct) - span_s / 2.0)
            t1 = min(n_frames / fps, t0 + span_s)
            f_start = max(0, int(round(t0 * fps)))
            f_end = max(f_start + 1, min(n_frames - 1, int(round(t1 * fps))))
            step = max(1, (f_end - f_start) // win_len)
            cap.set(cv2.CAP_PROP_POS_FRAMES, f_start)
            sub: list[np.ndarray] = []
            pos = f_start
            while len(sub) < win_len and pos <= f_end:
                if (pos - f_start) % step == 0:
                    ok, bgr = cap.read()
                    if ok and bgr is not None:
                        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                        sub.append(cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA))
                else:
                    if not cap.grab():
                        break
                pos += 1
            while len(sub) < win_len and sub:
                sub.append(sub[-1])
            if sub:
                bursts.append(np.asarray(sub[:win_len], dtype=np.uint8))
    finally:
        cap.release()
    decode_s = time.perf_counter() - td0

    tg0 = time.perf_counter()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
        tok = txt_enc.tokenize([query], truncate=True).cuda()
        tf = model.text_model.encode_text(tok).float()
        tf = tf / (tf.norm(dim=-1, keepdim=True) + 1e-8)
        vid = (np.stack(bursts, axis=0).astype(np.float32) / 255.0 - MEAN) / STD
        vid_t = torch.from_numpy(np.transpose(vid, (0, 1, 4, 2, 3))).to("cuda", dtype=torch.float16)
        vf = model.vision_model.get_vid_features(vid_t).float()
        vf = vf / (vf.norm(dim=-1, keepdim=True) + 1e-8)
        _ = (vf @ tf.T).cpu()
    torch.cuda.synchronize()
    gpu_s = time.perf_counter() - tg0
    return {
        "k_windows": len(bursts),
        "decode_s": round(decode_s, 4),
        "gpu_s": round(gpu_s, 4),
        "total_s": round(decode_s + gpu_s, 4),
    }


def _z(x: np.ndarray, min_std: float = 0.012) -> np.ndarray:
    return (x - float(x.mean())) / max(min_std, float(x.std()))


def _interp_curve(win_ts: np.ndarray, vals: np.ndarray, ts: np.ndarray) -> np.ndarray:
    return np.interp(ts, win_ts, vals).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, default=Path("/home/g1/data/ego4d/nlq_dev6.json"))
    parser.add_argument("--clips-dir", type=Path, default=Path("/home/g1/data/ego4d/v2/clips"))
    parser.add_argument("--cache-l14", type=Path, default=Path("runs/nlq/cache/nlq_dev6_pel14_dense.npz"))
    parser.add_argument(
        "--vcxl-weights",
        type=Path,
        default=Path("/home/g1/.cache/videoclip_xl/VideoCLIP-XL-v2.bin"),
    )
    parser.add_argument("--cache-vcxl", type=Path, default=Path("runs/nlq/cache/nlq_dev6_vcxl_v2.npz"))
    parser.add_argument("--out", type=Path, default=Path("runs/nlq/nlq_dev6_videoclipxl.json"))
    args = parser.parse_args()

    by_clip = load_nlq_queries(args.annotations)
    clip_uids = sorted(by_clip.keys())
    text_list = sorted({q.query.strip() for qs in by_clip.values() for q in qs if q.query.strip()})

    provenance = {
        "model": "alibaba-pai/VideoCLIP-XL-v2",
        "commit": "552b698005f54886fb94dd534e4968fd20e4fbf2",
        "license": "cc-by-nc-sa-4.0",
        "pretraining_note": (
            "v1 trained on VILD (Panda-70M, VidLN-Kinetics; zero Ego4D); v2 card states 'uses more new data' "
            "without enumerating the delta, so v2 provenance stays flagged pending verification if positive."
        ),
        "split": "nlq_dev6_only",
        "burst_mapping": "8 frames @ 2 fps (4.0 s window), stride 4 frames (2.0 s), timestamp = window midpoint; interpolated onto PE-Core-L-14 dense timestamps.",
    }

    if args.cache_vcxl.exists():
        vc_npz = np.load(args.cache_vcxl, allow_pickle=True)
        ingest_stats = json.loads(str(vc_npz["meta_json"].item()))
    else:
        t0 = time.perf_counter()
        model, txt_enc = _load_videoclip_xl(args.vcxl_weights, device="cuda")
        load_s = time.perf_counter() - t0

        t_embs: dict[str, np.ndarray] = {}
        tt0 = time.perf_counter()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            for i in range(0, len(text_list), 64):
                sub = text_list[i : i + 64]
                tok = txt_enc.tokenize(sub, truncate=True).cuda()
                tf = model.text_model.encode_text(tok).float()
                tf = tf / (tf.norm(dim=-1, keepdim=True) + 1e-8)
                for s, v in zip(sub, tf.cpu().numpy(), strict=True):
                    t_embs[s] = v.astype(np.float32)
        torch.cuda.synchronize()
        text_ms_per_q = (time.perf_counter() - tt0) * 1000.0 / max(1, len(text_list))

        save_dict: dict[str, Any] = {
            "text_keys": np.array(text_list, dtype=object),
            "text_embs": np.stack([t_embs[t] for t in text_list]).astype(np.float16),
        }

        tot_dec_s = tot_enc_s = tot_clip_s = 0.0
        tot_windows = 0
        dim = 0
        ondemand_samples: list[dict[str, float]] = []
        l14_tmp = np.load(args.cache_l14, allow_pickle=True)
        tmap_tmp = {
            k: l14_tmp["text_embs__pel14"].astype(np.float32)[i]
            for i, k in enumerate(l14_tmp["text_keys__pel14"].tolist())
        }

        for cuid in clip_uids:
            td0 = time.perf_counter()
            frames_rgb, f_ts = _decode_rgb_fps(args.clips_dir / f"{cuid}.mp4", target_fps=2.0, size=224)
            tot_dec_s += time.perf_counter() - td0
            tot_clip_s += float(f_ts[-1] - f_ts[0]) if len(f_ts) >= 2 else 0.0

            win_len, stride = 8, 4  # 4.0s windows @ 2fps every 2.0s
            starts = list(range(0, max(1, len(frames_rgb) - win_len + 1), stride))
            if not starts or starts[-1] + win_len < len(frames_rgb):
                starts.append(max(0, len(frames_rgb) - win_len))
            win_ts = np.asarray([float(f_ts[min(len(f_ts) - 1, s + win_len // 2)]) for s in starts], dtype=np.float32)

            te0 = time.perf_counter()
            mat = _encode_burst_windows(model, frames_rgb, starts, win_len=win_len, batch_size=16, reverse_order=False)
            tot_enc_s += time.perf_counter() - te0
            # Reversed-frame permutation control to test temporal-order sensitivity vs bag-of-frames
            mat_rev = _encode_burst_windows(model, frames_rgb, starts, win_len=win_len, batch_size=16, reverse_order=True)

            dim = int(mat.shape[1])
            tot_windows += len(starts)
            save_dict[f"{cuid}__emb"] = mat
            save_dict[f"{cuid}__emb_rev"] = mat_rev
            save_dict[f"{cuid}__win_ts"] = win_ts

            # Benchmark on-demand MP4 burst latency on 2 queries per clip (k=16)
            ts_l = l14_tmp[f"{cuid}__ts"].astype(np.float32).tolist()
            emb_l = l14_tmp[f"{cuid}__pel14"].astype(np.float32)
            span_l = ts_l[-1] - ts_l[0]
            for q in by_clip[cuid][:2]:
                zl = causal_z_curve(emb_l, tmap_tmp.get(q.query.strip()), [tmap_tmp[t] for t in extract_terms(q.query) if t in tmap_tmp])
                c_idx = temporal_nms_indices(zl, ts_l, 16, min_gap_s=max(0.75, min(6.0, span_l / (16 * 14.0))))
                ondemand_samples.append(
                    _measure_ondemand_burst_latency(model, txt_enc, args.clips_dir / f"{cuid}.mp4", [ts_l[j] for j in c_idx], q.query)
                )
            print(f"[vcxl] {cuid[:8]}: frames={len(frames_rgb)} windows={len(starts)} dim={dim}", flush=True)

        peak_vram_mb = round(float(torch.cuda.max_memory_allocated()) / (1024**2), 1)
        fp16_mib_hr = round((tot_windows * dim * 2) / (1024**2) / (tot_clip_s / 3600.0), 2)
        ingest_stats = {
            "model_load_s": round(load_s, 2),
            "text_ms_per_query_batched": round(text_ms_per_q, 2),
            "total_clip_s": round(tot_clip_s, 1),
            "total_windows": tot_windows,
            "embed_dim": dim,
            "decode_s": round(tot_dec_s, 2),
            "encode_s": round(tot_enc_s, 2),
            "total_ingest_s": round(tot_dec_s + tot_enc_s, 2),
            "realtime_factor": round(tot_clip_s / max(0.01, tot_dec_s + tot_enc_s), 2),
            "encode_only_rt": round(tot_clip_s / max(0.01, tot_enc_s), 2),
            "ms_per_window_gpu": round(tot_enc_s * 1000.0 / max(1, tot_windows), 2),
            "peak_vram_mb": peak_vram_mb,
            "fp16_mib_per_hr": fp16_mib_hr,
            "ondemand_k16_median_s": round(float(np.median([x["total_s"] for x in ondemand_samples])), 4),
            "ondemand_k16_decode_median_s": round(float(np.median([x["decode_s"] for x in ondemand_samples])), 4),
            "ondemand_k16_gpu_median_s": round(float(np.median([x["gpu_s"] for x in ondemand_samples])), 4),
        }
        save_dict["meta_json"] = np.array(json.dumps(ingest_stats), dtype=object)
        args.cache_vcxl.parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.cache_vcxl, **save_dict)
        del model
        gc.collect()
        torch.cuda.empty_cache()
        vc_npz = np.load(args.cache_vcxl, allow_pickle=True)

    tmap_vc = {k: vc_npz["text_embs"].astype(np.float32)[i] for i, k in enumerate(vc_npz["text_keys"].tolist())}
    l14_npz = np.load(args.cache_l14, allow_pickle=True)
    tmap_l14 = {
        k: l14_npz["text_embs__pel14"].astype(np.float32)[i]
        for i, k in enumerate(l14_npz["text_keys__pel14"].tolist())
    }

    items: list[dict[str, Any]] = []
    for cuid in clip_uids:
        ts_l14 = l14_npz[f"{cuid}__ts"].astype(np.float32)
        emb_l14 = l14_npz[f"{cuid}__pel14"].astype(np.float32)
        win_ts = vc_npz[f"{cuid}__win_ts"].astype(np.float32)
        emb_vc = vc_npz[f"{cuid}__emb"].astype(np.float32)
        emb_rev = vc_npz[f"{cuid}__emb_rev"].astype(np.float32)
        for q in by_clip[cuid]:
            qtxt = q.query.strip()
            tvecs = [tmap_l14[t] for t in extract_terms(qtxt) if t in tmap_l14]
            zl = causal_z_curve(emb_l14, tmap_l14.get(qtxt), tvecs)
            z_vc = _interp_curve(win_ts, _z(emb_vc @ tmap_vc[qtxt]), ts_l14)
            z_rev = _interp_curve(win_ts, _z(emb_rev @ tmap_vc[qtxt]), ts_l14)
            items.append({
                "clip_uid": cuid,
                "query_id": q.query_id,
                "gs": float(q.gt_start_s),
                "ge": float(q.gt_end_s),
                "ts": ts_l14.tolist(),
                "emb_l14": emb_l14,
                "zl": zl,
                "z_vc": z_vc,
                "z_rev": z_rev,
            })

    n = float(len(items))
    rows_out: list[dict[str, Any]] = [{"clip_uid": it["clip_uid"], "methods": {}} for it in items]

    def _eval(name: str, fn: Any, *, rerank_k: int | None = None) -> dict[str, float]:
        r1 = any5 = o3 = o5 = oracle_o3 = oracle_r1 = 0
        for r_idx, it in enumerate(items):
            ts = it["ts"]
            span = ts[-1] - ts[0]
            g5 = max(0.75, min(6.0, span / (5 * 14.0)))
            gs, ge = it["gs"], it["ge"]
            if rerank_k is None:
                z = fn(it)
                i5 = temporal_nms_indices(z, ts, 5, min_gap_s=g5)
            else:
                gk = max(0.75, min(6.0, span / (rerank_k * 14.0)))
                cand = temporal_nms_indices(it["zl"], ts, rerank_k, min_gap_s=gk)
                oracle_r1 += int(any((gs - 1.5) <= float(ts[j]) <= (ge + 1.5) for j in cand))
                oracle_o3 += int(
                    any(
                        temporal_iou(*visual_otsu_span(it["emb_l14"], ts, float(ts[j]), local_window_s=30.0, max_half_s=18.0), gs, ge) >= 0.3
                        for j in cand
                    )
                )
                z_mod = fn(it)
                i5 = sorted(cand, key=lambda idx: float(z_mod[idx]), reverse=True)[:5]
            p1 = float(ts[i5[0]])
            h1 = int((gs - 1.5) <= p1 <= (ge + 1.5))
            a5 = int(any((gs - 1.5) <= float(ts[j]) <= (ge + 1.5) for j in i5))
            ao, bo = visual_otsu_span(it["emb_l14"], ts, p1, local_window_s=30.0, max_half_s=18.0)
            ti = temporal_iou(ao, bo, gs, ge)
            v3 = int(ti >= 0.3)
            v5 = int(ti >= 0.5)
            r1 += h1
            any5 += a5
            o3 += v3
            o5 += v5
            rows_out[r_idx]["methods"][name] = {"r1_hit": h1, "any_hit_5": a5, "r1_03": v3, "r1_05": v5}
        res = {
            "r1_hit": round(r1 / n, 4),
            "any_hit_5": round(any5 / n, 4),
            "r1_otsu_03": round(o3 / n, 4),
            "r1_otsu_05": round(o5 / n, 4),
        }
        if rerank_k is not None:
            res[f"oracle_cand_{rerank_k}_hit"] = round(oracle_r1 / n, 4)
            res[f"oracle_cand_{rerank_k}_otsu_03"] = round(oracle_o3 / n, 4)
        return res

    # Strictly pre-registered variants (no weight grid sweep)
    specs = [
        ("dense_l14_otsu30_ref", lambda it: it["zl"], None),
        ("vcxl_v2_only", lambda it: it["z_vc"], None),
        ("vcxl_v2_reversed_ctrl", lambda it: it["z_rev"], None),
        ("fusion_l14_plus_0.5_vcxl", lambda it: it["zl"] + 0.5 * it["z_vc"], None),
        ("rk16_l14_plus_0.5_vcxl", lambda it: it["zl"] + 0.5 * it["z_vc"], 16),
        ("rk16_vcxl_pure", lambda it: it["z_vc"], 16),
        ("rk16_vcxl_reversed_ctrl", lambda it: it["z_rev"], 16),
        ("rk32_l14_plus_0.5_vcxl", lambda it: it["zl"] + 0.5 * it["z_vc"], 32),
        ("rk64_l14_plus_0.5_vcxl", lambda it: it["zl"] + 0.5 * it["z_vc"], 64),
    ]
    results = {name: _eval(name, fn, rerank_k=rk) for name, fn, rk in specs}
    bootstrap = {
        f"{name}_minus_ref": {
            m: cluster_bootstrap_delta(rows_out, name, "dense_l14_otsu30_ref", m, B=10000)
            for m in ("r1_hit", "any_hit_5", "r1_03", "r1_05")
        }
        for name, _, _ in specs
        if name != "dense_l14_otsu30_ref"
    }

    out = {"provenance": provenance, "ingest_stats": ingest_stats, "results": results, "bootstrap": bootstrap}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print("[ingest]", json.dumps(ingest_stats))
    for k, v in results.items():
        print(f"  {k:28s}: {v}")
    for k in ("vcxl_v2_only_minus_ref", "fusion_l14_plus_0.5_vcxl_minus_ref", "rk16_l14_plus_0.5_vcxl_minus_ref"):
        print(f"[boot {k}]", json.dumps(bootstrap[k]))


if __name__ == "__main__":
    main()
