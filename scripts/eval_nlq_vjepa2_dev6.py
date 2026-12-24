#!/usr/bin/env python3
"""Feasibility probe of self-supervised V-JEPA 2 temporal world-model features on nlq_dev6."""

from __future__ import annotations

import argparse
import gc
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

VJEPA_HUB = Path("/home/g1/.cache/torch/hub/facebookresearch_vjepa2_main")
if str(VJEPA_HUB) not in sys.path:
    sys.path.insert(0, str(VJEPA_HUB))

from src.hub.backbones import _make_vjepa2_model  # noqa: E402

from scripts.eval_nlq import load_nlq_queries, temporal_iou  # noqa: E402
from scripts.eval_nlq_baselines import nms_select_indices  # noqa: E402
from scripts.eval_nlq_vlm_reader_ablation import _visual_otsu_span, _z_curve_for_query  # noqa: E402

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1, 1)
ACTION_QUERY_RE = re.compile(
    r"\b(before|after|when|while|did|put|pick|place|take|drop|open|close|pour|cut|slice|remove|arrange|walk|throw|wash|add|interact)\b",
    re.I,
)


def load_vjepa2_from_hf_safetensors(
    safetensors_path: Path, *, device: str = "cuda", dtype: torch.dtype = torch.float16
) -> tuple[torch.nn.Module, torch.nn.Module]:
    """Load HF VJEPA2Model safetensors strictly into Meta's encoder + predictor."""
    sd_hf = load_file(str(safetensors_path))
    enc_sd: dict[str, torch.Tensor] = {}
    pred_sd: dict[str, torch.Tensor] = {}
    for k, v in sd_hf.items():
        if k.startswith("encoder.embeddings.patch_embeddings.proj."):
            enc_sd["patch_embed.proj." + k.split(".")[-1]] = v
        elif k.startswith("encoder.layernorm."):
            enc_sd["norm." + k.split(".")[-1]] = v
        elif k.startswith("encoder.layer."):
            parts = k.split(".")
            idx = parts[2]
            rest = ".".join(parts[3:])
            if rest.startswith(("norm1.", "norm2.", "mlp.")):
                enc_sd[f"blocks.{idx}.{rest}"] = v
            elif rest.startswith("attention.proj."):
                enc_sd[f"blocks.{idx}.attn.proj." + parts[-1]] = v
        elif k.startswith("predictor.embeddings.predictor_embeddings."):
            pred_sd["predictor_embed." + k.split(".")[-1]] = v
        elif k == "predictor.embeddings.mask_tokens":
            for m in range(v.shape[0]):
                pred_sd[f"mask_tokens.{m}"] = v[m]
        elif k.startswith("predictor.layernorm."):
            pred_sd["predictor_norm." + k.split(".")[-1]] = v
        elif k.startswith("predictor.proj."):
            pred_sd["predictor_proj." + k.split(".")[-1]] = v
        elif k.startswith("predictor.layer."):
            parts = k.split(".")
            idx = parts[2]
            rest = ".".join(parts[3:])
            if rest.startswith(("norm1.", "norm2.", "mlp.")):
                pred_sd[f"predictor_blocks.{idx}.{rest}"] = v
            elif rest.startswith("attention.proj."):
                pred_sd[f"predictor_blocks.{idx}.attn.proj." + parts[-1]] = v

    for idx in range(24):
        for wb in ("weight", "bias"):
            enc_sd[f"blocks.{idx}.attn.qkv.{wb}"] = torch.cat(
                [
                    sd_hf[f"encoder.layer.{idx}.attention.query.{wb}"],
                    sd_hf[f"encoder.layer.{idx}.attention.key.{wb}"],
                    sd_hf[f"encoder.layer.{idx}.attention.value.{wb}"],
                ],
                dim=0,
            )
    for idx in range(12):
        for wb in ("weight", "bias"):
            pred_sd[f"predictor_blocks.{idx}.attn.qkv.{wb}"] = torch.cat(
                [
                    sd_hf[f"predictor.layer.{idx}.attention.query.{wb}"],
                    sd_hf[f"predictor.layer.{idx}.attention.key.{wb}"],
                    sd_hf[f"predictor.layer.{idx}.attention.value.{wb}"],
                ],
                dim=0,
            )

    enc, pred = _make_vjepa2_model(model_name="vit_large", img_size=256, num_frames=64, pretrained=False)
    enc.load_state_dict(enc_sd, strict=True)
    pred.load_state_dict(pred_sd, strict=True)
    return enc.eval().to(device=device, dtype=dtype), pred.eval().to(device=device, dtype=dtype)


def decode_clip_at_fps(mp4_path: Path, target_fps: float = 4.0, size: int = 256) -> tuple[np.ndarray, np.ndarray]:
    """Decode sequential frames at ~target_fps resized to (size, size) uint8 RGB."""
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
    while True:
        ok = cap.grab()
        if not ok:
            break
        if idx % step == 0:
            ok_ret, bgr = cap.retrieve()
            if ok_ret and bgr is not None:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                resized = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
                frames.append(resized)
                ts_list.append(idx / src_fps)
        idx += 1
    cap.release()
    return np.asarray(frames, dtype=np.uint8), np.asarray(ts_list, dtype=np.float32)


def extract_vjepa_clip_signals(
    enc: torch.nn.Module,
    pred: torch.nn.Module,
    frames_rgb: np.ndarray,
    frame_ts: np.ndarray,
    *,
    win_frames: int = 16,
    stride_frames: int = 12,
    batch_size: int = 8,
    device: str = "cuda",
) -> dict[str, np.ndarray]:
    """Run causal 16-frame V-JEPA 2 windows (context=tubelets 0..5, target=6..7) across a clip."""
    n_f = len(frames_rgb)
    starts = list(range(0, max(1, n_f - win_frames + 1), stride_frames))
    if not starts or starts[-1] + win_frames < n_f:
        starts.append(max(0, n_f - win_frames))

    # Align window timestamp with center of target tubelets [6,7] -> frames [12..15]
    win_ts = np.asarray([float(frame_ts[min(n_f - 1, s + win_frames - 3)]) for s in starts], dtype=np.float32)

    n_spatial = 16 * 16  # 256 / 16 = 16
    ctx_base = torch.arange(6 * n_spatial, device=device, dtype=torch.long)
    tgt_base = torch.arange(6 * n_spatial, 8 * n_spatial, device=device, dtype=torch.long)

    err_mean_all: list[np.ndarray] = []
    err_conc_all: list[np.ndarray] = []
    err_top25_all: list[np.ndarray] = []
    vel_mean_all: list[np.ndarray] = []
    vel_conc_all: list[np.ndarray] = []
    ctx_tgt_diff_all: list[np.ndarray] = []
    lat_mean_all: list[np.ndarray] = []

    for i in range(0, len(starts), batch_size):
        sub_s = starts[i : i + batch_size]
        # [B, T, H, W, C] -> [B, C, T, H, W] float32 normalized
        clips = np.stack([frames_rgb[s : s + win_frames] for s in sub_s], axis=0)
        clips_f = np.transpose(clips, (0, 4, 1, 2, 3)).astype(np.float32) / 255.0
        clips_f = (clips_f - IMAGENET_MEAN) / IMAGENET_STD
        x = torch.from_numpy(clips_f).to(device=device, dtype=torch.float16, non_blocking=True)
        bsz = x.shape[0]
        mx = ctx_base.unsqueeze(0).expand(bsz, -1)
        my = tgt_base.unsqueeze(0).expand(bsz, -1)

        with torch.no_grad():
            z_full = enc(x)  # [B, 2048, 1024]
            z_ctx = enc(x, masks=[mx])  # [B, 1536, 1024]
            z_hat = pred(z_ctx, [mx], [my])  # [B, 512, 1024]

            h_full = F.layer_norm(z_full.float(), (z_full.size(-1),))  # [B, 8*256, 1024]
            h_tgt = h_full[:, 6 * n_spatial :, :]
            z_hat_f = z_hat.float()

            # Per-patch L1 surprise over future tubelets [6, 7]
            patch_err = torch.abs(z_hat_f - h_tgt).mean(dim=-1).view(bsz, 2, n_spatial).mean(dim=1)  # [B, 256]
            err_mean = patch_err.mean(dim=-1)
            p90_e = torch.quantile(patch_err, 0.90, dim=-1)
            p50_e = torch.quantile(patch_err, 0.50, dim=-1)
            top25_e = torch.topk(patch_err, k=64, dim=-1).values.mean(dim=-1)

            # Spatiotemporal tubelet velocity across all 8 tubelets in full observation
            h_grid = F.normalize(h_full.view(bsz, 8, n_spatial, -1), dim=-1)  # [B, 8, 256, 1024]
            patch_vel = (1.0 - (h_grid[:, 1:] * h_grid[:, :-1]).sum(dim=-1)).mean(dim=1)  # [B, 256]
            vel_mean = patch_vel.mean(dim=-1)
            p90_v = torch.quantile(patch_vel, 0.90, dim=-1)
            p50_v = torch.quantile(patch_vel, 0.50, dim=-1)

            # Context [0..4] vs Target [6..7] pooled cosine distance
            ctx_pool = F.normalize(h_full[:, : 5 * n_spatial, :].mean(dim=1), dim=-1)
            tgt_pool = F.normalize(h_tgt.mean(dim=1), dim=-1)
            ctx_tgt_diff = 1.0 - (ctx_pool * tgt_pool).sum(dim=-1)

            # Mean target segment embedding
            lat_vec = F.normalize(h_tgt.mean(dim=1), dim=-1).half()

        err_mean_all.append(err_mean.cpu().numpy())
        err_conc_all.append((p90_e - p50_e).cpu().numpy())
        err_top25_all.append(top25_e.cpu().numpy())
        vel_mean_all.append(vel_mean.cpu().numpy())
        vel_conc_all.append((p90_v - p50_v).cpu().numpy())
        ctx_tgt_diff_all.append(ctx_tgt_diff.cpu().numpy())
        lat_mean_all.append(lat_vec.cpu().numpy())

    return {
        "win_ts": win_ts,
        "err_mean": np.concatenate(err_mean_all),
        "err_conc": np.concatenate(err_conc_all),
        "err_top25": np.concatenate(err_top25_all),
        "vel_mean": np.concatenate(vel_mean_all),
        "vel_conc": np.concatenate(vel_conc_all),
        "ctx_tgt_diff": np.concatenate(ctx_tgt_diff_all),
        "lat_mean": np.vstack(lat_mean_all),
    }


def _z(x: np.ndarray) -> np.ndarray:
    return (x - x.mean()) / (float(x.std()) + 1e-6)


def _interp_to_ts(win_ts: np.ndarray, vals: np.ndarray, ts: np.ndarray) -> np.ndarray:
    if vals.ndim == 1:
        return np.interp(ts, win_ts, vals).astype(np.float32)
    out = np.empty((len(ts), vals.shape[1]), dtype=np.float32)
    for d in range(vals.shape[1]):
        out[:, d] = np.interp(ts, win_ts, vals[:, d])
    nrm = np.linalg.norm(out, axis=1, keepdims=True) + 1e-8
    return out / nrm


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, default=Path("/home/g1/data/ego4d/nlq_dev6.json"))
    parser.add_argument("--clips-dir", type=Path, default=Path("/home/g1/data/ego4d/v2/clips"))
    parser.add_argument("--cache-l14", type=Path, default=Path("runs/nlq/cache/nlq_dev6_pel14_dense.npz"))
    parser.add_argument(
        "--vjepa-weights",
        type=Path,
        default=Path("/home/g1/.cache/vjepa2/vjepa2-vitl-fpc64-256.safetensors"),
    )
    parser.add_argument("--cache-vjepa", type=Path, default=Path("runs/nlq/cache/nlq_dev6_vjepa2.npz"))
    parser.add_argument("--out", type=Path, default=Path("runs/nlq/nlq_dev6_vjepa2.json"))
    args = parser.parse_args()

    by_clip = load_nlq_queries(args.annotations)
    clip_uids = sorted(by_clip.keys())

    if args.cache_vjepa.exists():
        vj_npz = np.load(args.cache_vjepa, allow_pickle=True)
        ingest_stats = json.loads(str(vj_npz["meta_json"].item()))
    else:
        t_load0 = time.perf_counter()
        enc, pred = load_vjepa2_from_hf_safetensors(args.vjepa_weights, device="cuda", dtype=torch.float16)
        load_s = time.perf_counter() - t_load0

        save_dict: dict[str, Any] = {}
        tot_dec_s = tot_enc_s = tot_clip_s = 0.0
        tot_windows = 0
        for cuid in clip_uids:
            td0 = time.perf_counter()
            frames_rgb, f_ts = decode_clip_at_fps(args.clips_dir / f"{cuid}.mp4", target_fps=4.0, size=256)
            tot_dec_s += time.perf_counter() - td0
            tot_clip_s += float(f_ts[-1] - f_ts[0]) if len(f_ts) >= 2 else 0.0

            te0 = time.perf_counter()
            sig = extract_vjepa_clip_signals(enc, pred, frames_rgb, f_ts, win_frames=16, stride_frames=12, batch_size=8)
            torch.cuda.synchronize()
            tot_enc_s += time.perf_counter() - te0
            tot_windows += len(sig["win_ts"])
            for sk, sv in sig.items():
                save_dict[f"{cuid}__{sk}"] = sv
            print(f"[vjepa2] {cuid[:8]}: frames={len(frames_rgb)} windows={len(sig['win_ts'])}", flush=True)

        peak_vram_mb = round(float(torch.cuda.max_memory_allocated()) / (1024**2), 1)
        lat_mib_hr = round(
            sum(save_dict[f"{c}__lat_mean"].nbytes for c in clip_uids) / (1024**2) / (tot_clip_s / 3600.0), 2
        )
        ingest_stats = {
            "model_load_s": round(load_s, 2),
            "total_clip_s": round(tot_clip_s, 1),
            "total_windows": tot_windows,
            "decode_s": round(tot_dec_s, 2),
            "encode_s": round(tot_enc_s, 2),
            "total_ingest_s": round(tot_dec_s + tot_enc_s, 2),
            "realtime_factor": round(tot_clip_s / max(0.01, tot_dec_s + tot_enc_s), 2),
            "encode_only_rt": round(tot_clip_s / max(0.01, tot_enc_s), 2),
            "ms_per_window_gpu": round(tot_enc_s * 1000.0 / max(1, tot_windows), 2),
            "peak_vram_mb": peak_vram_mb,
            "lat_mean_fp16_mib_per_hr": lat_mib_hr,
        }
        save_dict["meta_json"] = np.array(json.dumps(ingest_stats), dtype=object)
        args.cache_vjepa.parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.cache_vjepa, **save_dict)
        del enc, pred
        gc.collect()
        torch.cuda.empty_cache()
        vj_npz = np.load(args.cache_vjepa, allow_pickle=True)

    l14_npz = np.load(args.cache_l14, allow_pickle=True)
    tmap = {k: l14_npz["text_embs__pel14"].astype(np.float32)[i] for i, k in enumerate(l14_npz["text_keys__pel14"].tolist())}

    sig_names = ("err_mean", "err_conc", "err_top25", "vel_mean", "vel_conc", "ctx_tgt_diff")
    gt_enrich: dict[str, dict[str, float]] = {s: {"gt_mean": 0.0, "bg_mean": 0.0, "gt_gt_bg_n": 0} for s in sig_names}

    q_items: list[dict[str, Any]] = []
    for cuid in clip_uids:
        ts = l14_npz[f"{cuid}__ts"].astype(np.float32)
        emb = l14_npz[f"{cuid}__pel14"].astype(np.float32)
        win_ts = vj_npz[f"{cuid}__win_ts"].astype(np.float32)
        interp_sig = {s: _interp_to_ts(win_ts, vj_npz[f"{cuid}__{s}"].astype(np.float32), ts) for s in sig_names}
        z_sig = {s: _z(v) for s, v in interp_sig.items()}
        lat_ts = _interp_to_ts(win_ts, vj_npz[f"{cuid}__lat_mean"].astype(np.float32), ts)
        lat_emb_blend = np.concatenate([emb, 0.5 * lat_ts], axis=1)
        lat_emb_blend = lat_emb_blend / (np.linalg.norm(lat_emb_blend, axis=1, keepdims=True) + 1e-8)

        for q in by_clip[cuid]:
            zl = _z_curve_for_query(emb, tmap, q.query)
            gs, ge = float(q.gt_start_s), float(q.gt_end_s)
            m_gt = (ts >= gs - 1.5) & (ts <= ge + 1.5)
            for s in sig_names:
                zs = z_sig[s]
                if m_gt.any() and (~m_gt).any():
                    gm = float(zs[m_gt].mean())
                    bm = float(zs[~m_gt].mean())
                    gt_enrich[s]["gt_mean"] += gm
                    gt_enrich[s]["bg_mean"] += bm
                    gt_enrich[s]["gt_gt_bg_n"] += int(gm > bm)
            q_items.append({
                "clip_uid": cuid,
                "query": q.query,
                "is_action": bool(ACTION_QUERY_RE.search(q.query)),
                "gs": gs,
                "ge": ge,
                "ts": ts.tolist(),
                "emb": emb,
                "lat_blend": lat_emb_blend,
                "zl": zl,
                "z_sig": z_sig,
            })

    n_q = float(len(q_items))
    for s in sig_names:
        gt_enrich[s]["gt_mean"] = round(gt_enrich[s]["gt_mean"] / n_q, 4)
        gt_enrich[s]["bg_mean"] = round(gt_enrich[s]["bg_mean"] / n_q, 4)

    def eval_variant(score_fn: Any, *, use_blend_otsu: bool = False, rerank_k: int | None = None) -> dict[str, float]:
        r1 = any5 = o3 = o5 = o3_b = o5_b = 0
        for item in q_items:
            ts = item["ts"]
            span = ts[-1] - ts[0]
            g5 = max(0.75, min(6.0, span / (5 * 14.0)))
            zl = item["zl"]
            if rerank_k is None:
                z = score_fn(item)
                i5 = nms_select_indices(z, ts, 5, min_gap_s=g5)
            else:
                gk = max(0.75, min(6.0, span / (rerank_k * 14.0)))
                cand = nms_select_indices(zl, ts, rerank_k, min_gap_s=gk)
                z_mod = score_fn(item)
                scored = sorted(cand, key=lambda idx: float(z_mod[idx]), reverse=True)
                i5 = scored[:5]
            p1 = float(ts[i5[0]])
            gs, ge = item["gs"], item["ge"]
            r1 += int((gs - 1.5) <= p1 <= (ge + 1.5))
            any5 += int(any((gs - 1.5) <= float(ts[j]) <= (ge + 1.5) for j in i5))
            ao, bo = _visual_otsu_span(item["emb"], ts, p1, local_window_s=30.0, max_half_s=18.0)
            ti = temporal_iou(ao, bo, gs, ge)
            o3 += int(ti >= 0.3)
            o5 += int(ti >= 0.5)
            if use_blend_otsu:
                ab, bb = _visual_otsu_span(item["lat_blend"], ts, p1, local_window_s=30.0, max_half_s=18.0)
                tib = temporal_iou(ab, bb, gs, ge)
                o3_b += int(tib >= 0.3)
                o5_b += int(tib >= 0.5)
        res = {
            "r1_hit": round(r1 / n_q, 4),
            "any_hit_5": round(any5 / n_q, 4),
            "r1_otsu_03": round(o3 / n_q, 4),
            "r1_otsu_05": round(o5 / n_q, 4),
        }
        if use_blend_otsu:
            res["r1_blend_otsu_03"] = round(o3_b / n_q, 4)
            res["r1_blend_otsu_05"] = round(o5_b / n_q, 4)
        return res

    variants: dict[str, dict[str, float]] = {
        "dense_l14_otsu30_ref": eval_variant(lambda it: it["zl"], use_blend_otsu=True),
    }
    for s in sig_names:
        for w in (0.15, 0.25, 0.40):
            variants[f"full__{s}__w{w}"] = eval_variant(lambda it, s=s, w=w: it["zl"] + w * it["z_sig"][s])
        for rk in (16, 32):
            for w in (0.25, 0.50):
                variants[f"rk{rk}__{s}__w{w}"] = eval_variant(
                    lambda it, s=s, w=w: it["zl"] + w * it["z_sig"][s], rerank_k=rk
                )
        variants[f"action_only_rk16__{s}__w0.40"] = eval_variant(
            lambda it, s=s: it["zl"] + (0.40 * it["z_sig"][s] if it["is_action"] else 0.0), rerank_k=16
        )

    out = {"ingest_stats": ingest_stats, "gt_enrichment": gt_enrich, "variants": variants}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print("[ingest]", json.dumps(ingest_stats))
    print("[gt_enrich]", json.dumps(gt_enrich))
    top_v = sorted(variants.items(), key=lambda kv: (kv[1]["r1_hit"], kv[1]["r1_otsu_03"]), reverse=True)[:12]
    for vk, vv in top_v:
        print(f"  {vk:34s}: {vv}")


if __name__ == "__main__":
    main()
