#!/usr/bin/env python3
"""Phase 0 benchmark on nlq_dev6: dense 400-frame PE-Core-L-14-336 indexing vs PE-Core-B-16 and uncapped vis_otsu."""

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
from scripts.eval_nlq_baselines import extract_uniform_frames, nms_select_indices  # noqa: E402
from scripts.eval_nlq_vlm_reader_ablation import _visual_otsu_span, _z_curve_for_query  # noqa: E402


def _eval_curve(
    queries_data: list[dict[str, Any]],
    get_z: Any,
    *,
    emb_key: str,
    local_window_s: float = 30.0,
    max_half_s: float = 18.0,
) -> dict[str, float]:
    n = float(len(queries_data))
    any1 = any5 = any8 = any16 = any32 = 0
    pm4_03 = otsu_03 = otsu_05 = 0
    for qd in queries_data:
        ts = qd["ts"]
        span = (ts[-1] - ts[0]) if len(ts) >= 2 else 0.0
        gap5 = max(0.75, min(6.0, span / (5 * 14.0)))
        gap8 = max(0.75, min(6.0, span / (8 * 14.0)))
        gap16 = max(0.75, min(6.0, span / (16 * 14.0)))
        gap32 = max(0.75, min(6.0, span / (32 * 14.0)))
        z = get_z(qd)
        i5 = nms_select_indices(z, ts, 5, min_gap_s=gap5)
        i8 = nms_select_indices(z, ts, 8, min_gap_s=gap8)
        i16 = nms_select_indices(z, ts, 16, min_gap_s=gap16)
        i32 = nms_select_indices(z, ts, 32, min_gap_s=gap32)
        gs, ge = float(qd["gt_start_s"]), float(qd["gt_end_s"])
        p1 = float(ts[i5[0]])
        any1 += int((gs - 1.5) <= p1 <= (ge + 1.5))
        any5 += int(any((gs - 1.5) <= float(ts[i]) <= (ge + 1.5) for i in i5))
        any8 += int(any((gs - 1.5) <= float(ts[i]) <= (ge + 1.5) for i in i8))
        any16 += int(any((gs - 1.5) <= float(ts[i]) <= (ge + 1.5) for i in i16))
        any32 += int(any((gs - 1.5) <= float(ts[i]) <= (ge + 1.5) for i in i32))
        pm4_03 += int(temporal_iou(max(0.0, p1 - 4.0), p1 + 4.0, gs, ge) >= 0.3)
        ao, bo = _visual_otsu_span(
            qd[emb_key], ts, p1, local_window_s=local_window_s, max_half_s=max_half_s
        )
        ti = temporal_iou(ao, bo, gs, ge)
        otsu_03 += int(ti >= 0.3)
        otsu_05 += int(ti >= 0.5)
    return {
        "r1_hit": round(any1 / n, 4),
        "any_hit_5": round(any5 / n, 4),
        "any_hit_8": round(any8 / n, 4),
        "any_hit_16": round(any16 / n, 4),
        "any_hit_32": round(any32 / n, 4),
        "r1_pm4_03": round(pm4_03 / n, 4),
        "r1_otsu_03": round(otsu_03 / n, 4),
        "r1_otsu_05": round(otsu_05 / n, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, default=Path("/home/g1/data/ego4d/nlq_dev6.json"))
    parser.add_argument("--cache-b16", type=Path, default=Path("runs/nlq/cache/nlq_dev6_pecore.npz"))
    parser.add_argument("--clips-dir", type=Path, default=Path("/home/g1/data/ego4d/v2/clips"))
    parser.add_argument("--cache-l14-out", type=Path, default=Path("runs/nlq/cache/nlq_dev6_pel14_dense.npz"))
    parser.add_argument("--out", type=Path, default=Path("runs/nlq/nlq_dev6_dense_l14.json"))
    args = parser.parse_args()

    by_clip = load_nlq_queries(args.annotations)
    npz_b16 = np.load(args.cache_b16, allow_pickle=True)
    tmap_b16 = {
        k: npz_b16["text_embs__pecore_b16"].astype(np.float32)[i]
        for i, k in enumerate(npz_b16["text_keys__pecore_b16"].tolist())
    }
    cfg = SporeConfig()

    all_texts = sorted(
        {
            t
            for qs in by_clip.values()
            for q in qs
            for t in (q.query.strip(), *extract_terms(q.query))
            if t
        }
    )

    clip_uids = sorted(by_clip.keys())
    if args.cache_l14_out.exists():
        npz_l14 = np.load(args.cache_l14_out, allow_pickle=True)
        tmap_l14 = {
            k: npz_l14["text_embs__pel14"].astype(np.float32)[i]
            for i, k in enumerate(npz_l14["text_keys__pel14"].tolist())
        }
        timing_meta = json.loads(str(npz_l14["meta_json"].item()))
    else:
        import open_clip
        import torch
        from PIL import Image

        t_load0 = time.perf_counter()
        model, _, preprocess = open_clip.create_model_and_transforms("PE-Core-L-14-336", pretrained="meta", device="cuda")
        model.eval()
        tok = open_clip.get_tokenizer("PE-Core-L-14-336")
        load_s = time.perf_counter() - t_load0

        tmap_l14 = {}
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
        for cuid in clip_uids:
            td0 = time.perf_counter()
            ts, _, frames = extract_uniform_frames(
                args.clips_dir / f"{cuid}.mp4", 400, max_width=cfg.max_width
            )
            tot_dec_s += time.perf_counter() - td0
            tot_dur_s += float(ts[-1] - ts[0]) if len(ts) >= 2 else 0.0
            tot_frames += len(frames)

            te0 = time.perf_counter()
            chunks = []
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
                for i in range(0, len(frames), 16):
                    batch = [
                        preprocess(Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)))
                        for f in frames[i : i + 16]
                    ]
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

        peak_vram_mb = round(float(torch.cuda.max_memory_allocated()) / (1024**2), 1)
        raw_fp16_mib_hr = round((tot_frames * dim * 2) / (1024**2) / (tot_dur_s / 3600.0), 2)
        timing_meta = {
            "model_load_s": round(load_s, 2),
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
        save_dict["meta_json"] = np.array(json.dumps(timing_meta), dtype=object)
        args.cache_l14_out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.cache_l14_out, **save_dict)
        del model, preprocess, tok
        gc.collect()
        torch.cuda.empty_cache()
        npz_l14 = np.load(args.cache_l14_out, allow_pickle=True)

    queries_data: list[dict[str, Any]] = []
    for cuid, qs in by_clip.items():
        ts = npz_b16[f"{cuid}__ts"].tolist()
        emb_b16 = npz_b16[f"{cuid}__pecore_b16"].astype(np.float32)
        emb_l14 = npz_l14[f"{cuid}__pel14"].astype(np.float32)
        for q in qs:
            zb = _z_curve_for_query(emb_b16, tmap_b16, q.query)
            zl = _z_curve_for_query(emb_l14, tmap_l14, q.query)
            queries_data.append({
                "clip_uid": cuid,
                "query_id": q.query_id,
                "gt_start_s": q.gt_start_s,
                "gt_end_s": q.gt_end_s,
                "ts": ts,
                "emb_b16": emb_b16,
                "emb_l14": emb_l14,
                "zb": zb,
                "zl": zl,
            })

    summary = {
        "dense_b16_fp16": _eval_curve(queries_data, lambda d: d["zb"], emb_key="emb_b16"),
        "dense_l14_fp16": _eval_curve(queries_data, lambda d: d["zl"], emb_key="emb_l14"),
        "dense_l14_plus_05_b16": _eval_curve(queries_data, lambda d: d["zl"] + 0.5 * d["zb"], emb_key="emb_l14"),
        "dense_l14_plus_05_b16_uncap60": _eval_curve(
            queries_data, lambda d: d["zl"] + 0.5 * d["zb"], emb_key="emb_l14", local_window_s=90.0, max_half_s=60.0
        ),
        "dense_l14_plus_b16_eq": _eval_curve(queries_data, lambda d: d["zl"] + d["zb"], emb_key="emb_l14"),
        "dense_l14_plus_025_b16": _eval_curve(queries_data, lambda d: d["zl"] + 0.25 * d["zb"], emb_key="emb_l14"),
    }
    out = {"queries": len(queries_data), "ingest_stats": timing_meta, "summary": summary}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print("[ingest]", json.dumps(timing_meta))
    for k, v in summary.items():
        print(f"{k:32s}: {v}")


if __name__ == "__main__":
    main()
