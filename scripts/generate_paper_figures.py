#!/usr/bin/env python3
"""Generate publication-quality figures for the SPORE v1 preprint.

Reads exclusively from tracked/saved JSON artifacts:
  - docs/research/manifests/benchmark_summary.json
  - runs/nlq/nlq_heldout24_dense_l14.json

Outputs vector PDF + 240 DPI PNG to both paper/figures/ and docs/research/figures/.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
BS_PATH = ROOT / "docs/research/manifests/benchmark_summary.json"
L14_PATH = ROOT / "runs/nlq/nlq_heldout24_dense_l14.json"
OUT_DIRS = [ROOT / "paper/figures", ROOT / "docs/research/figures"]


def _style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.0,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def _save(fig: plt.Figure, stem: str) -> None:
    for d in OUT_DIRS:
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / f"{stem}.pdf")
        fig.savefig(d / f"{stem}.png", dpi=240)
    plt.close(fig)
    print(f"Saved {stem}.{{pdf,png}}")


def fig_nlq_pareto(bs: dict, l14: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.6))

    nlq = bs["ego4d_nlq"]
    base_pareto = nlq["heldout24_retrieval_baselines_pareto_any_hit"]
    enc_pareto = nlq["heldout24_encoders_ablation"]["pareto"]
    l14_nms = l14["ceilings"]["nms_any_hit_k"]

    ks = [1, 2, 4, 5, 8, 12, 16]
    ax1.plot(ks, [base_pareto["raw_uniform"][str(k)] for k in ks], "o--", color="#7f8c8d", lw=1.4, ms=4, label="Raw-Uniform (no index)")
    ax1.plot(ks, [base_pareto["spore_v3"][str(k)] for k in ks], "s-", color="#d35400", lw=1.6, ms=4.5, label="SPORE v3 (ViT-B-32, capsules)")
    ax1.plot(ks, [enc_pareto["clip_b32"][str(k)]["any_hit"] for k in ks], "^-", color="#e67e22", lw=1.4, ms=4.2, alpha=0.85, label="Unif. OpenCLIP B-32 zNMS")
    ax1.plot(ks, [enc_pareto["siglip2_b16"][str(k)]["any_hit"] for k in ks], "v-", color="#16a085", lw=1.5, ms=4.2, label="SigLIP2 ViT-B-16 (768-D)")
    ax1.plot(ks, [enc_pareto["pecore_b16"][str(k)]["any_hit"] for k in ks], "D-", color="#2980b9", lw=1.6, ms=4.2, label="PE-Core-B-16 (1024-D)")

    l14_ks = [1, 5, 8, 16]
    ax1.plot(l14_ks, [l14_nms[str(k)] for k in l14_ks], "*-", color="#8e44ad", lw=2.1, ms=8, label="dense_l14 (PE-Core-L-14-336)")
    ax1.set_xlabel("Candidate Budget (k)")
    ax1.set_ylabel("Retrieval Any-Hit@k")
    ax1.set_title("(a) Ego4D-NLQ Recall vs. Budget (n=359)")
    ax1.set_xticks([1, 4, 5, 8, 12, 16])
    ax1.set_ylim(0.0, 0.88)
    ax1.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.94, fontsize=6.4, columnspacing=0.9, handletextpad=0.4)

    # Panel (b): Storage (MiB/hr, log scale) vs Any-Hit@5
    v3_any = nlq["heldout24_v3"]["spore_any_hit"]
    v3_idx = bs["storage_breakdown"]["nlq_30_clips"]["index_mib_per_hr"]
    v3_tot = bs["storage_breakdown"]["nlq_30_clips"]["mib_per_hr"]
    # Connect SPORE v3 index-only vs full split store (JSON + JPEGs)
    ax2.plot([v3_idx, v3_tot], [v3_any, v3_any], ls="--", color="#d35400", lw=1.0, alpha=0.65, zorder=2)
    ax2.scatter([v3_idx], [v3_any], facecolors="white", edgecolors="#d35400", marker="s", s=58, linewidths=1.3, zorder=4)
    ax2.annotate(
        f"SPORE v3\n(JSON index: {v3_idx:.0f})",
        (v3_idx, v3_any),
        xytext=(-14, -28),
        textcoords="offset points",
        fontsize=6.6,
        color="#a04000",
        ha="center",
    )

    pts = [
        ("dense_l14\n(0 JPEGs, 8.8 ms)", 5.95, l14["summary"]["dense_l14_otsu30"]["any_hit_5"], "#8e44ad", "*", 175, (8, -6)),
        ("PE-Core-B-16\n(0 JPEGs)", 5.95, l14["summary"]["dense_b16_otsu30"]["any_hit_5"], "#2980b9", "D", 65, (8, -8)),
        ("SigLIP2 B-16\n(FP16 idx)", 4.46, enc_pareto["siglip2_b16"]["5"]["any_hit"], "#16a085", "v", 65, (8, -10)),
        ("Unif. B-32\n(FP16 idx)", 2.98, enc_pareto["clip_b32"]["5"]["any_hit"], "#e67e22", "^", 65, (8, -8)),
        ("Stage-2 k5\n(WebP q70)", 69.8, bs["nlq_heldout24_mode_b_archive"]["codecs"]["webp_q70"]["k5_plus_b16"]["any_hit_5"], "#2c3e50", "o", 60, (-28, 14)),
        ("Stage-2 k5\n(JPEG q82)", 131.8, bs["nlq_heldout24_mode_b_archive"]["codecs"]["jpeg_q82"]["k5_plus_b16"]["any_hit_5"], "#34495e", "s", 60, (-18, -32)),
        (f"SPORE v3\n(full store: {v3_tot:.0f})", v3_tot, v3_any, "#d35400", "s", 65, (-4, -28)),
    ]
    for label, x, y, c, m, s, (dx, dy) in pts:
        ax2.scatter([x], [y], c=c, marker=m, s=s, zorder=4, edgecolors="white", linewidths=0.5)
        ax2.annotate(label, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=6.6, color="#222222", ha="center" if "full store" in label else "left")

    ax2.set_xscale("log")
    ax2.set_xlim(1.8, 360)
    ax2.set_ylim(0.205, 0.54)
    ax2.set_xlabel("Persistent Storage per Video Hour (MiB/hr, log)")
    ax2.set_ylabel("Retrieval Any-Hit@5")
    ax2.set_title("(b) Storage-Recall Pareto (nlq_heldout24)")

    fig.tight_layout(w_pad=2.2)
    _save(fig, "nlq_pareto")


def fig_nlq_ceiling_and_ranking(bs: dict, l14: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.65), gridspec_kw={"width_ratios": [1.05, 1.15]})

    ceil = l14["ceilings"]
    ks = sorted(int(k) for k in ceil["nms_any_hit_k"].keys())
    vals = [ceil["nms_any_hit_k"][str(k)] for k in ks]

    ax1.plot(ks, vals, "o-", color="#8e44ad", lw=2.0, ms=5, label="dense_l14 NMS Any-Hit@k")
    ax1.axhline(ceil["oracle_anchor_otsu30_03"], color="#27ae60", ls="--", lw=1.2, label=f"Oracle-anchor otsu@0.3 ({ceil['oracle_anchor_otsu30_03']:.3f})")
    ax1.axhline(ceil["oracle_anchor_otsu30_05"], color="#16a085", ls=":", lw=1.3, label=f"Oracle-anchor otsu@0.5 ({ceil['oracle_anchor_otsu30_05']:.3f})")

    # Highlight Rank-1 -> Any-Hit@32 gap
    y1 = ceil["nms_any_hit_k"]["1"]
    y32 = ceil["nms_any_hit_k"]["32"]
    ax1.annotate(
        "",
        xy=(32, y32),
        xytext=(32, y1),
        arrowprops={"arrowstyle": "<->", "color": "#c0392b", "lw": 1.6},
    )
    ax1.axhline(y1, color="#c0392b", ls="-.", lw=0.9, alpha=0.55)
    ax1.text(36, 0.40, f"+{y32 - y1:.3f}\nranking gap\n(R@1 → Any@32)", color="#c0392b", fontsize=7.2, va="center", bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "none", "alpha": 0.85})

    ax1.set_xscale("log", base=2)
    ax1.set_xticks([1, 4, 8, 16, 32, 64, 128, 256])
    ax1.set_xticklabels(["1", "4", "8", "16", "32", "64", "128", "256"])
    ax1.set_xlim(0.85, 480)
    ax1.set_ylim(0.15, 1.06)
    ax1.set_xlabel("Top-k Candidates (log₂ scale)")
    ax1.set_ylabel("Recall / Oracle Ceiling")
    ax1.set_title("(a) dense_l14 Ceiling & Rank-1 Gap")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.2)

    # Panel (b): R@1@0.3 and R@1@0.5 progression
    nlq = bs["ego4d_nlq"]
    s = l14["summary"]
    rows = [
        ("Raw-Uniform+VLM", nlq["heldout24_v3"]["uniform_vlm_iou_03"], nlq["heldout24_v3"]["uniform_vlm_iou_05"]),
        ("SPORE v3+VLM (±2s)", nlq["heldout24_v3"]["spore_vlm_iou_03"], nlq["heldout24_v3"]["spore_vlm_iou_05"]),
        ("Unif. B-32+VLM (±2s)", nlq["heldout24_vlm_unif_clip_znms_k5"]["unif_clip_znms_vlm"]["iou_03"], nlq["heldout24_vlm_unif_clip_znms_k5"]["unif_clip_znms_vlm"]["iou_05"]),
        ("dense_b16_otsu30", s["dense_b16_otsu30"]["r1_03"], s["dense_b16_otsu30"]["r1_05"]),
        ("Stage-2 k5 (MP4)", s["k5_pe_l14_plus_b16"]["r1_03"], s["k5_pe_l14_plus_b16"]["r1_05"]),
        ("dense_l14_adapt50*", s["dense_l14_adapt50"]["r1_03"], s["dense_l14_adapt50"]["r1_05"]),
        ("dense_l14_otsu30", s["dense_l14_otsu30"]["r1_03"], s["dense_l14_otsu30"]["r1_05"]),
    ]
    labels = [r[0] for r in rows]
    r03 = [r[1] for r in rows]
    r05 = [r[2] for r in rows]
    y = np.arange(len(rows))
    h = 0.36

    ax2.barh(y + h / 2, r03, height=h, color="#8e44ad", alpha=0.88, label="R@1 (tIoU ≥ 0.3)")
    ax2.barh(y - h / 2, r05, height=h, color="#3498db", alpha=0.88, label="R@1 (tIoU ≥ 0.5)")
    # Mark ±4s comparator for dense_l14
    pm4 = s["dense_l14_pm4"]["r1_03"]
    ax2.scatter([pm4], [len(rows) - 1 + h / 2], marker="D", s=34, color="#e74c3c", zorder=5, label=f"dense_l14 ±4s ({pm4:.4f})")

    for i, (v3, v5) in enumerate(zip(r03, r05)):
        tx = max(v3, pm4) + 0.004 if i == len(rows) - 1 else v3 + 0.0025
        ax2.text(tx, i + h / 2, f"{v3:.4f}", va="center", fontsize=6.7, color="#333333")
        ax2.text(v5 + 0.0025, i - h / 2, f"{v5:.4f}", va="center", fontsize=6.7, color="#555555")

    ax2.set_yticks(y)
    ax2.set_yticklabels(labels, fontsize=7.9)
    ax2.set_xlim(0.0, 0.172)
    ax2.set_xlabel("Strict Moment Localization Recall (n=359)")
    ax2.set_title("(b) End-to-End NLQ Progression (*reverted)")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.2)

    fig.tight_layout(w_pad=2.0)
    _save(fig, "nlq_ceiling_and_ranking")


def fig_vq2d_pareto(bs: dict) -> None:
    vq = bs["ego4d_vq2d"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.55), gridspec_kw={"width_ratios": [1.15, 1.0]})

    pts = [
        ("Pre-P0+P1 (0.64 s)", vq["heldout35_pre_patch"]["search_eff_pct"], vq["heldout35_pre_patch"]["tAP_25"], "#7f8c8d", "o", (88.4, 0.036)),
        ("v1 P0+P1\n(3.60 s)", vq["heldout35_p0p1"]["search_eff_pct"], vq["heldout35_p0p1"]["tAP_25"], "#e67e22", "s", (83.55, 0.052)),
        ("v3 DINOv2-224 (4.80 s)", vq["heldout35_v3_dino224"]["search_eff_pct"], vq["heldout35_v3_dino224"]["tAP_25"], "#8e44ad", "*", (83.6, 0.160)),
        ("Store-Only\n(0.59 s, 0 seeks)", vq["heldout35_store_only_no_mp4"]["search_eff_pct"], vq["heldout35_store_only_no_mp4"]["tAP_25"], "#16a085", "^", (90.9, 0.095)),
        ("Eq-Budget SPORE", vq["heldout35_equal_q82_gating_ablation"]["spore_dino16"]["search_eff_pct"], vq["heldout35_equal_q82_gating_ablation"]["spore_dino16"]["tAP_25"], "#d35400", "D", (85.1, 0.025)),
        ("Eq-Budget Uniform", vq["heldout35_equal_q82_gating_ablation"]["uniform_eq_dino16"]["search_eff_pct"], vq["heldout35_equal_q82_gating_ablation"]["uniform_eq_dino16"]["tAP_25"], "#2980b9", "v", (87.4, 0.142)),
    ]
    for label, x, y, c, m, (tx, ty) in pts:
        size = 140 if m == "*" else 58
        ax1.scatter([x], [y], c=c, marker=m, s=size, zorder=4, edgecolors="white", linewidths=0.5)
        ax1.annotate(
            label,
            (x, y),
            xytext=(tx, ty),
            fontsize=6.7,
            color="#222222",
            arrowprops={"arrowstyle": "-", "color": "#888888", "lw": 0.7, "shrinkA": 2, "shrinkB": 4},
        )

    ax1.axhline(0.22, color="#7f8c8d", ls="--", lw=1.1, alpha=0.8)
    ax1.text(83.6, 0.225, "SiamRCNN (sup., full vq_val)", fontsize=7.0, color="#555555")
    ax1.axhline(0.31, color="#2c3e50", ls=":", lw=1.1, alpha=0.8)
    ax1.text(83.6, 0.315, "VQLoC (sup., full vq_val)", fontsize=7.0, color="#2c3e50")

    ax1.set_xlim(83.3, 94.3)
    ax1.set_ylim(0.015, 0.345)
    ax1.set_xlabel("Search Efficiency (% frames skipped)")
    ax1.set_ylabel("VQ2D tAP@0.25")
    ax1.set_title("(a) VQ2D Trade-Off (heldout35, n=209)")

    # Panel (b): Null gating delta forest plot (SPORE - Uniform)
    # Exact values from benchmark_summary.json -> heldout35_equal_q82_gating_ablation.delta_query_bootstrap_95ci
    metrics = [
        ("tAP@0.25", -0.0019, -0.0429, 0.0332),
        ("stAP@0.25", -0.0047, -0.0348, 0.0242),
        ("Recovery@0.50", -0.0003, -0.0414, 0.0385),
        ("Success@0.05", -0.0096, -0.0574, 0.0287),
    ]
    y = np.arange(len(metrics))
    for i, (name, d, lo, hi) in enumerate(metrics):
        ax2.errorbar([d], [i], xerr=[[d - lo], [hi - d]], fmt="o", color="#c0392b", ecolor="#34495e", elinewidth=1.6, capsize=4, ms=6)
        ax2.text(hi + 0.004, i, f"{d:+.4f}", va="center", fontsize=7.5, color="#222222")
    ax2.axvline(0.0, color="#222222", ls="--", lw=1.1)
    ax2.set_yticks(y)
    ax2.set_yticklabels([m[0] for m in metrics])
    ax2.set_xlim(-0.072, 0.072)
    ax2.set_xlabel("Δ (SPORE Gated − Equal-Budget Uniform, 95% CI)")
    ax2.set_title("(b) Keyframe-Gating Falsification")

    fig.tight_layout(w_pad=2.2)
    _save(fig, "vq2d_pareto")


def main() -> None:
    _style()
    bs = json.loads(BS_PATH.read_text())
    l14 = json.loads(L14_PATH.read_text())
    fig_nlq_pareto(bs, l14)
    fig_nlq_ceiling_and_ranking(bs, l14)
    fig_vq2d_pareto(bs)


if __name__ == "__main__":
    main()
