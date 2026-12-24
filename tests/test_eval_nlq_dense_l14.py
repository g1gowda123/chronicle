from __future__ import annotations

import numpy as np

from scripts.eval_nlq_dense_boundary_dev6 import adaptive_med_span


def test_adaptive_med_span_falls_back_when_text_signal_is_weak() -> None:
    ts = [float(i * 2) for i in range(60)]
    rng = np.random.default_rng(7)
    emb = rng.normal(size=(len(ts), 16)).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=-1, keepdims=True)
    # Sharp isolated text peak around index 30 (t=60s), zero support outside +-18s
    z = np.zeros(len(ts), dtype=np.float32)
    z[28:33] = 3.0
    a, b = adaptive_med_span(emb, ts, z, 30, ratio=0.50, lw_wide=90.0, mh_wide=60.0)
    assert (b - a) <= 36.5


def test_adaptive_med_span_expands_only_supported_side() -> None:
    ts = [float(i * 2) for i in range(80)]
    # Uniformly high visual similarity across frames 20..70
    emb = np.zeros((len(ts), 8), dtype=np.float32)
    emb[:20, 0] = 1.0
    emb[20:70, 1] = 1.0
    emb[70:, 2] = 1.0
    # Text curve stays >= 0.5*peak only to the right of anchor idx=30
    z = np.zeros(len(ts), dtype=np.float32)
    z[25:68] = 4.0
    a, b = adaptive_med_span(emb, ts, z, 30, ratio=0.50, lw_wide=90.0, mh_wide=60.0)
    assert a >= 40.0  # left side stays tight around ts[30]=60s (min(60-18)=42s)
    assert b > 90.0  # right side expands into high text-support region
