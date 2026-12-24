#!/usr/bin/env python3
"""Evaluate P2S binary state decomposition & GranAlign attribute rewriting on nlq_dev6."""

from __future__ import annotations

import argparse
import gc
import json
import re
import subprocess
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chronicle.perception.spore import SporeConfig  # noqa: E402
from chronicle.perception.spore_parsing import extract_terms  # noqa: E402
from scripts.eval_nlq import load_nlq_queries, temporal_iou  # noqa: E402
from scripts.eval_nlq_baselines import nms_select_indices  # noqa: E402
from scripts.eval_nlq_encoders_dev6 import _norm_rows  # noqa: E402
from scripts.eval_nlq_rerank_dev6 import (  # noqa: E402
    _cand_raw_scores,
    _decode_needed_indices,
    _embed_candidates,
    _pool_z_norm,
)
from scripts.eval_nlq_vlm_reader_ablation import _visual_otsu_span, _z_curve_for_query  # noqa: E402

_VALID_ROLES = {"pre_state", "post_state", "transition", "other"}

_PROMPT_TEMPLATE = (
    "You convert an egocentric video search query into visual scene prompts for CLIP retrieval.\n"
    "STRICT RULES:\n"
    "1. Return ONLY valid JSON with exact keys: role, qa, qb, rewrite, attributes.\n"
    "2. Do NOT invent unmentioned furniture, containers, or locations (no hallucinated table/drawer/desk).\n"
    "3. Replace 'I'/'my' with 'person' or 'hand'. Present tense only, concise visual phrases (<=10 words).\n"
    "4. role must be one of:\n"
    "   - 'pre_state': target is BEFORE an action (e.g. 'where was X before I picked it up')\n"
    "   - 'post_state': target is AFTER/RESULT of an action (e.g. 'where did I put X')\n"
    "   - 'transition': a state change or interaction moment (e.g. 'what did I put in X', 'when did I pick up X')\n"
    "   - 'other': static count/fact/general observation where start/end state order adds nothing\n"
    "5. qa = earlier/start visual state; qb = later/end visual state; "
    "rewrite = declarative caption of the target moment; attributes = 1-3 short visual noun/action phrases.\n\n"
    "Example 1 Query: \"where was the cup before I picked it up?\"\n"
    "Example 1 JSON: {\"role\": \"pre_state\", \"qa\": \"cup resting stationary before hand reaches it\", "
    "\"qb\": \"person hand picking up cup\", \"rewrite\": \"cup in its original spot before person picks it up\", "
    "\"attributes\": [\"cup\", \"hand picking up cup\"]}\n\n"
    "Example 2 Query: \"where did I put the towel?\"\n"
    "Example 2 JSON: {\"role\": \"post_state\", \"qa\": \"person hand holding towel\", "
    "\"qb\": \"hand placing towel down in place\", \"rewrite\": \"person putting towel down\", "
    "\"attributes\": [\"towel\", \"hand placing towel\"]}\n\n"
    "Example 3 Query: \"what did I pour into the pan?\"\n"
    "Example 3 JSON: {\"role\": \"transition\", \"qa\": \"person holding container above pan\", "
    "\"qb\": \"person pouring into pan\", \"rewrite\": \"person pouring something into pan\", "
    "\"attributes\": [\"pan\", \"pouring into pan\"]}\n\n"
    "Example 4 Query: \"how many bowls are on the counter?\"\n"
    "Example 4 JSON: {\"role\": \"other\", \"qa\": \"bowls on the counter\", "
    "\"qb\": \"bowls on the counter\", \"rewrite\": \"bowls sitting on the counter\", "
    "\"attributes\": [\"bowls\", \"counter\"]}\n\n"
    "Now process Query: "
)

_BEFORE_RE = re.compile(r"^(.*?)\bbefore\b(.*)$", re.IGNORECASE)
_AFTER_RE = re.compile(r"^(.*?)\bafter\b(.*)$", re.IGNORECASE)
_WHERE_WAS_RE = re.compile(r"\bwhere\s+(?:was|were)\s+(?:the\s+|a\s+|an\s+|my\s+)?(.+?)(?:\?|$)", re.IGNORECASE)
_WHERE_PUT_RE = re.compile(
    r"\bwhere\s+did\s+I\s+(?:put|place|keep|leave|drop|set)\s+(?:the\s+|a\s+|an\s+|my\s+)?(.+?)(?:\?|$)",
    re.IGNORECASE,
)
_COUNT_RE = re.compile(r"^\s*how\s+many\b", re.IGNORECASE)


def _clean_phrase(text: str) -> str:
    s = re.sub(r"\b(i|I)\b", "person", text.strip().rstrip("?.!"))
    s = re.sub(r"\b(my)\b", "person", s, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", s).strip()


def rule_decompose_query(query: str) -> dict[str, Any]:
    """Zero-LLM syntactic state decomposition for NLQ queries."""
    q = query.strip()
    terms = extract_terms(q)
    attrs = terms[:3] if terms else [_clean_phrase(q)]

    m_before = _BEFORE_RE.match(q)
    if m_before:
        left, right = _clean_phrase(m_before.group(1)), _clean_phrase(m_before.group(2))
        m_ww = _WHERE_WAS_RE.search(left)
        obj = m_ww.group(1).strip() if m_ww else (terms[0] if terms else left)
        return {
            "role": "pre_state",
            "qa": f"{obj} resting before action",
            "qb": right or left,
            "rewrite": f"{obj} before {right}" if right else _clean_phrase(q),
            "attributes": attrs,
            "parse_ok": True,
            "latency_s": 0.0,
        }

    m_after = _AFTER_RE.match(q)
    if m_after:
        left, right = _clean_phrase(m_after.group(1)), _clean_phrase(m_after.group(2))
        return {
            "role": "post_state",
            "qa": right or left,
            "qb": left or right,
            "rewrite": f"{left} after {right}" if right else _clean_phrase(q),
            "attributes": attrs,
            "parse_ok": True,
            "latency_s": 0.0,
        }

    m_put = _WHERE_PUT_RE.search(q)
    if m_put:
        obj = _clean_phrase(m_put.group(1))
        return {
            "role": "post_state",
            "qa": f"hand holding {obj}",
            "qb": f"hand placing {obj} down",
            "rewrite": f"person putting {obj} down",
            "attributes": attrs,
            "parse_ok": True,
            "latency_s": 0.0,
        }

    clean = _clean_phrase(q)
    role = "other" if _COUNT_RE.search(q) else "transition"
    return {
        "role": role,
        "qa": clean,
        "qb": clean,
        "rewrite": clean,
        "attributes": attrs,
        "parse_ok": True,
        "latency_s": 0.0,
    }


def _ollama_decompose_all(queries: list[dict[str, str]], model: str) -> tuple[dict[str, dict[str, Any]], dict[str, float]]:
    """Run local Ollama model to decompose unique queries at temperature=0."""
    p = subprocess.Popen(["ollama", "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    out: dict[str, dict[str, Any]] = {}
    cold_s = 0.0
    vram_mb = 0.0
    try:
        for _ in range(40):
            try:
                urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=1)
                break
            except Exception:
                time.sleep(0.2)

        if queries:
            t_cold0 = time.perf_counter()
            req = urllib.request.Request(
                "http://127.0.0.1:11434/api/generate",
                data=json.dumps({
                    "model": model,
                    "prompt": _PROMPT_TEMPLATE + json.dumps(queries[0]["query"]),
                    "format": "json",
                    "stream": False,
                    "options": {"temperature": 0, "num_predict": 160},
                }).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=120) as r:
                _ = r.read()
            cold_s = time.perf_counter() - t_cold0
            try:
                raw_vram = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True
                ).strip()
                vram_mb = float(raw_vram.splitlines()[0].strip())
            except Exception:
                vram_mb = 0.0

        for item in queries:
            cuid = item["clip_uid"]
            qid = item["query_id"]
            ukey = f"{cuid}::{qid}"
            qtxt = item["query"]
            t0 = time.perf_counter()
            req = urllib.request.Request(
                "http://127.0.0.1:11434/api/generate",
                data=json.dumps({
                    "model": model,
                    "prompt": _PROMPT_TEMPLATE + json.dumps(qtxt),
                    "format": "json",
                    "stream": False,
                    "options": {"temperature": 0, "num_predict": 160},
                }).encode(),
                headers={"Content-Type": "application/json"},
            )
            parse_ok = False
            parsed: dict[str, Any] = {}
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    resp = json.loads(r.read()).get("response", "")
                parsed = json.loads(resp)
                parse_ok = isinstance(parsed, dict) and bool(parsed.get("qa")) and bool(parsed.get("qb"))
            except Exception:
                parsed = {}
            dt = time.perf_counter() - t0
            fallback = rule_decompose_query(qtxt)
            role = str(parsed.get("role", fallback["role"])).strip().lower()
            if role not in _VALID_ROLES:
                role = "other" if not parse_ok else str(fallback["role"])
            attrs_raw = parsed.get("attributes", fallback["attributes"])
            attrs = [str(a).strip() for a in attrs_raw if str(a).strip()][:3] if isinstance(attrs_raw, list) else fallback["attributes"]
            out[ukey] = {
                "clip_uid": cuid,
                "query_id": qid,
                "key": ukey,
                "query": qtxt,
                "role": role,
                "qa": str(parsed.get("qa", fallback["qa"])).strip() or fallback["qa"],
                "qb": str(parsed.get("qb", fallback["qb"])).strip() or fallback["qb"],
                "rewrite": str(parsed.get("rewrite", fallback["rewrite"])).strip() or fallback["rewrite"],
                "attributes": attrs or fallback["attributes"],
                "parse_ok": bool(parse_ok),
                "latency_s": round(dt, 4),
            }
    finally:
        p.terminate()
        try:
            p.wait(timeout=8)
        except Exception:
            p.kill()
        time.sleep(0.5)
    warm_lats = [v["latency_s"] for v in out.values()]
    stats = {
        "cold_first_s": round(cold_s, 3),
        "warm_mean_s": round(sum(warm_lats) / max(1, len(warm_lats)), 4),
        "vram_mb": vram_mb,
        "parse_ok_rate": round(sum(v["parse_ok"] for v in out.values()) / max(1, len(out)), 4),
    }
    return out, stats


def _encode_texts_pe_b16(texts: list[str]) -> dict[str, np.ndarray]:
    import open_clip
    import torch

    m, _, _ = open_clip.create_model_and_transforms("PE-Core-B-16", pretrained="meta", device="cuda")
    m.eval()
    tok = open_clip.get_tokenizer("PE-Core-B-16")
    out: dict[str, np.ndarray] = {}
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
        for i in range(0, len(texts), 64):
            sub = texts[i : i + 64]
            tf = m.encode_text(tok(sub).to("cuda")).float()
            tf = tf / tf.norm(dim=-1, keepdim=True)
            for txt, vec in zip(sub, tf.cpu().numpy().astype(np.float32), strict=True):
                out[txt] = vec
    torch.cuda.synchronize()
    del m, tok
    gc.collect()
    torch.cuda.empty_cache()
    return out


def _asymmetric_window_scores(
    pool: list[int],
    ts: list[float],
    emb_b16: np.ndarray,
    tmap_b16: dict[str, np.ndarray],
    decomp: dict[str, Any],
    *,
    win_s: float = 12.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute P2S symmetric and role-conditioned asymmetric evidence scores over cached PE-B16 curve."""
    role = str(decomp.get("role", "other"))
    ts_arr = np.asarray(ts, dtype=np.float32)
    qa_vec = tmap_b16.get(decomp["qa"])
    qb_vec = tmap_b16.get(decomp["qb"])
    rw_vec = tmap_b16.get(decomp["rewrite"])
    sa = _pool_z_norm((emb_b16 @ qa_vec).astype(np.float32)) if qa_vec is not None else np.zeros(len(ts), dtype=np.float32)
    sb = _pool_z_norm((emb_b16 @ qb_vec).astype(np.float32)) if qb_vec is not None else np.zeros(len(ts), dtype=np.float32)

    sym = np.zeros(len(pool), dtype=np.float32)
    asym = np.zeros(len(pool), dtype=np.float32)
    gran = np.zeros(len(pool), dtype=np.float32)
    attrs = [tmap_b16[a] for a in decomp.get("attributes", []) if a in tmap_b16]
    attr_mat = _norm_rows(np.stack(attrs)) if attrs else None

    for p, idx in enumerate(pool):
        t0 = float(ts[int(idx)])
        lo = float(np.max(sa[(ts_arr >= t0 - win_s) & (ts_arr <= t0)]))
        hi = float(np.max(sb[(ts_arr >= t0) & (ts_arr <= t0 + win_s)]))
        around = float(np.max(sa[np.abs(ts_arr - t0) <= win_s]) + np.max(sb[np.abs(ts_arr - t0) <= win_s]))
        if role == "other":
            sym[p] = 0.0
            asym[p] = 0.0
        else:
            sym[p] = 0.5 * around
            if role == "pre_state":
                asym[p] = float(sa[int(idx)]) + 0.7 * hi
            elif role == "post_state":
                asym[p] = 0.7 * lo + float(sb[int(idx)])
            else:
                asym[p] = 0.7 * (float(sa[int(idx)]) + float(sb[int(idx)])) + 0.3 * (lo + hi)
        if rw_vec is not None or attr_mat is not None:
            fv = emb_b16[int(idx)].astype(np.float32)
            g = float(fv @ rw_vec) if rw_vec is not None else 0.0
            if attr_mat is not None:
                g += 0.35 * float(np.max(attr_mat @ fv))
            gran[p] = g

    if role == "other" or not bool(decomp.get("parse_ok", True)):
        return np.zeros(len(pool), dtype=np.float32), np.zeros(len(pool), dtype=np.float32), _pool_z_norm(gran)
    return _pool_z_norm(sym), _pool_z_norm(asym), _pool_z_norm(gran)


def _cand_subquery_l14_scores(
    pool: list[int],
    fmap_l14: dict[int, np.ndarray],
    tmap_l14: dict[str, np.ndarray],
    decomp: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Stage-2 PE-Core-L-14-336 scores on Qa/Qb and GranAlign rewrite+attributes."""
    role = str(decomp.get("role", "other"))
    qa_vec = tmap_l14.get(decomp["qa"])
    qb_vec = tmap_l14.get(decomp["qb"])
    rw_vec = tmap_l14.get(decomp["rewrite"])
    attrs = [tmap_l14[a] for a in decomp.get("attributes", []) if a in tmap_l14]
    attr_mat = _norm_rows(np.stack(attrs)) if attrs else None
    p2s_l14 = np.zeros(len(pool), dtype=np.float32)
    gran_l14 = np.zeros(len(pool), dtype=np.float32)
    for p, idx in enumerate(pool):
        fv = fmap_l14[int(idx)]
        s_a = float(fv @ qa_vec) if qa_vec is not None else 0.0
        s_b = float(fv @ qb_vec) if qb_vec is not None else 0.0
        p2s_l14[p] = s_a if role == "pre_state" else (s_b if role == "post_state" else 0.5 * (s_a + s_b))
        g = float(fv @ rw_vec) if rw_vec is not None else 0.0
        if attr_mat is not None:
            g += 0.35 * float(np.max(attr_mat @ fv))
        gran_l14[p] = g
    if role == "other" or not bool(decomp.get("parse_ok", True)):
        return np.zeros(len(pool), dtype=np.float32), _pool_z_norm(gran_l14)
    return _pool_z_norm(p2s_l14), _pool_z_norm(gran_l14)


def _orig_window_control_scores(
    pool: list[int],
    ts: list[float],
    z_b16: np.ndarray,
    zl14_orig: np.ndarray,
    *,
    win_s: float = 12.0,
) -> np.ndarray:
    """Internal control: exact same asymmetric/window aggregation using ONLY the original query (no decomposition)."""
    ts_arr = np.asarray(ts, dtype=np.float32)
    win = np.zeros(len(pool), dtype=np.float32)
    for p, idx in enumerate(pool):
        t0 = float(ts[int(idx)])
        lo = float(np.max(z_b16[(ts_arr >= t0 - win_s) & (ts_arr <= t0)]))
        hi = float(np.max(z_b16[(ts_arr >= t0) & (ts_arr <= t0 + win_s)]))
        win[p] = 0.7 * (2.0 * float(z_b16[int(idx)])) + 0.3 * (lo + hi)
    return 0.35 * _pool_z_norm(win) + 0.25 * zl14_orig


def _score_base(
    pool: list[int],
    z: np.ndarray,
    fm: dict[int, np.ndarray],
    tmap_l14: dict[str, np.ndarray],
    query: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    zb16 = _pool_z_norm(z[np.asarray(pool, dtype=np.int64)])
    zl14 = _pool_z_norm(_cand_raw_scores(pool, fm, tmap_l14, query))
    return zb16, zl14, 0.5 * zb16 + 1.0 * zl14


def _eval_pick(qitem: dict[str, Any], pool: list[int], scores: np.ndarray) -> dict[str, Any]:
    ts = qitem["ts"]
    emb = qitem["emb"]
    gt0, gt1 = float(qitem["gt_start_s"]), float(qitem["gt_end_s"])
    order = np.argsort(-scores, kind="stable")
    ranked = [int(pool[i]) for i in order]
    any5 = any(gt0 - 1.5 <= ts[idx] <= gt1 + 1.5 for idx in ranked[:5])
    pred_idx = ranked[0]
    pred_t = float(ts[pred_idx])
    r1_hit = (gt0 - 1.5 <= pred_t <= gt1 + 1.5)
    ao, bo = _visual_otsu_span(emb, ts, pred_t)
    iou_pm4 = temporal_iou(max(0.0, pred_t - 4.0), pred_t + 4.0, gt0, gt1)
    iou_otsu = temporal_iou(ao, bo, gt0, gt1)
    return {
        "any5": any5,
        "r1_hit": r1_hit,
        "pm4_03": iou_pm4 >= 0.3,
        "otsu_03": iou_otsu >= 0.3,
        "otsu_05": iou_otsu >= 0.5,
    }


def _agg(rows: list[dict[str, Any]]) -> dict[str, float]:
    n = float(len(rows))
    return {
        "any_hit_5": round(sum(r["any5"] for r in rows) / n, 4),
        "r1_hit": round(sum(r["r1_hit"] for r in rows) / n, 4),
        "r1_pm4_03": round(sum(r["pm4_03"] for r in rows) / n, 4),
        "r1_otsu_03": round(sum(r["otsu_03"] for r in rows) / n, 4),
        "r1_otsu_05": round(sum(r["otsu_05"] for r in rows) / n, 4),
    }


def _build_union_pool(
    base_idx: list[int],
    ts: list[float],
    emb_b16: np.ndarray,
    tmap_b16: dict[str, np.ndarray],
    decomp: dict[str, Any],
    *,
    max_total: int = 8,
) -> list[int]:
    """Expand base top-5 with top-NMS evidence frames from Qa/Qb up to max_total."""
    qa_vec = tmap_b16.get(decomp["qa"])
    qb_vec = tmap_b16.get(decomp["qb"])
    if qa_vec is None or qb_vec is None or str(decomp.get("role")) == "other" or not bool(decomp.get("parse_ok", True)):
        return list(base_idx)
    sa = _pool_z_norm((emb_b16 @ qa_vec).astype(np.float32))
    sb = _pool_z_norm((emb_b16 @ qb_vec).astype(np.float32))
    span = (ts[-1] - ts[0]) if len(ts) >= 2 else 0.0
    gap = max(0.75, min(6.0, span / (5 * 14.0)))
    ev_idxs = nms_select_indices(np.maximum(sa, sb), ts, 6, min_gap_s=gap)
    out = list(base_idx)
    for idx in ev_idxs:
        if len(out) >= max_total:
            break
        if all(abs(float(ts[int(idx)]) - float(ts[int(o)])) >= gap * 0.6 for o in out):
            out.append(int(idx))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, default=Path("/home/g1/data/ego4d/nlq_dev6.json"))
    parser.add_argument("--cache-npz", type=Path, default=Path("runs/nlq/cache/nlq_dev6_pecore.npz"))
    parser.add_argument("--clips-dir", type=Path, default=Path("/home/g1/data/ego4d/v2/clips"))
    parser.add_argument("--decomp-cache", type=Path, default=Path("runs/nlq/cache/nlq_dev6_p2s_decomps.json"))
    parser.add_argument("--out", type=Path, default=Path("runs/nlq/nlq_dev6_p2s_rerank.json"))
    args = parser.parse_args()

    by_clip = load_nlq_queries(args.annotations)
    raw_queries = [
        {"clip_uid": cuid, "query_id": q.query_id, "query": q.query}
        for cuid, qs in by_clip.items()
        for q in qs
    ]

    if args.decomp_cache.exists():
        decomp_data = json.loads(args.decomp_cache.read_text())
    else:
        rule_map = {
            f"{q['clip_uid']}::{q['query_id']}": {**q, "key": f"{q['clip_uid']}::{q['query_id']}", **rule_decompose_query(q["query"])}
            for q in raw_queries
        }
        q15_map, q15_stats = _ollama_decompose_all(raw_queries, "qwen2.5:1.5b")
        q7_map, q7_stats = _ollama_decompose_all(raw_queries, "qwen2.5:7b-instruct")
        decomp_data = {
            "rule": {
                "cold_first_s": 0.0,
                "warm_mean_s": 0.0,
                "vram_mb": 0.0,
                "parse_ok_rate": 1.0,
                "roles": dict(Counter(v["role"] for v in rule_map.values())),
                "items": rule_map,
            },
            "q15b": {
                "model": "qwen2.5:1.5b",
                **q15_stats,
                "roles": dict(Counter(v["role"] for v in q15_map.values())),
                "items": q15_map,
            },
            "q7b": {
                "model": "qwen2.5:7b-instruct",
                **q7_stats,
                "roles": dict(Counter(v["role"] for v in q7_map.values())),
                "items": q7_map,
            },
        }
        args.decomp_cache.parent.mkdir(parents=True, exist_ok=True)
        args.decomp_cache.write_text(json.dumps(decomp_data, indent=2) + "\n")

    print(
        "[decomp]",
        {k: {kk: vv for kk, vv in v.items() if kk != "items"} for k, v in decomp_data.items()},
    )

    npz = np.load(args.cache_npz, allow_pickle=True)
    tkeys = npz["text_keys__pecore_b16"].tolist()
    tembs = npz["text_embs__pecore_b16"].astype(np.float32)
    tmap_b16 = {k: tembs[i] for i, k in enumerate(tkeys)}
    cfg = SporeConfig()

    all_texts: set[str] = set()
    for src in ("rule", "q15b", "q7b"):
        for d in decomp_data[src]["items"].values():
            all_texts.update([d["qa"], d["qb"], d["rewrite"], *d["attributes"]])
    for q in raw_queries:
        all_texts.add(q["query"].strip())
        all_texts.update(extract_terms(q["query"]))

    missing_b16 = sorted(t for t in all_texts if t and t not in tmap_b16)
    if missing_b16:
        tmap_b16.update(_encode_texts_pe_b16(missing_b16))

    queries_data: list[dict[str, Any]] = []
    needed_by_clip: dict[str, set[int]] = {}
    ts_by_clip: dict[str, list[float]] = {}
    for cuid, qs in by_clip.items():
        ts = npz[f"{cuid}__ts"].tolist()
        ts_by_clip[cuid] = ts
        emb = npz[f"{cuid}__pecore_b16"].astype(np.float32)
        span = (ts[-1] - ts[0]) if len(ts) >= 2 else 0.0
        gap5 = max(0.75, min(6.0, span / (5 * 14.0)))
        gap8 = max(0.75, min(6.0, span / (8 * 14.0)))
        gap16 = max(0.75, min(6.0, span / (16 * 14.0)))
        needed_by_clip.setdefault(cuid, set())
        for q in qs:
            z = _z_curve_for_query(emb, tmap_b16, q.query)
            idx5 = nms_select_indices(z, ts, 5, min_gap_s=gap5)
            idx8 = nms_select_indices(z, ts, 8, min_gap_s=gap8)
            idx16 = nms_select_indices(z, ts, 16, min_gap_s=gap16)
            ukey = f"{cuid}::{q.query_id}"
            u_rule = _build_union_pool(idx5, ts, emb, tmap_b16, decomp_data["rule"]["items"][ukey], max_total=8)
            u_q15 = _build_union_pool(idx5, ts, emb, tmap_b16, decomp_data["q15b"]["items"][ukey], max_total=8)
            u_q7 = _build_union_pool(idx5, ts, emb, tmap_b16, decomp_data["q7b"]["items"][ukey], max_total=8)
            for idx in (*idx5, *idx8, *idx16, *u_rule, *u_q15, *u_q7):
                needed_by_clip[cuid].add(int(idx))
            queries_data.append({
                "clip_uid": cuid,
                "query_id": q.query_id,
                "ukey": ukey,
                "query": q.query,
                "gt_start_s": q.gt_start_s,
                "gt_end_s": q.gt_end_s,
                "ts": ts,
                "emb": emb,
                "z": z,
                "idx5": idx5,
                "idx8": idx8,
                "idx16": idx16,
                "u_rule": u_rule,
                "u_q15": u_q15,
                "u_q7": u_q7,
            })

    cand_bgrs = {
        cuid: _decode_needed_indices(args.clips_dir / f"{cuid}.mp4", ts_by_clip[cuid], sorted(idxs), max_width=cfg.max_width)
        for cuid, idxs in needed_by_clip.items()
    }
    uniq_texts = sorted(t for t in all_texts if t)
    fmap_l14, tmap_l14, dt_l14 = _embed_candidates("PE-Core-L-14-336", "meta", cand_bgrs, uniq_texts, batch_size=16)

    buckets: dict[str, list[dict[str, Any]]] = {}
    for item in queries_data:
        cuid = item["clip_uid"]
        ukey = item["ukey"]
        ts = item["ts"]
        emb = item["emb"]
        z = item["z"]
        fm = fmap_l14[cuid]

        b5_b16, b5_l14, b5_plus = _score_base(item["idx5"], z, fm, tmap_l14, item["query"])
        _, b8_l14, b8_plus = _score_base(item["idx8"], z, fm, tmap_l14, item["query"])
        _, _, b16_plus = _score_base(item["idx16"], z, fm, tmap_l14, item["query"])
        buckets.setdefault("baseline_pe_b16", []).append(_eval_pick(item, item["idx5"], b5_b16))
        buckets.setdefault("base_k5_plus_b16", []).append(_eval_pick(item, item["idx5"], b5_plus))
        buckets.setdefault("orig_win_k5", []).append(
            _eval_pick(item, item["idx5"], b5_plus + _orig_window_control_scores(item["idx5"], ts, z, b5_l14))
        )
        buckets.setdefault("base_k8_plus_b16", []).append(_eval_pick(item, item["idx8"], b8_plus))
        buckets.setdefault("orig_win_k8", []).append(
            _eval_pick(item, item["idx8"], b8_plus + _orig_window_control_scores(item["idx8"], ts, z, b8_l14))
        )
        buckets.setdefault("base_k16_plus_b16", []).append(_eval_pick(item, item["idx16"], b16_plus))

        for tag, uk in (("rule", "u_rule"), ("q15b", "u_q15"), ("q7b", "u_q7")):
            d = decomp_data[tag]["items"][ukey]
            sym5, asym5, gran5_b = _asymmetric_window_scores(item["idx5"], ts, emb, tmap_b16, d)
            p2s5_l, gran5_l = _cand_subquery_l14_scores(item["idx5"], fm, tmap_l14, d)
            buckets.setdefault(f"p1_{tag}_sym_k5", []).append(_eval_pick(item, item["idx5"], b5_plus + 0.5 * sym5))
            buckets.setdefault(f"p1_{tag}_asym_k5", []).append(
                _eval_pick(item, item["idx5"], b5_plus + 0.35 * asym5 + 0.25 * p2s5_l)
            )
            buckets.setdefault(f"p2_{tag}_gran_k5", []).append(
                _eval_pick(item, item["idx5"], b5_plus + 0.25 * gran5_b + 0.25 * gran5_l)
            )
            buckets.setdefault(f"p1p2_{tag}_k5", []).append(
                _eval_pick(item, item["idx5"], b5_plus + 0.30 * asym5 + 0.20 * p2s5_l + 0.25 * gran5_l)
            )

            _, asym8, _ = _asymmetric_window_scores(item["idx8"], ts, emb, tmap_b16, d)
            p2s8_l, gran8_l = _cand_subquery_l14_scores(item["idx8"], fm, tmap_l14, d)
            buckets.setdefault(f"p1_{tag}_asym_k8", []).append(
                _eval_pick(item, item["idx8"], b8_plus + 0.35 * asym8 + 0.25 * p2s8_l)
            )
            buckets.setdefault(f"p1p2_{tag}_k8", []).append(
                _eval_pick(item, item["idx8"], b8_plus + 0.30 * asym8 + 0.20 * p2s8_l + 0.25 * gran8_l)
            )

            upool = item[uk]
            _, _, bu_plus = _score_base(upool, z, fm, tmap_l14, item["query"])
            _, asym_u, _ = _asymmetric_window_scores(upool, ts, emb, tmap_b16, d)
            p2su_l, _ = _cand_subquery_l14_scores(upool, fm, tmap_l14, d)
            buckets.setdefault(f"p1_{tag}_union8_asym", []).append(
                _eval_pick(item, upool, bu_plus + 0.35 * asym_u + 0.25 * p2su_l)
            )

    summary = {k: _agg(v) for k, v in buckets.items()}
    sample_examples = [
        {
            "query": q["query"],
            "rule": {k: decomp_data["rule"]["items"][f"{q['clip_uid']}::{q['query_id']}"][k] for k in ("role", "qa", "qb", "rewrite")},
            "q15b": {k: decomp_data["q15b"]["items"][f"{q['clip_uid']}::{q['query_id']}"][k] for k in ("role", "qa", "qb", "rewrite")},
            "q7b": {k: decomp_data["q7b"]["items"][f"{q['clip_uid']}::{q['query_id']}"][k] for k in ("role", "qa", "qb", "rewrite")},
        }
        for q in raw_queries[:5]
    ]
    out = {
        "queries": len(queries_data),
        "pe_l14_encode_s": round(dt_l14, 2),
        "decomp_stats": {k: {kk: vv for kk, vv in v.items() if kk != "items"} for k, v in decomp_data.items()},
        "qualitative_examples": sample_examples,
        "summary": summary,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    for k, v in summary.items():
        print(f"{k:22s}: {v}")


if __name__ == "__main__":
    main()
