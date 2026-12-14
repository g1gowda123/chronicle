#!/usr/bin/env python3
"""4-way Pareto benchmark: Uniform+VLM vs SPORE+VLM vs SPORE+Detector vs Dense.

Evaluates semantic accuracy, latency, detector/VLM calls, store size, and
evidence bytes per query across local egocentric clips and saved SPORE stores.
By default, retrieval runs *without* passing ground-truth question timestamps
(``at_time=None``) so there is zero temporal leakage.
"""

from __future__ import annotations

import argparse
import base64
import gc
import json
import re
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for path in (str(ROOT), str(ROOT / "scripts")):
    if path not in sys.path:
        sys.path.insert(0, path)

from chronicle.perception.capsules import CapsuleStore  # noqa: E402
from chronicle.perception.config import PerceptionConfig  # noqa: E402
from chronicle.perception.detector import build_detector  # noqa: E402
from chronicle.perception.embedder import build_embedder  # noqa: E402
from chronicle.perception.hands import build_hands  # noqa: E402
from chronicle.perception.sources import VideoSource  # noqa: E402
from chronicle.perception.spore import (  # noqa: E402
    SporeAnswer,
    SporeConfig,
    SporePerceiver,
    SporeQueryEngine,
    _resize_max_width,
)
from scripts.spore_real_bench import _semantic_match  # noqa: E402


@dataclass(slots=True)
class FramePayload:
    timestamp: float
    jpeg_bytes: bytes


class OllamaVLM:
    """Multi-frame VLM reader backed by a local Ollama server via labeled contact sheet."""

    def __init__(
        self,
        model: str = "qwen2.5vl:3b",
        *,
        host: str = "http://127.0.0.1:11434",
        timeout_s: float = 120.0,
        num_predict: int = 64,
        num_ctx: int = 4096,
        tile_width: int = 256,
        tile_height: int = 192,
        temperature: float = 0.0,
    ) -> None:
        self.model = model
        self.host = host.rstrip("/")
        self.timeout_s = float(timeout_s)
        self.num_predict = int(num_predict)
        self.num_ctx = int(num_ctx)
        self.tile_width = int(tile_width)
        self.tile_height = int(tile_height)
        self.temperature = float(temperature)

    def _build_contact_sheet(self, frames: list[FramePayload]) -> str:
        cols = 3 if len(frames) > 2 else max(1, len(frames))
        rows = max(1, (len(frames) + cols - 1) // cols)
        tiles: list[np.ndarray] = []
        for idx, frame in enumerate(frames):
            arr = np.frombuffer(frame.jpeg_bytes, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is None:
                img = np.zeros((self.tile_height, self.tile_width, 3), dtype=np.uint8)
            else:
                img = cv2.resize(
                    img,
                    (self.tile_width, self.tile_height),
                    interpolation=cv2.INTER_AREA,
                )
            label = f"#{idx + 1} t={frame.timestamp:.1f}s"
            cv2.rectangle(img, (0, 0), (130, 22), (0, 0, 0), -1)
            cv2.putText(
                img,
                label,
                (4, 16),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            tiles.append(img)
        while len(tiles) < rows * cols:
            tiles.append(np.zeros((self.tile_height, self.tile_width, 3), dtype=np.uint8))
        grid_rows = [
            np.hstack(tiles[r * cols : (r + 1) * cols]) for r in range(rows)
        ]
        sheet = np.vstack(grid_rows)
        ok, buf = cv2.imencode(".jpg", sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        raw = buf.tobytes() if ok else frames[0].jpeg_bytes
        return base64.b64encode(raw).decode("ascii")

    def _unload(self) -> None:
        payload = {"model": self.model, "keep_alive": 0}
        request = urllib.request.Request(
            f"{self.host}/api/generate",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=15.0) as resp:
                resp.read()
        except Exception:
            pass

    @staticmethod
    def _is_corrupted(text: str) -> bool:
        stripped = text.strip()
        return len(stripped) >= 12 and len(set(stripped.replace(" ", ""))) <= 3

    def _call_ollama(self, prompt: str, images_b64: list[str]) -> tuple[str, float]:
        payload = {
            "model": self.model,
            "prompt": prompt,
            "images": images_b64,
            "stream": False,
            "keep_alive": "10m",
            "options": {
                "temperature": self.temperature,
                "num_predict": self.num_predict,
                "num_ctx": self.num_ctx,
            },
        }
        request = urllib.request.Request(
            f"{self.host}/api/generate",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                data = json.loads(response.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Ollama request failed at {self.host}: {exc}") from exc
        elapsed = time.perf_counter() - t0
        text = " ".join(str(data.get("response") or "").strip().split())
        return text or "not enough evidence", elapsed

    def answer(
        self,
        question: str,
        frames: list[FramePayload],
    ) -> tuple[str, float]:
        if not frames:
            return "not enough evidence", 0.0
        stamps = ", ".join(f"#{i + 1} t={f.timestamp:.1f}s" for i, f in enumerate(frames))
        prompt = (
            f"You see a grid of {len(frames)} chronological egocentric video keyframes "
            f"({stamps}). Answer concisely in one short phrase using only what is visible "
            f"(for location questions name the object and its support surface such as "
            f"countertop, table, desk, shelf, floor, wall, parking lot, road, or chair; "
            f"for counting give the number; for time give seconds from the frame label). "
            f"If the object or answer is not visible in any tile, reply 'not enough evidence'.\n"
            f"Question: {question}\nAnswer:"
        )
        sheet_b64 = self._build_contact_sheet(frames)
        text, elapsed = self._call_ollama(prompt, [sheet_b64])
        if self._is_corrupted(text):
            # Ollama's Qwen2.5-VL runner can corrupt its KV slot on certain inputs;
            # unload to reset the runner and retry per-frame if the sheet still fails.
            self._unload()
            text, dt2 = self._call_ollama(prompt, [sheet_b64])
            elapsed += dt2
            if self._is_corrupted(text):
                self._unload()
                candidates: list[str] = []
                for frame in frames:
                    single_prompt = (
                        f"You see one egocentric video frame at t={frame.timestamp:.1f}s. "
                        f"Answer concisely in one short phrase (or reply 'not enough evidence').\n"
                        f"Question: {question}\nAnswer:"
                    )
                    single_b64 = base64.b64encode(frame.jpeg_bytes).decode("ascii")
                    ans_i, dt_i = self._call_ollama(single_prompt, [single_b64])
                    elapsed += dt_i
                    if self._is_corrupted(ans_i):
                        self._unload()
                        continue
                    if "not enough evidence" not in ans_i.lower():
                        candidates.append(ans_i)
                text = candidates[0] if candidates else "not enough evidence"
        return text, elapsed


def _encode_frame_jpeg(
    frame: np.ndarray, *, max_width: int = 640, quality: int = 82
) -> bytes:
    resized, _ = _resize_max_width(frame, max_width)
    ok, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return b""
    return buf.tobytes()


def _sample_uniform_video(
    clip_path: Path, k: int, *, max_width: int = 640, quality: int = 82, sample_fps: float = 4.0
) -> tuple[list[FramePayload], float, int]:
    """Read k uniformly spaced frames from raw video. Returns (frames, duration_s, dense_calls)."""
    source = VideoSource(str(clip_path))
    all_frames: list[tuple[float, np.ndarray]] = []
    min_step = 1.0 / max(0.1, sample_fps)
    last_ts = -1e9
    duration_s = float(source.duration or 0.0)
    try:
        for frame, ts, _idx in source:
            if ts - last_ts + 1e-6 >= min_step:
                all_frames.append((float(ts), frame))
                last_ts = float(ts)
    finally:
        source.close()
    if not all_frames:
        return [], duration_s, 0
    duration_s = max(duration_s, all_frames[-1][0])
    dense_calls = len(all_frames)
    total = len(all_frames)
    indices = sorted(
        {
            min(total - 1, int(round(i * (total - 1) / max(1, k - 1))))
            for i in range(min(k, total))
        }
    )
    sampled = [
        FramePayload(
            timestamp=all_frames[idx][0],
            jpeg_bytes=_encode_frame_jpeg(
                all_frames[idx][1], max_width=max_width, quality=quality
            ),
        )
        for idx in indices
    ]
    return sampled, duration_s, dense_calls


def _sample_uniform_store(store: CapsuleStore, k: int) -> list[FramePayload]:
    if not store.contexts:
        return []
    total = len(store.contexts)
    indices = sorted(
        {
            min(total - 1, int(round(i * (total - 1) / max(1, k - 1))))
            for i in range(min(k, total))
        }
    )
    return [
        FramePayload(
            timestamp=float(store.contexts[idx].timestamp),
            jpeg_bytes=store.contexts[idx].image_jpeg,
        )
        for idx in indices
        if store.contexts[idx].image_jpeg
    ]


def _score_vlm_text(question: dict[str, Any], prediction: str) -> bool | None:
    abstained = "not enough evidence" in prediction.lower()
    fake = SporeAnswer(
        question=question["query"],
        terms=[],
        answer=prediction,
        abstained=abstained,
    )
    if question.get("category") == "temporal" and not abstained:
        match = re.search(r"(\d+(?:\.\d+)?)\s*(?:seconds?|s)\b", prediction.lower())
        if match:
            from chronicle.perception.spore import Binding
            from chronicle.types import BBox

            fake.bindings.append(
                Binding(
                    term="temporal",
                    label="temporal",
                    capsule_id="",
                    confidence=1.0,
                    timestamp=float(match.group(1)),
                    bbox=BBox(0, 0, 1, 1),
                )
            )
    return _semantic_match(question, fake)


def _store_disk_bytes(store_path: Path) -> int:
    if not store_path.exists():
        return 0
    total = store_path.stat().st_size
    evidence_dir = store_path.parent / f"{store_path.stem}_evidence"
    if evidence_dir.is_dir():
        for child in evidence_dir.iterdir():
            if child.is_file():
                total += child.stat().st_size
    return total


def _agg_records(records: list[dict[str, Any]], key: str) -> dict[str, Any]:
    vals = [r[key]["correct"] for r in records if r[key] and r[key]["correct"] is not None]
    latencies = [r[key]["elapsed_s"] for r in records if r[key]]
    ev_bytes = [r[key]["evidence_bytes"] for r in records if r[key]]
    det_calls = [r[key].get("detector_calls", 0) for r in records if r[key]]
    return {
        "scored": len(vals),
        "correct": sum(1 for v in vals if v),
        "accuracy": round(sum(1 for v in vals if v) / max(1, len(vals)), 4),
        "mean_latency_s": round(sum(latencies) / max(1, len(latencies)), 3),
        "mean_evidence_kb": round(sum(ev_bytes) / max(1, len(ev_bytes)) / 1024.0, 2),
        "mean_detector_calls": round(sum(det_calls) / max(1, len(det_calls)), 2),
    }


def prepare_clip_phase1(
    *,
    name: str,
    clip_path: Path | None,
    questions: list[dict[str, Any]],
    store_path: Path,
    k: int = 5,
    use_timestamp: bool = False,
    skip_detector: bool = False,
) -> dict[str, Any]:
    """Run SPORE ingest, retrieval, and deterministic detector path (no VLM yet)."""
    perception = PerceptionConfig()
    embedder = build_embedder(perception, source_name=str(clip_path or name))
    detector = None if skip_detector else build_detector(perception, source_name=str(clip_path or name))

    if store_path.exists():
        store = CapsuleStore.load(store_path)
        ingest_s = 0.0
    else:
        assert clip_path is not None
        hands = build_hands(perception, source_name=str(clip_path))
        perceiver = SporePerceiver(
            SporeConfig(),
            perception,
            embedder=embedder,
            hands=hands,
        )
        t_ing = time.perf_counter()
        store = perceiver.ingest(str(clip_path))
        ingest_s = time.perf_counter() - t_ing
        store_path.parent.mkdir(parents=True, exist_ok=True)
        store.save(
            store_path,
            split=True,
            include_view_images=False,
            include_scene_images=False,
        )
        hands.close()

    store_bytes = _store_disk_bytes(store_path)
    if clip_path is not None and clip_path.exists():
        uniform_frames, duration_s, dense_calls = _sample_uniform_video(clip_path, k)
    else:
        uniform_frames = _sample_uniform_store(store, k)
        duration_s = max((c.timestamp for c in store.contexts), default=0.0)
        dense_calls = int(round(duration_s * 4.0))

    uniform_bytes = sum(len(f.jpeg_bytes) for f in uniform_frames)

    engine_vlm = SporeQueryEngine(
        store,
        SporeConfig(late_binding=False),
        perception,
        embedder=embedder,
        source=str(clip_path or name),
    )
    engine_det = (
        None
        if skip_detector
        else SporeQueryEngine(
            store,
            SporeConfig(),
            perception,
            embedder=embedder,
            detector=detector,
            source=str(clip_path or name),
        )
    )

    items: list[dict[str, Any]] = []
    for q in questions:
        query = q["query"]
        at_time = q.get("timestamp") if use_timestamp else None

        t_ret0 = time.perf_counter()
        retrieved = engine_vlm.retrieve_contexts(
            query, top_k=k, at_time=at_time, min_gap_s=1.5, chronological=True
        )
        ret_s = time.perf_counter() - t_ret0
        spore_frames = [
            FramePayload(
                timestamp=float(item.context.timestamp),
                jpeg_bytes=item.context.image_jpeg,
            )
            for item in retrieved
            if item.context.image_jpeg
        ]
        s_bytes = sum(len(f.jpeg_bytes) for f in spore_frames)

        det_record: dict[str, Any] = {}
        if engine_det is not None:
            det_ans = engine_det.answer(query, at_time=at_time)
            det_ok = _semantic_match(q, det_ans)
            det_record = {
                "answer": det_ans.answer,
                "correct": det_ok,
                "elapsed_s": det_ans.elapsed_s,
                "detector_calls": det_ans.detector_calls,
                "evidence_bytes": det_ans.evidence_bytes,
            }

        items.append(
            {
                "question": q,
                "uniform_frames": uniform_frames,
                "uniform_bytes": uniform_bytes,
                "spore_frames": spore_frames,
                "spore_bytes": s_bytes,
                "retrieval_s": ret_s,
                "spore_detector": det_record,
            }
        )

    embedder.close()
    if detector is not None:
        detector.close()
    return {
        "name": name,
        "duration_s": round(duration_s, 2),
        "questions": len(items),
        "store_mb": round(store_bytes / (1024.0 * 1024.0), 2),
        "ingest_s": round(ingest_s, 2),
        "dense_detector_calls": dense_calls,
        "skip_detector": skip_detector,
        "items": items,
    }


def run_vlm_phase2(prepared: dict[str, Any], vlm: OllamaVLM) -> dict[str, Any]:
    """Run VLM evaluation over pre-retrieved frames with full GPU memory free."""
    records: list[dict[str, Any]] = []
    items = prepared["items"]
    if items and items[0]["uniform_frames"]:
        vlm.answer("Describe briefly.", [items[0]["uniform_frames"][0]])

    for item in items:
        q = item["question"]
        query = q["query"]
        u_frames = item["uniform_frames"]
        s_frames = item["spore_frames"]

        u_ans, u_vlm_s = vlm.answer(query, u_frames)
        u_ok = _score_vlm_text(q, u_ans)

        s_ans, s_vlm_s = vlm.answer(query, s_frames)
        s_ok = _score_vlm_text(q, s_ans)

        records.append(
            {
                "query": query,
                "expected": q.get("answers") or q.get("answer"),
                "category": q.get("category", ""),
                "timestamp": q.get("timestamp"),
                "uniform_vlm": {
                    "answer": u_ans,
                    "correct": u_ok,
                    "elapsed_s": round(u_vlm_s, 3),
                    "evidence_bytes": item["uniform_bytes"],
                    "timestamps": [round(f.timestamp, 2) for f in u_frames],
                },
                "spore_vlm": {
                    "answer": s_ans,
                    "correct": s_ok,
                    "retrieval_s": round(item["retrieval_s"], 4),
                    "vlm_s": round(s_vlm_s, 3),
                    "elapsed_s": round(item["retrieval_s"] + s_vlm_s, 3),
                    "evidence_bytes": item["spore_bytes"],
                    "timestamps": [round(f.timestamp, 2) for f in s_frames],
                },
                "spore_detector": item["spore_detector"],
            }
        )

    return {
        "name": prepared["name"],
        "duration_s": prepared["duration_s"],
        "questions": prepared["questions"],
        "store_mb": prepared["store_mb"],
        "ingest_s": prepared["ingest_s"],
        "dense_detector_calls": prepared["dense_detector_calls"],
        "uniform_vlm": _agg_records(records, "uniform_vlm"),
        "spore_vlm": _agg_records(records, "spore_vlm"),
        "spore_detector": None if prepared["skip_detector"] else _agg_records(records, "spore_detector"),
        "records": records,
    }


def _build_aria_multi_225s(out_dir: Path) -> tuple[Path, list[dict[str, Any]]]:
    """Concatenate 5 distinct 45s Aria domains into a 225s continuous session."""
    import subprocess

    clips = [
        Path("data/real/aria_cook_45s.mp4"),
        Path("data/footage/aria_eat_0_45s.mp4"),
        Path("data/footage/aria_clean_0_45s.mp4"),
        Path("data/footage/aria_play_3_45s.mp4"),
        Path("data/footage/aria_walk_0_45s.mp4"),
    ]
    out_dir.mkdir(parents=True, exist_ok=True)
    merged = out_dir / "aria_multi_225s.mp4"
    if not merged.exists():
        concat_file = out_dir / "concat.txt"
        concat_file.write_text(
            "\n".join(f"file '{c.resolve()}'" for c in clips) + "\n",
            encoding="utf-8",
        )
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_file),
                "-c",
                "copy",
                str(merged),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    # Distinct, unambiguous questions across the 5 rooms (no timestamp leakage).
    questions = [
        {"query": "Where is the knife?", "answers": ["countertop", "kitchen", "counter"], "category": "object_location", "timestamp": 12.0},
        {"query": "Where is the rice cooker?", "answers": ["countertop", "kitchen", "counter"], "category": "object_location", "timestamp": 12.0},
        {"query": "Where is the toaster?", "answers": ["countertop", "kitchen", "counter"], "category": "object_location", "timestamp": 12.0},
        {"query": "Where is the cutting board?", "answers": ["countertop", "kitchen", "counter"], "category": "object_location", "timestamp": 12.0},
        {"query": "What is the person slicing?", "answers": ["tomatoes", "tomato"], "category": "activity", "timestamp": 12.0},
        {"query": "Where are my keys?", "answers": ["I don't have that in my memory."], "category": "unknown", "timestamp": 20.0},
        {"query": "Where is the plate?", "answers": ["table", "dining table", "countertop"], "category": "object_location", "timestamp": 65.0},
        {"query": "Where is the sofa?", "answers": ["floor"], "category": "object_location", "timestamp": 110.0},
        {"query": "What colour is the sofa?", "answers": ["grey", "gray"], "category": "attribute", "timestamp": 110.0},
        {"query": "Where is the book?", "answers": ["table", "coffee table"], "category": "object_location", "timestamp": 168.9},
        {"query": "Where is the car?", "answers": ["parking lot", "road"], "category": "object_location", "timestamp": 188.0},
        {"query": "Where is the person?", "answers": ["parking lot", "road", "pavement"], "category": "object_location", "timestamp": 204.0},
        {"query": "What colour is the person's shirt?", "answers": ["green", "teal"], "category": "attribute", "timestamp": 204.0},
        {"query": "How many people are in the outdoor scene?", "answers": ["3"], "category": "counting", "timestamp": 218.0},
    ]
    return merged, questions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="qwen2.5vl:3b")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--use-timestamp", action="store_true")
    parser.add_argument("--skip-detector", action="store_true")
    parser.add_argument("--cache-dir", type=Path, default=Path("runs/spore_vlm_pareto/stores"))
    parser.add_argument("--out", type=Path, default=Path("runs/spore_vlm_pareto/summary.json"))
    parser.add_argument("--suite", choices=("short", "long", "z210", "all"), default="all")
    args = parser.parse_args()

    prepared_list: list[dict[str, Any]] = []

    if args.suite in {"short", "all"}:
        short_specs = [
            ("cook_45s", Path("data/real/aria_cook_45s.mp4"), Path("data/qa/cook_45s.json")),
            ("switch_34s", Path("data/real/holoassist_switch_34s.mp4"), Path("data/qa/holoassist_switch.json")),
            ("play_45s", Path("data/real/aria_play_45s.mp4"), Path("data/qa/play_45s.json")),
            ("eat_0_45s", Path("data/footage/aria_eat_0_45s.mp4"), Path("data/qa/aria_eat_0_45s.json")),
            ("clean_0_45s", Path("data/footage/aria_clean_0_45s.mp4"), Path("data/qa/aria_clean_0_45s.json")),
            ("play_3_45s", Path("data/footage/aria_play_3_45s.mp4"), Path("data/qa/aria_play_3_45s.json")),
        ]
        for name, clip, qa_path in short_specs:
            if not clip.exists() or not qa_path.exists():
                continue
            qs = json.loads(qa_path.read_text())["questions"]
            print(f"[phase1] {name} ({len(qs)} Qs)...", flush=True)
            prepared_list.append(
                prepare_clip_phase1(
                    name=name,
                    clip_path=clip,
                    questions=qs,
                    store_path=args.cache_dir / f"{name}_store/store.json",
                    k=args.k,
                    use_timestamp=args.use_timestamp,
                    skip_detector=args.skip_detector,
                )
            )

    if args.suite in {"long", "all"}:
        merged_clip, multi_qs = _build_aria_multi_225s(args.cache_dir.parent)
        print(f"[phase1] aria_multi_225s ({len(multi_qs)} Qs)...", flush=True)
        prepared_list.append(
            prepare_clip_phase1(
                name="aria_multi_225s",
                clip_path=merged_clip,
                questions=multi_qs,
                store_path=args.cache_dir / "aria_multi_225s_store/store.json",
                k=args.k,
                use_timestamp=args.use_timestamp,
                skip_detector=args.skip_detector,
            )
        )

    if args.suite in {"z210", "all"}:
        z210_store = Path("research/spore/results/z210_split_noviews/store.json")
        z210_rep = Path("research/spore/results/z210_report.json")
        if z210_store.exists() and z210_rep.exists():
            rep = json.loads(z210_rep.read_text())
            qs = [
                {
                    "query": r["query"],
                    "answer": r["expected"],
                    "category": r.get("category", ""),
                    "timestamp": r.get("timestamp"),
                }
                for r in rep["results"]
            ]
            print(f"[phase1] z210_257s ({len(qs)} Qs from saved store)...", flush=True)
            prepared_list.append(
                prepare_clip_phase1(
                    name="z210_257s",
                    clip_path=None,
                    questions=qs,
                    store_path=z210_store,
                    k=args.k,
                    use_timestamp=args.use_timestamp,
                    skip_detector=args.skip_detector,
                )
            )

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass

    vlm = OllamaVLM(model=args.model)
    vlm._unload()
    benchmarks: list[dict[str, Any]] = []
    for prepared in prepared_list:
        print(f"[phase2-vlm] {prepared['name']} ({prepared['questions']} Qs)...", flush=True)
        benchmarks.append(run_vlm_phase2(prepared, vlm))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"model": args.model, "k": args.k, "benchmarks": benchmarks}, indent=2))
    print("\n=== PARETO SUMMARY ===", flush=True)
    for b in benchmarks:
        u = b["uniform_vlm"]
        s = b["spore_vlm"]
        d = b["spore_detector"]
        d_str = f"{d['accuracy']:.3f} ({d['mean_detector_calls']} calls, {d['mean_latency_s']}s)" if d else "n/a"
        print(
            f"{b['name']:12s} | store={b['store_mb']:.2f}MB | "
            f"Uniform+VLM={u['accuracy']:.3f} ({u['mean_latency_s']}s, {u['mean_evidence_kb']}KB) | "
            f"SPORE+VLM={s['accuracy']:.3f} ({s['mean_latency_s']}s, {s['mean_evidence_kb']}KB) | "
            f"SPORE+Det={d_str} | Dense={b['dense_detector_calls']} calls",
            flush=True,
        )


if __name__ == "__main__":
    main()
