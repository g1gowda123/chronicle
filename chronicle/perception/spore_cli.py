"""Composable Unix-style CLI for SPORE (`spore ingest|inspect|retrieve|localize|ask`).

Examples::

    spore ingest clip.mp4 --dense --out runs/session/store.json
    spore localize runs/session/store.json "where did I put the cup?" --top-k 5
    spore ingest clip.mp4 --out runs/session/store.json
    spore inspect runs/session/store.json
    spore retrieve runs/session/store.json "what is the person slicing?" --top-k 5
    printf "where is my cup?\\nwhere are my keys?\\n" | spore ask runs/session/store.json -
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from chronicle.perception.capsules import CapsuleStore
from chronicle.perception.config import PerceptionConfig
from chronicle.perception.spore_engine import SporeQueryEngine
from chronicle.perception.spore_models import SporeConfig
from chronicle.perception.spore_perceiver import SporePerceiver


def _resolve_store_path(target: str | Path) -> Path:
    path = Path(target).expanduser()
    if path.is_dir():
        return path / "store.json"
    return path


def _store_summary(store: CapsuleStore, store_path: Path | None = None) -> dict[str, Any]:
    return {
        "store_path": str(store_path) if store_path is not None else None,
        "capsules": len(store.capsules),
        "actions": len(store.actions),
        "scenes": len(store.scenes),
        "contexts": len(store.contexts),
    }


def _perception_from_args(args: argparse.Namespace, *, dense: bool = False) -> PerceptionConfig:
    if dense:
        cfg = PerceptionConfig.dense_nlq(model=getattr(args, "model", "PE-Core-L-14-336"))
    else:
        cfg = PerceptionConfig()
    if getattr(args, "detector", None) and args.detector != "auto":
        cfg.detector.backend = args.detector
    if getattr(args, "hands", None) and args.hands != "auto":
        cfg.hands.backend = args.hands
    if getattr(args, "embedder", None) and args.embedder != "auto":
        cfg.embedder.backend = args.embedder
    return cfg


def _read_lines(value: str) -> list[str]:
    if value == "-":
        items = [line.strip() for line in sys.stdin if line.strip()]
        if not items:
            raise SystemExit("no queries provided on stdin")
        return items
    if not value.strip():
        raise SystemExit("query must not be empty")
    return [value]


def cmd_ingest(args: argparse.Namespace) -> int:
    video = Path(args.video).expanduser()
    if not video.is_file():
        raise SystemExit(f"video not found: {video}")
    store_path = _resolve_store_path(args.out)
    dense = bool(getattr(args, "dense", False))
    spore_cfg = (
        SporeConfig.dense_nlq(target_frames=args.target_frames)
        if dense
        else SporeConfig(max_capsules=args.max_capsules)
    )
    perceiver = SporePerceiver(spore_cfg, _perception_from_args(args, dense=dense))
    try:
        store = perceiver.ingest(str(video), max_frames=args.max_frames)
    finally:
        perceiver.close()
    store_path.parent.mkdir(parents=True, exist_ok=True)
    store.save(
        store_path,
        split=not args.monolithic,
        include_view_images=False,
        include_scene_images=False,
    )
    print(json.dumps(_store_summary(store, store_path), indent=2))
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    store_path = _resolve_store_path(args.store)
    if not store_path.is_file():
        raise SystemExit(f"SPORE store not found: {store_path}")
    store = CapsuleStore.load(store_path)
    print(json.dumps(_store_summary(store, store_path), indent=2))
    return 0


def cmd_retrieve(args: argparse.Namespace) -> int:
    store_path = _resolve_store_path(args.store)
    if not store_path.is_file():
        raise SystemExit(f"SPORE store not found: {store_path}")
    queries = _read_lines(args.query)
    is_stream = args.query == "-"
    store = CapsuleStore.load(store_path)
    engine = SporeQueryEngine(store, SporeConfig(late_binding=False), _perception_from_args(args))
    try:
        for q in queries:
            hits = [
                item.as_dict()
                for item in engine.retrieve_contexts(
                    q,
                    top_k=args.top_k,
                    at_time=args.at_time,
                    chronological=args.chronological,
                )
            ]
            payload = {"query": q, "contexts": hits}
            print(json.dumps(payload) if is_stream else json.dumps(payload, indent=2))
    finally:
        engine.close()
    return 0


def cmd_localize(args: argparse.Namespace) -> int:
    store_path = _resolve_store_path(args.store)
    if not store_path.is_file():
        raise SystemExit(f"SPORE store not found: {store_path}")
    queries = _read_lines(args.query)
    is_stream = args.query == "-"
    store = CapsuleStore.load(store_path)
    engine = SporeQueryEngine(
        store,
        SporeConfig.dense_nlq(),
        _perception_from_args(args, dense=True),
    )
    try:
        for q in queries:
            moments = [
                item.as_dict()
                for item in engine.localize_moments(
                    q,
                    top_k=args.top_k,
                    max_timestamp=args.at_time,
                )
            ]
            payload = {"query": q, "moments": moments}
            print(json.dumps(payload) if is_stream else json.dumps(payload, indent=2))
    finally:
        engine.close()
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    store_path = _resolve_store_path(args.store)
    if not store_path.is_file():
        raise SystemExit(f"SPORE store not found: {store_path}")
    questions = _read_lines(args.question)
    is_stream = args.question == "-"
    store = CapsuleStore.load(store_path)
    engine = SporeQueryEngine(
        store,
        SporeConfig(late_binding=not args.no_detector),
        _perception_from_args(args),
    )
    try:
        for q in questions:
            ans = engine.answer(q, budget=args.budget, at_time=args.at_time)
            payload = ans.as_dict()
            print(json.dumps(payload) if is_stream else json.dumps(payload, indent=2))
    finally:
        engine.close()
    return 0


def _add_backend_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--detector", default="auto", choices=("auto", "color", "yolo-world"))
    parser.add_argument("--hands", default="auto", choices=("auto", "color", "mediapipe"))
    parser.add_argument(
        "--embedder",
        default="auto",
        choices=("auto", "color", "deterministic", "openclip"),
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="spore",
        description="SPORE sparse episodic memory: ingest, inspect, retrieve, ask.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    ingest = sub.add_parser("ingest", help="ingest a video into a label-free CapsuleStore")
    ingest.add_argument("video", help="path to input video")
    ingest.add_argument("--out", required=True, help="output store.json path or directory")
    ingest.add_argument("--max-frames", type=int, default=None)
    ingest.add_argument("--max-capsules", type=int, default=300)
    ingest.add_argument("--dense", action="store_true", help="zero-JPEG dense scene-embedding index (PE-Core)")
    ingest.add_argument("--target-frames", type=int, default=400, help="uniform frames to sample in --dense mode")
    ingest.add_argument("--model", default="PE-Core-L-14-336", help="encoder model for --dense mode")
    ingest.add_argument("--monolithic", action="store_true", help="write single JSON instead of split store")
    _add_backend_flags(ingest)
    ingest.set_defaults(func=cmd_ingest)

    inspect_cmd = sub.add_parser("inspect", help="print summary counts for a saved CapsuleStore")
    inspect_cmd.add_argument("store", help="path to store.json or store directory")
    inspect_cmd.set_defaults(func=cmd_inspect)

    retrieve = sub.add_parser("retrieve", help="retrieve sparse keyframes with zero detector calls")
    retrieve.add_argument("store", help="path to store.json or store directory")
    retrieve.add_argument("query", help="query text, or '-' to read one query per line from stdin (JSONL)")
    retrieve.add_argument("--top-k", type=int, default=5)
    retrieve.add_argument("--at-time", type=float, default=None)
    retrieve.add_argument("--chronological", action="store_true")
    _add_backend_flags(retrieve)
    retrieve.set_defaults(func=cmd_retrieve)

    localize = sub.add_parser("localize", help="localize [start, end] moments via dense z-curve + visual Otsu")
    localize.add_argument("store", help="path to store.json or store directory")
    localize.add_argument("query", help="query text, or '-' to read one query per line from stdin (JSONL)")
    localize.add_argument("--top-k", type=int, default=5)
    localize.add_argument("--at-time", type=float, default=None)
    localize.add_argument("--model", default="PE-Core-L-14-336", help="encoder model matching dense store")
    _add_backend_flags(localize)
    localize.set_defaults(func=cmd_localize)

    ask = sub.add_parser("ask", help="query a CapsuleStore with late-binding perception")
    ask.add_argument("store", help="path to store.json or store directory")
    ask.add_argument("question", help="question text, or '-' to read one question per line from stdin (JSONL)")
    ask.add_argument("--budget", type=int, default=None)
    ask.add_argument("--at-time", type=float, default=None)
    ask.add_argument("--no-detector", action="store_true", help="disable YOLO-World late binding")
    _add_backend_flags(ask)
    ask.set_defaults(func=cmd_ask)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args) or 0)
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = ["build_parser", "main"]
