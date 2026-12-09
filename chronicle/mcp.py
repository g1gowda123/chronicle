"""Minimal stdio Model Context Protocol (MCP) server for Chronicle memory vaults.

Implements newline-delimited JSON-RPC 2.0 over ``stdin``/``stdout`` using the
Python standard library alone so any MCP host (Claude Desktop, Cursor, local
agents) can query Chronicle, VFM, or SPORE memories without extra dependencies.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, TextIO

from chronicle import __version__
from chronicle.audio import TranscriptIndex, discover_transcript_sidecar
from chronicle.backends import open_backend
from chronicle.demo_data import demo_db_path
from chronicle.export import load_export_payload

PROTOCOL_VERSION = "2024-11-05"

TOOLS: list[dict[str, Any]] = [
    {
        "name": "ask_memory",
        "description": "Ask a natural-language question against a compiled Chronicle, VFM, or SPORE memory vault.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "question": {"type": "string", "description": "Question to ask the memory."},
                "db": {"type": "string", "description": "Optional path to .db or SPORE store.json."},
            },
            "required": ["question"],
        },
    },
    {
        "name": "retrieve_evidence",
        "description": "Retrieve timestamped evidence references matching a query without requiring an LLM.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query."},
                "top_k": {"type": "integer", "default": 5},
                "db": {"type": "string", "description": "Optional path to .db or SPORE store.json."},
            },
            "required": ["query"],
        },
    },
    {
        "name": "search_transcript",
        "description": "Search spoken transcript segments adjacent to the memory vault.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Spoken words or topic to search for."},
                "top_k": {"type": "integer", "default": 5},
                "db": {"type": "string", "description": "Optional path to .db, .json, or .srt."},
            },
            "required": ["query"],
        },
    },
    {
        "name": "export_memory",
        "description": "Inspect entities, zones, events, and metadata stored in a memory vault.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "db": {"type": "string", "description": "Optional path to .db or SPORE store.json."},
            },
        },
    },
]


class McpServer:
    """Stateless-per-call JSON-RPC 2.0 MCP handler over Chronicle memories."""

    def __init__(
        self,
        default_target: str | Path | None = None,
        *,
        backend: str = "auto",
    ) -> None:
        self.default_target = Path(default_target).expanduser() if default_target else None
        self.backend = backend

    def _resolve_target(self, arguments: dict[str, Any]) -> Path:
        raw = arguments.get("db")
        if raw:
            return Path(str(raw)).expanduser()
        if self.default_target is not None:
            return self.default_target
        return demo_db_path()

    def _open_for_query(self, target: Path):
        if self.backend == "chronicle":
            return open_backend("chronicle", target, load=True, read_only=True)
        from chronicle.backends import resolve_backend_name

        kind = resolve_backend_name(target, requested=self.backend)
        if kind == "chronicle":
            return open_backend("chronicle", target, load=True, read_only=True)
        return open_backend(kind, target)

    def _call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        target = self._resolve_target(arguments)
        if name == "ask_memory":
            question = str(arguments.get("question") or "").strip()
            if not question:
                raise ValueError("question must not be empty")
            backend = self._open_for_query(target)
            try:
                return backend.ask(question).to_dict()
            finally:
                backend.close()

        if name == "retrieve_evidence":
            query = str(arguments.get("query") or "").strip()
            if not query:
                raise ValueError("query must not be empty")
            top_k = int(arguments.get("top_k", 5))
            backend = self._open_for_query(target)
            try:
                refs = [ref.to_dict() for ref in backend.retrieve(query, top_k=top_k)]
                return {"query": query, "target": str(target), "evidence": refs}
            finally:
                backend.close()

        if name == "search_transcript":
            query = str(arguments.get("query") or "").strip()
            if not query:
                raise ValueError("query must not be empty")
            top_k = int(arguments.get("top_k", 5))
            sidecar = (
                target
                if target.suffix.lower() in {".srt", ".vtt"}
                else discover_transcript_sidecar(target)
            )
            if sidecar is None or not sidecar.is_file():
                return {"query": query, "target": str(target), "segments": []}
            index = TranscriptIndex.from_file(sidecar)
            return {
                "query": query,
                "source": str(sidecar),
                "segments": [seg.to_dict() for seg in index.search(query, top_k=top_k)],
            }

        if name == "export_memory":
            return load_export_payload(target, backend=self.backend)

        raise KeyError(f"unknown tool: {name}")

    def handle_message(self, msg: dict[str, Any]) -> dict[str, Any] | None:
        """Process one JSON-RPC message; returns ``None`` for notifications."""

        msg_id = msg.get("id")
        method = msg.get("method")
        params = msg.get("params") or {}

        if msg_id is None:
            return None

        try:
            if method == "initialize":
                result: Any = {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "chronicle-memory", "version": __version__},
                }
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": TOOLS}
            elif method == "tools/call":
                tool_name = str(params.get("name") or "")
                arguments = dict(params.get("arguments") or {})
                try:
                    payload = self._call_tool(tool_name, arguments)
                    result = {
                        "content": [{"type": "text", "text": json.dumps(payload)}],
                        "isError": False,
                    }
                except Exception as exc:
                    result = {
                        "content": [{"type": "text", "text": f"{type(exc).__name__}: {exc}"}],
                        "isError": True,
                    }
            else:
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "error": {"code": -32601, "message": f"Method not found: {method}"},
                }
            return {"jsonrpc": "2.0", "id": msg_id, "result": result}
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "error": {"code": -32603, "message": f"{type(exc).__name__}: {exc}"},
            }


def serve_stdio(
    default_target: str | Path | None = None,
    *,
    backend: str = "auto",
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
) -> int:
    """Run the MCP JSON-RPC 2.0 loop over ``stdin`` and ``stdout``."""

    in_stream = stdin or sys.stdin
    out_stream = stdout or sys.stdout
    server = McpServer(default_target=default_target, backend=backend)

    for line in in_stream:
        raw = line.strip()
        if not raw:
            continue
        try:
            msg = json.loads(raw)
        except json.JSONDecodeError as exc:
            err = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": f"Parse error: {exc}"},
            }
            out_stream.write(json.dumps(err) + "\n")
            out_stream.flush()
            continue

        response = server.handle_message(msg)
        if response is not None:
            out_stream.write(json.dumps(response) + "\n")
            out_stream.flush()
    return 0


__all__ = ["McpServer", "PROTOCOL_VERSION", "TOOLS", "serve_stdio"]
