"""Stage 2 — the tool server: the three tools behind the Model Context Protocol, over stdio.

The client starts this as a child process. Requests arrive on stdin and responses leave on
stdout, one JSON-RPC 2.0 message per line; logs go to stderr only, because one stray line on
stdout breaks the connection (chapter step 11).

By default it speaks the stateless 2026-07-28 revision: no handshake, and every request
carries the protocol version and the client's capabilities in params._meta (step 12). With
--legacy it behaves as a 2025-11-25 server instead: it does not know server/discover, and it
expects the initialize handshake. The client's fallback is tested against both.

    python agent/mcp_server.py --root agent_data            (normally started by the client)
    python agent/mcp_server.py --root agent_data --legacy
    python agent/mcp_server.py --root agent_data --silent-errors   (step 29's experiment)
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from dataclasses import dataclass, field
from pathlib import Path

if __package__ in (None, ""):  # run as a script: make the repo root importable (infrastructure)
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent.seed import STORE_NAME
from agent.tools import ToolError, calculate, query_records, search_files, tool_specs, validate_input

PROTOCOL = "2026-07-28"
LEGACY_PROTOCOL = "2025-11-25"
SERVER_INFO = {"name": "halden-tools", "version": "1.0"}
K_VERSION = "io.modelcontextprotocol/protocolVersion"
K_CAPS = "io.modelcontextprotocol/clientCapabilities"
K_SERVER_INFO = "io.modelcontextprotocol/serverInfo"

# JSON-RPC and MCP error codes used here
PARSE_ERROR, INVALID_REQUEST, METHOD_NOT_FOUND, INVALID_PARAMS, INTERNAL_ERROR = -32700, -32600, -32601, -32602, -32603
UNSUPPORTED_VERSION = -32022


@dataclass
class ServerState:
    root: Path
    db: Path
    legacy: bool = False
    silent_errors: bool = False
    describe_fields: bool = False
    initialized: bool = False  # legacy mode only: has the handshake happened?
    specs: list = field(default_factory=list)

    def __post_init__(self):
        self.specs = tool_specs(self.describe_fields)


def _log(*parts) -> None:
    print("[halden-tools]", *parts, file=sys.stderr, flush=True)


def _error(id_, code: int, message: str, data=None) -> dict:
    err = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": "2.0", "id": id_, "error": err}


def _result(id_, result: dict) -> dict:
    return {"jsonrpc": "2.0", "id": id_, "result": result}


def _text_result(text: str, is_error: bool, structured=None) -> dict:
    r = {"resultType": "complete", "isError": is_error, "content": [{"type": "text", "text": text}]}
    if structured is not None:
        r["structuredContent"] = structured
    return r


def _run_tool(state: ServerState, name: str, args: dict) -> dict:
    """Execute one call. A ToolError becomes a result with isError: the model can read it and
    try again. Anything else is the server's own fault and becomes a protocol error upstream."""
    spec = next(s for s in state.specs if s["name"] == name)
    problems = validate_input(spec["inputSchema"], args)
    if problems:  # the harness validates first (step 7); this is the server's second check
        return _text_result(f"{name}: " + "; ".join(problems), True)
    try:
        if name == "search_files":
            return _text_result(search_files(state.root, args["query"]), False)
        if name == "query_records":
            text, rows = query_records(state.db, args["table"], args.get("where"), args.get("fields"),
                                       silent=state.silent_errors)
            return _text_result(text, False, structured=rows)
        if name == "calculate":
            return _text_result(calculate(args["expression"]), False)
    except ToolError as e:
        return _text_result(str(e), True)
    raise AssertionError(f"no implementation for declared tool {name}")


def handle(msg, state: ServerState) -> dict | None:
    """One incoming message in, one response out (None for a notification)."""
    if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0" or not isinstance(msg.get("method"), str):
        return _error(msg.get("id") if isinstance(msg, dict) else None, INVALID_REQUEST, "Invalid Request")
    method, params = msg["method"], msg.get("params") or {}
    if "id" not in msg:  # a notification: never answered
        if method == "notifications/initialized" and state.legacy:
            state.initialized = True
        return None
    id_ = msg["id"]

    if state.legacy:
        if method == "initialize":
            state.initialized = True
            return _result(id_, {"protocolVersion": LEGACY_PROTOCOL, "capabilities": {"tools": {}},
                                 "serverInfo": SERVER_INFO})
        if method in ("tools/list", "tools/call") and not state.initialized:
            return _error(id_, INVALID_REQUEST, "server not initialized: send initialize first")
        if method == "server/discover":
            return _error(id_, METHOD_NOT_FOUND, "Method not found: server/discover")
    else:
        meta = params.get("_meta") if isinstance(params, dict) else None
        for key in (K_VERSION, K_CAPS):
            if not isinstance(meta, dict) or key not in meta:
                return _error(id_, INVALID_PARAMS, f"missing {key} in params._meta")
        if meta[K_VERSION] != PROTOCOL:
            return _error(id_, UNSUPPORTED_VERSION, "Unsupported protocol version",
                          {"supportedVersions": [PROTOCOL]})
        if method == "server/discover":
            return _result(id_, {"resultType": "complete", "supportedVersions": [PROTOCOL],
                                 "capabilities": {"tools": {}}, "_meta": {K_SERVER_INFO: SERVER_INFO}})

    if method == "tools/list":
        result = {"tools": state.specs} if state.legacy else {"resultType": "complete", "tools": state.specs}
        return _result(id_, result)
    if method == "tools/call":
        name, args = params.get("name"), params.get("arguments", {})
        if name not in {s["name"] for s in state.specs}:
            return _error(id_, INVALID_PARAMS, f"Unknown tool: {name}")
        if not isinstance(args, dict):
            return _error(id_, INVALID_PARAMS, "arguments must be an object")
        result = _run_tool(state, name, args)
        if state.legacy:
            result.pop("resultType")
        return _result(id_, result)
    return _error(id_, METHOD_NOT_FOUND, f"Method not found: {method}")


def serve(state: ServerState, stdin=None, stdout=None) -> None:
    """Read one message per line until stdin closes; answer each on one line of stdout."""
    stdin = stdin or sys.stdin
    stdout = stdout or sys.stdout
    _log(f"serving root={state.root} legacy={state.legacy} silent_errors={state.silent_errors}")
    for line in stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            msg, response = None, _error(None, PARSE_ERROR, "Parse error")
        else:
            try:
                response = handle(msg, state)
            except Exception:  # the server's own bug: report it as a protocol error, log the rest
                _log(traceback.format_exc())
                response = _error(msg.get("id") if isinstance(msg, dict) else None, INTERNAL_ERROR, "Internal error")
        if isinstance(msg, dict) and "method" in msg:
            _log(msg["method"], "->", "error" if response and "error" in response else "ok")
        if response is not None:
            stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
            stdout.flush()


def main() -> None:
    ap = argparse.ArgumentParser(description="Halden Supply tool server (MCP over stdio).")
    ap.add_argument("--root", required=True, help="the workspace folder the tools may read")
    ap.add_argument("--db", help=f"the record store (default: ROOT/{STORE_NAME})")
    ap.add_argument("--legacy", action="store_true", help="behave as a 2025-11-25 server")
    ap.add_argument("--silent-errors", action="store_true", help="unknown fields match nothing (step 29)")
    ap.add_argument("--describe-fields", action="store_true", help="list the tables' fields (step 21)")
    a = ap.parse_args()
    root = Path(a.root).resolve()
    serve(ServerState(root=root, db=Path(a.db).resolve() if a.db else root / STORE_NAME,
                      legacy=a.legacy, silent_errors=a.silent_errors, describe_fields=a.describe_fields))


if __name__ == "__main__":
    main()
