"""Stage 2 — the MCP client: start a tool server, discover its tools, call them, translate.

The client holds one connection: a child process speaking JSON-RPC 2.0, one message per
line, over its stdin and stdout (chapter step 11). It is dual-era (step 12):

  modern  (2026-07-28)  probe with server/discover; every request carries params._meta
  legacy  (2025-11-25)  if the probe fails in any other way, or gets no reply in time,
                        fall back to the initialize handshake

It also translates between the protocol and the model API (step 13): server declarations
into the API's tool form, once, and every result or protocol error into a tool_result block.
Standard library only; no agent framework.
"""

from __future__ import annotations

import json
import os
import selectors
import subprocess
import sys
import time
from pathlib import Path

PROTOCOL = "2026-07-28"
LEGACY_PROTOCOL = "2025-11-25"
CLIENT_INFO = {"name": "minigpt-agent", "version": "1.0"}
UNSUPPORTED_VERSION = -32022
SERVER_SCRIPT = Path(__file__).with_name("mcp_server.py")


class ProtocolError(Exception):
    """A JSON-RPC error response: the request itself failed, not the tool (step 13)."""

    def __init__(self, code: int, message: str, data=None):
        super().__init__(f"{code}: {message}")
        self.code, self.message, self.data = code, message, data


def server_command(root: str | Path, *flags: str) -> list[str]:
    """The command that starts this repo's tool server on `root`."""
    return [sys.executable, str(SERVER_SCRIPT), "--root", str(root), *flags]


class MCPClient:
    def __init__(self, command: list[str], timeout: float = 10.0, stderr_path: str | None = None):
        self.command = command
        self.timeout = timeout                  # seconds per request: step 17's per-tool limit
        self.stderr_path = stderr_path
        self.era: str | None = None             # 'modern' or 'legacy', set by connect()
        self.server_info: dict | None = None
        self.proc: subprocess.Popen | None = None
        self.sent: list[dict] = []              # every message written, for tests and traces
        self._next_id = 1
        self._buf = b""

    # -- the wire (step 11) -------------------------------------------------------------
    def _send(self, msg: dict) -> None:
        self.sent.append(msg)
        self.proc.stdin.write((json.dumps(msg, ensure_ascii=False) + "\n").encode("utf-8"))
        self.proc.stdin.flush()

    def _read(self, timeout: float) -> dict:
        """The next complete line from the server's stdout, parsed; TimeoutError if none."""
        deadline = time.monotonic() + timeout
        while b"\n" not in self._buf:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not self._sel.select(remaining):
                raise TimeoutError(f"no reply from the tool server within {timeout:g} s")
            chunk = os.read(self.proc.stdout.fileno(), 65536)
            if not chunk:
                raise ConnectionError("the tool server closed the connection")
            self._buf += chunk
        line, self._buf = self._buf.split(b"\n", 1)
        return json.loads(line)

    def _meta(self) -> dict:
        """The metadata every modern request carries, because the server keeps no session."""
        return {"io.modelcontextprotocol/protocolVersion": PROTOCOL,
                "io.modelcontextprotocol/clientInfo": CLIENT_INFO,
                "io.modelcontextprotocol/clientCapabilities": {}}

    def _request(self, method: str, params: dict, timeout: float | None = None) -> dict:
        """Send one request and wait for the response with the same id."""
        id_ = self._next_id
        self._next_id += 1
        if self.era != "legacy":
            params = {**params, "_meta": self._meta()}
        self._send({"jsonrpc": "2.0", "id": id_, "method": method, "params": params})
        limit = timeout or self.timeout
        deadline = time.monotonic() + limit
        while True:
            try:
                msg = self._read(max(0.0, deadline - time.monotonic()))
            except TimeoutError:
                raise TimeoutError(f"no reply from the tool server within {limit:g} s") from None
            if msg.get("id") != id_:
                continue  # a late reply to an earlier request that timed out
            if "error" in msg:
                e = msg["error"]
                raise ProtocolError(e.get("code"), e.get("message", ""), e.get("data"))
            return msg["result"]

    # -- start-up (step 12) -------------------------------------------------------------
    def connect(self) -> "MCPClient":
        """Start the server, then probe: modern if server/discover answers, legacy otherwise."""
        stderr = open(self.stderr_path, "ab") if self.stderr_path else subprocess.DEVNULL
        self.proc = subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=stderr, bufsize=0)
        self._sel = selectors.DefaultSelector()
        self._sel.register(self.proc.stdout, selectors.EVENT_READ)
        try:
            result = self._request("server/discover", {})
            self.era = "modern"
            self.server_info = result.get("_meta", {}).get("io.modelcontextprotocol/serverInfo")
            return self
        except ProtocolError as e:
            if e.code == UNSUPPORTED_VERSION and PROTOCOL in (e.data or {}).get("supportedVersions", []):
                raise  # it supports our version yet refused it: a real error, not an older server
        except TimeoutError:
            pass
        # Legacy: the session handshake. Later requests carry no _meta.
        self.era = "legacy"
        result = self._request("initialize", {"protocolVersion": LEGACY_PROTOCOL, "capabilities": {},
                                              "clientInfo": CLIENT_INFO})
        self.server_info = result.get("serverInfo")
        self._send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        return self

    # -- discovery and calls (steps 12, 13) -------------------------------------------
    def list_tools(self) -> list[dict]:
        """Every tool the server declares, following nextCursor across pages."""
        tools, cursor = [], None
        while True:
            result = self._request("tools/list", {"cursor": cursor} if cursor else {})
            tools += result.get("tools", [])
            cursor = result.get("nextCursor")
            if not cursor:
                return tools

    def call_tool(self, name: str, arguments: dict) -> dict:
        """The tool's result: {content, isError, structuredContent?}. Raises ProtocolError if
        the request itself failed, TimeoutError if the server did not answer in time."""
        return self._request("tools/call", {"name": name, "arguments": arguments})

    def close(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.stdin.close()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()

    def __enter__(self):
        return self.connect()

    def __exit__(self, *exc):
        self.close()


# -- translation (step 13) ---------------------------------------------------------------
def to_api_tool(tool: dict) -> dict:
    """A server declaration in the model API's form: inputSchema becomes input_schema, and
    fields the API does not take (title, outputSchema, annotations) are dropped."""
    return {"name": tool["name"], "description": tool.get("description", ""),
            "input_schema": tool["inputSchema"]}


def to_tool_result(tool_use_id: str, result: dict | None = None, error: Exception | None = None) -> dict:
    """The tool_result block for one call. A tool execution error keeps its text and sets
    is_error; a protocol error or a timeout is handed to the model as an error result too."""
    if error is not None:
        if isinstance(error, ProtocolError):
            text = f"protocol error {error.code}: {error.message}"
        elif isinstance(error, TimeoutError):
            text = f"tool error: {error}"
        else:
            text = f"protocol error: {error}"
        return {"type": "tool_result", "tool_use_id": tool_use_id, "content": text, "is_error": True}
    text = "".join(item.get("text", "") for item in result.get("content", []) if item.get("type") == "text")
    block = {"type": "tool_result", "tool_use_id": tool_use_id, "content": text}
    if result.get("isError"):
        block["is_error"] = True
    return block
