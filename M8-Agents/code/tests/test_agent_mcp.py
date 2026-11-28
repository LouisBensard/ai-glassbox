"""Stage 2 gate: the MCP wire, end to end, against a real server process."""

import json
import sys

import pytest

from agent.mcp_client import MCPClient, ProtocolError, server_command, to_api_tool, to_tool_result
from agent.mcp_server import ServerState, handle
from agent.seed import STORE_NAME, seed

STEP_11_LINE = ('{"jsonrpc": "2.0", "id": 1, "method": "server/discover", "params": {"_meta": '
                '{"io.modelcontextprotocol/protocolVersion": "2026-07-28", "io.modelcontextprotocol/clientInfo": '
                '{"name": "minigpt-agent", "version": "1.0"}, "io.modelcontextprotocol/clientCapabilities": {}}}}')
T1_CALLS = [
    ("search_files", {"query": "Lisbon"}),
    ("query_records", {"table": "orders", "where": {"customer": "C-104", "status": "open"}}),
    ("query_records", {"table": "orders", "where": {"customer_id": "C-104", "status": "open"}}),
    ("calculate", {"expression": "1250.00 + 980.50 + 4312.25"}),
]


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    out = tmp_path_factory.mktemp("agent_data")
    seed(out)
    return out


def test_modern_probe_is_the_chapter_line(data):
    with MCPClient(server_command(data)) as c:
        assert c.era == "modern"
        assert c.server_info == {"name": "halden-tools", "version": "1.0"}
        assert json.dumps(c.sent[0], ensure_ascii=False) == STEP_11_LINE


def test_t1_over_the_wire(data):
    with MCPClient(server_command(data)) as c:
        tools = c.list_tools()
        assert [t["name"] for t in tools] == ["search_files", "query_records", "calculate"]
        api = [to_api_tool(t) for t in tools]
        assert [len(json.dumps(a, separators=(",", ":"), ensure_ascii=False)) for a in api] == [369, 542, 346]
        results = [c.call_tool(n, a) for n, a in T1_CALLS]
        assert [m["id"] for m in c.sent] == [1, 2, 3, 4, 5, 6]  # steps 12-13
        assert all(m["params"]["_meta"]["io.modelcontextprotocol/protocolVersion"] == "2026-07-28" for m in c.sent)
    blocks = [to_tool_result(f"toolu_01{x}", r) for x, r in zip("ABCD", results)]
    assert [len(b["content"]) for b in blocks] == [236, 114, 398, 7]
    assert [b.get("is_error", False) for b in blocks] == [False, True, False, False]
    assert "is_error" not in blocks[0]  # step 9: only errors carry the flag
    assert blocks[3]["content"] == "6542.75"
    assert [r["order_id"] for r in results[2]["structuredContent"]] == ["O-2291", "O-2318", "O-2402"]


def test_legacy_server_falls_back_to_initialize(data):
    with MCPClient(server_command(data, "--legacy")) as c:
        assert c.era == "legacy"
        assert [m.get("method") for m in c.sent] == ["server/discover", "initialize", "notifications/initialized"]
        assert [t["name"] for t in c.list_tools()] == ["search_files", "query_records", "calculate"]
        r = c.call_tool("calculate", {"expression": "2 * 3"})
        assert r["content"][0]["text"] == "6" and "_meta" not in c.sent[-1]["params"]


def test_silent_server_never_answers_the_probe(tmp_path):
    """A server that ignores server/discover but answers initialize: the timeout branch."""
    script = tmp_path / "quiet.py"
    script.write_text(
        "import sys, json\n"
        "for line in sys.stdin:\n"
        "    m = json.loads(line)\n"
        "    if m.get('method') == 'initialize':\n"
        "        print(json.dumps({'jsonrpc': '2.0', 'id': m['id'], 'result': {'protocolVersion': '2025-11-25',"
        " 'capabilities': {}, 'serverInfo': {'name': 'quiet', 'version': '0'}}}), flush=True)\n",
        encoding="utf-8")
    with MCPClient([sys.executable, str(script)], timeout=0.5) as c:
        assert c.era == "legacy" and c.server_info["name"] == "quiet"


def test_unknown_tool_is_a_protocol_error_handed_to_the_model(data):
    with MCPClient(server_command(data)) as c:
        with pytest.raises(ProtocolError) as e:
            c.call_tool("delete_files", {})
    assert e.value.code == -32602
    block = to_tool_result("toolu_X", error=e.value)
    assert block == {"type": "tool_result", "tool_use_id": "toolu_X",
                     "content": "protocol error -32602: Unknown tool: delete_files", "is_error": True}


def test_invalid_arguments_are_a_tool_error(data):
    with MCPClient(server_command(data)) as c:
        r = c.call_tool("search_files", {"q": "Lisbon"})
    assert r["isError"] is True
    assert r["content"][0]["text"] == "search_files: missing required property 'query'; unexpected property 'q'"


def test_silent_errors_flag(data):
    with MCPClient(server_command(data, "--silent-errors")) as c:
        r = c.call_tool("query_records", {"table": "orders", "where": {"customer": "C-104"}})
    assert (r["isError"], r["content"][0]["text"]) == (False, "[]")


def test_describe_fields_flag(data):
    with MCPClient(server_command(data, "--describe-fields")) as c:
        qr = c.list_tools()[1]
    assert qr["description"].endswith("currency, placed_on).")


# -- the server's rules, called directly ------------------------------------------------
def _state(data, **kw):
    return ServerState(root=data, db=data / STORE_NAME, **kw)


def test_modern_request_without_meta_is_rejected(data):
    r = handle({"jsonrpc": "2.0", "id": 9, "method": "tools/list", "params": {}}, _state(data))
    assert r["error"]["code"] == -32602 and "protocolVersion" in r["error"]["message"]


def test_wrong_version_lists_supported(data):
    meta = {"io.modelcontextprotocol/protocolVersion": "2099-01-01", "io.modelcontextprotocol/clientCapabilities": {}}
    r = handle({"jsonrpc": "2.0", "id": 9, "method": "tools/list", "params": {"_meta": meta}}, _state(data))
    assert r["error"]["code"] == -32022 and r["error"]["data"] == {"supportedVersions": ["2026-07-28"]}


def test_notifications_get_no_reply_and_legacy_needs_init(data):
    st = _state(data, legacy=True)
    assert handle({"jsonrpc": "2.0", "method": "notifications/initialized"}, st) is None
    st2 = _state(data, legacy=True)
    r = handle({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}, st2)
    assert r["error"]["code"] == -32600


def test_invalid_request(data):
    assert handle({"id": 1}, _state(data))["error"]["code"] == -32600
