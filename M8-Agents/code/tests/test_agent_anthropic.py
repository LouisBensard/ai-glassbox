"""Stage 5 gate: the hosted-model adapter, tested against a fake Messages API on localhost.

No key and no network are needed: the fake server records each request and answers from a
queue, so these tests check exactly what would be sent and how responses are read."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from agent import env
from agent.loop import SYSTEM_PROMPT, run_task
from agent.mcp_client import MCPClient, server_command
from agent.models import AnthropicModel, APIError
from agent.scripted import ScriptedModel, t1_turns
from agent.seed import seed
from agent.tasks import TASKS_BY_ID, check

T1 = TASKS_BY_ID["T1"]
THINKING = {"type": "thinking", "thinking": "", "signature": "EqQBsignature-bytes"}


class FakeAPI:
    def __init__(self, replies):
        self.replies, self.requests = list(replies), []
        api = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["content-length"])))
                api.requests.append({"path": self.path, "headers": dict(self.headers), "body": body})
                status, payload, extra = api.replies.pop(0)
                data = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("content-type", "application/json")
                for k, v in extra.items():
                    self.send_header(k, v)
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *a):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def close(self):
        self.server.shutdown()


def _ok(turn, first=False):
    content = ([THINKING] if first else []) + turn.content
    return (200, {"id": "msg_01", "type": "message", "role": "assistant", "model": "claude-sonnet-5-5",
                  "content": content, "stop_reason": turn.stop_reason, "usage": turn.usage}, {})


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    out = tmp_path_factory.mktemp("agent_data")
    seed(out)
    return out


def test_t1_through_the_fake_api(data):
    turns = t1_turns()
    fake = FakeAPI([_ok(t, first=(i == 0)) for i, t in enumerate(turns)])
    try:
        model = AnthropicModel("claude-sonnet-5-5", api_key="test-key", base_url=fake.url)
        with MCPClient(server_command(data)) as c:
            trace = run_task(T1.prompt, model, c, task_id="T1")
    finally:
        fake.close()
    assert trace.stop_reason == "answered" and check(T1, trace.final_text, data).passed
    first = fake.requests[0]
    assert first["path"] == "/v1/messages"
    h = {k.lower(): v for k, v in first["headers"].items()}
    assert (h["x-api-key"], h["anthropic-version"], h["content-type"]) == ("test-key", "2023-06-01", "application/json")
    body = first["body"]
    assert list(body) == ["model", "max_tokens", "system", "tools", "tool_choice", "messages", "cache_control"]  # step 8
    assert (body["model"], body["max_tokens"], body["system"]) == ("claude-sonnet-5-5", 4096, SYSTEM_PROMPT)
    assert body["tool_choice"] == {"type": "auto", "disable_parallel_tool_use": True}
    assert [t["name"] for t in body["tools"]] == ["search_files", "query_records", "calculate"]
    assert all("input_schema" in t and "inputSchema" not in t for t in body["tools"])
    assert body["cache_control"] == {"type": "ephemeral"}  # automatic prompt caching: step 22
    assert body["messages"] == [{"role": "user", "content": T1.prompt}]
    # Step 9: the second request repeats everything, with the thinking block echoed unchanged.
    second = fake.requests[1]["body"]["messages"]
    assert second[1]["role"] == "assistant" and second[1]["content"][0] == THINKING
    assert second[2]["content"][0]["type"] == "tool_result" and second[2]["content"][0]["tool_use_id"] == "toolu_01A"
    assert len(fake.requests) == 5


def test_retries_on_overload_then_succeeds():
    fake = FakeAPI([(529, {"error": "overloaded"}, {"retry-after": "0"}),
                    (500, {"error": "internal"}, {"retry-after": "0"}), _ok(t1_turns()[4])])
    try:
        turn = AnthropicModel(api_key="k", base_url=fake.url).complete("s", [], [{"role": "user", "content": "q"}])
    finally:
        fake.close()
    assert turn.stop_reason == "end_turn" and len(fake.requests) == 3


def test_client_error_is_not_retried():
    fake = FakeAPI([(400, {"type": "error", "error": {"message": "thinking: disabled is not supported"}}, {})])
    try:
        with pytest.raises(APIError, match="HTTP 400.*not supported"):
            AnthropicModel(api_key="k", base_url=fake.url).complete("s", [], [{"role": "user", "content": "q"}])
    finally:
        fake.close()
    assert len(fake.requests) == 1


def test_strict_marks_only_closed_schemas():
    from agent.mcp_client import to_api_tool
    from agent.tools import TOOL_SPECS
    tools = [to_api_tool(t) for t in TOOL_SPECS]
    body = AnthropicModel(api_key="k", strict=True).body("s", tools, [])
    assert [t.get("strict", False) for t in body["tools"]] == [True, False, True]  # where is an open map
    assert "cache_control" not in AnthropicModel(api_key="k", cache=False).body("s", tools, [])


def test_cost_counts_cache_reads_and_writes():
    m = AnthropicModel("claude-sonnet-5-5", api_key="k")
    usage = {"input_tokens": 100, "cache_creation_input_tokens": 1000, "cache_read_input_tokens": 4000,
             "output_tokens": 50}
    expected = (100 * 2 + 1000 * 2 * 1.25 + 4000 * 2 * 0.05 + 50 * 10) / 1e6
    assert abs(m.cost(usage) - expected) < 1e-12


def test_no_key_falls_back_to_scripted_with_a_message(monkeypatch, tmp_path, capsys):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(env, "REPO_ROOT", tmp_path)  # no .env here
    m = env.make_model("claude-sonnet-5-5")
    assert isinstance(m, ScriptedModel)
    assert "ANTHROPIC_API_KEY is not set" in capsys.readouterr().err


def test_dotenv_key_and_model_setting(monkeypatch, tmp_path):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("AGENT_MODEL", raising=False)
    (tmp_path / ".env").write_text("# comment\nANTHROPIC_API_KEY=\"sk-ant-test\"\nAGENT_MODEL=claude-haiku-5-5\n")
    monkeypatch.setattr(env, "REPO_ROOT", tmp_path)
    m = env.make_model(None)
    assert isinstance(m, AnthropicModel) and m.model_id == "claude-haiku-5-5" and m.api_key == "sk-ant-test"


def test_dotenv_never_overrides_the_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("AGENT_MODEL", "scripted")
    (tmp_path / ".env").write_text("AGENT_MODEL=claude-opus-5-5\n")
    env.load_dotenv(tmp_path / ".env")
    assert env.model_setting(None) == "scripted"


def test_placeholder_key_counts_as_missing(monkeypatch, tmp_path):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-your-key-here")
    monkeypatch.setattr(env, "REPO_ROOT", tmp_path)
    assert env.get_api_key() is None


def test_count_tokens_posts_the_request_without_max_tokens():
    """Step 3's c_0, measured: the same body as a request, to /v1/messages/count_tokens."""
    from agent.mcp_client import to_api_tool
    from agent.tools import TOOL_SPECS
    api = FakeAPI([(200, {"input_tokens": 837}, {})])
    try:
        m = AnthropicModel("claude-sonnet-5-5", api_key="sk-test", base_url=api.url)
        tools = [to_api_tool(t) for t in TOOL_SPECS]
        n = m.count_tokens(SYSTEM_PROMPT, tools, [{"role": "user", "content": T1.prompt}])
    finally:
        api.close()
    (req,) = api.requests
    assert n == 837 and req["path"] == "/v1/messages/count_tokens"
    headers = {k.lower(): v for k, v in req["headers"].items()}
    assert headers["x-api-key"] == "sk-test" and headers["anthropic-version"] == "2023-06-01"
    assert "max_tokens" not in req["body"] and "cache_control" not in req["body"]
    assert req["body"]["tools"] == tools and req["body"]["system"] == SYSTEM_PROMPT
