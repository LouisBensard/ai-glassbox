"""Stage 4 gate: the loop runs T1 as the chapter does, and every stop rule fires when it should."""

import json
import sys

import pytest

from agent.loop import SYSTEM_PROMPT, Budget, Trace, run_task, validate_call
from agent.mcp_client import MCPClient, server_command, to_api_tool
from agent.models import Model, Turn
from agent.scripted import ScriptedModel, t1_turns
from agent.seed import seed
from agent.tasks import TASKS_BY_ID, check
from agent.tools import TOOL_SPECS

T1 = TASKS_BY_ID["T1"]
SUMMARY = ("Found: the Lisbon note names Orla Foods, customer C-104. Orders fields: order_id, customer_id, "
           "status, amount, currency, placed_on. Open orders of C-104: O-2291 1250.00, O-2318 980.50, "
           "O-2402 4312.25. Next: add the amounts.")


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    out = tmp_path_factory.mktemp("agent_data")
    seed(out)
    return out


class Recording(ScriptedModel):
    """A replaying model that also keeps every message list it was sent."""
    def __init__(self, turns):
        super().__init__(turns=turns)
        self.seen = []

    def complete(self, system, tools, messages):
        self.seen.append(json.loads(json.dumps(messages)))
        return super().complete(system, tools, messages)


def _call(text, name, args, i, usage):
    return Turn([{"type": "text", "text": text}, {"type": "tool_use", "id": f"toolu_{i:02d}", "name": name, "input": args}],
                "tool_use", {"input_tokens": usage, "output_tokens": 10})


def _run(data, model, budget=None, *flags, trace_path=None):
    with MCPClient(server_command(data, *flags)) as c:
        return run_task(T1.prompt, model, c, budget, task_id="T1", trace_path=trace_path)


def test_system_prompt_is_the_chapters():
    assert len(SYSTEM_PROMPT) == 290 and SYSTEM_PROMPT.endswith("ANSWER: <value>.")


def test_t1_replay_reproduces_step_15(data, tmp_path):
    trace = _run(data, ScriptedModel(turns=t1_turns()), trace_path=tmp_path / "t1.json")
    assert trace.stop_reason == "answered"
    assert check(T1, trace.final_text, data).passed
    assert len(trace.turns) == 5
    assert [len(r) for r in trace.tool_results] == [236, 114, 398, 7]
    assert [c["is_error"] for t in trace.turns for c in t["calls"]] == [False, True, False, False]
    assert (trace.input_tokens, trace.output_tokens, round(trace.cost, 4)) == (5474, 228, 0.0132)
    saved = json.loads((tmp_path / "t1.json").read_text(encoding="utf-8"))
    assert saved["stop_reason"] == "answered" and saved["input_tokens"] == 5474


def test_validation_catches_bad_calls_before_the_server(data):
    turns = [_call("x", "search_files", {"q": "Lisbon"}, 0, 800), _call("y", "delete_files", {}, 1, 800),
             Turn([{"type": "text", "text": "ANSWER: 0"}], "end_turn", {"input_tokens": 800, "output_tokens": 5})]
    trace = _run(data, ScriptedModel(turns=turns))
    calls = [c for t in trace.turns for c in t["calls"]]
    assert calls[0]["result"] == "search_files: missing required property 'query'; unexpected property 'q'"  # step 7
    assert calls[1]["result"].startswith("unknown tool 'delete_files'")
    assert all(c["is_error"] and not c["valid"] for c in calls)


def test_validate_call_directly():
    specs = {t["name"]: to_api_tool(t) for t in TOOL_SPECS}
    assert validate_call({"name": "search_files", "input": {"query": "Lisbon"}}, specs) is None
    assert validate_call({"name": "calculate", "input": {}}, specs) == "calculate: missing required property 'expression'"


def test_repeated_call_stops_on_the_third(data):
    wrong = {"table": "orders", "where": {"customer": "C-104", "status": "open"}}
    turns = [t1_turns()[0]] + [_call("again", "query_records", wrong, i, u) for i, u in [(1, 966), (2, 1074), (3, 1182)]]
    trace = _run(data, ScriptedModel(turns=turns))
    assert trace.stop_reason == "repeated call"
    assert trace.input_tokens == 840 + 966 + 1074 + 1182 == 4062  # step 17
    assert sum(len(t["calls"]) for t in trace.turns) == 3  # the third identical call was not run


def test_without_the_check_it_runs_to_the_turn_limit(data):
    wrong = {"table": "orders", "where": {"customer": "C-104", "status": "open"}}
    turns = [t1_turns()[0]] + [_call("again", "query_records", wrong, k, 966 + 108 * (k - 2)) for k in range(2, 14)]
    trace = _run(data, ScriptedModel(turns=turns), Budget(max_repeats=99))
    assert trace.stop_reason == "turn limit" and len(trace.turns) == 12
    assert trace.input_tokens == 17406  # step 17: 4.3 times the 4,062 the check stops at


def test_token_and_cost_budgets(data):
    assert _run(data, ScriptedModel(turns=t1_turns()), Budget(max_input_tokens=2000)).stop_reason == "token budget"
    assert _run(data, ScriptedModel(turns=t1_turns()), Budget(max_cost=0.005)).stop_reason == "cost budget"


def test_task_timeout(data):
    assert _run(data, ScriptedModel(turns=t1_turns()), Budget(task_timeout=0.0)).stop_reason == "timeout"


def test_cut_off_and_model_error(data):
    cut = [Turn([{"type": "text", "text": "Orla Foods has three open"}], "max_tokens", {"input_tokens": 840})]
    assert _run(data, ScriptedModel(turns=cut)).stop_reason == "cut off"

    class Broken(Model):
        def complete(self, system, tools, messages):
            raise ConnectionError("API unreachable after retries")
    trace = _run(data, Broken())
    assert trace.stop_reason == "model error" and "unreachable" in trace.error


def test_compaction_starts_a_new_conversation(data):
    t = t1_turns()
    summary = Turn([{"type": "text", "text": SUMMARY}], "end_turn", {"input_tokens": 1298, "output_tokens": 72})
    t4 = Turn(t[3].content, "tool_use", {"input_tokens": 922, "output_tokens": 46})
    final = Turn(t[4].content, "end_turn", {"input_tokens": 980, "output_tokens": 25})
    model = Recording([t[0], t[1], t[2], summary, t4, final])
    trace = _run(data, model, Budget(compact_at=1200))
    assert len(SUMMARY) == 223
    assert [e["event"] for e in trace.events] == ["compacting", "compacted"]
    assert trace.events[0]["before_call"] == 4  # call 4 would have read ~1,268 > 1,200: step 24
    assert "Do not call a tool" in json.dumps(model.seen[3])  # the summary request
    after = model.seen[4]
    assert len(after) == 1 and after[0]["role"] == "user"
    assert after[0]["content"].startswith(T1.prompt) and SUMMARY in after[0]["content"]
    assert trace.stop_reason == "answered" and check(T1, trace.final_text, data).passed


def test_per_tool_timeout_becomes_an_error_result(data, tmp_path):
    slow = tmp_path / "slow.py"
    slow.write_text(
        "import sys, json, time\n"
        f"sys.path.insert(0, {str(data.parent)!r})\n"
        "for line in sys.stdin:\n"
        "    m = json.loads(line)\n"
        "    if m.get('method') == 'tools/call':\n"
        "        time.sleep(2); continue\n"
        "    r = {'resultType': 'complete', 'supportedVersions': ['2026-07-28'], 'capabilities': {'tools': {}}} "
        "if m['method'] == 'server/discover' else {'resultType': 'complete', 'tools': " + json.dumps(TOOL_SPECS).replace("false", "False") + "}\n"
        "    print(json.dumps({'jsonrpc': '2.0', 'id': m['id'], 'result': r}), flush=True)\n", encoding="utf-8")
    turns = [t1_turns()[0], Turn([{"type": "text", "text": "ANSWER: 0"}], "end_turn", {"input_tokens": 900})]
    with MCPClient([sys.executable, str(slow)], timeout=0.3) as c:
        trace = run_task(T1.prompt, ScriptedModel(turns=turns), c)
    call = trace.turns[0]["calls"][0]
    assert call["is_error"] and "no reply from the tool server within 0.3 s" in call["result"]


def test_legacy_server_same_result(data):
    trace = _run(data, ScriptedModel(turns=t1_turns()), None, "--legacy")
    assert trace.stop_reason == "answered" and [len(r) for r in trace.tool_results] == [236, 114, 398, 7]
