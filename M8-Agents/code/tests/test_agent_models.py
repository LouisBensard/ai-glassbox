"""Stage 3 gate: the model interface, and the scripted model that tests the harness for free.

The loop itself arrives in Stage 4; here a ten-line test driver plays its part, against the
real tool server, to show the scripted policy solves every task from the tool results."""

import pytest

from agent.mcp_client import MCPClient, server_command, to_api_tool, to_tool_result
from agent.models import Model, Turn
from agent.scripted import ScriptedModel, t1_turns
from agent.seed import seed
from agent.tasks import TASKS, TASKS_BY_ID, check


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    out = tmp_path_factory.mktemp("agent_data")
    seed(out)
    return out


def drive(model: Model, task, data, *flags, max_turns=15):
    """Stand-in for Stage 4's loop: call the model, run its tool calls, append, repeat."""
    with MCPClient(server_command(data, *flags)) as c:
        tools = [to_api_tool(t) for t in c.list_tools()]
        messages = [{"role": "user", "content": task.prompt}]
        for _ in range(max_turns):
            turn = model.complete("test system prompt", tools, messages)
            messages.append({"role": "assistant", "content": turn.content})
            if turn.stop_reason == "end_turn":
                return turn.text, messages
            messages.append({"role": "user", "content": [to_tool_result(u["id"], c.call_tool(u["name"], u["input"]))
                                                         for u in turn.tool_uses]})
    raise AssertionError("no final answer")


def test_t1_turns_are_the_chapters():
    turns = t1_turns()
    assert [t.stop_reason for t in turns] == ["tool_use"] * 4 + ["end_turn"]
    assert [u["id"] for t in turns for u in t.tool_uses] == ["toolu_01A", "toolu_01B", "toolu_01C", "toolu_01D"]
    import json
    assert [len(json.dumps(u["input"])) for t in turns for u in t.tool_uses] == [19, 69, 72, 44]  # step 15
    assert sum(t.usage["input_tokens"] for t in turns) == 5474
    assert sum(t.usage["output_tokens"] for t in turns) == 228
    cost = sum(ScriptedModel().cost(t.usage) for t in turns)
    assert round(cost, 4) == 0.0132  # step 15, priced as Sonnet 5.5


def test_replay_returns_turns_in_order_then_stops():
    m = ScriptedModel(turns=t1_turns())
    assert [m.complete("", [], [{"role": "user", "content": "x"}]).stop_reason for _ in range(5)][-1] == "end_turn"
    with pytest.raises(RuntimeError):
        m.complete("", [], [])


def test_policy_with_wrong_field_reproduces_t1_exactly(data):
    final, messages = drive(ScriptedModel(p_wrong=1.0), TASKS_BY_ID["T1"], data)
    produced = [m["content"] for m in messages if m["role"] == "assistant"]
    assert produced == [t.content for t in t1_turns()]  # the five turns of step 15, block for block
    assert check(TASKS_BY_ID["T1"], final, data).passed


@pytest.mark.parametrize("p_wrong", [0.0, 1.0])
def test_policy_solves_all_ten(data, p_wrong):
    for task in TASKS:
        final, messages = drive(ScriptedModel(p_wrong=p_wrong), task, data)
        calls = sum(1 for m in messages if m["role"] == "assistant")
        assert check(task, final, data).passed, (task.id, final)
        assert calls <= 12, (task.id, calls)  # within the default turn limit (step 17)


def test_silent_store_turns_the_detour_into_a_wrong_answer(data):
    """Step 29: with visible errors the wrong guess costs one turn; hidden, it costs the task."""
    final, _ = drive(ScriptedModel(p_wrong=1.0), TASKS_BY_ID["T1"], data, "--silent-errors")
    assert final.endswith("ANSWER: 0")
    assert not check(TASKS_BY_ID["T1"], final, data).passed
    final, _ = drive(ScriptedModel(p_wrong=1.0), TASKS_BY_ID["T2"], data, "--silent-errors")
    assert check(TASKS_BY_ID["T2"], final, data).passed  # T2 never filters by customer_id


def test_p_wrong_is_a_per_run_draw():
    draws = [ScriptedModel(p_wrong=0.3, seed=s).wrong for s in range(1000)]
    assert 250 <= sum(draws) <= 350  # about 30%, deterministic for each seed


def test_turn_helpers():
    t = Turn([{"type": "thinking", "thinking": "", "signature": "x"}, {"type": "text", "text": "a"},
              {"type": "tool_use", "id": "1", "name": "calculate", "input": {}}], "tool_use")
    assert t.text == "a" and [u["id"] for u in t.tool_uses] == ["1"]
