"""Stage 6 gate: the metrics reproduce chapter step 30's numbers, and the classifier sorts
step 31's cases into the classes its rules say."""

import pytest

from agent.loop import Budget, Trace, run_task
from agent.mcp_client import MCPClient, server_command
from agent.models import Turn
from agent.scripted import RETRY_TEXT, ScriptedModel
from agent.seed import seed
from agent.tasks import TASKS_BY_ID, Check, check
from agent.trials import (BUDGET_STOPS, TrialRecord, _grounded, classify, design_effect, pass_at_k,
                          pass_hat_k, run_one, summarise, wilson)

# Step 30's illustrative counts: ten tasks, five trials each.
COUNTS = [5, 5, 5, 5, 5, 4, 4, 3, 2, 0]
M = 5


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    out = tmp_path_factory.mktemp("agent_data")
    seed(out)
    return out


def _r3(pair):
    return tuple(round(x, 3) for x in pair)


def test_step30_point_estimates():
    mean = lambda f, k: sum(f(c, M, k) for c in COUNTS) / len(COUNTS)
    assert mean(pass_hat_k, 1) == pytest.approx(0.76)
    assert mean(pass_hat_k, 2) == pytest.approx(0.66)
    assert mean(pass_hat_k, 5) == pytest.approx(0.50)
    assert mean(pass_at_k, 2) == pytest.approx(0.86)
    assert mean(pass_at_k, 5) == pytest.approx(0.90)
    assert 0.76 ** 2 == pytest.approx(0.578, abs=5e-4) and 0.76 ** 5 == pytest.approx(0.254, abs=5e-4)


def test_step30_intervals():
    assert _r3(wilson(38, 50)) == (0.626, 0.857)
    rates = [c / M for c in COUNTS]
    deff = design_effect(rates, M, 0.76)
    assert round(deff, 2) == 3.12
    assert round(50 / deff, 1) == 16.0
    assert _r3(wilson(0.76 * 16, 16)) == (0.515, 0.904)
    assert _r3(wilson(5, 10)) == (0.237, 0.763)
    assert _r3(wilson(4, 5)) == (0.376, 0.964)
    assert _r3(wilson(5, 5)) == (0.566, 1.0)


def _record(task, trial, passed):
    return TrialRecord(task, trial, passed, "answered", "1", "1", "" if passed else "wrong evidence",
                       2, 1000, 50, 0, 0, 0.0025, 0.1, "")


def test_summarise_matches_step30():
    records = [_record(f"T{j + 1}", i, i < c) for j, c in enumerate(COUNTS) for i in range(M)]
    s = summarise(records, M)
    assert s["pass@1"] == pytest.approx(0.76)
    assert s["pass^k"][5] == pytest.approx(0.50) and s["pass@k"][5] == pytest.approx(0.90)
    assert round(s["design_effect"], 2) == 3.12 and round(s["n_eff"], 1) == 16.0
    assert s["pass^m tasks"] == (5, 10) and _r3(s["wilson_pass^m"]) == (0.237, 0.763)
    assert s["failures"] == {"wrong evidence": {"n": 12, "tasks": ["T6", "T7", "T8", "T9", "T10"]}}


def _trace(stop, results=()):
    t = Trace(task_id="T1", model="scripted", stop_reason=stop)
    t.turns.append({"kind": "turn", "usage": {}, "cost": 0.0,
                    "calls": [{"result": r} for r in results]})
    return t


T1, T3, T6 = TASKS_BY_ID["T1"], TASKS_BY_ID["T3"], TASKS_BY_ID["T6"]


def test_classifier_rules_in_order():
    wrong = Check(False, "9198.15", "6542.75", "wrong value")
    assert classify(_trace("model error"), T1, None) == "infrastructure"
    # rule 1 is tried before rule 2: a protocol error wins over the budget stop it caused
    assert classify(_trace("turn limit", ["protocol error -32602: unknown tool"]), T1, None) == "infrastructure"
    for stop in sorted(BUDGET_STOPS):
        assert classify(_trace(stop), T1, None) == "budget"
    assert classify(_trace("repeated call"), T1, None) == "looped"
    assert classify(_trace("cut off"), T1, None) == "cut off"
    assert classify(_trace("answered"), T1, Check(False, None, "6542.75", "no ANSWER line")) == "no answer"
    assert classify(_trace("answered"), T1, Check(False, "lots", "6542.75", "not a number")) == "no answer"
    assert classify(_trace("answered", ["6542.75"]), T1, Check(False, "8582.75", "6542.75", "wrong value")) == "ungrounded"
    assert classify(_trace("answered", ["9198.15"]), T1, wrong) == "wrong evidence"


def test_declared_non_answer_is_no_answer(data):
    chk = check(T3, "I could not find customer C-117.\nANSWER: unknown", data)
    assert chk.value is None and chk.reason == "declared no answer"
    assert classify(_trace("answered", ["[]"]), T3, chk) == "no answer"


def test_grounding_rules():
    assert _grounded("€9,198.15", T1, ['"9198.15"'])
    assert not _grounded("9198.15", T1, ['[{"amount": "1250.00"}]'])
    assert _grounded("Madrid", T3, ['[{"customer_id": "C-117", "city": "Madrid"}]'])
    assert not _grounded("Porto", T3, ['[{"city": "Madrid"}]'])
    # zero from an empty result: grounded, so a silent store failure is 'wrong evidence'
    assert _grounded("0", T6, ["[]"])
    assert not _grounded("0", T6, ['[{"amount": "12.50"}]'])


def _call(text, name, args, i):
    return Turn([{"type": "text", "text": text}, {"type": "tool_use", "id": f"toolu_01{'ABCD'[i]}", "name": name,
                  "input": args}], "tool_use", {"input_tokens": 900 + 100 * i, "output_tokens": 40})


def test_step31_example_trace_is_wrong_evidence(data):
    """Step 31's failed T1 trial, replayed through the real loop and server."""
    turns = [
        _call("I'll look for the Lisbon note first.", "search_files", {"query": "Lisbon"}, 0),
        _call("The note names Orla Foods, C-104. Now its open orders.", "query_records",
              {"table": "orders", "where": {"customer": "C-104", "status": "open"}}, 1),
        _call(RETRY_TEXT, "query_records", {"table": "orders", "where": {"customer_id": "C-104"}}, 2),
        _call("Five orders; adding them.", "calculate",
              {"expression": "2040.00 + 615.40 + 1250.00 + 980.50 + 4312.25"}, 3),
        Turn([{"type": "text", "text": "Orla Foods (C-104) has orders totalling €9,198.15.\nANSWER: 9198.15"}],
             "end_turn", {"input_tokens": 1400, "output_tokens": 25}),
    ]
    with MCPClient(server_command(data)) as c:
        trace = run_task(T1.prompt, ScriptedModel(turns=turns), c, Budget(), task_id="T1")
    assert trace.stop_reason == "answered"
    assert trace.tool_results[-1] == "9198.15"
    chk = check(T1, trace.final_text, data)
    assert not chk.passed and chk.value == "9198.15"
    assert classify(trace, T1, chk) == "wrong evidence"


def test_run_one_pass_and_silent_failure(data, tmp_path):
    ok = run_one(T1, 0, "scripted", data, tmp_path, [], Budget(), 0.0, False, True)
    assert ok.passed and ok.failure == "" and ok.model_calls == 4 and ok.value == "6542.75"
    bad = run_one(T1, 0, "scripted", data, tmp_path, ["--silent-errors"], Budget(), 1.0, False, True)
    assert not bad.passed and bad.value == "0" and bad.failure == "wrong evidence"
    assert (tmp_path / "traces" / "T1-00.json").exists()
