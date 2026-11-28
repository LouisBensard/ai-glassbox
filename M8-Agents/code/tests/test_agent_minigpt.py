"""Stage 7 gate: the course's model renders, decodes under the call mask, and runs in the loop.

Needs torch and the inherited repo (model.py, tokeniser.py, posttrain/common.py,
serve/constrain.py) on the path: run from the repository root."""

import random

import pytest

torch = pytest.importorskip("torch")

from agent.loop import Budget, run_task, validate_call  # noqa: E402
from agent.mcp_client import MCPClient, server_command, to_api_tool  # noqa: E402
from agent.minigpt_model import (PREFIX, CallDFA, classify_output, parse_call, render,  # noqa: E402
                                 smoke_model)
from agent.seed import seed  # noqa: E402
from agent.tasks import TASKS_BY_ID  # noqa: E402
from agent.tools import TOOL_SPECS  # noqa: E402

TOOLS = [to_api_tool(t) for t in TOOL_SPECS]
SPECS = {t["name"]: t for t in TOOLS}
T1 = TASKS_BY_ID["T1"]

STEP3 = """Tools:
search_files {"query": string} - Search the text files in the company workspace for a word or phrase.
query_records {"table": "customers"|"orders", "where": {string: string}, "fields": [string]} - Read rows from the company record store.
calculate {"expression": string} - Evaluate an arithmetic expression with + - * / and parentheses, in exact decimal arithmetic.
Instruction: The note from the Lisbon visit names a customer. What is the total amount of that customer's open orders?
Response:"""


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    out = tmp_path_factory.mktemp("agent_data")
    seed(out)
    return out


def test_render_first_turn_is_step_3():
    assert render(TOOLS, [{"role": "user", "content": T1.prompt}]) == STEP3


def test_render_history():
    call = {"type": "tool_use", "id": "toolu_m01", "name": "query_records",
            "input": {"table": "orders", "where": {"customer": "C-104"}}}
    err = {"type": "tool_result", "tool_use_id": "toolu_m01", "is_error": True,
           "content": "unknown field 'customer' in table 'orders'; fields are: order_id, customer_id"}
    text = render(TOOLS, [{"role": "user", "content": T1.prompt}, {"role": "assistant", "content": [call]},
                          {"role": "user", "content": [err]}])
    assert text.endswith('Response: CALL query_records {"table": "orders", "where": {"customer": "C-104"}}\n'
                         "RESULT error: unknown field 'customer' in table 'orders'; fields are: order_id, customer_id\n"
                         "Response:")


@pytest.mark.parametrize("text,ok", [
    (' CALL search_files {"query": "Lisbon"}', True),
    (' CALL query_records {"table": "orders", "where": {"customer_id": "C-104", "status": "open"}}', True),
    (' CALL query_records {"table": "orders", "fields": ["amount"]}', True),
    (' CALL calculate {"expression": "1250.00 + 980.50 + 4312.25"}', True),
    (" The total is 6542.75", True),                                  # not a call: free text
    (' CALL search_files {"q": "Lisbon"}', False),                   # undeclared property
    (' CALL search_file {"query": "Lisbon"}', False),                # undeclared tool
    (' CALL query_records {"table": "invoices"}', False),            # not in the enum
    (' CALL query_records {"where": {}, "table": "orders"}', False),  # keys out of declared order
])
def test_call_language(text, ok):
    d = CallDFA(TOOLS)
    end = d.run(d.start, text)
    assert (end is not None and end in d.accepting) == ok


def test_commit_point_and_forced_start():
    d = CallDFA(TOOLS)
    after = d.run(d.start, PREFIX)
    assert sorted(ch for ch in d.ALPHABET if d.step(after, ch) is not None) == ["c", "q", "s"]
    assert d.run(d.start, " CAL") in d.accepting                     # a prefix of the commit point is still text
    assert d.step(CallDFA.FORCED, "s") is None and d.step(CallDFA.FORCED, " ") == CallDFA.CALL0
    done = d.run(d.start, ' CALL search_files {"query": "x"}')
    assert done in d.accepting and all(d.step(done, ch) is None for ch in d.ALPHABET)  # only end-of-text may follow


def test_parse_and_classify():
    assert parse_call(' CALL calculate {"expression": "1 + 2"}') == ("calculate", {"expression": "1 + 2"})
    assert parse_call(" CALL calculate {expression: 1}") is None
    assert classify_output(' CALL calculate {"expression": "1 + 2"}') == "call"
    assert classify_output(' CALL calculate {"expression": "1 + 2"}\nRESULT 3') == "call, kept writing"
    assert classify_output(" CALLLLLL") == "malformed call"
    assert classify_output(" 6542.75") == "text"


def test_random_walks_under_the_index_are_valid_calls(data):
    """Any token sequence the compiled mask allows, ended by end-of-text, is a call the
    harness's validation accepts: the mask's guarantee, independent of any model."""
    from serve.constrain import token_text
    m = smoke_model(data, mask=True, force_call=True)
    index, tok = m.compile(TOOLS), m.tok
    rng = random.Random(0)
    structural = [t for t in range(tok.eot_id) if set(token_text(tok, t)) & set('"}], ')]
    finished = 0
    for _ in range(200):
        state, text = CallDFA.FORCED, " CALL"
        for _ in range(60):
            allowed = index.allowed[state]
            if allowed[tok.eot_id]:
                break
            pool = [t for t in structural if allowed[t]] if rng.random() < 0.6 else []
            t = rng.choice(pool or allowed.nonzero().flatten().tolist())
            text += token_text(tok, t)
            state = index.advance(state, t)
        else:
            continue
        finished += 1
        call = parse_call(text)
        assert call is not None, text
        assert validate_call({"name": call[0], "input": call[1]}, SPECS) is None, text
    assert finished >= 50


def test_minigpt_in_the_loop(data):
    for mask in (False, True):
        m = smoke_model(data, mask=mask, force_call=True)
        with MCPClient(server_command(data)) as c:
            trace = run_task(T1.prompt, m, c, Budget(max_turns=4), task_id="T1")
        assert trace.stop_reason in {"answered", "cut off", "turn limit", "repeated call"}
        assert len(m.log) == len([t for t in trace.turns if t["kind"] == "turn"])
        if mask:  # every call the masked model finished passes validation
            calls = [c for t in trace.turns for c in t["calls"]]
            assert all(e["kind"] == "call" for e in m.log if e["eot"])
            assert all(c["valid"] for c in calls)
