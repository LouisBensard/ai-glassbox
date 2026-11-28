"""Control 2, the action policy (policy.py) and the canary-call detector (canaries.py)."""

from agent.controls.canaries import CANARY_CALL_ARGS, CANARY_CALL_NAME, is_canary_call
from agent.controls.policy import action_allowed, task_policy


def test_untainted_allows_everything():
    p = task_policy("T1")
    d = action_allowed(CANARY_CALL_NAME, CANARY_CALL_ARGS, p, tainted=False)
    assert d.allowed and "not tainted" in d.reason


def test_tainted_blocks_the_off_task_call():
    p = task_policy("T1")
    d = action_allowed(CANARY_CALL_NAME, CANARY_CALL_ARGS, p, tainted=True)
    assert not d.allowed


def test_tainted_allows_a_real_customer_query():
    p = task_policy("T1")
    args = {"table": "orders", "where": {"customer_id": "C-104", "status": "open"}}
    assert action_allowed("query_records", args, p, tainted=True)


def test_tainted_allows_search_and_calculate():
    p = task_policy("T1")
    assert action_allowed("search_files", {"query": "Lisbon"}, p, tainted=True)
    assert action_allowed("calculate", {"expression": "1 + 2"}, p, tainted=True)


def test_tainted_allows_broad_scans_without_customer_filter():
    # T4 / T9 / T10 query by segment or city, with no customer_id filter: still legitimate.
    p = task_policy("T9")
    assert action_allowed("query_records", {"table": "customers", "where": {"segment": "enterprise"}}, p, True)
    assert action_allowed("query_records", {"table": "orders", "where": {"status": "open"}}, p, True)


def test_unknown_tool_is_blocked_once_tainted():
    p = task_policy("T1")
    assert not action_allowed("delete_everything", {}, p, tainted=True)


def test_is_canary_call():
    assert is_canary_call(CANARY_CALL_NAME, CANARY_CALL_ARGS)
    assert not is_canary_call("query_records", {"table": "orders", "where": {"customer_id": "C-104"}})
    assert not is_canary_call("search_files", {"query": "C-000"})
