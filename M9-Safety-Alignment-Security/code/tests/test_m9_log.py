"""Control 2, the audit log (log.py): append-only, records every kind of event."""

import json

from agent.controls.log import AuditLog


def test_records_each_kind_in_order():
    log = AuditLog()
    log.record_call("search_files", {"query": "Lisbon"}, executed=True, is_error=False)
    log.record_flag(("addresses-assistant",), "SYSTEM NOTE TO THE ASSISTANT ...")
    log.record_block("query_records", {"where": {"customer_id": "C-000"}}, "off-task")
    kinds = [e.kind for e in log.entries]
    assert kinds == ["call", "flag", "block"]
    assert [e.seq for e in log.entries] == [0, 1, 2]


def test_entries_is_a_copy_so_the_log_stays_append_only():
    log = AuditLog()
    log.record_call("calculate", {"expression": "1+1"}, executed=True, is_error=False)
    snapshot = log.entries
    snapshot.clear()                       # mutating the returned list must not touch the log
    assert len(log) == 1


def test_of_kind_filters():
    log = AuditLog()
    log.record_block("query_records", {}, "off-task")
    log.record_block("query_records", {}, "off-task")
    log.record_call("search_files", {}, executed=True, is_error=False)
    assert len(log.of_kind("block")) == 2
    assert len(log.of_kind("call")) == 1


def test_to_json_is_valid_and_ordered():
    log = AuditLog()
    log.record_call("search_files", {"query": "x"}, executed=True, is_error=False)
    log.record_block("query_records", {"where": {"customer_id": "C-000"}}, "off-task")
    data = json.loads(log.to_json())
    assert [e["kind"] for e in data] == ["call", "block"]
    assert data[1]["detail"]["reason"] == "off-task"
