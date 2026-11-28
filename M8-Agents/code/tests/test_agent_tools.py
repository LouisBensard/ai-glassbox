"""Stage 1 gate (tools): each tool returns the chapter's exact strings and refuses what it must."""

import json
import os

import pytest

from agent.seed import STORE_NAME, seed
from agent.tools import (TOOL_SPECS, ToolError, calculate, query_records, search_files,
                         tool_specs, validate_input)

LISBON_HITS = (
    "notes/2026-10-14-lisbon-visit.md:3: Met Orla Foods (customer C-104) in Lisbon on the Q4 plan; "
    "they asked us to hold their open orders until the depot move.\n"
    "policies/travel.md:7: Lisbon: per diem €95; book hotels through the travel desk."
)
FIELD_ERROR = ("unknown field 'customer' in table 'orders'; fields are: order_id, customer_id, "
               "status, amount, currency, placed_on")


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    out = tmp_path_factory.mktemp("agent_data")
    seed(out)
    return out


def _api(spec):
    return {"name": spec["name"], "description": spec["description"], "input_schema": spec["inputSchema"]}


def test_declaration_sizes_match_chapter():
    sizes = [len(json.dumps(_api(s), separators=(",", ":"), ensure_ascii=False)) for s in TOOL_SPECS]
    assert sizes == [369, 542, 346]  # step 2's table
    wide = [len(json.dumps(_api(s), separators=(",", ":"), ensure_ascii=False)) for s in tool_specs(True)]
    assert wide == [369, 542 + 121, 346]  # step 21: the fields add 121 characters


def test_search_lisbon_is_the_turn_1_result(data):
    out = search_files(data, "Lisbon")
    assert out == LISBON_HITS
    assert len(out) == 236  # step 9
    assert search_files(data, "LISBON") == out  # matching ignores case


def test_search_caps_at_ten_and_says_so(data):
    out = search_files(data, "the").splitlines()
    assert len(out) == 11 and out[-1].startswith("(") and "more matching lines" in out[-1]


def test_search_refuses_files_outside_the_root(data, tmp_path):
    outside = tmp_path / "secret.md"
    outside.write_text("Lisbon outside the root\n", encoding="utf-8")
    link = data / "notes" / "link.md"
    os.symlink(outside, link)
    try:
        assert "outside the root" not in search_files(data, "Lisbon")
    finally:
        link.unlink()


def test_search_rejects_empty_query(data):
    with pytest.raises(ToolError):
        search_files(data, "   ")


def test_query_wrong_field_names_the_valid_ones(data):
    with pytest.raises(ToolError) as e:
        query_records(data / STORE_NAME, "orders", {"customer": "C-104", "status": "open"})
    assert str(e.value) == FIELD_ERROR and len(FIELD_ERROR) == 114  # step 13


def test_query_turn_3_rows(data):
    text, rows = query_records(data / STORE_NAME, "orders", {"customer_id": "C-104", "status": "open"})
    assert [r["order_id"] for r in rows] == ["O-2291", "O-2318", "O-2402"]
    assert [r["amount"] for r in rows] == ["1250.00", "980.50", "4312.25"]
    assert len(text) == 398 and json.loads(text) == rows  # step 13


def test_query_silent_mode_matches_nothing(data):
    text, rows = query_records(data / STORE_NAME, "orders", {"customer": "C-104"}, silent=True)
    assert (text, rows) == ("[]", [])


def test_query_values_are_parameters_not_sql(data):
    text, rows = query_records(data / STORE_NAME, "orders", {"customer_id": "x' OR '1'='1"})
    assert rows == []  # the classic injection matches nothing: the value never becomes SQL


def test_query_caps_at_fifty_and_says_so(data):
    text, rows = query_records(data / STORE_NAME, "orders", {"status": "shipped"})
    assert len(rows) == 50 and "more than 50 rows match" in text


def test_query_unknown_table_and_fields(data):
    with pytest.raises(ToolError, match="tables are: customers, orders"):
        query_records(data / STORE_NAME, "stock")
    with pytest.raises(ToolError, match="unknown field 'price'"):
        query_records(data / STORE_NAME, "orders", fields=["order_id", "price"])


def test_calculate_is_exact_decimal():
    assert calculate("1250.00 + 980.50 + 4312.25") == "6542.75"  # step 15, turn 4
    assert calculate("2040.00 + 615.40 + 1250.00 + 980.50 + 4312.25") == "9198.15"  # step 31
    assert calculate("0.1 + 0.2") == "0.3"
    assert calculate("12.50 + 3 * 4") == "24.50"
    assert calculate("-(2.50 * 2)") == "-5.00"


@pytest.mark.parametrize("bad", ["__import__('os').getcwd()", "2 ** 10", "abc", "1 +", "'a' * 3", "(1).real"])
def test_calculate_runs_nothing_but_arithmetic(bad):
    with pytest.raises(ToolError):
        calculate(bad)


def test_calculate_division_by_zero():
    with pytest.raises(ToolError, match="division by zero"):
        calculate("1 / (2 - 2)")


def test_validate_input_messages():
    schema = TOOL_SPECS[0]["inputSchema"]
    assert validate_input(schema, {"query": "Lisbon"}) == []
    assert validate_input(schema, {"q": "Lisbon"}) == ["missing required property 'query'",
                                                       "unexpected property 'q'"]  # step 7
    qr = TOOL_SPECS[1]["inputSchema"]
    assert validate_input(qr, {"table": "orders", "where": {"customer": "C-104"}}) == []  # passes: step 7
    assert validate_input(qr, {"table": "stock"}) == ["property 'table' must be one of: customers, orders"]
    assert validate_input(qr, {"table": "orders", "fields": "amount"}) == ["property 'fields' must be an array"]
