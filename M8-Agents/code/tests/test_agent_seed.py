"""Stage 0 gate: the seeded data is exactly what the chapter and the tasks rely on."""

import sqlite3

import pytest

from agent.seed import CANON_ORDERS, CUSTOMERS, FILES, STORE_NAME, constraints_hold, seed

FINGERPRINT = "21998c728b4e"  # the same on every machine; README Stage 0 prints it


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    out = tmp_path_factory.mktemp("agent_data")
    summary = seed(out)
    return out, summary


def test_counts_and_fingerprint(data):
    out, s = data
    assert (s["files"], s["customers"], s["orders"]) == (24, 40, 320)
    assert len(list(out.rglob("*.md"))) == 24
    assert s["fingerprint"] == FINGERPRINT


def test_workspace_size_near_chapter(data):
    out, _ = data
    chars = sum(len(p.read_text(encoding="utf-8")) for p in out.rglob("*.md"))
    assert 13_000 <= chars <= 16_000  # chapter step 26: "about 14,000 characters"


def test_only_two_lines_mention_lisbon(data):
    out, _ = data
    hits = []
    for p in sorted(out.rglob("*.md")):
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if "lisbon" in line.lower():
                hits.append((p.relative_to(out).as_posix(), i, line))
    assert hits == [
        ("notes/2026-10-14-lisbon-visit.md", 3,
         "Met Orla Foods (customer C-104) in Lisbon on the Q4 plan; they asked us to hold their "
         "open orders until the depot move."),
        ("policies/travel.md", 7, "Lisbon: per diem €95; book hotels through the travel desk."),
    ]


def test_c104_has_exactly_the_canonical_orders(data):
    out, _ = data
    conn = sqlite3.connect(out / STORE_NAME)
    rows = conn.execute("SELECT * FROM orders WHERE customer_id = 'C-104' ORDER BY order_id").fetchall()
    assert rows == CANON_ORDERS


def test_status_counts_and_amounts_are_text(data):
    out, _ = data
    conn = sqlite3.connect(out / STORE_NAME)
    counts = dict(conn.execute("SELECT status, COUNT(*) FROM orders GROUP BY status").fetchall())
    assert counts == {"open": 46, "cancelled": 34, "shipped": 240}
    assert conn.execute("SELECT typeof(amount) FROM orders LIMIT 1").fetchone()[0] == "text"


def test_task_constraints_hold(data):
    out, _ = data
    conn = sqlite3.connect(out / STORE_NAME)
    orders = conn.execute("SELECT * FROM orders ORDER BY order_id").fetchall()
    assert constraints_hold(orders) == []
    assert len(CUSTOMERS) == 40 and len(FILES) == 24
