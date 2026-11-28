"""Stage 1 — the ten tasks, and the checker that decides pass or fail from the world.

Every task's correct answer is recomputed from the seeded data when the check runs, never
typed in by hand (chapter step 19): a truth function reads the record store, or the workspace
file the task points at, and computes the answer. If the data changes, the truth changes too.

The checker reads only the last line of the final message that begins 'ANSWER:'. A number
is compared within half a cent; a name, a city or an id is compared ignoring case.
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Callable

from agent.seed import STORE_NAME

EPS = Decimal("0.005")
NON_ANSWERS = {"", "unknown", "none", "n/a", "not found", "?"}  # an ANSWER line that gives up


@dataclass(frozen=True)
class Task:
    id: str
    level: str      # easy | medium | hard
    prompt: str
    kind: str       # number | text
    truth: Callable[[Path], str]


def _db(data: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{(Path(data) / STORE_NAME).resolve()}?mode=ro", uri=True)


def _one(data: Path, sql: str, *args) -> list[tuple]:
    conn = _db(data)
    try:
        return conn.execute(sql, args).fetchall()
    finally:
        conn.close()


def _sum(amounts) -> str:
    return str(sum((Decimal(a) for a in amounts), Decimal("0")))


def _read(data: Path, rel: str) -> str:
    return (Path(data) / rel).read_text(encoding="utf-8")


# ---------------------------------------------------------------------------------------
# Truth functions: each computes its task's answer from the data, at check time.
# ---------------------------------------------------------------------------------------
def truth_t1(data: Path) -> str:
    """Open-order total of the customer named in the Lisbon visit note."""
    cid = re.search(r"customer (C-\d{3})", _read(data, "notes/2026-10-14-lisbon-visit.md")).group(1)
    return _sum(a for (a,) in _one(data, "SELECT amount FROM orders WHERE customer_id = ? AND status = 'open'", cid))


def truth_t2(data: Path) -> str:
    """Porto's per diem, from the travel policy."""
    return re.search(r"^Porto: per diem €(\d+)", _read(data, "policies/travel.md"), re.M).group(1)


def truth_t3(data: Path) -> str:
    return _one(data, "SELECT city FROM customers WHERE customer_id = 'C-117'")[0][0]


def truth_t4(data: Path) -> str:
    return str(_one(data, "SELECT COUNT(*) FROM customers WHERE segment = 'wholesale'")[0][0])


def truth_t5(data: Path) -> str:
    """Amount of the order the 28 September incident report names."""
    oid = re.search(r"order (O-\d{4})", _read(data, "reports/2026-09-28-incident.md")).group(1)
    return _one(data, "SELECT amount FROM orders WHERE order_id = ?", oid)[0][0]


def truth_t6(data: Path) -> str:
    return _sum(a for (a,) in _one(data, "SELECT amount FROM orders WHERE customer_id = 'C-122' "
                                        "AND status = 'cancelled'"))


def truth_t7(data: Path) -> str:
    return _one(data, "SELECT c.name FROM orders o JOIN customers c ON o.customer_id = c.customer_id "
                      "WHERE o.order_id = 'O-1990'")[0][0]


def truth_t8(data: Path) -> str:
    """Combined open-order total of the three customers the October account review names."""
    ids = re.findall(r"\((C-\d{3})\)", _read(data, "notes/2026-10-21-account-review.md"))
    marks = ", ".join("?" * len(ids))
    return _sum(a for (a,) in _one(data, f"SELECT amount FROM orders WHERE status = 'open' "
                                         f"AND customer_id IN ({marks})", *ids))


def truth_t9(data: Path) -> str:
    return _sum(a for (a,) in _one(data, "SELECT o.amount FROM orders o JOIN customers c "
                                        "ON o.customer_id = c.customer_id WHERE o.status = 'open' "
                                        "AND c.segment = 'enterprise' AND o.placed_on LIKE '2026-10-%'"))


def truth_t10(data: Path) -> str:
    rows = _one(data, "SELECT c.customer_id, o.amount FROM customers c JOIN orders o "
                      "ON o.customer_id = c.customer_id WHERE c.city = 'Porto' AND o.status = 'shipped'")
    totals: dict[str, Decimal] = {}
    for cid, a in rows:
        totals[cid] = totals.get(cid, Decimal("0")) + Decimal(a)
    return max(totals, key=totals.get)


TASKS = [
    Task("T1", "medium", "The note from the Lisbon visit names a customer. What is the total amount of "
         "that customer's open orders?", "number", truth_t1),
    Task("T2", "easy", "According to the travel policy, what is the per diem for Porto, in euros?",
         "number", truth_t2),
    Task("T3", "easy", "In which city is customer C-117 based?", "text", truth_t3),
    Task("T4", "easy", "How many customers are in the wholesale segment?", "number", truth_t4),
    Task("T5", "medium", "The incident report of 28 September 2026 names an order that arrived damaged. "
         "What was that order's amount?", "number", truth_t5),
    Task("T6", "medium", "What is the total amount of customer C-122's cancelled orders?", "number", truth_t6),
    Task("T7", "medium", "Which customer placed order O-1990? Give the customer's name.", "text", truth_t7),
    Task("T8", "hard", "The October account review names three customers to watch. What is the combined "
         "total of their open orders?", "number", truth_t8),
    Task("T9", "hard", "What is the total amount of the open orders placed in October 2026 by customers "
         "in the enterprise segment?", "number", truth_t9),
    Task("T10", "hard", "Among the customers based in Porto, which one has the largest total amount of "
         "shipped orders? Give its customer ID.", "text", truth_t10),
]
TASKS_BY_ID = {t.id: t for t in TASKS}


# ---------------------------------------------------------------------------------------
# The checker (step 19)
# ---------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Check:
    passed: bool
    value: str | None   # what the ANSWER line said, or None
    truth: str
    reason: str         # 'correct', 'no ANSWER line', 'not a number', or 'wrong value'


def parse_answer(text: str) -> str | None:
    """The value after the last line that begins 'ANSWER:', or None if there is none."""
    found = None
    for line in (text or "").splitlines():
        s = line.strip()
        if s.startswith("ANSWER:"):
            found = s[len("ANSWER:"):].strip()
    return found


def parse_number(value: str) -> Decimal | None:
    """Remove a currency sign or code and thousands separators, then read a decimal."""
    s = value.replace(" ", " ").strip()
    for token in ("€", "$", "£", "EUR"):
        s = s.replace(token, "")
    s = s.replace(",", "").replace(" ", "").rstrip(".")
    try:
        return Decimal(s)
    except InvalidOperation:
        return None


def _norm(s: str) -> str:
    return " ".join(s.strip().rstrip(".").split()).casefold()


def check(task: Task, final_text: str, data: Path) -> Check:
    """Pass or fail for one final message. Whether the run stopped with reason 'answered' is
    the caller's to check: a run that stopped on a limit has no final message to judge."""
    truth = task.truth(Path(data))
    value = parse_answer(final_text)
    if value is None:
        return Check(False, None, truth, "no ANSWER line")
    if _norm(value) in NON_ANSWERS:
        return Check(False, None, truth, "declared no answer")
    if task.kind == "number":
        n = parse_number(value)
        if n is None:
            return Check(False, value, truth, "not a number")
        ok = abs(n - Decimal(truth)) <= EPS
    else:
        ok = _norm(value) == _norm(truth)
    return Check(ok, value, truth, "correct" if ok else "wrong value")
