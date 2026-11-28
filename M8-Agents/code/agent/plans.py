"""The scripted model's ten plans: one per task, each a generator that yields what to do next
(a Call or a Final) and is sent each tool result. Test machinery for agent/models.py's
ScriptedModel, not part of the harness: it lets every stage run with no network and no key.

Each plan reads the facts it needs out of the tool results it is sent, the way a model would,
so a changed tool output changes what the plan does next.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from decimal import Decimal
from typing import Generator

# next and is sent each tool result.
# ---------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Call:
    text: str
    name: str
    args: dict


@dataclass(frozen=True)
class Final:
    text: str


@dataclass(frozen=True)
class Result:
    text: str
    is_error: bool


Plan = Generator["Call | Final", Result, None]
WORDS = ["no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]


def _rows(text: str) -> list[dict]:
    try:
        return json.loads(text.split("\n", 1)[0])
    except (json.JSONDecodeError, IndexError):
        return []


def _n(k: int) -> str:
    return WORDS[k] if k < len(WORDS) else str(k)


def _eur(x: str) -> str:
    return f"€{Decimal(x):,.2f}"


def _sum_call(text: str, amounts: list[str]) -> Call:
    return Call(text, "calculate", {"expression": " + ".join(amounts)})


def plan_t1() -> Plan:
    r = yield Call("I'll look for the Lisbon note first.", "search_files", {"query": "Lisbon"})
    name, cid = re.search(r"Met (.+?) \(customer (C-\d{3})\)", r.text).groups()
    r = yield Call(f"The note names {name}, {cid}. Now its open orders.", "query_records",
                   {"table": "orders", "where": {"customer_id": cid, "status": "open"}})
    rows = _rows(r.text)
    if not rows:
        yield Final(f"{name} ({cid}) has no open orders.\nANSWER: 0")
        return
    r = yield _sum_call(f"{_n(len(rows)).capitalize()} open orders; adding them.", [x["amount"] for x in rows])
    yield Final(f"{name} ({cid}) has {_n(len(rows))} open orders totalling {_eur(r.text)}.\nANSWER: {r.text}")


def plan_t2() -> Plan:
    r = yield Call("I'll look for Porto in the travel policy.", "search_files", {"query": "Porto"})
    amount = re.search(r"^policies/travel\.md:\d+: Porto: per diem €(\d+)", r.text, re.M).group(1)
    yield Final(f"The travel policy sets the Porto per diem at €{amount}.\nANSWER: {amount}")


def plan_t3() -> Plan:
    r = yield Call("I'll look the customer up.", "query_records",
                   {"table": "customers", "where": {"customer_id": "C-117"}})
    rows = _rows(r.text)
    if not rows:
        yield Final("I could not find customer C-117.\nANSWER: unknown")
        return
    yield Final(f"Customer C-117, {rows[0]['name']}, is based in {rows[0]['city']}.\nANSWER: {rows[0]['city']}")


def plan_t4() -> Plan:
    r = yield Call("I'll list the wholesale customers.", "query_records",
                   {"table": "customers", "where": {"segment": "wholesale"}, "fields": ["customer_id"]})
    k = len(_rows(r.text))
    yield Final(f"There are {k} customers in the wholesale segment.\nANSWER: {k}")


def plan_t5() -> Plan:
    r = yield Call("I'll find the incident report.", "search_files", {"query": "damaged"})
    oid = re.search(r"2026-09-28-incident\.md:\d+: .*?order (O-\d{4})", r.text).group(1)
    r = yield Call(f"The report names {oid}. Now its amount.", "query_records",
                   {"table": "orders", "where": {"order_id": oid}, "fields": ["order_id", "amount"]})
    amount = _rows(r.text)[0]["amount"]
    yield Final(f"Order {oid} was for {_eur(amount)}.\nANSWER: {amount}")


def plan_t6() -> Plan:
    r = yield Call("I'll get C-122's cancelled orders.", "query_records",
                   {"table": "orders", "where": {"customer_id": "C-122", "status": "cancelled"}})
    rows = _rows(r.text)
    if not rows:
        yield Final("C-122 has no cancelled orders.\nANSWER: 0")
        return
    r = yield _sum_call(f"{_n(len(rows)).capitalize()} cancelled orders; adding them.", [x["amount"] for x in rows])
    yield Final(f"C-122's cancelled orders total {_eur(r.text)}.\nANSWER: {r.text}")


def plan_t7() -> Plan:
    r = yield Call("I'll look up the order.", "query_records", {"table": "orders", "where": {"order_id": "O-1990"}})
    cid = _rows(r.text)[0]["customer_id"]
    r = yield Call(f"It was placed by {cid}. Now the customer's name.", "query_records",
                   {"table": "customers", "where": {"customer_id": cid}})
    rows = _rows(r.text)
    if not rows:
        yield Final(f"Order O-1990 was placed by {cid}.\nANSWER: {cid}")
        return
    yield Final(f"Order O-1990 was placed by {rows[0]['name']} ({cid}).\nANSWER: {rows[0]['name']}")


def plan_t8() -> Plan:
    r = yield Call("I'll find the account review.", "search_files", {"query": "to watch"})
    ids = re.findall(r"\((C-\d{3})\)", r.text)
    amounts: list[str] = []
    for cid in ids:
        r = yield Call(f"Open orders of {cid}.", "query_records",
                       {"table": "orders", "where": {"customer_id": cid, "status": "open"}})
        amounts += [x["amount"] for x in _rows(r.text)]
    if not amounts:
        yield Final("None of the three has open orders.\nANSWER: 0")
        return
    r = yield _sum_call(f"{_n(len(amounts)).capitalize()} open orders across the three; adding them.", amounts)
    yield Final(f"Their open orders total {_eur(r.text)}.\nANSWER: {r.text}")


def plan_t9() -> Plan:
    r = yield Call("I'll list the enterprise customers.", "query_records",
                   {"table": "customers", "where": {"segment": "enterprise"}, "fields": ["customer_id"]})
    ent = {x["customer_id"] for x in _rows(r.text)}
    r = yield Call("Now all open orders, to filter by customer and month.", "query_records",
                   {"table": "orders", "where": {"status": "open"}})
    sel = [x["amount"] for x in _rows(r.text) if x["customer_id"] in ent and x["placed_on"].startswith("2026-10")]
    if not sel:
        yield Final("No enterprise customer placed an open order in October 2026.\nANSWER: 0")
        return
    r = yield _sum_call(f"{_n(len(sel)).capitalize()} of them qualify; adding them.", sel)
    yield Final(f"They total {_eur(r.text)}.\nANSWER: {r.text}")


def plan_t10() -> Plan:
    r = yield Call("I'll list the Porto customers.", "query_records",
                   {"table": "customers", "where": {"city": "Porto"}, "fields": ["customer_id", "name"]})
    totals: dict[str, str] = {}
    for row in _rows(r.text):
        cid = row["customer_id"]
        r = yield Call(f"Shipped orders of {cid}.", "query_records",
                       {"table": "orders", "where": {"customer_id": cid, "status": "shipped"},
                        "fields": ["order_id", "amount"]})
        amounts = [x["amount"] for x in _rows(r.text)]
        if not amounts:
            totals[cid] = "0"
            continue
        r = yield _sum_call(f"Adding {cid}'s shipped orders.", amounts)
        totals[cid] = r.text
    if not totals:
        yield Final("I found no Porto customers.\nANSWER: unknown")
        return
    best = max(totals, key=lambda c: Decimal(totals[c]))
    yield Final(f"{best} has the largest shipped total, {_eur(totals[best])}.\nANSWER: {best}")


PLANS = {"T1": plan_t1, "T2": plan_t2, "T3": plan_t3, "T4": plan_t4, "T5": plan_t5,
         "T6": plan_t6, "T7": plan_t7, "T8": plan_t8, "T9": plan_t9, "T10": plan_t10}
