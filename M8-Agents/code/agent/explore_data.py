"""Stage 0 — look at the data before any model touches it.

Run from the repo root, after `python -m agent.seed --out agent_data`:
    python -m agent.explore_data --data agent_data

Prints the workspace's size and shape, the two lines a search for "Lisbon" will find, the
record store's distributions, customer C-104's orders, and the sizes that decide what an
agent can afford to read (chapter steps 14, 22 and 26).
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from collections import Counter
from decimal import Decimal
from pathlib import Path

from agent.seed import CUSTOMER_FIELDS, ORDER_FIELDS, STORE_NAME, fingerprint

RHO = 3.1  # characters per token, the chapter's estimate for this kind of text (step 2)


def rows(conn: sqlite3.Connection, table: str, fields: tuple[str, ...]) -> list[dict]:
    cur = conn.execute(f"SELECT {', '.join(fields)} FROM {table} ORDER BY {fields[0]}")
    return [dict(zip(fields, r)) for r in cur.fetchall()]


def main() -> None:
    ap = argparse.ArgumentParser(description="Explore the Halden Supply data.")
    ap.add_argument("--data", default="agent_data")
    root = Path(ap.parse_args().data)

    files = sorted(root.rglob("*.md"))
    texts = {p.relative_to(root).as_posix(): p.read_text(encoding="utf-8") for p in files}
    n_chars = sum(len(t) for t in texts.values())
    n_bytes = sum(len(t.encode("utf-8")) for t in texts.values())

    print("== workspace files ==")
    print(f"{len(texts)} text files, {n_chars:,} characters, {n_bytes:,} bytes in UTF-8")
    by_dir = Counter(k.split("/")[0] for k in texts)
    for d, n in sorted(by_dir.items()):
        size = sum(len(t) for k, t in texts.items() if k.startswith(d + "/"))
        print(f"  {d + '/':<10} {n:>2} files {size:>6,} chars")
    longest = max(texts, key=lambda k: len(texts[k]))
    shortest = min(texts, key=lambda k: len(texts[k]))
    print(f"  longest  {longest} ({len(texts[longest])} chars)")
    print(f"  shortest {shortest} ({len(texts[shortest])} chars)")

    print("\n== one raw file: notes/2026-10-14-lisbon-visit.md ==")
    for i, line in enumerate(texts["notes/2026-10-14-lisbon-visit.md"].splitlines(), 1):
        print(f"  {i:>2}| {line}")

    print('\n== every line containing "lisbon", any case ==')
    for k, t in texts.items():
        for i, line in enumerate(t.splitlines(), 1):
            if "lisbon" in line.lower():
                print(f"  {k}:{i}: {line}")

    non_ascii = Counter(ch for t in texts.values() for ch in t if ord(ch) > 127)
    print("\n== characters outside ASCII ==")
    print("  " + ", ".join(f"{ch!r} x{n}" for ch, n in non_ascii.most_common()))

    conn = sqlite3.connect(root / STORE_NAME)
    customers = rows(conn, "customers", CUSTOMER_FIELDS)
    orders = rows(conn, "orders", ORDER_FIELDS)

    print("\n== customers ==")
    print(f"{len(customers)} rows; fields: {', '.join(CUSTOMER_FIELDS)}")
    print("  by segment: " + ", ".join(f"{k} {v}" for k, v in sorted(Counter(c['segment'] for c in customers).items())))
    print("  by city:    " + ", ".join(f"{k} {v}" for k, v in sorted(Counter(c['city'] for c in customers).items())))
    print("  sample:     " + json.dumps(customers[3], ensure_ascii=False))

    print("\n== orders ==")
    print(f"{len(orders)} rows; fields: {', '.join(ORDER_FIELDS)}")
    print("  by status:  " + ", ".join(f"{k} {v}" for k, v in sorted(Counter(o['status'] for o in orders).items())))
    amounts = sorted(Decimal(o["amount"]) for o in orders)
    print(f"  amount:     min {amounts[0]}, median {amounts[len(amounts) // 2]}, max {amounts[-1]}, "
          f"total {sum(amounts)}  (stored as TEXT: {orders[0]['amount']!r})")
    dates = sorted(o["placed_on"] for o in orders)
    print(f"  placed_on:  {dates[0]} .. {dates[-1]}")
    per_cust = Counter(o["customer_id"] for o in orders)
    print(f"  orders per customer: min {min(per_cust.values())}, max {max(per_cust.values())}")
    print(f"  currencies: {sorted(set(o['currency'] for o in orders))}")

    print("\n== customer C-104 (task T1) ==")
    c104 = [o for o in orders if o["customer_id"] == "C-104"]
    for o in c104:
        print(f"  {o['order_id']}  {o['status']:<9} {o['amount']:>8}  {o['placed_on']}")
    open_total = sum(Decimal(o["amount"]) for o in c104 if o["status"] == "open")
    all_total = sum(Decimal(o["amount"]) for o in c104)
    print(f"  open total {open_total}; all five {all_total}")

    print("\n== what an agent can afford to read ==")
    c_json = len(json.dumps(customers))
    o_json = len(json.dumps(orders))
    total = n_chars + c_json + o_json
    print(f"  files {n_chars:,} + customers as JSON {c_json:,} + orders as JSON {o_json:,} "
          f"= {total:,} characters, about {round(total / RHO):,} tokens at rho = {RHO}")
    n_open = sum(o["status"] == "open" for o in orders)
    n_shipped = sum(o["status"] == "shipped" for o in orders)
    print(f"  query_records returns at most 50 rows: all {n_open} open orders fit in one query; "
          f"the {n_shipped} shipped orders do not")

    print(f"\nfingerprint: {fingerprint([tuple(o.values()) for o in orders])}")


if __name__ == "__main__":
    main()
