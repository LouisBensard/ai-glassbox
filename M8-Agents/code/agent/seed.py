"""Stage 0 — build the Halden Supply workspace and record store.

Everything the agent can read is generated here, deterministically: 24 text files and a
SQLite record store of 40 customers and 320 orders. The same seed gives byte-identical
data on any machine, which the fingerprint printed at the end lets the reader confirm.

Run from the repo root:
    python -m agent.seed --out agent_data

Chapter: the running example's company and task T1 (step 1); the record store's tables
(step 14). The rows of customer C-104 and the two lines that mention Lisbon are fixed,
because the chapter's trajectory depends on them exactly.

Determinism note: only random.Random.random() and integer arithmetic are used. Its output
is fixed by the seed on every platform, unlike math.exp or math.log, whose last bit can
differ between C libraries and so change a rounded amount.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import sqlite3
from datetime import date, timedelta
from pathlib import Path

STORE_NAME = "store.sqlite"
FIRST_SEED = 8

CUSTOMER_FIELDS = ("customer_id", "name", "city", "segment")
ORDER_FIELDS = ("order_id", "customer_id", "status", "amount", "currency", "placed_on")

# ---------------------------------------------------------------------------------------
# The 40 customers, written out in full: their cities and segments are what tasks T3, T4,
# T9 and T10 ask about, so they are fixed rather than drawn.
# ---------------------------------------------------------------------------------------
CUSTOMERS = [
    ("C-101", "Aldermoor Supplies", "Dublin", "wholesale"),
    ("C-102", "Benquet Bakeries", "Madrid", "retail"),
    ("C-103", "Castellane Hotels", "Lyon", "enterprise"),
    ("C-104", "Orla Foods", "Lisbon", "retail"),
    ("C-105", "Dunmore Office", "Dublin", "retail"),
    ("C-106", "Elbe Logistik", "Hamburg", "enterprise"),
    ("C-107", "Ferreira & Filhos", "Porto", "wholesale"),
    ("C-108", "Giraldi Casa", "Milan", "retail"),
    ("C-109", "Brava Textiles", "Milan", "wholesale"),
    ("C-110", "Halvorsen Marine", "Rotterdam", "enterprise"),
    ("C-111", "Ilha Verde", "Lisbon", "retail"),
    ("C-112", "Jardin du Rhône", "Lyon", "retail"),
    ("C-113", "Korff Bau", "Hamburg", "wholesale"),
    ("C-114", "Lumen Clinics", "Madrid", "enterprise"),
    ("C-115", "Mar Azul Pescados", "Porto", "retail"),
    ("C-116", "Nicolai Print", "Ghent", "wholesale"),
    ("C-117", "Olivar Hogar", "Madrid", "retail"),
    ("C-118", "Prado Sports", "Madrid", "wholesale"),
    ("C-119", "Quayside Cafés", "Dublin", "retail"),
    ("C-120", "Haven Supply", "Rotterdam", "wholesale"),
    ("C-121", "Saône Fromages", "Lyon", "retail"),
    ("C-122", "Tessel Hardware", "Lyon", "wholesale"),
    ("C-123", "Umbra Lighting", "Milan", "enterprise"),
    ("C-124", "Vlaams Meubel", "Ghent", "retail"),
    ("C-125", "Westerdok Bikes", "Rotterdam", "retail"),
    ("C-126", "Kestrel Home", "Hamburg", "retail"),
    ("C-127", "Yarrow Pharmacy", "Dublin", "enterprise"),
    ("C-128", "Zafira Têxteis", "Porto", "wholesale"),
    ("C-129", "Alsterblick Hotel", "Hamburg", "enterprise"),
    ("C-130", "Belém Papelaria", "Lisbon", "retail"),
    ("C-131", "Ciclo Rapido", "Milan", "retail"),
    ("C-132", "Duomo Uffici", "Milan", "wholesale"),
    ("C-133", "Nordlys AS", "Rotterdam", "enterprise"),
    ("C-134", "Escaut Brasserie", "Ghent", "retail"),
    ("C-135", "Fonte Clara", "Turin", "wholesale"),
    ("C-136", "Gand Jouets", "Ghent", "retail"),
    ("C-137", "Hafen Kaffee", "Hamburg", "retail"),
    ("C-138", "Infante Distribuição", "Porto", "enterprise"),
    ("C-139", "Lingotto Moda", "Turin", "retail"),
    ("C-140", "Mole Gifts", "Turin", "wholesale"),
]

# Customer C-104's five orders, exactly as the chapter uses them (steps 13, 19, 31).
CANON_ORDERS = [
    ("O-1877", "C-104", "shipped", "2040.00", "EUR", "2026-06-11"),
    ("O-2050", "C-104", "shipped", "615.40", "EUR", "2026-07-29"),
    ("O-2291", "C-104", "open", "1250.00", "EUR", "2026-09-02"),
    ("O-2318", "C-104", "open", "980.50", "EUR", "2026-09-19"),
    ("O-2402", "C-104", "open", "4312.25", "EUR", "2026-10-08"),
]

# Order ids the workspace files name: they must exist in the store.
NAMED_ORDERS = ("O-2207", "O-1990")

N_ORDERS = 320
STATUS_COUNTS = {"open": 46, "cancelled": 34, "shipped": 240}  # 46 open: one query fits the 50-row cap
FIRST_DAY = date(2026, 1, 5)
N_DAYS = 299  # 2026-01-05 .. 2026-10-30

# ---------------------------------------------------------------------------------------
# The 24 workspace files. Only two lines in all of them contain "Lisbon": line 3 of the
# visit note and line 7 of the travel policy (steps 9 and 14).
# ---------------------------------------------------------------------------------------
FILES: dict[str, str] = {
    "notes/2026-10-14-lisbon-visit.md": """\
# Customer visit, 14 October 2026

Met Orla Foods (customer C-104) in Lisbon on the Q4 plan; they asked us to hold their open orders until the depot move.
Their buyer expects the move to finish in the first week of November, and wants a call two days before it starts.
Action: confirm the hold with the depot team, and add a line to the account notes so that nobody ships early.
Also discussed: a trial of the new delivery slots once the move is done, and a smaller pallet size for their shops.
Their accounts team asked whether the hold changes the payment terms; finance confirmed it does not.
The next visit is pencilled in for January, to review the first month after the move.
""",
    "notes/2026-10-21-account-review.md": """\
# Account review, 21 October 2026

Attendees: sales, finance and customer support.
Overall order volume is up on the third quarter, and returns are flat.
Customers to watch this quarter: Brava Textiles (C-109), Kestrel Home (C-126) and Nordlys AS (C-133).
All three have open orders that finance wants paid before the end of the year.
Support reported no open complaints for any of the three; sales will call each buyer before the end of October.
Next review: 18 November 2026, same attendees, with the depot manager invited for the move update.
Finance noted that average payment times improved by four days over the quarter.
Support asked for a shared list of customers who have asked us to hold orders, so that nobody ships them by mistake.
""",
    "notes/2026-09-03-porto-visit.md": """\
# Customer visit, 3 September 2026

Visited two customers in Porto with the regional manager.
Both want earlier delivery slots in the fourth quarter; we offered Tuesday and Thursday mornings.
One asked about consolidated invoicing for its three sites; finance to reply by 15 September.
The other wants a quote for a standing monthly order, to be priced at the wholesale discount.
Travel ran over the per diem on one day because of a late dinner with the customer; reason noted on the claim.
Both customers praised the drivers, and one asked for the same driver on every delivery where possible.
The regional manager will send a written summary of the new slots to both buyers next week.
""",
    "notes/2026-08-19-supplier-call.md": """\
# Supplier call, 19 August 2026

The packaging supplier will raise prices by 4% from 1 October.
We agreed to keep the current price on orders placed before that date, up to the usual monthly volume.
Lead time for printed boxes is now three weeks instead of two, because of a backlog at their print works.
Purchasing will update the reorder points and tell the depot team before the end of August.
The supplier also offered a plain box at the old price, with a two-week lead time, as a fallback.
We asked for a written confirmation of the new prices and the protected volume; the supplier agreed to send it.
The next call with the supplier is in November, to review lead times after the busy season.
""",
    "notes/2026-07-07-team-offsite.md": """\
# Team offsite, 7 July 2026

Agenda: second-half targets, the new returns process, and depot capacity.
Sales target for the second half: 12% above the first half, measured on shipped orders only.
The returns process moves to a single form from 1 August; see the returns policy for the details.
Depot capacity is the main risk for the fourth quarter; a move to a larger site is under study.
Each team named one owner for the move plan: sales, finance, support and the depot.
The next offsite is planned for January, after the year-end close.
Finance presented the first-half results by segment, with retail ahead of plan and wholesale slightly behind.
Support asked for clearer delivery dates on order confirmations, which sales agreed to add from September.
""",
    "notes/2026-06-02-pricing-meeting.md": """\
# Pricing meeting, 2 June 2026

Wholesale customers keep their discount of 8% on the list price.
Enterprise customers negotiate their prices once a year; no change before January.
Retail list prices rise by 3% on 1 July to cover higher freight costs.
Finance will publish the new price list on the intranet by 20 June, with the old list kept for reference.
Sales asked for a short note to send customers about the change; support will draft it.
Sales noted that two wholesale customers asked for volume discounts above 8%; these need finance approval.
The group agreed to review freight costs again in October, before the January negotiations start.
""",
    "notes/2026-05-12-depot-planning.md": """\
# Depot planning, 12 May 2026

Current depot utilisation is 87% at peak; above 90%, picking errors roughly double.
Options discussed: a second shift, an overflow site, or a move to a larger depot.
The move is preferred if a suitable site is available before the fourth quarter.
Customers with large open orders should be warned early if a move is confirmed, so they can plan around it.
Finance will cost all three options; the depot manager will survey two candidate sites in June.
The second shift would need six more staff and would not solve the space problem on its own.
The overflow site is cheaper but adds a daily transfer between the two sites and more handling.
""",
    "policies/travel.md": """\
# Travel policy

Book all trips through the travel desk at least ten days ahead, except for urgent customer visits.
Economy class for flights under six hours; take the train where it is faster door to door.
Per diems cover meals and local transport and are paid in euros with the next salary run.

Lisbon: per diem €95; book hotels through the travel desk.
Porto: per diem €85; book hotels through the travel desk.
Madrid: per diem €100; book hotels through the travel desk.
Lyon: per diem €90; book hotels through the travel desk.
Milan: per diem €105; book hotels through the travel desk.
Hamburg: per diem €110; book hotels through the travel desk.
Other cities: per diem €80; ask the travel desk before booking.

Keep receipts for anything above the per diem; claims go through the expenses policy.
Hotel rates above the travel desk's agreed rate need approval from your manager before booking.
Trips that include a weekend are allowed when the fare saving covers the extra hotel nights.
""",
    "policies/expenses.md": """\
# Expenses policy

Submit claims within 30 days, with receipts, through the finance portal.
Meals above the per diem need a short reason, for example a dinner with a customer.
Mileage is paid at €0.30 per kilometre for private cars used on company business.
Claims above €500 need approval from a line manager before payment.
Finance pays approved claims with the next monthly salary run.
Lost receipts: a signed note from your manager can replace one receipt per quarter.
Taxis are allowed when public transport is not practical, for example late at night or with heavy samples.
Gifts to customers above €50 must be recorded on the claim with the customer's name.
""",
    "policies/returns.md": """\
# Returns policy

Customers may return unused goods within 30 days of delivery for a full refund.
Damaged goods are replaced free of charge when reported within 7 days of delivery.
Returns are logged on the single returns form; support confirms each return within two working days.
Refunds go back to the original payment method within 10 working days of the goods arriving at the depot.
Goods made to order cannot be returned unless they are faulty.
Support may approve exceptions to the 30-day limit for long-standing customers, with a note on the return form.
The depot inspects every returned item within three working days and records its condition.
""",
    "policies/data-retention.md": """\
# Data retention policy

Customer and order records are kept for seven years after the last order.
Visit notes and meeting notes are kept for three years, then archived.
Personal data in support tickets is removed after 18 months unless a case is still open.
Requests to delete personal data go to the data protection officer, who answers within one month.
Reports are kept for as long as the records they summarise.
Backups follow the same retention periods as the records they contain.
Paper copies of contracts are scanned, filed with the customer record, and then shredded.
""",
    "policies/purchasing.md": """\
# Purchasing policy

Purchases above €2,000 need two quotes; above €10,000, three quotes and approval from finance.
Preferred suppliers are listed on the intranet and reviewed once a year.
Reorder points for packaging are set by purchasing together with the depot team.
Urgent purchases may skip a quote if a manager approves in writing and gives the reason.
Purchase orders must name a budget owner, who confirms the cost before the order is placed.
Supplier invoices are matched to purchase orders by finance before payment.
Repeat purchases from a preferred supplier can use a standing order, reviewed every six months.
""",
    "policies/remote-work.md": """\
# Remote work policy

Staff may work remotely up to three days a week, as agreed with their manager.
Customer visits and depot days count as office days.
Equipment for home working is provided on request through the IT desk.
The laptop rules in the handbook apply at home just as in the office.
Team days are agreed by each team, so that everyone is in the office on the same day at least once a week.
Travel to the office on remote days is not claimable as an expense.
""",
    "reports/2026-09-28-incident.md": """\
# Incident report, 28 September 2026

Summary: order O-2207 arrived damaged at the customer's site after a forklift accident during loading.
The customer asked for a replacement, which shipped on 30 September at no charge under the returns policy.
Root cause: pallets were stacked above the marked height on the evening shift.
Fix: retrain the evening shift and add a height check to the loading list.
The customer was satisfied with the speed of the replacement and has not asked for a credit.
The depot manager will report on the height checks at the next monthly review.
""",
    "reports/2026-07-15-incident.md": """\
# Incident report, 15 July 2026

Summary: a delivery to a customer in Lyon arrived two days late because of a carrier strike.
Nothing was damaged, and the customer accepted a 5% credit on the next invoice.
Action: add a second carrier for the Lyon route so that one strike cannot stop deliveries.
The customer's buyer asked to be told earlier about any future delays, by phone rather than email.
Support added a delay notice template so that customers are warned on the day a delay is known.
""",
    "reports/2026-q2-summary.md": """\
# Second quarter summary, 2026

Shipped orders rose 6% on the first quarter, and cancellations fell slightly.
Retail grew fastest, wholesale was flat, and enterprise added two new accounts.
Average order value was a little under €1,000.
The main risks for the second half are depot capacity and packaging prices.
Support tickets fell by a tenth, mainly because of clearer delivery dates on confirmations.
Packaging costs rose faster than planned, and purchasing has started talks with a second supplier.
The depot handled the higher volume, but utilisation reached its peak level twice in June.
""",
    "reports/2026-q3-summary.md": """\
# Third quarter summary, 2026

Shipped orders rose again, helped by the new delivery slots in Porto and Madrid.
Two incidents were reported this quarter; one involved goods damaged during loading.
Open orders at the end of the quarter were higher than usual, because some customers asked us to hold them.
The depot move decision is expected in October.
Retail again grew fastest; wholesale picked up in September after a slow summer.
The new returns form cut the average time to process a return from five working days to three.
Finance reports that overdue invoices fell for the second quarter in a row.
""",
    "reports/2026-08-monthly.md": """\
# Monthly report, August 2026

Orders placed: slightly below July, as usual for the holiday period.
Support tickets: 41, of which 6 were about delivery times.
The new returns form handled every return this month without problems.
Depot utilisation stayed below 85% for the whole month, the lowest level this year.
Two customers asked to change their delivery days for the autumn; both requests were accepted.
No incidents were reported.
""",
    "reports/2026-09-monthly.md": """\
# Monthly report, September 2026

Orders placed: the highest month of the year so far.
Support tickets: 57; the incident of 28 September is reported separately.
Finance chased three overdue invoices, and two were paid by the end of the month.
Depot utilisation reached 89% in the last week of the month, close to the level where errors rise.
Sales signed one new enterprise account and two new retail accounts.
The depot move decision has been moved to the October management meeting.
""",
    "handbook/onboarding.md": """\
# Onboarding

Week one: meet your team, set up your laptop with the IT desk, and read the policies folder.
Week two: shadow a customer call and spend a day at the depot.
Ask your manager for access to the record store; most staff get read-only access.
The glossary explains the terms used in orders and reports.
Week three: take over a small set of customer accounts with support from a colleague.
Your manager will check in with you at the end of the first month to agree your goals for the year.
""",
    "handbook/glossary.md": """\
# Glossary

Open order: placed by the customer and not yet shipped or cancelled.
Shipped order: has left the depot; shipped orders count towards sales targets.
Cancelled order: will not ship, and does not count towards targets.
Segment: retail, wholesale or enterprise, set when the account is opened.
Per diem: a fixed daily allowance for meals and local transport on business trips.
Depot: the site where goods are stored, picked and loaded for delivery.
Hold: a customer's request to keep open orders in the depot until a date they choose.
Record store: the database of customers and orders used by sales, finance and support.
""",
    "handbook/contacts.md": """\
# Contacts

Travel desk: travel@halden.example, extension 210.
Finance portal questions: finance@halden.example, extension 230.
Depot team: depot@halden.example, extension 250.
IT desk: it@halden.example, extension 270.
Data protection officer: dpo@halden.example.
Customer support: support@halden.example, extension 220, open on working days from 8:00 to 18:00.
Sales operations: salesops@halden.example, extension 240.
Out of hours, urgent depot problems go to the duty manager on the number posted at the depot entrance.
""",
    "handbook/faq.md": """\
# Frequently asked questions

How do I find a customer's orders? Ask the record store for the orders table, filtered by customer.
How do I know whether an order is still open? Its status stays open until it ships or is cancelled.
Where are visit notes kept? In the notes folder, one file per visit, named by date.
Who approves expenses? Your line manager, for claims above €500.
How do I change a customer's delivery days? Ask support, who will check depot capacity first.
Where is the price list? On the intranet, published by finance; the previous list is kept for reference.
What counts towards sales targets? Shipped orders only, measured on the date they leave the depot.
""",
    "handbook/tools.md": """\
# Internal tools

The record store holds two tables, customers and orders, and is read-only for most staff.
The workspace holds notes, policies, reports and this handbook as plain text files.
Amounts in the record store are in euros, with two decimal places.
The finance portal handles expenses, invoices and purchase orders.
The intranet holds the price list, the list of preferred suppliers and the team calendars.
Access to each tool is requested through your manager and granted by the IT desk.
""",
}


def _shuffle(items: list, rng: random.Random) -> None:
    """Fisher-Yates shuffle using only rng.random(), so the order is platform-independent."""
    for i in range(len(items) - 1, 0, -1):
        j = int(rng.random() * (i + 1))
        items[i], items[j] = items[j], items[i]


def _amount(rng: random.Random) -> str:
    """A positive amount with two decimals, spread over four price bands (integer cents)."""
    bands = [(60, 300), (300, 1200), (1200, 3000), (3000, 6000)]
    lo, hi = bands[int(rng.random() * len(bands))]
    cents = lo * 100 + int(rng.random() * (hi - lo) * 100)
    return f"{cents // 100}.{cents % 100:02d}"


def _draw_orders(seed: int) -> list[tuple]:
    """Draw the 315 orders that are not C-104's, then add C-104's five canonical ones."""
    rng = random.Random(seed)
    canon_ids = {int(o[0][2:]) for o in CANON_ORDERS}
    named_ids = {int(o[2:]) for o in NAMED_ORDERS}
    pool = [n for n in range(1800, 2420) if n not in canon_ids | named_ids]
    _shuffle(pool, rng)
    ids = sorted(pool[: N_ORDERS - len(CANON_ORDERS) - len(NAMED_ORDERS)] + sorted(named_ids))

    statuses = (["open"] * (STATUS_COUNTS["open"] - 3)
                + ["cancelled"] * STATUS_COUNTS["cancelled"]
                + ["shipped"] * (STATUS_COUNTS["shipped"] - 2))
    _shuffle(statuses, rng)

    others = [c[0] for c in CUSTOMERS if c[0] != "C-104"]
    orders = []
    for n, status in zip(ids, statuses):
        customer = others[int(rng.random() * len(others))]
        day = FIRST_DAY + timedelta(days=int(rng.random() * N_DAYS))
        orders.append((f"O-{n}", customer, status, _amount(rng), "EUR", day.isoformat()))
    orders.extend(CANON_ORDERS)
    orders.sort(key=lambda o: o[0])
    return orders


def constraints_hold(orders: list[tuple]) -> list[str]:
    """The properties the ten tasks need. Returns the names of any that fail."""
    seg = {c[0]: c[3] for c in CUSTOMERS}
    city = {c[0]: c[2] for c in CUSTOMERS}
    by_id = {o[0]: o for o in orders}
    failed = []
    if sum(o[1] == "C-104" for o in orders) != 5:
        failed.append("C-104 has exactly its five canonical orders")
    if sum(o[1] == "C-122" and o[2] == "cancelled" for o in orders) < 2:
        failed.append("C-122 has at least two cancelled orders (T6)")
    for c in ("C-109", "C-126", "C-133"):
        if not any(o[1] == c and o[2] == "open" for o in orders):
            failed.append(f"{c} has an open order (T8)")
    oct_ent = [o for o in orders if o[2] == "open" and seg[o[1]] == "enterprise" and o[5].startswith("2026-10")]
    if len(oct_ent) < 2:
        failed.append("at least two open October orders from enterprise customers (T9)")
    porto = [c[0] for c in CUSTOMERS if city[c[0]] == "Porto"]
    totals = sorted((sum(int(o[3].replace(".", "")) for o in orders if o[1] == c and o[2] == "shipped"), c)
                    for c in porto)
    if totals[-1][0] == totals[-2][0] or totals[0][0] == 0:
        failed.append("Porto customers' shipped totals have a unique maximum and none is zero (T10)")
    if by_id["O-2207"][2] != "shipped":
        failed.append("O-2207, the damaged order, was shipped (T5)")
    if sum(o[2] == "open" for o in orders) > 50:
        failed.append("open orders fit in one 50-row query")
    return failed


def build_orders() -> tuple[int, list[tuple]]:
    """The first seed from FIRST_SEED upwards whose orders satisfy every task constraint."""
    seed = FIRST_SEED
    while True:
        orders = _draw_orders(seed)
        if not constraints_hold(orders):
            return seed, orders
        seed += 1


def write_store(path: Path, orders: list[tuple]) -> None:
    """Write the two tables. Amounts are TEXT, so '1250.00' stays exactly '1250.00'."""
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE customers (customer_id TEXT PRIMARY KEY, name TEXT, city TEXT, segment TEXT)")
    conn.execute("CREATE TABLE orders (order_id TEXT PRIMARY KEY, customer_id TEXT, status TEXT, "
                 "amount TEXT, currency TEXT, placed_on TEXT)")
    conn.executemany("INSERT INTO customers VALUES (?, ?, ?, ?)", CUSTOMERS)
    conn.executemany("INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?)", orders)
    conn.commit()
    conn.close()


def fingerprint(orders: list[tuple]) -> str:
    """A short hash of everything the agent can read: files and both tables."""
    payload = json.dumps({"files": FILES, "customers": CUSTOMERS, "orders": orders},
                         ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def seed(out: Path) -> dict:
    """Rebuild `out` from scratch and return a summary."""
    out = Path(out)
    if out.exists():
        shutil.rmtree(out)
    for rel, text in FILES.items():
        p = out / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    used_seed, orders = build_orders()
    write_store(out / STORE_NAME, orders)
    return {"out": str(out), "files": len(FILES), "customers": len(CUSTOMERS),
            "orders": len(orders), "seed": used_seed, "fingerprint": fingerprint(orders)}


def main() -> None:
    ap = argparse.ArgumentParser(description="Build the Halden Supply workspace and record store.")
    ap.add_argument("--out", default="agent_data", help="output folder (deleted and rebuilt)")
    args = ap.parse_args()
    s = seed(Path(args.out))
    print(f"wrote {s['files']} files and {STORE_NAME} ({s['customers']} customers, "
          f"{s['orders']} orders) to {s['out']}/")
    print(f"order seed used: {s['seed']}")
    print(f"fingerprint: {s['fingerprint']}")


if __name__ == "__main__":
    main()
