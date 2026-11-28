"""minigpt/econ/sensitivity.py — M12 Stage 2: which inputs move the hour's cost, and by how much.

  TORNADO_INPUTS     which inputs-file entry drives which field of HourInputs     (step 21)
  tornado            each input moved across its range, the others at base,
                     sorted by swing                                             step 21
  utilisation_sweep  economic and book cost per sold hour against u              step 20
  rate_sweep         capital cost per calendar hour against the cost of capital  step 16
  write_csv          any list of rows to a CSV file                              infrastructure

life_sweep (step 15) lives in hour.py and is exported here too.  Every table goes to
econ_out/*.csv so the numbers can be charted or re-used without re-running anything.

  python econ/sensitivity.py --out-dir econ_out
  python econ/sensitivity.py --r 0.13 --u 1.0 --out-dir econ_out/neocloud     # the tornado for a contract owner
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root
from econ.hour import HourInputs, cost_per_sold_hour, financed_capital_per_hour, facility_capital_per_gpu, \
    hour_inputs, it_capital_per_gpu, life_sweep  # noqa: E402
from econ.inputs import load_inputs  # noqa: E402

# inputs-file entry -> (HourInputs field, scale from the file's unit to the field's, label)
TORNADO_INPUTS = {
    "life_it_years":               ("life_it", 1, "IT useful life (years)"),
    "owner_utilisation":           ("u", 1, "utilisation"),
    "cost_of_capital_hyperscaler": ("r", 1, "cost of capital"),
    "rack_price":                  ("rack_price", 1, "rack price ($)"),
    "facility_per_mw_it":          ("facility_per_kw", 1 / 1000, "facility cost ($ per MW)"),
    "electricity_price":           ("electricity", 1, "electricity price ($ per kWh)"),
    "life_facility_years":         ("life_fac", 1, "facility life (years)"),
    "pue":                         ("pue", 1, "PUE"),
    "other_opex_per_kw_year":      ("other_per_kw_year", 1, "other operating cost ($ per kW-year)"),
}


def tornado(h: HourInputs, doc: dict) -> list[dict]:
    """Step 21.  For each input in TORNADO_INPUTS, the cost per sold hour with that input
    at the low and at the high end of its range in the inputs file, every other input at
    h.  The cheap end is whichever end gives the lower cost.  Sorted by swing, largest first."""
    base = cost_per_sold_hour(h)
    rows = []
    for name, (field, scale, label) in TORNADO_INPUTS.items():
        e = doc["inputs"][name]
        ends = [(e["low"], cost_per_sold_hour(dataclasses.replace(h, **{field: e["low"] * scale}))),
                (e["high"], cost_per_sold_hour(dataclasses.replace(h, **{field: e["high"] * scale})))]
        (cheap_x, cheap), (dear_x, dear) = sorted(ends, key=lambda t: t[1])
        rows.append(dict(input=label, cheap_end=cheap_x, dear_end=dear_x, cost_cheap=cheap, cost_dear=dear,
                         swing=dear - cheap, base=base))
    return sorted(rows, key=lambda r: -r["swing"])


def utilisation_sweep(h: HourInputs, us=(0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0)) -> list[dict]:
    """Step 20's table: cost per sold hour, economic (at h.r) and book (r = 0), against u."""
    return [dict(u=u, economic=cost_per_sold_hour(dataclasses.replace(h, u=u)),
                 book=cost_per_sold_hour(dataclasses.replace(h, u=u, r=0.0))) for u in us]


def rate_sweep(h: HourInputs, rates=(0.07, 0.08, 0.13, 0.15)) -> list[dict]:
    """Step 16's table: capital cost per calendar hour against the owner's cost of capital,
    and the cost per sold hour at h.u for the same owner."""
    k_it = it_capital_per_gpu(h.rack_price, h.gpus_per_rack)
    k_fac = facility_capital_per_gpu(h.facility_per_kw, h.kw_per_gpu)
    return [dict(r=r, capital_per_calendar_hour=financed_capital_per_hour(k_it, k_fac, r, h.life_it, h.life_fac)["total"],
                 cost_per_sold_hour=cost_per_sold_hour(dataclasses.replace(h, r=r))) for r in rates]


def write_csv(rows: list[dict], path: str) -> str:
    """Infrastructure: rows (dicts with the same keys) to a CSV file; returns the path."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return path


def _fmt(x: float) -> str:
    return f"{x:,.0f}" if abs(x) >= 1000 else f"{x:g}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", default=None)
    ap.add_argument("--out-dir", default="econ_out")
    ap.add_argument("--r", type=float, default=None)
    ap.add_argument("--u", type=float, default=None)
    a = ap.parse_args()
    doc = load_inputs(a.inputs)
    h = hour_inputs(doc, **{k: x for k, x in dict(r=a.r, u=a.u).items() if x is not None})
    rows = tornado(h, doc)
    for name, (field, scale, label) in TORNADO_INPUTS.items():
        e, x = doc["inputs"][name], getattr(h, field)
        if not e["low"] * scale <= x <= e["high"] * scale:
            print(f"note: {label} = {x:g} is outside its range in the inputs file; its row shows a move "
                  f"to the range, not around the base")
    print(f"== the tornado (step 21): base ${rows[0]['base']:.4f} per sold hour at r {h.r:g}, u {h.u:g}; "
          "each input across its range, the others at base")
    top = rows[0]["swing"]
    print(f"  {'input':38s} {'cheap end':>11s} {'dear end':>11s} {'cost cheap':>10s} {'cost dear':>10s} {'swing':>8s}")
    for r in rows:
        bar = "#" * max(1, round(40 * r["swing"] / top))
        print(f"  {r['input']:38s} {_fmt(r['cheap_end']):>11s} {_fmt(r['dear_end']):>11s} "
              f"${r['cost_cheap']:>9.4f} ${r['cost_dear']:>9.4f} ${r['swing']:>7.4f}  {bar}")
    print("== utilisation (step 20)")
    us = utilisation_sweep(h)
    print("  u        " + "".join(f"{r['u']:>9g}" for r in us))
    print("  economic " + "".join(f"{r['economic']:>9.4f}" for r in us))
    print("  book     " + "".join(f"{r['book']:>9.4f}" for r in us))
    print("== cost of capital (step 16)")
    rs = rate_sweep(h)
    for r in rs:
        print(f"  r {r['r']:5.0%}: capital ${r['capital_per_calendar_hour']:.4f} per calendar hour, "
              f"${r['cost_per_sold_hour']:.4f} per sold hour at u {h.u:g}")
    ls = life_sweep(h)
    files = [write_csv(rows, os.path.join(a.out_dir, "tornado.csv")),
             write_csv(us, os.path.join(a.out_dir, "utilisation_sweep.csv")),
             write_csv(rs, os.path.join(a.out_dir, "rate_sweep.csv")),
             write_csv(ls, os.path.join(a.out_dir, "life_sweep.csv"))]
    print("wrote " + ", ".join(files))
    if a.r is not None or a.u is not None:
        print("(the gate applies to the base case: run without --r and --u)")
        return
    ok = [r["input"] for r in rows[:2]] == ["IT useful life (years)", "utilisation"] and \
        {r["input"] for r in rows[4:]} >= {"PUE", "electricity price ($ per kWh)"}
    print(f"gate (the two largest swings are the IT useful life and utilisation; electricity and PUE in the bottom half): "
          f"{'PASS' if ok else 'FAIL'}")


if __name__ == "__main__":
    main()
