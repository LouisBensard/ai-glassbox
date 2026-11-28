"""minigpt/econ/market.py — M12 Stage 3: the hour's cost against the prices charged (chapter step 22).

  margin        price minus the owner's economic cost, in dollars and as a share of the price
  implied_life  L*: the IT life at which a price exactly covers the owner's economic cost
  rent_or_own   the renter's own cost of supplying the hour, against the rent

The owner's cost is hour.py's cost_per_sold_hour, so every input of steps 12-20 can be
changed here: exercise 1 prices an H100 instance by overriding the rack and power inputs.

  python econ/market.py
  python econ/market.py --rack-price <server $> --gpus-per-rack 8 --kw-per-gpu <kW> --rent <$/h> --on-demand <$/h>
"""
from __future__ import annotations

import argparse
import dataclasses
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root
from econ.hour import HourInputs, cost_per_sold_hour, hour_inputs  # noqa: E402
from econ.inputs import load_inputs  # noqa: E402


def margin(price: float, h: HourInputs) -> dict:
    """Step 22.  What a price leaves the owner after its economic cost at h's r, u and lives."""
    cost = cost_per_sold_hour(h)
    return dict(price=price, cost=cost, margin=price - cost, share=(price - cost) / price)


def implied_life(price: float, h: HourInputs, lo: float = 0.5, hi: float = 50.0, tol: float = 1e-9) -> float | None:
    """Step 22.  Solve cost_per_sold_hour(h with life_it = L) = price for L by bisection.
    Cost falls as L rises, so the root is unique; None if even a life of `hi` years
    cannot bring the cost down to the price."""
    if cost_per_sold_hour(dataclasses.replace(h, life_it=hi)) > price:
        return None
    if cost_per_sold_hour(dataclasses.replace(h, life_it=lo)) < price:
        return lo
    while hi - lo > tol:
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if cost_per_sold_hour(dataclasses.replace(h, life_it=mid)) > price else (lo, mid)
    return (lo + hi) / 2


def rent_or_own(rent: float, h_renter: HourInputs) -> dict:
    """Step 22.  Own if the renter's own cost of the hour (its cost of capital, the share of
    owned hours it could keep busy, the life it believes) is below the rent."""
    own = cost_per_sold_hour(h_renter)
    return dict(rent=rent, own_cost=own, saving_if_owned=rent - own, own=own < rent)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", default=None)
    ap.add_argument("--rent", type=float, default=None, help="the contract price to test (default: Lab K's $3.00)")
    ap.add_argument("--on-demand", type=float, default=None, help="an on-demand price (default: CoreWeave's GB200 list)")
    for f in ("rack_price", "gpus_per_rack", "kw_per_gpu", "facility_per_kw", "life_it", "electricity"):
        ap.add_argument("--" + f.replace("_", "-"), type=float, default=None)
    a = ap.parse_args()
    doc = load_inputs(a.inputs)
    v = {k: e["value"] for k, e in doc["inputs"].items()}
    over = {f: getattr(a, f) for f in ("rack_price", "gpus_per_rack", "kw_per_gpu", "facility_per_kw", "life_it",
                                       "electricity") if getattr(a, f) is not None}
    if "gpus_per_rack" in over:
        over["gpus_per_rack"] = int(over["gpus_per_rack"])
    base = hour_inputs(doc, **over)
    rent = a.rent if a.rent is not None else v["labk_rent_per_gpu_hour"]
    r_h, r_n, r_lab = v["cost_of_capital_hyperscaler"], v["cost_of_capital_neocloud"], v["cost_of_capital_lab"]

    print("== step 22: prices on offer for the hour" + (" (overridden hardware)" if over else ""))
    for name, p in v["gb200_prices"].items():
        print(f"  ${p:>7.3f}  {name}")
    print(f"== the owner's economic cost under a contract (u = 1, IT life {base.life_it:g} y), against ${rent:.2f}")
    for label, r in (("hyperscaler", r_h), ("neocloud", r_n)):
        m = margin(rent, dataclasses.replace(base, r=r, u=1.0))
        L = implied_life(rent, dataclasses.replace(base, r=r, u=1.0))
        print(f"  {label:11s} {r:4.0%}: cost ${m['cost']:.4f}  margin ${m['margin']:.4f} ({m['share']:.1%})  "
              f"implied life L* = {'none' if L is None else f'{L:.2f} y'}")
    od = dataclasses.replace(base, r=r_n, u=0.6)
    od_price = a.on_demand if a.on_demand is not None else v["gb200_prices"]["CoreWeave on-demand list"]
    print(f"  on-demand at u = 0.6, {r_n:.0%}: cost ${cost_per_sold_hour(od):.4f}; margin against ${od_price:.2f} "
          f"${od_price - cost_per_sold_hour(od):.2f}")
    print(f"== rent or own, for Lab K at {r_lab:.0%} with every hour busy")
    for L in (base.life_it, 3):
        x = rent_or_own(rent, dataclasses.replace(base, r=r_lab, u=1.0, life_it=L))
        print(f"  IT life {L:g} y: own ${x['own_cost']:.4f} against rent ${rent:.2f} -> "
              f"{'own' if x['own'] else 'rent'} (saving if owned ${x['saving_if_owned']:+.2f})")


if __name__ == "__main__":
    main()
