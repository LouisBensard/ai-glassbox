"""minigpt/econ/tokens.py — M12 Stage 3: from an hour to a million tokens (chapter step 23).

  per_million   cost per million output-equivalent tokens from an hourly cost, the renter's
                utilisation and throughput.  The division is M5's: this calls
                bench/cost.py::dollars_per_million rather than restating it.

  python econ/tokens.py                       # step 23's three rows
  python econ/tokens.py --c-hour 2.90         # any hourly cost, e.g. M5's H100 rental
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root
from bench.cost import dollars_per_million  # noqa: E402
from econ.inputs import load_inputs  # noqa: E402


def per_million(c_hour: float, utilisation: float, tokens_per_s: float) -> float:
    """Step 23 (M5 step 36): ($/hour / 3600) / (u x tokens per second) x 10^6."""
    return dollars_per_million(c_hour, utilisation, tokens_per_s)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", default=None)
    ap.add_argument("--c-hour", type=float, action="append", default=None, help="hourly cost; repeatable")
    a = ap.parse_args()
    v = {k: e["value"] for k, e in load_inputs(a.inputs)["inputs"].items()}
    u, tps = v["serve_utilisation"], v["serve_tokens_per_s_per_gpu"]
    from econ.hour import cost_per_sold_hour, hour_inputs
    rows = [(c, f"${c:.4f} an hour") for c in a.c_hour] if a.c_hour else [
        (cost_per_sold_hour(hour_inputs(u=1.0)), "a hyperscaler's own economic cost, every hour sold"),
        (v["labk_rent_per_gpu_hour"], "Lab K's contract rent"),
        (v["gb200_prices"]["CoreWeave on-demand list"], "an on-demand list price")]
    print(f"== step 23: Lab K's flagship at u_lab = {u}, {tps:,} output tokens/s per GPU")
    for c, label in rows:
        print(f"  {label:52s} ${c:>8.4f}/h -> ${per_million(c, u, tps):.4f} per million output-equivalent tokens")
    print(f"  a frontier model's list price: ${v['token_prices']['output']:.2f} per million output tokens")


if __name__ == "__main__":
    main()
