"""minigpt/econ/explore_inputs.py — M12 Stage 0: look at the inputs before any model uses them.

The M12 build's dataset is econ/inputs.json: every number the chapter starts from, each
with a unit, a kind, a source and two dates. This script prints what is in it:

  1. size        entries by kind and by chapter part
  2. raw         three entries verbatim, one of each main kind
  3. ranges      every input with a range, sorted by how wide it is
  4. dates       how old each datable figure is; what goes stale first
  5. coverage    which chapter steps draw on the file
  6. checks      sums the disclosed figures must satisfy

  python econ/explore_inputs.py
  python econ/explore_inputs.py --today 2027-03-01      # what will be stale by then
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root
from econ.inputs import DATABLE, DEFAULT_PATH, load_inputs, stale_entries  # noqa: E402

STEPS_WITH_EXAMPLES = set(range(1, 40)) - {10, 33, 34, 35, 36}    # numbered prose sections carry no Example


def consistency_checks(doc: dict) -> list[tuple[str, float, float, bool]]:
    """(description, left, right, holds) for identities the disclosed figures obey."""
    v = {k: e["value"] for k, e in doc["inputs"].items()}
    a = v["anthropic_h1_2026"]
    mix = v["labk_task_mix_2026"]
    seg = v["startup_q"]["segments_year_b"]
    return [
        ("Anthropic H1: consumption + subscription = revenue ($M)",
         (a["consumption"] + a["subscription"]) / 1e6, a["revenue"] / 1e6, a["consumption"] + a["subscription"] == a["revenue"]),
        ("Anthropic H1: functional costs = revenue + operating loss of 693 ($M)",
         (a["cost_of_revenue"] + a["rd"] + a["sm"] + a["ga"]) / 1e6, (a["revenue"] + 693e6) / 1e6,
         abs(a["cost_of_revenue"] + a["rd"] + a["sm"] + a["ga"] - a["revenue"] - 693e6) < 1),
        ("Lab K task mix shares sum to 1", sum(t["share"] for t in mix), 1.0, abs(sum(t["share"] for t in mix) - 1) < 1e-12),
        ("Startup Q user segments sum to 1", sum(s for s, _ in seg), 1.0, abs(sum(s for s, _ in seg) - 1) < 1e-12),
        ("rack draw 72 x kW per GPU vs NVIDIA's ~120 kW rating (kW)",
         v["gpus_per_rack"] * v["kw_per_gpu"], 120.0, 120 <= v["gpus_per_rack"] * v["kw_per_gpu"] <= 140),
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", default=DEFAULT_PATH)
    ap.add_argument("--today", default=None, help="YYYY-MM-DD (default: the real date)")
    a = ap.parse_args()
    doc = load_inputs(a.inputs)
    today = dt.date.fromisoformat(a.today) if a.today else dt.date.today()
    ins = doc["inputs"]

    print("== 1. size")
    print(f"  {len(ins)} entries, {os.path.getsize(a.inputs):,} bytes on disk; file as of {doc['as_of']}")
    kinds = Counter(e["kind"] for e in ins.values())
    print("  by kind:    " + "  ".join(f"{k} {n}" for k, n in kinds.most_common()))
    secs = Counter(e["section"] for e in ins.values())
    print("  by section: " + "  ".join(f"{k} {n}" for k, n in secs.items()))
    print(f"  declared (the running example's own choices, [ESTIMATE] in the chapter): {kinds['declared'] / len(ins):.0%}")

    print("== 2. three raw entries, verbatim")
    for name in ("rack_price", "anthropic_h1_2026", "gb200_prices"):
        print(f"  {name}: {json.dumps(ins[name])}")

    print("== 3. inputs with a range, widest first (high / low)")
    ranged = [(n, e) for n, e in ins.items() if "low" in e]
    ranged.sort(key=lambda t: -(t[1]["high"] / t[1]["low"]))
    print(f"  {'input':30s} {'low':>12s} {'base':>12s} {'high':>12s}  high/low  unit")
    for n, e in ranged:
        print(f"  {n:30s} {e['low']:>12,.4g} {e['value']:>12,.4g} {e['high']:>12,.4g}  {e['high'] / e['low']:8.2f}  {e['unit']}")

    print(f"== 4. dates (today {today}; stale after {doc['stale_after_days']} days for kinds {sorted(DATABLE)})")
    datable = [(n, e) for n, e in ins.items() if e["kind"] in DATABLE]
    ages = sorted(((today - dt.date.fromisoformat(e["checked"])).days, n, e["as_of"]) for n, e in datable)
    print(f"  {len(datable)} datable entries; checked {ages[0][0]} to {ages[-1][0]} days ago")
    print(f"  oldest-checked: " + ", ".join(f"{n} ({d} d, describes {asof})" for d, n, asof in ages[-3:][::-1]))
    st = stale_entries(doc, today)
    print(f"  stale now: {len(st)}" + ("" if not st else " -> re-check: " + ", ".join(f"{n} ({d} d)" for n, d in st)))

    print("== 5. coverage of the chapter's worked steps")
    used = set()
    for e in ins.values():
        used.update(e["step"])
    missing = sorted(STEPS_WITH_EXAMPLES - used)
    print(f"  steps drawing on the file: {len(used & STEPS_WITH_EXAMPLES)} of {len(STEPS_WITH_EXAMPLES)}"
          + (f"; none for steps {missing}" if missing else ""))

    print("== 6. identities the figures must satisfy")
    ok = True
    for desc, left, right, holds in consistency_checks(doc):
        ok &= holds
        print(f"  {'ok ' if holds else 'BAD'}  {desc}: {left:,.6g} vs {right:,.6g}")
    print(f"gate (schema valid, every range contains its value, identities hold): {'PASS' if ok else 'FAIL'}")


if __name__ == "__main__":
    main()
