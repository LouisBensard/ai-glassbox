"""minigpt/econ/run_all.py — M12 Stage 5: every chapter number from the inputs file, to CSV.

  chapter_numbers  (step, quantity, value, unit) for every number the chapter's worked
                   examples print, computed by the Stage 1-4 functions
  trace            one GPU-hour followed through every file: the traced pass
  main             writes econ_out/chapter_numbers.csv and the Stage 2 sweeps; --trace prints the pass

Re-running after editing econ/inputs.json is the build's purpose: the CSV is the chapter
re-priced at the new inputs.  tests/test_econ_golden.py holds the chapter's printed values.

  python econ/run_all.py --out-dir econ_out
  python econ/run_all.py --trace
"""
from __future__ import annotations

import argparse
import dataclasses
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root
from econ import capital, demand, hour, margins, market, sensitivity, tokens  # noqa: E402
from econ.inputs import load_inputs  # noqa: E402


def _derived(doc: dict) -> dict:
    """Infrastructure: the shared intermediate results every part needs."""
    h = hour.hour_inputs(doc)
    x = hour._lines(h)
    d = demand.chapter_part1(doc)
    m = margins.chapter_parts5to7(doc, d["s26"]["usd"], d["decomposition"]["total"], d["c26"], d["tau"],
                                  x["k_it"] / (x["k_it"] + x["k_fac"]),
                                  (x["energy"] + x["other"]) / (x["cap_it"] + x["cap_fac"]))
    return dict(h=h, lines=x, demand=d, capital=capital.chapter_part4b(doc), margins=m)


def chapter_numbers(doc: dict) -> list[tuple]:
    """Every worked number of the chapter, as (step, quantity, value, unit)."""
    v = {k: e["value"] for k, e in doc["inputs"].items()}
    z = _derived(doc)
    h, d, c, m = z["h"], z["demand"], z["capital"], z["margins"]
    out = []
    add = lambda step, q, val, unit: out.append((step, q, val, unit))   # noqa: E731
    # Part 1
    add(1, "pretraining compute", d["pre"]["flops"], "FLOPs")
    add(1, "pretraining GPU-hours", d["pre"]["gpu_hours"], "GPU-h")
    add(1, "pretraining cost", d["pre"]["usd"] / 1e6, "$M")
    add(1, "pretraining run on Campus C", d["pre"]["run_days"], "days")
    add(2, "RL GPU-hours", d["rl"]["gpu_hours"], "GPU-h")
    add(2, "RL cost", d["rl"]["usd"] / 1e6, "$M")
    add(2, "RL generation share of hours", d["rl"]["gen_share_of_hours"], "share")
    add(3, "experimentation", d["exp"]["experimentation"] / 1e6, "$M")
    add(3, "final-run share of R&D compute", d["exp"]["final_share"], "share")
    add(4, "Lab K cost per million output-equivalent tokens", d["c26"], "$")
    add(4, "output-equivalent tokens per task, blend", d["tau"]["blend"], "tokens")
    add(4, "serving cost 2026", d["s26"]["usd"] / 1e6, "$M")
    add(4, "serving cost 2025", d["s25"]["usd"] / 1e6, "$M")
    dd = d["decomposition"]
    add(5, "compute bill", dd["total"] / 1e6, "$M")
    for k, s in dd["shares"].items():
        add(5, f"share: {k}", s, "share")
    add(5, "GPUs held all year", dd["gpus_held"], "GPUs")
    # Part 2
    cp = hour.campus_power(v["campus_racks"], v["gpus_per_rack"], v["kw_per_gpu"], v["pue"])
    add(6, "Campus C IT load", cp["p_it_mw"], "MW")
    add(6, "Campus C grid draw", cp["p_grid_mw"], "MW")
    q = v["gpus_per_rack"] * v["kw_per_gpu"] * 1000
    add(7, "water flow per rack", hour.coolant_flow(q, v["coolant_delta_t"], v["cp_water"], v["density_water"])["kg_per_s"], "kg/s")
    add(7, "air flow per rack", hour.coolant_flow(q, v["coolant_delta_t"], v["cp_air"], v["density_air"])["m3_per_s"], "m^3/s")
    add(9, "time to power", hour.time_to_power(v["months_building"], v["months_accelerators"],
                                               v["months_queue_to_agreement"]["PJM"],
                                               v["weeks_large_power_transformer"] * 7 / 30.44)["months"], "months")
    # Part 4A
    x = z["lines"]
    add(12, "IT capital per GPU", x["k_it"], "$")
    add(13, "facility capital per GPU", x["k_fac"], "$")
    add(14, "book capital per calendar hour", hour.financed_capital_per_hour(x["k_it"], x["k_fac"], 0, h.life_it, h.life_fac)["total"], "$")
    add(16, "economic capital per calendar hour", x["cap_it"] + x["cap_fac"], "$")
    add(18, "energy per busy hour", x["energy"], "$")
    add(19, "other operating cost per hour", x["other"], "$")
    add(20, "economic cost per sold hour", hour.cost_per_sold_hour(h), "$")
    add(20, "book cost per sold hour", hour.cost_per_sold_hour(dataclasses.replace(h, r=0.0)), "$")
    add(21, "capital share of the sold hour", hour.breakdown(h)["capital_share"], "share")
    add(21, "largest tornado swing (IT life)", sensitivity.tornado(h, doc)[0]["swing"], "$")
    add(21, "model per MW of IT per year", hour.per_mw_year(h)["total"] / 1e6, "$M")
    rent = v["labk_rent_per_gpu_hour"]
    for label, r in (("hyperscaler", v["cost_of_capital_hyperscaler"]), ("neocloud", v["cost_of_capital_neocloud"])):
        hh = dataclasses.replace(h, r=r, u=1.0)
        add(22, f"owner cost under contract, {label}", market.margin(rent, hh)["cost"], "$")
        add(22, f"implied life at $3.00, {label}", market.implied_life(rent, hh), "years")
    add(23, "tokens at the owner's cost", tokens.per_million(hour.cost_per_sold_hour(dataclasses.replace(h, u=1.0)),
                                                             v["serve_utilisation"], v["serve_tokens_per_s_per_gpu"]), "$/M")
    # Part 4B
    add(24, "first-year depreciation", c["first_year"]["depreciation"] / 1e6, "$M")
    for r in c["life_effect"]:
        add(25, f"operating profit at {r['life_it']}-year life", r["operating_profit"] / 1e6, "$M")
    add(25, "2026 cohort: depreciation difference 3 vs 6 years", c["cohort"]["difference"] / 1e9, "$B")
    add(26, "cash breakeven rent", c["breakeven"], "$")
    add(26, "coverage at $3.00", c["coverage"][rent]["all"], "x")
    add(26, "coverage at $1.20", c["coverage"][v["relet_rent"]]["all"], "x")
    add(27, "round-trip share", c["round_trip"]["share"], "share")
    # Parts 5-7
    add(28, "run-rate, method A", m["run_rate"]["method_a"] / 1e9, "$B")
    add(28, "run-rate, method B", m["run_rate"]["method_b"] / 1e9, "$B")
    for k, g in m["anthropic"].items():
        add(29, f"Anthropic H1 gross margin, {k}", g, "share")
    for k, g in m["labk"].items():
        add(29, f"Lab K gross margin, {k}", g, "share")
    add(30, "agentic-only subscriber margin", m["subscriber"]["agentic"]["margin"], "share")
    for L, r in m["requirement"].items():
        add(32, f"end customers must pay, {L}-year life", r["end_customers_must_pay"] / 1e9, "$B")
    add(32, "Cahn's rule", m["cahn"] / 1e9, "$B")
    add(37, "agent session, cached", m["tasks"]["session"]["usd"], "$")
    add(37, "agent session, uncached", m["tasks"]["session_uncached"]["usd"], "$")
    add(38, "Startup Q margin, Year A", m["year_a"]["margin"], "share")
    add(38, "Startup Q margin, Year B", m["year_b"]["margin"], "share")
    add(38, "heaviest tenth's share of cost", m["year_b_segments"]["heaviest_share_of_cost"], "share")
    add(39, "metered margin", m["metered"]["margin"], "share")
    add(39, "capped plan, heavy user pays", m["capped_heavy"], "$")
    return out


def trace(doc: dict) -> None:
    """The traced pass: one GPU-hour on Campus C, from the inputs file to a Startup Q margin."""
    def say(step: str, where: str, text: str) -> None:
        print(f"{step:>11s}  {where:16s} {text}")
    v = {k: e["value"] for k, e in doc["inputs"].items()}
    e = doc["inputs"]["rack_price"]
    say("", "inputs.py", f"load_inputs -> {len(doc['inputs'])} entries; rack_price {e['value']:,.0f} ({e['kind']}, "
        f"range {e['low']:,.0f}-{e['high']:,.0f}, checked {e['checked']})")
    h = hour.hour_inputs(doc)
    say("", "hour.py", f"hour_inputs -> rack {h.rack_price:,.0f}, {h.gpus_per_rack} GPUs, {h.kw_per_gpu} kW, facility "
        f"{h.facility_per_kw:,.0f}/kW, lives {h.life_it}/{h.life_fac}, r {h.r}, {h.electricity} $/kWh, PUE {h.pue}, "
        f"other {h.other_per_kw_year}/kW-yr, idle {h.idle_frac}, u {h.u}")
    k_it = hour.it_capital_per_gpu(h.rack_price, h.gpus_per_rack)
    k_fac = hour.facility_capital_per_gpu(h.facility_per_kw, h.kw_per_gpu)
    say("step 12", "hour.py", f"it_capital_per_gpu({h.rack_price:,.0f}, {h.gpus_per_rack}) = {k_it:,.2f}")
    say("step 13", "hour.py", f"facility_capital_per_gpu({h.facility_per_kw:,.0f}, {h.kw_per_gpu}) = {k_fac:,.2f}")
    c5, c14 = hour.capital_recovery_factor(h.r, h.life_it), hour.capital_recovery_factor(h.r, h.life_fac)
    cap = hour.financed_capital_per_hour(k_it, k_fac, h.r, h.life_it, h.life_fac)
    say("step 16", "hour.py", f"capital_recovery_factor -> {c5:.5f} (IT), {c14:.5f} (facility); financed_capital_per_hour -> "
        f"{cap['it']:.4f} + {cap['facility']:.4f} = {cap['total']:.4f} per calendar hour")
    e_it = hour.power_cost_per_hour(h.kw_per_gpu, h.electricity)
    e_all = hour.energy_cost_per_hour(e_it, h.pue)
    oth = hour.other_opex_per_hour(h.other_per_kw_year, h.kw_per_gpu)
    say("steps 17-19", "hour.py", f"power_cost_per_hour {e_it:.5f}; energy_cost_per_hour {e_all:.5f}; other_opex_per_hour {oth:.5f}")
    sold = hour.cost_per_sold_hour(h)
    say("step 20", "hour.py", f"cost_per_sold_hour = ({cap['total']:.4f} + {oth:.4f}) / {h.u} + {e_all:.4f} + {h.idle_frac} x "
        f"{e_all:.4f} x {1 - h.u:.1f} / {h.u} = {sold:.4f}")
    t = sensitivity.tornado(h, doc)
    say("step 21", "sensitivity.py", f"tornado -> {t[0]['input']} swings {t[0]['swing']:.4f}, {t[1]['input']} {t[1]['swing']:.4f}")
    owner = dataclasses.replace(h, u=1.0)
    rent = v["labk_rent_per_gpu_hour"]
    mg = market.margin(rent, owner)
    say("step 22", "market.py", f"under Lab K's contract (u = 1): margin({rent:.2f}) -> cost {mg['cost']:.4f}, margin "
        f"{mg['margin']:.4f} ({mg['share']:.1%}); implied_life -> {market.implied_life(rent, owner):.2f} years")
    cm = tokens.per_million(rent, v["serve_utilisation"], v["serve_tokens_per_s_per_gpu"])
    say("step 23", "tokens.py", f"per_million({rent:.2f}, {v['serve_utilisation']}, {v['serve_tokens_per_s_per_gpu']}) -> "
        f"bench/cost.py::dollars_per_million = {cm:.4f} per million")
    d = demand.chapter_part1(doc)
    say("steps 4-5", "demand.py", f"serving_cost {d['s26']['tokens']:.3g} tokens x {cm:.4f} / 1e6 = ${d['s26']['usd'] / 1e6:,.1f}M; "
        f"decompose -> serving {d['decomposition']['shares']['serving']:.1%} of ${d['decomposition']['total'] / 1e6:,.1f}M")
    m = _derived(doc)["margins"]
    say("step 29", "margins.py", f"gross_margins(Lab K) -> reported {m['labk']['reported']:.1%}, serving "
        f"{m['labk']['serving']:.1%}, all compute {m['labk']['all_compute']:.1%}")
    say("step 32", "margins.py", f"revenue_requirement (this hour's IT share and rho, 5-year life) -> end customers "
        f"${m['requirement'][5]['end_customers_must_pay'] / 1e9:.1f}B a year")
    say("steps 37-38", "margins.py", f"agent_task_cost -> ${m['tasks']['session']['usd']:.3f}; flat_plan_margin(Year B) -> "
        f"{m['year_b']['margin']:.1%}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", default=None)
    ap.add_argument("--out-dir", default="econ_out")
    ap.add_argument("--trace", action="store_true")
    a = ap.parse_args()
    doc = load_inputs(a.inputs)
    if a.trace:
        trace(doc)
        return
    rows = [dict(step=s, quantity=q, value=val, unit=u) for s, q, val, u in chapter_numbers(doc)]
    path = sensitivity.write_csv(rows, os.path.join(a.out_dir, "chapter_numbers.csv"))
    h = hour.hour_inputs(doc)
    for name, r in (("tornado", sensitivity.tornado(h, doc)), ("utilisation_sweep", sensitivity.utilisation_sweep(h)),
                    ("rate_sweep", sensitivity.rate_sweep(h)), ("life_sweep", hour.life_sweep(h))):
        sensitivity.write_csv(r, os.path.join(a.out_dir, name + ".csv"))
    steps = sorted({r["step"] for r in rows})
    print(f"{len(rows)} chapter numbers from {len(steps)} steps -> {path} (+ tornado, utilisation, rate and life sweeps)")
    for r in rows[:4] + rows[-3:]:
        print(f"  step {r['step']:>2}  {r['quantity']:50s} {r['value']:>16,.6g} {r['unit']}")


if __name__ == "__main__":
    main()
