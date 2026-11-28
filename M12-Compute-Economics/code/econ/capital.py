"""minigpt/econ/capital.py — M12 Stage 4: the capital stack (chapter steps 24-27).

  first_year_statements  one campus's first year in the three statements              step 24
  life_effect            reported operating profit under several IT lives              step 25
  cohort_effect          a spending cohort's annual depreciation at two lives          step 25
  debt_service_per_hour  a loan's equal annual payment, per GPU-hour                   step 26
  coverage               (rent - cash running cost) / debt service per hour            step 26
  round_trip             of each dollar of rent, the part that returns to the vendor   step 27

  python econ/capital.py
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root
from econ.hour import (HOURS_PER_YEAR, capital_recovery_factor, energy_cost_per_hour, hour_inputs,  # noqa: E402
                       other_opex_per_hour, power_cost_per_hour, straight_line)
from econ.inputs import load_inputs  # noqa: E402


def first_year_statements(capex_it: float, capex_fac: float, life_it: float, life_fac: float) -> dict:
    """Step 24.  Cash flow shows the whole purchase; the income statement only the first
    year's straight-line depreciation; the balance sheet carries the rest."""
    dep_it, dep_fac = straight_line(capex_it, life_it), straight_line(capex_fac, life_fac)
    capex = capex_it + capex_fac
    return dict(capex=capex, depreciation=dep_it + dep_fac, dep_it=dep_it, dep_fac=dep_fac,
                carried=capex - dep_it - dep_fac)


def life_effect(revenue: float, cash_costs: float, capex_it: float, dep_fac: float, lives=(3, 5, 6)) -> list[dict]:
    """Step 25.  operating profit(L) = EBITDA - K_IT / L - D_fac, for each IT life."""
    ebitda = revenue - cash_costs
    return [dict(life_it=L, ebitda=ebitda, dep_it=capex_it / L, dep_fac=dep_fac,
                 operating_profit=ebitda - capex_it / L - dep_fac) for L in lives]


def cohort_effect(K: float, short: float, long: float) -> dict:
    """Step 25.  Delta D = K (1/L_short - 1/L_long) per year."""
    a, b = K / short, K / long
    return dict(dep_short=a, dep_long=b, difference=a - b)


def debt_service_per_hour(debt: float, rate: float, term_years: float, n_gpus: int) -> dict:
    """Step 26.  The loan's equal annual payment, CRF(r_d, T_d) x debt, per GPU-hour."""
    annual = capital_recovery_factor(rate, term_years) * debt
    return dict(crf=capital_recovery_factor(rate, term_years), annual=annual, per_hour=annual / (HOURS_PER_YEAR * n_gpus))


def coverage(rent: float, cash_running_cost: float, service_per_hour: float) -> float:
    """Step 26.  How many times the cash an hour earns covers its debt payments; < 1 cannot be met."""
    return (rent - cash_running_cost) / service_per_hour


def round_trip(vendor_share: float, k_it: float, rent: float, term_years: float) -> dict:
    """Step 27.  (s_V K_IT) / (rent x 8,760 x T_c): the vendor's revenue per dollar of rent."""
    collected = rent * HOURS_PER_YEAR * term_years
    return dict(vendor_per_gpu=vendor_share * k_it, collected_per_gpu=collected, share=vendor_share * k_it / collected)


def chapter_part4b(doc: dict) -> dict:
    """Infrastructure: steps 24-27 evaluated at the inputs file's values (Campus C)."""
    v = {k: e["value"] for k, e in doc["inputs"].items()}
    h = hour_inputs(doc)
    n = v["campus_racks"] * v["gpus_per_rack"]
    capex_it = v["rack_price"] * v["campus_racks"]
    capex_fac = v["facility_per_mw_it"] * n * v["kw_per_gpu"] / 1000
    fy = first_year_statements(capex_it, capex_fac, h.life_it, h.life_fac)
    rent = v["labk_rent_per_gpu_hour"]
    energy = energy_cost_per_hour(power_cost_per_hour(h.kw_per_gpu, h.electricity), h.pue)
    other = other_opex_per_hour(h.other_per_kw_year, h.kw_per_gpu)
    revenue = rent * HOURS_PER_YEAR * n
    le = life_effect(revenue, (energy + other) * HOURS_PER_YEAR * n, capex_it, fy["dep_fac"])
    co = cohort_effect(v["server_cohort_2026"], 3, 6)
    spv, gl = v["spv_facility_debt"], v["gpu_loan"]
    fac_s = debt_service_per_hour(spv["debt_share"] * capex_fac, spv["rate"], spv["term_years"], n)
    gpu_s = debt_service_per_hour(gl["debt_share"] * capex_it, gl["rate"], gl["term_years"], n)
    run = energy + other
    fixed = fac_s["per_hour"] + gpu_s["per_hour"]
    cov = {p: dict(all=coverage(p, run, fixed), gpu_only=coverage(p, run, gpu_s["per_hour"])) for p in (rent, v["relet_rent"])}
    k_it = v["rack_price"] / v["gpus_per_rack"]
    rt = round_trip(v["vendor_share_of_rack"], k_it, rent, v["contract_term_years"])
    inv = v["vendor_investment_in_labk"]
    nv_year = 4 * v["nvidia_dc_revenue_quarter"]
    eq = v["nvidia_equity_investments_h1"] * rt["share"]
    amz = v["amazon_anthropic"]
    return dict(first_year=fy, revenue=revenue, energy_year=energy * HOURS_PER_YEAR * n, other_year=other * HOURS_PER_YEAR * n,
                life_effect=le, cohort=co, facility_debt=fac_s, gpu_debt=gpu_s, running=run, fixed=fixed,
                breakeven=fixed + run, coverage=cov, round_trip=rt,
                capex_share_of_collected=(k_it + v["facility_per_mw_it"] * v["kw_per_gpu"] / 1000) / rt["collected_per_gpu"],
                returned=inv * rt["share"], returned_gp=inv * rt["share"] * v["vendor_gross_margin"],
                returned_of_vendor_year=inv * rt["share"] / nv_year, vendor_year=nv_year,
                equity_returned=eq, equity_returned_share=eq / nv_year,
                cloud_upper_bound=amz["investment_up_to"] / amz["anthropic_commitment_min"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", default=None)
    a = ap.parse_args()
    x = chapter_part4b(load_inputs(a.inputs))
    fy = x["first_year"]
    print("== step 24: Campus C's first year")
    print(f"  cash flow: capex ${fy['capex'] / 1e9:.3f}B;  income statement: depreciation ${fy['depreciation'] / 1e6:,.1f}M "
          f"(IT ${fy['dep_it'] / 1e6:,.1f}M, facility ${fy['dep_fac'] / 1e6:,.1f}M);  balance sheet: ${fy['carried'] / 1e9:.3f}B carried")
    print("== step 25: reported operating profit against the IT life")
    print(f"  revenue ${x['revenue'] / 1e9:.3f}B - energy ${x['energy_year'] / 1e6:,.1f}M - other ${x['other_year'] / 1e6:,.1f}M "
          f"= EBITDA ${x['life_effect'][0]['ebitda'] / 1e9:.3f}B")
    for r in x["life_effect"]:
        print(f"  {r['life_it']} y: IT ${r['dep_it'] / 1e6:,.1f}M + facility ${r['dep_fac'] / 1e6:,.1f}M -> operating profit "
              f"${r['operating_profit'] / 1e6:,.1f}M")
    c = x["cohort"]
    print(f"  the 2026 server cohort: 3 y ${c['dep_short'] / 1e9:.1f}B a year, 6 y ${c['dep_long'] / 1e9:.1f}B: "
          f"${c['difference'] / 1e9:.1f}B a year of reported profit")
    f, g = x["facility_debt"], x["gpu_debt"]
    print("== step 26: debt")
    print(f"  facility SPV: CRF {f['crf']:.5f}, ${f['annual'] / 1e6:,.1f}M a year = ${f['per_hour']:.4f}/h;  "
          f"GPU loan: CRF {g['crf']:.5f}, ${g['annual'] / 1e6:,.1f}M a year = ${g['per_hour']:.4f}/h")
    print(f"  fixed ${x['fixed']:.4f}/h + running ${x['running']:.4f}/h -> cash breakeven rent ${x['breakeven']:.4f}")
    for p, cv in x["coverage"].items():
        print(f"  at ${p:.2f}: coverage {cv['all']:.2f} (GPU loan alone {cv['gpu_only']:.2f})")
    rt = x["round_trip"]
    print("== step 27: the vendor loop")
    print(f"  vendor ${rt['vendor_per_gpu']:,.0f} of ${rt['collected_per_gpu']:,.0f} collected per GPU "
          f"(capex {x['capex_share_of_collected']:.1%} of it): round-trip share {rt['share']:.4f}")
    print(f"  $10B in -> ${x['returned'] / 1e9:.3f}B revenue, ${x['returned_gp'] / 1e9:.2f}B gross profit, "
          f"{x['returned_of_vendor_year']:.1%} of a ${x['vendor_year'] / 1e9:.0f}B year")
    print(f"  its H1 equity investments at the same share: ${x['equity_returned'] / 1e9:.1f}B, {x['equity_returned_share']:.1%}; "
          f"a cloud's upper bound: {x['cloud_upper_bound']:.0%}")


if __name__ == "__main__":
    main()
