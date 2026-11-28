"""minigpt/econ/hour.py — M12 Stage 1: the campus and the cost of one accelerator-hour.

Part 2 (what the campus needs):
  campus_power              P_IT = racks x GPUs x kW; P_grid = PUE x P_IT; energy bound    step 6
  coolant_flow              m = Q / (c_p dT): the flow that carries a rack's heat away      step 7
  time_to_power             max(building, accelerators, queue + grid build)                  step 9

Part 4A (the walk, one line per step):
  it_capital_per_gpu        K_IT = rack price / GPUs per rack                                step 12
  facility_capital_per_gpu  K_fac = cost per kW of IT x kW per GPU                           step 13
  straight_line             K / L per year                                                   step 14
  life_sweep                the IT book cost at several useful lives                         step 15
  capital_recovery_factor   CRF(r, L) = r / (1 - (1 + r)^-L)                                 step 16
  financed_capital_per_hour (K_IT CRF(r, L_IT) + K_fac CRF(r, L_fac)) / 8,760                 step 16
  power_cost_per_hour       kW x $/kWh                                                       step 17
  energy_cost_per_hour      PUE x the IT energy                                              step 18
  other_opex_per_hour       $ per kW-year x kW / 8,760                                       step 19
  cost_per_sold_hour        (capital + other) / u + energy + idle energy (1 - u) / u         step 20
  breakdown                 the sold hour by line, with shares                               step 21
  per_mw_year               the same model per MW of IT per year, for Epoch AI's figure      step 21

Every function takes plain numbers; HourInputs (below) is just the record that carries
step 12-20's inputs together, read from econ/inputs.json.

  python econ/hour.py                  # Campus C, steps 6-21, every worked number
  python econ/hour.py --r 0.13 --u 1   # the same hour for a neocloud on a contract
"""
from __future__ import annotations

import argparse
import dataclasses
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root
from econ.inputs import load_inputs  # noqa: E402

HOURS_PER_YEAR = 8760


# ----------------------------------------------------------------- Part 2
def campus_power(n_racks: int, gpus_per_rack: int, kw_per_gpu: float, pue: float) -> dict:
    """Step 6.  IT load and grid draw in MW, the overhead's share of the grid draw,
    and the most energy the campus can use in a year (MWh), reached only at full load."""
    p_it = n_racks * gpus_per_rack * kw_per_gpu / 1000
    p_grid = pue * p_it
    return dict(gpus=n_racks * gpus_per_rack, p_it_mw=p_it, p_grid_mw=p_grid,
                overhead_share=(pue - 1) / pue, e_year_max_mwh=p_grid * HOURS_PER_YEAR)


def coolant_flow(q_watts: float, delta_t_k: float, cp: float, density: float) -> dict:
    """Step 7.  Q = m c_p dT solved for the mass flow m (kg/s), and the volume flow (m^3/s)."""
    m = q_watts / (cp * delta_t_k)
    return dict(kg_per_s=m, m3_per_s=m / density)


def time_to_power(building: float, accelerators: float, queue_to_agreement: float, grid_build: float) -> dict:
    """Step 9.  The site opens when its longest path finishes.  The grid path is serial:
    the queue to an interconnection agreement, then the substation and its equipment."""
    paths = dict(building=building, accelerators=accelerators, grid=queue_to_agreement + grid_build)
    binding = max(paths, key=paths.get)
    return dict(paths=paths, months=paths[binding], binding=binding)


# ----------------------------------------------------------------- Part 4A
@dataclasses.dataclass(frozen=True)
class HourInputs:
    """The inputs of steps 12-20 for one GPU (infrastructure: a record, no arithmetic)."""
    rack_price: float            # USD per rack, all-in (step 12)
    gpus_per_rack: int           # 72
    kw_per_gpu: float            # kW including the rack share (step 6)
    facility_per_kw: float       # USD per kW of IT load (step 13)
    life_it: float               # years (step 14)
    life_fac: float              # years
    r: float                     # cost of capital per year (step 16); 0 gives the book cost
    electricity: float           # USD per kWh (step 17)
    pue: float                   # (step 18)
    other_per_kw_year: float     # USD per kW-year (step 19)
    idle_frac: float             # idle draw / working draw (step 20)
    u: float                     # owner's utilisation: share of hours sold (step 20)


def hour_inputs(doc: dict | None = None, **overrides) -> HourInputs:
    """HourInputs at the chapter's base case (Campus C, a hyperscaler at 8%, u = 0.8),
    read from the inputs file; keyword overrides replace single fields."""
    v = {k: e["value"] for k, e in (doc or load_inputs())["inputs"].items()}
    h = HourInputs(rack_price=v["rack_price"], gpus_per_rack=v["gpus_per_rack"], kw_per_gpu=v["kw_per_gpu"],
                   facility_per_kw=v["facility_per_mw_it"] / 1000, life_it=v["life_it_years"],
                   life_fac=v["life_facility_years"], r=v["cost_of_capital_hyperscaler"],
                   electricity=v["electricity_price"], pue=v["pue"], other_per_kw_year=v["other_opex_per_kw_year"],
                   idle_frac=v["idle_draw_fraction"], u=v["owner_utilisation"])
    return dataclasses.replace(h, **overrides)


def it_capital_per_gpu(rack_price: float, gpus_per_rack: int) -> float:
    """Step 12.  The GPU's share of everything bought with the rack."""
    return rack_price / gpus_per_rack


def facility_capital_per_gpu(facility_per_kw: float, kw_per_gpu: float) -> float:
    """Step 13.  The plant is sized by power, so its cost per GPU is kW times cost per kW."""
    return facility_per_kw * kw_per_gpu


def straight_line(capital: float, life_years: float) -> float:
    """Step 14.  The same depreciation charge every year: K / L."""
    return capital / life_years


def life_sweep(h: HourInputs, lives=(3, 4, 5, 6, 7), n_gpus: int = 72_000) -> list[dict]:
    """Step 15.  The IT book cost per calendar hour at several useful lives, with the
    facility's fixed, and the campus's annual IT depreciation charge."""
    k_it = it_capital_per_gpu(h.rack_price, h.gpus_per_rack)
    fac = straight_line(facility_capital_per_gpu(h.facility_per_kw, h.kw_per_gpu), h.life_fac) / HOURS_PER_YEAR
    rows = []
    for L in lives:
        it = straight_line(k_it, L) / HOURS_PER_YEAR
        rows.append(dict(life_it=L, it_per_hour=it, with_facility=it + fac, campus_it_charge=straight_line(k_it, L) * n_gpus))
    return rows


def capital_recovery_factor(r: float, life_years: float) -> float:
    """Step 16.  The share of a purchase price to charge each year so that equal payments
    over L years repay it and pay the cost of money at rate r.  At r = 0 it is 1 / L."""
    return 1 / life_years if r == 0 else r / (1 - (1 + r) ** -life_years)


def financed_capital_per_hour(k_it: float, k_fac: float, r: float, life_it: float, life_fac: float) -> dict:
    """Step 16 (and step 14 at r = 0).  Capital cost per calendar hour, IT and facility."""
    it = k_it * capital_recovery_factor(r, life_it) / HOURS_PER_YEAR
    fac = k_fac * capital_recovery_factor(r, life_fac) / HOURS_PER_YEAR
    return dict(it=it, facility=fac, total=it + fac)


def power_cost_per_hour(kw: float, usd_per_kwh: float) -> float:
    """Step 17.  The IT equipment's electricity for one busy hour."""
    return kw * usd_per_kwh


def energy_cost_per_hour(it_energy: float, pue: float) -> float:
    """Step 18.  The energy the owner pays for: IT energy times PUE."""
    return pue * it_energy


def other_opex_per_hour(other_per_kw_year: float, kw: float) -> float:
    """Step 19.  Staff, repairs, insurance and tax, paid every hour, busy or idle."""
    return other_per_kw_year * kw / HOURS_PER_YEAR


def _lines(h: HourInputs) -> dict:
    """Infrastructure: steps 12-19 evaluated for h, before utilisation."""
    k_it = it_capital_per_gpu(h.rack_price, h.gpus_per_rack)
    k_fac = facility_capital_per_gpu(h.facility_per_kw, h.kw_per_gpu)
    cap = financed_capital_per_hour(k_it, k_fac, h.r, h.life_it, h.life_fac)
    energy = energy_cost_per_hour(power_cost_per_hour(h.kw_per_gpu, h.electricity), h.pue)
    return dict(k_it=k_it, k_fac=k_fac, cap_it=cap["it"], cap_fac=cap["facility"],
                other=other_opex_per_hour(h.other_per_kw_year, h.kw_per_gpu), energy=energy)


def cost_per_sold_hour(h: HourInputs) -> float:
    """Step 20.  Capital and other operating costs accrue every calendar hour and are
    divided by the share sold; energy is paid in full for a busy hour and at the idle
    fraction for each idle hour, (1 - u) / u of them per hour sold."""
    x = _lines(h)
    return (x["cap_it"] + x["cap_fac"] + x["other"]) / h.u + x["energy"] + h.idle_frac * x["energy"] * (1 - h.u) / h.u


def breakdown(h: HourInputs) -> dict:
    """Step 21.  The sold hour split into its lines, with each line's share."""
    x = _lines(h)
    lines = {"IT capital": x["cap_it"] / h.u, "facility capital": x["cap_fac"] / h.u, "other operating": x["other"] / h.u,
             "energy, busy": x["energy"], "energy, idle share": h.idle_frac * x["energy"] * (1 - h.u) / h.u}
    total = sum(lines.values())
    return dict(lines=lines, total=total, shares={k: v / total for k, v in lines.items()},
                capital_share=(lines["IT capital"] + lines["facility capital"]) / total,
                energy_share=(lines["energy, busy"] + lines["energy, idle share"]) / total)


def per_mw_year(h: HourInputs) -> dict:
    """Step 21's cross-check: the model per MW of IT load per year, on Epoch AI's basis
    (straight-line capital, energy at full draw, no financing)."""
    gpus_per_mw = 1000 / h.kw_per_gpu
    x = _lines(dataclasses.replace(h, r=0.0))
    cap = (x["cap_it"] + x["cap_fac"]) * HOURS_PER_YEAR * gpus_per_mw
    energy = x["energy"] * HOURS_PER_YEAR * gpus_per_mw
    other = x["other"] * HOURS_PER_YEAR * gpus_per_mw
    return dict(capital=cap, energy=energy, other=other, total=cap + energy + other)


# ----------------------------------------------------------------- the walk, printed
def report(doc: dict, h: HourInputs) -> None:
    v = {k: e["value"] for k, e in doc["inputs"].items()}
    print("== Part 2: Campus C")
    c = campus_power(v["campus_racks"], v["gpus_per_rack"], v["kw_per_gpu"], v["pue"])
    print(f"  step 6: {c['gpus']:,} GPUs; P_IT {c['p_it_mw']:.1f} MW; P_grid {c['p_grid_mw']:.2f} MW "
          f"(overhead {c['overhead_share']:.1%}); energy <= {c['e_year_max_mwh']:,.0f} MWh = {c['e_year_max_mwh'] / 1e6:.2f} TWh a year")
    q = v["gpus_per_rack"] * v["kw_per_gpu"] * 1000
    w = coolant_flow(q, v["coolant_delta_t"], v["cp_water"], v["density_water"])
    a = coolant_flow(q, v["coolant_delta_t"], v["cp_air"], v["density_air"])
    print(f"  step 7: one rack, Q = {q / 1000:.1f} kW, dT = {v['coolant_delta_t']} K: water {w['kg_per_s']:.2f} kg/s "
          f"({w['m3_per_s'] * 1000:.1f} L/s); air {a['kg_per_s']:.1f} kg/s ({a['m3_per_s']:.1f} m^3/s)")
    pi = campus_power(v["campus_racks"], v["gpus_per_rack"], v["kw_per_gpu"], v["pue_industry_average"])
    print(f"          at the industry-average PUE {v['pue_industry_average']}: grid {pi['p_grid_mw']:.1f} MW, overhead {pi['overhead_share']:.0%}")
    t = time_to_power(v["months_building"], v["months_accelerators"], v["months_queue_to_agreement"]["PJM"],
                      v["weeks_large_power_transformer"] * 7 / 30.44)
    print(f"  step 9: paths (months) " + ", ".join(f"{k} {m:.0f}" for k, m in t["paths"].items())
          + f" -> online after {t['months']:.0f} months; binding: {t['binding']}")

    print(f"== Part 4A: one GPU-hour (r {h.r:.0%}, u {h.u:g}, IT life {h.life_it:g} y, facility {h.life_fac:g} y)")
    k_it = it_capital_per_gpu(h.rack_price, h.gpus_per_rack)
    k_fac = facility_capital_per_gpu(h.facility_per_kw, h.kw_per_gpu)
    print(f"  step 12: K_IT  = ${h.rack_price:,.0f} / {h.gpus_per_rack} = ${k_it:,.2f} per GPU")
    print(f"  step 13: K_fac = ${h.facility_per_kw:,.0f}/kW x {h.kw_per_gpu} kW = ${k_fac:,.2f} per GPU; "
          f"campus ${(k_it + k_fac) * c['gpus'] / 1e9:.3f}B, ${k_it + k_fac:,.2f} per GPU")
    d_it, d_fac = straight_line(k_it, h.life_it), straight_line(k_fac, h.life_fac)
    print(f"  step 14: D_IT ${d_it:,.2f}/yr + D_fac ${d_fac:,.2f}/yr = ${d_it + d_fac:,.2f}/yr -> "
          f"book ${(d_it + d_fac) / HOURS_PER_YEAR:.4f} per calendar hour")
    print("  step 15: IT life " + "  ".join(f"{r['life_it']}y ${r['it_per_hour']:.4f} (+fac ${r['with_facility']:.4f})"
                                         for r in life_sweep(h, n_gpus=c["gpus"])))
    f = financed_capital_per_hour(k_it, k_fac, h.r, h.life_it, h.life_fac)
    print(f"  step 16: CRF({h.r:g}, {h.life_it:g}) {capital_recovery_factor(h.r, h.life_it):.5f}, CRF({h.r:g}, {h.life_fac:g}) "
          f"{capital_recovery_factor(h.r, h.life_fac):.5f} -> economic ${f['total']:.4f} per calendar hour")
    e_it = power_cost_per_hour(h.kw_per_gpu, h.electricity)
    print(f"  step 17: {h.kw_per_gpu} kW x ${h.electricity}/kWh = ${e_it:.5f} per busy hour")
    print(f"  step 18: x PUE {h.pue} = ${energy_cost_per_hour(e_it, h.pue):.5f} per busy hour")
    print(f"  step 19: ${h.other_per_kw_year:g}/kW-yr x {h.kw_per_gpu} / 8,760 = ${other_opex_per_hour(h.other_per_kw_year, h.kw_per_gpu):.5f} per calendar hour")
    econ, book = cost_per_sold_hour(h), cost_per_sold_hour(dataclasses.replace(h, r=0.0))
    print(f"  step 20: per sold hour at u = {h.u:g}: economic ${econ:.4f}, book ${book:.4f}")
    b = breakdown(h)
    print("  step 21: " + "  ".join(f"{k} ${x:.4f} ({b['shares'][k]:.1%})" for k, x in b["lines"].items()))
    print(f"           capital {b['capital_share']:.1%}, energy {b['energy_share']:.1%}")
    m = per_mw_year(h)
    print(f"  step 21 cross-check, per MW of IT per year: capital ${m['capital'] / 1e6:.2f}M + energy ${m['energy'] / 1e6:.2f}M "
          f"+ other ${m['other'] / 1e6:.2f}M = ${m['total'] / 1e6:.2f}M against Epoch AI's "
          f"${v['epoch_1gw']['tco_usd_per_mw_it_year'] / 1e6:.1f}M ({m['total'] / v['epoch_1gw']['tco_usd_per_mw_it_year'] - 1:+.0%})")
    u1 = cost_per_sold_hour(dataclasses.replace(h, u=1.0))
    print(f"  step 21 cross-check, every hour sold: ${u1:.4f} against SemiAnalysis's "
          + ", ".join(f"{k} ${x:.2f}" for k, x in v["semianalysis_tco_rates"].items()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", default=None)
    ap.add_argument("--r", type=float, default=None, help="cost of capital (default: the hyperscaler's)")
    ap.add_argument("--u", type=float, default=None, help="owner's utilisation (default: 0.8)")
    ap.add_argument("--life-it", type=float, default=None)
    a = ap.parse_args()
    doc = load_inputs(a.inputs)
    over = {k: x for k, x in dict(r=a.r, u=a.u, life_it=a.life_it).items() if x is not None}
    report(doc, hour_inputs(doc, **over))


if __name__ == "__main__":
    main()
