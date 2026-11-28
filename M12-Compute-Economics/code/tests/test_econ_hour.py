"""M12 Stage 1 gate: econ/hour.py reproduces every worked number of chapter steps 6-7, 9 and 12-21."""
import dataclasses
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from econ.hour import (breakdown, campus_power, capital_recovery_factor, coolant_flow, cost_per_sold_hour,  # noqa: E402
                       energy_cost_per_hour, facility_capital_per_gpu, financed_capital_per_hour, hour_inputs,
                       it_capital_per_gpu, life_sweep, other_opex_per_hour, per_mw_year, power_cost_per_hour,
                       straight_line, time_to_power)

H = hour_inputs()


def r4(x):
    return round(x, 4)


def test_part2_campus():
    c = campus_power(1000, 72, 1.8, 1.15)                                    # step 6
    assert (c["gpus"], round(c["p_it_mw"], 2), round(c["p_grid_mw"], 2)) == (72_000, 129.6, 149.04)
    assert round(c["overhead_share"], 3) == 0.130 and round(c["e_year_max_mwh"]) == 1_305_590
    assert round(campus_power(1000, 72, 1.8, 1.54)["p_grid_mw"], 1) == 199.6  # step 7's comparison
    w, a = coolant_flow(129_600, 10, 4186, 1000), coolant_flow(129_600, 10, 1005, 1.2)
    assert round(w["kg_per_s"], 2) == 3.10 and round(a["kg_per_s"], 1) == 12.9 and round(a["m3_per_s"], 1) == 10.7
    t = time_to_power(24, 12, 40, 29)                                         # step 9
    assert t["months"] == 69 and t["binding"] == "grid"


def test_capital_steps_12_to_16():
    k_it, k_fac = it_capital_per_gpu(3.5e6, 72), facility_capital_per_gpu(13_000, 1.8)
    assert (round(k_it, 2), round(k_fac, 2)) == (48_611.11, 23_400.00)
    assert (round(it_capital_per_gpu(3.1e6, 72), 2), round(it_capital_per_gpu(3.9e6, 72), 2)) == (43_055.56, 54_166.67)
    assert round((k_it + k_fac) * 72_000 / 1e9, 3) == 5.185
    assert (round(straight_line(k_it, 5), 2), round(straight_line(k_fac, 14), 2)) == (9_722.22, 1_671.43)
    assert r4(financed_capital_per_hour(k_it, k_fac, 0.0, 5, 14)["total"]) == 1.3006   # step 14, book
    sweep = life_sweep(H)                                                     # step 15
    assert [r4(r["it_per_hour"]) for r in sweep] == [1.8497, 1.3873, 1.1098, 0.9249, 0.7927]
    assert [r4(r["with_facility"]) for r in sweep] == [2.0405, 1.5781, 1.3006, 1.1157, 0.9835]
    assert [round(r["campus_it_charge"] / 1e9, 3) for r in sweep] == [1.167, 0.875, 0.700, 0.583, 0.500]
    assert (round(capital_recovery_factor(0.08, 5), 5), round(capital_recovery_factor(0.08, 14), 5)) == (0.25046, 0.12130)
    assert capital_recovery_factor(0.0, 5) == pytest.approx(0.2)              # r = 0 is straight-line
    assert [r4(financed_capital_per_hour(k_it, k_fac, r, 5, 14)["total"]) for r in (0.07, 0.08, 0.13, 0.15)] == \
        [1.6588, 1.7138, 2.0016, 2.1221]


def test_running_steps_17_to_19():
    e_it = power_cost_per_hour(1.8, 0.0871)
    assert round(e_it, 5) == 0.15678
    assert (round(power_cost_per_hour(1.8, 0.05), 3), round(power_cost_per_hour(1.8, 0.15), 3)) == (0.090, 0.270)
    assert round(energy_cost_per_hour(e_it, 1.15), 5) == 0.18030
    assert round(energy_cost_per_hour(e_it, 1.54), 5) == 0.24144
    assert round(other_opex_per_hour(300, 1.8), 5) == 0.06164


def test_sold_hour_steps_20_and_21():
    assert r4(cost_per_sold_hour(H)) == 2.4132
    assert r4(cost_per_sold_hour(dataclasses.replace(H, r=0.0))) == 1.8967
    econ = [r4(cost_per_sold_hour(dataclasses.replace(H, u=u))) for u in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0)]
    book = [r4(cost_per_sold_hour(dataclasses.replace(H, u=u, r=0.0))) for u in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0)]
    assert econ == [4.7002, 3.7854, 3.1755, 2.7399, 2.4132, 2.1591, 2.0521, 1.9558]
    assert book == [3.6672, 2.9590, 2.4868, 2.1496, 1.8967, 1.7000, 1.6171, 1.5426]
    b = breakdown(H)
    assert [r4(x) for x in b["lines"].values()] == [1.7373, 0.4050, 0.0771, 0.1803, 0.0135]
    assert r4(b["total"]) == 2.4132 and round(b["capital_share"], 3) == 0.888 and round(b["energy_share"], 3) == 0.080
    m = per_mw_year(H)                                                        # Epoch cross-check
    assert (round(m["capital"] / 1e6, 2), round(m["energy"] / 1e6, 2), round(m["other"] / 1e6, 2), round(m["total"] / 1e6, 2)) == \
        (6.33, 0.88, 0.30, 7.51)
    assert r4(cost_per_sold_hour(dataclasses.replace(H, r=0.13, u=1.0))) == 2.2435     # step 22's neocloud owner


def test_utilisation_only_divides_what_accrues_every_hour():
    """At u = 1 the idle term vanishes; halving u doubles capital and other costs but not busy energy."""
    full, half = breakdown(dataclasses.replace(H, u=1.0)), breakdown(dataclasses.replace(H, u=0.5))
    assert full["lines"]["energy, idle share"] == 0
    assert half["lines"]["IT capital"] == pytest.approx(2 * full["lines"]["IT capital"])
    assert half["lines"]["energy, busy"] == pytest.approx(full["lines"]["energy, busy"])
    assert half["lines"]["energy, idle share"] == pytest.approx(0.30 * full["lines"]["energy, busy"])
