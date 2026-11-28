"""M12 Stage 4 gate: demand.py, capital.py and margins.py reproduce chapter steps 1-5, 24-30, 32 and 37-39,
and their mechanisms behave as the chapter says."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from econ.capital import chapter_part4b, coverage, round_trip  # noqa: E402
from econ.demand import chapter_part1, decompose, rl_cost  # noqa: E402
from econ.inputs import load_inputs  # noqa: E402
from econ.margins import (agent_task_cost, capped_revenue, flat_plan_margin, metered_margin,  # noqa: E402
                          revenue_requirement, run_rate)

DOC = load_inputs()


def test_part1_steps_1_to_5():
    x = chapter_part1(DOC)
    assert round(x["pre"]["usd"] / 1e6, 1) == 428.6 and round(x["pre"]["run_days"], 1) == 82.7
    assert [round(u / 1e6, 1) for u in x["pre_table"].values()] == [1000.0, 600.0, 428.6, 333.3]
    assert round(x["rl"]["usd"] / 1e6, 1) == 742.9 and round(x["rl"]["gen_share_of_hours"], 3) == 0.538
    assert [round(u / 1e6, 1) for u in x["rl_range"]] == [542.9, 1600.0]
    assert round(x["exp"]["experimentation"] / 1e6, 1) == 8628.6 and round(x["exp"]["per_dollar_of_final"], 2) == 7.37
    assert round(x["c26"], 4) == 1.1574 and x["tau"]["blend"] == pytest.approx(8480)
    assert round(x["s26"]["usd"] / 1e6, 1) == 9814.8 and round(x["s25"]["usd"] / 1e6, 1) == 3888.6
    d = x["decomposition"]
    assert round(d["total"] / 1e6, 1) == 19614.8 and round(d["gpus_held"]) == 746_378 and round(d["campuses"], 1) == 10.4
    assert [round(s, 3) for s in d["shares"].values()] == [0.022, 0.038, 0.440, 0.500]
    assert [tuple(round(t, 3) for t in r) for r in d["share_ranges"].values()] == \
        [(0.017, 0.051), (0.028, 0.082), (0.367, 0.450), (0.400, 0.600)]


def test_rl_generation_dominates_hours_at_low_mfu():
    r = rl_cost(3e11, 2e14, 2.5e15, 0.10, 0.35, 3.0)
    assert r["gen_share_of_flops"] == pytest.approx(0.25) and r["gen_share_of_hours"] > 0.5


def test_decompose_ranges_move_the_right_total():
    d = decompose(1, 1, 8, 10, 1.0, 1, ranges=dict(pretraining=(0.5, 2), serving=(5, 20)))
    assert d["share_ranges"]["pretraining"] == (0.5 / 20, 2 / 20)          # inside R&D: total fixed
    assert d["share_ranges"]["serving"] == (5 / 15, 20 / 30)               # serving: total moves


def test_part4b_steps_24_to_27():
    c = chapter_part4b(DOC)
    assert round(c["first_year"]["depreciation"] / 1e6, 1) == 820.3 and round(c["first_year"]["carried"] / 1e9, 3) == 4.364
    assert [round(r["operating_profit"] / 1e6, 1) for r in c["life_effect"]] == [452.6, 919.2, 1035.9]
    assert round(c["cohort"]["difference"] / 1e9, 1) == 70.8
    assert round(c["facility_debt"]["per_hour"], 4) == 0.2133 and round(c["gpu_debt"]["per_hour"], 4) == 1.1413
    assert round(c["breakeven"], 4) == 1.5965
    assert [round(v["all"], 2) for v in c["coverage"].values()] == [2.04, 0.71]
    assert round(c["round_trip"]["share"], 4) == 0.2775 and round(c["returned"] / 1e9, 3) == 2.775
    assert round(c["equity_returned"] / 1e9, 1) == 11.8 and round(c["cloud_upper_bound"], 2) == 0.30
    assert coverage(1.0, 0.5, 0.5) == 1.0                                  # exactly covered
    assert round_trip(1.0, 1.0, 1.0, 1.0)["share"] == pytest.approx(1 / 8760)


def test_margins_steps_28_and_32():
    r = run_rate(2.8e9, 0.75e9, 0.10, 0.48, 0.20)
    assert (round(r["method_a"] / 1e9, 1), round(r["method_b"] / 1e9, 2), round(r["peak_week"] / 1e9, 1),
            round(r["net_a"] / 1e9, 1)) == (45.4, 41.88, 49.9, 41.0)
    base = dict(capex=730e9, ai_share=0.75, it_share=3.5 / 5.1848, r=0.08, life_fac=14, rho=0.141168,
                owner_margin=0.25, lab_compute_share=0.5)
    req = [revenue_requirement(life_it=L, **base) for L in (6, 5, 3)]
    assert [round(q["end_customers_must_pay"] / 1e9, 1) for q in req] == [313.7, 347.4, 483.0]
    assert req[0]["running"] == req[2]["running"]                          # running cost does not depend on the life


def test_part7_steps_37_to_39():
    s = agent_task_cost(20_000, 6_000, 40, 1_500, 2.0, 0.10, 10.0)
    assert (s["input"], s["fresh"], s["cached"], round(s["usd"], 3)) == (5_480_000, 254_000, 5_226_000, 1.631)
    assert round(agent_task_cost(20_000, 6_000, 40, 1_500, 2.0, 0.10, 10.0, cached=False)["usd"], 2) == 11.56
    i = [agent_task_cost(20_000, 6_000, n, 1_500, 2, 0.1, 10)["input"] for n in (10, 20, 40)]
    assert i[2] / i[1] > 3 and i[1] / i[0] > 3                             # doubling the calls more than triples the input
    f = flat_plan_margin(40, [(0.6, 300, 5), (0.3, 300, 40), (0.1, 300, 150)], 0.010, s["usd"])
    assert [round(r["margin"], 3) for r in f["segments"]] == [0.721, -0.706, -5.190]
    assert round(f["heaviest_share_of_cost"], 3) == 0.477
    assert round(metered_margin(0.30), 3) == 0.231 and round(capped_revenue(40, 30, 247.59, 0.30), 2) == 322.87
