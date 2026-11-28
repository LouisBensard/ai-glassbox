"""M12 Stage 3 gate: market.py and tokens.py reproduce chapter steps 22-23; tokens.py uses M5's formula."""
import dataclasses
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bench.cost import dollars_per_million  # noqa: E402
from econ.hour import cost_per_sold_hour, hour_inputs  # noqa: E402
from econ.market import implied_life, margin, rent_or_own  # noqa: E402
from econ.tokens import per_million  # noqa: E402

H = hour_inputs()


def test_step_22_margins_and_implied_lives():
    hyp, neo = dataclasses.replace(H, u=1.0), dataclasses.replace(H, u=1.0, r=0.13)
    m = margin(3.00, hyp)
    assert (round(m["cost"], 4), round(m["margin"], 4), round(m["share"], 3)) == (1.9558, 1.0442, 0.348)
    m = margin(3.00, neo)
    assert (round(m["cost"], 4), round(m["margin"], 4), round(m["share"], 3)) == (2.2435, 0.7565, 0.252)
    assert round(implied_life(3.00, neo), 2) == 3.02 and round(implied_life(3.00, hyp), 2) == 2.62
    od = cost_per_sold_hour(dataclasses.replace(H, u=0.6, r=0.13))
    assert round(od, 4) == 3.6550 and round(10.50 - od, 2) == 6.84
    own5 = rent_or_own(3.00, dataclasses.replace(H, u=1.0, r=0.15))
    own3 = rent_or_own(3.00, dataclasses.replace(H, u=1.0, r=0.15, life_it=3))
    assert (round(own5["own_cost"], 4), own5["own"]) == (2.3640, True)
    assert (round(own3["own_cost"], 4), own3["own"]) == (3.1390, False)


def test_implied_life_is_the_root():
    neo = dataclasses.replace(H, u=1.0, r=0.13)
    L = implied_life(3.00, neo)
    assert abs(cost_per_sold_hour(dataclasses.replace(neo, life_it=L)) - 3.00) < 1e-6
    assert implied_life(0.10, neo) is None            # below running cost plus the facility: no life is long enough


def test_step_23_and_the_m5_formula():
    assert [round(per_million(c, 0.6, 1200), 4) for c in (1.95577, 3.00, 10.50)] == [0.7545, 1.1574, 4.0509]
    assert per_million(2.90, 0.6, 403_446) == dollars_per_million(2.90, 0.6, 403_446)   # the same function, not a copy
