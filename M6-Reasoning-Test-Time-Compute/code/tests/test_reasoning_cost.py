"""M6 Stage 8 gate: the cost model reproduces chapter steps 3, 14, 20 and 21 exactly."""
import numpy as np
import pytest

from model import CONFIGS
from reasoning.cost import (attempt_dollars, attempt_flops, attempt_seconds, cost_at_target, cost_per_solved,
                            crossover, launch_counts, parallel_seconds, priced_pair, set_cost_per_solved,
                            target_crossover)
from reasoning.curve import declared_set

BIG, SMALL = CONFIGS["s110m"], CONFIGS["s15m"]


@pytest.fixture(scope="module")
def launches():
    return {"s110m": launch_counts(BIG), "s15m": launch_counts(SMALL)}


def test_step3_table(launches):
    L, S = launches["s110m"], launches["s15m"]
    assert (L["prefill"], L["decode"], L["decode_batched"], L["cow"]) == (772, 771, 787, 32)
    assert (S["prefill"], S["decode"], S["decode_batched"], S["cow"]) == (490, 489, 499, 20)
    assert [attempt_flops(BIG, 14, 2), attempt_flops(BIG, 14, 18), attempt_flops(SMALL, 14, 18)] == \
        [3_161_128_960, 6_615_859_200, 870_985_728]
    assert round(1e3 * attempt_seconds(2, 772, 771), 2) == 10.80 and round(1e3 * attempt_seconds(18, 772, 771), 2) == 97.15
    assert round(1e3 * attempt_seconds(18, 490, 489), 2) == 61.62
    assert [f"{attempt_dollars(f):.2e}" for f in (3_161_128_960, 6_615_859_200, 870_985_728)] == \
        ["1.64e-08", "3.42e-08", "4.51e-09"]


def test_step14_and_step22_latency(launches):
    want = {"s110m": [97.2, 99.7, 100.8, 102.4, 106.0, 113.2, 149.9, 289.1],
            "s15m": [61.6, 63.2, 63.9, 64.9, 67.2, 71.6, 80.6, 98.5]}
    for name, cfg in (("s110m", BIG), ("s15m", SMALL)):
        got = [round(1e3 * parallel_seconds(cfg, 14, 18, k, launches[name]), 1) for k in (1, 4, 9, 16, 32, 64, 128, 256)]
        assert got == want[name]
    sep = parallel_seconds(BIG, 14, 18, 256, launches["s110m"], shared=False, n_prefill_separate=39_803)
    assert round(1e3 * sep, 1) == 513.5                         # this build attends each separate prompt on its own


def test_step20():
    rows = [(3_161_128_960, 0.08, (39.5, 44.6, 68.7)), (6_615_859_200, 0.40, (16.5, 30.4, 105.9)),
            (870_985_728, 0.10, (8.71, 10.1, 17.1))]
    for c, p, (seq, k4, k16) in rows:
        assert round(cost_per_solved(c, p) / 1e9, 2 if seq < 10 else 1) == seq
        assert round(cost_per_solved(c, p, schedule="parallel", k=4) / 1e9, 1) == k4
        assert round(cost_per_solved(c, p, schedule="parallel", k=16) / 1e9, 1) == k16
    R = declared_set(0.5, 1.5)
    want = {1: (0.250, 1.00, 26.5, 0.750, 26.5), 4: (0.508, 2.92, 38.1, 0.674, 52.1), 16: (0.728, 7.24, 65.7, 0.601, 145.3),
            64: (0.860, 16.16, 124.3, 0.553, 492.2), 256: (0.930, 34.16, 243.1, 0.527, 1821.8)}
    for K, (sol, att, cps, uns, par) in want.items():
        r = set_cost_per_solved(R, 6_615_859_200, K)
        assert (round(r["solved"], 3), round(r["attempts"], 2), round(r["cost_per_solved"] / 1e9, 1),
                round(r["unsolved_share"], 3)) == (sol, att, cps, uns)
        assert round(set_cost_per_solved(R, 6_615_859_200, K, schedule="parallel")["cost_per_solved"] / 1e9, 1) == par


def test_step21():
    cb, cs = 6_615_859_200, 870_985_728
    x = crossover(cs, 0.10, cb, 0.40)
    assert x["small_wins"] and round(x["cost_ratio"], 3) == 0.132 and round(x["v_max"] / 1e9, 3) == 0.783
    y = crossover(cs, 0.10, cb, 0.40, v=6_732_514_560)
    assert not y["small_wins"] and round(y["small"] / 1e9, 1) == 76.0 and round(y["small"] / y["big"], 1) == 4.6
    R, S = declared_set(0.5, 1.5), declared_set(0.3, 2.7)
    want = {0.24: ((1, 0.250, 26.5), (4, 0.257, 11.9)), 0.45: ((3, 0.453, 34.7), (16, 0.459, 21.0)),
            0.60: ((7, 0.607, 46.7), (48, 0.600, 37.3)), 0.70: ((13, 0.701, 60.1), (129, 0.700, 66.2)),
            0.75: ((20, 0.755, 72.5), (238, 0.750, 96.2))}
    for T, rows in want.items():
        for (K, sol, c), ps, cc in zip(rows, (R, S), (cb, cs)):
            r = cost_at_target(ps, cc, T)
            assert (r["K"], round(r["solved"], 3), round(r["cost_per_solved"] / 1e9, 1)) == (K, sol, c)
    t = target_crossover(R, cb, S, cs)
    assert round(t["T"], 3) == 0.672 and round(t["K_big"]) == 11 and round(t["K_small"]) == 95 and round(t["cost"] / 1e9) == 55
    assert round(np.mean(S / R > cs / cb), 3) == 0.615
    assert cost_at_target(np.array([0.5, 0.0]), 1.0, 0.6) is None          # half the set at p = 0: unreachable


def test_priced_pair():
    pp = priced_pair()
    assert round(pp["c_b"], 4) == 0.052 and round(pp["c_s"], 4) == 0.0018
    assert round(pp["x"]["small"], 3) == 0.023 and round(pp["x"]["big"], 3) == 0.104
    assert round(pp["p_s_breakeven"], 3) == 0.022 and round(pp["ceiling"], 2) == 0.69 and round(pp["truly_solved"], 3) == 0.033
