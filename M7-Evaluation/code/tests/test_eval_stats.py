"""M7 Stage 3: Part 6's statistics, checked against the chapter's numbers and
against an independent computation where one exists.
Run: python -m pytest tests/test_eval_stats.py -q"""
import math
import random

from eval.stats import (beta_interval, betainc, ceiling_adjust, clustered_se, coverage, design_effect, holm,
                        icc_from_rates, mcnemar_exact, mde, paired_difference, sample_size, simulate_coverage,
                        standard_error, variance_components, wald_interval, wilson_interval)


def r(x, k=4):
    return round(x, k)


def test_step16_se_and_wald():
    assert r(standard_error(15, 150)) == 0.0245 and r(standard_error(24, 150)) == 0.0299
    assert tuple(r(v, 3) for v in wald_interval(15, 150)) == (0.052, 0.148)


def test_step17_intervals():
    assert tuple(r(v) for v in wilson_interval(15, 150)) == (0.0615, 0.1584)
    assert tuple(r(v, 3) for v in wilson_interval(1, 5)) == (0.036, 0.624)
    assert tuple(r(v, 3) for v in beta_interval(15, 150)) == (0.057, 0.160)
    assert tuple(r(v, 3) for v in beta_interval(0, 5)) == (0.0, 0.522)
    lo, hi = beta_interval(2, 5, kind="jeffreys")
    assert 0 < lo < 0.4 < hi < 1


def test_betainc_against_binomial_identity():
    # P(X >= x | n, p) = I_p(x, n - x + 1) for X ~ Binomial(n, p)
    n, p = 20, 0.3
    for x in (1, 5, 12):
        tail = sum(math.comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(x, n + 1))
        assert math.isclose(betainc(x, n - x + 1, p), tail, rel_tol=1e-9)


def test_step17_coverage_exact_and_simulated():
    assert r(coverage("wald", 5, 0.2), 3) == 0.666
    assert r(coverage("wilson", 5, 0.2), 3) == 0.942
    assert r(coverage("clopper-pearson", 150, 0.1), 3) == 0.972
    assert abs(simulate_coverage("wald", 20, 0.1, reps=20000) - coverage("wald", 20, 0.1)) < 0.01


def test_step18_paired():
    old = [0] * 14 + [1] * 5 + [1] * 10 + [0] * 121
    new = [1] * 14 + [0] * 5 + [1] * 10 + [0] * 121
    d = paired_difference(old, new)
    assert (d["b"], d["c"], d["both_right"]) == (14, 5, 10)
    assert r(d["delta"], 3) == 0.060 and r(d["se"]) == 0.0286
    # the guided derivation's result: SE = (1/n) sqrt(b + c - (b - c)^2 / n)
    assert math.isclose(d["se"], math.sqrt(19 - 81 / 150) / 150)
    t = mcnemar_exact(14, 5, n=150)
    assert r(t["p"]) == 0.0636 and math.isclose(t["p"], 2 * 16664 / 524288, rel_tol=1e-12)
    assert tuple(r(v, 3) for v in t["theta_ci"]) == (0.488, 0.909)
    assert tuple(r(v, 3) for v in t["delta_ci"]) == (-0.003, 0.103)
    assert mcnemar_exact(1, 2)["p"] == 1.0 and r(mcnemar_exact(13, 3)["p"], 3) == 0.021
    assert mcnemar_exact(0, 0)["p"] == 1.0


def test_step19_clustering():
    rates = [0.75] * 16 + [0.3] * 12 + [0.04] * 110 + [0.0] * 12
    c = icc_from_rates(rates, m=5)
    assert (r(c["rho"], 3), r(c["design_effect"], 2), round(c["n_eff"]), r(c["floor"])) == (0.438, 2.75, 273, 0.0184)
    assert design_effect(5, 0.0) == 1.0
    # identical marks within a cluster: clustered SE equals the SE of the cluster means
    scores = [1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0]
    out = clustered_se(scores, [k // 3 for k in range(12)])
    assert out["G"] == 4 and r(out["design_effect"], 2) == 3.0


def test_step19_clustered_se_simulation():
    """Sampled answers to the same item: the clustered SE matches the spread of
    the mean over repeated experiments; the naive SE does not."""
    rng = random.Random(0)
    rates = [0.8] * 30 + [0.05] * 120
    means, ses, naive = [], [], []
    for _ in range(300):
        items = [rng.choice(rates) for _ in range(150)]
        s, g = [], []
        for i, p in enumerate(items):
            for _ in range(5):
                s.append(int(rng.random() < p)); g.append(i)
        o = clustered_se(s, g)
        means.append(o["mean"]); ses.append(o["clustered_se"]); naive.append(o["naive_se"])
    sd = (sum((m - sum(means) / 300) ** 2 for m in means) / 299) ** 0.5
    assert abs(sum(ses) / 300 - sd) / sd < 0.15
    assert sum(naive) / 300 < 0.7 * sd


def test_step20_variance_components():
    res = [dict(factors=dict(seed=s, scorer="first"), score=g) for s, g in zip(range(1, 6), [3, 12, 1, 9, 7])]
    res.append(dict(factors=dict(seed=1, scorer="exact"), score=99))          # differs in another factor
    vc = variance_components(res, "seed")
    assert len(vc["groups"]) == 1 and r(vc["groups"][0]["sd"], 1) == 4.4 and vc["groups"][0]["range"] == 11


def test_step21_mde_and_sample_size():
    assert r(mde(60, 0.5), 3) == 0.256 and r(mde(60, 0.9), 3) == 0.153
    assert r(mde(150, pi_d=19 / 150), 3) == 0.081
    assert math.ceil(sample_size(0.06, pi_d=19 / 150)) == 277          # chapter: "276", from the rounded 2.80
    assert math.ceil(sample_size(0.06, 0.10, 0.16)) == 490              # chapter: 489, likewise


def test_step22_holm():
    h = holm([0.00012, 0.0075, 0.0636])
    assert [x["reject"] for x in h] == [True, True, False]
    assert [r(x["adjusted"], 5) for x in h] == [0.00036, 0.015, 0.0636]
    f = holm([0.0636, 0.0213, 1.0])
    assert [x["reject"] for x in f] == [False, False, False]
    assert [r(x["adjusted"], 3) for x in f] == [0.127, 0.064, 1.0]
    assert [x["reject"] for x in holm([0.01, 0.04, 0.03, 0.005])] == [True, False, False, True]


def test_step4_ceiling():
    c = ceiling_adjust(0.80, 0.29)
    assert r(c["ceiling"], 2) == 0.71 and r(c["min_a_b"], 2) == 0.31 and c["above"]
    assert ceiling_adjust(0.5, 0.29)["min_a_b"] == 0.0 and ceiling_adjust(0.9, 0.0)["min_a_b"] is None
