"""M6 Stage 4 gate: the pass@k estimator and the single-problem formulas (chapter steps 8–9)."""
from math import comb

import numpy as np

from reasoning.passk import (coverage_curve, expected_estimates, k_for_coverage, pass_at_k, pass_at_k_plugin)


def test_product_form_equals_the_binomial_ratio():
    for n, c, k in [(256, 20, 4), (256, 20, 64), (32, 3, 16), (10, 9, 2), (50, 0, 50)]:
        want = 1.0 if n - c < k else 1 - comb(n - c, k) / comb(n, k)
        assert abs(pass_at_k(n, c, k) - want) < 1e-12
    assert pass_at_k(256, 250, 8) == 1.0                     # fewer than k failures: every k-subset has a success


def test_step8_tables():
    rows = {1: (0.0781, 0.0781), 4: (0.2792, 0.2777), 16: (0.7389, 0.7279), 64: (0.9976, 0.9945)}   # c = 20, n = 256
    for k, (u, p) in rows.items():
        assert round(pass_at_k(256, 20, k), 4) == u and round(pass_at_k_plugin(256, 20, k), 4) == p
    for p, row in ((0.08, (0.080, 0.154, 0.284, 0.487, 0.737, 0.995)), (0.40, (0.400, 0.640, 0.870, 0.983, 1.0, 1.0)),
                   (0.10, (0.100, 0.190, 0.344, 0.570, 0.815, 0.999))):
        got = [1 - (1 - p) ** k for k in (1, 2, 4, 8, 16, 64)]
        assert np.allclose(got, row, atol=6e-4)
    assert round(1 - 0.9 ** 5, 3) == 0.410 and round(1 - 0.9 ** 7, 3) == 0.522   # R15 passes R110's 0.400 at k = 5


def test_unbiased_on_average_and_plugin_biased_low():
    for k, (t, pl) in {16: (0.062, 0.060), 64: (0.226, 0.203), 256: (0.642, 0.477)}.items():
        truth, unb, plug = expected_estimates(0.004, 256, k)
        assert abs(truth - unb) < 1e-9 and round(truth, 3) == t and round(plug, 3) == pl and plug < truth
    assert round((1 - 0.004) ** 256, 2) == 0.36


def test_k_for_coverage_and_zeros():
    assert (k_for_coverage(0.08), k_for_coverage(0.40), k_for_coverage(0.10)) == (9, 2, 7)    # step 9's k_50
    assert k_for_coverage(0.0) is None                          # p = 0: no number of attempts reaches it
    ps = np.array([0.5, 0.5, 0.0, 0.0])
    assert k_for_coverage(ps, 0.4) == 3 and k_for_coverage(ps, 0.5) is None   # zeros cap the set below 1 - z = 0.5
    ps = np.array([0.4, 0.01, 0.2])
    k = k_for_coverage(ps, 0.9)
    cov = lambda k: 1 - np.mean((1 - ps) ** k)
    assert cov(k) >= 0.9 > cov(k - 1)


def test_coverage_curve_is_the_mean_of_pass_at_k():
    counts, n = [0, 3, 16, 32], 32
    C = coverage_curve(counts, n, [1, 2, 4, 8, 16, 32])
    assert abs(C[0] - np.mean(counts) / n) < 1e-12 and np.all(np.diff(C) >= 0) and C[-1] == 0.75
