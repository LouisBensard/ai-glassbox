"""M6 Stage 5 gate: the set-level curve, the two fits, and the seal (chapter steps 10–11)."""
import json
import math

import numpy as np
import pytest

from reasoning.curve import (beta_failure, declared_set, fit_beta_binomial, fit_power_law, k_for_target,
                             predict, predict_coverage, report, set_coverage)
from reasoning.passk import KS, coverage_curve, save_attempts


def test_step10_declared_sets():
    ps = declared_set(0.5, 1.5)
    assert abs(ps.mean() - 0.250) < 1e-3 and abs(np.mean(ps < 0.01) - 0.125) < 1e-9 and f"{ps.min():.2g}" == "3.9e-06"
    want = {1: 0.250, 4: 0.508, 16: 0.728, 64: 0.860, 256: 0.930, 1024: 0.965}
    assert all(round(set_coverage(ps, k)[0], 3) == v for k, v in want.items())
    assert round(math.gamma(2) / math.gamma(1.5), 3) == 1.128
    assert abs(beta_failure(0.5, 1.5, 256) - 0.070) < 1e-3                  # the exact ratio
    for k in (16, 64, 256, 1024):                                           # the power law within 4% from k = 16
        assert abs(1.128 * k ** -0.5 / (1 - set_coverage(ps, k)[0]) - 1) < 0.04
    r15 = declared_set(0.3, 2.7)
    assert round(1 - set_coverage(r15, 16)[0], 3) == 0.541 and round(1 - set_coverage(r15, 256)[0], 3) == 0.245


def test_step11_fits_on_the_simulated_draws():
    ps = declared_set(0.5, 1.5)
    c = (np.random.default_rng(6).random((200, 256)) < ps[:, None]).sum(1)
    C = coverage_curve(c, 256, KS)
    assert [round(x, 3) for x in C[[0, 2, 4, 6, 8]]] == [0.251, 0.508, 0.724, 0.854, 0.935]
    a, b = fit_power_law(KS, C)
    al, be = fit_beta_binomial(c, 256)
    assert (round(a, 3), round(b, 3), round(al, 3), round(be, 3)) == (-1.422, 0.538, 0.493, 1.471)
    assert int((c == 0).sum()) == 13 and int((ps < 1 / 256).sum()) == 16
    assert round(float(predict_coverage(4096, power_law=(a, b))), 3) == 0.984
    assert round(float(predict_coverage(4096, beta_binomial=(al, be))), 3) == 0.982
    assert round(k_for_target(0.99, power_law=(a, b))) == 10026 and round(k_for_target(0.99, beta_binomial=(al, be))) == 14257


def test_the_seal(tmp_path):
    """A prediction is refused once more draws exist than it was fitted on, is not
    overwritten, and the report checks it was fitted on the same first draws."""
    rng = np.random.default_rng(0)
    ps = declared_set(0.5, 1.5, 50)
    draws = rng.random((50, 64)) < ps[:, None]
    def write(n):
        save_attempts(str(tmp_path / "attempts_T.json"), dict(meta=dict(n=n), problems=[
            dict(prompt=str(i), answer=0, correct=draws[i, :n].tolist(), answers=[0] * n) for i in range(50)]))
    write(64)
    with pytest.raises(SystemExit):
        predict("T", str(tmp_path), fit_n=32)                                # 64 draws already exist
    write(32)
    predict("T", str(tmp_path), fit_n=32, ks_pred=(64,))
    with pytest.raises(SystemExit):
        predict("T", str(tmp_path), fit_n=32, ks_pred=(64,))                 # never overwritten
    write(64)
    report("T", str(tmp_path))
    pred = json.load(open(tmp_path / "prediction_T.json"))
    assert set(pred["predicted"]) == {"64"} and pred["fit_n"] == 32
    draws[0, :32] = ~draws[0, :32]                                           # tamper with the fitted draws
    write(64)
    assert report("T", str(tmp_path)) is False
