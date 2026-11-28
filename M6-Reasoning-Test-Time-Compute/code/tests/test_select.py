"""M6 Stage 6–7 gate: the vote, the noisy checker and best-of-N, against the chapter's
closed forms (steps 12, 16, 17 and 19)."""
import math

import numpy as np
from scipy import stats

from reasoning.curve import declared_set
from reasoning.select import (auc, best_of_n, best_of_n_gaussian, checker_accuracy, checker_at_k, maj_at_k,
                              maj_at_k_exact, majority_vote, noisy_verifier, select_accepted, verifier_ceiling)

PS = declared_set(0.5, 1.5)


def test_majority_vote_rules():
    rng = np.random.default_rng(0)
    assert majority_vote([66, 56, 66, None, None, None], rng) == 66          # unparsable answers do not vote
    assert majority_vote([None, None], rng) is None
    wins = [majority_vote([1, 2], np.random.default_rng(s)) for s in range(400)]
    assert 0.4 < np.mean(np.array(wins) == 1) < 0.6                           # ties broken uniformly


def test_step12_exact_vote():
    assert [round(maj_at_k_exact(0.40, k), 3) for k in (1, 3, 9, 33, 129)] == [0.400, 0.473, 0.724, 0.877, 0.989]
    want = {1: 0.250, 3: 0.284, 9: 0.366, 33: 0.360, 129: 0.355, 4: 0.313, 64: 0.357, 256: 0.354}
    for k, v in want.items():
        assert round(np.mean([maj_at_k_exact(p, k) for p in PS]), 3) == v
    assert round(np.mean(PS > 2 / 7), 3) == 0.355


def test_maj_at_k_on_samples_matches_the_exact_vote():
    rng = np.random.default_rng(1)
    u = rng.random(4000)                                                       # the toy model at P*, sampled
    answers = np.where(u < 0.40, 66, np.where(u < 0.64, 56, 1000 + np.arange(4000))).tolist()
    assert maj_at_k(answers, 66, 1, 0, rng) == np.mean(np.array(answers) == 66)
    for k in (3, 9, 33):
        assert abs(maj_at_k(answers, 66, k, 3000, rng) - maj_at_k_exact(0.40, k)) < 0.03


def test_step16_checker_closed_forms():
    rows = {0.08: (0.126, 0.635, [0.080, 0.264, 0.561, 0.635]), 0.40: (0.430, 0.930, [0.400, 0.832, 0.930, 0.930]),
            0.10: (0.145, 0.690, [0.100, 0.321, 0.633, 0.690])}
    for p, (a, ceil, accs) in rows.items():
        assert round(p + (1 - p) * 0.05, 3) == a and round(float(verifier_ceiling(p, 0.05)), 3) == ceil
        assert [round(float(checker_accuracy(p, k, 0.05)), 3) for k in (1, 4, 16, 64)] == accs
    assert [round(float(np.mean(checker_accuracy(PS, k, 0.05))), 3) for k in (1, 4, 16, 64, 256)] == \
        [0.250, 0.486, 0.636, 0.667, 0.668]
    assert [round(float(np.mean(verifier_ceiling(PS, q))), 3) for q in (0.01, 0.05, 0.2)] == [0.826, 0.668, 0.477]
    U = {k: float(np.mean(checker_accuracy(PS, k, 0.05, lam=1.0))) for k in range(1, 257)}
    kb = max(U, key=U.get)
    assert (kb, round(U[kb], 3), round(U[1], 3), round(U[256], 3)) == (9, 0.405, 0.212, 0.336)


def test_checker_on_samples_matches_the_closed_form():
    rng = np.random.default_rng(2)
    for p in (0.08, 0.40):
        correct = rng.random(512) < p
        ph = correct.mean()
        right, wrong = checker_at_k(correct, 16, 0.05, 0.0, 4000, rng)
        assert abs(right - float(checker_accuracy(ph, 16, 0.05))) < 0.03
    acc = noisy_verifier(np.array([True] * 1000 + [False] * 1000), 0.05, 0.1, rng)
    assert abs(acc[:1000].mean() - 0.9) < 0.03 and abs(acc[1000:].mean() - 0.05) < 0.02
    assert select_accepted([1, 0], [False, False], rng) is None and select_accepted([1, 0], [True, False], rng) == 1


def test_step17_best_of_n():
    assert [round(best_of_n_gaussian(0.40, N), 3) for N in (1, 4, 16, 32, 64, 256)] == \
        [0.400, 0.771, 0.896, 0.885, 0.859, 0.789]
    assert [round(float(np.mean([best_of_n_gaussian(p, N) for p in PS])), 3) for N in (1, 4, 16, 32, 64, 256)] == \
        [0.250, 0.450, 0.582, 0.603, 0.596, 0.526]
    assert round(0.98 * stats.norm.cdf(2 / math.sqrt(2)) + 0.02 * stats.norm.cdf(-1 / math.sqrt(2)), 2) == 0.91
    rng = np.random.default_rng(3)                                                # the toy, sampled
    correct = rng.random(4000) < 0.40
    conv = rng.random(4000) < 0.02
    scores = np.where(correct, rng.normal(1, 1, 4000), np.where(conv, rng.normal(2, 1, 4000), rng.normal(-1, 1, 4000)))
    assert abs(best_of_n(scores, correct, 16, 4000, rng) - best_of_n_gaussian(correct.mean(), 16)) < 0.03
    assert abs(auc(scores, correct) - 0.91) < 0.02 and best_of_n(scores, correct, 4000, 1, rng) in (0.0, 1.0)
