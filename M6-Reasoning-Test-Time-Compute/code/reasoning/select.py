"""minigpt/reasoning/select.py — choosing one answer from k attempts (M6 build Stages 6–7;
chapter steps 12, 16, 17 and 19).

Without a key (step 12):
  majority_vote        the commonest parsed final answer; ties broken uniformly at random
  maj_at_k             maj@k estimated on measured attempts: votes over k of the n, drawn without replacement
  maj_at_k_exact       step 12's toy answer model: key with p, one systematic wrong answer, the rest scattered
With an imperfect checker (step 16):
  noisy_verifier       accepts a right attempt with 1 - r, a wrong one with q
  select_accepted      submit a random accepted attempt; abstain if none
  verifier_ceiling     p(1 - r) / (p(1 - r) + (1 - p) q), and the closed forms acc(k), U(k)
  checker_at_k         the same rule on measured attempts, by Monte Carlo
With a learned verifier (step 17):
  best_of_n            submit the top-scoring of N measured attempts
  best_of_n_gaussian   step 17's toy verifier, in closed form
All together (step 19):
  selection_table      every selector on the same attempts; the coverage–selection gap

  python reasoning/select.py toy                       # steps 12, 16, 17, 19's tables, reproduced
  python reasoning/select.py --name R110 --out-dir reasoning_out        # Stage 6 on the measured attempts
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root
from reasoning.passk import attempts_path, counts_of, coverage_curve, load_attempts  # noqa: E402


# ------------------------------------------------------------------ the vote
def majority_vote(answers, rng: np.random.Generator):
    """Step 12: the most frequent final answer among the attempts; None votes (no
    parsable answer) are not counted; ties broken uniformly.  None if nothing parsed."""
    vals, cnt = np.unique(np.array([a for a in answers if a is not None]), return_counts=True)
    if len(vals) == 0:
        return None
    best = np.flatnonzero(cnt == cnt.max())
    return vals[rng.choice(best)].item()


def _codes(answers):
    """Infrastructure: answers -> small integer codes; None gets code -1."""
    uniq = sorted({a for a in answers if a is not None})
    look = {a: i for i, a in enumerate(uniq)}
    return np.array([look[a] if a is not None else -1 for a in answers]), uniq


def maj_at_k(answers, key, k: int, trials: int, rng: np.random.Generator) -> float:
    """maj@k on one problem's n measured answers: the share of `trials` votes, each over
    k answers drawn without replacement, that return the key.  k = 1 is exactly c / n."""
    n = len(answers)
    if k == 1:
        return sum(a == key for a in answers) / n
    codes, uniq = _codes(answers)
    if key not in uniq:
        return 0.0
    m, kc = len(uniq), uniq.index(key)
    idx = np.argsort(rng.random((trials, n)), axis=1)[:, :k]          # k of n without replacement, per trial
    c = codes[idx]
    counts = np.zeros((trials, m + 1))
    np.add.at(counts, (np.repeat(np.arange(trials), k), np.where(c.ravel() < 0, m, c.ravel())), 1)
    counts[:, m] = -1                                                 # unparsable attempts never win
    win = np.argmax(counts + 0.5 * rng.random(counts.shape), axis=1)  # integer counts: noise < 1 only breaks ties
    return float(np.mean(win == kc))


def maj_at_k_exact(p: float, k: int, top_wrong: float | None = None) -> float:
    """Step 12's toy answer model, exactly: the key with probability p, one systematic
    wrong answer with w (default 0.4 (1 - p)), and the rest spread so thin that no two
    attempts share a value.  Sum over the counts (key, systematic, scattered)."""
    w = 0.4 * (1 - p) if top_wrong is None else top_wrong
    s = 1 - p - w
    lp, lw, ls = (math.log(x) if x > 0 else -math.inf for x in (p, w, s))
    tot = 0.0
    for c in range(1, k + 1):
        for ww in range(0, k - c + 1):
            sc = k - c - ww
            top = max(c, ww, 1 if sc else 0)
            if c != top:
                continue
            lpr = (math.lgamma(k + 1) - math.lgamma(c + 1) - math.lgamma(ww + 1) - math.lgamma(sc + 1)
                   + c * lp + (ww * lw if ww else 0) + (sc * ls if sc else 0))
            ties = 1 + (ww == top) + (sc if top == 1 else 0)
            tot += math.exp(lpr) / ties
    return tot


# --------------------------------------------------------------- the checker
def noisy_verifier(correct, q: float, r: float, rng: np.random.Generator) -> np.ndarray:
    """Step 16's checker: each right attempt accepted with probability 1 - r, each wrong one with q."""
    correct = np.asarray(correct, dtype=bool)
    u = rng.random(correct.shape)
    return np.where(correct, u >= r, u < q)


def select_accepted(correct, accepted, rng: np.random.Generator):
    """Submit one accepted attempt at random: 1 if it is right, 0 if wrong, None to abstain."""
    ids = np.flatnonzero(accepted)
    if len(ids) == 0:
        return None
    return int(bool(np.asarray(correct)[rng.choice(ids)]))


def verifier_ceiling(p, q: float, r: float = 0.0):
    """Pr[right | accepted] = p(1 - r) / (p(1 - r) + (1 - p) q): what acc(k) approaches."""
    p = np.asarray(p, dtype=float)
    return p * (1 - r) / (p * (1 - r) + (1 - p) * q)


def checker_accuracy(p, k: int, q: float, r: float = 0.0, lam: float | None = None):
    """Step 16's closed forms: acc(k) = ceiling (1 - (1 - a)^k) with a = p(1 - r) + (1 - p) q;
    with lam, the utility U(k) = (1 - (1 - a)^k)(ceiling - lam (1 - ceiling))."""
    p = np.asarray(p, dtype=float)
    a = p * (1 - r) + (1 - p) * q
    ceil, any_acc = verifier_ceiling(p, q, r), 1 - (1 - a) ** k
    return any_acc * ceil if lam is None else any_acc * (ceil - lam * (1 - ceil))


def checker_at_k(correct, k: int, q: float, r: float, trials: int, rng: np.random.Generator) -> tuple[float, float]:
    """The rule on one problem's measured attempts: k of n without replacement, the noisy
    checker, a random accepted one submitted.  -> (P[right], P[wrong]); abstain is the rest."""
    correct = np.asarray(correct, dtype=bool)
    n = len(correct)
    idx = np.argsort(rng.random((trials, n)), axis=1)[:, :k]
    cor = correct[idx]
    acc = noisy_verifier(cor, q, r, rng)
    pick = np.argmax(np.where(acc, rng.random(acc.shape), -1.0), axis=1)
    any_acc = acc.any(axis=1)
    right = any_acc & cor[np.arange(trials), pick]
    return float(right.mean()), float((any_acc & ~cor[np.arange(trials), pick]).mean())


# ---------------------------------------------------------- the learned verifier
def best_of_n(scores, correct, N: int, trials: int, rng: np.random.Generator) -> float:
    """Step 17 on measured attempts: N of the n drawn without replacement, the top score
    submitted.  -> the share of trials in which that attempt is right."""
    scores, correct = np.asarray(scores, float), np.asarray(correct, bool)
    n = len(scores)
    if N >= n:
        return float(correct[np.argmax(scores)])
    idx = np.argsort(rng.random((trials, n)), axis=1)[:, :N]
    top = idx[np.arange(trials), np.argmax(scores[idx], axis=1)]
    return float(correct[top].mean())


_S = np.linspace(-8, 10, 6001)


def best_of_n_gaussian(p: float, N: int, mu_right: float = 1.0, mu_wrong: float = -1.0, mu_conv: float = 2.0,
                       frac_conv: float = 0.02) -> float:
    """Step 17's toy verifier in closed form: right attempts score N(mu_right, 1), wrong ones
    N(mu_wrong, 1) except a fraction frac_conv of convincing ones at N(mu_conv, 1).
    P[top of N is right] = integral of N p f_right(s) G(s)^(N-1) ds, G the score CDF."""
    ds = _S[1] - _S[0]
    G = (p * stats.norm.cdf(_S - mu_right) + (1 - p) * (1 - frac_conv) * stats.norm.cdf(_S - mu_wrong)
         + (1 - p) * frac_conv * stats.norm.cdf(_S - mu_conv))
    return float(np.sum(N * p * stats.norm.pdf(_S - mu_right) * G ** (N - 1)) * ds)


def auc(scores, labels) -> float:
    """Infrastructure: P[a random right attempt outscores a random wrong one], ties half."""
    s, y = np.asarray(scores, float), np.asarray(labels, bool)
    pos, neg = s[y], s[~y]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    r = stats.rankdata(np.concatenate([pos, neg]))
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


# ------------------------------------------------------------------ step 19
def selection_table(data: dict, ks, *, q: float = 0.05, r: float = 0.0, scores=None, trials: int = 400,
                    seed: int = 0) -> dict:
    """Every selector on the same measured attempts: coverage (the exact key), the noisy
    checker, the learned verifier (if scores are given), the vote, and one attempt."""
    rng = np.random.default_rng(seed)
    probs = data["problems"]
    n = data["meta"]["n"]
    counts = counts_of(data)
    rows = {}
    for k in ks:
        row = dict(coverage=float(coverage_curve(counts, n, [k])[0]), one=float(counts.mean() / n))
        row["checker"] = float(np.mean([checker_at_k(d["correct"], k, q, r, trials, rng)[0] for d in probs]))
        row["vote"] = float(np.mean([maj_at_k(d["answers"], d["answer"], k, trials, rng) for d in probs]))
        if scores is not None:
            row["verifier"] = float(np.mean([best_of_n(s, d["correct"], k, trials, rng) for s, d in zip(scores, probs)]))
        rows[k] = row
    return rows


def print_selection_table(rows: dict) -> None:
    cols = [c for c in ("coverage", "checker", "verifier", "vote", "one") if c in next(iter(rows.values()))]
    names = dict(coverage="exact key", checker="checker q", verifier="learned", vote="vote", one="one attempt")
    print("     k " + "".join(f"{names[c]:>12s}" for c in cols) + "   gaps (coverage - selector)")
    for k, row in rows.items():
        gaps = "  ".join(f"{names[c]} {row['coverage'] - row[c]:.3f}" for c in cols[1:])
        print(f"  {k:4d} " + "".join(f"{row[c]:12.3f}" for c in cols) + "   " + gaps)


# ------------------------------------------------------------------ commands
def toy() -> None:
    from reasoning.curve import declared_set, set_coverage
    ps = declared_set(0.5, 1.5)
    print("== step 12: the toy answer model (66: 0.40, 56: 0.24, the rest scattered)")
    for k in (1, 3, 9, 33, 129):
        print(f"  k {k:4d}  P* maj@k {maj_at_k_exact(0.40, k):.3f}  pass@k {1 - 0.6 ** k:.3f}  |  set maj@k "
              f"{np.mean([maj_at_k_exact(p, k) for p in ps]):.3f}  coverage {set_coverage(ps, k)[0]:.3f}")
    print(f"  share of the set whose key is the mode (p > 2/7): {np.mean(ps > 2 / 7):.3f}")
    print("\n== step 16: a checker with q = 0.05, r = 0")
    for name, p in (("R110 direct", 0.08), ("R110 written", 0.40), ("R15 written", 0.10)):
        a = p + (1 - p) * 0.05
        print(f"  {name:13s} p {p:.2f}  a {a:.3f}  ceiling {verifier_ceiling(p, 0.05):.3f}  acc(1,4,16,64) "
              + " ".join(f"{checker_accuracy(p, k, 0.05):.3f}" for k in (1, 4, 16, 64)))
    for k in (1, 4, 16, 64, 256):
        print(f"  set k {k:4d}  coverage {set_coverage(ps, k)[0]:.3f}  checker {np.mean(checker_accuracy(ps, k, 0.05)):.3f}"
              f"  utility at lambda 1 {np.mean(checker_accuracy(ps, k, 0.05, lam=1.0)):.3f}")
    U = {k: np.mean(checker_accuracy(ps, k, 0.05, lam=1.0)) for k in range(1, 257)}
    kb = max(U, key=U.get)
    print(f"  set ceiling {np.mean(verifier_ceiling(ps, 0.05)):.3f} (q 0.01: {np.mean(verifier_ceiling(ps, 0.01)):.3f}, "
          f"q 0.2: {np.mean(verifier_ceiling(ps, 0.2)):.3f}); utility peak {U[kb]:.3f} at k = {kb}")
    print("\n== step 17: the toy learned verifier (right N(+1,1), wrong N(-1,1), 2% of wrong N(+2,1))")
    print(f"  AUC {0.98 * stats.norm.cdf(2 / math.sqrt(2)) + 0.02 * stats.norm.cdf(-1 / math.sqrt(2)):.2f}")
    Ns = (1, 4, 16, 32, 64, 256)
    print("  N      " + "".join(f"{N:>7d}" for N in Ns))
    print("  P*     " + "".join(f"{best_of_n_gaussian(0.40, N):7.3f}" for N in Ns))
    print("  set    " + "".join(f"{np.mean([best_of_n_gaussian(p, N) for p in ps]):7.3f}" for N in Ns))
    print("\n== step 19: every selector on the declared set")
    for k in (1, 4, 16, 64, 256):
        print(f"  k {k:4d}  key {set_coverage(ps, k)[0]:.3f}  checker {np.mean(checker_accuracy(ps, k, 0.05)):.3f}  "
              f"learned {np.mean([best_of_n_gaussian(p, k) for p in ps]):.3f}  vote "
              f"{np.mean([maj_at_k_exact(p, k) for p in ps]):.3f}  one {ps.mean():.3f}")


def stage6(name: str, out_dir: str, q: float, trials: int, seed: int) -> None:
    data = load_attempts(attempts_path(out_dir, name))
    probs, n = data["problems"], data["meta"]["n"]
    rng = np.random.default_rng(seed)
    counts = counts_of(data)
    pbar = counts.mean() / n
    print(f"{name}: {len(probs)} problems x {n} measured attempts; mean p-hat {pbar:.3f}")

    print("\n== step 12: the answers the vote sees (two problems: one easy, one hard)")
    order = np.argsort(-counts)
    for i in (order[0], order[len(order) * 3 // 4]):
        d = probs[i]
        vals, cnt = np.unique([str(a) for a in d["answers"]], return_counts=True)
        top = sorted(zip(cnt, vals), reverse=True)[:4]
        print(f"  {d['prompt'].splitlines()[0]!r} key {d['answer']}: " + ", ".join(f"{v} x{c}" for c, v in top))
    mode_is_key = np.mean([majority_vote(d["answers"], rng) == d["answer"] for d in probs])
    print(f"  problems whose measured mode is the key (the vote's limit): {mode_is_key:.3f}; "
          f"unparsable answers {np.mean([a is None for d in probs for a in d['answers']]):.3f}")
    ks = [k for k in (1, 3, 9, 33, 129, 256) if k <= n]
    print(f"\n     k      maj@k   coverage   coverage - vote")
    votes = {}
    for k in ks:
        votes[k] = np.mean([maj_at_k(d["answers"], d["answer"], k, trials, rng) for d in probs])
        cov = coverage_curve(counts, n, [k])[0]
        print(f"  {k:4d}   {votes[k]:8.3f}   {cov:8.3f}   {cov - votes[k]:8.3f}")

    print(f"\n== step 16: a noisy checker, q = {q}, r = 0, on the same attempts")
    ph = counts / n
    print(f"     k   measured acc   closed form from p-hat   wrong submitted   utility (lambda 1)   coverage")
    U = {}
    for k in [k for k in (1, 4, 9, 16, 64, 256) if k <= n]:
        rw = np.array([checker_at_k(d["correct"], k, q, 0.0, trials, rng) for d in probs])
        U[k] = rw[:, 0].mean() - rw[:, 1].mean()
        print(f"  {k:4d}   {rw[:, 0].mean():12.3f}   {np.mean(checker_accuracy(ph, k, q)):22.3f}   {rw[:, 1].mean():15.3f}"
              f"   {U[k]:18.3f}   {coverage_curve(counts, n, [k])[0]:8.3f}")
    print(f"  ceiling from p-hat {np.mean(verifier_ceiling(ph, q)):.3f}; problems with p-hat < q: {np.mean(ph < q):.3f}; "
          f"best k for utility among those measured: {max(U, key=U.get)}")
    ok1 = abs(votes[1] - pbar) < 1e-12
    ok2 = all(votes[k] <= coverage_curve(counts, n, [k])[0] + 0.01 for k in ks)
    k_last = max(U)
    rw = np.array([checker_at_k(d["correct"], k_last, q, 0.0, trials, rng) for d in probs])
    ok3 = abs(rw[:, 0].mean() - np.mean(checker_accuracy(ph, k_last, q))) < 0.03
    print(f"\ngate: maj@1 = mean p-hat {ok1}; vote <= coverage at every k {ok2}; measured checker within 0.03 of the "
          f"closed form at k = {k_last} {ok3} -> {'PASS' if ok1 and ok2 and ok3 else 'FAIL'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="stage6", choices=["stage6", "toy"])
    ap.add_argument("--name", default="R110")
    ap.add_argument("--out-dir", default="reasoning_out")
    ap.add_argument("--q", type=float, default=0.05)
    ap.add_argument("--trials", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.cmd == "toy":
        toy()
    else:
        stage6(a.name, a.out_dir, a.q, a.trials, a.seed)


if __name__ == "__main__":
    main()
