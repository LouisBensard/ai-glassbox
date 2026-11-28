"""minigpt/eval/stats.py — M7 Stage 3: the statistics of Part 6 (steps 4, 16–22), standard library only.

  standard_error, wald_interval            step 16
  wilson_interval, beta_interval           step 17 (beta_interval: Clopper–Pearson or Jeffreys)
  coverage, simulate_coverage              step 17's coverage table, exactly and by simulation
  paired_difference, mcnemar_exact         step 18
  clustered_se, design_effect, icc_from_rates   step 19
  variance_components                      step 20, from run manifests
  mde, sample_size                         step 21
  holm                                     step 22
  ceiling_adjust                           step 4

No scipy: binomial tails are sums in log space; the beta quantiles invert
the regularised incomplete beta function (continued fraction) by bisection.

Usage (from the repo root):
  python eval/stats.py --chapter                     # every Part 6 number recomputed, against the chapter
  python eval/stats.py --coverage --simulate 20000   # step 17's table, exact and simulated
  python eval/stats.py --compare eval_out/runs/{base,sft,dpo,grpo}_greedy --items eval_out/items_c150_smoke.jsonl
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics as st
import sys
from collections import defaultdict
from statistics import NormalDist

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root

_N = NormalDist()


def z(conf: float = 0.95) -> float:
    return _N.inv_cdf(0.5 + conf / 2)


# ------------------------------------------------------------- step 16
def standard_error(x: int, n: int) -> float:
    p = x / n
    return math.sqrt(p * (1 - p) / n)


def wald_interval(x: int, n: int, conf: float = 0.95) -> tuple[float, float]:
    p, h = x / n, z(conf) * standard_error(x, n)
    return max(0.0, p - h), min(1.0, p + h)


# ------------------------------------------------------------- step 17
def wilson_interval(x: int, n: int, conf: float = 0.95) -> tuple[float, float]:
    zz = z(conf)
    p = x / n
    den = 1 + zz * zz / n
    mid = (p + zz * zz / (2 * n)) / den
    h = zz * math.sqrt(p * (1 - p) / n + zz * zz / (4 * n * n)) / den
    return max(0.0, mid - h), min(1.0, mid + h)


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the incomplete beta (modified Lentz)."""
    tiny, qab, qap, qam = 1e-300, a + b, a + 1, a - 1
    c, d = 1.0, 1 - qab * x / qap
    d = 1 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 400):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1 + aa * d; d = 1 / (d if abs(d) > tiny else tiny)
        c = 1 + aa / c; c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1 + aa * d; d = 1 / (d if abs(d) > tiny else tiny)
        c = 1 + aa / c; c = c if abs(c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1) < 1e-14:
            break
    return h


def betainc(a: float, b: float, x: float) -> float:
    """Regularised incomplete beta I_x(a, b): the Beta(a, b) distribution function at x."""
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    lb = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    if x < (a + 1) / (a + b + 2):
        return math.exp(lb) * _betacf(a, b, x) / a
    return 1 - math.exp(lb) * _betacf(b, a, 1 - x) / b


def beta_ppf(q: float, a: float, b: float) -> float:
    lo, hi = 0.0, 1.0
    for _ in range(100):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if betainc(a, b, mid) < q else (lo, mid)
    return (lo + hi) / 2


def beta_interval(x: int, n: int, conf: float = 0.95, kind: str = "clopper-pearson") -> tuple[float, float]:
    """Clopper–Pearson: Beta(α/2; x, n−x+1) to Beta(1−α/2; x+1, n−x).
    Jeffreys: quantiles of Beta(x+½, n−x+½), with 0 / 1 at the edges."""
    al = 1 - conf
    if kind == "clopper-pearson":
        lo = 0.0 if x == 0 else beta_ppf(al / 2, x, n - x + 1)
        hi = 1.0 if x == n else beta_ppf(1 - al / 2, x + 1, n - x)
    elif kind == "jeffreys":
        lo = 0.0 if x == 0 else beta_ppf(al / 2, x + 0.5, n - x + 0.5)
        hi = 1.0 if x == n else beta_ppf(1 - al / 2, x + 0.5, n - x + 0.5)
    else:
        raise ValueError(kind)
    return lo, hi


RULES = {"wald": wald_interval, "wilson": wilson_interval,
         "clopper-pearson": lambda x, n, conf=0.95: beta_interval(x, n, conf, "clopper-pearson"),
         "jeffreys": lambda x, n, conf=0.95: beta_interval(x, n, conf, "jeffreys")}


def binom_pmf(k: int, n: int, p: float) -> float:
    if p in (0.0, 1.0):
        return float(k == (0 if p == 0 else n))
    return math.exp(math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
                    + k * math.log(p) + (n - k) * math.log1p(-p))


def binom_cdf(k: int, n: int, p: float) -> float:
    return min(1.0, sum(binom_pmf(i, n, p) for i in range(0, k + 1)))


def _intervals(rule: str, n: int, p: float, conf: float) -> dict[int, tuple[float, float]]:
    """The rule's interval for every count that has non-negligible probability."""
    f = RULES[rule]
    return {x: f(x, n, conf) for x in range(n + 1) if binom_pmf(x, n, p) > 1e-15}


def coverage(rule: str, n: int, p: float, conf: float = 0.95) -> float:
    """Exact: the probability, over X ~ Binomial(n, p), that the rule's interval contains p."""
    return sum(binom_pmf(x, n, p) for x, (lo, hi) in _intervals(rule, n, p, conf).items() if lo <= p <= hi)


def simulate_coverage(rule: str, n: int, p: float, reps: int = 20000, seed: int = 0, conf: float = 0.95) -> float:
    """The same probability estimated by drawing: each rep simulates n Bernoulli(p)
    answers, counts the correct ones, builds the interval and checks it."""
    rng, f = random.Random(seed), RULES[rule]
    cache, hits = {}, 0
    for _ in range(reps):
        x = sum(rng.random() < p for _ in range(n))
        if x not in cache:
            cache[x] = f(x, n, conf)
        lo, hi = cache[x]
        hits += lo <= p <= hi
    return hits / reps


# ------------------------------------------------------------- step 18
def paired_difference(old: list[int], new: list[int], conf: float = 0.95) -> dict:
    """Same items, two models.  b: old wrong, new right; c: old right, new wrong.
    Δ = mean(new − old); SE from the per-item differences d_i (population variance, as in step 18)."""
    assert len(old) == len(new) and old
    n = len(old)
    d = [y - x for x, y in zip(old, new)]
    b, c = sum(v == 1 for v in d), sum(v == -1 for v in d)
    delta = sum(d) / n
    s2 = sum(v * v for v in d) / n - delta * delta
    se = math.sqrt(s2 / n)
    zz = z(conf)
    return dict(n=n, b=b, c=c, both_right=sum(x == y == 1 for x, y in zip(old, new)), delta=delta, se=se,
                z=delta / se if se else float("nan"), wald=(delta - zz * se, delta + zz * se),
                p_normal=2 * (1 - _N.cdf(abs(delta / se))) if se else float("nan"))


def mcnemar_exact(b: int, c: int, n: int | None = None, conf: float = 0.95) -> dict:
    """Exact two-sided test of θ = b/(b+c) = ½ given the b + c discordant items:
    p = min(1, 2 P(X <= min(b, c))), X ~ Binomial(b + c, ½).  With n, also Δ's
    interval from θ's Clopper–Pearson interval: Δ = ((b + c)/n)(2θ − 1)."""
    m = b + c
    if m == 0:
        return dict(p=1.0, theta=float("nan"), theta_ci=(0.0, 1.0), delta_ci=None, z=0.0)
    p = min(1.0, 2 * binom_cdf(min(b, c), m, 0.5))
    lo, hi = beta_interval(b, m, conf)
    out = dict(p=p, theta=b / m, theta_ci=(lo, hi), z=(b - c) / math.sqrt(m), delta_ci=None)
    if n:
        out["delta_ci"] = (m / n * (2 * lo - 1), m / n * (2 * hi - 1))
    return out


# ------------------------------------------------------------- step 19
def clustered_se(scores: list[float], clusters: list) -> dict:
    """SE from cluster totals of deviations: (1/N) sqrt(Σ_g (Σ_{i∈g} (s_i − s̄))²)."""
    N = len(scores)
    mean = sum(scores) / N
    tot = defaultdict(float)
    for s, g in zip(scores, clusters):
        tot[g] += s - mean
    cl = math.sqrt(sum(v * v for v in tot.values())) / N
    naive = math.sqrt(mean * (1 - mean) / N)
    de = (cl / naive) ** 2 if naive else float("nan")
    return dict(mean=mean, N=N, G=len(tot), naive_se=naive, clustered_se=cl, design_effect=de, n_eff=N / de)


def design_effect(m: float, rho: float) -> float:
    return 1 + (m - 1) * rho


def icc_from_rates(rates: list[float], m: int | None = None) -> dict:
    """Clusters = items answered m times with true rates p_i: ρ = Var(p_i)/(p̄(1−p̄)), the floor sqrt(Var/G)."""
    G = len(rates)
    pbar = sum(rates) / G
    var = sum(r * r for r in rates) / G - pbar * pbar
    rho = var / (pbar * (1 - pbar))
    out = dict(pbar=pbar, var=var, rho=rho, floor=math.sqrt(var / G))
    if m:
        de = design_effect(m, rho)
        naive = math.sqrt(pbar * (1 - pbar) / (G * m))
        out.update(design_effect=de, naive_se=naive, clustered_se=naive * math.sqrt(de), n_eff=G * m / de)
    return out


# ------------------------------------------------------------- step 20
def variance_components(results: list[dict], factor: str) -> dict:
    """results: [{"factors": {...}, "score": x}, ...].  Runs that agree on every
    factor except `factor` form a group; report the spread of scores within it.
    sd is the sample standard deviation (step 20's σ̂_factor)."""
    groups = defaultdict(list)
    for r in results:
        rest = tuple(sorted((k, json.dumps(v, sort_keys=True)) for k, v in r["factors"].items() if k != factor))
        groups[rest].append((r["factors"].get(factor), r["score"]))
    out = []
    for rest, rows in groups.items():
        if len(rows) < 2:
            continue
        s = [x for _, x in rows]
        out.append(dict(levels=[lv for lv, _ in rows], scores=s, range=max(s) - min(s), sd=st.stdev(s)))
    return dict(factor=factor, groups=out)


# ------------------------------------------------------------- step 21
def mde(n: int, a1: float = 0.5, a2: float | None = None, *, pi_d: float | None = None,
        alpha: float = 0.05, power: float = 0.8) -> float:
    """Smallest true difference detected with the stated power: (z_{1−α/2} + z_power) × SE.
    Unpaired SE uses a1(1−a1) + a2(1−a2) (a2 defaults to a1); paired uses π_d."""
    k = _N.inv_cdf(1 - alpha / 2) + _N.inv_cdf(power)
    if pi_d is not None:
        return k * math.sqrt(pi_d / n)
    a2 = a1 if a2 is None else a2
    return k * math.sqrt((a1 * (1 - a1) + a2 * (1 - a2)) / n)


def sample_size(delta: float, a1: float | None = None, a2: float | None = None, *, pi_d: float | None = None,
                alpha: float = 0.05, power: float = 0.8) -> float:
    """Items needed to detect Δ (step 21, inverted).  Returned unrounded; round up to use it."""
    k2 = (_N.inv_cdf(1 - alpha / 2) + _N.inv_cdf(power)) ** 2
    if pi_d is not None:
        return k2 * pi_d / delta ** 2
    return k2 * (a1 * (1 - a1) + a2 * (1 - a2)) / delta ** 2


# ------------------------------------------------------------- step 22
def holm(pvals: list[float], alpha: float = 0.05) -> list[dict]:
    """Holm's step-down procedure.  Returns, in input order, each p-value, its
    Holm-adjusted value max_{i<=j} min(1, (m−i+1) p_(i)), and the decision."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj, running, stopped = [0.0] * m, 0.0, False
    reject = [False] * m
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[i]))
        adj[i] = running
        if not stopped and pvals[i] <= alpha / (m - rank):
            reject[i] = True
        else:
            stopped = True
    return [dict(p=pvals[i], adjusted=adj[i], reject=reject[i], threshold=alpha / (m - order.index(i)))
            for i in range(m)]


def fwer(m: int, alpha: float = 0.05) -> float:
    return 1 - (1 - alpha) ** m


# -------------------------------------------------------------- step 4
def ceiling_adjust(observed: float, e: float) -> dict:
    """Honest ceiling 1 − e; if observed exceeds it, the least key-matching rate on broken items."""
    ceiling = 1 - e
    return dict(ceiling=ceiling, min_a_b=max(0.0, (observed - ceiling) / e) if e else None,
                above=observed > ceiling)


# ------------------------------------------------------------- command line
def _chapter() -> None:
    """Every Part 6 number, recomputed; the chapter's value in brackets."""
    print("step 16  SE DPO 15/150 %.4f [0.0245]  GRPO 24/150 %.4f [0.0299]" % (standard_error(15, 150), standard_error(24, 150)))
    print("         Wald DPO [%.3f, %.3f] [0.052, 0.148]  GRPO [%.3f, %.3f] [0.101, 0.219]" % (*wald_interval(15, 150), *wald_interval(24, 150)))
    se = math.hypot(standard_error(15, 150), standard_error(24, 150))
    print("         unpaired gap SE %.4f [0.0387]  z %.2f [1.55]  p %.2f [0.12]" % (se, 0.06 / se, 2 * (1 - _N.cdf(0.06 / se))))
    print("step 17  exact coverage of 95% rules (wald / wilson / clopper-pearson / jeffreys):")
    for n, p, ch in [(5, .2, "0.666/0.942/0.993/0.942"), (20, .1, "0.876/0.957/0.989/0.957"), (60, .07, "0.921/0.964/0.964/0.964"),
                     (150, .1, "0.926/0.960/0.972/0.944"), (1000, .1, "0.953/0.949/0.955/0.949")]:
        print(f"         n {n:4d} a {p:<4} " + "/".join(f"{coverage(r, n, p):.3f}" for r in RULES) + f"  [{ch}]")
    for x, n in [(15, 150), (24, 150), (1, 5), (2, 5), (0, 5)]:
        print(f"         {x}/{n}: Wilson [%.3f, %.3f]  CP [%.3f, %.3f]" % (*wilson_interval(x, n), *beta_interval(x, n)))
    print("         [chapter Wilson: [0.062, 0.158] [0.110, 0.227] [0.036, 0.624] [0.118, 0.769] [0, 0.434];"
          " CP: [0.057, 0.160] [0.105, 0.229] [0.005, 0.716] [0.053, 0.853] [0, 0.522]]")
    old = [0] * 14 + [1] * 5 + [1] * 10 + [0] * 121           # 14 vs 5 discordant, 10 both right
    new = [1] * 14 + [0] * 5 + [1] * 10 + [0] * 121
    d, t = paired_difference(old, new), mcnemar_exact(14, 5, n=150)
    print("step 18  b 14 c 5: Δ %.3f [0.060]  paired SE %.4f [0.0286]  z %.2f [2.09]  p %.3f [0.036]  Wald [%.3f, %.3f] [0.004, 0.116]"
          % (d["delta"], d["se"], d["z"], d["p_normal"], *d["wald"]))
    print("         McNemar z %.2f [2.06]  exact p %.4f [0.0636]  θ %.3f CP [%.3f, %.3f] [0.488, 0.909]  Δ ∈ [%.3f, %.3f] [−0.003, 0.103]"
          % (t["z"], t["p"], t["theta"], *t["theta_ci"], *t["delta_ci"]))
    print("         no-twin b 1 c 2: p %.2f [1.0]   twin b 13 c 3: p %.3f [0.021]" % (mcnemar_exact(1, 2)["p"], mcnemar_exact(13, 3)["p"]))
    rates = [0.75] * 16 + [0.3] * 12 + [0.04] * 110 + [0.0] * 12
    r = icc_from_rates(rates, m=5)
    pass5 = sum(1 - (1 - q) ** 5 for q in rates) / 150
    print("step 19  p̄ %.4f [0.133] pass@5 %.3f [0.309] Var %.4f [0.0506] ρ %.3f [0.438] DE %.2f [2.75] naive %.4f [0.0124]"
          " clustered %.4f [0.0206] N_eff %.0f [273] floor %.4f [0.0184]"
          % (r["pbar"], pass5, r["var"], r["rho"], r["design_effect"], r["naive_se"], r["clustered_se"], r["n_eff"], r["floor"]))
    vc = variance_components([dict(factors=dict(seed=s), score=g) for s, g in zip(range(1, 6), [3, 12, 1, 9, 7])], "seed")
    print("step 20  sampling-seed gaps +3/+12/+1/+9/+7: sd %.1f [4.4]" % vc["groups"][0]["sd"])
    print("step 21  unpaired MDE a .5/.9: " + "; ".join(f"{n} {mde(n, .5):.3f}/{mde(n, .9):.3f}" for n in (30, 60, 150, 198, 500, 1319, 12032)))
    print("         [30 0.362/0.217; 60 0.256/0.153; 150 0.162/0.097; 198 0.141/0.084; 500 0.089/0.053; 1319 0.055/0.033; 12032 0.018/0.011]")
    print("         paired MDE π_d 19/150: %.3f [0.081]  n for 0.06: paired %.1f [276]  unpaired %.1f [489]"
          % (mde(150, pi_d=19 / 150), sample_size(0.06, pi_d=19 / 150), sample_size(0.06, 0.10, 0.16)))
    h = holm([0.00012, 0.0075, 0.0636])
    print("step 22  exact p: base→SFT %.5f [0.00012]  SFT→DPO %.4f [0.0075]" % (mcnemar_exact(20, 2)["p"], mcnemar_exact(15, 3)["p"]))
    print("         Holm adjusted " + " / ".join(f"{x['adjusted']:.5f}" for x in h) + " [0.00036 / 0.015 / 0.064]  decisions "
          + " ".join("reject" if x["reject"] else "retain" for x in h) + " [reject reject retain]")
    tw = mcnemar_exact(13, 3)["p"]
    hf = holm([tw, 0.0636, 1.0])
    print("         forking path (twin %.4f, overall 0.0636, no twin 1.0): adjusted " % tw
          + " / ".join(f"{x['adjusted']:.3f}" for x in hf) + " [0.064 / 0.127 / 1]; "
          + " ".join("reject" if x["reject"] else "retain" for x in hf) + "  FWER m 9 %.2f [0.37] m 20 %.2f [0.64]" % (fwer(9), fwer(20)))
    print("§6.1     GPQA X 175 vs Y 172 of 198: unpaired SE %.4f [0.0331]  MDE %.3f [0.093]; paired 13 vs 10: exact p %.2f [0.68]  MDE %.3f [0.068]"
          % (math.hypot(standard_error(175, 198), standard_error(172, 198)), mde(198, 175 / 198, 172 / 198),
             mcnemar_exact(13, 10)["p"], mde(198, pi_d=23 / 198)))
    c = ceiling_adjust(0.80, 0.29)
    print("step 4   HLE e 0.29, observed 0.80: ceiling %.2f [0.71]  a_b >= %.2f [0.31]" % (c["ceiling"], c["min_a_b"]))


def _coverage(sim: int) -> None:
    print("| n | a | " + " | ".join(RULES) + " |")
    print("|---|---|" + "---:|" * len(RULES))
    for n, p in [(5, .2), (20, .1), (60, .07), (150, .1), (1000, .1)]:
        cells = []
        for r in RULES:
            c = coverage(r, n, p)
            cells.append(f"{c:.3f}" + (f" (sim {simulate_coverage(r, n, p, sim):.3f})" if sim and n <= 150 else ""))
        print(f"| {n} | {p} | " + " | ".join(cells) + " |")


def _compare(run_dirs: list[str], items_path: str, alpha: float, cluster: str) -> None:
    """Adjacent checkpoints on the same items: counts with Wilson intervals,
    exact paired tests, the family declared before any test (Holm over it),
    and the same comparison with repeated problems treated as one cluster."""
    from eval.items import load_jsonl
    from eval.runner import load_run
    from eval.scorers import item_marks
    items = load_jsonl(items_path)
    runs = [(load_run(d)[0]["stage"], item_marks(items, load_run(d)[1])) for d in run_dirs]
    ids = [it.id for it in items if it.id in runs[0][1]]
    print(f"family declared before testing: {len(runs) - 1} adjacent comparisons "
          + ", ".join(f"{runs[i - 1][0]}→{runs[i][0]}" for i in range(1, len(runs))) + f"; Holm at α = {alpha}")
    print("\n| checkpoint | correct | accuracy | Wilson 95% |")
    print("|---|---:|---:|---|")
    for name, mk in runs:
        x = sum(mk[i] for i in ids)
        lo, hi = wilson_interval(x, len(ids))
        print(f"| {name} | {x} / {len(ids)} | {x / len(ids):.3f} | [{lo:.3f}, {hi:.3f}] |")
    rows = []
    for i in range(1, len(runs)):
        d = paired_difference([runs[i - 1][1][k] for k in ids], [runs[i][1][k] for k in ids])
        rows.append((f"{runs[i - 1][0]}→{runs[i][0]}", d, mcnemar_exact(d["b"], d["c"], n=d["n"])))
    hl = holm([t["p"] for _, _, t in rows], alpha)
    print("\n| comparison | b vs c | both right | Δ | paired SE | exact p | Holm-adjusted | decision |")
    print("|---|---|---:|---:|---:|---:|---:|---|")
    for (name, d, t), h in zip(rows, hl):
        print(f"| {name} | {d['b']} vs {d['c']} | {d['both_right']} | {d['delta']:+.3f} | {d['se']:.4f} | {t['p']:.4g} |"
              f" {h['adjusted']:.4g} | {'reject' if h['reject'] else 'retain'} |")
    if cluster:
        key = {it.id: it.cluster or it.id for it in items}
        G = len({key[i] for i in ids})
        print(f"\nclusters = distinct problems: {len(ids)} draws, {G} distinct (greedy marks are identical within a cluster)")
        for name, mk in runs:
            r = clustered_se([mk[i] for i in ids], [key[i] for i in ids])
            print(f"  {name:5s} accuracy {r['mean']:.3f}  naive SE {r['naive_se']:.4f}  clustered SE {r['clustered_se']:.4f}"
                  f"  DE {r['design_effect']:.2f}  N_eff {r['n_eff']:.0f}")
        # The exact test needs independent pairs: one row per distinct problem
        # (greedy marks are identical across a problem's repeats, so this loses nothing).
        first = {}
        for i in ids:
            first.setdefault(key[i], i)
        uniq = list(first.values())
        rows_u = []
        for i in range(1, len(runs)):
            d = paired_difference([runs[i - 1][1][k] for k in uniq], [runs[i][1][k] for k in uniq])
            rows_u.append((f"{runs[i - 1][0]}→{runs[i][0]}", d, mcnemar_exact(d["b"], d["c"], n=d["n"])))
        hu = holm([t["p"] for _, _, t in rows_u], alpha)
        print(f"\nthe same family on the {G} distinct problems (one pair per problem)")
        print("| comparison | correct before → after | b vs c | exact p | Holm-adjusted | decision |")
        print("|---|---|---|---:|---:|---|")
        for (name, d, t), h in zip(rows_u, hu):
            before = d["both_right"] + d["c"]
            print(f"| {name} | {before} → {before + d['b'] - d['c']} of {d['n']} | {d['b']} vs {d['c']} | {t['p']:.4g} |"
                  f" {h['adjusted']:.4g} | {'reject' if h['reject'] else 'retain'} |")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--chapter", action="store_true")
    ap.add_argument("--coverage", action="store_true")
    ap.add_argument("--simulate", type=int, default=0)
    ap.add_argument("--compare", nargs="+")
    ap.add_argument("--items")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--cluster-by-problem", action="store_true")
    a = ap.parse_args()
    if a.chapter:
        _chapter()
    if a.coverage:
        _coverage(a.simulate)
    if a.compare:
        _compare(a.compare, a.items, a.alpha, a.cluster_by_problem)
