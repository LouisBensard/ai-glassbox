"""minigpt/eval/arena.py — votes to ratings, and what selection does to them (chapter steps 14–15; build Stage 8).

  bradley_terry        maximum-likelihood strengths β from battles (ties = half a win), with optional
                       style features (style control) and an anchor model fixed at 0
  elo                  R = R₀ + (400 / ln 10)·β
  bootstrap_ratings    resample battles with replacement, refit, 2.5th–97.5th percentiles
  best_of_n_inflation  m_N = E[max of N standard normals], by numerical integration
  simulate_best_of_n   the same selection simulated, as a check
  mini_arena           M4's four checkpoints, every pair judged in both orders on the same prompts

Usage (from the repo root):
  python eval/arena.py --m-table
  python eval/arena.py --runs eval_out/golden_runs/{base,sft,dpo,grpo-exact-kl0.04} --items eval/golden/private/items.jsonl
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import random
import sys
from statistics import NormalDist

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root

ELO_PER_LOGIT = 400 / math.log(10)            # 173.7: natural log-odds to Elo points


def _solve(A: list[list[float]], b: list[float]) -> list[float]:
    """Gaussian elimination with partial pivoting (small systems only)."""
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c]))
        M[c], M[p] = M[p], M[c]
        for r in range(c + 1, n):
            f = M[r][c] / M[c][c]
            for k in range(c, n + 1):
                M[r][k] -= f * M[c][k]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        x[r] = (M[r][n] - sum(M[r][k] * x[k] for k in range(r + 1, n))) / M[r][r]
    return x


def bradley_terry(battles: list[dict], models: list[str], *, anchor: str | None = None, n_features: int = 0,
                  ridge: float = 1e-4, iters: int = 50) -> dict:
    """battles: {i, j, y, x?} — i, j model names, y ∈ {0, ½, 1} with 1 meaning i preferred, x the style-feature
    differences (s_i − s_j) when n_features > 0.  logit P(i ≻ j) = β_i − β_j + θ·x.  Newton's method; a tiny
    ridge keeps a model that never lost (or never won) finite.  The anchor's β is fixed at 0."""
    anchor = anchor or models[0]
    free = [m for m in models if m != anchor]
    pos = {m: k for k, m in enumerate(free)}
    P = len(free) + n_features
    w = [0.0] * P

    def design(b):
        v = [0.0] * P
        if b["i"] in pos:
            v[pos[b["i"]]] += 1
        if b["j"] in pos:
            v[pos[b["j"]]] -= 1
        for k in range(n_features):
            v[len(free) + k] = b["x"][k]
        return v
    X = [design(b) for b in battles]
    for _ in range(iters):
        g = [-ridge * wk for wk in w]
        H = [[(ridge if r == c else 0.0) for c in range(P)] for r in range(P)]
        for v, b in zip(X, battles):
            z = sum(a * c for a, c in zip(v, w))
            p = 1 / (1 + math.exp(-z)) if z >= 0 else math.exp(z) / (1 + math.exp(z))
            for r in range(P):
                g[r] += (b["y"] - p) * v[r]
                if v[r]:
                    for c in range(P):
                        H[r][c] += p * (1 - p) * v[r] * v[c]
        step = _solve(H, g)
        w = [a + s for a, s in zip(w, step)]
        if max(abs(s) for s in step) < 1e-9:
            break
    beta = {anchor: 0.0, **{m: w[pos[m]] for m in free}}
    return dict(beta=beta, theta=w[len(free):], anchor=anchor, n=len(battles))


def elo(beta: dict, R0: float = 1000.0) -> dict:
    return {m: R0 + ELO_PER_LOGIT * b for m, b in beta.items()}


def bootstrap_ratings(battles: list[dict], models: list[str], *, B: int = 200, seed: int = 0, **kw) -> dict:
    rng = random.Random(seed)
    draws = {m: [] for m in models}
    for _ in range(B):
        sample = [rng.choice(battles) for _ in battles]
        r = elo(bradley_terry(sample, models, **kw)["beta"])
        for m in models:
            draws[m].append(r[m])
    return {m: (sorted(v)[int(0.025 * B)], sorted(v)[int(0.975 * B) - 1]) for m, v in draws.items()}


def best_of_n_inflation(N: int, *, lo: float = -8.0, hi: float = 8.0, steps: int = 4000) -> float:
    """m_N = ∫ z · N φ(z) Φ(z)^(N−1) dz, by the trapezoid rule: the expected maximum of N standard normals."""
    nd = NormalDist()
    h = (hi - lo) / steps
    tot = 0.0
    for k in range(steps + 1):
        z = lo + k * h
        f = z * N * nd.pdf(z) * nd.cdf(z) ** (N - 1)
        tot += f * (0.5 if k in (0, steps) else 1.0)
    return tot * h


def simulate_best_of_n(N: int, sigma: float = 1.0, reps: int = 20000, seed: int = 0) -> float:
    rng = random.Random(seed)
    return sum(max(rng.gauss(0, sigma) for _ in range(N)) for _ in range(reps)) / reps


def mini_arena(run_dirs: list[str], items_path: str, *, force_stub: bool = False, length_feature: bool = True,
               B: int = 200, out: str = "eval_out/arena") -> dict:
    """Every pair of checkpoints, on every prompt where their outputs differ, judged in both orders;
    each debiased verdict is one battle.  Ratings raw and with length as a style feature."""
    from eval.items import load_jsonl
    from eval.judge import StubJudge, get_judge, judge_both_orders
    from eval.runner import load_run
    from eval.scorers import cut, score_item
    items = {it.id: it for it in load_jsonl(items_path)}
    runs = []
    for d in run_dirs:
        man, recs = load_run(d)
        runs.append((man["stage"], {r["id"]: cut(r["output"]).strip() for r in recs if r["sample"] == "greedy"}))
    models = [m for m, _ in runs]
    judge = get_judge(force_stub=force_stub, stub_kwargs=dict(position_bias=0.6, gamma=0.05, tie_band=0.3, seed=0))
    if isinstance(judge, StubJudge):        # the stub's declared taste: items a rule can mark count, plus length
        def q(question, ans, meta):
            it = items.get(meta.get("item"))
            if it is None or it.scorer == "rubric":
                return 0.25 * min(len(ans.split()), 12) / 12
            return float(bool(score_item(it, ans)))
        judge.quality = q
    battles = []
    for (ma, oa), (mb, ob) in itertools.combinations(runs, 2):
        pairs = [dict(id=f"{ma}|{mb}|{iid}", question=items[iid].prompt, a=oa[iid], b=ob[iid],
                      meta_a=dict(item=iid), meta_b=dict(item=iid)) for iid in items if oa.get(iid) != ob.get(iid)]
        for p, r in zip(pairs, judge_both_orders(judge, pairs)):
            c = r["chosen1"] if r["chosen1"] == r["chosen2"] else "tie"
            y = 1.0 if c == "a" else 0.0 if c == "b" else 0.5
            battles.append(dict(i=ma, j=mb, y=y, x=[len(p["a"].split()) - len(p["b"].split())]))
    raw = bradley_terry(battles, models)
    style = bradley_terry(battles, models, n_features=1) if length_feature else None
    ci = bootstrap_ratings(battles, models, B=B)
    res = dict(models=models, n_battles=len(battles), elo=elo(raw["beta"]), ci=ci,
               elo_style=elo(style["beta"]) if style else None, theta_length=style["theta"][0] if style else None,
               judge=judge.describe())
    os.makedirs(out, exist_ok=True)
    json.dump(res, open(os.path.join(out, "arena.json"), "w"), indent=1, default=str)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--m-table", action="store_true")
    ap.add_argument("--runs", nargs="+")
    ap.add_argument("--items")
    ap.add_argument("--stub", action="store_true")
    ap.add_argument("--out", default="eval_out/arena")
    a = ap.parse_args()
    if a.m_table:
        print("| N | m_N (integral) | m_N (20,000 simulated selections) |")
        print("|---|---:|---:|")
        for N in (1, 3, 10, 27, 50):
            m = best_of_n_inflation(N)
            print(f"| {N} | {0.0 if abs(m) < 5e-4 else m:.3f} | {simulate_best_of_n(N):.3f} |")
    if a.runs:
        r = mini_arena(a.runs, a.items, force_stub=a.stub, out=a.out)
        print(f"{r['n_battles']} battles among {len(r['models'])} checkpoints; anchor {r['models'][0]} = 1000")
        print("| checkpoint | Elo | 95% bootstrap | Elo, length as a style feature |")
        print("|---|---:|---|---:|")
        for m in r["models"]:
            lo, hi = r["ci"][m]
            print(f"| {m} | {r['elo'][m]:.0f} | [{lo:.0f}, {hi:.0f}] | {r['elo_style'][m]:.0f} |")
        print(f"θ_length = {r['theta_length']:+.3f} log-odds per word of length difference")


if __name__ == "__main__":
    main()
