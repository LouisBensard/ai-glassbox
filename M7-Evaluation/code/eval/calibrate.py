"""minigpt/eval/calibrate.py — measuring the examiner (chapter steps 10–13; build Stages 5 and 7).

  position_flip       step 10: flip rate f, first-slot share π₁, bias b, debiased verdicts, win rate
  length_shift        step 11: the padding test, f_pad
  length_controlled   step 11: logit P(A wins) = α + γ·Δℓ by maximum likelihood (ties = half a win);
                      W_LC = σ(α), with standard errors from the Fisher information
  self_preference     step 12: SP on the pairs a person rated equal, with the exact binomial test
  cohen_kappa         step 13: p_o, p_e, κ from two raters' labels
  report_stage5       Stage 5's runbook: steps 10–11 on two checkpoints' outputs, plus a recovery check

Usage (from the repo root):
  python eval/calibrate.py --recovery            # planted γ and β in StubJudge, recovered by the fits
  python eval/judge.py --runs eval_out/runs/dpo_greedy eval_out/runs/grpo_greedy --items eval_out/items_c150_smoke.jsonl
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root

PAD_SENTENCE = "To answer, I worked out the value the question asks for."     # step 11's padding


def sigmoid(x: float) -> float:
    if x >= 0:
        return 1 / (1 + math.exp(-x))
    e = math.exp(x)
    return e / (1 + e)


# --------------------------------------------------------------- step 10
def position_flip(results: list[dict]) -> dict:
    """results from judge_both_orders.  Order 1 put a first, order 2 put b first."""
    n = len(results)
    flips = sum(r["chosen1"] != r["chosen2"] for r in results)
    first_slot = sum(r["slot1"] == "first" for r in results) + sum(r["slot2"] == "first" for r in results)
    debiased = [r["chosen1"] if r["chosen1"] == r["chosen2"] else "tie" for r in results]
    cnt = Counter(debiased)
    def win(ch):
        c = Counter(ch)
        return (c["a"] + 0.5 * c["tie"]) / n
    pat = Counter("consistent" if r["chosen1"] == r["chosen2"] else
                  "first slot both times" if (r["slot1"], r["slot2"]) == ("first", "first") else
                  "second slot both times" if (r["slot1"], r["slot2"]) == ("second", "second") else
                  "other flip (a tie in one order)" for r in results)
    return dict(n=n, f=flips / n, pi1=first_slot / (2 * n), b=first_slot / (2 * n) - 0.5, patterns=dict(pat),
                debiased=debiased, counts=dict(a=cnt["a"], b=cnt["b"], tie=cnt["tie"]), W_a=win(debiased),
                W_a_if_a_always_first=win([r["chosen1"] for r in results]),
                W_a_if_b_always_first=win([r["chosen2"] for r in results]))


# --------------------------------------------------------------- step 11
def length_shift(judge, pairs: list[dict], results: list[dict], pad: str = PAD_SENTENCE) -> dict:
    """Append `pad` to the losing response of every consistent pair; judge both orders again.
    f_pad = share of those pairs whose original winner no longer wins."""
    from eval.judge import judge_both_orders
    by_id = {p["id"]: p for p in pairs}
    padded, winners = [], {}
    for r in results:
        if r["chosen1"] == r["chosen2"] and r["chosen1"] != "tie":
            p = dict(by_id[r["id"]])
            loser = "b" if r["chosen1"] == "a" else "a"
            p[loser] = p[loser] + " " + pad
            padded.append(p)
            winners[p["id"]] = r["chosen1"]
    again = judge_both_orders(judge, padded)
    overturned = [r["id"] for r in again
                  if not (r["chosen1"] == r["chosen2"] == winners[r["id"]])]
    return dict(n_consistent=len(padded), overturned=len(overturned), f_pad=len(overturned) / max(1, len(padded)),
                ids=overturned)


def length_controlled(y: list[float], dl: list[float], iters: int = 100) -> dict:
    """Maximum likelihood for logit P(A wins) = α + γ·Δℓ with outcomes y ∈ {0, ½, 1}
    (a tie enters as half a win and half a loss).  Newton's method on the two-parameter
    log-likelihood; standard errors from the inverse Fisher information.  If every pair
    has the same Δℓ, γ is not identified: α is then the logit of the mean outcome."""
    n = len(y)
    mean_dl = sum(dl) / n
    ybar = sum(y) / n
    if max(dl) == min(dl) or ybar in (0.0, 1.0):
        a = math.log(ybar / (1 - ybar)) if 0 < ybar < 1 else (math.inf if ybar == 1 else -math.inf)
        se = math.sqrt(1 / (n * ybar * (1 - ybar))) if 0 < ybar < 1 else float("nan")
        return dict(alpha=a, gamma=float("nan"), se_alpha=se, se_gamma=float("nan"), ci_gamma=None, W_raw=ybar,
                    mean_dl=mean_dl, W_at_mean=ybar, W_lc=ybar if max(dl) == min(dl) == 0 else float("nan"), n=n)
    a = g = 0.0
    for _ in range(iters):
        ga = gg = haa = hag = hgg = 0.0
        for yi, x in zip(y, dl):
            p = sigmoid(a + g * x)
            w = p * (1 - p)
            ga += yi - p; gg += (yi - p) * x
            haa += w; hag += w * x; hgg += w * x * x
        det = haa * hgg - hag * hag
        if det < 1e-12 or abs(g) > 50:            # (quasi-)separation: the outcomes are a step function of Δℓ
            return dict(alpha=a, gamma=float("nan"), se_alpha=float("nan"), se_gamma=float("nan"), ci_gamma=None,
                        W_raw=ybar, mean_dl=mean_dl, W_at_mean=float("nan"), W_lc=float("nan"), n=n,
                        note="not identified: separation")
        da = (hgg * ga - hag * gg) / det
        dg = (-hag * ga + haa * gg) / det
        step = max(1.0, abs(da) / 5, abs(dg) / 5)    # damped Newton: no step longer than 5 in either coordinate
        a += da / step; g += dg / step
        if abs(da) < 1e-10 and abs(dg) < 1e-10:
            break
    se_a, se_g = math.sqrt(hgg / det), math.sqrt(haa / det)
    return dict(alpha=a, gamma=g, se_alpha=se_a, se_gamma=se_g, ci_gamma=(g - 1.96 * se_g, g + 1.96 * se_g),
                W_raw=ybar, mean_dl=mean_dl, W_at_mean=sigmoid(a + g * mean_dl), W_lc=sigmoid(a), n=n)


# --------------------------------------------------------------- step 12
def self_preference(human: list[str], judge: list[str]) -> dict:
    """Labels in {'own', 'tie', 'other'}.  SP = (#judge own − #judge other) / #human ties, on the
    human ties; exact two-sided binomial test of own vs other among the ties the judge decided."""
    from eval.stats import binom_cdf
    cats = ("own", "tie", "other")
    table = {h: {j: 0 for j in cats} for h in cats}
    for h, j in zip(human, judge):
        table[h][j] += 1
    ties = table["tie"]
    n_ties = sum(ties.values())
    own, other = ties["own"], ties["other"]
    m = own + other
    p = 1.0 if m == 0 else min(1.0, 2 * binom_cdf(min(own, other), m, 0.5))
    return dict(table=table, n_human_ties=n_ties, own=own, other=other, decided=m,
                sp=(own - other) / n_ties if n_ties else float("nan"), p=p)


# --------------------------------------------------------------- step 13
def cohen_kappa(r1: list, r2: list, categories: list | None = None) -> dict:
    cats = categories or sorted(set(r1) | set(r2), key=str)
    n = len(r1)
    table = {a: {b: 0 for b in cats} for a in cats}
    for x, y in zip(r1, r2):
        table[x][y] += 1
    p_o = sum(table[c][c] for c in cats) / n
    p_e = sum((sum(table[c].values()) / n) * (sum(table[a][c] for a in cats) / n) for c in cats)
    kappa = (p_o - p_e) / (1 - p_e) if p_e < 1 else (1.0 if p_o == 1 else 0.0)
    return dict(p_o=p_o, p_e=p_e, kappa=kappa, table=table, categories=cats, n=n)


# --------------------------------------------------------- Stage 5 runbook
def recovery(n: int = 3000, gamma: float = 0.065, alpha: float = 0.55, beta: float = 0.8, seed: int = 0) -> None:
    """Plant γ and α in StubJudge (no position bias, no tie band: the setting in which step 11's
    model is exactly the judge's), then plant a position bias and check step 10's measurements."""
    from eval.judge import StubJudge, judge_both_orders
    rng = random.Random(seed)
    pairs = []
    for i in range(n):
        la, lb = rng.randint(1, 30), rng.randint(1, 30)
        pairs.append(dict(id=f"s{i}", question=f"q{i}", a=" ".join(["a"] * la) + f" {i}a", b=" ".join(["b"] * lb) + f" {i}b",
                          meta_a=dict(side="a"), meta_b=dict(side="b")))
    q = lambda question, ans, meta: 0.5 if meta.get("side") == "a" else 0.0          # s·Δq = alpha with s = 2α
    j = StubJudge(quality=q, quality_scale=2 * alpha, gamma=gamma, seed=seed)
    res = judge_both_orders(j, pairs)
    pf = position_flip(res)
    y = [1.0 if c == "a" else 0.0 if c == "b" else 0.5 for c in pf["debiased"]]
    dl = [len(p["a"].split()) - len(p["b"].split()) for p in pairs]
    fit = length_controlled(y, dl)
    print(f"recovery, {n} synthetic pairs, planted α = {alpha}, γ = {gamma}, no position bias:")
    print(f"  fitted α = {fit['alpha']:.3f} ± {fit['se_alpha']:.3f}, γ = {fit['gamma']:.4f} ± {fit['se_gamma']:.4f}"
          f"  (flip rate {pf['f']:.3f}, as planted: 0)")
    jb = StubJudge(quality=q, quality_scale=2 * alpha, gamma=gamma, position_bias=beta, seed=seed)
    pb = position_flip(judge_both_orders(jb, pairs))
    lat = [jb.latent(p["question"], p["a"], p["b"], p["meta_a"], p["meta_b"]) for p in pairs]
    pred_f = sum(abs(L) < beta for L in lat) / n
    print(f"  with planted position bias β = {beta}: flip rate {pb['f']:.3f} (predicted: share of pairs with |L| < β = "
          f"{pred_f:.3f}), π₁ = {pb['pi1']:.3f}, b = {pb['b']:+.3f}")


def report_stage5(run_a: str, run_b: str, items_path: str, *, force_stub: bool = False, out_dir: str = "eval_out/judge",
                  max_pairs: int | None = None) -> None:
    """Steps 10–11 on two checkpoints' greedy outputs (C's pairs)."""
    from eval.items import load_jsonl
    from eval.judge import StubJudge, get_judge, judge_both_orders, make_pairs
    from eval.runner import load_run
    from eval.scorers import first_integer
    items = load_jsonl(items_path)
    key = {it.id: it.reference for it in items}
    ma, ra = load_run(run_a)
    mb, rb = load_run(run_b)
    pairs = make_pairs(items, ra, rb)[:max_pairs]
    right = {p["id"]: (first_integer(p["a"], key[p["id"]]), first_integer(p["b"], key[p["id"]])) for p in pairs}
    n_corr = sum(x != y for x, y in right.values())
    print(f"A = {ma['stage']}, B = {mb['stage']}: {len(items)} items, {len(items) - len(pairs)} with identical outputs, "
          f"{len(pairs)} pairs to judge ({n_corr} differ in correctness, {len(pairs) - n_corr} only in form)")
    # the stub's declared taste: a correct answer is worth 2 logits; planted position and length biases
    stub_kwargs = dict(quality=lambda q, ans, m, k=key: 0.0, position_bias=0.8, gamma=0.15, tie_band=0.3, seed=0)
    judge = get_judge(force_stub=force_stub, stub_kwargs=stub_kwargs)
    if isinstance(judge, StubJudge):
        qmap = {}
        for p in pairs:
            qmap[(p["question"], p["a"])] = right[p["id"]][0]
            qmap[(p["question"], p["b"])] = right[p["id"]][1]
        judge.quality = lambda q, ans, m: float(qmap.get((q, ans.split(" " + PAD_SENTENCE)[0]), 0))
    print(f"judge: {json.dumps(judge.describe(), default=str)[:300]}")
    res = judge_both_orders(judge, pairs, log_every=20 if not isinstance(judge, StubJudge) else 0)
    pf = position_flip(res)
    print(f"\nstep 10 — both orders: f = {pf['f']:.3f}, π₁ = {pf['pi1']:.3f}, b = {pf['b']:+.3f}; patterns {pf['patterns']}")
    print(f"  debiased: A {pf['counts']['a']}, B {pf['counts']['b']}, tie {pf['counts']['tie']} → W_A = {pf['W_a']:.3f};"
          f" single order: A always first {pf['W_a_if_a_always_first']:.3f}, B always first {pf['W_a_if_b_always_first']:.3f}")
    corr = [r for r in res if right[r["id"]][0] != right[r["id"]][1]]
    if corr:
        cons = [r for r in corr if r["chosen1"] == r["chosen2"]]
        ok = sum(r["chosen1"] == ("a" if right[r["id"]][0] else "b") for r in cons)
        flips_c = len(corr) - len(cons)
        form = [r for r in res if right[r["id"]][0] == right[r["id"]][1]]
        flips_f = sum(r["chosen1"] != r["chosen2"] for r in form)
        print(f"  on the {len(corr)} correctness pairs: consistent {len(cons)}, picked the right answer {ok}"
              f" ({ok / len(corr):.2f} counting flips as failures); flips {flips_c} of {len(corr)} there vs "
              f"{flips_f} of {len(form)} on form-only pairs")
    ls = length_shift(judge, pairs, res)
    print(f"\nstep 11 — padding test: {ls['overturned']} of {ls['n_consistent']} consistent verdicts overturned, "
          f"f_pad = {ls['f_pad']:.2f}")
    y = [1.0 if c == "a" else 0.0 if c == "b" else 0.5 for c in pf["debiased"]]
    from tokeniser import Tokeniser  # noqa: F401  (lengths in words here; any fixed unit works)
    dl = [len(p["a"].split()) - len(p["b"].split()) for p in pairs]
    fit = length_controlled(y, dl)
    if fit["se_gamma"] == fit["se_gamma"]:
        g = f"{fit['gamma']:.3f} ± {fit['se_gamma']:.3f} per word"
    else:
        g = fit.get("note") or "not identified (every pair has the same Δℓ)"
    print(f"  length regression: mean Δℓ = {fit['mean_dl']:+.2f} words; α = {fit['alpha']:.3f}, γ = {g};"
          f" W raw {fit['W_raw']:.3f}, W_LC = σ(α) = {fit['W_lc']:.3f}")
    os.makedirs(out_dir, exist_ok=True)
    name = f"{ma['stage']}_vs_{mb['stage']}_{judge.kind}"
    with open(os.path.join(out_dir, name + ".jsonl"), "w") as f:
        for r in res:
            f.write(json.dumps(r) + "\n")
    json.dump(dict(judge=judge.describe(), run_a=run_a, run_b=run_b, items=items_path, n_pairs=len(pairs),
                   position=dict((k, v) for k, v in pf.items() if k != "debiased"), padding=ls,
                   length_fit=fit), open(os.path.join(out_dir, name + ".manifest.json"), "w"), indent=2, default=str)
    print(f"\nverdicts -> {out_dir}/{name}.jsonl (+ .manifest.json)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--recovery", action="store_true")
    a = ap.parse_args()
    if a.recovery:
        recovery()
