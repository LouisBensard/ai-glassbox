"""minigpt/reasoning/strategy.py — choosing a strategy for a workload (M6 build Stage 9; chapter step 22).

A strategy is (generator, k, schedule, selector, abstain rule).  For a workload — a value V
for a right answer, a cost lambda V for a wrong one, a latency budget L, the checks that
exist — each strategy is scored by

    utility = right - lambda * wrong - cost / V        (per problem, in units of V)

subject to latency <= L.  Abstaining scores 0.

  evaluate_strategy  one strategy on one workload: latency (step 14's model, or rounds x one
                     attempt when sequential), right, wrong, cost, utility
  choose_strategy    every candidate in the grid; the best feasible one; and, for comparison,
                     the per-difficulty allocation with an oracle for each problem's ceiling

Selectors: 'one' (submit a single attempt), 'vote' (step 12), 'checker' (step 16: submit an
accepted attempt, abstain if none), 'learned' (step 17: best-of-k by the verifier's score,
always answers), 'key' (an exact verifier, when the workload has one).  Schedules:
'parallel' (all k batched behind one prefill) or 'sequential' (one round at a time,
stopping at the first accepted attempt; checker and key only).

  python reasoning/strategy.py --toy                                  # step 22's W0 table and W1-W3
  python reasoning/strategy.py --out-dir reasoning_out --tokeniser data_fw/tokeniser.json   # measured models
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root
from bench.roofline import MAC_ESTIMATE  # noqa: E402
from reasoning.cost import (attempt_dollars, attempt_flops, attempt_seconds, launch_counts,  # noqa: E402
                            parallel_seconds)
from reasoning.orm import score_flops  # noqa: E402
from reasoning.select import (best_of_n, best_of_n_gaussian, checker_accuracy, maj_at_k, maj_at_k_exact,  # noqa: E402
                              verifier_ceiling)

WORKLOADS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "workloads.json")
K_ALL = list(range(1, 257))
K_VOTE = [3, 9, 33, 129]
K_LEARNED = [2, 4, 8, 16, 32, 64, 128, 256]


def load_workloads(path: str = WORKLOADS) -> dict:
    """Infrastructure."""
    with open(path) as f:
        return json.load(f)


# ------------------------------------------------------------------ models
def toy_model(name: str, spec: dict) -> dict:
    """Infrastructure: a declared model from workloads.json (steps 10, 12, 17)."""
    from model import CONFIGS
    from reasoning.curve import declared_set
    cfg = CONFIGS[spec["config"]]
    return dict(name=name, ps=declared_set(*spec["beta"]), cfg=cfg, P=spec["P"], O=spec["O"],
                launches=launch_counts(cfg, spec["P"]), toy=True, top_wrong=spec.get("vote_top_wrong", 0.4),
                verifier=spec.get("learned_verifier"))


def measured_model(name: str, out_dir: str, tok, scores: bool = True) -> dict:
    """Infrastructure: a model from Stage 5's attempts (and Stage 7's verifier scores, if saved)."""
    from posttrain.common import load_checkpoint
    from reasoning.passk import attempts_path, counts_of, load_attempts
    d = load_attempts(attempts_path(out_dir, name))
    cfg = load_checkpoint(d["meta"]["ckpt"], "cpu")[0].cfg
    P = int(round(np.mean([len(tok.encode(x["prompt"])) for x in d["problems"]])))
    O = int(round(np.mean([L for x in d["problems"] for L in x["lengths"]])))
    sp = os.path.join(out_dir, f"scores_{name}.json")
    sc = json.load(open(sp)) if scores and os.path.exists(sp) else None
    return dict(name=name, ps=counts_of(d) / d["meta"]["n"], cfg=cfg, P=P, O=O, launches=launch_counts(cfg, P),
                toy=False, data=d, scores=sc)


# --------------------------------------------------------------- one strategy
def _rates(m: dict, selector: str, k: int, wl: dict, rng) -> tuple[float, float]:
    """(right, wrong) per problem, averaged over the set."""
    ps = m["ps"]
    if selector == "one":
        return float(ps.mean()), float(1 - ps.mean())
    if selector == "key":
        cov = 1 - (1 - ps) ** k
        return float(cov.mean()), 0.0
    if selector == "checker":
        q, r = wl["checker"]["q"], wl["checker"]["r"]
        a = ps * (1 - r) + (1 - ps) * q
        ceil, any_acc = verifier_ceiling(ps, q, r), 1 - (1 - a) ** k
        return float(np.mean(ceil * any_acc)), float(np.mean((1 - ceil) * any_acc))
    if selector == "vote":
        if m["toy"]:
            right = float(np.mean([maj_at_k_exact(p, k, m["top_wrong"] * (1 - p)) for p in ps]))
        else:
            right = float(np.mean([maj_at_k(x["answers"], x["answer"], k, 400, rng) for x in m["data"]["problems"]]))
        return right, 1 - right
    if selector == "learned":
        if m["toy"]:
            right = float(np.mean([best_of_n_gaussian(p, k, **m["verifier"]) for p in ps]))
        else:
            right = float(np.mean([best_of_n(s, x["correct"], k, 400, rng)
                                   for s, x in zip(m["scores"], m["data"]["problems"])]))
        return right, 1 - right
    raise ValueError(selector)


def evaluate_strategy(wl: dict, m: dict, selector: str, k: int, schedule: str = "parallel", rng=None,
                      ceil: dict = MAC_ESTIMATE) -> dict:
    """Step 22's objective for one strategy.  Latency: step 14's parallel model (plus one
    scoring pass for the learned verifier), or k rounds of one batch-1 attempt when
    sequential (the worst case, which is what a deadline must cover).  Cost: attempts at
    the H100 rate of step 3, plus checks."""
    rng = rng or np.random.default_rng(0)
    cfg, P, O, L = m["cfg"], m["P"], m["O"], m["launches"]
    right, wrong = _rates(m, selector, k, wl, rng)
    c = attempt_dollars(attempt_flops(cfg, P, O))
    if schedule == "sequential":
        assert selector in ("checker", "key"), "only a check can stop a sequential run early"
        q = wl["checker"]["q"] if selector == "checker" else 0.0
        r = wl["checker"]["r"] if selector == "checker" else 0.0
        a = m["ps"] * (1 - r) + (1 - m["ps"]) * q
        att = float(np.mean(np.where(a > 0, (1 - (1 - a) ** k) / np.where(a > 0, a, 1), k)))
        latency = k * attempt_seconds(O, L["prefill"], L["decode"])
    else:
        att = float(k)
        latency = parallel_seconds(cfg, P, O, k, L, ceil=ceil)
    check = wl["checker"]["cost_usd"] if selector == "checker" else wl.get("key_cost_usd", 0.0) if selector == "key" else 0.0
    cost = att * (c + check)
    if selector == "learned":
        F = score_flops(cfg, P, [O] * k)
        cost += attempt_dollars(F)
        latency += max(F / ceil["peak_flops_per_s"], L["prefill"] * ceil["t_kernel_s"])
    util = right - wl["lambda"] * wrong - cost / wl["value_usd"]
    return dict(model=m["name"], selector=selector, k=k, schedule=schedule, latency=latency, right=right, wrong=wrong,
                cost=cost, utility=util, feasible=latency <= wl["latency_s"])


def oracle_allocation(wl: dict, m: dict, ceil: dict = MAC_ESTIMATE, cost_aware: bool = False) -> dict:
    """Step 22's per-difficulty allocation with the checker, given each problem's ceiling:
    attempt only the problems whose ceiling exceeds lambda / (1 + lambda), abstain on the
    rest, spending k_max(L) — the most parallel attempts the deadline allows — on each.
    cost_aware: when compute is priced against the value of an answer, use instead the
    k (at most k_max(L)) that maximises the utility."""
    q, r, lam = wl["checker"]["q"], wl["checker"]["r"], wl["lambda"]
    lat = {k: parallel_seconds(m["cfg"], m["P"], m["O"], k, m["launches"], ceil=ceil) for k in K_ALL}
    kmax = max([k for k in K_ALL if lat[k] <= wl["latency_s"]], default=0)
    ps = m["ps"]
    ceilp = verifier_ceiling(ps, q, r)
    use = ceilp > lam / (1 + lam)
    c = attempt_dollars(attempt_flops(m["cfg"], m["P"], m["O"]))
    def at(k):
        any_acc = np.where(use, 1 - (1 - (ps * (1 - r) + (1 - ps) * q)) ** k, 0.0)
        right, wrong = float(np.mean(any_acc * ceilp)), float(np.mean(any_acc * (1 - ceilp)))
        return dict(model=m["name"], k=k, share=float(np.mean(use)), right=right, wrong=wrong,
                    utility=right - lam * wrong - float(np.mean(use)) * k * c / wl["value_usd"],
                    latency=lat[k] if k else 0.0)
    if not cost_aware or kmax == 0:
        return at(kmax) if kmax else at(0) | dict(right=0.0, wrong=0.0, utility=0.0)
    return max((at(k) for k in range(1, kmax + 1)), key=lambda x: x["utility"])


def choose_strategy(wl: dict, models: dict, rng=None) -> dict:
    """Every candidate: per model, 'one'; the vote at K_VOTE; the checker at every k from
    1 to 256, parallel and sequential; the learned verifier at K_LEARNED (only for the
    model it was trained on); the key if the workload has one.  -> the best feasible
    strategy, the best of each family, and the oracle allocation for comparison."""
    rng = rng or np.random.default_rng(0)
    rows = [dict(model="-", selector="abstain", k=0, schedule="-", latency=0.0, right=0.0, wrong=0.0, cost=0.0,
                 utility=0.0, feasible=True)]
    for name, m in models.items():
        fams = [("one", [1], "parallel"), ("vote", K_VOTE, "parallel"),
                ("checker", K_ALL, "parallel"), ("checker", K_ALL, "sequential")]
        if wl.get("learned_verifier") and (m.get("verifier") or m.get("scores")):
            fams.append(("learned", K_LEARNED, "parallel"))
        if wl.get("key"):
            fams += [("key", K_ALL, "parallel"), ("key", K_ALL, "sequential")]
        for sel, ks, sch in fams:
            best = None
            for k in ks:
                if sch == "sequential" and k * attempt_seconds(m["O"], m["launches"]["prefill"], m["launches"]["decode"]) > wl["latency_s"]:
                    break                                  # more rounds only take longer
                r = evaluate_strategy(wl, m, sel, k, sch, rng)
                if r["feasible"] and (best is None or r["utility"] > best["utility"]):
                    best = r
            if best:
                rows.append(best)
    rows.sort(key=lambda r: -r["utility"])
    oracle = []
    for m in models.values():
        o, oc = oracle_allocation(wl, m), oracle_allocation(wl, m, cost_aware=True)
        oracle += [o] + ([oc | dict(cost_aware=True)] if oc["utility"] > o["utility"] + 1e-3 else [])
    return dict(best=rows[0], rows=rows, oracle=oracle)


def print_choice(wid: str, wl: dict, res: dict) -> None:
    print(f"\n== {wid} '{wl['name']}': lambda {wl['lambda']}, latency budget {1e3 * wl['latency_s']:.0f} ms, "
          f"value ${wl['value_usd']:g} per right answer")
    print(f"  {'strategy':44s} {'latency':>9s} {'right':>7s} {'wrong':>7s} {'cost $':>10s} {'utility':>8s}")
    for r in res["rows"]:
        lab = "always abstain" if r["selector"] == "abstain" else \
            f"{r['model']}, {r['k']} {r['schedule']}, {r['selector']}" + (", abstain if none" if r["selector"] == "checker" else "")
        print(f"  {lab:44s} {1e3 * r['latency']:7.1f}ms {r['right']:7.3f} {r['wrong']:7.3f} {r['cost']:10.2e} {r['utility']:8.3f}")
    b = res["best"]
    lab = "always abstain" if b["selector"] == "abstain" else f"{b['model']}, {b['k']} {b['schedule']} attempts, {b['selector']}"
    print(f"  CHOICE: {lab} -> utility {b['utility']:.3f}")
    for o in res["oracle"]:
        how = "the k that pays for itself" if o.get("cost_aware") else "k_max(L)"
        print(f"  with an oracle for difficulty ({o['model']}, {how}): {o['k']} attempts on the {o['share']:.1%} of problems whose "
              f"ceiling exceeds {wl['lambda'] / (1 + wl['lambda']):.2f}, abstain elsewhere -> right {o['right']:.3f} "
              f"wrong {o['wrong']:.3f} utility {o['utility']:.3f} ({1e3 * o['latency']:.1f} ms)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--toy", action="store_true", help="the declared models of workloads.json (step 22's tables)")
    ap.add_argument("--out-dir", default="reasoning_out", help="measured attempts (Stage 5) and verifier scores (Stage 7)")
    ap.add_argument("--tokeniser", default=None)
    ap.add_argument("--models", nargs="*", default=["R110", "R15"])
    ap.add_argument("--workloads", nargs="*", default=None)
    a = ap.parse_args()
    W = load_workloads()
    if a.toy:
        models = {n: toy_model(n, W["toy_models"][n]) for n in a.models}
        print("declared models (toy): " + "; ".join(f"{n} Beta{tuple(W['toy_models'][n]['beta'])}" for n in models))
    else:
        from tokeniser import Tokeniser
        tok = Tokeniser.load(a.tokeniser)
        models = {n: measured_model(n, a.out_dir, tok) for n in a.models}
        print("measured models: " + "; ".join(f"{n} ({m['cfg'].n_layers} layers, P {m['P']}, O {m['O']}, mean p-hat "
                                              f"{m['ps'].mean():.3f}, verifier scores {'yes' if m['scores'] else 'no'})"
                                              for n, m in models.items()))
    for wid in a.workloads or list(W["workloads"]):
        print_choice(wid, W["workloads"][wid], choose_strategy(W["workloads"][wid], models))


if __name__ == "__main__":
    main()
