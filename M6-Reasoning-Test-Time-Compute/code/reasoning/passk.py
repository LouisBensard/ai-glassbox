"""minigpt/reasoning/passk.py — coverage from repeated samples (M6 build Stage 4; chapter steps 8–10).

  pass_at_k         step 8's unbiased estimate from c correct of n: 1 - C(n-c, k) / C(n, k),
                    computed as the product prod_{i<k} (n - c - i) / (n - i)
  pass_at_k_plugin  the plug-in estimate 1 - (1 - c/n)^k, biased low for k >= 2 (Jensen)
  coverage_curve    step 10's C(k): pass@k averaged over a set's problems, at each k
  k_for_coverage    step 9: attempts for pass@k to reach a target on one problem (ceil of
                    ln(1 - t) / ln(1 - p)), or for a set's coverage to reach it; None if
                    it never does (p = 0, or too many zeros in the set)

Run as a script (Stage 4): the estimator on P*'s own tally; the estimator's bias on a hard
problem, computed exactly; step 9's truncation rows on the set; and the set's first n
draws — the curve up to k = n.  The draws are saved (attempts_<name>.json), so Stage 5
can seal a prediction from them BEFORE the rest of the 256 are drawn by `--n 256 --set-only`.

  python reasoning/passk.py --ckpt posttrain/ckpt_cot.pt --tokeniser data_fw/tokeniser.json --name R110 \\
      --n 32 --direct-ckpt posttrain/ckpt_direct.pt --out-dir reasoning_out
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root

KS = [1, 2, 4, 8, 16, 32, 64, 128, 256]


def pass_at_k(n: int, c: int, k: int) -> float:
    """Step 8: the chance that k of the n draws, chosen without replacement, include a
    correct one.  1 when fewer than k failures exist (n - c < k)."""
    if n - c < k:
        return 1.0
    return 1.0 - float(np.prod([(n - c - i) / (n - i) for i in range(k)]))


def pass_at_k_plugin(n: int, c: int, k: int) -> float:
    """The plug-in estimate: substitute c/n for p in 1 - (1 - p)^k."""
    return 1.0 - (1.0 - c / n) ** k


def coverage_curve(counts, n: int, ks=KS, plugin: bool = False) -> np.ndarray:
    """Step 10: C(k) = mean over problems of pass@k, for every k <= n in ks."""
    f = pass_at_k_plugin if plugin else pass_at_k
    return np.array([np.mean([f(n, int(c), k) for c in counts]) for k in ks if k <= n])


def k_for_coverage(p, target: float = 0.5) -> int | None:
    """Step 9: for a scalar p, the first k with 1 - (1 - p)^k >= target (k_50 for 0.5).
    For an array of per-problem rates, the first k at which the set's coverage
    1 - mean (1 - p)^k reaches the target.  None if it never does."""
    if np.isscalar(p):
        if p <= 0:
            return None
        if p >= 1:
            return 1
        return max(1, math.ceil(math.log(1 - target) / math.log(1 - p) - 1e-12))
    ps = np.asarray(p, dtype=float)
    if 1 - np.mean(ps <= 0) <= target:                # the zeros cap coverage below 1 - z (step 11)
        return None
    cov = lambda k: 1 - np.mean((1 - ps) ** k)
    hi = 1
    while cov(hi) < target:
        hi *= 2
    lo = hi // 2
    while hi - lo > 1:                                 # coverage rises with k: bisect
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if cov(mid) >= target else (mid, hi)
    return hi if hi > 1 or cov(1) < target else 1


def expected_estimates(p: float, n: int, k: int) -> tuple[float, float, float]:
    """Step 8's bias, exactly: (true pass@k, mean of the unbiased estimate, mean of the
    plug-in estimate) over every possible count c of n draws at rate p."""
    from math import comb, exp, lgamma, log
    def pmf(c):
        if p in (0.0, 1.0):
            return float(c == round(p * n))
        return exp(lgamma(n + 1) - lgamma(c + 1) - lgamma(n - c + 1) + c * log(p) + (n - c) * log(1 - p))
    w = [pmf(c) for c in range(n + 1)]
    unb = sum(wi * pass_at_k(n, c, k) for c, wi in enumerate(w))
    plug = sum(wi * pass_at_k_plugin(n, c, k) for c, wi in enumerate(w))
    return 1 - (1 - p) ** k, unb, plug


# ----------------------------------------------------------------- the draws on disk
def attempts_path(out_dir: str, name: str) -> str:
    return os.path.join(out_dir, f"attempts_{name}.json")


def load_attempts(path: str) -> dict:
    """Infrastructure: {'meta': {...}, 'problems': [{prompt, answer, correct, answers, lengths, truncated, texts}]}."""
    with open(path) as f:
        return json.load(f)


def save_attempts(path: str, data: dict) -> None:
    """Infrastructure."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f)


def extend_attempts(model, tok, problems: list[dict], path: str, n: int, max_new: int, *, seed: int,
                    meta: dict) -> dict:
    """Infrastructure: bring the saved draws up to n per problem.  Each installment
    uses its own seed (seed + draws already made), so installments are independent
    and the whole file is reproducible."""
    from reasoning.sampler import estimate_p
    data = load_attempts(path) if os.path.exists(path) else dict(meta=dict(meta, n=0), problems=[
        dict(prompt=p["prompt"], answer=p["answer"], correct=[], answers=[], lengths=[], truncated=[], texts=[])
        for p in problems])
    have = data["meta"]["n"]
    if n > have:
        res = estimate_p(model, tok, problems, n - have, max_new, seed=seed + have)
        for d, r in zip(data["problems"], res):
            for key in ("correct", "answers", "lengths", "truncated", "texts"):
                d[key] += r[key]
        data["meta"]["n"] = n
        data["meta"].setdefault("installments", []).append(dict(draws=n - have, seed=seed + have))
        save_attempts(path, data)
    return data


def counts_of(data: dict, n: int | None = None) -> np.ndarray:
    """Infrastructure: each problem's correct count among its first n draws."""
    n = n or data["meta"]["n"]
    return np.array([sum(d["correct"][:n]) for d in data["problems"]])


def print_curve(counts, n: int, label: str) -> None:
    ks = [k for k in KS if k <= n]
    unb, plug = coverage_curve(counts, n, ks), coverage_curve(counts, n, ks, plugin=True)
    print(f"  {label}: {len(counts)} problems x {n} draws; mean p-hat {np.mean(counts) / n:.3f}; "
          f"problems with 0 of {n}: {int(np.sum(counts == 0))}")
    print("     k  " + "".join(f"{k:>8d}" for k in ks))
    print("  C(k)  " + "".join(f"{x:8.3f}" for x in unb))
    print("  plug  " + "".join(f"{x:8.3f}" for x in plug))


def main() -> None:
    from posttrain.common import load_checkpoint, pick_device
    from reasoning.sampler import estimate_p
    from reasoning.tasks import P_STAR, heldout_set
    from tokeniser import Tokeniser
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="the written-out model (Stage 2's ckpt_cot.pt for R110)")
    ap.add_argument("--tokeniser", required=True)
    ap.add_argument("--name", default="R110")
    ap.add_argument("--n", type=int, default=32, help="draws per problem to hold after this run")
    ap.add_argument("--n-problems", type=int, default=200)
    ap.add_argument("--max-operand", type=int, default=99)
    ap.add_argument("--max-new", type=int, default=48)
    ap.add_argument("--direct-ckpt", default=None, help="a direct-answer model for step 9's truncation rows")
    ap.add_argument("--trunc-n", type=int, default=64)
    ap.add_argument("--set-only", action="store_true", help="only extend the saved draws and print the curve")
    ap.add_argument("--out-dir", default="reasoning_out")
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    dev = pick_device(a.device)
    model, meta = load_checkpoint(a.ckpt, dev)
    tok = Tokeniser.load(a.tokeniser)
    probs = heldout_set(a.n_problems, a.max_operand)
    print(f"{a.name}: {a.ckpt} ({meta.get('config_name')}, stage {meta.get('stage')}) on {dev.type}")

    if not a.set_only:
        print("\n== step 8 on P*: 256 written-out attempts, the estimator against the plug-in")
        r = estimate_p(model, tok, [P_STAR], 256, a.max_new, seed=a.seed + 100_000)[0]
        c = r["c"]
        print(f"  c = {c} of 256 (p-hat {c / 256:.3f})")
        for k in (1, 4, 16, 64, 256):
            print(f"  k {k:4d}  unbiased {pass_at_k(256, c, k):.4f}  plug-in {pass_at_k_plugin(256, c, k):.4f}  "
                  f"formula at p-hat {1 - (1 - c / 256) ** k:.4f}")
        print(f"  attempts for even odds k_50 = {k_for_coverage(c / 256)}")

        print("\n== step 8's bias, exactly: a problem with p = 0.004, n = 256 (averaged over every possible count)")
        for k in (16, 64, 256):
            t, u, pl = expected_estimates(0.004, 256, k)
            print(f"  k {k:4d}  true {t:.3f}  unbiased {u:.3f}  plug-in {pl:.3f}")
        print(f"  P(0 of 256 at p = 0.004) = {(1 - 0.004) ** 256:.2f}")

        if a.direct_ckpt:
            dm, dmeta = load_checkpoint(a.direct_ckpt, dev)
            print(f"\n== step 9: truncation on the direct model {a.direct_ckpt} ({dmeta.get('stage')}), "
                  f"{len(probs)} problems x {a.trunc_n} draws")
            for label, kw in (("temperature 1, none", {}), ("top-p 0.5", dict(top_p=0.5)),
                              ("top-p 0.3", dict(top_p=0.3)), ("top-k 2", dict(top_k=2))):
                res = estimate_p(dm, tok, probs, a.trunc_n, 8, seed=a.seed + 200_000, **kw)
                cs = np.array([x["c"] for x in res])
                cov = coverage_curve(cs, a.trunc_n, [1, 4, 16, 64])
                print(f"  {label:20s} mean p-hat {cs.mean() / a.trunc_n:.3f}  zeros {int((cs == 0).sum()):3d}  "
                      f"C(4) {cov[1]:.3f}  C(16) {cov[2]:.3f}  C(64) {cov[3]:.3f}")

    path = attempts_path(a.out_dir, a.name)
    data = extend_attempts(model, tok, probs, path, a.n, a.max_new, seed=a.seed,
                           meta=dict(name=a.name, ckpt=a.ckpt, max_operand=a.max_operand, temperature=1.0,
                                     max_new=a.max_new, config=meta.get("config_name")))
    n = data["meta"]["n"]
    counts = counts_of(data)
    print(f"\n== step 10 on the set: written-out attempts, the unbiased estimator against the plug-in -> {path}")
    print_curve(counts, n, a.name)
    ks = [k for k in KS if k <= n]
    cur = coverage_curve(counts, n, ks)
    ok_c1 = abs(cur[0] - counts.mean() / n) < 1e-12
    ok_mono = bool(np.all(np.diff(cur) >= -1e-12))
    t, u, _ = expected_estimates(0.004, 256, 256)
    ok_unb = abs(t - u) < 1e-9
    print(f"\ngate: C(1) = mean p-hat {ok_c1}; C(k) non-decreasing {ok_mono}; unbiased estimator exact on the "
          f"bias check {ok_unb} -> {'PASS' if ok_c1 and ok_mono and ok_unb else 'FAIL'}")


if __name__ == "__main__":
    main()
