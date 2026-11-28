"""minigpt/reasoning/cost.py — what an attempt costs, and what a solved problem costs
(M6 build Stage 8; chapter steps 3, 14, 20 and 21).

  attempt_flops        step 3: one prefill pass over P prompt tokens plus O - 1 decode passes,
                       each priced by M5's bench/roofline.py::pass_flops
  launch_counts        step 3's n_k: the operations serve/forward.py launches for a prefill pass, a
                       batch-1 decode pass and a batched decode pass, counted by M5's
                       bench/roofline.py::count_kernels; and the launches per copy-on-write
  attempt_seconds      step 3: batch-1 time of one attempt when every pass is launch-bound,
                       (n_prefill + (O - 1) n_decode) x t_op
  attempt_dollars      step 3: rented-hardware dollars, (c_hour / 3600 / u) x F / R
  parallel_seconds     step 14: k attempts batched behind one shared prefill (or k separate
                       prefills), each pass max(F / Pi, B / W, n_ops t_op) at the Mac's estimates
  cost_per_solved      step 20, one problem: (c + v) / p sequentially for any cap; k (c + v) /
                       (1 - (1 - p)^k) when all k run at once
  set_cost_per_solved  step 20 over a set, sequential with cap K (or parallel with k = K)
  crossover            step 21's inequality p_s / p_b > (c_s + v) / c_b, and v_max
  cost_at_target       step 21 over a set: the smallest cap reaching a solved fraction, and its cost
  priced_pair          step 21's hosted-model illustration, from workloads.json

Run as a script (Stage 8): step 3's table at the chapter's shapes and at the measured models';
step 14's three plans (--step14); steps 20 and 21 on the declared sets and on the measured
attempts; and the crossover verdict for the reader's two models.

  python reasoning/cost.py --out-dir reasoning_out --big R110 --small R15 --step14
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root
from bench.roofline import MAC_ESTIMATE, count_kernels, model_terms, pass_bytes, pass_flops  # noqa: E402

T_OP_MAC = 7e-6                  # M5's estimate of one launched operation on the Mac [ESTIMATE]
H100_HOUR, H100_UTIL = 2.90, 0.6  # M5 step 36's rental price and utilisation
# FLOP/s that M5 step 36's operating point implies for s110m (step 3): request R's
# 41,142,190,080 FLOPs (P = 128, O = 64) every 158.6 us of H100 time = 2.594e14, 26% of peak.
R_S110M_H100 = 41_142_190_080 / 158.6e-6


# ------------------------------------------------------------------ step 3
def attempt_flops(cfg, P: int, O: int) -> int:
    """F_attempt(P, O) = F_pass(P tokens from 0) + sum_{j=0}^{O-2} F_pass(1 token at P + j)."""
    return pass_flops(cfg, [(P, 0)]) + sum(pass_flops(cfg, [(1, P + j)]) for j in range(O - 1))


def launch_counts(cfg, P: int = 14) -> dict:
    """Operations launched by serve/forward.py at this configuration: a P-token prefill,
    a batch-1 decode, a batched decode (the same count at every batch from 2 up, M5
    Stage 5), and one copy-on-write (a key and a value copy per layer).  Random
    weights on the CPU: the count depends on neither."""
    import torch
    from model import MiniGPT
    from serve.forward import forward_step
    from serve.paged_cache import PagedKVCache
    torch.manual_seed(0)
    m = MiniGPT(cfg).eval()
    c = PagedKVCache(cfg, 2 * (cfg.context // 16 + 2))
    with torch.no_grad():
        pre = count_kernels(lambda: forward_step(m, c, [(0, list(range(P)))]))
        dec = count_kernels(lambda: forward_step(m, c, [(0, [1])]))
        c.append_slots(1, P + 1)
        dec_b = count_kernels(lambda: forward_step(m, c, [(0, [1]), (1, [1])]))
    return dict(prefill=pre, decode=dec, decode_batched=dec_b, cow=2 * cfg.n_layers)


def attempt_seconds(O: int, n_prefill: int, n_decode: int, t_op: float = T_OP_MAC) -> float:
    """Step 3: t_attempt ~ (n_prefill + (O - 1) n_decode) t_op at batch 1, where each
    pass is bound by launching its operations, not by its arithmetic."""
    return (n_prefill + (O - 1) * n_decode) * t_op


def attempt_dollars(flops: float, rate: float = R_S110M_H100, c_hour: float = H100_HOUR, u: float = H100_UTIL) -> float:
    """Step 3: $_attempt = (c_hour / 3600 / u) x F / R."""
    return c_hour / 3600 / u * flops / rate


# ------------------------------------------------------------------ step 14
def parallel_seconds(cfg, P: int, O: int, k: int, launches: dict, *, ceil: dict = MAC_ESTIMATE,
                     shared: bool = True, n_prefill_separate: int | None = None, block: int = 16) -> float:
    """Step 14's time for k attempts of O tokens at a P-token prompt, every pass priced
    max(F / Pi, B / W, n_ops t_op) with this build's cache reads (x3, M5 step 13).
    shared: one P-token prefill, then the first decode copies the partly filled prompt
    block for k - 1 attempts; otherwise one pass over k separate prompts, whose launch
    count n_prefill_separate must be measured (each prompt is attended on its own)."""
    Pi, W, t = ceil["peak_flops_per_s"], ceil["bandwidth_bytes_per_s"], ceil["t_kernel_s"]
    rows = [(P, 0)] if shared else [(P, 0)] * k
    n_pre = launches["prefill"] if shared else n_prefill_separate
    total = max(pass_flops(cfg, rows) / Pi, pass_bytes(cfg, rows, 4, 4, 3) / W, n_pre * t)
    cow = (k - 1) if (shared and P % block) else 0
    for j in range(O - 1):
        rows = [(1, P + j)] * k
        n_ops = (launches["decode"] if k == 1 else launches["decode_batched"]) + (cow * launches["cow"] if j == 0 else 0)
        total += max(pass_flops(cfg, rows) / Pi, pass_bytes(cfg, rows, 4, 4, 3) / W, n_ops * t)
    return total


# ------------------------------------------------------------------ step 20
def cost_per_solved(c: float, p: float, v: float = 0.0, *, schedule: str = "sequential", k: int | None = None) -> float:
    """One problem.  Sequential (stop at the first accepted attempt, any cap): (c + v) / p.
    Parallel (k at once): k (c + v) / (1 - (1 - p)^k).  inf if p = 0."""
    if p <= 0:
        return math.inf
    if schedule == "sequential":
        return (c + v) / p
    return k * (c + v) / (1 - (1 - p) ** k)


def _expected_attempts(ps, K):
    ps = np.asarray(ps, dtype=float)
    safe = np.where(ps > 0, ps, 1.0)
    return np.where(ps > 0, (1 - (1 - ps) ** K) / safe, float(K))   # p = 0: every allowed attempt is spent


def set_cost_per_solved(ps, c: float, K: int, v: float = 0.0, schedule: str = "sequential") -> dict:
    """A set at cap K: solved fraction, mean attempts per problem, cost per solved problem,
    and the share of attempts spent on problems that end unsolved (K (1 - p)^K of each)."""
    ps = np.asarray(ps, dtype=float)
    solved = 1 - (1 - ps) ** K
    att = _expected_attempts(ps, K) if schedule == "sequential" else np.full(len(ps), float(K))
    lost = K * (1 - ps) ** K if schedule == "sequential" else K * (1 - solved)
    return dict(K=K, solved=float(solved.mean()), attempts=float(att.mean()),
                cost_per_solved=float((c + v) * att.sum() / solved.sum()) if solved.sum() > 0 else math.inf,
                unsolved_share=float(lost.sum() / att.sum()))


# ------------------------------------------------------------------ step 21
def crossover(c_s: float, p_s: float, c_b: float, p_b: float, v: float = 0.0) -> dict:
    """Small model sampled until verified against big model sampled once:
    small wins iff p_s / p_b > (c_s + v) / c_b; v_max = (p_s / p_b) c_b - c_s."""
    return dict(success_ratio=p_s / p_b, cost_ratio=(c_s + v) / c_b, small_wins=p_s / p_b > (c_s + v) / c_b,
                v_max=p_s / p_b * c_b - c_s, small=(c_s + v) / p_s, big=c_b / p_b)


def cost_at_target(ps, c: float, T: float, v: float = 0.0, K_max: int = 1_000_000) -> dict | None:
    """The smallest integer cap K whose solved fraction reaches T, with step 20's cost
    per solved there; None if the set never gets there (too many p = 0 problems)."""
    ps = np.asarray(ps, dtype=float)
    if 1 - np.mean(ps <= 0) < T:
        return None
    lo, hi = 0, 1
    while np.mean(1 - (1 - ps) ** hi) < T:
        lo, hi = hi, hi * 2
        if hi > K_max:
            return None
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if np.mean(1 - (1 - ps) ** mid) >= T else (mid, hi)
    return set_cost_per_solved(ps, c, hi, v)


def target_crossover(ps_b, c_b: float, ps_s, c_s: float, v: float = 0.0, lo: float = 0.01, hi: float | None = None):
    """Infrastructure: the target T at which both models' cost per solved (step 20, caps
    continuous) are equal, by bisection on the sign change; None if one wins throughout."""
    def K_for(ps, T):
        f = lambda K: np.mean(1 - (1 - np.asarray(ps)) ** K) - T
        a, b = 1e-9, 1.0
        while f(b) < 0:
            b *= 2
            if b > 1e9:
                return None
        for _ in range(100):
            m = (a + b) / 2
            a, b = (a, m) if f(m) >= 0 else (m, b)
        return b
    def cost(ps, c, vv, T):
        K = K_for(ps, T)
        if K is None:
            return math.inf, None
        ps = np.asarray(ps, float)
        return (c + vv) * _expected_attempts(ps, K).sum() / (1 - (1 - ps) ** K).sum(), K
    hi = hi or min(1 - np.mean(np.asarray(ps_b) <= 0), 1 - np.mean(np.asarray(ps_s) <= 0)) - 1e-6
    d = lambda T: cost(ps_b, c_b, 0.0, T)[0] - cost(ps_s, c_s, v, T)[0]
    grid = np.linspace(lo, hi, 200)
    signs = [d(T) > 0 for T in grid]
    for i in range(1, len(grid)):
        if signs[i] != signs[i - 1]:
            a, b = grid[i - 1], grid[i]
            for _ in range(60):
                m = (a + b) / 2
                a, b = (m, b) if (d(m) > 0) == signs[i - 1] else (a, m)
            T = (a + b) / 2
            cb, Kb = cost(ps_b, c_b, 0.0, T)
            _, Ks = cost(ps_s, c_s, v, T)
            return dict(T=T, cost=cb, K_big=Kb, K_small=Ks, small_cheaper_below=signs[i - 1])
    return None


def priced_pair(path: str | None = None) -> dict:
    """Step 21's priced illustration from workloads.json: one attempt of each hosted model
    at its list prices, the test suite as the small model's check, and the crossover test."""
    import json
    path = path or os.path.join(os.path.dirname(os.path.abspath(__file__)), "workloads.json")
    with open(path) as f:
        pp = json.load(f)["priced_pair"]
    big, small, P = pp["big"], pp["small"], pp["prompt_tokens"]
    c_b = P * big["input_per_m"] / 1e6 + big["output_tokens"] * big["output_per_m"] / 1e6
    c_s = P * small["input_per_m"] / 1e6 + small["output_tokens"] * small["output_per_m"] / 1e6
    x = crossover(c_s, small["p"], c_b, big["p"], pp["check_cost_usd"])
    from reasoning.select import verifier_ceiling
    ceil = float(verifier_ceiling(small["p"], pp["check_q"]))
    return dict(checked=pp["checked"], big_name=big["name"], small_name=small["name"], c_b=c_b, c_s=c_s,
                v=pp["check_cost_usd"], x=x, p_s_breakeven=big["p"] * x["cost_ratio"], q=pp["check_q"],
                ceiling=ceil, truly_solved=x["small"] / ceil)


# ------------------------------------------------------------------ the script
def _measured(out_dir: str, name: str):
    """Infrastructure: (per-problem p-hat, mean P, mean O, config) from Stage 5's attempts."""
    from model import Config
    from posttrain.common import load_checkpoint
    from reasoning.passk import attempts_path, counts_of, load_attempts
    from tokeniser import Tokeniser
    d = load_attempts(attempts_path(out_dir, name))
    ck = load_checkpoint(d["meta"]["ckpt"], "cpu")[0]
    return counts_of(d) / d["meta"]["n"], d, ck.cfg


def main() -> None:
    from model import CONFIGS
    from reasoning.curve import declared_set
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="reasoning_out")
    ap.add_argument("--big", default="R110", help="attempts_<big>.json: the large model's measured attempts")
    ap.add_argument("--small", default="R15")
    ap.add_argument("--tokeniser", default=None, help="to count the measured prompts' tokens (default: from attempts)")
    ap.add_argument("--step14", action="store_true", help="also price step 14's three plans (counts a 256-row prefill)")
    a = ap.parse_args()
    big, small = CONFIGS["s110m"], CONFIGS["s15m"]

    print("== step 3: one attempt at P* (P = 14), at the chapter's shapes; Mac at M5's estimates, H100 at step 36's rate")
    L = {n: launch_counts(c) for n, c in (("s110m", big), ("s15m", small))}
    rows = [("R110, direct", big, "s110m", 2), ("R110, written-out", big, "s110m", 18), ("R15, written-out", small, "s15m", 18)]
    for label, cfg, n, O in rows:
        F = attempt_flops(cfg, 14, O)
        print(f"  {label:18s} O {O:2d}  FLOPs {F:>15,}  launches {L[n]['prefill']}/{L[n]['decode']}  Mac batch 1 "
              f"{1e3 * attempt_seconds(O, L[n]['prefill'], L[n]['decode']):7.2f} ms  H100 {F / R_S110M_H100:.2e} s  "
              f"${attempt_dollars(F):.2e}")
    print(f"  batched decode launches {L['s110m']['decode_batched']} / {L['s15m']['decode_batched']}; "
          f"per copy-on-write {L['s110m']['cow']} / {L['s15m']['cow']}")

    print("\n== step 14 / step 22: k parallel written-out attempts behind one shared prefill, Mac estimate (ms)")
    for n, cfg in (("R110", big), ("R15", small)):
        key = "s110m" if n == "R110" else "s15m"
        print(f"  {n:5s}" + "".join(f"  k={k}: {1e3 * parallel_seconds(cfg, 14, 18, k, L[key]):6.1f}"
                                   for k in (1, 4, 9, 16, 32, 64, 128, 256)))
    if a.step14:
        import torch
        from model import MiniGPT
        from serve.forward import forward_step
        from serve.paged_cache import PagedKVCache
        torch.manual_seed(0)
        m = MiniGPT(big).eval()
        c = PagedKVCache(big, 258)
        with torch.no_grad():
            n_sep = count_kernels(lambda: forward_step(m, c, [(i, list(range(14))) for i in range(256)]))
        seq = 256 * attempt_seconds(18, L["s110m"]["prefill"], L["s110m"]["decode"])
        sep = parallel_seconds(big, 14, 18, 256, L["s110m"], shared=False, n_prefill_separate=n_sep)
        sh = parallel_seconds(big, 14, 18, 256, L["s110m"])
        Fsep, Fsh = 256 * attempt_flops(big, 14, 18), pass_flops(big, [(14, 0)]) + 256 * (attempt_flops(big, 14, 18) - pass_flops(big, [(14, 0)]))
        print(f"  256 attempts at P*: one at a time {seq:.2f} s; batched, separate prefills {1e3 * sep:.1f} ms "
              f"({n_sep:,} prefill launches); batched, shared prefill {1e3 * sh:.1f} ms")
        print(f"  FLOPs: separate {Fsep:,}  shared {Fsh:,}  saved {100 * (1 - Fsh / Fsep):.1f}%")

    cb, cs = attempt_flops(big, 14, 18), attempt_flops(small, 14, 18)
    print("\n== step 20 on P* (key: v = 0), GFLOPs per solved")
    for label, c, p in (("R110, direct", attempt_flops(big, 14, 2), 0.08), ("R110, written-out", cb, 0.40), ("R15, written-out", cs, 0.10)):
        print(f"  {label:18s} sequential {cost_per_solved(c, p) / 1e9:7.2f}  parallel k=4 {cost_per_solved(c, p, schedule='parallel', k=4) / 1e9:7.2f}"
              f"  k=16 {cost_per_solved(c, p, schedule='parallel', k=16) / 1e9:7.2f}  ${attempt_dollars(c) / p:.2e}")
    R, S = declared_set(0.5, 1.5), declared_set(0.3, 2.7)
    print("  R110's declared set, sequential cap K:")
    for K in (1, 4, 16, 64, 256):
        r = set_cost_per_solved(R, cb, K)
        print(f"    K {K:4d}  solved {r['solved']:.3f}  attempts {r['attempts']:6.2f}  GFLOPs/solved {r['cost_per_solved'] / 1e9:7.1f}  "
              f"unsolved share {r['unsolved_share']:.3f}  parallel k=K {set_cost_per_solved(R, cb, K, schedule='parallel')['cost_per_solved'] / 1e9:8.1f}")

    print("\n== step 21 on P*: R15 sampled until verified against R110 once")
    v_orm = 6_732_514_560
    for label, v in (("exact key", 0.0), ("learned verifier the size of R110", v_orm)):
        x = crossover(cs, 0.10, cb, 0.40, v)
        print(f"  {label:34s} success ratio {x['success_ratio']:.3f} vs cost ratio {x['cost_ratio']:.3f} -> "
              f"{'R15' if x['small_wins'] else 'R110'} wins; {x['small'] / 1e9:.2f} vs {x['big'] / 1e9:.2f} GFLOPs per solved")
    print(f"  v_max = {crossover(cs, 0.10, cb, 0.40)['v_max'] / 1e9:.3f} GFLOPs")
    print("  the declared sets, paired by rank; smallest integer cap reaching each target:")
    for T in (0.24, 0.45, 0.60, 0.70, 0.75):
        rb, rs = cost_at_target(R, cb, T), cost_at_target(S, cs, T)
        print(f"    T {T:.2f}  R110 K {rb['K']:3d} solved {rb['solved']:.3f} {rb['cost_per_solved'] / 1e9:5.1f}  |  R15 K {rs['K']:3d} "
              f"solved {rs['solved']:.3f} {rs['cost_per_solved'] / 1e9:5.1f}  -> {'R15' if rs['cost_per_solved'] < rb['cost_per_solved'] else 'R110'}")
    x = target_crossover(R, cb, S, cs)
    print(f"  crossover target {x['T']:.3f}: {x['cost'] / 1e9:.1f} GFLOPs per solved, caps {x['K_big']:.0f} and {x['K_small']:.0f}; "
          f"R15 wins problem by problem on {np.mean(S / R > cs / cb):.1%}")
    pp = priced_pair()
    print(f"  the priced pair ({pp['checked']}): {pp['big_name']} ${pp['c_b']:.4f} per attempt, {pp['small_name']} ${pp['c_s']:.4f} + "
          f"${pp['v']:.4f} per test run; success ratio {pp['x']['success_ratio']:.3f} vs cost ratio {pp['x']['cost_ratio']:.3f} -> "
          f"${pp['x']['small']:.3f} against ${pp['x']['big']:.3f} per solved; break-even p_s {pp['p_s_breakeven']:.3f}; "
          f"with the tests passing wrong solutions at q = {pp['q']}: {pp['ceiling']:.0%} right, ${pp['truly_solved']:.3f} per truly solved")

    try:
        pb, db, cfg_b = _measured(a.out_dir, a.big)
        ps_, ds, cfg_s = _measured(a.out_dir, a.small)
    except FileNotFoundError:
        print(f"\n(no measured attempts in {a.out_dir}: run Stages 4-5 for {a.big} and {a.small} to get the verdict)")
        return
    from tokeniser import Tokeniser
    P = np.mean([len(d["prompt"]) for d in db["problems"]])
    Pt = int(round(np.mean([len(Tokeniser.load(a.tokeniser).encode(d["prompt"])) for d in db["problems"]]))) if a.tokeniser else None
    Ob = int(round(np.mean([L_ for d in db["problems"] for L_ in d["lengths"]])))
    Os = int(round(np.mean([L_ for d in ds["problems"] for L_ in d["lengths"]])))
    Pm = Pt or 14
    c_b, c_s = attempt_flops(cfg_b, Pm, Ob), attempt_flops(cfg_s, Pm, Os)
    print(f"\n== steps 20-21 on the measured attempts: {a.big} ({db['meta']['config']}, O {Ob}) against {a.small} "
          f"({ds['meta']['config']}, O {Os}), P {Pm}, the same {len(pb)} problems, exact key")
    print(f"  per attempt: {c_b:,} against {c_s:,} FLOPs (cost ratio {c_s / c_b:.3f}); mean p-hat {pb.mean():.3f} against {ps_.mean():.3f}")
    wins = np.mean([(c_s / s if s > 0 else math.inf) < (c_b / b if b > 0 else math.inf) for b, s in zip(pb, ps_)])
    print(f"  problem by problem, {a.small} sampled until verified is cheaper on {wins:.1%}")
    for T in (0.25, 0.5, 0.75, 0.9, 0.95):
        rb, rs = cost_at_target(pb, c_b, T), cost_at_target(ps_, c_s, T)
        fb = f"K {rb['K']:4d} {rb['cost_per_solved'] / 1e6:9.2f}" if rb else "unreachable       "
        fs = f"K {rs['K']:4d} {rs['cost_per_solved'] / 1e6:9.2f}" if rs else "unreachable       "
        cheaper = (a.small if (rs and (not rb or rs["cost_per_solved"] < rb["cost_per_solved"])) else a.big) if (rb or rs) else "neither"
        print(f"    T {T:.2f}  {a.big} {fb}  |  {a.small} {fs}   MFLOPs per solved -> {cheaper}")
    x = target_crossover(pb, c_b, ps_, c_s)
    if x:
        lo, hi = (a.small, a.big) if x["small_cheaper_below"] else (a.big, a.small)
        print(f"\nverdict: crossover at target {x['T']:.3f} ({x['cost'] / 1e6:.2f} MFLOPs per solved; caps {x['K_big']:.0f} and "
              f"{x['K_small']:.0f}): {lo} is cheaper below it, {hi} above it")
    else:
        d = cost_at_target(pb, c_b, 0.5), cost_at_target(ps_, c_s, 0.5)
        who = a.small if d[1] and (not d[0] or d[1]["cost_per_solved"] < d[0]["cost_per_solved"]) else a.big
        print(f"\nverdict: no crossover between targets 0.01 and the highest both can reach: {who} is cheaper per solved task throughout")


if __name__ == "__main__":
    main()
