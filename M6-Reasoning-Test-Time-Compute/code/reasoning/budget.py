"""minigpt/reasoning/budget.py — what a model that chooses its own length does to latency, the bill
and the server (M6 build Stage 10; chapter steps 24–25).

  run_budgeted      written-out requests through M5's serve/engine.py::Engine on the paged cache,
                    under a hard cap B on output tokens (Request.n_max): per request its length,
                    whether the cap cut it off (a truncated attempt is a failure), whether it is
                    right, its TTFT and end-to-end latency, the blocks it held, and the scheduler's
                    preemptions
  length_quantiles  O at the q-th quantiles; latency's quantiles follow length's (step 24)
  truncation_rate   Pr[O > B] for each cap, from uncapped lengths
  blocks_held       blocks a request of O output tokens ends up holding, ceil((P + O - 1) / b),
                    and its block-passes, blocks x O (step 25's square law)
  attempts_tail     sequential sampling's geometric tail: Pr[G > m] = (1 - p)^m, or the
                    smallest m with Pr[G <= m] >= q (step 25)

  python reasoning/budget.py --toy                       # steps 24-25's tables, reproduced
  python reasoning/budget.py --ckpt posttrain/ckpt_cot.pt --tokeniser data_fw/tokeniser.json --caps 12 18 32 64
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root


def blocks_held(P: int, O: int, b: int = 16) -> tuple[int, int]:
    """(blocks, block-passes) of one request: the cache holds P + O - 1 positions at the
    end (the last token is never fed back), and every block is held for about O passes."""
    blocks = math.ceil((P + O - 1) / b)
    return blocks, blocks * O


def attempts_tail(p: float, m: int | None = None, q: float | None = None):
    """Sequential sampling until accepted: G ~ Geometric(p).  With m: Pr[G > m] = (1 - p)^m.
    With q: the smallest m such that Pr[G <= m] >= q."""
    if m is not None:
        return (1 - p) ** m
    return max(1, math.ceil(math.log(1 - q) / math.log(1 - p) - 1e-12))


def length_quantiles(lengths, qs=(0.5, 0.9, 0.99)) -> dict:
    """The q-th quantiles (nearest-rank) of output lengths, or of anything else: latencies."""
    s = np.sort(np.asarray(lengths))
    return {q: s[min(len(s) - 1, int(math.ceil(q * len(s))) - 1)].item() for q in qs}


def truncation_rate(lengths, B: int) -> float:
    """Pr[O > B]: the share of (uncapped) attempts a cap of B tokens would cut off."""
    return float(np.mean(np.asarray(lengths) > B))


def block_share(lengths, P: int, top: float, b: int = 16) -> tuple[float, float]:
    """Infrastructure: (share of block-passes, share of tokens) held by the longest `top` fraction."""
    O = np.asarray(lengths, dtype=float)
    bp = np.ceil((P + O - 1) / b) * O
    thr = np.quantile(O, 1 - top)
    return float(bp[O > thr].sum() / bp.sum()), float(O[O > thr].sum() / O.sum())


def run_budgeted(model, tok, problems: list[dict], cap: int, *, n_per: int = 1, max_batch: int = 64,
                 cache_blocks: int | None = None, token_budget: int | None = None, seed: int = 0) -> dict:
    """Serve n_per written-out attempts at each problem through M5's Engine at temperature 1,
    each with n_max = min(cap, room left in the context).  -> per-request records and the
    run's totals (passes, preemptions, wall time)."""
    import torch
    from reasoning.tasks import verify_final
    from serve.engine import Engine, Request
    from serve.paged_cache import PagedKVCache
    from serve.scheduler import Scheduler
    ctx = model.cfg.context
    reqs = []
    for i, p in enumerate(problems):
        P = len(tok.encode(p["prompt"]))
        for j in range(n_per):
            reqs.append(Request(id=(i, j), prompt=p["prompt"], n_max=min(cap, ctx - P), temperature=1.0))
    blocks = cache_blocks or sum(math.ceil(ctx / 16) for _ in reqs) + 8
    cache = PagedKVCache(model.cfg, blocks, 16, model.tok_emb.weight.device, model.tok_emb.weight.dtype)
    eng = Engine(model, tok, cache, Scheduler(cache, max_batch=max_batch, token_budget=token_budget),
                 generator=torch.Generator().manual_seed(seed))
    s = eng.run(reqs)
    recs = []
    for r in reqs:
        req, seq, m, detok = eng.reqs[r.id]
        p = problems[r.id[0]]
        O = len(seq.generated)
        trunc = m.finish_reason == "n_max"
        recs.append(dict(O=O, truncated=trunc, right=int(not trunc and verify_final(p["answer"], detok.text)),
                         ttft=m.ttft, e2e=m.e2e, preemptions=m.preemptions, P=m.prompt_tokens,
                         blocks=blocks_held(m.prompt_tokens, O)[0]))
    return dict(records=recs, passes=s["passes"], preemptions=s["preemptions"], wall_s=s["wall_s"],
                pool_blocks=blocks, tokens_per_s=s["tokens_per_s"])


def toy() -> None:
    from scipy import stats
    med, sig = 40, 0.8
    t_pass = 5.4e-3
    print("== step 24: a toy reasoning-mode R110, output length lognormal (median 40, spread 0.8), 5.4 ms per pass")
    print(f"  mean length {med * math.exp(sig ** 2 / 2):.0f} tokens")
    q50 = med
    for q in (0.5, 0.9, 0.99):
        O = med * math.exp(stats.norm.ppf(q) * sig)
        print(f"  p{int(100 * q):<3d} O {O:6.0f}  end-to-end {1e3 * (t_pass + (O - 1) * t_pass):6.0f} ms  relative bill {O / q50:.1f}")
    for B in (64, 128, 256, 498):
        print(f"  cap B = {B:3d} truncates {1 - stats.norm.cdf(math.log(B / med) / sig):.2%}")
    B = int((1.0 - t_pass) / t_pass + 1)
    print(f"  a p99 SLO of 1 s needs O <= {B}, a cap that truncates {1 - stats.norm.cdf(math.log(B / med) / sig):.1%}")
    print("\n== step 25: block-time grows with the square of length (P = 14, b = 16, 1,310,720-byte blocks)")
    for O in (20, 200):
        bl, bp = blocks_held(14, O)
        print(f"  O {O:4d}  blocks {bl:3d}  {bl * 1.31072:5.1f} MB  block-passes {bp:,}")
    Os = np.exp(np.random.default_rng(0).normal(math.log(med), sig, 2_000_000))
    for top in (0.01, 0.10):
        sb, st = block_share(Os, 14, top)
        print(f"  the longest {top:.0%} write {st:.1%} of the tokens and hold {sb:.1%} of the block-passes")
    p = 0.40
    print(f"  sequential until verified at p = {p}: mean {1 / p:.1f} attempts; Pr[G > 5] = {attempts_tail(p, m=5):.3f}; "
          f"p99 {attempts_tail(p, q=0.99)} attempts; at 97 ms each: mean {0.097 / p:.2f} s, p99 {0.097 * attempts_tail(p, q=0.99):.2f} s")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--toy", action="store_true")
    ap.add_argument("--ckpt", help="the written-out model (Stage 2's ckpt_cot.pt)")
    ap.add_argument("--tokeniser")
    ap.add_argument("--caps", type=int, nargs="*", default=[12, 18, 32, 64])
    ap.add_argument("--n-problems", type=int, default=200)
    ap.add_argument("--n-per", type=int, default=4)
    ap.add_argument("--max-operand", type=int, default=99)
    ap.add_argument("--max-batch", type=int, default=64)
    ap.add_argument("--small-pool", type=int, default=None, help="blocks for the memory-pressure run (default: 1/8 of need)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.toy:
        toy()
        return
    from posttrain.common import load_checkpoint, pick_device
    from reasoning.tasks import heldout_set
    from tokeniser import Tokeniser
    dev = pick_device(a.device)
    model, meta = load_checkpoint(a.ckpt, dev)
    tok = Tokeniser.load(a.tokeniser)
    probs = heldout_set(a.n_problems, a.max_operand)
    ctx = model.cfg.context
    print(f"{a.ckpt} ({meta.get('config_name')}, stage {meta.get('stage')}) on {dev.type}; {len(probs)} held-out problems x "
          f"{a.n_per} attempts through M5's Engine (continuous batching, paged cache, at most {a.max_batch} at once)")

    print(f"\n== step 24, uncapped (n_max = the room left in the {ctx}-token context)")
    base = run_budgeted(model, tok, probs, ctx, n_per=a.n_per, max_batch=a.max_batch, seed=a.seed)
    R = base["records"]
    O = [r["O"] for r in R]
    P = int(round(np.mean([r["P"] for r in R])))
    lq = length_quantiles(O)
    e2e = length_quantiles([r["e2e"] for r in R])
    print(f"  {len(R)} requests in {base['wall_s']:.1f} s, {base['passes']} passes; mean length {np.mean(O):.1f} tokens; "
          f"stopped by the context: {np.mean([r['truncated'] for r in R]):.1%}; right {np.mean([r['right'] for r in R]):.3f}")
    print("  " + "   ".join(f"p{int(100 * q)} O {lq[q]} tokens, end-to-end {1e3 * e2e[q]:.0f} ms" for q in lq))
    print(f"  p99 / p50: length {lq[0.99] / lq[0.5]:.2f}x, end-to-end {e2e[0.99] / e2e[0.5]:.2f}x "
          f"(under load, queueing adds to every request's latency)")
    print("\n== step 24, hard caps: truncated attempts count as failures")
    print(f"     B   Pr[O > B] uncapped   truncated (measured)   right   mean tokens billed   end-to-end p50 / p99")
    rows = []
    for B in a.caps:
        run = run_budgeted(model, tok, probs, B, n_per=a.n_per, max_batch=a.max_batch, seed=a.seed + B)
        rr = run["records"]
        q = length_quantiles([r["e2e"] for r in rr])
        tr = np.mean([r["truncated"] for r in rr])
        rows.append((B, truncation_rate(O, B), tr))
        print(f"  {B:4d}   {truncation_rate(O, B):18.3f}   {tr:20.3f}   {np.mean([r['right'] for r in rr]):5.3f}   "
              f"{np.mean([r['O'] for r in rr]):18.1f}   {1e3 * q[0.5]:6.0f} / {1e3 * q[0.99]:4.0f} ms")

    print(f"\n== step 25: who holds the cache (P = {P}, blocks of 16)")
    for top in (0.01, 0.10):
        sb, st = block_share(O, P, top)
        print(f"  the longest {top:.0%} write {st:.1%} of the tokens and hold {sb:.1%} of the block-passes")
    need = sum(math.ceil(min(ctx, r["P"] + r["O"]) / 16) for r in R[:a.max_batch])
    pool = a.small_pool or max(8, need // 8)
    tight = run_budgeted(model, tok, probs[:a.max_batch // a.n_per or 1], ctx, n_per=a.n_per, max_batch=a.max_batch,
                         cache_blocks=pool, seed=a.seed)
    tr = tight["records"]
    pre = [r for r in tr if r["preemptions"] > 0]
    print(f"  {len(tr)} requests on a {pool}-block pool: {tight['preemptions']} preemptions; every request completed: "
          f"{all(r['O'] > 0 for r in tr)}; mean length of preempted requests {np.mean([r['O'] for r in pre]) if pre else float('nan'):.1f} "
          f"against {np.mean([r['O'] for r in tr if r['preemptions'] == 0]):.1f}")
    from reasoning.passk import attempts_path
    pm = np.mean([r["right"] for r in R])
    print(f"  sequential until verified at this model's mean success {pm:.3f}: mean {1 / max(pm, 1e-9):.1f} attempts, "
          f"p99 {attempts_tail(pm, q=0.99) if pm > 0 else 'inf'}")
    ok_trunc = all(abs(u - m) <= 0.05 for _, u, m in rows)
    ok_mono = e2e[0.5] <= e2e[0.9] <= e2e[0.99]
    ok_pre = tight["preemptions"] > 0
    print(f"\ngate: measured truncation within 0.05 of Pr[O > B] at every cap {ok_trunc}; latency quantiles ordered {ok_mono}; "
          f"the small pool forced preemptions and every request completed {ok_pre} -> "
          f"{'PASS' if ok_trunc and ok_mono and ok_pre else 'FAIL'}")


if __name__ == "__main__":
    main()
