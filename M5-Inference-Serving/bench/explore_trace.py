"""minigpt/bench/explore_trace.py — look at the trace before any model touches it (M5 Stage 0).

Prints, for a trace file written by bench/trace.py:
  1. size: requests, bytes on disk, span in seconds, measured arrival rate against
     the set rate (with the spread a Poisson process of this length should show),
     and the coefficient of variation of the gaps (1.0 for a Poisson process)
  2. three raw requests verbatim, one of each shape, with their token counts
  3. the prompt-length and n_max distributions as percentiles and text histograms
  4. the shared preamble: its token count, how many whole 16-token blocks it fills
     (the unit the prefix cache of step 33 shares), and a check that its tokens are
     an exact prefix of every request that starts with it
  5. fit: every request has P + n_max <= context; how many n_max were cut to fit;
     cache positions and 16-token blocks per request at its maximum length
  6. tokens per character by kind: the encoding quirk that digits and template
     words cost more tokens per character than prose
  7. step 3's queue: W_q/S from the formula against a first-come-first-served
     simulation driven by this trace's own arrival gaps

Usage:
  python bench/explore_trace.py traces/trace_500.jsonl --tokeniser data_fw/tokeniser.json --context 512
"""
from __future__ import annotations

import argparse
import math
import os
import random
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root
from bench.trace import queue_wait_mm1, read_trace, simulate_fcfs  # noqa: E402
from tokeniser import Tokeniser  # noqa: E402

BLOCK = 16   # tokens per cache block (step 13)


def pct(xs: list[float], q: float) -> float:
    s = sorted(xs)
    return s[min(len(s) - 1, int(q * (len(s) - 1) + 0.5))]


def hist(xs: list[int], bins: list[int], width: int = 40) -> None:
    counts = [sum(1 for x in xs if lo <= x < hi) for lo, hi in zip(bins, bins[1:])]
    top = max(counts) or 1
    for (lo, hi), c in zip(zip(bins, bins[1:]), counts):
        print(f"    [{lo:4d},{hi:4d})  {c:4d}  {'#' * round(width * c / top)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--tokeniser", required=True)
    ap.add_argument("--context", type=int, default=512)
    ap.add_argument("--rate", type=float, default=None, help="the rate the trace was generated at (default: infer)")
    a = ap.parse_args()
    tr = read_trace(a.trace)
    tok = Tokeniser.load(a.tokeniser)
    n = len(tr)
    arr = [r["arrival"] for r in tr]
    gaps = [arr[0]] + [b - x for x, b in zip(arr, arr[1:])]
    span = arr[-1]
    rate = n / span

    print("== 1. size")
    print(f"  {n} requests, {os.path.getsize(a.trace):,} bytes on disk, arrivals over {span:.1f} s")
    set_rate = a.rate
    if set_rate:
        print(f"  measured rate {rate:.3f}/s against the set {set_rate:.3f}/s: {100 * (rate / set_rate - 1):+.1f}% "
              f"(a Poisson process of {n} arrivals typically lands within ±{100 / math.sqrt(n):.1f}%)")
    else:
        print(f"  measured rate {rate:.3f}/s (pass --rate to compare with the set rate)")
    cv = statistics.pstdev(gaps) / statistics.mean(gaps)
    print(f"  gap mean {statistics.mean(gaps) * 1000:.0f} ms, coefficient of variation {cv:.2f} "
          f"(1.00 for Poisson arrivals; bursts are normal, not a bug)")

    print("\n== 2. three raw requests, verbatim")
    picks = []
    for want in (lambda r: r["kind"] == "arith",
                 lambda r: r["kind"] == "instruct" and not r["shared_prefix"] and "Input:" not in r["prompt"],
                 lambda r: r["kind"] == "instruct" and r["shared_prefix"] and "Input:" in r["prompt"].split("\n")[-2]):
        r = next((r for r in tr if want(r)), None)
        if r:
            picks.append(r)
    for r in picks:
        shown = r["prompt"] if len(r["prompt"]) < 700 else r["prompt"][:300] + " [...] " + r["prompt"][-200:]
        print(f"  --- id {r['id']}  kind {r['kind']}  P {r['prompt_tokens']}  n_max {r['n_max']}  "
              f"temperature {r['temperature']}  shared {r['shared_prefix']}")
        print("  " + repr(shown))

    P = [r["prompt_tokens"] for r in tr]
    O = [r["n_max"] for r in tr]
    print("\n== 3. distributions (tokens)")
    for name, xs in (("prompt P", P), ("n_max", O)):
        print(f"  {name:8s} min {min(xs):4d}  p10 {pct(xs, .1):4d}  p50 {pct(xs, .5):4d}  p90 {pct(xs, .9):4d}  "
              f"max {max(xs):4d}  mean {statistics.mean(xs):6.1f}")
    top = max(max(P), max(O))
    step = max(4, 2 ** math.ceil(math.log2(max(1, top / 10))))
    bins = list(range(0, top + step + 1, step))
    print("  prompt P:"); hist(P, bins)
    print("  n_max:"); hist(O, bins)
    kinds = {k: sum(r["kind"] == k for r in tr) for k in ("arith", "instruct")}
    print(f"  kinds: {kinds}")

    print("\n== 4. the shared preamble")
    shared = [r for r in tr if r["shared_prefix"]]
    if shared:
        L = shared[0]["prefix_len"]
        print(f"  {len(shared)} of {kinds['instruct']} instruction requests ({100 * len(shared) / max(1, kinds['instruct']):.0f}%) "
              f"start with a {L}-token preamble: {L // BLOCK} whole blocks of {BLOCK} (+{L % BLOCK} tokens in a partial block)")
        ok = 0
        for r in shared:
            pre_ids = tok.encode(r["prompt"][: r["prefix_chars"]])
            ok += len(pre_ids) == L and tok.encode(r["prompt"])[:L] == pre_ids
        print(f"  preamble tokens are an exact prefix of the request's tokens: {ok}/{len(shared)}")
    else:
        print("  no shared-prefix requests in this trace")

    print("\n== 5. fit")
    over = [r for r in tr if r["prompt_tokens"] + r["n_max"] > a.context]
    cut = sum(1 for r in tr if r["prompt_tokens"] + r["n_max"] == a.context)
    pos = [r["prompt_tokens"] + r["n_max"] - 1 for r in tr]          # the last token is never fed back
    blocks = [math.ceil(p / BLOCK) for p in pos]
    print(f"  requests with P + n_max > context {a.context}: {len(over)}   n_max cut to exactly fill the context: {cut}")
    print(f"  cache positions at full length (P + n_max - 1): p50 {pct(pos, .5)}, p90 {pct(pos, .9)}, max {max(pos)}; "
          f"blocks of {BLOCK}: p50 {pct(blocks, .5)}, max {max(blocks)}, total {sum(blocks):,}")

    print("\n== 6. tokens per character by kind")
    for kind in ("arith", "instruct"):
        rs = [r for r in tr if r["kind"] == kind]
        if rs:
            ch = sum(len(r["prompt"]) for r in rs)
            tk = sum(r["prompt_tokens"] for r in rs)
            print(f"  {kind:8s} {tk / ch:.3f} tokens/char  ({tk:,} tokens over {ch:,} chars)")

    print("\n== 7. step 3's queue, driven by this trace's arrivals")
    rng = random.Random(0)
    reps = max(1, 100_000 // n)                      # replay the trace's gaps many times for a stable mean
    long_arr, t = [], 0.0
    for _ in range(reps):
        for g in gaps:
            t += g
            long_arr.append(t)
    mean_gap = t / len(long_arr)
    print(f"  {'rho':>5s} {'formula W_q/S':>14s} {'simulated W_q/S':>16s}   (exponential service, {len(long_arr):,} arrivals)")
    for rho in (0.5, 0.8, 0.9, 0.95):
        S = rho * mean_gap
        services = [rng.expovariate(1 / S) for _ in long_arr]
        w = simulate_fcfs(long_arr, services)
        print(f"  {rho:5.2f} {queue_wait_mm1(rho, S) / S:14.1f} {statistics.mean(w) / S:16.1f}")
    print("  the wait explodes as rho -> 1: the formula's shape, whatever the exact arrival pattern")


if __name__ == "__main__":
    main()
