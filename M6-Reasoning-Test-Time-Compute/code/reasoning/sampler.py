"""minigpt/reasoning/sampler.py — many attempts at one problem (M6 build Stage 1; chapter steps 2, 9 and 14).

  sample_n     n attempts at one prompt the way step 14 prices them: ONE prefill pass
               over the prompt (M5's forward_step on a paged cache), n - 1 forks of its
               blocks (PagedKVCache.fork: shared until written, then copy-on-write), n
               first tokens drawn from the prefill's single distribution, then one
               batched decode pass per output token over every attempt still writing
  estimate_p   step 2's estimate p-hat = c / n for each problem of a set: c of n
               sampled completions accepted by the verifier, plus every parsed final
               answer and every length, which Stages 4–7 and 10 reuse.  top_k / top_p
               turn on step 9's truncation (exact zeros); temperature 0 is greedy
               decoding, whose p is 0 or 1

Run as a script (Stage 1): P*'s tally of 256 answers (step 2's table), the three
gates (temperature 0 = per-request greedy; first-token chi-square; one prefill per
problem), and batched-with-shared-prefill against one-at-a-time timing (step 14).

  python reasoning/sampler.py --ckpt posttrain/ckpt_grpo.pt --tokeniser data_fw/tokeniser.json --n 256
"""
from __future__ import annotations

import argparse
import collections
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root
from reasoning.tasks import P_STAR, heldout_set, parse_final, verify_final  # noqa: E402
from sample import generate, sample_next  # noqa: E402
from serve.forward import forward_step  # noqa: E402
from serve.paged_cache import PagedKVCache  # noqa: E402


@torch.no_grad()
def sample_n(model, prompt_ids: list[int], n: int, max_new: int, eot: int, *, temperature: float = 1.0,
             top_k: int = 0, top_p: float = 1.0, generator: torch.Generator | None = None,
             block_size: int = 16, stats: dict | None = None) -> list[list[int]]:
    """n completions of one prompt, each cut after its first end-of-text (or at
    max_new tokens, or at the context).  Attempts 1..n-1 are forks of attempt 0's
    prefilled blocks: the prompt's full blocks stay shared; a partly filled last
    prompt block is copied by each attempt the first time it writes (step 14)."""
    model.eval()
    cfg, P, b = model.cfg, len(prompt_ids), block_size
    budget = min(max_new, cfg.context - P)
    assert budget >= 1, "the prompt fills the context"
    own = math.ceil((P + budget - 1) / b) - P // b            # blocks one attempt can end up owning
    cache = PagedKVCache(cfg, math.ceil(P / b) + n * own + 1, b, model.tok_emb.weight.device,
                         model.tok_emb.weight.dtype)
    logits = forward_step(model, cache, [(0, list(prompt_ids))])          # the one prefill: (1, V)
    for i in range(1, n):
        cache.fork(0, i)
    first = sample_next(logits.expand(n, -1), temperature=temperature, top_k=top_k, top_p=top_p,
                        generator=generator).view(-1).tolist()           # n draws from ONE distribution
    outs = [[t] for t in first]
    active = [i for i in range(n) if first[i] != eot and budget > 1]
    decode_passes = 0
    while active:
        lg = forward_step(model, cache, [(i, [outs[i][-1]]) for i in active])   # one batched decode pass
        decode_passes += 1
        nxt = sample_next(lg, temperature=temperature, top_k=top_k, top_p=top_p, generator=generator).view(-1).tolist()
        for i, t in zip(active, nxt):
            outs[i].append(t)
        active = [i for i in active if outs[i][-1] != eot and len(outs[i]) < budget]
    if stats is not None:
        stats.update(prefill_passes=1, decode_passes=decode_passes, cow_copies=cache.cow_copies,
                     blocks_used=cache.alloc.n_blocks - cache.alloc.n_free)
    for i in range(n):
        cache.free(i)
    return outs


def estimate_p(model, tok, problems: list[dict], n: int, max_new: int, *, temperature: float = 1.0,
               top_k: int = 0, top_p: float = 1.0, seed: int = 0, verify=verify_final,
               max_batch: int | None = None) -> list[dict]:
    """Step 2: for each problem, n sampled completions -> c accepted, p_hat = c / n,
    and the raw material later stages need: each completion's parsed final answer,
    its length O (end-of-text included) and whether it hit the cap before stopping.
    max_batch splits a problem's n attempts into groups (each with its own prefill)
    when memory is short."""
    g = torch.Generator().manual_seed(seed)
    out = []
    for p in problems:
        ids = tok.encode(p["prompt"])
        comps = []
        for k in range(0, n, max_batch or n):
            comps += sample_n(model, ids, min(max_batch or n, n - k), max_new, tok.eot_id, temperature=temperature,
                              top_k=top_k, top_p=top_p, generator=g)
        texts = [tok.decode(c) for c in comps]
        ok = [verify(p["answer"], t) for t in texts]
        out.append(dict(prompt=p["prompt"], answer=p["answer"], n=n, c=sum(ok), p_hat=sum(ok) / n, correct=ok,
                        answers=[parse_final(t) for t in texts], lengths=[len(c) for c in comps],
                        truncated=[tok.eot_id not in c for c in comps], texts=texts))
    return out


def chi_square(counts: list[int], probs: list[float], min_expected: float = 5.0) -> tuple[float, int, float]:
    """Infrastructure: Pearson's chi-square of observed counts against probabilities,
    categories with expected count < min_expected pooled into one; the p-value by
    the Wilson–Hilferty normal approximation (no scipy needed).  -> (X^2, dof, p)."""
    N = sum(counts)
    big = [(c, q * N) for c, q in zip(counts, probs) if q * N >= min_expected]
    rest_c = N - sum(c for c, _ in big)
    rest_e = N - sum(e for _, e in big)
    cells = big + ([(rest_c, rest_e)] if rest_e > 1e-9 else [])
    x2 = sum((c - e) ** 2 / e for c, e in cells)
    k = len(cells) - 1
    z = ((x2 / k) ** (1 / 3) - (1 - 2 / (9 * k))) / math.sqrt(2 / (9 * k))
    return x2, k, 0.5 * math.erfc(z / math.sqrt(2))


def main() -> None:
    from posttrain.common import load_checkpoint, pick_device
    from tokeniser import Tokeniser
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="the model that answers directly (M4's GRPO checkpoint: R110 direct)")
    ap.add_argument("--tokeniser", required=True)
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--max-new", type=int, default=8, help="direct answers: a number and a stop")
    ap.add_argument("--max-operand", type=int, default=99)
    ap.add_argument("--timing-n", type=int, default=64, help="attempts for the batched vs one-at-a-time timing")
    ap.add_argument("--set-n", type=int, default=200, help="held-out problems for the set-level line")
    ap.add_argument("--set-attempts", type=int, default=64, help="attempts per problem for the set-level line")
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    dev = pick_device(a.device)
    model, meta = load_checkpoint(a.ckpt, dev)
    tok = Tokeniser.load(a.tokeniser)
    ids = tok.encode(P_STAR["prompt"])
    print(f"{a.ckpt} ({meta.get('config_name')}, stage {meta.get('stage')}) on {dev.type}; P* is {len(ids)} tokens")

    print(f"\n== step 2: {a.n} completions of P* at temperature 1, no truncation, each parsed by final(y)")
    r = estimate_p(model, tok, [P_STAR], a.n, a.max_new, seed=a.seed)[0]
    tally = collections.Counter(r["answers"])
    for ans, cnt in tally.most_common(5):
        print(f"  answer {str(ans):>6s}  count {cnt:4d}  share {cnt / a.n:.3f}" + ("   <- the key" if ans == P_STAR["answer"] else ""))
    rest = a.n - sum(c for _, c in tally.most_common(5))
    print(f"  {len(tally) - 5 if len(tally) > 5 else 0} other values: {rest} ({rest / a.n:.3f})")
    se = math.sqrt(max(r["p_hat"] * (1 - r["p_hat"]), 1e-12) / a.n)
    g = sample_n(model, ids, 1, a.max_new, tok.eot_id, temperature=0.0)[0]
    gtxt = tok.decode(g)
    print(f"  p-hat = {r['c']}/{a.n} = {r['p_hat']:.3f}, typical error sqrt(p(1-p)/n) = {se:.3f}; "
          f"greedy writes {gtxt!r} -> correct {verify_final(P_STAR['answer'], gtxt)}")
    print(f"  mode of the tally: {tally.most_common(1)[0][0]} (greedy decoding writes the most probable token at each "
          f"step, which need not spell the most frequent sampled answer)")

    probs = heldout_set(a.set_n, a.max_operand)
    print(f"\n== step 2 on the set: {len(probs)} held-out chain problems, {a.set_attempts} attempts each, greedy beside")
    res = estimate_p(model, tok, probs, a.set_attempts, a.max_new, seed=a.seed + 5)
    greedy = [verify_final(p["answer"], tok.decode(sample_n(model, tok.encode(p["prompt"]), 1, a.max_new, tok.eot_id,
                                                              temperature=0.0)[0])) for p in probs]
    ph = [r["p_hat"] for r in res]
    hidden = sum(1 for g_, p_ in zip(greedy, ph) if g_ == 0 and p_ > 0)
    print(f"  mean p-hat {sum(ph) / len(ph):.3f}; greedy accuracy {sum(greedy) / len(greedy):.3f}; problems with p-hat = 0: "
          f"{sum(p_ == 0 for p_ in ph)}; greedy wrong but p-hat > 0 (what re-sitting can recover): {hidden}")

    print("\n== gate 1: temperature 0 equals per-request greedy decoding (float64 on the cpu, 12 held-out prompts)")
    m64 = load_checkpoint(a.ckpt, torch.device("cpu"))[0].double()
    probs = [P_STAR] + heldout_set(11, a.max_operand)
    same = 0
    for p in probs:
        pid = tok.encode(p["prompt"])
        rows = sample_n(m64, pid, 3, a.max_new, tok.eot_id, temperature=0.0)
        ref = generate(m64, torch.tensor([pid]), min(a.max_new, m64.cfg.context - len(pid)), stop_id=tok.eot_id,
                       temperature=0.0)[0, len(pid):].tolist()
        same += all(row == ref for row in rows)
    g1 = same == len(probs)
    print(f"  identical: {same}/{len(probs)} -> {'PASS' if g1 else 'FAIL'}")

    print("\n== gate 2: the n first tokens are draws from the prefill's distribution (chi-square, 6,000 draws)")
    with torch.no_grad():
        lp = m64(torch.tensor([ids]))[0][0, -1].softmax(-1).tolist()
    gen = torch.Generator().manual_seed(a.seed + 1)
    first = [c[0] for c in sample_n(m64, ids, 6000, 1, tok.eot_id, generator=gen)]
    cnt = collections.Counter(first)
    x2, k, pv = chi_square([cnt.get(i, 0) for i in range(len(lp))], lp)
    g2 = pv > 1e-3
    print(f"  X^2 = {x2:.1f} on {k} degrees of freedom, p = {pv:.3f} (need > 0.001) -> {'PASS' if g2 else 'FAIL'}")

    print("\n== gate 3: one prefill per problem; forks share the prompt's blocks (step 14)")
    st: dict = {}
    outs = sample_n(model, ids, a.n, a.max_new, tok.eot_id, generator=torch.Generator().manual_seed(2), stats=st)
    full, partial = len(ids) // 16, len(ids) % 16 != 0
    want_cow = a.n - 1 if partial else 0
    g3 = st["prefill_passes"] == 1 and st["decode_passes"] == max(len(o) for o in outs) - 1 and st["cow_copies"] == want_cow
    print(f"  prefill passes {st['prefill_passes']}; decode passes {st['decode_passes']} (longest attempt "
          f"{max(len(o) for o in outs)} tokens); copy-on-writes {st['cow_copies']} (P = {len(ids)}: {full} full blocks shared, "
          f"{'a partly filled block copied by n - 1 attempts' if partial else 'no partial block'}); blocks used {st['blocks_used']} "
          f"-> {'PASS' if g3 else 'FAIL'}")

    print(f"\n== step 14 on this device: {a.timing_n} attempts at P*, one at a time against batched with a shared prefill")
    gen = torch.Generator().manual_seed(3)
    t0 = time.perf_counter()
    for _ in range(a.timing_n):
        generate(model, torch.tensor([ids], device=dev), a.max_new, stop_id=tok.eot_id, temperature=1.0, generator=gen)
    t_seq = time.perf_counter() - t0
    t0 = time.perf_counter()
    sample_n(model, ids, a.timing_n, a.max_new, tok.eot_id, generator=gen)
    t_bat = time.perf_counter() - t0
    print(f"  one at a time {1e3 * t_seq:8.1f} ms;  batched, shared prefill {1e3 * t_bat:7.1f} ms;  {t_seq / t_bat:.1f}x")
    print(f"\ngate: greedy exact {g1}; first-token chi-square {g2}; one prefill, shared blocks {g3} -> "
          f"{'PASS' if g1 and g2 and g3 else 'FAIL'}")


if __name__ == "__main__":
    main()
