"""minigpt/serve/speculative.py — speculative decoding (M5 build Stage 7; chapter steps 27–28).

A small draft model q proposes gamma tokens one pass at a time; the target p checks
all of them in one pass over gamma + 1 positions; each proposal is kept with
probability min(1, p(x) / q(x)), the first rejection is replaced by a draw from
norm(max(0, p - q)), and if all are kept the target's last distribution gives one
more token free.  The emitted tokens are distributed exactly as the target's own
(step 27's identity); at temperature 0 they are exactly the target's greedy tokens.

  probs                   the next-token distribution after temperature and top-p, the
                          same transformation for both models; one-hot at temperature 0
  accept_reject           step 27's rule at one position
  speculative_step        one iteration: draft, verify, accept/reject, roll back both caches
  speculative_generate    iterations until end-of-text or n_max, with the statistics
                          (acceptance rate alpha, tokens per iteration, pass counts)
  expected_tokens_per_iter, walltime_factor
                          step 28's formulas: (1 - a^(g+1)) / (1 - a), and that over (g c + 1)

Both models must share the tokeniser and vocabulary.  Batch 1: the chapter's case.
"""
from __future__ import annotations

import torch

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root
from sample import top_k_filter, top_p_filter  # noqa: E402
from serve.forward import forward_step  # noqa: E402


# ------------------------------------------------------------- the formulas
def expected_tokens_per_iter(alpha: float, gamma: int) -> float:
    """Step 28: E[tokens per iteration] = (1 - alpha^(gamma+1)) / (1 - alpha), and gamma + 1 at alpha = 1."""
    return gamma + 1.0 if alpha >= 1.0 else (1 - alpha ** (gamma + 1)) / (1 - alpha)


def walltime_factor(alpha: float, gamma: int, c: float) -> float:
    """Step 28: speedup = E[tokens per iteration] / (gamma c + 1), c = draft pass time / target pass time."""
    return expected_tokens_per_iter(alpha, gamma) / (gamma * c + 1)


# --------------------------------------------------------------- the rule
def probs(logits: torch.Tensor, temperature: float, top_p: float = 1.0, top_k: int = 0) -> torch.Tensor:
    """(V,) or (n, V) logits -> distributions, float64 on the CPU (so the ratio test is
    not decided by rounding).  Temperature 0 -> one-hot at the highest score."""
    lg = logits.detach().double().cpu()
    if temperature == 0.0:
        return torch.nn.functional.one_hot(lg.argmax(-1), lg.shape[-1]).double()
    lg = top_p_filter(top_k_filter(lg / temperature, top_k), top_p)
    return lg.softmax(-1)


def accept_reject(p: torch.Tensor, q: torch.Tensor, x: int, generator: torch.Generator) -> tuple[bool, int]:
    """Step 27 at one position: keep draft token x with probability min(1, p(x)/q(x));
    otherwise return a draw from the residual norm(max(0, p - q))."""
    if q[x] > 0 and torch.rand((), generator=generator, dtype=torch.float64) < min(1.0, float(p[x] / q[x])):
        return True, x
    resid = (p - q).clamp_min(0)
    if resid.sum() <= 0:                                  # p == q exactly: any rejection is impossible
        resid = p
    return False, int(torch.multinomial(resid / resid.sum(), 1, generator=generator))


# ------------------------------------------------------------ one iteration
def speculative_step(target, draft, tcache, dcache, sid, tokens: list[int], gamma: int, temperature: float,
                     top_p: float, generator: torch.Generator, stats: dict) -> list[int]:
    """One iteration for sequence sid whose tokens so far are `tokens` (prompt +
    output).  On entry the target's cache holds len(tokens) - 1 positions; the
    draft's holds at most that.  Returns the emitted tokens (1 to gamma + 1) and
    leaves both caches holding len(tokens + emitted) - 1 positions or fewer."""
    n0 = len(tokens)
    greedy = temperature == 0.0
    # 1. draft: catch up on whatever the draft has not seen, then gamma proposals
    feed = tokens[dcache.length(sid):]
    drafts, qs = [], []
    for _ in range(gamma):
        lg = forward_step(draft, dcache, [(sid, feed)])[0]
        if greedy:                                        # q is one-hot at the draft's top token
            x = int(lg.argmax())
        else:
            q = probs(lg, temperature, top_p)
            x = int(torch.multinomial(q, 1, generator=generator))
            qs.append(q)
        drafts.append(x)
        feed = [x]
        stats["draft_passes"] += 1
    # 2. verify: the target sees the newest token and all gamma drafts in one pass
    lgs = forward_step(target, tcache, [(sid, [tokens[-1]] + drafts)], all_logits=True)[0]   # (gamma + 1, V)
    stats["target_passes"] += 1
    # 3. accept left to right; the first rejection is replaced and ends the iteration
    out = []
    if greedy:
        # step 27's rule with one-hot p and q: keep x iff it is the target's top token
        # (ratio 1); otherwise the residual max(0, p - q) is one-hot at the target's top token
        best = lgs.argmax(-1).tolist()
        for i, x in enumerate(drafts):
            stats["alpha_sum"] += float(x == best[i])
            stats["drafted"] += 1
            out.append(x if x == best[i] else best[i])
            if x != best[i]:
                break
        else:
            out.append(best[gamma])                       # all kept: the bonus token
    else:
        ps = probs(lgs, temperature, top_p)
        for i, x in enumerate(drafts):
            stats["alpha_sum"] += float(torch.minimum(ps[i], qs[i]).sum())   # sum_x min(p, q): step 28's alpha
            stats["drafted"] += 1
            ok, tok = accept_reject(ps[i], qs[i], x, generator)
            out.append(tok)
            if not ok:
                break
        else:                                             # all gamma kept: the bonus token from p_{gamma+1}
            out.append(int(torch.multinomial(ps[gamma], 1, generator=generator)))
    accepted = len(out) - 1                               # out = the kept drafts, then one replacement or bonus
    stats["accepted"] += accepted
    # 4. roll back: keep the cache entries of the newest token and the accepted drafts
    tcache.truncate(sid, n0 + accepted)
    dcache.truncate(sid, min(dcache.length(sid), n0 + accepted))
    stats["iterations"] += 1
    stats["emitted"] += len(out)
    return out


def new_stats() -> dict:
    """Infrastructure."""
    return dict(draft_passes=0, target_passes=0, iterations=0, emitted=0, accepted=0, drafted=0, alpha_sum=0.0)


@torch.no_grad()
def speculative_generate(target, draft, prompt_ids: list[int], n_max: int, *, gamma: int = 4,
                         temperature: float = 0.0, top_p: float = 1.0, eot: int | None = None,
                         generator: torch.Generator | None = None, block_size: int = 16) -> tuple[list[int], dict]:
    """Generate up to n_max tokens (stopping at eot) with speculative decoding.
    The prompt is prefilled in both models first; then speculative_step repeats."""
    from serve.paged_cache import PagedKVCache
    gen = generator or torch.Generator().manual_seed(0)
    dev_t, dev_d = target.tok_emb.weight.device, draft.tok_emb.weight.device
    ctx = target.cfg.context
    nb = ctx // block_size + 2
    tcache = PagedKVCache(target.cfg, nb, block_size, dev_t, target.tok_emb.weight.dtype)
    dcache = PagedKVCache(draft.cfg, nb, block_size, dev_d, draft.tok_emb.weight.dtype)
    stats = new_stats()
    import time
    t_start = time.perf_counter()
    # prefill: target produces the first token; the draft caches the prompt too
    lg = forward_step(target, tcache, [(0, prompt_ids)])[0]
    stats["target_passes"] += 1
    first = probs(lg, temperature, top_p)
    tokens = list(prompt_ids) + [int(torch.multinomial(first, 1, generator=gen)) if temperature > 0 else int(first.argmax())]
    forward_step(draft, dcache, [(0, prompt_ids)])
    out = [tokens[-1]]
    t_first = time.perf_counter()
    while len(out) < n_max and not (eot is not None and out[-1] == eot):
        g = min(gamma, n_max - len(out), ctx - len(tokens) - 1)          # never draft past the cap or the context
        if g < 1:
            break
        new = speculative_step(target, draft, tcache, dcache, 0, tokens, g, temperature, top_p, gen, stats)
        if eot is not None and eot in new:
            new = new[: new.index(eot) + 1]
        new = new[: n_max - len(out)]
        tokens += new
        out += new
    stats["prefill_s"], stats["decode_s"] = t_first - t_start, time.perf_counter() - t_first
    stats["alpha"] = stats["alpha_sum"] / max(1, stats["drafted"])
    stats["tokens_per_iter"] = stats["emitted"] / max(1, stats["iterations"])
    return out, stats
