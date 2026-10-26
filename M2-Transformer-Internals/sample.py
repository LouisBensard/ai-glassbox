"""minigpt/sample.py — turning a distribution into text.

Chapter M2 section 6.  Every function below takes a vector of logits (one
score per vocabulary entry) and returns a modified vector; `sample_next`
composes them in the order the chapter derives; `generate` runs the
autoregressive loop with the cache from cache.py.
"""
from __future__ import annotations

import torch

from cache import KVCache


# ---------------------------------------------------------------- the levers
def apply_temperature(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """Divide logits by T.  T < 1 sharpens the distribution, T > 1 flattens it."""
    return logits / temperature


def top_k_filter(logits: torch.Tensor, k: int) -> torch.Tensor:
    """Keep the k largest logits; set the rest to -inf (probability zero)."""
    if k <= 0 or k >= logits.shape[-1]:
        return logits
    kth = torch.topk(logits, k, dim=-1).values[..., -1, None]
    return logits.masked_fill(logits < kth, float("-inf"))


def top_p_filter(logits: torch.Tensor, p: float) -> torch.Tensor:
    """Nucleus: keep the smallest set of most-probable tokens whose total
    probability reaches p; set the rest to -inf."""
    if p >= 1.0:
        return logits
    sorted_logits, order = torch.sort(logits, descending=True, dim=-1)
    cum = sorted_logits.softmax(dim=-1).cumsum(dim=-1)
    drop = cum - sorted_logits.softmax(dim=-1) >= p      # tokens after the nucleus is complete
    drop_unsorted = torch.zeros_like(drop).scatter(-1, order, drop)
    return logits.masked_fill(drop_unsorted, float("-inf"))


def min_p_filter(logits: torch.Tensor, p_min: float) -> torch.Tensor:
    """Keep every token whose probability is at least p_min times the
    probability of the most likely token; set the rest to -inf."""
    if p_min <= 0.0:
        return logits
    probs = logits.softmax(dim=-1)
    threshold = p_min * probs.max(dim=-1, keepdim=True).values
    return logits.masked_fill(probs < threshold, float("-inf"))


def apply_repetition_penalty(logits: torch.Tensor, seen: torch.Tensor, penalty: float) -> torch.Tensor:
    """Multiplicative penalty on tokens already generated: positive logits are
    divided by `penalty`, negative ones multiplied (so both move toward -inf)."""
    if penalty == 1.0 or seen.numel() == 0:
        return logits
    logits = logits.clone()
    vals = logits.gather(-1, seen)
    vals = torch.where(vals > 0, vals / penalty, vals * penalty)
    return logits.scatter(-1, seen, vals)


def apply_presence_penalty(logits: torch.Tensor, seen: torch.Tensor, alpha: float) -> torch.Tensor:
    """Additive penalty: subtract alpha from every token already generated."""
    if alpha == 0.0 or seen.numel() == 0:
        return logits
    logits = logits.clone()
    return logits.scatter_add(-1, seen, torch.full_like(seen, -alpha, dtype=logits.dtype))


# --------------------------------------------------------------- one choice
@torch.no_grad()
def sample_next(logits: torch.Tensor, *, temperature: float = 1.0, top_k: int = 0, top_p: float = 1.0,
                min_p: float = 0.0, repetition_penalty: float = 1.0, presence_penalty: float = 0.0,
                seen: torch.Tensor | None = None, generator=None) -> torch.Tensor:
    """logits: (B, V).  Returns (B, 1) token ids.  Order of operations:
    penalties, temperature, then truncations, then sample.  temperature == 0 is greedy."""
    if seen is not None:
        logits = apply_repetition_penalty(logits, seen, repetition_penalty)
        logits = apply_presence_penalty(logits, seen, presence_penalty)
    if temperature == 0.0:
        return logits.argmax(dim=-1, keepdim=True)
    logits = apply_temperature(logits, temperature)
    logits = top_k_filter(logits, top_k)
    logits = top_p_filter(logits, top_p)
    logits = min_p_filter(logits, min_p)
    probs = logits.softmax(dim=-1)
    # Draw on the CPU: one torch.Generator then works whatever device the model is on
    # (a CPU generator against an mps or cuda tensor is an error).
    return torch.multinomial(probs.cpu(), num_samples=1, generator=generator).to(logits.device)


# ---------------------------------------------------------------- the loop
@torch.no_grad()
def generate(model, idx: torch.Tensor, max_new_tokens: int, *, use_cache: bool = True,
             stop_id: int | None = None, generator=None, **sampling) -> torch.Tensor:
    """idx: (B, T0) prompt ids.  Returns (B, T0 + n) with n <= max_new_tokens.
    With use_cache the prompt is processed once (prefill) and each step feeds
    only the newest token; without it every step re-runs the whole sequence."""
    model.eval()
    B, T0 = idx.shape
    cache = KVCache(model.cfg, B, device=idx.device, dtype=model.tok_emb.weight.dtype) if use_cache else None
    if use_cache:
        logits, _ = model(idx, cache=cache)                    # prefill: all prompt tokens at once
    for _ in range(max_new_tokens):
        if idx.shape[1] >= model.cfg.context:
            break
        if not use_cache:
            logits, _ = model(idx)                             # recompute everything
        next_id = sample_next(logits[:, -1, :], seen=idx, generator=generator, **sampling)
        idx = torch.cat([idx, next_id], dim=1)
        if stop_id is not None and bool((next_id == stop_id).all()):
            break
        if use_cache:
            logits, _ = model(next_id, cache=cache)            # decode: one new token
    return idx


# ------------------------------------------------------------ command line
if __name__ == "__main__":
    import argparse
    from model import Config, MiniGPT
    from tokeniser import Tokeniser

    ap = argparse.ArgumentParser(description="print completions from a checkpoint")
    ap.add_argument("checkpoint")
    ap.add_argument("tokeniser")
    ap.add_argument("--prompt", action="append", default=None)
    ap.add_argument("--max-new", type=int, default=60)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=0)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--min-p", type=float, default=0.0)
    ap.add_argument("--repetition-penalty", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-cache", action="store_true")
    a = ap.parse_args()

    ck = torch.load(a.checkpoint, map_location="cpu")
    model = MiniGPT(Config(**ck["config"]))
    model.load_state_dict(ck["state_dict"])
    tok = Tokeniser.load(a.tokeniser)
    prompts = a.prompt or ["Once upon a time,", "The little dog", "One day, Lily"]
    print(f"checkpoint step {ck.get('step')}  val loss {ck.get('val_loss', float('nan')):.3f}  "
          f"({model.n_params():,} params)")
    for p in prompts:
        idx = torch.tensor([tok.encode(p)])
        g = torch.Generator().manual_seed(a.seed)
        greedy = generate(model, idx, a.max_new, use_cache=not a.no_cache, stop_id=tok.eot_id, temperature=0.0)
        sampled = generate(model, idx, a.max_new, use_cache=not a.no_cache, stop_id=tok.eot_id, generator=g,
                           temperature=a.temperature, top_k=a.top_k, top_p=a.top_p, min_p=a.min_p,
                           repetition_penalty=a.repetition_penalty)
        print(f"\n[{p!r}]\n  greedy : {tok.decode(greedy[0].tolist())}\n  sampled: {tok.decode(sampled[0].tolist())}")
