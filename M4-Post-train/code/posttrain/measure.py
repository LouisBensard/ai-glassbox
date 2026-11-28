"""minigpt/posttrain/measure.py — the three measurements every stage reports.

  heldout_loss      masked cross-entropy on held-out templated examples (chapter step 3's loss, as a metric)
  format_compliance fraction of greedy completions that emit end-of-text within the budget (step 2's stop)
  arith_accuracy    exact-match accuracy of greedy completions on held-out generator problems (step 15)

All three are read after every stage so that each stage's effect is a
difference between two readings of the same thing (step 29).
"""
from __future__ import annotations

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root
from sample import generate  # noqa: E402
from posttrain.format import collate, masked_loss  # noqa: E402
from verifiers.arithmetic import verify_exact  # noqa: E402


@torch.no_grad()
def heldout_loss(model, examples, device, batch: int = 32) -> float:
    """examples: list of (x, y) from masked_targets.  Mean over all response tokens."""
    model.eval()
    tot, n = 0.0, 0
    pad = model.cfg.vocab_size - 1
    for i in range(0, len(examples), batch):
        X, Y = collate(examples[i:i + batch], pad)
        logits, _ = model(X.to(device))
        m = (Y != -100).sum().item()
        tot += masked_loss(logits, Y.to(device)).item() * m
        n += m
    return tot / max(n, 1)


@torch.no_grad()
def greedy_complete(model, tok, prompt: str, max_new: int, device) -> str:
    ids = tok.encode(prompt)
    if len(ids) >= model.cfg.context:
        return ""
    out = generate(model, torch.tensor([ids], device=device), min(max_new, model.cfg.context - len(ids)),
                   stop_id=tok.eot_id, temperature=0.0)
    return tok.decode(out[0, len(ids):].tolist())


@torch.no_grad()
def format_compliance(model, tok, prompts: list[str], max_new: int, device) -> float:
    """Share of prompts whose greedy completion contains the end-of-text token
    within max_new tokens — i.e. the model answered and stopped."""
    model.eval()
    ok = 0
    for p in prompts:
        ok += "<|eot|>" in greedy_complete(model, tok, p, max_new, device)
    return ok / max(len(prompts), 1)


@torch.no_grad()
def arith_accuracy(model, tok, problems: list[dict], max_new: int, device, verifier=verify_exact) -> float:
    """Greedy completion of each problem's prompt, scored by the verifier."""
    model.eval()
    return sum(verifier(p["answer"], greedy_complete(model, tok, p["prompt"], max_new, device))
               for p in problems) / max(len(problems), 1)
