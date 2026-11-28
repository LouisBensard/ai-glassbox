"""minigpt/posttrain/format.py — the chat template and the loss mask (M4 steps 2–3).

Two templates, both plain text with the end-of-text token as the stop:
  render_sft   — "Instruction: ...\\nResponse:"  (+ an Input: line when the example has one)
  ARITH_TEMPLATE (from verifiers/arithmetic.py) — "Question: ...\\nAnswer:"

and one rule: the loss is computed on response tokens only.  `masked_targets`
builds next-token targets with prompt positions set to IGNORE (-100), the id
torch.nn.functional.cross_entropy ignores.  It accepts several response spans,
so a multi-turn trajectory (chapter step 21) uses it unchanged.
"""
from __future__ import annotations

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root
from verifiers.arithmetic import ARITH_TEMPLATE  # noqa: E402,F401  (re-exported: the second template)

IGNORE = -100   # the target id cross_entropy skips; every prompt position gets it


def render_sft(instruction: str, input_text: str = "", response: str = "") -> tuple[str, str]:
    """-> (prompt_text, response_text).  The response always starts with one
    space, so the tokeniser's chunk boundary falls exactly at the template's
    edge and encode(prompt) + encode(response) == encode(prompt + response)."""
    instruction = instruction.strip()
    prompt = (f"Instruction: {instruction}\nInput: {input_text.strip()}\nResponse:" if input_text.strip()
              else f"Instruction: {instruction}\nResponse:")
    return prompt, " " + response.strip()


def encode_example(tok, prompt_text: str, response_text: str, context: int) -> tuple[list[int], list[tuple[int, int]]] | None:
    """-> (ids, spans) with ids = prompt ids + response ids + [eot] and spans =
    [(start, end)] marking the response tokens INCLUDING the eot; None if the
    sequence would not fit the context (dropped, never truncated — step 2)."""
    p = tok.encode(prompt_text)
    r = tok.encode(response_text) + [tok.eot_id]
    ids = p + r
    if len(ids) > context:
        return None
    return ids, [(len(p), len(ids))]


def masked_targets(ids: list[int], spans: list[tuple[int, int]]) -> tuple[torch.Tensor, torch.Tensor]:
    """-> x (T-1,), y (T-1,): y[t] is the token at t+1 if position t+1 lies in a
    response span, else IGNORE.  So the loss at position t trains the
    prediction OF a response token FROM everything before it (step 3)."""
    x = torch.tensor(ids[:-1], dtype=torch.long)
    y = torch.full((len(ids) - 1,), IGNORE, dtype=torch.long)
    for s, e in spans:
        for t in range(max(s, 1), e):        # position t-1 predicts token t
            y[t - 1] = ids[t]
    return x, y


def collate(examples: list[tuple[torch.Tensor, torch.Tensor]], pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Right-pad a list of (x, y) to one batch.  Pads in x get pad_id, pads in y
    get IGNORE.  The model is causal, so padding on the right cannot affect any
    earlier position; no attention mask is needed."""
    T = max(x.shape[0] for x, _ in examples)
    X = torch.full((len(examples), T), pad_id, dtype=torch.long)
    Y = torch.full((len(examples), T), IGNORE, dtype=torch.long)
    for i, (x, y) in enumerate(examples):
        X[i, :x.shape[0]] = x
        Y[i, :y.shape[0]] = y
    return X, Y


def masked_loss(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Mean cross-entropy over the positions y != IGNORE (step 3's L_SFT)."""
    return torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=IGNORE)
