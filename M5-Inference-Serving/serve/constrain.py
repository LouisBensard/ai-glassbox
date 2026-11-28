"""minigpt/serve/constrain.py — constrained decoding with a compiled token index (M5 build Stage 9; chapter steps 30–32).

The format: an arithmetic answer — a space, an optional minus, one or more digits,
then end-of-text (the regular expression " -?[0-9]+").

  AnswerDFA    the finite automaton for that pattern: 4 states (start, after the
               space, after the minus, in the digits — the only accepting one)
  TokenIndex   compiled once: for every state, which of the vocabulary's tokens keep
               the automaton alive (a boolean mask), and the state each one leads to;
               end-of-text is allowed only in an accepting state (step 31)
  apply_mask   forbidden scores to minus infinity, so they get probability exactly 0 (step 30)
  naive_mask   the baseline step 31 rules out: test every token against the automaton
               at every step
  constrained_answer
               greedy decoding of one prompt under a mask (index, naive, or none),
               recording the probability mass the mask removed at each step (step 32)

`python serve/constrain.py --bench` runs the held-out arithmetic problems three ways
(no mask, compiled index, naive check) and reports accuracy, format compliance, the
mass removed, and the time of the mask as a fraction of a decode step.  Gate: every
masked answer matches the pattern; the compiled mask costs under 5% of the step,
next to the measured cost of the naive check.
"""
from __future__ import annotations

import argparse
import os
import re
import statistics
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root

PATTERN = re.compile(r" -?[0-9]+")


class AnswerDFA:
    """' ' -> '-'? -> [0-9]+.  States 0 start, 1 after the space, 2 after the minus, 3 digits (accepting)."""
    start, accepting, n_states = 0, frozenset({3}), 4

    @staticmethod
    def step(state: int, ch: str) -> int | None:
        if state == 0:
            return 1 if ch == " " else None
        if state in (1, 2) and ch.isdigit() and ch.isascii():
            return 3
        if state == 1 and ch == "-":
            return 2
        if state == 3 and ch.isdigit() and ch.isascii():
            return 3
        return None

    def run(self, state: int | None, text: str) -> int | None:
        """delta*: feed the characters one at a time; None as soon as one has no transition."""
        for ch in text:
            if state is None:
                return None
            state = self.step(state, ch)
        return state


def token_text(tok, t: int) -> str | None:
    """A token's characters for the automaton (its bytes as Latin-1, which leaves the
    pattern's ASCII characters unchanged); None for end-of-text."""
    return None if t == tok.eot_id else tok.vocab[t].decode("latin-1")


class TokenIndex:
    """Step 31: T[state] = allowed-token mask, and next[state][token], built once."""

    def __init__(self, tok, dfa: AnswerDFA, device=None):
        t0 = time.perf_counter()
        V = tok.eot_id + 1
        self.dfa, self.eot = dfa, tok.eot_id
        self.next = [[-1] * V for _ in range(dfa.n_states)]
        allowed = torch.zeros(dfa.n_states, V, dtype=torch.bool)
        finishing = torch.zeros(dfa.n_states, V, dtype=torch.bool)
        for s in range(dfa.n_states):
            for t in range(V):
                text = token_text(tok, t)
                if text is None:
                    ok = s in dfa.accepting                 # end-of-text only where the pattern may end
                    end = s if ok else None
                else:
                    end = dfa.run(s, text) if text else None
                    ok = end is not None
                if ok:
                    allowed[s, t] = True
                    self.next[s][t] = end
                    finishing[s, t] = (text is None) or (end in dfa.accepting)
        self.allowed, self.finishing = allowed.to(device), finishing.to(device)
        self.compile_s = time.perf_counter() - t0

    def mask(self, state: int, last: bool = False) -> torch.Tensor:
        """The allowed set; on the last permitted token, only tokens that leave the
        pattern complete, so a capped answer still parses."""
        if last and bool(self.finishing[state].any()):
            return self.finishing[state]
        return self.allowed[state]                          # (no single token completes it: the cap is too tight)

    def advance(self, state: int, t: int) -> int:
        return self.next[state][t]


def apply_mask(logits: torch.Tensor, allowed: torch.Tensor) -> torch.Tensor:
    """Step 30: z'_t = z_t if t is allowed, else minus infinity."""
    return logits.masked_fill(~allowed, float("-inf"))


def naive_mask(tok, dfa: AnswerDFA, state: int, last: bool = False, device=None) -> torch.Tensor:
    """The per-step baseline: run the automaton on every token, every step."""
    V = tok.eot_id + 1
    m = [False] * V
    for t in range(V):
        text = token_text(tok, t)
        if text is None:
            m[t] = state in dfa.accepting
        elif text:
            end = dfa.run(state, text)
            m[t] = end is not None and (not last or end in dfa.accepting)
    return torch.tensor(m, device=device)


@torch.no_grad()
def constrained_answer(model, tok, prompt_ids: list[int], n_max: int, mode: str, index: TokenIndex | None,
                       stats: dict) -> list[int]:
    """Greedy decoding with mode 'none' | 'index' | 'naive'.  Records, per step, the
    pass time, the mask time and the probability mass the mask removed."""
    from bench.ceilings import sync
    from serve.forward import forward_step
    from serve.paged_cache import PagedKVCache
    dev = model.tok_emb.weight.device
    dfa = index.dfa if index else AnswerDFA()
    cache = PagedKVCache(model.cfg, model.cfg.context // 16 + 2, 16, dev, model.tok_emb.weight.dtype)
    state, out, feed = dfa.start, [], prompt_ids
    while len(out) < n_max:
        t0 = time.perf_counter()
        logits = forward_step(model, cache, [(0, feed)])[0]
        sync(dev)
        t1 = time.perf_counter()
        if mode != "none":
            last = len(out) == n_max - 1
            allowed = index.mask(state, last) if mode == "index" else naive_mask(tok, dfa, state, last, dev)
            masked = apply_mask(logits, allowed)
            t = int(masked.argmax())                       # the choice waits for the mask: both are on the critical path
            t2 = time.perf_counter()
            p = logits.float().softmax(-1)
            stats.setdefault("removed", []).append(1.0 - float(p[allowed].sum()))
            state = index.advance(state, t) if index else dfa.run(state, token_text(tok, t) or "")
        else:
            t = int(logits.argmax())
            t2 = time.perf_counter()
        stats.setdefault("pass_s", []).append(t1 - t0)
        stats.setdefault("mask_s", []).append(t2 - t1)
        out.append(t)
        if t == tok.eot_id:
            break
        feed = [t]
    return out


def main() -> None:
    from posttrain.common import load_checkpoint, pick_device
    from tokeniser import Tokeniser
    from verifiers.arithmetic import generate as gen_arith, verify_exact
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokeniser", required=True)
    ap.add_argument("--bench", action="store_true", help="held-out arithmetic with no mask, the index, and the naive check")
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--max-operand", type=int, default=99, help="as the checkpoint was trained (smoke: 10)")
    ap.add_argument("--n-max", type=int, default=8)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    dev = pick_device(a.device)
    model, meta = load_checkpoint(a.ckpt, dev)
    tok = Tokeniser.load(a.tokeniser)
    index = TokenIndex(tok, AnswerDFA(), dev)
    V = tok.eot_id + 1
    counts = index.allowed.sum(-1).tolist()
    print(f"{a.ckpt} ({meta.get('config_name')}) on {dev.type}; vocabulary {V}; index compiled in "
          f"{1e3 * index.compile_s:.1f} ms: {AnswerDFA.n_states} states x {V} tokens; allowed tokens per state "
          f"(start, space, minus, digits) = {counts}")
    probs = gen_arith(a.n, seed=12345, max_operand=a.max_operand, split="heldout")
    results = {}
    for mode in ("none", "index", "naive"):
        st, correct, parses = {}, 0, 0
        for p in probs:
            out = constrained_answer(model, tok, tok.encode(p["prompt"]), a.n_max, mode, index if mode != "none" else None, st)
            text = tok.decode([t for t in out if t != tok.eot_id])
            correct += verify_exact(p["answer"], text)
            parses += bool(PATTERN.fullmatch(text))
        results[mode] = dict(acc=correct / len(probs), parses=parses / len(probs), pass_ms=1e3 * statistics.median(st["pass_s"]),
                             mask_ms=1e3 * statistics.median(st["mask_s"]), removed=st.get("removed", []))
    print(f"\n  {'mask':6s} {'accuracy':>8s} {'parses':>7s} {'pass ms':>8s} {'mask ms':>8s} {'mask/step':>9s} "
          f"{'mass removed: mean':>19s} {'max':>6s}")
    for mode, r in results.items():
        frac = r["mask_ms"] / (r["pass_ms"] + r["mask_ms"])
        rem = (f"{statistics.mean(r['removed']):19.3f} {max(r['removed']):6.3f}" if r["removed"] else f"{'-':>19s} {'-':>6s}")
        print(f"  {mode:6s} {r['acc']:8.3f} {100 * r['parses']:6.1f}% {r['pass_ms']:8.3f} {r['mask_ms']:8.3f} {100 * frac:8.2f}% {rem}")
    ri, rn = results["index"], results["naive"]
    f_index = ri["mask_ms"] / (ri["pass_ms"] + ri["mask_ms"])
    f_none = results["none"]["mask_ms"] / (results["none"]["pass_ms"] + results["none"]["mask_ms"])
    print("  (mask ms for 'none' is the plain greedy choice; the mask's own cost is the difference)")
    ok = ri["parses"] == 1.0 and rn["parses"] == 1.0 and f_index - f_none < 0.05
    print(f"\ngate (every masked answer parses: index {100 * ri['parses']:.0f}%, naive {100 * rn['parses']:.0f}%; "
          f"compiled mask {100 * (f_index - f_none):.2f}% of the step (< 5%), naive {100 * (rn['mask_ms'] - results['none']['mask_ms']) / (rn['pass_ms'] + rn['mask_ms']):.1f}%) "
          f"-> {'PASS' if ok else 'FAIL'}")


if __name__ == "__main__":
    main()
