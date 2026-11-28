"""minigpt/bench/spec_bench.py — speculative decoding, predicted then measured (M5 build Stage 7; chapter step 28).

For each draft model given:
  1. measure c: the time of one draft decode pass over the time of one target decode
     pass, batch 1, on this device (each followed by the token choice, as in the loop;
     the two alternate, so drift in the machine's speed cancels in the ratio)
  2. run every prompt with plain greedy decoding and with speculative decoding
     (gamma drafts per iteration, temperature 0): the tokens must be identical
  3. read alpha off the speculative runs: the mean of sum_x min(p, q) over every
     drafted position (at temperature 0: how often the draft's top token is the target's)
  4. predict the speedup, walltime_factor(alpha, gamma, c), then measure it: plain
     time per token over speculative time per token, both over the decode phase
     (after the first token), the part step 28's formula prices

The chapter's drafts are M3's s5m as pretrained and s5m after M4's supervised
fine-tuning on the target's instruction data; the prediction is that fine-tuning
raises alpha.  Gate: identical tokens for every prompt, and every measured speedup
within 15% of its prediction.

Usage (Stage 7):
  python bench/spec_bench.py --target posttrain/ckpt_grpo.pt --tokeniser data_fw/tokeniser.json \\
      --draft base=runs_fw/ckpt_s5m.pt --draft sft=posttrain/ckpt_s5m_sft.pt --trace traces/trace_500.jsonl
"""
from __future__ import annotations

import argparse
import os
import statistics
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root
from bench.ceilings import sync  # noqa: E402
from serve.forward import forward_step  # noqa: E402
from serve.paged_cache import PagedKVCache  # noqa: E402
from serve.speculative import expected_tokens_per_iter, speculative_generate, walltime_factor  # noqa: E402


@torch.no_grad()
def plain_generate(model, prompt_ids: list[int], n_max: int, eot: int | None) -> tuple[list[int], float]:
    """Infrastructure: greedy decoding with the same forward_step and paged cache the
    speculative loop uses, so the two are timed on equal terms.  Returns the tokens
    and the time spent after the first token (the decode phase, which step 28 prices)."""
    cache = PagedKVCache(model.cfg, model.cfg.context // 16 + 2, 16, model.tok_emb.weight.device, model.tok_emb.weight.dtype)
    out = [int(forward_step(model, cache, [(0, prompt_ids)])[0].argmax())]
    t0 = time.perf_counter()
    while len(out) < n_max and (eot is None or out[-1] != eot):
        out.append(int(forward_step(model, cache, [(0, [out[-1]])])[0].argmax()))
    return out, time.perf_counter() - t0


@torch.no_grad()
def pass_times(models: list, position: int, reps: int = 100) -> list[float]:
    """Median time of one batch-1 decode pass at `position` cached positions for each
    model, including the choice of the token (the wait for the result).  The models'
    passes alternate within each repetition, so slow drift in the machine's speed
    falls on all of them alike and cancels in their ratio, c."""
    caches = []
    for m in models:
        c = PagedKVCache(m.cfg, m.cfg.context // 16 + 2, 16, m.tok_emb.weight.device, m.tok_emb.weight.dtype)
        c.append_slots(0, position)
        caches.append(c)
    ts = [[] for _ in models]
    for r in range(reps + 3):
        for i, (m, c) in enumerate(zip(models, caches)):
            c.truncate(0, position)
            t0 = time.perf_counter()
            int(forward_step(m, c, [(0, [1])])[0].argmax())
            sync(m.tok_emb.weight.device)
            if r >= 3:
                ts[i].append(time.perf_counter() - t0)
    return [statistics.median(t) for t in ts]


def main() -> None:
    from bench.trace import read_trace
    from posttrain.common import load_checkpoint, pick_device
    from tokeniser import Tokeniser
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--draft", action="append", required=True, help="label=checkpoint, repeatable")
    ap.add_argument("--tokeniser", required=True)
    ap.add_argument("--trace", required=True)
    ap.add_argument("--n", type=int, default=40, help="prompts")
    ap.add_argument("--n-max", type=int, default=48)
    ap.add_argument("--gamma", type=int, default=4)
    ap.add_argument("--stop-at-eot", action="store_true",
                    help="stop at end-of-text; by default every prompt decodes exactly n_max tokens, so short answers "
                         "do not hide the steady-state decode loop that step 28 prices")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    dev = pick_device(a.device)
    target, tmeta = load_checkpoint(a.target, dev)
    tok = Tokeniser.load(a.tokeniser)
    ctx = target.cfg.context
    trace = [r for r in read_trace(a.trace) if r["prompt_tokens"] + 2 <= ctx][: a.n]
    eot = tok.eot_id if a.stop_at_eot else None
    trace = [r for r in trace if a.stop_at_eot or r["prompt_tokens"] + a.n_max + a.gamma + 1 <= ctx]
    prompts = [(tok.encode(r["prompt"]),
                max(1, min(a.n_max, r["n_max"] if a.stop_at_eot else a.n_max, ctx - r["prompt_tokens"] - a.gamma - 1)))
               for r in trace]
    pos = int(statistics.median(len(p) for p, _ in prompts)) + 8
    print(f"target {a.target} ({tmeta.get('config_name')}, {target.cfg.n_layers} layers) on {dev.type}; "
          f"{len(prompts)} prompts; gamma {a.gamma}; temperature 0; "
          + ("stop at end-of-text" if a.stop_at_eot else f"{a.n_max} tokens each (end-of-text not a stop)"))

    drafts = []
    for spec in a.draft:
        label, path = spec.split("=", 1)
        draft, dmeta = load_checkpoint(path, dev)
        assert draft.cfg.vocab_size == target.cfg.vocab_size, "draft and target must share the vocabulary"
        drafts.append((label, dmeta, draft))
    # c: target and draft passes timed alternately, so a drifting clock affects both alike
    times = pass_times([target] + [d for _, _, d in drafts], pos)
    t_target = times[0]
    # every prompt runs plain, then speculative with each draft, back to back (same reason)
    t_plain, plain, spec_out = 0.0, [], {lab: ([], []) for lab, _, _ in drafts}
    for p, n in prompts:
        o, t = plain_generate(target, p, n, eot)
        plain.append(o); t_plain += t
        for lab, _, d in drafts:
            out, st = speculative_generate(target, d, p, n, gamma=a.gamma, temperature=0.0, eot=eot)
            spec_out[lab][0].append(out); spec_out[lab][1].append(st)
    n_tok = sum(len(o) - 1 for o in plain)                 # decode-phase tokens: after the first
    print(f"plain greedy, decode phase: {n_tok} tokens in {t_plain:.2f} s = {1e3 * t_plain / n_tok:.2f} ms per token; "
          f"one target pass {1e3 * t_target:.2f} ms")

    rows, ok_all = [], True
    for k, (label, dmeta, draft) in enumerate(drafts):
        c = times[k + 1] / t_target
        outs, stats_all = spec_out[label]
        t_spec = sum(s["decode_s"] for s in stats_all)
        same = sum(o == q for o, q in zip(outs, plain))
        drafted = sum(s["drafted"] for s in stats_all)
        alpha = sum(s["alpha_sum"] for s in stats_all) / max(1, drafted)
        iters = sum(s["iterations"] for s in stats_all)
        emitted = sum(s["emitted"] for s in stats_all)
        pred = walltime_factor(alpha, a.gamma, c)
        meas = (t_plain / n_tok) / (t_spec / sum(len(o) - 1 for o in outs))
        err = (meas - pred) / pred
        ok = same == len(prompts) and abs(err) <= 0.15
        ok_all &= ok
        rows.append((label, dmeta.get("config_name"), draft.cfg.n_layers, c, alpha, emitted / max(1, iters),
                     expected_tokens_per_iter(alpha, a.gamma), pred, meas, err, same))
    print(f"\n  {'draft':6s} {'config':8s} {'layers':>6s} {'c':>6s} {'alpha':>6s} {'tok/iter':>8s} {'formula':>8s} "
          f"{'predicted':>9s} {'measured':>8s} {'error':>6s}  identical")
    for (label, cname, L, c, alpha, tpi, e, pred, meas, err, same) in rows:
        print(f"  {label:6s} {str(cname):8s} {L:6d} {c:6.3f} {alpha:6.3f} {tpi:8.3f} {e:8.3f} {pred:8.2f}x {meas:7.2f}x "
              f"{100 * err:+5.0f}%  {same}/{len(prompts)}")
    print("  (tok/iter: measured tokens per iteration; formula: step 28's (1 - alpha^(g+1)) / (1 - alpha) from the "
          "measured alpha — they differ when acceptances cluster)")
    print(f"\ngate (greedy speculative = plain greedy for every prompt; each measured speedup within 15% of "
          f"walltime_factor(alpha, gamma, c)) -> {'PASS' if ok_all else 'FAIL'}")


if __name__ == "__main__":
    main()
