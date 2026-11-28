"""minigpt/eval/traced_pass.py — one real input through the whole M7 harness, file by file, with real
shapes and values at every step (build Stage 8's traced pass; README M7 "The traced pass").

The input is one of C's held-out problems (M4's evaluation seed 12345): by default the first on which
DPO and GRPO answer differently and only one is right, so every stage has something to show.  It goes:
  items -> runner (prompt, tokens, forward pass, greedy decode) -> scorers (three rules) ->
  stats (its part in each paired comparison) -> contamination (canonical twin, n-grams, Min-K%) ->
  judge (one pair, both orders) -> report (the row it lands in)

Usage (from the repo root):
  python eval/traced_pass.py --checkpoints runs_fw_smoke/ckpt_fit_e.pt posttrain_smoke/ckpt_{sft,dpo,grpo}.pt \\
      --tokeniser data_fw_smoke/tokeniser.json --max-operand 10
"""
from __future__ import annotations

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root
from eval.contamination import canonical, canonical_twins, min_k_prob, ngram_index, token_logprobs, words  # noqa: E402
from eval.items import from_generator, prompts_only  # noqa: E402
from eval.judge import StubJudge, judge_both_orders  # noqa: E402
from eval.runner import build_prompt, complete  # noqa: E402
from eval.scorers import cut, exact_string, first_integer, lenient, normalise  # noqa: E402
from eval.stats import mcnemar_exact  # noqa: E402
from posttrain.common import load_checkpoint, pick_device  # noqa: E402
from posttrain.measure import greedy_complete  # noqa: E402
from tokeniser import Tokeniser  # noqa: E402
from verifiers.arithmetic import split_of  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", nargs=4, required=True, metavar=("BASE", "SFT", "DPO", "GRPO"))
    ap.add_argument("--tokeniser", required=True)
    ap.add_argument("--max-operand", type=int, default=99)
    ap.add_argument("--max-new", type=int, default=16)
    ap.add_argument("--index", type=int, default=None, help="which of the 150 (default: the first DPO/GRPO disagreement)")
    a = ap.parse_args()
    dev = pick_device()
    tok = Tokeniser.load(a.tokeniser)

    print("== 1. eval/items.py — the item record")
    items = from_generator(150, seed=12345, max_operand=a.max_operand)
    models = []
    for path in a.checkpoints:
        model, meta = load_checkpoint(path, dev)
        models.append((meta.get("stage") or "base", model))
    if a.index is None:       # the first problem DPO and GRPO answer differently, one of them correctly: the informative case
        def g(k, x):
            return complete(models[k][1], tok, x.prompt, a.max_new, dev)
        a.index = next((n for n, x in enumerate(items) if cut(g(2, x)) != cut(g(3, x))
                        and first_integer(g(2, x), x.reference) != first_integer(g(3, x), x.reference)), 0)
    it = items[a.index]
    print(f"from_generator(150, seed=12345, max_operand={a.max_operand})[{a.index}] = Item(id={it.id!r}, family={it.family!r}, "
          f"scorer={it.scorer!r}, reference={it.reference!r}, cluster={it.cluster!r})")
    print(f"  prompt {it.prompt!r}; draws of this problem among the 150: {sum(x.cluster == it.cluster for x in items)}")
    pid, prompt = prompts_only([it])[0]
    print(f"prompts_only -> ({pid!r}, {prompt!r})   # the key '{it.reference}' is not in what the runner receives")

    print("\n== 2. eval/runner.py — prompt, tokens, forward pass, greedy decode")
    full = build_prompt(prompt)
    ids = tok.encode(full)
    print(f"build_prompt(prompt, exemplars=[]) == prompt: {full == prompt}  (k = 0 exemplars)")
    print(f"tokeniser.encode -> {len(ids)} ids: {ids}")
    outs = []
    stage, m = models[3]
    with torch.no_grad():
        logits, _ = m(torch.tensor([ids], device=dev))
    p = torch.softmax(logits[0, -1].float(), dim=-1)
    top = torch.topk(p, 3)
    print(f"{stage}: model(ids) -> logits {tuple(logits.shape)} (batch, positions, vocabulary); next-token top 3: "
          + ", ".join(f"{tok.decode([i])!r} {v:.3f}" for v, i in zip(top.values.tolist(), top.indices.tolist())))
    for stage, model in models:
        y = complete(model, tok, full, a.max_new, dev)
        same = y == greedy_complete(model, tok, full, a.max_new, dev)
        outs.append((stage, y))
        print(f"  {stage:18s} greedy output {y!r}  (identical to M4's greedy_complete: {same})")

    print("\n== 3. eval/scorers.py — three marking rules on the same text")
    for stage, y in outs:
        print(f"  {stage:18s} cut -> {cut(y)!r}, normalise -> {normalise(y)!r}; exact {exact_string(y, it.reference)}, "
              f"first integer {first_integer(y, it.reference)}, anywhere {lenient(y, it.reference)}")
    marks = [first_integer(y, it.reference) for _, y in outs]

    print("\n== 4. eval/stats.py — this item's part in each paired comparison (step 18)")
    for (sa, ya), (sb, yb), xa, xb in zip(outs, outs[1:], marks, marks[1:]):
        d = xb - xa
        role = "b (only the later checkpoint right)" if d == 1 else "c (only the earlier right)" if d == -1 else \
            "concordant (drops out of the test)"
        print(f"  {sa} -> {sb}: marks {xa} -> {xb}, d = {d:+d}: {role}")
    print(f"  e.g. a comparison with b = 3, c = 1 on 44 problems: mcnemar_exact(3, 1)['p'] = {mcnemar_exact(3, 1)['p']:.3f}")

    print("\n== 5. eval/contamination.py — could this item have leaked?")
    pr = dict(a=it.meta["a"], op=it.meta["op"], b=it.meta["b"])
    print(f"  canonical{(pr['a'], pr['op'], pr['b'])} = {canonical(pr['a'], pr['op'], pr['b'])}; split of the problem "
          f"{split_of(pr['a'], pr['op'], pr['b'])!r}; commuted twin in training: {canonical_twins([pr])[0]}")
    w = words(it.prompt)
    print(f"  words {w} -> {len(w)} words, ngram_index n_grams = {ngram_index([it.prompt], 13)['n_grams']} (no 13-gram: step 5 cannot test it)")
    base = models[0][1]
    lp = token_logprobs(base, tok, it.prompt, dev)
    print(f"  token_logprobs under base: {len(lp)} values, lowest three {sorted(lp)[:3]}; "
          f"min_k_prob(k = 0.2) = {min_k_prob(lp, 0.2):.3f}")

    print("\n== 6. eval/judge.py — the DPO and GRPO answers as one pair, both orders (step 10)")
    pa, pb = cut(outs[2][1]).strip(), cut(outs[3][1]).strip()
    if pa == pb:
        print(f"  DPO and GRPO wrote the same text ({pa!r}): this item is one of the pairs the judge never sees")
    else:
        j = StubJudge(quality=lambda q, s, m: float(first_integer(s, it.reference)), position_bias=0.8, tie_band=0.3)
        r = judge_both_orders(j, [dict(id=it.id, question=it.prompt, a=pa, b=pb)])[0]
        print(f"  StubJudge: (DPO first) -> {r['slot1']} = {r['chosen1']}; (GRPO first) -> {r['slot2']} = {r['chosen2']};"
              f" debiased verdict {r['chosen1'] if r['chosen1'] == r['chosen2'] else 'tie'}")

    print("\n== 7. eval/report.py — where it lands")
    firsts = {}
    for x in items:
        firsts.setdefault(x.cluster, x.id)
    lead = firsts[it.cluster] == it.id
    print(f"  cluster {it.cluster!r}: {'the first of its draws, so it is this problem' + chr(39) + 's row' if lead else 'a repeat draw; the problem' + chr(39) + 's row is ' + firsts[it.cluster]} "
          f"in the 'C distinct' comparisons; every draw enters the secondary 'C draws' lines (errata E13)")


if __name__ == "__main__":
    main()
