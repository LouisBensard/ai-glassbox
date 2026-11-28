"""minigpt/reasoning/explore_tasks.py — M6 Stage 0: the task families, explored before any model sees them.

Prints, for the generator in reasoning/tasks.py and the tokeniser the models were
trained with: the running example P* with its split and token counts; raw samples of
both families; the split's share and disjointness; the key distribution; prompt and
answer lengths in tokens and how many fit the context; how numbers tokenise; and
step 1's marking table.  --write saves the training and held-out sets as JSONL so the
sizes on disk are real and the sets can be read by eye.

  python reasoning/explore_tasks.py --tokeniser data_fw/tokeniser.json --context 512
  python reasoning/explore_tasks.py --tokeniser data_fw_smoke/tokeniser.json --context 64 --max-operand 10
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root
from reasoning.tasks import (P_STAR, TRAIN_SEED, check_steps, generate_tasks, heldout_set, parse_final,  # noqa: E402
                             solution_text, verify_final)
from tokeniser import Tokeniser  # noqa: E402
from verifiers.arithmetic import split_of, verify_exact  # noqa: E402


def pct(xs, q):
    s = sorted(xs)
    return s[min(len(s) - 1, int(q * (len(s) - 1) + 0.5))]


def lengths(tok, probs):
    """Infrastructure: (P, O_direct, O_written) in tokens per problem; O includes end-of-text."""
    return [(len(tok.encode(p["prompt"])), len(tok.encode(f" {p['answer']}")) + 1,
             len(tok.encode(solution_text(p))) + 1) for p in probs]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokeniser", required=True)
    ap.add_argument("--context", type=int, default=512)
    ap.add_argument("--max-operand", type=int, default=99)
    ap.add_argument("--n-train", type=int, default=10000, help="size of the step-by-step fine-tuning set (Stage 2)")
    ap.add_argument("--write", default=None, help="directory: write chains_train.jsonl and chains_heldout.jsonl")
    a = ap.parse_args()
    tok = Tokeniser.load(a.tokeniser)

    print("== 1. the running example P*")
    P, Od, Ow = lengths(tok, [P_STAR])[0]
    print(f"  {P_STAR['prompt']!r} -> key {P_STAR['answer']}, split {P_STAR['split']} (SHA-256 of the prompt mod 10 = 0)")
    print(f"  its single steps under M4's split: 58 + 27 -> {split_of(58, '+', 27)}, 85 - 19 -> {split_of(85, '-', 19)}")
    print(f"  tokens: P = {P}, O direct = {Od} (' 66' + end-of-text), O written-out = {Ow}; "
          f"P + O written = {P + Ow} {'fits' if P + Ow <= a.context else 'DOES NOT FIT'} context {a.context}")

    print("\n== 2. raw samples, verbatim, with the written-out answer the fine-tuning set uses")
    for fam in ("chain", "word"):
        for p in generate_tasks(2, seed=1, family=fam, max_operand=a.max_operand, split=None):
            print(f"  [{fam}, {p['split']}] {p['prompt']!r} -> {p['answer']}\n      {solution_text(p)!r}")

    print("\n== 3. the split and the keys (20,000 chain draws, both splits)")
    allp = generate_tasks(20000, seed=0, max_operand=a.max_operand, split=None)
    n_held = sum(p["split"] == "heldout" for p in allp)
    distinct = len({p["prompt"] for p in allp})
    print(f"  held out: {n_held:,} of {len(allp):,} = {100 * n_held / len(allp):.1f}%; distinct prompts {distinct:,} "
          f"of {(a.max_operand + 1) ** 3 * 4:,} possible")
    train = {p["prompt"] for p in generate_tasks(a.n_train, TRAIN_SEED, max_operand=a.max_operand, split="train")}
    held = heldout_set(200, a.max_operand)
    print(f"  fine-tuning set {len(train):,} distinct train prompts; evaluation set {len(held)} held-out prompts; "
          f"overlap {len(train & {p['prompt'] for p in held})}")
    both = sum(split_of(*s[:3]) == "train" for p in held for s in p["steps"][:1]) / len(held)
    both2 = sum(all(split_of(*s[:3]) == "train" for s in p["steps"]) for p in held) / len(held)
    print(f"  held-out chains whose first single step is in M4's train split: {100 * both:.0f}%; both steps: {100 * both2:.0f}%")
    keys = [p["answer"] for p in allp]
    print(f"  key min {min(keys)}  p10 {pct(keys, .1)}  p50 {pct(keys, .5)}  p90 {pct(keys, .9)}  max {max(keys)}; "
          f"negative {100 * sum(k < 0 for k in keys) / len(keys):.1f}%; ops {dict(collections.Counter(p['prompt'].split()[4] + p['prompt'].split()[6] for p in allp[:4000]))}")

    print("\n== 4. lengths in tokens (P prompt; O includes end-of-text), held-out sets of 200")
    for fam in ("chain", "word"):
        L = lengths(tok, heldout_set(200, a.max_operand, family=fam))
        for name, col in (("P", 0), ("O direct", 1), ("O written", 2)):
            xs = [r[col] for r in L]
            print(f"  {fam:5s} {name:9s} min {min(xs):3d}  p50 {pct(xs, .5):3d}  p90 {pct(xs, .9):3d}  max {max(xs):3d}")
        fit = sum(r[0] + r[2] <= a.context for r in L)
        print(f"  {fam:5s} written-out answer fits context {a.context}: {fit}/{len(L)}")

    print("\n== 5. how numbers tokenise (the model reads these pieces, not numbers)")
    for s in (" 7", " 58", " 85", " 100", " -19", " = 66."):
        ids = tok.encode(s)
        print(f"  {s!r:9s} -> {len(ids)} tokens {[tok.decode([i]) for i in ids]}")

    print("\n== 6. marking: step 1's table (M4's first-integer rule against final(y)), and the step check")
    for c in (" 66<|eot|>", solution_text(P_STAR) + "<|eot|>", " 58 + 27 = 75. 75 - 19 = 56. The answer is 56.<|eot|>"):
        print(f"  {c!r}\n      M4 verify_exact {verify_exact(66, c)}  final {parse_final(c)}  V {verify_final(66, c)}  "
              f"steps {[(s['text'], s['arithmetic_ok'], s['on_track']) for s in check_steps(P_STAR, c)]}")

    if a.write:
        os.makedirs(a.write, exist_ok=True)
        for name, probs in (("chains_train", generate_tasks(a.n_train, TRAIN_SEED, max_operand=a.max_operand, split="train")),
                            ("chains_heldout", held)):
            path = os.path.join(a.write, f"{name}.jsonl")
            with open(path, "w") as f:
                for p in probs:
                    f.write(json.dumps(dict(prompt=p["prompt"], answer=p["answer"], solution=solution_text(p),
                                            split=p["split"])) + "\n")
            print(f"\nwrote {len(probs):,} problems -> {path} ({os.path.getsize(path):,} bytes)", end="")
        print()


if __name__ == "__main__":
    main()
