"""minigpt/verifiers/arithmetic.py — the task generator and the verifier (M4 step 15).

Two-operand arithmetic problems in the running example's format, with the
answer computed by the generator at the moment the problem is written, and a
verifier that parses a completion and compares it to that key.  Generator and
verifier are one file so that they agree by construction: a downloaded answer
key and a hand-written parser disagree on formats, and every disagreement is a
wrong reward (chapter step 15).

Two verifiers:
  verify_exact   — the first integer in the completion equals the key   (the real reward)
  verify_lenient — the key appears ANYWHERE in the completion            (build Stage 5's
                   proxy, one line different, exploited in chapter step 24)

A fixed held-out split — one problem in ten by a hash of (a, op, b) — is never
used for SFT or GRPO prompts, so every accuracy the build reports is on problems
the model did not train on.

Usage:
  python verifiers/arithmetic.py --n 5                      # print five problems with their keys
  python verifiers/arithmetic.py --write data_pt/arith_sft.jsonl --n 5000 --split train
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re

ARITH_TEMPLATE = "Question: What is {a} {op} {b}?\nAnswer:"
OPS = ("+", "-", "times")
_INT_RE = re.compile(r"-?\d+")


def _key(a: int, op: str, b: int) -> int:
    return a + b if op == "+" else a - b if op == "-" else a * b


def split_of(a: int, op: str, b: int) -> str:
    """'heldout' for one problem in ten, by a stable hash of the problem itself
    (not of its position in a sample), so train and held-out never overlap."""
    h = int(hashlib.sha256(f"{a}{op}{b}".encode()).hexdigest(), 16)
    return "heldout" if h % 10 == 0 else "train"


def make_problem(a: int, op: str, b: int) -> dict:
    return dict(prompt=ARITH_TEMPLATE.format(a=a, op=op, b=b), answer=_key(a, op, b), a=a, op=op, b=b,
                split=split_of(a, op, b))


def generate(n: int, seed: int = 0, *, max_operand: int = 99, max_times_operand: int = 12,
             ops: tuple[str, ...] = OPS, split: str | None = "train") -> list[dict]:
    """n problems drawn uniformly over operators, operands in [0, max_operand]
    for + and -, [0, max_times_operand] for 'times'.  split='train' / 'heldout'
    keeps only that split (drawing until n are found); None keeps both."""
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        op = rng.choice(ops)
        hi = max_times_operand if op == "times" else max_operand
        a, b = rng.randint(0, hi), rng.randint(0, hi)
        p = make_problem(a, op, b)
        if split is None or p["split"] == split:
            out.append(p)
    return out


def parse_answer(completion: str) -> int | None:
    """The first integer in the completion (before any end-of-text marker), or
    None if there is none.  '12', ' 12' and '12.' parse to 12; 'twelve' to None."""
    text = completion.split("<|eot|>")[0]
    m = _INT_RE.search(text)
    return int(m.group()) if m else None


def verify_exact(answer: int, completion: str) -> int:
    """1 if the first integer in the completion equals the key, else 0."""
    return int(parse_answer(completion) == answer)


def verify_lenient(answer: int, completion: str) -> int:
    """1 if the key appears anywhere in the completion as a whole integer.
    The one-line change that makes the reward exploitable (chapter step 24)."""
    text = completion.split("<|eot|>")[0]
    return int(any(int(m.group()) == answer for m in _INT_RE.finditer(text)))


VERIFIERS = {"exact": verify_exact, "lenient": verify_lenient}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-operand", type=int, default=99)
    ap.add_argument("--split", default="train", choices=["train", "heldout", "both"])
    ap.add_argument("--write", default=None, help="write problems as JSONL (prompt, response, answer) for SFT")
    args = ap.parse_args()
    probs = generate(args.n, args.seed, max_operand=args.max_operand,
                     split=None if args.split == "both" else args.split)
    if args.write:
        with open(args.write, "w") as f:
            for p in probs:
                f.write(json.dumps(dict(prompt=p["prompt"], response=f" {p['answer']}", answer=p["answer"],
                                        split=p["split"])) + "\n")
        print(f"wrote {len(probs)} problems -> {args.write}")
    else:
        for p in probs:
            print(repr(p["prompt"]), "->", p["answer"], f"[{p['split']}]")
        print("exact(' 12 and more') vs key 12:", verify_exact(12, " 12 and more"),
              "| lenient(' 10 11 12 13') vs key 12:", verify_lenient(12, " 10 11 12 13"),
              "| exact of the same:", verify_exact(12, " 10 11 12 13"))
