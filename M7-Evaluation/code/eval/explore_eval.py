"""minigpt/eval/explore_eval.py — M7 Stage 0: look at every item set before any model touches it.

Three item sets, three questions each — what is in it, how big, what will go
wrong when it is scored:

  probes      the twenty M3 probes: hash, families, which are keyed, which a rule can mark
  generator   M4's held-out arithmetic (C's 150 problems): distinct problems, the
              commuted-twin audit of M4's split (chapter step 6), item length
  gsm8k       the GSM8K test file: count, size, question length (the 13-gram
              question of step 5), answer-format quirks, two raw samples

Usage (from the repo root):
  python eval/explore_eval.py --gsm8k data_eval/gsm8k_test.jsonl
  python eval/explore_eval.py --gsm8k data_eval_smoke/gsm8k_test.jsonl --max-operand 10   # smoke
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics as st
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root
from eval.contamination import canonical_twins, expected_twin_rate  # noqa: E402
from eval.data_eval import load_gsm8k  # noqa: E402
from eval.items import PROBES, file_sha256, from_generator, from_probes, parse_gsm8k_answer  # noqa: E402
from verifiers.arithmetic import generate as gen_arith  # noqa: E402

NGRAM = 13          # step 5: GPT-3's 13-gram rule


def words(s: str) -> list[str]:
    return s.split()


def probes_section() -> None:
    items = from_probes()
    print("== probes ==")
    print(f"file {os.path.relpath(PROBES)}  sha256 {file_sha256(PROBES)}")
    fam = Counter(it.family for it in items)
    print("families:", ", ".join(f"{k} {v}" for k, v in fam.items()))
    by = Counter(it.scorer for it in items)
    keyed = [it.id for it in items if it.reference]
    check = [it.id for it in items if it.scorer.startswith("format_")]
    open_ = [it.id for it in items if it.scorer == "rubric"]
    print(f"keyed {len(keyed)}: {' '.join(keyed)}")
    print(f"checkable by a format rule {len(check)}: {' '.join(check)}")
    print(f"open (rubric or judge only) {len(open_)}: {' '.join(open_)}")
    print("scorers:", dict(by))
    w = [len(words(it.prompt)) for it in items]
    print(f"prompt length in words: min {min(w)}, median {st.median(w)}, max {max(w)};"
          f" prompts with >= {NGRAM} words: {sum(x >= NGRAM for x in w)} of {len(w)}")


def generator_section(n: int, seed: int, max_operand: int) -> None:
    print(f"\n== generator: M4's held-out set, n={n}, seed={seed}, operands <= {max_operand} (times <= 12) ==")
    probs = gen_arith(n, seed, max_operand=max_operand, split="heldout")
    keys = [(p["a"], p["op"], p["b"]) for p in probs]
    distinct = Counter(keys)
    ops = Counter(p["op"] for p in probs)
    print(f"draws {len(probs)}, distinct problems {len(distinct)}; by operator (draws): {dict(ops)}")
    per_op = {op: len({k for k in distinct if k[1] == op}) for op in ops}
    print(f"distinct by operator: {per_op}")
    top = distinct.most_common(3)
    print("most repeated:", ", ".join(f"{a} {op} {b} x{c}" for (a, op, b), c in top))
    tw = canonical_twins(probs)
    exp = expected_twin_rate(max_operand)
    print(f"commuted twin in M4's training split: {sum(tw)} of {len(tw)} draws ({sum(tw) / len(tw):.3f});"
          f" step 6's formula q(1-h) = {exp['q']:.3f} x 0.9 = {exp['rate']:.3f}")
    big = gen_arith(2000, seed, max_operand=max_operand, split="heldout")
    tb = canonical_twins(big)
    print(f"  on a 2,000-draw held-out sample: {sum(tb)} ({sum(tb) / len(tb):.4f})")
    from eval.contamination import words as norm_words
    w = [len(norm_words(p["prompt"])) for p in probs]
    print(f"prompt length in normalised words (step 5: punctuation stripped, so '+' and '-' drop out): {min(w)}–{max(w)}"
          f"  (no {NGRAM}-grams: step 5's scan cannot see these items)")
    print("samples:", " | ".join(repr(p["prompt"]) + f" -> {p['answer']}" for p in probs[:2]))


def gsm8k_section(path: str) -> None:
    print(f"\n== gsm8k: {path} ==")
    rows = load_gsm8k(path)
    size = os.path.getsize(path)
    print(f"problems {len(rows)}, size on disk {size / 1e6:.2f} MB, sha256 {file_sha256(path)[:16]}…")
    qw = [len(words(r["question"])) for r in rows]
    print(f"question length in words: min {min(qw)}, median {st.median(qw)}, mean {st.mean(qw):.1f}, max {max(qw)};"
          f" with >= {NGRAM} words: {sum(x >= NGRAM for x in qw)} ({sum(x >= NGRAM for x in qw) / len(qw):.1%})")
    tails = [r["answer"].split("####")[-1].strip() for r in rows]
    vals = [parse_gsm8k_answer(r["answer"]) for r in rows]
    commas = sum("," in t for t in tails)
    nonint = sum(not isinstance(v, int) for v in vals)
    neg = sum(v < 0 for v in vals)
    calc = sum(len(re.findall(r"<<[^>]*>>", r["answer"])) for r in rows)
    steps = [r["answer"].count("\n") for r in rows]
    print(f"final answers: {commas} written with a thousands separator, {nonint} non-integer, {neg} negative;"
          f" largest {max(vals)}")
    print(f"worked solutions: {calc} calculator annotations <<…>> in total; lines before '####':"
          f" median {st.median(steps)}, max {max(steps)}")
    print(f"answer tail forms: {Counter(re.sub(r'[0-9]', '9', t) for t in tails).most_common(4)}")
    for r in rows[:2]:
        print("sample question:", json.dumps(r["question"])[:220])
        print("sample answer:  ", json.dumps(r["answer"])[:220])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gsm8k", default="data_eval/gsm8k_test.jsonl")
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--max-operand", type=int, default=99)
    args = ap.parse_args()
    probes_section()
    generator_section(args.n, args.seed, args.max_operand)
    if os.path.exists(args.gsm8k):
        gsm8k_section(args.gsm8k)
    else:
        print(f"\n(no GSM8K file at {args.gsm8k}: run `python eval/data_eval.py --print-fetch`, or --synthetic)")
