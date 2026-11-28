"""minigpt/explore_posttrain.py — M4 Stage 0: look at the post-training data before any model touches it.

Three things, each a chapter step made visible:
  * the instruction set under the M3 tokeniser — how long the examples are, how
    many fit the model's context once templated (step 2), three raw samples;
  * the preference set — pairs, the chosen-minus-rejected length gap (step 6's
    length bias, as a number, before any training), the rater score gap, a sample;
  * the arithmetic generator — samples with their keys, the train/held-out split,
    and the two verifiers applied to the same completion (step 15 / step 24).

Usage:
  python explore_posttrain.py --tokeniser data_fw/tokeniser.json --alpaca data_pt/alpaca.parquet \\
         --prefs data_pt/ultrafeedback_train_prefs.parquet --context 512
  python explore_posttrain.py --tokeniser data_fw_smoke/tokeniser.json --synthetic 4000 --context 64
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tokeniser import Tokeniser  # noqa: E402
from posttrain.data_pt import load_alpaca, load_ultrafeedback, synth_alpaca, synth_prefs  # noqa: E402
from posttrain.format import encode_example, render_sft  # noqa: E402
from verifiers.arithmetic import generate, verify_exact, verify_lenient  # noqa: E402


def pct(xs, qs=(5, 50, 95, 100)):
    a = np.asarray(xs)
    return " ".join(f"{int(np.percentile(a, q))}" for q in qs) if len(a) else "—"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokeniser", required=True)
    ap.add_argument("--alpaca", default=None)
    ap.add_argument("--prefs", default=None)
    ap.add_argument("--synthetic", type=int, default=0, help="use N synthetic examples of each kind instead")
    ap.add_argument("--context", type=int, default=512)
    ap.add_argument("--max-operand", type=int, default=99)
    args = ap.parse_args()
    tok = Tokeniser.load(args.tokeniser)

    # ---- instruction set (steps 2, 4)
    sft = synth_alpaca(args.synthetic) if args.synthetic else (load_alpaca(args.alpaca) if args.alpaca else [])
    if sft:
        lens, kept, with_input = [], 0, 0
        for ex in sft:
            p, r = render_sft(ex["instruction"], ex["input"], ex["output"])
            with_input += bool(ex["input"].strip())
            n = len(tok.encode(p)) + len(tok.encode(r)) + 1
            lens.append(n)
            kept += n <= args.context
        print(f"instruction set: {len(sft):,} examples; {with_input:,} with an Input field")
        print(f"  templated length in tokens p5/p50/p95/max: {pct(lens)}")
        print(f"  fit the {args.context}-token context (kept for SFT): {kept:,} / {len(sft):,} = {100*kept/len(sft):.1f}%")
        print("  --- three raw samples (templated) ---")
        for ex in sft[:3]:
            p, r = render_sft(ex["instruction"], ex["input"], ex["output"])
            print("  " + repr((p + r)[:160]))

    # ---- preference set (step 6)
    prefs = synth_prefs(args.synthetic) if args.synthetic else (load_ultrafeedback(args.prefs) if args.prefs else [])
    if prefs:
        lc, lr, kept, gaps = [], [], 0, []
        for ex in prefs:
            p, c = render_sft(ex["prompt"], "", ex["chosen"])
            _, r = render_sft(ex["prompt"], "", ex["rejected"])
            nc, nr = len(tok.encode(c)) + 1, len(tok.encode(r)) + 1
            np_ = len(tok.encode(p))
            lc.append(nc); lr.append(nr)
            kept += (np_ + max(nc, nr)) <= args.context
            if ex.get("score_chosen") is not None and ex.get("score_rejected") is not None:
                gaps.append(ex["score_chosen"] - ex["score_rejected"])
        lc, lr = np.asarray(lc), np.asarray(lr)
        print(f"preference set: {len(prefs):,} pairs; both responses fit the context in {kept:,} = {100*kept/len(prefs):.1f}%")
        print(f"  chosen length  p5/p50/p95/max: {pct(lc)}   rejected: {pct(lr)}")
        print(f"  LENGTH BIAS (step 6): mean chosen - rejected = {lc.mean()-lr.mean():+.1f} tokens; "
              f"chosen longer in {100*(lc > lr).mean():.1f}% of pairs (50% would be no bias)")
        if gaps:
            print(f"  rater score gap chosen - rejected: mean {np.mean(gaps):.2f}, p5/p50/p95 {pct(gaps, (5, 50, 95))}")
        ex = prefs[0]
        print("  --- one pair ---")
        print("  prompt  :", repr(ex["prompt"][:120]))
        print("  chosen  :", repr(ex["chosen"][:120]))
        print("  rejected:", repr(ex["rejected"][:120]))

    # ---- the generator and the two verifiers (steps 15, 24)
    probs = generate(2000, 0, max_operand=args.max_operand, split=None)
    held = sum(p["split"] == "heldout" for p in probs)
    print(f"arithmetic generator: 2,000 problems, operands <= {args.max_operand}; held-out share {100*held/2000:.1f}% "
          f"(by hash of the problem, never trained on)")
    for p in probs[:3]:
        n = len(tok.encode(p["prompt"])) + len(tok.encode(f" {p['answer']}")) + 1
        print(f"  {p['prompt']!r} -> {p['answer']}  [{p['split']}, {n} tokens with answer and eot]")
    k = probs[0]["answer"]
    hack = " " + " ".join(str(k + d) for d in range(-2, 3))
    print(f"  verifiers on the completion {hack!r} for key {k}: exact={verify_exact(k, hack)} lenient={verify_lenient(k, hack)}"
          f"   <- step 24: the lenient reward is 1 for a completion that did not answer")
    print("gate: statistics printed; run `python -m pytest tests/test_verifiers.py tests/test_format.py -q`")


if __name__ == "__main__":
    main()
