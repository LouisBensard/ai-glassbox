"""minigpt/reasoning/cot.py — teaching the model to write its working (M6 build Stages 2–3; chapter steps 5–6).

  build_cot_examples  training-split chain problems rendered in one answer style and
                      encoded with M4's template and loss mask (posttrain/format.py):
                        direct  ' 66'                                     (the control)
                        cot     ' 58 + 27 = 85. 85 - 19 = 66. The answer is 66.'
                        filler  ' . . . . ... The answer is 66.'  as many tokens as cot,
                                no content: step 6's filler-token control
                      every demonstration is written by the generator, so none is wrong
  compare_direct_cot  the same held-out problems answered by each model in its own style:
                      greedy accuracy, sampled per-attempt success p-hat, how many sampled
                      answers parse, output tokens, FLOPs and measured time per attempt,
                      correct answers per GFLOP and per second (step 5's table)

Training is M4's posttrain/sft.py::train_sft, unchanged: the only new thing is the data.

  python reasoning/cot.py train --base posttrain/ckpt_grpo.pt --tokeniser data_fw/tokeniser.json --style cot \\
      --out posttrain/ckpt_cot.pt
  python reasoning/cot.py compare --tokeniser data_fw/tokeniser.json \\
      --model direct=posttrain/ckpt_direct.pt --model cot=posttrain/ckpt_cot.pt --model filler=posttrain/ckpt_filler.pt
"""
from __future__ import annotations

import argparse
import math
import os
import random
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root
from posttrain.common import SFT_LR, load_checkpoint, pick_device, save_checkpoint  # noqa: E402
from posttrain.format import encode_example, masked_targets  # noqa: E402
from posttrain.measure import heldout_loss  # noqa: E402
from posttrain.sft import train_sft  # noqa: E402
from reasoning.cost import attempt_flops  # noqa: E402
from reasoning.sampler import estimate_p, sample_n  # noqa: E402
from reasoning.tasks import (P_STAR, TRAIN_SEED, generate_tasks, has_final_answer, heldout_set,  # noqa: E402
                             parse_final, solution_text, verify_final)
from tokeniser import Tokeniser  # noqa: E402

STYLES = ("direct", "cot", "filler")
MAX_NEW = {"direct": 8, "cot": 48, "filler": 48}


def response_text(problem: dict, style: str, tok=None) -> str:
    """The response the model is trained to write.  Filler is padded with ' .' until it
    has at least as many tokens as the written-out working, so the two differ only in
    what the extra positions carry (step 6)."""
    if style == "direct":
        return f" {problem['answer']}"
    if style == "cot":
        return solution_text(problem)
    target, tail = len(tok.encode(solution_text(problem))), f" The answer is {problem['answer']}."
    dots = ""
    while len(tok.encode(dots + tail)) < target:
        dots += " ."
    return dots + tail


def build_cot_examples(tok, problems: list[dict], style: str, context: int) -> tuple[list, int]:
    """-> ([(x, y)] with the loss on the response and its end-of-text only, number
    dropped because prompt + response would not fit the context)."""
    exs, dropped = [], 0
    for p in problems:
        enc = encode_example(tok, p["prompt"], response_text(p, style, tok), context)
        if enc is None:
            dropped += 1
            continue
        exs.append(masked_targets(*enc))
    return exs, dropped


def parses(style: str, completion: str) -> bool:
    """Infrastructure: does this completion state an answer the verifier can read?
    Written-out styles must say 'answer is N' before end-of-text; a direct answer
    needs an integer before end-of-text."""
    if style == "direct":
        return parse_final(completion) is not None and "<|eot|>" in completion
    return has_final_answer(completion) and "<|eot|>" in completion


@torch.no_grad()
def compare_direct_cot(models: dict, tok, problems: list[dict], n: int, *, seed: int = 0,
                       time_problems: int = 8) -> dict:
    """models: name -> (model, style).  For each model, on the same problems: greedy
    accuracy; p-hat from n sampled attempts at temperature 1; the share of sampled
    attempts that parse; mean output tokens O (end-of-text included); FLOPs per
    attempt from step 3's formula; measured batch-1 seconds per attempt on this
    device; and P*'s own p-hat."""
    out = {}
    for name, (model, style) in models.items():
        mx = MAX_NEW[style]
        greedy = []
        for p in problems:
            ids = tok.encode(p["prompt"])
            g = sample_n(model, ids, 1, mx, tok.eot_id, temperature=0.0)[0]
            greedy.append(verify_final(p["answer"], tok.decode(g)))
        res = estimate_p(model, tok, problems, n, mx, seed=seed)
        parsed = sum(parses(style, t) for r in res for t in r["texts"]) / (n * len(problems))
        O = sum(sum(r["lengths"]) for r in res) / (n * len(problems))
        P = sum(len(tok.encode(p["prompt"])) for p in problems) / len(problems)
        flops = sum(attempt_flops(model.cfg, len(tok.encode(r["prompt"])), L) for r in res for L in r["lengths"]) / (n * len(problems))
        t0 = time.perf_counter()
        for p in problems[:time_problems]:
            sample_n(model, tok.encode(p["prompt"]), 1, mx, tok.eot_id, generator=torch.Generator().manual_seed(9))
        t_att = (time.perf_counter() - t0) / time_problems
        star = estimate_p(model, tok, [P_STAR], n, mx, seed=seed + 1)[0]
        p_mean = sum(r["p_hat"] for r in res) / len(res)
        out[name] = dict(style=style, greedy=sum(greedy) / len(greedy), p=p_mean, parsed=parsed, O=O, P=P,
                         flops=flops, seconds=t_att, p_star=star["p_hat"], star_answers=star["answers"][:6],
                         per_gflop=p_mean / (flops / 1e9), per_second=p_mean / t_att)
    return out


def print_comparison(rows: dict) -> None:
    print(f"  {'model':8s} {'style':7s} {'greedy':>7s} {'p-hat':>6s} {'parse':>6s} {'P':>5s} {'O':>6s} "
          f"{'GFLOPs/att':>11s} {'ms/att':>7s} {'right/GFLOP':>12s} {'right/s':>8s} {'P* p-hat':>9s}")
    for name, r in rows.items():
        print(f"  {name:8s} {r['style']:7s} {r['greedy']:7.3f} {r['p']:6.3f} {r['parsed']:6.3f} {r['P']:5.1f} {r['O']:6.2f} "
              f"{r['flops'] / 1e9:11.4f} {1e3 * r['seconds']:7.2f} {r['per_gflop']:12.3f} {r['per_second']:8.2f} {r['p_star']:9.3f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="step-by-step (or direct, or filler) fine-tuning with M4's train_sft")
    t.add_argument("--base", required=True, help="the checkpoint to fine-tune (M4's GRPO checkpoint for R110)")
    t.add_argument("--tokeniser", required=True)
    t.add_argument("--style", choices=STYLES, default="cot")
    t.add_argument("--n-train", type=int, default=10000, help="training-split chain problems (step 6: 10,000)")
    t.add_argument("--max-operand", type=int, default=99)
    t.add_argument("--epochs", type=int, default=3)
    t.add_argument("--batch", type=int, default=32)
    t.add_argument("--lr", type=float, default=None, help="peak; default posttrain.common.SFT_LR[config]")
    t.add_argument("--out", required=True)
    c = sub.add_parser("compare", help="step 5's table on the same held-out problems")
    c.add_argument("--tokeniser", required=True)
    c.add_argument("--model", action="append", required=True, help="name=checkpoint; style read from the checkpoint")
    c.add_argument("--n", type=int, default=64, help="sampled attempts per problem")
    c.add_argument("--n-problems", type=int, default=200)
    c.add_argument("--max-operand", type=int, default=99)
    c.add_argument("--min-parse", type=float, default=0.9)
    for s in (t, c):
        s.add_argument("--device", default=None)
        s.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    dev = pick_device(a.device)
    tok = Tokeniser.load(a.tokeniser)

    if a.cmd == "train":
        model, meta = load_checkpoint(a.base, dev)
        probs = generate_tasks(a.n_train, TRAIN_SEED, max_operand=a.max_operand, split="train")
        exs, dropped = build_cot_examples(tok, probs, a.style, model.cfg.context)
        rng = random.Random(a.seed); rng.shuffle(exs)
        n_val = max(50, len(exs) // 20)
        val, train = exs[:n_val], exs[n_val:]
        peak = a.lr or SFT_LR.get(meta.get("config_name") or "", 1e-4)
        toks = sum(int((y != -100).sum()) for _, y in train)
        print(f"base {a.base} ({meta.get('config_name')}, stage {meta.get('stage')}); style {a.style}; {len(exs):,} examples "
              f"({dropped} dropped for length); {toks:,} response tokens per epoch x {a.epochs}; peak lr {peak:g}; device {dev.type}")
        print(f"  example: {probs[0]['prompt']!r} -> {response_text(probs[0], a.style, tok)!r}")
        before = heldout_loss(model, val, dev)
        t0 = time.time()
        train_sft(model, train, dev, epochs=a.epochs, batch=a.batch, peak_lr=peak)
        after = heldout_loss(model, val, dev)
        print(f"held-out masked loss {before:.4f} -> {after:.4f}   ({time.time() - t0:.0f}s)")
        print(f"gate (held-out masked loss fell): {'PASS' if after < before else 'FAIL'}")
        save_checkpoint(a.out, model, stage=f"cot-{a.style}", parent=a.base, parent_meta=meta,
                        extra=dict(cot_style=a.style, cot_loss=(before, after), args=vars(a)))
        print(f"saved -> {a.out}")
        return

    models = {}
    for spec in a.model:
        name, path = spec.split("=", 1)
        m, meta = load_checkpoint(path, dev)
        ck = torch.load(path, map_location="cpu", weights_only=False)
        models[name] = (m, ck.get("cot_style", "direct"))
        print(f"  {name}: {path} ({meta.get('config_name')}, stage {meta.get('stage')}, style {models[name][1]})")
    probs = heldout_set(a.n_problems, a.max_operand)
    print(f"\n== step 5's comparison: {len(probs)} held-out chain problems, {a.n} attempts each at temperature 1 "
          f"(greedy: one attempt at temperature 0); ms/att measured at batch 1 on {dev.type}")
    rows = compare_direct_cot(models, tok, probs, a.n, seed=a.seed)
    print_comparison(rows)
    for name, r in rows.items():
        print(f"  P* answers, {name}: {r['star_answers']}")
    written = [n for n, r in rows.items() if r["style"] == "cot"]
    ok = all(rows[n]["parsed"] >= a.min_parse for n in written)
    shares = ", ".join(f"{n} {rows[n]['parsed']:.1%}" for n in written)
    print(f"\ngate (sampled written-out answers that parse >= {a.min_parse:.0%}: {shares}) "
          f"-> {'PASS' if ok and written else 'FAIL'}")


if __name__ == "__main__":
    main()
