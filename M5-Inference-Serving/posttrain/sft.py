"""minigpt/posttrain/sft.py — supervised fine-tuning (M4 Stage 2; chapter steps 2–5).

M2's training loop with one change: the loss mask.  Each example is rendered
through the template (format.render_sft, or the arithmetic template for the
cold-start slice), encoded as prompt + response + eot, and trained on the
response tokens only.  Before and after, three measurements on held-out
examples — masked loss, format compliance (does it stop?), and exact-match
arithmetic accuracy — so that what SFT changed is a difference, not an impression.

Usage:
  python posttrain/sft.py --base runs_fw/ckpt_s110m.pt --tokeniser data_fw/tokeniser.json \\
      --alpaca data_pt/alpaca.parquet --arith 5000 --epochs 3 --out posttrain/ckpt_sft.pt
  python posttrain/sft.py --base runs_fw_smoke/ckpt_fit_e.pt --tokeniser data_fw_smoke/tokeniser.json \\
      --synthetic 4000 --arith 3000 --max-operand 20 --epochs 3 --out posttrain_smoke/ckpt_sft.pt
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
from tokeniser import Tokeniser  # noqa: E402
from posttrain.common import SFT_LR, load_checkpoint, lr_at, pick_device, save_checkpoint  # noqa: E402
from posttrain.data_pt import arith_sft, load_alpaca, synth_alpaca  # noqa: E402
from posttrain.format import collate, encode_example, masked_loss, masked_targets, render_sft  # noqa: E402
from posttrain.measure import arith_accuracy, format_compliance, heldout_loss  # noqa: E402
from verifiers.arithmetic import generate as gen_arith  # noqa: E402


def build_examples(tok, context: int, alpaca: list[dict], arith: list[dict]) -> tuple[list, list[str], int]:
    """-> (list of (x, y), the prompt texts, number dropped for length)."""
    exs, prompts, dropped = [], [], 0
    for ex in alpaca:
        p, r = render_sft(ex["instruction"], ex["input"], ex["output"])
        enc = encode_example(tok, p, r, context)
        if enc is None:
            dropped += 1
            continue
        exs.append(masked_targets(*enc)); prompts.append(p)
    for ex in arith:                                   # the cold-start slice, in the generator's own template
        enc = encode_example(tok, ex["prompt"], ex["response"], context)
        if enc is None:
            dropped += 1
            continue
        exs.append(masked_targets(*enc)); prompts.append(ex["prompt"])
    return exs, prompts, dropped


def train_sft(model, train_exs, device, *, epochs: int, batch: int, peak_lr: float, log_every: int = 50) -> None:
    """M2's loop: AdamW (decay on matrices only), warmup + cosine, clip 1.0;
    the loss is format.masked_loss — response tokens only."""
    decay = [p for p in model.parameters() if p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.ndim < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=peak_lr, betas=(0.9, 0.95), eps=1e-8)
    steps = epochs * math.ceil(len(train_exs) / batch)
    warmup = max(10, steps // 50)
    pad = model.cfg.vocab_size - 1
    rng = random.Random(0)
    step, t0 = 0, time.time()
    model.train()
    for ep in range(epochs):
        order = list(range(len(train_exs)))
        rng.shuffle(order)
        for i in range(0, len(order), batch):
            for g in opt.param_groups:
                g["lr"] = lr_at(step, steps, warmup, peak_lr)
            X, Y = collate([train_exs[j] for j in order[i:i + batch]], pad)
            logits, _ = model(X.to(device))
            loss = masked_loss(logits, Y.to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            if step % log_every == 0 or step == steps:
                print(f"  sft step {step:5d}/{steps}  epoch {ep+1}  loss {loss.item():.4f}  lr {lr_at(step, steps, warmup, peak_lr):.2e}"
                      f"  grad_norm {gnorm:.2f}  {time.time()-t0:.0f}s")
    model.eval()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="the checkpoint to post-train (M3's ckpt_s110m.pt, or any)")
    ap.add_argument("--tokeniser", required=True)
    ap.add_argument("--alpaca", default=None, help="tatsu-lab/alpaca parquet")
    ap.add_argument("--synthetic", type=int, default=0, help="use N synthetic instruction pairs instead of Alpaca")
    ap.add_argument("--arith", type=int, default=5000, help="size of the arithmetic cold-start slice (step 4)")
    ap.add_argument("--max-operand", type=int, default=99)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=32, help="sequences per optimiser step")
    ap.add_argument("--lr", type=float, default=None, help="peak; default: posttrain.common.SFT_LR[config] (~1/10 of pretraining)")
    ap.add_argument("--max-new", type=int, default=48, help="generation budget for the compliance / accuracy checks")
    ap.add_argument("--eval-n", type=int, default=200, help="held-out prompts for compliance; held-out problems for accuracy")
    ap.add_argument("--out", default="posttrain/ckpt_sft.pt")
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    model, meta = load_checkpoint(args.base, device)
    tok = Tokeniser.load(args.tokeniser)
    cfg = model.cfg
    peak = args.lr or SFT_LR.get(meta.get("config_name") or "", 1e-4)
    print(f"base {args.base} ({meta.get('config_name')}, {model.n_params():,} params, context {cfg.context}); device {device.type}; peak lr {peak:g}")

    alpaca = synth_alpaca(args.synthetic, seed=args.seed) if args.synthetic else (load_alpaca(args.alpaca) if args.alpaca else [])
    arith = arith_sft(args.arith, seed=args.seed, max_operand=args.max_operand)
    exs, prompts, dropped = build_examples(tok, cfg.context, alpaca, arith)
    rng = random.Random(args.seed)
    idx = list(range(len(exs))); rng.shuffle(idx)
    n_val = max(50, len(exs) // 20)
    val_idx, tr_idx = idx[:n_val], idx[n_val:]
    train_exs, val_exs = [exs[i] for i in tr_idx], [exs[i] for i in val_idx]
    val_prompts = [prompts[i] for i in val_idx][:args.eval_n]
    heldout = gen_arith(args.eval_n, seed=12345, max_operand=args.max_operand, split="heldout")
    toks = sum(int((y != -100).sum()) for _, y in train_exs)
    print(f"examples: {len(alpaca):,} instruction + {len(arith):,} arithmetic -> {len(exs):,} fit the context "
          f"({dropped:,} dropped for length); train {len(train_exs):,} / held-out {len(val_exs):,}; "
          f"{toks:,} response tokens per epoch x {args.epochs} epochs")

    before = dict(loss=heldout_loss(model, val_exs, device),
                  compliance=format_compliance(model, tok, val_prompts, args.max_new, device),
                  arith=arith_accuracy(model, tok, heldout, args.max_new, device))
    print(f"BEFORE (base): held-out masked loss {before['loss']:.4f}  format compliance {before['compliance']:.3f}  "
          f"held-out arithmetic exact-match {before['arith']:.3f}")

    t0 = time.time()
    train_sft(model, train_exs, device, epochs=args.epochs, batch=args.batch, peak_lr=peak)
    after = dict(loss=heldout_loss(model, val_exs, device),
                 compliance=format_compliance(model, tok, val_prompts, args.max_new, device),
                 arith=arith_accuracy(model, tok, heldout, args.max_new, device))
    print(f"AFTER  (sft) : held-out masked loss {after['loss']:.4f}  format compliance {after['compliance']:.3f}  "
          f"held-out arithmetic exact-match {after['arith']:.3f}   ({time.time()-t0:.0f}s)")
    gate = "PASS" if after["loss"] < before["loss"] else "FAIL"
    print(f"gate (held-out masked loss fell: {before['loss']:.4f} -> {after['loss']:.4f}): {gate}")
    save_checkpoint(args.out, model, stage="sft", parent=args.base, parent_meta=meta,
                    extra=dict(sft_before=before, sft_after=after, args=vars(args)))
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
