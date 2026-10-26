"""minigpt/train.py — the single-accelerator training loop.

Chapter M2 section 10.  Everything the recipe table specifies is a flag here
with the table's value as its default: AdamW with (0.9, 0.95), weight decay
0.1 on matrices and none on norm gains, linear warmup then cosine decay to
10% of peak, gradient clipping at 1.0, batch size given in tokens.

The backward pass is computed by hand in backward.py (`--backward manual`, the
default); `--backward autograd` uses PyTorch's loss.backward() instead.  Both give
the same corrections (tests/test_backward.py).

Usage:
  python train.py --config smoke --data data_smoke --steps 300
  python train.py --config cpu2m --data data --steps 3000 --out ckpt_cpu2m.pt
  python train.py --config ref20m --data data --steps 8000 --batch-tokens 65536 --out ckpt_ref20m.pt
"""
from __future__ import annotations

import argparse
import math
import os
import time

import numpy as np
import torch

from accounting import arch_from_config, describe
from backward import loss_and_grads
from data import get_batch, load_token_stream, unigram_entropy
from model import CONFIGS, MiniGPT

# ------------------------------------------------------------ arguments
ap = argparse.ArgumentParser()
ap.add_argument("--config", default="smoke", choices=list(CONFIGS))
ap.add_argument("--data", default="data_smoke", help="directory with train.bin and val.bin")
ap.add_argument("--steps", type=int, default=300)
ap.add_argument("--batch-tokens", type=int, default=4096, help="tokens per optimiser step (B x context)")
ap.add_argument("--lr", type=float, default=None, help="peak learning rate; default from the recipe table")
ap.add_argument("--warmup", type=int, default=None, help="warmup steps; default 2%% of steps, min 20")
ap.add_argument("--min-lr-frac", type=float, default=0.1)
ap.add_argument("--weight-decay", type=float, default=0.1)
ap.add_argument("--beta2", type=float, default=0.95)
ap.add_argument("--clip", type=float, default=1.0)
ap.add_argument("--eval-every", type=int, default=100)
ap.add_argument("--eval-batches", type=int, default=8)
ap.add_argument("--log-every", type=int, default=25)
ap.add_argument("--out", default=None, help="checkpoint path")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--device", default=None, help="cuda | mps | cpu; default: the best one available")
ap.add_argument("--norm", default="pre", choices=["pre", "post"], help="exercise 6")
ap.add_argument("--no-rope", action="store_true", help="exercise 6")
ap.add_argument("--no-causal", action="store_true", help="exercise 6")
ap.add_argument("--backward", default="manual", choices=["manual", "autograd"],
                help="manual: the hand-written backward pass in backward.py; autograd: loss.backward()")
args = ap.parse_args()

# Peak learning rate by model size (§10 table).  [ESTIMATE] — tuned on the
# smoke path in-container; the reader's Stage 6 run may move ref20m by 2x.
DEFAULT_LR = {"smoke": 3e-3, "cpu2m": 2e-3, "ref20m": 1e-3}

torch.manual_seed(args.seed)
rng = np.random.default_rng(args.seed)
cfg = CONFIGS[args.config]
cfg.norm_placement, cfg.use_rope, cfg.causal = args.norm, not args.no_rope, not args.no_causal
if args.device is None:                       # NVIDIA, then Apple silicon (Metal), then CPU
    args.device = ("cuda" if torch.cuda.is_available()
                   else "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
                   else "cpu")
device = torch.device(args.device)
lr_peak = args.lr or DEFAULT_LR[args.config]
warmup = args.warmup if args.warmup is not None else max(20, args.steps // 50)
B = max(1, args.batch_tokens // cfg.context)

# ------------------------------------------------------------------ data
train_data = load_token_stream(os.path.join(args.data, "train.bin"))
val_data = load_token_stream(os.path.join(args.data, "val.bin"))
H1 = unigram_entropy(train_data, cfg.vocab_size)
print(f"train tokens {len(train_data):,}  val tokens {len(val_data):,}  "
      f"unigram entropy {H1:.3f} nats  ln(V) {math.log(cfg.vocab_size):.3f}")

# ----------------------------------------------------------------- model
model = MiniGPT(cfg).to(device)
print(describe(arch_from_config(cfg), cfg.context))
assert model.n_params() == __import__("accounting").params_total(arch_from_config(cfg))["total"]

# AdamW with decay on every matrix (dim >= 2: weights, embeddings) and none on
# the one-dimensional norm gains.  (§10: what weight decay is and is not applied to.)
decay = [p for p in model.parameters() if p.ndim >= 2]
no_decay = [p for p in model.parameters() if p.ndim < 2]
opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay},
                         {"params": no_decay, "weight_decay": 0.0}],
                        lr=lr_peak, betas=(0.9, args.beta2), eps=1e-8)


def lr_at(step: int) -> float:
    """Linear warmup to lr_peak, then cosine decay to min_lr_frac * lr_peak."""
    if step < warmup:
        return lr_peak * (step + 1) / warmup
    progress = (step - warmup) / max(1, args.steps - warmup)
    return lr_peak * (args.min_lr_frac + (1 - args.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * progress)))


@torch.no_grad()
def evaluate() -> float:
    model.eval()
    losses = []
    for _ in range(args.eval_batches):
        x, y = get_batch(val_data, B, cfg.context, rng)
        _, loss = model(x.to(device), y.to(device))
        losses.append(loss.item())
    model.train()
    return float(np.mean(losses))


# ------------------------------------------------------------------ loop
use_amp = device.type == "cuda" and args.backward == "autograd"   # bf16 autocast on NVIDIA only; the
                                                                   # hand-written backward runs fp32
print(f"config {args.config}: B={B} x T={cfg.context} = {B*cfg.context:,} tokens/step, "
      f"{args.steps} steps = {args.steps*B*cfg.context/1e6:.1f}M tokens; lr {lr_peak:g}, warmup {warmup}, device {device}, "
      f"backward {args.backward}")
model.train()
t0, tokens_seen = time.time(), 0
best_val = float("inf")
for step in range(args.steps):
    for g in opt.param_groups:
        g["lr"] = lr_at(step)
    x, y = get_batch(train_data, B, cfg.context, rng)
    x, y = x.to(device), y.to(device)
    opt.zero_grad(set_to_none=True)
    if args.backward == "manual":                # backward.py: the forward pass keeping what the backward
        loss = loss_and_grads(model, x, y)       # pass needs, then every backward step by hand; fills .grad
    else:
        if use_amp:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                _, loss = model(x, y)
        else:
            _, loss = model(x, y)
        loss.backward()                          # PyTorch derives the same backward pass automatically
    gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
    opt.step()
    tokens_seen += B * cfg.context

    if step % args.log_every == 0 or step == args.steps - 1:
        dt = time.time() - t0
        print(f"step {step:5d}  loss {loss.item():.4f}  lr {lr_at(step):.2e}  grad_norm {gnorm:.2f}  "
              f"{tokens_seen/dt:,.0f} tok/s")
    if (step + 1) % args.eval_every == 0 or step == args.steps - 1:
        val = evaluate()
        flag = "  <- below unigram entropy" if val < H1 else ""
        print(f"        val loss {val:.4f}{flag}")
        if val < best_val:
            best_val = val
        if args.out and val <= best_val:
            torch.save({"config": cfg.__dict__, "config_name": args.config, "state_dict": model.state_dict(),
                        "step": step + 1, "val_loss": val, "args": vars(args)}, args.out)

print(f"done: {tokens_seen:,} tokens in {time.time()-t0:.0f}s; best val {best_val:.4f}; "
      f"unigram entropy {H1:.3f}; gate {'PASS' if best_val < H1 else 'FAIL'}")
