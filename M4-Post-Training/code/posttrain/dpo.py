"""minigpt/posttrain/dpo.py — direct preference optimization (M4 Stage 3; chapter steps 11–14).

The loss of step 12, exactly:

    L = -log sigmoid( beta * [ log pi(y_w|x) - log pi_ref(y_w|x) ] - beta * [ log pi(y_l|x) - log pi_ref(y_l|x) ] )

with the reference a frozen copy of the SFT checkpoint and the sequence
log-probabilities summed over response tokens only (the mask of step 3).  At
step 0 the policy IS the reference, so the loss is exactly ln 2 on every pair —
the gate that checks the implementation before any update (tests/test_dpo.py).

Measured before and after: the policy's preference on held-out pairs (does
log pi(chosen) exceed log pi(rejected)?), the implicit-reward accuracy, and the
same arithmetic / compliance checks as SFT — so the alignment tax (step 26) is
a number.

Usage:
  python posttrain/dpo.py --sft posttrain/ckpt_sft.pt --tokeniser data_fw/tokeniser.json \\
      --prefs data_pt/ultrafeedback_train_prefs.parquet --beta 0.1 --out posttrain/ckpt_dpo.pt
  python posttrain/dpo.py --sft posttrain_smoke/ckpt_sft.pt --tokeniser data_fw_smoke/tokeniser.json \\
      --synthetic 3000 --beta 0.1 --out posttrain_smoke/ckpt_dpo.pt
"""
from __future__ import annotations

import argparse
import copy
import math
import os
import random
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root
from tokeniser import Tokeniser  # noqa: E402
from posttrain.common import SFT_LR, load_checkpoint, lr_at, pick_device, save_checkpoint  # noqa: E402
from posttrain.data_pt import load_ultrafeedback, synth_prefs  # noqa: E402
from posttrain.format import IGNORE, collate, encode_example, masked_targets, render_sft  # noqa: E402
from posttrain.measure import arith_accuracy, format_compliance  # noqa: E402
from verifiers.arithmetic import generate as gen_arith  # noqa: E402


# ----------------------------------------------------------- the pieces
def sequence_logprob(model, X: torch.Tensor, Y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """-> (log pi(y|x) summed over response tokens, response length) per row.
    X, Y from collate: Y holds the response tokens to predict and IGNORE elsewhere."""
    logits, _ = model(X)                                            # (B, T, V)
    logp = F.log_softmax(logits.float(), dim=-1)
    mask = Y != IGNORE
    tgt = Y.clamp_min(0)
    tok_lp = logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1) * mask  # (B, T): 0 at prompt / pad positions
    return tok_lp.sum(-1), mask.sum(-1)


def dpo_loss(pi_w, pi_l, ref_w, ref_l, beta: float, *, len_w=None, len_l=None, length_norm: bool = False):
    """Step 12's loss.  Returns (loss, margin, implicit rewards r_w, r_l), all per pair.
    length_norm divides each log-ratio by its response length (step 14's variant)."""
    lw, ll = pi_w - ref_w, pi_l - ref_l                             # log pi/pi_ref, chosen and rejected
    if length_norm:
        lw, ll = lw / len_w.clamp_min(1), ll / len_l.clamp_min(1)
    r_w, r_l = beta * lw, beta * ll                                 # the implicit rewards (minus beta log Z, which cancels)
    margin = r_w - r_l
    return -F.logsigmoid(margin), margin, r_w, r_l


def build_pairs(tok, context: int, prefs: list[dict]) -> tuple[list, int]:
    """-> list of ((x_w, y_w), (x_l, y_l)) and the count dropped for length."""
    pairs, dropped = [], 0
    for ex in prefs:
        p, c = render_sft(ex["prompt"], "", ex["chosen"])
        _, r = render_sft(ex["prompt"], "", ex["rejected"])
        ec, er = encode_example(tok, p, c, context), encode_example(tok, p, r, context)
        if ec is None or er is None or ex["chosen"].strip() == ex["rejected"].strip():
            dropped += 1
            continue
        pairs.append((masked_targets(*ec), masked_targets(*er)))
    return pairs, dropped


@torch.no_grad()
def pair_stats(policy, ref, pairs, device, beta: float, batch: int = 16, length_norm: bool = False) -> dict:
    """On held-out pairs: mean DPO loss, implicit-reward accuracy (margin > 0),
    and the policy's own preference (log pi(chosen) > log pi(rejected))."""
    policy.eval()
    pad = policy.cfg.vocab_size - 1
    losses, acc, pref = [], 0, 0
    for i in range(0, len(pairs), batch):
        chunk = pairs[i:i + batch]
        X, Y = collate([c for c, _ in chunk] + [r for _, r in chunk], pad)
        X, Y = X.to(device), Y.to(device)
        lp, ln = sequence_logprob(policy, X, Y)
        rlp, _ = sequence_logprob(ref, X, Y)
        n = len(chunk)
        loss, margin, _, _ = dpo_loss(lp[:n], lp[n:], rlp[:n], rlp[n:], beta, len_w=ln[:n], len_l=ln[n:], length_norm=length_norm)
        losses.append(loss.sum().item()); acc += (margin > 0).sum().item(); pref += (lp[:n] > lp[n:]).sum().item()
    N = len(pairs)
    return dict(loss=sum(losses) / N, implicit_acc=acc / N, policy_prefers_chosen=pref / N)


def train_dpo(policy, ref, pairs, device, *, beta: float, epochs: int, batch: int, peak_lr: float,
              length_norm: bool = False, log_every: int = 25) -> None:
    """Gradient descent on the mean DPO loss: the policy's four forward passes
    per pair (chosen, rejected; under the policy with grad, under the frozen
    reference without) — step 13's update."""
    decay = [p for p in policy.parameters() if p.ndim >= 2]
    no_decay = [p for p in policy.parameters() if p.ndim < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.0}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=peak_lr, betas=(0.9, 0.95), eps=1e-8)
    steps = epochs * math.ceil(len(pairs) / batch)
    warmup = max(5, steps // 20)
    pad = policy.cfg.vocab_size - 1
    rng = random.Random(0)
    step, t0 = 0, time.time()
    policy.train()
    for ep in range(epochs):
        order = list(range(len(pairs))); rng.shuffle(order)
        for i in range(0, len(order), batch):
            for g in opt.param_groups:
                g["lr"] = lr_at(step, steps, warmup, peak_lr)
            chunk = [pairs[j] for j in order[i:i + batch]]
            X, Y = collate([c for c, _ in chunk] + [r for _, r in chunk], pad)
            X, Y = X.to(device), Y.to(device)
            n = len(chunk)
            with torch.no_grad():
                rlp, _ = sequence_logprob(ref, X, Y)
            lp, ln = sequence_logprob(policy, X, Y)
            loss, margin, _, _ = dpo_loss(lp[:n], lp[n:], rlp[:n], rlp[n:], beta, len_w=ln[:n], len_l=ln[n:], length_norm=length_norm)
            loss = loss.mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gnorm = torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()
            step += 1
            if step == 1:
                print(f"  dpo step 0 loss (policy == reference, should be ln 2 = 0.6931): {loss.item():.4f}")
            if step % log_every == 0 or step == steps:
                print(f"  dpo step {step:5d}/{steps}  loss {loss.item():.4f}  margin {margin.mean().item():+.3f}  "
                      f"acc {(margin > 0).float().mean().item():.2f}  grad_norm {gnorm:.2f}  {time.time()-t0:.0f}s")
    policy.eval()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft", required=True, help="the SFT checkpoint: policy initialisation AND frozen reference")
    ap.add_argument("--tokeniser", required=True)
    ap.add_argument("--prefs", default=None, help="UltraFeedback train_prefs parquet")
    ap.add_argument("--synthetic", type=int, default=0, help="use N synthetic preference pairs instead")
    ap.add_argument("--max-pairs", type=int, default=20000, help="cap on pairs used (after the length filter)")
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--length-norm", action="store_true", help="step 14's length-normalised variant (Tülu 3's choice)")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch", type=int, default=16, help="pairs per optimiser step (2x sequences)")
    ap.add_argument("--lr", type=float, default=None, help="peak; default 0.3 x SFT_LR[config]")
    ap.add_argument("--max-new", type=int, default=48)
    ap.add_argument("--max-operand", type=int, default=99)
    ap.add_argument("--eval-n", type=int, default=200)
    ap.add_argument("--out", default="posttrain/ckpt_dpo.pt")
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    policy, meta = load_checkpoint(args.sft, device)
    ref = copy.deepcopy(policy).eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    tok = Tokeniser.load(args.tokeniser)
    cfg = policy.cfg
    peak = args.lr or 0.3 * SFT_LR.get(meta.get("config_name") or "", 1e-4)
    print(f"policy = reference = {args.sft} ({meta.get('config_name')}, stage {meta.get('stage')}); device {device.type}; "
          f"beta {args.beta}; peak lr {peak:g}; length_norm {args.length_norm}")

    prefs = synth_prefs(args.synthetic, seed=args.seed + 1) if args.synthetic else load_ultrafeedback(args.prefs)
    pairs, dropped = build_pairs(tok, cfg.context, prefs)
    rng = random.Random(args.seed); rng.shuffle(pairs)
    pairs = pairs[:args.max_pairs]
    n_val = max(50, len(pairs) // 20)
    val_pairs, train_pairs = pairs[:n_val], pairs[n_val:]
    print(f"pairs: {len(prefs):,} loaded, {dropped:,} dropped (length or identical) -> train {len(train_pairs):,} / held-out {len(val_pairs):,}")

    heldout = gen_arith(args.eval_n, seed=12345, max_operand=args.max_operand, split="heldout")
    val_prompts = [tok.decode(c[0].tolist()).split("Response:")[0] + "Response:" for c, _ in val_pairs[:args.eval_n]]
    before = pair_stats(policy, ref, val_pairs, device, args.beta, length_norm=args.length_norm)
    before.update(arith=arith_accuracy(policy, tok, heldout, args.max_new, device),
                  compliance=format_compliance(policy, tok, val_prompts, args.max_new, device))
    print(f"BEFORE (sft): held-out DPO loss {before['loss']:.4f} (ln 2 = 0.6931)  implicit-reward acc {before['implicit_acc']:.3f}  "
          f"policy prefers chosen {before['policy_prefers_chosen']:.3f}  arithmetic {before['arith']:.3f}  compliance {before['compliance']:.3f}")

    t0 = time.time()
    train_dpo(policy, ref, train_pairs, device, beta=args.beta, epochs=args.epochs, batch=args.batch, peak_lr=peak,
              length_norm=args.length_norm)
    after = pair_stats(policy, ref, val_pairs, device, args.beta, length_norm=args.length_norm)
    after.update(arith=arith_accuracy(policy, tok, heldout, args.max_new, device),
                 compliance=format_compliance(policy, tok, val_prompts, args.max_new, device))
    print(f"AFTER  (dpo): held-out DPO loss {after['loss']:.4f}  implicit-reward acc {after['implicit_acc']:.3f}  "
          f"policy prefers chosen {after['policy_prefers_chosen']:.3f}  arithmetic {after['arith']:.3f}  compliance {after['compliance']:.3f}   ({time.time()-t0:.0f}s)")
    tax = before["arith"] - after["arith"]
    print(f"alignment tax on held-out arithmetic (step 26): {tax:+.3f}")
    ok = after["policy_prefers_chosen"] > 0.5 and after["policy_prefers_chosen"] > before["policy_prefers_chosen"]
    print(f"gate (policy prefers chosen on held-out pairs > 0.5 and > before: {before['policy_prefers_chosen']:.3f} -> "
          f"{after['policy_prefers_chosen']:.3f}): {'PASS' if ok else 'FAIL'}")
    save_checkpoint(args.out, policy, stage="dpo", parent=args.sft, parent_meta=meta,
                    extra=dict(dpo_before=before, dpo_after=after, args=vars(args)))
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
