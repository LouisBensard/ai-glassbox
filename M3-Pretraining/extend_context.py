"""minigpt/extend_context.py — M3 Stage 7: stretch a trained checkpoint's context
by position interpolation, with no training, and measure what it buys.

Chapter M3 step 29 (why positions past the trained length fail), step 30
(position interpolation, m' = m / s), step 33 (a retrieval probe certifies
one easy capability, not "usable context").

Three models are measured on identical inputs:
  original      the checkpoint at its trained context T (positions <= T only)
  extrapolated  context s*T with the ORIGINAL rotary tables: positions past T
                rotate by angles the weights never saw (step 29's failure)
  interpolated  context s*T with every position divided by s before rotation:
                every angle lies inside the trained range (step 30's fix)

Two measurements, bucketed by position:
  loss          mean next-token loss on real validation text at each position
  retrieval     a 16-token random "needle" planted near the start; its first
                4 tokens repeated at position t; accuracy of greedily
                predicting the other 12 — a copy-from-far-back test

Usage:
  python extend_context.py runs_fw/ckpt_s110m.pt --data data_fw --scale 2
"""
from __future__ import annotations

import argparse
import csv
import math
import os

import numpy as np
import torch

from data import load_token_stream
from model import Config, MiniGPT, rope_tables

NEEDLE, CUE = 16, 4           # needle length; tokens repeated as the cue
NEEDLE_AT = 8                 # where the needle is planted (near the start)


def scaled_rope_tables(context: int, d_head: int, base: float, scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Position interpolation (step 30).  Identical to model.rope_tables except
    for one line: positions are divided by `scale` before the angles are
    formed, so position m rotates by (m / s) * theta_j — inside the trained
    range for every m < s * T."""
    inv_freq = base ** (-torch.arange(0, d_head, 2).float() / d_head)
    pos = torch.arange(context).float() / scale                          # <- the one changed line
    angles = torch.outer(pos, inv_freq)
    return torch.cos(angles), torch.sin(angles)


def build_extended(ckpt_path: str, scale: float, interpolate: bool, device) -> tuple[MiniGPT, int]:
    """Load a checkpoint into a model whose context is scale x the trained one.
    The weights are untouched; only the rotary tables differ between the
    extrapolated and interpolated variants.  Returns (model, trained context)."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    base_cfg = Config(**ck["config"])
    T = base_cfg.context
    cfg = Config(**{**ck["config"], "context": int(round(T * scale))})
    m = MiniGPT(cfg)                                   # default tables at the new length = raw extrapolation
    m.load_state_dict(ck["state_dict"])                # cos/sin are non-persistent buffers: not in the checkpoint
    if interpolate:
        cos, sin = scaled_rope_tables(cfg.context, cfg.d_head, cfg.rope_base, scale)
        m.cos.copy_(cos); m.sin.copy_(sin)
    return m.to(device).eval(), T


def load_original(ckpt_path: str, device) -> MiniGPT:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    m = MiniGPT(Config(**ck["config"]))
    m.load_state_dict(ck["state_dict"])
    return m.to(device).eval()


@torch.no_grad()
def position_loss(model: MiniGPT, windows: np.ndarray, batch: int = 8) -> np.ndarray:
    """Mean next-token loss at every position of the given real-text windows
    (n, length); a model with a shorter context reads each window's prefix.
    Sharing the windows across models makes original and extrapolated
    bit-identical inside the trained length — same weights, same tables, causal
    mask — which is the built-in check that the comparison is fair."""
    dev = next(model.parameters()).device
    w = windows[:, :model.cfg.context + 1]
    total = np.zeros(w.shape[1] - 1)
    for i in range(0, len(w), batch):
        x = torch.from_numpy(w[i:i + batch].astype(np.int64)).to(dev)
        logits, _ = model(x[:, :-1])
        lp = torch.log_softmax(logits.float(), -1)
        total += (-lp.gather(-1, x[:, 1:, None]).squeeze(-1)).sum(0).cpu().numpy()
    return total / len(w)


def needle_pool(val: np.ndarray, eot: int, min_count: int = 20) -> np.ndarray:
    """Token ids the model has actually seen often enough to have trained
    embeddings.  Needles are drawn uniformly from this pool: random (so they
    cannot be predicted from language statistics) but in-distribution (so
    copying them is possible at all).  Uniform over the whole vocabulary would
    include never-seen byte and merge ids, which no model can copy."""
    counts = np.bincount(np.asarray(val, dtype=np.int64), minlength=eot + 1)
    pool = np.nonzero(counts >= min_count)[0]
    return pool[pool != eot]


@torch.no_grad()
def retrieval_probe(model: MiniGPT, val: np.ndarray, cue_positions: list[int], n_trials: int, rng,
                    pool: np.ndarray, batch: int = 8) -> dict[int, float]:
    """For each cue position t: plant a random 16-token needle at position 8 of
    a real-text haystack, repeat its first 4 tokens at t, and score greedy
    prediction of the next 12.  Accuracy 1.0 = perfect copying across a
    distance of about t tokens; chance is ~1/len(pool)."""
    dev = next(model.parameters()).device
    out = {}
    for t in cue_positions:
        length = t + NEEDLE
        correct, count = 0, 0
        for i in range(0, n_trials, batch):
            b = min(batch, n_trials - i)
            starts = rng.integers(0, len(val) - length - 1, size=b)
            x = np.stack([val[s:s + length] for s in starts]).astype(np.int64)
            # Needle tokens: distinct, and absent from this haystack window.  Otherwise
            # copying is ambiguous, and more haystack between needle and cue would mean
            # more ambiguity — a fake distance effect even for a perfect copier.
            needles = np.stack([rng.choice(np.setdiff1d(pool, row), size=NEEDLE, replace=False) for row in x])
            x[:, NEEDLE_AT:NEEDLE_AT + NEEDLE] = needles
            x[:, t:t + NEEDLE] = needles                                   # the repeat, teacher-forced
            xt = torch.from_numpy(x).to(dev)
            logits, _ = model(xt[:, :-1])
            pred = logits[:, t + CUE - 1:t + NEEDLE - 1].argmax(-1)        # predictions of needle[CUE:]
            tgt = xt[:, t + CUE:t + NEEDLE]
            correct += int((pred == tgt).sum()); count += tgt.numel()
        out[t] = correct / count
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--data", default="data_fw", help="directory with val.bin (same tokeniser as the checkpoint)")
    ap.add_argument("--scale", type=float, default=2.0, help="s: new context = s x trained context")
    ap.add_argument("--trials", type=int, default=64, help="needles per cue position")
    ap.add_argument("--loss-seqs", type=int, default=64, help="text windows for the position-loss curve")
    ap.add_argument("--buckets", type=int, default=8, help="position buckets across the extended context")
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available()
                          else "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
                          else "cpu"))
    val = load_token_stream(os.path.join(args.data, "val.bin"))
    original = load_original(args.checkpoint, device)
    T, V = original.cfg.context, original.cfg.vocab_size
    eot = V - 1
    extrap, _ = build_extended(args.checkpoint, args.scale, interpolate=False, device=device)
    interp, _ = build_extended(args.checkpoint, args.scale, interpolate=True, device=device)
    T2 = extrap.cfg.context
    print(f"checkpoint {os.path.basename(args.checkpoint)}: trained context T = {T}, "
          f"extended to {T2} (s = {args.scale:g}); device {device.type}")

    # ---- retrieval: in each position bucket, the repeated needle ENDS at the bucket's last position,
    # so the copy happens at that bucket's distance; buckets too early to hold needle + repeat are skipped
    step = T2 // args.buckets
    cues = [k * step - NEEDLE for k in range(1, args.buckets + 1) if k * step - NEEDLE >= NEEDLE_AT + NEEDLE]
    pool = needle_pool(val, eot)
    res = {}
    for label, model in (("original", original), ("extrapolated", extrap), ("interpolated", interp)):
        usable = [t for t in cues if t + NEEDLE <= model.cfg.context]
        res[label] = retrieval_probe(model, val, usable, args.trials, np.random.default_rng(args.seed), pool)

    # ---- loss by position, all three models on the SAME text windows
    wrng = np.random.default_rng(args.seed + 1)
    starts = wrng.integers(0, len(val) - T2 - 2, size=args.loss_seqs)
    windows = np.stack([val[s:s + T2 + 1] for s in starts])          # T2 inputs + 1 target
    lossc = {n: position_loss(m, windows) for n, m in
             (("original", original), ("extrapolated", extrap), ("interpolated", interp))}
    same = np.allclose(lossc["original"], lossc["extrapolated"][:T], atol=1e-4)
    print(f"check: original == extrapolated inside the trained length (same weights, same tables): {same}")

    def bucket_loss(arr, lo, hi):
        hi = min(hi, len(arr))
        return float(arr[lo:hi].mean()) if hi > lo else float("nan")

    rows = []
    print(f"\n{'positions':>13s} | {'retrieval acc (cue at t)':^35s} | {'mean next-token loss (nats)':^35s}")
    print(f"{'':>13s} | {'t':>5s} {'orig':>8s} {'extrap':>9s} {'interp':>9s} | {'orig':>10s} {'extrap':>11s} {'interp':>11s}")
    for t in cues:
        k = (t + NEEDLE) // step - 1
        lo, hi = k * step, (k + 1) * step
        f = lambda d: f"{d[t]:.3f}" if t in d else "  —"
        lo_o, lo_e, lo_i = (bucket_loss(lossc[n], lo, hi) for n in ("original", "extrapolated", "interpolated"))
        mark = "  <- past trained length" if lo >= T else ""
        print(f"{lo:5d}–{hi - 1:5d}  | {t:5d} {f(res['original']):>8s} {f(res['extrapolated']):>9s} "
              f"{f(res['interpolated']):>9s} | {('%.3f' % lo_o) if lo < T else '  —':>10s} {lo_e:11.3f} {lo_i:11.3f}{mark}")
        rows.append(dict(bucket_lo=lo, bucket_hi=hi - 1, cue_t=t,
                         acc_original=res["original"].get(t, ""), acc_extrapolated=res["extrapolated"][t],
                         acc_interpolated=res["interpolated"][t],
                         loss_original=lo_o if lo < T else "", loss_extrapolated=lo_e, loss_interpolated=lo_i))

    beyond = [t for t in cues if t >= T]
    within = [t for t in cues if t + NEEDLE <= T]
    acc_e = float(np.mean([res["extrapolated"][t] for t in beyond]))
    acc_i = float(np.mean([res["interpolated"][t] for t in beyond]))
    acc_o_in = float(np.mean([res["original"][t] for t in within]))
    acc_i_in = float(np.mean([res["interpolated"][t] for t in within]))
    print(f"\nmeasurement (chance ~ {1/len(pool):.4f}, needles from {len(pool)} seen token ids):")
    print(f"  within the trained length:  retrieval {acc_o_in:.3f} original    vs {acc_i_in:.3f} interpolated  "
          f"(a drop here is step 30's resolution tax)")
    print(f"  past the trained length:    retrieval {acc_e:.3f} extrapolated vs {acc_i:.3f} interpolated  "
          f"(step 29's failure vs step 30's fix)")
    out = os.path.join(os.path.dirname(os.path.abspath(args.checkpoint)),
                       f"context_{os.path.splitext(os.path.basename(args.checkpoint))[0]}_s{args.scale:g}.csv")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(f"table -> {out}")
    print("gate: table written; the mechanism itself is gated by tests/test_context.py")


if __name__ == "__main__":
    main()
