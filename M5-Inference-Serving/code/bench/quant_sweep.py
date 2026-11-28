"""minigpt/bench/quant_sweep.py — what fewer bits do to quality, and to time (M5 build Stage 8; chapter steps 24–25).

  fake_quantize   step 25's symmetric absolute-maximum rounding of one weight matrix to
                  k bits in groups of g_q values along each row: s = max|w| / (2^(k-1) - 1)
                  per group (kept in 16 bits, as stored), q = round(w / s), w_hat = s q.
                  "Fake": the result is stored back in the model's own precision, so the
                  arithmetic is unchanged and only the rounding error is measured; a real
                  deployment would store q and s and expand them inside the kernel (step 24)
  quantize_model  a copy of the model with every weight matrix replaced by its fake-
                  quantized version (norm gains, which are vectors, are left alone)
  validation_loss the mean next-token cross-entropy on held-out text, fixed batches
  sweep           fp32, then 8, 6, 5, 4, 3, 2 bits: loss, its rise, the effective bits per
                  weight (k + 16 / g_q) and the stored size; names the cliff, the first bit
                  width whose loss rises by more than 0.1 nats
  time_precision  --time-fp16: one decode pass in fp32 and in fp16 at batch 1 and 64 —
                  whether the device computes fp16 faster, which Apple does not publish

Gate: the 8-bit loss is within 0.02 nats of fp32, and the table is printed with the
cliff named.

Usage (Stage 8):
  python bench/quant_sweep.py --ckpt posttrain/ckpt_grpo.pt --data data_fw --time-fp16
"""
from __future__ import annotations

import argparse
import copy
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root


def fake_quantize(w: torch.Tensor, bits: int, group: int = 64, return_q: bool = False):
    """Step 25 on a (rows, cols) matrix, groups of `group` consecutive values along
    each row (the last group of a row may be shorter).  Returns w_hat (and q, s)."""
    rows, cols = w.shape
    pad = (-cols) % group
    x = F.pad(w.float(), (0, pad)).view(rows, -1, group)            # (rows, groups, group)
    qmax = 2 ** (bits - 1) - 1
    s = (x.abs().amax(-1, keepdim=True) / qmax).half().float()      # the 16-bit scale, as stored
    s = torch.where(s == 0, torch.ones_like(s), s)                  # an all-zero group stays zero
    q = torch.round(x / s).clamp(-qmax, qmax)
    w_hat = (q * s).view(rows, -1)[:, :cols].to(w.dtype)
    return (w_hat, q.view(rows, -1)[:, :cols], s) if return_q else w_hat


def quantize_model(model, bits: int, group: int = 64):
    """A copy with every 2-D weight (attention and feed-forward matrices, and the
    embedding, which is also the output head) fake-quantized."""
    m = copy.deepcopy(model)
    with torch.no_grad():
        for p in m.parameters():
            if p.ndim == 2:
                p.copy_(fake_quantize(p, bits, group))
    return m


@torch.no_grad()
def validation_loss(model, data: np.ndarray, batches: int = 20, batch: int = 8, seed: int = 0) -> float:
    """Mean cross-entropy over fixed random windows of the held-out stream."""
    from data import get_batch
    rng = np.random.default_rng(seed)
    dev = model.tok_emb.weight.device
    ctx = model.cfg.context
    losses = []
    for _ in range(batches):
        x, y = get_batch(data, batch, ctx, rng)
        _, loss = model(x.to(dev), y.to(dev))
        losses.append(loss.item())
    return float(np.mean(losses))


def sweep(model, data: np.ndarray, bits_list=(8, 6, 5, 4, 3, 2), group: int = 64, batches: int = 20) -> list[dict]:
    """Step 25's measurement: loss at each bit width against the model as it is."""
    n = sum(p.numel() for p in model.parameters() if p.ndim == 2)
    base = validation_loss(model, data, batches)
    rows = [dict(bits=32, eff_bits=32.0, mbytes=4 * sum(p.numel() for p in model.parameters()) / 1e6, loss=base, rise=0.0)]
    for k in bits_list:
        loss = validation_loss(quantize_model(model, k, group), data, batches)
        eff = k + 16 / group
        rows.append(dict(bits=k, eff_bits=eff, mbytes=n * eff / 8 / 1e6, loss=loss, rise=loss - base))
    return rows


@torch.no_grad()
def time_precision(model, batches=(1, 64), S: int = 160, reps: int = 10) -> list[dict]:
    """Step 24: one decode pass in fp32 and in fp16, on the model's device."""
    from bench.ceilings import sync
    from serve.forward import forward_step
    from serve.paged_cache import PagedKVCache
    import statistics
    import time
    dev = model.tok_emb.weight.device
    S = min(S, model.cfg.context - 2)
    out = []
    for dtype in (torch.float32, torch.float16):
        m = copy.deepcopy(model).to(dtype)
        for B in batches:
            cache = PagedKVCache(m.cfg, B * math.ceil((S + 2) / 16) + 1, 16, dev, dtype)
            for i in range(B):
                cache.append_slots(i, S - 1)
            rows = [(i, [1]) for i in range(B)]
            ts = []
            for _ in range(reps + 2):
                for i in range(B):
                    cache.truncate(i, S - 1)
                t0 = time.perf_counter()
                forward_step(m, cache, rows).argmax(-1).tolist()
                sync(dev)
                ts.append(time.perf_counter() - t0)
            out.append(dict(dtype=str(dtype).split(".")[-1], batch=B, seconds=statistics.median(ts[2:])))
    return out


def main() -> None:
    from data import load_token_stream
    from posttrain.common import load_checkpoint, pick_device
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True, help="corpus directory with val.bin (data_fw, or data_fw_smoke)")
    ap.add_argument("--group", type=int, default=64)
    ap.add_argument("--batches", type=int, default=20)
    ap.add_argument("--time-fp16", action="store_true")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    dev = pick_device(a.device)
    model, meta = load_checkpoint(a.ckpt, dev)
    data = load_token_stream(os.path.join(a.data, "val.bin"))
    n = sum(p.numel() for p in model.parameters() if p.ndim == 2)
    print(f"{a.ckpt}: {meta.get('config_name')}, {n:,} weights in matrices; groups of {a.group} with a 16-bit scale; "
          f"{a.batches} batches of held-out text from {a.data}/val.bin ({len(data):,} tokens)")

    print("\n== step 25's group, through fake_quantize")
    w = torch.tensor([[0.12, -0.05, 0.31, -0.27, 0.02, 0.09, -0.14, 0.95]])
    for k in (8, 4, 3, 2):
        w_hat, q, s = fake_quantize(w, k, group=8, return_q=True)
        rms = float(((w_hat - w) ** 2).mean().sqrt())
        print(f"  {k} bits: s = {float(s):.4f}  q = {q.int().tolist()[0]}  RMS error {rms:.4f}")

    print(f"\n== validation loss against bit width (round-to-nearest, groups of {a.group})")
    rows = sweep(model, data, group=a.group, batches=a.batches)
    print(f"  {'bits':>4s} {'bits/weight':>11s} {'MB':>8s} {'loss':>8s} {'rise':>8s}")
    for r in rows:
        print(f"  {('fp32' if r['bits'] == 32 else r['bits']):>4} {r['eff_bits']:11.3f} {r['mbytes']:8.2f} {r['loss']:8.4f} {r['rise']:+8.4f}")
    cliff = next((r["bits"] for r in rows[1:] if r["rise"] > 0.1), None)
    print(f"  the cliff (first bit width whose loss rises by more than 0.1 nats): "
          + (f"{cliff} bits" if cliff else "not reached at 2 bits"))
    r8 = next(r for r in rows if r["bits"] == 8)

    if a.time_fp16:
        print(f"\n== one decode pass in fp32 and fp16 (step 24), S = {min(160, model.cfg.context - 2)}")
        tp = time_precision(model)
        for B in (1, 64):
            t32 = next(t["seconds"] for t in tp if t["batch"] == B and t["dtype"] == "float32")
            t16 = next(t["seconds"] for t in tp if t["batch"] == B and t["dtype"] == "float16")
            print(f"  batch {B:3d}: fp32 {1e3 * t32:8.2f} ms   fp16 {1e3 * t16:8.2f} ms   fp16/fp32 {t16 / t32:.2f}")
    ok = abs(r8["rise"]) <= 0.02
    print(f"\ngate (8-bit loss within 0.02 nats of fp32: {r8['rise']:+.4f}; table printed, cliff named) -> {'PASS' if ok else 'FAIL'}")


if __name__ == "__main__":
    main()
