"""minigpt/bench/sweep.py — the roofline against the clock (M5 build Stage 5; chapter steps 8, 14, 17, 22, 23).

Four measurements on the reader's device, each printed next to its prediction:

  throughput_vs_batch    decode passes at batch B (every row at about S cached
                         positions): measured time per pass (= TPOT), tokens per
                         second, and predict_pass_time's three terms — once for an
                         ideal implementation (cache read once) and once for this
                         build's (the gather of step 13 moves the cache three times)
  frontier               the same rows read as step 22's curve: the knee, and the
                         operating batch under the TPOT target
  ttft_vs_prompt_length  one prefill pass at prompt length P against its prediction;
                         the prediction bends from bandwidth- to compute-bound at P*
  compare_attention      M2's explicit attention (scores written out) against
                         PyTorch's fused scaled_dot_product_attention at R's size and
                         at the full context: same output within 1e-4, and the times

The gate (the module's success criterion, part 1): across the batch sweep the
median |predicted - measured| / measured is at most 25%; every point off by more
than 20% is listed for exercise 2 to explain.  Weights are random: speed does not
depend on their values, so no checkpoint is needed.

Usage:
  python bench/sweep.py --config s110m --ceilings ceilings.json --out-dir sweep_out
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import statistics
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root
from bench.ceilings import sync  # noqa: E402
from bench.roofline import count_kernels, crossover_length, load_ceilings, pass_bytes, pass_flops, predict_pass_time  # noqa: E402
from serve.forward import forward_step  # noqa: E402
from serve.paged_cache import PagedKVCache  # noqa: E402

GATHER_CACHE_READS = 3     # this build: gather reads the cache, writes a copy, attention reads the copy


def _time_each(fn, device, n: int) -> float:
    """Infrastructure: median wall time of n separate calls, each waited for."""
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        sync(device)
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts)


def throughput_vs_batch(model, ceil: dict, batches, S: int = 160, passes: int = 12) -> list[dict]:
    """Steps 14, 17, 22: decode throughput against batch size.  Each row is
    filled to S - 1 positions without computing them (timing does not depend on
    the cache's values), then decode passes are timed one by one, each followed by
    the greedy choice and its copy to the host — the synchronisation of step 7."""
    cfg, dev = model.cfg, model.tok_emb.weight.device
    b = model.tok_emb.weight.element_size()
    out = []
    for B in batches:
        cache = PagedKVCache(cfg, B * math.ceil((S + passes + 4) / 16) + 1, 16, dev, model.tok_emb.weight.dtype)
        for i in range(B):
            cache.append_slots(i, S - 1)
        rows = [(i, [1]) for i in range(B)]
        def one():
            forward_step(model, cache, rows).argmax(dim=-1).tolist()
        n_k = count_kernels(one)
        one()
        t = _time_each(one, dev, passes)
        s_mid = S + 2 + passes // 2                        # positions held, mid-way through the timed passes
        F = pass_flops(cfg, [(1, s_mid - 1)] * B)
        ideal = predict_pass_time(F, pass_bytes(cfg, [(1, s_mid - 1)] * B, b, b), ceil, n_k)
        impl = predict_pass_time(F, pass_bytes(cfg, [(1, s_mid - 1)] * B, b, b, GATHER_CACHE_READS), ceil, n_k)
        out.append(dict(batch=B, S=s_mid, n_kernels=n_k, measured_s=t, tokens_per_s=B / t,
                        predicted_s=impl["time"], bound=impl["bound"], compute_s=impl["compute"],
                        bandwidth_s=impl["bandwidth"], overhead_s=impl["overhead"],
                        ideal_s=ideal["time"], ideal_bound=ideal["bound"],
                        error=(impl["time"] - t) / t))
        del cache
    return out


def frontier(rows: list[dict], tpot_target: float = 0.050) -> dict:
    """Step 22: the knee (smallest batch within 5% of the best throughput) and the
    operating batch (the best throughput whose TPOT meets the target)."""
    best = max(r["tokens_per_s"] for r in rows)
    knee = next(r for r in rows if r["tokens_per_s"] >= 0.95 * best)
    ok = [r for r in rows if r["measured_s"] <= tpot_target]
    op = max(ok, key=lambda r: r["tokens_per_s"]) if ok else None
    return dict(knee=knee, operating=op, best_tokens_per_s=best)


def ttft_vs_prompt_length(model, ceil: dict, lengths, reps: int = 5) -> list[dict]:
    """Step 8: one prefill pass of P tokens (plus the greedy choice of the first
    token) against predict_pass_time.  The prediction is bandwidth- or overhead-bound
    for short prompts and compute-bound past P*."""
    cfg, dev = model.cfg, model.tok_emb.weight.device
    b = model.tok_emb.weight.element_size()
    out = []
    for P in lengths:
        cache = PagedKVCache(cfg, math.ceil(P / 16) + 1, 16, dev, model.tok_emb.weight.dtype)
        toks = [1] * P
        def one():
            cache.lengths.pop(0, None); cache.tables.pop(0, None)
            cache.alloc = type(cache.alloc)(cache.alloc.n_blocks)       # empty the cache: a fresh request each time
            forward_step(model, cache, [(0, toks)]).argmax(dim=-1).tolist()
        n_k = count_kernels(one)
        one()
        t = _time_each(one, dev, reps)
        pr = predict_pass_time(pass_flops(cfg, [(P, 0)]), pass_bytes(cfg, [(P, 0)], b, b, GATHER_CACHE_READS), ceil, n_k)
        out.append(dict(P=P, measured_s=t, predicted_s=pr["time"], bound=pr["bound"], n_kernels=n_k))
    return out


def compare_attention(device, dtype=torch.float32, heads: int = 10, d_head: int = 64, lengths=(128, 512),
                      reps: int = 10) -> list[dict]:
    """Step 23: M2's explicit attention — the full score table written to memory,
    softmax, then the weighted sum — against PyTorch's fused
    scaled_dot_product_attention, which never writes the table out where the
    backend provides a fused kernel.  Causal, prefill-shaped (T = S)."""
    out = []
    torch.manual_seed(0)
    for T in lengths:
        q, k, v = (torch.randn(1, heads, T, d_head, device=device, dtype=dtype) for _ in range(3))
        mask = torch.ones(T, T, dtype=torch.bool, device=device).tril()
        def explicit():
            s = (q @ k.transpose(-2, -1)) / math.sqrt(d_head)
            return s.masked_fill(~mask, float("-inf")).softmax(dim=-1) @ v
        def fused():
            return torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
        diff = (explicit() - fused()).abs().max().item()
        for f in (explicit, fused):
            f()
        sync(device)
        t_e = _time_each(explicit, device, reps)
        t_f = _time_each(fused, device, reps)
        out.append(dict(T=T, max_diff=diff, explicit_s=t_e, fused_s=t_f,
                        score_table_bytes=heads * T * T * torch.tensor([], dtype=dtype).element_size()))
    return out


def write_csv(path: str, rows: list[dict]) -> None:
    """Infrastructure."""
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def plot(path: str, rows: list[dict], fr: dict, ttft: list[dict]) -> bool:
    """Infrastructure: three panels — throughput against batch (measured, predicted,
    ideal), the frontier (TPOT against throughput), TTFT against prompt length."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    B = [r["batch"] for r in rows]
    ax[0].loglog(B, [r["tokens_per_s"] for r in rows], "o-", label="measured")
    ax[0].loglog(B, [r["batch"] / r["predicted_s"] for r in rows], "s--", label="predicted (this build)")
    ax[0].loglog(B, [r["batch"] / r["ideal_s"] for r in rows], ":", label="predicted (cache read once)")
    ax[0].set_xlabel("batch size B"); ax[0].set_ylabel("decode tokens / s"); ax[0].legend()
    ax[1].plot([r["tokens_per_s"] for r in rows], [1e3 * r["measured_s"] for r in rows], "o-")
    for r in rows:
        ax[1].annotate(str(r["batch"]), (r["tokens_per_s"], 1e3 * r["measured_s"]), fontsize=8)
    ax[1].axhline(50, ls=":", c="gray"); ax[1].set_xlabel("tokens / s"); ax[1].set_ylabel("TPOT (ms)")
    ax[1].set_title("frontier (dotted: TPOT target)")
    ax[2].plot([r["P"] for r in ttft], [1e3 * r["measured_s"] for r in ttft], "o-", label="measured")
    ax[2].plot([r["P"] for r in ttft], [1e3 * r["predicted_s"] for r in ttft], "s--", label="predicted")
    ax[2].set_xlabel("prompt length P"); ax[2].set_ylabel("prefill pass (ms)"); ax[2].legend()
    fig.tight_layout(); fig.savefig(path, dpi=120)
    return True


def main() -> None:
    from model import CONFIGS, MiniGPT
    from posttrain.common import load_checkpoint, pick_device
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="s110m", help="model shape (random weights; speed does not depend on them)")
    ap.add_argument("--ckpt", default=None, help="or a checkpoint, to time exactly the served model")
    ap.add_argument("--ceilings", required=True, help="Stage 1's ceilings.json, measured on this device")
    ap.add_argument("--batches", default="1,2,4,8,16,32,64,128,256")
    ap.add_argument("--S", type=int, default=160, help="cached positions per row during the decode sweep")
    ap.add_argument("--lengths", default="1,8,16,32,64,128,256,512")
    ap.add_argument("--tpot-target", type=float, default=0.050)
    ap.add_argument("--out-dir", default="sweep_out")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    dev = pick_device(a.device)
    ceil = load_ceilings(a.ceilings)
    if ceil["device"] != dev.type:
        print(f"warning: ceilings were measured on {ceil['device']}, sweeping on {dev.type}")
    if a.ckpt:
        model, _ = load_checkpoint(a.ckpt, dev)
    else:
        torch.manual_seed(0)
        model = MiniGPT(CONFIGS[a.config]).to(dev).eval()
    cfg = model.cfg
    os.makedirs(a.out_dir, exist_ok=True)
    ridge = ceil["peak_flops_per_s"] / ceil["bandwidth_bytes_per_s"]
    print(f"device {dev.type}; model d={cfg.d_model} L={cfg.n_layers} h={cfg.n_heads} context {cfg.context}; "
          f"ceilings Pi {ceil['peak_flops_per_s'] / 1e12:.3f} TFLOP/s, W {ceil['bandwidth_bytes_per_s'] / 1e9:.1f} GB/s, "
          f"ridge {ridge:.1f}, t_k {ceil['t_kernel_s'] * 1e6:.2f} us, sync gap {ceil['sync_gap_s'] * 1e6:.1f} us")

    print(f"\n== decode throughput against batch (S ~ {a.S}; steps 14, 17)")
    rows = throughput_vs_batch(model, ceil, [int(x) for x in a.batches.split(",")], S=a.S)
    print(f"  {'B':>4s} {'n_k':>5s} {'measured ms':>11s} {'tokens/s':>10s} {'predicted ms':>12s} {'bound':>9s} "
          f"{'error':>7s}   {'ideal ms':>8s} (cache read once)")
    for r in rows:
        print(f"  {r['batch']:4d} {r['n_kernels']:5d} {1e3 * r['measured_s']:11.2f} {r['tokens_per_s']:10,.0f} "
              f"{1e3 * r['predicted_s']:12.2f} {r['bound']:>9s} {100 * r['error']:+6.0f}%   {1e3 * r['ideal_s']:8.2f} {r['ideal_bound']}")
    write_csv(os.path.join(a.out_dir, "throughput_vs_batch.csv"), rows)

    fr = frontier(rows, a.tpot_target)
    print(f"\n== the frontier (step 22): best {fr['best_tokens_per_s']:,.0f} tokens/s; knee at batch {fr['knee']['batch']} "
          f"(TPOT {1e3 * fr['knee']['measured_s']:.1f} ms); "
          + (f"operating batch under TPOT {1e3 * a.tpot_target:.0f} ms: {fr['operating']['batch']}"
             if fr["operating"] else "no batch meets the TPOT target"))

    print("\n== prefill time against prompt length (step 8)")
    ps = crossover_length(cfg, ridge, model.tok_emb.weight.element_size(), model.tok_emb.weight.element_size())
    lengths = [int(x) for x in a.lengths.split(",") if int(x) <= cfg.context]
    tt = ttft_vs_prompt_length(model, ceil, lengths)
    for r in tt:
        print(f"  P {r['P']:4d}: measured {1e3 * r['measured_s']:8.2f} ms, predicted {1e3 * r['predicted_s']:8.2f} ms ({r['bound']})")
    print(f"  predicted crossover length P* = {ps} tokens: above it a lone prefill is compute-bound")
    write_csv(os.path.join(a.out_dir, "ttft_vs_prompt_length.csv"), tt)

    print("\n== explicit against fused attention (step 23)")
    for r in compare_attention(dev, model.tok_emb.weight.dtype, cfg.n_heads, cfg.d_head, (128, cfg.context)):
        print(f"  T = S = {r['T']}: max|diff| {r['max_diff']:.1e} ({'agree' if r['max_diff'] < 1e-4 else 'DISAGREE'} "
              f"within 1e-4); explicit {1e3 * r['explicit_s']:.3f} ms, fused {1e3 * r['fused_s']:.3f} ms; "
              f"score table {r['score_table_bytes'] / 2**20:.2f} MiB per layer")

    if plot(os.path.join(a.out_dir, "sweep.png"), rows, fr, tt):
        print(f"\nfigure -> {a.out_dir}/sweep.png")
    errs = [abs(r["error"]) for r in rows]
    med = statistics.median(errs)
    off = [r for r in rows if abs(r["error"]) > 0.20]
    print(f"\ngate (median |predicted - measured| / measured <= 25% across the batch sweep): {100 * med:.1f}% -> "
          f"{'PASS' if med <= 0.25 else 'FAIL'}")
    print("points off by more than 20% (exercise 2 explains each): "
          + (", ".join(f"B={r['batch']} ({100 * r['error']:+.0f}%, predicted {r['bound']}-bound)" for r in off) or "none"))


if __name__ == "__main__":
    main()
