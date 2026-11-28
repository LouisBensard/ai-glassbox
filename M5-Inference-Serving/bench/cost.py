"""minigpt/bench/cost.py — dollars per million tokens (M5 build Stage 10; chapter step 36).

  dollars_per_million   ($/hour / 3600) / (utilisation x tokens per second) x 10^6
  gpu_seconds_per_request
                        (O - 1) / decode tokens per second at the operating batch, plus the
                        request's share of batched prefill
  step36_table          the chapter's H100 rows, rebuilt from bench/roofline.py:
                        graph-captured at batch 512, the roofline floor, and PyTorch eager
  measured_line         the reader's own Stage 5 throughput, priced at an hourly cost he
                        supplies (a Mac has no rental price; choosing one is his call)

Prices live in bench/prices.json, each with the date it was checked.
tests/test_cost.py reproduces step 36's numbers exactly.

Usage (Stage 10):
  python bench/cost.py
  python bench/cost.py --sweep-csv sweep_out/throughput_vs_batch.csv --c-hour 0.30 --utilisation 0.6
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root
from bench.roofline import H100, H100_KERNELS_FUSED, model_terms, pass_bytes, pass_flops, predict_pass_time  # noqa: E402

PRICES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prices.json")


def dollars_per_million(c_hour: float, utilisation: float, tokens_per_s: float) -> float:
    """Step 36: the hour's price over the tokens served in it."""
    return (c_hour / 3600) / (utilisation * tokens_per_s) * 1e6


def gpu_seconds_per_request(O: int, decode_tokens_per_s: float, prefill_s: float) -> float:
    """Step 36: accelerator time attributable to one request: its O - 1 decode tokens
    at the operating point's rate, plus its share of a batched prefill."""
    return (O - 1) / decode_tokens_per_s + prefill_s


def step36_table(cfg, c_hour: float, utilisation: float = 0.6, B: int = 512, S: int = 160, P: int = 128,
                 O: int = 64) -> list[dict]:
    """The chapter's three H100 rows for R's model, from the roofline's own numbers."""
    rows_dec = [(1, S - 1)] * B
    graph = predict_pass_time(pass_flops(cfg, rows_dec), pass_bytes(cfg, rows_dec, 2, 2), H100, H100_KERNELS_FUSED)
    decode_tps = B / graph["time"]                                           # 480,388 (step 22)
    prefill_s = pass_flops(cfg, [(P, 0)]) / H100["peak_flops_per_s"]         # 27.5 us: batched, compute-bound (step 8)
    t_req = gpu_seconds_per_request(O, decode_tps, prefill_s)
    op_tps = O / t_req                                                       # 403,419 with prefill included
    floor_tps = H100["bandwidth_bytes_per_s"] / (S * model_terms(cfg)["kv_numbers"] * 2)     # 511,169: the cache ceiling
    eager_tps = B / (890 * 5e-6)                                             # 4.45 ms per pass (step 7)
    out = [dict(config="roofline floor, no overhead (decode only)", tokens_per_s=floor_tps),
           dict(config="graph-captured, fused (prefill included)", tokens_per_s=op_tps, decode_tokens_per_s=decode_tps,
                prefill_us=1e6 * prefill_s, request_us=1e6 * t_req),
           dict(config="PyTorch eager, 4.45 ms per pass (decode only)", tokens_per_s=eager_tps)]
    for r in out:
        r["usd_per_million_out"] = dollars_per_million(c_hour, utilisation, r["tokens_per_s"])
    input_s_per_token = prefill_s / P
    out.append(dict(config="input tokens (batched prefill)", tokens_per_s=1 / input_s_per_token,
                    usd_per_million_out=dollars_per_million(c_hour, utilisation, 1 / input_s_per_token)))
    return out


def eight_b_example(c_hour: float, utilisation: float = 0.6) -> dict:
    """Step 36's comparison model: 8B parameters in bf16 (16 GB), 131,072 cache bytes
    per token, average context 1,000, batch 128, on the H100: bandwidth-bound."""
    bytes_pass = 16e9 + 128 * 1000 * 131_072
    t = max(bytes_pass / H100["bandwidth_bytes_per_s"], 128 * 2 * 8e9 / H100["peak_flops_per_s"])
    tps = 128 / t
    return dict(pass_ms=1e3 * t, tokens_per_s=tps, usd_per_million_out=dollars_per_million(c_hour, utilisation, tps))


def measured_line(csv_path: str, c_hour: float, utilisation: float) -> dict:
    """The best decode throughput in Stage 5's sweep, priced at c_hour."""
    with open(csv_path) as f:
        rows = list(csv.DictReader(f))
    best = max(rows, key=lambda r: float(r["tokens_per_s"]))
    tps = float(best["tokens_per_s"])
    return dict(batch=int(best["batch"]), tokens_per_s=tps, usd_per_million_out=dollars_per_million(c_hour, utilisation, tps))


def main() -> None:
    from model import CONFIGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--utilisation", type=float, default=0.6)
    ap.add_argument("--sweep-csv", default=None, help="Stage 5's throughput_vs_batch.csv")
    ap.add_argument("--c-hour", type=float, default=None, help="your device's cost per hour, for the measured line")
    a = ap.parse_args()
    with open(PRICES) as f:
        prices = json.load(f)
    h100 = prices["rental_per_hour"]["H100 SXM (DeepInfra dedicated)"]
    c = h100["usd"]
    print(f"R's model (s110m) on one H100 at ${c:.2f}/h ({h100['source']}, checked {h100['checked']}), "
          f"utilisation {a.utilisation:.0%}, batch 512, S = 160 (step 36)")
    rows = step36_table(CONFIGS["s110m"], c, a.utilisation)
    g = rows[1]
    print(f"  decode share {63 / g['decode_tokens_per_s'] * 1e6:.1f} us + prefill share {g['prefill_us']:.1f} us = "
          f"{g['request_us']:.1f} us per request -> {g['tokens_per_s']:,.0f} output tokens/s")
    for r in rows:
        print(f"  {r['config']:48s} {r['tokens_per_s']:>12,.0f} tok/s   ${r['usd_per_million_out']:.5f} per million")
    e = eight_b_example(c, a.utilisation)
    llama = prices["api_per_million_tokens"]["Llama-3.1-8B-Instruct-Turbo (DeepInfra)"]
    print(f"\n8B in bf16, context 1,000, batch 128: {e['pass_ms']:.1f} ms per pass, {e['tokens_per_s']:,.0f} tok/s -> "
          f"${e['usd_per_million_out']:.3f} per million output tokens; a published 8B price: ${llama['output']:.2f} "
          f"(checked {llama['checked']})")
    print("\npublished prices (per million tokens, input / output):")
    for name, p in prices["api_per_million_tokens"].items():
        print(f"  {name:42s} ${p['input']:.2f} / ${p['output']:.2f}   (checked {p['checked']})")
    if a.sweep_csv and a.c_hour:
        m = measured_line(a.sweep_csv, a.c_hour, a.utilisation)
        print(f"\nyour device: best measured {m['tokens_per_s']:,.0f} tok/s at batch {m['batch']}, priced at "
              f"${a.c_hour:.2f}/h -> ${m['usd_per_million_out']:.4f} per million output tokens")
    elif a.sweep_csv:
        print("\n(pass --c-hour with your device's hourly cost to price your measured throughput)")


if __name__ == "__main__":
    main()
