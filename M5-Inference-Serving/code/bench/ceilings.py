"""minigpt/bench/ceilings.py — measure the device's three ceilings (M5 build Stage 1; chapter steps 6–7).

The roofline of step 6 needs two numbers for the machine, the peak arithmetic
rate Pi and the memory bandwidth W, and step 7's third term needs a third, the
cost t_k of one tiny kernel.  The chapter declared all three for the Mac as
[ESTIMATE]; this file replaces them with measurements on whatever device it runs
on, and writes them to ceilings.json for bench/roofline.py (Stage 5) to read.

  measure_matmul_flops      Pi: time C = A @ B for large square matrices, 2 n^3 FLOPs each
  measure_bandwidth         W: time a large matrix-vector product, which must stream the
                            whole matrix from memory once and does 2 FLOPs per element —
                            far below any ridge, so its time is bytes / W.  This is the
                            operation a decode step is made of (step 14).  A plain copy
                            (read + write) is measured too, as a reference.
  measure_launch_overhead   t_k: time a tiny model's decode pass, whose arithmetic is
                            negligible, and divide by the operations it launches; also
                            the cheapest possible operation, and the extra cost when the
                            host waits after each one (the synchronisation gap of step 7)
  single_matrix_sweep       Y = X @ W for one 8192 x 8192 matrix as the batch X grows: the
                            roofline on one operation.  Time stays flat while the matrix's
                            bytes dominate and starts rising once the batch carries the
                            intensity past the ridge — at batch ~ 2 I* for fp32

Usage:
  python bench/ceilings.py                       # auto device (cuda -> mps -> cpu), fp32, writes ceilings.json
  python bench/ceilings.py --dtype float16 --out ceilings_fp16.json
  python bench/ceilings.py --spec-gbs 273        # check measured bandwidth against a spec sheet
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import platform
import statistics
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root
from posttrain.common import pick_device  # noqa: E402

DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
SPEC_GBS = {"mps": 273.0}   # Apple's figure for the M4 Pro (both GPU configurations); others: pass --spec-gbs


# ------------------------------------------------------------- infrastructure
def sync(device: torch.device) -> None:
    """Infrastructure: wait for the accelerator to finish queued work, so a
    timer measures the work and not just its issue."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def time_fn(fn, device: torch.device, *, warmup: int = 3, iters: int = 10, inner: int = 1) -> float:
    """Infrastructure: median seconds per call of fn() over `iters` timed batches
    of `inner` calls each, after `warmup` untimed calls."""
    for _ in range(warmup):
        fn()
    sync(device)
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        for _ in range(inner):
            fn()
        sync(device)
        ts.append((time.perf_counter() - t0) / inner)
    return statistics.median(ts)


# ------------------------------------------------------------------ ceilings
def measure_matmul_flops(device: torch.device, dtype: torch.dtype, sizes=None) -> dict:
    """Step 6's Pi: the best FLOP/s over large square matrix products.
    An n x n by n x n product does n^3 multiply-adds = 2 n^3 FLOPs."""
    sizes = sizes or [1024, 2048, 4096]
    rows = []
    for n in sizes:
        a = torch.randn(n, n, device=device, dtype=dtype)
        b = torch.randn(n, n, device=device, dtype=dtype)
        t = time_fn(lambda: a @ b, device, iters=5 if device.type == "cpu" else 10)
        rows.append(dict(n=n, seconds=t, flops_per_s=2 * n ** 3 / t))
    return dict(peak_flops_per_s=max(r["flops_per_s"] for r in rows), by_size=rows)


def measure_bandwidth(device: torch.device, dtype: torch.dtype, mbytes: int = 256) -> dict:
    """Step 6's W.  A matrix-vector product reads every element of the matrix once
    (the vectors are negligible) and does 2 FLOPs per element: intensity 2/b,
    below every ridge here, so its time is the matrix's bytes / W.  The matrix
    is far larger than any cache, so the bytes really come from memory."""
    b = torch.tensor([], dtype=dtype).element_size()
    n = int((mbytes * 2 ** 20 / b) ** 0.5)
    W = torch.randn(n, n, device=device, dtype=dtype)
    x = torch.randn(n, device=device, dtype=dtype)
    t_mv = time_fn(lambda: W @ x, device)
    src = torch.randn(n * n, device=device, dtype=dtype)
    dst = torch.empty_like(src)
    t_cp = time_fn(lambda: dst.copy_(src), device)
    mat_bytes = n * n * b
    return dict(bandwidth_bytes_per_s=mat_bytes / t_mv, gemv_n=n, gemv_seconds=t_mv,
                copy_bytes_per_s=2 * mat_bytes / t_cp, copy_seconds=t_cp, buffer_bytes=mat_bytes)


def measure_launch_overhead(device: torch.device, n_ops: int = 2000) -> dict:
    """Step 7's t_k, the cost of one operation when operations are tiny.
    Effective t_k: time a decode pass of a tiny MiniGPT (2 layers, width 32), whose
    arithmetic and bytes are negligible, so its time is the cost of launching its
    operations; divide by the number of operations it launches
    (bench/roofline.py::count_kernels).  This is the per-operation cost of the same
    eager PyTorch code the served model runs, including the host's share.
    Floor: tiny additions back to back, the cheapest operation there is.
    Sync gap: the extra cost when the host waits for the result after an operation,
    which a decode loop pays once per pass."""
    from bench.roofline import count_kernels
    from cache import KVCache
    from model import Config, MiniGPT
    x = torch.zeros(1024, device=device)
    def burst():
        for _ in range(n_ops):
            x.add_(1.0)
    t_min = time_fn(burst, device, warmup=2, iters=7) / n_ops
    def one_and_wait():
        x.add_(1.0)
        sync(device)
    t_sync = time_fn(one_and_wait, device, warmup=20, iters=7, inner=200)

    cfg = Config(vocab_size=512, d_model=32, n_layers=2, n_heads=2, n_kv_heads=2, d_ff=64, context=64)
    torch.manual_seed(0)
    tiny = MiniGPT(cfg).to(device).eval()
    kc = KVCache(cfg, 1, device=device)
    tok = torch.zeros(1, 1, dtype=torch.long, device=device)
    with torch.no_grad():
        tiny(torch.zeros(1, 8, dtype=torch.long, device=device), cache=kc)
        def one_pass():
            kc.length = 8                                     # decode position 8 again and again
            tiny(tok, cache=kc)
        n_k = count_kernels(one_pass)
        t_pass = time_fn(one_pass, device, warmup=10, iters=7, inner=50)
    return dict(t_kernel_s=t_pass / n_k, t_kernel_min_s=t_min, tiny_pass_s=t_pass, tiny_pass_kernels=n_k,
                t_kernel_plus_sync_s=t_sync, sync_gap_s=max(0.0, t_sync - t_min))


def single_matrix_sweep(device: torch.device, dtype: torch.dtype, d: int = 8192, batches=None) -> list[dict]:
    """The roofline on one operation: Y = X @ W.T with W (d, d) and X (batch, d).
    FLOPs 2 * batch * d^2; bytes b * (d^2 + 2 * batch * d) (W, X, Y each moved once);
    intensity rises with the batch while the time stays pinned to W's bytes, until
    the intensity crosses the ridge and the time starts to grow with the batch."""
    batches = batches or [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096]
    b = torch.tensor([], dtype=dtype).element_size()
    Wm = torch.randn(d, d, device=device, dtype=dtype)
    rows = []
    for B in batches:
        X = torch.randn(B, d, device=device, dtype=dtype)
        t = time_fn(lambda: X @ Wm.T, device, warmup=2, iters=5)
        F = 2 * B * d * d
        by = b * (d * d + 2 * B * d)
        rows.append(dict(batch=B, seconds=t, flops=F, bytes=by, intensity=F / by, flops_per_s=F / t))
    return rows


# --------------------------------------------------------------------- gates
def sweep_gate(rows: list[dict], ridge: float, peak: float, bytes_per_elem: int) -> tuple[bool, str]:
    """Both regimes, as two exact checks.
    Bandwidth regime: up to the predicted crossover batch B* = I* x b / 2, extra rows
    ride along with the matrix's bytes, so batch B* costs less than B*/4 times batch 1
    (a compute-bound operation would cost B* times as much).
    Compute regime: the largest batch reaches at least half of the measured peak Pi."""
    b_star = ridge * bytes_per_elem / 2
    at = next((r for r in rows if r["batch"] >= b_star), None)
    if at is None:
        return False, f"no batch reaches the predicted crossover {b_star:.0f}: extend the sweep"
    ratio = at["seconds"] / rows[0]["seconds"]
    roof = rows[-1]["flops_per_s"] / peak
    ok = ratio < at["batch"] / 4 and roof >= 0.5
    return ok, (f"batch {at['batch']} (>= B* = {b_star:.0f}) takes {ratio:.1f}x batch 1 for {at['batch']}x the work "
                f"(need < {at['batch'] / 4:.0f}x); largest batch reaches {100 * roof:.0f}% of Pi (need >= 50%)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default=None)
    ap.add_argument("--dtype", default="float32", choices=list(DTYPES))
    ap.add_argument("--spec-gbs", type=float, default=None, help="spec-sheet bandwidth in GB/s to check against")
    ap.add_argument("--sweep-d", type=int, default=8192, help="sweep matrix side; 8192 fp32 = 256 MiB, past every cache")
    ap.add_argument("--out", default="ceilings.json")
    a = ap.parse_args()
    device, dtype = pick_device(a.device), DTYPES[a.dtype]
    torch.manual_seed(0)
    print(f"device {device.type}  dtype {a.dtype}  torch {torch.__version__}  {platform.platform()}")

    fl = measure_matmul_flops(device, dtype)
    for r in fl["by_size"]:
        print(f"  matmul n={r['n']:5d}: {r['seconds'] * 1e3:8.2f} ms  {r['flops_per_s'] / 1e12:7.3f} TFLOP/s")
    bw = measure_bandwidth(device, dtype)
    print(f"  matrix-vector {bw['gemv_n']}x{bw['gemv_n']} ({bw['buffer_bytes'] / 2**20:.0f} MiB): "
          f"{bw['gemv_seconds'] * 1e3:.2f} ms -> {bw['bandwidth_bytes_per_s'] / 1e9:.1f} GB/s;  "
          f"copy: {bw['copy_bytes_per_s'] / 1e9:.1f} GB/s (read + write)")
    lo = measure_launch_overhead(device)
    print(f"  tiny-model decode pass: {lo['tiny_pass_s'] * 1e6:.0f} us for {lo['tiny_pass_kernels']} operations -> "
          f"t_k = {lo['t_kernel_s'] * 1e6:.2f} us per operation")
    print(f"  floor (tiny additions back to back): {lo['t_kernel_min_s'] * 1e6:.2f} us;  with a wait after each: "
          f"{lo['t_kernel_plus_sync_s'] * 1e6:.2f} us (sync gap {lo['sync_gap_s'] * 1e6:.2f} us)")

    Pi, Wb = fl["peak_flops_per_s"], bw["bandwidth_bytes_per_s"]
    ridge = Pi / Wb
    print(f"\nPi = {Pi / 1e12:.3f} TFLOP/s   W = {Wb / 1e9:.1f} GB/s   ridge I* = Pi/W = {ridge:.1f} FLOP/byte   "
          f"t_k = {lo['t_kernel_s'] * 1e6:.2f} us")

    rows = single_matrix_sweep(device, dtype, d=a.sweep_d)
    b = torch.tensor([], dtype=dtype).element_size()
    t_bw = b * a.sweep_d ** 2 / Wb
    print(f"\nsingle-matrix sweep, W is {a.sweep_d}x{a.sweep_d} ({b * a.sweep_d ** 2 / 2**20:.0f} MiB); "
          f"bandwidth floor {t_bw * 1e3:.2f} ms; predicted crossover batch ~ I* x b / 2 = {ridge * b / 2:.0f}")
    print(f"  {'batch':>6s} {'ms':>9s} {'intensity':>10s} {'TFLOP/s':>8s} {'roofline ms':>12s}  regime")
    for r in rows:
        pred = max(r["flops"] / Pi, r["bytes"] / Wb)
        regime = "compute" if r["intensity"] > ridge else "bandwidth"
        print(f"  {r['batch']:6d} {r['seconds'] * 1e3:9.3f} {r['intensity']:10.1f} {r['flops_per_s'] / 1e12:8.3f} "
              f"{pred * 1e3:12.3f}  {regime}")

    spec = a.spec_gbs or SPEC_GBS.get(device.type)
    if spec:
        ok_bw = Wb / 1e9 <= spec
        print(f"\ngate 1 (measured bandwidth <= spec {spec:.0f} GB/s): {Wb / 1e9:.1f} GB/s -> {'PASS' if ok_bw else 'FAIL'}")
    else:
        ok_bw = True
        print("\ngate 1 (measured bandwidth <= spec): no spec for this device (pass --spec-gbs) -> skipped")
    ok_sw, why = sweep_gate(rows, ridge, Pi, b)
    print(f"gate 2 (sweep flat below the ridge, rising above it): {why} -> {'PASS' if ok_sw else 'FAIL'}")

    out = dict(device=device.type, dtype=a.dtype, torch=torch.__version__, platform=platform.platform(),
               date=datetime.date.today().isoformat(), peak_flops_per_s=Pi, bandwidth_bytes_per_s=Wb,
               copy_bytes_per_s=bw["copy_bytes_per_s"], ridge_flops_per_byte=ridge,
               t_kernel_s=lo["t_kernel_s"], t_kernel_min_s=lo["t_kernel_min_s"], sync_gap_s=lo["sync_gap_s"],
               launch=lo, matmul=fl["by_size"],
               bandwidth=bw, sweep=rows, gates=dict(bandwidth_le_spec=ok_bw, sweep=ok_sw))
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
