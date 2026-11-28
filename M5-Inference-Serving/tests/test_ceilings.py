"""M5 Stage 1: the measurement functions return physical numbers, and the sweep
gate accepts a roofline-shaped curve and rejects a flat or noisy one.  The gate
on the real device is printed by `python bench/ceilings.py`; these checks run on
the CPU in seconds.
Run: python -m pytest tests/test_ceilings.py -q"""
import torch

from bench.ceilings import (measure_bandwidth, measure_launch_overhead, measure_matmul_flops,
                            single_matrix_sweep, sweep_gate)

CPU = torch.device("cpu")


def test_measurements_are_positive_and_consistent():
    fl = measure_matmul_flops(CPU, torch.float32, sizes=[128, 256])
    assert fl["peak_flops_per_s"] > 1e8
    bw = measure_bandwidth(CPU, torch.float32, mbytes=16)
    assert bw["bandwidth_bytes_per_s"] > 1e8 and bw["copy_bytes_per_s"] > 1e8
    lo = measure_launch_overhead(CPU, n_ops=200)
    assert 0 < lo["t_kernel_s"] < 1e-3


def test_sweep_rows_count_flops_and_bytes():
    rows = single_matrix_sweep(CPU, torch.float32, d=128, batches=[1, 64])
    r = rows[1]
    assert r["flops"] == 2 * 64 * 128 * 128
    assert r["bytes"] == 4 * (128 * 128 + 2 * 64 * 128)
    assert abs(r["intensity"] - r["flops"] / r["bytes"]) < 1e-9


def _rows(times, peak_frac_last):
    # fp32, d large: intensity ~ batch / 2; flops_per_s only matters for the last row
    rows = [dict(batch=b, seconds=t, intensity=b / 2, flops_per_s=0.0)
            for b, t in zip([1, 2, 4, 8, 16, 32, 64, 128, 256], times)]
    rows[-1]["flops_per_s"] = peak_frac_last
    return rows


def test_sweep_gate_shapes():
    ridge, peak = 16.0, 1.0                                 # fp32: predicted crossover at batch 32
    roofline = [1, 1, 1, 1.05, 1.1, 1.3, 2.4, 4.6, 9.0]       # flat, then linear in batch
    assert sweep_gate(_rows(roofline, 0.9), ridge, peak, 4)[0]
    linear = [1, 2, 4, 8, 16, 32, 64, 128, 256]             # compute-bound from batch 1: no bandwidth regime
    assert not sweep_gate(_rows(linear, 0.9), ridge, peak, 4)[0]
    weak = roofline                                         # never reaches the compute roof
    assert not sweep_gate(_rows(weak, 0.2), ridge, peak, 4)[0]
