"""M5 Stage 5: bench/roofline.py reproduces the chapter's worked numbers exactly
(steps 4, 5, 8, 9, 10, 13, 14, 17), counts the same number of operations for a
decode pass at any batch size, and composes the three terms as a maximum on an
accelerator and as overhead plus work on a CPU.
Run: python -m pytest tests/test_roofline.py -q"""
import torch

from bench.roofline import (H100, MAC_ESTIMATE, batch_for_ridge, count_kernels, crossover_length,
                            decode_intensity, memory_budget, model_terms, pass_bytes, pass_flops, predict_pass_time)
from model import CONFIGS, Config, MiniGPT
from serve.forward import forward_step
from serve.paged_cache import PagedKVCache

S110 = CONFIGS["s110m"]


def test_terms_and_prefill():
    t = model_terms(S110)
    assert (t["N"], t["F_lin"], t["F_head"], t["a"]) == (107_500_160, 209_715_200, 5_242_880, 40_960)
    assert pass_flops(S110, [(128, 0)]) == 27_186_954_240                       # step 4
    assert pass_bytes(S110, [(128, 0)], 4, 4) == 440_486_400                    # step 5, Mac fp32
    assert pass_bytes(S110, [(128, 0)], 2, 2) == 220_243_200                    # H100 bf16
    assert crossover_length(S110, 4.0e12 / 273e9, 4, 4) == 31                   # step 8
    assert crossover_length(S110, 989e12 / 3.35e12, 2, 2) == 312


def test_decode_and_batching():
    assert pass_flops(S110, [(1, 159)]) == 221_511_680                          # step 14, S = 160
    assert pass_bytes(S110, [(1, 159)], 2, 2) == 221_553_920
    assert pass_bytes(S110, [(1, 159)], 4, 4) == 443_107_840
    assert round(decode_intensity(S110, 64, 160, 2, 2), 2) == 22.35             # step 17
    assert round(decode_intensity(S110, 256, 160, 4, 4), 2) == 14.98
    assert round(batch_for_ridge(S110, 160, 4.0e12 / 273e9, 4, 4)) == 214
    assert batch_for_ridge(S110, 160, 989e12 / 3.35e12, 2, 2) is None           # never compute-bound on the H100
    assert round(batch_for_ridge(S110, 160, 989e12 / 3.35e12, 2, 2, weights_only=True), 1) == 295.3


def test_memory_budget():
    mac = memory_budget(S110, 16e9, 1e9, 4, 4, s_req=191)                       # steps 9-13
    h = memory_budget(S110, 72e9, 1e9, 2, 2, s_req=191)
    assert (mac["tokens"], mac["n_max_exact"], mac["n_blocks"], mac["n_max_paged"]) == (177_856, 931, 11_116, 926)
    assert (h["tokens"], h["n_blocks"], h["n_max_paged"], h["n_max_full_context"]) == (1_728_149, 108_009, 9_000, 3_375)
    assert h["n_max_exact"] == 9_047


def test_predict_composition():
    gpu = dict(MAC_ESTIMATE, device="mps")
    p = predict_pass_time(pass_flops(S110, [(1, 159)]), pass_bytes(S110, [(1, 159)], 4, 4), gpu, 890)
    assert p["bound"] == "overhead" and abs(p["time"] - 890 * 7e-6) < 1e-12      # step 14: 6.23 ms
    cpu = dict(gpu, device="cpu")
    q = predict_pass_time(1e9, 1e8, cpu, 100)
    assert abs(q["time"] - (100 * 7e-6 + max(1e9 / 4e12, 1e8 / 273e9))) < 1e-12  # nothing overlaps on a CPU


def test_count_kernels_does_not_grow_with_batch():
    torch.manual_seed(0)
    m = MiniGPT(Config(vocab_size=128, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=64, context=64)).eval()
    counts = []
    for B in (1, 2, 8, 32):
        c = PagedKVCache(m.cfg, B * 3)
        for i in range(B):
            c.append_slots(i, 20)
        counts.append(count_kernels(lambda: forward_step(m, c, [(i, [1]) for i in range(B)])))
    # from B = 2 on, constant; at B = 1 a few reshapes are free views (one row is already contiguous)
    assert counts[1] == counts[2] == counts[3] and 0 < counts[0] <= counts[1]
