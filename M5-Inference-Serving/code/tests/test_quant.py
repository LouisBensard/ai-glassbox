"""M5 Stage 8: fake_quantize implements step 25's formulas — it reproduces the
chapter's eight-weight group at 8, 4, 3 and 2 bits, keeps every error within half
a grid step, isolates an outlier when groups are small — and quantize_model touches
only weight matrices.
Run: python -m pytest tests/test_quant.py -q"""
import numpy as np
import torch

from bench.quant_sweep import fake_quantize, quantize_model, sweep
from model import Config, MiniGPT

W = torch.tensor([[0.12, -0.05, 0.31, -0.27, 0.02, 0.09, -0.14, 0.95]])


def test_chapter_group():
    want = {8: ([16, -7, 41, -36, 3, 12, -19, 127], 0.0019), 4: ([1, 0, 2, -2, 0, 1, -1, 7], 0.0290),
            3: ([0, 0, 1, -1, 0, 0, 0, 3], 0.0768), 2: ([0, 0, 0, 0, 0, 0, 0, 1], 0.1636)}
    for k, (q_want, rms_want) in want.items():
        w_hat, q, s = fake_quantize(W, k, group=8, return_q=True)
        assert q.int().tolist()[0] == q_want
        assert abs(float(((w_hat - W) ** 2).mean().sqrt()) - rms_want) < 5e-4
        assert float((w_hat - W).abs().max()) <= float(s.max()) / 2 + 1e-6      # |w_hat - w| <= s / 2


def test_outlier_isolated_by_smaller_groups():
    ordinary = W[:, :7]
    rms_with = float(((fake_quantize(W, 4, 8)[:, :7] - ordinary) ** 2).mean().sqrt())
    rms_alone = float(((fake_quantize(ordinary, 4, 7) - ordinary) ** 2).mean().sqrt())
    assert abs(rms_with - 0.031) < 1e-3 and abs(rms_alone - 0.0098) < 5e-4      # the chapter's 0.031 and 0.0098


def test_quantize_model_and_sweep():
    torch.manual_seed(0)
    m = MiniGPT(Config(vocab_size=64, d_model=32, n_layers=2, n_heads=2, n_kv_heads=2, d_ff=64, context=32)).eval()
    q = quantize_model(m, 4)
    for (name, a), (_, b) in zip(m.named_parameters(), q.named_parameters()):
        assert torch.equal(a, b) == (a.ndim < 2), name                              # norms untouched, matrices changed
    data = np.random.default_rng(0).integers(0, 64, 5000).astype(np.uint16)
    rows = sweep(m, data, bits_list=(8, 2), batches=4)
    assert abs(rows[1]["rise"]) < 0.02 and rows[2]["rise"] > rows[1]["rise"]
