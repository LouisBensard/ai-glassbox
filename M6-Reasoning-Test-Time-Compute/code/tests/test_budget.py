"""M6 Stage 10 gate: random lengths at the server (chapter steps 24–25)."""
import math

import numpy as np
import torch
from scipy import stats

from model import Config, MiniGPT
from reasoning.budget import attempts_tail, block_share, blocks_held, length_quantiles, run_budgeted, truncation_rate


def test_step24_lognormal_and_caps():
    med, sig = 40, 0.8
    Oq = [med * math.exp(stats.norm.ppf(q) * sig) for q in (0.5, 0.9, 0.99)]
    assert [round(x) for x in Oq] == [40, 112, 257]
    assert [round(1e3 * 5.4e-3 * O) for O in Oq] == [216, 602, 1389]
    trunc = [1 - stats.norm.cdf(math.log(B / med) / sig) for B in (64, 128, 256, 498)]
    assert [round(100 * t, 2) for t in trunc] == [27.84, 7.30, 1.02, 0.08]
    lengths = np.array([3, 5, 5, 8, 40])
    assert truncation_rate(lengths, 5) == 0.4 and length_quantiles(lengths, (0.5, 0.99)) == {0.5: 5, 0.99: 40}


def test_step25_square_law_and_geometric_tail():
    assert blocks_held(14, 20) == (3, 60) and blocks_held(14, 200) == (14, 2800)
    Os = np.exp(np.random.default_rng(0).normal(math.log(40), 0.8, 2_000_000))
    sb, st = block_share(Os, 14, 0.01)
    assert round(sb, 3) == 0.205 and round(st, 3) == 0.063
    assert round(attempts_tail(0.4, m=5), 3) == 0.078 and attempts_tail(0.4, q=0.99) == 10


class IdTok:
    """Prompts are space-separated ids, as in M5's scheduler tests."""
    def __init__(self, V):
        self.vocab = [bytes([65 + i % 26]) for i in range(V)]
        self.eot_id = V - 1
    def encode(self, text):
        return [int(x) for x in text.split()] if text[:1].isdigit() else [1, 2, 3]


def test_run_budgeted_caps_truncation_and_preemption():
    torch.manual_seed(0)
    cfg = Config(vocab_size=64, d_model=32, n_layers=2, n_heads=2, n_kv_heads=2, d_ff=64, context=48)
    m = MiniGPT(cfg).eval()
    probs = [dict(prompt=" ".join(str(i % 60) for i in range(n)), answer=0) for n in (5, 9, 17, 20)]
    run = run_budgeted(m, IdTok(64), probs, 12, n_per=3, max_batch=8)
    for r in run["records"]:
        assert 1 <= r["O"] <= 12 and r["truncated"] == (r["O"] == 12) and r["blocks"] == math.ceil((r["P"] + r["O"] - 1) / 16)
    tight = run_budgeted(m, IdTok(64), probs, 40, n_per=3, max_batch=12, cache_blocks=6)
    assert tight["preemptions"] > 0 and all(r["O"] >= 1 for r in tight["records"])     # optimistic admission, then recompute
