"""M6 Stage 1 gate: the parallel sampler (chapter steps 2, 9 and 14)."""
import collections

import torch

from model import Config, MiniGPT
from reasoning.sampler import chi_square, estimate_p, sample_n
from sample import generate

CFG = Config(vocab_size=64, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=64, context=64)
EOT = 63


def _model(seed=0, dtype=torch.float64):
    torch.manual_seed(seed)
    return MiniGPT(CFG).to(dtype).eval()


def test_temperature_zero_is_greedy():
    """Every attempt at temperature 0 equals M2's generate, one request at a time,
    for prompts inside one block, filling it exactly, and crossing it."""
    m = _model()
    for P in (5, 16, 17, 30):
        ids = torch.randint(0, 62, (P,), generator=torch.Generator().manual_seed(P)).tolist()
        ref = generate(m, torch.tensor([ids]), 20, stop_id=EOT, temperature=0.0)[0, P:].tolist()
        assert all(row == ref for row in sample_n(m, ids, 4, 20, EOT, temperature=0.0))


def test_one_prefill_and_copy_on_write():
    m = _model()
    for P, cow in ((14, 7), (16, 0)):              # a partly filled prompt block is copied by n - 1 attempts
        st = {}
        outs = sample_n(m, list(range(P)), 8, 10, EOT, generator=torch.Generator().manual_seed(0), stats=st)
        assert st["prefill_passes"] == 1 and st["cow_copies"] == cow
        assert st["decode_passes"] == max(len(o) for o in outs) - 1
        assert all(len(o) <= 10 and (EOT not in o[:-1]) for o in outs)    # cut at the first end-of-text


def test_first_tokens_follow_the_prefill_distribution():
    m = _model(1)
    ids = [3, 1, 4, 1, 5]
    with torch.no_grad():
        p = m(torch.tensor([ids]))[0][0, -1].softmax(-1)
    for top_k in (0, 3):
        first = [o[0] for o in sample_n(m, ids, 6000, 1, EOT, top_k=top_k, generator=torch.Generator().manual_seed(7))]
        cnt = collections.Counter(first)
        q = p.clone()
        if top_k:                                   # step 9: truncation makes every other token an exact zero
            keep = torch.topk(p, top_k).indices
            assert set(cnt) <= set(keep.tolist())
            q = torch.zeros_like(p); q[keep] = p[keep]; q /= q.sum()
        _, _, pv = chi_square([cnt.get(i, 0) for i in range(64)], q.tolist())
        assert pv > 1e-3


def test_estimate_p_counts_and_greedy_is_zero_or_one():
    m = _model(2, torch.float32)

    class Tok:
        eot_id = EOT
        def encode(self, s):
            return [int(x) for x in s.split()]
        def decode(self, ids):
            return " ".join(map(str, ids))
    probs = [dict(prompt="1 2 3", answer=None), dict(prompt="9 8 7 6 5 4 3 2 1 0", answer=None)]
    always = estimate_p(m, Tok(), probs, 16, 6, verify=lambda a, t: 1)
    assert [r["c"] for r in always] == [16, 16] and all(len(r["lengths"]) == 16 for r in always)
    first_is_7 = lambda a, t: int(t.split()[0] == "7")
    for r in estimate_p(m, Tok(), probs, 16, 6, top_k=1, verify=first_is_7):
        assert r["c"] in (0, 16)                     # one token kept: every attempt is the greedy one
