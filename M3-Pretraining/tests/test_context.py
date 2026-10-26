"""M3 Stage 7 gate: position interpolation does exactly what chapter step 30 says,
and the retrieval probe measures copying (checked against an oracle copier).
Run: python -m pytest tests/test_context.py -q"""
import numpy as np
import torch

from extend_context import NEEDLE, build_extended, needle_pool, position_loss, retrieval_probe, scaled_rope_tables
from model import Config, MiniGPT, apply_rope, rope_tables

CFG = Config(vocab_size=128, d_model=32, n_layers=2, n_heads=2, n_kv_heads=2, d_ff=64, context=64)


def test_interpolated_angle_at_m_equals_trained_angle_at_m_over_s():
    """Step 30's operation, m' = m/s: row 2m of the s=2 tables is row m of the originals."""
    cos0, sin0 = rope_tables(64, 16, 10000.0)
    cos2, sin2 = scaled_rope_tables(128, 16, 10000.0, 2.0)
    assert torch.allclose(cos2[0::2], cos0, atol=1e-6) and torch.allclose(sin2[0::2], sin0, atol=1e-6)
    assert cos2.shape == (128, 8)


def test_scores_after_interpolation_match_trained_scores_at_half_positions():
    """A query/key pair at positions (2t, 2s) under interpolation scores exactly
    like the same pair at (t, s) in the trained model — the whole point."""
    torch.manual_seed(0)
    q, k = torch.randn(1, 1, 1, 16), torch.randn(1, 1, 1, 16)
    c0, s0 = rope_tables(64, 16, 10000.0)
    c2, s2 = scaled_rope_tables(128, 16, 10000.0, 2.0)
    t, s = 50, 7
    trained = (apply_rope(q, c0[t:t + 1], s0[t:t + 1]) * apply_rope(k, c0[s:s + 1], s0[s:s + 1])).sum()
    interp = (apply_rope(q, c2[2 * t:2 * t + 1], s2[2 * t:2 * t + 1])
              * apply_rope(k, c2[2 * s:2 * s + 1], s2[2 * s:2 * s + 1])).sum()
    assert torch.allclose(trained, interp, atol=1e-5)


def _ckpt(tmp_path):
    torch.manual_seed(0)
    m = MiniGPT(CFG)
    p = tmp_path / "ck.pt"
    torch.save({"config": CFG.__dict__, "state_dict": m.state_dict()}, p)
    return str(p), m


def test_extended_models_load_and_agree_with_the_original_inside_T(tmp_path):
    path, original = _ckpt(tmp_path)
    ext, T = build_extended(path, 2.0, interpolate=False, device="cpu")
    itp, _ = build_extended(path, 2.0, interpolate=True, device="cpu")
    assert T == 64 and ext.cfg.context == itp.cfg.context == 128
    windows = np.random.default_rng(0).integers(0, 127, size=(4, 129))
    lo, le, li = (position_loss(m.eval(), windows) for m in (original, ext, itp))
    assert len(lo) == 64 and len(le) == len(li) == 128
    assert np.allclose(lo, le[:64], atol=1e-6)               # same weights, same tables: identical
    assert abs(lo[0] - li[0]) < 1e-6                         # position 0 has angle 0 under any scale
    assert np.abs(lo[1:] - li[1:64]).max() > 1e-5            # every later position is rotated differently


class _OracleCopier(torch.nn.Module):
    """Predicts, at every position, the token that followed the most recent
    earlier occurrence of the current token: a perfect induction mechanism."""

    def __init__(self, vocab, context):
        super().__init__()
        self.cfg = Config(vocab_size=vocab, d_model=8, n_layers=1, n_heads=1, n_kv_heads=1, d_ff=8, context=context)
        self.dummy = torch.nn.Parameter(torch.zeros(1))

    def forward(self, x):
        B, T = x.shape
        logits = torch.zeros(B, T, self.cfg.vocab_size)
        for b in range(B):
            seq = x[b].tolist()
            for t in range(T):
                for s in range(t - 1, -1, -1):
                    if seq[s] == seq[t]:
                        logits[b, t, seq[s + 1]] = 10.0
                        break
        return logits, None


def test_retrieval_probe_scores_a_perfect_copier_as_perfect_at_every_distance():
    """The haystack is drawn from the SAME tokens as the needle pool, so this also
    checks the probe removes ambiguity: a perfect copier must score 1.0 however
    much haystack lies between the needle and its repeat."""
    rng = np.random.default_rng(0)
    val = rng.integers(0, 400, size=5000).astype(np.uint16)
    pool = np.arange(0, 400)
    acc = retrieval_probe(_OracleCopier(400, 256), val, [40, 100, 230], 8, rng, pool)
    assert acc == {40: 1.0, 100: 1.0, 230: 1.0}


def test_retrieval_probe_scores_a_non_copier_near_chance():
    class _Uniform(_OracleCopier):
        def forward(self, x):
            return torch.zeros(*x.shape, self.cfg.vocab_size), None
    rng = np.random.default_rng(0)
    val = rng.integers(0, 400, size=5000).astype(np.uint16)
    acc = retrieval_probe(_Uniform(400, 128), val, [40, 100], 8, rng, np.arange(0, 400))
    assert max(acc.values()) < 0.05


def test_needle_pool_excludes_unseen_ids_and_the_separator():
    val = np.array([1, 1, 2, 2, 2, 9, 9] * 10, dtype=np.uint16)
    pool = needle_pool(val, eot=9, min_count=20)
    assert set(pool.tolist()) == {1, 2}
    assert NEEDLE == 16
