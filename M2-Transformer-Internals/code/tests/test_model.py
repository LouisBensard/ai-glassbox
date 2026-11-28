"""Stage 2 gate: shapes, the §2.7 hand-worked attention example, GQA, and the
break-it switches.  Run: python -m pytest tests/test_model.py -q"""
import math
import torch
from model import Attention, Config, MiniGPT, CONFIGS


def test_forward_shapes_and_loss_at_init():
    cfg = CONFIGS["smoke"]
    m = MiniGPT(cfg)
    x = torch.randint(0, cfg.vocab_size, (2, 10))
    logits, loss = m(x, x)
    assert logits.shape == (2, 10, cfg.vocab_size)
    assert abs(loss.item() - math.log(cfg.vocab_size)) < 1.0      # near-uniform at init


def test_section_2_7_worked_example():
    """Three tokens through one head with d = d_head = 4, W_O = I, no rotary."""
    cfg = Config(vocab_size=8, d_model=4, n_layers=1, n_heads=1, n_kv_heads=1, d_ff=8,
                 context=8, use_rope=False)
    att = Attention(cfg)
    Wq = torch.tensor([[1, 0, 0, 1], [0, 1, 0, -1], [1, 0, 1, 0], [0, 1, 1, 0]], dtype=torch.float32) * 0.5
    Wk = torch.tensor([[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1], [1, 0, 0, -1]], dtype=torch.float32) * 0.5
    with torch.no_grad():
        att.wq.weight.copy_(Wq.T)      # nn.Linear stores the transpose: y = x @ W.T
        att.wk.weight.copy_(Wk.T)
        att.wv.weight.copy_(torch.eye(4))
        att.wo.weight.copy_(torch.eye(4))
    X = torch.tensor([[[1, 0, 1, 0], [0, 1, 0, 1], [1, 1, 0, 0]]], dtype=torch.float32)
    cos = sin = torch.zeros(3, 2)
    O = att(X, cos, sin)
    expected = torch.tensor([[[1.000, 0.000, 1.000, 0.000],
                              [0.438, 0.562, 0.438, 0.562],
                              [0.681, 0.681, 0.319, 0.319]]])
    assert torch.allclose(O, expected, atol=1e-3), O


def test_gqa_runs_and_has_fewer_params():
    mha = Config(vocab_size=512, d_model=32, n_layers=2, n_heads=4, n_kv_heads=4, d_ff=64, context=64)
    gqa = Config(vocab_size=512, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=64, context=64)
    x = torch.randint(0, 512, (2, 12))
    assert MiniGPT(gqa)(x)[0].shape == (2, 12, 512)
    assert MiniGPT(gqa).n_params() < MiniGPT(mha).n_params()


def test_causal_mask_blocks_the_future():
    """Changing a later token must not change earlier positions' logits."""
    cfg = CONFIGS["smoke"]
    m = MiniGPT(cfg).eval()
    x = torch.randint(0, cfg.vocab_size, (1, 10))
    y = x.clone(); y[0, 7] = (y[0, 7] + 1) % cfg.vocab_size
    a, _ = m(x); b, _ = m(y)
    assert torch.allclose(a[0, :7], b[0, :7], atol=1e-6)
    assert not torch.allclose(a[0, 7:], b[0, 7:])


def test_break_it_switches_run():
    for kw in (dict(norm_placement="post"), dict(use_rope=False), dict(causal=False)):
        cfg = Config(vocab_size=512, d_model=32, n_layers=2, n_heads=2, n_kv_heads=2, d_ff=64, context=64, **kw)
        x = torch.randint(0, 512, (1, 8))
        assert MiniGPT(cfg)(x, x)[1].item() > 0
