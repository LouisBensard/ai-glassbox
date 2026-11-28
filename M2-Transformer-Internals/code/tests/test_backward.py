"""The hand-written backward pass (backward.py) against PyTorch's autograd.

For each model variant `train.py` can build, the same weights and the same batch go
through autograd (`model(x, y)` then `loss.backward()`) and through
`backward.loss_and_grads`.  Every weight's correction must agree.  The gains are
moved away from 1 so their own corrections are really tested, and one token is
repeated so the embedding's scatter-add is too.
"""
import pytest
import torch

from backward import loss_and_grads
from model import Config, MiniGPT

BASE = dict(vocab_size=97, d_model=32, n_layers=2, n_heads=4, n_kv_heads=4, d_ff=64, context=16)
CASES = {
    "pre-norm, multi-head": {},
    "grouped-query, 2 kv heads": {"n_kv_heads": 2},
    "no rotary position": {"use_rope": False},
    "no causal mask": {"causal": False},
    "post-norm": {"norm_placement": "post"},
    "untied embeddings": {"tie_embeddings": False},
}


@pytest.mark.parametrize("name", list(CASES))
def test_manual_backward_matches_autograd(name):
    torch.manual_seed(0)
    cfg = Config(**{**BASE, **CASES[name]})
    model = MiniGPT(cfg)
    with torch.no_grad():
        for p in model.parameters():
            if p.ndim == 1:                                  # the gains start at 1; move them
                p.add_(0.3 * torch.randn_like(p))
    x = torch.randint(0, cfg.vocab_size, (3, cfg.context))
    x[0, 7] = x[0, 2]                                        # a token that appears twice
    y = torch.randint(0, cfg.vocab_size, (3, cfg.context))

    _, loss_ref = model(x, y)                                # autograd
    loss_ref.backward()
    ref = {n: p.grad.clone() for n, p in model.named_parameters()}

    model.zero_grad(set_to_none=True)                        # by hand
    loss = loss_and_grads(model, x, y)

    assert abs(loss.item() - loss_ref.item()) < 1e-5
    for n, p in model.named_parameters():
        assert p.grad is not None, n
        torch.testing.assert_close(p.grad, ref[n], rtol=1e-4, atol=1e-6, msg=lambda m: f"{n}: {m}")
