"""Stage 4 gate and the module's success criterion: cached and uncached
generation produce identical logits within float tolerance, in multi-head and
grouped-query modes, and the two generate() paths produce the same tokens.
Run: python -m pytest tests/test_cache.py -q"""
import torch
from cache import KVCache, cache_bytes
from model import Config, MiniGPT
from sample import generate

TOL = 1e-5


def _cfg(g):
    return Config(vocab_size=512, d_model=32, n_layers=2, n_heads=4, n_kv_heads=g, d_ff=64, context=64)


def _check(cfg):
    torch.manual_seed(0)
    m = MiniGPT(cfg).eval()
    x = torch.randint(0, cfg.vocab_size, (2, 12))
    full, _ = m(x)
    cache = KVCache(cfg, batch=2)
    parts = [m(x[:, a:b], cache=cache)[0] for a, b in ((0, 5), (5, 9), (9, 10), (10, 12))]
    cached = torch.cat(parts, dim=1)
    assert cache.length == 12
    diff = (cached - full).abs().max().item()
    assert diff < TOL, f"cached vs uncached max |diff| = {diff}"
    return diff


def test_success_criterion_multi_head():
    _check(_cfg(4))


def test_success_criterion_grouped_query():
    _check(_cfg(2))


def test_generate_paths_agree():
    cfg = _cfg(2)
    torch.manual_seed(0)
    m = MiniGPT(cfg).eval()
    x = torch.randint(0, cfg.vocab_size, (2, 4))
    outs = []
    for use_cache in (True, False):
        g = torch.Generator().manual_seed(1)
        outs.append(generate(m, x, 10, use_cache=use_cache, generator=g, temperature=0.8, top_p=0.9))
    assert torch.equal(outs[0], outs[1])


def test_cache_bytes_closed_form():
    cfg = _cfg(2)
    cache = KVCache(cfg, batch=3)
    cache.advance(7)
    assert cache.n_bytes() == cache_bytes(cfg.n_layers, cfg.n_kv_heads, cfg.d_head, 7, 3, 4)
    assert cache.n_bytes_allocated() == cache_bytes(cfg.n_layers, cfg.n_kv_heads, cfg.d_head, cfg.context, 3, 4)


def test_cache_overflow_is_an_error():
    cfg = _cfg(2)
    m = MiniGPT(cfg).eval()
    cache = KVCache(cfg, batch=1)
    m(torch.zeros(1, 64, dtype=torch.long), cache=cache)
    try:
        m(torch.zeros(1, 1, dtype=torch.long), cache=cache)
    except AssertionError:
        return
    raise AssertionError("expected overflow assertion")
