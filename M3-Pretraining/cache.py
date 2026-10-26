"""minigpt/cache.py — the key/value cache.

Chapter M2 section 7.  One pre-allocated tensor each for keys and values,
shaped (layers, batch, kv_heads, context, d_head).  A forward pass with a
cache writes the new positions' keys and values in place and attends over
everything written so far; the model advances `length` once per pass.
"""
from __future__ import annotations

import torch


class KVCache:
    def __init__(self, cfg, batch: int, device=None, dtype=torch.float32):
        shape = (cfg.n_layers, batch, cfg.n_kv_heads, cfg.context, cfg.d_head)
        self.k = torch.zeros(shape, device=device, dtype=dtype)
        self.v = torch.zeros(shape, device=device, dtype=dtype)
        self.length = 0                    # positions filled so far
        self.context = cfg.context

    def layer(self, i: int) -> "_LayerCache":
        return _LayerCache(self, i)

    def advance(self, n: int) -> None:
        self.length += n
        assert self.length <= self.context, "cache overflow: sequence longer than context"

    def reset(self) -> None:
        self.length = 0

    def n_bytes(self) -> int:
        """Bytes actually holding data: 2 (k and v) x layers x batch x kv_heads x length x d_head x bytes."""
        return 2 * self.k[:, :, :, : self.length].numel() * self.k.element_size()

    def n_bytes_allocated(self) -> int:
        return 2 * self.k.numel() * self.k.element_size()


class _LayerCache:
    """The view one attention layer sees: write the new k/v, read all so far."""

    def __init__(self, cache: KVCache, layer: int):
        self.cache, self.layer = cache, layer

    def update(self, k: torch.Tensor, v: torch.Tensor):
        c, i, L = self.cache, self.layer, self.cache.length
        T = k.shape[2]
        c.k[i, :, :, L:L + T] = k
        c.v[i, :, :, L:L + T] = v
        return c.k[i, :, :, :L + T], c.v[i, :, :, :L + T]


def cache_bytes(n_layers: int, n_kv_heads: int, d_head: int, seq_len: int, batch: int, bytes_per_elem: int = 2) -> int:
    """Closed form of KVCache.n_bytes for any configuration (§7.2)."""
    return 2 * n_layers * n_kv_heads * d_head * seq_len * batch * bytes_per_elem
