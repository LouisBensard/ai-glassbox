"""minigpt/model.py — a decoder-only transformer in raw PyTorch.

Chapter M2 sections: 2 (the block), 3 (residual stream), 5 (rotary position),
7 (grouped-query attention and the cache interface).
M3 adds the five scaling-ladder configurations at the bottom (chapter M3
step 14 / build Stage 2), and an optional fused attention path
(Config.attn_impl = "sdpa": the same math through PyTorch's kernel, for speed).

Nothing here is imported from a framework beyond torch itself.  Every class
appears in the chapter next to the mechanism it implements.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# Configuration                                                                 #
# --------------------------------------------------------------------------- #
@dataclass
class Config:
    vocab_size: int = 4096      # tokens the tokeniser can emit          (§4)
    d_model: int = 384          # width of the residual stream            (§3)
    n_layers: int = 8           # number of identical blocks              (§2)
    n_heads: int = 6            # query heads per attention layer         (§2)
    n_kv_heads: int = 6         # key/value heads; < n_heads is GQA       (§7)
    d_ff: int = 1536            # hidden width of the feed-forward block  (§2)
    context: int = 512          # longest sequence the model will see     (§5)
    rope_base: float = 10000.0  # rotary base frequency                   (§5)
    tie_embeddings: bool = True # share input embedding and output head   (§2)
    norm_placement: str = "pre" # "pre" (default) or "post" (exercise 6)  (§2)
    use_rope: bool = True       # False removes all position information  (exercise 6)
    causal: bool = True         # False removes the causal mask           (exercise 6)
    attn_impl: str = "manual"   # "manual" (§2.3 written out) or "sdpa" (fused kernel, same math)

    @property
    def d_head(self) -> int:
        assert self.d_model % self.n_heads == 0
        return self.d_model // self.n_heads

    def __post_init__(self):
        assert self.n_heads % self.n_kv_heads == 0, "query heads must divide into kv groups"
        assert self.norm_placement in ("pre", "post")
        assert self.attn_impl in ("manual", "sdpa")


# --------------------------------------------------------------------------- #
# Normalisation (§2.5)                                                          #
# --------------------------------------------------------------------------- #
class RMSNorm(nn.Module):
    """Root-mean-square normalisation: rescale each vector to unit RMS, then
    multiply by a learned per-dimension gain.  No mean subtraction, no bias."""

    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        inv_rms = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * inv_rms).type_as(x) * self.weight


# --------------------------------------------------------------------------- #
# Rotary position embedding (§5)                                                #
# --------------------------------------------------------------------------- #
def rope_tables(context: int, d_head: int, base: float) -> tuple[torch.Tensor, torch.Tensor]:
    """cos and sin of (position × frequency) for every position and every
    dimension pair.  Shapes: (context, d_head // 2) each."""
    inv_freq = base ** (-torch.arange(0, d_head, 2).float() / d_head)   # (d_head/2,)
    pos = torch.arange(context).float()                                   # (context,)
    angles = torch.outer(pos, inv_freq)                                   # (context, d_head/2)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate each adjacent pair (x[2i], x[2i+1]) of the last dimension by the
    angle for that pair at that position.  x: (B, heads, T, d_head);
    cos, sin: (T, d_head // 2), already sliced to the positions in x."""
    x1, x2 = x[..., 0::2], x[..., 1::2]
    cos, sin = cos[None, None, :, :], sin[None, None, :, :]
    y1 = x1 * cos - x2 * sin
    y2 = x1 * sin + x2 * cos
    return torch.stack((y1, y2), dim=-1).flatten(-2)


# --------------------------------------------------------------------------- #
# Attention (§2.2, §2.3, §7)                                                    #
# --------------------------------------------------------------------------- #
class Attention(nn.Module):
    """Multi-head causal self-attention with an optional key/value cache.
    n_kv_heads == n_heads is ordinary multi-head attention; smaller is
    grouped-query attention, where several query heads share one k/v head."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        h, g, dh = cfg.n_heads, cfg.n_kv_heads, cfg.d_head
        self.wq = nn.Linear(cfg.d_model, h * dh, bias=False)
        self.wk = nn.Linear(cfg.d_model, g * dh, bias=False)
        self.wv = nn.Linear(cfg.d_model, g * dh, bias=False)
        self.wo = nn.Linear(h * dh, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, cache=None) -> torch.Tensor:
        B, T, _ = x.shape
        h, g, dh = self.cfg.n_heads, self.cfg.n_kv_heads, self.cfg.d_head

        q = self.wq(x).view(B, T, h, dh).transpose(1, 2)   # (B, h, T, dh)
        k = self.wk(x).view(B, T, g, dh).transpose(1, 2)   # (B, g, T, dh)
        v = self.wv(x).view(B, T, g, dh).transpose(1, 2)   # (B, g, T, dh)

        if self.cfg.use_rope:                                # position enters here, and only here
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)

        if cache is not None:                                # §7: append, then attend over everything so far
            k, v = cache.update(k, v)                        # (B, g, S, dh) with S = past + T

        if g != h:                                           # §7: each kv head serves h // g query heads
            k = k.repeat_interleave(h // g, dim=1)
            v = v.repeat_interleave(h // g, dim=1)

        S = k.shape[2]
        if self.cfg.attn_impl == "sdpa":                     # the same computation as below, one fused kernel
            if not self.cfg.causal:
                out = F.scaled_dot_product_attention(q, k, v)
            elif S == T:
                out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            else:                                            # cached decode: is_causal would align the mask top-left
                allowed = torch.ones(T, S, dtype=torch.bool, device=x.device).tril(diagonal=S - T)
                out = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed)
        else:
            scores = (q @ k.transpose(-2, -1)) / math.sqrt(dh)  # (B, h, T, S)
            if self.cfg.causal:                                  # §2.3: query t may see keys 0..(S-T)+t
                allowed = torch.ones(T, S, dtype=torch.bool, device=x.device).tril(diagonal=S - T)
                scores = scores.masked_fill(~allowed, float("-inf"))
            weights = scores.softmax(dim=-1)                     # (B, h, T, S)
            out = weights @ v                                    # (B, h, T, dh)
        out = out.transpose(1, 2).reshape(B, T, h * dh)      # concatenate heads
        return self.wo(out)


# --------------------------------------------------------------------------- #
# Feed-forward block (§2.4)                                                     #
# --------------------------------------------------------------------------- #
class FeedForward(nn.Module):
    """Gated feed-forward (SwiGLU): down(silu(gate(x)) * up(x)).
    Three matrices, so parameter count is 3 * d_model * d_ff."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.w_gate = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_up = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_down = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


# --------------------------------------------------------------------------- #
# One block (§2.1, §2.5, §3)                                                    #
# --------------------------------------------------------------------------- #
class Block(nn.Module):
    """Attention sub-block then feed-forward sub-block, each reading a
    normalised copy of the residual stream and adding its output back."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = Attention(cfg)
        self.norm2 = RMSNorm(cfg.d_model)
        self.ffn = FeedForward(cfg)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, cache=None) -> torch.Tensor:
        if self.cfg.norm_placement == "pre":
            x = x + self.attn(self.norm1(x), cos, sin, cache)   # read a normalised copy, write back
            x = x + self.ffn(self.norm2(x))
        else:                                                   # 2017 placement: normalise the sum itself
            x = self.norm1(x + self.attn(x, cos, sin, cache))
            x = self.norm2(x + self.ffn(x))
        return x


# --------------------------------------------------------------------------- #
# The model (§1, §2.6)                                                          #
# --------------------------------------------------------------------------- #
class MiniGPT(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.norm_f = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight          # one matrix, used twice
        cos, sin = rope_tables(cfg.context, cfg.d_head, cfg.rope_base)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.apply(self._init_weights)
        for name, p in self.named_parameters():                 # §2.5: output projections scaled by depth
            if name.endswith("wo.weight") or name.endswith("w_down.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layers))

    @staticmethod
    def _init_weights(m: nn.Module):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None, cache=None):
        """idx: (B, T) token ids.  Returns (logits (B, T, V), loss or None).
        With a cache, idx holds only the new tokens and positions continue
        from cache.length."""
        B, T = idx.shape
        start = 0 if cache is None else cache.length
        assert start + T <= self.cfg.context, "sequence longer than context"
        x = self.tok_emb(idx)                                    # (B, T, d)
        cos, sin = self.cos[start:start + T], self.sin[start:start + T]
        for i, block in enumerate(self.blocks):
            x = block(x, cos, sin, None if cache is None else cache.layer(i))
        if cache is not None:
            cache.advance(T)
        x = self.norm_f(x)
        logits = self.lm_head(x)                                 # (B, T, V)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


# The three M2 configurations, plus the M3 scaling ladder (M3 build Stage 2).
# Ladder design: d_ff = 4·d_model throughout (M2's convention), multi-head
# (n_kv_heads = n_heads), context 512, vocabulary 4096 — so the only thing that
# varies along the ladder is scale, which is the point of M3 step 14's protocol.
CONFIGS = {
    "smoke": Config(vocab_size=512, d_model=32, n_layers=2, n_heads=2, n_kv_heads=2, d_ff=64, context=64),
    "cpu2m": Config(vocab_size=4096, d_model=128, n_layers=6, n_heads=4, n_kv_heads=4, d_ff=512, context=256),
    "ref20m": Config(vocab_size=4096, d_model=384, n_layers=8, n_heads=6, n_kv_heads=6, d_ff=1536, context=512),
    # --- M3 scaling ladder: four fitted sizes + the held-out prediction target ---
    "s5m": Config(vocab_size=4096, d_model=192, n_layers=8, n_heads=6, n_kv_heads=6, d_ff=768, context=512),
    "s15m": Config(vocab_size=4096, d_model=288, n_layers=10, n_heads=6, n_kv_heads=6, d_ff=1152, context=512),
    "s45m": Config(vocab_size=4096, d_model=480, n_layers=12, n_heads=8, n_kv_heads=8, d_ff=1920, context=512),
    "s110m": Config(vocab_size=4096, d_model=640, n_layers=16, n_heads=10, n_kv_heads=10, d_ff=2560, context=512),
    "s240m": Config(vocab_size=4096, d_model=896, n_layers=18, n_heads=14, n_kv_heads=14, d_ff=3584, context=512),
}
