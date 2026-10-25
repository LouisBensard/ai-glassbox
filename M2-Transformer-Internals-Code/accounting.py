"""minigpt/accounting.py — parameter count and FLOPs per token, in closed form.

Chapter M2 section 2.6.  The formulas are general enough to reproduce the
published size of GPT-2 (biases, learned positions, GELU feed-forward,
LayerNorm) exactly, and minigpt's own size exactly.  Both checks are tests.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Arch:
    """Everything the count depends on.  Defaults describe minigpt."""
    vocab: int
    d_model: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    d_ff: int
    ffn: str = "swiglu"        # "swiglu": 3 matrices; "gelu": 2 matrices
    bias: bool = False         # biases on every linear layer
    norm: str = "rms"          # "rms": d params per norm; "layernorm": 2d
    learned_positions: int = 0 # rows in a learned position table (0 = none, e.g. rotary)
    tied: bool = True          # output head shares the embedding matrix

    @property
    def d_head(self) -> int:
        return self.d_model // self.n_heads


def _lin(n_in: int, n_out: int, bias: bool) -> int:
    return n_in * n_out + (n_out if bias else 0)


def _norm(d: int, kind: str) -> int:
    return d if kind == "rms" else 2 * d


def params_attention(a: Arch) -> int:
    """W_q, W_k, W_v, W_o for one layer."""
    d, dh, h, g = a.d_model, a.d_head, a.n_heads, a.n_kv_heads
    return (_lin(d, h * dh, a.bias) + _lin(d, g * dh, a.bias)
            + _lin(d, g * dh, a.bias) + _lin(h * dh, d, a.bias))


def params_ffn(a: Arch) -> int:
    """Feed-forward matrices for one layer."""
    d, f = a.d_model, a.d_ff
    if a.ffn == "swiglu":
        return _lin(d, f, a.bias) * 2 + _lin(f, d, a.bias)
    return _lin(d, f, a.bias) + _lin(f, d, a.bias)


def params_block(a: Arch) -> int:
    return params_attention(a) + params_ffn(a) + 2 * _norm(a.d_model, a.norm)


def params_total(a: Arch) -> dict[str, int]:
    """Returns every component and the total.  'non_embedding' is the number
    that scaling laws (M3) and FLOP estimates use."""
    emb = a.vocab * a.d_model
    pos = a.learned_positions * a.d_model
    blocks = a.n_layers * params_block(a)
    final_norm = _norm(a.d_model, a.norm)
    head = 0 if a.tied else a.vocab * a.d_model
    total = emb + pos + blocks + final_norm + head
    return dict(embedding=emb, positions=pos, blocks=blocks, final_norm=final_norm,
                head=head, total=total, non_embedding=total - emb - pos)


def flops_per_token(a: Arch, context: int) -> dict[str, float]:
    """Forward FLOPs for one token at position `context` (i.e. attending over
    `context` keys), and training FLOPs = 3x forward (backward costs about 2x).
    Convention: one multiply-add = 2 FLOPs.  Embedding lookup is a copy, not a
    multiply, so it costs nothing; the output head is a real matmul."""
    p = params_total(a)
    # every weight matrix is used once per token: 2 FLOPs per weight
    linear = 2 * (p["blocks"] - 2 * a.n_layers * _norm(a.d_model, a.norm))   # norms are not matmuls
    head = 2 * a.vocab * a.d_model
    # attention scores q.k over `context` keys, then weights.v: 2 matmuls of (context x d_head) per head
    attn_scores = a.n_layers * 4 * context * a.n_heads * a.d_head
    forward = linear + head + attn_scores
    return dict(linear=linear, head=head, attention_scores=attn_scores,
                forward=forward, training=3 * forward)


def describe(a: Arch, context: int) -> str:
    p, f = params_total(a), flops_per_token(a, context)
    lines = [f"parameters: {p['total']:,} total, {p['non_embedding']:,} non-embedding",
             f"  embedding {p['embedding']:,} | positions {p['positions']:,} | "
             f"blocks {p['blocks']:,} ({a.n_layers} x {params_block(a):,}) | head {p['head']:,}",
             f"FLOPs/token at context {context}: forward {f['forward']:,.0f}, training {f['training']:,.0f}",
             f"  linear {f['linear']:,.0f} | head {f['head']:,.0f} | attention scores {f['attention_scores']:,.0f}"]
    return "\n".join(lines)


def arch_from_config(cfg) -> Arch:
    """Build an Arch from a minigpt Config (model.py)."""
    return Arch(vocab=cfg.vocab_size, d_model=cfg.d_model, n_layers=cfg.n_layers,
                n_heads=cfg.n_heads, n_kv_heads=cfg.n_kv_heads, d_ff=cfg.d_ff,
                ffn="swiglu", bias=False, norm="rms", learned_positions=0, tied=cfg.tie_embeddings)


GPT2_SMALL = Arch(vocab=50257, d_model=768, n_layers=12, n_heads=12, n_kv_heads=12, d_ff=3072,
                  ffn="gelu", bias=True, norm="layernorm", learned_positions=1024, tied=True)

if __name__ == "__main__":
    import sys
    from model import CONFIGS
    name = sys.argv[1] if len(sys.argv) > 1 else "ref20m"
    cfg = CONFIGS[name]
    print(f"[{name}]")
    print(describe(arch_from_config(cfg), cfg.context))
    print("[gpt2-small]")
    print(describe(GPT2_SMALL, 1024))
