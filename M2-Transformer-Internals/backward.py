"""minigpt/backward.py — the backward pass, written out by hand.

Chapter M2 §10 and the backward-pass companion doc (`backward-pass.md`).
`train.py --backward manual` (the default) calls `loss_and_grads` instead of
`loss.backward()`.  PyTorch is used here only as an array library: everything runs
under `torch.no_grad()`, so autograd computes nothing.  `tests/test_backward.py`
checks every weight's correction against autograd.

How to read this file.  The forward functions repeat `model.py`'s computation step
by step and keep what the backward pass will need ("saved").  Each backward
function is one step of the backward doc, run last step first: it receives the
correction for its output, returns the correction for its input, and adds the
correction for any weight it owns to that weight's `.grad`.  Step numbers in the
comments are the forward doc's.

Notation.  For a tensor M, `dM` is its correction, the doc's M-bar = dLoss/dM.
`nn.Linear` stores its weight transposed: it computes y = x @ W.T with W of shape
(out, in), so the doc's W_Q is `attn.wq.weight.T` here.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from model import MiniGPT, apply_rope


def _add_grad(p: torch.nn.Parameter, g: torch.Tensor) -> None:
    """Add a correction to p.grad, as loss.backward() does.  W_E receives two
    (output head, then embedding lookup) and they add."""
    if p.grad is None:
        p.grad = g
    else:
        p.grad += g


# --------------------------------------------------------------------------- #
# Building blocks, each a forward and its backward                             #
# --------------------------------------------------------------------------- #
def linear_forward(x, lin):
    """y = x W^T.  Steps 2, 3, 4, 11, 14, 15, 17, 21."""
    return x @ lin.weight.T


def linear_backward(dy, x, lin):
    """Weight correction: the saved input times the received correction, summed
    over every token of every text.  Input correction: dy times the weight."""
    _add_grad(lin.weight, dy.reshape(-1, dy.shape[-1]).T @ x.reshape(-1, x.shape[-1]))
    return dy @ lin.weight


def rmsnorm_forward(x, norm):
    """Steps 1, 13, 20: u = x / rms(x), output u * gamma."""
    inv = x.pow(2).mean(dim=-1, keepdim=True).add(norm.eps).rsqrt()   # 1 / rms, one per row
    u = x * inv
    return u * norm.weight, (u, inv)


def rmsnorm_backward(dy, norm, saved):
    """gamma correction: sum over tokens of dy * u.  Input correction:
    dx = (1/rms) * (du - u * mean(du * u)), with du = dy * gamma.  Not an inverse
    of the rescaling: the subtracted term removes the part of the correction that
    only asks for a longer or shorter row, which normalising would undo anyway."""
    u, inv = saved
    _add_grad(norm.weight, (dy * u).reshape(-1, u.shape[-1]).sum(0))
    du = dy * norm.weight
    return inv * (du - u * (du * u).mean(dim=-1, keepdim=True))


# --------------------------------------------------------------------------- #
# Attention: steps 2–11                                                        #
# --------------------------------------------------------------------------- #
def attention_forward(h, attn, cos, sin):
    cfg = attn.cfg
    B, T, _ = h.shape
    nh, g, dh = cfg.n_heads, cfg.n_kv_heads, cfg.d_head
    q = linear_forward(h, attn.wq).view(B, T, nh, dh).transpose(1, 2)    # steps 2, 5
    k = linear_forward(h, attn.wk).view(B, T, g, dh).transpose(1, 2)     # steps 3, 5
    v = linear_forward(h, attn.wv).view(B, T, g, dh).transpose(1, 2)     # steps 4, 5
    if cfg.use_rope:                                                     # step 6
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
    r = nh // g                                                          # query heads per kv head
    kr = k.repeat_interleave(r, dim=1) if r > 1 else k
    vr = v.repeat_interleave(r, dim=1) if r > 1 else v
    s = (q @ kr.transpose(-2, -1)) / math.sqrt(dh)                       # step 7
    if cfg.causal:                                                       # step 8: mask, then softmax
        allowed = torch.ones(T, T, dtype=torch.bool, device=h.device).tril()
        s = s.masked_fill(~allowed, float("-inf"))
    a = s.softmax(dim=-1)
    o = (a @ vr).transpose(1, 2).reshape(B, T, nh * dh)                  # steps 9, 10
    y = linear_forward(o, attn.wo)                                       # step 11
    return y, dict(h=h, q=q, kr=kr, vr=vr, a=a, o=o)


def attention_backward(dy, attn, cos, sin, sv):
    cfg = attn.cfg
    B, T, _ = dy.shape
    nh, g, dh = cfg.n_heads, cfg.n_kv_heads, cfg.d_head
    r = nh // g
    q, kr, vr, a = sv["q"], sv["kr"], sv["vr"], sv["a"]

    do = linear_backward(dy, sv["o"], attn.wo)                           # step 11: corrects W_O
    do = do.view(B, T, nh, dh).transpose(1, 2)                           # step 10: cut back into heads

    da = do @ vr.transpose(-2, -1)                                       # step 9: corrections for the shares
    dvr = a.transpose(-2, -1) @ do                                       #         and for the values

    ds = a * (da - (a * da).sum(dim=-1, keepdim=True))                   # step 8: softmax backward;
                                                                         #   hidden entries have a = 0, so ds = 0
    dq = (ds @ kr) / math.sqrt(dh)                                       # step 7: queries and keys
    dkr = (ds.transpose(-2, -1) @ q) / math.sqrt(dh)

    if r > 1:                                                            # grouped-query: each kv head served r
        dk = dkr.view(B, g, r, T, dh).sum(dim=2)                         #   query heads, so its corrections add
        dv = dvr.view(B, g, r, T, dh).sum(dim=2)
    else:
        dk, dv = dkr, dvr

    if cfg.use_rope:                                                     # step 6: rotate back (angle -> -angle)
        dq, dk = apply_rope(dq, cos, -sin), apply_rope(dk, cos, -sin)

    dq = dq.transpose(1, 2).reshape(B, T, nh * dh)                       # step 5: join the heads again
    dk = dk.transpose(1, 2).reshape(B, T, g * dh)
    dv = dv.transpose(1, 2).reshape(B, T, g * dh)

    dh_ = linear_backward(dv, sv["h"], attn.wv)                          # step 4: corrects W_V
    dh_ = dh_ + linear_backward(dk, sv["h"], attn.wk)                    # step 3: corrects W_K
    dh_ = dh_ + linear_backward(dq, sv["h"], attn.wq)                    # step 2: corrects W_Q
    return dh_                                                           # the three corrections for X-hat, summed


# --------------------------------------------------------------------------- #
# Feed-forward: steps 14–17                                                     #
# --------------------------------------------------------------------------- #
def ffn_forward(h, ffn):
    G = linear_forward(h, ffn.w_gate)                                    # step 14
    U = linear_forward(h, ffn.w_up)                                      # step 15
    sg = torch.sigmoid(G)
    act = G * sg                                                         # silu(G)
    H = act * U                                                          # step 16
    Fo = linear_forward(H, ffn.w_down)                                   # step 17
    return Fo, dict(h=h, G=G, U=U, sg=sg, act=act, H=H)


def ffn_backward(dF, ffn, sv):
    dH = linear_backward(dF, sv["H"], ffn.w_down)                        # step 17: corrects W_down
    G, U, sg, act = sv["G"], sv["U"], sv["sg"], sv["act"]
    dU = dH * act                                                        # step 16: split between up and gate;
    dG = dH * U * (sg * (1 + G * (1 - sg)))                              #   silu'(G) = sig(G)(1 + G(1 - sig(G)))
    dh_ = linear_backward(dU, sv["h"], ffn.w_up)                         # step 15: corrects W_up
    dh_ = dh_ + linear_backward(dG, sv["h"], ffn.w_gate)                 # step 14: corrects W_gate
    return dh_                                                           # the two corrections for X-hat', summed


# --------------------------------------------------------------------------- #
# One block: steps 1–18                                                         #
# --------------------------------------------------------------------------- #
def block_forward(x, blk, cos, sin):
    if blk.cfg.norm_placement == "pre":
        h1, n1 = rmsnorm_forward(x, blk.norm1)                           # step 1
        y, sa = attention_forward(h1, blk.attn, cos, sin)                # steps 2–11
        x1 = x + y                                                       # step 12
        h2, n2 = rmsnorm_forward(x1, blk.norm2)                          # step 13
        Fo, sf = ffn_forward(h2, blk.ffn)                                # steps 14–17
        x2 = x1 + Fo                                                     # step 18
    else:                                                                # post-norm: normalise the sums
        y, sa = attention_forward(x, blk.attn, cos, sin)
        x1, n1 = rmsnorm_forward(x + y, blk.norm1)
        Fo, sf = ffn_forward(x1, blk.ffn)
        x2, n2 = rmsnorm_forward(x1 + Fo, blk.norm2)
    return x2, (n1, sa, n2, sf)


def block_backward(dx2, blk, cos, sin, saved):
    n1, sa, n2, sf = saved
    if blk.cfg.norm_placement == "pre":
        # step 18: an addition copies the correction to both inputs, unchanged
        dh2 = ffn_backward(dx2, blk.ffn, sf)                             # steps 17–14
        dx1 = dx2 + rmsnorm_backward(dh2, blk.norm2, n2)                 # step 13, plus the skip copy
        # step 12: copy again
        dh1 = attention_backward(dx1, blk.attn, cos, sin, sa)            # steps 11–2
        return dx1 + rmsnorm_backward(dh1, blk.norm1, n1)                # step 1, plus the skip copy
    ds2 = rmsnorm_backward(dx2, blk.norm2, n2)                           # post-norm: back through the
    dx1 = ds2 + ffn_backward(ds2, blk.ffn, sf)                           #   normalisation first, then the
    ds1 = rmsnorm_backward(dx1, blk.norm1, n1)                           #   sum's two inputs
    return ds1 + attention_backward(ds1, blk.attn, cos, sin, sa)


# --------------------------------------------------------------------------- #
# The whole model                                                               #
# --------------------------------------------------------------------------- #
def forward_with_saves(model: MiniGPT, idx: torch.Tensor, targets: torch.Tensor):
    """The training forward pass of `MiniGPT.forward` (no cache), keeping every
    activation the backward pass needs.  Returns (loss, saved)."""
    B, T = idx.shape
    assert T <= model.cfg.context, "sequence longer than context"
    cos, sin = model.cos[:T], model.sin[:T]
    x = model.tok_emb.weight[idx]                                        # step 0.3: lookup
    block_saves = []
    for blk in model.blocks:                                             # step 19: block 1 to L
        x, sv = block_forward(x, blk, cos, sin)
        block_saves.append(sv)
    xf, nf = rmsnorm_forward(x, model.norm_f)                            # step 20
    logits = linear_forward(xf, model.lm_head)                           # step 21 (tied: this is W_E)
    logp = logits.log_softmax(dim=-1)                                    # step 23, as log-probabilities
    loss = -logp.gather(-1, targets.unsqueeze(-1)).mean()                # loss: mean of -ln P(true token)
    return loss, dict(idx=idx, targets=targets, cos=cos, sin=sin,
                      block_saves=block_saves, xf=xf, nf=nf, logp=logp)


def backward_manual(model: MiniGPT, saved: dict) -> None:
    """The backward pass, last step first.  Adds every weight's correction to its .grad."""
    idx, targets = saved["idx"], saved["targets"]
    N = idx.numel()                                                      # positions graded: B * T
    V = saved["logp"].shape[-1]

    # step 23 and the loss: dZ = (P - Y) / N, the only place the true tokens enter
    dZ = (saved["logp"].exp() - F.one_hot(targets, V).to(saved["logp"].dtype)) / N

    dxf = linear_backward(dZ, saved["xf"], model.lm_head)               # step 21: W_E's head correction
    dx = rmsnorm_backward(dxf, model.norm_f, saved["nf"])                # step 20: corrects gamma_f

    for blk, sv in zip(reversed(model.blocks), reversed(saved["block_saves"])):
        dx = block_backward(dx, blk, saved["cos"], saved["sin"], sv)     # step 19: block L down to 1

    W = model.tok_emb.weight                                             # step 0.3: copying a row becomes
    dW = torch.zeros_like(W)                                             #   adding into it; a token used
    dW.index_add_(0, idx.reshape(-1), dx.reshape(-1, W.shape[1]))        #   twice gets both corrections
    _add_grad(W, dW)                                                     # tied: adds to the head's part


@torch.no_grad()
def loss_and_grads(model: MiniGPT, idx: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """What `train.py` calls in place of `model(x, y)` then `loss.backward()`:
    the forward pass, then the hand-written backward pass.  Returns the loss;
    every parameter's correction is in its `.grad` afterwards."""
    loss, saved = forward_with_saves(model, idx, targets)
    backward_manual(model, saved)
    return loss
