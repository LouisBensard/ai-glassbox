"""minigpt/serve/forward.py — one forward pass over a ragged batch (M5 build Stage 2; chapter step 19).

M2's MiniGPT.forward takes a rectangular batch whose rows all start at the same
position (one cache offset for every row), so it can only batch requests that
started together.  Continuous batching (step 19) needs a pass over rows that
are at different positions and are processing different numbers of tokens: a
request decoding its 40th token next to one prefilling its 128-token prompt next
to one on its second prefill chunk.  forward_step is that pass, written against
the unchanged MiniGPT weights:

  - every row's new tokens are stacked into one flat (T_k, d) matrix, and every
    weight matrix (the q/k/v/o projections, the feed-forward block, the head) is
    applied to all of them at once — selective batching: the weight operations do
    not care which request a token belongs to;
  - each token's rotary angles come from ITS OWN position (per-row positions),
    gathered from the model's cos/sin tables, not from one shared offset;
  - attention is done per request over that request's own keys and values: all
    single-token (decode) rows together, padded to the longest and masked, and each
    multi-token (prefill) row on its own with the causal mask.

The cache is any object with this interface (Stage 3's PagedKVCache has it too):

  length(seq_id) -> int                 positions stored so far
  append_slots(seq_id, n) -> list[int]  reserve storage for the next n positions and
                                        return their flat slot ids (advances length)
  slot_table(seq_ids) -> (LongTensor (B, S_max), list[int])
                                        flat slot ids of every stored position of each
                                        sequence, padded to the longest; and the lengths
  gather(layer, table) -> (K, V)        the keys and values at those slots, copied into
                                        one contiguous buffer each: (n_kv_heads, B, S_max, d_head)
  k[layer], v[layer]                    tensors (n_kv_heads, n_slots, d_head)
  free(seq_id)

so the attention code only ever writes keys to slots and gathers keys from slots.
Slot ids and lengths are kept on the host as Python ints and sent to the device
once per pass, so the number of operations a pass launches does not grow with the
number of rows (step 7's third term).
How slots are assigned is the cache's business: ContiguousKVCache below gives every
sequence a region of `context` slots (step 12's reserve-the-maximum layout); the
paged cache of step 13 hands out 16-slot blocks on demand.

The equivalence check: `python serve/forward.py --ckpt <checkpoint>` runs a ragged
batch (prefill, then decode, with rows joining mid-way) and compares every logit
with model.forward on each row's full sequence.  tests/test_forward.py is the gate.
"""
from __future__ import annotations

import argparse
import copy
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root
from model import apply_rope  # noqa: E402


# ------------------------------------------------------------------ the cache
def gather_slots(pool: torch.Tensor, table: torch.Tensor, scratch: dict | None = None, name: str = "") -> torch.Tensor:
    """pool (g, n_slots, d_head), table (B, S) slot ids -> (g, B, S, d_head), one
    contiguous copy.  Keeping the kv heads outermost makes the copy land in exactly
    the layout the attention products read, so no further copy is needed.  With a
    scratch dict the copy goes into a buffer kept from pass to pass (a fixed
    workspace, step 11) instead of fresh memory each time."""
    g, _, dh = pool.shape
    B, S = table.shape
    idx = table.reshape(-1)
    if scratch is None:
        return pool.index_select(1, idx).view(g, B, S, dh)
    n = g * B * S * dh
    buf = scratch.get(name)
    if buf is None or buf.numel() < n or buf.dtype != pool.dtype:
        buf = scratch[name] = torch.empty(n, device=pool.device, dtype=pool.dtype)
    out = buf[:n].view(g, B * S, dh)
    torch.index_select(pool, 1, idx, out=out)
    return out.view(g, B, S, dh)


class ContiguousKVCache:
    """Step 12's layout: each sequence reserves `context` slots the moment it
    starts, whether it uses them or not.  Correct, simple, and wasteful; Stage 3
    measures the waste and replaces it with blocks.  Storage for all layers is one
    pool per layer of max_seqs * context slots; sequence s in region r keeps
    position p at slot r * context + p."""

    def __init__(self, cfg, max_seqs: int, device=None, dtype=torch.float32):
        self.context, self.max_seqs = cfg.context, max_seqs
        shape = (cfg.n_kv_heads, max_seqs * cfg.context, cfg.d_head)      # kv heads outermost: see gather
        self.k = [torch.zeros(shape, device=device, dtype=dtype) for _ in range(cfg.n_layers)]
        self.v = [torch.zeros(shape, device=device, dtype=dtype) for _ in range(cfg.n_layers)]
        self.device = device
        self.free_regions = list(range(max_seqs - 1, -1, -1))   # a stack: pop() hands out region 0 first
        self.region: dict = {}
        self.lengths: dict = {}
        self.scratch: dict = {}                                 # gather buffers, reused every pass

    def length(self, seq_id) -> int:
        return self.lengths.get(seq_id, 0)

    def append_slots(self, seq_id, n: int) -> list[int]:
        if seq_id not in self.region:
            assert self.free_regions, "no free region: every sequence slot is taken"
            self.region[seq_id], self.lengths[seq_id] = self.free_regions.pop(), 0
        L = self.lengths[seq_id]
        assert L + n <= self.context, f"sequence {seq_id} would exceed the context ({L} + {n} > {self.context})"
        self.lengths[seq_id] = L + n
        base = self.region[seq_id] * self.context
        return list(range(base + L, base + L + n))

    def slot_table(self, seq_ids) -> tuple[torch.Tensor, list[int]]:
        lens = [self.lengths[s] for s in seq_ids]          # host-side: no wait on the accelerator
        base = torch.tensor([self.region[s] * self.context for s in seq_ids], device=self.device)
        table = base[:, None] + torch.arange(max(lens), device=self.device)[None, :]
        return table, lens

    def gather(self, layer: int, table: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return (gather_slots(self.k[layer], table, self.scratch, "k"),
                gather_slots(self.v[layer], table, self.scratch, "v"))

    def free(self, seq_id) -> None:
        self.free_regions.append(self.region.pop(seq_id))
        self.lengths.pop(seq_id)

    def n_bytes_reserved(self) -> int:
        """Bytes set aside for live sequences: whole regions, used or not."""
        per_slot = 2 * len(self.k) * self.k[0].shape[0] * self.k[0].shape[2] * self.k[0].element_size()
        return len(self.region) * self.context * per_slot


# --------------------------------------------------------------- the pass
def _ragged_attention(attn, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, cache, layer: int,
                      new_slots: torch.Tensor, plan: dict) -> torch.Tensor:
    """One attention sub-block over the flat (T_k, d) batch.  Writes this pass's
    keys and values to their slots, then attends per request (step 19).

    Grouped-query attention without repeating keys: the rep = h/g query heads that
    share one key-value head are scored against it together, as one small matrix
    product per (kv head, request), so the gathered keys are read once and never
    copied h/g times.  Query head j*rep + r uses kv head j, as in model.Attention."""
    cfg = attn.cfg
    T = h.shape[0]
    H, g, dh = cfg.n_heads, cfg.n_kv_heads, cfg.d_head
    rep = H // g
    q = attn.wq(h).view(T, H, dh)                         # all rows' tokens through the weights at once
    k = attn.wk(h).view(T, g, dh)
    v = attn.wv(h).view(T, g, dh)
    if cfg.use_rope:                                      # per-token angles: cos/sin were gathered by position
        q = apply_rope(q.transpose(0, 1)[None], cos, sin)[0].transpose(0, 1)
        k = apply_rope(k.transpose(0, 1)[None], cos, sin)[0].transpose(0, 1)
    cache.k[layer].index_copy_(1, new_slots, k.transpose(0, 1))    # write first: a prefill row attends to
    cache.v[layer].index_copy_(1, new_slots, v.transpose(0, 1))    # its own new keys
    scale = 1.0 / math.sqrt(dh)

    if plan["dec_idx"] is not None:                       # single-token rows: one padded, masked attention
        idx, table, valid = plan["dec_idx"], plan["dec_table"], plan["dec_valid"]
        D, S = table.shape
        Kd, Vd = cache.gather(layer, table)               # (g, D, S, dh): each row's own keys, gathered
        qd = q if plan["all_decode"] else q[idx]          # (D, H, dh)
        qd = qd.view(D, g, rep, dh).transpose(0, 1).reshape(g * D, rep, dh)
        s = torch.bmm(qd, Kd.reshape(g * D, S, dh).transpose(1, 2)) * scale          # (g*D, rep, S)
        s = s.view(g, D, rep, S).masked_fill(~valid[None, :, None, :], float("-inf"))  # padding past each length
        od = torch.bmm(s.softmax(dim=-1).view(g * D, rep, S), Vd.reshape(g * D, S, dh))  # (g*D, rep, dh)
        od = od.view(g, D, rep, dh).transpose(0, 1).reshape(D, H * dh)
        if plan["all_decode"]:                            # a pure decode pass: rows are the tokens, in order
            return attn.wo(od)
        out = torch.empty(T, H * dh, device=h.device, dtype=h.dtype)
        out[idx] = od
    else:
        out = None if plan["single_multi"] else torch.empty(T, H * dh, device=h.device, dtype=h.dtype)

    for a, b, table, blocked in plan["multi"]:            # multi-token rows: M2's causal attention, per row
        n, S = b - a, table.shape[0]
        Kr, Vr = cache.gather(layer, table[None, :])      # (g, 1, S, dh)
        qr = q[a:b].view(n, g, rep, dh).permute(1, 2, 0, 3).reshape(g, rep * n, dh)
        s = torch.bmm(qr, Kr.reshape(g, S, dh).transpose(1, 2)) * scale                # (g, rep*n, S)
        s = s.view(g, rep, n, S).masked_fill(blocked, float("-inf"))                     # query i sees keys <= S-n+i
        o = torch.bmm(s.softmax(dim=-1).view(g, rep * n, S), Vr.reshape(g, S, dh))      # (g, rep*n, dh)
        o = o.view(g, rep, n, dh).permute(2, 0, 1, 3).reshape(n, H * dh)
        if plan["single_multi"]:                          # the pass is this one row: no assembly needed
            return attn.wo(o)
        out[a:b] = o
    return attn.wo(out)


@torch.no_grad()
def forward_step(model, cache, rows: list[tuple], all_logits: bool = False):
    """One forward pass over a ragged batch.

    rows: [(seq_id, [token ids to process this pass]), ...] — a decode row has one
          token; a prefill row has its prompt (or one chunk of it, step 20).
    Returns logits for each row's LAST new token as a (B, V) tensor, or with
    all_logits=True a list of (n_r, V) tensors, one per row (speculative decoding
    verifies several positions per row, step 27).

    Shapes inside: T_k = total new tokens; x (T_k, d); positions (T_k,).
    """
    cfg = model.cfg
    assert cfg.causal, "serving with a cache assumes a causal model"
    dev = model.tok_emb.weight.device
    starts = [cache.length(s) for s, _ in rows]
    for (s, toks), L in zip(rows, starts):
        assert len(toks) >= 1 and L + len(toks) <= cfg.context, f"row {s}: {L} + {len(toks)} > context"
    # host-side bookkeeping, then one transfer each: slots, token ids, positions
    new_slots = torch.tensor([sl for s, t in rows for sl in cache.append_slots(s, len(t))], device=dev)  # (T_k,)
    ids = torch.tensor([t for _, toks in rows for t in toks], device=dev)                                # (T_k,)
    pos = torch.tensor([p for (_, t), L in zip(rows, starts) for p in range(L, L + len(t))], device=dev)

    # the attention plan, shared by every layer: which tokens decode, which rows prefill
    offsets, o = [], 0
    for _, toks in rows:
        offsets.append((o, o + len(toks))); o += len(toks)
    dec = [i for i, (_, t) in enumerate(rows) if len(t) == 1]
    plan = dict(dec_idx=None, multi=[], all_decode=len(dec) == len(rows))
    if dec:
        table, lens = cache.slot_table([rows[i][0] for i in dec])
        lens_t = torch.tensor(lens, device=dev)
        plan.update(dec_idx=torch.tensor([offsets[i][0] for i in dec], device=dev), dec_table=table,
                    dec_valid=torch.arange(table.shape[1], device=dev)[None, :] < lens_t[:, None])
    for i, (s, t) in enumerate(rows):
        if len(t) > 1:
            table, _ = cache.slot_table([s])                # one row: no padding, S = its length
            S, n = table.shape[1], len(t)                   # the causal mask, built once for every layer
            blocked = ~torch.ones(n, S, dtype=torch.bool, device=dev).tril(diagonal=S - n)
            plan["multi"].append((*offsets[i], table[0], blocked))
    plan["single_multi"] = len(rows) == 1 and len(plan["multi"]) == 1

    x = model.tok_emb(ids)                                # (T_k, d)
    cos, sin = model.cos[pos], model.sin[pos]             # (T_k, d_head/2): each token at its own position
    for layer, blk in enumerate(model.blocks):
        if cfg.norm_placement == "pre":                   # the same two sub-blocks as model.Block.forward
            x = x + _ragged_attention(blk.attn, blk.norm1(x), cos, sin, cache, layer, new_slots, plan)
            x = x + blk.ffn(blk.norm2(x))
        else:
            x = blk.norm1(x + _ragged_attention(blk.attn, x, cos, sin, cache, layer, new_slots, plan))
            x = blk.norm2(x + blk.ffn(x))
    if all_logits:
        logits = model.lm_head(model.norm_f(x))           # (T_k, V)
        return [logits[a:b] for a, b in offsets]
    last = torch.tensor([b - 1 for _, b in offsets], device=dev)
    return model.lm_head(model.norm_f(x[last]))           # (B, V): the head only where a token is sampled


# ------------------------------------------------------------ the check
def check_against_model(model, rows_tokens: list[list[int]], decode_steps: int = 6, join_at: int = 2,
                        verbose: bool = True) -> float:
    """Run a ragged schedule through forward_step and compare every logit with
    model.forward on the row's full sequence.  The first row is held back and
    joins at decode step `join_at` (continuous batching), so the last passes mix
    one prefill row with decode rows.  Greedy tokens are fed back.  Returns the
    largest absolute logit difference seen."""
    cfg = model.cfg
    dev = model.tok_emb.weight.device
    cache = ContiguousKVCache(cfg, max_seqs=len(rows_tokens), device=dev, dtype=model.tok_emb.weight.dtype)
    seqs = {i: list(t) for i, t in enumerate(rows_tokens)}
    worst = 0.0

    def ref_logits(i, n_last):
        full, _ = model(torch.tensor([seqs[i]], device=dev))
        return full[0, -n_last:]

    active = list(range(1, len(seqs)))                    # row 0 joins later
    pending = {i: seqs[i] for i in seqs}                  # tokens not yet in the cache
    for step in range(decode_steps + 1):
        if step == join_at:
            active = [0] + active
        rows = [(i, pending[i]) for i in active]
        outs = forward_step(model, cache, rows, all_logits=True)
        for (i, toks), lg in zip(rows, outs):
            d = (lg - ref_logits(i, len(toks))).abs().max().item()
            worst = max(worst, d)
            if verbose:
                start = cache.length(i) - len(toks)
                kind = "prefill" if start == 0 else "decode" if len(toks) == 1 else "chunk"
                path = "single-token path" if len(toks) == 1 else "multi-token path"
                print(f"  pass {step}: row {i} {kind:7s} positions {start:3d}..{cache.length(i) - 1:3d} ({path})  "
                      f"logits {tuple(lg.shape)}  max|diff| {d:.2e}")
            nxt = int(lg[-1].argmax())
            seqs[i].append(nxt)
            pending[i] = [nxt]
    return worst


def main() -> None:
    from posttrain.common import load_checkpoint, pick_device
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--lengths", default="40,7,23,1", help="prompt lengths of the rows (first row joins late)")
    ap.add_argument("--decode-steps", type=int, default=6)
    ap.add_argument("--time-batch", type=int, default=32, help="decode rows in the timed pass")
    a = ap.parse_args()
    # Exactness is an algebraic property, so it is checked on the CPU in float64:
    # rounding is then ~1e-13 and any difference above 1e-5 is a bug, at any model
    # size.  The float32 difference is printed as well; it is rounding, and it grows
    # with depth and with the size of the logits.  The timed pass runs in float32 on
    # the auto device (cuda -> mps -> cpu).
    model, meta = load_checkpoint(a.ckpt, torch.device("cpu"))
    cfg = model.cfg
    torch.manual_seed(0)
    lengths = [min(int(x), cfg.context - a.decode_steps - 1) for x in a.lengths.split(",")]
    rows = [torch.randint(0, cfg.vocab_size - 1, (n,)).tolist() for n in lengths]
    print(f"{a.ckpt}: {meta.get('config_name')} d={cfg.d_model} L={cfg.n_layers} h={cfg.n_heads} g={cfg.n_kv_heads} "
          f"context {cfg.context}; rows with prompt lengths {lengths}")
    worst = check_against_model(copy.deepcopy(model).double(), [list(r) for r in rows], decode_steps=a.decode_steps)
    print(f"gate (float64: every logit within 1e-5 of model.forward): max|diff| = {worst:.2e} -> "
          f"{'PASS' if worst < 1e-5 else 'FAIL'}")
    w32 = check_against_model(model, [list(r) for r in rows], decode_steps=a.decode_steps, verbose=False)
    top = model(torch.tensor([rows[0]]))[0].abs().max().item()
    print(f"float32, same schedule: max|diff| = {w32:.2e} (largest |logit| ~{top:.1f}; rounding, not a bug)")

    dev = pick_device()
    model = model.to(dev)
    B = a.time_batch
    cache = ContiguousKVCache(cfg, max_seqs=B, device=dev)
    S0 = min(64, cfg.context // 2)
    forward_step(model, cache, [(i, torch.randint(0, cfg.vocab_size - 1, (S0,)).tolist()) for i in range(B)])
    from bench.ceilings import sync
    def one():
        forward_step(model, cache, [(i, [1]) for i in range(B)])
    one(); sync(dev)
    n = min(10, cfg.context - S0 - 2)
    t0 = time.perf_counter()
    for _ in range(n):
        one()
    sync(dev)
    dt = (time.perf_counter() - t0) / n
    print(f"timed on {dev.type}: one decode pass over {B} rows at ~{S0} positions: {dt * 1e3:.2f} ms "
          f"({B / dt:,.0f} tokens/s); Stage 5 explains this number")


if __name__ == "__main__":
    main()
