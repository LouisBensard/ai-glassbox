"""minigpt/serve/paged_cache.py — the paged key/value cache (M5 build Stage 3; chapter steps 9–13).

M2's KVCache, and Stage 2's ContiguousKVCache, give every sequence one unbroken
run of slots sized for the longest sequence it could become.  Step 12 measures
what that wastes; step 13 replaces it with this file:

  BlockAllocator   the free list and the reference counts: fixed-size blocks are
                   handed out when a sequence needs one and come back when no
                   sequence points at them any more
  PagedKVCache     the storage (one pool of n_blocks * block_size slots per layer,
                   for keys and for values), one block table per sequence, and
                   the cache interface forward_step uses (serve/forward.py):
                   length, append_slots, slot_table, gather, free — plus truncate
                   (speculative decoding's rollback, Stage 7), fork
                   (share every block of a sequence), adopt (start a sequence on
                   blocks another holds; Stage 6's prefix cache) and copy-on-write
                   when a sequence writes into a block it shares
  fragmentation_report
                   replays a trace's requests through four layouts with the same
                   memory and prints what each holds: step 12's measurement

Position p of a sequence lives at slot  table[p // block_size] * block_size + p % block_size.
The build gathers a request's keys into one contiguous buffer before attention
(gather); a real PagedAttention kernel reads them in place.  `python
serve/paged_cache.py` times that extra copy.

Usage:
  python serve/paged_cache.py --config s110m --trace traces/trace_500.jsonl
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from collections import deque

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root
from serve.forward import gather_slots  # noqa: E402


# ---------------------------------------------------------------- the blocks
class BlockAllocator:
    """Free list and reference counts (step 13).  allocate() pops a block off the
    free list with count 1; incref/decref change the count; a block whose count
    reaches 0 goes back on the free list."""

    def __init__(self, n_blocks: int):
        self.n_blocks = n_blocks
        self.free = list(range(n_blocks - 1, -1, -1))     # a stack: block 0 is handed out first
        self.ref = [0] * n_blocks

    @property
    def n_free(self) -> int:
        return len(self.free)

    def allocate(self) -> int:
        if not self.free:
            raise MemoryError("no free block: the scheduler should have preempted (step 21)")
        b = self.free.pop()
        self.ref[b] = 1
        return b

    def incref(self, b: int) -> None:
        assert self.ref[b] > 0, f"block {b} is free; it cannot be shared"
        self.ref[b] += 1

    def decref(self, b: int) -> None:
        assert self.ref[b] > 0, f"block {b} is already free"
        self.ref[b] -= 1
        if self.ref[b] == 0:
            self.free.append(b)


# ----------------------------------------------------------------- the cache
class PagedKVCache:
    """Block tables over one pool of slots per layer.  Implements the cache
    interface of serve/forward.py, so forward_step runs on it unchanged."""

    def __init__(self, cfg, n_blocks: int, block_size: int = 16, device=None, dtype=torch.float32):
        self.cfg, self.block_size, self.device = cfg, block_size, device
        shape = (cfg.n_kv_heads, n_blocks * block_size, cfg.d_head)        # the layout gather_slots reads
        self.k = [torch.zeros(shape, device=device, dtype=dtype) for _ in range(cfg.n_layers)]
        self.v = [torch.zeros(shape, device=device, dtype=dtype) for _ in range(cfg.n_layers)]
        self.alloc = BlockAllocator(n_blocks)
        self.tables: dict = {}                            # seq_id -> [physical block, ...] for positions 0, b, 2b, ...
        self.lengths: dict = {}
        self.cow_copies = 0
        self.scratch: dict = {}                           # gather buffers, reused every pass (step 11's workspace)

    @classmethod
    def from_budget(cls, cfg, cache_budget_bytes: float, block_size: int = 16, device=None,
                    dtype=torch.float32) -> "PagedKVCache":
        """Steps 9–11: as many blocks as fit in the cache budget (usable memory minus
        weights minus the workspace allowance — bench/roofline.py::memory_budget)."""
        b_kv = torch.tensor([], dtype=dtype).element_size()
        block_bytes = block_size * 2 * cfg.n_layers * cfg.n_kv_heads * cfg.d_head * b_kv
        n_blocks = int(cache_budget_bytes // block_bytes)
        assert n_blocks > 0, "the cache budget does not hold a single block"
        return cls(cfg, n_blocks, block_size, device, dtype)

    # ------------------------------------------------ the forward_step interface
    def length(self, seq_id) -> int:
        return self.lengths.get(seq_id, 0)

    def blocks_needed(self, seq_id, n: int) -> int:
        """New blocks that appending n positions would take, including a
        copy-on-write of a shared, partly filled last block."""
        L, b = self.length(seq_id), self.block_size
        new = math.ceil((L + n) / b) - math.ceil(L / b)
        table = self.tables.get(seq_id)
        if table and L % b and self.alloc.ref[table[-1]] > 1:
            new += 1
        return new

    def can_append(self, seq_id, n: int) -> bool:
        return self.blocks_needed(seq_id, n) <= self.alloc.n_free

    def append_slots(self, seq_id, n: int) -> list[int]:
        """Reserve the next n positions: a block from the free list whenever a
        position starts a new block (p mod b = 0), copy-on-write first if the
        partly filled last block is shared.  Returns the flat slot ids."""
        b = self.block_size
        table = self.tables.setdefault(seq_id, [])
        L = self.lengths.get(seq_id, 0)
        assert L + n <= self.cfg.context, f"sequence {seq_id} would exceed the context ({L} + {n})"
        if L % b and self.alloc.ref[table[-1]] > 1:      # writing into a shared block: copy it first
            table[-1] = self._copy_on_write(table[-1])
        slots = []
        for p in range(L, L + n):
            if p % b == 0:
                table.append(self.alloc.allocate())
            slots.append(table[p // b] * b + p % b)
        self.lengths[seq_id] = L + n
        return slots

    def slot_table(self, seq_ids) -> tuple[torch.Tensor, list[int]]:
        """(B, S_max) flat slot ids: physical block from the table, offset within it."""
        b = self.block_size
        lens = [self.lengths[s] for s in seq_ids]
        S = max(lens)
        nb = math.ceil(S / b)
        bt = torch.tensor([self.tables[s][:nb] + [0] * (nb - len(self.tables[s][:nb])) for s in seq_ids],
                          device=self.device)                               # (B, nb): one transfer
        pos = torch.arange(S, device=self.device)
        return bt[:, pos // b] * b + pos % b, lens

    def gather(self, layer: int, table: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The keys and values at the given slots, copied into one contiguous
        buffer.  This copy is what a PagedAttention kernel avoids."""
        return (gather_slots(self.k[layer], table, self.scratch, "k"),
                gather_slots(self.v[layer], table, self.scratch, "v"))

    def truncate(self, seq_id, new_len: int) -> None:
        """Roll a sequence back to its first new_len positions (step 27's cache
        rollback): a counter change, plus returning blocks that no longer hold any
        position.  The discarded entries are simply overwritten later."""
        b, L = self.block_size, self.lengths[seq_id]
        assert 0 <= new_len <= L
        table = self.tables[seq_id]
        keep = math.ceil(new_len / b)
        for blk in table[keep:]:
            self.alloc.decref(blk)
        del table[keep:]
        self.lengths[seq_id] = new_len

    def free(self, seq_id) -> None:
        """Release: every block's count drops by one; unshared blocks return to the free list."""
        for blk in self.tables.pop(seq_id):
            self.alloc.decref(blk)
        self.lengths.pop(seq_id)

    # ------------------------------------------------------------- sharing
    def fork(self, src, dst) -> None:
        """dst starts as an exact copy of src by pointing at the same blocks
        (several samples from one prompt).  Nothing is copied until one of them
        writes into a shared, partly filled block."""
        self.tables[dst] = list(self.tables[src])
        for blk in self.tables[dst]:
            self.alloc.incref(blk)
        self.lengths[dst] = self.lengths[src]

    def adopt(self, seq_id, blocks: list[int], n_tokens: int) -> None:
        """Start seq_id on blocks that already hold its first n_tokens positions
        (a shared prompt prefix, Stage 6).  Each block's count rises by one."""
        assert seq_id not in self.tables and n_tokens <= len(blocks) * self.block_size
        for blk in blocks:
            self.alloc.incref(blk)
        self.tables[seq_id], self.lengths[seq_id] = list(blocks), n_tokens

    def _copy_on_write(self, blk: int) -> int:
        new = self.alloc.allocate()
        b = self.block_size
        for layer in range(len(self.k)):
            self.k[layer][:, new * b:(new + 1) * b] = self.k[layer][:, blk * b:(blk + 1) * b]
            self.v[layer][:, new * b:(new + 1) * b] = self.v[layer][:, blk * b:(blk + 1) * b]
        self.alloc.decref(blk)
        self.cow_copies += 1
        return new

    # ----------------------------------------------------------- accounting
    def utilisation(self) -> dict:
        """Step 12's measure on this layout: slots holding data / slots in blocks
        handed out.  A shared block counts once, at its fullest owner's fill."""
        b = self.block_size
        fill: dict = {}
        for s, table in self.tables.items():
            for i, blk in enumerate(table):
                fill[blk] = max(fill.get(blk, 0), min(b, self.lengths[s] - i * b))
        used = len(fill) * b
        data = sum(fill.values())
        return dict(blocks_used=len(fill), slots_reserved=used, slots_data=data,
                    utilisation=data / used if used else 1.0, waste_slots=used - data)


# ------------------------------------------------- step 12, measured on a trace
def fragmentation_report(requests: list[tuple[int, int]], pool_slots: int, context: int,
                         block_size: int = 16, verbose: bool = True) -> dict:
    """Replay requests [(P, O)] — prompt length, output tokens — through four
    layouts sharing the same pool of slots, one decode position per running
    request per step, arrivals all at the start, first come first served:

      full-context   M2's KVCache: each request reserves `context` slots on admission
      exact-maximum  each request reserves P + O slots in one contiguous run, placed
                     first-fit among the holes left by finished requests
      paged          blocks of block_size on demand; admit if ceil(P/b) + 1 blocks are
                     free; when a growing request finds no block, the newest is
                     preempted and restarts later (recomputation, step 21)
      per-token      exact allocation, one slot at a time: the bound no layout can beat

    The cache holds P + O - 1 positions at the end (the last token is never fed
    back).  Returns, per layout: time-averaged utilisation (data / reserved slots),
    mean and peak running requests, steps to finish everything, preemptions, and
    refusals with enough free space in total but no hole large enough."""
    out = {}
    for name in ("full-context", "exact-maximum", "paged", "per-token"):
        out[name] = _simulate(name, requests, pool_slots, context, block_size)
    if verbose:
        print(f"  {len(requests)} requests, pool of {pool_slots:,} slots ({pool_slots // block_size} blocks of {block_size})")
        print(f"  {'layout':14s} {'utilisation':>11s} {'mean running':>12s} {'peak':>5s} {'steps':>6s} "
              f"{'preempted':>9s} {'refused, space free':>20s}")
        for name, r in out.items():
            print(f"  {name:14s} {100 * r['utilisation']:10.1f}% {r['mean_running']:12.1f} {r['peak_running']:5d} "
                  f"{r['steps']:6d} {r['preemptions']:9d} {r['external_refusals']:20d}")
    return out


def _simulate(layout: str, requests, pool: int, context: int, b: int) -> dict:
    """Infrastructure for fragmentation_report: the step loop for one layout."""
    waiting = deque(range(len(requests)))
    running: list[dict] = []                              # each: id, held positions, final length, reservation
    holes = [(0, pool)]                                   # exact-maximum: free (start, size) runs
    free_slots = pool
    steps = data_sum = reserved_sum = run_sum = peak = preempt = refused = 0

    def reserve(need):                                    # first fit for the contiguous layouts
        for i, (st, sz) in enumerate(holes):
            if sz >= need:
                holes[i] = (st + need, sz - need)
                return st
        return None

    def release(st, sz):
        holes.append((st, sz)); holes.sort()
        merged = []
        for h in holes:
            if merged and merged[-1][0] + merged[-1][1] == h[0]:
                merged[-1] = (merged[-1][0], merged[-1][1] + h[1])
            else:
                merged.append(h)
        holes[:] = [h for h in merged if h[1] > 0]

    def held_cost(r):                                     # slots a running request occupies in this layout
        if layout == "paged":
            return math.ceil(r["held"] / b) * b
        if layout == "per-token":
            return r["held"]
        return r["res"]

    while waiting or running:
        steps += 1
        # admission, first come first served
        while waiting:
            i = waiting[0]
            P, O = requests[i]
            final = P + O - 1
            if layout == "full-context":
                need, st = context, None
            elif layout == "exact-maximum":
                need, st = P + O, None
            elif layout == "paged":
                need = (math.ceil(P / b) + 1) * b
            else:
                need = P + 1
            if layout in ("full-context", "exact-maximum"):
                st = reserve(need)
                if st is None:
                    if sum(sz for _, sz in holes) >= need:
                        refused += 1
                    break
                running.append(dict(id=i, held=P, final=final, res=need, start=st))
            else:
                used = sum(held_cost(r) for r in running)
                if pool - used < need:
                    break
                running.append(dict(id=i, held=P, final=final, res=None))
            waiting.popleft()
        # one decode step: every running request grows by one position, or finishes
        for r in list(running):
            if r not in running:                          # preempted earlier in this step
                continue
            if r["held"] >= r["final"]:                   # it has produced its last token
                running.remove(r)
                if layout in ("full-context", "exact-maximum"):
                    release(r["start"], r["res"])
                continue
            r["held"] += 1
            if layout in ("paged", "per-token"):
                while sum(held_cost(x) for x in running) > pool:     # out of memory: preempt the newest
                    victim = running.pop()
                    waiting.appendleft(victim["id"])
                    preempt += 1
                    if victim is r:
                        break
        data = sum(min(r["held"], r["final"]) for r in running)
        reserved = sum(held_cost(r) for r in running)
        data_sum += data; reserved_sum += reserved
        run_sum += len(running); peak = max(peak, len(running))
        if steps > 100_000:
            raise RuntimeError(f"{layout}: no progress (a request larger than the pool?)")
    return dict(utilisation=data_sum / max(1, reserved_sum), mean_running=run_sum / steps, peak_running=peak,
                steps=steps, preemptions=preempt, external_refusals=refused)


# ------------------------------------------------------------------- script
def main() -> None:
    from bench.ceilings import sync, time_fn
    from bench.roofline import memory_budget
    from bench.trace import read_trace
    from model import CONFIGS, MiniGPT
    from posttrain.common import pick_device
    from serve.forward import forward_step
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="s110m", help="model shape for the budget and the gather timing (weights are random)")
    ap.add_argument("--trace", default=None, help="a Stage 0 trace for the fragmentation report")
    ap.add_argument("--context", type=int, default=None, help="default: the config's context")
    ap.add_argument("--pool-slots", type=int, default=8192, help="memory for the fragmentation report, in slots")
    ap.add_argument("--usable-gb", type=float, default=None, help="usable memory when the device has no cap to read (cpu)")
    ap.add_argument("--workspace-gb", type=float, default=1.0)
    ap.add_argument("--batch", type=int, default=64, help="decode rows in the gather timing")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    cfg = CONFIGS[a.config]
    dev = pick_device(a.device)
    b_kv = 4                                                                  # fp32, as the Mac runs

    print("== 1. this device's memory budget (steps 9–10)")
    if dev.type == "mps":
        usable, src = torch.mps.recommended_max_memory(), "torch.mps.recommended_max_memory()"
    elif dev.type == "cuda":
        usable, src = 0.9 * torch.cuda.get_device_properties(0).total_memory, "0.9 x device memory"
    else:
        usable, src = (a.usable_gb or 8.0) * 1e9, f"--usable-gb {a.usable_gb or 8.0} (a CPU has no GPU cap to read)"
    mb = memory_budget(cfg, usable, a.workspace_gb * 1e9, 4, b_kv, s_req=191)
    print(f"  usable {usable / 1e9:.2f} GB  [{src}]")
    print(f"  weights {mb['weights_bytes'] / 1e9:.3f} GB, workspace {a.workspace_gb:.1f} GB -> cache budget "
          f"{mb['cache_budget_bytes'] / 1e9:.2f} GB = {mb['n_blocks']:,} blocks of {mb['block_bytes']:,} bytes")
    print(f"  R-sized requests (191 positions): exact {mb['n_max_exact']:,}, paged {mb['n_max_paged']:,}, "
          f"full-context reservation {mb['n_max_full_context']:,}")

    if a.trace:
        print("\n== 2. the trace through four layouts with the same memory (step 12)")
        tr = read_trace(a.trace)
        ctx = a.context or cfg.context
        reqs = [(r["prompt_tokens"], r["n_max"]) for r in tr]
        rep = fragmentation_report(reqs, a.pool_slots, ctx)
        p, ideal = rep["paged"], rep["per-token"]
        print(f"  paged runs {100 * p['mean_running'] / ideal['mean_running']:.1f}% as many requests at once as per-token "
              f"allocation (the bound) and {p['mean_running'] / rep['full-context']['mean_running']:.1f}x as many as M2's layout")
        ok = p["utilisation"] >= 0.95
        print(f"  gate (paged utilisation >= 95%; contiguous layouts printed above for comparison): "
              f"{100 * p['utilisation']:.1f}% -> {'PASS' if ok else 'FAIL'}")

    print(f"\n== 3. the cost of gathering through the block table (step 13), {a.config} shape, batch {a.batch}, S ~ 160")
    torch.manual_seed(0)
    model = MiniGPT(cfg).to(dev).eval()
    blocks_per = math.ceil(200 / 16)
    cache = PagedKVCache(cfg, a.batch * blocks_per + 4, 16, dev)
    for i in range(a.batch):
        cache.append_slots(i, 159)                       # positions filled without computing: timing only
    rows = [(i, [1]) for i in range(a.batch)]
    t_pass = time_fn(lambda: forward_step(model, cache, rows), dev, warmup=2, iters=5)
    for i in range(a.batch):                             # undo the timed passes' growth
        cache.lengths[i] = 160
    table, _ = cache.slot_table(list(range(a.batch)))
    t_gather = time_fn(lambda: [cache.gather(l, table) for l in range(cfg.n_layers)], dev, warmup=2, iters=5)
    print(f"  decode pass {t_pass * 1e3:.2f} ms; the {2 * cfg.n_layers} gathers in it {t_gather * 1e3:.2f} ms "
          f"({100 * t_gather / t_pass:.0f}% of the pass)")


if __name__ == "__main__":
    main()
