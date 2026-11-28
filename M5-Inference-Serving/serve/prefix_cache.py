"""minigpt/serve/prefix_cache.py — reuse the cache blocks of shared prompt prefixes (M5 build Stage 6; chapter step 33).

A position's keys and values depend only on the tokens up to and including it, so
two prompts that start with the same tokens have identical cache entries for that
start.  PrefixCache keeps full blocks after their request finishes, indexed by
content, and hands them to later requests through the paged cache's reference
counts (step 13):

  block_hash   h_j = hash(h_{j-1}, tokens of block j): a block's key covers its own
               tokens and everything before it, so two blocks match only if their
               whole prefixes match — the condition for equal contents
  lookup       the longest run of a prompt's leading full blocks found in the index
               (always leaving at least one prompt token to compute: the pass that
               processes it produces the first output token's scores)
  insert       after a request's prompt is in the cache, index its full prompt blocks;
               the index holds one reference to each, so they outlive the request
  evict_lru    when the allocator is short, drop indexed blocks no request is using,
               least recently used first

The scheduler calls lookup at admission and evict_lru before preempting anyone;
the engine calls insert once a prompt is fully prefilled (serve/scheduler.py,
serve/engine.py).  Only full blocks are shared, so no request ever writes into a
shared block and copy-on-write is never needed here.

Usage (Stage 6):
  python serve/prefix_cache.py --ckpt posttrain/ckpt_grpo.pt --tokeniser data_fw/tokeniser.json \
      --trace traces/trace_500.jsonl --n 300 --max-batch 32 --token-budget 256
"""
from __future__ import annotations

import hashlib
import struct
from collections import OrderedDict


def block_hash(prev: int, tokens) -> int:
    """Step 33's chained hash: 64 bits of SHA-256 over the previous block's hash and
    this block's token ids.  Stable across processes (Python's own hash() is not
    guaranteed to be)."""
    h = hashlib.sha256(struct.pack("<q", prev) + struct.pack(f"<{len(tokens)}i", *tokens))
    return struct.unpack("<q", h.digest()[:8])[0]


class PrefixCache:
    def __init__(self, cache):
        self.cache, self.b = cache, cache.block_size
        self.index: dict[int, int] = {}                   # chained hash -> physical block
        self.hash_of: dict[int, int] = {}                 # physical block -> its hash
        self.recent: OrderedDict[int, None] = OrderedDict()   # indexed blocks, least recently used first
        self.lookups = self.hit_tokens = self.prompt_tokens = self.evictions = 0

    def _hashes(self, tokens, n_blocks: int) -> list[int]:
        out, h = [], 0
        for j in range(n_blocks):
            h = block_hash(h, tokens[j * self.b:(j + 1) * self.b])
            out.append(h)
        return out

    def lookup(self, tokens) -> tuple[list[int], int]:
        """-> (physical blocks, tokens they cover) for the longest indexed run of
        leading full blocks, capped so at least one token is left to compute."""
        self.lookups += 1
        blocks = []
        for h in self._hashes(tokens, (len(tokens) - 1) // self.b):
            blk = self.index.get(h)
            if blk is None:
                break
            blocks.append(blk)
            self.recent.move_to_end(blk)
        return blocks, len(blocks) * self.b

    def record(self, prompt_tokens: int, hit: int) -> None:
        """Infrastructure: count an admitted request's prompt and its cached part."""
        self.prompt_tokens += prompt_tokens
        self.hit_tokens += hit

    def insert(self, seq_id, prompt_tokens) -> int:
        """Index seq_id's full prompt blocks that are not indexed yet.  Returns how
        many were added."""
        table = self.cache.tables[seq_id]
        added = 0
        for j, h in enumerate(self._hashes(prompt_tokens, len(prompt_tokens) // self.b)):
            if h in self.index:
                self.recent.move_to_end(self.index[h])
                continue
            blk = table[j]
            self.cache.alloc.incref(blk)                   # the index's own reference
            self.index[h], self.hash_of[blk] = blk, h
            self.recent[blk] = None
            added += 1
        return added

    def evict_lru(self, n_needed: int, protect=()) -> int:
        """Free indexed blocks that only the index references (reference count 1),
        least recently used first, until n_needed blocks are free or none are left
        to evict.  Returns how many were freed."""
        freed, protect = 0, set(protect)
        for blk in list(self.recent):
            if self.cache.alloc.n_free >= n_needed:
                break
            if blk in protect or self.cache.alloc.ref[blk] != 1:
                continue
            del self.index[self.hash_of.pop(blk)]
            del self.recent[blk]
            self.cache.alloc.decref(blk)
            freed += 1
            self.evictions += 1
        return freed

    def hit_rate(self) -> float:
        return self.hit_tokens / self.prompt_tokens if self.prompt_tokens else 0.0


# ------------------------------------------------------------------- script
def main() -> None:
    import argparse
    import math
    import statistics

    import torch

    import os
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root
    from bench.trace import read_trace
    from posttrain.common import load_checkpoint, pick_device
    from serve.engine import Engine, Request, encode_request
    from serve.paged_cache import PagedKVCache
    from serve.scheduler import Scheduler
    from tokeniser import Tokeniser
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokeniser", required=True)
    ap.add_argument("--trace", required=True, help="a Stage 0 trace with shared-prefix requests")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--max-batch", type=int, default=32)
    ap.add_argument("--token-budget", type=int, default=64)
    ap.add_argument("--check-n", type=int, default=64)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    dev = pick_device(a.device)
    model, meta = load_checkpoint(a.ckpt, dev)
    tok = Tokeniser.load(a.tokeniser)
    cfg = model.cfg
    trace = [r for r in read_trace(a.trace) if r["prompt_tokens"] + r["n_max"] <= cfg.context][: a.n]
    shared = {r["id"] for r in trace if r["shared_prefix"]}
    blocks = sum(math.ceil((r["prompt_tokens"] + r["n_max"]) / 16) for r in trace) + 8

    def run(model, reqs, dtype, device, prefix_on, n_blocks):
        cache = PagedKVCache(cfg, n_blocks, 16, device, dtype)
        pc = PrefixCache(cache) if prefix_on else None
        eng = Engine(model, tok, cache, Scheduler(cache, a.max_batch, a.token_budget, prefix_cache=pc))
        return eng, eng.run(reqs), pc

    print(f"{a.ckpt}: {meta.get('config_name')} on {dev.type}; {len(trace)} requests, {len(shared)} start with the shared "
          f"preamble ({trace[0]['prefix_len'] if trace[0]['shared_prefix'] else next(r['prefix_len'] for r in trace if r['shared_prefix'])} tokens); "
          f"token budget {a.token_budget}")
    reqs = lambda greedy: [Request(id=r["id"], prompt=r["prompt"], n_max=r["n_max"],
                                   temperature=0.0 if greedy else r["temperature"], top_p=1.0 if greedy else r["top_p"])
                           for r in trace]
    print("\n== with and without the prefix cache (step 33), the trace's sampling settings")
    for on in (False, True):
        eng, s, pc = run(model, reqs(False), model.tok_emb.weight.dtype, dev, on, blocks)
        ttft_sh = [eng.reqs[i][2].ttft for i in shared]
        line = (f"  {'on ' if on else 'off'}  {s['passes']:4d} passes  {s['wall_s']:6.2f} s  TTFT p50 {1e3 * s['ttft_p50']:7.1f} ms  "
                f"shared-prefix requests TTFT p50 {1e3 * statistics.median(ttft_sh):7.1f} ms")
        if on:
            line += f"   hit rate {100 * pc.hit_rate():.1f}% of prompt tokens ({pc.hit_tokens:,} of {pc.prompt_tokens:,}); evictions {pc.evictions}"
            ttft_on = statistics.median(ttft_sh)
        else:
            ttft_off = statistics.median(ttft_sh)
        print(line)

    print(f"\n== exactness: greedy outputs with the cache on and off, first {a.check_n} requests, float64 on the cpu, "
          f"a pool small enough that cached blocks are evicted")
    m64 = model.to("cpu").double()
    sub = reqs(True)[: a.check_n]
    small = max(8, sum(math.ceil((r["prompt_tokens"] + r["n_max"]) / 16) for r in trace[: a.check_n]) // 6)
    e_off, _, _ = run(m64, sub, torch.float64, "cpu", False, small)
    e_on, s_on, pc = run(m64, sub, torch.float64, "cpu", True, small)
    same = sum(e_off.tokens(r.id) == e_on.tokens(r.id) for r in sub)
    print(f"  identical: {same}/{len(sub)}; {small} blocks; hit rate {100 * pc.hit_rate():.1f}%; evictions {pc.evictions}; "
          f"preemptions {s_on['preemptions']}")
    ok = same == len(sub) and ttft_on < ttft_off and pc.hit_tokens > 0
    print(f"\ngate: outputs identical {same == len(sub)}; shared-prefix TTFT lower with the cache "
          f"({1e3 * ttft_on:.1f} < {1e3 * ttft_off:.1f} ms) {ttft_on < ttft_off}; hit rate printed -> {'PASS' if ok else 'FAIL'}")


if __name__ == "__main__":
    main()
