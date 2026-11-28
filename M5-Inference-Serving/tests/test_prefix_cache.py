"""M5 Stage 6 gate: chained block hashes match exactly when the whole prefix
matches; lookup finds the longest run of indexed leading blocks and always leaves
one token to compute; the engine's outputs are identical with the prefix cache on
and off, also when cached blocks have to be evicted; hits are counted.
Run: python -m pytest tests/test_prefix_cache.py -q"""
import torch

from model import Config, MiniGPT
from serve.engine import Engine, Request
from serve.paged_cache import PagedKVCache
from serve.prefix_cache import PrefixCache, block_hash
from serve.scheduler import Scheduler


class IdTok:
    vocab = [bytes([i % 256]) for i in range(128)]
    eot_id = 127
    def encode(self, text):
        return [int(x) for x in text.split()]


def test_chained_hash():
    a = list(range(32))
    b = list(range(32)); b[3] = 99                         # differs in block 0
    ha0, ha1 = block_hash(0, a[:16]), block_hash(block_hash(0, a[:16]), a[16:])
    hb0, hb1 = block_hash(0, b[:16]), block_hash(block_hash(0, b[:16]), b[16:])
    assert ha0 != hb0 and ha1 != hb1                       # block 1 is identical in both, its hash is not
    assert ha1 == block_hash(block_hash(0, list(range(16))), list(range(16, 32)))


def test_lookup_insert_evict():
    torch.manual_seed(0)
    cfg = Config(vocab_size=128, d_model=32, n_layers=2, n_heads=2, n_kv_heads=2, d_ff=64, context=128)
    cache = PagedKVCache(cfg, 10)
    pc = PrefixCache(cache)
    prompt = list(range(40))                               # 2 full blocks + 8
    cache.append_slots("a", 40)
    assert pc.insert("a", prompt) == 2
    blocks, n = pc.lookup(prompt + [5, 6])
    assert n == 32 and blocks == cache.tables["a"][:2]
    assert pc.lookup(list(range(32)))[1] == 16              # 32 tokens: one must be left to compute
    cache.free("a")                                        # the index still holds blocks 0 and 1
    assert cache.alloc.n_free == 10 - 2
    assert pc.evict_lru(10) == 2 and cache.alloc.n_free == 10 and not pc.index


def _serve(m, reqs, prefix_on, blocks):
    cache = PagedKVCache(m.cfg, blocks, 16, None, torch.float64)
    pc = PrefixCache(cache) if prefix_on else None
    eng = Engine(m, IdTok(), cache, Scheduler(cache, max_batch=6, token_budget=24, prefix_cache=pc))
    eng.run(reqs)
    return eng, pc


def test_outputs_identical_on_and_off_with_eviction():
    torch.manual_seed(0)
    m = MiniGPT(Config(vocab_size=128, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=64, context=128)).double().eval()
    pre = list(range(1, 37))                               # a 36-token shared preamble: 2 full blocks
    g = torch.Generator().manual_seed(1)
    reqs = []
    for i in range(16):
        own = torch.randint(0, 126, (int(torch.randint(3, 20, (1,), generator=g)),), generator=g).tolist()
        toks = (pre if i % 2 == 0 else []) + own
        reqs.append(Request(id=i, prompt=" ".join(map(str, toks)), n_max=12))
    off, _ = _serve(m, reqs, False, 40)
    for blocks in (40, 12):                                # 12: cached blocks are evicted under pressure
        on, pc = _serve(m, reqs, True, blocks)
        assert all(on.tokens(r.id) == off.tokens(r.id) for r in reqs)
        assert pc.hit_tokens >= 32 * 4
    assert pc.evictions > 0
