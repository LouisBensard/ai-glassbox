"""M5 Stage 3 gate: the paged cache gives the same logits as the contiguous cache
within 1e-5 (prefill and decode, rows crossing block boundaries, rows leaving and
joining, a forked sequence that triggers copy-on-write); blocks are allocated only
when a position starts a block and freed when no table points at them; the waste
is under one block per sequence; and step 12's worked example of external
fragmentation (holes of 224 + 224 slots refuse a 352-slot request) reproduces.
Run: python -m pytest tests/test_paged_cache.py -q"""
import pytest
import torch

from model import Config, MiniGPT
from serve.forward import ContiguousKVCache, forward_step
from serve.paged_cache import BlockAllocator, PagedKVCache, fragmentation_report

TOL = 1e-5


def _model(g):
    torch.manual_seed(0)
    cfg = Config(vocab_size=512, d_model=48, n_layers=3, n_heads=4, n_kv_heads=g, d_ff=96, context=64)
    return MiniGPT(cfg).eval()


def _run(m, cache, schedule):
    """schedule: list of passes, each a list of (seq_id, tokens) or ('free', seq_id)."""
    outs = []
    for step in schedule:
        for item in step:
            if item[0] == "free":
                cache.free(item[1])
        rows = [it for it in step if it[0] != "free"]
        outs.append(forward_step(m, cache, rows, all_logits=True))
    return outs


@pytest.mark.parametrize("g", [4, 2])
def test_paged_equals_contiguous(g):
    m = _model(g)
    torch.manual_seed(1)
    p = {i: torch.randint(0, 511, (n,)).tolist() for i, n in enumerate((20, 3, 33, 5))}
    schedule = [
        [(0, p[0]), (1, p[1]), (2, p[2][:16])],                  # row 2: first chunk ends exactly on a block edge
        [(0, [7]), (1, [8]), (2, p[2][16:])],
        [(0, [9]), (1, [10]), (2, [11])],
        [("free", 1), (3, p[3]), (0, [12]), (2, [13])],           # row 1 leaves, row 3 joins on its freed blocks
        [(0, [14]), (2, [15]), (3, [16])],
    ]
    a = _run(m, ContiguousKVCache(m.cfg, max_seqs=4), schedule)
    paged = PagedKVCache(m.cfg, n_blocks=12, block_size=16)
    b = _run(m, paged, schedule)
    worst = max((x - y).abs().max().item() for pa, pb in zip(a, b) for x, y in zip(pa, pb))
    assert worst < TOL, worst
    assert paged.tables[2] and len(paged.tables[2]) == 3          # 35 positions -> 3 blocks


def test_blocks_on_demand_and_release():
    m = _model(2)
    c = PagedKVCache(m.cfg, n_blocks=8, block_size=16)
    c.append_slots("r", 16)
    assert len(c.tables["r"]) == 1 and c.alloc.n_free == 7      # 16 positions fill block one exactly
    c.append_slots("r", 1)
    assert len(c.tables["r"]) == 2                              # position 16: 16 mod 16 = 0, a new block
    c.append_slots("r", 15)
    assert len(c.tables["r"]) == 2                              # positions 17..31 fit in it
    assert c.utilisation()["waste_slots"] == 0
    c.append_slots("r", 1)
    assert c.utilisation()["waste_slots"] == 15                  # < one block per sequence
    c.free("r")
    assert c.alloc.n_free == 8


def test_fork_shares_then_copy_on_write_is_exact():
    m = _model(2)
    torch.manual_seed(2)
    prompt = torch.randint(0, 511, (21,)).tolist()                # 21 positions: block 2 is partly filled
    ref = PagedKVCache(m.cfg, n_blocks=8)
    forward_step(m, ref, [("a", prompt)])
    want = forward_step(m, ref, [("a", [5])])
    c = PagedKVCache(m.cfg, n_blocks=8)
    forward_step(m, c, [("a", prompt)])
    c.fork("a", "b")
    assert c.tables["a"] == c.tables["b"] and c.alloc.ref[c.tables["a"][1]] == 2
    used_before = c.alloc.n_blocks - c.alloc.n_free
    got = forward_step(m, c, [("a", [5]), ("b", [5])])            # both write position 21 into the shared block
    assert c.cow_copies == 1 and c.tables["a"][1] != c.tables["b"][1]
    assert c.tables["a"][0] == c.tables["b"][0]                  # the full first block stays shared
    assert c.alloc.n_blocks - c.alloc.n_free == used_before + 1
    assert (got[0] - want[0]).abs().max().item() < TOL and (got[1] - want[0]).abs().max().item() < TOL


def test_allocator_refcounts():
    al = BlockAllocator(3)
    x = al.allocate(); al.incref(x)
    al.decref(x)
    assert al.n_free == 2                                        # still referenced once
    al.decref(x)
    assert al.n_free == 3
    for _ in range(3):
        al.allocate()
    with pytest.raises(MemoryError):
        al.allocate()


def test_from_budget():
    cfg = Config(vocab_size=512, d_model=48, n_layers=3, n_heads=4, n_kv_heads=2, d_ff=96, context=64)
    block_bytes = 16 * 2 * 3 * 2 * 12 * 4                         # b * 2 L g d_h * 4 bytes
    c = PagedKVCache.from_budget(cfg, 10.5 * block_bytes)
    assert c.alloc.n_blocks == 10


def test_step12_external_fragmentation_example():
    """Three requests reserve 224, 320 and 224 slots of a 768-slot region; A and C
    finish; a request needing 352 is refused although 448 slots are free."""
    from serve.paged_cache import _simulate
    # A and C produce 1 token (finish at once); B is long; D needs 352 = P + O
    reqs = [(223, 1), (300, 20), (223, 1), (340, 12)]
    r = _simulate("exact-maximum", reqs, pool=768, context=512, b=16)
    assert r["external_refusals"] >= 1
    r = _simulate("paged", reqs, pool=768, context=512, b=16)
    assert r["external_refusals"] == 0


def test_fragmentation_report_ordering():
    reqs = [(100 + 7 * (i % 9), 20 + 13 * (i % 7)) for i in range(60)]
    rep = fragmentation_report(reqs, pool_slots=2048, context=512, verbose=False)
    full, exact, paged, ideal = (rep[k] for k in ("full-context", "exact-maximum", "paged", "per-token"))
    assert full["utilisation"] < exact["utilisation"] < paged["utilisation"] <= ideal["utilisation"] + 1e-9
    assert paged["mean_running"] > exact["mean_running"] > full["mean_running"]
