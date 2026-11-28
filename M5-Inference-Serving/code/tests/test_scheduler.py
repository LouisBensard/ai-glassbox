"""M5 Stage 4 gate: continuous batching on the paged cache produces exactly the
tokens per-request greedy decoding produces — with chunked prefill, and with a
cache small enough that requests are preempted and recomputed; static batching
does too; the pass counts of steps 18–19 reproduce (400 static, 264 continuous,
R' first token at pass 201 and 9); the token budget and the admission rule hold;
the streamer holds back split characters and stop strings.
Run: python -m pytest tests/test_scheduler.py -q"""
import torch

from model import Config, MiniGPT
from serve.engine import Engine, IncrementalDetokenizer, Request, per_request_greedy
from serve.paged_cache import PagedKVCache
from serve.scheduler import Scheduler, Sequence, StaticBatcher


class IdTok:
    """Prompts are space-separated ids; bytes are one per id (enough for the engine)."""
    def __init__(self, V):
        self.vocab = [bytes([i % 256]) for i in range(V)]
        self.eot_id = V - 1
    def encode(self, text):
        return [int(x) for x in text.split()]


def _model(ctx=64, g=2):
    torch.manual_seed(0)
    cfg = Config(vocab_size=128, d_model=32, n_layers=2, n_heads=4, n_kv_heads=g, d_ff=64, context=ctx)
    return MiniGPT(cfg).double().eval()


def _requests(n, seed=0, ctx=64):
    g = torch.Generator().manual_seed(seed)
    out = []
    for i in range(n):
        P = int(torch.randint(1, 30, (1,), generator=g))
        O = int(torch.randint(1, min(20, ctx - P), (1,), generator=g))
        ids = torch.randint(0, 127, (P,), generator=g).tolist()
        out.append(Request(id=i, prompt=" ".join(map(str, ids)), n_max=O))
    return out


def _serve(m, tok, reqs, sched, blocks):
    cache = PagedKVCache(m.cfg, blocks, 16, None, torch.float64)
    eng = Engine(m, tok, cache, sched(cache))
    stats = eng.run(reqs)
    return eng, stats, cache


def test_continuous_equals_per_request_greedy_with_chunks_and_preemption():
    m, tok = _model(), IdTok(128)
    reqs = _requests(24)
    want = {r.id: per_request_greedy(m, tok.encode(r.prompt), r.n_max, tok.eot_id) for r in reqs}
    eng, s, cache = _serve(m, tok, reqs, lambda c: Scheduler(c, max_batch=8, token_budget=12), blocks=10)
    assert s["preemptions"] > 0                                  # the small pool forced recomputation
    for r in reqs:
        assert eng.tokens(r.id) == want[r.id], r.id
    assert cache.alloc.n_free == cache.alloc.n_blocks            # every block came back


def test_preempted_request_resumes_with_the_same_tokens():
    m, tok = _model(), IdTok(128)
    r = Request(id="long", prompt=" ".join(str(i % 120) for i in range(20)), n_max=40)
    want = per_request_greedy(m, tok.encode(r.prompt), r.n_max, tok.eot_id)
    cache = PagedKVCache(m.cfg, 8, 16, None, torch.float64)
    sched = Scheduler(cache, max_batch=4)
    eng = Engine(m, tok, cache, sched)
    eng.add(r)
    for _ in range(6):
        eng.step()
    seq = eng.reqs["long"][1]
    sched.preempt(seq)                                           # throw its cache away mid-answer
    assert seq.n_cached == 0 and len(seq.generated) > 0
    while sched.has_work():
        eng.step()
    assert eng.tokens("long") == want and seq.preemptions == 1


def test_static_batching_is_exact_too():
    m, tok = _model(), IdTok(128)
    reqs = _requests(10, seed=3)
    want = {r.id: per_request_greedy(m, tok.encode(r.prompt), r.n_max, tok.eot_id) for r in reqs}
    eng, s, _ = _serve(m, tok, reqs, lambda c: StaticBatcher(c, 4), blocks=40)
    assert all(eng.tokens(r.id) == want[r.id] for r in reqs)


def test_chapter_pass_counts():
    m, tok = _model(ctx=512), IdTok(128)
    shapes = [("R", 128, 64), ("X", 96, 8), ("Y", 200, 30), ("Z", 64, 200)]
    reqs = [Request(id=n + rnd, prompt=" ".join(["5"] * P), n_max=O, ignore_eos=True)
            for rnd in ("", "'") for n, P, O in shapes]
    eng, s, _ = _serve(m, tok, reqs, lambda c: StaticBatcher(c, 4), blocks=200)
    assert (s["passes"], s["output_tokens"], eng.reqs["R'"][2].first_token_pass) == (400, 604, 201)
    eng, s, _ = _serve(m, tok, reqs, lambda c: Scheduler(c, max_batch=4), blocks=200)
    assert (s["passes"], s["output_tokens"], eng.reqs["R'"][2].first_token_pass) == (264, 604, 9)


def test_token_budget_and_admission_rule():
    m, tok = _model(), IdTok(128)
    cache = PagedKVCache(m.cfg, 4, 16, None, torch.float64)
    sched = Scheduler(cache, max_batch=8, token_budget=10)
    a = Sequence("a", list(range(40)), 5)                       # needs ceil(40/16) + 1 = 4 blocks: admitted
    b = Sequence("b", list(range(3)), 5)                        # needs 2 more: must wait, and cannot overtake
    sched.add(a); sched.add(b)
    rows = sched.schedule_step()
    assert [s.id for s, _ in rows] == ["a"] and len(rows[0][1]) == 10   # first chunk is the budget
    assert list(sched.waiting) == [b]


def test_detokenizer_split_character_and_stop_string():
    class T:
        vocab = [b"caf\xc3", b"\xa9!", b"ab#", b"#", b"#c", b"x"]
        eot_id = 6
    d = IncrementalDetokenizer(T())
    assert d.push(0) == "caf" and d.push(1) == "é!"          # é = C3 A9, split across two tokens
    d = IncrementalDetokenizer(T(), stop=["###"])
    assert d.push(2) == "ab"                                     # '#' might begin '###': held back
    assert d.push(3) == ""                                       # '##' still might
    assert d.push(4) == "" and d.stopped and d.text == "ab"      # '###' completed: nothing past it is sent
    d = IncrementalDetokenizer(T(), stop=["###"])
    assert d.push(2) == "ab" and d.push(5) == "#x"                # '#x' cannot begin '###': released
