"""minigpt/serve/engine.py — the serving loop (M5 build Stage 4; chapter steps 1, 2, 15, 16, 37).

  Request                the fields of step 1: the prompt, n_max, sampling settings,
                         stop strings, stream, plus the arrival time a trace gives it
  RequestMetrics         per-token timestamps -> TTFT, TPOT, end-to-end (step 1), and
                         receipt(), step 37's breakdown of where one request's time went
  encode_request         step 2: the template (if the prompt is not already in one) and
                         the tokeniser; records the token count and the time it took
  IncrementalDetokenizer step 15: bytes of each new token appended to `pending`; send the
                         longest prefix that is complete UTF-8 and cannot be the start
                         of a stop string
  Engine                 one pass at a time: the scheduler picks the rows, forward_step
                         runs them, one token is sampled per row that has finished its
                         prompt (M2's sample.sample_next), streamed, and checked against
                         the three stop conditions of step 16 (end-of-text, a stop string,
                         n_max); a finished request's blocks are released at once

Usage (Stage 4):
  python serve/engine.py --ckpt posttrain/ckpt_grpo.pt --tokeniser data_fw/tokeniser.json \\
      --trace traces/trace_500.jsonl --n 200 --max-batch 64 --token-budget 256
  python serve/engine.py --chapter-example          # steps 18-19's eight requests: pass counts
"""
from __future__ import annotations

import argparse
import math
import os
import statistics
import sys
import time
from dataclasses import dataclass, field

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root
from posttrain.format import render_sft  # noqa: E402
from sample import sample_next  # noqa: E402
from serve.forward import forward_step  # noqa: E402
from serve.scheduler import Scheduler, Sequence, StaticBatcher  # noqa: E402


# ------------------------------------------------------------------ requests
@dataclass
class Request:
    """Step 1's request.  template "raw": the prompt is already in a template (as
    in a trace); "instruct": wrap it as M4's Instruction:/Response: template."""
    id: object
    prompt: str
    n_max: int = 64
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0
    stop: list = field(default_factory=list)
    stream: bool = True
    template: str = "raw"
    arrival: float = 0.0
    ignore_eos: bool = False           # benchmarks only: produce exactly n_max tokens


@dataclass
class RequestMetrics:
    """Wall-clock timestamps (seconds) for one request, and what was counted."""
    t_arrival: float = 0.0
    t_tokenised: float = 0.0
    t_admitted: float | None = None
    t_first: float | None = None
    token_times: list = field(default_factory=list)
    t_done: float | None = None
    prompt_tokens: int = 0
    prefix_hit_tokens: int = 0
    tokenise_s: float = 0.0
    first_token_pass: int | None = None
    passes: int = 0
    preemptions: int = 0
    finish_reason: str = ""

    @property
    def ttft(self) -> float:
        return self.t_first - self.t_arrival

    @property
    def tpot(self) -> float:
        O = len(self.token_times)
        return (self.token_times[-1] - self.t_first) / (O - 1) if O > 1 else 0.0

    @property
    def e2e(self) -> float:
        return self.t_done - self.t_arrival

    @property
    def gaps(self) -> list[float]:
        return [b - a for a, b in zip(self.token_times, self.token_times[1:])]

    def receipt(self) -> str:
        """Step 37: where this request's time went, from its own timestamps."""
        O = len(self.token_times)
        queue = (self.t_admitted or self.t_tokenised) - self.t_tokenised
        prefill = self.t_first - (self.t_admitted or self.t_tokenised)
        lines = [f"  tokenise (template + tokeniser)   {1e3 * self.tokenise_s:9.3f} ms   ({self.prompt_tokens} prompt tokens"
                 + (f", {self.prefix_hit_tokens} from the prefix cache)" if self.prefix_hit_tokens else ")"),
                 f"  queue W_q                         {1e3 * queue:9.3f} ms",
                 f"  admitted -> first token           {1e3 * prefill:9.3f} ms   (first token in pass {self.first_token_pass})",
                 f"  per output token (TPOT)           {1e3 * self.tpot:9.3f} ms   x {max(0, O - 1)} more tokens",
                 f"  decode loop                       {1e3 * (self.token_times[-1] - self.t_first):9.3f} ms",
                 f"  end-to-end                        {1e3 * self.e2e:9.3f} ms   ({O} tokens, {self.passes} passes, "
                 f"{self.preemptions} preemptions, stopped by {self.finish_reason})",
                 f"  TTFT {1e3 * self.ttft:.3f} ms; worst gap between tokens {1e3 * max(self.gaps, default=0):.3f} ms"]
        return "\n".join(lines)


def encode_request(tok, req: Request) -> list[int]:
    """Step 2: apply the template (unless the prompt already carries one) and tokenise."""
    text = render_sft(req.prompt)[0] if req.template == "instruct" else req.prompt
    return tok.encode(text)


# ------------------------------------------------------------- streaming
class IncrementalDetokenizer:
    """Step 15.  push(token) -> the text that may be sent now.  Bytes that end
    mid-character wait for the token that completes them; text that could be the
    start of a stop string waits for the token that shows whether it is."""

    def __init__(self, tok, stop: list[str] | None = None):
        self.vocab, self.eot_id = tok.vocab, tok.eot_id
        self.stop = [s for s in (stop or []) if s]
        self.pending = bytearray()                        # bytes not yet decodable
        self.held = ""                                    # decoded text not yet sent
        self.text = ""                                    # everything sent so far
        self.stopped = False

    def push(self, token_id: int) -> str:
        if self.stopped or token_id == self.eot_id:       # end-of-text carries no text
            return ""
        self.pending += self.vocab[token_id]
        for cut in range(len(self.pending), max(-1, len(self.pending) - 4), -1):
            try:                                          # the longest prefix that is complete UTF-8
                self.held += self.pending[:cut].decode("utf-8")
                del self.pending[:cut]
                break
            except UnicodeDecodeError:
                continue
        else:                                             # invalid bytes that no later byte can repair
            self.held += self.pending.decode("utf-8", errors="replace")
            self.pending.clear()
        return self._release()

    def _release(self) -> str:
        for s in self.stop:
            i = self.held.find(s)
            if i >= 0:                                    # a stop string completed: send up to it, stop
                out, self.held, self.stopped = self.held[:i], "", True
                self.text += out
                return out
        keep = 0                                          # longest tail that could begin a stop string
        for s in self.stop:
            for k in range(min(len(s) - 1, len(self.held)), 0, -1):
                if s.startswith(self.held[-k:]):
                    keep = max(keep, k)
                    break
        out = self.held[: len(self.held) - keep]
        self.held = self.held[len(self.held) - keep:]
        self.text += out
        return out

    def finish(self) -> str:
        """End of the request (end-of-text or n_max): release whatever is held."""
        if self.stopped:
            return ""
        out = self.held + self.pending.decode("utf-8", errors="replace")
        self.held, self.pending = "", bytearray()
        self.text += out
        return out


# ----------------------------------------------------------------- engine
class Engine:
    """The loop of Parts 4–5: schedule, forward, sample, stream, stop, release."""

    def __init__(self, model, tok, cache, scheduler, *, generator: torch.Generator | None = None,
                 clock=time.perf_counter):
        self.model, self.tok, self.cache, self.scheduler = model, tok, cache, scheduler
        self.generator = generator or torch.Generator().manual_seed(0)
        self.clock = clock
        self.dev = model.tok_emb.weight.device
        self.reqs: dict = {}                              # id -> (Request, Sequence, RequestMetrics, detokenizer)
        self.passes = 0
        self.pass_tokens: list[int] = []
        self.t_forward = 0.0                              # pass incl. waiting for the scores
        self.t_host = 0.0                                 # sampling, detokenising, bookkeeping
        self.on_text = None                               # optional callback(req_id, text, finished): streaming

    def add(self, req: Request, t_arrival: float | None = None) -> None:
        m = RequestMetrics(t_arrival=self.clock() if t_arrival is None else t_arrival)
        t0 = self.clock()
        ids = encode_request(self.tok, req)
        m.tokenise_s, m.t_tokenised, m.prompt_tokens = self.clock() - t0, self.clock(), len(ids)
        assert len(ids) + req.n_max <= self.model.cfg.context, f"request {req.id} cannot fit the context"
        seq = Sequence(req.id, ids, req.n_max)
        self.reqs[req.id] = (req, seq, m, IncrementalDetokenizer(self.tok, req.stop))
        self.scheduler.add(seq)

    def step(self) -> int:
        """One pass.  Returns the number of tokens it processed (0: nothing to do)."""
        rows = self.scheduler.schedule_step()
        if not rows:
            return 0
        now = self.clock()
        for seq, _ in rows:
            m = self.reqs[seq.id][2]
            if m.t_admitted is None:
                m.t_admitted = now
        t0 = self.clock()
        logits = forward_step(self.model, self.cache, [(seq.id, toks) for seq, toks in rows])
        ready = []                                        # rows whose prompt is now fully in the cache
        prefix = getattr(self.scheduler, "prefix", None)
        for i, (seq, toks) in enumerate(rows):
            seq.n_cached += len(toks)
            self.reqs[seq.id][2].passes += 1
            if prefix is not None and not seq.indexed and seq.n_cached >= seq.prompt_len:
                prefix.insert(seq.id, seq.tokens[:seq.prompt_len])        # step 33: keep its prompt blocks
                seq.indexed = True
            if seq.n_cached == len(seq.tokens):
                ready.append(i)
        new = self._sample(logits, [rows[i][0] for i in ready], ready)   # .tolist() inside: waits for the pass
        t1 = self.clock()
        self.t_forward += t1 - t0
        self.passes += 1
        self.pass_tokens.append(sum(len(t) for _, t in rows))
        for i, tid in zip(ready, new):
            self._emit(rows[i][0], tid, t1)
        self.t_host += self.clock() - t1
        return self.pass_tokens[-1]

    def _sample(self, logits: torch.Tensor, seqs: list[Sequence], idx: list[int]) -> list[int]:
        """Step 15: one token per ready row with its own settings.  Rows with the same
        settings are sampled together; temperature 0 is one argmax."""
        out = [0] * len(seqs)
        groups: dict = {}
        for j, seq in enumerate(seqs):
            r = self.reqs[seq.id][0]
            groups.setdefault((r.temperature, r.top_p, r.top_k), []).append(j)
        for (temp, top_p, top_k), js in groups.items():
            lg = logits[torch.tensor([idx[j] for j in js], device=logits.device)]
            ids = sample_next(lg, temperature=temp, top_p=top_p, top_k=top_k, generator=self.generator)
            for j, t in zip(js, ids.view(-1).tolist()):
                out[j] = t
        return out

    def _emit(self, seq: Sequence, tid: int, now: float) -> None:
        req, _, m, detok = self.reqs[seq.id]
        seq.tokens.append(tid)
        seq.generated.append(tid)
        if m.t_first is None:
            m.t_first, m.first_token_pass, m.prefix_hit_tokens = now, self.passes, seq.prefix_hit
        m.token_times.append(now)
        text = detok.push(tid)
        reason = ("eot" if tid == self.tok.eot_id and not req.ignore_eos else
                  "stop string" if detok.stopped else
                  "n_max" if len(seq.generated) >= req.n_max else "")
        if reason:                                        # step 16: stop, release, close the record
            text += detok.finish()
            m.t_done, m.finish_reason, m.preemptions = now, reason, seq.preemptions
            self.scheduler.finish(seq)
        if self.on_text and (text or reason):
            self.on_text(seq.id, text, bool(reason))

    def run(self, requests: list[Request], realtime: bool = False, max_passes: int = 1_000_000) -> dict:
        """Serve every request.  realtime=False: all arrive at the start (offline).
        realtime=True: each is added when the wall clock reaches its arrival time."""
        t_start = self.clock()
        todo = sorted(requests, key=lambda r: r.arrival)
        k = 0
        while (k < len(todo) or self.scheduler.has_work()) and self.passes < max_passes:
            now = self.clock() - t_start
            while k < len(todo) and (not realtime or todo[k].arrival <= now):
                self.add(todo[k], t_arrival=t_start + (todo[k].arrival if realtime else 0.0))
                k += 1
            if self.step() == 0:
                if k < len(todo):                         # idle until the next arrival
                    time.sleep(max(0.0, min(0.01, todo[k].arrival - (self.clock() - t_start))))
                elif self.scheduler.has_work():
                    raise RuntimeError("stuck: the request at the head of the queue needs more blocks than the cache has")
        wall = self.clock() - t_start
        return summarize(self, wall)

    def text(self, req_id) -> str:
        return self.reqs[req_id][3].text

    def tokens(self, req_id) -> list[int]:
        return self.reqs[req_id][1].generated


def summarize(engine: Engine, wall: float) -> dict:
    """Infrastructure: the clocks of step 1 over every finished request."""
    ms = [m for _, _, m, _ in engine.reqs.values() if m.t_done is not None]
    out_tokens = sum(len(m.token_times) for m in ms)
    def pct(xs, q):
        s = sorted(xs)
        return s[min(len(s) - 1, int(q * (len(s) - 1) + 0.5))] if s else float("nan")
    ttft = [m.ttft for m in ms]
    tpot = [m.tpot for m in ms if len(m.token_times) > 1]
    return dict(requests=len(ms), output_tokens=out_tokens, wall_s=wall, passes=engine.passes,
                tokens_per_s=out_tokens / wall if wall else 0.0, tokens_per_pass=out_tokens / max(1, engine.passes),
                ttft_p50=pct(ttft, .5), ttft_p90=pct(ttft, .9), tpot_p50=pct(tpot, .5), tpot_p90=pct(tpot, .9),
                e2e_p50=pct([m.e2e for m in ms], .5), preemptions=engine.scheduler.preemptions,
                forward_s=engine.t_forward, host_s=engine.t_host)


# ------------------------------------------------------------------ script
def per_request_greedy(model, prompt_ids: list[int], n_max: int, eot: int) -> list[int]:
    """The reference: M2's sample.generate, one request at a time, temperature 0."""
    from sample import generate
    dev = model.tok_emb.weight.device
    out = generate(model, torch.tensor([prompt_ids], device=dev), n_max, stop_id=eot, temperature=0.0)
    return out[0, len(prompt_ids):].tolist()


def chapter_example(device) -> None:
    """Steps 18–19: R(128, 64), X(96, 8), Y(200, 30), Z(64, 200), then the same four
    again, four slots, all arriving together.  Prompt contents and weights do not
    matter for the pass counts, so prompts are random ids and outputs are forced to
    their lengths (ignore_eos); the model is a small random one with a 512 context."""
    from model import Config, MiniGPT
    from serve.paged_cache import PagedKVCache
    torch.manual_seed(0)
    cfg = Config(vocab_size=512, d_model=32, n_layers=2, n_heads=2, n_kv_heads=2, d_ff=64, context=512)
    model = MiniGPT(cfg).to(device).eval()

    class _Tok:                                           # a stand-in tokeniser: prompts are ids already
        vocab = [bytes([i % 256]) for i in range(512)]
        eot_id = 511
        def encode(self, text):
            return [int(x) for x in text.split()]
    shapes = [("R", 128, 64), ("X", 96, 8), ("Y", 200, 30), ("Z", 64, 200)]
    reqs = []
    for rnd in ("", "'"):
        for name, P, O in shapes:
            ids = torch.randint(0, 510, (P,)).tolist()
            reqs.append(Request(id=name + rnd, prompt=" ".join(map(str, ids)), n_max=O, ignore_eos=True))
    for label, sched_cls in (("static, B = 4", lambda c: StaticBatcher(c, 4)), ("continuous, 4 slots", lambda c: Scheduler(c, max_batch=4))):
        cache = PagedKVCache(cfg, 200, 16, device)
        eng = Engine(model, _Tok(), cache, sched_cls(cache))
        s = eng.run(reqs)
        rp = eng.reqs["R'"][2].first_token_pass
        print(f"  {label:20s} passes {s['passes']:4d}   output tokens {s['output_tokens']}   tokens/pass "
              f"{s['tokens_per_pass']:.2f}   R' first token at pass {rp}")


def main() -> None:
    from bench.trace import read_trace
    from posttrain.common import load_checkpoint, pick_device
    from serve.paged_cache import PagedKVCache
    from tokeniser import Tokeniser
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt")
    ap.add_argument("--tokeniser")
    ap.add_argument("--trace", help="a Stage 0 trace whose requests fit the checkpoint's context")
    ap.add_argument("--n", type=int, default=200, help="requests from the trace")
    ap.add_argument("--max-batch", type=int, default=64)
    ap.add_argument("--static-batch", type=int, default=None, help="group size for the static baseline (default max-batch)")
    ap.add_argument("--token-budget", type=int, default=None)
    ap.add_argument("--cache-blocks", type=int, default=None, help="pool size (default: room for every request at once)")
    ap.add_argument("--check-n", type=int, default=32, help="requests checked token-for-token against per-request greedy")
    ap.add_argument("--realtime", action="store_true", help="replay arrival times instead of all-at-once")
    ap.add_argument("--chapter-example", action="store_true")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    dev = pick_device(a.device)
    if a.chapter_example:
        print("== steps 18-19: eight requests, four slots")
        chapter_example(dev)
        return

    model, meta = load_checkpoint(a.ckpt, dev)
    tok = Tokeniser.load(a.tokeniser)
    cfg = model.cfg
    trace = [r for r in read_trace(a.trace) if r["prompt_tokens"] + r["n_max"] <= cfg.context][: a.n]
    def requests(greedy=False):
        return [Request(id=r["id"], prompt=r["prompt"], n_max=r["n_max"], arrival=r["arrival"],
                        temperature=0.0 if greedy else r["temperature"], top_p=1.0 if greedy else r["top_p"])
                for r in trace]
    blocks = a.cache_blocks or sum(math.ceil((r["prompt_tokens"] + r["n_max"]) / 16) for r in trace) + 8
    print(f"{a.ckpt}: {meta.get('config_name')} on {dev.type}; {len(trace)} trace requests; cache {blocks} blocks of 16")

    print("\n== static against continuous batching (steps 18-19), the trace's own sampling settings")
    res = {}
    for label, make in (("static", lambda c: StaticBatcher(c, a.static_batch or a.max_batch)),
                        ("continuous", lambda c: Scheduler(c, max_batch=a.max_batch, token_budget=a.token_budget))):
        cache = PagedKVCache(cfg, blocks, 16, dev)
        eng = Engine(model, tok, cache, make(cache))
        s = res[label] = eng.run(requests(), realtime=a.realtime)
        done = sum(1 for _, _, m, _ in eng.reqs.values() if m.t_done is not None)
        print(f"  {label:10s} {s['passes']:5d} passes  {s['wall_s']:7.2f} s  {s['tokens_per_s']:8,.0f} tok/s  "
              f"{s['tokens_per_pass']:5.2f} tok/pass   TTFT p50 {1e3 * s['ttft_p50']:8.1f} p90 {1e3 * s['ttft_p90']:8.1f} ms   "
              f"TPOT p50 {1e3 * s['tpot_p50']:6.2f} p90 {1e3 * s['tpot_p90']:6.2f} ms   done {done}/{len(trace)}")
        if label == "continuous":
            host = s["host_s"] / max(1e-9, s["host_s"] + s["forward_s"])
            print(f"  host share of the loop (sampling, detokenising, bookkeeping): {100 * host:.1f}% "
                  f"({1e3 * s['host_s'] / s['passes']:.3f} ms per pass)")
            pick = max((v for v in eng.reqs.values() if v[2].t_done), key=lambda v: v[2].prompt_tokens)
            print(f"\n== one request's receipt (step 37): id {pick[0].id}, the longest prompt")
            print(pick[2].receipt())
            print(f"  text: {pick[3].text[:120]!r}")
    ok_complete = all(r["requests"] == len(trace) for r in res.values())
    ok_faster = res["continuous"]["tokens_per_s"] > res["static"]["tokens_per_s"]

    print(f"\n== exactness (step 19): continuous batching, greedy, against per-request greedy decoding "
          f"(first {a.check_n} requests, float64 on the cpu)")
    m64 = model.to("cpu").double()
    sub = requests(greedy=True)[: a.check_n]
    budget = a.token_budget or 16
    sub_blocks = sum(math.ceil((r["prompt_tokens"] + r["n_max"]) / 16) for r in trace[: a.check_n])
    # an eighth of the blocks these requests need: admission, not max_batch, limits the batch, and requests
    # whose answers outgrow their blocks are preempted (tests/test_scheduler.py forces that case every time)
    cache = PagedKVCache(cfg, max(8, sub_blocks // 8), 16, "cpu", torch.float64)
    eng = Engine(m64, tok, cache, Scheduler(cache, max_batch=a.max_batch, token_budget=budget))
    s = eng.run(sub)
    mismatch = [r.id for r in sub if eng.tokens(r.id) != per_request_greedy(m64, encode_request(tok, r), r.n_max, tok.eot_id)]
    print(f"  {len(sub)} requests, token budget {budget}, {cache.alloc.n_blocks} blocks -> {s['preemptions']} preemptions; "
          f"identical: {len(sub) - len(mismatch)}/{len(sub)}" + (f"; differ: {mismatch}" if mismatch else ""))
    ok_exact = not mismatch
    print(f"\ngate: every request completes {ok_complete}; continuous throughput > static {ok_faster}; "
          f"continuous = per-request greedy {ok_exact} -> {'PASS' if ok_complete and ok_faster and ok_exact else 'FAIL'}")


if __name__ == "__main__":
    main()
