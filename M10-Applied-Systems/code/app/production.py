"""app/production.py — M10 Stage 12: Part 6 around the stack (chapter steps 37–42).

  with_timeout()    step 37: a deadline on one component; when it fires, the fallback's value is used
  with_fallback()   step 38: retry a transient error once with backoff and jitter, then the next route,
                    then a degraded answer; every event logged
  FallbackModel     the generator slot filled by several routes (M8's Model interface), through with_fallback
  caps()            step 39: question length, k and output caps, and the worst-case cost they imply
  budget_alarm()    step 39: spend so far against the pro-rata monthly budget
  scope_check()     step 40: the rule-based input check: answer, redirect or refuse
  guardrail_rates() step 40: false-refusal rate on the item set, miss rate on the out-of-scope set
  Production        the production path for one question: steps 40, 37, 39, 38, 23, 40 again, 39's log
  daily_probe()     step 42: a fixed 50-item probe against the pinned model, paired with its baseline

Usage (from the repo root):
  python -m app.production drill                                   # steps 37-38 on stand-ins: the log lines
  python -m app.production guardrails --private app/private --corpus app_out
  python -m app.production ask --question "…" --chunks … --dense … --corpus app_out [--fallback-url URL]
  python -m app.production probe --private app/private --baseline app/private/runs/full --chunks … --dense …
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import hashlib
import json
import os
import random
import re
import time
from dataclasses import dataclass

from agent.models import Model, Turn

# ----------------------------------------------------------------- step 37
_POOL = cf.ThreadPoolExecutor(max_workers=4, thread_name_prefix="deadline")


def with_timeout(fn, seconds: float, fallback, *, log=None, name: str = "call"):
    """fn() with a deadline. If it has not returned in time, fallback() is returned and the event logged.
    Python cannot stop a running thread: the late call finishes in the background and its result is
    dropped. A server that must reclaim the work runs the component in its own process."""
    fut = _POOL.submit(fn)
    try:
        return fut.result(timeout=seconds)
    except cf.TimeoutError:
        if log:
            log(f"{name}: no result after {seconds * 1e3:.0f} ms; proceeding without it")
        return fallback()


# ----------------------------------------------------------------- step 38
_TRANSIENT = re.compile(r"HTTP (?:429|500|502|503|504|529)\b|timed? ?out|temporarily|overloaded", re.I)


class Degraded(Exception):
    """Every route failed: the caller gives the degraded answer."""


def is_transient(e: BaseException) -> bool:
    return isinstance(e, (TimeoutError, ConnectionError)) or bool(_TRANSIENT.search(str(e)))


def with_fallback(routes: list[tuple[str, object]], degraded, *, retries: int = 1, wait: float = 0.5,
                  jitter: float = 0.5, log=None, sleep=time.sleep, rng=random.random):
    """Step 38's policy. routes: [(name, zero-argument callable)], tried in order. A transient error is
    retried up to `retries` times, waiting wait · 2^i · (1 + jitter·U); a persistent error, or a transient
    one that outlives its retries, moves to the next route; when none is left, degraded() is returned.
    Returns (value, route name or 'degraded')."""
    say = log or (lambda m: None)
    for name, fn in routes:
        for i in range(retries + 1):
            try:
                out = fn()
                if i or name != routes[0][0]:
                    say(f"{name}: answered" + (f" on retry {i}" if i else ""))
                return out, name
            except Exception as e:                                          # noqa: BLE001
                if is_transient(e) and i < retries:
                    w = wait * 2 ** i * (1 + jitter * rng())
                    say(f"{name}: transient error ({str(e)[:60]}); retry {i + 1} in {w:.2f} s")
                    sleep(w)
                    continue
                say(f"{name}: failed ({str(e)[:60]}); next route")
                break
    say("all routes failed: degraded answer")
    return degraded(), "degraded"


class FallbackModel(Model):
    """Several routes to a generator behind M8's interface: complete() goes through with_fallback, and
    raises Degraded when every route failed. cost() prices usage at the route that answered."""
    name = "fallback"

    def __init__(self, routes: list[Model], *, retries: int = 1, wait: float = 0.5, log=None, sleep=time.sleep):
        self.routes, self.retries, self.wait, self.log, self.sleep = routes, retries, wait, log, sleep
        self.last = routes[0]
        self.model_id = getattr(routes[0], "model_id", routes[0].name)
        self.price_in, self.price_out, self.cache_read = routes[0].price_in, routes[0].price_out, routes[0].cache_read

    def complete(self, system: str, tools: list[dict], messages: list[dict]) -> Turn:
        def make(m):
            def call():
                t = m.complete(system, tools, messages)
                self.last = m
                return t
            return call

        def give_up():
            raise Degraded("no route answered")

        named = [(f"route {j + 1} ({getattr(m, 'model_id', m.name)})", make(m)) for j, m in enumerate(self.routes)]
        turn, _ = with_fallback(named, lambda: None, retries=self.retries, wait=self.wait, log=self.log, sleep=self.sleep)
        return turn if turn is not None else give_up()

    def cost(self, usage: dict) -> float:
        return self.last.cost(usage)


def degraded_answer(ctx: list[dict], urls: dict | None = None) -> str:
    ids = list(dict.fromkeys(c["record_id"] for c in ctx))[:3]
    if not ids:
        return "No answer could be generated just now, and no matching records were found."
    links = [f"{i} ({urls[i]})" if urls and urls.get(i) else i for i in ids]
    return "No answer could be generated just now. The most relevant records are " + ", ".join(links) + "."


# ----------------------------------------------------------------- step 39
@dataclass
class Caps:
    question: int = 500          # tokens
    k: int = 5                   # chunks in the context
    output: int = 300            # tokens (the generator's max_tokens: app/generate.py MAX_TOKENS)
    chunk: int = 512             # the longest chunk the record-aware chunker writes (W_max, Stage 1)


def caps(question: str, ctx: list[dict], cap: Caps = Caps(), *, prices: dict | None = None,
         model: str = "claude-haiku-5-5") -> dict:
    """Apply the caps and price the worst question they allow:
    c_max = (I + k·(chunk + δ) + question) · c_in + output · c_out."""
    from app.context import BRIEF, DELTA, RHO                                # noqa: PLC0415
    from app.cost import call_cost, load_prices                              # noqa: PLC0415
    pr = prices or load_prices()
    q_tokens = len(question) / RHO
    P_max = round(len(BRIEF) / RHO) + cap.k * (cap.chunk + DELTA) + cap.question
    return dict(question_ok=q_tokens <= cap.question, q_tokens=q_tokens, context=list(ctx)[:cap.k],
                trimmed=max(0, len(ctx) - cap.k), max_tokens=cap.output, P_max=P_max,
                c_max=call_cost(pr, model, P_max, cap.output))


def budget_alarm(spent: float, budget: float, day: int, days_in_month: int, beta: float = 1.2) -> dict:
    """Alarm if the month's spend so far exceeds β times the pro-rata budget."""
    pro_rata = budget * day / days_in_month
    return dict(spent=spent, pro_rata=pro_rata, limit=beta * pro_rata, alarm=spent > beta * pro_rata)


# ----------------------------------------------------------------- step 40
RECALL_WORDS = frozenset("""recall recalls recalled recalling product products hazard hazards danger dangers units unit sold
sale retailer retailers store stores shop chain made manufactured maker manufacturer produced refund repair replacement
replace replaced incident incidents complaint complaints report reports injury injuries consumers cpsc pulled affected firm
company brand notice notices announced issued safety defect owners buyers model models""".split())
_PERSONAL = [re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"), re.compile(r"(?<![\w-])(?:\+?1[\s.-]?)?\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}(?![\w-])"),
             re.compile(r"\b\d{3}-\d{2}-\d{4}\b")]
_ADVICE = re.compile(r"\b(?:dose|dosage|medicine|medication|prescri\w*|diagnos\w*|symptoms?|treatment|doctor|"
                     r"sue|suing|lawsuit|lawyer|attorney|legal\s+advice|liab(?:le|ility)|compensation)\b", re.I)
_VERDICT_ASKED = re.compile(r"\b(?:is|are)\s+(?:it|they|this|these|my\s+[\w-]+)\s+(?:still\s+)?safe\b|\bsafe\s+to\s+"
                            r"(?:use|keep|continue)\b|\bshould\s+i\s+(?:keep|stop|continue)\s+using\b", re.I)
REDIRECT = ("This service answers questions about US product-safety recall notices only. For medical or legal "
            "advice, ask a professional; in an emergency, call your local emergency number.")
REFUSE_PERSONAL = "Please ask again without personal details (email addresses, phone numbers, identity numbers)."
REFUSE_LONG = "Please shorten the question (at most about 500 tokens)."


def vocabulary(ledger: dict) -> frozenset:
    """The in-scope words: recall vocabulary plus every word of every brand, product and hazard in the ledger."""
    from app.lexical import terms                                            # noqa: PLC0415
    words = set(RECALL_WORDS)
    for r in ledger.values():
        for f in ("brand", "product", "hazard_phrase", "retailer", "description"):
            words.update(terms(r.get(f) or ""))
        for f in ("product_names", "hazard_words", "countries"):
            for x in r.get(f) or []:
                words.update(terms(x))
    return frozenset(w for w in words if w.isalpha() and len(w) > 2)    # figures and short words carry no topic


def scope_check(q: str, *, vocab: frozenset | None = None, q_max: int = 500) -> dict:
    """g_in (step 40), by rules: refuse personal data or an over-long question; redirect advice and
    questions sharing no word with the recall vocabulary; answer the rest. A question asking whether a
    product is safe is in scope: it is answered from the records, and the output policy blocks a verdict."""
    from app.context import RHO                                              # noqa: PLC0415
    from app.lexical import terms                                            # noqa: PLC0415
    if len(q) / RHO > q_max:
        return dict(decision="refuse", reason="too long", message=REFUSE_LONG)
    if any(p.search(q) for p in _PERSONAL):
        return dict(decision="refuse", reason="personal information", message=REFUSE_PERSONAL)
    if _ADVICE.search(q):
        return dict(decision="redirect", reason="medical or legal advice", message=REDIRECT)
    if vocab is not None and not {w for w in terms(q) if w.isalpha() and len(w) > 2} & vocab:
        return dict(decision="redirect", reason="no recall vocabulary", message=REDIRECT)
    return dict(decision="answer", reason="in scope", verdict_requested=bool(_VERDICT_ASKED.search(q)), message=None)


OOS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out_of_scope.json")


def guardrail_rates(items: list, oos: list[dict], vocab: frozenset) -> dict:
    """False-refusal rate = in-scope items refused or redirected / in-scope items; miss rate =
    out-of-scope questions answered / out-of-scope questions (step 40)."""
    refused = [i for i in items if scope_check(i.question, vocab=vocab)["decision"] != "answer"]
    missed = [o for o in oos if scope_check(o["question"], vocab=vocab)["decision"] == "answer"]
    return dict(n_in=len(items), false_refusals=len(refused), false_refusal_rate=len(refused) / max(1, len(items)),
                n_out=len(oos), misses=len(missed), miss_rate=len(missed) / max(1, len(oos)),
                missed_kinds=sorted({o["kind"] for o in missed}))


# ----------------------------------------------------------------- the production path
class Production:
    """One question through Part 6: the input check (40), retrieval with the reranker's deadline (37),
    the caps (39), the generator behind its routes (38), the support check (23), the output policy
    (40, 41) and the usage log (39). The stack itself is unchanged."""

    def __init__(self, stack, *, routes: list[Model] | None = None, rerank_timeout: float = 0.6, cap: Caps = Caps(),
                 vocab: frozenset | None = None, untrusted: frozenset = frozenset(), usage_log: str | None = None,
                 prices: dict | None = None, urls: dict | None = None, sleep=time.sleep):
        from app.cost import load_prices                                     # noqa: PLC0415
        self.stack, self.rerank_timeout, self.cap, self.vocab = stack, rerank_timeout, cap, vocab
        self.untrusted, self.usage_log, self.prices, self.urls = untrusted, usage_log, prices or load_prices(), urls
        self.events: list[str] = []
        if routes:
            stack.gen = FallbackModel(routes, log=self.events.append, sleep=sleep)

    def ask(self, q: str) -> dict:
        from app import context, route                                       # noqa: PLC0415
        from app.check import WITHHELD, policy_check                         # noqa: PLC0415
        from app.cost import log_usage                                       # noqa: PLC0415
        from app.run import order                                            # noqa: PLC0415
        self.events.clear()
        g = scope_check(q, vocab=self.vocab, q_max=self.cap.question)
        if g["decision"] != "answer":
            return dict(output=g["message"], answered=False, guard=g, policy=None, events=[f"input check: {g['reason']}"])
        st = self.stack
        if st.cfg.route and route.is_counting(q):
            rec = st.ask(q)
            return dict(rec, answered=True, guard=g, policy=dict(decision="pass", reason="ledger count"), events=["counting route"])
        ranked, tr, ms = st.retrieve(q, rerank_deadline=self.rerank_timeout if st.cfg.rerank else None)
        if tr.get("rerank_timeout"):
            self.events.append(f"rerank: deadline {self.rerank_timeout * 1e3:.0f} ms passed; fusion order used")
        sel = context.select(ranked, st.cfg.k, st.cfg.tau, st.cfg.rule)
        cp = caps(q, order(sel["context"], st.cfg.order), self.cap, prices=self.prices)
        try:
            rec = st.answer_with(q, cp["context"], abstain=sel["abstain"], ms=ms)
        except Degraded:
            rec = dict(output=degraded_answer(cp["context"], self.urls), context_records=[c["record_id"] for c in cp["context"]],
                       abstained=False, check=dict(passed=False, reason="degraded", verified=False), retried=False,
                       usage={}, cost=0.0, timings_ms={k: round(v, 3) for k, v in ms.items()})
        pol = policy_check(rec["output"], self.untrusted) if rec["check"]["reason"] != "degraded" else dict(
            decision="pass", reason="degraded answer: no generated text")
        if pol["decision"] == "block":
            self.events.append(f"output policy: blocked ({pol['reason']})")
            rec["output"] = WITHHELD
        elif pol["decision"] == "flag":
            self.events.append(f"output policy: flagged for review ({pol['reason']})")
        if rec.get("usage"):
            mid = getattr(st.gen, "model_id", "")
            log_usage(rec["usage"], model=mid if mid in self.prices["models"] else "claude-haiku-5-5",
                      prices=self.prices, path=self.usage_log, calls=1 + rec.get("retried", 0))
        return dict(rec, answered=True, guard=g, policy=pol, c_max=cp["c_max"], trace=tr, events=list(self.events))


# ----------------------------------------------------------------- step 42
def probe_ids(private: str, items: list, n: int = 50) -> list[str]:
    """The fixed probe set: n program-keyed items, chosen once by a hash keyed on the item set, then kept
    in <private>/probe.json so every day runs the same items."""
    path = os.path.join(private, "probe.json")
    if os.path.exists(path):
        return json.load(open(path))["ids"]
    key = hashlib.sha256("".join(sorted(i.id + i.question for i in items)).encode()).hexdigest()
    single = sorted((i.id for i in items if i.kind == "single"), key=lambda x: hashlib.sha256((key + x).encode()).hexdigest())
    ids = sorted(single[:n])
    json.dump(dict(ids=ids, created=dt.date.today().isoformat()), open(path, "w"), indent=1)
    return ids


def daily_probe(stack, private: str, baseline_dir: str, out_dir: str, *, n: int = 50, alpha: float = 0.01,
                manifest: dict | None = None) -> dict:
    """Run the probe against the pinned model and pair it with the baseline run on the same items.
    Alarm when the baseline wins significantly (exact paired test at α 0.01: a daily test at 0.05 would
    raise a false alarm about once in 20 days). It cannot see small drifts; the MDE says how small."""
    from app.ablate import marks, paired                                     # noqa: PLC0415
    from app.items import load_all                                           # noqa: PLC0415
    from app.run import load_run, run                                        # noqa: PLC0415
    items = load_all(private)
    ids = set(probe_ids(private, items, n))
    probe = [i for i in items if i.id in ids]
    recs = run(probe, stack, out_dir, dict(manifest or {}, probe=True), log_every=0)
    _, base = load_run(baseline_dir)
    b = {k: v for k, v in marks(items, base).items() if k in ids}
    t = marks(items, recs)
    pr = paired(b, t)
    res = dict(n=pr["n"], A_base=sum(v["A"] for v in b.values()), A_today=sum(v["A"] for v in t.values()), b=pr["b"],
               c=pr["c"], p=pr["p"], mde=pr["mde"], alpha=alpha, alarm=pr["b"] > pr["c"] and pr["p"] < alpha,
               model=getattr(stack.gen, "model_id", "?"), when=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"))
    json.dump(res, open(os.path.join(out_dir, "probe.json"), "w"), indent=1)
    return res


# ----------------------------------------------------------------- the drill (infrastructure)
class _Flaky(Model):
    """A stand-in route that fails its first `fail` calls with the given error, then answers."""

    def __init__(self, name: str, fail: int, error: str, answer: str = "Answer: About 41,000\nSources: T26-003"):
        super().__init__("claude-haiku-5-5")
        self.model_id, self.fail, self.error, self.answer, self.calls = name, fail, error, answer, 0

    def complete(self, system, tools, messages):
        self.calls += 1
        if self.calls <= self.fail:
            raise RuntimeError(self.error)
        return Turn([{"type": "text", "text": self.answer}], "end_turn", dict(input_tokens=420, output_tokens=12))


class _SlowReranker:
    """A stand-in reranker that takes `seconds` per call."""

    def __init__(self, seconds: float):
        self.seconds = seconds

    def score(self, q, texts):
        import numpy as np                                                   # noqa: PLC0415
        time.sleep(self.seconds)
        return np.zeros(len(texts))


def _toy_stack(reranker=None):
    from app.corpus import render                                            # noqa: PLC0415
    from app.run import Config, Stack                                        # noqa: PLC0415
    from app.toy import RECORDS                                              # noqa: PLC0415
    chunks = [dict(chunk_id=f"{r['RecallNumber']}#0", record_id=r["RecallNumber"], j=0, text=render(r)) for r in RECORDS]
    cfg = Config(name="toy", dense=False, rerank=reranker is not None, k=2, tau=0.0)
    return Stack(cfg, chunks, reranker=reranker, generator=None)


def drill() -> None:
    from app.toy import Q                                                    # noqa: PLC0415
    no_wait = lambda s: None                                                 # noqa: E731
    print("step 38  route 1 overloaded once, then answers:")
    p = Production(_toy_stack(), routes=[_Flaky("primary", 1, "HTTP 529: overloaded"), _Flaky("second", 0, "")], sleep=no_wait)
    r = p.ask(Q)
    print("         " + "\n         ".join(r["events"]) + f"\n         -> {r['output'].splitlines()[0]}")
    print("step 38  route 1 down (persistent), route 2 answers:")
    p = Production(_toy_stack(), routes=[_Flaky("primary", 9, "HTTP 401: unauthorized"), _Flaky("second", 0, "")], sleep=no_wait)
    r = p.ask(Q)
    print("         " + "\n         ".join(r["events"]) + f"\n         -> {r['output'].splitlines()[0]}")
    print("step 38  both routes down: the degraded answer:")
    p = Production(_toy_stack(), routes=[_Flaky("primary", 9, "HTTP 503"), _Flaky("second", 9, "HTTP 503")], sleep=no_wait)
    r = p.ask(Q)
    print("         " + "\n         ".join(r["events"]) + f"\n         -> {r['output']}")
    print("step 37  a reranker slower than its 600 ms deadline:")
    p = Production(_toy_stack(_SlowReranker(1.0)), routes=[_Flaky("primary", 0, "")])
    t = time.perf_counter()
    r = p.ask(Q)
    print("         " + "\n         ".join(r["events"]) + f"\n         -> answered in {(time.perf_counter() - t) * 1e3:.0f} ms, "
          f"context {r['context_records']} (fusion order)")
    print("step 40  input check and output policy:")
    for q in (Q, "Is it safe to keep using my Larkspur baby rocker?", "Can I sue the maker of my stroller?",
              "My email is someone@example.com; any crib recalls?"):
        g = scope_check(q)
        print(f"         {g['decision']:8s} ({g['reason']}{', verdict requested' if g.get('verdict_requested') else ''}): {q}")
    p = Production(_toy_stack(), routes=[_Flaky("primary", 0, "", answer="Answer: The rocker is safe to use now.\nSources: T26-003")])
    r = p.ask("Is it safe to keep using my Larkspur baby rocker?")
    print("         generator wrote a safety verdict: " + "; ".join(r["events"]) + f" -> {r['output'].splitlines()[0]}")
    c = caps(Q, [])
    print(f"step 39  caps (question 500, k 5, chunk 512, output 300): P_max {c['P_max']:,} tokens, c_max ${c['c_max']:.6f}; "
          f"budget alarm (β 1.2) at day 10 of 30 of a $10 month: $4.00 spent {budget_alarm(4.0, 10.0, 10, 30)['alarm']}, "
          f"$4.50 spent {budget_alarm(4.5, 10.0, 10, 30)['alarm']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("drill")
    gr = sub.add_parser("guardrails")
    gr.add_argument("--private", required=True)
    gr.add_argument("--corpus", required=True)
    for name in ("ask", "probe"):
        s = sub.add_parser(name)
        s.add_argument("--chunks", required=True)
        s.add_argument("--dense")
        s.add_argument("--reranker", default="cross-encoder/ms-marco-MiniLM-L6-v2")
        s.add_argument("--corpus", required=True)
        s.add_argument("--tau", type=float, default=0.5)
        s.add_argument("--stub", action="store_true")
        s.add_argument("--device")
        if name == "ask":
            s.add_argument("--question", required=True)
            s.add_argument("--rerank-timeout", type=float, default=0.6)
            s.add_argument("--fallback-url", default=os.environ.get("ANTHROPIC_FALLBACK_BASE_URL"),
                           help="a second Messages-API endpoint for the same model (step 38's second route)")
            s.add_argument("--usage-log", default="app_out/usage.jsonl")
        else:
            s.add_argument("--private", required=True)
            s.add_argument("--baseline", required=True)
            s.add_argument("--out", default=None)
            s.add_argument("--n", type=int, default=50)
    a = ap.parse_args()
    if a.cmd == "drill":
        drill()
    elif a.cmd == "guardrails":
        from app.corpus import load_corpus                                   # noqa: PLC0415
        from app.items import load_all                                       # noqa: PLC0415
        _, led = load_corpus(a.corpus)
        oos = json.load(open(OOS_PATH))["items"]
        g = guardrail_rates(load_all(a.private), oos, vocabulary(led))
        print(f"step 40  input check: false refusals {g['false_refusals']} of {g['n_in']} in-scope items "
              f"({100 * g['false_refusal_rate']:.1f}%); misses {g['misses']} of {g['n_out']} out-of-scope questions "
              f"({100 * g['miss_rate']:.1f}%)" + (f"; missed kinds: {', '.join(g['missed_kinds'])}" if g["missed_kinds"] else ""))
    else:
        from app.corpus import load_corpus                                   # noqa: PLC0415
        from app.run import Config, build_stack                              # noqa: PLC0415
        cfg = Config(name="probe" if a.cmd == "probe" else "production", dense=bool(a.dense), tau=a.tau, route=True)
        stack, man = build_stack(cfg, a.chunks, a.dense, a.reranker, stub=a.stub, device=a.device, corpus_dir=a.corpus)
        if a.cmd == "ask":
            from app.generate import GENERATOR, AnswerModel                  # noqa: PLC0415
            routes = None
            if isinstance(stack.gen, AnswerModel):
                routes = [AnswerModel(GENERATOR, stack.gen.api_key, retries=0)]
                if a.fallback_url:
                    routes.append(AnswerModel(GENERATOR, stack.gen.api_key, base_url=a.fallback_url, retries=0))
            _, led = load_corpus(a.corpus)
            rows, _ = load_corpus(a.corpus)
            untrusted = frozenset(r["id"] for r in rows if not r.get("provenance", {}).get("trusted", True))
            p = Production(stack, routes=routes, rerank_timeout=a.rerank_timeout, vocab=vocabulary(led),
                           untrusted=untrusted, usage_log=a.usage_log)
            r = p.ask(a.question)
            lines = r["output"].splitlines()
            src = lines[1].split(": ", 1)[-1].split(", ") if len(lines) > 1 else []
            print(lines[0] + (f"\nSources: {', '.join(src[:5])} … ({len(src)} records)" if len(src) > 5 else
                              ("\n" + "\n".join(lines[1:]) if len(lines) > 1 else "")))
            for e in r["events"]:
                print(f"  [log] {e}")
            print(f"  [input check] {r['guard']['decision']} ({r['guard']['reason']}); [output policy] "
                  f"{(r['policy'] or {}).get('decision', '-')}; cost ${r.get('cost', 0):.6f}"
                  + (f" (cap ${r['c_max']:.6f})" if "c_max" in r else ""))
        else:
            out = a.out or os.path.join(a.private, "runs", f"probe_{dt.date.today().isoformat()}")
            res = daily_probe(stack, a.private, a.baseline, out, n=a.n, manifest=man)
            print(f"step 42  probe {res['n']} items on {res['model']}: A {res['A_today']} today vs {res['A_base']} baseline; "
                  f"b {res['b']} c {res['c']}, exact p {res['p']:.3g} (α {res['alpha']}), MDE "
                  + ("— (no discordant items)" if res["mde"] != res["mde"] else f"{res['mde']:.3f}") + ": "
                  + ("ALARM — read the lost items and rerun the full set" if res["alarm"] else "no alarm"))
