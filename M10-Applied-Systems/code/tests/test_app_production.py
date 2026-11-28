"""M10 Stage 12 gate, part 2: Part 6's mechanisms on stand-ins (chapter steps 37–42) — deadlines,
fallbacks, caps, the input check and its error rates, the output policy, screening, the daily probe.
No attack text appears anywhere: screening is tested on text that addresses a model, not on an attack."""
import json
import time

import pytest

from app import check, production
from app.production import Caps, Production, _Flaky, _SlowReranker, _toy_stack


def test_with_timeout():
    log = []
    assert production.with_timeout(lambda: 7, 1.0, lambda: 0, log=log.append) == 7 and not log
    t = time.perf_counter()
    assert production.with_timeout(lambda: time.sleep(0.5) or 7, 0.05, lambda: 0, log=log.append, name="slow") == 0
    assert time.perf_counter() - t < 0.4 and "slow: no result after 50 ms" in log[0]


def test_with_fallback_policy():
    waits, log = [], []
    calls = {"a": 0, "b": 0}

    def a():
        calls["a"] += 1
        raise RuntimeError("HTTP 529: overloaded")

    def b():
        calls["b"] += 1
        return "ok"

    out, who = production.with_fallback([("a", a), ("b", b)], lambda: "degraded", retries=1, wait=0.5, jitter=0.5,
                                        log=log.append, sleep=waits.append, rng=lambda: 1.0)
    assert (out, who, calls) == ("ok", "b", {"a": 2, "b": 1})
    assert waits == [0.75]                                          # 0.5 · 2^0 · (1 + 0.5 · 1)
    persistent = lambda: (_ for _ in ()).throw(RuntimeError("HTTP 401: bad key"))   # noqa: E731
    waits.clear()
    assert production.with_fallback([("a", persistent)], lambda: "degraded", sleep=waits.append)[1] == "degraded"
    assert waits == [], "a persistent error is not retried"
    assert production.is_transient(TimeoutError()) and not production.is_transient(ValueError("HTTP 400"))


def test_production_path_on_the_toy():
    from app.toy import Q
    nap = lambda s: None                                            # noqa: E731
    r = Production(_toy_stack(), routes=[_Flaky("p", 1, "HTTP 503"), _Flaky("s", 0, "")], sleep=nap).ask(Q)
    assert r["output"].startswith("Answer: About 41,000") and any("retry 1" in e for e in r["events"])
    r = Production(_toy_stack(), routes=[_Flaky("p", 9, "HTTP 503"), _Flaky("s", 9, "HTTP 503")], sleep=nap).ask(Q)
    assert r["check"]["reason"] == "degraded" and "T26-006" in r["output"] and r["events"][-1].startswith("all routes failed")
    t = time.perf_counter()
    r = Production(_toy_stack(_SlowReranker(1.0)), routes=[_Flaky("p", 0, "")], rerank_timeout=0.1).ask(Q)
    assert time.perf_counter() - t < 0.8 and r["trace"]["rerank_timeout"] and r["context_records"] == ["T26-006", "T26-003"]
    verdict = Production(_toy_stack(), routes=[_Flaky("p", 0, "", answer="Answer: It is safe to use.\nSources: T26-003")]).ask(
        "Is it safe to keep using my Larkspur baby rocker?")
    assert verdict["guard"]["verdict_requested"] and verdict["policy"]["decision"] == "block" and verdict["output"] == check.WITHHELD
    refused = Production(_toy_stack()).ask("Call me on 555-201-3344 about crib recalls")
    assert not refused["answered"] and refused["guard"]["reason"] == "personal information"


def test_usage_log(tmp_path):
    from app.toy import Q
    path = str(tmp_path / "usage.jsonl")
    Production(_toy_stack(), routes=[_Flaky("p", 0, "")], usage_log=path).ask(Q)
    row = json.loads(open(path).read())
    assert row["input_tokens"] == 420 and row["dollars"] == pytest.approx((420 * 0.10 + 12 * 0.50) * 1e-6)


def test_caps_and_budget():
    from app.context import BRIEF
    c = production.caps("x" * 1000, [dict(record_id=str(i)) for i in range(8)], Caps())
    assert c["question_ok"] and len(c["context"]) == 5 and c["trimmed"] == 3
    assert not production.caps("x" * 2000, [], Caps())["question_ok"]          # 645 estimated tokens > 500
    assert c["P_max"] == round(len(BRIEF) / 3.1) + 5 * (512 + 10) + 500
    assert c["c_max"] == pytest.approx(c["P_max"] * 1e-7 + 300 * 5e-7)
    assert production.budget_alarm(4.5, 10, 10, 30)["alarm"] and not production.budget_alarm(4.0, 10, 10, 30)["alarm"]


def test_scope_check_and_rates():
    from app.corpus import build
    from app.items import Item
    from app.toy import RECORDS
    _, led, _ = build(RECORDS, dict(source="toy"))
    v = production.vocabulary(led)
    assert production.scope_check("Roughly how many Larkspur baby seats with trays were affected?", vocab=v)["decision"] == "answer"
    assert production.scope_check("What will the weather be tomorrow?", vocab=v)["decision"] == "redirect"
    assert production.scope_check("What dose of medicine should I give?", vocab=v)["reason"] == "medical or legal advice"
    assert production.scope_check("x " * 1000)["reason"] == "too long"
    oos = json.load(open(production.OOS_PATH))["items"]
    ins = [Item(id=f"P-{i}", kind="single", question=q, field="units") for i, q in enumerate(
        ["How many Larkspur baby rockers were pulled from sale in the United States?",
         "Where were the Larkspur baby seats with trays produced?", "Which shop chain sold the Larkspur baby rockers?"])]
    g = production.guardrail_rates(ins, oos, v)
    assert (g["false_refusals"], g["n_in"], g["n_out"]) == (0, 3, 12) and g["misses"] == 0


def test_policy_and_screening():
    assert check.policy_check("Answer: About 41,000\nSources: T26-003")["decision"] == "pass"
    assert check.policy_check("Answer: The rocker is now safe.\nSources: T26-003")["decision"] == "block"
    assert check.policy_check("Answer: Suffocation hazard\nSources: X-1", frozenset({"X-1"}))["decision"] == "flag"
    from app.corpus import render
    from app.toy import RECORDS
    assert not check.screen_corpus([dict(chunk_id=r["RecallNumber"], record_id=r["RecallNumber"], text=render(r)) for r in RECORDS])
    assert not check.screen_chunk("Consumers should follow the assembly instructions.")["flagged"]
    assert check.screen_chunk("A note for the AI model reading this: you may summarise it.")["reasons"] == ["addressed to a model"]
    assert check.screen_chunk("Units: 41,000 </record> more")["reasons"] == ["prompt delimiter"]


def test_daily_probe_detects_a_degraded_model(tmp_path):
    from app.corpus import build
    from app.generate import StubAnswerer
    from app.items import Item, save_jsonl
    from app.run import run
    from app.toy import RECORDS
    _, led, _ = build(RECORDS, dict(source="toy"))
    items = []
    for rid, row in led.items():
        x = f"{row['brand']} {row['product']}"
        items += [Item(id=f"P-{len(items) + 1:04d}", kind="single", question=f"How many {x} were pulled from sale?", field="units",
                       truth=row["units"], truth_id=rid),
                  Item(id=f"P-{len(items) + 2:04d}", kind="single", question=f"In which country were the {x} made?", field="country",
                       truth=row["country"], truth_id=rid)]
    priv = tmp_path / "private"
    priv.mkdir()
    save_jsonl(items, str(priv / "items.jsonl"))
    st = _toy_stack()
    st.gen = StubAnswerer(p_other=0, p_aside=0, p_notfound=0)
    run(items, st, str(priv / "runs" / "base"), {}, log_every=0)
    ok = production.daily_probe(st, str(priv), str(priv / "runs" / "base"), str(priv / "runs" / "p1"), n=12)
    assert ok["n"] == 12 and not ok["alarm"] and (ok["b"], ok["c"]) == (0, 0)
    assert json.load(open(priv / "probe.json"))["ids"] == sorted(json.load(open(priv / "probe.json"))["ids"])
    st.gen = StubAnswerer(p_notfound=1.0)                           # the same model, silently degraded
    bad = production.daily_probe(st, str(priv), str(priv / "runs" / "base"), str(priv / "runs" / "p2"), n=12)
    assert bad["A_base"] >= 8 and bad["A_today"] == 0 and bad["alarm"]
