"""M10 Stage 12 gate, part 1: the cost and latency arithmetic of chapter steps 2, 3, 17, 35, 37, 39 and 43,
reproduced from app/prices.json, and the cost check of the success criterion."""
import json
import math

import pytest

from app import cost

P = cost.load_prices()


def test_prices_file_matches_m8_wrapper():
    """Two price tables exist (M8's agent/models.py and prices.json); the cost check needs them to agree."""
    from agent.models import CACHE_WRITE, PRICES
    for mid, (cin, cout, read) in PRICES.items():
        p = P["models"][mid]
        assert (p["input"], p["output"]) == (cin, cout)
        assert p["cache_read"] == pytest.approx(cin * read) and p["cache_write_5m"] == pytest.approx(cin * CACHE_WRITE)


def test_step2_table():
    a = cost.architecture_costs(P)
    by = {r["design"]: r for r in a["rows"]}
    expect = {"closed-book": (170, 0.000037), "retrieval, local search models": (1_920, 0.000212),
              "retrieval, bought search models": (1_920, 0.0005832), "stuff the newest year to date, cached": (95_370, 0.0009755),
              "agent, 3 calls": (7_200, 0.000795), "stuff the last 12 months, cached": (109_370, 0.0055775),
              "stuff the last 12 months, uncached": (109_370, 0.054785)}
    for k, (tok, usd) in expect.items():
        assert by[k]["prompt"] == tok and by[k]["per_q"] == pytest.approx(usd, rel=1e-9), k
    assert by["fine-tuned, self-hosted on one H100"]["per_month"] == pytest.approx(2_117)
    assert by["fine-tuned, self-hosted on one H100"]["per_q"] == pytest.approx(0.052925)
    assert by["stuff the whole corpus"]["per_q"] is None and by["stuff the whole corpus"]["prompt"] == 3_430_170
    assert round(a["C_star"]) == 18_850 and a["V_star"] == pytest.approx(9.99e6, rel=2e-3)
    assert by["retrieval, local search models"]["per_month"] == pytest.approx(8.48)


def test_price_step_bills_the_whole_request_at_the_higher_tier():
    lo, hi = cost.call_cost(P, "claude-haiku-5-5", 95_000, 0), cost.call_cost(P, "claude-haiku-5-5", 110_000, 0)
    assert lo == pytest.approx(0.0095) and hi == pytest.approx(0.055)          # 16% more tokens, 479% more dollars
    assert cost.call_cost(P, "claude-haiku-5-5", 1_970, 40, batch=True) == pytest.approx(0.000217 / 2)


def test_step3_and_step37_latency():
    lb = cost.latency_budget()
    d = {r["design"]: r["ms"] for r in lb["designs"]}
    assert round(d["retrieval, end to end"]) == 1_308 and round(d["closed-book"]) == 973
    assert round(d["retrieval without the reranker"]) == 982 and round(d["agent, 3 calls"] / 10) == 315
    assert cost.t_rerank(0.6e9) == pytest.approx(8.88)
    assert lb["median_total"] == pytest.approx(1_310.1) and lb["p95_bound"] == pytest.approx(2_377.2)
    assert lb["fits"] and round(lb["margin"]) == 623
    assert (lb["search_in_sequence"], lb["search_in_parallel"]) == (9, 6)
    assert round(lb["perceived"]) == 1_036 and round(100 * lb["generation_share_p95"]) == 63


def test_step17_flops():
    f = {r["scorer"].split(",")[0].split(" (")[0]: r for r in cost.scoring_flops()}
    assert f["bi-encoder"]["flops"] == pytest.approx(1.3435e9, rel=1e-3)
    rows = cost.scoring_flops()
    assert rows[3]["flops"] == pytest.approx(3.36e11, rel=1e-3) and rows[4]["flops"] == pytest.approx(1.65e14, rel=3e-3)
    assert rows[5]["flops"] == pytest.approx(8.88e12) and round(rows[4]["seconds"]) == 165


def test_step35_cache_table():
    c = cost.cache_costs(P)
    assert (c["F"], c["P_var"], c["cacheable"], c["brief_cacheable"]) == (3_150, 1_820, True, False)
    assert c["p_miss"] == pytest.approx(0.0098, abs=1e-4) and round(c["misses_per_month"]) == 390
    r = {x["layout"]: x for x in c["rows"]}
    assert r["no examples (as built)"]["per_month"] == pytest.approx(8.68)
    assert r["examples, varying text before them (no hits)"]["per_month"] == pytest.approx(20.68)
    assert r["examples first, hit"]["per_q"] == pytest.approx(0.0002335)
    assert r["examples first, miss"]["per_q"] == pytest.approx(0.000596, abs=1e-6)
    assert round(r["examples first, blended"]["per_month"], 2) == 9.48
    assert round(c["examples_cost_month_cached"], 2) == 0.80 and round(c["examples_cost_month_uncached"], 2) == 12.00


def test_step39_routing_and_step43_table():
    big = cost.call_cost(P, "claude-sonnet-5-5", 1_970, 40)
    assert big == pytest.approx(0.00434) and cost.routing_blend(0.000217, big, 0.05) == pytest.approx(0.000423, abs=1e-6)
    b = cost.build_vs_buy(P)
    r = {x["layer"]: x for x in b["rows"]}
    assert r["generator"]["build_month"] == pytest.approx(2_117) and r["generator"]["buy_month"] == pytest.approx(8.68)
    assert r["generator"]["verdict"] == "buy" and r["reranker"]["buy_month"] == pytest.approx(14.80)
    assert r["embedding model"]["buy_month"] == pytest.approx(0.048) and "$0.21 once" in r["embedding model"]["buy"]
    assert "15.1 MB" in r["vector store"]["build"] and b["token_bill_max"] < 25 and round(b["hour_vs_bill"]) == 6


def _run(tmp_path, recs, name="full"):
    d = tmp_path / name
    d.mkdir()
    with open(d / "outputs.jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    json.dump(dict(config=dict(name=name, k=5), generator="claude-haiku-5-5", usage=dict(estimated=False),
                   cost=sum(r["cost"] for r in recs)), open(d / "manifest.json", "w"))
    return str(d)


def test_reconcile_catches_an_uncounted_retry(tmp_path):
    from agent.models import Model
    m = Model("claude-haiku-5-5")
    u1, u2 = dict(input_tokens=1_970, output_tokens=40), dict(input_tokens=3_940, output_tokens=75)   # u2: a retry
    recs = [dict(id="a", usage=u1, cost=m.cost(u1), retried=False), dict(id="b", usage=u2, cost=m.cost(u2), retried=True),
            dict(id="c", usage={}, cost=0.0, retried=False)]                                          # routed: no call
    r = cost.reconcile(_run(tmp_path, recs), P)
    assert r["equal"] and r["n_calls"] == 3 and r["recorded"] == pytest.approx(0.000217 + 0.0004315)
    recs[1]["cost"] = m.cost(dict(input_tokens=1_970, output_tokens=40))                             # the retry's dollars lost
    assert not cost.reconcile(_run(tmp_path, recs, "lost"), P)["equal"]


def test_log_usage_appends(tmp_path):
    path = str(tmp_path / "usage.jsonl")
    row = cost.log_usage(dict(input_tokens=1_970, output_tokens=40), model="claude-haiku-5-5", prices=P, path=path, calls=1)
    cost.log_usage(dict(input_tokens=100, output_tokens=5, cache_read_input_tokens=600), model="claude-haiku-5-5", prices=P, path=path)
    lines = [json.loads(x) for x in open(path)]
    assert len(lines) == 2 and row["dollars"] == pytest.approx(0.000217)
    assert lines[1]["dollars"] == pytest.approx((100 * 0.10 + 5 * 0.50 + 600 * 0.01) * 1e-6)
    assert not any(k in lines[0] for k in ("question", "text")), "the usage log holds counts, not questions"


def test_step2_inputs_are_free_parameters():
    """The measured mode is the same arithmetic: P and calls replace I + Q + k·s and one call."""
    a = cost.architecture_costs(P, P_retrieve=2_000, calls=1.02, O=38)
    assert a["c_retrieve"] == pytest.approx(1.02 * (2_000 * 1e-7 + 38 * 5e-7))
    assert not math.isnan(a["C_star"])
