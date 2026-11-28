"""M10 Stage 10 gate: the closed-book baseline (step 1), and the agent comparison (steps 5–6) through
M8's loop and MCP client against the recall tool server. No network and no key: stand-in models."""
import json

import pytest

from app import alternatives, mcp_recalls
from app.items import Item

pytest.importorskip("torch")
pytest.importorskip("transformers")


def test_a_and_h():
    items = [Item(id=f"P-{i}", kind="single", question="q", field="units", truth=100, truth_id="R") for i in range(4)]
    recs = [dict(id="P-0", output="Answer: 100\nSources: R", context_records=["R"]),
            dict(id="P-1", output="Answer: 250\nSources: R", context_records=["R"]),          # given and wrong: h
            dict(id="P-2", output="Answer: not found\nSources: none", context_records=[]),   # abstained: neither
            dict(id="P-3", output="I am not sure.", context_records=[])]                     # unreadable: no answer given
    r = alternatives.a_h(items, recs)
    assert (r["n"], r["a"], r["h"]) == (4, 1, 1)


def test_closed_book_with_the_stub(tmp_path):
    from app.generate import StubAnswerer
    items = [Item(id="P-1", kind="single", question="How many Larkspur baby rockers were pulled from sale?",
                  field="units", truth=41000, truth_id="T26-003")]
    recs = alternatives.closed_book(items, StubAnswerer(), str(tmp_path / "closed"), dict(name="closed"))
    assert recs[0]["context_records"] == [] and alternatives.a_h(items, recs) == dict(n=1, a=0, h=0, a_rate=0.0, h_rate=0.0)
    m = json.load(open(tmp_path / "closed" / "manifest.json"))
    assert m["config"]["name"] == "closed" and m["brief_sha256"]


@pytest.fixture(scope="module")
def stack_files(tmp_path_factory):
    from app import chunk, corpus, data, dense, items, smoke_models
    d = tmp_path_factory.mktemp("agent")
    rows, led, _ = corpus.build(data.synthetic(600, 71), dict(source="synthetic"))
    corpus.write(rows, led, str(d / "out"), {})
    ch, _ = chunk.chunk_corpus(rows, "record", chunk.word_spans, W_max=160)
    chunk.save(ch, str(d / "out" / "chunks.jsonl"), {})
    p = smoke_models.make([r["text"] for r in rows], str(d / "models"))
    dense.build_matrix(dense.Embedder(p["encoder"], device="cpu"), ch, str(d / "dense"), log_every=0)
    its, _ = items.generate(rows, led, "a", n_single=6, n_free=0)
    its += items.counting_items(led, "a", 2)
    return d, p, its, led


def test_server_protocol_errors(stack_files):
    d, p, _, _ = stack_files
    tools = mcp_recalls.Tools(str(d / "out" / "chunks.jsonl"), str(d / "dense"), p["reranker"], str(d / "out"), "cpu")
    meta = {"_meta": {mcp_recalls.K_VERSION: mcp_recalls.PROTOCOL}}
    assert mcp_recalls.handle(dict(jsonrpc="2.0", id=1, method="tools/list", params={}), tools)["error"]["code"] == -32602
    old = {"_meta": {mcp_recalls.K_VERSION: "2025-11-25"}}
    assert mcp_recalls.handle(dict(jsonrpc="2.0", id=2, method="tools/list", params=old), tools)["error"]["code"] == -32022
    lst = mcp_recalls.handle(dict(jsonrpc="2.0", id=3, method="tools/list", params=meta), tools)["result"]["tools"]
    assert [t["name"] for t in lst] == ["search_recalls", "count_recalls"]
    bad = mcp_recalls.handle(dict(jsonrpc="2.0", id=4, method="tools/call",
                                  params=dict(meta, name="count_recalls", arguments={"colour": "red"})), tools)
    assert bad["result"]["isError"] and "unexpected property" in bad["result"]["content"][0]["text"]
    yr = mcp_recalls.handle(dict(jsonrpc="2.0", id=5, method="tools/call",
                                 params=dict(meta, name="count_recalls", arguments={"year": "last year"})), tools)
    assert yr["result"]["isError"]
    assert mcp_recalls.handle(dict(jsonrpc="2.0", method="notifications/x"), tools) is None


def test_agent_through_m8_loop(stack_files, tmp_path):
    pytest.importorskip("agent.loop")
    from app.score import three_scores
    d, p, its, led = stack_files
    cmd = mcp_recalls.server_command(str(d / "out" / "chunks.jsonl"), str(d / "dense"), p["reranker"], str(d / "out"), "cpu")
    recs = alternatives.agent(its, mcp_recalls.RecallScripted(), cmd, str(tmp_path / "agent"), dict(name="agent"))
    assert len(recs) == len(its) and all(r["trace"]["stop"] == "answered" and r["trace"]["turns"] == 2 for r in recs)
    by = {r["id"]: r for r in recs}
    for it in its:
        r = by[it.id]
        assert r["context_records"], "the records the tools returned are the agent's context"
        if it.kind == "counting":
            assert r["trace"]["calls"] == ["count_recalls"] and three_scores(it, r)["A"] == 1
        else:
            assert r["trace"]["calls"] == ["search_recalls"] and len(r["context_records"]) <= 5
    m = json.load(open(tmp_path / "agent" / "manifest.json"))
    assert m["n_items"] == len(its) and m["usage"]["estimated"]
