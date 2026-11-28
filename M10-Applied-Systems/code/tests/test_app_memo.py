"""M10 Stage 12 gate, part 3: step 45's score, the decision memo built from real (stand-in) runs, the
success criterion's checks, and the traced pass (the chapter's q through every file)."""
import json

import pytest

from app import memo

pytest.importorskip("torch")
pytest.importorskip("transformers")


def test_step45_numbers():
    r = memo.score_workflow(2.50, 50, 0.8, 0.000217, p=0.863, p_lo=0.820)
    assert round(r["p_star"], 3) == 0.800 and round(r["net"], 2) == 0.79 and round(r["net_month"], -2) == 31_500
    assert r["clears"]
    assert round(memo.score_workflow(2.50, 50, 0.5, 0.0)["p_star"], 3) == 0.909
    assert round(memo.score_workflow(50, 500, 0.95, 1.0)["p_star"], 3) == 0.347
    assert not memo.score_workflow(2.50, 50, 0.5, 0.000217, p=0.863, p_lo=0.820)["clears"]


def test_check_complete():
    assert memo.check_complete(dict(a=1, b=dict(c="x", d=[1]))) == []
    assert memo.check_complete(dict(a="", b=dict(c=None, d=[]), e=[dict(f={})])) == ["a", "b.c", "b.d", "e[0].f"]


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """A 600-record synthetic corpus, a small item set, the stand-in models, and five runs."""
    from app import alternatives, chunk, corpus, data, dense, items, smoke_models
    from app.generate import StubAnswerer
    from app.run import Config, build_stack, run
    d = tmp_path_factory.mktemp("memo")
    out, priv = d / "out", d / "private"
    rows, led, _ = corpus.build(data.synthetic(600, 5), dict(source="synthetic"))
    corpus.write(rows, led, str(out), {})
    for name, kw in (("record", dict(W_max=160)), ("fixed", dict(W=60, O=0))):
        ch, _ = chunk.chunk_corpus(rows, name, chunk.word_spans, **kw)
        chunk.save(ch, str(out / f"chunks_{name}.jsonl"), {})
    p = smoke_models.make([r["text"] for r in rows], str(d / "models"))
    emb = dense.Embedder(p["encoder"], device="cpu")
    for name in ("record", "fixed"):
        dense.build_matrix(emb, chunk.load(str(out / f"chunks_{name}.jsonl")), str(d / f"dense_{name}"), log_every=0)
    its, _ = items.generate(rows, led, "memo", n_single=60, n_free=0)
    its += items.counting_items(led, "memo", 3)
    priv.mkdir()
    items.save_jsonl(its, str(priv / "items.jsonl"))
    rd = priv / "runs"
    for name, chunks, kw in (("full", "record", {}), ("fixed", "fixed", {}), ("norerank", "record", dict(rerank=False)),
                             ("routed", "record", dict(route=True))):
        st, man = build_stack(Config(name=name, tau=0.0, **kw), str(out / f"chunks_{chunks}.jsonl"), str(d / f"dense_{chunks}"),
                              p["reranker"], stub=True, device="cpu", corpus_dir=str(out))
        run(its, st, str(rd / name), man, log_every=0)
    alternatives.closed_book(its, StubAnswerer(), str(rd / "closed"), dict(name="closed"))
    return dict(private=str(priv), corpus=str(out), chunks=str(out / "chunks_record.jsonl"),
                runs={n: str(rd / n) for n in ("full", "fixed", "norerank", "routed", "closed", "agent")})


def test_memo_from_runs(runs):
    ev = memo.gather(runs["private"], runs["corpus"], runs["chunks"], runs["runs"])
    assert "agent" not in ev["runs"], "a missing run is skipped, not invented"
    m = memo.decide(ev)
    assert memo.check_complete(m) == [], memo.check_complete(m)
    assert m["decision"].startswith("A retrieval workflow") and "structured-query route" in m["decision"]
    assert ev["reconcile"]["equal"] and ev["chunking"]["n"] == ev["runs"]["full"]["n"]
    names = [r["question"] for r in m["procedure"]]
    assert names[:5] == ["1. Already known (closed book)?", "2. Fits, and cheaper to paste?",
                         "3. Answer is a function of many records?", "4. Route fixed in advance?",
                         "5. Remaining failures are behaviour, at volume?"]
    assert m["procedure"][3]["measured"] == "not measured (run Stage 10)"
    res = dict((n, ok) for n, ok, _ in memo.criterion(ev, m))
    for k in ("scores with Wilson intervals for every run", "the two-by-two", "Holm decisions on the ablation family",
              "latency at median and p95", "the chunking comparison with its paired test",
              "predicted cost equals the usage sum", "the memo has no empty field"):
        assert res[k], k
    md = memo.render(m)
    assert md.count("\n## ") >= 12 and "P-0" not in md, "the memo holds aggregates, never an item"
    json.dumps(m)


def test_traced_pass(tmp_path):
    from app import smoke_models, traced_pass
    from app.corpus import render
    from app.toy import RECORDS
    p = smoke_models.make([render(r) for r in RECORDS], str(tmp_path / "models"))
    r = traced_pass.trace(p["encoder"], p["reranker"], stub=True, device="cpu", tau=0.0)
    assert r["lexical"] == [("T26-006", 2.8082), ("T26-003", 2.6992)] and r["count"] == 4 and r["same"]
    assert len(r["context"]) == 2 and set(r["shortlist"]) >= {"T26-003", "T26-006"}
