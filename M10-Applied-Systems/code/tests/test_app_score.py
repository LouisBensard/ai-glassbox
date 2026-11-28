"""M10 Stage 7 gate: normalisation, the three scores (step 24), the two-by-two and headroom (step 25),
and a whole run plus its report on synthetic data (stub generator and stub judge: no network)."""
import json
import os

import pytest

from app import score
from app.items import Item


@pytest.mark.parametrize("field,text,want", [
    ("units", "About 41,000", 41000), ("units", "41,000 units", 41000), ("units", "about 1.2 million", 1_200_000),
    ("units", "not found", None), ("incidents", "two reports", 2), ("incidents", "12", 12),
    ("month", "February 2026", "2026-02"), ("month", "Feb 2026", "2026-02"), ("month", "2026-02", "2026-02"),
    ("month", "12 Feb 2026", "2026-02"), ("remedy", "A full refund.", "refund"), ("remedy", "Their money back", "refund"),
    ("remedy", "Free repair kit", "repair"), ("remedy", "A replacement", "replace"), ("country", "Made in China.", "china"),
    ("country", "USA", "united states"), ("retailer", "Nestwell stores nationwide", "nestwell"),
    ("retailer", "Amazon.com", "amazon"), ("retailer", "The Corner Depot", "corner depot")])
def test_norm(field, text, want):
    assert score.norm(field, text) == want


def _item(**kw):
    return Item(id="P-0001", kind="single", question="q", field="units", truth=41000, truth_id="T26-003", **kw)


@pytest.mark.parametrize("answer,src,R,A,C", [("About 41,000", "T26-003", 1, 1, 1), ("43,300", "T26-003", 1, 0, 1),
                                              ("2,300", "T26-003", 1, 0, 1), ("41,000", "T26-006", 1, 1, 0),
                                              ("26,000", "T26-006", 1, 0, 0), ("not found", "none", 1, 0, 0)])
def test_step24_table(answer, src, R, A, C):
    rec = dict(output=f"Answer: {answer}\nSources: {src}", context_records=["T26-003", "T26-006"], check={"passed": True})
    s = score.three_scores(_item(), rec)
    assert (s["R"], s["A"], s["C"]) == (R, A, C)


def test_step25_illustrative_counts():
    rows = [dict(R=1, A=1)] * 255 + [dict(R=1, A=0)] * 27 + [dict(R=0, A=1)] * 4 + [dict(R=0, A=0)] * 14
    t = score.two_by_two(rows)
    h = score.headroom(t)
    assert (t["n11"], t["n10"], t["n01"], t["n00"]) == (255, 27, 4, 14)
    assert round(t["p_right_hit"], 3) == 0.904 and round(t["p_right_miss"], 3) == 0.222
    assert round(h["retrieval"], 1) == 12.3 and h["generation"] == 27
    assert h["recomposed"] == pytest.approx(259 / 300) == pytest.approx(h["a_bar"])
    s = score.summarise([dict(R=1, A=1, C=1)] * 282 + [dict(R=0, A=0, C=0)] * 18, keys=("R",))
    assert (round(s["R"]["lo"], 3), round(s["R"]["hi"], 3)) == (0.907, 0.962)     # step 24's first row


def test_kappa():
    assert score.kappa(["pass", "fail"] * 5, ["pass", "fail"] * 5) == 1.0
    assert score.kappa(["pass", "pass", "fail", "fail"], ["pass", "fail", "pass", "fail"]) == pytest.approx(0.0)
    assert score.kappa([], []) is None


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from app import chunk, corpus, data, dense, items, smoke_models, validate
    d = tmp_path_factory.mktemp("stack")
    rows, led, _ = corpus.build(data.synthetic(900, 51), dict(source="synthetic"))
    corpus.write(rows, led, str(d / "out"), {})
    ch, _ = chunk.chunk_corpus(rows, "record", chunk.word_spans, W_max=160)
    chunk.save(ch, str(d / "out" / "chunks_record.jsonl"), {})
    paths = smoke_models.make([r["text"] for r in rows], str(d / "models"))
    dense.build_matrix(dense.Embedder(paths["encoder"], device="cpu"), ch, str(d / "dense"), log_every=0)
    priv = d / "private"
    its, _ = items.generate(rows, led, "t", n_single=60, n_free=4, canary="M10-CANARY-t")
    its += items.counting_items(led, "t", 3, "M10-CANARY-t")
    items.save_jsonl(its, str(priv / "items.jsonl"))
    items.save_jsonl(items.smoke_handwritten(rows, led, "t", 5, "M10-CANARY-t", {i.truth_id for i in its}),
                     str(priv / "handwritten.jsonl"))
    hw = items.load_jsonl(str(priv / "handwritten.jsonl"))
    validate.fill_truth(hw, led)
    items.save_jsonl(hw, str(priv / "handwritten.jsonl"))
    return d, paths, priv


def test_run_and_report(built, capsys):
    from app import report, run
    from app.items import load_all
    d, paths, priv = built
    cfg = run.Config(name="t-full", tau=0.0)
    stack, man = run.build_stack(cfg, str(d / "out" / "chunks_record.jsonl"), str(d / "dense"), paths["reranker"],
                                 stub=True, device="cpu")
    its = load_all(str(priv))
    recs = run.run(its, stack, str(priv / "runs" / "t-full"), man, log_every=0)
    assert len(recs) == len(its) == 60 + 4 + 3 + 5
    assert set(recs[0]["timings_ms"]) >= {"embed", "lexical", "dense", "fuse", "rerank", "select", "assemble",
                                          "generate", "check"}
    m = json.load(open(priv / "runs" / "t-full" / "manifest.json"))
    assert m["chunks_sha256"] and m["brief_sha256"] and m["app_code_sha256"] and m["config"]["tau"] == 0.0
    assert m["usage"]["estimated"] and m["cost"] > 0
    capsys.readouterr()
    out = report.report(str(priv), [str(priv / "runs" / "t-full")], stub_judge=True)
    printed = capsys.readouterr().out
    assert "two-by-two" in printed and "latency, ms" in printed and "Wilson" in printed
    assert all(i.question not in printed for i in its)                            # no item is printed
    assert os.path.exists(priv / "report" / "t-full" / "cells.md")
    t = out["t-full"]["two_by_two"]
    assert t["n"] == 60 and t["n11"] + t["n10"] + t["n01"] + t["n00"] == 60


def test_run_refuses_a_matrix_built_from_other_chunks(built):
    from app import chunk, run
    from app.chunk import load
    d, paths, _ = built
    ch = load(str(d / "out" / "chunks_record.jsonl"))
    chunk.save(ch[:-1], str(d / "out" / "chunks_short.jsonl"), {})
    with pytest.raises(SystemExit, match="other chunks"):
        run.build_stack(run.Config(), str(d / "out" / "chunks_short.jsonl"), str(d / "dense"), paths["reranker"],
                        stub=True, device="cpu")


def test_lexical_only_and_no_rerank_configs(built):
    from app import run
    from app.items import load_all
    d, paths, priv = built
    its = load_all(str(priv))[:10]
    for cfg in (run.Config(name="lex", dense=False, rerank=False), run.Config(name="dense", lexical=False, rerank=False)):
        stack, man = run.build_stack(cfg, str(d / "out" / "chunks_record.jsonl"), str(d / "dense"), None,
                                     stub=True, device="cpu")
        recs = run.run(its, stack, str(priv / "runs" / cfg.name), man, log_every=0)
        assert all(len(r["context_chunks"]) == 5 and "rerank" not in r["timings_ms"] for r in recs)
        assert not any(r["abstained"] for r in recs)                               # nothing to threshold
