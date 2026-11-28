"""M10 Stage 3 gate: the keyword index (step 9) and BM25 (step 15), against the chapter's numbers."""
import math
import random

import pytest

from app import lexical
from app.corpus import render
from app.toy import Q, Q_COUNT, RECORDS

CHUNKS = [dict(chunk_id=r["RecallNumber"], record_id=r["RecallNumber"], text=render(r)) for r in RECORDS]
IDX = lexical.build_index(CHUNKS)


def test_stop_list_and_terms():
    assert len(lexical.STOP) == 31
    assert lexical.terms(Q) == ["larkspur", "baby", "rockers", "pulled", "sale", "united", "states"]


def test_step9_index():
    assert IDX.lengths == [62, 59, 73, 58, 57, 64]
    assert IDX.N == 6 and IDX.avgdl == pytest.approx(373 / 6)
    assert IDX.postings["larkspur"] == [(2, 2), (5, 2)] and IDX.postings["baby"] == [(2, 2), (5, 2)]
    assert all(w not in IDX.postings for w in ("rockers", "pulled", "sale", "united", "states"))
    assert "rocker" in IDX.postings and "units" in IDX.postings      # why stemming would hurt (step 9)


def test_step15_bm25():
    assert lexical.idf(6, 2) == pytest.approx(math.log(2.8))
    res = lexical.search(IDX, Q)
    assert [(c, round(s, 4)) for c, _, s in res] == [("T26-006", 2.8082), ("T26-003", 2.6992)]


def test_step28_counting_question_through_keyword_search():
    top = lexical.search(IDX, Q_COUNT, k=2)
    assert [(c, round(s, 3)) for c, _, s in top] == [("T26-004", 0.530), ("T26-001", 0.517)]


def test_saturation_and_bounds():
    f = [tf * (lexical.K1 + 1) / (tf + lexical.K1) for tf in (1, 2, 3, 10, 100)]
    assert [round(x, 3) for x in f] == [1.0, 1.375, 1.571, 1.964, 2.174]
    assert all(x < lexical.K1 + 1 for x in f)


def test_postings_bm25_equals_brute_force():
    """The postings computation touches only chunks containing a question term;
    it must equal the formula applied to every chunk."""
    rng = random.Random(1)
    vocab = [f"w{i}" for i in range(40)]
    docs = [dict(chunk_id=f"c{i}", record_id=f"r{i}", text=" ".join(rng.choices(vocab, k=rng.randrange(5, 60))))
            for i in range(80)]
    idx = lexical.build_index(docs)
    for _ in range(20):
        q = " ".join(rng.choices(vocab, k=4))
        fast = lexical.bm25(idx, q)
        avg = sum(len(lexical.terms(d["text"])) for d in docs) / len(docs)
        for i, d in enumerate(docs):
            t = lexical.terms(d["text"])
            s = sum(lexical.idf(len(docs), sum(w in lexical.terms(e["text"]) for e in docs))
                    * t.count(w) * 2.2 / (t.count(w) + 1.2 * (0.25 + 0.75 * len(t) / avg))
                    for w in lexical.terms(q) if w in t)
            assert fast.get(i, 0.0) == pytest.approx(s)


def test_save_load_roundtrip(tmp_path):
    p = tmp_path / "idx.json"
    lexical.save(IDX, str(p))
    assert lexical.search(lexical.load(str(p)), Q) == lexical.search(IDX, Q)
