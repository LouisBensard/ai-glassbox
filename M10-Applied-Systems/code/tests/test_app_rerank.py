"""M10 Stage 5 gate: reciprocal rank fusion (step 18), the reranker's loss and ordering (steps 13, 19)."""
import numpy as np
import pytest

from app import fuse, rerank

LEX = ["T26-006", "T26-003"]
DENSE = ["T26-003", "T26-002", "T26-006", "T26-005", "T26-001", "T26-004"]


def test_step18_table():
    r = fuse.rrf([LEX, DENSE])
    assert [(c, round(s, 5)) for c, s in r] == [("T26-003", 0.03252), ("T26-006", 0.03227), ("T26-002", 0.01613),
                                                ("T26-005", 0.01562), ("T26-001", 0.01538), ("T26-004", 0.01515)]
    assert [c for c, _ in fuse.rrf([LEX, DENSE], m=4)] == ["T26-003", "T26-006", "T26-002", "T26-005"]


def test_rrf_properties():
    assert fuse.rrf([["a"], []])[0][1] == pytest.approx(1 / 61)
    assert dict(fuse.rrf([["x", "b"], ["y", "b"]]))["b"] == pytest.approx(2 / 62)        # agreement beats one first place
    assert fuse.rrf([["a"], []], k=0)[0][1] == dict(fuse.rrf([["x", "b"], ["y", "b"]], k=0))["b"] == 1.0
    assert fuse.rrf([["a", "a", "b"]]) == [("a", 1 / 61), ("b", 1 / 63)]                   # a repeat keeps its best rank
    assert [c for c, _ in fuse.rrf([["p", "q"], ["q", "p"]])] == ["p", "q"]                 # ties: first appearance


def test_bce_table_and_stability():
    for z, l1, l0 in [(6.2, 0.0020, 6.202), (-1.4, 1.620, 0.2204), (-6.5, 6.502, 0.0015), (-7.9, 7.900, 0.0004)]:
        assert float(rerank.bce(z, 1)) == pytest.approx(l1, abs=6e-4)
        assert float(rerank.bce(z, 0)) == pytest.approx(l0, abs=6e-4)
    big = rerank.bce(np.array([800.0, -800.0]), np.array([0, 1]))
    assert np.allclose(big, [800, 800]) and np.all(np.isfinite(big))
    assert float(rerank.bce(800.0, 1)) == pytest.approx(0, abs=1e-300)
    assert float(rerank.sigmoid(6.2)) == pytest.approx(0.998, abs=5e-4)


class Declared:
    Z = {"T26-003": 6.2, "T26-006": -1.4, "T26-002": -7.9, "T26-005": -6.5}

    def score(self, q, passages):
        return np.array([self.Z[p] for p in passages])


def test_step19_rerank_reorders_without_changing_membership():
    short = [dict(chunk_id=c, record_id=c, text=c) for c in ("T26-003", "T26-006", "T26-002", "T26-005")]
    out = rerank.rerank(Declared(), "q", short)
    assert [c["chunk_id"] for c in out] == ["T26-003", "T26-006", "T26-005", "T26-002"]
    assert [c["fused_rank"] for c in out] == [1, 2, 4, 3] and out[0]["p"] == pytest.approx(0.998, abs=5e-4)
    assert rerank.rerank(Declared(), "q", []) == []


def test_cross_encoder_reads_the_pair(tmp_path):
    pytest.importorskip("transformers")
    from app import corpus, data, smoke_models
    rows, _, _ = corpus.build(data.synthetic(200, 41), dict(source="synthetic"))
    p = smoke_models.make([r["text"] for r in rows], str(tmp_path / "m"))
    r = rerank.CrossEncoderReranker(p["reranker"], device="cpu", batch=4)
    passages = [x["text"] for x in rows[:9]]
    z = r.score("how many kettles", passages)
    assert z.shape == (9,) and np.allclose(r.score("how many kettles", passages[3:4]), z[3:4], atol=1e-6)
    # random weights give nearly flat logits, but the question still changes them: the pair is read together
    assert np.abs(r.score("a different question entirely", passages[:1]) - z[:1]).max() > 1e-7
