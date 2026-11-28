"""M10 Stage 4 gate: pooling, the contrastive loss and its gradient, the vector matrix, exact search
(chapter steps 10, 11, 12, 16). Models are the offline random-weight stand-ins (app/smoke_models.py)."""
import json
import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from app import corpus, data, dense, smoke_models  # noqa: E402


def test_pooling_rules_respect_padding():
    H = torch.arange(2 * 4 * 3, dtype=torch.float32).reshape(2, 4, 3)
    right = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]])          # right padding
    left = torch.tensor([[0, 1, 1, 1], [0, 0, 1, 1]])           # left padding (decoder embedders)
    assert torch.allclose(dense.pool(H, right, "mean")[1], H[1, :2].mean(0))
    assert torch.equal(dense.pool(H, right, "cls"), H[:, 0])
    assert torch.equal(dense.pool(H, right, "last"), torch.stack([H[0, 2], H[1, 1]]))
    assert torch.equal(dense.pool(H, left, "last"), H[:, 3])
    with pytest.raises(ValueError):
        dense.pool(H, right, "max")


def test_toy_steps_10_to_16():
    t = dense.toy()
    assert t["norm"] == pytest.approx(0.9887, abs=1e-4)
    assert np.round(t["u"], 3).tolist() == [0.708, 0.657, 0.051, 0.253]
    assert np.round(t["cos"], 4).tolist() == [0.2044, 0.8279, 0.9832, 0.1924, 0.7862, 0.8053]
    assert t["dense"] == ["T26-003", "T26-002", "T26-006", "T26-005", "T26-001", "T26-004"]
    assert np.round(t["p"][[1, 2, 4, 5]], 4).tolist() == [0.0409, 0.9152, 0.0178, 0.0261]
    assert t["L"] == pytest.approx(0.0886, abs=1e-4) and t["L2"] == pytest.approx(0.0861, abs=1e-4)
    assert np.round(t["grad"], 3).tolist() == [-0.179, -0.399, 0.026, 0.387]
    assert np.round(t["u2"], 3).tolist() == [0.708, 0.660, 0.050, 0.248]
    assert t["p_T1"] == pytest.approx(0.226, abs=1e-3) and t["L_T1"] == pytest.approx(1.488, abs=1e-3)


def test_info_nce_gradient_equals_autograd():
    """The guided derivation's result, checked against automatic differentiation."""
    rng = np.random.default_rng(0)
    for B, d, T in [(6, 4, 0.05), (32, 16, 0.02), (8, 384, 1.0)]:
        V = rng.normal(size=(B, d))
        V /= np.linalg.norm(V, axis=1, keepdims=True)
        u = rng.normal(size=d)
        u /= np.linalg.norm(u)
        pos = int(rng.integers(B))
        ut = torch.tensor(u, requires_grad=True)
        loss = dense.info_nce(ut, torch.tensor(V), pos, T)
        loss.backward()
        assert np.allclose(ut.grad.numpy(), dense.info_nce_grad(u, V, pos, T), atol=1e-9)
        assert float(loss.detach()) == pytest.approx(dense.info_nce(u, V, pos, T), abs=1e-9)
    # a question the model already gets right teaches it almost nothing
    V = np.eye(4)
    assert np.linalg.norm(dense.info_nce_grad(V[0], V, 0, 0.01)) < 1e-30


def test_search_exact_is_the_full_sort():
    rng = np.random.default_rng(1)
    E = rng.normal(size=(500, 8)).astype(np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    u = E[17] + 0.01
    top, s = dense.search_exact(E, u, 50)
    assert top.tolist() == np.argsort(-(E @ u), kind="stable")[:50].tolist()
    assert np.all(np.diff(s) <= 0)


@pytest.fixture(scope="module")
def smoke(tmp_path_factory):
    d = tmp_path_factory.mktemp("dense")
    rows, led, _ = corpus.build(data.synthetic(300, 31), dict(source="synthetic"))
    paths = smoke_models.make([r["text"] for r in rows], str(d / "models"))
    return rows, paths, d


def test_embedder_shapes_units_and_prefix(smoke):
    rows, paths, _ = smoke
    emb = dense.Embedder(paths["encoder"], device="cpu", query_prefix="search: ")
    V = emb.encode([r["text"] for r in rows[:10]])
    assert V.shape == (10, 64) and V.dtype == np.float32
    assert np.allclose(np.linalg.norm(V, axis=1), 1, atol=1e-5)
    assert np.allclose(emb.encode([rows[0]["text"]]), V[:1], atol=1e-5)                 # batch does not matter
    assert not np.allclose(emb.encode(["kettle"], is_query=True), emb.encode(["kettle"]), atol=1e-3)


def test_last_token_pooling_on_a_causal_model(smoke):
    _, paths, _ = smoke
    emb = dense.Embedder(paths["causal"], pooling="last", device="cpu", query_prefix="")
    assert emb.append_eos                                       # the tokenizer adds no EOS, so the embedder does
    a = emb.encode(["a short text", "a much longer text than the first one, padded on the left"])
    b = emb.encode(["a short text"])
    assert np.allclose(a[0], b[0], atol=1e-5)                   # padding does not change a text's vector


def test_build_matrix_keeps_ids_in_order(smoke):
    rows, paths, d = smoke
    from app import chunk
    ch, _ = chunk.chunk_corpus(rows, "record", chunk.word_spans, W_max=60)
    emb = dense.Embedder(paths["encoder"], device="cpu")
    meta = dense.build_matrix(emb, ch, str(d / "idx"), batch=16, log_every=0)
    E, ids, m2 = dense.load_matrix(str(d / "idx"))
    assert E.shape == (len(ch), 64) and meta == m2 and m2["model"] == paths["encoder"]
    assert ids["chunk_ids"] == [c["chunk_id"] for c in ch] and ids["record_ids"] == [c["record_id"] for c in ch]
    assert np.allclose(E[5], emb.encode([ch[5]["text"]])[0], atol=1e-5)
    assert json.load(open(os.path.join(d, "idx", "meta.json")))["chunks_sha256"]
