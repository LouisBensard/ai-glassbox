"""M7 Stage 4: contamination tests, each checked against a case whose answer is known.
Run: python -m pytest tests/test_eval_contamination.py -q"""
import random

import pytest
import torch

from eval.contamination import (PLANT_KINDS, auc, fresh_gap, min_k_prob, near_duplicates, ngram_index,
                                ngram_report, ngram_scan, order_test, perturb_numbers, plant_corpus,
                                planted_control, reword, token_logprobs, words)
from model import Config, MiniGPT
from tokeniser import Tokeniser

Q = ("Janet has 16 ducks that lay eggs every day and she eats three of them for breakfast each morning "
     "and bakes muffins with four more")                     # 25 words


def test_words_normalise():
    assert words("Janet’s ducks, lay 16 EGGS!") == ["janet", "s", "ducks", "lay", "16", "eggs"]


def test_ngram_fraction_and_thresholds():
    ws = words(Q)
    half = " ".join(ws[:19])                                  # holds grams 1..7 of 13
    idx = ngram_index([Q, "too short to test"], 13)
    assert idx["n_grams"] == [len(ws) - 12, 0]
    rep = ngram_report(idx, ngram_scan(idx, ["unrelated page " + half + " more text"]))
    assert rep["f"][0] == pytest.approx(7 / 13) and rep["f"][1] is None
    assert rep["dirty"][0.0] == 1 and rep["dirty"][0.8] == 0 and rep["n_untestable"] == 1


def test_ngram_scan_counts_documents_and_never_false_positive():
    idx = ngram_index([Q], 13)
    corpus = ["nothing to see here " * 50, "prefix " + Q, Q + " suffix", "Janet has 16 ducks"]
    sc = ngram_scan(idx, corpus)
    assert sc["docs"][0] == {1, 2} and ngram_report(idx, sc)["f"][0] == 1.0


def test_plantings_have_the_declared_effect():
    rng = random.Random(0)
    p = perturb_numbers("pay $1,250 for 3 books and 12 pens", rng)
    assert [len(x) for x in __import__("re").findall(r"\d[\d,]*", p)] == [5, 1, 2] and p != "pay $1,250 for 3 books and 12 pens"
    r = reword(Q, rng)
    idx = ngram_index([Q], 13)
    assert ngram_report(idx, ngram_scan(idx, [r]))["f"][0] == 0.0       # no 13-word window survives
    items = [f"{Q} variant {i} " + " ".join(f"w{i}x{j}" for j in range(10)) for i in range(60)]
    docs, truth = plant_corpus(["filler text " * 30] * 200, items, per_kind=5, seed=1)
    assert sorted(k for k, _ in truth.values()) == sorted(sum([[k] * 5 for k in PLANT_KINDS], []))
    idx = ngram_index(items, 13)
    f = ngram_report(idx, ngram_scan(idx, docs))["f"]
    for k, (kind, _) in truth.items():
        if kind == "verbatim":
            assert f[k] == 1.0


def test_near_duplicates_minhash():
    recs = ["the cat sat on the mat and looked out of the window at the rain"] * 3 + [Q, perturb_numbers(Q, random.Random(2))]
    nd = near_duplicates([Q], recs, threshold=0.75, candidates_only=0.0)
    flagged = {r for i, r, j, fl in nd if fl}
    assert flagged == {3, 4}       # verbatim, and the copy with its one number changed; the unrelated never


@pytest.fixture(scope="module")
def tiny():
    torch.manual_seed(0)
    text = Q + " " + "the cat sat on the mat. " * 30
    tok = Tokeniser.train(text * 3, 300)
    tok = tok if len(tok.vocab) == tok.eot_id else Tokeniser.train(text * 3, len(tok.vocab) + 1)
    model = MiniGPT(Config(vocab_size=tok.vocab_size, d_model=32, n_layers=2, n_heads=2, n_kv_heads=2, d_ff=64,
                           context=32)).eval()
    return model, tok


def test_token_logprobs_windowed_matches_direct(tiny):
    model, tok = tiny
    short = "the cat sat on the mat"
    ids = tok.encode(short)
    lp = torch.log_softmax(model(torch.tensor([ids]))[0][0], -1)
    direct = [lp[i - 1, ids[i]].item() for i in range(1, len(ids))]
    assert token_logprobs(model, tok, short, "cpu") == pytest.approx(direct, abs=1e-5)
    long = Q * 4
    assert len(token_logprobs(model, tok, long, "cpu")) == len(tok.encode(long)) - 1


def test_min_k_and_auc():
    assert min_k_prob([-1, -2, -3, -4, -5, -6, -7, -8, -9, -10], 0.2) == -9.5
    assert auc([1, 2], [0, -1]) == 1.0 and auc([0], [1]) == 0.0 and auc([1], [1]) == 0.5


def test_planted_control_separates(tiny):
    model, tok = tiny
    rng = random.Random(0)
    texts = [" ".join(rng.choice(["red", "blue", "cat", "mat", "sat", "on", "the", "ducks", "eggs"]) for _ in range(20))
             for _ in range(16)]
    pc = planted_control(model, tok, texts, "cpu", epochs=15, lr=3e-3, seed=0)
    assert pc["auc_after"] > 0.9 and pc["auc_after"] > pc["auc_before"]


def test_order_test_valid_and_detects_planted_order(tiny):
    model, tok = tiny
    items = [f"item {i} says {w}" for i, w in enumerate("red blue green cat dog sun moon star".split())]
    r = order_test(model, tok, items, "cpu", R=19, shard_size=8, seed=0)
    assert 0.05 <= r["p"] <= 1.0 and r["n_shards"] == 1
    from eval.contamination import _train_lm
    import copy
    ft = copy.deepcopy(model)
    _train_lm(ft, tok, ["\n\n".join(items)], "cpu", epochs=60, lr=3e-3)
    assert order_test(ft, tok, items, "cpu", R=19, shard_size=8, seed=0)["p"] == pytest.approx(1 / 20)


def test_fresh_gap_chapter_step9():
    twin = [1] * 20 + [0] * 76          # GRPO on C's 96 twin draws (chapter step 6, illustrative)
    fresh = [1] * 4 + [0] * 50          # and on the 54 without a twin
    g = fresh_gap(twin, fresh)
    assert round(g["delta"], 3) == 0.134
    lo, hi = g["newcombe"]
    assert lo < g["delta"] < hi and g["wald"][0] < g["delta"]
