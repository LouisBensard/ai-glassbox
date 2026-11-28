"""M7 Stages 0–1: the item record, the generator audit, and the runner's two promises —
it never sees a key, and greedy runs reproduce M4's measurement exactly.
Run: python -m pytest tests/test_eval_items.py -q"""
import json

import pytest
import torch

from eval.contamination import canonical, canonical_twins, expected_twin_rate
from eval.items import Item, from_generator, from_probes, load_jsonl, prompts_only, save_jsonl
from eval.runner import build_prompt, complete, load_run, run, stable_seed
from model import Config, MiniGPT
from posttrain.measure import greedy_complete
from tokeniser import Tokeniser
from verifiers.arithmetic import generate as gen_arith


# ----------------------------------------------------------------- items
def test_probe_items_ten_keyed_two_checkable_eight_open():
    items = from_probes()
    assert len(items) == 20
    assert [i.id for i in items if i.reference] == ["A1", "A2", "A3", "A4", "A5", "I3", "I4", "F1", "F3", "F4"]
    assert [i.id for i in items if i.scorer.startswith("format_")] == ["F2", "F5"]
    assert sum(i.scorer == "rubric" for i in items) == 8


def test_generator_items_are_m4s_evaluation_set():
    items = from_generator(150, seed=12345, max_operand=99)
    probs = gen_arith(150, 12345, max_operand=99, split="heldout")
    assert [i.prompt for i in items] == [p["prompt"] for p in probs]
    assert [i.reference for i in items] == [str(p["answer"]) for p in probs]


def test_m4_set_repeats_problems_and_distinct_removes_repeats():
    items = from_generator(150, seed=12345, max_operand=99)
    assert len({i.cluster for i in items}) == 105                  # errata E13
    d = from_generator(150, seed=12345, max_operand=99, distinct=True)
    assert len(d) == 150 and len({i.cluster for i in d}) == 150


def test_roundtrip_and_hash(tmp_path):
    items = from_generator(5, seed=1, max_operand=10)
    p = tmp_path / "items.jsonl"
    sha = save_jsonl(items, str(p))
    assert load_jsonl(str(p)) == items and len(sha) == 64


def test_unknown_scorer_rejected():
    with pytest.raises(AssertionError):
        Item(id="x", family="f", prompt="p", scorer="vibes")


# --------------------------------------------------------- the M4 audit
def test_canonical_form_and_twins():
    assert canonical(7, "+", 5) == canonical(5, "+", 7) and canonical(7, "-", 5) != canonical(5, "-", 7)
    probs = gen_arith(150, 12345, max_operand=99, split="heldout")
    assert sum(canonical_twins(probs)) == 96                       # chapter step 6
    assert sum(canonical_twins(gen_arith(150, 12345, max_operand=10, split="heldout"))) == 71
    big = gen_arith(2000, 12345, max_operand=99, split="heldout")
    assert sum(canonical_twins(big)) == 1155                       # 57.8%
    assert round(expected_twin_rate(99)["rate"], 3) == 0.574


def test_explicit_train_list_matches_split_definition():
    probs = gen_arith(50, 3, max_operand=10, split="heldout")
    train = gen_arith(20000, 4, max_operand=10, split="train")    # covers the whole small train split
    assert canonical_twins(probs, train) == canonical_twins(probs)


# ---------------------------------------------------------------- runner
@pytest.fixture(scope="module")
def tiny():
    torch.manual_seed(0)
    # 280 leaves no unused ids between the last merge and end-of-text, so an
    # untrained model cannot emit an id the tokeniser cannot decode
    tok = Tokeniser.train("Question: What is 7 + 5?\nAnswer: 12\n" * 20 + "the cat sat on the mat. " * 20, 280)
    model = MiniGPT(Config(vocab_size=280, d_model=32, n_layers=2, n_heads=2, n_kv_heads=2, d_ff=64, context=64)).eval()
    return model, tok


def test_build_prompt_k_shot():
    p = build_prompt("Q3", [("Q1", "1"), ("Q2", " 2 ")], instruction="U")
    assert p == "U\n\nQ1 1\n\nQ2 2\n\nQ3"
    assert build_prompt("Q") == "Q"


def test_runner_never_sees_the_key(tiny, tmp_path, monkeypatch):
    model, tok = tiny
    secret = "SECRET-KEY-981"
    items = [Item(id=f"i{k}", family="t", prompt=f"Question: What is {k} + 1?\nAnswer:", scorer="exact",
                  reference=secret, accepted=[secret + "x"], rubric=[secret]) for k in range(3)]
    seen = []
    enc = tok.encode
    monkeypatch.setattr(tok, "encode", lambda text: (seen.append(text), enc(text))[1])
    run(model, tok, prompts_only(items), out_dir=str(tmp_path), manifest={}, max_new=4, samples=2, log_every=0)
    assert seen and not any(secret in t for t in seen)
    assert secret not in (tmp_path / "manifest.json").read_text()


def test_greedy_is_m4s_greedy_complete(tiny):
    model, tok = tiny
    for p in ["Question: What is 7 + 5?\nAnswer:", "the cat"]:
        assert complete(model, tok, p, 8, "cpu") == greedy_complete(model, tok, p, 8, "cpu")


def test_samples_seeded_per_item_not_per_position(tiny, tmp_path):
    model, tok = tiny
    a = [("x", "the cat"), ("y", "Question: What is 1 + 1?\nAnswer:")]
    r1 = run(model, tok, a, out_dir=str(tmp_path / "1"), manifest={}, max_new=6, samples=2, log_every=0)
    r2 = run(model, tok, a[::-1], out_dir=str(tmp_path / "2"), manifest={}, max_new=6, samples=2, log_every=0)
    key = lambda r: (r["id"], str(r["sample"]))
    assert sorted((key(r), r["output"]) for r in r1) == sorted((key(r), r["output"]) for r in r2)
    assert stable_seed(1, "x") != stable_seed(2, "x")


def test_manifest_records_decoding_and_overlong_prompts(tiny, tmp_path):
    model, tok = tiny
    long_prompt = "the cat sat on the mat. " * 20
    run(model, tok, [("a", "the cat"), ("b", long_prompt)], out_dir=str(tmp_path), manifest=dict(stage="t"),
        max_new=4, samples=3, temperature=0.7, log_every=0)
    man, recs = load_run(str(tmp_path))
    assert man["decoding"]["seeds"] == [1, 2, 3] and man["decoding"]["temperature"] == 0.7
    assert man["n_prompts_too_long"] == 1 and man["harness_version"] and len(man["eval_code_sha256"]) == 64
    assert all(r["output"] == "" for r in recs if r["id"] == "b") and len(recs) == 8
    json.dumps(man)


def test_gitignore_keeps_secrets_and_private_items_out():
    import os
    lines = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".gitignore")).read().splitlines()
    for pattern in (".env", "eval/golden/private/", "eval_out/"):
        assert pattern in lines            # a whole line: git reads no trailing comments
    assert "!.env.example" in lines
