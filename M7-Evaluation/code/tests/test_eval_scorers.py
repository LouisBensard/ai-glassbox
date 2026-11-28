"""M7 Stage 2: the marking rules (steps 1–4).
Run: python -m pytest tests/test_eval_scorers.py -q"""
import math

import torch

from eval.items import Item, from_probes
from eval.scorers import (aggregate, exact_string, first_integer, format_json, format_lines, lenient, normalise,
                          pass_at_k, score_item, score_multiple_choice)
from model import Config, MiniGPT
from tokeniser import Tokeniser


def test_step2_dpo_a1_completion_three_rules():
    y = " 12, then 12 - 3 = 9<|eot|>"
    assert (exact_string(y, "9"), first_integer(y, 9), lenient(y, 9)) == (0, 0, 1)


def test_normalisation():
    assert normalise("  Cold.<|eot|> trailing") == "cold"
    assert exact_string(" Yes!<|eot|>", "yes") == 1
    assert exact_string(" yes and no", "yes") == 0


def test_step4_scorer_made_broken_items():
    assert exact_string(" merci beaucoup", "merci") == 0
    assert exact_string(" merci beaucoup", "merci", prefix=True) == 1
    assert exact_string(" mercier", "merci", prefix=True) == 0              # a word boundary, not a substring
    assert exact_string("1,2,3,4,5", "1, 2, 3, 4, 5") == 0
    assert exact_string("1,2,3,4,5", "1, 2, 3, 4, 5", ignore_space=True) == 1
    assert exact_string(" merci bien", "merci", accepted=["merci bien"]) == 1


def test_format_rules():
    assert format_json(' {"name": "Ana", "age": 30}<|eot|>', ["name", "age"]) == 1
    assert format_json(' {"name": "Ana"}', ["name", "age"]) == 0
    assert format_json(' {"name": "Ana", "age": 30} and more', ["name", "age"]) == 0
    assert format_json(" not json", ["name", "age"]) == 0
    assert format_lines("- apple\n- pear<|eot|>", 2, "- ") == 1
    assert format_lines("- apple\n- pear\n- fig", 2, "- ") == 0
    assert format_lines("apple\npear", 2, "- ") == 0


def test_score_item_dispatch_and_rubric():
    p = {i.id: i for i in from_probes()}
    assert score_item(p["A2"], " 14") == 1 and score_item(p["I4"], " Cold.") == 1
    assert score_item(p["C1"], "anything") is None


def test_pass_at_k_unbiased():
    assert pass_at_k(5, 0, 5) == 0.0 and pass_at_k(5, 1, 5) == 1.0 and math.isclose(pass_at_k(5, 1, 1), 0.2)
    assert math.isclose(pass_at_k(256, 20, 4), 1 - math.comb(236, 4) / math.comb(256, 4))
    assert math.isclose(round(pass_at_k(256, 20, 16), 4), 0.7389)             # M6 step 8's table


def test_aggregate_per_item_pass_at_k_not_from_mean():
    items = [Item(id=f"i{j}", family="a", prompt="p", scorer="first_integer", reference="1") for j in range(4)]
    recs = []
    for j, it in enumerate(items):                    # item 0 always right, others never: mean p = 0.25
        recs.append(dict(id=it.id, sample="greedy", output=" 1" if j == 0 else " 2"))
        recs += [dict(id=it.id, sample=s, output=" 1" if j == 0 else " 2") for s in range(1, 6)]
    a = aggregate(items, recs)
    assert a["greedy"]["mean"] == 0.25 and a["per_sample"]["mean"] == 0.25 and a["pass@5"]["mean"] == 0.25
    assert 1 - (1 - 0.25) ** 5 > 0.76                 # what the formula on the mean would claim


def test_majority_vote_ties_first_occurrence():
    it = Item(id="i", family="a", prompt="p", scorer="first_integer", reference="3")
    recs = [dict(id="i", sample=s, output=o) for s, o in enumerate([" 3", " 4", " 4", " 3", " 5"], 1)]
    assert aggregate([it], recs)["maj@5"]["correct"] == 1     # 3 and 4 tie at two; 3 came first
    recs[3]["output"] = " 4"
    assert aggregate([it], recs)["maj@5"]["correct"] == 0


def test_multiple_choice_three_methods_run_and_agree_with_logprobs():
    torch.manual_seed(0)
    tok = Tokeniser.train("Question: What is 7 + 5 - 3?\nA. 9\nB. 10\nC. 15\nD. 12\nAnswer: A\n" * 10, 280)
    model = MiniGPT(Config(vocab_size=280, d_model=32, n_layers=2, n_heads=2, n_kv_heads=2, d_ff=64, context=64)).eval()
    prompt = "Question: What is 7 + 5 - 3?\nA. 9\nB. 10\nC. 15\nD. 12\nAnswer:"
    opts = ["9", "10", "15", "12"]
    for m in ("letter", "option", "generate"):
        r = score_multiple_choice(model, tok, prompt, opts, 0, m, device="cpu")
        assert r["correct"] in (0, 1)
        if m != "generate":
            assert r["choice"] == max(range(4), key=lambda c: r["values"][c])
    n = score_multiple_choice(model, tok, prompt, opts, 0, "option", length_norm=True, device="cpu")
    assert len(n["values"]) == 4
