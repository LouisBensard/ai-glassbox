"""M7 Stage 0: the GSM8K parser and its smoke stand-in.
Run: python -m pytest tests/test_eval_data.py -q"""
import json

from eval.data_eval import load_gsm8k, synth_problem, write_synthetic
from eval.items import from_gsm8k, parse_gsm8k_answer
import random


def test_parse_final_answer_quirks():
    assert parse_gsm8k_answer("16 - 3 - 4 = <<16-3-4=9>>9\n#### 18") == 18
    assert parse_gsm8k_answer("... #### 1,000") == 1000
    assert parse_gsm8k_answer("#### -3") == -3
    assert parse_gsm8k_answer("#### $5") == 5


def test_synthetic_matches_gsm8k_format(tmp_path):
    p = write_synthetic(str(tmp_path), 50, seed=0)
    rows = load_gsm8k(p)
    assert len(rows) == 50 and all(set(r) == {"question", "answer"} for r in rows)
    assert all("####" in r["answer"] and "<<" in r["answer"] for r in rows)
    assert any("," in r["answer"].split("####")[-1] for r in rows)       # thousands separators are exercised
    assert all(parse_gsm8k_answer(r["answer"]) >= 0 for r in rows)


def test_synthetic_answers_are_right():
    rng = random.Random(1)
    for _ in range(200):
        r = synth_problem(rng)
        calcs = r["answer"].split("<<")[1:]
        for c in calcs:                                                  # every annotation evaluates correctly
            expr, val = c.split(">>")[0].split("=")
            assert eval(expr) == int(val)                                 # noqa: S307 (arithmetic we wrote)


def test_gsm8k_items_prompt_and_key(tmp_path):
    p = tmp_path / "g.jsonl"
    p.write_text(json.dumps(dict(question="Tom has 2 apples. How many?", answer="2\n#### 2")) + "\n")
    it = from_gsm8k(str(p))[0]
    assert it.prompt == "Question: Tom has 2 apples. How many?\nAnswer:" and it.reference == "2"
    assert it.scorer == "first_integer"
