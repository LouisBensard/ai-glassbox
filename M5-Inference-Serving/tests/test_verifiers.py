"""M4 Stage 0 gate: the generator and the verifier agree by construction, the
held-out split is disjoint from training, and the lenient verifier accepts what
the exact one rejects (chapter steps 15, 24).
Run: python -m pytest tests/test_verifiers.py -q"""
from verifiers.arithmetic import (ARITH_TEMPLATE, generate, make_problem, parse_answer, split_of,
                                  verify_exact, verify_lenient)


def test_generator_keys_are_correct_and_prompt_matches_template():
    for p in generate(500, seed=3, split=None):
        a, op, b = p["a"], p["op"], p["b"]
        assert p["answer"] == {"+": a + b, "-": a - b, "times": a * b}[op]
        assert p["prompt"] == ARITH_TEMPLATE.format(a=a, op=op, b=b)
        assert p["prompt"].endswith("Answer:")


def test_running_example_is_seven_plus_five():
    p = make_problem(7, "+", 5)
    assert p["prompt"] == "Question: What is 7 + 5?\nAnswer:" and p["answer"] == 12


def test_parse_first_integer_before_eot():
    assert parse_answer(" 12") == 12
    assert parse_answer(" 12.") == 12
    assert parse_answer(" 12 and then 13") == 12
    assert parse_answer(" -4<|eot|> 9") == -4
    assert parse_answer(" twelve") is None
    assert parse_answer("") is None


def test_exact_vs_lenient_on_the_hack():
    key, honest, hack = 12, " 12<|eot|>", " 10 11 12 13 14<|eot|>"
    assert verify_exact(key, honest) == 1 and verify_lenient(key, honest) == 1
    assert verify_exact(key, hack) == 0 and verify_lenient(key, hack) == 1      # step 24's delta = +1
    assert verify_exact(key, " 13") == 0 and verify_lenient(key, " 13") == 0
    assert verify_lenient(key, " 120") == 0                                       # whole integers only
    assert verify_exact(12, " twelve") == 0                                       # no answer scores 0, not unscored


def test_heldout_split_is_stable_disjoint_and_about_a_tenth():
    train = generate(2000, seed=0, split="train")
    held = generate(300, seed=1, split="heldout")
    assert all(p["split"] == "train" for p in train) and all(p["split"] == "heldout" for p in held)
    keys_t = {(p["a"], p["op"], p["b"]) for p in train}
    assert not any((p["a"], p["op"], p["b"]) in keys_t for p in held)
    both = generate(5000, seed=2, split=None)
    share = sum(p["split"] == "heldout" for p in both) / len(both)
    assert 0.07 < share < 0.13
    assert split_of(7, "+", 5) == split_of(7, "+", 5)
