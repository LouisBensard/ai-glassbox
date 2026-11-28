"""M6 Stage 0 gate: the generator, the split, and the marking rules (chapter steps 1, 5, 18)."""
import random

from reasoning.tasks import (P_STAR, check_steps, generate_tasks, has_final_answer, heldout_set, make_chain,
                             make_word, parse_final, solution_text, split_of_prompt, verify_final)
from verifiers.arithmetic import split_of, verify_exact


def test_keys_are_computed_with_the_question():
    rng = random.Random(1)
    for _ in range(500):
        a, b, c = rng.randint(0, 99), rng.randint(0, 99), rng.randint(0, 99)
        op1, op2 = rng.choice("+-"), rng.choice("+-")
        p = make_chain(a, op1, b, op2, c)
        assert p["answer"] == eval(f"{a} {op1} {b} {op2} {c}")
        assert p["prompt"] == f"Question: What is {a} {op1} {b} {op2} {c}?\nAnswer:"
    for p in generate_tasks(300, seed=3, family="word", split=None):
        assert p["answer"] >= 0 and p["steps"][0][3] >= 0 and p["prompt"].endswith("\nAnswer:")


def test_running_example():
    assert P_STAR["answer"] == 66 and P_STAR["split"] == "heldout"
    assert split_of(58, "+", 27) == "train" and split_of(85, "-", 19) == "train"   # step 1: both single steps M4-train
    assert solution_text(P_STAR) == " 58 + 27 = 85. 85 - 19 = 66. The answer is 66."


def test_split_is_stable_disjoint_and_a_tenth():
    probs = generate_tasks(20000, seed=0, split=None)
    share = sum(p["split"] == "heldout" for p in probs) / len(probs)
    assert 0.09 < share < 0.11
    assert all(split_of_prompt(p["prompt"]) == p["split"] for p in probs[:500])
    train = {p["prompt"] for p in generate_tasks(5000, seed=0, split="train")}
    held = {p["prompt"] for p in heldout_set(200)}
    assert len(held) == 200 and not train & held


def test_step1_table():
    """Step 1's three completions: M4's first-integer rule against final(y)."""
    rows = [(" 66<|eot|>", 66, 1, 1),
            (" 58 + 27 = 85. 85 - 19 = 66. The answer is 66.<|eot|>", 66, 0, 1),
            (" 58 + 27 = 75. 75 - 19 = 56. The answer is 56.<|eot|>", 56, 0, 0)]
    for completion, final, m4, v in rows:
        assert parse_final(completion) == final
        assert verify_exact(66, completion) == m4
        assert verify_final(66, completion) == v


def test_parse_final_rules():
    assert parse_final(" The answer is 3. Wait, the answer is -4.") == -4      # the LAST 'answer is'
    assert parse_final(" 12 then 15") == 15                                    # no 'answer is': the last integer
    assert parse_final(" twelve") is None
    assert parse_final(" 7<|eot|> 9") == 7                                     # nothing after end-of-text counts
    assert parse_final(" The answer is") is None and not has_final_answer(" The answer is")
    assert has_final_answer(solution_text(P_STAR)) and not has_final_answer(" 66")
    for p in heldout_set(200):
        assert verify_final(p["answer"], solution_text(p) + "<|eot|>") == 1    # the demonstrations always verify


def test_check_steps():
    good = check_steps(P_STAR, solution_text(P_STAR))
    assert [(s["arithmetic_ok"], s["on_track"]) for s in good] == [(True, True), (True, True)]
    carry = check_steps(P_STAR, " 58 + 27 = 75. 75 - 19 = 56. The answer is 56.")
    assert [(s["arithmetic_ok"], s["on_track"]) for s in carry] == [(False, False), (True, False)]
    neg = make_chain(3, "-", 9, "+", 2)
    assert [s["on_track"] for s in check_steps(neg, solution_text(neg))] == [True, True]   # -6 + 2 = -4
    w = make_word(7, "+", 5, "-", 3)
    assert w["answer"] == 9 and [s["on_track"] for s in check_steps(w, solution_text(w))] == [True, True]
