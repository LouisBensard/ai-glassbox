"""minigpt/reasoning/tasks.py — the task, its key, and the marking rules (M6 build Stage 0;
chapter steps 1, 5, 15 and 18).

M4's generator wrote one-operation problems; this file extends its template to
two operations, chained left to right, and adds a word-problem family that asks
for the same arithmetic in sentences.  The key is computed at the moment the
problem is written, so key and question cannot disagree (step 1).

  make_chain(a, op1, b, op2, c)   'Question: What is a op1 b op2 c?\\nAnswer:' and its key
  make_word(...)                  the same two steps as a short story (second family)
  split_of_prompt(prompt)         'heldout' if SHA-256(prompt) mod 10 == 0, else 'train'
  generate_tasks(n, ...)          n problems of one family from one split
  solution_text(problem)          the written-out answer: ' a op1 b = r1. r1 op2 c = r2. The answer is r2.'
  parse_final(completion)         the integer after the last 'answer is', else the last integer (step 1)
  verify_final(key, completion)   1 if parse_final equals the key (the exact verifier, step 15)
  check_steps(problem, completion) every 'x op y = z' line, recomputed exactly (step 18)

M4's verify_exact reads the FIRST integer, which is right for a bare answer and
wrong for written-out working (its first integer is the first operand).  Step 1's
table is tests/test_tasks.py::test_step1_table.
"""
from __future__ import annotations

import hashlib
import random
import re

EOT = "<|eot|>"
CHAIN_TEMPLATE = "Question: What is {a} {op1} {b} {op2} {c}?\nAnswer:"
WORD_TEMPLATE = ("Question: {name} has {a} {thing}. {pron} {act1}, then {act2}. "
                 "How many {thing} does {name} have now?\nAnswer:")
OPS = ("+", "-")
_NAMES = [("Tom", "He"), ("Lily", "She"), ("Ben", "He"), ("Mia", "She"), ("Sam", "He"), ("Anna", "She")]
_THINGS = ["apples", "books", "coins", "stamps", "marbles", "cards"]

_INT_RE = re.compile(r"-?\d+")
_FINAL_RE = re.compile(r"answer is\s*(-?\d+)", re.IGNORECASE)
_STEP_RE = re.compile(r"(-?\d+)\s*([+-])\s*(-?\d+)\s*=\s*(-?\d+)")

TRAIN_SEED = 0          # the step-by-step fine-tuning set (Stage 2)
HELDOUT_SEED = 6        # the 200-problem evaluation set (Stages 1, 4 onwards)


def _apply(x: int, op: str, y: int) -> int:
    return x + y if op == "+" else x - y


def split_of_prompt(prompt: str) -> str:
    """Step 1's rule: one prompt in ten is held out, chosen by the last decimal digit
    of a hash of the prompt text itself, so the split never changes and needs no list."""
    h = int(hashlib.sha256(prompt.encode()).hexdigest(), 16)
    return "heldout" if h % 10 == 0 else "train"


def _with_steps(prompt: str, a: int, op1: str, b: int, op2: str, c: int, family: str) -> dict:
    r1 = _apply(a, op1, b)
    r2 = _apply(r1, op2, c)
    return dict(prompt=prompt, answer=r2, family=family, split=split_of_prompt(prompt),
                steps=[(a, op1, b, r1), (r1, op2, c, r2)])


def make_chain(a: int, op1: str, b: int, op2: str, c: int) -> dict:
    """A two-operation problem in M4's template, evaluated left to right (with only
    + and - that is ordinary precedence).  P* is make_chain(58, '+', 27, '-', 19)."""
    assert op1 in OPS and op2 in OPS
    return _with_steps(CHAIN_TEMPLATE.format(a=a, op1=op1, b=b, op2=op2, c=c), a, op1, b, op2, c, "chain")


def make_word(a: int, op1: str, b: int, op2: str, c: int, who: int = 0, what: int = 0) -> dict:
    """The same two steps told as a story: 'gets b more' is +, 'gives away b' is -.
    The generator only writes stories whose counts never go negative."""
    name, pron = _NAMES[who % len(_NAMES)]
    act = {"+": "gets {} more", "-": "gives away {}"}
    prompt = WORD_TEMPLATE.format(name=name, pron=pron, a=a, thing=_THINGS[what % len(_THINGS)],
                                  act1=act[op1].format(b), act2=act[op2].format(c))
    return _with_steps(prompt, a, op1, b, op2, c, "word")


P_STAR = make_chain(58, "+", 27, "-", 19)       # the chapter's running example: key 66, held out


def generate_tasks(n: int, seed: int = 0, *, family: str = "chain", max_operand: int = 99,
                   split: str | None = "train") -> list[dict]:
    """n problems, operators uniform over + and -, operands uniform in [0, max_operand].
    split='train' or 'heldout' keeps only that split (drawing until n are found);
    None keeps both.  Word problems with a negative count are redrawn."""
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        a, b, c = (rng.randint(0, max_operand) for _ in range(3))
        op1, op2 = rng.choice(OPS), rng.choice(OPS)
        if family == "chain":
            p = make_chain(a, op1, b, op2, c)
        else:
            p = make_word(a, op1, b, op2, c, rng.randrange(len(_NAMES)), rng.randrange(len(_THINGS)))
            if p["steps"][0][3] < 0 or p["answer"] < 0:
                continue
        if split is None or p["split"] == split:
            out.append(p)
    return out


def heldout_set(n: int = 200, max_operand: int = 99, family: str = "chain") -> list[dict]:
    """The chapter's problem set: n held-out problems of one family (step 10's 200)."""
    return generate_tasks(n, HELDOUT_SEED, family=family, max_operand=max_operand, split="heldout")


# ------------------------------------------------------------- the answers
def solution_text(problem: dict) -> str:
    """Step 5's written-out working, every intermediate value exact.  Starts with a
    space, so the template's edge is a tokeniser chunk boundary (M4 step 2)."""
    (a, op1, b, r1), (_, op2, c, r2) = problem["steps"]
    return f" {a} {op1} {b} = {r1}. {r1} {op2} {c} = {r2}. The answer is {r2}."


def parse_final(completion: str) -> int | None:
    """Step 1's final(y): the text before end-of-text; the integer after the last
    'answer is' if there is one, otherwise the last integer, otherwise None.
    On a bare answer (' 66') this is M4's rule."""
    text = completion.split(EOT)[0]
    finals = _FINAL_RE.findall(text)
    if finals:
        return int(finals[-1])
    ints = _INT_RE.findall(text)
    return int(ints[-1]) if ints else None


def has_final_answer(completion: str) -> bool:
    """True if the completion states its answer in the written-out form ('answer is N')
    before end-of-text — Stage 2's parse gate."""
    return bool(_FINAL_RE.search(completion.split(EOT)[0]))


def verify_final(answer: int, completion: str) -> int:
    """V(y*, y) = 1[final(y) = y*]: the exact verifier of steps 1 and 15."""
    return int(parse_final(completion) == answer)


def check_steps(problem: dict, completion: str) -> list[dict]:
    """Step 18's exact step check.  Every 'x op y = z' in the completion, in order,
    recomputed: arithmetic_ok says z = x op y; on_track says the line is exactly the
    problem's step i (right operands, right operator, right result).  A carry error in
    step A makes A wrong on both counts and B arithmetic_ok but off track."""
    text = completion.split(EOT)[0]
    out = []
    for i, m in enumerate(_STEP_RE.finditer(text)):
        x, op, y, z = int(m.group(1)), m.group(2), int(m.group(3)), int(m.group(4))
        want = problem["steps"][i] if i < len(problem["steps"]) else None
        out.append(dict(text=m.group(0), x=x, op=op, y=y, z=z, arithmetic_ok=z == _apply(x, op, y),
                        on_track=want is not None and (x, op, y, z) == tuple(want)))
    return out
