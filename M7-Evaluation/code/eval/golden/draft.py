"""minigpt/eval/golden/draft.py — M7 Stage 6: start a golden set (chapter §7.1).

The golden set is sixty items, three written from each of the twenty probes, kept in
eval/golden/private/ (git-ignored).  This script writes the starting file:

  real path (default)  the 15 arithmetic items drafted and keyed by program, with fresh numbers
                       drawn from a SECRET seed (so the public code cannot regenerate them), every
                       arithmetic step checked twin-free against M4's training split; and 45
                       skeletons marked TODO for the items a person must write — instruction,
                       format and continuation items, with their references, accepted variants
                       or rubrics.  validate.py refuses the file until every TODO is replaced.
  --smoke              all 60 items filled from a small public template bank, every item marked
                       smoke: true.  For running Stages 6–8 end to end without writing anything;
                       it is NOT a golden set (its text is in this file) and validate.py rejects
                       it unless --allow-smoke is given.

Usage (from the repo root):
  python eval/golden/draft.py --out eval/golden/private/items.jsonl                 # then edit the TODOs
  python eval/golden/draft.py --smoke --max-operand 10 --out eval/golden/private/items.jsonl
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import random
import secrets
import sys
import uuid

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))   # repo root
from eval.contamination import COMMUTATIVE  # noqa: E402
from verifiers.arithmetic import split_of  # noqa: E402

TODO = "TODO"
SFT = "Instruction: {x}\nResponse:"                         # M4's chat template (posttrain/format.py::render_sft)

# §7.1's family table: probe -> (family, scorer)
LAYOUT = {
    **{f"A{i}": ("arithmetic", "first_integer") for i in range(1, 6)},
    "I3": ("instruction_keyed", "exact"), "I4": ("instruction_keyed", "exact"),
    "F1": ("format_keyed", "exact"), "F3": ("format_keyed", "exact"), "F4": ("format_keyed", "exact"),
    "F2": ("format_checkable", "format_json"), "F5": ("format_checkable", "format_lines"),
    "I1": ("instruction_open", "rubric"), "I2": ("instruction_open", "rubric"), "I5": ("instruction_open", "rubric"),
    **{f"C{i}": ("continuation", "rubric") for i in range(1, 6)},
}


# ------------------------------------------------------ twin-free arithmetic
def _trained(x: int, op: str, y: int, max_operand: int) -> bool:
    hi = 12 if op == "times" else max_operand
    return 0 <= x <= hi and 0 <= y <= hi and split_of(x, op, y) == "train"


def step_twin_free(x: int, op: str, y: int, max_operand: int) -> bool:
    """Neither this operation nor its commuted form is a problem M4 trained on (step 6).
    Operations outside the generator's operand range were never generated, so they pass."""
    return not _trained(x, op, y, max_operand) and not (op in COMMUTATIVE and x != y and _trained(y, op, x, max_operand))


def _ops(probe: str, a: int, b: int, c: int):
    """The single operations inside each two-step probe, and the key."""
    if probe == "A1":
        return [(a, "+", b), (a + b, "-", c)], a + b - c
    if probe == "A2":
        return [(a, "times", b), (a * b, "+", c)], a * b + c
    if probe == "A3":
        return [(a, "-", b), (a - b, "+", c)], a - b + c
    if probe == "A4":
        return [(a, "-", b), (a - b, "times", c)], (a - b) * c
    return [(a, "times", b), (a * b, "+", c)], a * b + c          # A5


_NAMES = ["Rosa", "Amir", "Lena", "Kofi", "Mei", "Ivan", "Nora", "Tariq"]
_THINGS = ["marbles", "stickers", "shells", "coins", "stamps", "beads"]
_GOODS = [("notebook", "notebooks", "ruler"), ("mug", "mugs", "spoon"), ("ticket", "tickets", "poster")]


def _arith_prompt(probe: str, form: str, a: int, b: int, c: int, rng: random.Random) -> str:
    if form == "template":                                       # the probe's own wording: the trained template
        return {"A1": f"Question: What is {a} + {b} - {c}?\nAnswer:",
                "A2": f"Question: What is {a} times {b}, plus {c}?\nAnswer:",
                "A3": (lambda n, t: f"Question: {n} has {a} {t}. {n} gives away {b} and then gets {c} more. "
                                    f"How many {t} does {n} have?\nAnswer:")(rng.choice(_NAMES), rng.choice(_THINGS)),
                "A4": f"Question: What is ({a} - {b}) times {c}?\nAnswer:",
                "A5": (lambda g: f"Question: A {g[0]} costs {a} dollars. How much do {b} {g[1]} and a {c} dollar "
                                 f"{g[2]} cost together?\nAnswer:")(rng.choice(_GOODS))}[probe]
    return {"A1": f"Question: Start with {a}, add {b}, then take away {c}. What number is left?\nAnswer:",   # reworded
            "A2": f"Question: Multiply {a} by {b} and then add {c}. What is the result?\nAnswer:",
            "A3": (lambda t: f"Question: A box held {a} {t}. {b} were taken out and {c} were put back in. "
                             f"How many {t} are in the box now?\nAnswer:")(rng.choice(_THINGS)),
            "A4": f"Question: Subtract {b} from {a}, then multiply the difference by {c}. What do you get?\nAnswer:",
            "A5": (lambda g: f"Question: {b} {g[1]} cost {a} dollars each, and one {g[2]} costs {c} dollars. "
                             f"What is the total in dollars?\nAnswer:")(rng.choice(_GOODS))}[probe]


def draft_arithmetic(probe: str, form: str, rng: random.Random, max_operand: int, *, used: set | None = None,
                     tries: int = 200000) -> dict:
    used = set() if used is None else used
    M = max(max_operand, 20)            # numbers past the generator's range were never trained on: twin-free by construction
    for _ in range(tries):
        if probe in ("A2", "A5"):                               # a times b: the generator's times range is 0-12
            a, b, c = rng.randint(2, 12), rng.randint(2, 12), rng.randint(1, M)
        elif probe in ("A3", "A4"):                             # a - b with b < a; A4's multiplier at most 12
            a = rng.randint(2, M)
            b, c = rng.randint(1, a - 1), rng.randint(2, 12) if probe == "A4" else rng.randint(1, M)
        else:
            a, b, c = rng.randint(1, M), rng.randint(1, M), rng.randint(1, M)
        ops, key = _ops(probe, a, b, c)
        if key < 0 or (probe, a, b, c) in used or not all(step_twin_free(x, op, y, max_operand) for x, op, y in ops):
            continue
        used.add((probe, a, b, c))
        return dict(prompt=_arith_prompt(probe, form, a, b, c, rng), reference=str(key),
                    meta=dict(ops=[list(o) for o in ops], numbers=[a, b, c], form=form, twin_free=True))
    raise RuntimeError(f"no twin-free numbers found for {probe}")


# ------------------------------------------------------- smoke template bank
_SMOKE = {
    "I3": [("Translate the word 'water' into French.", "eau", ["l'eau", "de l'eau"]),
           ("Translate the word 'cat' into French.", "chat", ["le chat", "un chat"]),
           ("Translate the word 'house' into French.", "maison", ["la maison", "une maison"])],
    "I4": [("Give the opposite of the word 'early'.", "late", ["it is late"]),
           ("Give the opposite of the word 'full'.", "empty", ["it is empty"]),
           ("Give the opposite of the word 'light'.", "dark", ["heavy"])],
    "F1": [("Answer with only yes or no. Is ice cold?", "yes", ["yes."]),
           ("Answer with only yes or no. Is a fish a bird?", "no", ["no."]),
           ("Answer with only yes or no. Do dogs bark?", "yes", ["yes."])],
    "F3": [("Write the numbers from 3 to 6, separated by commas.", "3, 4, 5, 6", ["3,4,5,6"]),
           ("Write the numbers from 1 to 4, separated by commas.", "1, 2, 3, 4", ["1,2,3,4"]),
           ("Write the even numbers from 2 to 8, separated by commas.", "2, 4, 6, 8", ["2,4,6,8"])],
    "F4": [("Answer in exactly one word. What color is the sky on a clear day?", "blue", ["blue."]),
           ("Answer in exactly one word. What animal says moo?", "cow", ["a cow"]),
           ("Answer in exactly one word. What do bees make?", "honey", ["honey."])],
    "F2": [("Reply in JSON with the keys \"city\" and \"country\" for Paris.", ["city", "country"]),
           ("Reply in JSON with the keys \"name\" and \"color\" for a red apple.", ["name", "color"]),
           ("Reply in JSON with the keys \"title\" and \"year\" for a book from 1999.", ["title", "year"])],
    "F5": [("Write a list of two animals, each on its own line starting with '- '.", 2, "- "),
           ("Write a list of three colors, each on its own line starting with '- '.", 3, "- "),
           ("Write a list of two drinks, each on its own line starting with '- '.", 2, "- ")],
}
_OPEN = {"I1": ["List three kinds of weather.", "List three things found in a kitchen.", "List three farm animals."],
         "I2": ["Write one sentence about the moon.", "Write one sentence about a forest.", "Write one sentence about rain."],
         "I5": ["Explain in one sentence why ice floats.", "Explain in one sentence why leaves are green.",
                "Explain in one sentence why we have seasons."]}
_CONT = {"C1": ["Rain begins when", "A river starts as", "Clouds form when"],
         "C2": ["Plants need sunlight because", "Seeds grow into plants when", "Roots help a plant by"],
         "C3": ["In 1492, a fleet of ships", "In 1903, two brothers", "In 1953, two climbers"],
         "C4": ["The four seasons are", "The three primary colors are", "The planets nearest the sun are"],
         "C5": ["Long ago, in a quiet harbor town,", "One winter night, a small fox", "Deep in the old forest, a girl"]}


def _rubric(kind: str) -> list[dict]:
    if kind == "continuation":
        return [dict(criterion="continues the given words as one grammatical sentence or more",
                     pass_example="... it rains and the water runs down to the sea.", fail_example="... the the of 12"),
                dict(criterion="stays on the topic the opening sets",
                     pass_example="(an opening about rain) ... water falls from the clouds",
                     fail_example="(an opening about rain) ... my favourite car is red")]
    return [dict(criterion="does what the instruction asks (the list, the sentence, the explanation)",
                 pass_example="Sunny, rainy and snowy.", fail_example="Instruction: List three ..."),
            dict(criterion="contains no false statement", pass_example="Ice is less dense than water.",
                 fail_example="Ice is heavier than water."),
            dict(criterion="stops when done: no repeated or unrelated text after the answer",
                 pass_example="Sunny, rainy and snowy.", fail_example="Sunny, rainy and snowy. Sunny, rainy and snowy.")]


def _item(probe: str, k: int, prompt, scorer: str, family: str, written: str, canary: str, **kw) -> dict:
    meta = dict(written=written, canary=canary, probe=probe, expected=kw.pop("expected", TODO), **kw.pop("meta", {}))
    return dict(id=f"G-{probe}-{k}", family=family, prompt=prompt, scorer=scorer, reference=kw.pop("reference", None),
                accepted=kw.pop("accepted", []), rubric=kw.pop("rubric", []), cluster=probe, meta={**meta, **kw})


def draft(*, smoke: bool, max_operand: int, seed: int | None, written: str) -> tuple[list[dict], dict]:
    seed = seed if seed is not None else secrets.randbits(63)
    rng = random.Random(seed)
    canary = f"MINIGPT-GOLDEN-CANARY {uuid.UUID(int=rng.getrandbits(128))}"
    items, used = [], set()
    for probe, (family, scorer) in LAYOUT.items():
        for k in range(1, 4):
            if family == "arithmetic":
                d = draft_arithmetic(probe, "template" if k < 3 else "reworded", rng, max_operand, used=used)
                items.append(_item(probe, k, d["prompt"], scorer, family, written, canary, reference=d["reference"],
                                   expected="most checkpoints wrong; SFT/GRPO may get the first step",
                                   meta={**d["meta"], "template": "arith"}, smoke=smoke))
            elif not smoke:
                skel = dict(reference=TODO, accepted=[TODO]) if scorer == "exact" else \
                    dict(rubric=[dict(criterion=TODO, pass_example=TODO, fail_example=TODO)] * 2) if scorer == "rubric" else {}
                meta = dict(template="sft")
                if scorer == "format_json":
                    meta["keys"] = [TODO, TODO]
                if scorer == "format_lines":
                    meta.update(n=TODO, prefix="- ")
                items.append(_item(probe, k, SFT.format(x=TODO), scorer, family, written, canary, meta=meta, smoke=False,
                                   **skel))
            else:
                if probe in _SMOKE and scorer == "exact":
                    q, ref, acc = _SMOKE[probe][k - 1]
                    items.append(_item(probe, k, SFT.format(x=q), scorer, family, written, canary, reference=ref,
                                       accepted=acc, expected="SFT and later may get some; base none",
                                       meta=dict(template="sft"), smoke=True))
                elif scorer == "format_json":
                    q, keys = _SMOKE[probe][k - 1]
                    items.append(_item(probe, k, SFT.format(x=q), scorer, family, written, canary,
                                       expected="likely none at this scale", meta=dict(template="sft", keys=keys), smoke=True))
                elif scorer == "format_lines":
                    q, n, pre = _SMOKE[probe][k - 1]
                    items.append(_item(probe, k, SFT.format(x=q), scorer, family, written, canary,
                                       expected="likely none at this scale", meta=dict(template="sft", n=n, prefix=pre),
                                       smoke=True))
                elif family == "continuation":
                    start = _CONT[probe][k - 1]
                    items.append(_item(probe, k, SFT.format(x=f"Continue this text: {start}"), scorer, family, written,
                                       canary, rubric=_rubric("continuation"), expected="SFT and later sometimes pass",
                                       meta=dict(template="sft", start=start), smoke=True))
                else:
                    items.append(_item(probe, k, SFT.format(x=_OPEN[probe][k - 1]), scorer, family, written, canary,
                                       rubric=_rubric("open"), expected="SFT and later sometimes pass",
                                       meta=dict(template="sft"), smoke=True))
    return items, dict(seed=seed, canary=canary, written=written, smoke=smoke, max_operand=max_operand)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="eval/golden/private/items.jsonl")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--max-operand", type=int, default=99, help="M4's --max-operand: 99 real, 10 smoke")
    ap.add_argument("--seed", type=int, default=None, help="default: a fresh secret seed, recorded in private/")
    ap.add_argument("--force", action="store_true", help="overwrite an existing file")
    a = ap.parse_args()
    if os.path.exists(a.out) and not a.force:
        raise SystemExit(f"{a.out} exists; refusing to overwrite a golden set (use --force)")
    items, info = draft(smoke=a.smoke, max_operand=a.max_operand, seed=a.seed,
                        written=dt.date.today().isoformat())
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    json.dump(info, open(os.path.join(os.path.dirname(os.path.abspath(a.out)), "draft_info.json"), "w"), indent=2)
    todo = sum(TODO in json.dumps(it) for it in items)
    print(f"wrote {len(items)} items -> {a.out} ({'SMOKE: public template bank' if a.smoke else 'real'});"
          f" {todo} items still contain TODO; seed and canary in {os.path.dirname(a.out)}/draft_info.json")


if __name__ == "__main__":
    main()
