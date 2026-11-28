"""minigpt/posttrain/data_pt.py — the post-training datasets: real loaders and synthetic stand-ins.

Real (build Stage 0 fetches them with curl):
  load_alpaca(path)        tatsu-lab/alpaca parquet: columns instruction, input, output
  load_ultrafeedback(path) HuggingFaceH4/ultrafeedback_binarized train_prefs parquet:
                           prompt, chosen (messages), rejected (messages), score_chosen, score_rejected

Synthetic (the smoke path; same code paths, same formats):
  synth_alpaca(n)          short templated instruction/response pairs
  synth_prefs(n)           (prompt, chosen, rejected) triples where the chosen response answers the
                           prompt and the rejected one answers a different prompt — learnable only by
                           reading the prompt — with a deliberate length bias in the chosen side,
                           so Stage 0's length-gap measurement has something to find (chapter step 6)

Everything downstream consumes plain dicts: {"instruction","input","output"} and
{"prompt","chosen","rejected"}.  The arithmetic cold-start slice comes from
verifiers/arithmetic.py and is rendered with its own template (step 2).
"""
from __future__ import annotations

import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root
from verifiers.arithmetic import generate as gen_arith  # noqa: E402

ALPACA_URL = "https://huggingface.co/datasets/tatsu-lab/alpaca/resolve/main/data/train-00000-of-00001-a09b74b3ef9c3b56.parquet"
ULTRAFEEDBACK_URL = ("https://huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized/resolve/main/data/"
                     "train_prefs-00000-of-00001.parquet")


# ----------------------------------------------------------------- real
def load_alpaca(path: str) -> list[dict]:
    import pyarrow.parquet as pq
    t = pq.read_table(path, columns=["instruction", "input", "output"]).to_pylist()
    return [dict(instruction=r["instruction"], input=r["input"] or "", output=r["output"]) for r in t]


def _last_assistant(messages) -> str:
    """UltraFeedback stores chosen/rejected as [user turn, assistant turn]."""
    for m in reversed(messages):
        if m.get("role") == "assistant":
            return m["content"]
    return messages[-1]["content"]


def load_ultrafeedback(path: str) -> list[dict]:
    import pyarrow.parquet as pq
    t = pq.read_table(path, columns=["prompt", "chosen", "rejected", "score_chosen", "score_rejected"]).to_pylist()
    return [dict(prompt=r["prompt"], chosen=_last_assistant(r["chosen"]), rejected=_last_assistant(r["rejected"]),
                 score_chosen=r["score_chosen"], score_rejected=r["score_rejected"]) for r in t]


# ------------------------------------------------------------- synthetic
_COLORS = ["red", "blue", "green", "yellow", "white", "black"]
_ANIMALS = ["cat", "dog", "bird", "frog", "duck", "fox", "bear", "horse"]
_THINGS = ["ball", "hat", "box", "cake", "kite", "book", "cup", "star"]
_PLACES = ["park", "house", "garden", "beach", "forest", "kitchen", "school", "pond"]
_ADJ = ["big", "small", "quiet", "bright", "old", "new", "warm", "cold"]
_OPP = [("hot", "cold"), ("big", "small"), ("up", "down"), ("day", "night"), ("fast", "slow"),
        ("wet", "dry"), ("open", "closed"), ("early", "late")]
_FILLER = [" It was fun.", " That is all.", " I hope this helps.", " Let me know if you need more."]


def _synth_pair(rng: random.Random) -> dict:
    kind = rng.randrange(5)
    if kind == 0:
        c, items = rng.choice([("color", _COLORS), ("animal", _ANIMALS), ("thing", _THINGS), ("place", _PLACES)])
        return dict(instruction=f"Name a {c}.", input="", output=f"A {rng.choice(items)}.")
    if kind == 1:
        c, items = rng.choice([("colors", _COLORS), ("animals", _ANIMALS), ("things", _THINGS)])
        a, b = rng.sample(items, 2)
        return dict(instruction=f"List two {c}.", input="", output=f"{a} and {b}.")
    if kind == 2:
        p = rng.choice(_PLACES)
        return dict(instruction=f"Write one sentence about the {p}.", input="",
                    output=f"The {p} was {rng.choice(_ADJ)} and {rng.choice(_ADJ)}.")
    if kind == 3:
        a, b = rng.choice(_OPP)
        if rng.random() < 0.5:
            a, b = b, a
        return dict(instruction=f"Give the opposite of the word '{a}'.", input="", output=f"{b}")
    a = rng.choice(_ANIMALS)
    return dict(instruction="Answer with only yes or no.", input=f"Is a {a} an animal?", output="yes")


def synth_alpaca(n: int, seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    return [_synth_pair(rng) for _ in range(n)]


def synth_prefs(n: int, seed: int = 1, length_bias: float = 0.6) -> list[dict]:
    """chosen answers the prompt; rejected answers another prompt.  With
    probability length_bias the chosen response gets a filler sentence — the
    planted length bias Stage 0 measures and the length-normalised DPO variant
    exists to counter."""
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        a, b = _synth_pair(rng), _synth_pair(rng)
        while b["output"] == a["output"]:
            b = _synth_pair(rng)
        chosen = a["output"] + (rng.choice(_FILLER) if rng.random() < length_bias else "")
        out.append(dict(prompt=a["instruction"] + ((" " + a["input"]) if a["input"] else ""),
                        chosen=chosen, rejected=b["output"], score_chosen=8.0, score_rejected=3.0))
    return out


def arith_sft(n: int, seed: int = 0, max_operand: int = 99) -> list[dict]:
    """The cold-start slice (chapter step 4): train-split problems rendered as
    (prompt, response) with the arithmetic template already applied."""
    return [dict(prompt=p["prompt"], response=f" {p['answer']}", answer=p["answer"])
            for p in gen_arith(n, seed, max_operand=max_operand, split="train")]
