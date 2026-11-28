"""minigpt/bench/trace.py — the synthetic request trace (M5 build Stage 0; chapter steps 1–3).

A trace is the serving system's dataset: a list of requests, each carrying the
fields of chapter step 1 (the prompt, already in one of M4's templates; n_max;
sampling settings; the stop condition, end-of-text) plus an arrival time.  Every
later stage replays a trace through the server, so its distributions are
declared here and nowhere else:

  arrivals       a Poisson process at `rate` requests/s: gaps between arrivals are
                 exponential with mean 1/rate (step 3's "requests arriving at random")
  prompt length  lognormal in tokens, median `prompt_median`, shape `prompt_sigma`
  n_max          lognormal, median `output_median`, shape `output_sigma`, then cut so
                 that P + n_max <= context (the request must fit the model, step 10)
  kinds          `arith_share` arithmetic questions (Question:/Answer:, n_max 8,
                 temperature 0 — Stage 9's format mask runs on these); the rest are
                 instructions (Instruction:/Input:/Response:) whose Input passage is
                 grown sentence by sentence until the prompt reaches its drawn length
  shared prefix  `shared_share` of the instruction requests begin with the same
                 preamble, about `prefix_tokens` long (Stage 6's prefix cache hits on it)

Prompts are real text, not token ids, because the server's first job is to
tokenise them (step 2); `prompt_tokens` records the count under the tokeniser
the trace was built with.  The preamble ends in a newline, so its tokens are an
exact prefix of every prompt that starts with it (the tokeniser's chunks never
cross a newline followed by a letter); tests/test_trace.py checks this.

Usage (real tokeniser, the s110m serving setup; smoke values in README Stage 0):
  python bench/trace.py --tokeniser data_fw/tokeniser.json --n 500 --rate 4 --out traces/trace_500.jsonl
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root
from posttrain.data_pt import synth_alpaca  # noqa: E402
from posttrain.format import render_sft  # noqa: E402
from verifiers.arithmetic import generate as gen_arith  # noqa: E402

# The shared preamble: a system line and worked examples in the Instruction/Response
# template.  Lines are taken in order until the preamble reaches prefix_tokens.
PREAMBLE_LINES = [
    "System: Answer briefly, then stop.\n",
    "Instruction: Give the opposite of the word 'up'.\nResponse: down\n",
    "Instruction: Write one sentence about the garden.\nResponse: The garden was quiet and warm.\n",
    "Instruction: List two animals.\nResponse: cat and dog.\n",
    "Instruction: Answer with only yes or no.\nInput: Is a fox an animal?\nResponse: yes\n",
    "Instruction: Name a color.\nResponse: A green.\n",
    "Instruction: Give the opposite of the word 'early'.\nResponse: late\n",
    "Instruction: Write one sentence about the beach.\nResponse: The beach was bright and cold.\n",
]

# Passage sentences for long prompts: the Input field of "read this and answer" requests.
PASSAGE = [
    "The water cycle moves water between the oceans, the air and the land.",
    "Heat from the sun turns surface water into vapour, which rises and cools.",
    "Cooling vapour condenses into droplets, and the droplets gather as clouds.",
    "When droplets grow heavy they fall as rain, snow or hail.",
    "Rivers carry much of the fallen water back towards the sea.",
    "Some water soaks into the ground and is stored for years in rock.",
    "Plants draw water from the soil and release vapour through their leaves.",
    "Teachers often show the cycle with a jar, warm water and a cold lid.",
    "A common misconception is that clouds are made of vapour rather than droplets.",
    "Students can record the temperature and the amount of rain each day.",
    "Over a year, the same water may pass through the cycle several times.",
    "Changes in temperature alter how quickly each part of the cycle runs.",
]
PASSAGE_INSTRUCTIONS = [
    "Summarize the passage in one sentence.",
    "List two facts from the passage.",
    "What is the main idea of the passage?",
    "Write one question a student could answer from the passage.",
]


# ------------------------------------------------------------------ building
def build_preamble(tok, prefix_tokens: int) -> str:
    """Preamble lines in order until the text is at least prefix_tokens long."""
    text = ""
    for line in PREAMBLE_LINES:
        text += line
        if len(tok.encode(text)) >= prefix_tokens:
            break
    return text


def _instruction_prompt(tok, rng: random.Random, target: int, cap: int, preamble: str) -> str:
    """The shortest natural prompt that reaches `target` tokens without passing
    `cap`: a short synthetic instruction if that is already long enough, else a
    passage request whose Input grows one sentence at a time."""
    pair = synth_alpaca(1, seed=rng.randrange(1 << 30))[0]
    short = preamble + render_sft(pair["instruction"], pair["input"])[0]
    if len(tok.encode(short)) >= target:
        return short
    instr, sents, best = rng.choice(PASSAGE_INSTRUCTIONS), [], short
    start = rng.randrange(len(PASSAGE))
    while len(sents) < 200:
        sents.append(PASSAGE[(start + len(sents)) % len(PASSAGE)])
        prompt = preamble + render_sft(instr, " ".join(sents))[0]
        n = len(tok.encode(prompt))
        if n > cap:                                  # one sentence too many: keep the previous prompt
            break
        best = prompt
        if n >= target:
            break
    return best


def make_trace(tok, n: int, *, rate: float = 4.0, seed: int = 0, context: int = 512,
               prompt_median: float = 96, prompt_sigma: float = 0.6,
               output_median: float = 40, output_sigma: float = 0.8, min_output: int = 4,
               arith_share: float = 0.2, shared_share: float = 0.5, prefix_tokens: int = 64,
               temperature: float = 0.8, top_p: float = 0.9) -> list[dict]:
    """-> n request dicts, sorted by arrival.  Deterministic given seed.
    Fields: id, arrival (s), kind, prompt, prompt_tokens, n_max, temperature,
    top_p, shared_prefix, prefix_len and prefix_chars (the shared preamble's length
    in tokens and in characters, 0 if none), answer (arithmetic only)."""
    rng = random.Random(seed)
    preamble = build_preamble(tok, prefix_tokens)
    pre_len = len(tok.encode(preamble))
    cap = context - min_output                       # the longest prompt that still leaves room to answer
    t, out = 0.0, []
    arith = gen_arith(n, seed=seed, max_operand=99, split=None)
    for i in range(n):
        t += rng.expovariate(rate)                   # Poisson arrivals: exponential gaps, mean 1/rate
        if rng.random() < arith_share:
            p = arith[i]
            prompt, shared, n_max, temp, topp = p["prompt"], False, 8, 0.0, 1.0
            answer = p["answer"]
        else:
            shared = rng.random() < shared_share
            target = int(round(rng.lognormvariate(math.log(prompt_median), prompt_sigma)))
            target = max(8, min(target, cap))
            prompt = _instruction_prompt(tok, rng, target, cap, preamble if shared else "")
            if shared and len(tok.encode(prompt)) > cap:    # tiny contexts: no room for the preamble
                shared, prompt = False, _instruction_prompt(tok, rng, target, cap, "")
            n_max = int(round(rng.lognormvariate(math.log(output_median), output_sigma)))
            temp, topp, answer = temperature, top_p, None
        ids = tok.encode(prompt)
        assert len(ids) <= cap, f"prompt of {len(ids)} tokens leaves no room to answer in context {context}"
        n_max = max(min_output, min(n_max, context - len(ids)))   # P + n_max <= context
        out.append(dict(id=i, arrival=round(t, 6), kind="arith" if answer is not None else "instruct",
                        prompt=prompt, prompt_tokens=len(ids), n_max=n_max, temperature=temp, top_p=topp,
                        shared_prefix=shared, prefix_len=pre_len if shared else 0,
                        prefix_chars=len(preamble) if shared else 0, answer=answer))
    return out


# ---------------------------------------------------------------- the queue
def queue_wait_mm1(rho: float, service_time: float) -> float:
    """Step 3: mean wait before service in an M/M/1 queue, W_q = rho/(1-rho) * S.
    Infinite at rho >= 1: the queue grows without bound."""
    return math.inf if rho >= 1 else rho / (1 - rho) * service_time


def simulate_fcfs(arrivals: list[float], services: list[float]) -> list[float]:
    """One server, first come first served: each request's wait before service.
    Each waits for the one ahead of it, if that one is still in service when it
    arrives: W_next = max(0, W + S - gap).  A check on step 3's formula with real
    arrival times instead of an assumption."""
    waits, w = [0.0], 0.0
    for k in range(1, len(arrivals)):
        w = max(0.0, w + services[k - 1] - (arrivals[k] - arrivals[k - 1]))
        waits.append(w)
    return waits


# ----------------------------------------------------------------- file io
def write_trace(path: str, trace: list[dict]) -> None:
    """Infrastructure: one JSON object per line."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in trace:
            f.write(json.dumps(r) + "\n")


def read_trace(path: str) -> list[dict]:
    """Infrastructure."""
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    from tokeniser import Tokeniser
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokeniser", required=True)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--rate", type=float, default=4.0, help="mean arrivals per second")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--context", type=int, default=512, help="the served model's context (s110m: 512)")
    ap.add_argument("--prompt-median", type=float, default=96)
    ap.add_argument("--prompt-sigma", type=float, default=0.6)
    ap.add_argument("--output-median", type=float, default=40)
    ap.add_argument("--output-sigma", type=float, default=0.8)
    ap.add_argument("--arith-share", type=float, default=0.2)
    ap.add_argument("--shared-share", type=float, default=0.5)
    ap.add_argument("--prefix-tokens", type=int, default=64)
    ap.add_argument("--out", default="traces/trace.jsonl")
    a = ap.parse_args()
    tok = Tokeniser.load(a.tokeniser)
    tr = make_trace(tok, a.n, rate=a.rate, seed=a.seed, context=a.context, prompt_median=a.prompt_median,
                    prompt_sigma=a.prompt_sigma, output_median=a.output_median, output_sigma=a.output_sigma,
                    arith_share=a.arith_share, shared_share=a.shared_share, prefix_tokens=a.prefix_tokens)
    write_trace(a.out, tr)
    print(f"wrote {len(tr)} requests over {tr[-1]['arrival']:.1f} s -> {a.out}")


if __name__ == "__main__":
    main()
