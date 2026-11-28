"""M5 Stage 0 gate: the trace is reproducible from its seed, every request fits
the context, the arrival rate matches the set rate within 5%, the shared preamble
is an exact token prefix, and the queue simulation reproduces step 3's formula.
Run: python -m pytest tests/test_trace.py -q"""
import random
import statistics

import pytest

from bench.trace import PASSAGE, PREAMBLE_LINES, make_trace, queue_wait_mm1, simulate_fcfs
from tokeniser import Tokeniser


@pytest.fixture(scope="module")
def tok():
    # A small tokeniser trained on the trace's own text banks, so the test needs no data files.
    text = " ".join(PREAMBLE_LINES * 20 + PASSAGE * 20) + " Question: What is 12 + 7? Answer: 19 " * 50
    return Tokeniser.train(text, 400)


def test_reproducible_from_seed(tok):
    a = make_trace(tok, 200, seed=3)
    b = make_trace(tok, 200, seed=3)
    c = make_trace(tok, 200, seed=4)
    assert a == b
    assert a != c


def test_every_request_fits_the_context(tok):
    for context in (512, 64):
        kw = {} if context == 512 else dict(prompt_median=20, output_median=10, prefix_tokens=16)
        tr = make_trace(tok, 300, seed=1, context=context, **kw)
        for r in tr:
            assert r["prompt_tokens"] == len(tok.encode(r["prompt"]))
            assert r["prompt_tokens"] + r["n_max"] <= context, r
            assert r["n_max"] >= 4


def test_arrival_rate_within_5_percent(tok):
    rate = 4.0
    tr = make_trace(tok, 4000, seed=0, rate=rate)
    measured = len(tr) / tr[-1]["arrival"]
    assert abs(measured / rate - 1) < 0.05, measured
    assert all(b["arrival"] >= a["arrival"] for a, b in zip(tr, tr[1:]))


def test_shared_preamble_is_an_exact_token_prefix(tok):
    tr = make_trace(tok, 300, seed=2)
    shared = [r for r in tr if r["shared_prefix"]]
    assert len(shared) > 50
    for r in shared:
        pre = tok.encode(r["prompt"][: r["prefix_chars"]])
        assert len(pre) == r["prefix_len"]
        assert tok.encode(r["prompt"])[: r["prefix_len"]] == pre


def test_fcfs_simulation_matches_mm1_formula():
    rng = random.Random(0)
    lam, rho = 1.0, 0.5
    S = rho / lam
    t, arr = 0.0, []
    for _ in range(200_000):
        t += rng.expovariate(lam)
        arr.append(t)
    services = [rng.expovariate(1 / S) for _ in arr]
    sim = statistics.mean(simulate_fcfs(arr, services))
    assert abs(sim / queue_wait_mm1(rho, S) - 1) < 0.05, (sim, queue_wait_mm1(rho, S))
    assert queue_wait_mm1(1.0, S) == float("inf")
