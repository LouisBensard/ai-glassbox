"""M5 Stage 9: the automaton accepts exactly the answer pattern; the compiled
token index equals the naive per-step check in every state; a masked random model
always produces a parsable answer, even when capped; masked tokens get probability 0.
Run: python -m pytest tests/test_constrain.py -q"""
import torch

from bench.trace import PASSAGE
from model import Config, MiniGPT
from serve.constrain import PATTERN, AnswerDFA, TokenIndex, apply_mask, constrained_answer, naive_mask
from tokeniser import Tokeniser


def test_automaton():
    d = AnswerDFA()
    for s, want in ((" 12", True), (" -7", True), ("12", False), (" ", False), (" 1a", False), (" -", False)):
        end = d.run(d.start, s)
        assert (end in d.accepting) == want == bool(PATTERN.fullmatch(s)), s


def _tok():
    return Tokeniser.train(" ".join(PASSAGE * 5) + " Answer: 12 -7 305 48 9 0 -66 " * 40, 360)


def test_index_equals_naive_and_masks():
    tok = _tok()
    idx = TokenIndex(tok, AnswerDFA())
    for s in range(AnswerDFA.n_states):
        for last in (False, True):
            assert torch.equal(idx.mask(s, last), naive_mask(tok, idx.dfa, s, last))
    z = torch.randn(tok.eot_id + 1)
    p = apply_mask(z, idx.mask(0)).softmax(-1)
    assert float(p[~idx.mask(0)].sum()) == 0.0 and abs(float(p.sum()) - 1) < 1e-6


def test_masked_random_model_always_parses():
    tok = _tok()
    torch.manual_seed(0)
    m = MiniGPT(Config(vocab_size=tok.eot_id + 1, d_model=32, n_layers=2, n_heads=2, n_kv_heads=2, d_ff=64, context=64)).eval()
    idx = TokenIndex(tok, AnswerDFA())
    for i in range(20):
        out = constrained_answer(m, tok, tok.encode(f"Question: What is {i} + 3?\nAnswer:"), 1 + i % 5, "index", idx, {})
        text = tok.decode([t for t in out if t != tok.eot_id])
        assert PATTERN.fullmatch(text), (i, text)
