"""M6 Stage 2 gate: the step-by-step fine-tuning data (chapter steps 5–6)."""
import re

import torch

from model import Config, MiniGPT
from posttrain.format import IGNORE
from posttrain.measure import heldout_loss
from posttrain.sft import train_sft
from reasoning.cot import build_cot_examples, parses, response_text
from reasoning.tasks import P_STAR, generate_tasks, parse_final, solution_text


class CharTok:
    """A character-level stand-in tokeniser: one id per character, eot = 127."""
    eot_id = 127

    def encode(self, s):
        return [ord(ch) % 127 for ch in s]

    def decode(self, ids):
        return "".join("<|eot|>" if i == 127 else chr(i) for i in ids)


def test_examples_train_on_the_response_only():
    tok = CharTok()
    probs = generate_tasks(50, seed=1, max_operand=20)
    for style in ("direct", "cot", "filler"):
        exs, dropped = build_cot_examples(tok, probs, style, context=256)
        assert dropped == 0 and len(exs) == 50
        for p, (x, y) in zip(probs, exs):
            trained = [int(t) for t in y if t != IGNORE]
            want = response_text(p, style, tok)
            assert tok.decode(trained) == want + "<|eot|>"            # exactly the response and its stop
    assert build_cot_examples(tok, probs, "cot", context=40)[1] == 50   # too long: dropped, never truncated


def test_filler_matches_length_and_carries_no_working():
    tok = CharTok()
    for p in generate_tasks(100, seed=2) + [P_STAR]:
        f = response_text(p, "filler", tok)
        assert len(tok.encode(f)) >= len(tok.encode(solution_text(p)))
        assert re.findall(r"-?\d+", f) == [str(p["answer"])] and parse_final(f) == p["answer"]
        assert parses("filler", f + "<|eot|>") and parses("cot", solution_text(p) + "<|eot|>")
        assert not parses("cot", solution_text(p)) and parses("direct", f" {p['answer']}<|eot|>")


def test_train_sft_unchanged_learns_the_format():
    torch.manual_seed(0)
    cfg = Config(vocab_size=128, d_model=32, n_layers=2, n_heads=2, n_kv_heads=2, d_ff=64, context=96)
    m = MiniGPT(cfg)
    tok = CharTok()
    exs, _ = build_cot_examples(tok, generate_tasks(300, seed=3, max_operand=9), "cot", cfg.context)
    before = heldout_loss(m, exs[:40], "cpu")
    train_sft(m, exs[40:], "cpu", epochs=4, batch=16, peak_lr=3e-3, log_every=10_000)
    assert heldout_loss(m, exs[:40], "cpu") < 0.7 * before
