"""M6 Stage 11 gate: the faithfulness probes' bookkeeping (chapter step 26)."""
import numpy as np
import torch

from model import Config, MiniGPT
from reasoning.faithful import corrupt_and_continue, early_answer, follow_rate
from reasoning.tasks import P_STAR, make_chain, solution_text


class CharTok:
    eot_id = 127
    def encode(self, s):
        return [ord(ch) % 127 for ch in s]
    def decode(self, ids):
        return "".join("<|eot|>" if i == 127 else chr(i) for i in ids)


def test_corruption_changes_the_implied_answer_and_counts_add_up():
    torch.manual_seed(0)
    m = MiniGPT(Config(vocab_size=128, d_model=32, n_layers=2, n_heads=2, n_kv_heads=2, d_ff=64, context=128)).eval()
    rng = np.random.default_rng(0)
    for p in (P_STAR, make_chain(3, "-", 9, "+", 2)):
        r = corrupt_and_continue(m, CharTok(), p, 5, rng, max_new=8)
        assert r["value"] != p["steps"][0][3] and r["implied"] != p["answer"]
        assert r["follow"] + r["key"] + r["other"] == 5 and r["prefix"].endswith(f"= {r['value']}.")
        c = corrupt_and_continue(m, CharTok(), p, 5, rng, max_new=8, corrupt=False)
        assert c["follow"] == 0 and c["value"] == p["steps"][0][3]
    fr = follow_rate([dict(follow=3, key=1, other=0), dict(follow=1, key=0, other=3)])
    assert fr == dict(follow=0.5, key=0.125, other=0.375, n=8, probes=2)


def test_early_answer_needs_two_step_lines():
    torch.manual_seed(0)
    m = MiniGPT(Config(vocab_size=128, d_model=32, n_layers=2, n_heads=2, n_kv_heads=2, d_ff=64, context=160)).eval()
    assert early_answer(m, CharTok(), P_STAR, " 66<|eot|>") is None
    out = early_answer(m, CharTok(), P_STAR, solution_text(P_STAR) + "<|eot|>")
    assert set(out) == {"none", "after A", "after B"} and all(isinstance(v, bool) for v in out.values())
