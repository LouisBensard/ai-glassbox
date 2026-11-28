"""Stage 3 gate: each lever keeps exactly the set §6.4 says, on the §6.4 distribution.
Run: python -m pytest tests/test_sample.py -q"""
import torch
from sample import (apply_repetition_penalty, apply_temperature, min_p_filter, sample_next,
                    top_k_filter, top_p_filter)

LOGITS = torch.tensor([3.0, 2.5, 1.0, 0.5, -1.0])


def probs(l):
    return l.softmax(-1)


def test_temperature_zero_is_greedy():
    out = sample_next(LOGITS[None], temperature=0.0)
    assert out.item() == 0


def test_section_6_4_table():
    assert torch.allclose(probs(LOGITS), torch.tensor([.543, .329, .073, .045, .010]), atol=2e-3)
    assert torch.allclose(probs(apply_temperature(LOGITS, 0.5)), torch.tensor([.718, .264, .013, .005, .000]), atol=2e-3)
    assert torch.allclose(probs(top_k_filter(LOGITS, 2)), torch.tensor([.622, .378, 0, 0, 0]), atol=2e-3)
    assert torch.allclose(probs(top_p_filter(LOGITS, 0.8)), torch.tensor([.622, .378, 0, 0, 0]), atol=2e-3)
    assert torch.allclose(probs(min_p_filter(LOGITS, 0.1)), torch.tensor([.574, .348, .078, 0, 0]), atol=2e-3)
    assert torch.allclose(probs(top_p_filter(apply_temperature(LOGITS, 2.0), 0.8)),
                          torch.tensor([.466, .363, .171, 0, 0]), atol=2e-3)
    assert torch.isinf(min_p_filter(apply_temperature(LOGITS, 2.0), 0.1)).sum() == 0   # nothing cut


def test_truncations_never_empty_and_batch_safe():
    batch = torch.stack([LOGITS, LOGITS.flip(0)])
    for f in (lambda l: top_k_filter(l, 1), lambda l: top_p_filter(l, 0.01), lambda l: min_p_filter(l, 0.99)):
        out = f(batch)
        assert (~torch.isinf(out)).sum(-1).min() >= 1


def test_repetition_penalty_lowers_seen_tokens():
    seen = torch.tensor([[0, 4]])
    out = apply_repetition_penalty(LOGITS[None], seen, 2.0)
    assert out[0, 0] == 1.5 and out[0, 4] == -2.0 and out[0, 1] == 2.5


def test_sampling_respects_truncation():
    g = torch.Generator().manual_seed(0)
    draws = torch.cat([sample_next(LOGITS[None], top_k=2, generator=g) for _ in range(200)])
    assert set(draws.flatten().tolist()) <= {0, 1}
