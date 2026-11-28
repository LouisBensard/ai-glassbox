"""M4 Stage 1 gate: the template round-trips through the tokeniser at its edge,
the mask covers exactly the response tokens (eot included), multi-span masks
work for trajectories, and the masked loss ignores prompt positions.
Run: python -m pytest tests/test_format.py -q"""
import torch

from tokeniser import Tokeniser
from posttrain.format import IGNORE, collate, encode_example, masked_loss, masked_targets, render_sft


def _tok():
    text = ("Instruction: Name a color. Response: A red. Question: What is 7 + 5? Answer: 12 "
            "the cat sat on the mat and the dog ran to the park ") * 50
    return Tokeniser.train(text, 400)


def test_template_edge_is_a_chunk_boundary():
    tok = _tok()
    p, r = render_sft("Name a color.", "", "A red.")
    assert p == "Instruction: Name a color.\nResponse:" and r == " A red."
    assert tok.encode(p) + tok.encode(r) == tok.encode(p + r)       # step 2: encode(prompt)+encode(response) == encode(both)
    p2, _ = render_sft("Translate.", "bonjour", "hello")
    assert p2 == "Instruction: Translate.\nInput: bonjour\nResponse:"


def test_mask_covers_exactly_the_response_tokens_including_eot():
    tok = _tok()
    p, r = render_sft("Name a color.", "", "A red.")
    ids, spans = encode_example(tok, p, r, context=512)
    n_p, n_r = len(tok.encode(p)), len(tok.encode(r)) + 1
    assert spans == [(n_p, n_p + n_r)] and ids[-1] == tok.eot_id and len(ids) == n_p + n_r
    x, y = masked_targets(ids, spans)
    assert x.tolist() == ids[:-1]
    trained = [t for t in range(len(y)) if y[t] != IGNORE]
    assert trained == list(range(n_p - 1, n_p - 1 + n_r))              # positions predicting response tokens
    assert [y[t].item() for t in trained] == ids[n_p:]                 # and they predict exactly those tokens
    assert int((y != IGNORE).sum()) == n_r


def test_too_long_is_dropped_not_truncated():
    tok = _tok()
    p, r = render_sft("x " * 40, "", "y " * 40)
    assert encode_example(tok, p, r, context=16) is None


def test_multi_span_mask_for_a_trajectory():
    ids = list(range(10, 31))                       # 21 tokens: prompt 11, action 6, observation 2, action 2
    spans = [(11, 17), (19, 21)]                    # chapter step 21's example
    _, y = masked_targets(ids, spans)
    trained = [t + 1 for t in range(len(y)) if y[t] != IGNORE]
    assert trained == list(range(11, 17)) + list(range(19, 21))


def test_masked_loss_ignores_prompt_and_collate_pads_with_ignore():
    V = 50
    x1, y1 = torch.tensor([1, 2, 3]), torch.tensor([IGNORE, 5, 6])
    x2, y2 = torch.tensor([1, 2]), torch.tensor([IGNORE, 7])
    X, Y = collate([(x1, y1), (x2, y2)], pad_id=V - 1)
    assert X.shape == (2, 3) and Y[1, 2] == IGNORE and X[1, 2] == V - 1
    logits = torch.zeros(2, 3, V)
    logits[0, 1, 5] = 20.0; logits[0, 2, 6] = 20.0; logits[1, 1, 7] = 20.0   # perfect on every trained position
    assert masked_loss(logits, Y).item() < 1e-3
    logits[0, 0, 0] = 100.0                                                      # garbage on a prompt position changes nothing
    assert masked_loss(logits, Y).item() < 1e-3
