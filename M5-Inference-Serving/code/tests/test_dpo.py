"""M4 Stage 3 gate: the DPO loss is exactly ln 2 when the policy is the reference
(chapter step 12), its implicit rewards recover a declared reward difference on
the chapter's toy (steps 11–12), its gradient pushes the chosen response up and
the rejected one down (step 13), and sequence_logprob sums over response tokens
only.  Run: python -m pytest tests/test_dpo.py -q"""
import math

import torch

from model import Config, MiniGPT
from posttrain.dpo import dpo_loss, sequence_logprob
from posttrain.format import IGNORE, collate, encode_example, masked_targets, render_sft
from tokeniser import Tokeniser


def _tok():
    return Tokeniser.train("Instruction: Name a color. Response: A red. A blue. 12 13 " * 40, 400)


def _model(tok):
    torch.manual_seed(0)
    return MiniGPT(Config(vocab_size=400, d_model=32, n_layers=2, n_heads=2, n_kv_heads=2, d_ff=64, context=64))


def test_loss_is_ln2_when_policy_equals_reference():
    tok = _tok(); m = _model(tok)
    p, c = render_sft("Name a color.", "", "A red.")
    _, r = render_sft("Name a color.", "", "A blue.")
    pairs = [(masked_targets(*encode_example(tok, p, c, 64)), masked_targets(*encode_example(tok, p, r, 64)))]
    X, Y = collate([pairs[0][0], pairs[0][1]], pad_id=399)
    lp, ln = sequence_logprob(m, X, Y)
    loss, margin, r_w, r_l = dpo_loss(lp[:1], lp[1:], lp[:1], lp[1:], beta=0.1)
    assert abs(loss.item() - math.log(2)) < 1e-6 and abs(margin.item()) < 1e-6 and r_w.item() == 0.0


def test_chapter_toy_recovers_the_reward_gap():
    # step 11's optimum (beta = 1, rewards 1.2 / 0.4 / 0): pi* = (0.458, 0.069, 0.473) from pi_ref = (0.21, 0.07, 0.72)
    beta, ref = 1.0, torch.tensor([0.21, 0.07, 0.72])
    r = torch.tensor([1.2, 0.4, 0.0])
    pi = ref * torch.exp(r / beta); Z = pi.sum(); pi = pi / Z
    assert abs(math.log(Z) - 0.420) < 2e-3                              # beta log Z = the optimum's value
    loss, margin, r_w, r_l = dpo_loss(torch.log(pi[:1]), torch.log(pi[1:2]), torch.log(ref[:1]), torch.log(ref[1:2]), beta)
    assert abs(margin.item() - 0.8) < 1e-5                              # r_w - r_l recovered; Z cancelled
    assert abs(loss.item() - (-math.log(torch.sigmoid(torch.tensor(0.8)).item()))) < 1e-6
    assert abs(loss.item() - 0.371) < 1e-3


def test_gradient_pushes_chosen_up_and_rejected_down():
    pi_w = torch.tensor([-3.0], requires_grad=True); pi_l = torch.tensor([-3.5], requires_grad=True)
    loss, *_ = dpo_loss(pi_w, pi_l, torch.tensor([-3.0]), torch.tensor([-3.5]), beta=0.1)
    loss.sum().backward()
    assert pi_w.grad.item() < 0 and pi_l.grad.item() > 0                # descent raises log pi(y_w), lowers log pi(y_l)
    assert abs(abs(pi_w.grad.item()) - 0.5 * 0.1) < 1e-6                # weight sigma(0) = 0.5 at initialisation, times beta


def test_sequence_logprob_sums_response_tokens_only():
    tok = _tok(); m = _model(tok)
    p, c = render_sft("Name a color.", "", "A red.")
    ids, spans = encode_example(tok, p, c, 64)
    x, y = masked_targets(ids, spans)
    X, Y = collate([(x, y)], pad_id=399)
    lp, ln = sequence_logprob(m, X, Y)
    assert ln.item() == int((Y != IGNORE).sum())
    logits, _ = m(X)
    logp = torch.log_softmax(logits.float(), -1)[0]
    manual = sum(logp[t, Y[0, t]].item() for t in range(Y.shape[1]) if Y[0, t] != IGNORE)
    assert abs(lp.item() - manual) < 1e-4


def test_length_norm_divides_by_response_length():
    lp_w, lp_l = torch.tensor([-4.0]), torch.tensor([-2.0])
    ref_w, ref_l = torch.tensor([-6.0]), torch.tensor([-3.0])
    _, m_plain, *_ = dpo_loss(lp_w, lp_l, ref_w, ref_l, 1.0)
    _, m_norm, *_ = dpo_loss(lp_w, lp_l, ref_w, ref_l, 1.0, len_w=torch.tensor([4]), len_l=torch.tensor([2]), length_norm=True)
    assert abs(m_plain.item() - 1.0) < 1e-6 and abs(m_norm.item() - 0.0) < 1e-6   # (2/4) - (1/2) = 0
