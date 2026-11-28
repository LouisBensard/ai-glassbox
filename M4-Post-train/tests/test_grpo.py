"""M4 Stage 4–5 gates: group advantages are (r - mean)/std (chapter step 16), the
k3 estimator is non-negative per token and its expectation is the exact KL
(step 17's guided derivation, checked numerically), the clipped objective's
gradient moves probability toward rewarded completions and away from the
others, an all-same group yields no gradient, sample_group truncates after the
first eot, and the lenient verifier rewards the hack the exact one rejects
(step 24).  Run: python -m pytest tests/test_grpo.py -q"""
import math

import torch

from model import Config, MiniGPT
from posttrain.grpo import completion_logprobs, group_advantages, grpo_loss, kl_k3, sample_group
from verifiers.arithmetic import verify_exact, verify_lenient


def test_group_advantages_match_the_chapter_group():
    r = torch.tensor([1.0, 0.0, 0.0, 1.0])
    assert torch.allclose(group_advantages(r), torch.tensor([1.0, -1.0, -1.0, 1.0]), atol=1e-4)
    assert torch.allclose(group_advantages(r, "dr"), torch.tensor([0.5, -0.5, -0.5, 0.5]))
    assert torch.allclose(group_advantages(torch.zeros(4)), torch.zeros(4))         # all-same: zero advantages


def test_k3_is_nonnegative_and_its_expectation_is_the_kl():
    # a three-outcome toy: pi_theta vs pi_ref, as in chapter steps 9 and 17
    pi = torch.tensor([0.40, 0.05, 0.55]); ref = torch.tensor([0.21, 0.07, 0.72])
    k3 = kl_k3(torch.log(ref), torch.log(pi))
    assert (k3 >= 0).all()
    expected = (pi * k3).sum().item()                                                # E_{o ~ pi}[k3]
    kl = (pi * torch.log(pi / ref)).sum().item()                                     # exact KL(pi || ref)
    assert abs(expected - kl) < 1e-6 and abs(kl - 0.093) < 1e-3                     # the chapter's 0.093 nats
    # the chapter's per-token values: u = 0.45/0.52 -> 0.010 ; u = 0.08/0.06 -> 0.046
    assert abs(kl_k3(torch.log(torch.tensor(0.45)), torch.log(torch.tensor(0.52))).item() - 0.010) < 1e-3
    assert abs(kl_k3(torch.log(torch.tensor(0.08)), torch.log(torch.tensor(0.06))).item() - 0.046) < 1e-3


def test_grpo_loss_gradient_direction_and_all_same_group():
    G, L = 4, 3
    logp_old = torch.full((G, L), -1.0)
    logp_new = logp_old.clone().requires_grad_(True)
    mask = torch.ones(G, L)
    adv = group_advantages(torch.tensor([1.0, 0.0, 0.0, 1.0]))
    loss, kl = grpo_loss(logp_new, logp_old, logp_old, adv, mask, beta=0.04)
    loss.backward()
    assert kl.item() == 0.0                                                          # policy == reference at the start
    assert (logp_new.grad[0] < 0).all() and (logp_new.grad[3] < 0).all()             # descent raises rewarded completions
    assert (logp_new.grad[1] > 0).all() and (logp_new.grad[2] > 0).all()             # and lowers the others
    g2 = logp_old.clone().requires_grad_(True)
    loss2, _ = grpo_loss(g2, logp_old, logp_old, group_advantages(torch.ones(G)), mask, beta=0.04)
    loss2.backward()
    assert torch.allclose(g2.grad, torch.zeros_like(g2.grad))                        # all-same group: no gradient


def test_clip_caps_the_ratio():
    logp_old = torch.zeros(1, 1); mask = torch.ones(1, 1); adv = torch.tensor([1.0])
    inside, _ = grpo_loss(torch.log(torch.tensor([[1.1]])), logp_old, logp_old, adv, mask, beta=0.0)
    outside, _ = grpo_loss(torch.log(torch.tensor([[1.5]])), logp_old, logp_old, adv, mask, beta=0.0)
    assert abs(-inside.item() - 1.1) < 1e-5 and abs(-outside.item() - 1.2) < 1e-5  # min(1.5*A, clip(1.5)*A) = 1.2


def test_sample_group_truncates_after_first_eot_and_logprobs_align():
    torch.manual_seed(0)
    cfg = Config(vocab_size=64, d_model=16, n_layers=1, n_heads=2, n_kv_heads=2, d_ff=32, context=32)
    m = MiniGPT(cfg)
    eot = cfg.vocab_size - 1
    comps = sample_group(m, [1, 2, 3], G=6, max_new=10, eot=eot, device=torch.device("cpu"),
                         generator=torch.Generator().manual_seed(0))
    assert len(comps) == 6 and all(1 <= len(c) <= 10 for c in comps)
    for c in comps:
        assert eot not in c[:-1]                                                     # nothing after the first eot survives
    logp, mask = completion_logprobs(m, [1, 2, 3], comps, pad=eot, device=torch.device("cpu"))
    assert logp.shape == mask.shape == (6, max(len(c) for c in comps))
    # the token-level log-probs are those of the model on the real sequence
    c0 = comps[0]
    logits, _ = m(torch.tensor([[1, 2, 3] + c0[:-1]]))
    manual = torch.log_softmax(logits[0, 2:].float(), -1).gather(-1, torch.tensor(c0)[:, None]).squeeze(-1)
    assert torch.allclose(logp[0, :len(c0)], manual, atol=1e-5)


def test_lenient_verifier_rewards_the_hack():
    key = 12
    assert verify_exact(key, " 10 11 12 13 14<|eot|>") == 0 and verify_lenient(key, " 10 11 12 13 14<|eot|>") == 1
    assert verify_exact(key, " 12<|eot|>") == verify_lenient(key, " 12<|eot|>") == 1
