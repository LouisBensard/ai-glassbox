"""Stage 2 gate (part 2). Steps 12, 17, 20 and 38: the exact denoiser and the exact velocity for a
finite pile reproduce the chapter's tables."""
import torch
from pytest import approx

from minidiffusion import minidiffusion as M
from minidiffusion.data import toy_pair, toy_training_example

S = M.make_schedule("toy")
PILE, LABELS = toy_pair()
A, B = PILE[0:1], PILE[1:2]
_, _, EPS_BAR = toy_training_example()
X2 = M.q_sample(A, 2, S, EPS_BAR)


def test_plausibility_and_guess_step12():
    ab = S.abar[2]
    w, m = M.pile_posterior(X2, ab.sqrt(), 1 - ab, PILE)
    assert w[0].tolist() == approx([0.664, 0.336], abs=6e-4)
    assert m[0].tolist() == approx([1.0, 0.329, -0.329, -1.0], abs=6e-4)


def test_exact_denoiser_table_step12():
    e = M.ideal_eps(X2, 2, S, PILE)
    assert e[0].tolist() == approx([-0.286, 0.515, 0.792, -0.645], abs=6e-4)
    score = -e / (1 - S.abar[2]).sqrt()
    assert score[0].tolist() == approx([0.397, -0.715, -1.098, 0.895], abs=6e-4)
    loss_a = ((EPS_BAR - e) ** 2).sum().item()
    eps_if_b = (X2 - S.abar[2].sqrt() * B) / (1 - S.abar[2]).sqrt()
    loss_b = ((eps_if_b - e) ** 2).sum().item()
    assert loss_a == approx(0.832, abs=6e-4)
    assert loss_b == approx(3.259, abs=6e-4)
    assert 0.664 * loss_a + 0.336 * loss_b == approx(1.647, abs=6e-4)


def test_exact_denoiser_is_loss_minimiser_step12():
    """The exact denoiser beats any perturbation of itself on the expected loss at a fixed x_t."""
    g = torch.Generator().manual_seed(0)
    ab = S.abar[2]
    w, _ = M.pile_posterior(X2, ab.sqrt(), 1 - ab, PILE)
    eps_n = (X2 - ab.sqrt() * PILE) / (1 - ab).sqrt()  # the smudge each pile picture would imply
    best = M.ideal_eps(X2, 2, S, PILE)
    expected = lambda e: (w[0] * ((eps_n - e) ** 2).sum(1)).sum().item()
    for _ in range(20):
        assert expected(best + 0.05 * torch.randn(1, 4, generator=g, dtype=torch.float64)) > expected(best)


def test_conditional_predictions_step17():
    assert M.ideal_eps(X2, 2, S, PILE, LABELS, torch.tensor([0]))[0].tolist() == approx(EPS_BAR[0].tolist(), abs=6e-4)
    assert M.ideal_eps(X2, 2, S, PILE, LABELS, torch.tensor([1]))[0].tolist() == approx(
        [-0.286, 1.792, -0.485, -0.645], abs=6e-4)
    # The null slip sees the whole pile: same as unconditional.
    assert torch.allclose(M.ideal_eps(X2, 2, S, PILE, LABELS, torch.tensor([-1])), M.ideal_eps(X2, 2, S, PILE))


def test_exact_velocity_step20():
    a, b = S.abar[2].sqrt(), (1 - S.abar[2]).sqrt()
    tau = (b / (a + b)).item()
    assert tau == approx(0.510, abs=6e-4)
    x_tau = M.fm_interpolate(A, EPS_BAR, tau)
    assert x_tau[0].tolist() == approx([0.344, 0.424, 0.243, -0.819], abs=6e-4)
    assert torch.allclose(x_tau, X2 / (a + b), atol=1e-12)
    target = EPS_BAR - A
    v = M.ideal_velocity(x_tau, tau, PILE)
    assert target[0].tolist() == approx([-1.286, -1.130, 2.437, 0.355], abs=6e-4)
    assert v[0].tolist() == approx([-1.286, 0.187, 1.120, 0.355], abs=6e-4)
    assert ((target - v) ** 2).sum().item() == approx(3.466, abs=6e-4)
    assert (target ** 2).sum().item() == approx(8.994, abs=6e-4)
    assert ((target - v) ** 2).sum().item() == approx(((EPS_BAR - M.ideal_eps(X2, 2, S, PILE)) ** 2).sum().item()
                                                      / (1 - tau) ** 2, rel=1e-9)


def test_two_mode_action_flow_step38():
    actions = torch.tensor([[-1.0, 0.0], [1.0, 0.0]], dtype=torch.float64)
    v_fn = lambda x, tau, y=None: M.ideal_velocity(x, tau, actions)
    out = M.sample_euler(v_fn, torch.tensor([[0.3, -0.5]], dtype=torch.float64), steps=4)
    assert out[0].tolist() == approx([0.997, 0.000], abs=6e-4)
    assert actions.mean(0).tolist() == approx([0.0, 0.0])  # the regression answer: no action at all
