"""Stage 2 gate (part 1). Steps 9-11 and 13: the posterior, the identity behind noise prediction,
the per-level weights, the simplified loss, the timestep embedding, and the flow-loss weighting."""
import torch
from pytest import approx

from minidiffusion import minidiffusion as M
from minidiffusion.data import toy_pair, toy_training_example

S = M.make_schedule("toy")
A = toy_pair()[0][0:1]
_, _, EPS_BAR = toy_training_example()


def _x2():
    return M.q_sample(A, 2, S, EPS_BAR)


def test_posterior_t2_step9():
    mu, var = M.posterior(A, _x2(), 2, S)
    ab, beta, alpha = S.abar, S.beta, S.alpha
    assert (ab[1].sqrt() * beta[2] / (1 - ab[2])).item() == approx(0.6880, abs=1e-4)
    assert (alpha[2].sqrt() * (1 - ab[1]) / (1 - ab[2])).item() == approx(0.2979, abs=1e-4)
    assert var.item() == approx(0.1538, abs=1e-4)
    assert mu[0].tolist() == approx([0.833, 0.867, -0.586, -1.033], abs=6e-4)


def test_eps_parameterisation_identity_step10():
    """mu_tilde(x_t, x0) - mu_theta(x_t, eps_hat) = beta_t / (sqrt(alpha_t) sqrt(1 - abar_t)) (eps_hat - eps)
    for any x0, eps, eps_hat and level; and the true smudge recovers mu_tilde exactly."""
    g = torch.Generator().manual_seed(0)
    for sched in (S, M.make_schedule("linear", 1000)):
        for t in ([2, 3, 4] if sched.T == 4 else [2, 100, 500, 999, 1000]):
            x0, eps, eps_hat = (torch.randn(16, 7, generator=g, dtype=torch.float64) for _ in range(3))
            xt = M.q_sample(x0, t, sched, eps)
            mu_tilde, _ = M.posterior(x0, xt, t, sched)
            assert torch.allclose(M.p_mean_from_eps(xt, t, eps, sched), mu_tilde, atol=1e-9)
            coef = sched.beta[t] / (sched.alpha[t].sqrt() * (1 - sched.abar[t]).sqrt())
            diff = mu_tilde - M.p_mean_from_eps(xt, t, eps_hat, sched)
            assert torch.allclose(diff, coef * (eps_hat - eps), atol=1e-9)


def test_level_weights_step10():
    """KL term = ||mu_tilde - mu_theta||^2 / (2 beta_tilde) = w_t ||eps - eps_hat||^2."""
    ws = []
    for t in (2, 3, 4):
        beta_tilde = (1 - S.abar[t - 1]) / (1 - S.abar[t]) * S.beta[t]
        ws.append((S.beta[t] ** 2 / (2 * beta_tilde * S.alpha[t] * (1 - S.abar[t]))).item())
    assert ws == approx([1.667, 1.442, 2.475], abs=6e-4)


def test_zero_apprentice_example_step10_11():
    x2 = _x2()
    mu = M.p_mean_from_eps(x2, 2, torch.zeros_like(x2), S)
    assert mu[0].tolist() == approx([0.628, 0.774, 0.443, -1.495], abs=6e-4)
    mu_tilde, var = M.posterior(A, x2, 2, S)
    assert ((mu_tilde - mu) ** 2).sum().item() / (2 * var.item()) == approx(4.299, abs=6e-4)
    zero = lambda x, t, y=None: torch.zeros_like(x)
    assert M.loss_eps(zero, A, S, t=torch.tensor([2]), eps=EPS_BAR).item() == approx(2.579, abs=6e-4)


def test_timestep_embedding_step13():
    e = M.timestep_embedding(torch.tensor([2.0]), 4)
    assert e[0].tolist() == approx([0.909, -0.416, 0.020, 1.000], abs=6e-4)


def test_flow_loss_is_weighted_noise_loss_step22():
    """||v - v_hat||^2 = ||eps - eps_hat||^2 / (1 - tau)^2 when v_hat comes from eps_hat on the same point."""
    g = torch.Generator().manual_seed(1)
    x0, eps, eps_hat = (torch.randn(32, 5, generator=g, dtype=torch.float64) for _ in range(3))
    tau = torch.rand(32, 1, generator=g, dtype=torch.float64) * 0.98 + 0.01
    y = M.fm_interpolate(x0, eps, tau[:, 0])
    x0_hat = (y - tau * eps_hat) / (1 - tau)
    v_err = ((eps - x0) - (eps_hat - x0_hat)).pow(2).sum(1)
    assert torch.allclose(v_err, (eps - eps_hat).pow(2).sum(1) / (1 - tau[:, 0]) ** 2, atol=1e-9)
