"""Stage 1 gate. Steps 3-5: the forward process and the schedules, against the chapter's numbers."""
import torch
from pytest import approx

from minidiffusion import minidiffusion as M
from minidiffusion.data import toy_pair, to_unit_range, toy_training_example

A, B = toy_pair()[0]
EPS1 = torch.tensor([[0.5, -1.0, 0.8, 0.3]], dtype=torch.float64)
EPS2 = torch.tensor([[-0.6, 0.4, 1.2, -0.9]], dtype=torch.float64)


def test_unit_range():
    assert to_unit_range(torch.tensor([0.0, 255.0, 127.5])).tolist() == approx([-1.0, 1.0, 0.0])


def test_mean_blur_step1():
    pile = toy_pair()[0]
    c = pile.mean(0)
    assert c.tolist() == approx([1, 0, 0, -1])
    mse = lambda ans: ((pile - ans) ** 2).sum(1).mean().item()          # mean over the pile
    assert ((pile - c) ** 2).sum(1).tolist() == approx([2, 2])
    assert [mse(c), mse(pile[0]), mse(pile[1])] == approx([2, 4, 4])     # the blur wins by a factor of two


def test_toy_schedule_step5():
    s = M.make_schedule("toy")
    assert s.T == 4
    assert s.abar[1:].tolist() == approx([0.8, 0.48, 0.192, 0.0384])
    assert s.abar[1:].sqrt().tolist() == approx([0.894, 0.693, 0.438, 0.196], abs=6e-4)
    assert (1 - s.abar[1:]).sqrt().tolist() == approx([0.447, 0.721, 0.899, 0.981], abs=6e-4)
    assert s.snr()[1:].tolist() == approx([4.00, 0.923, 0.238, 0.040], abs=6e-4)


def test_forward_steps_and_jump_step3_4():
    s = M.make_schedule("toy")
    x0 = A[None]
    x1 = M.forward_step(x0, 1, s, EPS1)
    x2 = M.forward_step(x1, 2, s, EPS2)
    assert x1[0].tolist() == approx([1.118, 0.447, -0.537, -0.760], abs=6e-4)
    assert x2[0].tolist() == approx([0.487, 0.599, 0.343, -1.158], abs=6e-4)
    # The two smudges combine into one: eps_bar = (sqrt(a2 b1) eps1 + sqrt(b2) eps2) / sqrt(1 - abar_2).
    eps_bar = (0.3464 * EPS1 + 0.6325 * EPS2) / 0.7211
    assert eps_bar[0].tolist() == approx([-0.286, -0.130, 1.437, -0.645], abs=6e-4)
    _, _, exact = toy_training_example()
    assert M.q_sample(x0, 2, s, exact)[0].tolist() == approx(x2[0].tolist(), abs=1e-12)


def test_jump_matches_chain_in_distribution_step4():
    """Many two-step chains vs many one-jump draws: same mean and variance per pixel."""
    s = M.make_schedule("toy")
    g = torch.Generator().manual_seed(0)
    n = 200_000
    x0 = A.expand(n, 4)
    chain = M.forward_step(M.forward_step(x0, 1, s, torch.randn(n, 4, generator=g, dtype=torch.float64)), 2, s,
                           torch.randn(n, 4, generator=g, dtype=torch.float64))
    jump = M.q_sample(x0, 2, s, torch.randn(n, 4, generator=g, dtype=torch.float64))
    assert chain.mean(0).tolist() == approx(jump.mean(0).tolist(), abs=0.01)
    assert chain.var(0).tolist() == approx([0.52] * 4, abs=0.01)
    assert jump.var(0).tolist() == approx([0.52] * 4, abs=0.01)


def test_real_schedules_step5():
    lin, cos = M.make_schedule("linear", 1000), M.make_schedule("cosine", 1000)
    assert [lin.abar[t].item() for t in (250, 500, 750)] == approx([0.524, 0.0786, 0.00335], rel=5e-3)
    assert lin.abar[1000].item() == approx(4.0e-5, rel=0.02)
    assert int((lin.abar[1:] < 0.01).sum()) == 327
    assert lin.snr()[500].item() == approx(0.085, abs=6e-4)
    assert [cos.abar[t].item() for t in (250, 500, 750)] == approx([0.847, 0.494, 0.144], abs=6e-4)
    assert cos.abar[1000].item() == approx(2.4e-9, rel=0.03)
    assert int((cos.abar[1:] < 0.01).sum()) == 65
    assert cos.snr()[500].item() == approx(0.98, abs=0.01)
