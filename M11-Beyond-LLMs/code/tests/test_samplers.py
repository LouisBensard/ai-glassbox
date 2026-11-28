"""Stage 3 gate (part 1). Steps 15, 16, 18 and 21: every sampler, driven by the exact denoiser of the
two-picture pile from the shared start x4 = (0.3, 1.1, -0.7, 0.4), reproduces the chapter's tables."""
import torch
from pytest import approx

from minidiffusion import minidiffusion as M
from minidiffusion.data import toy_pair, toy_training_example

S = M.make_schedule("toy")
PILE, LABELS = toy_pair()
X4 = torch.tensor([[0.3, 1.1, -0.7, 0.4]], dtype=torch.float64)
EPS = lambda x, t, y=None: M.ideal_eps(x, t, S, PILE, LABELS, y)
VEL = lambda x, tau, y=None: M.ideal_velocity(x, tau, PILE, LABELS, y)
LEFT = torch.tensor([1])


def test_level_sequence():
    assert M.level_sequence(4) == [4, 3, 2, 1, 0]
    assert M.level_sequence(4, 2) == [4, 2, 0]
    assert M.level_sequence(1000, 4) == [1000, 750, 500, 250, 0]


def test_ancestral_step15():
    zs = [torch.tensor([v], dtype=torch.float64) for v in
          ([-0.5, 0.2, 0.9, -0.3], [0.4, -0.6, 0.1, 0.7], [-0.2, 0.5, -0.8, 0.3])]
    out, path = M.sample_ancestral(EPS, S, X4, noises=zs, return_path=True)
    assert path[1][0].tolist() == approx([0.067, 0.705, 0.347, -0.460], abs=6e-4)
    assert path[2][0].tolist() == approx([0.790, 0.013, 0.105, -0.267], abs=6e-4)
    assert path[3][0].tolist() == approx([0.845, 0.117, -0.199, -0.650], abs=6e-4)
    assert out[0].tolist() == approx([1.000, 0.888, -0.888, -1.000], abs=6e-4)


def test_ddim_four_and_two_passes_step16():
    out, path = M.sample_ddim(EPS, S, X4, steps=4, return_path=True)
    assert path[1][0].tolist() == approx([0.534, 1.099, -0.732, 0.108], abs=6e-4)
    assert path[2][0].tolist() == approx([0.769, 1.141, -0.847, -0.255], abs=6e-4)
    assert path[3][0].tolist() == approx([0.942, 1.168, -0.985, -0.623], abs=6e-4)
    assert out[0].tolist() == approx([1, 1, -1, -1], abs=6e-4)
    out2, path2 = M.sample_ddim(EPS, S, X4, steps=2, return_path=True)
    assert path2[1][0].tolist() == approx([0.769, 1.002, -0.707, -0.255], abs=6e-4)
    assert out2[0].tolist() == approx([1.000, 0.979, -0.979, -1.000], abs=6e-4)


def test_guidance_at_training_example_step18():
    x0, t2, eps_bar = toy_training_example()
    x2 = M.q_sample(x0, t2, S, eps_bar)
    a, b = S.abar[2].sqrt(), (1 - S.abar[2]).sqrt()
    t = torch.tensor([2.0], dtype=torch.float64)
    rows = {0: ([-0.286, 0.515, 0.792, -0.645], [1.000, 0.329, -0.329, -1.000]),
            1: ([-0.286, 1.792, -0.485, -0.645], [1, -1, 1, -1]),
            3: ([-0.286, 4.345, -3.038, -0.645], [1.000, -3.657, 3.657, -1.000]),
            7.5: ([-0.286, 10.089, -8.782, -0.645], [1.000, -9.636, 9.636, -1.000])}
    for s, (smudge, guess) in rows.items():
        e = M.guided_eps(EPS, x2, t, LEFT, s)
        assert e[0].tolist() == approx(smudge, abs=6e-4), s
        assert ((x2 - b * e) / a)[0].tolist() == approx(guess, abs=6e-4), s


def test_guided_ddim_step18():
    for s, x2 in {0: [0.769, 1.141, -0.847, -0.255], 1: [0.769, 0.260, 0.034, -0.255],
                  3: [0.769, -0.886, 1.180, -0.255]}.items():
        out, path = M.sample_ddim(EPS, S, X4, steps=4, y=LEFT, guidance_scale=s, return_path=True)
        assert path[2][0].tolist() == approx(x2, abs=6e-4), s
        assert out[0].tolist() == approx([1, 1, -1, -1] if s == 0 else [1, -1, 1, -1], abs=6e-4), s


def test_euler_one_two_four_steps_step21():
    assert M.sample_euler(VEL, X4, steps=1)[0].tolist() == approx([1, 0, 0, -1], abs=6e-4)
    out2, path2 = M.sample_euler(VEL, X4, steps=2, return_path=True)
    assert path2[1][0].tolist() == approx([0.65, 0.55, -0.35, -0.30], abs=6e-4)
    assert out2[0].tolist() == approx([1.000, 0.947, -0.947, -1.000], abs=6e-4)
    out4, path4 = M.sample_euler(VEL, X4, steps=4, return_path=True)
    assert path4[1][0].tolist() == approx([0.475, 0.825, -0.525, 0.05], abs=6e-4)
    assert path4[2][0].tolist() == approx([0.65, 0.729, -0.529, -0.30], abs=6e-4)
    assert path4[3][0].tolist() == approx([0.825, 0.858, -0.758, -0.65], abs=6e-4)
    assert out4[0].tolist() == approx([1, 1, -1, -1], abs=6e-4)
