"""Stage 3 gate (part 2). Step 22: one deterministic diffusion step equals one Euler step of the
straight-path flow, in rescaled coordinates, for any pair of levels and any prediction; so whole
chains agree too. Checked to 1e-5 on random inputs (float64, so in practice to ~1e-12)."""
import torch
from pytest import approx

from minidiffusion import minidiffusion as M
from minidiffusion.data import toy_pair

PILE = toy_pair()[0]


def test_one_step_equivalence_random():
    g = torch.Generator().manual_seed(0)
    for sched in (M.make_schedule("toy"), M.make_schedule("linear", 1000), M.make_schedule("cosine", 1000)):
        for _ in range(50):
            t = int(torch.randint(2, sched.T + 1, (1,), generator=g))
            s = int(torch.randint(0, t, (1,), generator=g))
            x_t, e = (torch.randn(8, 6, generator=g, dtype=torch.float64) for _ in range(2))
            ab_t, ab_s = sched.abar[t], sched.abar[s]
            x0_hat = (x_t - (1 - ab_t).sqrt() * e) / ab_t.sqrt()
            x_s = ab_s.sqrt() * x0_hat + (1 - ab_s).sqrt() * e                 # step 16
            y_t, tau_t, v = M.eps_to_velocity(x_t, e, ab_t)
            tau_s = (1 - ab_s).sqrt() / ((1 - ab_s).sqrt() + ab_s.sqrt())
            y_s_euler = y_t + (tau_s - tau_t[:, None]) * v                     # step 21
            y_s_ddim = x_s / (ab_s.sqrt() + (1 - ab_s).sqrt())
            assert (y_s_euler - y_s_ddim).abs().max().item() < 1e-5


class _RandomNet(torch.nn.Module):
    """A fixed random smooth function of (x, t): stands in for any trained eps-network."""

    def __init__(self, d, seed):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.W1 = torch.randn(d + 1, 64, generator=g, dtype=torch.float64) / (d + 1) ** 0.5
        self.W2 = torch.randn(64, d, generator=g, dtype=torch.float64) / 8

    def forward(self, x, t, y=None):
        t = torch.as_tensor(t, dtype=x.dtype).expand(x.shape[0])
        return torch.tanh(torch.cat([x, t[:, None] / 1000], 1) @ self.W1) @ self.W2


def test_full_chain_equivalence_random():
    """sample_ddim(steps=k) == sample_euler on the matching tau grid with eps converted to velocity."""
    for kind, T, steps in (("linear", 1000, 10), ("cosine", 1000, 7), ("toy", 4, 4), ("linear", 1000, 1000)):
        sched = M.make_schedule(kind, T)
        net = _RandomNet(3, seed=steps)
        x_T = torch.randn(64, 3, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
        levels = M.level_sequence(T, steps)
        a = sched.abar[levels].sqrt()
        b = (1 - sched.abar[levels]).sqrt()
        taus = (b / (a + b)).tolist()
        tau_to_level = {round(tv, 12): lv for tv, lv in zip(taus, levels)}

        def v_fn(y, tau, _y=None):
            lv = tau_to_level[round(float(tau[0]), 12)]
            ab = sched.abar[lv]
            x = y * (ab.sqrt() + (1 - ab).sqrt())
            e = net(x, torch.tensor(float(lv), dtype=torch.float64))
            return M.eps_to_velocity(x, e, ab)[2]

        ddim = M.sample_ddim(net, sched, x_T, steps=steps)
        y_T = x_T / (a[0] + b[0])
        euler = M.sample_euler(v_fn, y_T, taus=taus)  # at tau = 0, y = x
        assert (ddim - euler).abs().max().item() < 1e-5, kind


def test_canon_one_step_step22():
    """The chapter's table: x4 = (0.3, 1.1, -0.7, 0.4) to level 2, both routes give y2 = (0.544, 0.708, -0.500, -0.180)."""
    sched = M.make_schedule("toy")
    x4 = torch.tensor([[0.3, 1.1, -0.7, 0.4]], dtype=torch.float64)
    e = M.ideal_eps(x4, 4, sched, PILE)
    y4, tau4, v = M.eps_to_velocity(x4, e, sched.abar[4])
    assert tau4.item() == approx(0.833, abs=6e-4)
    assert y4[0].tolist() == approx([0.255, 0.935, -0.595, 0.340], abs=6e-4)
    a2, b2 = sched.abar[2].sqrt(), (1 - sched.abar[2]).sqrt()
    tau2 = (b2 / (a2 + b2)).item()
    euler = y4 + (tau2 - tau4.item()) * v
    ddim = M.sample_ddim(lambda x, t, y=None: M.ideal_eps(x, t, sched, PILE), sched, x4, steps=2,
                         return_path=True)[1][1] / (a2 + b2)
    for route in (euler, ddim):
        assert route[0].tolist() == approx([0.544, 0.708, -0.500, -0.180], abs=6e-4)
