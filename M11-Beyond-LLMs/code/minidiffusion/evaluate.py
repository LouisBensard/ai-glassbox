"""Evaluation and the traced pass. One subcommand per README stage.

    python -m minidiffusion.evaluate toy                                   # Stage 3: samplers on the exact denoiser
    python -m minidiffusion.evaluate toy-model --ckpt ckpt/toy_eps.pt      # Stage 4: trained vs exact apprentice
    python -m minidiffusion.evaluate nfe --eps ckpt/moons_eps.pt --flow ckpt/moons_flow.pt   # Stage 5
    python -m minidiffusion.evaluate guidance --ckpt ckpt/moons_cond.pt    # Stage 6
    python -m minidiffusion.evaluate digits --ckpt ckpt/mnist_cond.pt --source mnist       # Stage 7
    python -m minidiffusion.evaluate trace --ckpt ckpt/toy_eps.pt          # Stage 8: one input through the repo
"""
import argparse
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import data as D
from . import minidiffusion as M
from .train import load_checkpoint

OUT = "out"


# ---------------------------------------------------------------- metrics (infrastructure)
def sliced_wasserstein(a, b, n_proj=256, seed=0):
    """Distance between two equal-size point clouds: project both onto random unit directions,
    sort each projection, average the squared gaps, take the square root (SW_2). 0 for identical
    distributions up to sampling error. Infrastructure, taught nowhere (evaluation is M7)."""
    n = min(len(a), len(b))
    a, b = a[:n].double().cpu(), b[:n].double().cpu()
    g = torch.Generator().manual_seed(seed)
    d = torch.randn(a.shape[1], n_proj, generator=g, dtype=torch.float64)
    d = d / d.norm(dim=0, keepdim=True)
    pa, _ = (a @ d).sort(0)
    pb, _ = (b @ d).sort(0)
    return ((pa - pb) ** 2).mean().sqrt().item()


def nearest_label(points, ref_x, ref_y, chunk=2048):
    """Label and distance of each point's nearest reference point. Infrastructure, taught nowhere."""
    labels, dists = [], []
    for i in range(0, len(points), chunk):
        d = torch.cdist(points[i:i + chunk].float().cpu(), ref_x.float().cpu())
        m, j = d.min(1)
        labels.append(ref_y.cpu()[j])
        dists.append(m)
    return torch.cat(labels), torch.cat(dists)


def _fmt(v):
    return "(" + ", ".join(f"{x:.3f}" for x in v) + ")"


# ---------------------------------------------------------------- Stage 3
def run_toy_canon():
    """Every sampler driven by the exact denoiser of the two-picture pile (steps 15, 16, 18, 21, 22)."""
    S = M.make_schedule("toy")
    pile, labels = D.toy_pair()
    x4 = torch.tensor([[0.3, 1.1, -0.7, 0.4]], dtype=torch.float64)
    eps = lambda x, t, y=None: M.ideal_eps(x, t, S, pile, labels, y)
    vel = lambda x, tau, y=None: M.ideal_velocity(x, tau, pile, labels, y)
    zs = [torch.tensor([v], dtype=torch.float64) for v in
          ([-0.5, 0.2, 0.9, -0.3], [0.4, -0.6, 0.1, 0.7], [-0.2, 0.5, -0.8, 0.3])]
    print("start x4 =", _fmt(x4[0]))
    out, path = M.sample_ancestral(eps, S, x4, noises=zs, return_path=True)
    print("step 15 ancestral, 4 passes (NFE 4):", " -> ".join(_fmt(p[0]) for p in path[1:]))
    for k in (4, 2, 1):
        out, path = M.sample_ddim(eps, S, x4, steps=k, return_path=True)
        print(f"step 16 DDIM, {k} pass(es) (NFE {k}):", " -> ".join(_fmt(p[0]) for p in path[1:]))
    for k in (1, 2, 4):
        out, path = M.sample_euler(vel, x4, steps=k, return_path=True)
        print(f"step 21 Euler, N = {k} (NFE {k}):", " -> ".join(_fmt(p[0]) for p in path[1:]))
    for s in (0, 1, 3):
        out, path = M.sample_ddim(eps, S, x4, steps=4, y=torch.tensor([1]), guidance_scale=s, return_path=True)
        print(f"step 18 DDIM 4 passes, slip 'left bright', s = {s} (NFE 8): x2 = {_fmt(path[2][0])}, x0 = {_fmt(out[0])}")
    e = eps(x4, 4)
    y4, tau4, v = M.eps_to_velocity(x4, e, S.abar[4])
    a2, b2 = S.abar[2].sqrt(), (1 - S.abar[2]).sqrt()
    tau2 = (b2 / (a2 + b2)).item()
    ddim2 = M.sample_ddim(eps, S, x4, steps=2, return_path=True)[1][1] / (a2 + b2)
    print(f"step 22 tau4 = {tau4.item():.3f}, tau2 = {tau2:.3f}; y4 = {_fmt(y4[0])}")
    print(f"        Euler y2 = {_fmt((y4 + (tau2 - tau4.item()) * v)[0])};  DDIM y2 = {_fmt(ddim2[0])}")


# ---------------------------------------------------------------- Stage 4
@torch.no_grad()
def check_toy_model(ckpt, n=200_000, seed=0):
    """A trained toy apprentice against the exact one (steps 12, 14)."""
    model, S, cfg, _ = load_checkpoint(ckpt, "cpu")
    model = model.double()
    pile, labels = D.toy_pair()
    _, _, eps_bar = D.toy_training_example()
    x2 = M.q_sample(pile[0:1], 2, S, eps_bar)
    print(f"checkpoint {ckpt}: objective {cfg['objective']}, schedule {cfg['schedule']}, {cfg['steps']} steps")
    print(f"at the training example x2 = {_fmt(x2[0])}, t = 2:")
    learned, exact = model(x2, torch.tensor([2.0], dtype=torch.float64)), M.ideal_eps(x2, 2, S, pile)
    print(f"  trained EMA apprentice: {_fmt(learned[0])}")
    print(f"  exact apprentice eps*:  {_fmt(exact[0])}")
    print(f"  max abs gap: {(learned - exact).abs().max().item():.3f}")
    g = torch.Generator().manual_seed(seed)
    x0 = pile[torch.randint(0, 2, (n,), generator=g)]
    t = torch.randint(1, S.T + 1, (n,), generator=g)
    e = torch.randn(n, 4, generator=g, dtype=torch.float64)
    xt = M.q_sample(x0, t, S, e)
    loss = lambda pred: M._sumsq(e - pred).mean().item()
    l_model = loss(model(xt, t.double()))
    l_exact = loss(M.ideal_eps(xt, t, S, pile))
    l_zero = loss(torch.zeros_like(xt))
    print(f"expected L_simple over {n:,} fresh (picture, level, smudge) draws:")
    print(f"  zero apprentice {l_zero:.4f} | trained {l_model:.4f} | exact optimum {l_exact:.4f} | "
          f"trained / optimum = {l_model / l_exact:.4f}")
    sheets = torch.randn(10_000, 4, generator=g, dtype=torch.float64)
    print("DDIM 4 passes from the same 10,000 fresh sheets:  within 0.1 of a pile picture   within 0.1 of the blur")
    near = {}
    for name, f in (("trained", model), ("exact", lambda x, t, y=None: M.ideal_eps(x, t, S, pile))):
        xs = M.sample_ddim(f, S, sheets, steps=4)
        near[name] = (torch.cdist(xs, pile).min(1).values < 0.1).double().mean().item()
        blur = (torch.cdist(xs, pile.mean(0, keepdim=True))[:, 0] < 0.1).double().mean().item()
        print(f"  {name:<8s}                                         {near[name]:.4f}                        {blur:.4f}")
    return dict(l_model=l_model, l_exact=l_exact, gap=(learned - exact).abs().max().item(), near=near)


# ---------------------------------------------------------------- Stage 5
@torch.no_grad()
def nfe_sweep(eps_ckpt, flow_ckpt, nfes=(1, 2, 4, 10, 25, 100, 1000), n=5000, seed=0):
    """Sample quality against network calls for the three samplers on the 2-D pile (steps 15, 16, 21)."""
    eps_model, S, _, _ = load_checkpoint(eps_ckpt, "cpu")
    flow_model, _, _, _ = load_checkpoint(flow_ckpt, "cpu")
    ref, _ = D.two_moons(n, seed=101)
    floor = sliced_wasserstein(ref, D.two_moons(n, seed=202)[0])
    g = torch.Generator().manual_seed(seed)
    start = torch.randn(n, 2, generator=g)
    print(f"sliced Wasserstein distance to {n:,} held-out moon points (lower is better); "
          f"two independent data samples score {floor:.4f}")
    print("   NFE   ancestral   DDIM     Euler(flow)")
    rows = {}
    for k in nfes:
        anc = sliced_wasserstein(M.sample_ancestral(eps_model, S, start, steps=k, generator=g), ref)
        ddim = sliced_wasserstein(M.sample_ddim(eps_model, S, start, steps=k), ref)
        eul = sliced_wasserstein(M.sample_euler(flow_model, start, steps=k), ref)
        rows[k] = (anc, ddim, eul)
        print(f"  {k:>5d}   {anc:.4f}     {ddim:.4f}   {eul:.4f}")
    _plot_samples(eps_model, flow_model, S, start[:2000], ref[:2000])
    return rows, floor


def _plot_samples(eps_model, flow_model, S, start, ref):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(3, 4, figsize=(12, 9), sharex=True, sharey=True)
    for j, k in enumerate((1, 4, 10, 100)):
        for i, (name, x) in enumerate((("ancestral", M.sample_ancestral(eps_model, S, start, steps=k)),
                                       ("DDIM", M.sample_ddim(eps_model, S, start, steps=k)),
                                       ("Euler (flow)", M.sample_euler(flow_model, start, steps=k)))):
            ax[i, j].scatter(ref[:, 0], ref[:, 1], s=1, c="lightgrey")
            ax[i, j].scatter(x[:, 0], x[:, 1], s=1)
            ax[i, j].set_title(f"{name}, NFE {k}")
            ax[i, j].set_xlim(-2.5, 2.5)
            ax[i, j].set_ylim(-1.8, 1.8)
    fig.tight_layout()
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(f"{OUT}/nfe_sweep.png", dpi=100)
    plt.close(fig)
    print(f"wrote {OUT}/nfe_sweep.png")


# ---------------------------------------------------------------- Stage 6
@torch.no_grad()
def guidance_2d(ckpt, scales=(0.0, 1.0, 3.0, 7.5), n=4000, steps=50, seed=0):
    """Classifier-free guidance on the labelled 2-D pile (steps 17, 18)."""
    model, S, cfg, _ = load_checkpoint(ckpt, "cpu")
    ref_x, ref_y = D.two_moons(20_000, seed=303)
    g = torch.Generator().manual_seed(seed)
    start = torch.randn(n, 2, generator=g)
    want = torch.randint(0, 2, (n,), generator=g)
    print(f"checkpoint {ckpt}: p_uncond {cfg['p_uncond']}; DDIM {steps} passes, {2 * steps} network calls each")
    print("  scale s   on requested moon   SW distance to the requested moon's data   mean distance to nearest data point")
    rows = {}
    for s in scales:
        x = M.sample_ddim(model, S, start, steps=steps, y=want, guidance_scale=s)
        lab, dist = nearest_label(x, ref_x, ref_y)
        acc = (lab == want).float().mean().item()
        swd = sum(sliced_wasserstein(x[want == k], ref_x[ref_y == k]) for k in (0, 1)) / 2
        rows[s] = (acc, swd, dist.mean().item())
        print(f"  {s:>7.1f}   {acc:.3f}               {swd:.4f}                                     {dist.mean().item():.4f}")
    return rows


# ---------------------------------------------------------------- Stage 7
class DigitClassifier(nn.Module):
    """A small convolutional classifier used only to score generated digits. Infrastructure, taught nowhere."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                                 nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                                 nn.Flatten(), nn.Dropout(0.3), nn.Linear(64 * 7 * 7, 10))

    def forward(self, x):
        return self.net(x)


def train_classifier(source, root="data", epochs=None, device=None, path=None):
    """Infrastructure, taught nowhere. Trains on the training split, reports test accuracy, saves."""
    device = M.pick_device(device)
    x, y = D.load_digits(source, root, True)
    xt, yt = D.load_digits(source, root, False)
    epochs = epochs or (2 if source == "mnist" else 30)
    torch.manual_seed(0)
    clf = DigitClassifier().to(device)
    opt = torch.optim.Adam(clf.parameters(), 1e-3)
    for ep in range(epochs):
        perm = torch.randperm(len(x))
        clf.train()
        for i in range(0, len(x), 128):
            idx = perm[i:i + 128]
            xb = x[idx].to(device)
            xb = xb + 0.05 * torch.randn_like(xb)  # light noise so near-miss samples are not out of distribution
            loss = F.cross_entropy(clf(xb), y[idx].to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
    clf.eval()
    with torch.no_grad():
        acc = sum((clf(xt[i:i + 1000].to(device)).argmax(1).cpu() == yt[i:i + 1000]).sum().item()
                  for i in range(0, len(xt), 1000)) / len(xt)
    print(f"classifier [{source}]: {epochs} epochs, test accuracy {acc:.4f}")
    if path:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save(clf.state_dict(), path)
    return clf, acc


@torch.no_grad()
def digits_eval(ckpt, source, root="data", scales=(0.0, 1.0, 3.0, 5.0), steps=50, per_class=20, device=None):
    """Classifier-free guidance on digits: does the sample show the requested digit? (steps 13, 17, 18)"""
    device = M.pick_device(device)
    model, S, cfg, _ = load_checkpoint(ckpt, device)
    clf_path = f"ckpt/classifier_{source}.pt"
    if os.path.exists(clf_path):
        clf = DigitClassifier().to(device)
        clf.load_state_dict(torch.load(clf_path, map_location=device))
        clf.eval()
    else:
        clf, _ = train_classifier(source, root, device=device, path=clf_path)
    want = torch.arange(10).repeat_interleave(per_class).to(device)
    g = torch.Generator().manual_seed(0)
    start = torch.randn(len(want), 1, 28, 28, generator=g).to(device)
    print(f"checkpoint {ckpt}: DDIM {steps} passes, {per_class} samples per digit")
    print("  scale s   classifier agrees with requested digit   mean max-pixel   fraction of pixels beyond [-1, 1]")
    rows = {}
    for s in scales:
        x = M.sample_ddim(model, S, start, steps=steps, y=want, guidance_scale=s)
        acc = (clf(x.clamp(-1, 1)).argmax(1) == want).float().mean().item()
        rows[s] = acc
        print(f"  {s:>7.1f}   {acc:.3f}                                    {x.amax((1, 2, 3)).mean().item():.3f}"
              f"            {((x.abs() > 1).float().mean().item()):.4f}")
        from .explore import save_grid
        os.makedirs(OUT, exist_ok=True)
        order = torch.arange(len(want)).reshape(10, per_class)[:, :10].T.reshape(-1)
        save_grid(x[order.to(device)], f"{OUT}/digits_{source}_s{s:g}.png")
    print(f"wrote {OUT}/digits_{source}_s*.png (each column one requested digit, 0..9)")
    return rows


# ---------------------------------------------------------------- Stage 8: traced pass
@torch.no_grad()
def trace(ckpt=None):
    """One input through every function of the repo, with shapes and values (the WALKTHROUGH traced pass)."""
    S = M.make_schedule("toy")
    pile, labels = D.toy_pair()
    if ckpt:
        model, S_ck, _, _ = load_checkpoint(ckpt, "cpu")
        model = model.double()
    else:
        model = M.MLPDenoiser(4, num_classes=None).double()
    p = torch.tensor([255.0, 255.0, 0.0, 0.0])
    print("data.to_unit_range       stored pixels", p.tolist(), "->", D.to_unit_range(p).tolist())
    x0 = pile[0:1]
    print("data.toy_pair            x0 = a, shape", tuple(x0.shape), x0[0].tolist())
    print("make_schedule('toy')     abar[1..4] =", [round(v, 4) for v in S.abar[1:].tolist()])
    _, _, eps_bar = D.toy_training_example()
    x2 = M.q_sample(x0, 2, S, eps_bar)
    print("q_sample(t=2, eps_bar)   x2 =", _fmt(x2[0]))
    mu, var = M.posterior(x0, x2, 2, S)
    print("posterior                mu_tilde =", _fmt(mu[0]), f"beta_tilde = {var.item():.4f}")
    emb = M.timestep_embedding(torch.tensor([2.0]), 4)
    print("timestep_embedding(2, 4)", _fmt(emb[0]), "(the network itself uses width", model.cond.emb_dim, ")")
    t = torch.tensor([2.0], dtype=torch.float64)
    c = model.cond(t, None, 1, x2.device)
    h = model.inp(x2)
    print(f"MLPDenoiser.cond         conditioning vector shape {tuple(c.shape)}, first 3 {_fmt(c[0, :3])}")
    print(f"MLPDenoiser.inp          hidden shape {tuple(h.shape)}")
    for i, blk in enumerate(model.blocks):
        h = h + blk(h + c)
        print(f"  block {i}                hidden norm {h.norm().item():.3f}")
    e_hat = model.out(h)
    print("MLPDenoiser.out          eps_hat =", _fmt(e_hat[0]))
    print("ideal_eps                eps*    =", _fmt(M.ideal_eps(x2, 2, S, pile)[0]))
    print(f"loss_eps (this example)  {M._sumsq(eps_bar - e_hat).item():.4f}   (exact optimum here: 0.832; zero net: 2.579)")
    mu_theta = M.p_mean_from_eps(x2, 2, e_hat, S)
    print("p_mean_from_eps          mu_theta =", _fmt(mu_theta[0]))
    x4 = torch.tensor([[0.3, 1.1, -0.7, 0.4]], dtype=torch.float64)
    print("sample_ddim(steps=4)     from x4", _fmt(x4[0]), "->", _fmt(M.sample_ddim(model, S, x4, steps=4)[0]))
    y4, tau4, v = M.eps_to_velocity(x4, model(x4, torch.tensor([4.0], dtype=torch.float64)), S.abar[4])
    print(f"eps_to_velocity          y4 = {_fmt(y4[0])}, tau4 = {tau4.item():.3f}, v_hat = {_fmt(v[0])}")
    tau = 0.510
    print("fm_interpolate(0.510)    x_tau =", _fmt(M.fm_interpolate(x0, eps_bar, tau)[0]))
    print("ideal_velocity           v* =", _fmt(M.ideal_velocity(M.fm_interpolate(x0, eps_bar, tau), tau, pile)[0]))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["toy", "toy-model", "nfe", "guidance", "digits", "classifier", "trace"])
    p.add_argument("--ckpt")
    p.add_argument("--eps")
    p.add_argument("--flow")
    p.add_argument("--source", choices=["mnist", "sklearn"], default="mnist")
    p.add_argument("--root", default="data")
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--device", default="auto")
    p.add_argument("--nfes", default="1,2,4,10,25,100,1000", help="comma-separated NFE list for `nfe`")
    a = p.parse_args(argv)
    if a.what == "toy":
        run_toy_canon()
    elif a.what == "toy-model":
        check_toy_model(a.ckpt)
    elif a.what == "nfe":
        nfe_sweep(a.eps, a.flow, nfes=tuple(int(v) for v in a.nfes.split(",")))
    elif a.what == "guidance":
        guidance_2d(a.ckpt, steps=a.steps)
    elif a.what == "classifier":
        train_classifier(a.source, a.root, device=a.device, path=f"ckpt/classifier_{a.source}.pt")
    elif a.what == "digits":
        digits_eval(a.ckpt, a.source, a.root, steps=a.steps, device=a.device)
    else:
        trace(a.ckpt)


if __name__ == "__main__":
    main()
