"""Stage 0 (look at the data before any model touches it) and Stage 1 (look at the schedules).

    python -m minidiffusion.explore toy
    python -m minidiffusion.explore moons
    python -m minidiffusion.explore digits --source mnist      # on the Mac (downloads ~11 MB)
    python -m minidiffusion.explore digits --source sklearn    # offline
    python -m minidiffusion.explore schedules

Figures go to out/. Nothing here is a chapter mechanism except what it prints; the module is
infrastructure for looking.
"""
import argparse
import os

import torch

from . import data as D
from . import minidiffusion as M

OUT = "out"


def _save_scatter(x, labels, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4, 4))
    ax.scatter(x[:, 0], x[:, 1], c=labels, s=2, cmap="coolwarm")
    ax.set_title(title)
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_grid(pics, path, nrow=10):
    """Tile (N, 1, H, W) pictures in [-1, 1] into one PNG. Infrastructure, taught nowhere."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pics = pics.detach().float().cpu().clamp(-1, 1)
    n, _, h, w = pics.shape
    ncol = (n + nrow - 1) // nrow
    grid = torch.ones(ncol * (h + 2), nrow * (w + 2))
    for i in range(n):
        r, c = divmod(i, nrow)
        grid[r * (h + 2) + 1:r * (h + 2) + 1 + h, c * (w + 2) + 1:c * (w + 2) + 1 + w] = pics[i, 0]
    plt.imsave(path, ((grid + 1) / 2).numpy(), cmap="gray", vmin=0, vmax=1)


def explore_toy():
    pile, labels = D.toy_pair()
    c = pile.mean(0)
    print("pile (rows are flattened 2x2 pictures):")
    for p, l in zip(pile, labels):
        print(f"  label {int(l)} {D.TOY_NAMES[l]:<12s} {p.tolist()}")
    print(f"pile mean (the blur, step 1): {c.tolist()}")
    print("single answer      ||a-c||^2  ||b-c||^2  mean squared error")
    for name, ans in (("mean c*", c), ("a", pile[0]), ("b", pile[1])):
        e = ((pile - ans) ** 2).sum(1)
        print(f"  {name:<16s} {e[0].item():9.1f}  {e[1].item():9.1f}  {e.mean().item():9.1f}")


def explore_moons(n=20_000):
    x, labels = D.two_moons(n)
    print(f"moons: {tuple(x.shape)} float32, {x.numel() * 4 / 1e6:.2f} MB in memory, generated (seed 0), not downloaded")
    print(f"  class counts: {torch.bincount(labels).tolist()}  ({', '.join(D.MOON_NAMES)})")
    print(f"  mean {x.mean(0).tolist()}  std {x.std(0).tolist()}")
    print(f"  range x [{x[:, 0].min():.2f}, {x[:, 0].max():.2f}]  y [{x[:, 1].min():.2f}, {x[:, 1].max():.2f}]")
    centre = x.mean(0)
    near = ((x - centre) ** 2).sum(1).sqrt()
    print(f"  distance from the pile mean to its nearest point: {near.min():.3f}  (the mean is not on either moon)")
    os.makedirs(OUT, exist_ok=True)
    _save_scatter(x[:4000], labels[:4000], f"{OUT}/moons.png", "two moons (4,000 of 20,000)")
    print(f"  wrote {OUT}/moons.png")


def explore_digits(source, root="data"):
    x, y = D.load_digits(source, root, train=True)
    xt, yt = D.load_digits(source, root, train=False)
    print(f"digits [{source}]: train {tuple(x.shape)}, test {tuple(xt.shape)}, values in [{x.min():.0f}, {x.max():.0f}]")
    if source == "mnist":
        raw = os.path.join(root, "MNIST", "raw")
        size = sum(os.path.getsize(os.path.join(raw, f)) for f in os.listdir(raw))
        print(f"  on disk: {raw} = {size / 1e6:.1f} MB")
    print(f"  class counts (train): {torch.bincount(y, minlength=10).tolist()}")
    print(f"  mean pixel {x.mean():.4f} (in [-1, 1]); std {x.std():.4f}")
    print(f"  fraction of pixels exactly -1 (pure background): {(x == -1).float().mean():.3f}")
    print(f"  fraction of pixels above 0.9 (full ink): {(x > 0.9).float().mean():.3f}")
    border = torch.cat([x[:, 0, 0, :], x[:, 0, -1, :], x[:, 0, :, 0], x[:, 0, :, -1]], 1)
    print(f"  border pixels: mean {border.mean():.4f}, max {border.max():.4f}")
    mean_img = x.mean(0, keepdim=True)
    print("  first training digit, label", int(y[0]), "(each cell: pixel value x9, rounded; '.' = background):")
    for row in x[0, 0, ::2, ::2]:
        print("   ", " ".join("." if v <= -0.99 else str(int(round((v.item() + 1) / 2 * 9))) for v in row))
    os.makedirs(OUT, exist_ok=True)
    first = torch.stack([x[(y == k).nonzero()[i, 0]] for i in range(5) for k in range(10)])
    save_grid(first, f"{OUT}/digits_{source}.png")
    save_grid(mean_img, f"{OUT}/digits_{source}_mean.png", nrow=1)
    print(f"  wrote {OUT}/digits_{source}.png (5 per class) and {OUT}/digits_{source}_mean.png (the blur)")


def explore_schedules():
    toy = M.make_schedule("toy")
    print("toy schedule, T = 4")
    print("  t   beta   abar     sqrt(abar)  sqrt(1-abar)  SNR")
    for t in range(1, 5):
        ab = toy.abar[t].item()
        print(f"  {t}   {toy.beta[t].item():.1f}    {ab:.4f}   {ab ** .5:.3f}       {(1 - ab) ** .5:.3f}         {ab / (1 - ab):.2f}")
    print("real schedules, T = 1000")
    print("  kind     abar_250  abar_500  abar_750  abar_1000  levels with abar<0.01  SNR(500)")
    rows = {}
    for kind in ("linear", "cosine"):
        s = M.make_schedule(kind, 1000)
        rows[kind] = s
        print(f"  {kind:<8s} {s.abar[250]:.4f}    {s.abar[500]:.4f}    {s.abar[750]:.5f}   {s.abar[1000]:.2e}   "
              f"{int((s.abar[1:] < 0.01).sum()):>4d}                   {s.snr()[500]:.3f}")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(8, 3))
    for kind, s in rows.items():
        ax[0].plot(s.abar.numpy(), label=kind)
        ax[1].semilogy(s.snr()[1:].numpy(), label=kind)
    ax[0].set_title("signal fraction abar_t")
    ax[1].set_title("SNR_t (log scale)")
    for a in ax:
        a.set_xlabel("level t")
        a.legend()
    fig.tight_layout()
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(f"{OUT}/schedules.png", dpi=120)
    print(f"  wrote {OUT}/schedules.png")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["toy", "moons", "digits", "schedules"])
    p.add_argument("--source", choices=["mnist", "sklearn"], default="mnist")
    p.add_argument("--root", default="data")
    a = p.parse_args(argv)
    if a.what == "toy":
        explore_toy()
    elif a.what == "moons":
        explore_moons()
    elif a.what == "digits":
        explore_digits(a.source, a.root)
    else:
        explore_schedules()


if __name__ == "__main__":
    main()
