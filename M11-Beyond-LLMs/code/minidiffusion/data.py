"""Data for minidiffusion (step 1): the toy pile, a 2-D pile, and handwritten digits.

Every pile is returned as (x, labels) with x in [-1, 1] and labels a LongTensor.
"""
import math

import torch
import torch.nn.functional as F

TOY_NAMES = ("top bright", "left bright")
MOON_NAMES = ("upper moon", "lower moon")


def to_unit_range(p):
    """Step 1: stored pixel values p in {0..255} -> x = 2p/255 - 1 in [-1, 1]."""
    return 2.0 * torch.as_tensor(p, dtype=torch.float32) / 255.0 - 1.0


def toy_pair(dtype=torch.float64):
    """Step 1: the chapter's two-picture pile of 2x2 greyscale pictures, flattened row by row.
    a = (1, 1, -1, -1) "top bright", b = (1, -1, 1, -1) "left bright"; labels 0 and 1."""
    x = torch.tensor([[1.0, 1.0, -1.0, -1.0], [1.0, -1.0, 1.0, -1.0]], dtype=dtype)
    return x, torch.tensor([0, 1])


def toy_training_example(dtype=torch.float64):
    """Step 4: the chapter's training example (x0 = a, t = 2, eps_bar). eps_bar is the exact single
    draw equivalent to the two fixed draws eps1, eps2 of steps 2-3, not its three-decimal display
    (-0.286, -0.130, 1.437, -0.645); the chapter's later numbers are computed from the exact value."""
    eps1 = torch.tensor([[0.5, -1.0, 0.8, 0.3]], dtype=dtype)
    eps2 = torch.tensor([[-0.6, 0.4, 1.2, -0.9]], dtype=dtype)
    eps_bar = ((0.6 * 0.2) ** 0.5 * eps1 + 0.4 ** 0.5 * eps2) / 0.52 ** 0.5
    return toy_pair(dtype)[0][0:1], 2, eps_bar


def two_moons(n, noise=0.06, seed=0):
    """A 2-D pile with two classes: two interleaved half-circles, centred and scaled to about
    [-2, 2] horizontally and [-1.1, 1.1] vertically. Generated, not downloaded. Infrastructure, taught nowhere: a 2-D pile is used
    because samples can be compared with the data by eye and by a distance (evaluate.py)."""
    g = torch.Generator().manual_seed(seed)
    labels = torch.randint(0, 2, (n,), generator=g)
    theta = torch.rand(n, generator=g) * math.pi
    upper = torch.stack([theta.cos(), theta.sin()], 1)
    lower = torch.stack([1 - theta.cos(), 0.5 - theta.sin()], 1)
    x = torch.where(labels[:, None] == 0, upper, lower)
    x = x + noise * torch.randn(x.shape, generator=g)
    x = (x - torch.tensor([0.5, 0.25])) * 1.2
    return x, labels


def load_digits(source="mnist", root="data", train=True):
    """Handwritten digits as (N, 1, 28, 28) in [-1, 1] plus labels 0..9.

    source="mnist":   MNIST via torchvision (60,000 train / 10,000 test). Downloads ~11 MB to
                      root/MNIST on first use (needs network; run on the Mac, not in the sandbox).
    source="sklearn": scikit-learn's bundled 8x8 digits (1,797 pictures, no download), pixel
                      values 0..16 rescaled to 0..255 and resized to 28x28 so the same network and
                      code paths run. Used as the offline smoke path; split 80/20 by index.
    """
    if source == "mnist":
        from torchvision.datasets import MNIST

        ds = MNIST(root, train=train, download=True)  # skips the download if files are present
        p = ds.data.float()  # (N, 28, 28) uint8 values 0..255
        return to_unit_range(p)[:, None], ds.targets.long()
    if source == "sklearn":
        from sklearn.datasets import load_digits as _ld

        d = _ld()
        p = torch.tensor(d.images, dtype=torch.float32)[:, None] * (255.0 / 16.0)  # (1797, 1, 8, 8)
        p = F.interpolate(p, size=(28, 28), mode="bilinear", align_corners=False).clamp(0, 255)
        x, y = to_unit_range(p), torch.tensor(d.target).long()
        cut = int(0.8 * len(x))
        return (x[:cut], y[:cut]) if train else (x[cut:], y[cut:])
    raise ValueError(f"unknown digits source {source!r}")


def load_pile(name, n=None, seed=0, root="data", train=True):
    """One entry point for train.py and evaluate.py: name in toy | moons | mnist | sklearn-digits."""
    if name == "toy":
        x, y = toy_pair(torch.float32)
        return x, y
    if name == "moons":
        return two_moons(n or 20_000, seed=seed if train else seed + 1)
    if name == "mnist":
        return load_digits("mnist", root, train)
    if name == "sklearn-digits":
        return load_digits("sklearn", root, train)
    raise ValueError(f"unknown pile {name!r}")


def batches(x, labels, batch_size, seed=0):
    """Endless random batches drawn with replacement. Infrastructure, taught nowhere."""
    g = torch.Generator().manual_seed(seed)
    while True:
        idx = torch.randint(0, len(x), (batch_size,), generator=g).to(x.device)
        yield x[idx], labels[idx]
