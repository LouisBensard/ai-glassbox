"""Step 14: the training loop, for either objective.

    python -m minidiffusion.train --data moons --objective eps  --schedule linear --steps 20000 --out ckpt/moons_eps.pt
    python -m minidiffusion.train --data moons --objective flow --steps 20000 --out ckpt/moons_flow.pt
    python -m minidiffusion.train --data mnist --objective eps --conditional --p-uncond 0.1 --dropout 0.1 ...

Recipe (the chapter's step 14 table): Adam beta = (0.9, 0.999), no weight decay, constant learning
rate 2e-4, no warmup or decay, no gradient clipping, batch counted in pictures, EMA copy used for
sampling, dropout on the network, label dropout p_uncond for classifier-free guidance (step 18).
"""
import argparse
import json
import os
import time

import torch

from . import data as D
from . import minidiffusion as M

DEFAULTS = dict(
    data="toy", objective="eps", schedule="toy", T=1000, steps=5000, batch=128, lr=2e-4,
    ema=0.9999, ema_warmup=True, dropout=0.0, p_uncond=0.0, conditional=False,
    hidden=256, depth=3, ch=32, seed=0, device="auto", out=None, log_every=500, root="data",
)


def build_model(cfg, sample_shape, num_classes):
    """Step 13: MLPDenoiser for vectors, TinyUNet for (1, 28, 28) pictures. Flow models get
    time_scale = 1000 so tau in [0, 1] spans the embedding like levels 0..1000 do."""
    time_scale = 1000.0 if cfg["objective"] == "flow" else 1.0
    nc = num_classes if cfg["conditional"] else None
    if len(sample_shape) == 1:
        return M.MLPDenoiser(sample_shape[0], hidden=cfg["hidden"], depth=cfg["depth"], num_classes=nc,
                             dropout=cfg["dropout"], time_scale=time_scale)
    return M.TinyUNet(in_ch=sample_shape[0], ch=cfg["ch"], num_classes=nc, dropout=cfg["dropout"],
                      time_scale=time_scale)


def schedule_for(cfg):
    """The forward-process schedule for an eps model (flow models use none)."""
    return M.make_schedule(cfg["schedule"], T=cfg["T"]) if cfg["objective"] == "eps" else None


def train(**overrides):
    """Step 14. Returns dict(model, ema, sched, cfg, history). history: list of (step, mean loss
    over the logging window, steps per second)."""
    cfg = {**DEFAULTS, **overrides}
    torch.manual_seed(cfg["seed"])
    device = M.pick_device(cfg["device"])
    x, labels = D.load_pile(cfg["data"], seed=cfg["seed"], root=cfg["root"])
    x, labels = x.to(device), labels.to(device)
    num_classes = int(labels.max()) + 1
    model = build_model(cfg, tuple(x.shape[1:]), num_classes).to(device)
    ema = M.EMA(model, cfg["ema"], cfg["ema_warmup"])
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], betas=(0.9, 0.999), weight_decay=0.0)
    sched = schedule_for(cfg)
    gen = torch.Generator().manual_seed(cfg["seed"] + 1)
    it = D.batches(x, labels, cfg["batch"], seed=cfg["seed"] + 2)
    y_use = (lambda y: y) if cfg["conditional"] else (lambda y: None)

    history, window, t0 = [], [], time.time()
    model.train()
    for step in range(1, cfg["steps"] + 1):
        x0, y = next(it)
        if cfg["objective"] == "eps":
            loss = M.loss_eps(model, x0, sched, y=y_use(y), p_uncond=cfg["p_uncond"], generator=gen)
        else:
            loss = M.loss_fm(model, x0, y=y_use(y), p_uncond=cfg["p_uncond"], generator=gen)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        ema.update(model)
        window.append(loss.item())
        if step % cfg["log_every"] == 0 or step == cfg["steps"]:
            rate = len(window) / (time.time() - t0)
            history.append((step, sum(window) / len(window), rate))
            print(f"step {step:>7d}  loss {history[-1][1]:.4f}  {rate:6.1f} steps/s  [{device.type}]", flush=True)
            window, t0 = [], time.time()
    model.eval()
    out = dict(model=model, ema=ema, sched=sched, cfg=cfg, history=history, num_classes=num_classes)
    if cfg["out"]:
        save_checkpoint(out, cfg["out"])
    return out


def save_checkpoint(run, path):
    """Infrastructure, taught nowhere."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save(dict(cfg=run["cfg"], model=run["model"].state_dict(), ema=run["ema"].state_dict(),
                    history=run["history"], num_classes=run["num_classes"]), path)
    print(f"saved {path}")


def load_checkpoint(path, device=None, use_ema=True):
    """Infrastructure, taught nowhere. Returns (model in eval mode, sched or None, cfg, num_classes)."""
    device = M.pick_device(device)
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = ck["cfg"]
    x, _ = D.load_pile(cfg["data"], n=8, root=cfg["root"]) if cfg["data"] != "mnist" else (torch.zeros(1, 1, 28, 28), None)
    model = build_model(cfg, tuple(x.shape[1:]), ck["num_classes"]).to(device)
    model.load_state_dict(ck["ema"]["model"] if use_ema else ck["model"])
    return model.eval(), schedule_for(cfg), cfg, ck["num_classes"]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", choices=["toy", "moons", "mnist", "sklearn-digits"], default=DEFAULTS["data"])
    p.add_argument("--objective", choices=["eps", "flow"], default=DEFAULTS["objective"])
    p.add_argument("--schedule", choices=["toy", "linear", "cosine"], default=DEFAULTS["schedule"])
    p.add_argument("--T", type=int, default=DEFAULTS["T"])
    p.add_argument("--steps", type=int, default=DEFAULTS["steps"])
    p.add_argument("--batch", type=int, default=DEFAULTS["batch"])
    p.add_argument("--lr", type=float, default=DEFAULTS["lr"])
    p.add_argument("--ema", type=float, default=DEFAULTS["ema"])
    p.add_argument("--no-ema-warmup", dest="ema_warmup", action="store_false")
    p.add_argument("--dropout", type=float, default=DEFAULTS["dropout"])
    p.add_argument("--p-uncond", dest="p_uncond", type=float, default=DEFAULTS["p_uncond"])
    p.add_argument("--conditional", action="store_true")
    p.add_argument("--hidden", type=int, default=DEFAULTS["hidden"])
    p.add_argument("--depth", type=int, default=DEFAULTS["depth"])
    p.add_argument("--ch", type=int, default=DEFAULTS["ch"])
    p.add_argument("--seed", type=int, default=DEFAULTS["seed"])
    p.add_argument("--device", default=DEFAULTS["device"])
    p.add_argument("--root", default=DEFAULTS["root"])
    p.add_argument("--log-every", dest="log_every", type=int, default=DEFAULTS["log_every"])
    p.add_argument("--out", default=None)
    args = vars(p.parse_args(argv))
    print("config:", json.dumps(args))
    train(**args)


if __name__ == "__main__":
    main()
