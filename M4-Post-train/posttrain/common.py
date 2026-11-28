"""minigpt/posttrain/common.py — shared plumbing for the three post-training stages.

Infrastructure, taught nowhere: device choice (M2's rule, cuda -> mps -> cpu),
loading a checkpoint from any earlier module into a MiniGPT, saving a
post-training checkpoint with its lineage, and M2's warmup + cosine schedule.
"""
from __future__ import annotations

import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root
from model import Config, MiniGPT  # noqa: E402


def pick_device(name: str | None = None) -> torch.device:
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_checkpoint(path: str, device: torch.device) -> tuple[MiniGPT, dict]:
    """Any minigpt checkpoint (train.py, train_scaled.py, or a post-training
    stage) -> (model in eval mode on device, the checkpoint's metadata)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = Config(**ck["config"])
    model = MiniGPT(cfg)
    model.load_state_dict(ck["state_dict"])
    meta = {k: ck.get(k) for k in ("config_name", "step", "best_val", "val_loss", "stage", "parent")}
    meta["config"] = ck["config"]
    return model.to(device).eval(), meta


def save_checkpoint(path: str, model: MiniGPT, *, stage: str, parent: str, parent_meta: dict,
                    extra: dict | None = None) -> None:
    """Weights only (no optimiser state: these runs are short), plus lineage —
    which stage made it and from which checkpoint — so a report can say what
    moved from what."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save({"config": model.cfg.__dict__, "config_name": parent_meta.get("config_name"),
                "state_dict": model.state_dict(), "stage": stage, "parent": parent,
                "best_val": parent_meta.get("best_val"), **(extra or {})}, path)


def lr_at(step: int, steps: int, warmup: int, peak: float, min_frac: float = 0.1) -> float:
    """M2 §10's schedule: linear warmup, cosine decay to min_frac of peak."""
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = (step - warmup) / max(1, steps - warmup)
    return peak * (min_frac + (1 - min_frac) * 0.5 * (1 + math.cos(math.pi * progress)))


# Peak learning rates by base config, for the stage that moves weights the most
# (SFT).  [ESTIMATE]: one tenth of the pretraining peak in train_scaled.py —
# chapter step 4's rule of thumb; DPO and GRPO use smaller values (their files).
SFT_LR = {"fit_a": 3e-4, "fit_b": 3e-4, "fit_c": 3e-4, "fit_d": 3e-4, "fit_e": 3e-4,
          "smoke": 3e-4, "cpu2m": 2e-4, "ref20m": 1e-4,
          "s5m": 1.5e-4, "s15m": 1.2e-4, "s45m": 8e-5, "s110m": 6e-5, "s240m": 5e-5}
