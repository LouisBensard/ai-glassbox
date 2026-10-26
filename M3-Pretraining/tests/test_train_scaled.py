"""M3 Stages 2–3 gate: every ladder size's parameter count is the closed form,
the schedule completes, and an interrupted run resumed from its checkpoint ends
bit-identical to an uninterrupted one (chapter step 26: resume restores the
optimiser moments AND the data order, or it is a silent experiment change).
Run: python -m pytest tests/test_train_scaled.py -q"""
import os
import subprocess
import sys

import numpy as np
import torch

from accounting import arch_from_config, params_total
from model import CONFIGS
from train_scaled import HELDOUT, LADDERS, all_configs, lr_at

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_ladder_configs_are_closed_form_and_geometrically_spaced():
    names = LADDERS["real"] + [HELDOUT["real"]]
    assert all(n in CONFIGS for n in names)
    sizes = [params_total(arch_from_config(CONFIGS[n]))["total"] for n in names]
    assert sizes == [5_508_288, 14_456_736, 46_214_880, 107_500_160, 234_914_176]
    ratios = [b / a for a, b in zip(sizes, sizes[1:])]
    assert all(2.0 < r < 3.3 for r in ratios), ratios
    assert {CONFIGS[n].context for n in names} == {512} and {CONFIGS[n].vocab_size for n in names} == {4096}


def test_schedule_completes():
    assert abs(lr_at(999, 1000, 20, 1e-3) - 1e-4) < 2e-7          # ends at 10% of peak: the run finished
    assert abs(lr_at(19, 1000, 20, 1e-3) - 1e-3) < 1e-12          # warmup reaches peak


def _data(tmp_path):
    rng = np.random.default_rng(0)
    rng.integers(0, 511, size=200_000).astype(np.uint16).tofile(tmp_path / "train.bin")
    rng.integers(0, 511, size=20_000).astype(np.uint16).tofile(tmp_path / "val.bin")


def _run(tmp_path, out, *extra):
    return subprocess.run([sys.executable, os.path.join(ROOT, "train_scaled.py"), "--configs", "fit_a",
                           "--data", str(tmp_path), "--budget-tokens", "61440", "--batch-tokens", "1024",
                           "--out-dir", str(tmp_path / out), "--device", "cpu", *extra],
                          capture_output=True, text=True, cwd=ROOT)


def test_interrupted_and_resumed_equals_uninterrupted(tmp_path):
    _data(tmp_path)
    assert _run(tmp_path, "straight").returncode == 0
    r = _run(tmp_path, "broken", "--stop-after", "33")                   # dies between checkpoints (20, 40)
    assert r.returncode == 0 and "stopped at step 33" in r.stdout
    r = _run(tmp_path, "broken", "--resume")
    assert "resumed at step 20/60" in r.stdout, r.stdout
    a = torch.load(tmp_path / "straight" / "ckpt_fit_a.pt", weights_only=False)
    b = torch.load(tmp_path / "broken" / "ckpt_fit_a.pt", weights_only=False)
    assert a["step"] == b["step"] == 60
    for k in a["state_dict"]:
        assert torch.equal(a["state_dict"][k], b["state_dict"][k]), k
    assert a["best_val"] == b["best_val"]


def test_microbatching_is_the_same_step(tmp_path):
    """Accumulating gradients over 4 microbatches reproduces the full-batch step
    (to float-summation order): same sequences, same mean loss, same update."""
    _data(tmp_path)
    for out, extra in (("full", []), ("micro", ["--micro-batch-tokens", "256"])):
        r = subprocess.run([sys.executable, os.path.join(ROOT, "train_scaled.py"), "--configs", "fit_a",
                            "--data", str(tmp_path), "--budget-tokens", "20480", "--batch-tokens", "1024",
                            "--out-dir", str(tmp_path / out), "--device", "cpu", *extra],
                           capture_output=True, text=True, cwd=ROOT)
        assert r.returncode == 0, r.stderr
    a = torch.load(tmp_path / "full" / "ckpt_fit_a.pt", weights_only=False)["state_dict"]
    b = torch.load(tmp_path / "micro" / "ckpt_fit_a.pt", weights_only=False)["state_dict"]
    for k in a:
        assert torch.allclose(a[k], b[k], atol=1e-5, rtol=1e-4), k
