"""M3 Stages 4–5 gate: the fit recovers a known law, and the prediction is sealed —
it cannot be written after the held-out run, and the report computes the signed
error the chapter defines (predicted minus measured).
Run: python -m pytest tests/test_scaling.py -q"""
import csv
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from scaling import compute_C, fit_power_law, law

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRUE = dict(E=0.70, k=5.0e8, gamma=0.75)
LADDER = ["fit_a", "fit_b", "fit_c", "fit_d"]
D = 1_000_000


def test_fit_recovers_known_constants():
    C = np.array([1e11, 3e11, 9e11, 2.7e12])
    L = TRUE["E"] + TRUE["k"] * C ** -TRUE["gamma"]
    fit = fit_power_law(C, L)
    assert abs(fit["E"] - TRUE["E"]) < 1e-3
    assert abs(fit["gamma"] - TRUE["gamma"]) < 1e-2
    assert fit["rmse"] < 1e-4
    assert abs(law(fit, 8e12) - (TRUE["E"] + TRUE["k"] * 8e12 ** -TRUE["gamma"])) < 1e-3


def test_fit_needs_four_points():
    with pytest.raises(AssertionError):
        fit_power_law([1e11, 1e12, 1e13], [2.0, 1.5, 1.2])


def _write_summary(d, names):
    rows = []
    for n in names:
        C = compute_C(n, D)
        rows.append(dict(name=n, params=0, params_non_emb=0, flops_train_per_tok=int(C / D), tokens=D,
                         C=f"{C:.6e}", best_val=round(TRUE["E"] + TRUE["k"] * C ** -TRUE["gamma"], 6), gate="PASS"))
    with open(os.path.join(d, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


def _scaling(*args):
    return subprocess.run([sys.executable, os.path.join(ROOT, "scaling.py"), *args],
                          capture_output=True, text=True, cwd=ROOT)


def test_predict_then_report_signed_error(tmp_path):
    _write_summary(tmp_path, LADDER)
    r = _scaling("predict", "--runs", str(tmp_path), "--heldout", "fit_e")
    assert r.returncode == 0, r.stderr
    pred = json.load(open(tmp_path / "prediction.json"))
    truth = TRUE["E"] + TRUE["k"] * compute_C("fit_e", D) ** -TRUE["gamma"]
    assert abs(pred["predicted_loss"] - truth) < 2e-3
    # the held-out run "happens": its row lands 0.05 nats below the prediction
    _write_summary(tmp_path, LADDER)
    with open(tmp_path / "summary.csv", "a", newline="") as f:
        f.write(f"fit_e,0,0,0,{D},{compute_C('fit_e', D):.6e},{pred['predicted_loss'] - 0.05:.6f},PASS\n")
    r = _scaling("report", "--runs", str(tmp_path))
    assert r.returncode == 0, r.stderr
    assert "signed error (predicted - measured) +0.0500" in r.stdout
    assert "ladder inputs unchanged since prediction: True" in r.stdout


def test_prediction_cannot_be_written_after_the_run(tmp_path):
    _write_summary(tmp_path, LADDER + ["fit_e"])
    r = _scaling("predict", "--runs", str(tmp_path), "--heldout", "fit_e", "--force")
    assert r.returncode != 0 and "after the fact" in (r.stdout + r.stderr)


def test_tampered_ladder_breaks_the_seal(tmp_path):
    _write_summary(tmp_path, LADDER)
    assert _scaling("predict", "--runs", str(tmp_path), "--heldout", "fit_e").returncode == 0
    rows = list(csv.DictReader(open(tmp_path / "summary.csv")))
    rows[0]["best_val"] = "9.0"                                           # edit a ladder point afterwards
    rows.append(dict(rows[1], name="fit_e"))
    with open(tmp_path / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    r = _scaling("report", "--runs", str(tmp_path))
    assert "ladder inputs unchanged since prediction: False" in r.stdout
