"""minigpt/scaling.py — M3 Stages 4–5: fit the law, seal a prediction, report the error.

Chapter M3 step 14 (the protocol), step 7 (the law's form), step 8 (compute
from the exact accounting, not the 6N shorthand), step 11 (why the fitting
procedure itself matters).

  python scaling.py fit     --runs runs_fw                  # fit the four ladder points; table + plot
  python scaling.py predict --runs runs_fw --heldout s240m  # SEAL the prediction, before the run exists
  python scaling.py report  --runs runs_fw --heldout s240m  # after the run: signed error and the gate

The fitted form, at a fixed token budget D for every run (step 14):

    L(C) = E' + k * C^(-gamma)

with C = (accounting.flops_per_token training count) x tokens.  E' absorbs the
irreducible loss plus the data penalty, which is constant along the ladder
because D is; k and gamma describe the capacity penalty.  Same family as the
chapter's L(N, D), one slice of it.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import os

import numpy as np

from accounting import arch_from_config, flops_per_token

GATE_NATS = 0.2          # Stage 5 gate: |signed error| <= 0.2 nats on the real ladder


# ---------------------------------------------------------------------- fit
def _ols_given_floor(logC: np.ndarray, L: np.ndarray, E: float) -> tuple[float, float, float]:
    """For a fixed floor E, log(L - E) = log k - gamma * log C is a straight
    line: solve it exactly by least squares.  Returns (k, gamma, SSE in loss space)."""
    y = np.log(L - E)
    A = np.stack([np.ones_like(logC), -logC], axis=1)
    (logk, gamma), *_ = np.linalg.lstsq(A, y, rcond=None)
    pred = E + np.exp(logk) * np.exp(-gamma * logC)
    return float(np.exp(logk)), float(gamma), float(((pred - L) ** 2).sum())


def fit_power_law(C, L) -> dict:
    """Fit L = E' + k C^-gamma to (C, L) points.

    Method: profile out k and gamma.  For any fixed floor E' the other two
    constants have a closed-form least-squares solution (a line in log space),
    so the whole fit reduces to a one-dimensional search over E' in
    [0, min L) — a dense grid, then golden-section refinement.  A 1-D search
    over a bounded interval cannot silently stop short of the optimum, which
    is exactly the failure step 11 attributes to the original Chinchilla fit.
    Loss-space error is what is minimised, because loss is what is predicted."""
    C, L = np.asarray(C, dtype=float), np.asarray(L, dtype=float)
    assert len(C) >= 4, "four points minimum: three constants, so fewer leaves nothing to check the fit against"
    logC = np.log(C)
    hi = L.min() * (1 - 1e-9)
    grid = np.linspace(0.0, hi, 4001)[:-1]
    sse = np.array([_ols_given_floor(logC, L, e)[2] for e in grid])
    i = int(np.argmin(sse))
    a, b = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
    phi = (math.sqrt(5) - 1) / 2
    for _ in range(80):                                     # golden-section on the bracket
        c, d = b - phi * (b - a), a + phi * (b - a)
        if _ols_given_floor(logC, L, c)[2] < _ols_given_floor(logC, L, d)[2]:
            b = d
        else:
            a = c
    E = (a + b) / 2
    k, gamma, s = _ols_given_floor(logC, L, E)
    pred = E + k * C ** (-gamma)
    return dict(E=E, k=k, gamma=gamma, sse=s, rmse=float(math.sqrt(s / len(L))),
                fitted=pred.tolist(), residuals=(L - pred).tolist())


def law(fit: dict, C: float) -> float:
    return fit["E"] + fit["k"] * C ** (-fit["gamma"])


# --------------------------------------------------------------- inputs
def _ladders():
    from train_scaled import HELDOUT, LADDERS, all_configs   # imported lazily: pulls in torch
    return LADDERS, HELDOUT, all_configs()


def compute_C(name: str, tokens: int) -> float:
    """C from the exact per-token training count (step 8), not 6N: at these
    sizes the embedding table and attention term are a large share."""
    cfg = _ladders()[2][name]
    return flops_per_token(arch_from_config(cfg), cfg.context)["training"] * tokens


def load_runs(runs_dir: str) -> dict[str, dict]:
    path = os.path.join(runs_dir, "summary.csv")
    if not os.path.exists(path):
        raise SystemExit(f"{path} not found: run train_scaled.py first")
    with open(path) as f:
        return {r["name"]: r for r in csv.DictReader(f)}


def ladder_points(runs: dict, ladder_names: list[str]) -> tuple[np.ndarray, np.ndarray, int]:
    missing = [n for n in ladder_names if n not in runs]
    if missing:
        raise SystemExit(f"ladder incomplete — missing runs: {missing}")
    tokens = {int(runs[n]["tokens"]) for n in ladder_names}
    if len(tokens) != 1:
        raise SystemExit(f"token budgets differ across the ladder {sorted(tokens)}: step 14 requires one D")
    D = tokens.pop()
    C = np.array([compute_C(n, D) for n in ladder_names])
    for n, c in zip(ladder_names, C):                       # cross-check against train_scaled's own record
        assert abs(c / float(runs[n]["C"]) - 1) < 1e-5, f"{n}: C mismatch with summary.csv"
    L = np.array([float(runs[n]["best_val"]) for n in ladder_names])
    return C, L, D


def _inputs_hash(runs: dict, names: list[str]) -> str:
    blob = json.dumps([[n, runs[n]["tokens"], runs[n]["best_val"]] for n in names])
    return hashlib.sha256(blob.encode()).hexdigest()


def _which_ladder(heldout: str) -> str:
    LADDERS, HELDOUT, _ = _ladders()
    for lad, h in HELDOUT.items():
        if h == heldout:
            return lad
    raise SystemExit(f"{heldout} is not a held-out config; expected one of {list(HELDOUT.values())}")


# ----------------------------------------------------------------- plot
def plot(path: str, names, C, L, fit: dict, heldout=None) -> None:
    """Static diagnostic figure.  Colours: categorical slots 1–2 of the course
    palette (validated), text in neutral ink, one axis."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("(matplotlib not installed: skipping the plot; the printed table carries the same numbers)")
        return
    blue, orange, ink, muted, surface = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#fcfcfb"
    fig, ax = plt.subplots(figsize=(7, 4.4), dpi=150, facecolor=surface)
    ax.set_facecolor(surface)
    xmax = (heldout["C"] if heldout else C.max()) * 1.6
    xs = np.geomspace(C.min() / 1.6, xmax, 200)
    ax.plot(xs, [law(fit, x) for x in xs], color=blue, lw=2, label="fit to the four ladder runs", zorder=2)
    ax.axhline(fit["E"], color=muted, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.text(xs[0], fit["E"], f"  floor E' = {fit['E']:.3f}", color=muted, va="bottom", fontsize=8)
    ax.scatter(C, L, s=64, color=blue, edgecolor=surface, linewidth=2, zorder=3, label="ladder runs (measured)")
    for n, c, l in zip(names, C, L):
        ax.annotate(n, (c, l), textcoords="offset points", xytext=(6, 6), fontsize=8, color=ink)
    if heldout:
        ax.scatter([heldout["C"]], [heldout["predicted"]], s=72, facecolor=surface, edgecolor=orange,
                   linewidth=2, zorder=4, label="held-out: predicted (sealed)")
        if heldout.get("measured") is not None:
            ax.scatter([heldout["C"]], [heldout["measured"]], s=64, color=orange, edgecolor=surface,
                       linewidth=2, zorder=5, label="held-out: measured")
            ax.annotate(f"{heldout['name']}: error {heldout['predicted'] - heldout['measured']:+.3f}",
                        (heldout["C"], heldout["measured"]), textcoords="offset points",
                        xytext=(-10, -14), ha="right", fontsize=8, color=ink)
    ax.set_xscale("log")
    ax.set_xlabel("training compute C (FLOPs, exact accounting)", color=ink)
    ax.set_ylabel("best validation loss (nats/token)", color=ink)
    ax.set_title(f"L(C) = {fit['E']:.3f} + {fit['k']:.3g}·C^(−{fit['gamma']:.3f})", color=ink, fontsize=10)
    ax.grid(True, which="major", color="#e6e5e1", lw=0.8)
    for s in ax.spines.values():
        s.set_color("#c3c2b7")
    ax.tick_params(colors=muted)
    ax.legend(frameon=False, fontsize=8, labelcolor=ink)
    fig.tight_layout()
    fig.savefig(path, facecolor=surface)
    print(f"plot -> {path}")


# ------------------------------------------------------------- commands
def cmd_fit(args) -> dict:
    LADDERS, HELDOUT, _ = _ladders()
    lad = args.ladder or ("real" if all(n in load_runs(args.runs) for n in LADDERS["real"]) else "smoke")
    names = LADDERS[lad]
    runs = load_runs(args.runs)
    C, L, D = ladder_points(runs, names)
    fit = fit_power_law(C, L)
    print(f"ladder '{lad}', D = {D:,} tokens per run")
    print(f"{'run':8s} {'C (FLOPs)':>12s} {'measured L':>11s} {'fitted L':>9s} {'residual':>9s}")
    for n, c, l, f, r in zip(names, C, L, fit["fitted"], fit["residuals"]):
        print(f"{n:8s} {c:12.4e} {l:11.4f} {f:9.4f} {r:+9.4f}")
    print(f"fit: E' = {fit['E']:.4f}   k = {fit['k']:.4g}   gamma = {fit['gamma']:.4f}   "
          f"RMSE {fit['rmse']:.4f} nats (4 points, 3 constants: 1 degree of freedom left)")
    plot(os.path.join(args.runs, "scaling.png"), names, C, L, fit)
    return fit


def predict(args) -> dict:
    """Seal the prediction: refuse if the held-out run already exists, so the
    number cannot be (even unconsciously) tuned to the answer."""
    LADDERS, HELDOUT, _ = _ladders()
    lad = _which_ladder(args.heldout)
    names = LADDERS[lad]
    runs = load_runs(args.runs)
    if args.heldout in runs or os.path.exists(os.path.join(args.runs, f"ckpt_{args.heldout}.pt")):
        raise SystemExit(f"refusing: {args.heldout} has already been run in {args.runs} — "
                         f"a prediction written after the fact is not a prediction")
    out = os.path.join(args.runs, "prediction.json")
    if os.path.exists(out) and not args.force:
        raise SystemExit(f"{out} exists; pass --force only if the ladder itself was re-run")
    C, L, D = ladder_points(runs, names)
    fit = fit_power_law(C, L)
    C5 = compute_C(args.heldout, D)
    pred = law(fit, C5)
    rec = dict(created_utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
               ladder=lad, heldout=args.heldout, tokens_per_run=D,
               inputs={n: dict(C=float(c), best_val=float(l)) for n, c, l in zip(names, C, L)},
               inputs_sha256=_inputs_hash(runs, names),
               fit={k: fit[k] for k in ("E", "k", "gamma", "rmse")},
               heldout_C=C5, extrapolation_factor=float(C5 / C.max()), predicted_loss=pred)
    with open(out, "w") as f:
        json.dump(rec, f, indent=2)
    print(f"fit: E' = {fit['E']:.4f}  k = {fit['k']:.4g}  gamma = {fit['gamma']:.4f}  (RMSE {fit['rmse']:.4f})")
    print(f"held-out {args.heldout}: C = {C5:.4e} FLOPs ({C5 / C.max():.2f}x the largest fitted run)")
    print(f"PREDICTED best validation loss: {pred:.4f} nats   sealed -> {out} at {rec['created_utc']}")
    plot(os.path.join(args.runs, "scaling.png"), names, C, L, fit,
         heldout=dict(name=args.heldout, C=C5, predicted=pred))
    return rec


def report(args) -> dict:
    LADDERS, HELDOUT, _ = _ladders()
    pred_path = os.path.join(args.runs, "prediction.json")
    if not os.path.exists(pred_path):
        raise SystemExit("no prediction.json: run `scaling.py predict` BEFORE the held-out run")
    rec = json.load(open(pred_path))
    runs = load_runs(args.runs)
    h = args.heldout or rec["heldout"]
    if h not in runs:
        raise SystemExit(f"{h} has no row in summary.csv yet: run train_scaled.py --configs {h} first")
    names = LADDERS[rec["ladder"]]
    sealed_ok = _inputs_hash(runs, names) == rec["inputs_sha256"]
    ck = os.path.join(args.runs, f"ckpt_{h}.pt")
    created = dt.datetime.fromisoformat(rec["created_utc"]).timestamp()
    before_run = (not os.path.exists(ck)) or created <= os.path.getmtime(ck)
    measured = float(runs[h]["best_val"])
    err = rec["predicted_loss"] - measured
    print(f"held-out {h}: predicted {rec['predicted_loss']:.4f}  measured {measured:.4f}  "
          f"signed error (predicted - measured) {err:+.4f} nats")
    print(f"sealing: ladder inputs unchanged since prediction: {sealed_ok};  "
          f"prediction written before the held-out checkpoint: {before_run}")
    if rec["ladder"] == "real":
        verdict = "PASS" if abs(err) <= GATE_NATS and sealed_ok and before_run else "FINDING"
        print(f"gate (|error| <= {GATE_NATS} nats, sealed): {verdict}"
              + ("" if verdict == "PASS" else "  — not a silent failure: bring the error and a hypothesis to support"))
    else:
        verdict = "n/a"
        print("gate: n/a on the smoke ladder — the synthetic corpus validates the machinery, not the exponents")
    C, L, _ = ladder_points(runs, names)
    fit = fit_power_law(C, L)
    plot(os.path.join(args.runs, "scaling.png"), names, C, L, fit,
         heldout=dict(name=h, C=rec["heldout_C"], predicted=rec["predicted_loss"], measured=measured))
    return dict(signed_error=err, sealed=sealed_ok and before_run, verdict=verdict)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["fit", "predict", "report"])
    ap.add_argument("--runs", default="runs_fw", help="directory written by train_scaled.py")
    ap.add_argument("--heldout", default=None, help="held-out config name (s240m on the real ladder)")
    ap.add_argument("--ladder", default=None, choices=["real", "smoke"], help="fit only: which ladder")
    ap.add_argument("--force", action="store_true", help="predict only: overwrite an existing prediction")
    args = ap.parse_args()
    if args.command == "fit":
        cmd_fit(args)
    elif args.command == "predict":
        assert args.heldout, "--heldout is required"
        predict(args)
    else:
        report(args)


if __name__ == "__main__":
    main()
