"""minigpt/posttrain/plot.py — the reward curves (M4 Stage 4 and Stage 5) as one figure.

Infrastructure, taught nowhere.  Reads the CSVs grpo.py writes and draws reward
(training verifier), exact-match reward, mean length and the KL estimate against
step, one panel per CSV — the Stage 4 run and the Stage 5 collapse side by side
is the chapter's step 24 as a picture.  Optional: needs matplotlib.

Usage:  python posttrain/plot.py posttrain/grpo.csv posttrain/collapse.csv --out posttrain/curves.png
"""
from __future__ import annotations

import argparse
import csv


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("csvs", nargs="+")
    ap.add_argument("--out", default="posttrain/curves.png")
    ap.add_argument("--smooth", type=int, default=10, help="moving-average window in steps")
    args = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def ma(xs, w):
        return [sum(xs[max(0, i - w + 1):i + 1]) / len(xs[max(0, i - w + 1):i + 1]) for i in range(len(xs))]

    fig, axes = plt.subplots(1, len(args.csvs), figsize=(6 * len(args.csvs), 4), squeeze=False)
    for ax, path in zip(axes[0], args.csvs):
        rows = list(csv.DictReader(open(path)))
        step = [int(r["step"]) for r in rows]
        ax.plot(step, ma([float(r["reward"]) for r in rows], args.smooth), color="#1b6ca8", label="reward (training verifier)")
        ax.plot(step, ma([float(r["reward_exact"]) for r in rows], args.smooth), color="#d1495b", label="exact-match reward")
        ax.set_ylim(0, 1); ax.set_xlabel("step"); ax.set_ylabel("reward"); ax.set_title(path)
        ax2 = ax.twinx()
        ax2.plot(step, ma([float(r["length"]) for r in rows], args.smooth), color="#6c757d", linestyle="--", label="mean length (tokens)")
        ax2.plot(step, ma([float(r["kl"]) for r in rows], args.smooth), color="#2a9d8f", linestyle=":", label="KL estimate (k3)")
        ax2.set_ylabel("length / KL")
        h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8)
    fig.tight_layout(); fig.savefig(args.out, dpi=120)
    print(f"plot -> {args.out}")


if __name__ == "__main__":
    main()
