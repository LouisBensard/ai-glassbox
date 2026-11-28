"""minigpt/eval/score_probes.py — the probe report, marked by rule (M7 §0; build Stages 2 and 3).

M3–M6 read the twenty probes by eye.  This script runs each checkpoint
greedily on them at the probe set's own settings (at most 48 new tokens,
probes/run_probes.py SETTINGS) and marks the twelve a rule can mark: the ten
keyed probes by their scorer, F2 and F5 by their format rule.  The eight open
probes are listed as unmarked — a rule cannot mark them (Part 7 labels them).

--stats adds what Part 6 says a count needs: a Wilson interval for each
checkpoint's arithmetic count, and the exact paired test (step 18) for each
adjacent pair of checkpoints on the same five items.

Usage (from the repo root):
  python eval/score_probes.py --checkpoints runs_fw_smoke/ckpt_fit_e.pt posttrain_smoke/ckpt_{sft,dpo,grpo}.pt \\
      --tokeniser data_fw_smoke/tokeniser.json --stats
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root
from eval.items import from_probes  # noqa: E402
from eval.runner import complete  # noqa: E402
from eval.scorers import cut, exact_string, score_item  # noqa: E402
from posttrain.common import load_checkpoint, pick_device  # noqa: E402
from probes.run_probes import SETTINGS, prompts_sha256  # noqa: E402
from tokeniser import Tokeniser  # noqa: E402


def show(text: str, w: int = 28) -> str:
    s = cut(text).replace("\n", " ⏎ ").replace("|", "\\|").strip()
    return (s[:w] + "…") if len(s) > w else s


def mark_all(models, tok, device, max_new: int):
    items = from_probes()
    rows = []
    for it in items:
        outs = []
        for _, m in models:
            n_tok = len(tok.encode(it.prompt))
            # never truncate a probe (M3's rule); an unfit prompt gets no output and is marked wrong
            outs.append(complete(m, tok, it.prompt, max_new, device) if n_tok < m.cfg.context
                        else f"(prompt is {n_tok} tokens; context {m.cfg.context})<|eot|>")
        rows.append((it, outs, [0 if o.startswith("(prompt is") else score_item(it, o) for o in outs]))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", nargs="+", required=True)
    ap.add_argument("--tokeniser", required=True)
    ap.add_argument("--stats", action="store_true")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    dev = pick_device(a.device)
    tok = Tokeniser.load(a.tokeniser)
    models = []
    for p in a.checkpoints:
        m, meta = load_checkpoint(p, dev)
        models.append((meta.get("stage") or "base", m))
    names = [n for n, _ in models]
    print(f"probes sha256 {prompts_sha256()[:16]}…  greedy, max_new {SETTINGS['max_new']}, device {dev}")
    rows = mark_all(models, tok, dev, SETTINGS["max_new"])

    print("\n| probe | scorer | key | " + " | ".join(names) + " |")
    print("|---|---|---|" + "---|" * len(names))
    for it, outs, marks in rows:
        if it.scorer == "rubric":
            continue
        cells = [f"`{show(o)}` {'✓' if s else '✗'}" for o, s in zip(outs, marks)]
        print(f"| {it.id} | {it.scorer} | {it.reference or '—'} | " + " | ".join(cells) + " |")
    print("\nunmarked (open, need a rubric):", " ".join(it.id for it, _, _ in rows if it.scorer == "rubric"))

    fams = [("arithmetic (A1–A5)", lambda it: it.family == "arithmetic"),
            ("keyed, all 10", lambda it: bool(it.reference)),
            ("rule-markable, all 12", lambda it: it.scorer != "rubric")]
    print("\n| set | " + " | ".join(names) + " |")
    print("|---|" + "---:|" * len(names))
    for label, f in fams:
        sel = [m for it, _, m in rows if f(it)]
        print(f"| {label} | " + " | ".join(f"{sum(r[j] for r in sel)} / {len(sel)}" for j in range(len(names))) + " |")

    print("\nstep 4's scorer-made broken items, strict / (prefix + spacing ignored):")
    for pid in ("I3", "F3"):
        it, outs, _ = next(r for r in rows if r[0].id == pid)
        print(f"  {pid} key {it.reference!r}: " + ", ".join(
            f"{n} {exact_string(o, it.reference)}/{exact_string(o, it.reference, prefix=True, ignore_space=True)}"
            for n, o in zip(names, outs)))

    if a.stats:
        from eval.stats import mcnemar_exact, paired_difference, wilson_interval
        ar = [m for it, _, m in rows if it.family == "arithmetic"]
        print("\narithmetic, n = 5: Wilson 95% intervals")
        for j, n in enumerate(names):
            x = sum(r[j] for r in ar)
            lo, hi = wilson_interval(x, 5)
            print(f"  {n:5s} {x}/5  [{lo:.3f}, {hi:.3f}]")
        print("adjacent pairs, exact paired test on the same 5 items")
        for j in range(1, len(names)):
            d = paired_difference([r[j - 1] for r in ar], [r[j] for r in ar])
            t = mcnemar_exact(d["b"], d["c"])
            print(f"  {names[j - 1]} -> {names[j]}: b {d['b']} vs c {d['c']}, exact p {t['p']:.3f}")


if __name__ == "__main__":
    main()
