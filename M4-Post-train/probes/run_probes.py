"""minigpt/probes/run_probes.py — M3 Stage 6: the fixed probe set, run against
every checkpoint, written to one markdown file for reading by eye.

Chapter M3 step 28.  Twenty prompts in four families (continuation, two-step
arithmetic, instruction-following, format-constrained), unchanged from here
through M7, so that later differences are attributable to the intervention
(post-training, sampling, repeated sampling) and not to a moving target.  The
file's SHA-256 is printed into every report: if it ever changes, comparisons
across modules are void.

Each prompt gets one greedy completion and one sampled completion per
checkpoint, at settings fixed below and recorded in the report.  Generation is
M2's sample.generate, unchanged.

Usage (from the repo root):
  python probes/run_probes.py --checkpoints runs_fw/ckpt_*.pt --tokeniser data_fw/tokeniser.json
"""
from __future__ import annotations

import argparse
import datetime as dt
import glob
import hashlib
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root
from model import Config, MiniGPT  # noqa: E402
from sample import generate  # noqa: E402
from tokeniser import Tokeniser  # noqa: E402

PROMPTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts.txt")
SETTINGS = dict(max_new=48, temperature=0.8, top_p=0.9, seed=0)   # fixed: part of the probe set's definition


def load_prompts(path: str = PROMPTS) -> list[dict]:
    rows = []
    for line in open(path, encoding="utf-8"):
        if line.startswith("#") or not line.strip():
            continue
        pid, family, prompt, expected = line.rstrip("\n").split("\t")
        rows.append(dict(id=pid, family=family, prompt=prompt.replace("\\n", "\n"), expected=expected))
    return rows


def prompts_sha256(path: str = PROMPTS) -> str:
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def _show(text: str) -> str:
    return text.replace("\n", " ⏎ ").replace("|", "\\|").strip()


@torch.no_grad()
def complete(model, tok, prompt: str, greedy: bool) -> str:
    ids = tok.encode(prompt)
    if len(ids) >= model.cfg.context:                      # never truncate: that would edit the probe set
        return f"(prompt is {len(ids)} tokens; this model's context is {model.cfg.context})"
    idx = torch.tensor([ids])
    kw = dict(temperature=0.0) if greedy else dict(
        temperature=SETTINGS["temperature"], top_p=SETTINGS["top_p"],
        generator=torch.Generator().manual_seed(SETTINGS["seed"]))
    out = generate(model, idx, SETTINGS["max_new"], stop_id=tok.eot_id, **kw)
    return tok.decode(out[0, idx.shape[1]:].tolist()).replace("<|eot|>", "")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", nargs="+", required=True, help="checkpoint files (globs are expanded)")
    ap.add_argument("--tokeniser", required=True, help="the tokeniser the checkpoints were trained with")
    ap.add_argument("--out", default=None, help="markdown output (default: probes/report_<date>.md)")
    args = ap.parse_args()

    paths = list(dict.fromkeys(p for g in args.checkpoints for p in (sorted(glob.glob(g)) or [g])))   # M4: keep the given order
    tok = Tokeniser.load(args.tokeniser)
    models = []
    for p in paths:
        ck = torch.load(p, map_location="cpu", weights_only=False)
        m = MiniGPT(Config(**ck["config"]))
        m.load_state_dict(ck["state_dict"])
        name = ck.get("config_name", os.path.basename(p))
        if ck.get("stage"):                                 # M4: a post-training checkpoint carries its stage (sft / dpo / grpo-...)
            name = f"{name}/{ck['stage']}"
        models.append((name, m.eval(), ck.get("best_val", ck.get("val_loss"))))
    models.sort(key=lambda t: t[1].n_params())
    prompts = load_prompts()
    out = args.out or os.path.join(os.path.dirname(PROMPTS), f"report_{dt.date.today().isoformat()}.md")

    lines = [f"# Probe report — {dt.datetime.now().isoformat(timespec='minutes')}", "",
             f"Probe set `probes/prompts.txt` sha256 `{prompts_sha256()}` — 20 prompts, unchanged since M3.",
             f"Settings: greedy, and one sample at temperature {SETTINGS['temperature']}, top-p {SETTINGS['top_p']}, "
             f"seed {SETTINGS['seed']}; at most {SETTINGS['max_new']} new tokens; stop at end-of-text.", "",
             "| checkpoint | parameters | best val loss |", "|---|---:|---:|"]
    lines += [f"| {n} | {m.n_params():,} | {v:.4f} |" if isinstance(v, float) else f"| {n} | {m.n_params():,} | — |"
              for n, m, v in models]
    lines += ["", "Read by eye, deliberately (M3 step 28). Write down impressions; M7 scores these same prompts.", ""]
    for p in prompts:
        exp = f"  — checkable answer: `{p['expected']}`" if p["expected"] else ""
        lines += [f"## {p['id']} · {p['family']}{exp}", "", f"**Prompt:** `{_show(p['prompt'])}`", "",
                  "| checkpoint | greedy | sampled |", "|---|---|---|"]
        for name, m, _ in models:
            g, s = complete(m, tok, p["prompt"], True), complete(m, tok, p["prompt"], False)
            lines.append(f"| {name} | {_show(g)} | {_show(s)} |")
        lines.append("")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"{len(prompts)} prompts x {len(models)} checkpoints x 2 completions -> {out}")
    print(f"probe set sha256 {prompts_sha256()}")


if __name__ == "__main__":
    main()
