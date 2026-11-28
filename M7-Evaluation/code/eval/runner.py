"""minigpt/eval/runner.py — M7 Stage 1: run a checkpoint on an item file and record how (Part 1; steps 1, 3, 20).

The runner is the half of the harness that talks to the model.  It is given
prompts only — never references, accepted variants or rubrics (chapter §7.1)
— builds each prompt P_k(x) from an instruction, k exemplars and the item
(step 1), generates under declared decoding settings (step 3), and writes:

  <out>/outputs.jsonl   one line per (item, sample): id, sample ('greedy' or the seed), output text
  <out>/manifest.json   everything that decides the number except the weights' values (step 20's run manifest):
                        checkpoint path + SHA-256, its stage and parent, tokeniser hash, item-file hash,
                        harness version + hash of the eval code, instruction, exemplars, k, decoding settings,
                        seeds, budget, device, library versions, time

Greedy decoding is M4's greedy_complete exactly (same call, same budget rule),
so a greedy run reproduces the held-out accuracy M4 printed.  Sampled outputs
use one generator per (seed, item id), so a sample does not change when other
items are added, removed or reordered.

Usage (from the repo root):
  python eval/runner.py --checkpoint posttrain_smoke/ckpt_grpo.pt --tokeniser data_fw_smoke/tokeniser.json \\
      --items eval_out/items_c150_smoke.jsonl --out eval_out/runs/grpo_greedy --max-new 16
  ... --samples 5 --temperature 0.8 --top-p 1.0            # adds five sampled outputs per item, seeds 1-5
  ... --shots 2 --exemplar-seed 777                         # 2-shot: two solved training-split problems first
"""
from __future__ import annotations

import argparse
import datetime as dt
import glob
import hashlib
import json
import os
import platform
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root
from eval.items import file_sha256, from_generator, load_jsonl, prompts_only  # noqa: E402
from posttrain.common import load_checkpoint, pick_device  # noqa: E402
from sample import generate  # noqa: E402
from tokeniser import Tokeniser  # noqa: E402

HARNESS_VERSION = "m7-eval/1"
EVAL_DIR = os.path.dirname(os.path.abspath(__file__))


# ------------------------------------------------------------ the prompt
def build_prompt(item_prompt: str, exemplars: list[tuple[str, str]] = (), instruction: str = "",
                 sep: str = "\n\n") -> str:
    """Step 1's P_k(x) = u || (q_1 || a_1) || ... || (q_k || a_k) || x.
    Exemplar answers are written as the model was trained to write them: a
    space, then the answer (posttrain/format.py)."""
    parts = [instruction] if instruction else []
    parts += [q + " " + a.strip() for q, a in exemplars]
    parts.append(item_prompt)
    return sep.join(parts)


def arithmetic_exemplars(k: int, seed: int = 777, max_operand: int = 99) -> list[tuple[str, str]]:
    """k solved problems from the generator's TRAINING split: exemplars are never
    drawn from the items being measured."""
    return [(it.prompt, it.reference) for it in from_generator(k, seed, max_operand=max_operand, split="train")]


# ------------------------------------------------------------ generation
def stable_seed(seed: int, item_id: str) -> int:
    return int(hashlib.sha256(f"{seed}:{item_id}".encode()).hexdigest()[:15], 16)


@torch.no_grad()
def complete(model, tok, prompt: str, max_new: int, device, *, temperature: float = 0.0, top_p: float = 1.0,
             generator: torch.Generator | None = None) -> str:
    """One completion, decoded, with the end-of-text marker kept (scorers cut at it).
    At temperature 0 this is posttrain/measure.py::greedy_complete, line for line."""
    ids = tok.encode(prompt)
    if len(ids) >= model.cfg.context:
        return ""
    kw = dict(temperature=0.0) if temperature == 0.0 else dict(temperature=temperature, top_p=top_p, generator=generator)
    out = generate(model, torch.tensor([ids], device=device), min(max_new, model.cfg.context - len(ids)),
                   stop_id=tok.eot_id, **kw)
    return tok.decode(out[0, len(ids):].tolist())


@torch.no_grad()
def continuation_logprobs(model, tok, context: str, continuation: str, device) -> list[float]:
    """log p(token_i | context, earlier continuation tokens) for each token of
    `continuation` (step 1's option method).  Context and continuation are
    encoded separately and concatenated, so the continuation's tokens are the
    same whatever precedes them."""
    c, o = tok.encode(context), tok.encode(continuation)
    ids = torch.tensor([c + o], device=device)
    logits, _ = model(ids)
    logp = torch.log_softmax(logits[0].float(), dim=-1)
    return [logp[len(c) - 1 + i, t].item() for i, t in enumerate(o)]


@torch.no_grad()
def next_token_probs(model, tok, text: str, device) -> torch.Tensor:
    """p(· | text): the next-token distribution after `text`, shape (vocab,)."""
    logits, _ = model(torch.tensor([tok.encode(text)], device=device))
    return torch.softmax(logits[0, -1].float(), dim=-1).cpu()


# --------------------------------------------------------------- the run
def code_hash() -> str:
    """Hash of every eval/*.py: a change to the harness changes the manifest."""
    h = hashlib.sha256()
    for p in sorted(glob.glob(os.path.join(EVAL_DIR, "*.py"))):
        h.update(open(p, "rb").read())
    return h.hexdigest()


def run(model, tok, prompts: list[tuple[str, str]], *, out_dir: str, manifest: dict, exemplars=(), instruction="",
        max_new: int = 16, greedy: bool = True, samples: int = 0, temperature: float = 0.8, top_p: float = 1.0,
        seed0: int = 1, device=None, log_every: int = 50) -> list[dict]:
    """prompts: (id, prompt) pairs, from items.prompts_only.  Returns the output records."""
    os.makedirs(out_dir, exist_ok=True)
    seeds = list(range(seed0, seed0 + samples))
    manifest = dict(manifest, harness_version=HARNESS_VERSION, eval_code_sha256=code_hash(),
                    instruction=instruction, shots=len(exemplars), exemplars=[list(e) for e in exemplars],
                    decoding=dict(greedy=greedy, samples=samples, temperature=temperature if samples else None,
                                  top_p=top_p if samples else None, seeds=seeds, max_new=max_new,
                                  stop="<|eot|>", seeding="torch.Generator per (seed, item id)"),
                    device=str(device), torch=torch.__version__, python=platform.python_version(),
                    started=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"))
    recs, too_long = [], 0
    with open(os.path.join(out_dir, "outputs.jsonl"), "w", encoding="utf-8") as f:
        for n, (iid, p) in enumerate(prompts):
            full = build_prompt(p, exemplars, instruction)
            n_tok = len(tok.encode(full))
            fits = n_tok < model.cfg.context            # never truncate a prompt: that would edit the item
            too_long += not fits
            if greedy:
                recs.append(dict(id=iid, sample="greedy", prompt_tokens=n_tok, fits=fits,
                                 output=complete(model, tok, full, max_new, device)))
                f.write(json.dumps(recs[-1], ensure_ascii=False) + "\n")
            for s in seeds:
                g = torch.Generator().manual_seed(stable_seed(s, iid))
                recs.append(dict(id=iid, sample=s, prompt_tokens=n_tok, fits=fits,
                                 output=complete(model, tok, full, max_new, device,
                                                 temperature=temperature, top_p=top_p, generator=g)))
                f.write(json.dumps(recs[-1], ensure_ascii=False) + "\n")
            if log_every and (n + 1) % log_every == 0:
                print(f"  {n + 1}/{len(prompts)} items")
    manifest["finished"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    manifest["n_items"], manifest["n_outputs"] = len(prompts), len(recs)
    manifest["n_prompts_too_long"] = too_long
    if too_long:
        print(f"  WARNING: {too_long} of {len(prompts)} prompts do not fit this model's context "
              f"({model.cfg.context} tokens); their outputs are empty and every rule marks them wrong")
    json.dump(manifest, open(os.path.join(out_dir, "manifest.json"), "w"), indent=2)
    return recs


def load_run(run_dir: str) -> tuple[dict, list[dict]]:
    man = json.load(open(os.path.join(run_dir, "manifest.json")))
    recs = [json.loads(l) for l in open(os.path.join(run_dir, "outputs.jsonl"), encoding="utf-8") if l.strip()]
    return man, recs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--tokeniser", required=True)
    ap.add_argument("--items", required=True, help="item file (eval/items.py); only the prompts are read")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-new", type=int, default=16)
    ap.add_argument("--samples", type=int, default=0)
    ap.add_argument("--no-greedy", action="store_true")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--seed0", type=int, default=1)
    ap.add_argument("--shots", type=int, default=0)
    ap.add_argument("--exemplar-seed", type=int, default=777)
    ap.add_argument("--exemplar-max-operand", type=int, default=99)
    ap.add_argument("--instruction", default="")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    device = pick_device(args.device)
    model, meta = load_checkpoint(args.checkpoint, device)
    tok = Tokeniser.load(args.tokeniser)
    prompts = prompts_only(load_jsonl(args.items))
    ex = arithmetic_exemplars(args.shots, args.exemplar_seed, args.exemplar_max_operand) if args.shots else []
    manifest = dict(checkpoint=os.path.relpath(args.checkpoint), checkpoint_sha256=file_sha256(args.checkpoint),
                    stage=meta.get("stage") or "base", parent=meta.get("parent"), model_config=meta["config"],
                    tokeniser=os.path.relpath(args.tokeniser), tokeniser_sha256=file_sha256(args.tokeniser),
                    items=os.path.relpath(args.items), items_sha256=file_sha256(args.items))
    recs = run(model, tok, prompts, out_dir=args.out, manifest=manifest, exemplars=ex, instruction=args.instruction,
               max_new=args.max_new, greedy=not args.no_greedy, samples=args.samples, temperature=args.temperature,
               top_p=args.top_p, seed0=args.seed0, device=device)
    print(f"{manifest['stage']}: {len(prompts)} items, {len(recs)} outputs -> {args.out}/outputs.jsonl (+ manifest.json)")


if __name__ == "__main__":
    main()
