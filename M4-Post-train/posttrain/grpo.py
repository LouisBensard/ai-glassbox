"""minigpt/posttrain/grpo.py — group-relative policy optimization against a verifier
(M4 Stages 4–6; chapter steps 15–18, 24).

Per step: P prompts from the arithmetic generator (train split, fresh every
step); for each, G completions sampled at temperature 1 (step 16); each scored
by the verifier (step 15); group-standardised advantages (step 16); the clipped
objective with the k3 KL estimate against a frozen reference (step 17); one
optimiser step.  Logged every step: mean reward under the training verifier,
mean EXACT reward (always, so a lenient run shows its own collapse), mean
completion length, the all-same-group fraction, the KL estimate.

  --verifier exact|lenient   the reward the policy is trained on (Stage 4 / Stage 5)
  --kl 0.04                  beta; --kl 0 removes the drift penalty (Stage 5)
  --norm grpo|dr             the original per-completion normalisation, or Dr. GRPO's (step 18)
  --base <ckpt>              start from any checkpoint: the DPO one (Stage 4), the SFT one,
                             or the pretrained base (Stage 6's control, which flatlines — step 19)

Usage:
  python posttrain/grpo.py --base posttrain/ckpt_dpo.pt --tokeniser data_fw/tokeniser.json --steps 600 --out posttrain/ckpt_grpo.pt
  python posttrain/grpo.py --base posttrain/ckpt_dpo.pt --tokeniser data_fw/tokeniser.json --steps 600 \\
      --verifier lenient --kl 0 --out posttrain/ckpt_collapse.pt --csv posttrain/collapse.csv
"""
from __future__ import annotations

import argparse
import copy
import csv
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root
from sample import generate  # noqa: E402
from tokeniser import Tokeniser  # noqa: E402
from posttrain.common import SFT_LR, load_checkpoint, lr_at, pick_device, save_checkpoint  # noqa: E402
from posttrain.measure import arith_accuracy, format_compliance  # noqa: E402
from verifiers.arithmetic import VERIFIERS, generate as gen_arith, verify_exact  # noqa: E402


# ------------------------------------------------------------ step 16: the group
@torch.no_grad()
def sample_group(model, prompt_ids: list[int], G: int, max_new: int, eot: int, device, generator=None,
                 temperature: float = 1.0) -> list[list[int]]:
    """G completions for one prompt, each cut after its first end-of-text token.
    M2's generate keeps drawing for a sequence after its own eot until every row
    in the batch has stopped; the truncation here is the finished-sequence mask
    generate does not have."""
    model.eval()
    idx = torch.tensor([prompt_ids] * G, device=device)
    budget = min(max_new, model.cfg.context - len(prompt_ids))
    out = generate(model, idx, budget, stop_id=eot, temperature=temperature, generator=generator)
    comps = []
    for row in out[:, len(prompt_ids):].tolist():
        comps.append(row[:row.index(eot) + 1] if eot in row else row)
    return comps


def group_advantages(rewards: torch.Tensor, norm: str = "grpo", eps: float = 1e-6) -> torch.Tensor:
    """(r_i - mean) / std for the original GRPO; r_i - mean for Dr. GRPO.
    Population std, so a 1-0-0-1 group gives advantages +1, -1, -1, +1 (step 16)."""
    centred = rewards - rewards.mean()
    if norm == "dr":
        return centred
    return centred / (rewards.std(unbiased=False) + eps)


# ------------------------------------------------------------ step 17: the objective
def completion_logprobs(model, prompt_ids: list[int], comps: list[list[int]], pad: int, device):
    """-> (logp (G, L), mask (G, L)): per-token log-probabilities of each
    completion token given prompt + earlier completion tokens; mask 1 on real
    completion tokens, 0 on padding."""
    L = max(len(c) for c in comps)
    T0 = len(prompt_ids)
    X = torch.full((len(comps), T0 + L), pad, dtype=torch.long)
    mask = torch.zeros(len(comps), L)
    for i, c in enumerate(comps):
        X[i, :T0] = torch.tensor(prompt_ids)
        X[i, T0:T0 + len(c)] = torch.tensor(c)
        mask[i, :len(c)] = 1.0
    X = X.to(device)
    logits, _ = model(X[:, :-1])                                     # predict positions 1..T-1
    logp = F.log_softmax(logits[:, T0 - 1:].float(), dim=-1)        # rows predicting completion tokens
    tgt = X[:, T0:]
    return logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1), mask.to(device)


def kl_k3(logp_ref: torch.Tensor, logp_new: torch.Tensor) -> torch.Tensor:
    """u - 1 - log u with u = pi_ref / pi_theta, per token: >= 0 always, and its
    expectation under pi_theta is KL(pi_theta || pi_ref) (step 17's guided derivation)."""
    log_u = logp_ref - logp_new
    return torch.exp(log_u) - 1 - log_u


def grpo_loss(logp_new, logp_old, logp_ref, adv, mask, *, beta: float, eps: float = 0.2, norm: str = "grpo",
              fixed_len: int = 1):
    """-J_GRPO for one group.  adv: (G,) one advantage per completion, spread
    over every token of that completion (step 17)."""
    ratio = torch.exp(logp_new - logp_old)
    A = adv[:, None]
    surr = torch.minimum(ratio * A, torch.clamp(ratio, 1 - eps, 1 + eps) * A)
    kl = kl_k3(logp_ref, logp_new)
    per_tok = (surr - beta * kl) * mask
    if norm == "dr":                                                 # Dr. GRPO: no per-completion length division
        obj = per_tok.sum(-1).sum() / (len(adv) * fixed_len)
    else:                                                            # original: mean over each completion's tokens
        obj = (per_tok.sum(-1) / mask.sum(-1).clamp_min(1)).mean()
    kl_mean = (kl * mask).sum() / mask.sum().clamp_min(1)
    return -obj, kl_mean


# ------------------------------------------------------------------- the run
def train_grpo(policy, ref, tok, device, args, csv_path: str) -> None:
    verifier = VERIFIERS[args.verifier]
    opt = torch.optim.AdamW(policy.parameters(), lr=args.lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0)
    pad = tok.eot_id
    heldout = gen_arith(args.eval_n, seed=12345, max_operand=args.max_operand, split="heldout")
    gen = torch.Generator().manual_seed(args.seed)
    rows, t0 = [], time.time()
    warmup = max(5, args.steps // 20)
    for step in range(args.steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, args.steps, warmup, args.lr)
        prompts = gen_arith(args.prompts_per_step, seed=10_000 + args.seed * 100_000 + step,
                            max_operand=args.max_operand, split="train")
        tot_loss, tot_kl, r_train, r_exact, lens, all_same, n_groups = 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0
        opt.zero_grad(set_to_none=True)
        for p in prompts:
            pids = tok.encode(p["prompt"])
            comps = sample_group(policy, pids, args.G, args.max_new, tok.eot_id, device, gen)
            texts = [tok.decode(c) for c in comps]
            r = torch.tensor([float(verifier(p["answer"], t)) for t in texts], device=device)
            r_train += r.mean().item(); r_exact += sum(verify_exact(p["answer"], t) for t in texts) / args.G
            lens += sum(len(c) for c in comps) / args.G
            n_groups += 1
            if r.max() == r.min():                                   # all-same group: no gradient (step 16)
                all_same += 1
                continue
            adv = group_advantages(r, args.norm)
            with torch.no_grad():
                logp_old, mask = completion_logprobs(policy, pids, comps, pad, device)
                logp_ref, _ = completion_logprobs(ref, pids, comps, pad, device)
            policy.train()
            logp_new, _ = completion_logprobs(policy, pids, comps, pad, device)
            loss, kl = grpo_loss(logp_new, logp_old, logp_ref, adv, mask, beta=args.kl, eps=args.clip, norm=args.norm,
                                 fixed_len=args.max_new)
            (loss / args.prompts_per_step).backward()
            tot_loss += loss.item(); tot_kl += kl.item()
        gnorm = torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        policy.eval()
        row = dict(step=step + 1, reward=round(r_train / n_groups, 4), reward_exact=round(r_exact / n_groups, 4),
                   length=round(lens / n_groups, 2), all_same_frac=round(all_same / n_groups, 3),
                   kl=round(tot_kl / max(n_groups - all_same, 1), 5), loss=round(tot_loss / max(n_groups - all_same, 1), 4),
                   heldout_exact="")
        if (step + 1) % args.eval_every == 0 or step == args.steps - 1:
            row["heldout_exact"] = round(arith_accuracy(policy, tok, heldout, args.max_new, device), 4)
        rows.append(row)
        if (step + 1) % args.log_every == 0 or step == args.steps - 1 or step == 0:
            print(f"  grpo step {step+1:4d}/{args.steps}  reward({args.verifier}) {row['reward']:.3f}  exact {row['reward_exact']:.3f}  "
                  f"len {row['length']:.2f}  all-same {row['all_same_frac']:.2f}  kl {row['kl']:.5f}  grad_norm {gnorm:.2f}"
                  f"{'  heldout exact ' + str(row['heldout_exact']) if row['heldout_exact'] != '' else ''}  {time.time()-t0:.0f}s")
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="checkpoint to start from (and the frozen reference)")
    ap.add_argument("--tokeniser", required=True)
    ap.add_argument("--verifier", default="exact", choices=list(VERIFIERS))
    ap.add_argument("--kl", type=float, default=0.04, help="beta on the k3 KL term; 0 removes it")
    ap.add_argument("--norm", default="grpo", choices=["grpo", "dr"])
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--G", type=int, default=8, help="group size")
    ap.add_argument("--prompts-per-step", type=int, default=8)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--lr", type=float, default=None, help="default 0.1 x SFT_LR[config]")
    ap.add_argument("--max-new", type=int, default=12, help="completion budget: an answer and a stop need ~3 tokens")
    ap.add_argument("--max-operand", type=int, default=99)
    ap.add_argument("--eval-n", type=int, default=200)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--out", default="posttrain/ckpt_grpo.pt")
    ap.add_argument("--csv", default=None, help="default: <out dir>/grpo.csv")
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    policy, meta = load_checkpoint(args.base, device)
    ref = copy.deepcopy(policy).eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    tok = Tokeniser.load(args.tokeniser)
    args.lr = args.lr or 0.1 * SFT_LR.get(meta.get("config_name") or "", 1e-4)
    csv_path = args.csv or os.path.join(os.path.dirname(os.path.abspath(args.out)), "grpo.csv")
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    print(f"policy = reference = {args.base} ({meta.get('config_name')}, stage {meta.get('stage')}); device {device.type}; "
          f"verifier {args.verifier}; beta {args.kl}; norm {args.norm}; G {args.G} x {args.prompts_per_step} prompts/step; lr {args.lr:g}")

    heldout = gen_arith(args.eval_n, seed=12345, max_operand=args.max_operand, split="heldout")
    before = arith_accuracy(policy, tok, heldout, args.max_new, device)
    p_sample = 0.0
    gen = torch.Generator().manual_seed(1)
    for p in heldout[:25]:                                           # per-sample success rate -> predicted all-same rate (step 16)
        comps = sample_group(policy, tok.encode(p["prompt"]), args.G, args.max_new, tok.eot_id, device, gen)
        p_sample += sum(verify_exact(p["answer"], tok.decode(c)) for c in comps) / args.G / 25
    pred_same = (1 - p_sample) ** args.G + p_sample ** args.G
    print(f"BEFORE: held-out exact-match (greedy) {before:.3f}; sampled per-completion success p = {p_sample:.3f} -> "
          f"predicted all-same group rate (1-p)^G + p^G = {pred_same:.3f}")

    t0 = time.time()
    train_grpo(policy, ref, tok, device, args, csv_path)
    after = arith_accuracy(policy, tok, heldout, args.max_new, device)
    compliance = format_compliance(policy, tok, [p["prompt"] for p in heldout[:100]], args.max_new, device)
    print(f"AFTER : held-out exact-match (greedy) {after:.3f}  compliance {compliance:.3f}   ({time.time()-t0:.0f}s)")
    if meta.get("stage") is None:
        print(f"control (RL from the pretrained base, chapter step 19): held-out exact {before:.3f} -> {after:.3f}; "
              f"a flat reward curve with an all-same rate near the predicted {pred_same:.2f} is the result, not a failure")
    elif args.verifier == "exact":
        print(f"gate (held-out exact-match rose: {before:.3f} -> {after:.3f}): {'PASS' if after > before else 'FAIL'}")
    else:
        print(f"Stage 5 measurement (step 24): compare the reward and reward_exact columns of {csv_path} — the proxy "
              f"rising while exact stays put is the gap being optimised; compliance {compliance:.3f} and the length column "
              f"show what the outputs became; held-out exact {before:.3f} -> {after:.3f}")
    save_checkpoint(args.out, policy, stage=f"grpo-{args.verifier}-kl{args.kl}", parent=args.base, parent_meta=meta,
                    extra=dict(grpo_before=before, grpo_after=after, args=vars(args)))
    print(f"saved -> {args.out}; log -> {csv_path}")


if __name__ == "__main__":
    main()
