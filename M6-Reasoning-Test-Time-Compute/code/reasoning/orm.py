"""minigpt/reasoning/orm.py — a learned outcome verifier (M6 build Stage 7; chapter steps 17 and 19).

  OutcomeVerifier  a copy of the generator with its vocabulary-sized head replaced by the scalar
                   head M4 step 8 describes: one linear map from the last position's final hidden
                   state to one number, the logit of "this attempt is right".  M4's build never
                   needed one (DPO has no reward model), so it is built here, on model.py's blocks
                   unchanged
  build_orm_data   the generator's own attempts at TRAINING-split problems, each labelled by the
                   exact verifier: labels are free because the key exists at training time
  train_orm        binary cross-entropy, M2's optimiser and schedule
  score            the verifier's logits for any attempts at one prompt, one pass per batch
  score_flops      step 17's F_score: every token once, as a prefill, with a 2d-FLOP head

Run as a script (Stage 7): build data, train, report the held-out AUC on the Stage 5
attempts, best-of-N on those attempts, and step 19's selection table with every selector.
The scores of the held-out attempts are saved (scores_<name>.json) for Stage 9.

  python reasoning/orm.py --ckpt posttrain/ckpt_cot.pt --tokeniser data_fw/tokeniser.json --name R110 \\
      --out-dir reasoning_out --out posttrain/ckpt_orm.pt
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root
from bench.roofline import model_terms, pass_flops  # noqa: E402
from posttrain.common import lr_at  # noqa: E402

ORM_SEED = 7          # training-split problems for the verifier's data (not the Stage 2 set's seed)


class OutcomeVerifier(nn.Module):
    """s_phi(x, y) = sigmoid(w . h_last(x + y) + b).  The body is a deep copy of the
    generator's embedding, blocks and final norm; the head is new."""

    def __init__(self, generator):
        super().__init__()
        g = copy.deepcopy(generator)
        self.cfg = g.cfg
        self.tok_emb, self.blocks, self.norm_f = g.tok_emb, g.blocks, g.norm_f
        self.register_buffer("cos", g.cos, persistent=False)
        self.register_buffer("sin", g.sin, persistent=False)
        self.head = nn.Linear(g.cfg.d_model, 1)
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)    # starts at s = 0.5 for everything

    def forward(self, idx: torch.Tensor, last: torch.Tensor) -> torch.Tensor:
        """idx (B, T) right-padded ids; last (B,) index of each row's last real token.
        -> logits (B,).  The body is MiniGPT.forward's loop without the vocabulary head;
        causal attention means the padding after `last` cannot change h_last."""
        T = idx.shape[1]
        x = self.tok_emb(idx)
        for blk in self.blocks:
            x = blk(x, self.cos[:T], self.sin[:T])
        h = self.norm_f(x)[torch.arange(idx.shape[0], device=idx.device), last]   # (B, d)
        return self.head(h).squeeze(-1)


def _batch(seqs: list[list[int]], pad: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    """Infrastructure: right-pad id lists into (B, T) and the last-token indices."""
    T = max(len(s) for s in seqs)
    X = torch.full((len(seqs), T), pad, dtype=torch.long)
    for i, s in enumerate(seqs):
        X[i, :len(s)] = torch.tensor(s)
    return X.to(device), torch.tensor([len(s) - 1 for s in seqs], device=device)


def build_orm_data(model, tok, problems: list[dict], n_per: int, max_new: int, seed: int = 0) -> list[tuple[list[int], int]]:
    """The generator's own attempts (temperature 1) at training-split problems,
    labelled V = verify_final: [(prompt ids + completion ids, V)].  The completion is
    re-encoded from its text, exactly as `score` reads the stored attempts, and cut to
    the context (re-encoding a sampled token sequence can give one or two more ids)."""
    from reasoning.sampler import estimate_p
    out = []
    for r in estimate_p(model, tok, problems, n_per, max_new, seed=seed):
        pid = tok.encode(r["prompt"])
        for text, v in zip(r["texts"], r["correct"]):
            out.append(((pid + tok.encode(text))[: model.cfg.context], int(v)))   # re-encoded text can run 1-2 longer
    return out


def train_orm(verifier: OutcomeVerifier, data: list[tuple[list[int], int]], device, *, epochs: int = 2,
              batch: int = 32, peak_lr: float = 3e-4, log_every: int = 100) -> list[float]:
    """Minimise BCE( s_phi(x, y), V ) over the labelled attempts.  -> per-step losses."""
    pad = verifier.cfg.vocab_size - 1
    decay = [p for p in verifier.parameters() if p.ndim >= 2]
    no_decay = [p for p in verifier.parameters() if p.ndim < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=peak_lr, betas=(0.9, 0.95), eps=1e-8)
    steps = epochs * math.ceil(len(data) / batch)
    warmup = max(10, steps // 50)
    rng = random.Random(0)
    losses, step, t0 = [], 0, time.time()
    verifier.train()
    for ep in range(epochs):
        order = list(range(len(data))); rng.shuffle(order)
        for i in range(0, len(order), batch):
            for g in opt.param_groups:
                g["lr"] = lr_at(step, steps, warmup, peak_lr)
            chunk = [data[j] for j in order[i:i + batch]]
            X, last = _batch([s for s, _ in chunk], pad, device)
            y = torch.tensor([float(v) for _, v in chunk], device=device)
            loss = F.binary_cross_entropy_with_logits(verifier(X, last), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(verifier.parameters(), 1.0)
            opt.step()
            losses.append(loss.item()); step += 1
            if step % log_every == 0 or step == steps:
                print(f"  orm step {step:5d}/{steps}  epoch {ep + 1}  bce {np.mean(losses[-log_every:]):.4f}  {time.time() - t0:.0f}s")
    verifier.eval()
    return losses


@torch.no_grad()
def score(verifier: OutcomeVerifier, tok, prompt: str, texts: list[str], batch: int = 256) -> np.ndarray:
    """The verifier's logit for each attempt (text after the prompt) at one prompt."""
    verifier.eval()
    dev = verifier.tok_emb.weight.device
    pid = tok.encode(prompt)
    seqs = [(pid + tok.encode(t))[: verifier.cfg.context] for t in texts]
    out = []
    for i in range(0, len(seqs), batch):
        X, last = _batch(seqs[i:i + batch], verifier.cfg.vocab_size - 1, dev)
        out.append(verifier(X, last).float().cpu())
    return torch.cat(out).numpy()


def score_flops(cfg, P: int, Os: list[int], shared_prompt: bool = True) -> int:
    """Step 17's F_score for len(Os) attempts of O tokens each after a P-token prompt:
    a prefill pass over every token, the scalar head (2d) once per attempt.  With
    shared_prompt the prompt's positions are computed once for all attempts."""
    head = 2 * cfg.d_model
    if not shared_prompt:
        return sum(pass_flops(cfg, [(P + O, 0)], head_rows=0) + head for O in Os)
    return (pass_flops(cfg, [(P, 0)], head_rows=0)
            + sum(pass_flops(cfg, [(O, P)], head_rows=0) + head for O in Os))


def main() -> None:
    from posttrain.common import SFT_LR, load_checkpoint, pick_device, save_checkpoint
    from reasoning.passk import attempts_path, load_attempts
    from reasoning.select import auc, best_of_n, print_selection_table, selection_table
    from reasoning.tasks import TRAIN_SEED, generate_tasks
    from tokeniser import Tokeniser
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="the generator whose attempts are judged (R110's ckpt_cot.pt)")
    ap.add_argument("--tokeniser", required=True)
    ap.add_argument("--name", default="R110", help="Stage 5's attempts_<name>.json are the held-out attempts")
    ap.add_argument("--out-dir", default="reasoning_out")
    ap.add_argument("--n-train-problems", type=int, default=1000)
    ap.add_argument("--n-per", type=int, default=8, help="attempts per training problem")
    ap.add_argument("--max-operand", type=int, default=99)
    ap.add_argument("--max-new", type=int, default=48)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--trials", type=int, default=400)
    ap.add_argument("--out", default=None, help="save the trained verifier here")
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    dev = pick_device(a.device)
    gen, meta = load_checkpoint(a.ckpt, dev)
    tok = Tokeniser.load(a.tokeniser)
    held = load_attempts(attempts_path(a.out_dir, a.name))

    probs = generate_tasks(a.n_train_problems, ORM_SEED, max_operand=a.max_operand, split="train")
    sft = {p["prompt"] for p in generate_tasks(10000, TRAIN_SEED, max_operand=a.max_operand, split="train")}
    seen = sum(p["prompt"] in sft for p in probs)
    print(f"generator {a.ckpt} ({meta.get('config_name')}, stage {meta.get('stage')}) on {dev.type}")
    print(f"\n== step 17: the verifier's training data — the generator's own attempts at {len(probs)} training-split "
          f"problems x {a.n_per}, labelled by the key ({seen} of the problems were also in Stage 2's set)")
    t0 = time.time()
    data = build_orm_data(gen, tok, probs, a.n_per, a.max_new, seed=a.seed + 300_000)
    pos = np.mean([v for _, v in data])
    print(f"  {len(data):,} labelled attempts, {pos:.3f} of them right ({time.time() - t0:.0f}s)")
    ver = OutcomeVerifier(gen).to(dev)
    peak = a.lr or SFT_LR.get(meta.get("config_name") or "", 1e-4)
    print(f"  verifier: {sum(p.numel() for p in ver.parameters()):,} parameters (the generator's body + a "
          f"{gen.cfg.d_model}-to-1 head); peak lr {peak:g}")
    train_orm(ver, data, dev, epochs=a.epochs, batch=a.batch, peak_lr=peak)
    if a.out:
        save_checkpoint(a.out, ver, stage="orm", parent=a.ckpt, parent_meta=meta)

    print(f"\n== scoring the {held['meta']['n']} held-out attempts per problem from Stage 5 ({len(held['problems'])} problems)")
    t0 = time.time()
    scores = [score(ver, tok, d["prompt"], d["texts"]) for d in held["problems"]]
    sp = os.path.join(a.out_dir, f"scores_{a.name}.json")
    with open(sp, "w") as f:
        json.dump([s.tolist() for s in scores], f)                  # Stage 9 reads these
    lab = np.concatenate([np.asarray(d["correct"], bool) for d in held["problems"]])
    A = auc(np.concatenate(scores), lab)
    within = [auc(s, d["correct"]) for s, d in zip(scores, held["problems"]) if 0 < sum(d["correct"]) < len(d["correct"])]
    print(f"  AUC over all held-out attempts {A:.3f}; within a problem (mean over {len(within)} mixed problems) "
          f"{np.nanmean(within):.3f}  ({time.time() - t0:.0f}s); scores -> {sp}")
    P = len(tok.encode(held["problems"][0]["prompt"]))
    O = int(round(np.mean([L for d in held["problems"] for L in d["lengths"]])))
    from reasoning.cost import attempt_flops
    print(f"  cost at P = {P}, O = {O}: generating one attempt {attempt_flops(gen.cfg, P, O):,} FLOPs; scoring it "
          f"{score_flops(gen.cfg, P, [O], shared_prompt=False):,}; scoring 16 with the prompt shared "
          f"{score_flops(gen.cfg, P, [O] * 16):,}")

    print("\n== step 17: best-of-N by the learned verifier on the held-out attempts")
    rng = np.random.default_rng(a.seed)
    n = held["meta"]["n"]
    Ns = [N for N in (1, 4, 16, 32, 64, 128, 256) if N <= n]
    bon = {N: np.mean([best_of_n(s, d["correct"], N, a.trials, rng) for s, d in zip(scores, held["problems"])]) for N in Ns}
    print("  N        " + "".join(f"{N:>8d}" for N in Ns))
    print("  accuracy " + "".join(f"{bon[N]:8.3f}" for N in Ns))
    peak_N = max(bon, key=bon.get)
    print(f"  peak {bon[peak_N]:.3f} at N = {peak_N}; at N = {Ns[-1]}: {bon[Ns[-1]]:.3f}")

    print("\n== step 19: every selector on the same attempts")
    rows = selection_table(held, [k for k in (1, 4, 16, 64, 256) if k <= n], scores=scores, trials=a.trials, seed=a.seed)
    print_selection_table(rows)
    ok_auc = A > 0.5
    ok_one = abs(bon[1] - rows[1]["one"]) < 0.02
    ok_order = all(r["coverage"] + 0.01 >= max(r.get("verifier", 0), r["checker"], r["vote"]) for r in rows.values())
    gain = max(bon[N] for N in Ns[1:]) > bon[1] + 0.01 if len(Ns) > 1 else False
    print(f"  the learned verifier beats one attempt at some N > 1: {gain}"
          + ("" if gain else "  <- FINDING: at this scale the verifier does not select; see the README"))
    print(f"\ngate: AUC above chance {ok_auc}; best-of-1 = mean p-hat within 0.02 {ok_one}; coverage bounds every "
          f"selector (Monte Carlo tolerance 0.01) {ok_order} -> {'PASS' if ok_auc and ok_one and ok_order else 'FAIL'}")


if __name__ == "__main__":
    main()
