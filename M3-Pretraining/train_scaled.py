"""minigpt/train_scaled.py — M3 Stages 2–3 and 5: the scaling ladder.

Chapter M3 step 14's protocol, executed: train the same architecture at four
sizes (plus one held-out larger size) on the SAME data, the SAME frozen
tokeniser, and the SAME fixed token budget per run, each with a COMPLETED
cosine schedule — the two conditions whose violation produced the 2020
mis-fit (chapter step 10).  Each run writes a loss CSV and a checkpoint, and
every run appends one row to <out-dir>/summary.csv, which scaling.py fits.

Unlike train.py (one short run, no restarts), these runs are long enough to be
interrupted, so checkpoints here carry the full resumable state — optimiser
moments, step, data-order generator — exactly the inventory of chapter step 26.

Usage:
  python train_scaled.py --ladder smoke --data data_fw_smoke --budget-tokens 2000000 --batch-tokens 4096
  python train_scaled.py --ladder real  --data data_fw --budget-tokens 2000000000
  python train_scaled.py --configs s240m --data data_fw --budget-tokens 2000000000   # Stage 5, after scaling.py predict
  python train_scaled.py --check-params                                               # Stage 2 gate alone
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import dataclasses
import math
import os
import time

import numpy as np
import torch

from accounting import arch_from_config, flops_per_token, params_total
from data import get_batch, load_token_stream, unigram_entropy
from model import CONFIGS, Config, MiniGPT

# The two ladders.  "real" is the chapter's protocol at the curriculum's sizes;
# "smoke" is the same machinery at toy sizes on the synthetic corpus, so the
# whole pipeline (four runs -> fit -> sealed prediction -> held-out run ->
# signed error) executes in minutes on a CPU.  The smoke fit validates the
# MACHINERY, not the exponents: the synthetic template corpus has almost no
# capacity frontier, so its fitted constants mean nothing.
SMOKE_CONFIGS = {
    "fit_a": Config(vocab_size=512, d_model=16, n_layers=1, n_heads=2, n_kv_heads=2, d_ff=64, context=64),
    "fit_b": Config(vocab_size=512, d_model=24, n_layers=2, n_heads=2, n_kv_heads=2, d_ff=96, context=64),
    "fit_c": Config(vocab_size=512, d_model=32, n_layers=3, n_heads=2, n_kv_heads=2, d_ff=128, context=64),
    "fit_d": Config(vocab_size=512, d_model=48, n_layers=3, n_heads=2, n_kv_heads=2, d_ff=192, context=64),
    "fit_e": Config(vocab_size=512, d_model=64, n_layers=4, n_heads=4, n_kv_heads=4, d_ff=256, context=64),
}
LADDERS = {
    "real": ["s5m", "s15m", "s45m", "s110m"],
    "smoke": ["fit_a", "fit_b", "fit_c", "fit_d"],
}
HELDOUT = {"real": "s240m", "smoke": "fit_e"}

# Peak learning rates.  [ESTIMATE] — the smoke values were tuned in-container;
# the real-ladder values follow M2 §10's shrink-with-width trend from the same
# sweeps that set cpu2m (d=128: 2e-3) and ref20m (d=384: 1e-3), extrapolated.
# Chapter step 27 is the honest statement of how much trust that deserves.
DEFAULT_LR = {"fit_a": 3e-3, "fit_b": 3e-3, "fit_c": 3e-3, "fit_d": 3e-3, "fit_e": 3e-3,
              "s5m": 1.5e-3, "s15m": 1.2e-3, "s45m": 8e-4, "s110m": 6e-4, "s240m": 5e-4}


def all_configs() -> dict[str, Config]:
    return {**CONFIGS, **SMOKE_CONFIGS}


def check_params(names: list[str]) -> None:
    """Stage 2 gate: PyTorch's allocation equals the closed form, every size."""
    print(f"{'config':8s} {'params':>13s} {'non-emb':>13s} {'train FLOPs/tok':>16s}  closed form == numel?")
    for name in names:
        cfg = all_configs()[name]
        arch = arch_from_config(cfg)
        p = params_total(arch)
        f = flops_per_token(arch, cfg.context)
        model = MiniGPT(cfg)
        ok = model.n_params() == p["total"]
        print(f"{name:8s} {p['total']:>13,} {p['non_embedding']:>13,} {f['training']:>16,.0f}  "
              f"{'PASS' if ok else 'FAIL'}")
        assert ok, f"{name}: closed form {p['total']} != allocated {model.n_params()}"
        del model


def lr_at(step: int, steps: int, warmup: int, peak: float, min_frac: float = 0.1) -> float:
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = (step - warmup) / max(1, steps - warmup)
    return peak * (min_frac + (1 - min_frac) * 0.5 * (1 + math.cos(math.pi * progress)))


def run_one(name: str, args, train_data, val_data, H1: float) -> dict:
    cfg = dataclasses.replace(all_configs()[name], attn_impl=args.attn)
    assert cfg.vocab_size >= int(train_data.max()) + 1, \
        f"{name}: vocab {cfg.vocab_size} smaller than the stream's ids — wrong tokeniser for this config"
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available()
                          else "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
                          else "cpu"))
    steps = max(1, math.ceil(args.budget_tokens / args.batch_tokens))
    B = max(1, args.batch_tokens // cfg.context)
    # Microbatching (chapter step 19's gradient accumulation): the optimiser step
    # still sees all B sequences; they are pushed through forward/backward in
    # chunks of mB so activations for only mB sequences are alive at once.
    mB = max(1, (args.micro_batch_tokens or args.batch_tokens) // cfg.context)
    assert B % mB == 0, f"--micro-batch-tokens must divide --batch-tokens into whole sequences (B={B}, micro={mB})"
    n_micro = B // mB
    use_amp = device.type == "cuda"                    # step 25: bf16 matmuls on NVIDIA; fp32 on mps / cpu
    amp = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if use_amp else contextlib.nullcontext
    warmup = max(10, steps // 50)
    peak = args.lr or DEFAULT_LR[name]
    eval_every = max(20, steps // 10)
    ckpt_path = os.path.join(args.out_dir, f"ckpt_{name}.pt")
    csv_path = os.path.join(args.out_dir, f"{name}.csv")

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model = MiniGPT(cfg).to(device)
    arch = arch_from_config(cfg)
    assert model.n_params() == params_total(arch)["total"]
    decay = [p for p in model.parameters() if p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.ndim < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1},
                             {"params": no_decay, "weight_decay": 0.0}],
                            lr=peak, betas=(0.9, 0.95), eps=1e-8)
    # Speed only: forward/backward go through the compiled wrapper; checkpoints are
    # saved from `model` itself, so their keys stay loadable by sample.py and the rest.
    fwd = torch.compile(model) if args.compile else model

    start_step, best_val, rows = 0, float("inf"), []
    if args.resume and os.path.exists(ckpt_path):            # chapter step 26: resume from the full state
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        if ck["step"] < steps and ck["args"]["budget_tokens"] == args.budget_tokens:
            model.load_state_dict(ck["state_dict"])
            opt.load_state_dict(ck["opt_state"])
            rng.bit_generator.state = ck["np_rng"]
            torch.set_rng_state(ck["torch_rng"])
            start_step, best_val, rows = ck["step"], ck["best_val"], ck["rows"]
            print(f"[{name}] resumed at step {start_step}/{steps}")

    @torch.no_grad()
    def evaluate() -> float:
        model.eval()
        losses = []
        for _ in range(8):
            x, y = get_batch(val_data, B, cfg.context, rng)
            for i in range(n_micro):
                with amp():
                    losses.append(fwd(x[i * mB:(i + 1) * mB].to(device), y[i * mB:(i + 1) * mB].to(device))[1].item())
        model.train()
        return float(np.mean(losses))

    def save(step: int) -> None:
        torch.save({"config": cfg.__dict__, "config_name": name, "state_dict": model.state_dict(),
                    "opt_state": opt.state_dict(), "step": step, "best_val": best_val, "rows": rows,
                    "np_rng": rng.bit_generator.state, "torch_rng": torch.get_rng_state(),
                    "val_loss": best_val, "args": vars(args)}, ckpt_path)

    print(f"[{name}] {model.n_params():,} params; {steps} steps x {B}x{cfg.context}={B*cfg.context:,} tok "
          f"= {steps*B*cfg.context/1e6:.2f}M tokens; lr {peak:g}, warmup {warmup}, device {device.type}"
          f"{', bf16' if use_amp else ', fp32'}{f', {n_micro} microbatches of {mB}' if n_micro > 1 else ''}"
          f", attn {cfg.attn_impl}{', compiled' if args.compile else ''}")
    model.train()
    t0, tokens_done = time.time(), start_step * B * cfg.context
    for step in range(start_step, steps):
        if args.stop_after and step >= args.stop_after:      # infrastructure: simulated interruption (tests)
            print(f"[{name}] stopped at step {step} (--stop-after)")
            return None
        for g in opt.param_groups:
            g["lr"] = lr_at(step, steps, warmup, peak)
        x, y = get_batch(train_data, B, cfg.context, rng)           # one draw per step, however it is chunked
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for i in range(n_micro):
            with amp():
                _, loss = fwd(x[i * mB:(i + 1) * mB].to(device), y[i * mB:(i + 1) * mB].to(device))
            (loss / n_micro).backward()                              # gradients add up across microbatches
            step_loss += loss.item() / n_micro
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        tokens_done += B * cfg.context
        if (step + 1) % eval_every == 0 or step == steps - 1:
            val = evaluate()
            best_val = min(best_val, val)
            rows.append(dict(step=step + 1, tokens=tokens_done, lr=f"{lr_at(step, steps, warmup, peak):.2e}",
                             train_loss=round(step_loss, 4), val_loss=round(val, 4)))
            dt = time.time() - t0
            print(f"[{name}] step {step+1:5d}/{steps}  train {step_loss:.4f}  val {val:.4f}  "
                  f"grad_norm {gnorm:.2f}  {(tokens_done - start_step*B*cfg.context)/dt:,.0f} tok/s")
            save(step + 1)
            with open(csv_path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader(); w.writerows(rows)

    f = flops_per_token(arch, cfg.context)
    C = f["training"] * tokens_done
    gate = "PASS" if best_val < H1 else "FAIL"
    print(f"[{name}] done: best val {best_val:.4f} vs unigram entropy {H1:.3f} -> gate {gate}; "
          f"C = {f['training']:,.0f} FLOPs/tok x {tokens_done:,} tok = {C:.3e} FLOPs")
    return dict(name=name, params=params_total(arch)["total"], params_non_emb=params_total(arch)["non_embedding"],
                flops_train_per_tok=int(f["training"]), tokens=tokens_done, C=f"{C:.6e}",
                best_val=round(best_val, 4), gate=gate)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ladder", choices=list(LADDERS), default=None, help="run the four fitted sizes")
    ap.add_argument("--configs", nargs="*", default=None, help="explicit config names (e.g. the held-out size)")
    ap.add_argument("--check-params", action="store_true", help="Stage 2 gate only: closed form vs allocation")
    ap.add_argument("--data", default="data_fw", help="directory with train.bin and val.bin from prepare_fineweb.py")
    ap.add_argument("--budget-tokens", type=int, default=2_000_000_000, help="D: identical for every run (step 14)")
    ap.add_argument("--batch-tokens", type=int, default=16384)
    ap.add_argument("--micro-batch-tokens", type=int, default=None,
                    help="push each step through in chunks of this many tokens (gradient accumulation; saves memory)")
    ap.add_argument("--lr", type=float, default=None, help="override the per-size default")
    ap.add_argument("--out-dir", default="runs_fw")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--attn", choices=["manual", "sdpa"], default="manual",
                    help="attention implementation: manual (as derived in the chapter) or sdpa (fused kernel, same math)")
    ap.add_argument("--compile", action="store_true", help="run the model through torch.compile (speed only; CUDA)")
    ap.add_argument("--resume", action="store_true", help="continue interrupted runs from their checkpoints")
    ap.add_argument("--stop-after", type=int, default=0, help="infrastructure: stop at this step, as if interrupted")
    args = ap.parse_args()

    names = (LADDERS[args.ladder] if args.ladder else []) + (args.configs or [])
    if args.check_params:
        check_params(names or ["s5m", "s15m", "s45m", "s110m", "s240m"])
        return
    assert names, "pass --ladder real|smoke and/or --configs <name> ..."

    os.makedirs(args.out_dir, exist_ok=True)
    vocab = all_configs()[names[0]].vocab_size
    train_data = load_token_stream(os.path.join(args.data, "train.bin"))
    val_data = load_token_stream(os.path.join(args.data, "val.bin"))
    H1 = unigram_entropy(train_data, vocab)
    print(f"data: {len(train_data):,} train / {len(val_data):,} val tokens; "
          f"unigram entropy {H1:.3f} nats; ln(V) {math.log(vocab):.3f}")
    check_params(names)

    summary_path = os.path.join(args.out_dir, "summary.csv")
    done = {}
    if os.path.exists(summary_path):
        with open(summary_path) as f:
            done = {r["name"]: r for r in csv.DictReader(f)}
    for name in names:
        row = run_one(name, args, train_data, val_data, H1)
        if row is None:                                       # interrupted on purpose: no summary row
            continue
        done[row["name"]] = {k: str(v) for k, v in row.items()}
        with open(summary_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row.keys()))
            w.writeheader()
            w.writerows(done.values())
    print(f"summary -> {summary_path}")


if __name__ == "__main__":
    main()
