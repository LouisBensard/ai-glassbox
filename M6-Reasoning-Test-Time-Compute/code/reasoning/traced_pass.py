"""minigpt/reasoning/traced_pass.py — the M6 traced pass: P* through every file, with real
shapes and values (WALKTHROUGH.md, "M6 traced pass").  Infrastructure: it teaches nothing
new; each line names the function and chapter step it exercises.

  python reasoning/traced_pass.py --ckpt posttrain/ckpt_cot.pt --tokeniser data_fw/tokeniser.json --out-dir reasoning_out
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root


def main() -> None:
    from posttrain.common import load_checkpoint, pick_device
    from reasoning.budget import attempts_tail, blocks_held
    from reasoning.cost import attempt_dollars, attempt_flops, attempt_seconds, launch_counts, parallel_seconds
    from reasoning.curve import predict_coverage
    from reasoning.faithful import corrupt_and_continue
    from reasoning.orm import OutcomeVerifier, score, score_flops
    from reasoning.passk import pass_at_k
    from reasoning.select import majority_vote, noisy_verifier, select_accepted, verifier_ceiling
    from reasoning.tasks import P_STAR, check_steps, parse_final, solution_text, verify_final
    from sample import sample_next
    from serve.forward import forward_step
    from serve.paged_cache import PagedKVCache
    from tokeniser import Tokeniser
    from verifiers.arithmetic import verify_exact
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokeniser", required=True)
    ap.add_argument("--out-dir", default="reasoning_out")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--stand-in", action="store_true",
                    help="trace the held-out problem whose measured p-hat (Stage 5) is closest to P*'s 0.40 instead of "
                         "P* itself — for the smoke model, which never saw two-digit operands")
    ap.add_argument("--seed", type=int, default=6)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    dev = pick_device(a.device)
    model, meta = load_checkpoint(a.ckpt, dev)
    tok = Tokeniser.load(a.tokeniser)
    cfg, k = model.cfg, a.k
    g = torch.Generator().manual_seed(a.seed)
    prob = P_STAR
    if a.stand_in:
        from reasoning.passk import attempts_path, load_attempts
        from reasoning.tasks import make_chain
        d = load_attempts(attempts_path(a.out_dir, "R110"))
        best = min(d["problems"], key=lambda x: abs(np.mean(x["correct"]) - 0.40))
        n1, o1, n2, o2, n3 = best["prompt"].split("What is ")[1].split("?")[0].split()
        prob = make_chain(int(n1), o1, int(n2), o2, int(n3))
        print(f"stand-in for P*: {prob['prompt']!r}, measured p-hat {np.mean(best['correct']):.3f} over {len(best['correct'])} draws")

    print("== 1. reasoning/tasks.py — the problem and its key (step 1)")
    h = int(hashlib.sha256(prob["prompt"].encode()).hexdigest(), 16)
    (a1, op1, b1, _), (_, op2, c1, _) = prob["steps"]
    print(f"  make_chain({a1}, '{op1}', {b1}, '{op2}', {c1}): prompt {prob['prompt']!r}, key {prob['answer']}, steps {prob['steps']}")
    print(f"  split_of_prompt: SHA-256 mod 10 = {h % 10} -> {prob['split']};  solution_text -> {solution_text(prob)!r}")

    print("\n== 2. tokeniser.py — the prompt as ids (M2 §4)")
    ids = tok.encode(prob["prompt"])
    print(f"  P = {len(ids)} tokens: {ids}")
    print(f"  pieces: {[tok.decode([i]) for i in ids]}")

    print(f"\n== 3. reasoning/sampler.py::sample_n's machinery, pass by pass — {k} attempts, one prefill (step 14)")
    b = 16
    own = math.ceil((len(ids) + 48 - 1) / b) - len(ids) // b
    cache = PagedKVCache(cfg, math.ceil(len(ids) / b) + k * own + 1, b, dev, model.tok_emb.weight.dtype)
    logits = forward_step(model, cache, [(0, ids)])
    print(f"  prefill: serve/forward.py::forward_step rows [(0, {len(ids)} ids)] -> logits {tuple(logits.shape)}; "
          f"block table {cache.tables[0]} (positions 0..{len(ids) - 1}); free blocks {cache.alloc.n_free}")
    for i in range(1, k):
        cache.fork(0, i)
    print(f"  fork x {k - 1}: every attempt's table {cache.tables[k - 1]}; reference counts "
          f"{[cache.alloc.ref[x] for x in cache.tables[0]]}")
    p0 = logits.softmax(-1)[0]
    top = torch.topk(p0, 3)
    print(f"  the first token's distribution, top 3: " + ", ".join(f"{tok.decode([int(t)])!r} {float(q):.3f}"
                                                               for q, t in zip(top.values, top.indices)))
    first = sample_next(logits.expand(k, -1), temperature=1.0, generator=g).view(-1).tolist()
    outs = [[t] for t in first]
    active = [i for i in range(k) if first[i] != tok.eot_id]
    n_pass = 0
    while active:
        rows = [(i, [outs[i][-1]]) for i in active]
        lg = forward_step(model, cache, rows)
        if n_pass == 0:
            print(f"  decode pass 1: {len(rows)} rows of 1 token at position {cache.length(0) - 1} -> logits {tuple(lg.shape)}; "
                  f"copy-on-writes so far {cache.cow_copies} (the partly filled prompt block, {len(ids) % b} positions, "
                  f"copied once per writer but the last)")
        n_pass += 1
        nxt = sample_next(lg, temperature=1.0, generator=g).view(-1).tolist()
        for i, t in zip(active, nxt):
            outs[i].append(t)
        active = [i for i in active if outs[i][-1] != tok.eot_id and len(outs[i]) < min(48, cfg.context - len(ids))]
    used = cache.alloc.n_blocks - cache.alloc.n_free
    print(f"  {n_pass} decode passes; blocks in use {used}; attempt 0's table {cache.tables[0]}")
    texts = [tok.decode(o) for o in outs]
    for i in range(k):
        cache.free(i)

    print("\n== 4. reasoning/tasks.py — marking each attempt (steps 1, 18)")
    correct = []
    for i, t in enumerate(texts):
        st = check_steps(prob, t)
        v = verify_final(prob["answer"], t)
        correct.append(v)
        print(f"  #{i} O {len(outs[i]):2d}  final {str(parse_final(t)):>5s}  V {v}  M4 first-integer {verify_exact(prob['answer'], t)}  "
              f"steps {[(s['text'], s['on_track']) for s in st]}  {t[:60]!r}")
    c = sum(correct)

    print("\n== 5. reasoning/passk.py — coverage from these attempts (step 8)")
    print("  " + "  ".join(f"pass@{kk} {pass_at_k(k, c, kk):.3f}" for kk in (1, 2, 4, k)) + f"   (c = {c} of {k})")

    pred_path = os.path.join(a.out_dir, "prediction_R110.json")
    if os.path.exists(pred_path):
        pr = json.load(open(pred_path))
        al, be = pr["beta_binomial"]
        from scipy import stats
        print(f"\n== 6. reasoning/curve.py — where this problem would sit in the set's fitted distribution (step 11)")
        print(f"  fitted Beta({al:.3f}, {be:.3f}): this problem's p-hat {c / k:.3f} is at its {stats.beta.cdf(max(c / k, 1e-9), al, be):.0%} "
              f"quantile; predicted set coverage at 256: {float(predict_coverage(256, beta_binomial=(al, be))):.3f}")

    print("\n== 7. reasoning/select.py — choosing one of the attempts without the key (steps 12, 16, 17)")
    rng = np.random.default_rng(a.seed)
    answers = [parse_final(t) for t in texts]
    acc = noisy_verifier(correct, 0.05, 0.0, rng)
    print(f"  majority_vote {answers} -> {majority_vote(answers, rng)} (key {prob['answer']})")
    print(f"  noisy_verifier q = 0.05: accepted {acc.astype(int).tolist()} -> select_accepted -> "
          f"{select_accepted(correct, acc, rng)} (1 right, 0 wrong, None abstain); ceiling at p-hat "
          f"{float(verifier_ceiling(c / k, 0.05)):.3f}")
    orm_path = os.path.join(os.path.dirname(a.ckpt), "ckpt_orm.pt")
    if os.path.exists(orm_path):
        ver = OutcomeVerifier(model)
        ver.load_state_dict(torch.load(orm_path, map_location="cpu", weights_only=False)["state_dict"])
        ver = ver.to(dev).eval()
        s = score(ver, tok, prob["prompt"], texts)
        pick = int(np.argmax(s))
        print(f"  reasoning/orm.py::score: logits {[f'{x:.2f}' for x in s]} -> best-of-{k} picks #{pick} "
              f"(V {correct[pick]})")

    print("\n== 8. reasoning/cost.py — what these attempts cost (steps 3, 14, 20)")
    L = launch_counts(cfg, len(ids))
    O = int(round(np.mean([len(o) for o in outs])))
    F = attempt_flops(cfg, len(ids), O)
    print(f"  launch_counts: prefill {L['prefill']}, decode {L['decode']}, batched {L['decode_batched']}, per copy-on-write {L['cow']}")
    print(f"  attempt_flops(P {len(ids)}, O {O}) = {F:,}; Mac batch 1 {1e3 * attempt_seconds(O, L['prefill'], L['decode']):.2f} ms; "
          f"{k} in parallel {1e3 * parallel_seconds(cfg, len(ids), O, k, L):.2f} ms; H100 ${attempt_dollars(F):.2e} each")
    cps = f"{F / (c / k) / 1e6:.2f} MFLOPs" if c else "never solved (p-hat 0)"
    print(f"  sequential cost per solved at p-hat {c / k:.3f}: {cps}; scoring all {k}: "
          f"{score_flops(cfg, len(ids), [O] * k):,} FLOPs")

    print("\n== 9. reasoning/budget.py — what they hold at the server (steps 24-25)")
    bl = [blocks_held(len(ids), len(o)) for o in outs]
    print(f"  blocks_held per attempt: {[x[0] for x in bl]}; block-passes {[x[1] for x in bl]}; "
          f"Pr[more than 5 sequential attempts] at p-hat {(attempts_tail(c / k, m=5) if c else 1.0):.3f}")

    print("\n== 10. reasoning/faithful.py — corrupt step A and continue (step 26)")
    r = corrupt_and_continue(model, tok, prob, k, rng, generator=g)
    print(f"  prefix {r['prefix']!r} (implies {r['implied']}): follow {r['follow']}, key {r['key']}, other {r['other']} of {k}")


if __name__ == "__main__":
    main()
