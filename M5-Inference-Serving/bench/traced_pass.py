"""minigpt/bench/traced_pass.py — one request, R, through the whole serving stack, printed (M5's traced pass).

Infrastructure, taught nowhere: it teaches nothing new; it prints the real shapes
and values that WALKTHROUGH.md's "M5 traced pass" section quotes, so the section can
be reproduced and re-checked on any machine.

R is the chapter's running example: a prompt that begins with the shared preamble,
about 128 tokens, answered with 64 tokens.  A first request with the same preamble
goes through first, so R finds the preamble's blocks in the prefix cache (step 33).
Weights are random unless --ckpt is given: shapes, positions, block tables, slots
and the cache's behaviour do not depend on them; the text does.

Usage:
  python bench/traced_pass.py --tokeniser data_fw/tokeniser.json --trace traces/trace_500.jsonl --config s110m
  python bench/traced_pass.py --tokeniser data_fw/tokeniser.json --trace traces/trace_500.jsonl --ckpt posttrain/ckpt_grpo.pt
"""
from __future__ import annotations

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root
import serve.forward as fw  # noqa: E402


def build_r(tok, preamble: str, target: int) -> dict:
    """R's prompt: the trace's shared preamble, then a passage request whose passage
    grows a word at a time until the prompt is exactly `target` tokens (or the
    nearest length reached)."""
    from bench.trace import PASSAGE
    from posttrain.format import render_sft
    words, best = " ".join(PASSAGE * 3).split(), None
    for n in range(1, len(words)):
        prompt = preamble + render_sft("Summarize the passage in one sentence.", " ".join(words[:n]))[0]
        L = len(tok.encode(prompt))
        if best is None or abs(L - target) < abs(best[1] - target):
            best = (prompt, L)
        if L >= target:
            break
    return dict(prompt=best[0], prompt_tokens=best[1])


def main() -> None:
    from bench.roofline import count_kernels, load_ceilings, pass_bytes, pass_flops, predict_pass_time
    from bench.trace import read_trace
    from model import CONFIGS, MiniGPT
    from posttrain.common import load_checkpoint, pick_device
    from serve.engine import Engine, Request, encode_request
    from serve.paged_cache import PagedKVCache
    from serve.prefix_cache import PrefixCache
    from serve.scheduler import Scheduler
    from tokeniser import Tokeniser
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokeniser", required=True)
    ap.add_argument("--trace", required=True, help="a Stage 0 trace (context 512)")
    ap.add_argument("--config", default="s110m")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--ceilings", default=None, help="Stage 1's ceilings.json, for the predicted pass times")
    ap.add_argument("--target-prompt", type=int, default=128)
    ap.add_argument("--n-max", type=int, default=64)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    dev = pick_device(a.device)
    tok = Tokeniser.load(a.tokeniser)
    if a.ckpt:
        model, _ = load_checkpoint(a.ckpt, dev)
    else:
        import dataclasses
        torch.manual_seed(0)                              # the tokeniser's vocabulary sets V (4,096 on the real path)
        model = MiniGPT(dataclasses.replace(CONFIGS[a.config], vocab_size=tok.eot_id + 1)).to(dev).eval()
    cfg = model.cfg
    tr = [r for r in read_trace(a.trace) if r["shared_prefix"] and r["prompt_tokens"] + a.n_max <= cfg.context]
    warm = tr[0]
    r = dict(build_r(tok, warm["prompt"][: warm["prefix_chars"]], a.target_prompt), prefix_len=warm["prefix_len"], id="R")
    print(f"model: d={cfg.d_model} L={cfg.n_layers} h={cfg.n_heads} g={cfg.n_kv_heads} d_h={cfg.d_head} V={cfg.vocab_size} "
          f"context {cfg.context} ({'checkpoint ' + a.ckpt if a.ckpt else 'random weights'}), {dev.type}, fp32")

    # 1-2. the request and its tokens
    R = Request(id="R", prompt=r["prompt"], n_max=a.n_max, temperature=0.0, ignore_eos=not a.ckpt)
    ids = encode_request(tok, R)
    print(f"\n[1-2] Request (serve/engine.py): R, n_max {R.n_max}, temperature 0; encode_request -> "
          f"{len(ids)} ids; preamble {r['prefix_len']} tokens = {r['prefix_len'] // 16} full blocks")
    print(f"      first ids {ids[:12]} ... last ids {ids[-6:]}  (text ends {r['prompt'][-40:]!r})")

    # the stack
    cache = PagedKVCache(cfg, 64, 16, dev)
    pc = PrefixCache(cache)
    sched = Scheduler(cache, max_batch=8, token_budget=None, prefix_cache=pc)
    eng = Engine(model, tok, cache, sched)

    # capture shapes inside the first pass that contains R, and the decode passes
    seen = {}
    orig_attn, orig_gather = fw._ragged_attention, PagedKVCache.gather
    def attn_spy(attn, h, cos, sin, cache_, layer, new_slots, plan):
        if layer == 0 and "R" in seen.get("rows_now", ()) and seen.get("attn_logged", 0) < 2:
            kind = "prefill" if plan["multi"] else "decode"
            if kind not in seen:
                seen[kind] = dict(h=tuple(h.shape), cos=tuple(cos.shape), new_slots=new_slots.tolist()[:6],
                                  n_slots=len(new_slots), multi=[(a_, b_, tuple(t.shape)) for a_, b_, t, _ in plan["multi"]],
                                  dec=None if plan["dec_idx"] is None else tuple(plan["dec_table"].shape))
                seen["attn_logged"] = seen.get("attn_logged", 0) + 1
        return orig_attn(attn, h, cos, sin, cache_, layer, new_slots, plan)
    def gather_spy(self, layer, table):
        K, V = orig_gather(self, layer, table)
        if layer == 0 and "R" in seen.get("rows_now", ()):
            seen.setdefault("gathers", []).append((tuple(table.shape), tuple(K.shape)))
        return K, V
    fw._ragged_attention = attn_spy
    PagedKVCache.gather = gather_spy
    orig_step = fw.forward_step
    def step_spy(model_, cache_, rows, all_logits=False):
        seen["rows_now"] = [s for s, _ in rows]
        if "R" in seen["rows_now"]:
            seen.setdefault("R_passes", []).append([(s, len(t), cache_.length(s)) for s, t in rows])
        return orig_step(model_, cache_, rows, all_logits)
    import serve.engine as eng_mod
    eng_mod.forward_step = step_spy

    # 3. a first request with the same preamble fills the prefix cache
    eng.add(Request(id="first", prompt=warm["prompt"], n_max=4, temperature=0.0, ignore_eos=True))
    while sched.has_work():
        eng.step()
    print(f"\n[3]   a first request with the same preamble ({warm['prompt_tokens']} tokens) runs and finishes; the prefix "
          f"cache now indexes {len(pc.index)} blocks; free blocks {cache.alloc.n_free}/{cache.alloc.n_blocks}")

    # R arrives
    eng.add(R)
    seq = eng.reqs["R"][1]
    n_admit = sched.admit()
    print(f"[3]   Scheduler.admit: queue empty, so W_q = 0; PrefixCache.lookup finds {seq.prefix_hit} tokens = "
          f"{seq.prefix_hit // 16} blocks {cache.tables['R']}; R needs ceil(({len(ids)} - {seq.prefix_hit}) / 16) + 1 = "
          f"{-(-(len(ids) - seq.prefix_hit) // 16) + 1} more; n_cached starts at {seq.n_cached}")

    # 4-8. the prefill pass
    eng.step()
    m = eng.reqs["R"][2]
    pf = seen["prefill"]
    print(f"\n[4-8] the prefill pass (serve/forward.py::forward_step): rows {seen['R_passes'][0]} (seq, tokens, length after)")
    print(f"      x {pf['h']} (tokens, d); cos/sin {pf['cos']} gathered at positions {seq.prefix_hit}..{len(ids) - 1}; "
          f"{pf['n_slots']} new slots, first {pf['new_slots']}")
    print(f"      multi-token row (start, end, slot table) {pf['multi']}; gather per layer: table {seen['gathers'][0][0]} -> "
          f"K {seen['gathers'][0][1]} (g, rows, S, d_h)")
    lg_first = eng.reqs["R"][1].generated[0]
    print(f"      first token sampled: id {lg_first} {tok.decode([lg_first])!r}; R's block table now {cache.tables['R']} "
          f"({len(cache.tables['R'])} blocks, length {cache.length('R')})")

    # 9-16. decode, one pass per token
    grow = []
    prev = len(cache.tables["R"])
    while not seq.finished:
        eng.step()
        if not seq.finished and len(cache.tables["R"]) > prev:
            grow.append((cache.length("R") - 1, cache.tables["R"][-1]))
            prev = len(cache.tables["R"])
    dc = seen["decode"]
    print(f"\n[9-16] decode: {len(seq.generated) - 1} passes of one token; first decode pass: hidden {dc['h']}, decode table "
          f"{dc['dec']} -> gather K {seen['gathers'][1][1]}")
    print(f"      new blocks taken at positions {[p for p, _ in grow]} -> physical blocks {[b for _, b in grow]}")
    print(f"      stopped by {m.finish_reason} after {len(seq.generated)} tokens; final cache length {len(ids) + len(seq.generated) - 1} "
          f"positions in {-(-(len(ids) + len(seq.generated) - 1) // 16)} blocks; released: free blocks {cache.alloc.n_free}/"
          f"{cache.alloc.n_blocks} (the {len(pc.index)} indexed blocks stay with the prefix cache)")
    print(f"      text: {eng.text('R')[:80]!r}")

    # 37. the receipt
    print("\n[37]  RequestMetrics.receipt:")
    print(m.receipt())

    # the roofline for R's two kinds of pass, with this device's ceilings
    if a.ceilings:
        ceil = load_ceilings(a.ceilings)
        fw._ragged_attention, PagedKVCache.gather = orig_attn, orig_gather
        c2 = PagedKVCache(cfg, 32, 16, dev)
        hit, P = seq.prefix_hit, len(ids)
        c2.append_slots("x", hit)                          # R's cached prefix (values do not matter for time)
        nk_pf = count_kernels(lambda: fw.forward_step(model, c2, [("x", ids[hit:])]))
        c2.append_slots("y", 159)                          # a row holding 159 positions
        nk_dc = count_kernels(lambda: fw.forward_step(model, c2, [("y", [1])]))
        b = 4
        rows_pf, rows_dc = [(P - hit, hit)], [(1, 159)]
        pp = predict_pass_time(pass_flops(cfg, rows_pf), pass_bytes(cfg, rows_pf, b, b, 3), ceil, nk_pf)
        pd = predict_pass_time(pass_flops(cfg, rows_dc), pass_bytes(cfg, rows_dc, b, b, 3), ceil, nk_dc)
        print(f"\n[4-7, 14] predicted on {ceil['name']}: R's prefill pass ({P - hit} tokens at positions {hit}..{P - 1}) "
              f"{1e3 * pp['time']:.1f} ms ({pp['bound']}, F {pass_flops(cfg, rows_pf):,}, n_k {nk_pf}) against TTFT "
              f"{1e3 * m.ttft:.1f} ms measured; a decode pass at S = 160 {1e3 * pd['time']:.2f} ms ({pd['bound']}, "
              f"n_k {nk_dc}) against TPOT {1e3 * m.tpot:.1f} ms measured (S = 129..191, mean 160)")


if __name__ == "__main__":
    main()
