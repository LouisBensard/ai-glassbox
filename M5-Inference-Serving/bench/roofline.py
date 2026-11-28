"""minigpt/bench/roofline.py — what one pass should cost (M5 build Stages 1, 3 and 5; chapter steps 4–10, 14, 17).

The chapter prices a forward pass with three counts and three ceilings:

  pass_flops        F: arithmetic of a pass over any mix of rows (step 4), built from the
                    same terms as accounting.flops_per_token: 2 FLOPs per weight per token
                    (F_lin), the head once per row that is sampled (F_head), and attention
                    a = 4 L h d_h FLOPs per (query, key) pair
  pass_bytes        B: every weight read once, plus every row's cache read once (step 5);
                    cache_reads=3 for this build's gather-then-attend (step 13)
  count_kernels     n_k: operations the pass launches, counted with PyTorch's profiler (step 7)
  predict_pass_time max(F / Pi, B / W, n_k t_k): the roofline plus the third term (steps 6–7)

and three planning formulas:

  memory_budget     usable memory - weights - workspace -> the cache budget, blocks, n_max (steps 9–10)
  decode_intensity  I(B, S): batched decode's FLOPs per byte (step 17)
  batch_for_ridge   B*(S): the batch at which decode reaches the ridge, or None if it never does (step 17)
  crossover_length  P*: the prompt length at which a lone prefill reaches the ridge (step 8)

Run as a script it prints the chapter's worked numbers for R (128-token prompt,
s110m) on the Mac (chapter estimates, or the ceilings measured in Stage 1 with
--ceilings) and on the H100, so every table in Parts 2–5 can be checked by code.
  python bench/roofline.py --ceilings ceilings.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root
from accounting import arch_from_config, flops_per_token, params_total  # noqa: E402

# Published or declared ceilings (chapter steps 6–7).  The Mac's peak and t_k are
# the chapter's [ESTIMATE]s; Stage 1's ceilings.json replaces them.
MAC_ESTIMATE = dict(name="Mac (chapter estimate)", peak_flops_per_s=4.0e12, bandwidth_bytes_per_s=273e9,
                    t_kernel_s=7e-6, sync_gap_s=0.0, b_w=4, b_kv=4, usable_bytes=16e9)
H100 = dict(name="H100 SXM bf16, graph-captured", peak_flops_per_s=989e12, bandwidth_bytes_per_s=3.35e12,
            t_kernel_s=2e-6, sync_gap_s=0.0, b_w=2, b_kv=2, usable_bytes=0.9 * 80e9)
H100_KERNELS_FUSED = 165   # ~10 per block x 16 + head (step 7)


# -------------------------------------------------------------- the counts
def model_terms(cfg) -> dict:
    """Per-token constants of a configuration: F_lin, F_head, a, N, and the
    cache numbers per token per byte-of-precision (2 L g d_h numbers)."""
    arch = arch_from_config(cfg)
    f = flops_per_token(arch, 1)
    return dict(F_lin=f["linear"], F_head=f["head"], a=4 * cfg.n_layers * cfg.n_heads * cfg.d_head,
                N=params_total(arch)["total"], kv_numbers=2 * cfg.n_layers * cfg.n_kv_heads * cfg.d_head)


def pass_flops(cfg, rows: list[tuple[int, int]], head_rows: int | None = None) -> int:
    """Step 4.  rows: [(n_new, start)] — n_new tokens processed this pass, the first
    at position `start`.  Token j of a row attends over start + j + 1 keys.
    head_rows: rows whose logits are computed (default: one per row, the last token)."""
    t = model_terms(cfg)
    tokens = sum(n for n, _ in rows)
    keys = sum(n * s + n * (n + 1) // 2 for n, s in rows)            # sum over tokens of keys attended
    return tokens * t["F_lin"] + (len(rows) if head_rows is None else head_rows) * t["F_head"] + t["a"] * keys


def pass_bytes(cfg, rows: list[tuple[int, int]], b_w: int, b_kv: int, cache_reads: int = 1) -> int:
    """Step 5.  Every weight once (N b_w), plus each row's cache after this pass's
    write, read once (S m_token).  Activations are left out: the ideal-implementation
    floor.  cache_reads = 3 prices this build's attention instead (step 13): the
    gather reads the cache and writes a contiguous copy, and attention reads the copy."""
    t = model_terms(cfg)
    return t["N"] * b_w + cache_reads * sum(s + n for n, s in rows) * t["kv_numbers"] * b_kv


def count_kernels(fn) -> int:
    """Step 7's n_k: run fn() once under PyTorch's profiler and count the operations
    it launches.  Counted: every top-level PyTorch operation that does work on a
    tensor.  Not counted: pure views and metadata (view, transpose, slicing,
    permute, unsqueeze, a .to() that changes nothing), which launch no kernel.  A
    view-like operation that has to copy (a reshape of a non-contiguous tensor)
    counts once."""
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CPU]) as prof:
        fn()
    evs = [e for e in prof.events() if e.name.startswith("aten::")]
    tops = [e for e in evs if e.cpu_parent is None or not e.cpu_parent.name.startswith("aten::")]
    return sum(_does_work(e) for e in tops)


_NO_KERNEL = {"aten::view", "aten::transpose", "aten::reshape", "aten::expand", "aten::as_strided", "aten::slice",
              "aten::select", "aten::unsqueeze", "aten::squeeze", "aten::permute", "aten::empty", "aten::t",
              "aten::alias", "aten::_unsafe_view", "aten::detach", "aten::detach_", "aten::lift_fresh",
              "aten::resolve_conj", "aten::resolve_neg", "aten::empty_strided", "aten::flatten", "aten::unflatten",
              "aten::_reshape_alias", "aten::split", "aten::chunk", "aten::narrow", "aten::resize_",
              "aten::empty_like", "aten::set_", "aten::result_type", "aten::size", "aten::stride",
              "aten::is_nonzero", "aten::numel", "aten::dim", "aten::contiguous", "aten::view_as",
              "aten::to", "aten::type_as"}


def _does_work(e) -> bool:
    if e.name in _NO_KERNEL:                    # a view does work only if something beneath it copies
        return any(_does_work(c) for c in e.cpu_children if c.name.startswith("aten::"))
    return True


def predict_pass_time(flops: float, nbytes: float, ceil: dict, n_kernels: int) -> dict:
    """Steps 6–7: t = max(F / Pi, B / W, n_k t_k), plus the synchronisation gap a
    decode loop pays once per pass.  Returns each term, the prediction and which term binds.

    The maximum holds on an accelerator because launches are asynchronous: the host
    queues kernels while earlier ones run (step 7).  On a CPU there is no separate
    device — the same cores issue each operation and then do its work — so nothing
    overlaps and the overhead adds:  t = n_k t_k + max(F / Pi, B / W)."""
    terms = dict(compute=flops / ceil["peak_flops_per_s"], bandwidth=nbytes / ceil["bandwidth_bytes_per_s"],
                 overhead=n_kernels * ceil["t_kernel_s"])
    sync = ceil.get("sync_gap_s", 0.0)
    if ceil.get("device") == "cpu":
        work = max(terms["compute"], terms["bandwidth"])
        bound = "compute" if terms["compute"] >= terms["bandwidth"] else "bandwidth"
        if terms["overhead"] > work:
            bound = "overhead"
        return dict(**terms, sync=sync, time=terms["overhead"] + work + sync, bound=bound + "+ovh")
    bound = max(terms, key=terms.get)
    return dict(**terms, sync=sync, time=terms[bound] + sync, bound=bound)


# ------------------------------------------------------------- planning
def memory_budget(cfg, usable_bytes: float, workspace_bytes: float, b_w: int, b_kv: int,
                  s_req: int | None = None, block_size: int = 16) -> dict:
    """Steps 9–10 (and 13's block count): M_cache = usable - N b_w - workspace;
    m_token = 2 L g d_h b_kv; tokens that fit; blocks of block_size positions;
    and, given a request length s_req, how many such requests fit exactly (n_max)
    and in whole blocks (paged)."""
    t = model_terms(cfg)
    weights = t["N"] * b_w
    budget = usable_bytes - weights - workspace_bytes
    m_token = t["kv_numbers"] * b_kv
    out = dict(weights_bytes=weights, cache_budget_bytes=budget, m_token=m_token,
               tokens=int(budget // m_token), block_bytes=block_size * m_token,
               n_blocks=int(budget // (block_size * m_token)))
    if s_req:
        out.update(m_request=s_req * m_token, n_max_exact=int(budget // (s_req * m_token)),
                   n_max_paged=out["n_blocks"] // math.ceil(s_req / block_size),
                   n_max_full_context=int(budget // (cfg.context * m_token)))
    return out


def decode_intensity(cfg, B: int, S: int, b_w: int, b_kv: int) -> float:
    """Step 17: I(B, S) = B (F_lin + F_head + a S) / (N b_w + B S m_token)."""
    t = model_terms(cfg)
    return B * (t["F_lin"] + t["F_head"] + t["a"] * S) / (t["N"] * b_w + B * S * t["kv_numbers"] * b_kv)


def batch_for_ridge(cfg, S: int, ridge: float, b_w: int, b_kv: int, weights_only: bool = False) -> float | None:
    """Step 17: B*(S) = I* N b_w / ((F_lin + F_head + a S) - I* S m_token), or None
    when the ceiling I_inf = (F_lin + F_head + a S) / (S m_token) is below the ridge."""
    t = model_terms(cfg)
    if weights_only:                                   # the simpler rule: weights' bytes and FLOPs only
        return ridge * t["N"] * b_w / (t["F_lin"] + t["F_head"])
    f = t["F_lin"] + t["F_head"] + t["a"] * S
    denom = f - ridge * S * t["kv_numbers"] * b_kv
    return None if denom <= 0 else ridge * t["N"] * b_w / denom


def crossover_length(cfg, ridge: float, b_w: int, b_kv: int) -> int | None:
    """Step 8: P* = the shortest prompt whose prefill intensity F(P)/B(P) reaches
    the ridge; below it a lone prefill is bandwidth-bound.  None if no prompt
    within the context gets there."""
    for P in range(1, cfg.context + 1):
        if pass_flops(cfg, [(P, 0)]) / pass_bytes(cfg, [(P, 0)], b_w, b_kv) >= ridge:
            return P
    return None


def load_ceilings(path: str) -> dict:
    """Infrastructure: Stage 1's ceilings.json, with the precision the Mac runs (fp32)."""
    with open(path) as f:
        c = json.load(f)
    b = 2 if c.get("dtype") in ("float16", "bfloat16") else 4
    c.update(name=f"{c['device']} (measured {c.get('date', '')})", b_w=b, b_kv=b)
    return c


# ------------------------------------------------------------- the report
def report(cfg, machines: list[dict], P: int = 128, S_mid: int = 160) -> None:
    t = model_terms(cfg)
    print(f"s110m-shaped model: N = {t['N']:,}  F_lin = {t['F_lin']:,}  F_head = {t['F_head']:,}  a = {t['a']:,}  "
          f"KV numbers/token = {t['kv_numbers']:,}")
    Fp = pass_flops(cfg, [(P, 0)])
    print(f"R's prefill, P = {P}: F = {Fp:,} FLOPs (step 4)")
    for mc in machines:
        b_w, b_kv = mc["b_w"], mc["b_kv"]
        ridge = mc["peak_flops_per_s"] / mc["bandwidth_bytes_per_s"]
        nk = mc.get("n_kernels", H100_KERNELS_FUSED if mc is H100 else 890)
        print(f"\n== {mc['name']}: Pi {mc['peak_flops_per_s'] / 1e12:.3g} TFLOP/s, W {mc['bandwidth_bytes_per_s'] / 1e9:.4g} GB/s, "
              f"ridge {ridge:.2f} FLOP/byte, t_k {mc['t_kernel_s'] * 1e6:.2f} us x n_k {nk}")
        Bp = pass_bytes(cfg, [(P, 0)], b_w, b_kv)
        pr = predict_pass_time(Fp, Bp, mc, nk)
        print(f"  prefill: B = {Bp:,} bytes, I = {Fp / Bp:.1f}; compute {pr['compute'] * 1e3:.3f} ms, bandwidth "
              f"{pr['bandwidth'] * 1e3:.3f} ms, overhead {pr['overhead'] * 1e3:.2f} ms -> {pr['time'] * 1e3:.3f} ms ({pr['bound']})")
        ps = crossover_length(cfg, ridge, b_w, b_kv)
        print(f"  crossover length P* = {ps if ps else f'> {cfg.context}'} tokens exact; I* b_w / 2 = {ridge * b_w / 2:.0f} (step 8)")
        Fd, Bd = pass_flops(cfg, [(1, S_mid - 1)]), pass_bytes(cfg, [(1, S_mid - 1)], b_w, b_kv)
        pd = predict_pass_time(Fd, Bd, mc, nk)
        print(f"  decode at S = {S_mid}: F = {Fd:,}, B = {Bd:,}, I = {Fd / Bd:.2f}; compute {pd['compute'] * 1e3:.4f} ms, "
              f"bandwidth {pd['bandwidth'] * 1e3:.3f} ms, overhead {pd['overhead'] * 1e3:.2f} ms -> {pd['time'] * 1e3:.3f} ms "
              f"({pd['bound']}), {1 / pd['time']:,.0f} tokens/s at batch 1 (step 14)")
        row = "  ".join(f"B={B}: {decode_intensity(cfg, B, S_mid, b_w, b_kv):.2f}" for B in (1, 8, 64, 256, 1024))
        i_inf = (t["F_lin"] + t["F_head"] + t["a"] * S_mid) / (S_mid * t["kv_numbers"] * b_kv)
        bs = batch_for_ridge(cfg, S_mid, ridge, b_w, b_kv)
        print(f"  I(B, {S_mid}): {row};  I_inf = {i_inf:.1f}; B* = {'none: never compute-bound' if bs is None else f'{bs:.0f}'}; "
              f"weights only {batch_for_ridge(cfg, S_mid, ridge, b_w, b_kv, weights_only=True):.1f} (step 17)")
        mb = memory_budget(cfg, mc["usable_bytes"], 1e9, b_w, b_kv, s_req=P + 63)
        print(f"  memory: weights {mb['weights_bytes'] / 1e9:.3f} GB, cache budget {mb['cache_budget_bytes'] / 1e9:.2f} GB, "
              f"m_token {mb['m_token']:,} B, {mb['n_blocks']:,} blocks; R-sized requests: exact {mb['n_max_exact']:,}, "
              f"paged {mb['n_max_paged']:,}, full-context reservation {mb['n_max_full_context']:,} (steps 9–13)")


def _count_decode_kernels(cfg) -> int:
    """Infrastructure: n_k of one batch-1 decode pass of serve/forward.py at this
    configuration (random weights, on the CPU: the count does not depend on either)."""
    import torch
    from model import MiniGPT
    from serve.forward import forward_step
    from serve.paged_cache import PagedKVCache
    torch.manual_seed(0)
    m = MiniGPT(cfg).eval()
    c = PagedKVCache(cfg, 12)
    c.append_slots(0, 159)
    return count_kernels(lambda: forward_step(m, c, [(0, [1])]))


def main() -> None:
    from model import CONFIGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--ceilings", default=None, help="Stage 1's ceilings.json: adds a column for the measured device")
    ap.add_argument("--config", default="s110m")
    ap.add_argument("--n-kernels", type=int, default=None,
                    help="n_k for the measured column (default: count_kernels on the build's decode pass)")
    a = ap.parse_args()
    machines = [MAC_ESTIMATE, H100]
    if a.ceilings:
        c = load_ceilings(a.ceilings)
        c.setdefault("usable_bytes", c.get("usable_bytes") or MAC_ESTIMATE["usable_bytes"])
        c["n_kernels"] = a.n_kernels or _count_decode_kernels(CONFIGS[a.config])
        machines.insert(1, c)
    report(CONFIGS[a.config], machines)


if __name__ == "__main__":
    main()
