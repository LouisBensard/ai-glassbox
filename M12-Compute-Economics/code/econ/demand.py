"""minigpt/econ/demand.py — M12 Stage 4: why so much compute (chapter steps 1-5).

  pretrain_cost             C = 6ND; GPU-hours = C / (peak x MFU x 3600); dollars; days     step 1
  rl_cost                   generation 2NT at its own MFU + learning 6NT at training MFU     step 2
  experimentation_residual  E = R&D compute - final runs; the final-run share                step 3
  tokens_per_task           output-equivalent tokens: output + w_fresh fresh + w_cached cached step 4
  serving_cost              S = users x tasks x tokens per task x cost per token              step 4
  decompose                 the four drivers' shares, ranges, GPUs held, campuses            step 5

  python econ/demand.py
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root
from econ.inputs import load_inputs  # noqa: E402
from econ.tokens import per_million  # noqa: E402

HOURS_PER_YEAR = 8760


def pretrain_cost(N: float, D: float, peak: float, mfu: float, price: float, n_gpus: int | None = None) -> dict:
    """Step 1.  FLOPs, GPU-hours and dollars of a final pretraining run; its length on n_gpus."""
    flops = 6 * N * D
    hours = flops / (peak * mfu * 3600)
    out = dict(flops=flops, gpu_hours=hours, usd=hours * price)
    if n_gpus:
        out.update(run_hours=hours / n_gpus, run_days=hours / n_gpus / 24)
    return out


def rl_cost(N: float, T: float, peak: float, mfu_gen: float, mfu_train: float, price: float) -> dict:
    """Step 2.  Rollouts generated (2NT FLOPs at generation's low MFU), then learned from
    (6NT at training MFU).  The generation's share of the hours is the point."""
    gen_f, learn_f = 2 * N * T, 6 * N * T
    gen_h, learn_h = gen_f / (peak * mfu_gen * 3600), learn_f / (peak * mfu_train * 3600)
    hours = gen_h + learn_h
    return dict(gen_flops=gen_f, learn_flops=learn_f, flops=gen_f + learn_f, gen_hours=gen_h, learn_hours=learn_h,
                gpu_hours=hours, usd=hours * price, gen_share_of_hours=gen_h / hours,
                gen_share_of_flops=gen_f / (gen_f + learn_f))


def experimentation_residual(rd: float, final_runs: float) -> dict:
    """Step 3.  Everything in R&D compute that is not a final run, and the final runs' share."""
    e = rd - final_runs
    return dict(experimentation=e, final_share=final_runs / rd, per_dollar_of_final=e / final_runs)


def tokens_per_task(mix: list[dict], w_fresh: float, w_cached: float) -> dict:
    """Step 4.  Output-equivalent tokens per task, each kind and the blend weighted by share."""
    per = {t["task"]: t["output"] + w_fresh * t["fresh_input"] + w_cached * t["cached_input"] for t in mix}
    return dict(per_task=per, blend=sum(t["share"] * per[t["task"]] for t in mix))


def serving_cost(users: float, tasks_per_user: float, tau: float, usd_per_million: float) -> dict:
    """Step 4.  S = U k tau c, with c in dollars per million output-equivalent tokens."""
    tokens = users * tasks_per_user * tau
    return dict(tokens=tokens, usd=tokens / 1e6 * usd_per_million)


def decompose(pre: float, rl: float, exp: float, serve: float, price: float, campus_gpus: int,
              ranges: dict | None = None) -> dict:
    """Step 5.  Each driver's share of the bill, the GPUs the bill holds all year and the
    campuses that is.  ranges: {driver: (low $, high $)}; a final run's range moves
    experimentation the other way (it is a residual), serving's range moves the total."""
    base = dict(pretraining=pre, rl=rl, experimentation=exp, serving=serve)
    total = sum(base.values())
    gpu_hours = total / price
    out = dict(total=total, shares={k: x / total for k, x in base.items()}, gpu_hours=gpu_hours,
               gpus_held=gpu_hours / HOURS_PER_YEAR, campuses=gpu_hours / HOURS_PER_YEAR / campus_gpus)
    if ranges:
        sr = {}
        for k, (lo, hi) in ranges.items():
            if k in ("pretraining", "rl", "experimentation"):     # inside R&D: the total is unchanged
                sr[k] = (lo / total, hi / total)
            else:                                                 # serving: the total moves with it
                rest = total - base[k]
                sr[k] = (lo / (rest + lo), hi / (rest + hi))
        out["share_ranges"] = sr
    return out


def chapter_part1(doc: dict) -> dict:
    """Infrastructure: steps 1-5 evaluated at the inputs file's values and ranges."""
    v = {k: e["value"] for k, e in doc["inputs"].items()}
    lo = lambda n: doc["inputs"][n]["low"]      # noqa: E731
    hi = lambda n: doc["inputs"][n]["high"]     # noqa: E731
    p, peak, N = v["labk_rent_per_gpu_hour"], v["gpu_peak_flops_bf16_dense"], v["labk_active_params"]
    campus = v["campus_racks"] * v["gpus_per_rack"]
    pre = pretrain_cost(N, v["labk_pretrain_tokens"], peak, v["mfu_pretrain"], p, campus)
    pre_tab = {m: pretrain_cost(N, v["labk_pretrain_tokens"], peak, m, p)["usd"] for m in (0.15, 0.25, 0.35, 0.45)}
    rl = rl_cost(N, v["labk_rl_tokens"], peak, v["mfu_generation"], v["mfu_rl_update"], p)
    rl_lo = rl_cost(N, v["labk_rl_tokens"], peak, hi("mfu_generation"), v["mfu_rl_update"], p)["usd"]
    rl_hi = rl_cost(N, v["labk_rl_tokens"], peak, lo("mfu_generation"), lo("mfu_rl_update"), p)["usd"]
    pre_lo, pre_hi = pre_tab[0.45], pre_tab[0.15]
    final = pre["usd"] + rl["usd"]
    exp = experimentation_residual(v["labk_rd_compute"], final)
    final_lo, final_hi = pre["usd"] + rl_lo, pre_hi + rl_hi
    tau = tokens_per_task(v["labk_task_mix_2026"], v["weight_fresh_input"], v["weight_cached_input"])
    c26 = per_million(p, v["serve_utilisation"], v["serve_tokens_per_s_per_gpu"])
    s26 = serving_cost(v["labk_weekly_users_2026"], v["labk_tasks_per_user_2026"], tau["blend"], c26)
    c25 = c26 / v["labk_cost_factor_2026_vs_2025"]
    s25 = serving_cost(v["labk_weekly_users_2025"], v["labk_tasks_per_user_2025"], v["labk_tokens_per_task_2025"], c25)
    s_lo = serving_cost(v["labk_weekly_users_2026"], v["labk_tasks_per_user_2026"], tau["blend"],
                        per_million(p, v["serve_utilisation"], hi("serve_tokens_per_s_per_gpu")))["usd"]
    s_hi = serving_cost(v["labk_weekly_users_2026"], v["labk_tasks_per_user_2026"], tau["blend"],
                        per_million(p, v["serve_utilisation"], lo("serve_tokens_per_s_per_gpu")))["usd"]
    d = decompose(pre["usd"], rl["usd"], exp["experimentation"], s26["usd"], p, campus,
                  ranges=dict(pretraining=(pre_lo, pre_hi), rl=(rl_lo, rl_hi),
                              experimentation=(v["labk_rd_compute"] - final_hi, v["labk_rd_compute"] - final_lo),
                              serving=(s_lo, s_hi)))
    split = pre["usd"] / final                     # three buckets: experiments split in proportion to final runs
    three = dict(pretraining=pre["usd"] + split * exp["experimentation"],
                 rl=rl["usd"] + (1 - split) * exp["experimentation"])
    return dict(pre=pre, pre_table=pre_tab, rl=rl, rl_range=(rl_lo, rl_hi), final=final, final_range=(final_lo, final_hi),
                exp=exp, tau=tau, c26=c26, s26=s26, c25=c25, s25=s25, s_range=(s_lo, s_hi), decomposition=d,
                pre_share_of_final=split, three_buckets=three)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", default=None)
    a = ap.parse_args()
    x = chapter_part1(load_inputs(a.inputs))
    pre, rl, exp, d = x["pre"], x["rl"], x["exp"], x["decomposition"]
    print("== step 1: the final pretraining run")
    print(f"  C = {pre['flops']:.3g} FLOPs; {pre['gpu_hours']:.4e} GPU-hours; ${pre['usd'] / 1e6:,.1f}M; "
          f"{pre['run_hours']:,.0f} h = {pre['run_days']:.1f} days on Campus C")
    print("  MFU " + "  ".join(f"{m}: ${u / 1e6:,.1f}M" for m, u in x["pre_table"].items()))
    print("== step 2: the final reinforcement-learning run")
    print(f"  generate {rl['gen_flops']:.3g} FLOPs, {rl['gen_hours']:.4e} h; learn {rl['learn_flops']:.3g}, {rl['learn_hours']:.4e} h; "
          f"total {rl['gpu_hours']:.4e} h = ${rl['usd'] / 1e6:,.1f}M ({rl['usd'] / pre['usd']:.2f}x pretraining)")
    print(f"  generation: {rl['gen_share_of_flops']:.0%} of the FLOPs, {rl['gen_share_of_hours']:.1%} of the hours; "
          f"range ${x['rl_range'][0] / 1e6:,.1f}M - ${x['rl_range'][1] / 1e6:,.1f}M")
    print("== step 3: experimentation")
    print(f"  final runs ${x['final'] / 1e6:,.1f}M; E = ${exp['experimentation'] / 1e6:,.1f}M; final share {exp['final_share']:.2%}; "
          f"${exp['per_dollar_of_final']:.2f} of experiments per $1 of final runs")
    print("== step 4: serving")
    print(f"  c = ${x['c26']:.4f} per million; tau: " + ", ".join(f"{k} {t:,.0f}" for k, t in x["tau"]["per_task"].items())
          + f", blend {x['tau']['blend']:,.0f}")
    print(f"  2026: {x['s26']['tokens']:.3g} tokens -> ${x['s26']['usd'] / 1e6:,.1f}M;  2025: {x['s25']['tokens']:.4g} tokens at "
          f"${x['c25']:.4f} -> ${x['s25']['usd'] / 1e6:,.1f}M;  ratio {x['s26']['usd'] / x['s25']['usd']:.2f}")
    print(f"  throughput range: ${x['s_range'][1] / 1e6:,.1f}M (800 tok/s) to ${x['s_range'][0] / 1e6:,.1f}M (1,800)")
    print("== step 5: the decomposition")
    for k, s in d["shares"].items():
        lo, hi = d["share_ranges"][k]
        print(f"  {k:16s} {s:6.1%}   range {lo:5.1%} - {hi:5.1%}")
    print(f"  total ${d['total'] / 1e6:,.1f}M = {d['gpu_hours']:.4g} GPU-hours = {d['gpus_held']:,.0f} GPUs held all year "
          f"= {d['campuses']:.1f} Campus Cs")
    t = x["three_buckets"]
    print(f"  three buckets ({x['pre_share_of_final']:.1%} / {1 - x['pre_share_of_final']:.1%}): pretraining ${t['pretraining'] / 1e6:,.1f}M "
          f"({t['pretraining'] / d['total']:.1%}), RL ${t['rl'] / 1e6:,.1f}M ({t['rl'] / d['total']:.1%}), serving {d['shares']['serving']:.1%}")


if __name__ == "__main__":
    main()
