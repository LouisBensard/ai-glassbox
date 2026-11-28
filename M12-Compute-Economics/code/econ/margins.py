"""minigpt/econ/margins.py — M12 Stage 4: revenue, margins and the revenue requirement
(chapter steps 28-30, 32, 37-39).

  run_rate             method A (13 x 28 days + 12 x subscriptions), method B (12 x 4 weeks), peak week, net   step 28
  gross_margins        reported, serving (free tier and channel fees in), all compute                          step 29
  subscriber_margin    1 - tasks x tokens per task x cost per token / price                                    step 30
  revenue_requirement  a capex cohort's annual cost, grossed up for owners' margin and labs' compute share     step 32
  cahn_rule            2 x 2 x the chip vendor's annualised data-center revenue                                step 32
  agent_task_cost      I(n) = n c0 + g n(n-1)/2; fresh, cached and output tokens priced                       step 37
  flat_plan_margin     a flat plan's margin over user segments; the heaviest segment's share of cost          step 38
  metered_margin       mu / (1 + mu), whatever the usage                                                       step 39
  capped_revenue       plan + max(0, cost - allowance) x (1 + mu)                                              step 39

  python econ/margins.py
  python econ/margins.py --c0 <tokens> --g <tokens per call> --n <calls> --o <output per call>   # your own task
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root
from econ.hour import capital_recovery_factor  # noqa: E402
from econ.inputs import load_inputs  # noqa: E402

DAYS_PER_MONTH = 365.25 / 12


def run_rate(c28: float, s_month: float, peak_uplift: float = 0.0, marketplace_share: float = 0.0,
             marketplace_fee: float = 0.0) -> dict:
    """Step 28.  The same four weeks annualised three ways, and method A net of the channel."""
    a = 13 * c28 + 12 * s_month
    four_weeks = c28 + s_month * 28 / DAYS_PER_MONTH
    b = 12 * four_weeks
    peak = four_weeks / 4 * (1 + peak_uplift) * 52
    return dict(method_a=a, method_b=b, gap=a / b - 1, peak_week=peak, net_a=a - marketplace_fee * marketplace_share * a)


def gross_margins(revenue: float, cost_of_revenue: float, free_tier: float, channel_fees: float, all_compute: float) -> dict:
    """Step 29.  Three margins, depending on where the line is drawn."""
    return dict(reported=1 - cost_of_revenue / revenue,
                serving=1 - (cost_of_revenue + free_tier + channel_fees) / revenue,
                all_compute=1 - all_compute / revenue)


def subscriber_margin(tasks_per_month: float, tau: float, usd_per_million: float, price: float) -> dict:
    """Step 30.  A subscriber's monthly cost to serve and the plan's margin on them."""
    cost = tasks_per_month * tau * usd_per_million / 1e6
    return dict(cost=cost, margin=1 - cost / price)


def revenue_requirement(capex: float, ai_share: float, it_share: float, r: float, life_it: float, life_fac: float,
                        rho: float, owner_margin: float, lab_compute_share: float, life_base: float = 5) -> dict:
    """Step 32.  Annual cost of one year's AI capex: its capital charge at the IT life asked
    for, plus running costs equal to rho times the charge at the base life (energy and upkeep
    do not depend on the depreciation assumption); then what owners must earn and what end
    customers must pay."""
    ai = ai_share * capex
    it, fac = it_share * ai, (1 - it_share) * ai
    charge = it * capital_recovery_factor(r, life_it) + fac * capital_recovery_factor(r, life_fac)
    running = rho * (it * capital_recovery_factor(r, life_base) + fac * capital_recovery_factor(r, life_fac))
    annual = charge + running
    owners = annual / (1 - owner_margin)
    return dict(ai_capex=ai, it=it, facility=fac, capital_charge=charge, running=running, annual_cost=annual,
                owners_must_earn=owners, end_customers_must_pay=owners / lab_compute_share)


def cahn_rule(vendor_dc_revenue_year: float) -> float:
    """Step 32.  Double for the datacenter around the chips, double again for a 50% end margin."""
    return 2 * 2 * vendor_dc_revenue_year


def agent_task_cost(c0: float, g: float, n: int, o: float, p_in: float, p_cache: float, p_out: float,
                    cached: bool = True) -> dict:
    """Step 37.  Prices are per million tokens.  Without caching every input token is fresh."""
    total_in = n * c0 + g * n * (n - 1) / 2
    fresh = c0 + (n - 1) * g if cached else total_in
    out = n * o
    usd = (fresh * p_in + (total_in - fresh) * p_cache + out * p_out) / 1e6
    return dict(input=total_in, fresh=fresh, cached=total_in - fresh, output=out, tokens=total_in + out, usd=usd)


def flat_plan_margin(price: float, segments: list[tuple[float, float, float]], chat_cost: float, session_cost: float) -> dict:
    """Step 38.  segments: (share of users, chats a month, agent sessions a month)."""
    rows = []
    for share, chats, sessions in segments:
        cost = chats * chat_cost + sessions * session_cost
        rows.append(dict(share=share, chats=chats, sessions=sessions, cost=cost, margin=1 - cost / price))
    mean = sum(r["share"] * r["cost"] for r in rows)
    heaviest = max(rows, key=lambda r: r["cost"])
    return dict(segments=rows, mean_cost=mean, margin=1 - mean / price,
                heaviest_share_of_cost=heaviest["share"] * heaviest["cost"] / mean)


def metered_margin(markup: float) -> float:
    """Step 39.  Revenue = (1 + mu) x cost, so the margin is mu / (1 + mu) for every user."""
    return markup / (1 + markup)


def capped_revenue(plan: float, allowance: float, cost: float, markup: float) -> float:
    """Step 39.  A plan that includes `allowance` of usage and bills overage at cost plus markup."""
    return plan + max(0.0, cost - allowance) * (1 + markup)


def chapter_parts5to7(doc: dict, serving: float, all_compute: float, c_per_million: float, tau_mix: dict,
                      it_share: float, rho: float) -> dict:
    """Infrastructure: steps 28-30, 32 and 37-39 at the inputs file's values.  serving,
    all_compute, c_per_million and tau_mix come from demand.py; it_share and rho from hour.py."""
    v = {k: e["value"] for k, e in doc["inputs"].items()}
    out = {}
    out["run_rate"] = run_rate(v["labk_consumption_28d"], v["labk_subscriptions_month"], v["peak_week_uplift"],
                               v["marketplace_share"], v["marketplace_fee"])
    a, an = v["anthropic_h1_2026"], v["anthropic_h1_2026_analyst"]
    out["anthropic"] = gross_margins(a["revenue"], a["cost_of_revenue"], an["free_tier_compute"], an["channel_fees"],
                                     a["compute_all_lines"])
    out["anthropic_shares"] = {k: a[k] / a["revenue"] for k in ("cost_of_revenue", "rd", "sm", "ga", "compute_all_lines")}
    out["anthropic_operating"] = a["revenue"] - (a["cost_of_revenue"] + a["rd"] + a["sm"] + a["ga"])
    m9 = v["anthropic_9m_2026"]
    out["anthropic_9m"] = 1 - m9["cost_of_revenue"] / m9["revenue"]
    out["anthropic_q3_revenue"] = m9["revenue"] - a["revenue"]
    R = v["labk_revenue"]
    free = v["free_tier_share_of_serving"] * serving
    channel = v["marketplace_share"] * v["marketplace_fee"] * R
    out["labk_lines"] = dict(free=free, paid=serving - free, channel=channel, all_compute=all_compute)
    out["labk"] = gross_margins(R, serving - free, free, channel, all_compute)
    tasks = v["labk_tasks_per_user_2026"] / 12
    per = tau_mix["per_task"]
    out["task_cost"] = {k: t * c_per_million / 1e6 for k, t in per.items()} | {"blend": tau_mix["blend"] * c_per_million / 1e6}
    out["subscriber"] = dict(blend=subscriber_margin(tasks, tau_mix["blend"], c_per_million, v["subscriber_price"]),
                             agentic=subscriber_margin(tasks, per["agentic or reasoning"], c_per_million, v["subscriber_price"]),
                             heavy=subscriber_margin(400, per["agentic or reasoning"], c_per_million, v["subscriber_price"]))
    req = {L: revenue_requirement(v["capex_2026"], v["ai_share_of_capex"], it_share, v["cost_of_capital_hyperscaler"], L,
                                  v["life_facility_years"], rho, v["owner_margin"], v["lab_compute_share"])
           for L in (6, 5, 3)}
    out["requirement"] = req
    out["requirement_ai_share"] = {s: {L: revenue_requirement(v["capex_2026"], s, it_share, v["cost_of_capital_hyperscaler"], L,
                                                             v["life_facility_years"], rho, v["owner_margin"],
                                                             v["lab_compute_share"])["end_customers_must_pay"] for L in (5, 3)}
                                   for s in (0.6, 0.9)}
    stack = 1 + v["capex_2025"] / v["capex_2026"]
    out["two_cohorts"] = {L: req[L]["end_customers_must_pay"] * stack for L in (5, 3)}
    out["cahn"] = cahn_rule(4 * v["nvidia_dc_revenue_quarter"])
    p = v["token_prices"]
    ch, rs, ag = v["task_chat"], v["task_reasoning"], v["task_agent_session"]
    chat = (ch["input"] * p["input"] + ch["output"] * p["output"]) / 1e6
    reasoning = (rs["input"] * p["input"] + rs["output"] * p["output"]) / 1e6
    sess = agent_task_cost(ag["c0"], ag["g"], ag["n"], ag["o"], p["input"], p["cache_read"], p["output"])
    unc = agent_task_cost(ag["c0"], ag["g"], ag["n"], ag["o"], p["input"], p["cache_read"], p["output"], cached=False)
    out["tasks"] = dict(chat=chat, reasoning=reasoning, session=sess, session_uncached=unc,
                        n_sweep={n: agent_task_cost(ag["c0"], ag["g"], n, ag["o"], p["input"], p["cache_read"], p["output"])
                                 for n in (10, 20, 40, 80)},
                        forty_chats=ag["n"] * chat)
    q = v["startup_q"]
    f = q["year_a_price_factor"]
    out["year_a"] = flat_plan_margin(q["plan_price"], [(1.0, q["chats_per_month"], q["agent_sessions_year_a"])],
                                     f * chat, f * sess["usd"])
    out["year_b"] = flat_plan_margin(q["plan_price"], [(1.0, q["chats_per_month"], q["agent_sessions_year_b"])],
                                     chat, sess["usd"])
    out["year_b_segments"] = flat_plan_margin(q["plan_price"], [(s, q["chats_per_month"], n) for s, n in q["segments_year_b"]],
                                              chat, sess["usd"])
    chat_tok = ch["input"] + ch["output"]
    out["tokens_per_task"] = {y: (q["chats_per_month"] * chat_tok + n * sess["tokens"]) / (q["chats_per_month"] + n)
                              for y, n in (("A", q["agent_sessions_year_a"]), ("B", q["agent_sessions_year_b"]))}
    yb = out["year_b"]["mean_cost"]
    heavy = max(out["year_b_segments"]["segments"], key=lambda r: r["cost"])["cost"]
    out["metered"] = dict(revenue=yb * (1 + q["metered_markup"]), margin=metered_margin(q["metered_markup"]))
    out["capped_heavy"] = capped_revenue(q["plan_price"], q["cap_allowance"], heavy, q["metered_markup"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", default=None)
    for k in ("c0", "g", "n", "o"):
        ap.add_argument("--" + k, type=float, default=None, help="your own agent task (step 37's symbols)")
    ap.add_argument("--price-factor", type=float, action="append", default=None,
                    help="scale the token prices; repeatable (e.g. 2, 1, 0.5)")
    a = ap.parse_args()
    doc = load_inputs(a.inputs)
    v = {k: e["value"] for k, e in doc["inputs"].items()}
    p = v["token_prices"]
    if a.c0 is not None:
        ch = v["task_chat"]
        for f in a.price_factor or [1.0]:
            t = agent_task_cost(a.c0, a.g, int(a.n), a.o, f * p["input"], f * p["cache_read"], f * p["output"])
            u = agent_task_cost(a.c0, a.g, int(a.n), a.o, f * p["input"], f * p["cache_read"], f * p["output"], cached=False)
            chat = f * (ch["input"] * p["input"] + ch["output"] * p["output"]) / 1e6
            print(f"prices x{f:g}: input {t['input']:,.0f} (fresh {t['fresh']:,.0f}, cached {t['cached']:,.0f}), output "
                  f"{t['output']:,.0f} -> ${t['usd']:.4f} cached, ${u['usd']:.4f} uncached; a one-turn chat ${chat:.4f} "
                  f"({t['usd'] / chat:,.0f}x)")
        return
    from econ.demand import chapter_part1
    from econ.hour import cost_per_sold_hour, hour_inputs, _lines
    d = chapter_part1(doc)
    h = hour_inputs(doc)
    x = _lines(h)
    it_share = x["k_it"] / (x["k_it"] + x["k_fac"])
    rho = (x["energy"] + x["other"]) / (x["cap_it"] + x["cap_fac"])
    m = chapter_parts5to7(doc, d["s26"]["usd"], d["decomposition"]["total"], d["c26"], d["tau"], it_share, rho)
    rr = m["run_rate"]
    print("== step 28: run-rates from the same four weeks")
    print(f"  A ${rr['method_a'] / 1e9:.2f}B  B ${rr['method_b'] / 1e9:.2f}B ({rr['gap']:.1%} apart)  peak week "
          f"${rr['peak_week'] / 1e9:.1f}B  A net of the channel ${rr['net_a'] / 1e9:.1f}B")
    g, l = m["anthropic"], m["labk"]
    print("== step 29: three gross margins")
    print(f"  Anthropic H1 2026: reported {g['reported']:.1%}, serving {g['serving']:.1%}, all compute {g['all_compute']:.1%}; "
          f"operating ${m['anthropic_operating'] / 1e6:,.0f}M; nine months {m['anthropic_9m']:.1%}")
    ll = m["labk_lines"]
    print(f"  Lab K: free ${ll['free'] / 1e6:,.0f}M, paid ${ll['paid'] / 1e6:,.0f}M, channel ${ll['channel'] / 1e6:,.0f}M -> "
          f"reported {l['reported']:.1%}, serving {l['serving']:.1%}, all compute {l['all_compute']:.1%}")
    s = m["subscriber"]
    print("== step 30: a $20 subscriber at 166.7 tasks a month")
    print("  task cost " + ", ".join(f"{k} ${c:.5f}" for k, c in m["task_cost"].items()))
    print(f"  blend ${s['blend']['cost']:.2f} ({s['blend']['margin']:.1%}); all agentic ${s['agentic']['cost']:.2f} "
          f"({s['agentic']['margin']:.1%}); 400 agentic ${s['heavy']['cost']:.2f}")
    print(f"== step 32: what the 2026 cohort must earn (IT share {it_share:.3f}, rho {rho:.3f})")
    for L, r in m["requirement"].items():
        print(f"  {L} y: capital ${r['capital_charge'] / 1e9:.1f}B + running ${r['running'] / 1e9:.1f}B = ${r['annual_cost'] / 1e9:.1f}B; "
              f"owners ${r['owners_must_earn'] / 1e9:.1f}B; end customers ${r['end_customers_must_pay'] / 1e9:.1f}B")
    print("  AI share " + "; ".join(f"{s_:.0%}: ${x_[5] / 1e9:.0f}B (5 y), ${x_[3] / 1e9:.0f}B (3 y)"
                                  for s_, x_ in m["requirement_ai_share"].items()))
    print(f"  two cohorts: ${m['two_cohorts'][5] / 1e9:.0f}B (5 y), ${m['two_cohorts'][3] / 1e9:.0f}B (3 y); "
          f"Cahn's rule ${m['cahn'] / 1e9:,.0f}B")
    t = m["tasks"]
    se, un = t["session"], t["session_uncached"]
    print("== step 37: tokens per task")
    print(f"  chat ${t['chat']:.3f}; reasoning ${t['reasoning']:.3f}; agent session: input {se['input']:,.0f} (fresh "
          f"{se['fresh']:,.0f}, cached {se['cached']:,.0f}), output {se['output']:,.0f} -> ${se['usd']:.3f} (uncached ${un['usd']:.2f})")
    print(f"  {se['tokens'] / 2600:,.0f}x the chat's tokens; {se['usd'] / t['chat']:.0f}x its cost cached, "
          f"{un['usd'] / t['chat']:,.0f}x uncached; forty chats ${t['forty_chats']:.2f}")
    print("  n " + "  ".join(f"{n}: {r['input']:,.0f} tokens ${r['usd']:.2f}" for n, r in t["n_sweep"].items()))
    print("== step 38: Startup Q at $40")
    print(f"  Year A ${m['year_a']['mean_cost']:.2f} ({m['year_a']['margin']:.1%}); Year B ${m['year_b']['mean_cost']:.2f} "
          f"({m['year_b']['margin']:.1%}); tokens per task {m['tokens_per_task']['A']:,.0f} -> {m['tokens_per_task']['B']:,.0f}")
    for r in m["year_b_segments"]["segments"]:
        print(f"  {r['share']:.0%} at {r['sessions']:g} sessions: ${r['cost']:.2f} ({r['margin']:.1%})")
    print(f"  the heaviest tenth: {m['year_b_segments']['heaviest_share_of_cost']:.1%} of the cost")
    print("== step 39")
    print(f"  metered at 30%: ${m['metered']['revenue']:.2f}, margin {m['metered']['margin']:.1%}; capped: the heavy user pays "
          f"${m['capped_heavy']:.2f}")


if __name__ == "__main__":
    main()
