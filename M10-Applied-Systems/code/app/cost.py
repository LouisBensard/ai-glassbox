"""app/cost.py — M10 Stage 12: what each design costs and how long it takes (chapter steps 2, 3, 17, 35,
37, 39, 43), from dated prices in app/prices.json and from the runs' own token counts.

  call_cost()            dollars for one call: input, output, cache reads and writes, the long-prompt tier
  architecture_costs()   step 2's table: every design's prompt, $ per question and per month; C* and V*
  measured_inputs()      step 2's inputs measured on a run: I, Q, s, O, P, the corpus and its slices
  latency_budget()       step 3's design latencies and step 37's p95 budget (declared or measured)
  scoring_flops()        step 17's FLOPs per question for each scorer
  cache_costs()          step 35's layout table: hit, miss, blended, P(miss)
  routing_blend()        step 39's blended cost when a fraction goes to a larger model
  log_usage()            step 39: one call's usage fields priced from prices.json, appended to a log
  reconcile()            the success criterion's cost check: recorded = repriced = predicted
  build_vs_buy()         step 43's table, per layer
  export_m12()           the measured per-request cost, as a JSON file M12's exercise 4 reads

Usage (from the repo root):
  python -m app.cost tables                               # steps 2, 3, 17, 35, 37, 39, 43 on declared values
  python -m app.cost measured --private app/private --corpus app_out --run app/private/runs/full \\
      --chunks app_out/chunks_record.jsonl [--agent app/private/runs/agent] --export app_out/cost_m12.json
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import statistics as st

PRICES_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prices.json")
M = 1e-6                     # prices are per million tokens
V_R = 40_000                 # R's volume, questions a month (declared, chapter §1)
MINUTES_PER_MONTH = 43_200   # 30 days


def load_prices(path: str = PRICES_PATH) -> dict:
    return json.load(open(path, encoding="utf-8"))


def _tier(prices: dict, model: str, prompt_tokens: int) -> dict:
    p = prices["models"][model]
    lc = p.get("long_context")
    return lc if lc and prompt_tokens > lc["above_prompt_tokens"] else p


def call_cost(prices: dict, model: str, input_tokens: int, output_tokens: int, cache_read: int = 0,
              cache_write: int = 0, *, ttl: str = "5m", batch: bool = False) -> float:
    """One call (step 2). input_tokens is the uncached part, as the API's usage field reports it.
    Past the price step the whole request is billed at the higher tier. The batch interface halves
    input and output (step 39)."""
    t = _tier(prices, model, input_tokens + cache_read + cache_write)
    d = prices["batch_discount"] if batch else 1.0
    return (input_tokens * t["input"] * d + output_tokens * t["output"] * d + cache_read * t["cache_read"]
            + cache_write * t[f"cache_write_{ttl}"]) * M


# ----------------------------------------------------------------- step 2
def architecture_costs(prices: dict, *, I: float = 150, Q: float = 20, O: float = 40, s: float = 350, k: int = 5,
                       V: int = V_R, n_records: int = 9_800, slice_12m: int = 312, slice_ytd: int = 272,
                       c0: float = 600, delta: float = 1_800, K: int = 3, O_agent: float = 50, m: int = 20,
                       P_retrieve: float | None = None, calls: float = 1.0, s_record: float | None = None,
                       agent_tokens: tuple[float, float] | None = None, model: str = "claude-haiku-5-5") -> dict:
    """Step 2's ledger of designs. Measured values can replace the declared ones: P_retrieve and calls (a
    run's mean prompt and calls per question, retries included), s_record (a whole record's tokens, for
    stuffing; a chunk can be shorter) and agent_tokens (an agent run's mean input and output per question)."""
    s_rec = s_record if s_record is not None else s
    p = prices["models"][model]
    win, step = p["window_tokens"], p["long_context"]["above_prompt_tokens"]
    cc = lambda P, Oo: call_cost(prices, model, round(P), round(Oo))          # noqa: E731
    P_ret = P_retrieve if P_retrieve is not None else I + Q + k * s
    c_ret = calls * cc(P_ret, O)
    sv = prices["search_service"]
    c_search = (Q * sv["embed"] + m * (Q + s) * sv["rerank"]) * M
    rows = [dict(design="closed-book", prompt=I + Q, per_q=cc(I + Q, O)),
            dict(design="retrieval, local search models", prompt=P_ret, per_q=c_ret),
            dict(design="retrieval, bought search models", prompt=P_ret, per_q=c_ret + c_search,
                 note=f"+{m * (Q + s) + Q:,.0f} tokens to the search provider")]

    def stuff(n, cached):
        C = n * s_rec
        P = I + C + Q
        if P > win:
            return None, P
        if not cached:
            return cc(P, O), P
        t = _tier(prices, model, P)
        return ((I + C) * t["cache_read"] + Q * t["input"] + O * t["output"]) * M, P

    for label, n, cached in (("stuff the newest year to date, cached", slice_ytd, True),
                             ("stuff the last 12 months, cached", slice_12m, True),
                             ("stuff the last 12 months, uncached", slice_12m, False)):
        c, P = stuff(n, cached)
        rows.append(dict(design=label, prompt=P, per_q=c, note="over the price step: whole request at the higher tier"
                         if P > step else ""))
    T_in, T_out = agent_tokens if agent_tokens else (K * c0 + delta * K * (K - 1) / 2, K * O_agent)
    rows.insert(4, dict(design="agent, measured" if agent_tokens else f"agent, {K} calls", prompt=T_in, per_q=cc(T_in, T_out),
                        note=f"{T_in:,.0f} over all calls"))
    hw = prices["hardware"]
    fixed = hw["rented_h100_per_hour"] * hw["hours_per_month"]
    rows.append(dict(design="fine-tuned, self-hosted on one H100", prompt=I + Q, per_q=fixed / V, fixed_month=fixed))
    c, P = stuff(n_records, False)
    rows.append(dict(design="stuff the whole corpus", prompt=P, per_q=c, note="over the window: impossible" if c is None else ""))
    for r in rows:
        r["per_month"] = r.get("fixed_month", r["per_q"] * V if r["per_q"] is not None else None)
        r["vs_retrieval"] = r["per_q"] / c_ret if r["per_q"] is not None else None
    C_star = (c_ret - (I * p["cache_read"] + Q * p["input"] + O * p["output"]) * M) / (p["cache_read"] * M)
    return dict(rows=rows, C_star=C_star, V_star=fixed / c_ret, c_retrieve=c_ret, corpus_tokens=n_records * s_rec,
                window=win, price_step=step)


def measured_inputs(run_dir: str, corpus_dir: str, chunks_path: str, private: str) -> dict:
    """Step 2's inputs measured. The API's usage gives P and O exactly; the run also stores each prompt's
    character-based estimate, so their ratio calibrates characters-per-token for this corpus and model,
    and I, Q, s and the corpus size are measured in characters and converted with it."""
    from app.chunk import load as load_chunks                                 # noqa: PLC0415
    from app.context import BRIEF, RHO                                        # noqa: PLC0415
    from app.corpus import load_corpus                                        # noqa: PLC0415
    from app.items import load_all                                            # noqa: PLC0415
    from app.run import load_run                                              # noqa: PLC0415
    man, recs = load_run(run_dir)
    gen = [r for r in recs if r.get("usage") and not r.get("routed") and not r["abstained"]]
    calls = [1 + r["retried"] for r in gen]
    tin = sum(r["usage"].get("input_tokens", 0) for r in gen)
    tout = sum(r["usage"].get("output_tokens", 0) for r in gen)
    est = sum(r["est_prompt_tokens"] * c for r, c in zip(gen, calls))
    cal = tin / est if est else 1.0
    tok = lambda chars: chars / RHO * cal                                    # noqa: E731
    rows, _ = load_corpus(corpus_dir)
    chunks = load_chunks(chunks_path)
    qs = [len(i.question) for i in load_all(private)]
    dates = sorted(r["date"] for r in rows)
    newest = dt.date.fromisoformat(dates[-1])
    year_ago = (newest - dt.timedelta(days=365)).isoformat()
    return dict(I=tok(len(BRIEF)), Q=tok(st.mean(qs)), s=tok(st.mean(len(c["text"]) for c in chunks)), k=man["config"]["k"],
                O=tout / max(1, sum(calls)), P_retrieve=tin / max(1, sum(calls)), calls=sum(calls) / max(1, len(gen)),
                n_records=len(rows), corpus_tokens=tok(sum(len(r["text"]) for r in rows)),
                slice_12m=sum(d > year_ago for d in dates), slice_ytd=sum(d.startswith(str(newest.year)) for d in dates),
                n_chunks=len(chunks), d=man.get("d", 384),
                chars_per_token=RHO / cal, calibration=cal, estimated=bool(man["usage"].get("estimated")), newest=dates[-1])


def arch_inputs(mi: dict, agent_dir: str | None = None) -> dict:
    """measured_inputs() in architecture_costs()'s terms, with the agent run's mean tokens if one is given."""
    kw = dict(I=mi["I"], Q=mi["Q"], O=mi["O"], s=mi["s"], k=mi["k"], n_records=mi["n_records"], slice_12m=mi["slice_12m"],
              slice_ytd=mi["slice_ytd"], P_retrieve=mi["P_retrieve"], calls=mi["calls"],
              s_record=mi["corpus_tokens"] / max(1, mi["n_records"]))
    if agent_dir and os.path.exists(os.path.join(agent_dir, "outputs.jsonl")):
        from app.run import load_run                                          # noqa: PLC0415
        _, recs = load_run(agent_dir)
        kw["agent_tokens"] = (st.mean(r["usage"].get("input_tokens", 0) for r in recs),
                              st.mean(r["usage"].get("output_tokens", 0) for r in recs))
    return kw


# ----------------------------------------------------------------- step 3, step 37
DECLARED_COMPONENTS = {"embed": (5, 12), "lexical": (3, 8), "dense": (1, 3), "fuse": (0.1, 0.2), "rerank": (326, 450),
                       "assemble": (1, 2), "ttft": (700, 1500), "decode": (273, 400), "check": (1, 2)}
GENERATION = ("ttft", "decode", "generate")


def t_gen(ttft: float = 0.7, O: int = 40, tpot: float = 0.007) -> float:
    return ttft + (O - 1) * tpot


def t_rerank(N_rr: float = 22e6, m: int = 20, Q: int = 20, s: int = 350, rate: float = 1e12) -> float:
    return 2 * N_rr * m * (Q + s) / rate


def latency_budget(components: dict | None = None, *, budget_ms: float = 3000, ttft: float = 0.7, tpot: float = 0.007,
                   O: int = 40, rate: float = 1e12, N_llm_rr: float = 0.6e9, K: int = 3, O_agent: int = 50,
                   tool_ms: float = 10) -> dict:
    """Step 3: each design's end-to-end time from declared rates. Step 37: the per-component median and
    p95, summed in sequence (a safe, pessimistic p95 bound), the parallel group (keyword search beside
    embed + vector search), the perceived wait with streaming, and the margin against the budget.
    components: {name: (median_ms, p95_ms)}, declared by default or measured from a run."""
    gen = t_gen(ttft, O, tpot) * 1e3
    rr = t_rerank(rate=rate) * 1e3
    search = DECLARED_COMPONENTS["embed"][0] + DECLARED_COMPONENTS["lexical"][0] + DECLARED_COMPONENTS["dense"][0]
    designs = [dict(design="retrieval, end to end", ms=search + rr + gen),
               dict(design="closed-book", ms=gen),
               dict(design="retrieval without the reranker", ms=search + gen),
               dict(design="retrieval with a 0.6B decoder reranker", ms=search + t_rerank(N_llm_rr, rate=rate) * 1e3 + gen),
               dict(design=f"agent, {K} calls", ms=K * t_gen(ttft, O_agent, tpot) * 1e3 + (K - 1) * tool_ms)]
    comp = dict(components or DECLARED_COMPONENTS)
    seq50, seq95 = sum(v[0] for v in comp.values()), sum(v[1] for v in comp.values())
    par = {k: comp[k][0] for k in ("embed", "lexical", "dense") if k in comp}
    in_seq = sum(par.values())
    in_par = max(par.get("lexical", 0), par.get("embed", 0) + par.get("dense", 0))
    before = sum(v[0] for k, v in comp.items() if k not in GENERATION and k != "check")
    gen95 = comp["ttft"][1] if "ttft" in comp else comp.get("generate", (0, 0))[1]
    return dict(designs=designs, components=comp, median_total=seq50, p95_bound=seq95, budget=budget_ms,
                margin=budget_ms - seq95, fits=seq95 <= budget_ms, search_in_sequence=in_seq, search_in_parallel=in_par,
                before_generation=before, perceived=before + comp["ttft"][0] if "ttft" in comp else None,
                generation_share_p95=gen95 / seq95 if seq95 else None)


# ----------------------------------------------------------------- step 17
def scoring_flops(*, N_enc: float = 33.4e6, N_rr: float = 22.7e6, N_llm: float = 0.6e9, Q: int = 20, s: int = 350,
                  N_c: int = 9_800, d: int = 384, m: int = 20, rate: float = 1e12) -> list[dict]:
    """FLOPs per question at R's scale: 2N per token (M2's refresher), plus the dot products."""
    pair = 2 * N_rr * (Q + s)
    rows = [dict(scorer="BM25", flops=None, note="postings of q's terms: negligible"),
            dict(scorer="bi-encoder", flops=2 * N_enc * Q + 2 * N_c * d, note="embed q, then N_c dot products"),
            dict(scorer="late interaction", flops=None, note="in between: depends on the per-token vector length"),
            dict(scorer=f"cross-encoder, {m} candidates", flops=m * pair, note=f"{m} passes over {Q + s} tokens"),
            dict(scorer="cross-encoder, every chunk", flops=N_c * pair, note=f"{N_c:,} passes"),
            dict(scorer=f"decoder reranker ({N_llm / 1e9:.1f}B), {m} candidates", flops=m * 2 * N_llm * (Q + s), note="")]
    for r in rows:
        r["seconds"] = r["flops"] / rate if r["flops"] else None
    return rows


# ----------------------------------------------------------------- step 35
def cache_costs(prices: dict, *, I: int = 150, examples: int = 3_000, k: int = 5, s_tag: int = 360, Q: int = 20,
                O: int = 40, V: int = V_R, tau_min: float = 5, ttl: str = "5m", model: str = "claude-haiku-5-5") -> dict:
    """Step 35: the fixed prefix F = brief + examples, cacheable only if F >= the model's minimum; the
    varying part P_var = chunks + question; P(miss) = exp(-λτ) for evenly spread traffic."""
    p = prices["models"][model]
    F, P_var = I + examples, k * s_tag + Q
    lam = V / MINUTES_PER_MONTH
    miss = math.exp(-lam * tau_min)
    base = call_cost(prices, model, I + P_var, O)
    no_hits = call_cost(prices, model, F + P_var, O)
    hit = call_cost(prices, model, P_var, O, cache_read=F)
    mis = call_cost(prices, model, P_var, O, cache_write=F, ttl=ttl)
    blend = (1 - miss) * hit + miss * mis
    return dict(F=F, P_var=P_var, cacheable=F >= p["min_cacheable_prefix"], brief_cacheable=I >= p["min_cacheable_prefix"],
                lam=lam, p_miss=miss, misses_per_month=miss * V,
                rows=[dict(layout="no examples (as built)", per_q=base, per_month=base * V),
                      dict(layout="examples, varying text before them (no hits)", per_q=no_hits, per_month=no_hits * V),
                      dict(layout="examples first, hit", per_q=hit, per_month=None),
                      dict(layout="examples first, miss", per_q=mis, per_month=None),
                      dict(layout="examples first, blended", per_q=blend, per_month=blend * V)],
                examples_cost_month_cached=(blend - base) * V, examples_cost_month_uncached=(no_hits - base) * V)


# ----------------------------------------------------------------- step 39
def routing_blend(c_small: float, c_large: float, f: float) -> float:
    return (1 - f) * c_small + f * c_large


def log_usage(usage: dict, *, model: str, prices: dict, path: str | None = None, **extra) -> dict:
    """One call's token counts, from the API's usage fields, priced from prices.json. With path, the row
    is appended to a JSON-lines log: what every question cost, so the bill is never the first sign."""
    row = dict(when=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), model=model,
               input_tokens=int(usage.get("input_tokens", 0)), output_tokens=int(usage.get("output_tokens", 0)),
               cache_read_input_tokens=int(usage.get("cache_read_input_tokens", 0)),
               cache_creation_input_tokens=int(usage.get("cache_creation_input_tokens", 0)),
               estimated=bool(usage.get("estimated")), **extra)
    row["dollars"] = call_cost(prices, model, row["input_tokens"], row["output_tokens"], row["cache_read_input_tokens"],
                               row["cache_creation_input_tokens"])
    if path:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
    return row


def reconcile(run_dir: str, prices: dict, model: str | None = None) -> dict:
    """Three totals that must agree: the dollars recorded at call time (M8's wrapper, from the API's usage
    fields), the same usage repriced from prices.json (log_usage), and the cost model's prediction,
    calls × (P̄·c_in + Ō·c_out) from the run's mean token counts. Disagreement means a price table is
    wrong, a call (a retry) was not counted, or a prompt crossed the price step."""
    from app.run import load_run                                              # noqa: PLC0415
    man, recs = load_run(run_dir)
    model = model or (man["generator"] if man["generator"] in prices["models"] else "claude-haiku-5-5")
    gen = [r for r in recs if r.get("usage")]
    n_calls = sum(1 + r["retried"] for r in gen)
    recorded = sum(r["cost"] for r in recs)
    repriced = sum(log_usage(r["usage"], model=model, prices=prices)["dollars"] for r in gen)
    p = prices["models"][model]
    P = sum(r["usage"].get("input_tokens", 0) for r in gen) / max(1, n_calls)
    O = sum(r["usage"].get("output_tokens", 0) for r in gen) / max(1, n_calls)
    predicted = n_calls * (P * p["input"] + O * p["output"]) * M
    tol = 1e-9 + 1e-9 * max(recorded, repriced, predicted)
    return dict(run=man["config"]["name"], model=model, n_items=len(recs), n_calls=n_calls, P_mean=P, O_mean=O,
                recorded=recorded, repriced=repriced, predicted=predicted, per_question=recorded / max(1, len(recs)),
                equal=abs(recorded - repriced) <= tol and abs(repriced - predicted) <= tol,
                estimated=bool(man["usage"].get("estimated")))


# ----------------------------------------------------------------- step 43
def build_vs_buy(prices: dict, *, V: int = V_R, corpus_tokens: float = 3.43e6, Q: float = 20, s: float = 350, m: int = 20,
                 n_vectors: int = 9_800, d: int = 384, gen_per_q: float = 0.000217, rerank_ms: float | None = None,
                 V_star: float | None = None) -> dict:
    """Per layer: build = one-off / months + per-question + upkeep; buy = per-question + fees (step 43)."""
    sv, hw, w = prices["search_service"], prices["hardware"], prices["people"]["engineering_hour"]["value"]
    self_host = hw["rented_h100_per_hour"] * hw["hours_per_month"]
    gen_buy = gen_per_q * V
    emb_once, emb_month = corpus_tokens * sv["embed"] * M, V * Q * sv["embed"] * M
    rr_month = V * m * (Q + s) * sv["rerank"] * M
    store_mb = n_vectors * d * 4 / 1e6
    server = hw["always_on_small_server_per_month"]
    rr_t = rerank_ms if rerank_ms is not None else t_rerank(rate=1e12) * 1e3
    v_star = V_star if V_star is not None else self_host / gen_per_q
    rows = [dict(layer="generator", build=f"self-host on one H100: ${self_host:,.0f}/month",
                 buy=f"Haiku 5.5: ${gen_buy:,.2f}/month", build_month=self_host, buy_month=gen_buy,
                 verdict="buy" if V < v_star else "build", why=f"self-hosting pays only past ~{v_star / 1e6:,.0f} million questions a month, or under data-residency rules"),
            dict(layer="keyword index", build="a page of code, no upkeep", buy="a hosted search engine, tens of dollars a month [ESTIMATE]",
                 build_month=0.0, buy_month=None, verdict="build", why="free, transparent, no dependency"),
            dict(layer="embedding model", build="run on the application's own machine",
                 buy=f"${emb_once:,.2f} once for the corpus, ${emb_month:,.2f}/month for questions", build_month=0.0,
                 buy_month=emb_month, verdict="either", why="the bought one sends every question to another company; the local one needs a machine"),
            dict(layer="reranker", build=f"about {rr_t / 1e3:.2f} s per question on a machine kept running",
                 buy=f"${rr_month / V:.5f} per question: ${rr_month:,.2f}/month", build_month=0.0, buy_month=rr_month,
                 verdict="either", why="buy only if Stage 5 shows a quality gain beyond the MDE"),
            dict(layer="vector store", build=f"a {store_mb:.1f} MB matrix, exact search", buy="a managed vector database, tens to hundreds of dollars a month [ESTIMATE]",
                 build_month=0.0, buy_month=None, verdict="build", why="until tens of millions of vectors (step 14)"),
            dict(layer="evaluation", build="M7's harness and this chapter's scores", buy="an evaluation platform", build_month=0.0,
                 buy_month=None, verdict="build", why="the exact scores are a few hundred lines, and the item set is private"),
            dict(layer="orchestration", build="the repo's own code", buy="an application framework", build_month=0.0,
                 buy_month=None, verdict="build", why="the framework's abstractions cost more to learn than the code they replace")]
    tokens = gen_buy + emb_month + rr_month
    return dict(rows=rows, token_bill_max=tokens, engineering_hour=w, hour_vs_bill=w / tokens,
                server_month=server["value"], server_range=server["range"])


# ----------------------------------------------------------------- the M12 export
def export_m12(path: str, prices: dict, run_dir: str, agent_dir: str | None = None, V: int = V_R) -> dict:
    """The measured per-request cost, for M12's exercise 4 (it replaces M8's T1 there)."""
    from app.run import load_run                                              # noqa: PLC0415

    def per_request(d):
        man, recs = load_run(d)
        cs = sorted(r["cost"] for r in recs)
        tok = lambda k: sum(r["usage"].get(k, 0) for r in recs) / len(recs)   # noqa: E731
        return dict(run=man["config"]["name"], generator=man.get("generator", "?"), n=len(recs), per_request_usd=st.mean(cs),
                    median_usd=st.median(cs), p95_usd=cs[min(len(cs) - 1, round(0.95 * len(cs)) - 1)],
                    input_tokens_mean=tok("input_tokens"), output_tokens_mean=tok("output_tokens"),
                    calls_mean=st.mean(r["trace"].get("turns", 1 + r.get("retried", 0)) for r in recs),
                    estimated=any(r["usage"].get("estimated") for r in recs))

    out = dict(module="M10", written=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
               prices_checked=prices["checked"], volume_per_month=V, chat_like=per_request(run_dir),
               agentic=per_request(agent_dir) if agent_dir else None,
               note="per_request_usd is the mean over the item set's questions, retries included. If estimated is true "
                    "the run used the stub generator, and the figure tests the code, not a model.")
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    json.dump(out, open(path, "w"), indent=1)
    return out


# ----------------------------------------------------------------- printing (infrastructure)
def _usd(x, nd=6):
    return "—" if x is None else f"{x:.{nd}f}"


def print_tables(prices: dict, arch: dict | None = None, lat: dict | None = None, bvb: dict | None = None) -> None:
    a = arch or architecture_costs(prices)
    print(f"step 2  prices checked {prices['checked']} (Haiku 5.5, per million: in ${prices['models']['claude-haiku-5-5']['input']}, "
          f"out ${prices['models']['claude-haiku-5-5']['output']})\n")
    print("| design | prompt tokens | $ per question | $ per month | vs retrieval |\n|---|---:|---:|---:|---:|")
    for r in a["rows"]:
        pm = "impossible" if r["per_q"] is None else f"{r['per_month']:,.2f}" + (" (fixed)" if "fixed_month" in r else "")
        vs = "—" if r["vs_retrieval"] is None else f"{r['vs_retrieval']:.2f}×"
        print(f"| {r['design']} | {r['prompt']:,.0f} | {_usd(r['per_q'])} | {pm} | {vs} |")
    print(f"C* = {a['C_star']:,.0f} tokens; V* (self-host) = {a['V_star'] / 1e6:.1f} million questions a month; "
          f"corpus {a['corpus_tokens']:,.0f} tokens vs window {a['window']:,}")
    lt = lat or latency_budget()
    print("\nstep 3  " + "; ".join(f"{d['design']} {d['ms']:,.0f} ms" for d in lt["designs"]))
    print("step 37 | component | median (ms) | p95 (ms) |\n        |---|---:|---:|")
    for k, (a50, a95) in lt["components"].items():
        print(f"        | {k} | {a50:,.1f} | {a95:,.1f} |")
    print(f"        total in sequence {lt['median_total']:,.1f} / {lt['p95_bound']:,.1f} ms; budget {lt['budget']:,.0f}: "
          f"{'fits' if lt['fits'] else 'DOES NOT FIT'}, margin {lt['margin']:,.0f} ms; searches in sequence "
          f"{lt['search_in_sequence']:.1f} ms, in parallel {lt['search_in_parallel']:.1f} ms; perceived wait "
          + (f"{lt['perceived']:,.0f} ms" if lt["perceived"] is not None else "not measured (the run does not stream)")
          + (f"; generation {100 * lt['generation_share_p95']:.0f}% of the p95 bound" if lt["generation_share_p95"] else ""))
    print("\nstep 17 " + "; ".join(f"{r['scorer']} " + (f"{r['flops']:.3g} FLOPs ({r['seconds']:.3g} s)" if r["flops"] else r["note"])
                                   for r in scoring_flops()))
    cc = cache_costs(prices)
    print(f"\nstep 35 F {cc['F']:,} (cacheable {cc['cacheable']}; the brief alone {cc['brief_cacheable']}), P_var {cc['P_var']:,}, "
          f"λ {cc['lam']:.3f}/min, P(miss) {cc['p_miss']:.4f} ({cc['misses_per_month']:.0f} misses a month)")
    for r in cc["rows"]:
        print(f"        {r['layout']}: ${r['per_q']:.7f}" + (f", ${r['per_month']:.2f}/month" if r["per_month"] else ""))
    print(f"        the examples cost ${cc['examples_cost_month_cached']:.2f}/month cached, ${cc['examples_cost_month_uncached']:.2f} uncached")
    p = prices["models"]
    big = call_cost(prices, "claude-sonnet-5-5", 1_970, 40)
    print(f"\nstep 39 c_max with caps (question 500, k 5, chunks of at most 512, output 300): P_max {150 + 5 * 522 + 500:,}, "
          f"${call_cost(prices, 'claude-haiku-5-5', 150 + 5 * 522 + 500, 300):.6f}; "
          f"5% to Sonnet 5.5 (${big:.5f} each): blend ${routing_blend(call_cost(prices, 'claude-haiku-5-5', 1_970, 40), big, 0.05):.6f}"
          f"  [Haiku in ${p['claude-haiku-5-5']['input']}, Sonnet in ${p['claude-sonnet-5-5']['input']}]")
    b = bvb or build_vs_buy(prices)
    print("\nstep 43 | layer | build | buy | at R's scale |\n        |---|---|---|---|")
    for r in b["rows"]:
        print(f"        | {r['layer']} | {r['build']} | {r['buy']} | **{r['verdict']}**: {r['why']} |")
    print(f"        token bill at most ${b['token_bill_max']:.2f}/month; one engineering hour ${b['engineering_hour']} = "
          f"{b['hour_vs_bill']:.1f}× the bill; an always-on small server ${b['server_month']}/month [ESTIMATE {b['server_range'][0]}–{b['server_range'][1]}]")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("tables")
    me = sub.add_parser("measured")
    for f in ("--private", "--corpus", "--run", "--chunks"):
        me.add_argument(f, required=True)
    me.add_argument("--agent")
    me.add_argument("--export")
    a = ap.parse_args()
    pr = load_prices()
    if a.cmd == "tables":
        print_tables(pr)
    else:
        from app.report import latency                                       # noqa: PLC0415
        from app.run import load_run                                         # noqa: PLC0415
        mi = measured_inputs(a.run, a.corpus, a.chunks, a.private)
        rc = reconcile(a.run, pr)
        print(f"measured on {rc['run']} ({'ESTIMATED: stub generator' if mi['estimated'] else 'from the API usage fields'}): "
              f"I {mi['I']:.0f}, Q {mi['Q']:.1f}, s {mi['s']:.0f}, k {mi['k']}, P {mi['P_retrieve']:,.0f}, O {mi['O']:.1f} tokens, "
              f"{mi['calls']:.3f} calls per question; {mi['chars_per_token']:.2f} characters per token; corpus "
              f"{mi['n_records']:,} records, {mi['corpus_tokens']:,.0f} tokens; newest {mi['newest']}: last 12 months "
              f"{mi['slice_12m']:,}, that year to date {mi['slice_ytd']:,}")
        arch = architecture_costs(pr, **arch_inputs(mi, a.agent))
        _, recs = load_run(a.run)
        lat = latency_budget({k: v for k, v in latency(recs).items() if k != "total"})
        bvb = build_vs_buy(pr, corpus_tokens=mi["corpus_tokens"], Q=mi["Q"], s=mi["s"], n_vectors=mi["n_chunks"], d=mi["d"],
                           gen_per_q=rc["per_question"] or 0.000217, rerank_ms=lat["components"].get("rerank", (None,))[0],
                           V_star=arch["V_star"])
        print_tables(pr, arch, lat, bvb)
        print(f"\ncost check ({rc['n_calls']} calls on {rc['n_items']} questions): recorded ${rc['recorded']:.6f}, repriced from "
              f"prices.json ${rc['repriced']:.6f}, predicted {rc['n_calls']} × (P̄ {rc['P_mean']:,.1f} × in + Ō {rc['O_mean']:.1f} × out) "
              f"${rc['predicted']:.6f}: {'EQUAL' if rc['equal'] else 'NOT EQUAL'}; ${rc['per_question']:.6f} per question")
        if a.export:
            ex = export_m12(a.export, pr, a.run, a.agent)
            print(f"M12 export -> {a.export}: chat-like ${ex['chat_like']['per_request_usd']:.6f} per request"
                  + (f", agentic ${ex['agentic']['per_request_usd']:.6f}" if ex["agentic"] else "")
                  + (" (ESTIMATED)" if ex["chat_like"]["estimated"] else ""))
