"""app/memo.py — M10 Stage 12: the decision memo (chapter steps 6, 32, 44, 45), from the runs' numbers.

  score_workflow()   step 45: the break-even success rate p* and the net value per task
  gather()           every measured number the memo needs, from the run directories and Stages 11-12
  decide()           step 6's procedure applied to those numbers: the decision, question by question,
                     the alternatives, the failure mode, cost, latency, build or buy, the domain test,
                     the workflow score and the version plan
  render()           the memo as Markdown
  check_complete()   every field filled: the success criterion's last item
  criterion()        the module's success criterion, item by item, PASS or FAIL

The memo holds aggregates only (counts, rates, dollars, milliseconds), never an item, so it may be
shared. Usage (from the repo root):
  python -m app.memo --private app/private --corpus app_out --chunks app_out/chunks_record.jsonl \\
      --runs app/private/runs --cells app/private/finetune/cells.json --out app_out/memo
"""
from __future__ import annotations

import argparse
import datetime as dt
import glob
import json
import math
import os

V_R = 40_000
# Declared inputs [ESTIMATE]: the team's to set (chapter steps 6, 32, 37, 45).
DECLARED = dict(g=2.50, e=50.0, v=0.8, budget_ms=3000, tune_hours=8, refresh_months=3, notice_days=60,
                request="Cited answers to product-safety questions over the CPSC's recall notices, for a product-safety "
                        "team: about 40,000 questions a month (request R).")
ABLATIONS = ("fixed", "norerank", "dense_only", "lexical_only")
ABLATION_TEXT = {"fixed": "fixed-window chunks instead of record-aware ones", "norerank": "no reranker",
                 "dense_only": "vector search only", "lexical_only": "keyword search only"}


# ----------------------------------------------------------------- step 45
def score_workflow(g: float, e: float, v: float, c: float, p: float | None = None, p_lo: float | None = None,
                   V: int = V_R) -> dict:
    """net value = p·g − (1 − p)(1 − v)·e − c; positive above p* = ((1 − v)e + c) / (g + (1 − v)e).
    The workflow clears if p's Wilson lower bound (or p, without one) is at least p*."""
    p_star = ((1 - v) * e + c) / (g + (1 - v) * e)
    net = (lambda x: x * g - (1 - x) * (1 - v) * e - c)
    out = dict(g=g, e=e, v=v, c=c, p_star=p_star, p=p, p_lo=p_lo)
    if p is not None:
        out.update(net=net(p), net_month=net(p) * V, net_at_lo=net(p_lo) if p_lo is not None else None,
                   clears=(p_lo if p_lo is not None else p) >= p_star)
    return out


# ----------------------------------------------------------------- the evidence
def _run_scores(items, run_dir: str) -> dict:
    from eval.stats import wilson_interval                                   # noqa: PLC0415

    from app.report import latency                                           # noqa: PLC0415
    from app.run import load_run                                             # noqa: PLC0415
    from app.score import three_scores, two_by_two                           # noqa: PLC0415
    man, recs = load_run(run_dir)
    by = {r["id"]: r for r in recs}
    single = [three_scores(i, by[i.id]) for i in items if i.kind == "single" and i.id in by]
    cnt = [three_scores(i, by[i.id]) for i in items if i.kind == "counting" and i.id in by]
    n, A = len(single), sum(r["A"] for r in single)
    lo, hi = wilson_interval(A, n) if n else (float("nan"),) * 2
    wrong = [r for r in single if r["A"] == 0 and not r["abstained"]]
    caught = sum(not by[r["id"]]["check"]["passed"] for r in wrong)
    return dict(name=man["config"]["name"], generator=man.get("generator", "?"), n=n, R=sum(r["R"] for r in single), A=A,
                C=sum(r["C"] for r in single), a=A / n if n else float("nan"), A_lo=lo, A_hi=hi,
                counting_A=sum(r["A"] for r in cnt), counting_n=len(cnt), cost_per_q=man["cost"] / max(1, len(recs)),
                latency=latency(recs), two_by_two=two_by_two(single) if single else None,
                turns=sum(r["trace"].get("turns", 1) for r in recs) / max(1, len(recs)), wrong_given=len(wrong),
                wrong_caught=caught, estimated=bool(man["usage"].get("estimated")))


def gather(private: str, corpus: str, chunks: str, runs: dict[str, str], cells: str | None = None, *,
           prices: dict | None = None, declared: dict = DECLARED) -> dict:
    """runs: name -> run directory, for 'full' (required) and any of 'fixed', 'norerank', 'dense_only',
    'lexical_only', 'closed', 'routed', 'agent', 'probe'."""
    from app import cost                                                     # noqa: PLC0415
    from app.ablate import compare, marks, paired                            # noqa: PLC0415
    from app.alternatives import a_h                                         # noqa: PLC0415
    from app.corpus import load_corpus                                       # noqa: PLC0415
    from app.items import load_all                                           # noqa: PLC0415
    from app.production import OOS_PATH, Caps, caps, guardrail_rates, vocabulary  # noqa: PLC0415
    from app.run import load_run                                             # noqa: PLC0415
    pr = prices or cost.load_prices()
    items = load_all(private)
    have = {k: d for k, d in runs.items() if d and os.path.exists(os.path.join(d, "manifest.json"))}
    ev = dict(declared=declared, prices_checked=pr["checked"], runs={k: _run_scores(items, d) for k, d in have.items()})
    full = marks(items, load_run(have["full"])[1])
    if "fixed" in have:
        ev["chunking"] = paired(full, marks(items, load_run(have["fixed"])[1]))
    if "agent" in have:
        ev["agent_vs_full"] = paired(full, marks(items, load_run(have["agent"])[1]))
    abl = [have[x] for x in ABLATIONS if x in have]
    ev["ablations"] = compare(private, have["full"], abl) if abl else []
    if "closed" in have:
        ev["closed"] = a_h(items, load_run(have["closed"])[1])
    if cells and os.path.exists(cells):
        ev["finetune"] = json.load(open(cells))
    mi = cost.measured_inputs(have["full"], corpus, chunks, private)
    arch = cost.architecture_costs(pr, **cost.arch_inputs(mi, have.get("agent")))
    rc = cost.reconcile(have["full"], pr)
    lat_full = {k: v for k, v in ev["runs"]["full"]["latency"].items() if k != "total"}
    lb = cost.latency_budget(lat_full, budget_ms=declared["budget_ms"])
    ev.update(measured=mi, architectures=arch, reconcile=rc, latency_budget=lb, cache=cost.cache_costs(pr),
              build_vs_buy=cost.build_vs_buy(pr, corpus_tokens=mi["corpus_tokens"], Q=mi["Q"], s=mi["s"],
                                             n_vectors=mi["n_chunks"], d=mi["d"], gen_per_q=rc["per_question"] or 0.000217,
                                             rerank_ms=lat_full.get("rerank", (None,))[0], V_star=arch["V_star"]),
              caps=caps("", [], Caps(), prices=pr))
    _, led = load_corpus(corpus)
    ev["guardrails"] = guardrail_rates(items, json.load(open(OOS_PATH))["items"], vocabulary(led))
    probes = sorted(glob.glob(os.path.join(private, "runs", "probe*", "probe.json")))
    ev["probe"] = json.load(open(probes[-1])) if probes else None
    return ev


# ----------------------------------------------------------------- step 6, applied
def _f(x, nd=3):
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def decide(ev: dict) -> dict:
    """Step 6's five questions, in order, each answered from a measured number against its threshold;
    then the configuration from step 27's ablations, and the rest of the memo."""
    d, runs = ev["declared"], ev["runs"]
    full = runs["full"]
    ws = score_workflow(d["g"], d["e"], d["v"], ev["reconcile"]["per_question"], full["a"], full["A_lo"])
    target = ws["p_star"]
    arch, mi = ev["architectures"], ev["measured"]
    rows, parts = [], []

    # 1. already known?
    cl = ev.get("closed")
    a_closed = cl["a_rate"] if cl else None
    tell = a_closed is not None and a_closed >= target
    rows.append(dict(question="1. Already known (closed book)?", threshold=f"a_closed ≥ target p* {_f(target)}",
                     measured=f"a {_f(a_closed)}, h {_f(cl['h_rate'] if cl else None)} on {cl['n'] if cl else 0} items"
                     if cl else "not measured (run Stage 10)", outcome="prompt only" if tell else "no: the facts must be shown"))
    # 2. fits, and cheaper to paste?
    C, Cs, step, win = mi["corpus_tokens"], arch["C_star"], arch["price_step"], arch["window"]
    fit = "stuff it" if C <= Cs else ("stuff if a miss costs more than the extra tokens" if C <= step else "retrieve")
    rows.append(dict(question="2. Fits, and cheaper to paste?", threshold=f"C* {Cs:,.0f} tokens; price step {step:,}; window {win:,}",
                     measured=f"corpus {C:,.0f} tokens ({mi['n_records']:,} records)", outcome=fit))
    # 3. many records?
    rt = runs.get("routed")
    route = bool(rt and rt["counting_n"] and rt["counting_A"] > full["counting_A"])
    rows.append(dict(question="3. Answer is a function of many records?", threshold="counting items exist; the route beats retrieval on them",
                     measured=(f"counting items {full['counting_n']}: retrieval {full['counting_A']}/{full['counting_n']}, "
                               f"ledger route {rt['counting_A']}/{rt['counting_n']}") if rt else "not measured (run Stage 10)",
                     outcome="structured-query route for counting questions" if route else "no separate route"))
    # 4. route fixed?
    ag, avf = runs.get("agent"), ev.get("agent_vs_full")
    agent_better = bool(avf and avf["c"] > avf["b"] and avf["p"] < 0.05)
    rows.append(dict(question="4. Route fixed in advance?", threshold="the agent only if it beats the workflow beyond chance (exact paired test)",
                     measured=(f"agent A {ag['A']}/{ag['n']} vs workflow {full['A']}/{full['n']} (b {avf['b']}, c {avf['c']}, "
                               f"p {avf['p']:.3g}); {ag['turns']:.2f} calls per question, ${ag['cost_per_q']:.6f} vs "
                               f"${full['cost_per_q']:.6f}") if ag and avf else "not measured (run Stage 10)",
                     outcome="agent" if agent_better else "workflow: retrieve, then answer"))
    # 5. behaviour at volume? (step 32's payback test, step 35's cached price of the few-shot block)
    cc = ev["cache"]
    saving = cc["examples_cost_month_cached"]
    tune_cost = d["tune_hours"] * ev["build_vs_buy"]["engineering_hour"] / d["refresh_months"]
    ft = ev.get("finetune")
    ft_h = next((t for t in ft["tests"] if "h on untrained" in t["test"]), None) if ft else None
    rows.append(dict(question="5. Remaining failures are behaviour, at volume?",
                     threshold=f"V·Δc > (C_tune + C_eval)/T_refresh = ${tune_cost:,.0f}/month [ESTIMATE: {d['tune_hours']} h a refresh, every {d['refresh_months']} months]",
                     measured=f"the few-shot block an adapter might replace: ${saving:.2f}/month cached (${cc['examples_cost_month_uncached']:.2f} uncached)"
                     + (f"; Stage 11: fine-tuning on facts changed h on untrained records by {ft_h['delta']:+.3f} (p {ft_h['p']:.3g}, "
                        f"{'established' if ft_h['reject'] else 'not established'})" if ft_h else ""),
                     outcome="fine-tune" if saving > tune_cost else "no fine-tune"))
    lb = ev["latency_budget"]
    rows.append(dict(question="Latency", threshold=f"p95 bound ≤ {d['budget_ms']:,} ms", measured=f"median {lb['median_total']:,.0f} ms, "
                     f"p95 bound {lb['p95_bound']:,.0f} ms (sum of the components' p95s)", outcome="fits" if lb["fits"] else "OVER BUDGET"))

    # The configuration: keep the base unless a single change is established better (step 27, Holm).
    keep, change = [], []
    for r in ev["ablations"]:
        if r.get("base"):
            continue
        txt = ABLATION_TEXT.get(r["name"], r["name"])
        if r["reject"] and r["delta"] < 0:
            change.append(f"{txt} is established better (Δ {r['delta']:+.3f}, Holm-adjusted p {r['holm_adjusted']:.3g}): adopt it")
        elif r["reject"]:
            keep.append(f"{txt} is established worse (Δ {r['delta']:+.3f}): keep the component")
        else:
            keep.append(f"{txt}: no difference established (Δ {r['delta']:+.3f}, MDE {_f(r['mde'])})")
    adopted = {r["name"] for r in ev["ablations"] if not r.get("base") and r["reject"] and r["delta"] < 0}
    search = ("keyword search only" if "lexical_only" in adopted else "vector search only" if "dense_only" in adopted
              else "keyword and vector search fused")
    chunking = "fixed-window" if "fixed" in adopted else "record-aware"
    rerank = " (no reranker: Stage 8 measured it better without)" if "norerank" in adopted else ", reranked by a small cross-encoder"
    if tell:
        decision = "Prompt only: the model already knows enough."
    elif fit == "stuff it":
        decision = "Paste the corpus into the prompt: it is smaller than the break-even size."
    else:
        decision = (f"A retrieval workflow over {chunking} chunks: {search}{rerank}"
                    + (", plus a structured-query route for counting questions" if route else "")
                    + ("; an agent instead of the fixed workflow" if agent_better else "; no agent")
                    + ("; a fine-tune" if saving > tune_cost else "; no fine-tune") + ".")

    # The four designs on the four axes, measured where a run exists.
    def lat_of(name):
        r = runs.get(name)
        return f"{r['latency']['total'][0]:,.0f} / {r['latency']['total'][1]:,.0f} ms" if r else "not run"

    alts = [dict(design="closed-book (tell)", quality=f"a {_f(a_closed)}, h {_f(cl['h_rate'] if cl else None)}",
                 cost=f"${runs['closed']['cost_per_q']:.6f}" if "closed" in runs else "not run", latency=lat_of("closed"),
                 control="workflow, one call"),
            dict(design="retrieval workflow (show)", quality=f"A {full['A']}/{full['n']} = {_f(full['a'])} [{_f(full['A_lo'])}, "
                 f"{_f(full['A_hi'])}]; R {full['R']}; C {full['C']}", cost=f"${full['cost_per_q']:.6f}", latency=lat_of("full"),
                 control="workflow: two stages, each scored on its own"),
            dict(design="fine-tune (train)", quality=(lambda c: f"closed-book after tuning: a {_f(c['trained']['a_rate'])} on trained records, "
                 f"h {_f(c['untrained']['h_rate'])} on untrained ones")(ft["cells"]["ft_closed"]) if ft else "not run",
                 cost=f"self-hosted ${ev['build_vs_buy']['rows'][0]['build_month']:,.0f}/month fixed", latency="not measured on the hosted path",
                 control="workflow; behaviour fixed until retrained"),
            dict(design="agent (delegate)", quality=f"A {ag['A']}/{ag['n']} = {_f(ag['a'])}" if ag else "not run",
                 cost=f"${ag['cost_per_q']:.6f}" if ag else "not run", latency=lat_of("agent"),
                 control="the model decides each step: a different route per question"),
            dict(design="stuffing (paste)", quality="not run: never misses, while it fits",
                 cost=f"{arch['rows'][-1]['note'] or 'see the cost table'}", latency="2–10 s uncached [ESTIMATE]",
                 control="workflow, one call")]
    why_not = [
        f"Not closed-book: it answered {_f(a_closed)} of the single-record questions" + (f" against a target of {_f(target)}" if cl else "") + ".",
        f"Not a fine-tune: the behaviour it could replace is worth ${saving:.2f} a month against ${tune_cost:,.0f} a month to keep tuned"
        + (f", and tuning on the facts moved the untrained-record hallucination rate by {ft_h['delta']:+.3f}" if ft_h else "") + ".",
        ("Not an agent: " + (f"it scored {ag['A']}/{ag['n']} against {full['A']}/{full['n']} (paired p {avf['p']:.3g}) "
                              f"at {ag['cost_per_q'] / max(1e-12, full['cost_per_q']):.1f}× the cost per question, and its route varies by question."
                              if ag and avf else "not measured.")) if not agent_better else
        "An agent: it beat the workflow beyond chance on these items.",
        f"Not stuffing: the corpus is {C / max(1, Cs):,.0f} times the break-even size."]
    ch = ev.get("chunking")
    fm = dict(name="chunking: a fixed window splits a record, so a figure lands in a chunk without its product's name (step 8)",
              measured=(f"fixed windows vs record-aware chunks on {ch['n']} items: b {ch['b']}, c {ch['c']}, Δ {ch['delta']:+.3f}, "
                        f"exact p {ch['p']:.3g}, paired MDE {_f(ch['mde'])}") if ch else "not measured (run Stage 8)",
              mitigation="record-aware chunking: one chunk per record, split at sentences only past the length limit, each "
                         "chunk carrying the record's header lines (Stage 1)")
    t = full["two_by_two"]
    rc = ev["reconcile"]
    v_check = full["wrong_caught"] / full["wrong_given"] if full["wrong_given"] else None
    n_need = math.ceil(2.80 ** 2 * (ch["b"] + ch["c"]) / ch["n"] / 0.05 ** 2) if ch and ch["n"] and ch["b"] + ch["c"] else None
    gr, pb = ev["guardrails"], ev.get("probe")
    memo = dict(
        title="Decision memo — request R", date=dt.date.today().isoformat(), request=d["request"],
        generator=full["generator"], evidence_kind="stand-in models (smoke path): the numbers test the code, not a system"
        if full["estimated"] else "measured on this machine and the hosted generator",
        decision=decision, procedure=rows, configuration=(change + keep) or ["no ablation run (Stage 8)"],
        alternatives=alts, why_not=why_not, failure_mode=fm,
        diagnosis=dict(two_by_two=f"hit/right {t['n11']}, hit/wrong {t['n10']}, miss/right {t['n01']}, miss/wrong {t['n00']}",
                       retrieval_good_answer_bad=t["n10"],
                       headroom="read the cells file (app.report) for each hit/wrong item's cause (step 25)"),
        cost=dict(per_question=f"${rc['per_question']:.6f} measured ({rc['n_calls']} calls on {rc['n_items']} questions)",
                  per_month=f"${rc['per_question'] * V_R:,.2f} at {V_R:,} questions",
                  check=f"recorded ${rc['recorded']:.6f} = repriced ${rc['repriced']:.6f} = predicted ${rc['predicted']:.6f}: "
                        + ("equal" if rc["equal"] else "NOT EQUAL"),
                  worst_case=f"c_max ${ev['caps']['c_max']:.6f} under the caps (question 500, k 5, chunk 512, output 300 tokens)",
                  break_even=f"C* {Cs:,.0f} tokens; self-hosting pays past {arch['V_star'] / 1e6:,.1f} million questions a month"),
        latency=dict(median=f"{lb['median_total']:,.0f} ms", p95_bound=f"{lb['p95_bound']:,.0f} ms against {d['budget_ms']:,}",
                     largest=max(lb["components"].items(), key=lambda kv: kv[1][1])[0]),
        build_vs_buy=[f"{r['layer']}: {r['verdict']} ({r['why']})" for r in ev["build_vs_buy"]["rows"]],
        domain_test=dict(
            verifier=f"the live check flagged {full['wrong_caught']} of {full['wrong_given']} wrong given answers "
                     f"(v from the check alone {_f(v_check)}); exact keys exist only for evaluation",
            keyed_data=f"{full['n']} program-keyed items" + (f"; about {n_need:,} needed to see a 5-point change at this discordance"
                                                              if n_need else ""),
            error_model=f"declared: readers check the citation, v = {d['v']} [ESTIMATE]"),
        workflow_score=dict(p_star=_f(ws["p_star"]), p=f"{_f(full['a'])} (Wilson lower bound {_f(full['A_lo'])})",
                            net=f"${ws['net']:.2f} per question, ${ws['net_month']:,.0f} a month" if ws.get("net") is not None else "—",
                            verdict="clears" if ws.get("clears") else "does not clear: the measured accuracy is below break-even",
                            inputs=f"g ${d['g']}, e ${d['e']}, v {d['v']} declared [ESTIMATE]; c measured"),
        versions=dict(pinned=full["generator"], migration=f"rerun every item on a candidate; read the lost items; at least "
                      f"{d['notice_days']} days' notice", probe=(f"last probe {pb['when'][:10]}: A {pb['A_today']}/{pb['n']} vs "
                      f"{pb['A_base']}, p {pb['p']:.3g}: {'ALARM' if pb['alarm'] else 'no alarm'}") if pb else
                      "daily: python -m app.production probe (50 items, α 0.01)",
                      second_route="the same model through a second endpoint (--fallback-url); else the degraded answer"),
        production=dict(input_check=f"false refusals {gr['false_refusals']}/{gr['n_in']}, misses {gr['misses']}/{gr['n_out']}",
                        output_policy="no safety verdicts; answers citing untrusted records flagged",
                        injection="no tools, no outbound channel but the two-line answer; corpus screened at indexing (step 41)"),
        open=["the declared value inputs (g, e, v) and the latency budget are the team's to set",
              "the second cloud route needs its own client (Bedrock or Vertex authentication) — not built here"])
    return memo


# ----------------------------------------------------------------- output
def render(m: dict) -> str:
    L = [f"# {m['title']}", "", f"*{m['date']} · generator `{m['generator']}` · {m['evidence_kind']}*", "",
         f"**Request.** {m['request']}", "", f"**Decision.** {m['decision']}", "", "## Step 6, question by question", "",
         "| question | threshold | measured | outcome |", "|---|---|---|---|"]
    L += [f"| {r['question']} | {r['threshold']} | {r['measured']} | {r['outcome']} |" for r in m["procedure"]]
    L += ["", "## The configuration (step 27's ablations, Holm over the family)", ""] + [f"- {c}" for c in m["configuration"]]
    L += ["", "## The alternatives on the four axes", "", "| design | quality | cost per question | latency (median / p95) | control |",
          "|---|---|---|---|---|"] + [f"| {a['design']} | {a['quality']} | {a['cost']} | {a['latency']} | {a['control']} |"
                                      for a in m["alternatives"]]
    L += ["", "## Why not the others", ""] + [f"- {w}" for w in m["why_not"]]
    fm = m["failure_mode"]
    L += ["", "## The measured failure mode and its mitigation", "", f"- **Failure:** {fm['name']}", f"- **Measured:** {fm['measured']}",
          f"- **Mitigation:** {fm['mitigation']}", "", "## Diagnosis (steps 24–25)", "",
          f"- Two-by-two: {m['diagnosis']['two_by_two']}",
          f"- Retrieval good, answer bad: {m['diagnosis']['retrieval_good_answer_bad']} items; {m['diagnosis']['headroom']}"]
    for sec, title in (("cost", "Cost (steps 2, 39)"), ("latency", "Latency (steps 3, 37)"), ("domain_test", "Domain test (step 44)"),
                       ("workflow_score", "Workflow score (step 45)"), ("versions", "Model versions (step 42)"),
                       ("production", "Production (steps 38–41)")):
        L += ["", f"## {title}", ""] + [f"- {k.replace('_', ' ')}: {v}" for k, v in m[sec].items()]
    L += ["", "## Build or buy (step 43)", ""] + [f"- {b}" for b in m["build_vs_buy"]]
    L += ["", "## Open", ""] + [f"- {o}" for o in m["open"]]
    return "\n".join(L) + "\n"


def check_complete(m, path: str = "") -> list[str]:
    """Every empty field (None, empty string, list or dict) by its path."""
    if m is None or m == "" or m == [] or m == {}:
        return [path or "(memo)"]
    if isinstance(m, dict):
        return [p for k, v in m.items() for p in check_complete(v, f"{path}.{k}" if path else k)]
    if isinstance(m, list):
        return [p for i, v in enumerate(m) for p in check_complete(v, f"{path}[{i}]")]
    return []


def criterion(ev: dict, memo: dict) -> list[tuple[str, bool, str]]:
    """The module's success criterion, minus the two items the shell checks (pytest; run_smoke's exit code)."""
    full = ev["runs"]["full"]
    t = full["two_by_two"]
    abl = [r for r in ev["ablations"] if not r.get("base")]
    ch, rc = ev.get("chunking"), ev["reconcile"]
    empty = check_complete(memo)
    return [
        ("scores with Wilson intervals for every run", all(not math.isnan(r["A_lo"]) for r in ev["runs"].values() if r["n"]),
         ", ".join(f"{k} A {r['A']}/{r['n']} [{_f(r['A_lo'], 2)}, {_f(r['A_hi'], 2)}]" for k, r in ev["runs"].items() if r["n"])),
        ("the two-by-two", bool(t) and t["n"] == full["n"], f"n11 {t['n11']} n10 {t['n10']} n01 {t['n01']} n00 {t['n00']}" if t else "missing"),
        ("Holm decisions on the ablation family", bool(abl) and all("reject" in r for r in abl),
         ", ".join(f"{r['name']} {'reject' if r['reject'] else 'retain'}" for r in abl) or "no ablations"),
        ("latency at median and p95", "total" in full["latency"], f"{full['latency']['total'][0]:,.1f} / {full['latency']['total'][1]:,.1f} ms"),
        ("at least one retrieval-good, answer-bad item", bool(t) and t["n10"] >= 1, f"{t['n10'] if t else 0} items"),
        ("the chunking comparison with its paired test", bool(ch) and ch["n"] > 0,
         f"b {ch['b']} c {ch['c']} p {ch['p']:.3g}" if ch else "fixed-window run missing"),
        ("predicted cost equals the usage sum", rc["equal"], f"${rc['recorded']:.6f} / ${rc['repriced']:.6f} / ${rc['predicted']:.6f}"),
        ("the memo has no empty field", not empty, "none empty" if not empty else ", ".join(empty)),
    ]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--private", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--chunks", required=True)
    ap.add_argument("--runs", required=True, help="the directory holding the run directories")
    ap.add_argument("--cells", help="Stage 11's cells.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--criterion", action="store_true", help="also check the module's success criterion")
    a = ap.parse_args()
    names = ("full", "routed", "closed", "agent") + ABLATIONS
    ev = gather(a.private, a.corpus, a.chunks, {n: os.path.join(a.runs, n) for n in names}, a.cells)
    memo = decide(ev)
    os.makedirs(a.out, exist_ok=True)
    json.dump(memo, open(os.path.join(a.out, "decision.json"), "w"), indent=1)
    open(os.path.join(a.out, "decision.md"), "w").write(render(memo))
    print(f"memo -> {a.out}/decision.md (aggregates only; safe to share)\n\nDecision: {memo['decision']}\n")
    for r in memo["procedure"]:
        print(f"  {r['question']}  {r['measured']}  ->  {r['outcome']}")
    if a.criterion:
        res = criterion(ev, memo)
        print("\nsuccess criterion")
        for name, ok, detail in res:
            print(f"  {'PASS' if ok else 'FAIL'}  {name}: {detail}")
        if not all(ok for _, ok, _ in res):
            raise SystemExit(1)
