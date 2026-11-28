"""Stage 6 — repeated trials, an honest interval, and every failure classified.

    python -m agent.trials --model claude-sonnet-5-5 --trials 5 --out runs/sonnet
    python -m agent.trials --model claude-haiku-5-5 --trials 5 --out runs/haiku          (cheap first)
    python -m agent.trials --model claude-sonnet-5-5 --trials 5 --describe-fields --out runs/sonnet-fields
    python -m agent.trials --model scripted --tasks T1 --trials 50 --p-wrong 0.3 --out runs/visible
    python -m agent.trials --model scripted --tasks T1 --trials 50 --p-wrong 0.3 --silent-errors --out runs/silent

Each trial is one task run from a fresh context against a freshly started tool server. The
report gives pass@1, pass^k and pass@k (chapter step 30), Wilson intervals with and without
the design-effect correction, and a class for every failed trial (step 31).
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass
from datetime import date
from math import comb, sqrt
from pathlib import Path

from agent.loop import Budget, Trace, run_task
from agent.mcp_client import MCPClient, server_command
from agent.tasks import EPS, TASKS, TASKS_BY_ID, Check, Task, check, parse_number

Z95 = 1.96
HEALTH_THRESHOLD = 0.9  # pass@1 below this on this favourable family means: look at the harness first


# -- the metrics (step 30) ------------------------------------------------------------------
def pass_hat_k(c: int, m: int, k: int) -> float:
    """Unbiased estimate of p^k for one task: the chance that k of its m trials, chosen at
    random, all passed. C(c, k) / C(m, k), and zero when c < k."""
    return comb(c, k) / comb(m, k)


def pass_at_k(c: int, m: int, k: int) -> float:
    """The chance that at least one of k trials chosen from the m passed."""
    return 1 - comb(m - c, k) / comb(m, k)


def wilson(x: float, n: float, z: float = Z95) -> tuple[float, float]:
    """The Wilson score interval for x successes in n trials; x and n may be fractional
    (an effective sample size)."""
    if n <= 0:
        return (0.0, 1.0)
    p = x / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z / den * sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (max(0.0, centre - half), min(1.0, centre + half))


def design_effect(rates: list[float], m: int, p_hat: float) -> float:
    """How much trials of the same task being alike inflates the variance of pass@1: the
    variance with tasks as the units, s_r^2 / T, over what T*m independent trials would give."""
    t = len(rates)
    if t < 2 or p_hat in (0.0, 1.0):
        return 1.0
    mean = sum(rates) / t
    s2 = sum((r - mean) ** 2 for r in rates) / (t - 1)
    return max(1.0, m * s2 / (p_hat * (1 - p_hat)))


# -- the classifier (step 31) ---------------------------------------------------------------
BUDGET_STOPS = {"turn limit", "token budget", "cost budget", "timeout"}
NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def _grounded(value: str, task: Task, results: list[str]) -> bool:
    """Does the answered value appear in any tool result of the run?"""
    if task.kind == "text":
        v = value.strip().rstrip(".").casefold()
        return any(v and v in r.casefold() for r in results)
    v = parse_number(value)
    if v is None:
        return False
    if v == 0 and any(r.strip() == "[]" for r in results):
        return True  # an empty result is the evidence for zero: a silent failure, not a guess
    for r in results:
        for tok in NUMBER.findall(r):
            x = parse_number(tok)
            if x is not None and abs(x - v) <= EPS:
                return True
    return False


def classify(trace: Trace, task: Task, chk: Check | None) -> str:
    """The class of one trial, by the first rule that matches. Run only on failed trials."""
    if trace.stop_reason == "model error" or any(r.startswith("protocol error") for r in trace.tool_results):
        return "infrastructure"
    if trace.stop_reason in BUDGET_STOPS:
        return "budget"
    if trace.stop_reason == "repeated call":
        return "looped"
    if trace.stop_reason == "cut off":
        return "cut off"
    if chk is None or chk.value is None or chk.reason == "not a number":
        return "no answer"
    if not _grounded(chk.value, task, trace.tool_results):
        return "ungrounded"
    return "wrong evidence"


# -- running ---------------------------------------------------------------------------------
@dataclass
class TrialRecord:
    task: str
    trial: int
    passed: bool
    stop_reason: str
    value: str | None
    truth: str
    failure: str            # '' if passed
    model_calls: int
    input_tokens: int
    output_tokens: int
    cache_read: int
    cache_write: int
    cost: float
    seconds: float
    trace: str


def run_one(task: Task, trial: int, model_name: str, data: Path, out: Path, flags: list[str],
            budget: Budget, p_wrong: float, strict: bool, cache: bool) -> TrialRecord:
    from agent.env import make_model
    model = make_model(model_name, p_wrong=p_wrong, seed=trial, strict=strict, cache=cache, quiet=True)
    path = out / "traces" / f"{task.id}-{trial:02d}.json"
    with MCPClient(server_command(data, *flags), timeout=budget.tool_timeout) as client:
        trace = run_task(task.prompt, model, client, budget, task_id=task.id, trace_path=path)
    chk = check(task, trace.final_text, data) if trace.stop_reason == "answered" else None
    passed = bool(chk and chk.passed)
    turns = [t for t in trace.turns if t["kind"] == "turn"]
    return TrialRecord(task.id, trial, passed, trace.stop_reason, chk.value if chk else None, task.truth(data),
                       "" if passed else classify(trace, task, chk), len(turns), trace.input_tokens,
                       trace.output_tokens, sum(t["usage"].get("cache_read_input_tokens", 0) for t in trace.turns),
                       sum(t["usage"].get("cache_creation_input_tokens", 0) for t in trace.turns),
                       round(trace.cost, 6), trace.seconds, str(path))


# -- the report ------------------------------------------------------------------------------
def summarise(records: list[TrialRecord], m: int) -> dict:
    tasks = sorted({r.task for r in records}, key=lambda t: int(t[1:]))
    c = {t: sum(r.passed for r in records if r.task == t) for t in tasks}
    n_tasks, n_trials = len(tasks), len(records)
    p1 = sum(c.values()) / n_trials
    rates = [c[t] / m for t in tasks]
    deff = design_effect(rates, m, p1)
    n_eff = n_trials / deff
    always = sum(c[t] == m for t in tasks)
    return {
        "tasks": tasks, "trials_per_task": m, "passes": c,
        "pass@1": p1, "wilson": wilson(sum(c.values()), n_trials),
        "design_effect": deff, "n_eff": n_eff, "wilson_eff": wilson(p1 * n_eff, n_eff),
        "pass^k": {k: sum(pass_hat_k(c[t], m, k) for t in tasks) / n_tasks for k in range(1, m + 1)},
        "pass@k": {k: sum(pass_at_k(c[t], m, k) for t in tasks) / n_tasks for k in range(1, m + 1)},
        "pass^m tasks": (always, n_tasks), "wilson_pass^m": wilson(always, n_tasks),
        "failures": {cls: {"n": sum(r.failure == cls for r in records),
               "tasks": sorted({r.task for r in records if r.failure == cls}, key=lambda t: int(t[1:]))}
         for cls in sorted({r.failure for r in records if r.failure})},
        "input_tokens": sum(r.input_tokens for r in records), "output_tokens": sum(r.output_tokens for r in records),
        "cache_read": sum(r.cache_read for r in records), "cache_write": sum(r.cache_write for r in records),
        "cost": sum(r.cost for r in records),
    }


def render(s: dict, records: list[TrialRecord], title: str, scripted: bool = False) -> str:
    m = s["trials_per_task"]
    L = [f"# Reliability report — {title}", ""]
    L += ["| task | level | passes | mean model calls | mean input tokens | failures |",
          "|---|---|---:|---:|---:|---|"]
    for t in s["tasks"]:
        rs = [r for r in records if r.task == t]
        fails = ", ".join(f"{r.failure} (#{r.trial})" for r in rs if r.failure) or "—"
        L.append(f"| {t} | {TASKS_BY_ID[t].level} | {s['passes'][t]}/{m} | {sum(r.model_calls for r in rs) / len(rs):.1f} "
                 f"| {sum(r.input_tokens for r in rs) / len(rs):,.0f} | {fails} |")
    n = len(records)
    lo, hi = s["wilson"]
    elo, ehi = s["wilson_eff"]
    L += ["", f"**pass@1** = {sum(s['passes'].values())}/{n} = {s['pass@1']:.3f}; Wilson 95% [{lo:.3f}, {hi:.3f}] "
              f"treating trials as independent; design effect {s['design_effect']:.2f}, N_eff {s['n_eff']:.1f}, "
              f"Wilson 95% [{elo:.3f}, {ehi:.3f}]", ""]
    L += ["| k | pass@k | pass^k | (pass@1)^k if trials were independent |", "|---:|---:|---:|---:|"]
    for k in sorted({k for k in (1, 2, 3, 4, 5, 10, m) if k <= m}):
        L.append(f"| {k} | {s['pass@k'][k]:.3f} | {s['pass^k'][k]:.3f} | {s['pass@1'] ** k:.3f} |")
    a, t = s["pass^m tasks"]
    plo, phi = s["wilson_pass^m"]
    L += ["", f"Tasks passed on all {m} trials: {a}/{t}; Wilson 95% [{plo:.3f}, {phi:.3f}] with tasks as the units.", ""]
    L += ["| failure class | trials | tasks |", "|---|---:|---|"]
    for cls, d in s["failures"].items():
        L.append(f"| {cls} | {d['n']} | {', '.join(d['tasks'])} |")
    if not s["failures"]:
        L.append("| — | 0 | — |")
    L += ["", f"Tokens: {s['input_tokens']:,} input (cache read {s['cache_read']:,}, cache write {s['cache_write']:,}), "
              f"{s['output_tokens']:,} output. Cost ${s['cost']:.4f} (${s['cost'] / n:.4f} per trial)."
          + (" Estimated: the scripted model's tokens are characters / 3.1 priced at Sonnet 5.5's rates;"
             " it costs nothing." if scripted else ""), ""]
    verdict = "OK" if s["pass@1"] >= HEALTH_THRESHOLD else "BELOW — read the failed traces before blaming the model"
    L.append(f"Harness health threshold pass@1 >= {HEALTH_THRESHOLD}: {verdict}.")
    return "\n".join(L) + "\n"


def main() -> None:
    from agent.env import model_setting
    ap = argparse.ArgumentParser(description="Run repeated trials and write a reliability report.")
    ap.add_argument("--model", default=None, help="scripted, or a model id (default: $AGENT_MODEL or claude-sonnet-5-5)")
    ap.add_argument("--tasks", default=",".join(t.id for t in TASKS))
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--data", default="agent_data")
    ap.add_argument("--out", default=None)
    ap.add_argument("--p-wrong", type=float, default=0.0, help="scripted model only (step 29)")
    ap.add_argument("--silent-errors", action="store_true", help="the store hides unknown fields (step 29)")
    ap.add_argument("--describe-fields", action="store_true", help="declare the tables' fields (step 21)")
    ap.add_argument("--strict", action="store_true", help="grammar-constrained tool inputs (step 6)")
    ap.add_argument("--no-cache", action="store_true", help="turn prompt caching off (step 22)")
    a = ap.parse_args()

    name = model_setting(a.model)
    from agent.env import get_api_key
    if name != "scripted" and get_api_key() is None:
        print(f"ANTHROPIC_API_KEY is not set (environment or .env), so {name} cannot be called; "
              "running the scripted model instead.")
        name = "scripted"
    data = Path(a.data)
    out = Path(a.out or f"runs/{name}-{date.today().isoformat()}")
    flags = [f for f, on in (("--silent-errors", a.silent_errors), ("--describe-fields", a.describe_fields)) if on]
    budget = Budget()
    records = []
    for tid in a.tasks.split(","):
        for i in range(a.trials):
            r = run_one(TASKS_BY_ID[tid], i, name, data, out, flags, budget, a.p_wrong, a.strict, not a.no_cache)
            records.append(r)
            print(f"{tid:>3} #{i:02d}  {'pass' if r.passed else 'FAIL':4}  {r.stop_reason:<13} {r.model_calls:>2} calls  "
                  f"${r.cost:.4f}  {r.failure}", flush=True)
    s = summarise(records, a.trials)
    title = (f"{name}, {a.trials} trials per task, {date.today().isoformat()}"
             + (f", p_wrong {a.p_wrong}" if name == "scripted" and a.p_wrong else "")
             + "".join(f", {f}" for f in flags) + (", strict" if a.strict else "") + (", no cache" if a.no_cache else ""))
    md = render(s, records, title, scripted=name == "scripted")
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.md").write_text(md, encoding="utf-8")
    (out / "report.json").write_text(json.dumps({"summary": s, "trials": [asdict(r) for r in records]},
                                                indent=1, default=str), encoding="utf-8")
    print()
    print(md)
    print(f"wrote {out / 'report.md'}, {out / 'report.json'} and {len(records)} traces in {out / 'traces'}/")


if __name__ == "__main__":
    main()
