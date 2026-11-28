"""minigpt/eval/report.py — M7 Stage 8: the report (chapter steps 18, 19, 21, 22; §7.1, §7.3, §7.4).

Order matters, and the code enforces it:
  1. declare_family   the comparisons, the test, α and the correction are written to
                      eval_out/report/family.json BEFORE any output is read.  A second run with a
                      different family is refused unless --redeclare is given, and the
                      redeclaration is recorded in the report (step 22's forking paths).
  2. score            golden set: rule items by their scorer, rubric items by FINAL labels only;
                      C: M4's 150 held-out draws, and its distinct problems
  3. test             every declared comparison: exact paired (McNemar) test, then Holm over the family
  4. qualify          intervals (Wilson; clustered by probe on the golden set), the MDE at this size,
                      and every flag that changes how a number is held (simulated labels, smoke items,
                      reworded rubrics, prompts too long for the context)

Usage (from the repo root):
  python eval/report.py --golden-runs eval_out/golden_runs/{base,sft,dpo,grpo-exact-kl0.04} \\
      --c-runs eval_out/runs/{base,sft,dpo,grpo}_greedy --c-items eval_out/items_c150_smoke.jsonl
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root
from eval.items import file_sha256, load_jsonl  # noqa: E402

OUT = "eval_out/report"


def declare_family(stages: list[str], item_sets: list[str], *, alpha: float = 0.05, out: str = OUT,
                   redeclare: bool = False, hashes: dict | None = None) -> dict:
    fam = dict(comparisons=[[s, a, b] for s in item_sets for a, b in zip(stages, stages[1:])],
               test="exact paired (McNemar), two-sided", correction="Holm over the whole family", alpha=alpha,
               rubric_items="scored from final labels only", item_hashes=hashes or {})
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, "family.json")
    if os.path.exists(path):
        old = json.load(open(path))
        same = {k: v for k, v in old.items() if k not in ("declared_at", "redeclared")} == fam
        if not same and not redeclare:
            raise SystemExit("a different family was declared earlier (eval_out/report/family.json): changing it "
                             "after seeing results is a forking path. Use --redeclare to override; it is recorded.")
        if same:
            return old
        fam["redeclared"] = old.get("redeclared", []) + [old.get("declared_at")]
    fam["declared_at"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    json.dump(fam, open(path, "w"), indent=1)
    return fam


def golden_marks(run_dir: str, items: list, final_labels: dict) -> tuple[str, dict]:
    from eval.runner import load_run
    from eval.scorers import score_item
    man, recs = load_run(run_dir)
    by_id = {it.id: it for it in items}
    marks = {}
    for r in recs:
        if r["sample"] != "greedy" or r["id"] not in by_id:
            continue
        it = by_id[r["id"]]
        if it.scorer == "rubric":
            lab = final_labels.get((it.id, man["stage"]))
            if lab is not None:
                marks[it.id] = int(lab == "pass")
        else:
            marks[it.id] = score_item(it, r["output"])
    return man["stage"], marks


def build(golden_runs: list[str], c_runs: list[str], golden_items: str, c_items: str, *, alpha: float = 0.05,
          out: str = OUT, redeclare: bool = False, private: str = "eval/golden/private",
          arena: str = "eval_out/arena/arena.json", selfpref: str = "eval_out/selfpref/selfpref.json") -> str:
    from eval.runner import load_run
    from eval.scorers import item_marks
    from eval.stats import clustered_se, holm, mcnemar_exact, mde, paired_difference, wilson_interval
    stages = [load_run(d)[0]["stage"] for d in golden_runs]          # manifests only: no outputs read yet
    hashes = dict(golden=file_sha256(golden_items), c=file_sha256(c_items))
    fam = declare_family(stages, ["golden", "C distinct"], alpha=alpha, out=out, redeclare=redeclare, hashes=hashes)
    L = [f"# M7 report — {dt.date.today().isoformat()}", "",
         f"Family declared {fam['declared_at']} (before any output was read): {len(fam['comparisons'])} comparisons, "
         f"{fam['test']}, {fam['correction']}, α = {fam['alpha']}."
         + (f" **Redeclared** after earlier declarations at {fam['redeclared']}." if fam.get("redeclared") else "")]

    gitems = load_jsonl(golden_items)
    final_path = os.path.join(private, "labels_final.jsonl")
    final = {(r["item"], r["stage"]): r["label"] for r in
             (json.loads(l) for l in open(final_path))} if os.path.exists(final_path) else {}
    agree = json.load(open(os.path.join(private, "agreement.json"))) if os.path.exists(os.path.join(private, "agreement.json")) else {}
    adj = json.load(open(os.path.join(private, "adjudication.json"))) if os.path.exists(os.path.join(private, "adjudication.json")) else []
    reworded = sorted({a["item"] for a in adj if a.get("reworded")})
    flags = []
    if any(it.meta.get("smoke") for it in gitems):
        flags.append("the golden set is the SMOKE template bank, not a private golden set")
    if agree.get("simulated_labels"):
        flags.append("rubric labels are SIMULATED (a declared rule plus noise), not a person's")
    if not final:
        flags.append("no final labels: rubric items are excluded")
    if reworded:
        flags.append(f"rubric reworded after outputs were seen: {', '.join(reworded)}")
    too_long = {load_run(d)[0]["stage"]: load_run(d)[0].get("n_prompts_too_long", 0) for d in golden_runs}
    if any(too_long.values()):
        flags.append(f"golden prompts longer than the context (empty output, marked wrong): {too_long}")
    gm = [golden_marks(d, gitems, final) for d in golden_runs]
    cl = {it.id: it.cluster for it in gitems}

    L += ["", "## Golden set", "", f"{len(gitems)} items ({sum(it.scorer != 'rubric' for it in gitems)} by rule, "
          f"{sum(it.scorer == 'rubric' for it in gitems)} by label), 20 clusters of 3; SHA-256 `{hashes['golden'][:16]}…`.", "",
          "| checkpoint | by rule | by label | all | Wilson 95% | clustered SE (by probe) | design effect |",
          "|---|---:|---:|---:|---|---:|---:|"]
    for stage, mk in gm:
        rule = [v for k, v in mk.items() if next(i for i in gitems if i.id == k).scorer != "rubric"]
        lab = [v for k, v in mk.items() if next(i for i in gitems if i.id == k).scorer == "rubric"]
        allv = list(mk.values())
        lo, hi = wilson_interval(sum(allv), len(allv))
        c = clustered_se([mk[k] for k in mk], [cl[k] for k in mk])
        L.append(f"| {stage} | {sum(rule)} / {len(rule)} | {sum(lab)} / {len(lab)} | {sum(allv)} / {len(allv)} "
                 f"({sum(allv) / len(allv):.3f}) | [{lo:.3f}, {hi:.3f}] | {c['clustered_se']:.4f} | {c['design_effect']:.2f} |")

    citems = load_jsonl(c_items)
    first = {}
    for it in citems:
        first.setdefault(it.cluster, it.id)
    distinct = set(first.values())
    cm = [(load_run(d)[0]["stage"], item_marks(citems, load_run(d)[1])) for d in c_runs]

    rows = []
    for name, marks, ids in (("golden", gm, None), ("C distinct", cm, distinct)):
        for (sa, ma), (sb, mb) in zip(marks, marks[1:]):
            keys = sorted(set(ma) & set(mb) if ids is None else set(ma) & set(mb) & ids)
            d = paired_difference([ma[k] for k in keys], [mb[k] for k in keys])
            t = mcnemar_exact(d["b"], d["c"], n=d["n"])
            rows.append((name, sa, sb, d, t))
    h = holm([t["p"] for *_, t in rows], alpha)
    L += ["", "## The declared family: adjacent checkpoints", "",
          "| item set | comparison | n | before → after | b vs c | Δ | exact p | Holm-adjusted | decision |",
          "|---|---|---:|---|---|---:|---:|---:|---|"]
    for (name, sa, sb, d, t), hh in zip(rows, h):
        before = d["both_right"] + d["c"]
        L.append(f"| {name} | {sa} → {sb} | {d['n']} | {before} → {before + d['b'] - d['c']} | {d['b']} vs {d['c']} | "
                 f"{d['delta']:+.3f} | {t['p']:.4g} | {hh['adjusted']:.4g} | {'reject' if hh['reject'] else 'retain'} |")

    L += ["", "Secondary, not in the family (M4's 150 draws repeat problems; errata E13):", ""]
    for (sa, ma), (sb, mb) in zip(cm, cm[1:]):
        keys = sorted(set(ma) & set(mb))
        d = paired_difference([ma[k] for k in keys], [mb[k] for k in keys])
        L.append(f"- C draws {sa} → {sb}: {d['b']} vs {d['c']} on {d['n']} draws, exact p {mcnemar_exact(d['b'], d['c'])['p']:.4g}")

    n_g = len(gm[0][1])
    pid = [r[3]["b"] + r[3]["c"] for r in rows if r[0] == "golden"]
    L += ["", "## What this size can detect (step 21)", "",
          f"- Golden set, n = {n_g}: unpaired MDE at a ≈ 0.5 is {mde(n_g, 0.5):.3f}; paired MDE at the observed discordance "
          f"rates is {', '.join(f'{mde(n_g, pi_d=max(x, 1) / n_g):.3f}' for x in pid)}. Gaps smaller than these are "
          "reported as not detectable at this size, not as no change.",
          f"- C, {len(distinct)} distinct problems: unpaired MDE at a ≈ 0.5 is {mde(len(distinct), 0.5):.3f}."]
    if agree:
        ki, kj = agree["kappa_intra"], agree.get("kappa_judge")
        L += ["", "## Labels and the judge (step 23)", "",
              f"- κ between the two labelling passes (intra-rater): {ki['kappa']:.3f} on {agree['n']} outputs "
              f"(p_o {ki['p_o']:.3f}, p_e {ki['p_e']:.3f}).",
              f"- κ between the judge ({agree['judge'].get('kind')}) and the final labels: "
              f"{kj['kappa']:.3f}." if kj else "- judge κ: not computed.",
              "- Agreement between two different people was not measured; the judge's grades are a check, never a "
              "replacement for the final labels."]
    for name, path in (("Mini-arena (steps 14–15)", arena), ("Self-preference (step 12)", selfpref)):
        if os.path.exists(path):
            r = json.load(open(path))
            L += ["", f"## {name}", ""]
            if "elo" in r:
                L += [f"- {r['n_battles']} battles, judge {r['judge'].get('kind')}; Elo (anchor {r['models'][0]} = 1000): "
                      + "; ".join(f"{m} {r['elo'][m]:.0f} [{r['ci'][m][0]:.0f}, {r['ci'][m][1]:.0f}]" for m in r["models"])]
            else:
                s = r["result"]
                L += [f"- SP {s['sp']:.2f} on {s['n_human_ties']} reader ties, exact p {s['p']:.3f}; own {r['source']['own']}, "
                      f"other {r['source']['other']}" + (" (reader SIMULATED)" if r.get("simulated_human") else "")]
    L += ["", "## Flags", ""] + ([f"- {f}" for f in flags] if flags else ["- none"])
    text = "\n".join(L) + "\n"
    open(os.path.join(out, "report.md"), "w").write(text)
    return text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden-runs", nargs="+", required=True, help="one run directory per checkpoint, in order")
    ap.add_argument("--c-runs", nargs="+", required=True, help="the same checkpoints on C's items, same order")
    ap.add_argument("--golden-items", default="eval/golden/private/items.jsonl")
    ap.add_argument("--c-items", required=True)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--redeclare", action="store_true")
    ap.add_argument("--private", default="eval/golden/private", help="labels and agreement (smoke: eval/golden/private/smoke)")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--arena", default="eval_out/arena/arena.json")
    ap.add_argument("--selfpref", default="eval_out/selfpref/selfpref.json")
    a = ap.parse_args()
    print(build(a.golden_runs, a.c_runs, a.golden_items, a.c_items, alpha=a.alpha, redeclare=a.redeclare,
                private=a.private, out=a.out, arena=a.arena, selfpref=a.selfpref))


if __name__ == "__main__":
    main()
