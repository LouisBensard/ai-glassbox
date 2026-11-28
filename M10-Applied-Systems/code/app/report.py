"""app/report.py — M10 Stage 7: the report on one or more runs (chapter steps 24, 25, 37).

For each run: the three exact scores with Wilson intervals on the program-keyed
items (and separately on the hand-written and counting items), the free-text
items' judge marks and the judge's agreement with human labels, the two-by-two
with its decomposition and headroom, what the answer check caught, latency per
component (median and 95th percentile) and the token bill.

Items are never printed by default. Each cell of the two-by-two is written, item
by item, to <private>/report/<run>/cells.md for reading on this machine (step 25's
error analysis); --show-cells prints it here instead. Never paste it into a chat.

Usage (from the repo root):
  python -m app.report --private app/private --runs app/private/runs/full app/private/runs/threshold
  python -m app.report label --private app/private --run app/private/runs/full --pass 1     # free-text labelling
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import statistics as st
import sys

from app.check import parse_output
from app.items import load_all
from app.run import load_run
from app.score import grade_free_text, headroom, kappa, stub_truth, summarise, three_scores, two_by_two

COMPONENTS = ("route", "embed", "lexical", "dense", "fuse", "rerank", "select", "assemble", "generate", "check")


def p95(v: list[float]) -> float:
    s = sorted(v)
    return s[min(len(s) - 1, max(0, int(round(0.95 * len(s))) - 1))]


def latency(recs: list[dict]) -> dict:
    out = {}
    for c in COMPONENTS:
        v = [r["timings_ms"][c] for r in recs if c in r["timings_ms"]]
        if v:
            out[c] = (st.median(v), p95(v))
    tot = [sum(r["timings_ms"].values()) for r in recs]
    out["total"] = (st.median(tot), p95(tot))
    return out


def judge_marks(items, recs, run_dir: str, stub: bool) -> tuple[dict, str]:
    """Free-text items through M7's judge, cached in <run>/judge.json so a rerun is not billed again."""
    path = os.path.join(run_dir, "judge.json")
    if os.path.exists(path):
        d = json.load(open(path))
        return d["marks"], d["judge"]
    from eval.judge import get_judge                                       # noqa: PLC0415
    judge = get_judge(force_stub=stub, stub_kwargs=dict(truth=stub_truth))
    marks = grade_free_text(items, {r["id"]: r for r in recs}, judge)
    kind = judge.describe().get("model", judge.kind)
    json.dump(dict(judge=kind, marks=marks), open(path, "w"), indent=1)
    return marks, kind


def write_cells(items, recs, rows, path: str) -> dict:
    """Step 25's error analysis: every item of every cell, with what the stack saw and said."""
    by = {r["id"]: r for r in recs}
    it = {i.id: i for i in items}
    names = {(1, 1): "hit, right", (1, 0): "hit, wrong  (retrieval good, answer bad)", (0, 1): "miss, right",
             (0, 0): "miss, wrong"}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    counts = {}
    with open(path, "w", encoding="utf-8") as f:
        f.write("# Two-by-two cells — PRIVATE: contains items; never commit or paste into a chat\n")
        for key, name in names.items():
            cell = [r for r in rows if r["kind"] == "single" and (r["R"], r["A"]) == key]
            counts[name] = len(cell)
            f.write(f"\n## {name}: {len(cell)}\n")
            for r in cell:
                rec, i = by[r["id"]], it[r["id"]]
                p = parse_output(rec["output"])
                f.write(f"\n- **{i.id}** ({i.field}) {i.question}\n  truth {i.truth!r} in {i.truth_id}; answer "
                        f"{p['answer']!r} citing {p['sources']}; C {r['C']}; check {rec['check']['reason']}\n"
                        f"  context {rec['context_records']}; shortlist head {rec['trace'].get('shortlist', [])[:5]}\n")
    return counts


def _line(name: str, s: dict) -> str:
    return (f"| {name} | {s['x']} / {s['n']} | {s['rate']:.3f} | [{s['lo']:.3f}, {s['hi']:.3f}] |")


def report(private: str, run_dirs: list[str], show_cells: bool = False, stub_judge: bool = False) -> dict:
    items = load_all(private)
    out = {}
    for rd in run_dirs:
        man, recs = load_run(rd)
        name = man["config"]["name"]
        by = {r["id"]: r for r in recs}
        rows = [three_scores(i, by[i.id]) for i in items if i.id in by]
        single = [r for r in rows if r["kind"] == "single"]
        c = man["config"]
        print(f"\n=== run {name}: lexical {c['lexical']}, dense {c['dense']} ({man.get('embedder', '-')}), rerank "
              f"{c['rerank']} ({man.get('reranker', '-')}), m {c['m']}, k {c['k']}, τ {c['tau']} ({c['rule']}), "
              f"order {c['order']}; generator {man['generator']}; chunks {os.path.basename(man['chunks'])}")
        print(f"\nprogram-keyed items (n = {len(single)})\n\n| score | right | rate | Wilson 95% |\n|---|---:|---:|---|")
        s = summarise(single)
        for k, lab in (("R", f"retrieval, R@{c['k']}"), ("A", "answer, A"), ("C", "citation, C")):
            print(_line(lab, s[k]))
        for kind, lab in (("handwritten", "hand-written"), ("counting", "counting")):
            sub = [r for r in rows if r["kind"] == kind]
            if sub:
                ss = summarise(sub)
                print(f"{lab} items (n = {len(sub)}): " + "; ".join(f"{k} {v['x']}/{v['n']} [{v['lo']:.2f}, {v['hi']:.2f}]"
                                                                   for k, v in ss.items()))
        marks, judge = judge_marks(items, recs, rd, stub_judge)
        if marks:
            passed = sum(m["label"] == "pass" for m in marks.values())
            labs = {n: json.load(open(p)) for n in (1, 2) for p in [os.path.join(rd, f"labels_pass{n}.json")]
                    if os.path.exists(p)}
            agree = ""
            if 1 in labs and 2 in labs:
                ids = sorted(set(labs[1]) & set(labs[2]))
                agree = (f"; κ pass 1 vs pass 2 {kappa([labs[1][i] for i in ids], [labs[2][i] for i in ids]):.2f}"
                         f"; κ judge vs pass 2 {kappa([marks[i]['label'] for i in ids if i in marks], [labs[2][i] for i in ids if i in marks]):.2f}")
            else:
                agree = "; judge agreement NOT YET MEASURED: label the free-text items twice first (README, Stage 7)"
            print(f"free-text items (n = {len(marks)}): judge ({judge}) passes {passed}{agree}")
        t = two_by_two(single)
        h = headroom(t)
        print(f"\ntwo-by-two (program-keyed)\n\n| | right | wrong | total |\n|---|---:|---:|---:|\n"
              f"| hit | {t['n11']} | {t['n10']} | {t['hits']} |\n| miss | {t['n01']} | {t['n00']} | {t['misses']} |\n"
              f"| total | {t['n11'] + t['n01']} | {t['n10'] + t['n00']} | {t['n']} |")
        f = lambda x: "—" if x is None else f"{x:.3f}"                     # noqa: E731
        print(f"\nP(right | hit) {f(t['p_right_hit'])}, P(right | miss) {f(t['p_right_miss'])}; "
              f"recomposed Ā {h['recomposed']:.3f} = measured {h['a_bar']:.3f}")
        print(f"headroom: retrieval ≈ {h['retrieval']:.1f} items (+{100 * h['retrieval_points']:.1f} points), "
              f"generation = {h['generation']} items (+{100 * h['generation_points']:.1f} points)")
        mr = [r for r in single if r["R"] == 0 and r["A"] == 1]
        print(f"miss, right: {len(mr)}, of which citing the truth record: {sum(r['C'] for r in mr)}")
        caught = sum(1 for r in single if not by[r["id"]]["check"]["passed"])
        passed_wrong = sum(1 for r in single if by[r["id"]]["check"]["passed"] and r["A"] == 0 and not r["abstained"])
        print(f"answer check: failed (marked 'could not be verified') {caught}; passed but wrong {passed_wrong}; "
              f"abstained {sum(r['abstained'] for r in single)}")
        lat = latency(recs)
        print("\nlatency, ms (median / p95): " + ", ".join(f"{k} {v[0]:.1f} / {v[1]:.1f}" for k, v in lat.items()))
        u = man["usage"]
        print(f"tokens: in {u['input_tokens']:,}, out {u['output_tokens']:,}{' (ESTIMATED: stub generator)' if u['estimated'] else ''};"
              f" cost ${man['cost']:.4f} for {man['n_items']} items = ${man['cost'] / max(1, man['n_items']):.6f} per question")
        cells = os.path.join(private, "report", name, "cells.md")
        counts = write_cells(items, recs, rows, cells)
        print(f"cells written for reading on this machine: {cells} ({', '.join(f'{k.split(' (')[0]} {v}' for k, v in counts.items())})")
        if show_cells:
            print(open(cells, encoding="utf-8").read())
        out[name] = dict(scores=s, two_by_two=t, headroom=h, latency=lat, cost=man["cost"], n_items=man["n_items"],
                         retrieval_good_answer_bad=t["n10"])
    json.dump(out, open(os.path.join(private, "report", "summary.json"), "w"), indent=1, default=str)
    return out


def label(private: str, run_dir: str, n: int, simulate: bool = False, force: bool = False) -> None:
    """M7's labelling protocol, on the free-text items only: two passes at least a
    day apart, outputs shown without the configuration's name. 'p' pass, 'f' fail,
    'q' save and quit."""
    import hashlib                                                         # noqa: PLC0415
    items = [i for i in load_all(private) if i.kind == "free_text"]
    _, recs = load_run(run_dir)
    by = {r["id"]: r for r in recs}
    path = os.path.join(run_dir, f"labels_pass{n}.json")
    if n == 2 and not (simulate or force):
        p1 = os.path.join(run_dir, "labels_pass1.json")
        if not os.path.exists(p1):
            raise SystemExit("label pass 1 first")
        if (dt.datetime.now().timestamp() - os.path.getmtime(p1)) < 86400:
            raise SystemExit("pass 2 must wait a day after pass 1 (M7's protocol); --force to override, recorded")
    labels = json.load(open(path)) if os.path.exists(path) else {}
    for it in sorted(items, key=lambda i: hashlib.sha256(f"{n}{i.id}".encode()).hexdigest()):
        if it.id in labels or it.id not in by:
            continue
        ans = parse_output(by[it.id]["output"])["answer"] or ""
        if simulate:                                    # smoke only: the stub truth with 10% of labels flipped
            ok = stub_truth(it.question, ans, dict(rubric=it.rubric))
            flip = int(hashlib.sha256(f"{n}/{it.id}".encode()).hexdigest()[:8], 16) / 16 ** 8 < 0.1
            labels[it.id] = "pass" if ok != flip else "fail"
            continue
        print(f"\nQuestion: {it.question}\nAnswer: {ans}\nRubric (every criterion must hold):")
        for k, c in enumerate(it.rubric, 1):
            print(f"  {k}. {c['criterion']}")
        while (x := input("p / f / q > ").strip().lower()) not in ("p", "f", "q"):
            pass
        if x == "q":
            break
        labels[it.id] = "pass" if x == "p" else "fail"
    labels_meta = dict(labels)
    json.dump(labels_meta, open(path, "w"), indent=1)
    if force:
        json.dump(dict(forced=True, at=dt.datetime.now().isoformat()), open(path + ".forced", "w"))
    print(f"pass {n}: {len(labels)} of {len(items)} free-text items labelled -> {path}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "label":
        ap = argparse.ArgumentParser(prog="app.report label")
        ap.add_argument("--private", required=True)
        ap.add_argument("--run", required=True)
        ap.add_argument("--pass", dest="n", type=int, required=True, choices=[1, 2])
        ap.add_argument("--simulate", action="store_true", help="smoke only: labels from the stub's truth")
        ap.add_argument("--force", action="store_true")
        a = ap.parse_args(sys.argv[2:])
        label(a.private, a.run, a.n, a.simulate, a.force)
    else:
        ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
        ap.add_argument("--private", required=True)
        ap.add_argument("--runs", nargs="+", required=True)
        ap.add_argument("--show-cells", action="store_true")
        ap.add_argument("--stub-judge", action="store_true")
        a = ap.parse_args()
        os.makedirs(os.path.join(a.private, "report"), exist_ok=True)
        report(a.private, a.runs, a.show_cells, a.stub_judge)
