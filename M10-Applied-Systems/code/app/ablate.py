"""app/ablate.py — M10 Stage 8: one change at a time, paired, corrected (chapter steps 27, 36, 42).

  compare()   each changed configuration against the base on the same program-keyed items:
              R, A, b, c, Δ = (b − c)/n, the exact paired p-value (M7's eval/stats.py::mcnemar_exact),
              the paired MDE at that comparison's discordance, the change in median latency, and
              Holm's decisions over the family (M7's eval/stats.py::holm)
  k_sweep()   the same comparison for runs that differ only in k, with tokens and dollars per question

The family is declared by the command: every run named after --runs is one comparison,
and Holm is applied over exactly those. Positive Δ means the base configuration is better.

Usage (from the repo root):
  python -m app.ablate --private app/private --base app/private/runs/full \\
      --runs app/private/runs/fixed app/private/runs/norerank app/private/runs/dense_only app/private/runs/lexical_only
  python -m app.ablate --private app/private --base app/private/runs/full --k-sweep app/private/runs/k2 app/private/runs/k10
  python -m app.ablate --chapter        # step 27's table, recomputed from its b and c
"""
from __future__ import annotations

import argparse
import statistics as st

from app.items import load_all
from app.run import load_run
from app.score import three_scores

RETRIEVAL = ("route", "embed", "lexical", "dense", "fuse", "rerank", "select")


def marks(items, recs) -> dict[str, dict]:
    """id -> {R, A, C} on the program-keyed items present in the run."""
    by = {r["id"]: r for r in recs}
    return {i.id: three_scores(i, by[i.id]) for i in items if i.kind == "single" and i.id in by}


def _median_ms(recs, parts=None) -> float:
    return st.median(sum(v for k, v in r["timings_ms"].items() if parts is None or k in parts) for r in recs)


def paired(base: dict[str, dict], other: dict[str, dict], key: str = "A") -> dict:
    """b: right with the base only; c: right with the change only; on the shared items."""
    from eval.stats import mcnemar_exact, mde                               # noqa: PLC0415
    ids = sorted(set(base) & set(other))
    b = sum(base[i][key] == 1 and other[i][key] == 0 for i in ids)
    c = sum(base[i][key] == 0 and other[i][key] == 1 for i in ids)
    n = len(ids)
    return dict(n=n, b=b, c=c, delta=(b - c) / n if n else 0.0, p=mcnemar_exact(b, c)["p"],
                mde=mde(n, pi_d=(b + c) / n) if n and b + c else float("nan"))


def compare(private: str, base_dir: str, run_dirs: list[str], alpha: float = 0.05) -> list[dict]:
    from eval.stats import holm                                             # noqa: PLC0415
    items = load_all(private)
    bman, brecs = load_run(base_dir)
    base = marks(items, brecs)
    rows = [dict(name=bman["config"]["name"], R=sum(m["R"] for m in base.values()), A=sum(m["A"] for m in base.values()),
                 n=len(base), latency=_median_ms(brecs), retrieval_ms=_median_ms(brecs, RETRIEVAL),
                 tokens=_tokens(bman, brecs), cost=bman["cost"] / max(1, len(brecs)), base=True)]
    for d in run_dirs:
        man, recs = load_run(d)
        m = marks(items, recs)
        pr = paired(base, m)
        rows.append(dict(name=man["config"]["name"], R=sum(x["R"] for x in m.values()), A=sum(x["A"] for x in m.values()),
                         latency=_median_ms(recs), retrieval_ms=_median_ms(recs, RETRIEVAL), tokens=_tokens(man, recs),
                         cost=man["cost"] / max(1, len(recs)), base=False, **pr))
    tests = [r for r in rows if not r["base"]]
    for r, h in zip(tests, holm([r["p"] for r in tests], alpha)):
        r.update(holm_adjusted=h["adjusted"], threshold=h["threshold"], reject=h["reject"])
    return rows


def _tokens(man, recs) -> float:
    return man["usage"]["input_tokens"] / max(1, len(recs))


def k_sweep(private: str, base_dir: str, run_dirs: list[str], alpha: float = 0.05) -> list[dict]:
    """Step 36: runs that differ only in k. The comparison is compare()'s; what is added is
    each k's measured prompt tokens and dollars per question, the other side of the trade."""
    rows = compare(private, base_dir, run_dirs, alpha)
    for r, d in zip(rows, [base_dir] + list(run_dirs)):
        r["k"] = load_run(d)[0]["config"]["k"]
    return rows


def print_table(rows: list[dict], with_k: bool = False) -> None:
    b = rows[0]
    print(f"base: {b['name']} on {b['n']} program-keyed items; family of {len(rows) - 1} comparisons, Holm at α 0.05")
    head = "| configuration |" + (" k |" if with_k else "") + " R@k | A | b | c | Δ | exact p | paired MDE | Holm | median latency | retrieval part |" \
        + (" input tokens / q | $ / q |" if with_k else "")
    print("\n" + head)
    print("|" + "---|" * (head.count("|") - 1))
    for r in rows:
        k = f" {r['k']} |" if with_k else ""
        tail = f" {r['tokens']:,.0f} | {r['cost']:.6f} |" if with_k else ""
        if r["base"]:
            print(f"| {r['name']} (base) |{k} {r['R']} | {r['A']} | — | — | — | — | — | — | {r['latency']:,.0f} ms |"
                  f" {r['retrieval_ms']:,.1f} ms |{tail}")
        else:
            print(f"| {r['name']} |{k} {r['R']} | {r['A']} | {r['b']} | {r['c']} | {r['delta']:+.3f} | {r['p']:.2g} |"
                  f" {r['mde']:.3f} | {'reject' if r['reject'] else 'retain'} at {r['threshold']:.4f} |"
                  f" {r['latency'] - b['latency']:+,.0f} ms | {r['retrieval_ms'] - b['retrieval_ms']:+,.1f} ms |{tail}")
    for r in rows[1:]:
        verdict = ("established" if r["reject"] else
                   f"not established (|Δ| {abs(r['delta']):.3f} vs MDE {r['mde']:.3f}: "
                   + ("below what this item set can resolve)" if abs(r["delta"]) < r["mde"] else "Holm stopped earlier)"))
        print(f"  {r['name']}: Δ {r['delta']:+.3f} — {verdict}")


def chapter() -> None:
    """Step 27's table from its b and c: exact p, MDE, Holm."""
    from eval.stats import holm, mcnemar_exact, mde                         # noqa: PLC0415
    rows = [("fixed 256-token windows", 31, 8, "0.00029", "0.058"), ("no reranker", 19, 8, "0.052", "0.049"),
            ("vector search only", 13, 6, "0.167", "0.041"), ("keyword search only", 45, 7, "7.0e-08", "0.067")]
    ps = [mcnemar_exact(b, c)["p"] for _, b, c, _, _ in rows]
    for (name, b, c, pc, mc), p, h in zip(rows, ps, holm(ps)):
        print(f"step 27  {name:24s} b {b} c {c}  Δ {(b - c) / 300:+.3f}  p {p:.2g} [{pc}]  MDE {mde(300, pi_d=(b + c) / 300):.3f}"
              f" [{mc}]  Holm {'reject' if h['reject'] else 'retain'}")
    print("         [Holm: keyword-only and fixed windows rejected; no reranker and vector-only retained]")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chapter", action="store_true")
    ap.add_argument("--private")
    ap.add_argument("--base")
    ap.add_argument("--runs", nargs="+")
    ap.add_argument("--k-sweep", nargs="+")
    a = ap.parse_args()
    if a.chapter:
        chapter()
    if a.runs:
        print_table(compare(a.private, a.base, a.runs))
    if a.k_sweep:
        print_table(k_sweep(a.private, a.base, a.k_sweep), with_k=True)
