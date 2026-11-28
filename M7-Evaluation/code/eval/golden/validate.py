"""minigpt/eval/golden/validate.py — M7 Stage 6: the rules a golden set must obey (chapter §7.1, §7.2).

Each rule passes or fails without opinion; the file is accepted only if all pass. On
acceptance the file's SHA-256 is printed and written to <dir>/items.sha256 — publish the hash,
never the items.

  R1  layout       60 items, three per probe, each in the probe's family with that family's scorer
  R2  key/rubric   every item has a reference (or format spec) or a rubric of 2-4 criteria with examples
  R3  variants     every exact-match reference lists at least one accepted variant
  R4  finished     no TODO left anywhere
  R5  no repeats   no item repeats a probe, a public example or another item (exact or MinHash J >= 0.75)
  R6  twin-free    every arithmetic step is untrained by M4 in either order; key = the computed result;
                   two items in the trained template and one reworded per arithmetic probe
  R7  provenance   one canary, the same in every item; a written date (after --after, if given)
  R8  expectation  meta.expected stated for every item
  R9  not smoke    no smoke items (unless --allow-smoke)
  R10 private      the file sits in eval/golden/private/, which .gitignore excludes
  R11 clean        no item has a 13-gram in, or a MinHash near-duplicate among, the training data scanned

Usage (from the repo root):
  python eval/golden/validate.py                                   # smoke corpora + the generator split
  python eval/golden/validate.py --fineweb data_fw --alpaca data_pt/alpaca.parquet \\
      --ultrafeedback data_pt/ultrafeedback_train_prefs.parquet    # the real training data
  python eval/golden/validate.py --items eval/golden/private/items.jsonl --allow-smoke   # smoke path
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from eval.contamination import corpus_iter, near_duplicates, ngram_index, ngram_report, ngram_scan  # noqa: E402
from eval.golden.draft import LAYOUT, TODO, step_twin_free  # noqa: E402
from eval.items import file_sha256, from_probes  # noqa: E402
from eval.scorers import normalise  # noqa: E402

EXAMPLES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "examples.jsonl")


def _key_of(ops) -> int:
    x, op, y = ops[-1]
    return x + y if op == "+" else x - y if op == "-" else x * y


def check(items: list[dict], path: str, *, allow_smoke: bool = False, after: str | None = None,
          corpora: list[tuple[str, str | None]] = (), max_operand: int = 99) -> list[tuple[str, bool, str]]:
    res = []
    by_probe = Counter(it.get("cluster") for it in items)
    bad = [it["id"] for it in items if LAYOUT.get(it.get("cluster"), (None, None)) != (it.get("family"), it.get("scorer"))]
    res.append(("R1 layout", len(items) == 60 and all(by_probe[p] == 3 for p in LAYOUT) and not bad,
                f"{len(items)} items; probes with != 3 items: {[p for p in LAYOUT if by_probe[p] != 3]}; wrong family/scorer: {bad}"))

    def has_key(it):
        s, m = it["scorer"], it.get("meta", {})
        if s in ("exact", "first_integer"):
            return bool(it.get("reference"))
        if s == "format_json":
            return isinstance(m.get("keys"), list) and len(m["keys"]) >= 1 and all(isinstance(k, str) for k in m["keys"])
        if s == "format_lines":
            return isinstance(m.get("n"), int) and isinstance(m.get("prefix"), str)
        r = it.get("rubric") or []
        return 2 <= len(r) <= 4 and all(isinstance(c, dict) and all(c.get(f) for f in ("criterion", "pass_example", "fail_example"))
                                        for c in r)
    nok = [it["id"] for it in items if not has_key(it)]
    res.append(("R2 key or rubric", not nok, f"missing: {nok}"))
    nov = [it["id"] for it in items if it["scorer"] == "exact" and not it.get("accepted")]
    res.append(("R3 accepted variants", not nov, f"exact items without variants: {nov}"))
    todo = [it["id"] for it in items if TODO in json.dumps(it)]
    res.append(("R4 no TODO", not todo, f"{len(todo)} items still contain TODO"))

    probes = [p.prompt for p in from_probes()]
    examples = [json.loads(l)["prompt"] for l in open(EXAMPLES, encoding="utf-8") if l.strip()]
    texts = [it["prompt"] for it in items]
    seen, dup = {}, []
    for it in items:
        n = normalise(it["prompt"])
        if n in seen or n in {normalise(t) for t in probes + examples}:
            dup.append(it["id"])
        seen[n] = it["id"]
    outside = probes + examples
    nd_ids = sorted({items[i]["id"] for i, r, j, fl in near_duplicates(texts, outside, candidates_only=0.75) if fl} |
                    {items[i]["id"] for i, r, j, fl in near_duplicates(texts, texts, candidates_only=0.75) if fl and i != r})
    res.append(("R5 no repeats", not dup and not nd_ids, f"exact repeats: {dup}; near-duplicates (J >= 0.75): {nd_ids}"))

    arith = [it for it in items if it["family"] == "arithmetic"]
    tw, key, form = [], [], []
    for it in arith:
        ops = it.get("meta", {}).get("ops") or []
        if not ops or not all(step_twin_free(int(x), op, int(y), max_operand) for x, op, y in ops):
            tw.append(it["id"])
        elif str(_key_of(ops)) != str(it.get("reference")):
            key.append(it["id"])
    for p in (q for q in LAYOUT if LAYOUT[q][0] == "arithmetic"):
        forms = Counter(it.get("meta", {}).get("form") for it in arith if it["cluster"] == p)
        if forms != Counter({"template": 2, "reworded": 1}):
            form.append(p)
    res.append(("R6 twin-free arithmetic", not tw and not key and not form,
                f"trained step or no ops: {tw}; key != computed: {key}; probes without 2 template + 1 reworded: {form}"))

    canaries = {it.get("meta", {}).get("canary") for it in items}
    dates = [it.get("meta", {}).get("written") for it in items]
    okd = all(isinstance(d, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", d) for d in dates) and \
        (after is None or all(d >= after for d in dates))
    okc = len(canaries) == 1 and None not in canaries and "EXAMPLE" not in next(iter(canaries), "EXAMPLE")
    res.append(("R7 canary and date", okc and okd, f"distinct canaries {len(canaries)}; dates ok {okd}"
                + (f" (all on or after {after})" if after else "")))
    noexp = [it["id"] for it in items if not it.get("meta", {}).get("expected")]
    res.append(("R8 expectation stated", not noexp, f"missing meta.expected: {noexp}"))
    smoke = sum(bool(it.get("meta", {}).get("smoke")) for it in items)
    res.append(("R9 not smoke", allow_smoke or smoke == 0, f"{smoke} smoke items" + (" (allowed)" if allow_smoke and smoke else "")))

    rel = os.path.relpath(os.path.abspath(path), ROOT)
    gi = os.path.join(ROOT, ".gitignore")
    ignored = os.path.exists(gi) and "eval/golden/private/" in open(gi).read().splitlines()
    res.append(("R10 private", rel.startswith("eval/golden/private" + os.sep) and ignored,
                f"path {rel}; .gitignore excludes eval/golden/private/: {ignored}"))

    scan_texts = [it["prompt"] + " " + (it.get("reference") or "") for it in items]
    idx = ngram_index(scan_texts, 13)
    dirty, scanned = set(), []
    recs = []
    for kind, p in corpora:
        rep = ngram_report(idx, ngram_scan(idx, corpus_iter(kind, p)))
        dirty |= {items[k]["id"] for k, f in enumerate(rep["f"]) if f}
        scanned.append(f"{kind} ({rep['n_docs']:,} docs)")
        if kind in ("alpaca", "ultrafeedback", "alpaca-smoke", "prefs-smoke"):
            recs.extend(corpus_iter(kind, p))
    neardup = {items[i]["id"] for i, r, j, fl in near_duplicates(texts, recs) if fl} if recs else set()
    res.append(("R11 clean against training data", not dirty and not neardup,
                f"scanned {', '.join(scanned) or 'nothing'}; {sum(g == 0 for g in idx['n_grams'])} items too short for "
                f"13-grams (the canonical check covers arithmetic); n-gram hits: {sorted(dirty)}; near-duplicates: {sorted(neardup)}"))
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", default="eval/golden/private/items.jsonl")
    ap.add_argument("--allow-smoke", action="store_true")
    ap.add_argument("--after", default=None, help="ISO date items must be written on or after (e.g. the checkpoints' date)")
    ap.add_argument("--max-operand", type=int, default=99)
    ap.add_argument("--fineweb"); ap.add_argument("--alpaca"); ap.add_argument("--ultrafeedback")
    a = ap.parse_args()
    items = [json.loads(l) for l in open(a.items, encoding="utf-8") if l.strip()]
    corpora = [(k, p) for k, p in (("fineweb", a.fineweb), ("alpaca", a.alpaca), ("ultrafeedback", a.ultrafeedback)) if p]
    if not a.alpaca:
        corpora.append(("alpaca-smoke", None))
    if not a.ultrafeedback:
        corpora.append(("prefs-smoke", None))
    corpora.append(("generator", None))
    res = check(items, a.items, allow_smoke=a.allow_smoke, after=a.after, corpora=corpora, max_operand=a.max_operand)
    for name, ok, detail in res:
        print(f"{'PASS' if ok else 'FAIL'}  {name:32s} {detail}")
    if all(ok for _, ok, _ in res):
        sha = file_sha256(a.items)
        open(os.path.join(os.path.dirname(os.path.abspath(a.items)), "items.sha256"), "w").write(sha + "\n")
        print(f"\naccepted. SHA-256 {sha}  (written to {os.path.dirname(a.items)}/items.sha256; publish this, not the items)")
    else:
        print("\nrejected: fix the FAIL lines and run again")
        sys.exit(1)


if __name__ == "__main__":
    main()
