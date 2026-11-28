"""app/validate.py — M10 Stage 2: the item-set audit (chapter step 26).

  audit()   re-derives every truth from the ledger, re-checks uniqueness and the
            overlap cap, checks the canary, and counts what is wrong. It returns
            counts and distributions only: no question, record or answer.

The command line writes the audit to <private>/audit.json, fills hand-written
items' truths from the ledger, records SHA-256 hashes of the item files in
<private>/manifest.json, checks that the private directory is git-ignored, and
exits non-zero if any check fails. Publish the printed hash (a commit message
is enough) before running any configuration on the items (M7's protocol).

Usage (from the repo root):
  python -m app.validate --corpus app_out --private app/private
  python -m app.validate --corpus app_out_smoke --private app/private/smoke
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import statistics as st
import subprocess
import sys
from collections import Counter

from app.items import ASKABLE, OVERLAP_CAP, Item, category, count, identity_counts, load_jsonl, overlap, save_jsonl


def fill_truth(items: list[Item], led: dict[str, dict]) -> Counter:
    """Hand-written items name a record and a field; their truth is read here."""
    out = Counter()
    for it in items:
        if it.kind != "handwritten":
            continue
        if it.question == "TODO" or it.truth_id == "TODO":
            out["todo"] += 1
        elif it.truth_id not in led:
            out["unknown record"] += 1
        elif it.field not in ASKABLE:
            out["unknown field"] += 1
        elif led[it.truth_id].get(it.field) is None:
            out["field has no single value for that record"] += 1
        else:
            it.truth = led[it.truth_id][it.field]
            out["filled"] += 1
    return out


def audit(items: list[Item], rows: list[dict], led: dict[str, dict], canary: str | None = None) -> dict:
    text = {r["id"]: r["text"] for r in rows}
    uniq = identity_counts(led)
    rep = dict(n=len(items), by_kind=dict(Counter(it.kind for it in items)),
               by_field=dict(Counter(f"{it.kind}/{it.field}" for it in items)))
    fail = Counter()
    ovs = []
    canaries = Counter(it.meta.get("canary") for it in items)
    for it in items:
        if it.kind == "handwritten" and it.question == "TODO":
            continue
        if it.kind == "counting":
            ids = count(led, it.meta["filter"])
            if ids != sorted(it.truth_ids) or len(ids) != it.truth:
                fail["counting truth differs from the ledger"] += 1
            continue
        if it.truth_id not in led:
            fail["truth record not in corpus"] += 1
            continue
        row = led[it.truth_id]
        if it.kind in ("single", "handwritten") and it.truth != row.get(it.field):
            fail["truth differs from the ledger"] += 1
        if it.kind in ("single", "free_text"):
            cat = category(row)
            if uniq[(row["brand"].casefold(), cat)] != 1:
                fail["identifying attributes not unique"] += 1
        o = overlap(it.question, text[it.truth_id])
        ovs.append(o)
        if it.kind != "handwritten" and o > OVERLAP_CAP:
            fail["overlap above cap"] += 1
        if it.kind == "handwritten" and o > OVERLAP_CAP:
            fail["hand-written overlap above cap (rephrase)"] += 1
        if it.kind == "free_text" and len(it.rubric) < 2:
            fail["rubric too short"] += 1
    q = Counter(it.question for it in items if it.question != "TODO")
    rec = Counter(it.truth_id for it in items if it.truth_id and it.truth_id != "TODO" and it.kind != "counting")
    fail["duplicate questions"] += sum(k - 1 for k in q.values() if k > 1)
    fail["records used by more than one item"] += sum(k - 1 for k in rec.values() if k > 1)
    if len(canaries) != 1 or (canary is not None and canary not in canaries):
        fail["canary missing or inconsistent"] += 1
    bins = Counter(min(10, int(-(-o * 10 // 1))) for o in ovs)          # ceil: bin b holds ((b-1)/10, b/10]
    rep.update(
        overlap=dict(n=len(ovs), mean=round(st.mean(ovs), 3) if ovs else None,
                     median=round(st.median(ovs), 3) if ovs else None, max=round(max(ovs), 3) if ovs else None,
                     histogram={("0" if b == 0 else f"{(b - 1) / 10:.1f}-{b / 10:.1f}"): bins[b] for b in range(11) if bins[b]}),
        truth_values=dict(Counter(type(it.truth).__name__ for it in items if it.kind == "single")),
        counting_truths=sorted(it.truth for it in items if it.kind == "counting"),
        failures={k: v for k, v in fail.items() if v},
    )
    return rep


def sha256(path: str) -> str:
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def git_ignored(path: str) -> str:
    """'ignored', 'NOT IGNORED' or 'not a git repository' — the private files must never be committed."""
    if not shutil.which("git"):
        return "git not installed"
    r = subprocess.run(["git", "check-ignore", "-q", path], capture_output=True)
    return {0: "ignored", 1: "NOT IGNORED"}.get(r.returncode, "not a git repository")


if __name__ == "__main__":
    from app.corpus import load_corpus                                   # noqa: PLC0415
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--private", required=True)
    ap.add_argument("--require-handwritten", action="store_true", help="fail while any hand-written slot is TODO")
    a = ap.parse_args()
    rows, led = load_corpus(a.corpus)
    ipath, hpath = os.path.join(a.private, "items.jsonl"), os.path.join(a.private, "handwritten.jsonl")
    items = load_jsonl(ipath)
    hand = load_jsonl(hpath) if os.path.exists(hpath) else []
    hw = fill_truth(hand, led)
    if hand:
        save_jsonl(hand, hpath)
    cpath = os.path.join(a.private, "canary.txt")
    canary = ("M10-CANARY-" + open(cpath).read().strip()) if os.path.exists(cpath) else None
    rep = audit(items + hand, rows, led, canary)
    rep["handwritten"] = dict(hw)
    rep["git"] = git_ignored(ipath)
    hashes = {os.path.basename(p): sha256(p) for p in (ipath, hpath) if os.path.exists(p)}
    combined = hashlib.sha256("".join(hashes[k] for k in sorted(hashes)).encode()).hexdigest()
    json.dump(dict(files=hashes, combined=combined, corpus_sha256=json.load(
        open(os.path.join(a.corpus, "corpus_manifest.json")))["corpus_sha256"]),
        open(os.path.join(a.private, "manifest.json"), "w"), indent=1)
    json.dump(rep, open(os.path.join(a.private, "audit.json"), "w"), indent=1)
    print(f"items {rep['n']}: " + ", ".join(f"{k} {v}" for k, v in sorted(rep["by_kind"].items())))
    print("by kind/field: " + ", ".join(f"{k} {v}" for k, v in sorted(rep["by_field"].items())))
    o = rep["overlap"]
    print(f"overlap with the truth record (cap {OVERLAP_CAP}): n {o['n']}  mean {o['mean']}  median {o['median']}"
          f"  max {o['max']}  histogram {o['histogram']}")
    print(f"counting truths: {rep['counting_truths']}")
    print(f"hand-written slots: {dict(hw) or 'none'}")
    print(f"private directory: {rep['git']}")
    print(f"failures: {rep['failures'] or 'none'}")
    print(f"sha256 (items.jsonl + handwritten.jsonl): {combined}")
    bad = bool(rep["failures"]) or rep["git"] == "NOT IGNORED" or (a.require_handwritten and hw.get("todo"))
    print("AUDIT " + ("FAILED" if bad else "PASSED") + f" -> {a.private}/audit.json, {a.private}/manifest.json")
    sys.exit(1 if bad else 0)
