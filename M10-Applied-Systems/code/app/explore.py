"""app/explore.py — M10 Stage 0: look at the recall records before anything reads them (chapter step 7).

Reports size, schema, dates, list lengths, the free-text formats the field
parsers must handle, encoding quirks, duplicates and rendered lengths, then
prints one raw record beside its rendering. Every count is measured on the file
given; nothing here is a model.

Usage (from the repo root):
  python -m app.explore --data data_cpsc/recalls.json
  python -m app.explore --data data_cpsc/recalls.json --show 24006        # one record by recall number
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics as st
from collections import Counter

from app.corpus import (clean, parse_incidents, parse_retailer, parse_title, parse_units, render)
from app.data import LISTS, check_schema, load

WORDS_PER_512_TOKENS = 390        # [ESTIMATE] ~1.3 tokens per word; Stage 1 counts real tokens


def _share(k: int, n: int) -> str:
    return f"{k} / {n} ({k / max(1, n):.1%})"


def _strings(rec: dict):
    """Every string in a record, with the field it came from."""
    for k, v in rec.items():
        if isinstance(v, str):
            yield k, v
        elif isinstance(v, list):
            for x in v:
                if isinstance(x, dict):
                    for kk, vv in x.items():
                        if isinstance(vv, str):
                            yield f"{k}.{kk}", vv


def explore(path: str, show: str | None = None) -> None:
    recs = load(path)
    n = len(recs)
    mpath = os.path.join(os.path.dirname(path), "fetch_manifest.json")
    man = json.load(open(mpath)) if os.path.exists(mpath) else {}
    print(f"== file\n{path}: {os.path.getsize(path) / 1e6:.1f} MB on disk, {n} records; source "
          f"{man.get('source', '?')}, fetched {man.get('fetched_at', '?')}, sha256 {str(man.get('sha256', '?'))[:16]}…")
    print(f"schema check: {check_schema(recs)}")

    print("\n== fields (share of records where the field is present and non-empty)")
    keys = Counter(k for r in recs for k, v in r.items() if v not in (None, "", []))
    for k in sorted(keys, key=lambda k: -keys[k]):
        print(f"  {k:24s} {keys[k] / n:6.1%}")

    print("\n== dates")
    dates = sorted(str(r["RecallDate"])[:10] for r in recs if r.get("RecallDate"))
    years = Counter(d[:4] for d in dates)
    print(f"RecallDate from {dates[0]} to {dates[-1]}")
    print("recalls per year (last 12): " + ", ".join(f"{y} {years[y]}" for y in sorted(years)[-12:]))
    later = sum(str(r.get("LastPublishDate") or "")[:10] > str(r["RecallDate"])[:10] for r in recs)
    print(f"edited after announcement (LastPublishDate later than RecallDate): {_share(later, n)}")

    print("\n== list fields: how many entries per record (0 / 1 / 2+)")
    for f in LISTS:
        lens = Counter(min(2, len(r.get(f) or [])) for r in recs)
        print(f"  {f:22s} {lens[0] / n:6.1%} {lens[1] / n:6.1%} {lens[2] / n:6.1%}")

    print("\n== the free-text formats the field parsers read (app/corpus.py)")
    titles = [parse_title(r["Title"]) for r in recs]
    ok = sum(t["brand"] is not None for t in titles)
    haz = sum(t["hazard"] is not None for t in titles)
    print(f"titles of the form '<brand> Recalls <product> …': {_share(ok, n)}; with 'Due to <hazard>': {_share(haz, n)}")
    odd = [clean(r["Title"]) for r, t in zip(recs, titles) if t["brand"] is None][:3]
    for t in odd:
        print(f"    e.g. not of that form: {t[:110]}")
    units = [clean(p.get("NumberOfUnits")) for r in recs for p in (r.get("Products") or []) if p.get("NumberOfUnits")]
    unparsed = [u for u in units if parse_units(u)[0] is None]
    print(f"NumberOfUnits strings: {len(units)}; read as a number: {_share(len(units) - len(unparsed), len(units))};"
          f" with 'million': {sum('million' in u.lower() for u in units)}; with an aside about Canada or Mexico: "
          f"{sum(bool(re.search(r'canada|mexico', u, re.I)) for u in units)}")
    for u in unparsed[:3]:
        print(f"    e.g. no number: {u[:110]!r}")
    multi = sum(len({clean(p.get('NumberOfUnits')) for p in r.get('Products') or []} - {''}) > 1 for r in recs)
    print(f"records whose products give different unit counts (units not askable): {multi}")
    opts = Counter(clean(o.get("Option")) for r in recs for o in (r.get("RemedyOptions") or []))
    print("RemedyOptions values: " + ", ".join(f"{k or '(empty)'} {v}" for k, v in opts.most_common(10)))
    ctry = Counter(clean(c.get("Country")) for r in recs for c in (r.get("ManufacturerCountries") or []))
    print("ManufacturerCountries (top 10): " + ", ".join(f"{k} {v}" for k, v in ctry.most_common(10)))
    inj = [" ".join(clean(x.get("Name")) for x in r.get("Injuries") or []) for r in recs]
    print(f"Injuries text: 'None reported': {_share(sum(i.lower().startswith('none reported') for i in inj), n)}; "
          f"a count of reports read: {_share(sum(parse_incidents(i) is not None for i in inj), n)}")
    ret = [r.get("Retailers") or [] for r in recs]
    one = [clean(x[0].get("Name")) for x in ret if len(x) == 1]
    print(f"Retailers: exactly one entry {_share(len(one), n)}; of those, one chain named: "
          f"{_share(sum(parse_retailer(s) is not None for s in one), len(one))}")
    for s in [s for s in one if parse_retailer(s) is None][:2]:
        print(f"    e.g. no single chain: {s[:110]!r}")

    print("\n== encoding quirks (records containing at least one)")
    q = Counter()
    for r in recs:
        found = set()
        for _, s in _strings(r):
            if " " in s:
                found.add("non-breaking space")
            if "\r" in s:
                found.add("carriage return")
            if re.search(r"&(?:amp|quot|lt|gt|#\d+);", s):
                found.add("HTML entity")
            if re.search(r"[‘’“”]", s):
                found.add("curly quotes")
            if re.search(r"<[a-z/][^>]*>", s, re.I):
                found.add("HTML tag")
            if s != s.strip():
                found.add("leading/trailing space")
            if any(ord(c) > 127 for c in s):
                found.add("any non-ASCII")
        q.update(found)
    for k, v in q.most_common():
        print(f"  {k:24s} {_share(v, n)}")

    print("\n== duplicates")
    num = Counter(clean(r["RecallNumber"]) for r in recs)
    ttl = Counter(clean(r["Title"]) for r in recs)
    bp = Counter((t["brand"], t["product"]) for t in titles if t["brand"])
    print(f"repeated recall numbers: {sum(k - 1 for k in num.values() if k > 1)}; repeated titles: "
          f"{sum(k - 1 for k in ttl.values() if k > 1)}; brand+product pairs on more than one notice: "
          f"{sum(1 for k in bp.values() if k > 1)}")

    print("\n== rendered length (the text that is indexed; app/corpus.py::render)")
    texts = [render(r) for r in recs if r.get("RecallNumber") and r.get("RecallDate") and r.get("Title")]
    w = sorted(len(t.split()) for t in texts)
    print(f"words: min {w[0]}  median {st.median(w):.0f}  p90 {w[int(0.9 * len(w))]}  p99 {w[int(0.99 * len(w))]}"
          f"  max {w[-1]}  total {sum(w):,}")
    print(f"longer than ~{WORDS_PER_512_TOKENS} words (≈512 tokens [ESTIMATE]): {_share(sum(x > WORDS_PER_512_TOKENS for x in w), len(w))}")

    pick = next((r for r in recs if clean(r.get("RecallNumber")) == show), None) if show else None
    if pick is None:
        target = st.median(w)
        pick = min((r for r in recs if r.get("RecallNumber") and r.get("Title")),
                   key=lambda r: (abs(len(render(r).split()) - target), str(r["RecallNumber"])))
    raw = {k: (v[:200] + "…" if isinstance(v, str) and len(v) > 200 else v) for k, v in pick.items()}
    print(f"\n== one raw record ({'--show' if show else 'median length'}), as delivered")
    print(json.dumps(raw, indent=1, ensure_ascii=False)[:3000])
    print("\n== the same record, rendered")
    print(render(pick))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--show", default=None)
    a = ap.parse_args()
    explore(a.data, a.show)
