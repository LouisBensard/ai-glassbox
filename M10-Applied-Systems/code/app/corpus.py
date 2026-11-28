"""app/corpus.py — M10 Stage 1: records in, text and fields out (chapter step 7).

  render()       one record -> readable text by a fixed template (the shelved page)
  ledger()       one row of field values per record (what the counting clerk of step 28 reads)
  provenance()   where each record came from, and whether its source is trusted (step 41)

The field parsers turn free text into one canonical value per field, or None
when the record does not support one well-defined answer. The item generator
(step 26) asks only about fields that are not None; the scorer (step 24) maps
answers into the same canonical forms.

Usage (from the repo root):
  python -m app.corpus --data data_cpsc/recalls.json --out app_out
  python -m app.corpus --data data_cpsc_smoke/recalls.json --out app_out_smoke
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import html
import json
import os
import re
import statistics as st

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
TRUSTED_SOURCES = {"cpsc-recall-service", "synthetic", "toy"}      # published by the agency, or made here


# ---------------------------------------------------------------- helpers
def clean(s: str | None) -> str:
    """One line of text: HTML entities decoded, non-breaking spaces and line ends
    turned into single spaces, ends stripped. Curly quotes are kept."""
    if not s:
        return ""
    s = html.unescape(s).replace(" ", " ")
    return re.sub(r"\s+", " ", s).strip()


def _names(rec: dict, field: str, key: str = "Name") -> list[str]:
    return [c for c in (clean(x.get(key)) for x in (rec.get(field) or []) if isinstance(x, dict)) if c]


def _sentence(s: str) -> str:
    return s if not s or s[-1] in ".!?" else s + "."


def date_of(rec: dict) -> dt.date:
    return dt.date.fromisoformat(str(rec["RecallDate"])[:10])


# -------------------------------------------------------------- rendering
def render_parts(rec: dict) -> dict:
    """The template of step 7, as a header (identifier and date; title) and the
    field lines in fixed reading order. Empty fields produce no line."""
    d = date_of(rec)
    header = [f"{clean(rec['RecallNumber'])} | {d.day} {MONTHS[d.month - 1]} {d.year}", clean(rec["Title"])]
    product = clean(rec.get("Description")) or "; ".join(_names(rec, "Products"))
    units = []
    for p in rec.get("Products") or []:
        u = clean(p.get("NumberOfUnits"))
        if u and u not in units:
            units.append(u)
    options = _names(rec, "RemedyOptions", "Option")
    remedy = " ".join(x for x in [_sentence(", ".join(options)) if options else "", *_names(rec, "Remedies")] if x)
    sold = [re.sub(r"^sold\s+(?:exclusively\s+)?at\s+", "", r, flags=re.I) for r in _names(rec, "Retailers")]
    lines = [("Product", _sentence(product)), ("Hazard", " ".join(_names(rec, "Hazards"))),
             ("Remedy", remedy), ("Units", _sentence("; ".join(units))),
             ("Incidents", " ".join(_names(rec, "Injuries"))), ("Sold at", " ".join(sold)),
             ("Manufactured in", _sentence(", ".join(_names(rec, "ManufacturerCountries", "Country"))))]
    return dict(header=header, fields=[f"{k}: {v}" for k, v in lines if v])


def render(rec: dict) -> str:
    p = render_parts(rec)
    return "\n".join(p["header"] + p["fields"])


# ---------------------------------------------------------- field parsers
_TITLE = re.compile(r"^(?P<brand>.+?)\s+Recalls?\s+(?P<product>.+?)(?:\s+(?:Due\s+to|Because\s+of)\s+(?P<hazard>.+))?$")
_NUM = re.compile(r"(?P<n>\d[\d,]*(?:\.\d+)?)\s*(?P<mult>million|thousand)?", re.I)
_WORDS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen "
                                     "fourteen fifteen sixteen seventeen eighteen nineteen twenty".split())}
_INCIDENTS = re.compile(r"(?:received|aware\s+of)\s+(?:a\s+total\s+of\s+)?(?P<n>\d[\d,]*|" + "|".join(_WORDS) +
                        r")\s+(?:\w+\s+){0,2}?(?:reports?|incidents?|complaints?|claims?)\b", re.I)
REMEDIES = {"refund": "refund", "replace": "replace", "replacement": "replace", "repair": "repair"}
COUNTRY_ALIASES = {"usa": "united states", "u.s.": "united states", "u.s.a.": "united states", "us": "united states",
                   "united states of america": "united states", "prc": "china", "people's republic of china": "china"}
_STOP_AFTER_NAME = re.compile(r"\s+(?:stores?|warehouses?|nationwide|from|online|and\s+online)\b|\.\s|\.$", re.I)
_HAZARD_FILLER = {"hazard", "hazards", "and", "risk", "risks", "of", "the", "a", "serious", "potential", "to", "for"}


def parse_title(title: str) -> dict:
    """'{brand} Recalls {product} Due to {hazard}' — the CPSC's headline form. A
    trailing clause ('; Sold Exclusively at …', '(Recall Alert)') is not part of the
    product or the hazard. Passive titles ('… Recalled Due to …') name no brand: None."""
    m = _TITLE.match(re.split(r"\s*[;(]", clean(title))[0])
    if not m:
        return dict(brand=None, product=None, hazard=None)
    return dict(brand=m["brand"], product=m["product"], hazard=m["hazard"])


def parse_units(s: str) -> tuple[int | None, str | None]:
    """The first figure in a NumberOfUnits string, as an integer, and the figure as
    written ('About 41,000 (in addition, about 2,300 were sold in Canada)' -> 41000,
    '41,000'). The Canadian aside is not the US count, so only the first figure counts."""
    m = _NUM.search(s or "")
    if not m:
        return None, None
    v = float(m["n"].replace(",", ""))
    if m["mult"]:
        v *= 1_000_000 if m["mult"].lower() == "million" else 1_000
    return int(round(v)), (m["n"] if not m["mult"] else None)


def parse_incidents(s: str) -> int | None:
    """'The firm has received 12 reports …' -> 12. 'None reported.' is about
    injuries, not reports, so it gives no well-defined count: None."""
    m = _INCIDENTS.search(s or "")
    if not m:
        return None
    n = m["n"].lower()
    return _WORDS[n] if n in _WORDS else int(n.replace(",", ""))


def parse_retailer(s: str) -> str | None:
    """The one chain a retail line names, canonical ('Nestwell stores nationwide …'
    -> 'nestwell'; 'Online at Amazon.com from …' -> 'amazon'). None if it names
    several, or none recognisably."""
    s = re.sub(r"^(?:sold\s+(?:exclusively\s+)?at|online\s+at)\s+", "", clean(s), flags=re.I)
    m = _STOP_AFTER_NAME.search(s)
    name = s[:m.start()] if m else s
    if not name or not (name[0].isupper() or name[0].isdigit()) or "," in name or re.search(r"\band\b", name):
        return None
    name = re.sub(r"^(?:the|www\.)\s*", "", name.strip(), flags=re.I)
    name = re.sub(r"\.(?:com|net|org)$", "", name, flags=re.I).strip(" .")
    return name.lower() or None


def hazard_words(phrase: str | None) -> list[str]:
    return sorted({w for w in re.findall(r"[a-z]+(?:-[a-z]+)*", (phrase or "").lower()) if w not in _HAZARD_FILLER})


# ----------------------------------------------------------------- ledger
def ledger_row(rec: dict) -> dict:
    """One row of canonical field values. A field is None when the record does
    not give it one well-defined value (several products with different counts,
    several countries, two remedies, several shops)."""
    t = parse_title(rec["Title"])
    d = date_of(rec)
    unit_strings = {clean(p.get("NumberOfUnits")) for p in (rec.get("Products") or []) if clean(p.get("NumberOfUnits"))}
    units, units_text = parse_units(next(iter(unit_strings))) if len(unit_strings) == 1 else (None, None)
    opts = [o.lower() for o in _names(rec, "RemedyOptions", "Option")]
    canon = {REMEDIES.get(o) for o in opts}
    countries = [COUNTRY_ALIASES.get(c.lower(), c.lower()) for c in _names(rec, "ManufacturerCountries", "Country")]
    retail = _names(rec, "Retailers")
    inj = " ".join(_names(rec, "Injuries"))
    return dict(
        id=clean(rec["RecallNumber"]), date=d.isoformat(), month=d.isoformat()[:7], year=d.year,
        title=clean(rec["Title"]), brand=t["brand"], product=t["product"], hazard_phrase=t["hazard"],
        hazard_words=hazard_words(t["hazard"]), description=clean(rec.get("Description")),
        product_names=_names(rec, "Products"), n_products=len(rec.get("Products") or []),
        units=units, units_text=units_text,
        remedy=next(iter(canon)) if len(opts) == 1 and None not in canon else None, remedy_options=opts,
        country=countries[0] if len(countries) == 1 else None, countries=sorted(set(countries)),
        retailer=parse_retailer(retail[0]) if len(retail) == 1 else None,
        incidents=parse_incidents(inj), hazard_text=" ".join(_names(rec, "Hazards")),
    )


def ledger(records: list[dict]) -> dict[str, dict]:
    return {r["id"]: r for r in (ledger_row(x) for x in records)}


# ------------------------------------------------------------- provenance
def provenance(rec: dict, manifest: dict) -> dict:
    """Where this record came from (chapter step 41). The CPSC's own recall
    notices are trusted; anything else would be screened and flagged."""
    src = manifest.get("source", "unknown")
    return dict(source=src, service_url=manifest.get("url"), fetched_at=manifest.get("fetched_at"),
                file_sha256=manifest.get("sha256"), record_url=rec.get("URL") or None,
                trusted=src in TRUSTED_SOURCES)


# ------------------------------------------------------------------ build
def build(records: list[dict], manifest: dict) -> tuple[list[dict], dict[str, dict], dict]:
    """Drop malformed records, keep the latest of any repeated recall number,
    render, parse and stamp provenance. Returns (corpus rows, ledger, counts)."""
    counts = dict(n_in=len(records), malformed=0, duplicate_ids=0)
    by_id: dict[str, dict] = {}
    for r in records:
        if not (isinstance(r, dict) and r.get("RecallNumber") and r.get("RecallDate") and r.get("Title")):
            counts["malformed"] += 1
            continue
        try:
            date_of(r)
        except ValueError:
            counts["malformed"] += 1
            continue
        k = clean(r["RecallNumber"])
        if k in by_id:
            counts["duplicate_ids"] += 1
            if str(r.get("LastPublishDate") or "") < str(by_id[k].get("LastPublishDate") or ""):
                continue
        by_id[k] = r
    recs = sorted(by_id.values(), key=lambda r: (str(r["RecallDate"]), clean(r["RecallNumber"])))
    rows = [dict(id=clean(r["RecallNumber"]), date=date_of(r).isoformat(), text=render(r),
                 provenance=provenance(r, manifest)) for r in recs]
    counts["n_corpus"] = len(rows)
    return rows, ledger(recs), counts


def write(rows: list[dict], led: dict[str, dict], out: str, extra: dict) -> None:
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "corpus.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(os.path.join(out, "ledger.jsonl"), "w", encoding="utf-8") as f:
        for r in led.values():
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    sha = hashlib.sha256(open(os.path.join(out, "corpus.jsonl"), "rb").read()).hexdigest()
    json.dump(dict(extra, corpus_sha256=sha), open(os.path.join(out, "corpus_manifest.json"), "w"), indent=1)


def load_corpus(out: str) -> tuple[list[dict], dict[str, dict]]:
    rows = [json.loads(x) for x in open(os.path.join(out, "corpus.jsonl"), encoding="utf-8")]
    led = {r["id"]: r for r in (json.loads(x) for x in open(os.path.join(out, "ledger.jsonl"), encoding="utf-8"))}
    return rows, led


def _report(rows: list[dict], led: dict[str, dict], counts: dict) -> None:
    n = len(led)
    print(f"records in {counts['n_in']}; malformed dropped {counts['malformed']}; repeated recall numbers "
          f"{counts['duplicate_ids']} (latest kept); corpus {counts['n_corpus']}")
    words = sorted(len(r["text"].split()) for r in rows)
    q = lambda p: words[min(len(words) - 1, int(p * len(words)))]          # noqa: E731
    print(f"rendered length, words: min {words[0]}  median {st.median(words):.0f}  p90 {q(0.9)}  p99 {q(0.99)}"
          f"  max {words[-1]}  total {sum(words):,}")
    print("ledger fields with one well-defined value (askable):")
    for f in ("brand", "product", "units", "remedy", "country", "retailer", "incidents"):
        k = sum(r[f] is not None for r in led.values())
        print(f"  {f:10s} {k:6d} / {n}  ({k / n:.1%})")
    print(f"  several products on one notice: {sum(r['n_products'] > 1 for r in led.values())};"
          f" several countries: {sum(len(r['countries']) > 1 for r in led.values())};"
          f" no country: {sum(not r['countries'] for r in led.values())}")
    prov = {}
    for r in rows:
        key = (r["provenance"]["source"], r["provenance"]["trusted"])
        prov[key] = prov.get(key, 0) + 1
    print("provenance: " + ", ".join(f"{s} (trusted={t}) {k}" for (s, t), k in prov.items()))


if __name__ == "__main__":
    from app.data import load                                     # noqa: PLC0415
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="recalls.json written by app.data")
    ap.add_argument("--out", required=True)
    ap.add_argument("--show", default=None, help="print one record's rendering by recall number")
    a = ap.parse_args()
    mpath = os.path.join(os.path.dirname(a.data), "fetch_manifest.json")
    manifest = json.load(open(mpath)) if os.path.exists(mpath) else dict(source="unknown")
    rows, led, counts = build(load(a.data), manifest)
    write(rows, led, a.out, dict(counts, data=a.data, data_sha256=manifest.get("sha256")))
    _report(rows, led, counts)
    if a.show:
        print("\n" + next(r["text"] for r in rows if r["id"] == a.show))
    print(f"-> {a.out}/corpus.jsonl, {a.out}/ledger.jsonl")
