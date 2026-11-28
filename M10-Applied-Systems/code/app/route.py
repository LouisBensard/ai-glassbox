"""app/route.py — M10 Stage 10: counting questions go to the ledger, not to retrieval (chapter step 28).

  is_counting()   does the question ask for a count of records matching conditions?
  conditions()    the conditions, extracted by fixed patterns: year, country of manufacture,
                  remedy, hazard word (the forms the item set's counting questions use)
  count()         |{r in ledger : every condition holds}|, with the matching ids as sources

The patterns are deliberately narrow. A question they do not recognise is not
counted wrongly: is_counting returns False and the question takes the retrieval path.

Usage (from the repo root):
  python -m app.route --toy          # step 28's example, against the chapter
"""
from __future__ import annotations

import argparse
import re

from app.corpus import COUNTRY_ALIASES
from app.items import count as ledger_count

_COUNTING = re.compile(r"^\s*how\s+many\s+(?:of\s+these\s+|of\s+the\s+)?(?:recalls|recall\s+notices|notices)\b", re.I)
_YEAR = re.compile(r"\b(?:in|during)\s+((?:19|20)\d{2})\b", re.I)
_COUNTRY = re.compile(r"\bmade\s+in\s+(?:the\s+)?([A-Za-z][A-Za-z .'-]*?)\s*(?:\?|$|,|\bin\s+(?:19|20)\d{2}|\bduring\b)", re.I)
_REMEDY = re.compile(r"\boffered\s+(?:a\s+|an\s+)?(refund|repair|replacement|replace)\b", re.I)
_HAZARD = re.compile(r"\bfor\s+an?\s+([a-z]+(?:-[a-z]+)*)\s+hazard\b", re.I)


def is_counting(q: str) -> bool:
    return bool(_COUNTING.search(q))


def conditions(q: str) -> dict:
    """The filter in the form app/items.py::matches reads. An empty dict means 'all records'."""
    f: dict = {}
    if m := _YEAR.search(q):
        f["year"] = int(m[1])
    if m := _COUNTRY.search(q):
        c = m[1].strip().lower()
        f["country"] = COUNTRY_ALIASES.get(c, c)
    elif m := _REMEDY.search(q):
        f["remedy"] = "replace" if m[1].lower().startswith("replace") else m[1].lower()
    elif m := _HAZARD.search(q):
        f["hazard"] = m[1].lower()
    return f


def count(q: str, ledger: dict[str, dict]) -> dict:
    flt = conditions(q)
    ids = ledger_count(ledger, flt)
    return dict(count=len(ids), ids=ids, filter=flt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--toy", action="store_true")
    a = ap.parse_args()
    if a.toy:
        from app.corpus import ledger                                     # noqa: PLC0415
        from app.toy import Q, Q_COUNT, RECORDS                           # noqa: PLC0415
        led = ledger(RECORDS)
        r = count(Q_COUNT, led)
        print(f"step 28  is_counting(q) {is_counting(Q)}; is_counting(counting question) {is_counting(Q_COUNT)}")
        print(f"         conditions {r['filter']}; answer {r['count']} citing {r['ids']}"
              "  [4: T26-001, T26-003, T26-004, T26-006]")
