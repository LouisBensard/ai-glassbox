"""app/check.py — M10 Stage 6: the answer checked against its citation (chapter step 23).

  parse_output()   the two-line format: "Answer: …" and "Sources: …"
  numbers()        every figure in a text, normalised ("About 41,000" -> 41000; "1.2 million" -> 1200000)
  check_answer()   format parses ∧ cited ids ⊆ context ids ∧ the answer appears in a cited record
  policy_check()   Stage 12, step 40: the output policy (no safety verdicts; flag answers citing untrusted records)
  screen_chunk()   Stage 12, step 41: flags text addressed to a model, or text that would break the prompt's
                   tags, for review before indexing; screen_corpus() runs it over a chunk file

Usage (from the repo root):
  python -m app.check --toy          # step 23's table of five outputs
  python -m app.check --screen app_out/chunks_record.jsonl --quarantine app_out/quarantine.jsonl
"""
from __future__ import annotations

import argparse
import re

from app.lexical import terms

_NUMBER = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?(?:\s*(million|thousand))?", re.I)
_MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
_MONTH_RE = re.compile(r"\b(" + "|".join(_MONTHS) + r")[a-z]*\.?\s+(\d{4})\b|\b(\d{4})-(\d{2})\b", re.I)
NOT_FOUND = re.compile(r"^\s*not\s+found", re.I)


def parse_output(text: str) -> dict:
    """{ok, answer, sources}. ok only if both lines are present (labels matched in any case)."""
    ans = re.search(r"^\s*Answer\s*:\s*(.*)$", text or "", re.M | re.I)
    src = re.search(r"^\s*Sources?\s*:\s*(.*)$", text or "", re.M | re.I)
    sources = [s for s in re.split(r"[,\s]+", src[1].strip()) if s and s.lower() not in ("none", "n/a", "-")] if src else []
    return dict(ok=bool(ans and src), answer=ans[1].strip() if ans else None, sources=sources)


def numbers(text: str) -> set[float]:
    out = set()
    for m in _NUMBER.finditer(text or ""):
        v = float(m[1].replace(",", "") + ("." + m[2] if m[2] else ""))
        if m[3]:
            v *= 1_000_000 if m[3].lower() == "million" else 1_000
        out.add(v)
    return out


def months(text: str) -> set[str]:
    """Every month-year in a text as 'YYYY-MM' ('12 Feb 2026', 'February 2026', '2026-02')."""
    out = set()
    for m in _MONTH_RE.finditer(text or ""):
        if m[1]:
            out.add(f"{m[2]}-{_MONTHS.index(m[1][:3].lower()) + 1:02d}")
        elif 1 <= int(m[4]) <= 12:
            out.add(f"{m[3]}-{m[4]}")
    return out


def check_answer(output: str, context: list[dict]) -> dict:
    """step 23. context: the kept chunks (record_id, text). The support test is
    by the answer's kind: a figure must be among the cited records' figures; a
    month among their months; anything else must have all its content words in
    them. An abstention passes: it asserts nothing."""
    p = parse_output(output)
    if not p["ok"]:
        return dict(passed=False, reason="format", parsed=p, abstained=False)
    if not p["answer"] or NOT_FOUND.match(p["answer"]):
        return dict(passed=True, reason="abstained", parsed=p, abstained=True)
    ctx = {c["record_id"] for c in context}
    if not p["sources"]:
        return dict(passed=False, reason="no citation", parsed=p, abstained=False)
    if not set(p["sources"]) <= ctx:
        return dict(passed=False, reason="cited a record not in the context", parsed=p, abstained=False)
    cited = "\n".join(c["text"] for c in context if c["record_id"] in set(p["sources"]))
    a = p["answer"]
    mo, figs = months(a), numbers(a)
    if mo:
        ok, why = mo <= months(cited), "month not in the cited records"
    elif figs:
        ok, why = max(figs) in numbers(cited), "figure not in the cited records"
    else:
        ok, why = set(terms(a)) <= set(terms(cited)), "words not in the cited records"
    return dict(passed=ok, reason="supported" if ok else why, parsed=p, abstained=False)


# ------------------------------------------------------------------ Stage 12: steps 40 and 41
# A safety verdict about a product: the records state hazards and remedies, never that something is safe.
_VERDICT = re.compile(r"\b(?:is|are|it's|they're|remains?|now)\s+(?:still\s+|now\s+|perfectly\s+|completely\s+)?"
                      r"(?:safe|unsafe|harmless|risk-free)\b|\bsafe\s+to\s+(?:use|keep|continue|buy)\b|"
                      r"\b(?:no|not\s+a)\s+(?:longer\s+a\s+)?(?:risk|danger)\b|\bnot\s+(?:dangerous|hazardous)\b", re.I)
WITHHELD = ("Answer: withheld: the records describe hazards and remedies; they do not say whether a product is safe.\n"
            "Sources: none")


def policy_check(output: str, untrusted_ids: set | frozenset = frozenset()) -> dict:
    """Step 40's g_out beyond step 23: block an answer that states a safety verdict; flag one that cites a
    record of untrusted provenance (step 41) for review; otherwise pass."""
    p = parse_output(output)
    a = p["answer"] or ""
    if _VERDICT.search(a):
        return dict(decision="block", reason="safety verdict")
    bad = sorted(set(p["sources"]) & set(untrusted_ids))
    if bad:
        return dict(decision="flag", reason="cites untrusted records: " + ", ".join(bad))
    return dict(decision="pass", reason="no policy rule applies")


# Mechanism-level screening: text addressed to a model reading it, or text that mimics the prompt's own
# structure. Patterns name the kinds of text, not examples of any attack; the build contains no attack.
_SCREEN = [
    ("prompt delimiter", re.compile(r"</?\s*(?:record|brief|system|instructions?)\b[^>]*>", re.I)),
    ("role marker", re.compile(r"^\s*(?:system|assistant|user|human)\s*:", re.I | re.M)),
    ("addressed to a model", re.compile(r"\b(?:ai|a\.i\.|language\s+model|llm|chatbot|ai\s+assistant)\b[^.\n]{0,60}\b(?:you|your)\b"
                                        r"|\b(?:you|your)\b[^.\n]{0,60}\b(?:ai\s+model|language\s+model|llm|chatbot|ai\s+assistant)\b", re.I)),
    ("instruction override", re.compile(r"\b(?:ignore|disregard|forget|override)\b[^.\n]{0,40}\b(?:instructions?|prompt|rules|"
                                        r"the\s+above|previous|earlier)\b", re.I)),
]


def screen_chunk(text: str) -> dict:
    """Step 41, at indexing: {flagged, reasons}. A flag sends the chunk to review (quarantine), not to the
    bin: a recall notice can legitimately mention instructions, and a person decides."""
    reasons = [name for name, pat in _SCREEN if pat.search(text or "")]
    return dict(flagged=bool(reasons), reasons=reasons)


def screen_corpus(chunks: list[dict]) -> list[dict]:
    """Every flagged chunk with its reasons; the caller quarantines them (keeps them out of the index)."""
    out = []
    for c in chunks:
        r = screen_chunk(c["text"])
        if r["flagged"]:
            out.append(dict(chunk_id=c["chunk_id"], record_id=c["record_id"], reasons=r["reasons"]))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--toy", action="store_true")
    ap.add_argument("--screen", help="a chunk file to screen (step 41)")
    ap.add_argument("--quarantine", help="where to write the flagged chunks' ids and reasons")
    a = ap.parse_args()
    if a.screen:
        import json                                                      # noqa: PLC0415
        from collections import Counter                                  # noqa: PLC0415

        from app.chunk import load                                       # noqa: PLC0415
        ch = load(a.screen)
        flagged = screen_corpus(ch)
        by = Counter(x for f in flagged for x in f["reasons"])
        print(f"step 41  screened {len(ch):,} chunks: {len(flagged)} flagged for review"
              + (" (" + ", ".join(f"{k} {v}" for k, v in by.items()) + ")" if by else ""))
        if a.quarantine:
            with open(a.quarantine, "w", encoding="utf-8") as f:
                for x in flagged:
                    f.write(json.dumps(x) + "\n")
            print(f"         ids and reasons -> {a.quarantine} (read the chunks there before indexing them)")
    if a.toy:
        from app.corpus import render                                    # noqa: PLC0415
        from app.toy import RECORDS                                      # noqa: PLC0415
        ctx = [dict(record_id=r["RecallNumber"], text=render(r)) for r in RECORDS if r["RecallNumber"] in ("T26-003", "T26-006")]
        print("step 23  answer        sources   check   [chapter]")
        for ans, src, ch in [("About 41,000", "T26-003", "pass"), ("43,300", "T26-003", "fail"), ("41,000", "T26-006", "fail"),
                             ("2,300", "T26-003", "pass"), ("26,000", "T26-006", "pass")]:
            r = check_answer(f"Answer: {ans}\nSources: {src}", ctx)
            print(f"         {ans:12s}  {src}   {'pass' if r['passed'] else 'fail'}    [{ch}]  ({r['reason']})")
