"""app/score.py — M10 Stage 7: three exact scores per item, and where the failures are (chapter steps 24, 25).

  norm()            an answer into the ledger's canonical form for its field (step 24's norm)
  three_scores()    R (truth record in the context), A (normalised answer equals the truth), C (cites exactly it)
  summarise()       each score's count, rate and Wilson 95% interval (M7's eval/stats.py::wilson_interval)
  two_by_two()      retrieval × answer: n11, n10, n01, n00, and the two conditional rates
  headroom()        items gained by perfect retrieval (approximate) and by perfect generation (exact bound)
  grade_free_text() the free-text items through M7's judge (eval/judge.py), rubric pass or fail
  kappa()           Cohen's κ between two sets of pass/fail labels (judge against human, or pass 1 against pass 2)
"""
from __future__ import annotations

import re

from app.check import NOT_FOUND, months, numbers, parse_output
from app.corpus import COUNTRY_ALIASES

_WORDS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve".split())}
_REMEDY = [("refund", r"refund|money back"), ("repair", r"repair|\bfix"), ("replace", r"replace|new one")]


# --------------------------------------------------------------- step 24
def norm(field: str | None, text: str | None):
    """The answer in the ledger's form, or None for an abstention or an answer
    that cannot be read as the field (which scores as wrong)."""
    if text is None or NOT_FOUND.match(text) or not text.strip():
        return None
    t = text.strip()
    if field in ("units", "incidents", "count"):
        figs = [m for m in re.finditer(r"\d[\d,]*(?:\.\d+)?(?:\s*(?:million|thousand))?", t, re.I)]
        if figs:
            v = numbers(figs[0][0])
            return int(round(max(v))) if v else None
        w = re.search(r"\b(" + "|".join(_WORDS) + r")\b", t.lower())
        return _WORDS[w[1]] if w else None
    if field == "month":
        mo = months(t)
        return min(mo) if len(mo) == 1 else None
    if field == "remedy":
        hits = sorted((m.start(), name) for name, pat in _REMEDY for m in [re.search(pat, t, re.I)] if m)
        return hits[0][1] if hits else None
    if field == "country":
        c = re.sub(r"^(?:made|manufactured|produced)\s+in\s+|^the\s+|[.\s]+$", "", t.lower()).strip()
        return COUNTRY_ALIASES.get(c, c) or None
    if field == "retailer":
        r = re.sub(r"^(?:sold\s+(?:exclusively\s+)?at|online\s+at|at)\s+|^the\s+|^www\.", "", t.lower().strip(" ."))
        r = re.split(r"\s+(?:stores?|warehouses?|nationwide|online|from)\b", r)[0]
        return re.sub(r"\.(?:com|net|org)$", "", r).strip(" .,") or None
    return t


def three_scores(item, record: dict) -> dict:
    """item: an app.items.Item; record: one line of a run's outputs.jsonl.
    R = 1[t ∈ K] over the context's records; A = 1[norm(ŷ) = y]; C = 1[S = {t}].
    Counting items: R = every matching record in the context, C = cites exactly them.
    Free-text items: A comes from the judge (grade_free_text), not from here."""
    p = parse_output(record["output"])
    K = set(record["context_records"])
    S = set(p["sources"])
    truth_ids = set(item.truth_ids) if item.kind == "counting" else {item.truth_id}
    R = int(truth_ids <= K) if truth_ids else 0
    A = None if item.kind == "free_text" else int(norm(item.field, p["answer"]) == item.truth)
    C = int(S == truth_ids)
    return dict(id=item.id, kind=item.kind, field=item.field, R=R, A=A, C=C, abstained=record.get("abstained", False)
                or (p["answer"] is not None and bool(NOT_FOUND.match(p["answer"]))), checked=record.get("check", {}).get("passed"))


def summarise(rows: list[dict], keys=("R", "A", "C")) -> dict:
    from eval.stats import wilson_interval                                 # noqa: PLC0415
    out = {}
    for k in keys:
        v = [r[k] for r in rows if r.get(k) is not None]
        if v:
            x, n = sum(v), len(v)
            lo, hi = wilson_interval(x, n)
            out[k] = dict(x=x, n=n, rate=x / n, lo=lo, hi=hi)
    return out


# --------------------------------------------------------------- step 25
def two_by_two(rows: list[dict]) -> dict:
    n = {(r, a): 0 for r in (1, 0) for a in (1, 0)}
    for x in rows:
        if x.get("A") is not None:
            n[(x["R"], x["A"])] += 1
    n11, n10, n01, n00 = n[(1, 1)], n[(1, 0)], n[(0, 1)], n[(0, 0)]
    hits, misses = n11 + n10, n01 + n00
    return dict(n11=n11, n10=n10, n01=n01, n00=n00, hits=hits, misses=misses, n=hits + misses,
                p_right_hit=n11 / hits if hits else None, p_right_miss=n01 / misses if misses else None)


def headroom(t: dict) -> dict:
    """retrieval ≈ n0·P(right|hit) − n01 (assumes newly found items are no harder);
    generation = n10 (exact). Also checks Ā = R̄·P(right|hit) + (1 − R̄)·P(right|miss)."""
    ret = t["misses"] * (t["p_right_hit"] or 0) - t["n01"]
    n = t["n"] or 1
    r_bar = t["hits"] / n
    a_bar = (t["n11"] + t["n01"]) / n
    recomposed = r_bar * (t["p_right_hit"] or 0) + (1 - r_bar) * (t["p_right_miss"] or 0)
    return dict(retrieval=ret, retrieval_points=ret / n, generation=t["n10"], generation_points=t["n10"] / n,
                a_bar=a_bar, recomposed=recomposed)


# ----------------------------------------------------- free text (M7's judge)
def stub_truth(prompt: str, output: str, meta: dict) -> bool:
    """The smoke judge's declared truth: the answer names the rubric's hazard."""
    hz = re.search(r"\(([^)]+)\)", meta["rubric"][0]["criterion"])
    words = [w for w in re.findall(r"[a-z]+", hz[1]) if w not in ("hazard", "hazards", "and", "of")] if hz else []
    return bool(words) and all(w in output.lower() for w in words)


def grade_free_text(items: list, records: dict[str, dict], judge) -> dict[str, dict]:
    """id -> {label, raw} for every free-text item, through M7's judge interface:
    judge.grade(prompt, rubric, output, meta)."""
    out = {}
    for it in items:
        if it.kind != "free_text" or it.id not in records:
            continue
        ans = parse_output(records[it.id]["output"])["answer"] or ""
        out[it.id] = judge.grade(it.question, it.rubric, ans, dict(rubric=it.rubric))
    return out


def kappa(a: list[str], b: list[str]) -> float | None:
    """Cohen's κ = (p_o − p_e)/(1 − p_e) for two raters' labels on the same items."""
    pairs = [(x, y) for x, y in zip(a, b) if x in ("pass", "fail") and y in ("pass", "fail")]
    if not pairs:
        return None
    n = len(pairs)
    po = sum(x == y for x, y in pairs) / n
    pa, pb = sum(x == "pass" for x, _ in pairs) / n, sum(y == "pass" for _, y in pairs) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)
