"""app/lexical.py — M10 Stage 3: the keyword index (chapter step 9) and BM25 (step 15).

  tokenise()      lowercase, split on every character that is not a letter or digit
  terms()         tokenise, then drop the 31-word stop list; no stemming
  build_index()   postings: for each term, the chunks containing it with a count
  bm25()          the BM25 score of every chunk that shares a term with the question
  search()        the lexical list: chunks with score > 0, best first, to depth k

Usage (from the repo root):
  python -m app.lexical --toy                                          # steps 9 and 15, against the chapter
  python -m app.lexical --chunks app_out/chunks_record.jsonl --q "How many … ?"
  python -m app.lexical --chunks app_out/chunks_record.jsonl --items app/private/items.jsonl   # hit rates only
"""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field

STOP = frozenset("a an and are as at be been by can due for from has have how in is it its many of on or "
                 "the this that to was were with".split())
assert len(STOP) == 31
K1, B = 1.2, 0.75


def tokenise(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def terms(text: str) -> list[str]:
    return [t for t in tokenise(text) if t not in STOP]


@dataclass
class Index:
    ids: list[str]                                   # chunk ids, position = chunk number
    record_ids: list[str]
    lengths: list[int]                               # |c| in terms
    postings: dict[str, list[tuple[int, int]]] = field(default_factory=dict)   # term -> [(chunk, tf)]

    @property
    def N(self) -> int:
        return len(self.ids)

    @property
    def avgdl(self) -> float:
        return sum(self.lengths) / self.N

    def df(self, w: str) -> int:
        return len(self.postings.get(w, ()))


def build_index(chunks: list[dict]) -> Index:
    """chunks: dicts with chunk_id, record_id, text (app.chunk's output)."""
    idx = Index(ids=[c["chunk_id"] for c in chunks], record_ids=[c["record_id"] for c in chunks], lengths=[])
    for i, c in enumerate(chunks):
        t = terms(c["text"])
        idx.lengths.append(len(t))
        for w, tf in Counter(t).items():
            idx.postings.setdefault(w, []).append((i, tf))
    return idx


def idf(N: int, n: int) -> float:
    return math.log(1 + (N - n + 0.5) / (n + 0.5))


def bm25(idx: Index, question: str, k1: float = K1, b: float = B) -> dict[int, float]:
    """Sum over the question's terms of idf × saturated, length-normalised tf.
    Term at a time over the postings: only chunks containing a question term are
    ever touched. A term repeated in the question counts once per occurrence."""
    scores: dict[int, float] = {}
    avg = idx.avgdl
    for w in terms(question):
        post = idx.postings.get(w)
        if not post:
            continue
        i_w = idf(idx.N, len(post))
        for c, tf in post:
            den = tf + k1 * (1 - b + b * idx.lengths[c] / avg)
            scores[c] = scores.get(c, 0.0) + i_w * tf * (k1 + 1) / den
    return scores


def search(idx: Index, question: str, k: int = 50, k1: float = K1, b: float = B) -> list[tuple[str, str, float]]:
    """The lexical list: (chunk id, record id, score), score > 0, best first; ties by chunk id."""
    s = bm25(idx, question, k1, b)
    top = sorted(s.items(), key=lambda kv: (-kv[1], idx.ids[kv[0]]))[:k]
    return [(idx.ids[c], idx.record_ids[c], v) for c, v in top]


def save(idx: Index, path: str) -> None:
    json.dump(dict(ids=idx.ids, record_ids=idx.record_ids, lengths=idx.lengths, postings=idx.postings),
              open(path, "w"))


def load(path: str) -> Index:
    d = json.load(open(path))
    return Index(d["ids"], d["record_ids"], d["lengths"], {w: [tuple(p) for p in v] for w, v in d["postings"].items()})


# ------------------------------------------------------------- command line
def _toy() -> None:
    from app.corpus import render                                    # noqa: PLC0415
    from app.toy import Q, Q_COUNT, RECORDS                          # noqa: PLC0415
    chunks = [dict(chunk_id=r["RecallNumber"], record_id=r["RecallNumber"], text=render(r)) for r in RECORDS]
    idx = build_index(chunks)
    print("step 9  |c| " + ", ".join(map(str, idx.lengths)) + f"  [62, 59, 73, 58, 57, 64]   N_c {idx.N}"
          f"  avgdl {idx.avgdl:.2f} [62.17]")
    print(f"        q terms {terms(Q)}")
    for w in terms(Q):
        post = idx.postings.get(w, [])
        print(f"        {w:9s} n_w {len(post)}  " + ", ".join(f"{idx.ids[c]}: {tf}" for c, tf in post))
    print(f"step 15 idf(n=2) {idf(6, 2):.4f} [1.0296]")
    for cid, _, s in search(idx, Q):
        print(f"        {cid} {s:.4f}")
    print("        [T26-006 2.8082, T26-003 2.6992]")
    print("        saturation tf(k1+1)/(tf+k1): " + ", ".join(f"{tf} → {tf * (K1 + 1) / (tf + K1):.3f}"
                                                         for tf in (1, 2, 3, 10, 100))
          + "  [1.00, 1.375, 1.571, 1.964, 2.174]")
    top = search(idx, Q_COUNT, k=2)
    print(f"step 28 counting question, lexical top two: " + ", ".join(f"{c} {s:.3f}" for c, _, s in top)
          + "  [T26-004 0.530, T26-001 0.517]")


def _hit_rates(idx: Index, items_path: str, ks=(1, 5, 20, 50)) -> None:
    """Lexical-only retrieval on the single-record items: the share whose truth
    record appears among the top-k chunks. Aggregates only; no item is printed."""
    rows = [json.loads(x) for x in open(items_path, encoding="utf-8")]
    rows = [r for r in rows if r.get("truth_id") and r["kind"] in ("single", "free_text", "handwritten")]
    hits = {k: 0 for k in ks}
    empty = 0
    for r in rows:
        recs = [rid for _, rid, _ in search(idx, r["question"], k=max(ks))]
        empty += not recs
        for k in ks:
            hits[k] += r["truth_id"] in recs[:k]
    n = len(rows)
    print(f"lexical only, {n} items with one truth record: " + "  ".join(f"hit@{k} {hits[k]}/{n} ({hits[k] / n:.3f})"
                                                                  for k in ks) + f"  no match at all: {empty}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--toy", action="store_true")
    ap.add_argument("--chunks")
    ap.add_argument("--q")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--items", help="items.jsonl: report hit rates (aggregates only)")
    ap.add_argument("--save", help="write the index as JSON")
    a = ap.parse_args()
    if a.toy:
        _toy()
    if a.chunks:
        from app.chunk import load as load_chunks                    # noqa: PLC0415
        chunks = load_chunks(a.chunks)
        idx = build_index(chunks)
        n_post = sum(len(v) for v in idx.postings.values())
        print(f"index: {idx.N} chunks, {len(idx.postings):,} distinct terms, {n_post:,} postings, "
              f"avgdl {idx.avgdl:.1f} terms")
        common = sorted(idx.postings, key=lambda w: -len(idx.postings[w]))[:8]
        print("most widespread terms (n_w / N_c, idf): " + ", ".join(
            f"{w} {len(idx.postings[w]) / idx.N:.2f} {idf(idx.N, len(idx.postings[w])):.3f}" for w in common))
        if a.save:
            save(idx, a.save)
        if a.q:
            text = {c["chunk_id"]: c["text"] for c in chunks}
            for cid, rid, s in search(idx, a.q, a.k):
                print(f"{s:8.4f}  {cid:14s} {text[cid].splitlines()[1][:90]}")
        if a.items:
            _hit_rates(idx, a.items)
