"""app/chunk.py — M10 Stage 1: chunking, the failure mode measured in the build (chapter step 8).

  fixed_window()   token index ranges of W tokens overlapping by O, ignoring content
  record_aware()   a record whole if it fits W_max; otherwise header + whole fields per piece
  spanner()        how text is cut into tokens: whitespace words, or a Hugging Face tokenizer
  anonymity()      the step-8 failure counted: unit figures in chunks that never name the brand

Tokens are carried as character spans, so a chunk is always an exact slice of
the rendered text (never a lowercased, re-spaced decoding of token ids).

Usage (from the repo root):
  python -m app.chunk --corpus app_out --method record --tokenizer BAAI/bge-small-en-v1.5 --w-max 512
  python -m app.chunk --corpus app_out --method fixed  --tokenizer BAAI/bge-small-en-v1.5 --w 256 --o 0
  python -m app.chunk --corpus app_out_smoke --method record --tokenizer words --w-max 160   # smoke
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics as st
from typing import Callable

Spans = list[tuple[int, int]]


# ------------------------------------------------------------ tokenisers
def word_spans(text: str) -> Spans:
    return [m.span() for m in re.finditer(r"\S+", text)]


def spanner(name: str) -> tuple[Callable[[str], Spans], int, str]:
    """(text -> token spans, tokens reserved for special markers, label).
    'words' needs nothing installed. A model name loads that model's tokenizer
    (transformers; a download of about 1 MB on first use). The embedder adds
    two markers ([CLS] at the start, [SEP] at the end), counted against W_max."""
    if name == "words":
        return word_spans, 0, "whitespace words"
    from transformers import AutoTokenizer                       # noqa: PLC0415
    tok = AutoTokenizer.from_pretrained(name)
    reserve = len(tok("x")["input_ids"]) - len(tok("x", add_special_tokens=False)["input_ids"])

    def spans(text: str) -> Spans:
        return [tuple(s) for s in tok(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]]
    return spans, reserve, f"{name} tokens"


# ---------------------------------------------------------- fixed window
def fixed_window(n_tokens: int, W: int, O: int = 0) -> list[tuple[int, int]]:
    """Half-open token ranges [a, b): chunk j starts at j(W − O). For L > W there
    are ceil((L − O)/(W − O)) chunks; a span of l tokens is guaranteed to lie
    whole in one chunk only if l <= O + 1."""
    assert 0 <= O < W, "need 0 <= O < W"
    if n_tokens <= W:
        return [(0, n_tokens)]
    n = math.ceil((n_tokens - O) / (W - O))
    return [(j * (W - O), min(n_tokens, j * (W - O) + W)) for j in range(n)]


def window_texts(text: str, spans: Spans, W: int, O: int = 0) -> list[str]:
    return [text[spans[a][0]:spans[b - 1][1]] for a, b in fixed_window(len(spans), W, O)] if spans else [text]


# ---------------------------------------------------------- record-aware
def record_aware(text: str, W_max: int, length: Callable[[str], int]) -> tuple[list[str], str]:
    """Step 8's record-aware rule. The rendered record's first two lines are its
    header h(r) (identifier and date; the title, which names brand and product);
    every later line is one whole field. Returns (chunks, how): 'whole', 'fields'
    (split at field boundaries), or 'sentences'/'hard' when one field alone is
    longer than the budget (a long description), split inside that field with
    its label repeated."""
    if length(text) <= W_max:
        return [text], "whole"
    lines = text.split("\n")
    hdr, fields = "\n".join(lines[:2]), lines[2:]
    fits = lambda body: length(hdr + "\n" + "\n".join(body)) <= W_max          # noqa: E731
    out, cur, how = [], [], "fields"
    for f in fields:
        if fits(cur + [f]):
            cur.append(f)
            continue
        if cur:
            out.append(cur)
            cur = []
        if fits([f]):
            cur = [f]
            continue
        label, _, body = f.partition(": ")                         # one field too long for any piece
        how = "sentences"
        piece: list[str] = []
        for s in re.split(r"(?<=[.!?])\s+", body):
            if fits([f"{label}: " + " ".join(piece + [s])]):
                piece.append(s)
                continue
            if piece:
                out.append([f"{label}: " + " ".join(piece)])
            piece = [s]
            while not fits([f"{label}: " + " ".join(piece)]):     # one sentence too long: cut by words
                how = "hard"
                words = piece[0].split()
                k = len(words) - 1
                while k > 1 and not fits([f"{label}: " + " ".join(words[:k])]):
                    k -= 1
                out.append([f"{label}: " + " ".join(words[:k])])
                piece = [" ".join(words[k:])]
        if piece:
            cur = [f"{label}: " + " ".join(piece)]
    if cur:
        out.append(cur)
    return [hdr + "\n" + "\n".join(g) for g in out], how


# ---------------------------------------------------------------- corpus
def chunk_corpus(rows: list[dict], method: str, spans_fn: Callable[[str], Spans], reserve: int = 0,
                 W: int = 256, O: int = 0, W_max: int = 512) -> tuple[list[dict], dict]:
    """Chunks for every corpus row, each tagged with its record (the citation
    target). W and W_max count tokens including the reserved markers. n_tokens is
    the chunk re-tokenised, as the embedder will see it: a fixed window that starts
    inside a word comes out a few pieces longer than W, which W = 256 against
    W_max = 512 absorbs."""
    length = lambda t: len(spans_fn(t)) + reserve                    # noqa: E731
    chunks, how = [], {}
    for r in rows:
        if method == "fixed":
            texts = window_texts(r["text"], spans_fn(r["text"]), W - reserve, O)
            h = "whole" if len(texts) == 1 else "fixed"
        elif method == "record":
            texts, h = record_aware(r["text"], W_max, length)
        else:
            raise ValueError(method)
        how[h] = how.get(h, 0) + 1
        for j, t in enumerate(texts):
            chunks.append(dict(chunk_id=f"{r['id']}#{j}", record_id=r["id"], j=j, text=t, n_tokens=length(t)))
    return chunks, how


def anonymity(chunks: list[dict], led: dict[str, dict]) -> dict:
    """Step 8's failure, counted. For every record whose unit figure and brand are
    known: does some chunk of that record hold both the figure and the brand's
    first word? 'anonymous' = the figure is present only in chunks that never name
    the brand; 'cut' = no chunk holds the figure whole (a cut through '41,000')."""
    by_rec: dict[str, list[str]] = {}
    for c in chunks:
        by_rec.setdefault(c["record_id"], []).append(c["text"])
    n = anon = cut = 0
    for rid, row in led.items():
        if not (row.get("units_text") and row.get("brand")) or rid not in by_rec:
            continue
        n += 1
        fig, brand = row["units_text"], row["brand"].split()[0].lower()
        has = [t for t in by_rec[rid] if re.search(rf"(?<![\d,]){re.escape(fig)}(?![\d,])", t)]
        if not has:
            cut += 1
        elif not any(re.search(rf"\b{re.escape(brand)}\b", t.lower()) for t in has):
            anon += 1
    return dict(n=n, anonymous=anon, cut=cut)


def save(chunks: list[dict], path: str, meta: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    json.dump(meta, open(path.replace(".jsonl", ".meta.json"), "w"), indent=1)


def load(path: str) -> list[dict]:
    return [json.loads(x) for x in open(path, encoding="utf-8")]


if __name__ == "__main__":
    from app.corpus import load_corpus                                 # noqa: PLC0415
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", required=True, help="directory written by app.corpus")
    ap.add_argument("--method", required=True, choices=["record", "fixed"])
    ap.add_argument("--tokenizer", default="words", help="'words' or a Hugging Face model name")
    ap.add_argument("--w", type=int, default=256, help="fixed: tokens per chunk (markers included)")
    ap.add_argument("--o", type=int, default=0, help="fixed: overlap in tokens")
    ap.add_argument("--w-max", type=int, default=512, help="record: the embedder's input limit (markers included)")
    ap.add_argument("--out", default=None, help="default: <corpus>/chunks_<method>.jsonl")
    a = ap.parse_args()
    rows, led = load_corpus(a.corpus)
    fn, reserve, label = spanner(a.tokenizer)
    chunks, how = chunk_corpus(rows, a.method, fn, reserve, a.w, a.o, a.w_max)
    out = a.out or os.path.join(a.corpus, f"chunks_{a.method}.jsonl")
    params = dict(method=a.method, tokenizer=a.tokenizer, reserve=reserve, W=a.w, O=a.o, W_max=a.w_max)
    save(chunks, out, dict(params, n_records=len(rows), n_chunks=len(chunks), how=how))
    lens = sorted(c["n_tokens"] for c in chunks)
    rec_len = sorted(len(fn(r["text"])) + reserve for r in rows)
    print(f"{a.method} chunking, {label} (markers reserved: {reserve}); params "
          + (f"W {a.w} O {a.o}" if a.method == "fixed" else f"W_max {a.w_max}"))
    print(f"records {len(rows)}: rendered length median {st.median(rec_len):.0f}, p90 "
          f"{rec_len[int(0.9 * len(rec_len))]}, max {rec_len[-1]}; longer than "
          f"{a.w_max if a.method == 'record' else a.w}: {sum(x > (a.w_max if a.method == 'record' else a.w) for x in rec_len)}")
    print(f"chunks {len(chunks)} ({len(chunks) / len(rows):.2f} per record); how records were cut: {how}")
    lim = a.w_max if a.method == "record" else a.w
    print(f"chunk length median {st.median(lens):.0f}, max {lens[-1]}; chunks over the limit ({lim}): "
          f"{sum(x > lim for x in lens)}")
    an = anonymity(chunks, led)
    print(f"records whose unit figure sits only in chunks that never name the brand: {an['anonymous']} / {an['n']}"
          f" ({an['anonymous'] / max(1, an['n']):.1%}); figure cut across a boundary: {an['cut']}")
    print(f"-> {out}")
