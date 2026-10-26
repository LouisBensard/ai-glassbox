"""minigpt/explore_fineweb.py — M3 Stage 0: look at the corpus before any model
touches it, and run the chapter's MinHash deduplication scan on a slice.

Chapter M3 steps 1–4: the funnel's output examined (lengths, quality scores,
language mix, raw samples), and step 4's near-duplicate detection executed with
exactly the chapter's scheme — 5-word shingles, k = 112 hash functions in
b = 14 buckets of r = 8 rows, flag threshold a soft step around Jaccard ≈ 0.75.

Usage:
  python explore_fineweb.py data_fw --max-docs 200000 --dedup-docs 4000
"""
from __future__ import annotations

import argparse
import zlib
from collections import Counter, defaultdict

import numpy as np

from prepare_fineweb import iter_docs, shard_paths

# ----------------------------------------------------------- MinHash (step 4)
SHINGLE = 5          # words per shingle
K = 112              # hash functions
B, R = 14, 8         # buckets x rows; K = B * R
_P = (1 << 31) - 1   # Mersenne prime for the universal hash family; a*h < 2^62 fits int64
_rng = np.random.default_rng(42)
_A = _rng.integers(1, _P, size=K, dtype=np.int64)
_B2 = _rng.integers(0, _P, size=K, dtype=np.int64)


def shingle_hashes(text: str) -> np.ndarray:
    """Every 5-word window of the document, each hashed to 32 bits (crc32 —
    deterministic across runs, unlike Python's salted hash())."""
    words = text.lower().split()
    if len(words) < SHINGLE:
        return np.array([zlib.crc32(" ".join(words).encode())], dtype=np.int64)
    return np.array([zlib.crc32(" ".join(words[i:i + SHINGLE]).encode())
                     for i in range(len(words) - SHINGLE + 1)], dtype=np.int64)


def minhash_signature(text: str) -> np.ndarray:
    """K minima of K universal hashes over the shingle set: the fingerprint.
    P(two docs share minimum j) = their Jaccard similarity, which is the
    whole trick (chapter step 4)."""
    h = shingle_hashes(text) % _P                                       # (n_shingles,)
    vals = (_A[:, None] * h[None, :] + _B2[:, None]) % _P               # (K, n_shingles), fits int64
    return vals.min(axis=1)


def flag_probability(s: float, b: int = B, r: int = R) -> float:
    """Chapter step 4's Operation: P(a pair at Jaccard s shares >= 1 bucket) = 1 - (1 - s^r)^b."""
    return 1 - (1 - s ** r) ** b


def jaccard(a: str, b: str) -> float:
    sa, sb = set(shingle_hashes(a).tolist()), set(shingle_hashes(b).tolist())
    return len(sa & sb) / max(1, len(sa | sb))


def dedup_scan(texts: list[str]) -> dict:
    """LSH candidate generation + exact verification on a document slice."""
    buckets: defaultdict = defaultdict(list)          # (band, tuple of 8 minima) -> doc ids
    sigs = [minhash_signature(t) for t in texts]
    for i, sig in enumerate(sigs):
        for band in range(B):
            key = (band, tuple(sig[band * R:(band + 1) * R].tolist()))
            buckets[key].append(i)
    candidates = set()
    for key, members in buckets.items():
        if len(members) > 1:
            for x in range(len(members)):
                for y in range(x + 1, len(members)):
                    candidates.add((members[x], members[y]))
    verified = [(i, j, jaccard(texts[i], texts[j])) for i, j in sorted(candidates)]
    dups = [(i, j, s) for i, j, s in verified if s >= 0.75]
    return dict(n=len(texts), candidates=len(candidates), duplicates=dups)


# ------------------------------------------------------------------- report
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", help="corpus directory (shards/ inside it)")
    ap.add_argument("--max-docs", type=int, default=200_000, help="cap on docs read for the statistics")
    ap.add_argument("--dedup-docs", type=int, default=4_000, help="docs in the MinHash scan (pure Python; keep modest)")
    args = ap.parse_args()

    paths = shard_paths(args.dir)
    cols = ("text", "language", "language_score", "token_count", "score", "int_score")

    texts_for_dedup: list[str] = []
    n_docs, total_tokens = 0, 0
    tok_counts, scores, langs = [], [], Counter()
    int_scores = Counter()
    int_list = []
    samples = []
    for d in iter_docs(paths, columns=cols):
        n_docs += 1
        tok_counts.append(d["token_count"]); total_tokens += d["token_count"]
        scores.append(d["score"]); int_scores[d["int_score"]] += 1; int_list.append(d["int_score"])
        langs[d["language"]] += 1
        if len(texts_for_dedup) < args.dedup_docs:
            texts_for_dedup.append(d["text"])
        if n_docs in (1, args.max_docs // 2, args.max_docs):
            samples.append((n_docs, d["text"][:300]))
        if n_docs >= args.max_docs:
            break

    tc = np.array(tok_counts)
    print(f"shards: {len(paths)}   docs read: {n_docs:,} (capped at {args.max_docs:,})")
    print(f"tokens (from token_count column): {total_tokens:,}   "
          f"doc length p5/p50/p95/max: {np.percentile(tc, 5):.0f} {np.percentile(tc, 50):.0f} "
          f"{np.percentile(tc, 95):.0f} {tc.max():,}")
    print(f"edu score: mean {np.mean(scores):.2f}   int_score histogram: "
          f"{dict(sorted(int_scores.items()))}")
    print(f"language: {dict(langs.most_common(5))}")
    ints = np.array(int_list); toks = np.array(tok_counts)
    for thr in (3, 4):
        keep = ints >= thr
        print(f"quality-filter what-if (step 3): keep int_score >= {thr}: "
              f"{keep.mean():.1%} of docs, {toks[keep].sum() / toks.sum():.1%} of tokens")
    print("--- three raw samples ---")
    for idx, s in samples:
        print(f"[doc {idx}] {s}{'…' if len(s) == 300 else ''}")

    print(f"\n--- MinHash near-duplicate scan on the first {len(texts_for_dedup):,} docs "
          f"({SHINGLE}-word shingles, k={K}, b={B}, r={R}) ---")
    res = dedup_scan(texts_for_dedup)
    involved = {i for i, _, _ in res["duplicates"]} | {j for _, j, _ in res["duplicates"]}
    print(f"candidate pairs: {res['candidates']:,}   verified duplicate pairs (Jaccard >= 0.75): "
          f"{len(res['duplicates']):,}   docs in at least one duplicate pair: "
          f"{len(involved):,} / {res['n']:,} = {len(involved)/max(1,res['n']):.2%}")
    if res["duplicates"]:
        i, j, s = res["duplicates"][0]
        print(f"example pair (J = {s:.2f}):")
        print(f"  [{i}] {texts_for_dedup[i][:140]}…")
        print(f"  [{j}] {texts_for_dedup[j][:140]}…")
    print("\ngate: statistics printed, dedup scan completed, duplicate rate reported -> PASS")


if __name__ == "__main__":
    main()
