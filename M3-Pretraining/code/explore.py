"""minigpt/explore.py — look at the corpus before any model touches it (Stage 0).

Usage: python explore.py data/train.txt [--max-stories N]
"""
from __future__ import annotations

import argparse
import os
from collections import Counter

import numpy as np

from data import read_stories

ap = argparse.ArgumentParser()
ap.add_argument("path")
ap.add_argument("--max-stories", type=int, default=200_000)
args = ap.parse_args()

size = os.path.getsize(args.path)
stories = read_stories(args.path, args.max_stories)
print(f"file: {args.path}  {size/1e6:,.1f} MB on disk")
print(f"stories read: {len(stories):,} (capped at {args.max_stories:,})")

chars = np.array([len(s) for s in stories])
words = np.array([len(s.split()) for s in stories])
print("\nstory length, characters  p5/p50/p95/max:", *np.percentile(chars, [5, 50, 95]).astype(int), chars.max())
print("story length, words       p5/p50/p95/max:", *np.percentile(words, [5, 50, 95]).astype(int), words.max())
print(f"total characters: {chars.sum():,}   total words: {words.sum():,}   chars/word: {chars.sum()/words.sum():.2f}")

wc = Counter(w.strip('.,!?"\'').lower() for s in stories for w in s.split())
print(f"\ndistinct words (case-folded, punctuation-stripped): {len(wc):,}")
print("top 20:", ", ".join(f"{w}({c:,})" for w, c in wc.most_common(20)))
cover = np.cumsum([c for _, c in wc.most_common()]) / sum(wc.values())
print("words needed to cover 50% / 90% / 99% of tokens:",
      int(np.searchsorted(cover, .5)) + 1, int(np.searchsorted(cover, .9)) + 1, int(np.searchsorted(cover, .99)) + 1)

cc = Counter(c for s in stories for c in s)
non_ascii = {c: n for c, n in cc.items() if ord(c) > 127}
print(f"\ndistinct characters: {len(cc)}   non-ASCII characters: {len(non_ascii)}  "
      f"({sum(non_ascii.values()):,} occurrences)")
if non_ascii:
    print("most common non-ASCII:", ", ".join(f"{c!r}({n})" for c, n in Counter(non_ascii).most_common(8)))
print("newlines inside stories:", sum(s.count("\n") for s in stories))

print("\n--- three raw samples ---")
for i in [0, len(stories) // 2, len(stories) - 1]:
    print(f"[{i}] {stories[i][:400]}{'…' if len(stories[i]) > 400 else ''}\n")
