"""minigpt/prepare.py — Stage 1: train the tokeniser on a slice of the corpus
and turn the whole corpus into token streams.

Usage: python prepare.py --dir data --vocab 4096 --train-chars 20000000
Reads  <dir>/train.txt and <dir>/valid.txt (separator-delimited stories).
Writes <dir>/tokeniser.json, <dir>/train.bin, <dir>/val.bin.
"""
from __future__ import annotations

import argparse
import os
import time

from data import build_token_stream, read_stories
from tokeniser import Tokeniser

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="data")
ap.add_argument("--vocab", type=int, default=4096)
ap.add_argument("--train-chars", type=int, default=20_000_000,
                help="characters of train.txt used to learn merges (the whole file is then encoded)")
ap.add_argument("--max-stories", type=int, default=None, help="cap on stories encoded (for quick runs)")
args = ap.parse_args()

from data import iter_stories
train_path = os.path.join(args.dir, "train.txt")
val_stories = read_stories(os.path.join(args.dir, "valid.txt"))

slice_text, n = [], 0
for s in iter_stories(train_path):
    slice_text.append(s); n += len(s)
    if n >= args.train_chars:
        break
t0 = time.time()
tok = Tokeniser.train(" ".join(slice_text), args.vocab)
tok.save(os.path.join(args.dir, "tokeniser.json"))
print(f"tokeniser: {len(tok.merges)} merges learned from {n:,} chars in {time.time()-t0:.0f}s "
      f"-> {args.dir}/tokeniser.json")
sample = " ".join(val_stories[:200])
print(f"tokens/word on 200 validation stories: {tok.tokens_per_word(sample):.3f};  "
      f"roundtrip: {tok.decode(tok.encode(sample)) == sample}")
print("first story as tokens:", "|".join(tok.vocab[i].decode('utf-8', 'replace') for i in tok.encode(slice_text[0])[:24]), "...")

t0 = time.time()
n_train = build_token_stream(tok, iter_stories(train_path, args.max_stories), os.path.join(args.dir, "train.bin"))
n_val = build_token_stream(tok, val_stories, os.path.join(args.dir, "val.bin"))
print(f"streams: {n_train:,} train tokens, {n_val:,} validation tokens, written in {time.time()-t0:.0f}s")
