"""minigpt/data.py — corpus handling: fetch, synthesise, explore, tokenise, batch.

Chapter M2 §4 (tokenising the corpus) and §10 (batches in tokens).  Stage 0 of
the lab guide.  Stories are separated in the text files by the literal line
<|endoftext|>, which is TinyStoriesV2's convention; the synthetic generator
writes the same format so every downstream stage is exercised identically.
"""
from __future__ import annotations

import os
import random

import numpy as np

SEP = "<|endoftext|>"

TINYSTORIES_V2 = {
    "train": "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt",
    "valid": "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt",
}


# ------------------------------------------------------------- synthetic
_NAMES = ["Tom", "Lily", "Ben", "Mia", "Sam", "Anna", "Max", "Sue"]
_ANIMALS = ["cat", "dog", "bird", "frog", "bunny", "duck", "fox", "bear"]
_ADJ = ["big", "small", "red", "blue", "happy", "sad", "soft", "shiny"]
_THINGS = ["ball", "hat", "box", "cake", "kite", "book", "cup", "star"]
_PLACES = ["park", "house", "garden", "beach", "forest", "kitchen", "school", "pond"]
_VERBS = ["saw", "found", "wanted", "liked", "lost", "made", "had", "took"]


def synthetic_story(rng: random.Random) -> str:
    n, a, adj, th, pl, v = (rng.choice(x) for x in (_NAMES, _ANIMALS, _ADJ, _THINGS, _PLACES, _VERBS))
    n2 = rng.choice([x for x in _NAMES if x != n])
    s = [f"Once upon a time, there was a {adj} {a} named {n}.",
         f"{n} {v} a {rng.choice(_ADJ)} {th} in the {pl}.",
         rng.choice([f"{n} was very happy.", f"{n} did not know what to do.", f"It was a {rng.choice(_ADJ)} day."]),
         rng.choice([f"Then {n2} came to the {pl}.", f"{n2} said, \"Can I play too?\"", f"{n2} wanted the {th}."]),
         rng.choice([f"They played with the {th} all day.", f"{n} gave the {th} to {n2}.",
                     f"{n} and {n2} became good friends.", f"The {a} ran home. The end."])]
    return " ".join(s[: rng.randint(3, 5)])


def write_synthetic(path: str, n_stories: int, seed: int = 0) -> None:
    rng = random.Random(seed)
    with open(path, "w", encoding="utf-8") as f:
        for _ in range(n_stories):
            f.write(synthetic_story(rng) + "\n" + SEP + "\n")


# ----------------------------------------------------------------- read
def iter_stories(path: str, max_stories: int | None = None):
    """Yield stories one at a time without holding the file in memory: the
    real train file is 2.2 GB and a list of its token ids would not fit."""
    buf, n = [], 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip() == SEP:
                story = "".join(buf).strip()
                buf = []
                if story:
                    yield story
                    n += 1
                    if max_stories and n >= max_stories:
                        return
            else:
                buf.append(line)
    story = "".join(buf).strip()
    if story and not (max_stories and n >= max_stories):
        yield story


def read_stories(path: str, max_stories: int | None = None) -> list[str]:
    """The whole corpus as a list — fine for validation files and smoke corpora."""
    return list(iter_stories(path, max_stories))


# --------------------------------------------------------------- tokens
def build_token_stream(tok, stories, out_path: str, flush_every: int = 5_000) -> int:
    """Encode every story, append the separator token, and stream the ids to
    disk as uint16 (the vocabulary is below 65,536).  `stories` may be a list
    or a generator.  Returns the token count."""
    total, buf = 0, []
    with open(out_path, "wb") as f:
        for i, s in enumerate(stories, 1):
            buf.extend(tok.encode(s))
            buf.append(tok.eot_id)
            if i % flush_every == 0:
                np.array(buf, dtype=np.uint16).tofile(f); total += len(buf); buf = []
        if buf:
            np.array(buf, dtype=np.uint16).tofile(f); total += len(buf)
    return total


def load_token_stream(path: str) -> np.ndarray:
    return np.memmap(path, dtype=np.uint16, mode="r")


def get_batch(data: np.ndarray, batch: int, context: int, rng: np.random.Generator):
    """batch random windows of context+1 tokens; x is the window, y the same
    window shifted by one — the next-token targets at every position (§10)."""
    import torch
    starts = rng.integers(0, len(data) - context - 1, size=batch)
    x = np.stack([data[s: s + context] for s in starts]).astype(np.int64)
    y = np.stack([data[s + 1: s + 1 + context] for s in starts]).astype(np.int64)
    return torch.from_numpy(x), torch.from_numpy(y)


def unigram_entropy(data: np.ndarray, vocab_size: int) -> float:
    """Entropy in nats of the token frequencies: the loss a model that ignores
    context entirely would reach.  The Stage 5 gate is 'below this'."""
    counts = np.bincount(np.asarray(data, dtype=np.int64), minlength=vocab_size).astype(np.float64)
    p = counts / counts.sum()
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


if __name__ == "__main__":
    import argparse, sys
    ap = argparse.ArgumentParser(description="fetch or synthesise the corpus")
    ap.add_argument("--synthetic", type=int, default=0, help="write N synthetic stories instead of fetching")
    ap.add_argument("--dir", default="data")
    args = ap.parse_args()
    os.makedirs(args.dir, exist_ok=True)
    if args.synthetic:
        write_synthetic(os.path.join(args.dir, "train.txt"), args.synthetic, seed=0)
        write_synthetic(os.path.join(args.dir, "valid.txt"), max(args.synthetic // 20, 50), seed=1)
        print(f"wrote {args.synthetic} synthetic stories to {args.dir}/train.txt")
    else:
        print("fetch with:")
        for split, url in TINYSTORIES_V2.items():
            print(f"  curl -L -o {args.dir}/{split}.txt {url}")
        sys.exit(0)
