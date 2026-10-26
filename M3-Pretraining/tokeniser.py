"""minigpt/tokeniser.py — byte-level byte-pair encoding, trained from scratch.

Chapter M2 section 4.  Text is split into chunks by a regular expression, each
chunk becomes its UTF-8 bytes, and the most frequent adjacent pair of symbols is
merged into a new symbol until the vocabulary is full.  Encoding replays the
merges in the order they were learned.
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict

# Chunk boundaries: a word with its leading space, a run of digits with its
# leading space, a run of punctuation with its leading space, or whitespace.
# Merges never cross a chunk boundary, so no token spans two words.
PRETOKEN_RE = re.compile(r" ?[^\W\d_]+| ?\d+| ?[^\w\s]+|\s+")

EOT = "<|eot|>"   # end-of-text separator, the one special token (§4.4)


class Tokeniser:
    def __init__(self, merges: list[tuple[int, int]], vocab_size: int):
        self.vocab_size = vocab_size
        self.merges = merges                                   # (a, b) in learned order
        self.merge_rank = {pair: i for i, pair in enumerate(merges)}
        # id -> bytes.  0..255 are the raw bytes; each merge appends one entry.
        self.vocab: list[bytes] = [bytes([i]) for i in range(256)]
        for a, b in merges:
            self.vocab.append(self.vocab[a] + self.vocab[b])
        self.eot_id = vocab_size - 1
        # A small corpus can run out of pairs before the vocabulary is full;
        # the ids between the last merge and eot_id are then simply never emitted.
        assert len(self.vocab) <= self.eot_id, "more merges than the vocabulary has room for"
        self._cache: dict[str, list[int]] = {}

    # ------------------------------------------------------------------ train
    @classmethod
    def train(cls, text: str, vocab_size: int, verbose: bool = False) -> "Tokeniser":
        n_merges = vocab_size - 256 - 1                       # -1 for the special token
        assert n_merges > 0
        # unique chunks with their frequencies; each chunk is a list of symbol ids
        counts = Counter(PRETOKEN_RE.findall(text))
        chunks = [list(c.encode("utf-8")) for c in counts]
        freqs = list(counts.values())

        pair_counts: Counter = Counter()
        where: defaultdict = defaultdict(set)                 # pair -> chunk indices containing it
        for ci, (sym, f) in enumerate(zip(chunks, freqs)):
            for p in zip(sym, sym[1:]):
                pair_counts[p] += f
                where[p].add(ci)

        merges: list[tuple[int, int]] = []
        for step in range(n_merges):
            if not pair_counts:
                break
            best = max(pair_counts, key=lambda p: (pair_counts[p], -p[0], -p[1]))  # deterministic tie-break
            new_id = 256 + step
            merges.append(best)
            if verbose:
                print(f"merge {step:5d}: {best} -> {new_id}  count={pair_counts[best]}")
            for ci in list(where[best]):                       # only chunks that contain the pair change
                sym, f = chunks[ci], freqs[ci]
                for p in zip(sym, sym[1:]):                    # retract this chunk's old pairs
                    pair_counts[p] -= f
                    where[p].discard(ci)
                merged, i = [], 0
                while i < len(sym):
                    if i + 1 < len(sym) and (sym[i], sym[i + 1]) == best:
                        merged.append(new_id); i += 2
                    else:
                        merged.append(sym[i]); i += 1
                chunks[ci] = merged
                for p in zip(merged, merged[1:]):              # add its new pairs
                    pair_counts[p] += f
                    where[p].add(ci)
            pair_counts = Counter({p: c for p, c in pair_counts.items() if c > 0})
        return cls(merges, vocab_size)

    # ----------------------------------------------------------------- encode
    def _encode_chunk(self, chunk: str) -> list[int]:
        if chunk in self._cache:
            return self._cache[chunk]
        sym = list(chunk.encode("utf-8"))
        while len(sym) > 1:
            # the adjacent pair that was learned earliest is merged first
            pairs = zip(sym, sym[1:])
            best = min(pairs, key=lambda p: self.merge_rank.get(p, float("inf")))
            if best not in self.merge_rank:
                break
            new_id, merged, i = 256 + self.merge_rank[best], [], 0
            while i < len(sym):
                if i + 1 < len(sym) and (sym[i], sym[i + 1]) == best:
                    merged.append(new_id); i += 2
                else:
                    merged.append(sym[i]); i += 1
            sym = merged
        self._cache[chunk] = sym
        return sym

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        for piece in text.split(EOT):                          # the special token is never merged into
            for chunk in PRETOKEN_RE.findall(piece):
                ids.extend(self._encode_chunk(chunk))
            ids.append(self.eot_id)
        return ids[:-1]                                        # no trailing separator

    def decode(self, ids: list[int]) -> str:
        out = bytearray()
        for i in ids:
            if i == self.eot_id:
                out += EOT.encode("utf-8")
            else:
                out += self.vocab[i]
        return out.decode("utf-8", errors="replace")           # a split multi-byte char decodes to U+FFFD

    # ------------------------------------------------------------- reporting
    def tokens_per_word(self, text: str) -> float:
        words = len(text.split())
        return len(self.encode(text)) / max(words, 1)

    # ------------------------------------------------------------ save/load
    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump({"vocab_size": self.vocab_size, "merges": self.merges}, f)

    @classmethod
    def load(cls, path: str) -> "Tokeniser":
        with open(path) as f:
            d = json.load(f)
        return cls([tuple(m) for m in d["merges"]], d["vocab_size"])


if __name__ == "__main__":
    import argparse, time
    ap = argparse.ArgumentParser()
    ap.add_argument("corpus")
    ap.add_argument("--vocab", type=int, default=4096)
    ap.add_argument("--max-chars", type=int, default=20_000_000)
    ap.add_argument("--out", default="tokeniser.json")
    args = ap.parse_args()
    text = open(args.corpus, encoding="utf-8").read(args.max_chars)
    t0 = time.time()
    tok = Tokeniser.train(text, args.vocab)
    tok.save(args.out)
    sample = text[:2000]
    print(f"trained {args.vocab} vocab on {len(text):,} chars in {time.time()-t0:.1f}s -> {args.out}")
    print(f"tokens/word on the first 2000 chars: {tok.tokens_per_word(sample):.2f}")
    print("roundtrip ok:", tok.decode(tok.encode(sample)) == sample)
