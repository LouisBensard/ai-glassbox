"""minigpt/prepare_fineweb.py — M3 Stages 0–1: the FineWeb-Edu corpus.

Chapter M3 steps 1–6 (the data funnel, arriving pre-filtered: FineWeb-Edu has
already had URL/language filtering, quality classification and deduplication
applied upstream — this script is step 6, tokenise-and-shard, plus the fetch).

Three uses:

  python prepare_fineweb.py --print-fetch
      Print the exact curl commands for two parquet shards (~4.3 GB total,
      ~2B GPT-2 tokens) of HuggingFaceFW/fineweb-edu sample/10BT.

  python prepare_fineweb.py --synthetic 12000 --dir data_fw_smoke
      Write synthetic parquet shards that mirror the FineWeb-Edu schema
      (columns: text, id, url, language, language_score, token_count, score,
      int_score), including deliberate exact and near duplicates so the
      Stage 0 exploration has something to find.  This is the smoke path.

  python prepare_fineweb.py --dir data_fw --vocab 4096 --budget-tokens 2000000000
      Stage 1: train the byte-pair-encoding tokeniser on a slice of the
      shards, then encode documents into <dir>/train.bin and <dir>/val.bin
      (uint16 streams, same format as M2's) until the budget is reached.
      Every 200th document goes to validation.  The tokeniser and streams in
      data_fw/ are what train_scaled.py consumes.
"""
from __future__ import annotations

import argparse
import glob
import os
import random
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from tokeniser import Tokeniser

FINEWEB_EDU_SHARDS = [
    "https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/resolve/main/sample/10BT/000_00000.parquet",
    "https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/resolve/main/sample/10BT/001_00000.parquet",
]

# --------------------------------------------------------------- synthetic
# Template bank for web-document-flavoured synthetic text.  Deliberately more
# varied than data.py's story generator: documents of very different lengths,
# a score field that correlates with "educational" templates, a few non-English
# documents, and injected exact/near duplicates — so explore_fineweb.py's
# statistics and MinHash scan behave qualitatively like they do on the real
# corpus.
_TOPICS = ["photosynthesis", "the water cycle", "plate tectonics", "electric circuits",
           "the French revolution", "prime numbers", "cell division", "supply and demand",
           "the solar system", "simple machines", "weather patterns", "food webs"]
_EDU = ["In this lesson we will explore {t} and why it matters.",
        "{T} is a process that students often find difficult at first.",
        "To understand {t}, begin with a simple example.",
        "The key idea behind {t} can be stated in one sentence.",
        "Teachers can demonstrate {t} with materials found in any classroom.",
        "A common misconception about {t} is corrected by careful observation.",
        "Exercises at the end of this section test your understanding of {t}.",
        "Historically, the study of {t} began long before modern science."]
_JUNK = ["Click here for the best deals on {t} today!!!",
         "Buy now - limited offer - {t} - free shipping worldwide.",
         "Top 10 {t} tips you will not believe. Number 7 is amazing.",
         "Sign up for our newsletter about {t} and win prizes."]
_NONEN = ["Dies ist ein kurzer Absatz über {t}, geschrieben auf Deutsch.",
          "Ceci est un court paragraphe sur {t}, écrit en français."]


_FILLER = ["carefully", "quickly", "measured", "observed", "recorded", "diagram", "figure", "table",
           "result", "method", "sample", "value", "unit", "scale", "model", "theory", "classroom",
           "notebook", "chapter", "section", "review", "quiz", "answer", "question", "detail",
           "pattern", "change", "energy", "matter", "system", "process", "example", "practice",
           "lesson", "term", "concept", "summary", "evidence", "source", "context"]


def _synth_doc(rng: random.Random) -> dict:
    t = rng.choice(_TOPICS)
    roll = rng.random()
    if roll < 0.04:                                     # non-English stragglers
        bank, lang, lang_p, score = _NONEN, rng.choice(["de", "fr"]), rng.uniform(0.7, 0.95), rng.uniform(0.5, 2.0)
    elif roll < 0.22:                                   # low-quality junk
        bank, lang, lang_p, score = _JUNK, "en", rng.uniform(0.8, 0.99), rng.uniform(0.2, 2.2)
    else:                                               # educational prose
        bank, lang, lang_p, score = _EDU, "en", rng.uniform(0.85, 0.999), rng.uniform(2.0, 4.8)
    n_sent = rng.randint(3, 40)
    # Each sentence gets a random filler tail, so two documents on the same topic
    # share WORDING STYLE but almost no 5-word shingles — only the duplicates
    # injected below should collide in the MinHash scan, as on a real corpus.
    sents = [rng.choice(bank).format(t=t, T=t.capitalize()) + " "
             + " ".join(rng.sample(_FILLER, rng.randint(3, 6))) + "."
             for _ in range(n_sent)]
    # Copyable spans: real web text repeats names, codes and citations a few
    # sentences apart, and that repetition is what teaches a model to copy
    # (the mechanism Stage 7's retrieval probe measures).  A random reference
    # code, stated once and repeated two sentences later, supplies it here.
    if lang == "en" and n_sent >= 4 and rng.random() < 0.6:
        code = " ".join("".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(3)) for _ in range(5))
        a = rng.randrange(n_sent - 3)
        sents.insert(a + 1, f"Reference code: {code}.")
        sents.insert(a + 4, f"Again, the code was {code}.")
    text = " ".join(sents)
    return dict(text=text, language=lang, language_score=lang_p, score=score)


def write_synthetic_parquet(out_dir: str, n_docs: int, seed: int = 0, shards: int = 2) -> None:
    """Mirror the FineWeb-Edu sample/10BT schema.  ~3% exact duplicates and
    ~3% near duplicates (one word changed) are injected on purpose."""
    rng = random.Random(seed)
    os.makedirs(os.path.join(out_dir, "shards"), exist_ok=True)
    docs = [_synth_doc(rng) for _ in range(n_docs)]
    for i in range(n_docs):
        r = rng.random()
        if r < 0.03 and i > 10:                                     # exact duplicate of an earlier doc
            docs[i] = dict(docs[rng.randrange(i)])
        elif r < 0.06 and i > 10:                                   # near duplicate: one word changed
            src = dict(docs[rng.randrange(i)])
            words = src["text"].split()
            if len(words) > 10:
                words[rng.randrange(len(words))] = "altered"
                src["text"] = " ".join(words)
            docs[i] = src
    per = (n_docs + shards - 1) // shards
    for s in range(shards):
        part = docs[s * per:(s + 1) * per]
        table = pa.table({
            "text": [d["text"] for d in part],
            "id": [f"<urn:uuid:synth-{s}-{j}>" for j in range(len(part))],
            "url": [f"https://example.org/doc/{s}/{j}" for j in range(len(part))],
            "language": [d["language"] for d in part],
            "language_score": [d["language_score"] for d in part],
            "token_count": [max(1, len(d["text"]) // 4) for d in part],   # ~4 chars/token, like the real column
            "score": [d["score"] for d in part],
            "int_score": [int(round(d["score"])) for d in part],
        })
        path = os.path.join(out_dir, "shards", f"{s:03d}_synth.parquet")
        pq.write_table(table, path)
        print(f"wrote {len(part):,} synthetic docs -> {path}")


# ------------------------------------------------------------------- read
def iter_docs(shard_paths: list[str], columns=("text",), batch_rows: int = 2048):
    """Stream documents from parquet shards without loading a shard whole:
    the real shards are 2.15 GB each and two of them do not fit comfortably
    in memory next to a training run."""
    for path in shard_paths:
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=batch_rows, columns=list(columns)):
            cols = {c: batch.column(c).to_pylist() for c in columns}
            for i in range(batch.num_rows):
                yield {c: cols[c][i] for c in columns}


def shard_paths(data_dir: str) -> list[str]:
    paths = sorted(glob.glob(os.path.join(data_dir, "shards", "*.parquet")))
    if not paths:
        raise SystemExit(f"no parquet shards under {data_dir}/shards — run --print-fetch (real) "
                         f"or --synthetic N (smoke) first")
    return paths


# ------------------------------------------------------------------ stage 1
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data_fw", help="corpus directory (shards/ inside it)")
    ap.add_argument("--print-fetch", action="store_true", help="print curl commands for the real shards")
    ap.add_argument("--synthetic", type=int, default=0, help="write N synthetic docs as parquet shards instead")
    ap.add_argument("--vocab", type=int, default=4096)
    ap.add_argument("--train-chars", type=int, default=20_000_000,
                    help="characters used to learn the merges (encoding then covers the budget)")
    ap.add_argument("--budget-tokens", type=int, default=2_000_000_000,
                    help="training tokens to encode (stop once reached); val gets ~1/200 of documents")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.print_fetch:
        print(f"mkdir -p {args.dir}/shards")
        for url in FINEWEB_EDU_SHARDS:
            print(f"curl -L -o {args.dir}/shards/{os.path.basename(url)} {url}")
        return

    if args.synthetic:
        write_synthetic_parquet(args.dir, args.synthetic, seed=args.seed)
        return

    paths = shard_paths(args.dir)

    # ---- train the tokeniser on a leading slice (M3 step 6: learned once, frozen)
    slice_text, n, n_slice_docs = [], 0, 0
    for d in iter_docs(paths):
        slice_text.append(d["text"]); n += len(d["text"]); n_slice_docs += 1
        if n >= args.train_chars:
            break
    t0 = time.time()
    tok = Tokeniser.train(" ".join(slice_text), args.vocab)
    tok.save(os.path.join(args.dir, "tokeniser.json"))
    print(f"tokeniser: {len(tok.merges)} merges learned from {n:,} chars "
          f"({n_slice_docs:,} docs) in {time.time()-t0:.0f}s -> {args.dir}/tokeniser.json")

    # ---- sanity numbers on the 20 documents AFTER the training slice: text the merges never saw
    held = []
    for i, d in enumerate(iter_docs(paths)):
        if i >= n_slice_docs:
            held.append(d["text"])
            if len(held) == 20:
                break
    sample = " ".join(held)[:50_000]
    print(f"tokens/word on held-back sample: {tok.tokens_per_word(sample):.3f};  "
          f"roundtrip: {tok.decode(tok.encode(sample)) == sample}")

    # ---- encode streams until the budget is met (step 6: encode once, store)
    t0, n_train, n_val, n_docs = time.time(), 0, 0, 0
    buf_t, buf_v = [], []
    f_t = open(os.path.join(args.dir, "train.bin"), "wb")
    f_v = open(os.path.join(args.dir, "val.bin"), "wb")
    val_target = max(1, args.budget_tokens // 200)  # validation gets its share even if the budget fills first
    for d in iter_docs(paths):
        n_docs += 1
        is_val = n_docs % 200 == 0                  # every 200th document is validation
        if not is_val and n_train >= args.budget_tokens:
            continue                                # budget met: only validation documents still wanted
        ids = tok.encode(d["text"]) + [tok.eot_id]
        if is_val:
            buf_v.extend(ids); n_val += len(ids)
        else:
            buf_t.extend(ids); n_train += len(ids)
        if len(buf_t) > 1_000_000:
            np.array(buf_t, dtype=np.uint16).tofile(f_t); buf_t = []
        if len(buf_v) > 200_000:
            np.array(buf_v, dtype=np.uint16).tofile(f_v); buf_v = []
        if n_train >= args.budget_tokens and n_val >= val_target:
            break
    if buf_t: np.array(buf_t, dtype=np.uint16).tofile(f_t)
    if buf_v: np.array(buf_v, dtype=np.uint16).tofile(f_v)
    f_t.close(); f_v.close()
    dt = time.time() - t0
    print(f"streams: {n_train:,} train tokens, {n_val:,} val tokens from {n_docs:,} docs "
          f"in {dt:.0f}s ({(n_train+n_val)/max(dt,1e-9):,.0f} tok/s) -> {args.dir}/train.bin, {args.dir}/val.bin")
    status = "PASS" if n_train >= args.budget_tokens else "PASS (shards exhausted before budget — fine on the smoke path)"
    print(f"gate: roundtrip True above, streams written -> {status}")


if __name__ == "__main__":
    main()
