# M10 — The recall question-answering lab

The build for chapter M10 (*Applied systems*). It builds request R from the chapter: cited answers to
product-safety questions over the US Consumer Product Safety Commission's (CPSC) recall notices, with
every component measured on a private, program-keyed item set. Each stage below is one runnable,
checkable increment, in dependency order. Run everything from the repository root.

Stages 0–12, in order: the records, the corpus and its two chunkers, the item set, keyword search,
vector search, fusion and reranking, the context, generation and the answer check, the whole stack
run on every item and scored, the ablations, the position test, the alternatives (counting route,
closed book, agent), fine-tuning, and production, cost and the decision memo. The traced pass then
walks the chapter's question through every file, and the success criterion closes the module.

## What M10 adds to the repository

| path | status | what |
|---|---|---|
| `app/` | new | the M10 package; `python -m app.<module>` |
| `tests/test_app_*.py` | new | one test file per stage group |
| `README.M10.md`, `WALKTHROUGH.M10.md` | new | this lab guide; the chapter-to-code map |
| `run_smoke.sh` | modified | M7's, M8's and M9's versions merged (each was forked from M5's and lacked the others' blocks); M10 block added |
| `.gitignore` | modified | the same three merged; M10 block added (`app/private/`, `data_cpsc*/`, `app_out*/`) |
| `requirements.txt` | modified | `transformers` added (the embedder, reranker and their tokenizers) |

No inherited source file is changed. M10 imports M8's `agent/models.py` (Stage 6: the generator is
M8's `AnthropicModel` with a different request body), M7's `eval/judge.py` (the key loader and the
free-text judge) and M7's `eval/stats.py` (Wilson intervals; later the paired tests).

## Setup (the Mac)

Every M10 stage targets the reader's machine: macOS on Apple Silicon (M4 Pro, 24 GB). No stage
needs a rented GPU.

```bash
cd /path/to/repo                      # the course repository root
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
git check-ignore -q app/private/items.jsonl && echo "private items are git-ignored"   # must print the message
```

Stages 0–3 need only Python and `pytest`; Stage 1's real run also loads the embedding model's
tokenizer. Stages 4–7 download two models from Hugging Face on first use: bge-small-en-v1.5
(about 130 MB) and ms-marco-MiniLM-L6-v2 (about 90 MB). Device selection is automatic (CUDA, then
the Mac's MPS, then the CPU); if MPS fails on an operation, the model moves to the CPU and says so.

From Stage 6 on, the generator is Claude Haiku 5.5 through Anthropic's API, which needs a key:

```bash
cp .env.example .env        # then edit .env: ANTHROPIC_API_KEY=<your key>; .env is git-ignored
```

The key is read from the environment or `.env`, sent only in the request header, and never printed
or written to a file. Without a key every stage still runs: it prints one `SKIP` line and uses a
stand-in (the stub generator, M7's stub judge), whose numbers test the code, not any model.

## The data

| | |
|---|---|
| source | CPSC Recalls Retrieval web service |
| URL | `https://www.saferproducts.gov/RestWebServices/Recall?format=json` (resolves; no key) |
| what one call returns | the whole collection: every recall notice, as one JSON list |
| size | about 27 MB and 9,800 records in 2026, per a third-party report; Stage 0 measures it |
| licence | US government work, public domain (data.gov lists the usa.gov public-domain licence) |
| fetch | `python -m app.data --dir data_cpsc` (about a minute `[ESTIMATE]`) |

The download is **untrusted input**, handled as such: it goes into its own directory
(`data_cpsc/`), which holds nothing else; it is streamed under a 300 MB cap to a `.part` file,
parsed as JSON only (never executed or unpickled), shape-checked, and renamed to `recalls.json`
only if the check passes. Do not run any program from inside `data_cpsc/`.

**The item set is private.** Stage 2 draws it with a secret seed into `app/private/`, which
`.gitignore` excludes. Never print an item, paste one into a hosted chat model, or commit the
directory. The commands below report counts only; that is by design, and the tests check it.

## The smoke path (synthetic data, any machine, about five minutes)

```bash
./run_smoke.sh m10
```

It runs Stages 0–12 and the traced pass on 3,000 synthetic records in the CPSC schema (`app/data.py::synthetic`), with
the same code paths as the real run. What differs, and why:

- whitespace words stand in for the tokenizer, and a public seed (`smoke-2026`) draws a smoke item
  set into `app/private/smoke/`, never touching a real one;
- the encoder, reranker and a small decoder are **built offline with random weights**
  (`app/smoke_models.py`), because the build container cannot download models. Their rankings mean
  nothing: dense search alone finds almost nothing, and the reranker shuffles the shortlist, so the
  smoke run sets τ = 0 (with untrained logits near zero, σ(z) is about 0.5 and τ = 0.5 would abstain
  at random);
- the generator, the judge and the agent's model are stand-ins, even if a key is present (`--stub`,
  `--stub-judge`): the smoke path never spends money;
- Stage 11 fine-tunes the small random decoder instead of Qwen3-0.6B, on fewer pairs, and scores
  100 items.

Measured in-container (2 CPU cores, Python 3.13.18, torch 2.14.1, transformers 5.23.0): 4 min 42 s for `./run_smoke.sh m10` (Stages 0–12 and the traced pass), every
test passing. The numbers quoted as "smoke" below come from that run.

---

## Stage 0 — The records, fetched and explored

**Purpose.** Get the collection onto disk and look at it before anything reads it.

- **Files:** `app/data.py` (`fetch`, `load`, `check_schema`, `synthetic`), `app/explore.py`.
- **Chapter:** step 7 ("Bought: the records themselves").
- **Target:** the Mac. Network: one HTTPS call. Cost: nothing.

**Run.**

```bash
python -m app.data --dir data_cpsc
python -m app.explore --data data_cpsc/recalls.json
python -m app.explore --data data_cpsc/recalls.json --show <recall number>   # any one record, raw and rendered
python -m pytest tests/test_app_data.py -q
```

**Expected output.** `app.data` prints the record count, megabytes, seconds and the file's
SHA-256, and writes `data_cpsc/fetch_manifest.json` beside the data. "Worked" means a count in the
thousands and a manifest; "merely ran" would be a handful of records or an error page, which
`load` rejects (the tests check both, against a local server).

`app.explore` prints twelve sections. Things worth staring at in the real output:

- **dates and recalls per year** — the collection's span, and roughly how many notices a year
  arrive (the chapter assumed about 312 a year after the generator's cutoff; this is the measured
  version).
- **list fields (0 / 1 / 2+)** — how often a notice has several products or countries, or none.
  Every "2+" is a record on which units or country of manufacture has no single answer, so the item
  generator never asks about it.
- **NumberOfUnits strings** — the share that reads as a number, how many say "million", how many
  carry an aside about Canada or Mexico (the extraction trap in toy question q), and examples that
  do not parse.
- **titles** — the share of the form "‹brand› Recalls ‹product› … Due to ‹hazard›", and examples
  that are not (joint recalls, passive titles). Items need the brand from the title.
- **Retailers** — the share naming exactly one chain. Multi-store lines are not askable.
- **encoding quirks** — non-breaking spaces, carriage returns, HTML entities, curly quotes.
  `app/corpus.py::clean` turns the first three into plain text and keeps curly quotes.
- **duplicates** — repeated titles and brand-plus-product pairs: re-announcements. These are the
  records the uniqueness check of Stage 2 excludes, and the source of the chapter's
  "right answer, wrong record" case.
- **rendered length** — words per rendered record, and how many exceed about 390 words (about 512
  tokens at ~1.3 tokens per word `[ESTIMATE]`; Stage 1 counts real tokens).

Smoke, for comparison (synthetic, so the shares are whatever the generator was told): 3,000
records, 4.1 MB; 7.9% with several products; 13.0% of unit strings say "million"; 1.8% of
rendered records are longer than 390 words.

**Gate.** `pytest tests/test_app_data.py` passes (5 tests), and on the real file the schema check
line reads `not_object 0` with `missing_required` under 5% of `n`.

---

## Stage 1 — The corpus, the ledger, and two chunkers

**Purpose.** Render each record as text, keep its fields in a ledger, stamp its provenance, and cut
it into chunks two ways: record-aware, and fixed windows.

- **Files:** `app/corpus.py` (`render`, `ledger_row`/`ledger`, the field parsers, `provenance`,
  `build`), `app/chunk.py` (`fixed_window`, `record_aware`, `spanner`, `chunk_corpus`, `anonymity`).
- **Chapter:** step 7 (rendering, ledger), step 8 (chunking), step 41 (provenance).
- **Target:** the Mac, CPU, seconds.

**Run.**

```bash
python -m app.corpus --data data_cpsc/recalls.json --out app_out
python -m app.chunk --corpus app_out --method record --tokenizer BAAI/bge-small-en-v1.5 --w-max 512
python -m app.chunk --corpus app_out --method fixed  --tokenizer BAAI/bge-small-en-v1.5 --w 256 --o 0
python -m pytest tests/test_app_corpus.py tests/test_app_chunk.py -q
```

`--tokenizer` names the embedding model whose input limit the chunks must respect: bge-small-en-v1.5
reads at most 512 tokens, two of which are its start and end markers (the program reserves them).
`--tokenizer words` works offline and counts whitespace words instead.

**Expected output.** `app.corpus` prints records in, malformed records dropped, repeated recall
numbers (the latest kept), rendered lengths, and for each ledger field the share of records with
one well-defined value. That share is the ceiling on how many items can ask about the field.

Each `app.chunk` run prints the records longer than the limit, the chunk count, how records were
cut (`whole`, `fields`, `sentences`, `hard` for record-aware; `whole`, `fixed` for fixed windows),
and one line that is step 8's failure counted on the whole corpus:

```
records whose unit figure sits only in chunks that never name the brand: … / …
```

That line is the stage's main result. For record-aware chunks it must be 0, because every piece
repeats the header that names the brand. For fixed windows it is the number of records in which a
cut separated the figure from the name it belongs to, the T26-003 failure. Smoke (whitespace words;
record-aware at 160 words, fixed at 60): record-aware 0 of 2,483; fixed 232 of 2,483 (9.3%). The
real number at 256 tokens is what Stage 8's paired test then prices in answer accuracy. Also note
"longer than 512" in the record-aware run: the chapter assumed most records fit; this is the count.

`app_out/` then holds `corpus.jsonl` (id, date, text, provenance), `ledger.jsonl`,
`corpus_manifest.json`, and `chunks_record.jsonl` / `chunks_fixed.jsonl` with their `.meta.json`.

**Gate.** Both test files pass (14 tests; the step 7 rendering of T26-003 must match the chapter
character for character, and step 8's table must come out as printed), and the record-aware run
prints `0 / …` on the anonymity line and `chunks over the limit (512): 0`.

---

## Stage 2 — The item set and its audit

**Purpose.** Draw the evaluation items by program from the ledger, with a secret seed, and audit
them without printing any.

- **Files:** `app/items.py` (`generate`, `category`, `phrase`, `overlap`, `identity_counts`,
  `counting_items`, `handwritten_slots`), `app/validate.py` (`audit`, `fill_truth`).
- **Chapter:** step 26 (and step 28 for the counting items; M7's golden-set protocol).
- **Target:** the Mac, CPU, seconds.

**Run.**

```bash
python -m app.items --corpus app_out --private app/private
python -m app.validate --corpus app_out --private app/private
python -m pytest tests/test_app_items.py -q
```

The first command creates `app/private/seed.txt` and `app/private/canary.txt` (owner-readable
only) on first use and refuses to redraw an existing set without `--force`: a set is drawn once,
and its hash may already be recorded. It writes 300 single-record items, 12 free-text items
(rubrics built from the record's hazard fields) and 8 counting items to `app/private/items.jsonl`,
and 15 empty hand-written slots to `app/private/handwritten.jsonl`.

**Expected output.** Counts by kind and field, and the reasons draws were dropped: no brand in the
title, no category in the table, brand and category not unique in the corpus, overlap above the cap
of 0.5. `app.validate` prints the overlap distribution, the counting truths, the hand-written slot
status, whether `app/private/` is git-ignored, every failure (there should be none), the combined
SHA-256 of the two item files, and `AUDIT PASSED`. Nothing it prints is an item. Smoke: 300 single,
12 free-text, 8 counting, 15 hand-written (filled by program in smoke mode only); overlap mean 0.27,
maximum 0.50; failures none.

What to look at in the real run: the "not unique" count (brands with several recalls of the same
category, the re-announcements Stage 0 found), and the field mix, which follows the askable shares
of Stage 1.

**The hand-written items.** Open `app/private/handwritten.jsonl` in an editor. For each slot,
choose a recall (`python -m app.explore --data data_cpsc/recalls.json --show <number>` shows one),
write a question the way a colleague on the product-safety team would ask it, and set `truth_id`
to the recall number and `field` to one of `units, remedy, month, country, retailer, incidents`.
Do not type the answer: `app.validate` reads it from the ledger and reports a slot whose field has
no single value for that record. Write them from memory of the record, not by copying it; the audit
reports their overlap too. Then rerun `app.validate`. Slots left as `TODO` are skipped by later
stages; `--require-handwritten` makes the audit fail while any remain.

**Record the hash.** Put the printed SHA-256 somewhere public before running any configuration on
the items (a commit message is enough: `git commit --allow-empty -m "M10 item set sha256 …"`).
Any later edit to the items changes it.

**Gate.** `AUDIT PASSED` with `failures: none` and `private directory: ignored`, and
`tests/test_app_items.py` passes (8 tests, including one that runs the command line and checks that
no question, record id, seed or canary appears in what it prints).

---

## Stage 3 — The keyword index and BM25

**Purpose.** Build the postings index over the chunks and rank by BM25; measure keyword search alone
on the items.

- **Files:** `app/lexical.py` (`tokenise`, `terms`, `build_index`, `bm25`, `search`).
- **Chapter:** step 9 (the index), step 15 (BM25), step 28 (the counting question through keyword search).
- **Target:** the Mac, CPU, seconds.

**Run.**

```bash
python -m app.lexical --toy
python -m app.lexical --chunks app_out/chunks_record.jsonl --q "a question of your own"
python -m app.lexical --chunks app_out/chunks_record.jsonl --items app/private/items.jsonl
python -m app.lexical --chunks app_out/chunks_fixed.jsonl  --items app/private/items.jsonl
python -m pytest tests/test_app_lexical.py -q
```

**Expected output.** `--toy` recomputes the chapter's numbers with the chapter's value in brackets
after each: chunk lengths 62, 59, 73, 58, 57, 64; average 62.17; the postings of q's seven terms;
idf 1.0296; BM25 T26-006 2.8082 above T26-003 2.6992 (keyword search ranks the wrong record first);
the saturation row; and the counting question's top two, T26-004 0.530 and T26-001 0.517.

On the real chunks the index line gives chunks, distinct terms and postings, and the most widespread
terms with their idf: the template's own labels ("units", "remedy", "sold") occur in nearly every
chunk and carry almost no weight, which is idf doing its job. The `--items` line gives keyword
search's hit@1, 5, 20 and 50 on the single-record items: the first measured retrieval number, and
the keyword-only row that Stage 8 tests against the full stack. Smoke: hit@5 0.962 on record-aware
chunks and 0.933 on fixed windows. The smoke brands are all distinct invented words, which flatters
keyword search; real brands repeat across many recalls, so expect the real number lower.

**Gate.** Every bracketed value in `--toy` equals the number before it, and
`tests/test_app_lexical.py` passes (7 tests, including BM25 by postings against the formula applied
to every chunk).

---

## Stage 4 — The encoder and the vector matrix

**Purpose.** Embed every chunk once with bge-small-en-v1.5, store the matrix with its ids, and
measure vector search alone.

- **Files:** `app/dense.py` (`pool`, `Embedder.encode`, `build_matrix`, `info_nce`, `info_nce_grad`,
  `search_exact`).
- **Chapter:** steps 10 (the encoder), 11 (the matrix), 12 (the contrastive loss, and the guided
  derivation's result), 16 (vector search).
- **Target:** the Mac, MPS. Time `[ESTIMATE]`: the chapter's conservative 229 s for bge-small on the
  whole corpus at 10¹² FLOP/s; the M4 Pro's GPU should be faster, and the command prints the measured
  seconds. Qwen3-Embedding-0.6B, the optional second encoder, is 18 times the compute (step 11's
  68 minutes at the same rate).

**Run.**

```bash
python -m app.dense --toy
python -m app.dense --chunks app_out/chunks_record.jsonl --model BAAI/bge-small-en-v1.5 --out app_out/dense_bge
python -m app.dense --index app_out/dense_bge --items app/private/items.jsonl
python -m app.dense --chunks app_out/chunks_fixed.jsonl  --model BAAI/bge-small-en-v1.5 --out app_out/dense_bge_fixed
python -m pytest tests/test_app_dense.py -q
# optional, the decoder-based encoder of step 10's table (last-token pooling; a download of about 1.2 GB):
python -m app.dense --chunks app_out/chunks_record.jsonl --model Qwen/Qwen3-Embedding-0.6B --out app_out/dense_qwen
```

The second build (fixed windows) is the vector matrix for Stage 8's chunking comparison: a matrix is
tied to one chunking, and `app.run` refuses a matrix built from other chunks.

**Expected output.** `--toy` recomputes steps 10, 12 and 16 with the chapter's value in brackets:
u_q (0.708, 0.657, 0.051, 0.253), the six cosines, the dense list [003, 002, 006, 005, 001, 004], the
softmax at T_c = 0.05 (T26-003 0.9152), L 0.0886, the gradient (−0.179, −0.399, 0.026, 0.387), the
moved vector and L 0.0861, and at T_c = 1, p₊ 0.226 and L 1.488. The build prints the matrix shape
(chunks × 384), its size at 32 bits (step 11 predicted 15.1 MB for one chunk per record) and the
seconds it took. The `--index … --items` line is vector search alone: hit@1, 5, 20, 50 on the items
with one truth record. Compare it with Stage 3's keyword line on the same items: where each beats the
other is step 16's point, and the reason the stack runs both.

What "merely ran" looks like: a hit rate near zero (the smoke path's random encoder scores 0.003 at
hit@5, about what chance gives for an untrained encoder). On the real model, a near-zero rate means the
query prefix or pooling rule is wrong for the model; check `meta.json`.

**Gate.** `tests/test_app_dense.py` passes (7 tests: the three pooling rules under left and right
padding, the step 10–16 numbers, `info_nce_grad` equal to automatic differentiation at three sizes,
exact search equal to a full sort, unit-norm vectors, last-token pooling on a causal model, ids kept
in order), and every bracketed `--toy` value matches.

---

## Stage 5 — Fusion and the reranker

**Purpose.** Merge the keyword and vector lists by rank, and rerank the shortlist with the
cross-encoder; measure the reranker's speed on this machine.

- **Files:** `app/fuse.py` (`rrf`), `app/rerank.py` (`CrossEncoderReranker.score`, `bce`, `rerank`).
- **Chapter:** steps 13 (how the reranker was trained), 18 (reciprocal rank fusion), 19 (reranking).
- **Target:** the Mac, MPS, seconds.

**Run.**

```bash
python -m app.fuse --toy
python -m app.rerank --toy
python -m app.rerank --model cross-encoder/ms-marco-MiniLM-L6-v2 --time 20
python -m pytest tests/test_app_rerank.py -q
```

**Expected output.** `app.fuse --toy` prints step 18's table (T26-003 0.03252 ahead of T26-006
0.03227 by 0.00025) and the shortlist [003, 006, 002, 005]; `app.rerank --toy` prints step 13's
loss table and step 19's reranked order [003, 006, 005, 002]. The `--time 20` line is the measurement
step 3 left open: 20 pairs of about 370 tokens, the real shortlist, scored on this machine. Step 3
assumed 326 ms at 10¹² FLOP/s and the model card reports about 11 ms on a V100; the Mac's number
replaces both in step 37's latency budget. Smoke (the random-weight stand-in, 2 layers of width 64, on
2 CPU cores): about 50 ms for 20 pairs (53 ms in the recorded run). That says nothing about the real model's speed.

**Gate.** `tests/test_app_rerank.py` passes (5 tests: step 18's table, RRF's tie and repeat rules,
step 13's losses and their stability at |z| = 800, step 19's order, and a cross-encoder giving one
logit per pair, the same whatever batch the pair is scored in), and the toy lines match their brackets.

---

## Stage 6 — The context, the generator and the answer check

**Purpose.** Keep the top k, abstain when even the best is weak, lay out the prompt, generate the
two-line cited answer, and check it against what it cites.

- **Files:** `app/context.py` (`select`, `assemble`, `BRIEF`), `app/generate.py` (`AnswerModel`,
  `answer`, `get_generator`, `StubAnswerer`), `app/check.py` (`parse_output`, `numbers`, `months`,
  `check_answer`).
- **Chapter:** steps 20 (cut-off and abstention), 21 (the context), 22 (generation), 23 (the check).
- **Target:** the Mac; one API call. Cost: about $0.0002.

**Run.**

```bash
python -m app.context --toy
python -m app.generate --toy          # Claude Haiku 5.5 if a key is set; the stub otherwise (one SKIP line)
python -m app.check --toy
python -m pytest tests/test_app_answer.py -q
```

**Expected output.** `app.context --toy` prints step 20's decision (best σ 0.998 ≥ τ 0.5, context
[T26-003, T26-006]; the per-chunk threshold rule would keep only T26-003), the prompt-length arithmetic
(P = 1,970 tokens at real scale) and the prompt itself: the brief, then the two records in tags, then
q. `app.generate --toy` sends that prompt to Haiku 5.5. Worked: `Answer: About 41,000` and
`Sources: T26-003`, with the provider's token counts and the dollars. Worth staring at: whether a real
model falls into any of step 22's three traps (43,300, 2,300, or 26,000 citing T26-006) on this one
question; Stage 7 counts them across the item set. `app.check --toy` prints step 23's five rows: the
check passes 41,000 and stops 43,300 and the mismatched citation, and it passes 2,300 and 26,000,
which only the answer key can catch.

`AnswerModel` is M8's `AnthropicModel` with one method changed: M8's request body always sends tools
and a `tool_choice`, which a request without tools must not, and it sets no temperature. The answer
needs neither tools nor sampling, so `body()` drops both and sets temperature 0.

**Gate.** `tests/test_app_answer.py` passes (11 tests, including the request body checked against a
local stand-in for the Messages API: no tools, temperature 0, the brief as the system text, and the
cost from the returned usage at Haiku 5.5's $0.10 and $0.50 per million tokens).

---

## Stage 7 — The whole stack on every item, scored

**Purpose.** Run every item through the full configuration with every component timed, and report the
three scores, the two-by-two, latency and cost.

- **Files:** `app/run.py` (`Config`, `Stack.retrieve`, `Stack.ask`, `run`, `build_stack`),
  `app/score.py` (`norm`, `three_scores`, `summarise`, `two_by_two`, `headroom`, `grade_free_text`,
  `kappa`), `app/report.py` (`report`, `latency`, `write_cells`, `label`).
- **Chapter:** steps 24 (three exact scores), 25 (the two-by-two), 37 (the latency budget, measured).
- **Target:** the Mac (MPS for the encoder and reranker) and the API. Cost `[ESTIMATE]`: about $0.07
  per configuration at step 21's $0.000217 a question, a little more for retries; about $0.05 for the
  judge's 12 free-text marks. Time `[ESTIMATE]`: about a second per item, most of it the API call.

**Run.**

```bash
R="--chunks app_out/chunks_record.jsonl --dense app_out/dense_bge --reranker cross-encoder/ms-marco-MiniLM-L6-v2 --private app/private"
python -m app.run $R --name trial --limit 20                  # a cheap trial: 20 items, about half a cent
python -m app.run $R --name full
python -m app.run $R --name threshold --rule threshold         # step 20's other rule, on the same items
python -m app.report label --private app/private --run app/private/runs/full --pass 1
python -m app.report --private app/private --runs app/private/runs/full app/private/runs/threshold
# at least a day later (M7's protocol), the second labelling pass, then the report again:
python -m app.report label --private app/private --run app/private/runs/full --pass 2
python -m app.report --private app/private --runs app/private/runs/full app/private/runs/threshold
python -m pytest tests/test_app_score.py -q
```

`app.run` sees only each item's question; truths and rubrics stay with the scorer. It writes
`app/private/runs/<name>/outputs.jsonl` and `manifest.json` (M7's run format: everything that decides
the numbers, including the chunk and matrix hashes, the models, the brief's hash, the item set's hash
and the code's hash) and prints counts only. The labelling pass shows each free-text item's question,
answer and rubric on this terminal and asks pass or fail; the judge's marks are used only once its
agreement with these labels has been measured (step 24).

**Expected output.** For each run, `app.report` prints:

- the configuration line;
- the three scores on the 300 program-keyed items, each with its Wilson 95% interval (step 24's table,
  measured), then the same on the hand-written and counting items;
- the free-text line: the judge's passes, and κ between the two labelling passes and between the judge
  and pass 2 (until both passes exist it says the judge's agreement is not yet measured);
- the two-by-two, P(right | hit) and P(right | miss), the recomposed Ā equal to the measured one, and
  the two headrooms (step 25);
- "miss, right" and how many of those cite the truth record (they should be 0: right by memory or by a
  duplicate record, which the citation score exposes);
- what the answer check caught, what it passed that was wrong, and the abstentions;
- latency per component, median and 95th percentile, and the total (step 37's table, measured; the
  generate column is the whole API call, since the run does not stream);
- tokens and dollars, total and per question, from the provider's usage counts;
- the path of `cells.md`, which lists every item of every cell for reading on this machine.

What to look at first: the "hit, wrong" count (the "retrieval good, answer bad" cell). Open `cells.md`
and sort those items by cause with step 25's categories: a wrong figure from the right record, another
record's figure, "not found" with the record present. Then compare the generation headroom with the
retrieval headroom: whichever is larger is the component to fix first. Then compare `full` with
`threshold`: the per-chunk rule saves tokens; whether it costs answers is in the two A lines.

Smoke, for comparison (random-weight models, stub generator, τ 0): R@5 102 / 300, A 96, C 72; hit and
wrong 30; generation headroom 30 items, retrieval headroom 115.8. The smoke run is reproducible: two
runs give identical scores. The retrieval failure is the
random reranker's doing. The chapter's illustrative numbers put generation headroom at about twice
retrieval's (27 against 12.3 items); the real run decides.

**Gate.** `tests/test_app_score.py` passes (30 tests: step 24's six-row table, step 25's illustrative
counts giving 0.904, 0.222, 12.3 and 27, the Wilson interval [0.907, 0.962], every normalisation case,
κ, and a whole run and report on synthetic data that checks every component is timed and that no item
is printed), and on the real run the report's recomposed Ā equals its measured Ā, and the "hit, wrong"
count is printed.

---

## Stage 8 — Ablations: one change at a time, paired, corrected

**Purpose.** Price each component of the stack: remove or replace one at a time, score on the same
items, compare item by item, and correct for running several comparisons.

- **Files:** `app/ablate.py` (`compare`, `paired`, `k_sweep`, `chapter`), `app/run.py` (the
  configurations).
- **Chapter:** steps 27 (ablation), 36 (how many passages), 42 (comparing a candidate model).
- **Target:** the Mac and the API. Cost `[ESTIMATE]`: about $0.07 per configuration, seven runs,
  about $0.50. Time: about as long as Stage 7's full run, per run.

**Run.**

```bash
python -m app.ablate --chapter
R="--chunks app_out/chunks_record.jsonl --dense app_out/dense_bge --reranker cross-encoder/ms-marco-MiniLM-L6-v2 --private app/private"
python -m app.run --chunks app_out/chunks_fixed.jsonl --dense app_out/dense_bge_fixed \
    --reranker cross-encoder/ms-marco-MiniLM-L6-v2 --private app/private --name fixed
python -m app.run $R --name norerank --no-rerank
python -m app.run $R --name dense_only --no-lexical
python -m app.run $R --name lexical_only --no-dense
python -m app.run $R --name k2 --k 2
python -m app.run $R --name k10 --k 10
python -m app.ablate --private app/private --base app/private/runs/full \
    --runs app/private/runs/fixed app/private/runs/norerank app/private/runs/dense_only app/private/runs/lexical_only
python -m app.ablate --private app/private --base app/private/runs/full --k-sweep app/private/runs/k2 app/private/runs/k10
python -m pytest tests/test_app_ablate.py -q
```

The family is whatever follows `--runs`: Holm is applied over exactly those comparisons, so decide
the family before looking at any result. To test a candidate generator before migrating (step 42),
run the full configuration again with `--generator <model id> --name candidate` and compare it with
`full` the same way.

**Expected output.** `--chapter` recomputes step 27's illustrative table from its b and c (exact p
0.00029, 0.052, 0.17, 7.0 × 10⁻⁸; MDEs 0.058, 0.049, 0.041, 0.067; two rejections). The comparison
prints step 27's table, measured: for each change R, A, b, c, Δ, the exact p-value, the paired MDE at
that comparison's discordance rate, Holm's decision and the threshold it was held to, and the change
in median latency (total, and the retrieval part alone, since the API call's jitter dominates the
total). A line per change then says "established" or why not: below what the item set can resolve
(|Δ| < MDE) or stopped earlier by Holm.

What to stare at:

- the fixed-window line's R against its A: if R barely moves while A falls, that is step 8's failure
  at scale, and Stage 1's anonymity count is its cause;
- the reranker's line: its latency cost against a Δ that may sit below its MDE (step 27's reading:
  not established is not the same as no effect);
- keyword-only against vector-only: which index the other cannot replace;
- in the k sweep, the input tokens and dollars per question beside each k's A: whether going from
  5 to 10 buys any answer accuracy for the tokens it costs (step 36).

Smoke (random-weight models, so the signs mean nothing): every row prints with b, c, p, MDE and a
Holm decision; the untrained reranker makes `norerank` better than `full` (Δ −0.260), which is what
a random reranker should do.

**Gate.** `tests/test_app_ablate.py` passes (6 tests, including compare on written runs whose b, c and
exact p are known: 12 against 0 gives p = 2 × 0.5¹²), `--chapter` matches its brackets, and the real
comparison's base row repeats Stage 7's R and A exactly.

---

## Stage 9 — The position of the right passage

**Purpose.** Measure whether the generator uses the truth record less well in the middle of the
context than at either end, at R's context size.

- **Files:** `app/position.py` (`permute`, `arrange`, `positions_for`, `run`), `app/run.py`
  (`Stack.answer_with`), `app/ablate.py` (the comparison).
- **Chapter:** step 29.
- **Target:** the Mac and the API. Cost `[ESTIMATE]`: three answers per item, about $0.20.

**Run.**

```bash
python -m app.position --chunks app_out/chunks_record.jsonl --dense app_out/dense_bge \
    --reranker cross-encoder/ms-marco-MiniLM-L6-v2 --private app/private
python -m app.ablate --private app/private --base app/private/runs/position_3 \
    --runs app/private/runs/position_1 app/private/runs/position_5
```

This is a controlled experiment, not a configuration of the system: it uses each item's truth record
to build the context, so that every context holds the truth and only its position changes. Retrieval
runs once per item; the same five chunks are then answered three times, with the truth record's chunk
first, third and fifth. Where retrieval had not kept the truth, its best chunk is put in place of the
weakest other chunk; the run says how often.

**Expected output.** Three run directories, the count of items whose truth had to be inserted, then
Stage 8's table with the middle position as the base: Δ for first-versus-middle and last-versus-middle,
their exact p-values, MDEs and Holm decisions. With a discordance rate near 0.1 the MDE is about five
points (step 29). If neither comparison is established, the finding is "no position effect larger than
the MDE on this model at this context size", not "position does not matter".

Smoke: the stub writer picks the first of equally matching records, a planted primacy, and the test
finds it (position 1 Δ −0.217 against the middle, p 8 × 10⁻¹⁸): the measurement detects an effect when
one exists.

**Gate.** The three runs each score R = 300 of 300 (the truth is in every context by construction; any
other number means the arrangement is broken), and the comparison prints a Holm decision for both.

---

## Stage 10 — The counting route, the closed-book baseline, and the agent

**Purpose.** Measure the designs step 6 compared against the workflow: answering counting questions
from the ledger, answering from the model's memory alone, and letting an agent decide when to search
and when to count.

- **Files:** `app/route.py` (`is_counting`, `conditions`, `count`), `app/alternatives.py`
  (`closed_book`, `a_h`, `agent`, `summary`), `app/mcp_recalls.py` (the two tools over MCP,
  `RecallScripted`), M8's `agent/loop.py::run_task` and `agent/mcp_client.py::MCPClient`, unchanged.
- **Chapter:** steps 1 (closed book), 5 and 6 (the agent's control and cost), 28 (counting).
- **Target:** the Mac and the API. Cost `[ESTIMATE]`: routed run $0.07; closed book under $0.01; the
  agent about $0.0008 a question (step 2), about $0.27 for the item set.

**Run.**

```bash
python -m app.route --toy
# R as defined in Stage 8
python -m app.run $R --name routed --route --corpus app_out
python -m app.alternatives closed-book --private app/private --name closed
python -m app.alternatives agent --private app/private --name agent --chunks app_out/chunks_record.jsonl \
    --dense app_out/dense_bge --reranker cross-encoder/ms-marco-MiniLM-L6-v2 --corpus app_out
python -m app.alternatives summary --private app/private \
    --runs app/private/runs/full app/private/runs/routed app/private/runs/closed app/private/runs/agent
python -m app.report --private app/private --runs app/private/runs/routed app/private/runs/agent
python -m pytest tests/test_app_alternatives.py -q
```

`app.alternatives agent` starts the tool server (`python -m app.mcp_recalls …`) as a child process
through M8's MCP client and runs each question through M8's loop with Claude Haiku 5.5 deciding the
calls. The tool server loads the encoder and reranker on its first search, so the first item is slow.

**Expected output.** `app.route --toy` reproduces step 28 (conditions {country: china}, answer 4,
citing T26-001, -003, -004, -006). The summary table has one row per design: R, A and C on the
program-keyed items, closed-book a and h, the counting items answered right, dollars per question and
median latency.

What to stare at:

- the counting column: `full` against `routed` is step 28's case measured. Retrieval can count at most
  what is on the desk; the route counts the ledger;
- the closed-book row: a is the floor every design must beat, and h is how often the model states a
  wrong figure from memory rather than declining (step 1);
- the agent row against `routed`: the same tools, chosen by the model rather than by a rule; compare A,
  the counting column, dollars and latency, and read a few traces (`trace.calls`) to see when it
  searched twice or counted without being asked to.

Smoke (stand-ins): routed counting 8/8 against 0/8 for `full`; closed book a 0, h 0 (the stub declines);
the stand-in agent calls `count_recalls` for counting questions and gets 8/8.

**Gate.** `tests/test_app_alternatives.py` passes (4 tests, including the agent run end to end through
M8's loop and MCP client against the tool server), `routed` answers all 8 counting items right (its
truth is the ledger by construction; anything less means the route's patterns missed a question), and
every agent item ends with a stop reason.

---

## Stage 11 — The adapter, and fine-tuning to add facts

**Purpose.** Train a low-rank adapter on Qwen3-0.6B with question-answer pairs about half the item
set's records, then score the four cells of step 33 on both halves.

- **Files:** `app/finetune.py` (`memory_estimate`, `LoRALinear`, `apply_lora`, `capacity_check`,
  `make_pairs`, `split_records`, `train`, `LocalGenerator`), `app/alternatives.py` (`finetuned`,
  `cell_report`).
- **Chapter:** steps 30 (memory), 31 (the adapter), 32 (the capacity rule), 33 (the experiment).
- **Target:** the Mac, MPS. Downloads Qwen3-0.6B (1–2 GB). Memory `[ESTIMATE]`: about 3 GB at 32-bit
  weights plus the adapter and small activations, well inside 24 GB. Time `[ESTIMATE]`: step 33's 32
  minutes at 10¹² FLOP/s for three passes over 4,500 pairs; the four scoring cells run locally with no
  API cost, the two with retrieval reading about 2,000-token prompts.

**Run.**

```bash
python -m app.finetune memory
python -m app.finetune toy
python -m app.finetune pairs --private app/private --corpus app_out --model Qwen/Qwen3-0.6B
python -m app.finetune train --private app/private --model Qwen/Qwen3-0.6B
python -m app.alternatives finetuned --private app/private --chunks app_out/chunks_record.jsonl \
    --full app/private/runs/full --model Qwen/Qwen3-0.6B
python -m pytest tests/test_app_finetune.py -q
```

The pairs and the adapter are private (`app/private/finetune/`): they encode the truths of the item
set's records.

**Expected output.** `memory` recomputes steps 30–32 (9.6 GB fixed state, 2.0 GB activations, the
adapter of 10,092,544 parameters, 3.4 GB for LoRA, capacity 224 times the 45,000 completion tokens).
`toy` runs step 31's layer through `LoRALinear` and automatic differentiation: dL/dB (0, −0.05325, 0,
0.05325), dL/dA zero on the first step, L 0.090 → 0.042, then dL/dA (−0.155, −0.144, −0.011, −0.055).
`pairs` reports about 4,500 pairs (fewer where a record has under three defined fields) about 150 trained records and their completion tokens. `train` reports the
adapter's size, the capacity ratio, the loss every 50 steps and the loss at the start and the end.
`finetuned` prints the four cells: a and h on trained-record and on untrained-record items, then the
family of three paired tests under Holm (FT against base closed-book on a, trained half; on h,
untrained half; FT + retrieval against base + retrieval on a).

What to stare at, against step 33's two studies: whether the adapter's closed-book a on trained records
rose at all, and by how much compared with the retrieval cells; whether h on untrained records rose
(the model now answers confidently about records it never saw); and whether the adapter cost the
retrieval cell anything. The result is not assumed: the numbers decide.

Smoke (the random decoder, 100 items): the loss falls (4.2 → 0.5) and the adapted model learns the
answer format, then answers confidently and wrongly: h on untrained records rises from 0 to 54 of 55,
established by the test (b 54, c 0, exact p 1.1 × 10⁻¹⁶); a on trained records stays 0 of 45. Training is
seeded (`apply_lora` seeds the adapter's random start), so the run repeats exactly. A stand-in proves the measurement works, not what Qwen3-0.6B will do.

**Gate.** `tests/test_app_finetune.py` passes (7 tests: steps 30–31's numbers, the toy gradients, the
gradients against the derivation on random sizes, the zero start and what breaks without it, the
adapter count and freezing on a Qwen3-architecture model, pairs disjoint from the item templates whose
answers read back as the ledger's values, and a training loop that lowers the loss and whose saved
adapter reloads to identical outputs), and on the real run the loss at the end is below the loss at
the start.

---

## Stage 12 — Production, cost and the decision memo

**Purpose.** Put Part 6 around the stack (deadlines, fallbacks, caps, guardrails, screening, the
version probe), price every design from dated prices and the runs' own token counts, and write the
decision memo from the measured numbers.

- **Files:** `app/cost.py` and `app/prices.json` (steps 2, 3, 17, 35, 37, 39, 43); `app/production.py`
  and `app/out_of_scope.json` (steps 37–42); `app/check.py::policy_check`, `screen_chunk` (steps 40,
  41); `app/memo.py` (steps 6, 32, 44, 45); `app/run.py` (`Stack.retrieve`'s reranker deadline).
- **Chapter:** steps 2, 3, 6, 17, 32, 35, 37–45.
- **Target:** the Mac and the API. Cost `[ESTIMATE]`: the probe's 50 questions about $0.006 a day; each
  `ask` about $0.0002. Time: a minute or two, most of it the probe.

**Run.**

```bash
python -m app.cost tables
python -m app.check --screen app_out/chunks_record.jsonl --quarantine app_out/quarantine.jsonl
python -m app.production drill
python -m app.production guardrails --private app/private --corpus app_out
A="--chunks app_out/chunks_record.jsonl --dense app_out/dense_bge --corpus app_out"
python -m app.production ask $A --question "Is it safe to keep using a recalled infant rocker?"
python -m app.production ask $A --question "Can I sue the maker of my stroller?"
python -m app.production probe $A --private app/private --baseline app/private/runs/full
python -m app.cost measured --private app/private --corpus app_out --run app/private/runs/full \
    --chunks app_out/chunks_record.jsonl --agent app/private/runs/agent --export app_out/cost_m12.json
python -m app.memo --private app/private --corpus app_out --chunks app_out/chunks_record.jsonl \
    --runs app/private/runs --cells app/private/finetune/cells.json --out app_out/memo --criterion
python -m pytest tests/test_app_cost.py tests/test_app_production.py tests/test_app_memo.py -q
```

Write your own `ask` questions; the item set's never go into a command line. The memo reads the runs by
the names Stages 7–10 gave them (`full`, `fixed`, `norerank`, `dense_only`, `lexical_only`, `routed`,
`closed`, `agent`) and skips any that is missing, saying "not measured" in its place. The second route
of step 38 is any second Messages-API endpoint for the same model, passed as `--fallback-url` or
`ANTHROPIC_FALLBACK_BASE_URL`; Bedrock and Vertex need their own clients (their authentication
differs), which this build does not include. Without a second route, a failed call ends in the degraded
answer.

**Expected output.**

- `cost tables` reproduces the chapter on declared values: step 2's table (closed-book $0.000037,
  retrieval $0.000212, bought search $0.000583, cached stuffing $0.000975 and $0.005577 (the chapter's
  $0.0009755 and $0.0055775, rounded down in print), uncached $0.054785, agent $0.000795, one H100 $2,117 a month; the whole corpus impossible; C* 18,850 tokens,
  V* 10 million questions a month), step 3's latencies (1,308 ms; the decoder reranker about 9.9 s;
  the agent 3.15 s), step 37's budget (1,310 / 2,377 ms, 623 ms margin, searches 9 → 6 ms in
  parallel, perceived 1.0 s), step 17's FLOPs, step 35's cache table ($8.68, $20.68, $9.48 a month;
  P(miss) 0.0098), step 39's worst case and routing blend, and step 43's table.
- `check --screen` reports how many chunks were flagged for review. The CPSC writes its own notices, so
  expect few or none; read every flagged chunk in the quarantine file before deciding.
- `production drill` runs steps 37–40 on stand-ins and prints the log lines: a retry after a transient
  error, a switch to the second route after a persistent one, the degraded answer when both fail, the
  reranker's 600 ms deadline firing, the input check's decisions, and a generated safety verdict
  blocked by the output policy.
- `guardrails` prints the false-refusal rate on the item set and the miss rate on the 12 out-of-scope
  questions in `app/out_of_scope.json`.
- `ask` prints the answer, each log line, the input check's and the output policy's decisions, and the
  question's cost beside its cap. Every call is appended to `app_out/usage.jsonl` (token counts and
  dollars, never the question).
- `probe` runs the 50 fixed probe items and pairs them with `full`: "no alarm" unless the model has
  degraded beyond chance (exact test at α 0.01).
- `cost measured` replaces the declared inputs with measured ones: I, Q, s, P, O and calls per
  question from the API's usage fields, the corpus's size and slices, the agent's tokens; then the same
  tables, the cost check (recorded = repriced = predicted) and the export for M12.
- `memo` writes `app_out/memo/decision.md` and `.json` (aggregates only: safe to share) and prints step
  6's five questions with the measured value and outcome of each; `--criterion` then prints the
  success criterion, item by item.

What to stare at: whether the measured cost per question is near step 2's $0.000212 (the tags and the
calibrated token count move it); whether the measured p95 bound fits 3 seconds, and which component is
largest (step 37 expects the generator's first token); the false-refusal rate (a guardrail that turns
away real questions looks safe and is not); and whether the memo's decision matches step 6's. It need
not: the memo follows the numbers, and where Stage 8 established a change better than the base, the
memo adopts it.

Smoke (stand-ins): the declared tables match the chapter; screening flags 0 of 3,304 chunks; the
drill's log lines appear as described; the input check refuses 0 of 335 items and misses 0 of 12; the
probe sees no change (b 0, c 0); the cost check is equal ($0.037291 three ways); the memo's decision is
a workflow with the counting route and without the (random) reranker, because the stand-in reranker
measured worse than none; every criterion item passes.

**Gate.** The three test files pass (22 tests: every number of steps 2, 3, 17, 35, 39 and 43; the two
price tables in agreement; a lost retry caught by the cost check; the fallback policy's waits; the
deadline; the degraded answer; the output policy; screening that passes the toy records and flags a
sentence addressed to a model; the probe raising an alarm on a degraded stand-in and not on the same
one; step 45's p* and net value; a memo with no empty field built from five real runs; the traced
pass), and `memo --criterion` exits 0.

---

## The traced pass — the chapter's question through every file

```bash
python -m app.traced_pass                      # bge-small, the MiniLM reranker and Haiku 5.5 (stub without a key)
```

It takes q, "How many Larkspur baby rockers were pulled from sale in the United States?", over the
chapter's six toy records, and prints each step's file and function with the real shapes and values:
the rendered record and its ledger row, the six chunks, screening and the input check, the keyword
index and BM25 (T26-006 2.8082, T26-003 2.6992, the chapter's numbers exactly), the embedding matrix
(6 × 384, unit rows) and the cosines, the fused shortlist, the reranker's logits and σ, the kept
context and the prompt's size, the answer with its token usage and dollars, the support check and the
output policy, the three scores against the key (41,000 in T26-003), the cost and its cap, the
component times, and the counting question answered from the ledger (4). Last, the assembled `Stack`
answers q and must give the same output; the command fails if it does not. `WALKTHROUGH.M10.md` walks
the same output line by line.

On the Mac the vector and reranker values are the real models' (step 16's dense order and step 19's
logits are illustrative in the chapter; these are measured), and Haiku 5.5 writes the answer. On the
smoke path the random encoder maps every toy record to the same vector (their words are not in its
vocabulary), so all cosines are 1.0, and the stub answers.

---

## Success criterion

The module passes if every line below passes, on the real run (Stages 0–12 with the real models and
the API) and on the smoke path:

1. `python -m pytest tests/test_app_*.py -q` passes.
2. `./run_smoke.sh m10` exits 0.
3. `python -m app.memo … --criterion` (Stage 12) prints PASS for each of:
   - scores with Wilson 95% intervals for every run;
   - the two-by-two of retrieval against answer;
   - Holm decisions over the ablation family;
   - latency at the median and the 95th percentile;
   - at least one "retrieval good, answer bad" item (its cause is in the cells file, Stage 7);
   - the chunking comparison with its exact paired test;
   - the predicted cost equals the API usage sum: the dollars recorded per call, the same usage repriced
     from `app/prices.json`, and the cost model's calls × (P̄·c_in + Ō·c_out) agree to 10⁻⁹;
   - the decision memo has no empty field.

No item asserts an outcome: each checks that a measurement was made and reported. What the numbers
say is the module's finding, recorded in the memo.
