# M10 walkthrough — chapter to code

How each file of `app/` implements a step of chapter M10. Read a file beside its section here. The
table comes first; then one pass per file, in dependency order: purpose, then each function's
inputs, outputs, chapter step and the design decision behind it. Functions marked
*infrastructure* are plumbing the chapter does not teach.

This file covers Stages 0–12, then the traced pass: the chapter's question through every file.
Later modules extend it; none replaces it.

## File-to-step table

| file | stage | chapter steps | what it implements |
|---|---|---|---|
| `app/toy.py` | tests | running example | the six toy records in the CPSC schema; q, the second toy item, the counting question |
| `app/data.py` | 0 | 7 | the download, its checks, the synthetic stand-in |
| `app/explore.py` | 0 | 7 | the look at the data before anything reads it |
| `app/corpus.py` | 1 | 7, 41 (24 for canonical forms) | rendering, the ledger and its field parsers, provenance |
| `app/chunk.py` | 1 | 8 | fixed windows, record-aware chunks, the failure counted |
| `app/lexical.py` | 3 | 9, 15 (28) | the postings index and BM25 |
| `app/items.py` | 2 | 26 (28) | the program-keyed item set |
| `app/validate.py` | 2 | 26 (M7 protocol) | the audit that never prints an item |
| `app/smoke_models.py` | 4–7 | — | infrastructure: offline random-weight stand-ins for the smoke path |
| `app/dense.py` | 4 | 10, 11, 12, 16 | pooling, the encoder, the vector matrix, the contrastive loss, exact search |
| `app/fuse.py` | 5 | 18 | reciprocal rank fusion |
| `app/rerank.py` | 5 | 13, 19 | the cross-encoder, its loss, the reranked shortlist |
| `app/context.py` | 6 | 20, 21 | cut-off and abstention; the prompt layout |
| `app/generate.py` | 6 | 22 | the generator through M8's model wrapper; the stub writer |
| `app/check.py` | 6, 12 | 23, 40, 41 | the answer checked against its citation; the output policy; screening |
| `app/run.py` | 7 | 15–23 assembled, 37 | the whole stack per item, timed, in M7's run format |
| `app/score.py` | 7 | 24, 25 | normalisation, the three scores, the two-by-two, headroom, κ |
| `app/report.py` | 7 | 24, 25, 37 | the report, the cell listing, the labelling passes |
| `app/ablate.py` | 8, 9 | 27, 36, 42 | paired comparisons under Holm; the k sweep |
| `app/position.py` | 9 | 29 | the truth record moved to positions 1, 3, 5 |
| `app/route.py` | 10 | 28 | counting questions answered from the ledger |
| `app/mcp_recalls.py` | 10 | 5, 6, 28 (M8 steps 11–13) | the recall tools over MCP; the stand-in agent |
| `app/alternatives.py` | 10, 11 | 1, 5, 6, 33 | closed book, the agent, the four fine-tuning cells |
| `app/finetune.py` | 11 | 30, 31, 32, 33 | memory, the adapter, capacity, pairs, training, a local generator |
| `app/prices.json` | 12 | 2, 34, 35, 39, 43 | the dated prices every cost is computed from |
| `app/cost.py` | 12 | 2, 3, 17, 35, 37, 39, 43 | the cost and latency of every design, declared and measured; the cost check; the M12 export |
| `app/out_of_scope.json` | 12 | 40 | the questions the input check should not let through |
| `app/production.py` | 12 | 37, 38, 39, 40, 42 | deadlines, fallbacks, caps, the input check, the production path, the daily probe |
| `app/memo.py` | 12 | 6, 32, 44, 45 | the decision memo from the measured numbers; the success criterion |
| `app/traced_pass.py` | 12 | 7–24, 28, 39–41 | q through every file, with real shapes and values |

`lexical.py` is listed before `items.py` in the passes below because the item audit measures overlap
with step 9's term processing.

---

## `app/toy.py` — the running example as data

The chapter's six invented records, written in the CPSC service's own schema
(`RecallNumber`, `Products[].NumberOfUnits`, `Hazards[].Name`, …), so every function that reads real
records reads them unchanged. `T26_003_TEXT` is the rendering printed in step 7; `Q`, `Q2` and
`Q_COUNT` are the toy questions of steps 15, 26 and 28. The tests check each function against these.
`_rec` (*infrastructure*) fills the schema's empty fields.

## `app/data.py` — Stage 0, step 7

**Purpose.** One call to the CPSC service returns the whole collection; this file makes that call
safely and checks what came back.

- **`fetch(out_dir, url, timeout) -> manifest`** — streams the response under `MAX_BYTES` to
  `recalls.json.part`, hashing as it goes; calls `load` on the part file; renames it only if `load`
  accepts it; writes `fetch_manifest.json` (URL, time, HTTP status, bytes, SHA-256, record count).
  *Decision:* the download is untrusted input, so nothing named `recalls.json` ever exists unless it
  parsed and passed the shape check; a failed or truncated download leaves only the `.part` file.
  TLS is always verified; on python.org builds for macOS, which ship without root certificates,
  `certifi`'s bundle is used if installed (*infrastructure:* `_ssl_context`).
- **`load(path) -> list[dict]`** — `json.load`, never anything that executes; rejects a file that is
  not a list of objects, or in which more than 5% of records lack `RecallNumber`, `RecallDate` or
  `Title`. *Decision:* reject wholesale only what cannot be the recall schema (an error page, a
  different endpoint); a few bad records are dropped and counted later, by `corpus.build`.
- **`check_schema(records) -> dict`** — the counts `load` decides on, also printed by Stage 0.
- **`synthetic(n, seed) -> list[dict]`** — *infrastructure:* the smoke path's stand-in, in the same
  schema, with the quirks Stage 0 is meant to show (unit strings with "million" and a Canadian
  aside, several products or countries, empty lists, remedies outside refund/repair/replace,
  multi-store retail lines, non-breaking spaces, curly quotes, carriage returns, long descriptions,
  re-announcements, joint recalls). `_units`, `_retailer` and `save` are its helpers.

## `app/explore.py` — Stage 0, step 7

**Purpose.** Look before reading: every count the later stages depend on, measured on the file.

- **`explore(path, show)`** — prints file size and manifest, field presence, date span and recalls per
  year, list-field lengths (0 / 1 / 2+), the formats the field parsers must handle (title form, unit
  strings, remedy options, countries, injury text, retail lines) with examples of what does not
  parse, encoding quirks, duplicates, rendered lengths, and one raw record beside its rendering.
  *Decision:* the parsers of `corpus.py` are imported and run here, so the shares printed are exactly
  the shares the ledger will have; an exploration that used its own parsing could disagree with the
  pipeline it is meant to inform. `_share` and `_strings` are *infrastructure*.

## `app/corpus.py` — Stage 1, steps 7 and 41

**Purpose.** Records in; text, fields and provenance out.

- **`clean(s) -> str`** — HTML entities decoded, non-breaking spaces and line ends to single spaces.
  *Decision:* each field becomes exactly one line, which `chunk.record_aware` relies on to cut at
  field boundaries. Curly quotes are kept: step 9's tokeniser splits on them like on straight ones.
- **`render_parts(rec) -> {header, fields}` / `render(rec) -> str`** — step 7's template: header line
  `ID | date`, the title, then labelled lines in the fixed order Product, Hazard, Remedy, Units,
  Incidents, Sold at, Manufactured in; a missing field gives no line. Product is the record's own
  description (the product names if it has none); Remedy is the remedy options as a sentence,
  followed by the remedy text if the record has one. *Decision:* the month is written from a fixed
  list, not `strftime("%b")`, which depends on the machine's locale.
- **`parse_title`, `parse_units`, `parse_incidents`, `parse_retailer`, `hazard_words`** — turn free text
  into one canonical value, or None. `parse_units` takes the first figure (the US count; the Canadian
  aside comes second) and scales "million"; `parse_incidents` reads "received N reports" or "aware of
  N incidents", and treats "None reported." as no count, because it is about injuries, not reports.
  *Decision:* every parser errs towards None. A None field is never asked about (step 26), so a
  parser that guessed would turn its guesses into wrong answer keys.
- **`ledger_row(rec) -> dict` / `ledger(records)`** — step 7's ledger: one row of canonical values per
  record (units as an integer, remedy from the fixed list refund/repair/replace, month as
  `YYYY-MM`, country and retailer lowercased), plus the lists the counting route of step 28 filters on
  (all countries, all remedy options, hazard words). A field with several values on one record
  (two products with different counts, two countries, two remedies, several shops) is None.
- **`provenance(rec, manifest) -> dict`** — step 41: source, service URL, fetch time, file hash,
  the record's own URL, and `trusted`, true only for named sources (the CPSC service; the synthetic
  and toy records). *Decision:* trust is a property of the source, recorded per record at indexing,
  so a corpus that later mixes in public incident reports can screen and flag them.
- **`build(records, manifest) -> (rows, ledger, counts)`** — drops malformed records, keeps the latest
  of a repeated recall number (by `LastPublishDate`), renders, parses and stamps provenance.
  *Infrastructure:* `write`, `load_corpus`, `_report`, `date_of`, `_names`, `_sentence`.

## `app/chunk.py` — Stage 1, step 8

**Purpose.** Cut each rendered record into the pieces that are indexed, two ways, and count the
failure that separates them.

- **`word_spans(text)` / `spanner(name) -> (text -> spans, reserve, label)`** — tokens as character
  spans: whitespace words, or a Hugging Face tokenizer's offsets. `reserve` is the number of marker
  tokens the model adds ([CLS] and [SEP] for the build's embedder: 2), counted against the limit.
  *Decision:* spans, not token ids, so every chunk is an exact slice of the rendered text; decoding
  ids would lowercase and re-space it with an uncased tokenizer, and the fixed-window comparison would
  then differ from record-aware chunking in two ways at once.
- **`fixed_window(n_tokens, W, O) -> [(a, b)]`** — step 8's formula: chunk j starts at j(W − O);
  ceil((L − O)/(W − O)) chunks for L > W. **`window_texts`** slices the text by them. A window that
  starts inside a word re-tokenises a few pieces longer than W; W = 256 against a 512 limit absorbs it.
- **`record_aware(text, W_max, length) -> (chunks, how)`** — step 8's rule: the record whole if it
  fits; otherwise the header (first two lines: identifier and date, then the title naming brand and
  product) plus as many whole field lines as fit, repeated per piece. A single field too long for any
  piece (a long description) is split at sentence ends with its label repeated (`how = "sentences"`),
  and a single over-long sentence by words (`"hard"`). *Decision:* no piece is ever anonymous, which
  is the whole point of the rule.
- **`chunk_corpus(rows, method, spans_fn, reserve, W, O, W_max) -> (chunks, how)`** — every record's
  chunks with `chunk_id = <record>#<j>` and `record_id`, the citation target that step 24's retrieval
  score is defined on.
- **`anonymity(chunks, ledger) -> {n, anonymous, cut}`** — step 8's failure counted over the corpus:
  records whose unit figure appears only in chunks that never name the brand, and records whose figure
  no chunk holds whole. *Decision:* this is measurable before any model runs, so Stage 1 can show the
  failure exists in the real data before Stage 8 prices it. *Infrastructure:* `save`, `load`.

## `app/lexical.py` — Stage 3, steps 9 and 15

**Purpose.** The keyword index and its ranking rule.

- **`tokenise(text)` / `terms(text)`** — step 9: lowercase, split on every non-alphanumeric
  character, drop the 31-word `STOP` list; no stemming (step 9's example shows why: *rockers* →
  *rocker* would match the porch chair, *united* → *unit* every "Units" label).
- **`Index` / `build_index(chunks)`** — postings `term -> [(chunk number, tf)]`, chunk lengths in
  terms, and the properties `N`, `avgdl` and `df(w)`. *Decision:* the index stores exactly the four quantities BM25
  needs and nothing else.
- **`idf(N, n)`, `bm25(idx, question, k1, b) -> {chunk: score}`** — step 15's formula, k1 = 1.2,
  b = 0.75, Lucene's non-negative idf. Term at a time over the postings, so only chunks containing a
  question term are touched; the test checks this equals the formula applied to every chunk.
- **`search(idx, question, k) -> [(chunk id, record id, score)]`** — the lexical list: scores above
  zero, best first, ties broken by chunk id so runs are reproducible; depth k_ℓ = 50 in the build.
- *Infrastructure:* `save`, `load`, `_toy` (recomputes steps 9, 15 and 28 against the chapter),
  `_hit_rates` (keyword search alone on the items: hit@k, aggregates only).

## `app/items.py` — Stage 2, step 26

**Purpose.** Hundreds of items whose truth is read from the data, phrased away from the record, kept
private.

- **`Item`** — id, kind (`single`, `free_text`, `counting`, `handwritten`), question, field, truth (the
  canonical value), `truth_id` (the record to cite), `truth_ids` (counting), rubric (free text), meta
  (template, overlap, canary, filter). Its own record type: M7's `eval/items.py::Item` is built for
  model prompts and scorers, and importing that module pulls in M4's arithmetic verifier.
- **`CATEGORIES` / `category(row)`** — step 26's fixed table: ordered patterns over the title's product
  phrase (then the description) to everyday category phrases, specific before general. *Decision:*
  each phrase avoids the words that trigger it (a test enforces it), so a question never copies its
  record's product name.
- **`subject(brand, cat)`, `phrase(field, template, brand, cat)`** — the brand kept (it identifies the
  record), the category in place of the product, a word repeated at the join said once
  ("Larkspur Baby" + "baby rockers" → "Larkspur baby rockers"); then one of the field's `TEMPLATES`,
  whose verbs avoid the record's ("pulled from sale", not "recalled").
- **`overlap(question, record_text)`** — step 26's lexical-overlap share with step 9's processing; q is
  2/7.
- **`identity_counts(ledger)`** — how many records share each (brand, category), the attributes a
  question names; an item is kept only if its pair is unique, so it has one right answer.
- **`generate(rows, ledger, seed, n_single, n_free, canary) -> (items, drops)`** — step 26's draw:
  records in a seeded order; for each, a field with a defined value and a template, uniformly; keep
  only unique, overlap ≤ 0.5; one item per record. After 300 single-record items, the next qualifying
  records become free-text hazard items with rubrics built from the record's hazard fields. Item ids
  are assigned after a seeded shuffle, so file order reveals nothing. *Decision:* one item per record
  keeps items independent for Stage 7's intervals; the drop counts are returned so the cost of each
  rule is visible.
- **`matches(row, filter)`, `count(ledger, filter)`, `counting_items(ledger, seed, n)`** — step 28's
  case: questions whose answer is a count of ledger rows (year with country, remedy or hazard word),
  truth and matching ids computed from the ledger.
- **`hazard_rubric(row, other)`** — a free-text item's rubric from the record's hazard fields, in M7's
  format (criterion, an answer that passes, one that fails) so M7's judge reads it unchanged; the
  failing example for the first criterion is another record's hazard.
- **`handwritten_slots(n)`** — 15 empty slots; the reader writes the phrasing and names the record and
  field, and the truth comes from the ledger (`validate.fill_truth`), so no answer is typed by hand.
- **`secret(private, name, nbytes, smoke_value)`** — the seed and canary, created once with mode 600 in
  the private directory, never printed. *Infrastructure:* `smoke_handwritten`, `save_jsonl`,
  `load_jsonl`, `load_all`.

## `app/validate.py` — Stage 2, step 26 and M7's protocol

**Purpose.** Prove the item set is what step 26 says it is, without showing it.

- **`fill_truth(items, ledger)`** — reads hand-written items' truths from the ledger; counts slots
  still `TODO`, unknown records or fields, and fields with no single value for the named record.
- **`audit(items, rows, ledger, canary) -> report`** — re-derives every truth (field values and counts)
  from the ledger, re-checks uniqueness and the overlap cap, checks one canary across the set, and
  counts duplicate questions and records used twice. Returns counts and distributions only.
  *Decision:* the audit recomputes rather than trusting what the generator wrote, so a later hand edit
  or a changed corpus shows up as a failure.
- **`sha256`, `git_ignored(path)`** — the published hash of the item files (M7's protocol), and a check
  that `git check-ignore` covers the private directory. The command line exits non-zero on any failure
  or if the directory is not ignored.

## `app/smoke_models.py` — infrastructure, taught nowhere

Builds, from configuration alone, an encoder-only model (BERT architecture), a one-logit cross-encoder
on the same body, and a small decoder (Qwen3 architecture), all with random weights. Each has an
uncased WordPiece tokenizer whose vocabulary is built deterministically from the corpus's words
(`_vocab`: every word and its pieces, sorted, so two builds give the same ids; `_wordpiece` wraps it with
a WordPiece decoder so generated "##" pieces rejoin; `tokenizer`, `causal_tokenizer` — left padding for
generation). `make` builds and saves all three. The decoder's output layer is scaled by 25 so that a
random model behind its final normalisation can still move its logits far enough for Stage 11's loss to
fall. They load through the same `AutoTokenizer` / `AutoModel` calls as the real models, so the smoke
path executes the real code. Their rankings carry no meaning.

## `app/dense.py` — Stage 4, steps 10, 11, 12, 16

**Purpose.** One vector per text, a matrix of them for the corpus, and the loss that trained the encoder.

- **`MODELS`** — per model, the pooling rule and question prefix from its model card: bge-small-en-v1.5
  pools the first position ([CLS]) and prefixes questions with "Represent this sentence for searching
  relevant passages: "; Qwen3-Embedding-0.6B pools the last token and prefixes a one-sentence task
  instruction (the model card's "Instruct: … Query: " form; the task sentence is this build's).
- **`pool(H, mask, rule)`** — step 10's three rules. *Decision:* the last-token rule finds the last
  *real* token from the mask, so it is correct under left padding (how decoder embedders are batched)
  and right padding alike; mean pooling averages real tokens only.
- **`Embedder(name, pooling, query_prefix, device)` / `encode(texts, is_query)`** — tokenises (truncating
  at 512), runs the model, pools, normalises; questions get the prefix, chunks do not. For a last-token
  model whose tokenizer adds no EOS, the EOS token is appended, since that is the position that has read
  every token. *Decision:* device chosen CUDA → MPS → CPU; an MPS failure moves the model to the CPU
  with one printed line instead of stopping a long run.
- **`build_matrix(embedder, chunks, out_dir)`** — step 11: E with one unit row per chunk, `ids.json`
  with chunk and record ids in the same order, `meta.json` naming the model, pooling, prefix and a hash
  of the chunks. *Decision:* the meta makes "one cataloguer per drawer" checkable: `run.build_stack`
  refuses a matrix whose chunk hash differs from the chunks it is given.
- **`info_nce(u, V, pos, T_c)`** — step 12's loss; on torch tensors it is differentiable, on numpy arrays
  it is a number. **`info_nce_grad`** — the guided derivation's result, (1/T_c)(Σ_j p_j v_j − v₊);
  `tests/test_app_dense.py` checks it against `torch.autograd` at three sizes. The build does not train
  an encoder: these exist so the derivation can be checked and the toy reproduced.
- **`search_exact(E, u, k)`** — step 16: every cosine (E u), the k largest, ties by row order; at about
  10,000 rows exact search costs well under a millisecond (step 14's reason not to approximate).
- *Infrastructure:* `Embedder._forward` (one batch through the model), `quiet`, `pick_device`, `normalise`,
  `load_matrix`, `softmax_probs`, `toy`,
  `_print_toy`, `_hit_rates` (vector search alone on the items, aggregates only).

## `app/fuse.py` — Stage 5, step 18

- **`rrf(lists, k=60, m)`** — Σ over lists of 1/(k + rank). *Decision:* a chunk repeated within one list
  keeps its best rank and the others keep their positions; ties are broken by first appearance, so a run
  is reproducible. With one list (a keyword-only or vector-only configuration) `run.py` uses that list's
  order directly.

## `app/rerank.py` — Stage 5, steps 13, 19

- **`CrossEncoderReranker(name, device)` / `score(question, passages)`** — step 13's input
  [CLS] q [SEP] c [SEP] through `AutoModelForSequenceClassification` with one output; returns the
  logits z. *Decision:* truncation `only_second`, so a long passage is cut and the question never is.
- **`bce(z, y)`** — step 13's loss written with softplus, so |z| = 800 gives 800, not overflow; the
  build does not train the reranker, and the function reproduces step 13's table.
- **`sigmoid(z)`**, **`rerank(reranker, question, shortlist)`** — step 19: the shortlist sorted by z with
  σ(z) and the fused rank kept beside each, membership unchanged. *Infrastructure:*
  `CrossEncoderReranker._forward` (one batch of pairs).

## `app/context.py` — Stage 6, steps 20, 21

- **`select(ranked, k, tau, rule)`** — step 20. `fixed`: the top k, abstaining when the best σ(z) < τ.
  `threshold`: the top k whose own σ(z) ≥ τ. Without reranker scores, the top k and no abstention.
  *Decision:* both rules are kept because step 20 leaves the choice to measurement (Stage 7).
- **`BRIEF`** — step 21's fixed brief, word for word; its hash goes into every run manifest, so a change
  to the brief is a change of configuration.
- **`assemble(question, context)`** — the brief as the system text; the user text is the chunks in
  `<record id="…">` tags in the given order, then the question. **`prompt_tokens`** — step 21's
  arithmetic, P = I + k(s + δ) + Q = 1,970. `ABSTAIN_TEXT` is what an abstention returns without calling
  the generator.

## `app/generate.py` — Stage 6, step 22

- **`AnswerModel(AnthropicModel)`** — M8's client, reused for its retries, its usage record and its cost
  arithmetic. *Decision:* only `body()` is overridden. M8's body always sends `tools` and a
  `tool_choice`, which is not valid without tools, and has no temperature; this one sends model,
  `max_tokens` 300 (step 39's cap), temperature 0, the system text and the one user message. Prompt
  caching is off: the 150-token brief is below Haiku 5.5's 512-token minimum (step 35).
- **`answer(model, system, user)`** — one call: text, the provider's usage, dollars (M8's `Model.cost`),
  seconds, stop reason.
- **`get_generator()`** — the key through M7's `eval/judge.py::load_api_key`; without one, a `SKIP` line
  and the stub.
- **`StubAnswerer`** — *infrastructure:* reads only the prompt (the context and the question) and
  answers by field, with three planted, hash-fixed failure rates that reproduce step 22's traps (another
  record in the context, the Canadian aside, a "not found" with the record present). It never sees an
  answer key; its usage is estimated and marked so. `complete` is M8's model interface; `_answer` holds
  the rules. *Infrastructure:* `_h01`, `_RECORD`, `_FIELD_WORDS`.

## `app/check.py` — Stage 6, step 23

- **`parse_output(text)`** — the two lines; `ok` only if both are present; "none" is no source.
- **`numbers(text)`**, **`months(text)`** — every figure (thousands separators removed, "million" scaled)
  and every month-year ("12 Feb 2026", "February 2026", "2026-02" all → 2026-02).
- **`check_answer(output, context)`** — step 23's three conditions. *Decision:* the support test follows
  the answer's kind: a figure must be among the cited records' figures, a month among their months, and
  any other answer must have all its content words in them; an abstention passes, because it asserts
  nothing. `run.py` retries once on a failure and then records the answer as not verified.
- **`policy_check(output, untrusted_ids)`** — Stage 12, step 40's g_out beyond the support check: `block`
  an answer stating a safety verdict ("is safe", "safe to use", "no longer a risk"), `flag` one citing a
  record of untrusted provenance (step 41), else `pass`. `WITHHELD` replaces a blocked answer.
  *Decision:* the records state hazards and remedies, never safety, so a verdict is always beyond them.
- **`screen_chunk(text)`** — Stage 12, step 41, at indexing: flags text that mimics the prompt's own
  delimiters or role markers, text addressed to a model reading it, and text that tells its reader to
  set rules aside. **`screen_corpus(chunks)`** runs it over a chunk file; `--screen` writes the flagged
  ids to a quarantine file for a person to read. *Decision:* the patterns name kinds of text, not
  examples of any attack, and a flag means review, not deletion: a recall notice may legitimately
  mention instructions. Nothing in the build contains or tests an attack (M9 owns that).

## `app/run.py` — Stage 7, steps 15–23 assembled and step 37

- **`Config`** — every setting that changes the numbers: which searches, reranking, k_ℓ, k_d, m, k, τ,
  the context rule, the context order (Stage 9), retry.
- **`Stack.retrieve(q, rerank_deadline)`** — embed, keyword search, vector search, fusion, reranking,
  each timed. With a deadline (Stage 12, step 37), reranking runs under `app/production.py::with_timeout`
  and, if late, the shortlist keeps its fusion order and the trace records `rerank_timeout`.
  **`Stack.ask(q)`** — then selection, assembly, generation (skipped on abstention), the check and its
  one retry. Returns the output, the context's chunks and records, the check, usage, dollars, a trace
  (the head of each list) and milliseconds per component.
- **`Stack.answer_with(q, ctx)`** — steps 21–23 on a given context: assemble, generate (unless
  abstaining), check, retry once. `ask` calls it on the selected context; Stage 9 calls it on
  contexts it has arranged. With `Config.route`, `ask` first sends counting questions to
  `app/route.py` and answers from the ledger without a generator call.
- **`order(ctx, how)`** — the context's layout: best first (the default), last or in the middle.
- **`run(items, stack, out_dir, manifest)`** — M7's run format, `outputs.jsonl` and `manifest.json`.
  *Decision:* the stack is given `item.question` only; the run directory lives under the private
  directory because the outputs echo the items.
- **`build_stack(cfg, chunks, dense, reranker)`** — loads what a configuration needs and checks the
  matrix belongs to the chunks. *Infrastructure:* `chunks_sha`, `code_hash`, `load_run`.

## `app/score.py` — Stage 7, steps 24, 25

- **`norm(field, text)`** — step 24's normalisation into the ledger's canonical forms: figures (with
  "about", separators, units and "million" handled), months, the remedy list, countries with aliases,
  retailers without "stores" or ".com"; "not found" is None, which never equals a truth.
- **`three_scores(item, record)`** — R = 1[t ∈ K] over the context's records, A = 1[norm(ŷ) = y],
  C = 1[S = {t}]. Counting items: R and C over the full set of matching records. Free-text items get A
  from the judge.
- **`summarise(rows)`** — counts, rates and M7's Wilson intervals. **`two_by_two(rows)`**,
  **`headroom(t)`** — step 25's table, the two conditional rates, both headrooms, and the recomposition
  of Ā as a check on the arithmetic.
- **`grade_free_text(items, records, judge)`** — M7's judge interface, `grade(prompt, rubric, output)`.
  **`stub_truth`** — *infrastructure:* the stub judge's declared truth (the answer names the rubric's
  hazard). **`kappa(a, b)`** — Cohen's κ, the agreement measure M7 uses for labels.

## `app/report.py` — Stage 7, steps 24, 25, 37

- **`report(private, run_dirs)`** — everything Stage 7's README section lists, per run; writes
  `report/summary.json`. **`latency(recs)`** — median and nearest-rank 95th percentile per component.
- **`judge_marks`** — the free-text marks, cached in the run directory so a second report is not billed.
- **`write_cells(...)`** — step 25's error analysis: every item of each cell with its truth, answer,
  citation, check reason and context, to a private file. *Decision:* items reach the screen only with
  `--show-cells`, on the reader's machine.
- **`label(private, run, n)`** — M7's labelling protocol on the free-text items: shuffled, without the
  configuration's name, pass 2 refused within a day of pass 1 unless forced (and the force recorded);
  `--simulate` exists for the smoke path only. *Infrastructure:* `p95`, `_line`.

## `app/ablate.py` — Stages 8 and 9, steps 27, 36, 42

- **`marks(items, recs)`** — R, A, C per program-keyed item in one run.
- **`paired(base, other)`** — b (right with the base only), c (right with the change only), n,
  Δ = (b − c)/n, the exact p-value (M7's `mcnemar_exact`) and the paired MDE at this comparison's
  discordance rate (M7's `mde` with π_d = (b + c)/n).
- **`compare(private, base_dir, run_dirs)`** — step 27's table: every run against the base, then Holm
  (M7's `holm`) over exactly the runs named. *Decision:* the family is the command line, so it is
  fixed before any result is seen; the latency columns report the change in the median total and in
  the median retrieval part, because the API call's jitter swamps millisecond retrieval changes.
- **`k_sweep(...)`** — step 36: `compare` over runs that differ only in k, with measured input tokens and
  dollars per question. **`print_table`**, **`chapter`** (step 27's numbers from its b and c) and
  `_median_ms`, `_tokens` are *infrastructure*. Step 42's migration test is `compare` on a run with
  another `--generator`.

## `app/position.py` — Stage 9, step 29

- **`positions_for(k)`** — {1, ⌈k/2⌉, k}. **`permute(others, truth, j)`** — the same chunks with the
  truth's chunk at position j. **`arrange(ranked, chunks_by_record, truth_id, k)`** — the truth's
  best-ranked chunk (or its first chunk if retrieval never found it) and the k − 1 best others.
- **`run(items, stack, private, manifest)`** — retrieval once per item, then one answer per position
  through `Stack.answer_with`, one run directory per position. *Decision:* it uses the truth record, so
  it is an experiment on the generator, not a configuration; contexts that lacked the truth are counted
  and reported.

## `app/route.py` — Stage 10, step 28

- **`is_counting(q)`** — "how many recalls / recall notices / of these recalls …".
- **`conditions(q)`** — year ("in 2025"), country ("made in …", with the ledger's aliases), remedy
  ("offered a refund / repair / replacement"), hazard word ("for a … hazard"), in the form
  `app/items.py::matches` reads. **`count(q, ledger)`** — the count and the matching ids.
  *Decision:* fixed patterns, deliberately narrow: a question they do not recognise takes the retrieval
  path rather than being counted wrongly. The test runs the route on every counting template.
- `app/items.py::matches` now applies every condition present (it applied one), since the agent's
  count tool can combine them.

## `app/mcp_recalls.py` — Stage 10, steps 5, 6, 28 and M8 steps 11–13

- **`SPECS`** — the two declarations, in MCP's `inputSchema` form: `search_recalls(query)` and
  `count_recalls(year?, country?, remedy?, hazard?)`, closed objects so bad arguments are refused.
- **`Tools`** — the implementations over the Stage 3–5 stack (the five best chunks, in `<record>` tags)
  and the Stage 1 ledger, loaded on the first call (`_ready`) so that discovery answers at once.
- **`handle(msg, tools)`**, **`serve(tools)`** — the 2026-07-28 revision that M8's client tries first:
  `server/discover`, `tools/list`, `tools/call`, with the protocol version required in `params._meta`;
  argument validation with M8's `agent/tools.py::validate_input`; a request the model can fix comes back
  as a result with `isError`, a broken request as a JSON-RPC error. *Decision:* M8's server hard-codes
  its three Halden tools, so this file follows its structure rather than importing it; stdout carries
  only responses (model loading is redirected to stderr), M8 step 11's rule. `_err`, `_text` and
  `server_command` are *infrastructure*.
- **`RecallScripted`** — *infrastructure:* the stand-in agent model for the smoke path and the tests: one
  tool call chosen by the route's patterns, then the answer from the tool's result.

## `app/alternatives.py` — Stages 10 and 11, steps 1, 5, 6, 33

- **`closed_book(items, generator, out_dir, manifest)`** — step 1: the generator with
  `app/context.py::CLOSED_BRIEF` and the question, no records. **`a_h(items, recs, ids)`** — a and h:
  an abstention or an unreadable reply is not a given answer, so it is never a hallucination.
- **`agent(items, model, server_cmd, out_dir, manifest)`** — each question through M8's
  `agent/loop.py::run_task` with `AGENT_SYSTEM` and a step budget, over M8's `MCPClient`. The record ids
  every tool returned form the agent's context, so its retrieval score means the same as the
  workflow's. *Decision:* the agent writes the workflow's two-line answer, so one scorer serves both.
- **`finetuned(items, generators, chunks, full_dir, private)`** — step 33's four cells: base or adapted
  model, closed-book or with the full configuration's own contexts (the same chunks, in the same order),
  so the retrieval cells differ from each other only in the weights.
- **`cell_report(items, dirs, split)`** — a and h per cell on the trained and untrained halves, and the
  family of three paired tests under Holm. *Infrastructure:* `_write`, `_config`, `summary`.

## `app/finetune.py` — Stage 11, steps 30–33

- **`memory_estimate(N, L, d, tokens, mode, n_adapter)`** — step 30's 16N + T·L·34d, and LoRA's
  2N + 16 n_adapter + the same activations. **`qwen3_shapes`**, **`adapter_count`** — step 31's table:
  10,092,544 for rank 16 on all seven projections of Qwen3-0.6B's 28 blocks. `_memory` prints both
  tables for the `memory` command, and `_toy` runs step 31's toy layer for the `toy` command (both
  *infrastructure*).
- **`LoRALinear(base, r, alpha)`** — step 31's y = xW + s(xA)B. torch stores W transposed, so the
  wrapper's W is `weight.T`; A is (d_in × r), random with standard deviation 1/√d_in; B is zero; the
  base is frozen; `merged_weight` returns W + sAB in torch's layout. *Decision:* the test checks the
  autograd gradients against step 31's formulas on random sizes and the toy, and that both-zero
  initialisation never trains. `_torch` and `_LoRABase` are *infrastructure*.
- **`apply_lora(model, r, alpha, targets, seed)`** — wraps every q, k, v, o, gate, up and down projection
  (LoRA Without Regret's first condition: every layer, the feed-forward ones included) and freezes
  everything else; returns the trainable count. A's random start is seeded, so a training run repeats
  exactly (it did not before turn J's fix: two smoke runs gave different losses). **`adapter_state`**, **`save_adapter`**,
  **`load_adapter`** — only A and B are saved (safetensors), with r, α and the targets.
- **`capacity_check(n_adapter, n_completion_tokens)`** — step 32's rule of thumb.
- **`PAIR_TEMPLATES`**, **`answer_text`**, **`split_records`**, **`make_pairs`** — step 33's training set:
  the item set's records halved by the secret seed; for each trained record its item's field plus up to
  two more, ten paraphrases each, written with the record's own brand and product name. *Decision:* the
  templates share no wording pattern with the item templates (tested), so the evaluation measures the
  fact, not a memorised sentence; every answer is checked to normalise back to the ledger's value.
- **`format_prompt`**, **`encode_pair`**, **`completion_tokens`** — the model's chat template (thinking
  off for Qwen3), the closed-book brief, and labels of −100 on the prompt so the loss counts only the
  answer tokens.
- **`train(model, tok, pairs, ...)`** — AdamW on the adapter only, learning rate 2 × 10⁻⁴ (about ten
  times a full fine-tune's: step 32's second condition), batches padded on the right.
- **`load_causal`**, **`LocalGenerator`** — a local model behind M8's `Model.complete`, greedy, usage from
  its own tokenizer, cost 0, so the four cells go through the same scorer as the hosted runs.

## `app/prices.json` — Stage 12, steps 2, 34, 35, 39, 43

Every price the cost code uses, with the date it was checked (14 November 2026) and its source: Haiku
5.5's input, output, cache-read and cache-write prices in both tiers, its window, its price step and its
minimum cacheable prefix; Sonnet 5.5 and Opus 5.5; the batch discount; the bought search service; the
rented H100; and the declared estimates (an engineering hour, an always-on small server), each labelled
`ESTIMATE` with a range. Step 34's fine-tuning market is kept here as dated notes. *Decision:* prices
change and the chapter's numbers are dated, so one file holds them all and every table is recomputed
from it; `tests/test_app_cost.py` checks that it agrees with M8's `PRICES`, which records the dollars
at call time.

## `app/cost.py` — Stage 12, steps 2, 3, 17, 35, 37, 39, 43

- **`call_cost(prices, model, input, output, cache_read, cache_write)`** — step 2's bill for one call.
  Past the 100,000-token price step the whole request is billed at the higher tier; `batch` halves
  input and output (step 39); `_tier` picks the tier. `load_prices` is *infrastructure*.
- **`architecture_costs(prices, I, Q, O, s, k, V, …)`** — step 2's table: closed-book, retrieval with
  local and with bought search models, stuffing the newest year and the last 12 months (cached and
  not), the agent (step 2's K·c₀ + Δ·K(K−1)/2), one self-hosted H100, the whole corpus against the
  window; then C* (the slice below which cached stuffing beats retrieval) and V* (the volume at which
  the H100 matches retrieval). Measured values can replace the declared ones: the run's mean prompt
  and calls per question, a whole record's tokens for stuffing, an agent run's tokens.
- **`measured_inputs(run, corpus, chunks, private)`** — those measured values. *Decision:* the API's
  usage gives P and O exactly; I, Q, s and the corpus are measured in characters and converted with a
  characters-per-token ratio calibrated on the same run (usage tokens ÷ the prompts' character
  estimates), so the conversion is this model's tokenizer on this corpus, not M8's 3.1 guess.
  **`arch_inputs`** is *infrastructure* that maps them onto `architecture_costs`' arguments.
- **`t_gen`**, **`t_rerank`**, **`latency_budget(components)`** — step 3's design latencies from declared
  rates (TTFT + (O − 1)·TPOT; 2N·m·(Q + s) ÷ the achieved rate; the agent's sum over calls), and step
  37's budget from per-component medians and p95s, declared (`DECLARED_COMPONENTS`) or measured from a
  run: the sum in sequence (a safe, pessimistic p95 bound), keyword search in parallel with embed +
  vector search, the perceived wait with streaming, and the margin. A measured run does not stream, so
  its perceived wait is reported as not measured rather than guessed.
- **`scoring_flops(...)`** — step 17's FLOPs column: 2N per token for every network, plus N_c·d for the
  dot products. Step 3 uses 22M parameters for the reranker and step 17 22.7M; each function keeps its
  step's value.
- **`cache_costs(prices, …)`** — step 35's table: the fixed prefix F, whether it reaches the 512-token
  minimum (the 150-token brief alone does not), P(miss) = exp(−λτ), and the hit, miss and blended costs.
- **`routing_blend(c_small, c_large, f)`** — step 39's c_blend.
- **`log_usage(usage, model, prices, path)`** — step 39: one call's usage fields priced from
  `prices.json`, appended to a JSON-lines log. *Decision:* token counts and dollars only, never the
  question, so the log can be kept and shared.
- **`reconcile(run, prices)`** — the success criterion's cost check: the dollars recorded at call time,
  the same usage repriced, and calls × (P̄·c_in + Ō·c_out) from the mean token counts must agree.
  *Decision:* three independent paths, so a wrong price table, an uncounted retry or a prompt over the
  price step each break the equality (the test checks the retry).
- **`build_vs_buy(prices, …)`** — step 43's table, per layer, with each verdict's reason.
- **`export_m12(path, prices, run, agent)`** — the measured cost per request (mean, median, p95, tokens,
  calls) for a chat-like and an agentic run, for M12's exercise 4. `print_tables` and `_usd` are
  *infrastructure*.

## `app/production.py` — Stage 12, steps 37–42

- **`with_timeout(fn, seconds, fallback)`** — step 37's deadline. *Decision:* a thread pool; Python cannot
  stop a running thread, so a late call finishes in the background and its result is dropped. A server
  that must reclaim the work would run the component in its own process.
- **`is_transient(e)`**, **`with_fallback(routes, degraded, retries, wait, jitter)`** — step 38's policy:
  a transient error (429, 5xx, 529, a timeout) is retried after wait · 2^i · (1 + jitter·U); a
  persistent one goes straight to the next route; when no route is left, the degraded answer. Every
  event is a log line. **`Degraded`**, **`degraded_answer(ctx)`** — the reduced answer: the top records,
  no generated text.
- **`FallbackModel(routes)`** — M8's `Model` interface over several routes, so the stack's generator slot
  takes it unchanged; `cost` prices usage at the route that answered. *Decision:* each route is built
  with M8's own retries off (`retries=0`), so this one policy governs.
- **`Caps`**, **`caps(question, ctx)`** — step 39: question at most 500 tokens, k at most 5, output at
  most 300 (the generator's `max_tokens`), and c_max = (I + k·(512 + δ) + 500)·c_in + 300·c_out, using
  the longest chunk the chunker writes. **`budget_alarm(spent, budget, day, days)`** — the pro-rata alarm.
- **`RECALL_WORDS`**, **`vocabulary(ledger)`**, **`scope_check(q, vocab)`** — step 40's rule-based input
  check: refuse an over-long question or one carrying personal data (email, phone, identity number);
  redirect medical or legal advice and questions sharing no word with the recall vocabulary (the
  ledger's brands, products, hazards, retailers and countries, plus recall words); answer the rest. A
  question asking whether a product is safe is answered from the records, flagged so the output policy
  blocks a verdict. *Decision:* rules, not a model: they cost nothing measurable, and step 40's model
  check would take 0.7 s of a 0.6 s margin.
- **`guardrail_rates(items, oos, vocab)`** — the false-refusal rate on the item set and the miss rate on
  `app/out_of_scope.json`.
- **`Production(stack, routes, rerank_timeout, …)`**, **`Production.ask(q)`** — one question through Part
  6: the input check, the counting route, retrieval with the reranker's deadline, the caps, generation
  behind the routes, the support check with its one retry, the output policy, and the usage log. The
  stack itself is unchanged.
- **`probe_ids(private, items, n)`**, **`daily_probe(stack, private, baseline, out)`** — step 42: 50
  program-keyed items chosen once by a hash keyed on the item set and stored, run daily against the
  pinned model and paired with the baseline run. *Decision:* α 0.01, since a daily test at 0.05 would
  raise a false alarm about once in 20 days; the MDE is printed so a "no alarm" is read for what it can
  see.
- *Infrastructure:* `_Flaky`, `_SlowReranker`, `_toy_stack`, `drill` (the stand-ins and the drill that
  shows the log lines).

## `app/memo.py` — Stage 12, steps 6, 32, 44, 45

- **`score_workflow(g, e, v, c, p, p_lo)`** — step 45: p* = ((1 − v)e + c)/(g + (1 − v)e) and the net value
  p·g − (1 − p)(1 − v)e − c; it clears when p's Wilson lower bound reaches p*.
- **`gather(private, corpus, chunks, runs, cells)`** — every measured number: each run's scores with
  Wilson intervals, counting accuracy, cost, latency, the two-by-two and how many wrong answers the live
  check caught (`_run_scores`, *infrastructure*); the chunking and agent comparisons (`ablate.paired`);
  Stage 8's family (`ablate.compare`); closed-book a and h; Stage 11's cells; the measured cost tables,
  the cost check and the latency budget; the guardrail rates; the latest probe.
- **`decide(ev)`** — step 6's five questions, in order, each a measured value against its threshold:
  closed-book accuracy against p*; the corpus against C*, the price step and the window; counting
  accuracy, retrieval against the ledger route; the agent against the workflow by the exact paired
  test; the few-shot saving against the cost of keeping a fine-tune (step 32), with Stage 11's
  hallucination result. Then latency against the budget, the configuration (a Stage 8 change is
  adopted only if Holm establishes it better), the four designs on the four axes, why not each of the
  others, the measured failure mode and its mitigation, cost, build or buy, step 44's three answers,
  step 45's score and the version plan. *Decision:* the memo follows the numbers; it does not restate
  the chapter's decision, so on stand-ins it can differ, and on the real run it may.
- **`render(memo)`**, **`check_complete(memo)`**, **`criterion(ev, memo)`** — the memo as Markdown, the
  empty-field check, and the success criterion item by item. `DECLARED` holds the team's inputs (g, e,
  v, the budget, the tuning hours and refresh interval), each an `[ESTIMATE]`; `_f` is *infrastructure*.

## `app/traced_pass.py` — Stage 12: the traced pass

**`trace(encoder, reranker, stub, …)`** runs q over the six toy records (steps 7–24, 28 and 39–41) through
the same functions the stack uses, printing each step's file, function, shapes and values, then asks the assembled `Stack` the
same question and requires the same output. `_hdr` is *infrastructure*. The smoke run's output (random
stand-in encoder and reranker, stub generator, τ 0), annotated:

| # | file · function | smoke value | what to check |
|---|---|---|---|
| 1 | `corpus.py::build` → `render`, `ledger_row`, `provenance` | 6 records; T26-003 93 words; ledger units 41,000, country china, month 2026-02, remedy refund; trusted | step 7's rendering and canonical fields |
| 2 | `chunk.py::chunk_corpus` → `record_aware` | 6 chunks of 85, 75, 70, 72, 93, 70 words | one chunk per toy record (step 8) |
| 3 | `check.py::screen_corpus` | 0 of 6 flagged | step 41 |
| 4 | `production.py::scope_check` | answer (in scope) | step 40 |
| 5 | `lexical.py::build_index`, `terms`, `search` → `bm25` | N_c 6, avgdl 62.17; terms larkspur … states; T26-006 2.8082, T26-003 2.6992 | step 9's terms and step 15's scores exactly |
| 6 | `dense.py::Embedder.encode` → `pool`, `normalise`; `search_exact` | E (6, 64) float32, unit rows; u (64,); all cosines 1.0000 | shapes; on the Mac (6, 384) and real cosines |
| 7 | `fuse.py::rrf` | T26-006 0.03227, T26-003 0.03175, T26-005 0.01639, T26-001 0.01613 | step 18's 1/(60 + rank) sums |
| 8 | `rerank.py::CrossEncoderReranker.score`, `rerank` | z −0.013, σ 0.4966 for all four | untrained head: σ ≈ 0.5; on the Mac, real logits |
| 9 | `context.py::select`, `assemble` | kept T26-006, T26-001; P ≈ 485 tokens | steps 20–21 at k 2 |
| 10 | `generate.py::answer` | "Answer: About 26,000 / Sources: T26-006"; 485 in, 12 out | the stub took the record it was given |
| 11 | `check.py::check_answer`, `policy_check` | pass (supported); pass | supported but wrong: step 23's check cannot catch it |
| 12 | `score.py::three_scores` | R 0, A 0, C 0 | the truth record was not kept: a retrieval miss |
| 13 | `cost.py::log_usage`; `production.py::caps` | $0.0000545; c_max $0.000473 | step 39 |
| 14 | `route.py::is_counting`, `count` | True; country china; 4: T26-001, 003, 004, 006 | step 28 |
| 15 | `run.py::Stack.ask` | output identical: True | the step-by-step pass is the stack |

On the Mac the encoder and reranker are the real ones: row 6 shows a 384-dimensional matrix and
cosines that rank the records, row 8 real logits (step 19 declared 6.2 for T26-003), and row 10 Haiku
5.5's answer with the API's own token counts. Rows 1–5, 7's arithmetic and 14 do not change.
