# minigpt — walkthrough

What every file and function does, which chapter section explains its mechanism, and the
design decision behind it. `README.md` says how to run things; this file says why they
are the way they are. Extended, never replaced, by later modules.

Sections: [M2 — files and functions](#m2--files-and-functions) ·
[M3 additions](#m3-additions) · [M3 traced pass](#m3-traced-pass-one-document-from-shard-to-signed-error) ·
[M4 additions](#m4-additions) · [M4 traced pass](#m4-traced-pass-one-prompt-from-base-to-post-trained) ·
[M5 additions](#m5-additions) · [M5 traced pass](#m5-traced-pass-r-from-text-to-receipt).
Chapter references: "§n" is M2's chapter; "step n" is M3's in the M3 sections, M4's in the M4
sections and M5's in the M5 sections.

---

# M2 — files and functions

## File → section

| File | Purpose | Chapter sections |
|---|---|---|
| `tokeniser.py` | byte-level BPE, trained from scratch | §4.2 (algorithm, code), §4.3 (worked), §4.4 (special tokens) |
| `model.py` | the transformer: config, norm, rotary, attention, feed-forward, block, model | §2.1–2.5 (block), §3 (residual view), §5.3 (rotary), §7.2 (cache interface), §7.4 (GQA) |
| `accounting.py` | closed-form parameter and FLOP counts | §2.6, §9.3 |
| `cache.py` | the key/value cache and its byte count | §7.2, §7.3, §7.5 |
| `sample.py` | sampling levers, `generate`, CLI | §6.1 (loop), §6.3 (levers), §6.4 (table) |
| `data.py` | fetch URLs, synthetic corpus, streaming read, token streams, batches | §4 (Stage 0–1), §10.1 (batches, unigram entropy) |
| `explore.py` | Stage 0 exploration | infrastructure, taught nowhere |
| `prepare.py` | Stage 1 driver | infrastructure, taught nowhere |
| `train.py` | the training loop | §10.2 (recipe), §10.3 (decay split, warmup), §10.5 (loop) |
| `tests/` | stage gates | §2.7, §4.3, §6.4, §7.5 are the worked examples the tests assert |
| `run_smoke.sh` | the whole lab on synthetic data | infrastructure |

The order below is dependency order: each file uses only files above it.

---

## `tokeniser.py`

**Purpose.** Turn text into ids from a vocabulary learned from the corpus, and back.
Byte-level so nothing is unknown; regex-chunked so no merge crosses a word boundary.

| function | inputs → outputs | section | decision |
|---|---|---|---|
| `PRETOKEN_RE` | — | §4.2 | A word with its leading space, a digit run, a punctuation run, or whitespace. Leading space inside the word pattern makes ` cat` one token; digits kept together so exercise 4 can measure the consequence. |
| `Tokeniser.__init__(merges, vocab_size)` | merge list → object with `vocab` (id → bytes), `merge_rank`, `eot_id = vocab_size − 1` | §4.2, §4.4 | The merge list *is* the tokeniser; the vocabulary is rebuilt from it, never stored. One special token at the top id. A tiny corpus may yield fewer merges than the vocabulary has room for; unused ids are never emitted. |
| `Tokeniser.train(text, vocab_size)` | corpus string → `Tokeniser` | §4.2, §4.3 | Unique chunks with counts, so a chunk seen a million times is processed once; pair counts updated incrementally over only the chunks containing the merged pair. Ties broken toward the smaller first id — any deterministic rule works because encoding replays the saved list. |
| `_encode_chunk(chunk)` | one chunk → ids | §4.2 | Replays merges earliest-first (the pair with the lowest rank among those present). Memoised per chunk: chunks recur constantly. |
| `encode(text)` | string → ids | §4.2, §4.4 | Splits on the literal special token first so it is never merged into; separator id inserted between pieces. |
| `decode(ids)` | ids → string | §4.2 | Concatenate bytes, decode UTF-8 with replacement: a token can hold half a multi-byte character. |
| `tokens_per_word(text)` | string → float | §4.4 | The compression figure exercise 4 reports. |
| `save` / `load` | JSON of merges + vocab size | — | Infrastructure. |

## `model.py`

**Purpose.** The decoder-only transformer of §1 with the block of §2, in the modern
conventions: pre-norm RMSNorm, rotary position, gated feed-forward, no biases, tied
embeddings, switchable multi-head / grouped-query.

| function | inputs → outputs | section | decision |
|---|---|---|---|
| `Config` | dataclass of the eleven architecture knobs; `d_head` derived | §2.1 | `n_kv_heads < n_heads` is GQA (§7.4). `norm_placement`, `use_rope`, `causal` exist only for exercise 6 and default to the modern choice. |
| `RMSNorm.forward(x)` | (…, d) → same | §2.5 | RMS not LayerNorm: half the parameters, no mean subtraction, trains as well. Sum of squares in fp32 regardless of model dtype. |
| `rope_tables(context, d_head, base)` | → cos, sin of shape (context, d_head/2) | §5.3 | Precomputed once at construction and registered as non-persistent buffers so checkpoints do not carry them. Frequencies `base^(−2i/d_head)`. |
| `apply_rope(x, cos, sin)` | (B, h, T, d_head) → same | §5.3 | Interleaved pairs (2i, 2i+1), as in the RoFormer paper. The tables are sliced by the caller to the positions actually present, which is what makes cached decoding rotate by the true absolute angle. |
| `Attention.__init__` | — | §2.2, §7.4 | `wq` is d × h·d_h; `wk`, `wv` are d × g·d_h; `wo` is h·d_h × d. All bias-free. |
| `Attention.forward(x, cos, sin, cache)` | (B, T, d) → (B, T, d) | §2.2, §2.3, §5.3, §7.2, §7.4 | Explicit softmax attention rather than `scaled_dot_product_attention`, so every step is visible and the mask, cache and GQA repetition are ordinary tensor ops. Order matters twice: rotary before the cache write (the cache holds rotated keys) and `repeat_interleave` after it (the cache holds g heads, not h). Mask `tril(diagonal = S − T)` covers both the no-cache case (S = T) and decode. Fused/IO-aware attention is M5. |
| `FeedForward.forward(x)` | (B, T, d) → same | §2.4 | SwiGLU with three matrices; `d_ff` set so parameters match a 4d ungated block. |
| `Block.forward(x, cos, sin, cache)` | stream → stream | §2.1, §2.5, §3 | Pre-norm by default: the two `x = x + …` lines are the residual stream of §3. Post-norm branch kept for exercise 6. |
| `MiniGPT.__init__(cfg)` | — | §2.6, §10.2 | Tied head (`lm_head.weight = tok_emb.weight`). Init N(0, 0.02) everywhere; `wo` and `w_down` scaled by 1/√(2L) so the 2L residual writes sum to unit scale. |
| `MiniGPT.forward(idx, targets, cache)` | (B, T) → logits (B, T, V), loss | §2, §10.1 | With a cache, `idx` is only the new tokens and positions continue from `cache.length`; `cache.advance` is called once after all layers so every layer saw the same offset. Loss is mean cross-entropy over all positions. |
| `MiniGPT.n_params()` | → int | §2.6 | The number the accounting must match exactly. |
| `CONFIGS` | smoke / cpu2m / ref20m; **M3 adds s5m, s15m, s45m, s110m, s240m** | §10.2; M3 step 14 | 37k / 2.1M / 20.5M parameters; contexts 64 / 256 / 512. The M3 ladder is described under [M3 additions](#modelpy-changed-in-m3). |

## `accounting.py`

**Purpose.** The §2.6 formulas, general enough to be checked against GPT-2 and DeepSeek-V3.

| function | inputs → outputs | section | decision |
|---|---|---|---|
| `Arch` | dataclass: the config plus four convention switches (`ffn`, `bias`, `norm`, `learned_positions`, `tied`) | §2.6 | The switches exist because a formula that cannot reproduce a published count to the digit has a hidden term. |
| `params_attention` / `params_ffn` / `params_block` / `params_total` | `Arch` → counts by component | §2.6 | Reports `non_embedding` separately because scaling laws use it (M3). |
| `flops_per_token(a, context)` | → linear / head / attention-score / forward / training | §2.6 | Multiply-add = 2 FLOPs; embedding lookup free; head counted; attention term `4·L·S·d` at position S; training = 3 × forward. |
| `describe`, `arch_from_config`, `GPT2_SMALL` | — | §2.6 | `GPT2_SMALL` reproduces 124,439,808. |

## `cache.py`

**Purpose.** The §7 cache: pre-allocated, contiguous, filled left to right.

| function | inputs → outputs | section | decision |
|---|---|---|---|
| `KVCache.__init__(cfg, batch, device, dtype)` | → two zero tensors (L, B, g, context, d_head) and `length = 0` | §7.2 | Pre-allocating the full context is the simplest correct design; its waste (a fixed block per sequence) is the motivation for M5's paged cache. Holds g heads, not h. |
| `KVCache.layer(i)` | → `_LayerCache` view | §7.2 | Each attention layer gets a view onto its own slot; the model advances `length` once per pass. |
| `KVCache.advance(n)` | — | §7.2 | Asserts on overflow rather than silently wrapping. |
| `KVCache.n_bytes()` / `n_bytes_allocated()` | → bytes | §7.3 | Filled versus reserved. |
| `_LayerCache.update(k, v)` | new (B, g, T, d_head) → all-so-far (B, g, S, d_head) | §7.2, §7.5 | Writes at `length`, returns a slice view — no copy of the history. |
| `cache_bytes(...)` | closed form `2·L·g·d_head·S·B·bytes` | §7.3 | The formula exercise 2 evaluates at 128k / batch 32. |

## `sample.py`

**Purpose.** Every lever of §6 as a function from logits to logits; the composed choice;
the autoregressive loop with the cache; a CLI.

| function | inputs → outputs | section | decision |
|---|---|---|---|
| `apply_temperature(logits, T)` | logits / T | §6.3 | |
| `top_k_filter(logits, k)` | keep k largest, rest −∞ | §6.3 | `k ≤ 0` means off. |
| `top_p_filter(logits, p)` | keep smallest prefix by cumulative mass ≥ p | §6.3 | Drops tokens whose cumulative mass *before* them already reached p, so at least one always survives. |
| `min_p_filter(logits, p_min)` | keep p ≥ p_min · p_max | §6.3 | Threshold computed on the softmax of whatever logits it receives — after temperature, by `sample_next`'s ordering, which is the point. |
| `apply_repetition_penalty` / `apply_presence_penalty` | act on ids already generated | §6.3 | Multiplicative on both signs (toward −∞) versus additive. |
| `sample_next(logits, …)` | (B, V) → (B, 1) | §6.3 | Fixed order: penalties, temperature, top-k, top-p, min-p, draw. `temperature == 0` is greedy. Accepts a `torch.Generator` so the two `generate` paths can be compared exactly; the draw itself happens on the CPU so one generator serves cuda, mps and cpu models. |
| `generate(model, idx, max_new_tokens, use_cache, stop_id, …)` | (B, T0) → (B, T0 + n) | §6.1, §7.1 | Prefill once, then one token per step through the cache; `use_cache=False` recomputes everything and exists for the equivalence test. Stops when every sequence in the batch has emitted `stop_id`. |
| `__main__` | checkpoint + tokeniser → printed completions | Stage 5–6 | Prints greedy and sampled completions for three prompts. Not part of any gate. |

## `data.py`

| function | inputs → outputs | section | decision |
|---|---|---|---|
| `TINYSTORIES_V2` | the two fetch URLs | Stage 0 | GPT-4-only version: higher quality than V1, same size class. |
| `synthetic_story` / `write_synthetic` | → template stories in the same `<\|endoftext\|>` format | Stage 0 | The smoke path: exercises every downstream code path when the real corpus is unreachable. Eight names × eight animals × … gives a corpus with real, bounded entropy (≈ 0.74 nats/token after training). |
| `iter_stories(path, max_stories)` | file → generator of stories | Stage 0–1 | Streams line by line: the real train file is 2.2 GB and neither it nor its ids fit in memory as Python objects. |
| `read_stories` | → list | Stage 0 | For validation files and small corpora. |
| `build_token_stream(tok, stories, out_path)` | → token count; writes uint16 | §4, Stage 1 | uint16 because V < 65,536; flushed every 5,000 stories. |
| `load_token_stream(path)` | → `np.memmap` | §10.1 | Memory-mapped so the 1 GB train stream is not loaded. |
| `get_batch(data, batch, context, rng)` | → x (B, T), y (B, T) | §10.1 | Random windows across document boundaries; y is x shifted by one. |
| `unigram_entropy(data, V)` | → nats | §10.1 | The Stage 5 gate: the loss a context-free model would reach. |

## `train.py`

**Purpose.** §10's recipe table as a loop, every row a flag with the table's default.

| piece | section | decision |
|---|---|---|
| `DEFAULT_LR` by config | §10.2 | 3e-3 / 2e-3 / 1e-3 `[ESTIMATE]`; tuned on the smoke path only. **M3:** looked up with `.get(name, 1e-3)` so the ladder configs, which `train.py` is not meant to train, cannot raise `KeyError`; the ladder's rates live in `train_scaled.py`. |
| parameter groups: decay on `ndim ≥ 2`, none on `ndim < 2` | §10.3 | Norm gains must not be decayed; PyTorch's default decays everything. |
| `AdamW(betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)` | §10.2 | β₂ = 0.95 reacts faster to gradient-scale shifts. |
| `lr_at(step)` | §10.2, §10.3 | Linear warmup (2% of steps, min 20) then cosine to 10% of peak. |
| batch in tokens: `B = batch_tokens // context` | §10.3 | The published recipes are quoted in tokens. |
| `clip_grad_norm_(…, 1.0)` and the logged `grad_norm` | §10.2 | The run's health signal. |
| device selection: `cuda`, else `mps`, else `cpu`; `--device` overrides | §10.2 | Apple silicon trains on the Metal backend without a flag; the mps path was not executed in-container. |
| bf16 autocast on CUDA only | §10.2 | fp32 on mps and CPU; RMSNorm accumulates in fp32 either way. |
| `evaluate()` and the unigram-entropy gate line | §10.1 | Best-val checkpointing; `gate PASS/FAIL` printed at the end. |
| `--norm post`, `--no-rope`, `--no-causal` | exercise 6 | Set `Config` fields before the model is built; nothing else changes. |
| `assert model.n_params() == params_total(...)` at startup | §2.6 | The accounting is checked on every run, not only in tests. |

## `tests/` (M2)

| file | gate | what it asserts |
|---|---|---|
| `test_tokeniser.py` | Stage 1 | §4.3's five merges and 21-token encoding; round-trip identity on ASCII, accented, CJK and separator text; save/load. |
| `test_model.py` | Stage 2 | shapes; init loss ≈ ln V; §2.7's three-token example through the real `Attention` to 1e-3; GQA runs and is smaller; causal mask blocks the future; exercise-6 switches run. |
| `test_accounting.py` | Stage 2 | closed form = `numel` for all configs (since M3 including the five ladder sizes), GQA and untied; GPT-2 small = 124,439,808; FLOP decomposition sums. |
| `test_sample.py` | Stage 3 | §6.4's table row by row; greedy at T = 0; truncations never empty; penalties; draws respect top-k. |
| `test_cache.py` | Stage 4 / success criterion | cached = uncached logits within 1e-5, MHA and GQA; both `generate` paths agree; byte count = closed form; overflow raises. |

## Infrastructure, taught nowhere (M2)

`explore.py`, `prepare.py`, `run_smoke.sh`, `requirements.txt`, `tests/conftest.py`, the
`save`/`load` and `__main__` blocks, and `KVCache.reset`. None contains a mechanism the
chapter did not explain; they are drivers.

---

# M3 additions

## File → chapter step

| File | Purpose | M3 chapter steps |
|---|---|---|
| `prepare_fineweb.py` | fetch commands; synthetic shards in the FineWeb-Edu schema; tokenise once into streams | 1–6 (the funnel, arriving pre-filtered), 6 (tokenise and shard) |
| `explore_fineweb.py` | corpus statistics; the MinHash deduplication scan | 1–3 (statistics, quality what-if), 4 (MinHash, LSH buckets) |
| `model.py` (changed) | five ladder configurations | 14 |
| `train_scaled.py` | the ladder protocol; resumable, microbatched, bf16-on-CUDA runs | 14, 19, 22–26 |
| `scaling.py` | fit, sealed prediction, signed error, figure | 7, 8, 11, 14 |
| `probes/prompts.txt`, `probes/run_probes.py` | the fixed probe set and its runner | 28 |
| `extend_context.py` | position interpolation; loss-by-position and retrieval measurements | 29, 30, 33 |
| `tests/test_{data_fw,train_scaled,scaling,probes,context}.py` | M3 stage gates | step 4's worked numbers; 14; 26; 30 |

Dependency order: `prepare_fineweb.py` and `explore_fineweb.py` use `tokeniser.py`;
`train_scaled.py` uses `model.py`, `accounting.py`, `data.py`; `scaling.py` uses
`accounting.py` and `train_scaled.py`'s ladder tables; `probes/run_probes.py` uses
`model.py`, `sample.py`, `tokeniser.py`; `extend_context.py` uses `model.py` and `data.py`.

## `prepare_fineweb.py`

**Purpose.** Chapter step 6 on the real corpus: learn the tokeniser from a slice, then
encode the documents once into the same uint16 stream format M2 uses, so everything
downstream (`get_batch`, `unigram_entropy`) is unchanged.

| function | inputs → outputs | step | decision |
|---|---|---|---|
| `FINEWEB_EDU_SHARDS` | two shard URLs | Stage 0 | Two of ten `sample/10BT` shards: ≈ 2B GPT-2 tokens, enough for D = 2B of this vocabulary's tokens; fetching all 28.5 GB buys nothing the lab uses. |
| `_synth_doc(rng)`, `write_synthetic_parquet(dir, n)` | → parquet shards, identical schema | — | Infrastructure (smoke path). Educational templates, junk, a few non-English documents, an `int_score` correlated with the template type, injected exact and near duplicates (so the MinHash scan finds something), random filler words (so unrelated documents share no shingles), and repeated random reference codes (copyable spans, the property of real web text that teaches models to copy). |
| `iter_docs(paths, columns)` | shards → generator of dicts | 6 | Reads parquet in row batches: a 2.15 GB shard never sits in memory whole. |
| `shard_paths(dir)` | → sorted shard list | — | Infrastructure; fails loudly with the fix if none exist. |
| `main()` — tokeniser | first `--train-chars` of text → `tokeniser.json` | 6 | M2's `Tokeniser.train` unchanged: the same algorithm, a different corpus. Learned once; every later module uses this file. |
| `main()` — held-back check | 20 documents after the training slice → tokens/word, round-trip | 6 | Measured on text the merges never saw — the first version measured on the training slice and flattered the tokeniser (corrected during M3's build). |
| `main()` — streams | documents → `train.bin`, `val.bin` | 6 | Every 200th document to validation: a document-level split, so no document straddles train and validation. Stops when train reaches the budget **and** validation has budget/200 tokens — the first version stopped on the train budget alone and could leave validation empty on small budgets (caught by `test_stage_1_streams_roundtrip`). |

## `explore_fineweb.py`

**Purpose.** Stage 0: see the funnel's output, and run step 4's deduplication scheme
exactly as the chapter specifies it.

| function | inputs → outputs | step | decision |
|---|---|---|---|
| `SHINGLE, K, B, R` | 5, 112, 14, 8 | 4 | The chapter's (and FineWeb's) parameters. |
| `shingle_hashes(text)` | → 32-bit hash per 5-word shingle | 4 | `crc32`, not Python's `hash()`, which is salted per process and would make the scan irreproducible. |
| `minhash_signature(text)` | → 112 minima | 4 | Universal hashes `(a·h + b) mod (2³¹ − 1)` with fixed random a, b: products stay below 2⁶², so int64 arithmetic is exact and vectorised. P(two signatures agree at slot j) = Jaccard similarity — tested. |
| `flag_probability(s)` | → 1 − (1 − s⁸)¹⁴ | 4 | Step 4's Operation as a function; the test asserts the chapter's 0.9996 / 0.77 / 0.053. |
| `jaccard(a, b)` | → exact shingle-set Jaccard | 4 | Verifies LSH candidates: buckets propose, exact similarity decides. |
| `dedup_scan(texts)` | → candidates, verified duplicate pairs | 4 | 14 bands of 8 rows; any shared band makes a candidate; verification at J ≥ 0.75, the soft step of the flag curve. |
| `main()` | statistics, what-if, samples, scan | 1–4 | Infrastructure around the above: length percentiles from the `token_count` column, the `int_score` histogram and the quality-filter what-if (step 3: share of documents and tokens kept at `int_score ≥ 3` and `≥ 4`), language mix, three raw samples. |

## `model.py` (changed in M3)

Five entries added to `CONFIGS`; no other line changed.

| config | d_model | layers | heads | d_ff | parameters | decision |
|---|---:|---:|---:|---:|---:|---|
| `s5m` | 192 | 8 | 6 | 768 | 5,508,288 | Depth and width grown together, `d_ff = 4·d`, `d_head` 32–64; spacing ≈ 2.2–3.2× in parameters (geometric, step 14), context 512 and vocabulary 4,096 everywhere, multi-head. Only scale varies. |
| `s15m` | 288 | 10 | 6 | 1152 | 14,456,736 | |
| `s45m` | 480 | 12 | 8 | 1920 | 46,214,880 | |
| `s110m` | 640 | 16 | 10 | 2560 | 107,500,160 | The checkpoint M4 post-trains. |
| `s240m` | 896 | 18 | 14 | 3584 | 234,914,176 | Held out: ≈ 2.1× s110m's compute — a short, testable extrapolation. |

## `train_scaled.py`

**Purpose.** Step 14's protocol, executed: same data, same tokeniser, same token budget,
completed schedule, for every size; resumable because the runs are long.

| piece | inputs → outputs | step | decision |
|---|---|---|---|
| `SMOKE_CONFIGS`, `LADDERS`, `HELDOUT` | the two ladders | 14 | The smoke ladder (12k–295k parameters, spacing 2.0–2.6× in compute) exercises the identical pipeline in minutes. Its first spacing (2.6×, 1.6×, 2.7×) was uneven and was re-spaced during the build. |
| `DEFAULT_LR` | per-size peak rate | 22, 27 | `[ESTIMATE]`: M2 §10's shrink-with-width trend extrapolated, not swept per size — step 27's honest statement of the risk. A ladder point that ends *above* a smaller model is the symptom; `--lr` overrides. |
| `all_configs()` | → M2 configs + smoke ladder | — | Infrastructure: one lookup for both ladders. |
| `check_params(names)` | → table; asserts closed form == allocation | 14 (via M2 §2.6) | The ladder's C values are only as good as the parameter counts behind them. |
| `lr_at(step, steps, warmup, peak)` | → learning rate | 22 (M2 §10 refresher) | Same warmup + cosine-to-10% as M2; `steps = ⌈budget / batch⌉`, so every run's schedule completes exactly at its budget — step 10's first trap closed by construction. |
| `run_one(name, args, …)` — batching | → one optimiser step per draw | 19 | One `get_batch` draw per step, pushed through in `n_micro` chunks with `(loss / n_micro).backward()`: gradient accumulation, the same update as the full batch (tested), a fraction of the activation memory — what makes s110m fit a 24 GB Mac. |
| `run_one` — precision | — | 25 | bf16 autocast on CUDA, fp32 on mps/cpu, exactly as `train.py`. Added during the build: without it the rental would run fp32 matmuls at ~1/8 of bf16 speed. |
| `run_one` — checkpoints | → `ckpt_<name>.pt` at every eval | 26 | Full resumable state: weights, AdamW moments, step, the numpy generator's state (which *is* the data order — `get_batch` draws from it) and torch's. A resumed run ends bit-identical to an uninterrupted one (tested): resume with a different data order is a silent experiment change. `best_val` is tracked separately from the weights saved (latest state), because resuming needs the latest, not the best. |
| `run_one` — logging, CSV | → `<name>.csv`, one line per eval | 23 | Train loss, validation loss, gradient norm, tokens/s — three of step 23's signals. |
| `run_one` — return | → summary row with exact C | 8, 14 | `C = flops_per_token(training) × tokens`, exact. |
| `--stop-after` | — | — | Infrastructure: a deterministic simulated interruption, used only by the resume test. |
| `main()` | ladder / configs → `summary.csv` | 14 | Rows are merged by name, so the held-out run appends to the ladder's summary without touching it. |

## `scaling.py`

**Purpose.** Fit the law, seal the prediction, and report the signed error — making it
mechanically impossible to "predict" after seeing the answer.

| function | inputs → outputs | step | decision |
|---|---|---|---|
| `_ols_given_floor(logC, L, E)` | → k, γ, loss-space SSE | 14 | For a fixed floor E′, log(L − E′) = log k − γ log C is a line: exact least squares. |
| `fit_power_law(C, L)` | four+ points → E′, k, γ, residuals | 7, 11, 14 | Profiles out k and γ, leaving a 1-D search over E′ ∈ [0, min L): a 4,000-point grid, then golden-section refinement. A bounded 1-D search cannot stop silently short of its optimum — the failure step 11 attributes to the original Chinchilla fit. Error minimised in loss space, because loss is what is predicted. Refuses fewer than four points. |
| `law(fit, C)` | → predicted L | 14 | |
| `compute_C(name, tokens)` | → exact training FLOPs | 8 | From `accounting.flops_per_token`, cross-checked against `train_scaled.py`'s record; 6N would understate s5m's compute by 22%. |
| `load_runs`, `ladder_points` | `summary.csv` → (C, L, D) | 14 | Refuses a ladder whose runs used different token budgets: one D per fit. |
| `_inputs_hash` | ladder rows → sha256 | 14 | The seal: recorded at prediction time, re-checked at report time. |
| `predict(args)` | → `prediction.json` | 14 | Refuses if the held-out run already has a checkpoint or a summary row; refuses to overwrite without `--force`. Records UTC time, inputs, constants, extrapolation factor. |
| `report(args)` | → signed error, sealing checks, gate | 14 | Signed error = predicted − measured (the chapter's definition). Sealing = inputs unchanged **and** prediction older than the held-out checkpoint. Gate \|error\| ≤ 0.2 nats on the real ladder; anything else is a `FINDING`, not a silent fail. |
| `plot(...)` | → `scaling.png` | 14 | Log-compute x axis; the course palette's first two categorical slots (validated for colour-vision deficiency); floor drawn dashed. Optional: the fit runs without matplotlib. |
| `cmd_fit`, `main` | CLI | — | Infrastructure. |

## `probes/`

**Purpose.** Step 28's standing instrument: the same twenty prompts for every checkpoint
from M3 to M7.

| piece | step | decision |
|---|---|---|
| `prompts.txt` | 28 | Four families × five: continuation, two-step arithmetic, instruction-following, format-constrained. Tab-separated with an `expected` column filled only where exactly checkable (M7 scores it). Plain prompt text: later modules may wrap a template around it, never edit it. Pinned by sha256 in `tests/test_probes.py`. |
| `load_prompts`, `prompts_sha256` | 28 | The hash goes into every report, so a report states which probe set produced it. |
| `complete(model, tok, prompt, greedy)` | 28 (M2 §6) | M2's `generate` unchanged; settings fixed in `SETTINGS` (part of the probe set's definition). A prompt longer than a model's context is reported, never truncated — truncation would edit the probe set. |
| `main()` | 28 | Infrastructure: one markdown report, checkpoints sorted by size. **M4:** a checkpoint carrying a post-training `stage` is labelled `config/stage`, so the four readings of M4 Stage 6 are distinguishable in one report (four lines; nothing else changed). |

## `extend_context.py`

**Purpose.** Steps 29–30 as an experiment: one checkpoint, three ways of handling
positions past its trained length, measured on identical inputs.

| function | inputs → outputs | step | decision |
|---|---|---|---|
| `scaled_rope_tables(context, d_head, base, scale)` | → cos, sin | 30 | `model.rope_tables` with one line changed: `pos / scale`. Test: row 2m of the s = 2 tables equals row m of the originals, and attention scores at (2t, 2s) after interpolation equal the trained scores at (t, s). |
| `build_extended(ckpt, scale, interpolate)` | → model at s·T, trained T | 29, 30 | Weights untouched; a new `Config` with the longer context builds raw (extrapolating) tables, and interpolation overwrites them. cos/sin are non-persistent, so the checkpoint loads into either. |
| `load_original` | → model at T | — | Infrastructure. |
| `position_loss(model, windows)` | shared text windows → loss per position | 29, 33 | All three models read the same windows; the original reads each window's prefix. Original and extrapolated are then identical inside T (same weights, same tables, causal mask) — printed as a check, and tested. |
| `needle_pool(val, eot)` | → seen token ids | 33 | Needles from tokens with trained embeddings; uniform over the whole vocabulary would include never-seen ids no model can copy (the first version did, and measured chance for that reason). |
| `retrieval_probe(model, val, cues, …)` | → accuracy per cue position | 29, 30, 33 | A 16-token needle at position 8, its first 4 tokens repeated at t, accuracy on the other 12. Needle tokens are distinct and absent from the haystack window — otherwise copying is ambiguous and more haystack between needle and cue would *fake* a distance effect even for a perfect copier (tested with an oracle copier: 1.0 at every distance). |
| `main()` | → table, CSV | 30, 33 | Buckets the extended window; retrieval cues placed so each repeat ends at its bucket's end. Reports the comparisons as a measurement, not a gate: which variant retrieves better is a property of the trained model, and correct code can legitimately produce either answer. |

## `tests/` (M3)

| file | gate | what it asserts |
|---|---|---|
| `test_data_fw.py` | Stages 0–1 | synthetic shards have FineWeb-Edu's schema; step 4's 0.9996 / 0.77 / 0.053; MinHash agreement ≈ Jaccard; planted duplicates found and nothing else; Stage 1 streams round-trip with a non-empty validation stream. |
| `test_train_scaled.py` | Stages 2–3 | the five sizes exactly, spacing 2.0–3.3×, one context and vocabulary; schedule completes at 10% of peak; interrupted-and-resumed run bit-identical; microbatched step = full step. |
| `test_scaling.py` | Stages 4–5 | a known law recovered (E′ to 1e-3, γ to 1e-2); four points required; predict → report signed error exact (+0.0500); prediction refused after the run; tampered ladder breaks the seal. |
| `test_probes.py` | Stage 6 | twenty prompts, four families of five; arithmetic answers correct; file hash unchanged since M3. |
| `test_context.py` | Stage 7 | m′ = m/s; scores after interpolation = trained scores at half positions; extended models load, agree with the original inside T, differ under interpolation; oracle copier 1.0 at every distance; non-copier near chance; needle pool excludes unseen ids. |

## Infrastructure, taught nowhere (M3)

`_synth_doc`, `write_synthetic_parquet`, `shard_paths`, `explore_fineweb.main`'s
reporting, `all_configs`, `--stop-after`, `scaling.cmd_fit`/`main`, `load_original`,
`run_probes.main`, `run_smoke.sh`'s M3 section, `tests/conftest.py`. None contains a
mechanism the chapter did not explain.

---

# M3 traced pass: one document, from shard to signed error

Real values from the executed smoke run (`./run_smoke.sh m3`, synthetic corpus, CPU).
The real path differs in every number and in no step.

1. **Shard → document** (`prepare_fineweb.iter_docs`). First row of
   `data_fw_smoke/shards/000_synth.parquet`: text `"Historically, the study of cell
   division began long before modern science. section process …"`, `int_score` 3,
   `token_count` 947 (the dataset's own estimate, ~4 characters per token).
2. **Document → ids** (`Tokeniser.encode`, 512-entry smoke vocabulary). 1,242 ids — more
   than the column's 947, because a 512-entry vocabulary compresses worse than the
   one the column assumed. First twelve: `[72, 425, 284, 290, 97, 359, 44, 280, 374, 100,
   121, 294]` = `H|ist|or|ic|a|lly|,| the| stu|d|y| of`.
3. **Ids → stream** (`prepare_fineweb.main`). `train.bin` (uint16, 9,739,364 tokens) begins
   with exactly these twelve ids; index 1,242 holds 511, the end-of-text id, separating
   this document from the next.
4. **Stream → batch** (`data.get_batch(train, 64, 64, rng)`). x and y both (64, 64), y
   is x shifted by one (`y[0, :5] == x[0, 1:6]`). Windows cross document boundaries.
5. **Batch → loss** (`MiniGPT.forward`, the trained `fit_d`). On four of those windows:
   logits (4, 64, 512), loss 0.5900 nats.
6. **Model → compute per token** (`accounting.flops_per_token`). fit_d, 135,504
   parameters: forward 307,200 FLOPs/token = linear 221,184 + head 49,152 + attention
   36,864; training = 3 × forward = 921,600.
7. **Run → summary row** (`train_scaled.run_one`). fit_d: 489 steps × 4,096 tokens =
   2,002,944 tokens; best validation loss 0.7156; C = 921,600 × 2,002,944 =
   1,845,913,190,400 = 1.846 × 10¹² FLOPs.
8. **Four rows → law** (`scaling.fit_power_law`). (1.723e11, 1.5458), (4.430e11, 0.8326),
   (9.353e11, 0.7495), (1.846e12, 0.7156) → E′ = 0.7075, k = 2.097 × 10²¹, γ = 1.9043,
   RMSE 0.0082 nats.
9. **Law → sealed number** (`scaling.predict`). fit_e at C = 3.9379 × 10¹² (2.13× the
   largest fitted run) → predicted 0.7096 nats; `prediction.json` written at
   2026-10-25T04:36:01Z with inputs hash `2fd352747ab6…`.
10. **Held-out run → signed error** (`train_scaled.run_one`, `scaling.report`). fit_e
    measured 0.6900; signed error = 0.7096 − 0.6900 = **+0.0196 nats**; both sealing
    checks True. The measured point sits below the fitted floor: four points that flatten
    out were read as a floor too early.

---

# M4 additions

## File → chapter step

| File | Purpose | M4 chapter steps |
|---|---|---|
| `verifiers/arithmetic.py` | task generator, exact and lenient verifiers, the held-out split | 15 (generator, exact match), 24 (the lenient proxy) |
| `posttrain/format.py` | the chat template, the loss mask, collation, the masked loss | 2, 3, 21 (multi-span mask) |
| `posttrain/data_pt.py` | Alpaca / UltraFeedback loaders; synthetic stand-ins; the arithmetic cold-start slice | 4 (SFT data, cold start), 6 (preference data, length bias) |
| `posttrain/measure.py` | held-out masked loss, format compliance, arithmetic accuracy | 3, 2, 15 — the three readings of step 29 |
| `posttrain/sft.py` | supervised fine-tuning: M2's loop with the mask; before/after measurements | 4, 5 |
| `posttrain/dpo.py` | sequence log-probability, the DPO loss, the training loop, pair statistics | 11–14, 26 (the tax line) |
| `posttrain/grpo.py` | group sampling, group-relative advantage, k3 KL estimate, clipped objective, the run loop, Stage 5 and the control | 15–18, 19 (control), 24 (collapse) |
| `posttrain/common.py`, `posttrain/plot.py` | device, checkpoint load/save with lineage, schedule; curve figure | infrastructure |
| `explore_posttrain.py` | Stage 0 statistics: lengths, context survival, length bias, verifier demo | 2, 6, 15, 24 |
| `probes/run_probes.py` (changed) | stage label in the report | 29 |
| `tests/test_{verifiers,format,dpo,grpo}.py` | M4 stage gates | 15, 24; 2, 3, 21; 11–13; 16, 17 |

Dependency order: `verifiers/arithmetic.py` stands alone; `posttrain/format.py` uses
`tokeniser.py` and the verifier's template; `data_pt.py` uses the verifier's generator;
`measure.py` uses `sample.generate`, `format.py`, the verifier; `sft.py` uses all of the
above plus `common.py`; `dpo.py` the same; `grpo.py` the same plus `sample.generate` for
group sampling. Nothing in `model.py` changed: every stage trains the M2/M3 `MiniGPT`
through its ordinary forward pass, and the only new tensor operations are losses.

## `verifiers/arithmetic.py`

**Purpose.** Step 15: the answer key and the marker are one file, so they agree by construction.

| function | inputs → outputs | step | decision |
|---|---|---|---|
| `ARITH_TEMPLATE`, `OPS` | `"Question: What is {a} {op} {b}?\nAnswer:"`; `+`, `-`, `times` | 2, 15 | The running example's format. `times` as a word rather than `*` or `×`, matching probe A2's phrasing, so the probe set and the generator share a surface form without the probe set being edited. |
| `_key(a, op, b)` | → the integer answer | 15 | Computed when the problem is written: the key never comes from anywhere else. |
| `split_of(a, op, b)` | → `"train"` / `"heldout"` | 15 | One problem in ten, by a sha256 of the problem text, not of its sample index: stable across seeds, so a held-out problem is held out of every SFT and GRPO draw forever. Every reported accuracy is on problems the model never trained on (tested disjoint). |
| `make_problem`, `generate(n, seed, max_operand, split)` | → list of `{prompt, answer, a, op, b, split}` | 15 | Draws until `n` problems of the requested split are found. Operands to 99 for `+`/`-` (the real path) and to 12 for `times`; `--max-operand 10` on the smoke path, where a 295k-parameter model can at least memorise the training split. |
| `parse_answer(completion)` | → first integer before `<\|eot\|>`, or `None` | 15 | The first integer, so a run-on completion (` 12 and then…`) still scores — and the strict rule is "first", which is what the lenient variant relaxes. No integer scores 0, not "unscored": a response that did not answer is wrong. |
| `verify_exact(answer, completion)` | → 0/1 | 15 | `parse_answer == key`. The real reward. |
| `verify_lenient(answer, completion)` | → 0/1 | 24 | The key appears anywhere as a whole integer. One line different; exploitable by listing numbers — Stage 5's proxy, and the chapter's worked hack scores 1 on it (tested). |
| `VERIFIERS` | name → function | — | `--verifier exact\|lenient` in `grpo.py`. |
| `__main__` | — | — | Infrastructure: print problems, or write a JSONL slice. |

## `posttrain/format.py`

**Purpose.** Steps 2–3: a fixed layout with a stop, and a loss that sees only the response.

| function | inputs → outputs | step | decision |
|---|---|---|---|
| `IGNORE = -100` | — | 3 | The target id `F.cross_entropy` skips by default; every prompt (and pad) position gets it, so the mask is a property of the targets and the loss call is M2's. |
| `render_sft(instruction, input, response)` | → `(prompt_text, response_text)` | 2 | `Instruction: …\nResponse:` with an `Input:` line when the example has one (Alpaca has both kinds). The response is returned with exactly one leading space: M2's `PRETOKEN_RE` starts a chunk at a space, so `encode(prompt) + encode(response) == encode(prompt + response)` holds at the template's edge (tested), and the prompt/response boundary in token space is exact. |
| `encode_example(tok, prompt, response, context)` | → `(ids, spans)` or `None` | 2 | `ids = prompt ids + response ids + [eot]`; `spans = [(start, end)]` covers the response **including the eot** — the stop is the token SFT most needs to teach (chapter step 2). A sequence longer than the context is dropped, never truncated: a truncated response has no stop and would teach the opposite. |
| `masked_targets(ids, spans)` | → `x (T-1,)`, `y (T-1,)` | 3 | `y[t]` is `ids[t+1]` if position `t+1` lies in a response span, else `IGNORE`: position `t` is trained to predict the response token after it, never a prompt token. Accepts several spans so a trajectory's action turns (step 21) are trained and its observation turns are not, with no other change. |
| `collate(examples, pad_id)` | → `X (B, T)`, `Y (B, T)` | 3 | Right-padding with `IGNORE` in `Y`; no attention mask, because the model is causal and a pad on the right cannot influence an earlier position. `pad_id` is the eot id (any id would do — it is never a target). |
| `masked_loss(logits, y)` | → mean cross-entropy over `y != IGNORE` | 3 | Step 3's $\mathcal{L}_{\text{SFT}}$: the mean is over response tokens, so long and short responses weigh each token equally. |

## `posttrain/data_pt.py`

**Purpose.** The three datasets in the chapter's shapes, real and synthetic.

| function | inputs → outputs | step | decision |
|---|---|---|---|
| `ALPACA_URL`, `ULTRAFEEDBACK_URL` | the two fetch URLs | Stage 0 | One parquet each: the whole Alpaca set (24.2 MB) and UltraFeedback's `train_prefs` split (226 MB); nothing else in those repositories is used. |
| `load_alpaca(path)` | → `[{instruction, input, output}]` | 4 | Three columns read; the pre-rendered `text` column is ignored so that the repo's own template (step 2) is the one in the data. |
| `_last_assistant`, `load_ultrafeedback(path)` | → `[{prompt, chosen, rejected, score_chosen, score_rejected}]` | 6 | `chosen` / `rejected` are stored as two-turn message lists; the assistant turn is the response. Scores kept so Stage 0 can print the rater gap. |
| `synth_alpaca(n)` | → templated pairs | 4 (smoke) | Infrastructure: five instruction kinds with short, correct responses in a small vocabulary, so a 64-token-context smoke model can learn the format. Includes an `Input:` kind so the second template branch is exercised. |
| `synth_prefs(n, length_bias=0.6)` | → triples | 6 (smoke) | Chosen answers the prompt; rejected answers a *different* prompt, so the preference is learnable only by reading the prompt. 60% of chosen responses get a filler sentence: a planted length bias that Stage 0 measures (+7.2 tokens, chosen longer in 72.5% of pairs) and that makes the SFT model "prefer" the rejected response by sequence log-probability (shorter) — the chapter's step 6 defect, reproduced on purpose. |
| `arith_sft(n, seed, max_operand)` | → `[{prompt, response, answer}]` | 4 | The cold-start slice: train-split problems rendered with the arithmetic template, response `" {answer}"`. What gives the exam stage a non-zero success rate to start from (chapter steps 4, 16, 19). |

## `posttrain/measure.py`

**Purpose.** The three numbers every stage prints before and after (step 29's "difference between two readings").

| function | inputs → outputs | step | decision |
|---|---|---|---|
| `heldout_loss(model, examples, device)` | → mean masked cross-entropy | 3 | Weighted by response-token count across batches, so the mean is over tokens, not over batches. |
| `greedy_complete(model, tok, prompt, max_new, device)` | → completion text | 2 (M2 §6) | `generate` at temperature 0 with the eot as stop; a prompt that does not fit returns `""` rather than being truncated. |
| `format_compliance(model, tok, prompts, max_new, device)` | → share of completions containing `<\|eot\|>` | 2 | The stop token, measured: the first thing SFT installs (0.000 → 0.933 on the smoke run). |
| `arith_accuracy(model, tok, problems, max_new, device, verifier)` | → share correct under the verifier | 15 | Greedy decoding so the number is deterministic; the verifier defaults to exact. Always run on the held-out split. |

## `posttrain/sft.py`

**Purpose.** Step 4: maximum likelihood on demonstrations — M2's loop with the mask.

| function | inputs → outputs | step | decision |
|---|---|---|---|
| `build_examples(tok, context, alpaca, arith)` | → `[(x, y)]`, prompt texts, dropped count | 2, 4 | Instruction examples through `render_sft`; the arithmetic slice through its own template — two formats in one SFT set, so the model learns both (the probe set uses both). The dropped count is printed: a cold-start slice silently lost to the length filter is the "what merely ran" case in the README. |
| `train_sft(model, train_exs, device, epochs, batch, peak_lr)` | updates the model in place | 4 | M2 §10's recipe verbatim — AdamW (0.9, 0.95), decay 0.1 on matrices and none on gains, warmup + cosine to 10%, clip 1.0 — with `masked_loss` in place of the full-sequence loss. Batches are sequences, not tokens, because examples vary in length and are right-padded. Peak rate one tenth of pretraining's (`common.SFT_LR`, `[ESTIMATE]`): the chapter's step 4 rule. |
| `main()` | BEFORE / AFTER lines, gate, checkpoint | 4, 5, 29 | A 5% held-out split of the SFT examples for the loss; held-out *problems* (a different split, by hash) for arithmetic; the compliance check on held-out prompts. The gate is the loss falling; compliance and arithmetic are reported, because step 5 says what SFT does and does not move and the reader should see both. Saves weights plus lineage (`stage="sft"`, `parent=<base>`), not optimiser state: these runs are not resumed. |

## `posttrain/dpo.py`

**Purpose.** Steps 11–14: the derivation's last line as a loss, with the SFT checkpoint frozen as the reference.

| function | inputs → outputs | step | decision |
|---|---|---|---|
| `sequence_logprob(model, X, Y)` | → `log π(y\|x)` summed over response tokens, response length | 12 | `log_softmax` in fp32, gathered at the targets, masked by `Y != IGNORE`, summed: the sequence log-probability of step 9's Terms (the sum of per-token log-probs), over the response only (step 3's mask). Returns the length too, for the length-normalised variant. |
| `dpo_loss(pi_w, pi_l, ref_w, ref_l, beta, len_w, len_l, length_norm)` | → loss, margin, $\hat r_w$, $\hat r_l$ per pair | 12, 13 | Exactly $-\log\sigma(\beta[\log\frac{\pi(y_w)}{\pi_{\text{ref}}(y_w)} - \log\frac{\pi(y_l)}{\pi_{\text{ref}}(y_l)}])$; the implicit rewards are returned so `pair_stats` can report implicit-reward accuracy. `length_norm` divides each log-ratio by its response length (step 14, the Tülu 3 variant), off by default so the derivation's loss is what runs. `F.logsigmoid` rather than `log(sigmoid(…))` for numerical safety at large margins. |
| `build_pairs(tok, context, prefs)` | → `[((x_w, y_w), (x_l, y_l))]`, dropped | 6, 12 | Both responses rendered against the same prompt with `render_sft`; a pair is dropped if either does not fit or the two responses are identical (no information). |
| `pair_stats(policy, ref, pairs, device, beta)` | → held-out loss, implicit-reward accuracy, policy-prefers-chosen | 12, 14 | Two numbers the README tells the reader to keep apart: `implicit_acc` (margin > 0: what DPO optimises) and `policy_prefers_chosen` (log π(chosen) > log π(rejected): the policy's own ranking, length-confounded — the SFT model scores 0.42 on the smoke pairs because chosen responses are longer). Chosen and rejected are batched together (2B sequences, one forward) so the reference and policy passes are two calls each. |
| `train_dpo(policy, ref, pairs, device, beta, epochs, batch, peak_lr, length_norm)` | updates the policy | 13 | Reference log-probs under `no_grad`; policy's with grad; mean loss; AdamW with no weight decay (the KL term is the regulariser here, and decay toward zero is a second, uncontrolled pull away from the reference); warmup 5%, cosine; clip 1.0. Prints the step-0 loss, which must be ln 2: at step 0 the policy *is* the reference and every log-ratio is zero (chapter step 12; `tests/test_dpo.py`). |
| `main()` | BEFORE / AFTER, tax line, gate | 12, 14, 26 | The reference is a `deepcopy` of the loaded SFT model with gradients off — the "frozen copy in memory" of the system section, 4 bytes/param. The alignment tax (step 26) is printed as the change in held-out arithmetic, a quantity the preference set has nothing to do with: +0.080 on the smoke run. Gate on the policy's own preference, not on implicit-reward accuracy — the latter is the thing being fitted and is near 1.0 on easy pairs regardless of what the policy writes. |

## `posttrain/grpo.py`

**Purpose.** Steps 15–18 as a loop: sample, verify, standardise, clip, penalise drift, update; and the two experiments that use the same loop with one flag changed.

| function | inputs → outputs | step | decision |
|---|---|---|---|
| `sample_group(model, prompt_ids, G, max_new, eot, device, generator, temperature=1.0)` | → `G` completions (token lists) | 16 | M2's `generate` on a batch of `G` copies of the prompt, temperature 1 (the policy's own distribution, so the ratio in step 17 is between the distributions that produced the samples). `generate` stops only when every row has emitted eot and keeps drawing for rows that already have; each completion is cut after its first eot here — the finished-sequence mask M2's loop lacks, added without editing M2. |
| `group_advantages(rewards, norm, eps)` | → `(r - mean) / (std + eps)`, or `r - mean` for `"dr"` | 16, 18 | Population std (`unbiased=False`) so the chapter's 1-0-0-1 group gives ±1 exactly (tested); `eps` guards the all-same case, which then yields zero advantages — and `train_grpo` skips such groups before any forward pass, since they contribute nothing (chapter step 16). |
| `completion_logprobs(model, prompt_ids, comps, pad, device)` | → `logp (G, L)`, `mask (G, L)` | 17 | One padded batch of prompt + completion; logits at positions `T0-1 …` predict the completion tokens; gathered, fp32. Used three times per group: the sampling policy (no grad: `logp_old`), the reference (no grad), the current policy (grad). Checked against the model's log-softmax on the unpadded sequence (tested). |
| `kl_k3(logp_ref, logp_new)` | → `u - 1 - log u` per token, `u = π_ref/π_θ` | 17 | The k3 estimator: non-negative per token (so a single sample never reports a negative divergence) and unbiased for $\mathrm{KL}(\pi_\theta \| \pi_{\text{ref}})$ under the policy's samples — the guided derivation of step 17, verified numerically on the chapter's three-outcome toy (0.093 nats) and its two per-token values (0.010, 0.046) in `tests/test_grpo.py`. |
| `grpo_loss(logp_new, logp_old, logp_ref, adv, mask, beta, eps, norm, fixed_len)` | → `-J`, mean k3 | 17, 18 | Per token: `min(ρA, clip(ρ, 1-ε, 1+ε)A) - β·k3`, the one advantage of each completion spread over its tokens. `"grpo"`: mean over each completion's tokens, then over the group — the original normalisation, which step 18 says biases length. `"dr"`: sum over tokens divided by a fixed constant (Dr. GRPO), with `group_advantages(…, "dr")` dropping the std. Returned as a loss (negated) for descent. |
| `train_grpo(policy, ref, tok, device, args, csv_path)` | → CSV, updated policy | 16–18 | Per step: `prompts_per_step` fresh train-split problems (seeded by step, so no prompt repeats and there is no epoch); per prompt one group, scored by `args.verifier` **and** always by `verify_exact` (so a lenient run logs the proxy and the intent side by side — step 24's two curves come from one CSV); all-same groups counted and skipped; gradients accumulated across the step's groups, one clip, one AdamW step; `μ = 1` gradient step per batch of samples, so the ratio is 1 and the clip inactive — the simplest correct GRPO, with the clip in place for `μ > 1`. Logs `reward, reward_exact, length, all_same_frac, kl, loss, heldout_exact` per step. |
| `main()` | BEFORE / AFTER, gate or measurement line, checkpoint | 16, 19, 24 | Before training, samples `G` completions on 25 held-out prompts to measure the per-completion success $p$ and prints the predicted all-same rate $(1-p)^G + p^G$ — the chapter's step 16 formula as a forecast the log then checks (predicted 0.49, logged 0.53 after SFT+DPO; predicted 0.96, logged 0.94–1.00 from the base). Three endings: a gate (exact verifier: held-out accuracy rose), a measurement (lenient: the two reward columns, length, compliance), or the control line (a base checkpoint with no `stage`: the flat curve is the result). Reference is a frozen `deepcopy` of the starting checkpoint. |

## `explore_posttrain.py`

**Purpose.** Stage 0: see the data as the tokeniser sees it, and the two verifiers on one completion.

| piece | step | decision |
|---|---|---|
| instruction-set block | 2, 4 | Templated token lengths and the context survival rate: how much of Alpaca a 512-token model can be taught from, and which examples are lost (the long ones). |
| preference-set block | 6 | Chosen and rejected lengths, the mean gap and the share of pairs where chosen is longer — step 6's length bias as a number before any training; the rater score gap; one pair printed. |
| generator block | 15, 24 | Three problems with keys and splits; the held-out share; both verifiers applied to the chapter's hack completion so the reader sees `exact=0 lenient=1` before Stage 5 optimises it. |

## `tests/` (M4)

| file | gate | what it asserts |
|---|---|---|
| `test_verifiers.py` | Stage 0 | keys correct and prompts match the template; `7 + 5 → 12`; first-integer parsing, `None` on no integer; exact rejects the hack the lenient verifier accepts, lenient matches whole integers only; the held-out split is stable, disjoint from training, about a tenth. |
| `test_format.py` | Stage 1 | the template edge is a chunk boundary (`encode(p) + encode(r) == encode(p + r)`); the mask covers exactly the response tokens including eot and they predict exactly those tokens; too long is dropped; a two-span (trajectory) mask trains only the action tokens; the masked loss ignores prompt positions and `collate` pads `Y` with `IGNORE`. |
| `test_dpo.py` | Stage 3 | loss is ln 2 when policy equals reference; the chapter's toy ($\beta = 1$, rewards 1.2/0.4/0) recovers the 0.8 margin with $Z$ cancelled, $\beta\log Z = 0.420$ and loss 0.371; the gradient lowers $-\log\pi(y_w)$ and raises $-\log\pi(y_l)$ with weight $0.5\beta$ at step 0; `sequence_logprob` sums response tokens only; length normalisation divides by length. |
| `test_grpo.py` | Stages 4–5 | 1-0-0-1 → ±1 (and ±0.5 under `dr`); k3 ≥ 0 and $\mathbb{E}_\pi[k3] = \mathrm{KL}$ on the three-outcome toy (0.093), with the chapter's 0.010 / 0.046 per-token values; the objective's gradient raises rewarded completions, lowers the others, and vanishes on an all-same group; the clip caps the ratio at 1.2; `sample_group` truncates at the first eot and `completion_logprobs` matches the model's log-softmax; the lenient verifier rewards the hack. |

## Infrastructure, taught nowhere (M4)

`posttrain/common.py` (`pick_device`, `load_checkpoint`, `save_checkpoint`, `lr_at`,
`SFT_LR`), `posttrain/plot.py`, `data_pt.synth_alpaca`, `data_pt.synth_prefs` (the planted
length bias is a teaching device, but the templates are drivers), `arithmetic.__main__`,
`explore_posttrain.main`'s formatting, `run_smoke.sh`'s M4 section. None contains a
mechanism the chapter did not explain.

---

# M4 traced pass: one prompt, from base to post-trained

Real values from the executed smoke run (`./run_smoke.sh m4`: synthetic data, the M3 smoke
base `fit_e`, 295,488 parameters, 512-entry vocabulary, context 64, CPU). The real path
(`s110m`, 4,096-entry vocabulary) differs in every number — and in one shape: the 512-entry
tokeniser never merged digits, so ` 12` is three tokens (` `, `1`, `2`) here and the response
is four tokens with the stop, where the chapter's toy has two. No step differs.

1. **Prompt → ids** (`verifiers.arithmetic.make_problem`, `Tokeniser.encode`). The running
   prompt `Question: What is 7 + 5?⏎Answer:` is a *train*-split problem under the hash
   (`split_of(7, "+", 5) == "train"`); 23 ids: `Q|u|est|ion|:| |W|h|at| is| |7| |+| |5|?|⏎|A|n|sw|er|:`.
2. **Ids → example** (`format.encode_example`). Response ` 12` + eot → ids `[32, 49, 50, 511]`,
   27 ids in all, `spans = [(23, 27)]`.
3. **Example → targets** (`format.masked_targets`). `y` has `IGNORE` at its first 22 positions
   and `[32, 49, 50, 511]` at positions 22–25: the four positions that predict a response
   token, and no other.
4. **Base model → loss** (`MiniGPT.forward`, `format.masked_loss`). Per response token, log
   probability (probability): ` ` −1.37 (0.26), `1` −3.30 (0.04), `2` −11.74 (0.00), eot
   −8.26 (0.00). Masked loss **6.17 nats**. The base model gives the digit `2` after ` 1`
   essentially zero probability and never stops — chapter step 1, in numbers.
5. **SFT** (`sft.train_sft`, 4 epochs over 9,500 examples). The same four tokens: ` ` −0.002
   (0.998), `1` −0.024 (0.976), `2` −1.63 (0.20), eot −0.000 (1.00). Masked loss **0.41**.
   The stop is now certain and the format is learned; the answer's second digit is at 0.20 —
   the model answers *a* number and stops, and is right one time in five on this one
   (chapter steps 4–5). Held-out: compliance 0.000 → 0.933, arithmetic 0.06 → 0.18.
6. **The pair** (`dpo.sequence_logprob`). Chosen ` 12`, rejected ` 13`, under the SFT model:
   sequence log-probabilities −1.655 and −2.185 (lengths 4 and 4). The SFT model already
   prefers the right answer on this prompt by 0.53 nats.
7. **DPO** (`dpo.train_dpo`, 2,622 planted pairs, β = 0.1, one epoch; step-0 loss 0.6931).
   After: the same four tokens ` ` −0.003, `1` −0.020, `2` −1.82 (0.16), eot −0.001; masked
   loss 0.46. The pair's log-probabilities −1.848 / −2.005: the margin on this prompt
   *shrank* from 0.53 to 0.16 nats, and the DPO loss on this pair (policy = DPO, reference =
   SFT) is 0.712 with margin −0.037 — the preference set never mentioned arithmetic, and the
   drift cost it: the alignment tax of chapter step 26, visible on one prompt (held-out
   arithmetic 0.18 → 0.10) while the preference task it was trained on went from 0.42 to
   0.75.
8. **A group** (`grpo.sample_group`, DPO checkpoint, G = 8, temperature 1, seed 0). Completions:
   `  k understy1`, ` 12`, ` 15`, ` 12`, ` 12`, ` 12`, ` 19`, ` 16` (each ending in eot). Rewards
   under `verify_exact(12, ·)`: 0 1 0 1 1 1 0 0. Mean 0.5, population std 0.5: advantages
   −1 +1 −1 +1 +1 +1 −1 −1 (`grpo.group_advantages`) — every token of the four ` 12`
   completions is pushed up, every token of the other four down (chapter step 16).
9. **The update** (`grpo.completion_logprobs`, `grpo.grpo_loss`; 300 steps, 32 prompts × 8
   completions per step, β = 0.04). After: the four tokens ` ` −0.002, `1` −0.009, `2` −1.30
   (0.27), eot −0.001; masked loss **0.33** — the probability of the correct second digit went
   0.20 (SFT) → 0.16 (DPO) → 0.27 (GRPO). Held-out exact-match 0.10 → 0.16; training reward
   0.237 → 0.304 (first versus last 50 steps); all-same groups 0.40 → 0.36; length flat at 3.6.
10. **The drift** (`grpo.kl_k3`, GRPO policy against its DPO reference, on the group's first
    completion `  k understy1`): per-token k3 0.000, 1.452, 0.019, 0.674, 3.174, 0.074 — large
    exactly on the junk tokens the policy has learned to make unlikely (a token the reference
    gave probability $p$ and the policy now gives $q \ll p$ costs $p/q - 1 - \log(p/q)$);
    mean over the group 0.19 nats per token, against the run log's 0.25 at the last step.
    At β = 0.04 that is a penalty of about 0.01 per token: the drift term is a whisper, as
    chapter step 17 said it would be.
11. **The collapse** (`grpo.py --verifier lenient --kl 0`, 400 steps, `--max-new 24`). Lenient
    reward 0.21 → 0.63 (first/last 50 steps); exact reward 0.21 → 0.22; mean length 3.7 →
    24.0 (the budget), the jump happening between steps 50 and 100; k3 estimate 4.7 nats per
    token at the end; compliance 0.000. The policy found the list exploit and the proxy left
    the intent behind — chapter step 24, with the one amendment the run forced: exact-match
    on the first integer did not fall, because a list can begin with the model's best guess.
12. **The control** (`grpo.py --base runs_fw_smoke/ckpt_fit_e.pt`, 100 steps). Sampled success
    from the base $p = 0.005$; predicted all-same rate $(1-p)^8 + p^8 = 0.961$; logged 0.94–1.00;
    grad norm 0.00 at step 1; held-out 0.06 → 0.06; length pinned at the budget. Chapter step
    19's cold-start condition, at the scale where it binds.
13. **The four readings** (`probes/run_probes.py`, rows `fit_e`, `fit_e/sft`, `fit_e/dpo`,
    `fit_e/grpo-exact-kl0.04`). Probe A1 (`7 + 5 - 3`, key 9): the base continues; every
    post-SFT stage answers `12` and stops — a number, in the format, wrong: the generator
    never showed a three-term problem, and the model answered the two-term one it knows.
    Probe F4 (`one word… grass`): SFT `0`, DPO `777`, GRPO `tight and old.` — the format
    family is where this model shows the stages moving it, and none of the moves is toward
    `green`. Read against chapter step 29's table: that is the prediction; this is a
    295k-parameter measurement of it, and the `s110m` report is the one that counts.

---

# M5 additions

## File → chapter step

| File | Purpose | M5 chapter steps |
|---|---|---|
| `bench/trace.py` | the synthetic request trace; step 3's M/M/1 formula and a simulation that checks it on real arrivals | 1 (the fields), 3 (arrivals, the queue), 33 (the shared preamble) |
| `bench/explore_trace.py` | Stage 0: the trace, explored | 1–3 |
| `bench/ceilings.py` | the device's Π, W and t_k; the single-matrix sweep across the ridge | 6, 7 |
| `bench/roofline.py` | a pass's FLOPs, bytes and operations; the prediction; memory budget; decode intensity; B* and P* | 4–10, 13, 14, 17 |
| `serve/forward.py` | one forward pass over rows at different positions; the contiguous cache it was first checked on | 11 (scratch), 12, 13 (the gather), 19, 23 |
| `serve/paged_cache.py` | block allocator, block tables, copy-on-write, rollback, adoption; the four-layout fragmentation replay | 9–13, 21, 27, 33 |
| `serve/scheduler.py` | admission, token budget, preemption by recomputation; the static baseline | 3, 16, 18–21, 33 |
| `serve/engine.py` | the request, its template, its clocks; streaming detokeniser; the serve loop; the receipt | 1–3, 15, 16, 18, 19, 37 |
| `serve/http_server.py` | `POST /v1/completions` with server-sent events | 15 |
| `bench/sweep.py` | decode throughput against batch, the frontier, TTFT against prompt length, explicit against fused attention | 8, 14, 17, 22, 23 |
| `serve/prefix_cache.py` | chained block hashes, lookup, insertion, LRU eviction | 33 |
| `serve/speculative.py` | draft, verify, accept or resample, roll back; step 28's two formulas | 27, 28 |
| `bench/spec_bench.py` | α and c measured, the speedup predicted, then measured | 28 |
| `bench/quant_sweep.py` | round-to-nearest group quantization; loss against bit width; fp16 against fp32 | 24, 25 |
| `serve/constrain.py` | the answer automaton, the compiled token index, the naive check, mass removed | 30–32 |
| `bench/cost.py`, `bench/prices.json` | dollars per million tokens; dated prices | 36 |
| `bench/traced_pass.py` | prints the M5 traced pass below | infrastructure |
| `tests/test_{trace,…,cost}.py` | M5 stage gates (52 tests) | see `tests/` (M5) |

Chapter steps with no code: 26 (smaller models), 29 (multi-token prediction), 34
(disaggregated prefill and decode), 35 (many tenants). The chapter prices them; the build
does not include them.

**Dependency order.** M5 adds two directories on top of the unchanged M2–M4 code:
- `serve/forward.py` uses `model.py` only: the weights, the norms, `apply_rope`.
  - `serve/paged_cache.py` implements forward's cache interface and reuses its `gather_slots`.
  - `serve/scheduler.py` uses the paged cache, plus `serve/prefix_cache.py` when one is given.
  - `serve/engine.py` uses forward, scheduler, M4's `posttrain/format.render_sft` (the template) and M2's `sample.sample_next`.
  - `serve/http_server.py` wraps the engine.
  - `serve/speculative.py` uses forward, the paged cache's `truncate`, and M2's top-k / top-p filters.
  - `serve/constrain.py` uses forward and the paged cache.
- `bench/roofline.py` uses `accounting.py` for N and FLOPs per token.
  - `bench/ceilings.py` uses `roofline.count_kernels` and M2's `cache.KVCache` for the tiny pass that sets t_k.
  - The other `bench/` scripts sit on top of both directories.
- `bench/trace.py` uses M4's synthetic instruction pairs, template and arithmetic generator.

Nothing in `model.py`, `sample.py`, `cache.py` or `tokeniser.py` changed. The server is
built around M2's model, not inside it. That is why every Stage 2–6 gate can compare
against `model.forward` or M2's `generate`.

## `bench/trace.py`

**Purpose.** Steps 1 and 3: a serving system's dataset is a stream of requests, so the
lab generates one with declared distributions and real prompt text, then checks step 3's
queue formula against it.

| function | inputs → outputs | step | decision |
|---|---|---|---|
| `build_preamble(tok, prefix_tokens)` | tokeniser, target length → preamble text | 33 | Whole lines in order until the text reaches the target. It ends in a newline, and the tokeniser never merges across one, so the preamble's tokens are an exact prefix of every prompt that begins with it. That is what makes Stage 6's block hashes match. |
| `_instruction_prompt(tok, rng, target, cap, preamble)` | target and cap in tokens → prompt text | infrastructure (synthetic data) | The shortest natural prompt that reaches the sampled length: a short M4 instruction if that suffices, else a passage request grown one sentence at a time. Real text, so tokens per character are realistic (Stage 0 §6). |
| `make_trace(tok, n, *, rate, seed, context, …)` | → n request dicts sorted by arrival | 1, 3 | Poisson arrivals (exponential gaps), lognormal prompt and output lengths, a 20% arithmetic share, half the instruction requests on the shared preamble. `n_max` is cut so that P + n_max ≤ context: a trace must never ask for more than the model holds. If the preamble cannot fit in a short context, the request is unshared rather than truncated. Deterministic given the seed. |
| `queue_wait_mm1(rho, service_time)` | ρ, S → W_q | 3 | W_q = ρ/(1−ρ)·S; infinite at ρ ≥ 1. |
| `simulate_fcfs(arrivals, services)` | → each request's wait | 3 | Lindley's recursion, W_next = max(0, W + S − gap). It drives the formula's assumption with the trace's own arrival times instead of assuming them. |
| `write_trace`, `read_trace` | JSON lines | infrastructure | |

## `bench/explore_trace.py`

**Purpose.** Stage 0: look at the trace before any model touches it. Seven numbered
sections: size and rate, three raw requests, length distributions, the shared preamble,
fit against the context, tokens per character, and step 3's queue.

| function | inputs → outputs | step | decision |
|---|---|---|---|
| `main` | trace, tokeniser, context, rate → printed report | 1–3 | §4 re-tokenises every shared request and checks the preamble is an exact token prefix (199/199). §7 feeds the trace's real arrivals through `simulate_fcfs` at four loads. The report prints whole blocks of 16 because Stages 3 and 6 work in blocks. |
| `pct`, `hist` | percentiles, a text histogram | infrastructure | |

## `bench/ceilings.py`

**Purpose.** Steps 6–7: measure the three numbers the chapter estimated for the Mac. Every
later prediction is built from them.

| function | inputs → outputs | step | decision |
|---|---|---|---|
| `measure_matmul_flops(device, dtype, sizes)` | → best FLOP/s | 6 (Π) | Square products of 1,024–4,096: an n×n product does 2n³ FLOPs on 3n² numbers, so at these sizes it is compute-bound on any device. Π is the best of three, the most the device can be made to do. |
| `measure_bandwidth(device, dtype, mbytes)` | → bytes/s | 6 (W) | A 256 MiB matrix-vector product, not a copy. It streams the matrix once at 2 FLOPs per element, exactly a decode step's access pattern. A copy reads and writes, and on some devices it runs at a different speed; it is printed as a reference. |
| `measure_launch_overhead(device, n_ops)` | → t_k, floor, sync gap | 7 | t_k is a whole tiny-model decode pass (2 layers, width 32, M2's `model.forward` with `cache.KVCache`) divided by `count_kernels` on it. It is the per-operation cost of the same eager code the served model runs, host share included. The cheapest operation alone (back-to-back additions) understates it: the first container run measured 2.6 µs that way against 6.8 µs effective. |
| `single_matrix_sweep(device, dtype, d, batches)` | → rows of time, intensity, FLOP/s, roofline time, regime | 6 | One 8192 × 8192 matrix (256 MiB, past every cache) times batches from 1 to 4,096. Intensity is batch × 2/b for small batches, so the predicted crossover is B* = I*·b/2. |
| `sweep_gate(rows, ridge, peak, b)` | → (pass, message) | 6 | Two exact checks in place of a curve-shape judgement. Batch B* costs less than B*/4 times batch 1, where a compute-bound operation would cost B* times. The largest batch reaches ≥ 50% of Π. |
| `sync`, `time_fn` | wait for the device; median timing | infrastructure | Every timer waits for the device. Without the wait, an accelerator timer measures only the issue of work. |

## `bench/roofline.py`

**Purpose.** Steps 4–10, 13, 14, 17: the chapter's arithmetic as functions. The same
functions price the chapter's worked numbers (`tests/test_roofline.py` asserts them) and
predict the reader's measurements.

| function | inputs → outputs | step | decision |
|---|---|---|---|
| `model_terms(cfg)` | config → F_lin, F_head, a, N, cache numbers per token | 4, 5, 10 | From `accounting.py`, so M2's closed forms are the single source. |
| `pass_flops(cfg, rows, head_rows)` | rows [(n_new, start)] → FLOPs | 4 | Token j of a row attends over start + j + 1 keys. The head is computed once per row (the sampled position) unless `head_rows` says otherwise. R's prefill: 27,186,954,240. |
| `pass_bytes(cfg, rows, b_w, b_kv, cache_reads)` | → bytes | 5, 13 | Every weight once, plus each row's cache read once. Activations are left out (the ideal floor). `cache_reads=3` prices this build's gather: read, write the copy, read the copy. Stage 5 predicts with 3 and prints the ideal 1 beside it, so step 13's cost is a column. |
| `count_kernels(fn)` | callable → n_k | 7 | Counts top-level PyTorch operations that do work, under the profiler; views and metadata are excluded. Counting every profiler event double-counts copies nested inside composite operations; that is where the chapter's 890 came from (disclosed in step 7). At `s110m`: `model.forward` decode 760; `forward_step` 771 at batch 1 and 787 at every batch from 2. A per-row operation would make this number grow with the batch, and a test forbids it. |
| `predict_pass_time(F, B, ceil, n_k)` | → the three terms, the prediction, the binding term | 6, 7 | max(F/Π, B/W, n_k·t_k) on an accelerator: launches are asynchronous, so issue overlaps work. On a CPU the same cores issue and then work, so the overhead adds: n_k·t_k + max(F/Π, B/W). The bound label gets "+ovh". Without this split, CPU predictions were 40–60% low at small batch. |
| `memory_budget(cfg, usable, workspace, b_w, b_kv, s_req, block)` | → cache bytes, tokens, blocks, requests (exact and paged) | 9, 10, 13 | Usable minus weights minus workspace. On the Mac, Stage 3 replaces the chapter's 16 GB with `torch.mps.recommended_max_memory()`. |
| `decode_intensity(cfg, B, S, b_w, b_kv)` | → FLOP/byte | 17 | I(B,S) = B(F_lin + F_head + aS)/(N b_w + B S m_token). |
| `batch_for_ridge(cfg, S, ridge, b_w, b_kv, weights_only)` | → B* or None | 17 | None when the ceiling I_∞ = (F_lin + F_head + aS)/(S·m_token) is below the ridge: past that point the cache grows with the batch as fast as the work, and no batch reaches the ridge. `weights_only` gives the cache-free estimate the chapter contrasts it with. |
| `crossover_length(cfg, ridge, b_w, b_kv)` | → P* | 8 | The shortest prompt whose lone prefill reaches the ridge: Mac 31 `[ESTIMATE]`, H100 312. |
| `report(cfg, machines, P, S_mid)` | → printed tables | 4–17 | One column per machine: the chapter's Mac estimate, the H100, and the reader's `ceilings.json`. |
| `MAC_ESTIMATE`, `H100`, `H100_KERNELS_FUSED` | constants | 6, 7 | The chapter's numbers, labelled where they are estimates. |
| `load_ceilings`, `_count_decode_kernels` | | infrastructure | |

## `serve/forward.py`

**Purpose.** Step 19's core: one forward pass over rows at different positions, from one
token (decode) to a whole prompt (prefill), on M2's weights. Everything else in `serve/`
calls this.

| function | inputs → outputs | step | decision |
|---|---|---|---|
| `forward_step(model, cache, rows, all_logits)` | [(seq_id, new token ids)] → (B, V) logits at each row's last token, or per-row (n_r, V) | 19 | Host-side bookkeeping first, then one transfer each of slots, ids and positions. Each token gets its own rotary angles, `model.cos[pos]`: M2's single shared offset would give a row another row's position. The attention plan is built once per pass and shared by every layer. The head runs only where a token is sampled. `all_logits` exists for speculative verification (step 27). |
| `_ragged_attention(attn, h, cos, sin, cache, layer, new_slots, plan)` | one layer's attention over the flat (T_k, d) batch | 19, 23 | Writes this pass's keys first, so a prefill row attends to its own new keys. **Selective batching:** the linear layers run once over all T_k tokens. Attention splits in two: decode rows together (padded to the longest, masked past each length), multi-token rows one at a time with a causal mask built once per pass. Grouped-query attention scores the h/g query heads of a group against their shared key head in one product. Keys are never repeated h/g times. |
| `gather_slots(pool, table, scratch, name)` | pool (g, n_slots, d_h), table (B, S) → (g, B, S, d_h) | 13, 11 | One `index_select` along the slot axis. Keeping the key heads outermost makes the copy land in exactly the layout the products read. The copy goes into a scratch buffer kept from pass to pass, step 11's fixed workspace. Of all M5's code, this is what a PagedAttention kernel removes. |
| `ContiguousKVCache` (`length`, `append_slots`, `slot_table`, `gather`, `free`, `n_bytes_reserved`) | the cache interface over one region of `context` slots per sequence | 12 | Step 12's reserve-the-maximum layout, written to the same interface the paged cache implements. Stage 2 checks the forward pass on the simple layout first; Stage 3 then swaps the layout without touching `forward_step`. |
| `check_against_model(model, rows_tokens, decode_steps, join_at)` | → largest logit difference | 19 | A schedule where the first row joins at pass 2, so later passes mix prefill and decode. Every logit is compared with `model.forward` on the row's full sequence. The script runs it in float64, because exactness is about the algebra, not the rounding. |

## `serve/paged_cache.py`

**Purpose.** Steps 9–13: blocks of 16 slots handed out on demand from a free list, found
through per-sequence block tables. Sharing, copy-on-write, rollback and adoption serve the
later levers.

| function | inputs → outputs | step | decision |
|---|---|---|---|
| `BlockAllocator` (`allocate`, `incref`, `decref`, `n_free`) | free list + reference counts | 13 | A deque free list. A block returns to it when its count reaches 0, so a block shared by two sequences, or a sequence and the prefix index, survives either one's release. |
| `PagedKVCache.__init__`, `from_budget(cfg, bytes, block_size)` | → pools of shape (g, n_blocks·b, d_h) per layer | 9–11, 13 | One flat pool of slots per layer and per K/V, with slot = block·b + offset. `from_budget` takes as many blocks as the cache budget holds. |
| `append_slots(seq_id, n)` | → the n new flat slot ids | 13 | A block is taken only at positions with p mod b = 0. If the last block is shared and partly full, it is copied first (copy-on-write). The slot ids go back to `forward_step`, which writes the keys there. |
| `slot_table(seq_ids)` | → (B, S_max) slot ids, lengths | 13 | table[p // b]·b + p % b, built on the host; padding repeats a valid slot and is masked. |
| `gather(layer, table)` | → K, V (g, B, S, d_h) | 13 | Calls `gather_slots`: the build's one extra copy. |
| `blocks_needed`, `can_append` | → blocks an append would take | 13, 21 | Counts a pending copy-on-write, so the scheduler's arithmetic is exact. |
| `truncate(seq_id, new_len)` | roll back | 27 | A length change, plus returning blocks that no longer hold a position. Rejected draft entries are overwritten later, never cleared. |
| `free(seq_id)` | release | 16 | Every block's count drops by one. |
| `fork(src, dst)`, `_copy_on_write(blk)` | share, then copy on first write | 13 | Several samples from one prompt share its blocks. Only the partly filled last block is ever copied. |
| `adopt(seq_id, blocks, n_tokens)` | start on blocks that already hold a prefix | 33 | The prefix cache's hit becomes the start of a block table; each block's count rises by one. |
| `utilisation()` | → slots holding data / slots handed out | 12 | A shared block counts once. |
| `fragmentation_report(requests, pool_slots, context, block_size)` | → the four layouts' utilisation, concurrency, steps, preemptions, refusals | 12, 13, 21 | The same trace and the same memory through full-context, exact-maximum first-fit, paged, and per-token allocation. The last is the bound no layout beats. It counts the refusals with enough total space free, which is external fragmentation as a number. |
| `_simulate(layout, …)` | one layout's step loop | 12, 13, 21 | Paged and per-token admit optimistically and preempt the newest when a block runs out, as step 21 prescribes. |

## `serve/scheduler.py`

**Purpose.** Steps 18–21: who runs this pass, how many of their tokens, and what happens
when memory runs out.

| function | inputs → outputs | step | decision |
|---|---|---|---|
| `Sequence` (`prefilled`, `pending`) | prompt + generated tokens; `n_cached` | 19 | The next pass feeds `tokens[n_cached:]`. A decode row is the case where that is one token. The newest generated token is never in the cache until the next pass feeds it (step 10). |
| `Scheduler.admit()` | → admitted count | 3, 21, 33 | First come, first served, with no overtaking. The head of the queue starts if its prompt's blocks plus one are free. "Free" subtracts the blocks already promised to admitted requests whose prompts are not yet written; without that, admission over-committed under a token budget. With a prefix cache, the lookup comes first, so a hit needs fewer blocks, and evicting unused cached blocks is tried before refusing. |
| `Scheduler._room(seq, n, reserved)` | → can this row grow by n | 21, 33 | `reserved` counts blocks claimed by earlier rows of the same pass. Without it, two rows could each see the last free block, and the pass would fail inside `append_slots`. |
| `Scheduler.schedule_step(token_budget)` | → [(seq, tokens)] for one pass | 19, 20 | Decode rows first, oldest first, one token each. The remaining budget goes to prompt chunks in admission order: c_k = min(budget − n_decode, tokens left). A chunk shrinks to what the free blocks allow. |
| `Scheduler.preempt(seq)` | | 21 | Recomputation: free the blocks, reset `n_cached`, put the request at the head of the queue. Its generated tokens stay in `tokens`, so on readmission it prefills prompt + output and continues exactly where it stopped (a test checks the tokens match). The victim is the newest running request. |
| `Scheduler.finish(seq)` | | 16 | Release at once. |
| `StaticBatcher` (`add`, `finish`, `schedule_step`) | groups of B | 18 | A group starts only when the previous group has fully finished. It computes neither padding nor finished rows, so it is kinder than the static batching the chapter prices. Continuous batching still wins (Stage 4). |
| `has_work` | | infrastructure | |

## `serve/engine.py`

**Purpose.** The loop of Parts 4–5: schedule, forward, sample, stream, stop, release. It
records each request's clocks.

| function | inputs → outputs | step | decision |
|---|---|---|---|
| `Request` | id, prompt, n_max, sampling settings, stop strings, template, arrival | 1 | `template="raw"` for trace prompts, which already carry M4's template. `"instruct"` wraps a bare prompt, as the HTTP default does. `ignore_eos` exists only for benchmarks that need exact lengths. |
| `RequestMetrics` (`ttft`, `tpot`, `e2e`, `gaps`) | timestamps | 1 | TTFT runs from arrival, so it includes queueing. TPOT is (last − first)/(O − 1). `gaps` gives the worst inter-token wait, which the mean hides. |
| `RequestMetrics.receipt()` | → text | 37 | Tokenise, queue, admitted→first token, TPOT, decode loop, end-to-end, from the request's own timestamps. |
| `encode_request(tok, req)` | → ids | 2 | |
| `IncrementalDetokenizer` (`push`, `_release`, `finish`) | token → text safe to send now | 15, 16 | Bytes that end mid-character wait for the token that completes them (a test splits `é` across tokens). Text that could begin a stop string waits until the next token settles it. A stop string ends the request, and its own text is never sent. |
| `Engine.add(req, t_arrival)` | | 2, 3 | Tokenises on arrival and timestamps it. |
| `Engine.step()` | → tokens processed | 19, 33 | One `forward_step` over the scheduler's rows. `n_cached` advances. A sequence whose prompt is now fully cached is inserted into the prefix cache. Rows whose pending tokens are all cached get a sampled token; a prompt chunk that is not the last gets none. |
| `Engine._sample(logits, seqs, idx)` | → one token per ready row | 15 | Rows are grouped by their (temperature, top-p, top-k), and each group is one `sample.sample_next` call. Per-request settings cost one call per distinct setting, not one per row. |
| `Engine._emit(seq, tid, now)` | | 15, 16 | Appends the token, streams its text, then checks the three stop conditions (end-of-text, stop string, n_max) and releases at once. |
| `Engine.run(requests, realtime, max_passes)` | → summary | 19, 3 | Offline (everything arrives at the start) or real time (each request added when the clock reaches its arrival). A guard raises if no pass makes progress while requests wait, rather than spinning. |
| `chapter_example(device)` | | 18, 19 | The chapter's eight requests on four slots, with forced lengths. Pass counts are independent of weights, so a small random model reproduces 400 / 264 and pass 201 / 9 exactly. |
| `per_request_greedy` | the reference | infrastructure | M2's `sample.generate`, one request at a time: the independent oracle for the exactness gate. |
| `summarize`, `text`, `tokens`, `__init__` | | infrastructure | |

## `serve/http_server.py`

**Purpose.** Step 15's last hop: the stream over HTTP.

| function | inputs → outputs | step | decision |
|---|---|---|---|
| `make_handler(et)` | → request handler for `POST /v1/completions` | 15 | With `"stream": true`, server-sent events: one `data: {json}` line per piece of text, then `data: [DONE]`. Otherwise one JSON body at the end. The standard library only, so the lab adds no dependency. The file is named `http_server.py` because a `serve/http.py` would shadow the standard library's `http`, which PyTorch imports. |
| `EngineThread`, `serve`, `main` | | infrastructure | One thread owns the engine; `add` and `step` run under one lock. Handlers block on a per-request queue. |

## `bench/sweep.py`

**Purpose.** Stage 5: the roofline against the clock.

| function | inputs → outputs | step | decision |
|---|---|---|---|
| `throughput_vs_batch(model, ceil, batches, S, passes)` | → rows: n_k, measured, predicted (this build), predicted (ideal), bound, error | 14, 17 | Rows are filled to S − 1 positions with `append_slots` and no computation; time does not depend on the cache's values. Each timed pass ends with the greedy choice copied to the host, the synchronisation a real decode loop pays. n_k is counted on the actual pass. |
| `frontier(rows, tpot_target)` | → knee, operating batch | 22 | The knee is the smallest batch within 5% of the best throughput. The operating batch is the best one whose TPOT meets the target. |
| `ttft_vs_prompt_length(model, ceil, lengths)` | → measured and predicted prefill time per P | 8 | The regime label changes from bandwidth- or overhead-bound to compute-bound past P*, which the reader reads off the table. |
| `compare_attention(device, …)` | → max difference, both times, score-table bytes | 23 | M2's explicit attention against `scaled_dot_product_attention`, causal, at T = S. Where the backend has a fused kernel, the score table is never written to memory. The two must agree within 1e-4. |
| `_time_each`, `write_csv`, `plot` | | infrastructure | |

## `serve/prefix_cache.py`

**Purpose.** Step 33: keep the blocks of shared prompt prefixes and find them by content.

| function | inputs → outputs | step | decision |
|---|---|---|---|
| `block_hash(prev, tokens)` | → 64-bit int | 33 | SHA-256 over the previous block's hash and this block's ids. Chaining makes a block's identity depend on everything before it. Python's `hash()` is not stable across processes, so it is not used. |
| `PrefixCache.lookup(tokens)` | → (blocks, tokens covered) | 33 | The longest indexed run of leading full blocks, capped at (len − 1)//b blocks, so at least one token is left to compute: the pass needs a last position to produce logits from. |
| `PrefixCache.insert(seq_id, prompt_tokens)` | → blocks added | 33 | Only full prompt blocks are indexed. The index holds its own reference, so a cached block outlives the request that wrote it. |
| `PrefixCache.evict_lru(n_needed, protect)` | → blocks freed | 33 | Only blocks no live sequence uses (reference count 1, the index's own) can go, least recently used first. `protect` keeps the blocks a request is about to adopt. |
| `hit_rate`, `_hashes` | | 33 | Hit rate = cached prompt tokens / prompt tokens over admitted requests. |
| `record` | | infrastructure | |

## `serve/speculative.py`

**Purpose.** Steps 27–28: several tokens per target pass, with the target's distribution
unchanged.

| function | inputs → outputs | step | decision |
|---|---|---|---|
| `accept_reject(p, q, x, generator)` | → (kept, token) | 27 | Keep x with probability min(1, p(x)/q(x)); otherwise draw from norm(max(0, p − q)). Probabilities in float64 on the CPU, so rounding does not decide the ratio test. |
| `speculative_step(target, draft, tcache, dcache, sid, tokens, gamma, …)` | → 1 to γ+1 emitted tokens | 27 | The draft catches up and proposes γ tokens. The target verifies the newest token plus all γ drafts in one `forward_step(all_logits=True)`. Acceptance runs left to right; the first rejection is replaced and ends the iteration, and if all are kept a bonus token follows. Both caches are rolled back with `truncate`. At temperature 0 the rule reduces to "keep x iff it is the target's top token". That greedy fast path skips building distributions; it is the same rule, not an approximation. |
| `probs(logits, temperature, top_p, top_k)` | → distributions | 27 | The same filters as `sample.py`, so p is the distribution the target would sample from. |
| `expected_tokens_per_iter(alpha, gamma)` | → E | 28 | (1 − α^{γ+1})/(1 − α), the guided derivation's result; γ + 1 at α = 1. |
| `walltime_factor(alpha, gamma, c)` | → speedup | 28 | E/(γc + 1). |
| `speculative_generate(target, draft, prompt_ids, n_max, …)` | → tokens, stats | 27, 28 | Prefill both models, then repeat the step. Stats include α (Σ min(p, q) per drafted position), passes, and prefill and decode times kept apart, because step 28 prices the decode phase. |
| `new_stats` | | infrastructure | |

## `bench/spec_bench.py`

**Purpose.** Stage 7: measure α and c, predict, measure.

| function | inputs → outputs | step | decision |
|---|---|---|---|
| `pass_times(models, position, reps)` | → median pass time per model | 28 (c) | Target and draft passes alternate within each repetition, so drift in the machine's speed cancels in c. Measured back to back instead, c moved by 10–20% between runs on the container. |
| `main` | | 28 | Fixed-length decodes by default: end-of-text is not a stop, so short answers cannot hide the steady loop step 28 prices. Each prompt runs plain, then speculative with each draft, back to back. Gate: identical tokens, and each speedup within 15% of `walltime_factor`. |
| `plain_generate` | | infrastructure | Greedy decoding on the same `forward_step` and paged cache, so both sides are timed on equal terms. |

## `bench/quant_sweep.py`

**Purpose.** Steps 24–25: what fewer bits do to bytes, time and loss.

| function | inputs → outputs | step | decision |
|---|---|---|---|
| `fake_quantize(w, bits, group, return_q)` | → ŵ (and q, s) | 25 | Symmetric absmax per group of 64 along each row: s = max\|w\|/q_max with q_max = 2^{k−1} − 1, q = round(w/s), ŵ = q·s. The scale is rounded to 16 bits, as a real format stores it, which is why the 2-bit example prints 0.9502. Fake quantization (round, then store in fp32) measures quality without needing low-bit kernels. |
| `quantize_model(model, bits, group)` | → copy with every matrix quantized | 25 | Every 2-D weight, including the tied embedding/head. Norm weights stay full precision, as in real formats. |
| `validation_loss(model, data, …)` | → nats | 25 | Fixed random windows of `val.bin`, the same for every bit width. |
| `sweep(model, data, bits_list, group)` | → table, cliff | 25 | The cliff is the first width whose loss rises by more than 0.1 nats. |
| `time_precision(model, batches, S)` | → fp32 and fp16 pass times | 24 | S is capped at context − 2, so the smoke model's 64 context still runs. |

## `serve/constrain.py`

**Purpose.** Steps 30–32: an answer that always parses, at a measured cost.

| function | inputs → outputs | step | decision |
|---|---|---|---|
| `AnswerDFA` (`step`, `run`) | state, character → state or None | 30 | " -?[0-9]+" as 4 states written out by hand. It is small enough to read whole, and no regex library is needed. |
| `token_text(tok, t)` | → the token's characters | 30 | Bytes read as Latin-1, so the pattern's ASCII characters are unchanged and no token fails to decode. |
| `TokenIndex(tok, dfa)` (`mask`, `advance`) | compiled once: allowed[state], finishing[state], next[state][token] | 31 | The V × states loop runs once, at start-up (0.9 ms at V = 512). Each decode step is then one lookup. End-of-text is allowed only in the accepting state. On the last permitted token, `mask(last=True)` allows only tokens that complete the pattern, so a capped answer still parses. |
| `apply_mask(logits, allowed)` | → masked logits | 30 | Forbidden scores to −∞, so their probability is exactly 0. |
| `naive_mask(tok, dfa, state, last)` | → mask, rebuilt every step | 31 | The baseline the index is measured against: the automaton run on every token at every step. |
| `constrained_answer(model, tok, prompt_ids, n_max, mode, index, stats)` | → tokens; stats: pass time, mask time, mass removed | 30–32 | The mask's time sits between the pass and the token choice, on the critical path. Mass removed is the probability the unconstrained model put on forbidden tokens: step 32's measure of how far the mask overrode the model. |

## `bench/cost.py` and `bench/prices.json`

**Purpose.** Step 36: price a token.

| function | inputs → outputs | step | decision |
|---|---|---|---|
| `dollars_per_million(c_hour, utilisation, tokens_per_s)` | → $ per million tokens | 36 | (C/3600)/(u·throughput)·10⁶. |
| `gpu_seconds_per_request(O, decode_tps, prefill_s)` | → seconds | 36 | (O − 1) decode tokens at the operating batch's rate, plus the request's share of a batched prefill. |
| `step36_table(cfg, c_hour, u, B, S, P, O)` | → the chapter's H100 rows | 36 (with 8, 14, 22) | Built from `roofline.py`, not typed in, so a change to the arithmetic shows up in the price. 403,446 tokens/s, not the 403,419 the chapter first printed: the chapter rounded the prefill share before dividing (corrected). |
| `eight_b_example`, `measured_line` | | 36 | The 8B comparison; the reader's own Stage 5 throughput at an hourly cost he chooses. |
| `prices.json` | | 36 | Every price has its source and the date it was checked (2026-10-26). |

## `tests/` (M5)

| file | gate | what it asserts |
|---|---|---|
| `test_trace.py` (5) | Stage 0 | reproducible from the seed; P + n_max ≤ context at 512 and 64; arrival rate within 5% over 4,000 requests; the preamble is an exact token prefix; the simulated M/M/1 wait within 5% of the formula at ρ = 0.5. |
| `test_ceilings.py` (3) | Stage 1 | measurements positive and mutually consistent; sweep rows count FLOPs and bytes as documented; the sweep gate passes a roofline-shaped curve and fails one that is compute-bound from batch 1 and one that never reaches half of Π. |
| `test_forward.py` (9) | Stage 2 | prefill rows of different lengths and a decode / mixed / chunked / join-and-leave schedule equal `model.forward` within 1e-5 under multi-head, grouped-query and multi-query attention; post-norm; per-row positions matter (one token rotated as if 11 positions later changes its logits by more than 1e-3); context overflow is an error. |
| `test_paged_cache.py` (8) | Stage 3 | paged = contiguous logits (two head layouts); blocks only at p mod 16 = 0, released on free, waste under one block; fork then write triggers exactly one copy-on-write with exact logits; allocator counts; `from_budget`; step 12's 224 / 320 / 224 example refuses 352 with 448 free; the four layouts order as step 12 says. |
| `test_scheduler.py` (6) | Stage 4 | continuous = per-request greedy with chunked prefill and forced preemption; a preempted request resumes with the same tokens; static is exact; the chapter's pass counts; the token budget and admission rule; the detokeniser's split `é` and cross-token stop string. |
| `test_http.py` (1) | Stage 4 | streamed text = non-streamed text, ending in `[DONE]`. |
| `test_roofline.py` (5) | Stage 5 | the chapter's worked numbers in steps 4, 5, 8, 9, 10, 13, 14 and 17 (F = 27,186,954,240; budgets 931 / 926 / 9,047 / 9,000; B*; P* 31 and 312); both composition rules; `count_kernels` constant across batches ≥ 2. |
| `test_prefix_cache.py` (3) | Stage 6 | chained hashes differ when any earlier token differs; lookup leaves one token; outputs identical on and off, under eviction. |
| `test_speculative.py` (4) | Stage 7 | temperature 0 = target greedy (unrelated drafts; the target as its own draft gives α = 1 and > 4.5 tokens per iteration); chi-square on the toy p = (0.6, 0.3, 0.1), q = (0.4, 0.5, 0.1), acceptance 0.80 ± 0.01; the sampled first token follows the target's distribution; formulas give 2.306, 0.77×, 1.90×, 1.67×. |
| `test_quant.py` (3) | Stage 8 | the chapter's eight-weight group at 8/4/3/2 bits, every error ≤ s/2; the outlier (0.031 against 0.0098); only matrices change. |
| `test_constrain.py` (3) | Stage 9 | the automaton accepts exactly the pattern; index = naive check in every state (including `last`); a masked random model always parses, even capped at one token. |
| `test_cost.py` (2) | Stage 10 | step 36 exactly: 480,388; 158.6 µs; 403,446; $0.0033 / $0.0026 / $0.0117 / $0.00029; the 8B example's 13,082 tokens/s and $0.103. |

## Infrastructure, taught nowhere (M5)

43 of the 178 definitions in `bench/` and `serve/` (gate 5): every `main`;
`ceilings.sync`, `time_fn`; `explore_trace.pct`, `hist`; `roofline.load_ceilings`,
`_count_decode_kernels`; `sweep._time_each`, `write_csv`, `plot`;
`spec_bench.plain_generate`; `trace._instruction_prompt`, `write_trace`, `read_trace`;
`traced_pass.build_r`; `Engine.__init__`, `text`, `tokens`; `engine.summarize`,
`per_request_greedy`; `http_server.EngineThread` and its methods, `serve`;
`PrefixCache.record`; the two `has_work`; `speculative.new_stats`; `run_smoke.sh`'s M5
section. None contains a mechanism the chapter did not explain.

---

# M5 traced pass: R, from text to receipt

Real values from `bench/traced_pass.py`, the last step of `./run_smoke.sh m5` (final run, 26 October 2026):
- `s110m` shape (d 640, 16 layers, 10 heads with 10 key-value heads, d_h 64, context 512), random weights;
- the smoke tokeniser (V = 512) and the smoke trace's preamble;
- CPU, one thread, fp32, Stage 1's container ceilings.

On the real path (`--ckpt posttrain/ckpt_grpo.pt`, the 4,096-entry tokeniser), four things
differ: the ids, the preamble's length (and with it, possibly, how many blocks R finds
cached), the logits' width (4,096), and the text. R is still built to exactly 128 tokens,
so every other shape is the same. Weights do not change shapes, positions, slots, block
tables or the cache's behaviour; they change only the text. The pool
is 64 blocks so the block numbers stay readable. To reproduce:

```bash
python bench/traced_pass.py --tokeniser data_fw/tokeniser.json --trace traces/trace_500.jsonl --ceilings ceilings.json   # add --ckpt posttrain/ckpt_grpo.pt for text
```

1. **Text → ids** (`Request`, `encode_request`; steps 1–2). R is the shared preamble plus a
   passage request in M4's template, grown to exactly 128 tokens. It has n_max 64 and
   temperature 0, and is `template="raw"` because the prompt already carries the template.
   The first ids are `[83, 364, 363, 58, …]`; the text ends `…between the⏎Response:`. The
   preamble is 65 tokens: 4 full blocks of 16, plus 1 token spilling into a fifth.
2. **A neighbour fills the prefix cache** (`Engine.step`, `PrefixCache.insert`; step 33). A
   first request from the trace with the same preamble (105 tokens) runs 4 tokens and
   finishes. Its 6 full prompt blocks stay indexed, each held only by the index's reference.
   Free: 58 of 64.
3. **Admission** (`Scheduler.admit`, `PrefixCache.lookup`, `PagedKVCache.adopt`; steps 3,
   21, 33).
   - The queue is empty, so W_q = 0.10 ms (bookkeeping only).
   - The lookup hashes R's leading blocks and finds 4: R's block table starts as `[0, 1, 2, 3]`,
     covering 64 tokens. The fifth block differs, because the preamble's last token shares it
     with R's own text.
   - The admission rule asks for ⌈(128 − 64)/16⌉ + 1 = 5 free blocks. 58 are free. R is
     admitted with `n_cached = 64`.
4. **The prefill pass, outside attention** (`Scheduler.schedule_step`, `forward_step`; steps
   4, 8, 19, 20). One row, `('R', 64 tokens)`, since R is alone and no budget is set.
   - `append_slots` takes 4 blocks at positions 64, 80, 96 and 112: blocks 6, 7, 8 and 9 from
     the free list. Blocks 4 and 5 are still held by the index. The first new slots are
     `[96, 97, …]` = 6·16 + 0, 1, ….
   - The embeddings are x (64, 640). The rotary tables are gathered at positions 64..127,
     cos/sin (64, 32), each token at its own position.
   - The linear layers run once over the 64 rows.
5. **Prefill attention** (`_ragged_attention`, `slot_table`, `gather_slots`; steps 13, 19).
   - R is a multi-token row, so it takes the per-row causal path. Its slot table has shape
     (128,): 64 cached positions, then 64 new ones.
   - Each layer writes the 64 new keys and values, then gathers all 128 into the scratch
     buffer: K, V (10, 1, 128, 64) = (key heads, rows, S, d_h).
   - The causal mask `blocked` is (64, 128): query i sees keys ≤ 64 + i. It is built once and
     used by all 16 layers.
   - The 64 cached positions came from the neighbour's pass and were never recomputed. That
     is the prefix cache's saving: half of R's prefill FLOPs.
6. **First token** (`Engine._sample`, `_emit`; steps 15–16). The head runs on the last
   position only, giving (1, 512) logits. Greedy picks id 58 `':'`. R's block table is now
   `[0, 1, 2, 3, 6, 7, 8, 9]`: 8 blocks, 128 positions, every slot full. The receipt records
   TTFT 167.9 ms and "first token in pass 5" (the neighbour used passes 1–4).
7. **Decode** (`forward_step` decode path; steps 13, 14, 19).
   - 63 passes of one token each.
   - The first decode pass feeds the first token at position 128. That position starts a new
     block, so `append_slots` takes block 10: the "+1" the admission rule held back.
   - The hidden state is (1, 640). The decode table is (1, 129), and the gather gives K
     (10, 1, 129, 64). The decode path's padding mask is trivial with one row.
   - New blocks are taken at positions 128, 144, 160 and 176: physical 10, 11, 12, 13.
8. **Stop and release** (`_emit`, `Scheduler.finish`, `PagedKVCache.free`; step 16).
   - R stops on n_max after 64 tokens. End-of-text is ignored with random weights; with the
     checkpoint, R would usually stop on it earlier.
   - The cache held 191 positions (128 + 63, since the last token is never fed back) in 12
     blocks, with 1 slot spare: the chapter's numbers for R.
   - R's prompt is 8 full blocks. The first 4 were indexed already, and R's own 4 (blocks
     6–9) were indexed when its prefill finished. On release, those 8 stay with the prefix
     cache alongside the neighbour's other 2, 10 indexed in all. R's 4 decode blocks (10–13)
     return to the free list. Free: 54 of 64.
9. **The receipt** (`RequestMetrics.receipt`; step 37):

   ```text
   tokenise (template + tokeniser)       0.050 ms   (128 prompt tokens, 64 from the prefix cache)
   queue W_q                             0.098 ms
   admitted -> first token             167.708 ms   (first token in pass 5)
   per output token (TPOT)              41.997 ms   x 63 more tokens
   decode loop                        2645.784 ms
   end-to-end                         2813.647 ms   (64 tokens, 64 passes, 0 preemptions, stopped by n_max)
   TTFT 167.863 ms; worst gap between tokens 51.035 ms
   ```

10. **The roofline's view of R's two passes** (`count_kernels`, `pass_flops`, `pass_bytes`,
    `predict_pass_time`; steps 4–7, 14).
    - **Prefill.** R's prefill pass (64 tokens at positions 64..127) has F = 13,675,397,120
      and n_k = 772. With that run's ceilings (Π 0.147 TFLOP/s, t_k 5.89 µs, additive on a
      CPU), it is predicted at 97.6 ms and was measured at 168 ms.
      - The gap is a measured fact about this CPU, not about the model. Π is the rate of
        square 4,096 products. The prefill's products have 64 rows, in `nn.Linear`'s
        transposed-weight layout, and this CPU's matrix library runs them at about 0.10
        TFLOP/s (measured with `F.linear` on (64, 640) × (640, 2560)), against a Π of
        0.147–0.167 across runs.
      - The FLOPs alone at that rate take about 140 ms. The rest is overhead and attention's
        unfused small operations.
      - The roofline assumes the peak rate is reachable. Exercise 2 asks for one such point and
        the term that was wrong. This is one.
    - **Decode.** A pass at S = 160 is predicted at 40.1 ms (bandwidth + overhead, n_k 771)
      and measured at a TPOT of 42.0 ms over S = 129..191. The prediction is 4% below the
      measurement, inside Stage 5's 25% band (error relative to the measurement, as Stage 5
      defines it; the prefill's is −42%).
    - **On the Mac.** Expect TTFT and TPOT near step 16's `[ESTIMATE]` (7.4 ms and 6.3 ms,
      overhead-bound), corrected by your Stage 1 numbers.
