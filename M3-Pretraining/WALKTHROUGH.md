# minigpt — walkthrough

What every file and function does, which chapter section explains its mechanism, and the
design decision behind it. `README.md` says how to run things; this file says why they
are the way they are. Extended, never replaced, by later modules.

Sections: [M2 — files and functions](#m2--files-and-functions) ·
[M3 additions](#m3-additions) · [M3 traced pass](#m3-traced-pass-one-document-from-shard-to-signed-error).
Chapter references: "§n" is M2's chapter; "step n" is M3's.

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
| `main()` | 28 | Infrastructure: one markdown report, checkpoints sorted by size. |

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
