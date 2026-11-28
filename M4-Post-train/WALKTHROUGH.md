# minigpt — walkthrough

What every file and function does, which chapter section explains its mechanism, and the
design decision behind it. `README.md` says how to run things; this file says why they
are the way they are. Extended, never replaced, by later modules.

Sections: [M2 — files and functions](#m2--files-and-functions) ·
[M3 additions](#m3-additions) · [M3 traced pass](#m3-traced-pass-one-document-from-shard-to-signed-error) ·
[M4 additions](#m4-additions) · [M4 traced pass](#m4-traced-pass-one-prompt-from-base-to-post-trained).
Chapter references: "§n" is M2's chapter; "step n" is M3's in the M3 sections and M4's in the M4 sections.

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
