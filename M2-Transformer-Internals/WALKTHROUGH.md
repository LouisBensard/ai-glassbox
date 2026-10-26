# minigpt — walkthrough

What every file and function does, which chapter section explains its mechanism, and the
design decision behind it. `README.md` says how to run things; this file says why they
are the way they are. Extended, never replaced, by later modules.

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
| `backward.py` | the backward pass written by hand: every correction computed explicitly, no autograd | §10.4–10.5, and the backward-pass companion doc (`backward-pass.md`) step by step |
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
| `CONFIGS` | smoke / cpu2m / ref20m | §10.2 | 37k / 2.1M / 20.5M parameters; contexts 64 / 256 / 512. |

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

## `backward.py`

**Purpose.** The backward pass of the companion doc as code, so it can be read and
stepped through instead of happening inside `loss.backward()`. PyTorch is used only as
an array library: everything runs under `torch.no_grad()`. Each forward function repeats
`model.py`'s computation and keeps what its backward needs; each backward function is
one step of the backward doc, run last step first, and adds the correction for any
weight it owns to that weight's `.grad`. Comments carry the forward doc's step numbers.

| function | inputs → outputs | doc step | decision |
|---|---|---|---|
| `_add_grad(p, g)` | — | 0.3, 21 | Adds rather than overwrites, as `loss.backward()` does: tied $W_E$ receives the head's correction and the lookup's, and they sum. |
| `linear_forward` / `linear_backward(dy, x, lin)` | $y = xW^{\top}$ → weight correction `dy^T x` summed over every token of every text; input correction `dy W` | 2, 3, 4, 11, 14, 15, 17, 21 | One function for every learned matrix: the doc's "two jobs" of each weight step. `nn.Linear` stores $W$ transposed, hence `x @ W.T` forward and `dy @ W` backward. |
| `rmsnorm_forward` / `rmsnorm_backward(dy, norm, saved)` | saves $u = x/\mathrm{rms}$ and $1/\mathrm{rms}$; returns $\frac{1}{\mathrm{rms}}(du - u\,\overline{du \odot u})$ with $du = dy \odot \gamma$ | 1, 13, 20 | Exact with the $\epsilon$ inside the root. The subtracted term removes the part of the correction that only asks for a longer or shorter row. |
| `attention_forward` / `attention_backward(dy, attn, cos, sin, saved)` | stream → stream; corrections for $\hat X$, `wq`, `wk`, `wv`, `wo` | 2–11 | Saves the rotated $Q$, the head-repeated $K$ and $V$, the shares $A$, and the concatenated head outputs. Softmax backward $A \odot (\bar A - \mathrm{rowsum}(A \odot \bar A))$ gives exactly 0 on masked entries. Grouped-query: a key/value head served $h/g$ query heads, so its corrections are summed over them. Rotary backward is `apply_rope` with `-sin`, a rotation by the opposite angle. |
| `ffn_forward` / `ffn_backward(dF, ffn, saved)` | stream → stream; corrections for $\hat X'$, `w_gate`, `w_up`, `w_down` | 14–17 | silu computed as $G\,\sigma(G)$ so its slope $\sigma(G)(1 + G(1-\sigma(G)))$ reuses the saved $\sigma(G)$. |
| `block_forward` / `block_backward(dx, blk, cos, sin, saved)` | one block, both directions | 1–18 | Pre-norm: each residual add copies its correction to both inputs, so the stream's correction is the skip copy plus what came back through the sub-block. Post-norm (exercise 6) goes back through the normalisation of the sum first. |
| `forward_with_saves(model, idx, targets)` | (B, T) ids → loss and everything the backward pass needs | 0.3–23 | The training path of `MiniGPT.forward` only (no cache). Loss from `log_softmax` so that $P$ is recovered exactly by `exp`. |
| `backward_manual(model, saved)` | — fills every `.grad` | 23 → 0.3 | $\bar Z = (P - Y)/(B \cdot T)$ is the only place the true tokens enter. Blocks in reverse order. The lookup's correction is a scatter-add (`index_add_`): a token appearing twice gets both rows' corrections. |
| `loss_and_grads(model, idx, targets)` | → loss | — | What `train.py` calls in place of `model(x, y)` then `loss.backward()`. |

**Measured** (`tests/test_backward.py`, fp32, CPU): every weight's correction agrees with
autograd in six variants (multi-head, grouped-query, no rotary, no mask, post-norm,
untied) to within $4.6 \times 10^{-7}$ of the largest correction in the same weight, which is
float32 rounding. Replacing the RMSNorm backward with "divide by the rms only" makes the
test fail at 37%, so it does catch a wrong step. Speed on CPU: 10% slower than autograd
on `smoke`, 27% slower on `cpu2m`, with slightly less peak memory (1.53 vs 1.72 GB on
`cpu2m` at 4,096 tokens per step). Not measured on `mps`.

## `train.py`

**Purpose.** §10's recipe table as a loop, every row a flag with the table's default.

| piece | section | decision |
|---|---|---|
| `DEFAULT_LR` by config | §10.2 | 3e-3 / 2e-3 / 1e-3 `[ESTIMATE]`; tuned on the smoke path only. |
| parameter groups: decay on `ndim ≥ 2`, none on `ndim < 2` | §10.3 | Norm gains must not be decayed; PyTorch's default decays everything. |
| `AdamW(betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)` | §10.2 | β₂ = 0.95 reacts faster to gradient-scale shifts. |
| `lr_at(step)` | §10.2, §10.3 | Linear warmup (2% of steps, min 20) then cosine to 10% of peak. |
| batch in tokens: `B = batch_tokens // context` | §10.3 | The published recipes are quoted in tokens. |
| `clip_grad_norm_(…, 1.0)` and the logged `grad_norm` | §10.2 | The run's health signal. |
| device selection: `cuda`, else `mps`, else `cpu`; `--device` overrides | §10.2 | Apple silicon trains on the Metal backend without a flag; the mps path was not executed in-container. |
| `--backward manual` (default) / `autograd` | §10.4–10.5 | `manual` calls `backward.loss_and_grads`, the hand-written backward pass; `autograd` calls `model(x, y)` then `loss.backward()`. Same corrections, same loss curve. `autograd` is faster (see `backward.py` above), so it is the better choice for long runs, and M3 may make it the default. |
| bf16 autocast on CUDA only, and only with `--backward autograd` | §10.2 | fp32 on mps and CPU; RMSNorm accumulates in fp32 either way. The hand-written backward always runs fp32. |
| `evaluate()` and the unigram-entropy gate line | §10.1 | Best-val checkpointing; `gate PASS/FAIL` printed at the end. |
| `--norm post`, `--no-rope`, `--no-causal` | exercise 6 | Set `Config` fields before the model is built; nothing else changes. |
| `assert model.n_params() == params_total(...)` at startup | §2.6 | The accounting is checked on every run, not only in tests. |

## `tests/`

| file | gate | what it asserts |
|---|---|---|
| `test_tokeniser.py` | Stage 1 | §4.3's five merges and 21-token encoding; round-trip identity on ASCII, accented, CJK and separator text; save/load. |
| `test_model.py` | Stage 2 | shapes; init loss ≈ ln V; §2.7's three-token example through the real `Attention` to 1e-3; GQA runs and is smaller; causal mask blocks the future; exercise-6 switches run. |
| `test_accounting.py` | Stage 2 | closed form = `numel` for all configs, GQA and untied; GPT-2 small = 124,439,808; FLOP decomposition sums. |
| `test_sample.py` | Stage 3 | §6.4's table row by row; greedy at T = 0; truncations never empty; penalties; draws respect top-k. |
| `test_cache.py` | Stage 4 / success criterion | cached = uncached logits within 1e-5, MHA and GQA; both `generate` paths agree; byte count = closed form; overflow raises. |
| `test_backward.py` | Stage 5 | `backward.loss_and_grads` = autograd for the loss and every weight's correction, in six model variants; gains moved off 1 and one token repeated so the gain and embedding corrections are really exercised. |

## Infrastructure, taught nowhere

`explore.py`, `prepare.py`, `run_smoke.sh`, `requirements.txt`, `tests/conftest.py`, the
`save`/`load` and `__main__` blocks, and `KVCache.reset`. None contains a mechanism the
chapter did not explain; they are drivers.
