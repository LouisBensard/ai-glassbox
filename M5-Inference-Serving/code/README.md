# minigpt — lab guide

A decoder-only transformer, built in M2 and extended by every technical module after it.
This file is the lab: for each module, stages in dependency order, each with exact
commands, the output that means it worked, and a gate that passes or fails without
opinion. The chapters explain every function; `WALKTHROUGH.md` maps each file and
function to the chapter step that taught it. Nothing here needs the chat that produced it.

| Module | Chapter | Lab section | Status |
|---|---|---|---|
| M2 — Transformer internals | `M2-transformer-internals.md` | [M2 lab](#m2-lab--transformer-internals) | done |
| M3 — Pretraining | `M3-pretraining.md` | [M3 lab](#m3-lab--pretraining) | done (its Stage 3 run is M4's input) |
| M4 — Post-training | `M4-post-training.md` | [M4 lab](#m4-lab--post-training) | done (its GRPO checkpoint is what M5 serves) |
| M5 — Inference serving | `M5-inference-serving.md` | [M5 lab](#m5-lab--inference-serving) | **current: start at M5 Stage 0** |

The M5 lab comes first because it is the one to do now. M4's, M3's and M2's labs follow
unchanged, so the repository still reproduces from scratch.

## Setup

```bash
python3 --version                  # 3.10+ ; executed in-container on 3.12.3 (M2) and 3.13.17 (M3, M4, M5)
python3 -m venv .venv && source .venv/bin/activate   # gives `python` on macOS, which ships python3 only
pip install -r requirements.txt    # torch, numpy, pytest, pyarrow (M3), matplotlib (M3)
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.backends.mps.is_available())"
```

Device selection is automatic everywhere: `cuda`, then `mps` (Apple silicon), then `cpu`;
`--device` overrides. On `cuda`, pretraining uses bf16 autocast (chapter M3 step 25); on
`mps` and `cpu` it runs fp32; the M4 stages run fp32 on every device (their runs are short
and their losses — a log-sigmoid of a difference of log-ratios — are the kind that rounding
hurts). If an operation is ever unsupported on `mps`, run with
`PYTORCH_ENABLE_MPS_FALLBACK=1` (that op falls back to the CPU) or pass `--device cpu`.
The container that executed this lab is CPU-only: the `mps` and `cuda` paths were not
executed here. They differ from the CPU path only in device placement. M5 serves in fp32 on
every device; Stage 8 times fp16 alongside it.

**The fastest check that everything works** — all three modules on synthetic data:

```bash
./run_smoke.sh          # all modules;  ./run_smoke.sh m4  for M4 alone (~45 min on two CPU cores: Stage 5's collapse run is 26 of them)
./run_smoke.sh m5       # M5 alone (~4 min on two CPU cores; needs M4's smoke checkpoint posttrain_smoke/ckpt_grpo.pt)
```

Every code path the real stages use is exercised. The M4 section ends with its test
suite: `24 passed` (M4's 21 plus M3's 3 probe-set tests). The M5 section ends with the
whole repository's suite: `119 passed`.

## File tree

```
tokeniser.py        byte-level BPE, trained from scratch                          M2 §4
model.py            Config, RMSNorm, rotary, Attention, FeedForward, Block,
                    MiniGPT; CONFIGS incl. the M3 ladder s5m…s240m                 M2 §2–7, M3 step 14
accounting.py       parameters and FLOPs per token in closed form                 M2 §2.6, M3 step 8
cache.py            key/value cache                                               M2 §7
sample.py           sampling levers, generate(), CLI                              M2 §6
data.py             TinyStories fetch, synthetic stories, streams, batches        M2 §4, §10
explore.py          M2 Stage 0 exploration                                        —
prepare.py          M2 Stage 1 driver                                             —
train.py            M2's single-run training loop                                 M2 §10
prepare_fineweb.py  M3 Stages 0–1: fetch / synthesise shards; tokenise + stream   M3 steps 1–6
explore_fineweb.py  M3 Stage 0: corpus statistics + MinHash dedup scan            M3 steps 1–4
train_scaled.py     M3 Stages 2, 3, 5: the scaling ladder, resumable runs         M3 steps 14, 19, 25, 26
scaling.py          M3 Stages 4–5: fit, sealed prediction, signed error           M3 steps 7, 8, 14
probes/             M3 Stage 6 / M4 Stage 6: the fixed probe set and its runner   M3 step 28, M4 step 29
extend_context.py   M3 Stage 7: position interpolation + measurements            M3 steps 29–30, 33
verifiers/
  arithmetic.py     M4 Stage 0: task generator, exact + lenient verifiers, split   M4 steps 15, 24
posttrain/
  format.py         M4 Stage 1: chat template, loss mask, collate, masked loss    M4 steps 2–3
  data_pt.py        Alpaca / UltraFeedback loaders; synthetic stand-ins           M4 steps 4, 6
  measure.py        held-out loss, format compliance, arithmetic accuracy        M4 steps 2, 3, 15, 29
  sft.py            M4 Stage 2: supervised fine-tuning                            M4 step 4
  dpo.py            M4 Stage 3: direct preference optimization                    M4 steps 11–14
  grpo.py           M4 Stages 4–6: GRPO, the collapse, the control                M4 steps 15–18, 24
  common.py         device, checkpoint load/save, schedule                       infrastructure
  plot.py           reward curves from the CSVs                                  infrastructure
explore_posttrain.py  M4 Stage 0: data statistics, length bias, verifier demo    M4 steps 2, 6, 15
bench/
  trace.py          M5 Stage 0: the synthetic request trace; M/M/1 and its simulation  M5 steps 1–3, 33
  explore_trace.py  M5 Stage 0: the trace, explored                               M5 steps 1–3
  ceilings.py       M5 Stage 1: peak FLOP/s, bandwidth, per-operation cost; sweep  M5 steps 6–7
  roofline.py       M5 Stages 1, 3, 5: pass FLOPs, bytes, operations; predictions  M5 steps 4–10, 14, 17
  sweep.py          M5 Stage 5: throughput vs batch, frontier, TTFT vs prompt     M5 steps 8, 14, 17, 22, 23
  spec_bench.py     M5 Stage 7: speculative decoding, predicted then measured     M5 step 28
  quant_sweep.py    M5 Stage 8: loss against bit width; fp16 vs fp32               M5 steps 24–25
  cost.py           M5 Stage 10: dollars per million tokens                        M5 step 36
  prices.json       M5 Stage 10: rental and API prices, each dated                 M5 step 36
  traced_pass.py    WALKTHROUGH's M5 traced pass: one request, printed            infrastructure
serve/
  forward.py        M5 Stage 2: one forward pass over rows at different positions  M5 step 19
  paged_cache.py    M5 Stage 3: block allocator, paged cache, fragmentation       M5 steps 9–13
  scheduler.py      M5 Stage 4: admission, token budget, preemption; static baseline  M5 steps 18–21
  engine.py         M5 Stage 4: requests, streaming detokeniser, metrics, the loop  M5 steps 1–3, 15–16, 37
  http_server.py    M5 Stage 4: POST /v1/completions with server-sent events      M5 step 15
  prefix_cache.py   M5 Stage 6: content-hashed block reuse                        M5 step 33
  speculative.py    M5 Stage 7: draft, verify, accept or resample                 M5 steps 27–28
  constrain.py      M5 Stage 9: the answer automaton, compiled token index, masks  M5 steps 30–32
tests/              one file per stage gate                                      —
run_smoke.sh        all labs on synthetic data
```

New in M5: `bench/`, `serve/`, and twelve test files, `tests/test_{trace,ceilings,forward,
paged_cache,scheduler,http,roofline,prefix_cache,speculative,quant,constrain,cost}.py`.
Modified: `run_smoke.sh` (M5 section, `m5` switch), `README.md`, `WALKTHROUGH.md`,
`requirements.txt` (comments only). **No inherited source file changed.** M5 builds the
server around M2's model: `serve/forward.py` reads `model.py`'s weights and its rotary
function `apply_rope` but does not modify them, and the sampler is M2's
`sample.sample_next`. M5 needs no new package.

New in M4: `verifiers/`, `posttrain/`, `explore_posttrain.py`, and
`tests/test_{verifiers,format,dpo,grpo}.py`. Modified: `probes/run_probes.py` (five
lines: a checkpoint that carries a post-training `stage` is labelled `config/stage` in the
report, and checkpoints are listed in the order given on the command line rather than
sorted by path, so Stage 6's four readings appear as base, SFT, DPO, GRPO); `run_smoke.sh` (M4 section,
`m4` switch); `requirements.txt` (comments only). **No other inherited file changed**, and
no M3 file was replaced: `model.py`, `sample.py`, `train_scaled.py`, `tokeniser.py`,
`data.py`, `cache.py`, `accounting.py` are M3's byte for byte. One deliberate non-change:
`sample.generate` keeps drawing for a sequence after its own end-of-text until every row
in the batch has stopped; `posttrain/grpo.py::sample_group` truncates each completion at
its first end-of-text rather than editing M2's function.

---

# M5 lab — Inference serving

**What the lab does.** Builds the server of chapter M5 around the M4 checkpoint and measures
it against the chapter's arithmetic. You look at the request trace (Stage 0), measure your Mac's
three ceilings (1), then build the batched forward pass (2), the paged cache (3), and the
scheduler and engine with streaming over HTTP (4). Stage 5 checks the roofline against the
clock. Stages 6–9 add the four levers: prefix caching, speculative decoding, quantization and
the format mask. Stage 10 prices the result. Nothing trains except one optional fine-tune of the
speculative draft in Stage 7.

**Which checkpoints.** The served model is M4's `posttrain/ckpt_grpo.pt` (`s110m`, the
chapter's R model), with its tokeniser `data_fw/tokeniser.json`. Stage 7's draft is M3's
`runs_fw/ckpt_s5m.pt`, and the same draft after M4's `sft.py`. Stage 8 reads M3's
`data_fw/val.bin`. Stages 1, 3 and 5 time model *shapes* with random weights (`--config s110m`),
so they need no checkpoint. The smoke path uses the M4 smoke checkpoint
`posttrain_smoke/ckpt_grpo.pt` (`fit_e`, context 64, 512-entry vocabulary) and M3's smoke
ladder `fit_b` as the draft.

**Where it runs.** Everything runs on the Mac (curriculum compute: one consumer GPU — the
M4 Pro's GPU through MPS). No rental is needed. To fill in the chapter's H100 column with
measurements rather than published figures, run Stages 1 and 5 unchanged on a rented NVIDIA
box (device selection picks `cuda`); that is optional.

**What was executed here, and what was not.** The container that built this lab is a 2-core
CPU with no GPU. Every stage ran there on the smoke path, and the outputs below are that run's
(`./run_smoke.sh m5`, 26 October 2026; the M5 section takes about 4 minutes). Output blocks
are excerpts of that run's log: lines are left out, never edited. The MPS path
was not executed. It differs only in device placement. The one MPS-specific call is
`torch.mps.recommended_max_memory()` in Stage 3. If an operation is unsupported on your
PyTorch version, run with `PYTORCH_ENABLE_MPS_FALLBACK=1` or `--device cpu`.

**One CPU thread on the smoke path.** `run_smoke.sh` runs Stages 1, 3–9 with
`OMP_NUM_THREADS=1`. With two threads, tiny operations spent more time synchronising
threads than computing: a batch-1 decode pass took 12.9 ms instead of 3.8 ms. That cost
belongs to no term of the model. On the Mac, do not set it: the GPU does the work.

**Chapter numbers versus your numbers.** The chapter's Mac figures are labelled
`[ESTIMATE]`: 4.0 TFLOP/s, 7 µs per kernel and 16 GB usable. Stage 1 replaces the first two,
Stage 3 the third. Where the README says "expect", it gives the chapter's prediction; your
measurement is the answer.

| Stage | Purpose | Gate |
|---|---|---|
| 0 | the request trace, explored | `tests/test_trace.py` (5) |
| 1 | the device's ceilings | bandwidth ≤ 273 GB/s; the single-matrix sweep shows both regimes |
| 2 | the batched forward pass over rows at different positions | logits = `model.forward` within 1e-5 |
| 3 | the paged cache | paged = contiguous logits within 1e-5; paged utilisation ≥ 95% |
| 4 | scheduler, engine, streaming | completes; continuous > static; continuous = per-request greedy |
| 5 | the roofline against the clock | median prediction error ≤ 25% across the batch sweep |
| 6 | prefix caching | identical outputs; lower TTFT; hit rate printed |
| 7 | speculative decoding | identical to greedy; chi-square on the toy; speedup within 15% of prediction |
| 8 | quantization sweep | 8-bit loss within 0.02 nats; the cliff named |
| 9 | the format mask | 100% parse; compiled mask < 5% of a step |
| 10 | the cost model | step 36 reproduced exactly |

---

## M5 Stage 0 — Data: the request trace

**Purpose.** A serving system's dataset is a stream of requests. Generate one with the
distributions of chapter steps 1–3, then look at it before any model touches it.

**Files.** `bench/trace.py`, `bench/explore_trace.py`, `tests/test_trace.py`. Chapter M5
steps 1 (the request's fields), 2 (the template), 3 (arrivals and the queue), 33 (the shared
prefix).

**Data.** Synthetic by design (curriculum: "synthetic request trace"); nothing to fetch.
Prompts are real text in M4's two templates. They are built from M4's synthetic instruction
pairs, M4's arithmetic generator, and a bank of passage sentences that make long prompts. Half
the instruction requests begin with the same preamble (a system line and worked examples, about
64 tokens). The distributions are declared in `trace.py`'s docstring:
- arrivals: Poisson at 4 per second
- prompt length: lognormal, median 96 tokens
- `n_max`: lognormal, median 40, cut so that P + n_max ≤ 512
- a 20% share of arithmetic questions

**Compute.** Seconds on the Mac.

```bash
mkdir -p traces
python bench/trace.py --tokeniser data_fw/tokeniser.json --n 500 --rate 4 --out traces/trace_500.jsonl
python bench/explore_trace.py traces/trace_500.jsonl --tokeniser data_fw/tokeniser.json --context 512 --rate 4
python -m pytest tests/test_trace.py -q
```

**Smoke path (executed in-container)**, with the smoke tokeniser at the real context:

```bash
python bench/trace.py --tokeniser data_fw_smoke/tokeniser.json --n 500 --rate 4 --out serve_smoke/trace_500.jsonl
python bench/explore_trace.py serve_smoke/trace_500.jsonl --tokeniser data_fw_smoke/tokeniser.json --context 512 --rate 4
```

```text
== 1. size
  500 requests, 203,738 bytes on disk, arrivals over 119.1 s
  measured rate 4.199/s against the set 4.000/s: +5.0% (a Poisson process of 500 arrivals typically lands within ±4.5%)
  gap mean 238 ms, coefficient of variation 0.97 (1.00 for Poisson arrivals; bursts are normal, not a bug)
== 2. three raw requests, verbatim
  --- id 4  kind arith  P 25  n_max 8  temperature 0.0  shared False
  'Question: What is 64 + 17?\nAnswer:'
  --- id 1  kind instruct  P 151  n_max 65  temperature 0.8  shared True
  "System: Answer briefly, then stop.\nInstruction: Give the opposite of the word 'up'.\nResponse: down\nInstruction: What is the main idea of the passage?\nInput: Heat from the sun turns surface water into vapour, which rises and cools.\nResponse:"
== 3. distributions (tokens)
  prompt P min   23  p10   24  p50  101  p90  224  max  462  mean  117.2
  n_max    min    4  p10    8  p50   33  p90  107  max  314  mean   47.9
== 4. the shared preamble
  199 of 399 instruction requests (50%) start with a 65-token preamble: 4 whole blocks of 16 (+1 tokens in a partial block)
  preamble tokens are an exact prefix of the request's tokens: 199/199
== 5. fit
  requests with P + n_max > context 512: 0   n_max cut to exactly fill the context: 2
  cache positions at full length (P + n_max - 1): p50 155, p90 295, max 511; blocks of 16: p50 10, max 32, total 5,330
== 6. tokens per character by kind
  arith    0.704 tokens/char  (2,466 tokens over 3,502 chars)
  instruct 0.603 tokens/char  (56,141 tokens over 93,079 chars)
== 7. step 3's queue, driven by this trace's arrivals
    rho  formula W_q/S  simulated W_q/S
   0.50            1.0              1.0
   0.80            4.0              4.4
   0.90            9.0             10.4
   0.95           19.0             16.6
```

**What to notice.** Five things.
1. **Arrivals come in bursts.** The coefficient of variation of the gaps is near 1. That is
   what random arrivals look like, and it is why queues form below full load.
2. **Lengths are skewed.** The p90 prompt is twice the median, and a few `n_max` values
   reach 300. Static batching (Stage 4) pays for the long tail.
3. **The preamble is a token prefix.** Its tokens are an exact prefix of every prompt that
   starts with it (199/199): the preamble ends in a newline, and the tokeniser never merges
   across one. Stage 6 depends on that.
4. **Only whole blocks are shared.** On the smoke tokeniser the preamble is 65 tokens, so 4
   whole blocks are shareable and 1 token is not. On yours, note its length and its whole
   blocks.
5. **The queue explodes near full load.** The simulated wait follows the M/M/1 formula at 0.5,
   is above it at 0.8 and 0.9, and below it at 0.95. Near ρ = 1 the simulated mean converges
   slowly, so expect tens of percent of noise there. The shape — waits exploding as ρ → 1 — is
   step 3's point.

**Gate.** `tests/test_trace.py`: `5 passed`. It checks that the trace:
- is reproducible from its seed;
- fits the context with P + n_max ≤ 512, and at 64;
- has a mean arrival rate within 5% of the set rate over 4,000 requests;
- keeps the shared preamble as an exact token prefix;
- yields a first-come-first-served simulation within 5% of step 3's formula at ρ = 0.5.

---

## M5 Stage 1 — The device's ceilings

**Purpose.** Measure the three numbers the chapter estimated for the Mac: the peak arithmetic
rate Π, the memory bandwidth W, and the per-operation cost t_k. Then watch one matrix
product cross from the bandwidth regime into the compute regime.

**Files.** `bench/ceilings.py`, `bench/roofline.py::count_kernels`, `tests/test_ceilings.py`.
Chapter steps 6 and 7.

**Compute.** About 1–2 minutes on the Mac `[ESTIMATE]`. The sweep's largest product is
4096 × 8192 × 8192 (550 GFLOP).

```bash
python bench/ceilings.py --out ceilings.json          # auto device; on mps, the bandwidth gate uses Apple's 273 GB/s
python -m pytest tests/test_ceilings.py -q
```

How each number is measured:
- **Π** is the best of three square matrix products (1,024–4,096).
- **W** is a 256 MiB matrix-vector product. It must stream the whole matrix and does 2 FLOPs
  per element, which is exactly what a decode step does. A plain copy is printed as a
  reference.
- **t_k** is one decode pass of a 2-layer, 32-wide MiniGPT, divided by the operations
  `count_kernels` finds in it. Its arithmetic and bytes are negligible, so its time is the cost
  of issuing its operations: the eager PyTorch code the served model runs, host share included.
  The cheapest operation (back-to-back additions) and the sync gap are printed too.

**Smoke path (executed in-container, one thread):**

```text
  matmul n= 4096:   908.59 ms    0.151 TFLOP/s
  matrix-vector 8192x8192 (256 MiB): 17.62 ms -> 15.2 GB/s;  copy: 10.6 GB/s (read + write)
  tiny-model decode pass: 693 us for 102 operations -> t_k = 6.79 us per operation
  floor (tiny additions back to back): 2.64 us;  with a wait after each: 3.27 us (sync gap 0.63 us)
Pi = 0.167 TFLOP/s   W = 15.2 GB/s   ridge I* = Pi/W = 11.0 FLOP/byte   t_k = 6.79 us
single-matrix sweep, W is 8192x8192 (256 MiB); bandwidth floor 17.62 ms; predicted crossover batch ~ I* x b / 2 = 22
   batch        ms  intensity  TFLOP/s  roofline ms  regime
       1    18.183        0.5    0.007       17.629  bandwidth
       4    38.717        2.0    0.014       17.642  bandwidth
      16    47.931        8.0    0.045       17.694  bandwidth
      32    61.725       15.9    0.070       25.709  compute
     256   264.954      120.5    0.130      205.671  compute
    4096  3531.939     1024.0    0.156     3290.730  compute
gate 2 (sweep flat below the ridge, rising above it): batch 32 (>= B* = 22) takes 3.4x batch 1 for 32x the work (need < 8x); largest batch reaches 93% of Pi (need >= 50%) -> PASS
```

(A 2-core CPU's ceilings, not a Mac's. Repeated runs in the container gave Π 0.15–0.36
TFLOP/s and W 11–30 GB/s: the shared host's speed drifts. Batch 4–8 costs 2–3× batch 1
because the CPU's matrix library is slow for skinny matrices. That is an implementation cost
the roofline does not model.)

**What "worked" looks like on the Mac.**
- **Bandwidth.** The matrix-vector bandwidth is below 273 GB/s, typically somewhat below.
  The chapter assumed 273.
- **Π and the ridge.** Π is some TFLOP/s; the chapter estimated 4.0. The ridge I* = Π / W is
  the number every later regime call depends on. Write it down and compare it with the
  chapter's 14.7.
- **t_k.** The chapter estimated 7 µs. Your measurement sets the overhead term for every pass.
- **The sweep's two regimes.** The time stays near the bandwidth floor up to roughly batch
  I* × 2 (fp32), then grows in proportion to the batch.

What "merely ran" looks like:
- A bandwidth *above* 273 GB/s means the matrix sat in a cache. Raise `--sweep-d`.
- A sweep that rises from batch 2 means the device's skinny-matrix kernel is the limit, not
  the roofline.

**Gate.**
- gate 1: measured bandwidth ≤ spec. It is automatic on `mps`; on another device pass
  `--spec-gbs`.
- gate 2: the sweep shows both regimes, as two exact checks:
  - batch B* = I* × b / 2 costs less than B*/4 times batch 1;
  - the largest batch reaches ≥ 50% of Π.
- `tests/test_ceilings.py`: `3 passed`.

---

## M5 Stage 2 — The batched forward pass

**Purpose.** One forward pass over rows at different positions — prefill, decode, a prompt
chunk, rows joining and leaving — on the unchanged MiniGPT weights. Every logit must equal
`model.forward` on the row's full sequence.

**Files.** `serve/forward.py` (`forward_step`, `ContiguousKVCache`, `gather_slots`),
`tests/test_forward.py`. Chapter step 19, and step 12 for the contiguous layout used as the
reference cache.

```bash
python serve/forward.py --ckpt posttrain/ckpt_grpo.pt
python -m pytest tests/test_forward.py -q
```

The script runs a schedule over four rows with prompts of 40, 7, 23 and 1 tokens. The first
row joins at pass 2, so later passes mix prefill and decode. It compares every logit with
`model.forward`, then times one 32-row decode pass on your device.

**Smoke path (executed in-container):**

```text
posttrain_smoke/ckpt_grpo.pt: fit_e d=64 L=4 h=4 g=4 context 64; rows with prompt lengths [40, 7, 23, 1]
  pass 0: row 1 prefill positions   0..  6 (multi-token path)  logits (7, 512)  max|diff| 0.00e+00
  pass 0: row 3 prefill positions   0..  0 (single-token path)  logits (1, 512)  max|diff| 2.66e-15
  pass 2: row 0 prefill positions   0.. 39 (multi-token path)  logits (40, 512)  max|diff| 0.00e+00
  pass 6: row 1 decode  positions  12.. 12 (single-token path)  logits (1, 512)  max|diff| 0.00e+00
gate (float64: every logit within 1e-5 of model.forward): max|diff| = 5.33e-15 -> PASS
float32, same schedule: max|diff| = 6.20e-06 (largest |logit| ~11.5; rounding, not a bug)
timed on cpu: one decode pass over 32 rows at ~32 positions: 2.73 ms (11,741 tokens/s); Stage 5 explains this number
```

**Why the check runs in float64.** Exactness is a property of the algebra, not of the
rounding. In float64 the two paths agree to about 1e-14, so any difference above 1e-5 is a
bug. In float32 the difference is rounding, and it grows with depth and with the size of the
logits: 6e-6 on the smoke model, and for a trained `s110m` it can exceed 1e-5 with nothing
wrong. On the real checkpoint, expect a float64 max|diff| around 1e-14 and a float32 one of
order 1e-6 to 1e-5.

**Gate.** `PASS` on the line above, and `tests/test_forward.py`: `9 passed`. The tests cover:
- multi-head, grouped-query and multi-query attention;
- prefill, decode, a mixed pass, and a prompt sent in two chunks;
- a row leaving and another reusing its region;
- the post-norm variant;
- a sensitivity check: rotating one token as if it sat 11 positions later changes its logits
  by more than 1e-3, so the test cannot pass with positions ignored.

---

## M5 Stage 3 — The paged cache

**Purpose.** Replace reserve-the-maximum with blocks handed out on demand. Measure the
difference on the trace, and measure the one extra copy this build pays per pass.

**Files.** `serve/paged_cache.py` (`BlockAllocator`, `PagedKVCache`, `fragmentation_report`),
`bench/roofline.py::memory_budget`, `tests/test_paged_cache.py`. Chapter steps 9–13.

```bash
python serve/paged_cache.py --config s110m --trace traces/trace_500.jsonl
python -m pytest tests/test_paged_cache.py -q
```

The script prints three things:
1. Your Mac's memory budget: the cap from `torch.mps.recommended_max_memory()` replaces the
   chapter's 16 GB `[ESTIMATE]`.
2. The trace replayed through four layouts sharing 8,192 slots.
3. The time of a 64-row decode pass at the `s110m` shape, and of the gathers inside it.

**Smoke path (executed in-container):**

```text
== 1. this device's memory budget (steps 9–10)
  usable 8.00 GB  [--usable-gb 8.0 (a CPU has no GPU cap to read)]
  weights 0.430 GB, workspace 1.0 GB -> cache budget 6.57 GB = 5,012 blocks of 1,310,720 bytes
  R-sized requests (191 positions): exact 419, paged 417, full-context reservation 156
== 2. the trace through four layouts with the same memory (step 12)
  layout         utilisation mean running  peak  steps preempted  refused, space free
  full-context         36.2%         15.3    16   1534         0                    0
  exact-maximum        78.4%         26.8    51    876         0                  742
  paged                96.2%         34.6    64    681       101                    0
  per-token           100.0%         35.6    69    661       129                    0
  paged runs 97.1% as many requests at once as per-token allocation (the bound) and 2.3x as many as M2's layout
  gate (paged utilisation >= 95%; contiguous layouts printed above for comparison): 96.2% -> PASS
== 3. the cost of gathering through the block table (step 13), s110m shape, batch 64, S ~ 160
  decode pass 373.17 ms; the 32 gathers in it 85.07 ms (23% of the pass)
```

**What to notice.** The layouts land where step 12 said they would:
- **M2's layout** holds data in 36% of the slots it reserves, inside the measured 20–38% for
  pre-paging systems.
- **Exact-maximum reservation** is better at 78%, but refused 742 admissions with enough free
  slots in total and no hole large enough: external fragmentation, counted.
- **Paging** wastes under one block per request.
- **Preemptions** appear only in the layouts that admit optimistically (paged and per-token),
  as step 21 says.

On the Mac, the usable line shows your real cap, and the R-sized counts follow from it: the
chapter's 931 / 926 assumed 16 GB.

**The gather's cost.** This build gathers each row's keys into a contiguous buffer, a copy that
a PagedAttention kernel avoids. Stage 5 prices it as three passes over the cache: read, write
the copy, read the copy.

**Gate.**
- `PASS` on the utilisation line.
- `tests/test_paged_cache.py`: `8 passed`. The tests check that:
  - paged logits equal contiguous logits within 1e-5, including rows crossing block edges and
    reusing freed blocks;
  - blocks are allocated only at positions where p mod 16 = 0, and freed;
  - waste stays under one block;
  - a forked sequence that writes into its shared block triggers exactly one copy-on-write,
    with exact logits;
  - the allocator's reference counts behave;
  - `from_budget` sizes the pool;
  - step 12's 224 / 320 / 224 example refuses its 352-slot request with 448 slots free.

---

## M5 Stage 4 — The scheduler, the engine, and streaming

**Purpose.** Requests in, tokens out:
- static batching against continuous batching on the same trace;
- per-request TTFT, TPOT and end-to-end;
- one request's receipt;
- exactness against per-request greedy decoding;
- streaming over HTTP.

**Files.** `serve/scheduler.py` (`Sequence`, `Scheduler`, `StaticBatcher`), `serve/engine.py`
(`Request`, `RequestMetrics`, `encode_request`, `IncrementalDetokenizer`, `Engine`),
`serve/http_server.py`, `tests/test_scheduler.py`, `tests/test_http.py`. Chapter steps 1–3,
15–16, 18–21, 37.

**Compute.** A few minutes on the Mac `[ESTIMATE]`. The exactness check runs `s110m` in
float64 on the CPU, because MPS has no float64. That costs roughly a minute per few requests
`[ESTIMATE]`; `--check-n 16` halves it.

```bash
python serve/engine.py --ckpt posttrain/ckpt_grpo.pt --tokeniser data_fw/tokeniser.json \
    --trace traces/trace_500.jsonl --n 200 --max-batch 64 --token-budget 512 --check-n 32
python serve/engine.py --chapter-example
python -m pytest tests/test_scheduler.py tests/test_http.py -q
# streaming, by hand: one terminal
python serve/http_server.py --ckpt posttrain/ckpt_grpo.pt --tokeniser data_fw/tokeniser.json --port 8000
# another terminal
curl -N localhost:8000/v1/completions -d '{"prompt": "Name a color.", "max_tokens": 16, "stream": true}'
curl -s localhost:8000/v1/completions -d '{"prompt": "Question: What is 7 + 5?\nAnswer:", "template": "raw", "max_tokens": 8}'
```

**Smoke path (executed in-container, context-64 trace):**

```text
== static against continuous batching (steps 18-19), the trace's own sampling settings
  static       155 passes     0.63 s     2,858 tok/s  11.61 tok/pass   TTFT p50    277.6 p90    555.6 ms   TPOT p50   4.24 p90   4.60 ms   done 300/300
  continuous    63 passes     0.49 s     3,705 tok/s  28.97 tok/pass   TTFT p50    235.9 p90    422.0 ms   TPOT p50   8.08 p90   9.34 ms   done 300/300
  host share of the loop (sampling, detokenising, bookkeeping): 0.9% (0.068 ms per pass)
== one request's receipt (step 37): id 63, the longest prompt
  tokenise (template + tokeniser)       0.009 ms   (60 prompt tokens)
  queue W_q                            78.265 ms
  admitted -> first token              10.179 ms   (first token in pass 9)
  per output token (TPOT)               8.333 ms   x 3 more tokens
  end-to-end                          113.984 ms   (4 tokens, 4 passes, 0 preemptions, stopped by n_max)
== exactness (step 19): continuous batching, greedy, against per-request greedy decoding (first 64 requests, float64 on the cpu)
  64 requests, token budget 16, 26 blocks -> 0 preemptions; identical: 64/64
gate: every request completes True; continuous throughput > static True; continuous = per-request greedy True -> PASS
== steps 18-19: eight requests, four slots
  static, B = 4        passes  400   output tokens 604   tokens/pass 1.51   R' first token at pass 201
  continuous, 4 slots  passes  264   output tokens 604   tokens/pass 2.29   R' first token at pass 9
```

**What to notice.**
- **The chapter example reproduces steps 18–19 exactly:** 400 against 264 passes, and R′'s
  first token at pass 201 against pass 9.
- **On the trace, continuous batching wins on throughput and on TTFT, and loses on TPOT**
  (8.1 against 4.2 ms). Its passes carry prompt chunks beside the decodes. That is step 20's
  trade, and `--token-budget` is the dial.
- **This static batcher is kinder than the chapter's.** It computes neither padding nor
  finished rows, so its loss shows up only as fewer tokens per pass and as waiting.
- **The host's share of the loop is about 1%**, as step 15 predicted.
- **The receipt shows where one request's time went.** On the smoke trace, offline, most of
  it is queueing (W_q 78 ms of 114). That is step 3's point in one line.
- **On the real checkpoint, expect text that answers.** The smoke model's text is noise.

`--token-budget` is the step 20 dial. On the smoke path a budget of 64 against 32 decodes
starved prefill, and continuous batching lost to static. Unchunked, it won. Keep the budget
well above the batch size.

**Gate.** The `gate: … -> PASS` line, and `7 passed`:
- continuous batching equals per-request greedy with chunked prefill and with a pool small
  enough to force preemption;
- a preempted request resumes with the same tokens;
- static batching is exact too;
- the step 18–19 pass counts reproduce;
- the token budget and the admission rule hold;
- the streamer holds back a split `é` and a stop string spanning tokens;
- HTTP streamed text equals the non-streamed text, ending in `[DONE]`.

---

## M5 Stage 5 — The roofline against the clock

**Purpose.** Predict decode time per pass from Stage 1's ceilings, counting each pass's FLOPs,
bytes and operations, and measure it across batch sizes. Read the frontier. Find where prefill
turns compute-bound. Compare explicit attention with the fused kernel.

**Files.** `bench/roofline.py` (`pass_flops`, `pass_bytes`, `count_kernels`,
`predict_pass_time`, `memory_budget`, `decode_intensity`, `batch_for_ridge`,
`crossover_length`), `bench/sweep.py` (`throughput_vs_batch`, `frontier`,
`ttft_vs_prompt_length`, `compare_attention`), `tests/test_roofline.py`. Chapter steps 4–8, 14,
17, 22, 23.

**Compute.** About 5 minutes on the Mac `[ESTIMATE]`. The largest batch, 256 rows at about
176 positions, holds 3.7 GB of fp32 cache.

```bash
python bench/roofline.py --ceilings ceilings.json            # the chapter's tables, with a column for your Mac
python bench/sweep.py --config s110m --ceilings ceilings.json --out-dir sweep_out
python -m pytest tests/test_roofline.py -q
```

**How the prediction is built.**
- **The three terms.** `predict_pass_time` is max(F / Π, B / W, n_k t_k) plus the sync gap,
  where n_k is counted on the actual pass. On a CPU the overhead *adds* to the larger of the
  other two: the same cores issue each operation and then do its work, so nothing overlaps
  (step 7's Terms).
- **Two byte counts.** "Ideal" reads the cache once. "This build" reads it three times,
  because the gather reads the cache, writes the copy, and attention reads the copy. The gate
  uses this build's count.
- **What stays out.** Activations are left out, as in step 5. Their traffic in unfused eager
  code is the main gap left at large batch.

**Smoke path (executed in-container, `s5m` shape, one thread):**

```text
== decode throughput against batch (S ~ 160; steps 14, 17)
     B   n_k measured ms   tokens/s predicted ms     bound   error   ideal ms (cache read once)
     1   396        4.04        248         4.54 overhead+ovh    +12%       4.27 overhead+ovh
     4   404        6.33        632         5.82 bandwidth+ovh     -8%       4.73 overhead+ovh
    16   404       13.81      1,159        10.70 bandwidth+ovh    -23%       6.36 bandwidth+ovh
    64   404       37.29      1,716        30.22 bandwidth+ovh    -19%      12.87 bandwidth+ovh
   256   404      173.93      1,472       108.29 bandwidth+ovh    -38%      38.89 bandwidth+ovh
== the frontier (step 22): best 1,716 tokens/s; knee at batch 64 (TPOT 37.3 ms); operating batch under TPOT 50 ms: 64
== explicit against fused attention (step 23)
  T = S = 512: max|diff| 7.2e-07 (agree within 1e-4); explicit 4.535 ms, fused 2.200 ms; score table 6.00 MiB per layer
gate (median |predicted - measured| / measured <= 25% across the batch sweep): 19.0% -> PASS
points off by more than 20% (exercise 2 explains each): B=16 (-23%, predicted bandwidth+ovh-bound), B=32 (-35%, predicted bandwidth+ovh-bound), B=128 (-30%, predicted bandwidth+ovh-bound), B=256 (-38%, predicted bandwidth+ovh-bound)
```

**Read this result as borderline.** Across five container runs the median error was 15.9%,
19.0%, 19.4%, 25.0% and 29.7%. The host's speed drifts between Stage 1's measurement and the
sweep.

**What to notice on the Mac.**
- **`roofline.py` reproduces the chapter's numbers.** Its estimate column reproduces every
  worked number in Parts 2–5 (`tests/test_roofline.py` asserts them). Your measured column
  replaces Π, W and t_k, and with them the chapter's B* (214) and P* (31).
- **The sweep shows step 22's frontier.** Throughput rises in proportion to B while the pass
  is overhead-bound, then flattens. The knee is where it stops paying.
- **The gather's cost is large.** "Ideal ms" against "predicted ms" is step 13's cost in
  numbers. At batch 256, the gather alone moves about twice the bytes a PagedAttention kernel
  would.
- **Attention.** Explicit and fused attention agree within 1e-4. On MPS the fused kernel is
  faster, by an amount nobody publishes.

**Gate.**
- The median error is ≤ 25%. This is part 1 of the module's success criterion.
- Every point over 20% is listed, and exercise 2 explains them.
- `tests/test_roofline.py`: `5 passed`. It reproduces steps 4, 5, 8, 9, 10, 13, 14 and 17,
  including F = 27,186,954,240 and the cache budgets of 931, 926, 9,047 and 9,000. It also
  checks that `count_kernels` gives the same count at every batch size from 2 up, and that the
  composition rule holds on GPU and on CPU.

---

## M5 Stage 6 — Prefix caching

**Purpose.** Keep the cache blocks of shared prompt prefixes and reuse them by content. Check
three things: outputs are unchanged, TTFT falls, and the hit rate is printed.

**Files.** `serve/prefix_cache.py` (`block_hash`, `PrefixCache`), the scheduler's admission
(`Scheduler.admit`, `_room`), the engine's insertion (`Engine.step`),
`tests/test_prefix_cache.py`. Chapter step 33.

```bash
python serve/prefix_cache.py --ckpt posttrain/ckpt_grpo.pt --tokeniser data_fw/tokeniser.json \
    --trace traces/trace_500.jsonl --n 300 --max-batch 32 --token-budget 256 --check-n 16
python -m pytest tests/test_prefix_cache.py -q
```

**Smoke path (executed in-container, context-64 trace, budget 64):**

```text
  off   206 passes    0.91 s  TTFT p50   426.7 ms  shared-prefix requests TTFT p50   401.8 ms
  on    103 passes    0.57 s  TTFT p50   311.3 ms  shared-prefix requests TTFT p50   298.2 ms   hit rate 58.9% of prompt tokens (6,624 of 11,237); evictions 0
== exactness: greedy outputs with the cache on and off, first 64 requests, float64 on the cpu, a pool small enough that cached blocks are evicted
  identical: 64/64; 35 blocks; hit rate 28.4%; evictions 44; preemptions 0
gate: outputs identical True; shared-prefix TTFT lower with the cache (298.2 < 401.8 ms) True; hit rate printed -> PASS
```

**What to notice.**
- **Fewer passes.** The cache halves the passes: under a token budget, prompts that skip their
  cached blocks leave room for other prompts' chunks.
- **Why the smoke hit rate is so high.** 58.9% is far above the 25% of requests that carry the
  preamble. The smoke tokeniser's 16-token blocks cover only "Instruction: Write one s…", a
  template opening many requests share. On the 4,096-entry tokeniser, expect hits mainly on
  the preamble's whole blocks.
- **Hits on R itself.** Step 33's R-sized example predicts little TTFT gain for a lone request
  on the Mac (overhead-bound), and a large gain under load.

**Gate.** The `gate: … -> PASS` line, and `tests/test_prefix_cache.py`: `3 passed`. They check
that:
- the chained hashes differ whenever any earlier token differs;
- `lookup` always leaves one token to compute;
- outputs are identical with the cache on and off, including under eviction.

---

## M5 Stage 7 — Speculative decoding

**Purpose.** Measure α (the acceptance rate) and c (draft pass time over target pass time) on
the Mac, predict the speedup with step 28's formula, then measure it. Do this twice: once with
the base draft, once with the draft fine-tuned on the target's instruction data.

**Files.** `serve/speculative.py` (`accept_reject`, `speculative_step`,
`speculative_generate`, `expected_tokens_per_iter`, `walltime_factor`), `bench/spec_bench.py`,
`serve/paged_cache.py::PagedKVCache.truncate`, `tests/test_speculative.py`. Chapter steps
27–28.

**Compute.** The draft's fine-tune is M4's `sft.py` on `s5m`: about 5–15 minutes on the Mac
`[ESTIMATE]` (M4 Stage 2's 20–60 min for `s110m`, scaled by size). The benchmark takes a few
minutes.

```bash
python posttrain/sft.py --base runs_fw/ckpt_s5m.pt --tokeniser data_fw/tokeniser.json \
    --alpaca data_pt/alpaca.parquet --arith 5000 --epochs 3 --batch 32 --out posttrain/ckpt_s5m_sft.pt
python bench/spec_bench.py --target posttrain/ckpt_grpo.pt --tokeniser data_fw/tokeniser.json \
    --draft base=runs_fw/ckpt_s5m.pt --draft sft=posttrain/ckpt_s5m_sft.pt --trace traces/trace_500.jsonl --n 40 --n-max 64
python -m pytest tests/test_speculative.py -q
```

How the benchmark measures:
- **Fixed-length answers.** Every prompt decodes exactly `--n-max` tokens: end-of-text does not
  stop it unless you pass `--stop-at-eot`. Short answers would hide the steady decode loop
  that step 28 prices.
- **Decode phase only.** Times cover the part after the first token.
- **Alternating measurements.** Draft and target passes alternate when c is measured, so drift
  in machine speed cancels in the ratio.

**Smoke path (executed in-container; target `fit_e`, 4 layers; draft `fit_b`, 2 layers, as
pretrained and after M4's smoke SFT):**

```text
plain greedy, decode phase: 459 tokens in 0.58 s = 1.27 ms per token; one target pass 1.26 ms
  draft  config   layers      c  alpha tok/iter  formula predicted measured  error  identical
  base   fit_b         2  0.589  0.020    1.020    1.020     0.30x    0.33x    +8%  17/17
  sft    fit_b         2  0.563  0.955    4.188    4.566     1.40x    1.29x    -8%  17/17
gate (greedy speculative = plain greedy for every prompt; each measured speedup within 15% of walltime_factor(alpha, gamma, c)) -> PASS
```

**What to notice.**
- **The draft costs half a target pass.** c ≈ 0.56 with half the layers, as step 28 said for
  an overhead-bound machine. The draft's parameter count does not set its cost.
- **Fine-tuning raised α.** It went from 0.02 to 0.96. On smoke, the SFT draft and the target
  were both trained on the same synthetic instruction data, and after the answer they repeat
  the same text.
- **Measured tokens per iteration fall below the formula** (4.19 against 4.57), because
  acceptances cluster: step 28's independence assumption, measured.
- **The SFT draft runs consistently a little slower than predicted.** Across runs it ranged
  from −8% to −14%. Clustering accounts for part of the gap. The rest is that a 5-position
  verification pass costs about 1.2× a 1-token pass, where the formula assumes 1×.
- **On the Mac, expect the chapter's prediction.** With the `s5m` base draft, c ≈ 0.5 and
  speculation is a slowdown unless α is far above 0.6. The fine-tuned draft is the case to
  watch.

**Gate.** The `gate: … -> PASS` line, and `tests/test_speculative.py`: `4 passed`. They check:
- temperature-0 output equals target greedy for unrelated drafts and for the target as its own
  draft (α = 1, more than 4.5 tokens per iteration);
- a chi-square test on the chapter's toy (p = (0.6, 0.3, 0.1), q = (0.4, 0.5, 0.1), 30,000
  draws), with acceptance 0.80 ± 0.01;
- an end-to-end sampled check of the first speculative token against the target's
  distribution;
- the formulas give 2.306, 0.77×, 1.90× and 1.67×.

---

## M5 Stage 8 — The quantization sweep

**Purpose.** Round every weight matrix to 8, 6, 5, 4, 3 and 2 bits in groups of 64. Measure
validation loss, name the cliff, and time fp16 against fp32 on the Mac.

**Files.** `bench/quant_sweep.py` (`fake_quantize`, `quantize_model`, `validation_loss`,
`sweep`, `time_precision`), `tests/test_quant.py`. Chapter steps 24–25.

**Compute.** A few minutes on the Mac `[ESTIMATE]`: seven evaluations of 20 batches × 8 × 512
tokens.

```bash
python bench/quant_sweep.py --ckpt posttrain/ckpt_grpo.pt --data data_fw --time-fp16
python -m pytest tests/test_quant.py -q
```

**Smoke path (executed in-container):**

```text
== step 25's group, through fake_quantize
  8 bits: s = 0.0075  q = [16, -7, 41, -36, 3, 12, -19, 127]  RMS error 0.0019
  4 bits: s = 0.1357  q = [1, 0, 2, -2, 0, 1, -1, 7]  RMS error 0.0290
  2 bits: s = 0.9502  q = [0, 0, 0, 0, 0, 0, 0, 1]  RMS error 0.1636
== validation loss against bit width (round-to-nearest, groups of 64)
  bits bits/weight       MB     loss     rise
  fp32      32.000     1.18   1.8980  +0.0000
     8       8.250     0.30   1.8972  -0.0008
     6       6.250     0.23   1.9021  +0.0041
     5       5.250     0.19   1.9104  +0.0124
     4       4.250     0.16   1.9563  +0.0583
     3       3.250     0.12   2.1205  +0.2225
     2       2.250     0.08   5.8218  +3.9238
  the cliff (first bit width whose loss rises by more than 0.1 nats): 3 bits
== one decode pass in fp32 and fp16 (step 24), S = 62
  batch   1: fp32     1.22 ms   fp16     1.82 ms   fp16/fp32 1.49
gate (8-bit loss within 0.02 nats of fp32: -0.0008; table printed, cliff named) -> PASS
```

**What to notice.**
- **The group example is step 25's table.** The 2-bit scale prints 0.9502 rather than 0.9500
  because the scale is stored in 16 bits, as a real format stores it.
- **The curve has step 25's shape.** It is nearly flat to 5 bits, visible at 4, and a cliff
  below. Small models cross it early, and the smoke model's cliff is at 3 bits. Write down your
  `s110m`'s.
- **fp16 on the Mac.** It is slower on the container's CPU, which emulates it. The Mac's ratio
  is the number Apple does not publish (step 24).

**Gate.** The `gate: … -> PASS` line, and `tests/test_quant.py`: `3 passed`. They check:
- the chapter's eight-weight group at 8, 4, 3 and 2 bits, with every error at most s/2;
- the outlier's effect (0.031 against 0.0098);
- that only matrices change.

---

## M5 Stage 9 — The format mask

**Purpose.** Compile the answer pattern into a per-state token index. Decode held-out
arithmetic with no mask, with the index, and with a naive per-step check. Compare accuracy,
format compliance, the probability mass removed, and the mask's cost per step.

**Files.** `serve/constrain.py` (`AnswerDFA`, `TokenIndex`, `apply_mask`, `naive_mask`,
`constrained_answer`), `tests/test_constrain.py`. Chapter steps 30–32.

```bash
python serve/constrain.py --ckpt posttrain/ckpt_grpo.pt --tokeniser data_fw/tokeniser.json --bench
python -m pytest tests/test_constrain.py -q
```

**Smoke path (executed in-container, operands ≤ 10):**

```text
posttrain_smoke/ckpt_grpo.pt (fit_e) on cpu; vocabulary 512; index compiled in 0.9 ms: 4 states x 512 tokens; allowed tokens per state (start, space, minus, digits) = [2, 11, 10, 11]
  mask   accuracy  parses  pass ms  mask ms mask/step  mass removed: mean    max
  none      0.160  100.0%    1.353    0.011     0.82%                   -      -
  index     0.160  100.0%    1.435    0.026     1.76%               0.025  0.414
  naive     0.160  100.0%    1.354    0.267    16.49%               0.025  0.414
gate (every masked answer parses: index 100%, naive 100%; compiled mask 0.94% of the step (< 5%), naive 15.8%) -> PASS
```

**What to notice.**
- **The cost of each mask.** The compiled index costs under 1% of a step. The naive check costs
  16% even on a 512-token vocabulary. On your 4,096-token vocabulary, expect it near step 31's
  "a few milliseconds", a large fraction of the Mac's pass.
- **Accuracy is unchanged.** The GRPO model already answers in the format (100% without a
  mask), so the mask removes little mass (mean 0.025). That is step 32's prediction for a
  model trained to answer immediately.
- **Allowed tokens per state.** On your tokeniser the start state's count is the number of
  space-prefixed number tokens; the chapter estimated a few dozen to a few hundred.

**Gate.** The `gate: … -> PASS` line, and `tests/test_constrain.py`: `3 passed`. They check:
- the automaton accepts exactly the pattern;
- the compiled index equals the naive check in every state, including the last-token variant;
- a masked random model always parses, even capped at one token.

---

## M5 Stage 10 — The cost model

**Purpose.** Price R's model per million tokens with step 36's formula: rebuild the chapter's
H100 rows from the roofline, then price your own measured throughput.

**Files.** `bench/cost.py`, `bench/prices.json` (each price dated), `tests/test_cost.py`.
Chapter step 36.

```bash
python bench/cost.py --sweep-csv sweep_out/throughput_vs_batch.csv --c-hour <your device's cost per hour>
python -m pytest tests/test_cost.py -q
```

**Executed in-container:**

```text
R's model (s110m) on one H100 at $2.90/h (DeepInfra pricing page, checked 2026-10-26), utilisation 60%, batch 512, S = 160 (step 36)
  decode share 131.1 us + prefill share 27.5 us = 158.6 us per request -> 403,446 output tokens/s
  roofline floor, no overhead (decode only)             511,169 tok/s   $0.00263 per million
  graph-captured, fused (prefill included)              403,446 tok/s   $0.00333 per million
  PyTorch eager, 4.45 ms per pass (decode only)         115,056 tok/s   $0.01167 per million
  input tokens (batched prefill)                      4,656,351 tok/s   $0.00029 per million
8B in bf16, context 1,000, batch 128: 9.8 ms per pass, 13,082 tok/s -> $0.103 per million output tokens; a published 8B price: $0.04 (checked 2026-10-26)
```

A Mac has no rental price. What an hour of your laptop costs (its price spread over its life,
plus power) is your number to choose. M12 reconstructs such costs properly. Prices change:
re-check `prices.json` before quoting it.

**Gate.** `tests/test_cost.py`: `2 passed`. It reproduces step 36 exactly: 480,388 decode
tokens/s, 158.6 µs per request, 403,446 tokens/s, $0.0033, $0.0026, $0.0117, $0.00029, and the
8B example's 13,082 tokens/s and $0.103.

---

## M5 traced pass

`WALKTHROUGH.md` ends with R — the chapter's running request — followed through every
file: ids, block table, slots, gather shapes, the receipt, and the roofline's prediction
of its two passes against the clock. To reproduce it on your machine (shapes and blocks are
the same; times are yours):

```bash
python bench/traced_pass.py --tokeniser data_fw/tokeniser.json --trace traces/trace_500.jsonl --ceilings ceilings.json
python bench/traced_pass.py --tokeniser data_fw/tokeniser.json --trace traces/trace_500.jsonl --ckpt posttrain/ckpt_grpo.pt   # with text
```

## M5 success criterion

All three must hold:
1. **Stage 5's roofline, calibrated by Stage 1, predicts the measured decode throughput across
   the batch sweep with median error ≤ 25%** — on your Mac (`bench/sweep.py`'s gate line).
2. **Continuous batching on the paged cache produces exactly the tokens per-request greedy
   decoding produces.** This is Stage 4's exactness line, and `tests/test_scheduler.py`
   checks it with chunked prefill and forced preemption.
3. **`python -m pytest tests -q` passes in full** (in-container: `119 passed`).

Criteria 2 and 3 were met in-container. Criterion 1 was met in the recorded container run
(19.0%), at a threshold this CPU sometimes misses. On the Mac it has not been measured: bring
the sweep's output back.

## M5 exercise hooks

| exercise | what to run | what to bring back |
|---|---|---|
| 1 (decode compute-bound batch) | `python bench/roofline.py --ceilings ceilings.json` | your measured ridge, and B* at S = 160 |
| 2 (serve and measure) | Stage 4 with `--max-batch` doubled; Stage 5; Stage 6 | throughput at double the batch against your prediction; your P* against 31; the TTFT drop; one point off by > 20% and the term that was wrong |
| 3 (speculative decoding) | Stage 7 | α and c for both drafts, the predicted and measured speedups |
| 4 (self-hosting cost) | `python bench/cost.py --utilisation 0.4` and `0.85` | dollars per million at both, against `prices.json` |

---

# M4 lab — Post-training

**What the lab does.** Takes the M3 checkpoint and runs it through the chapter's pipeline:
look at the data (Stage 0), check the template and mask (1), supervised fine-tuning (2),
direct preference optimization (3), GRPO against the exact-match arithmetic verifier (4),
the same GRPO with a lenient verifier and no KL penalty — the documented collapse (5), and
the control (GRPO from the pretrained base, which does not move) plus the probe set read
after every stage (6). Three checkpoints past the base come out: `ckpt_sft.pt`,
`ckpt_dpo.pt`, `ckpt_grpo.pt`.

**Which checkpoint.** Every stage takes `--base <ckpt>`. Use `runs_fw/ckpt_s110m.pt` once
M3 Stage 3 has produced it; until then, any ladder checkpoint works (`ckpt_s45m.pt`,
`ckpt_s15m.pt` — the smaller, the faster and the weaker), and the smoke path uses the M3
smoke ladder's `runs_fw_smoke/ckpt_fit_e.pt`. The tokeniser must be the one the checkpoint
was trained with (`data_fw/tokeniser.json`; `data_fw_smoke/tokeniser.json` for smoke).

**Where it runs.** Everything on the Mac. `s110m` fits comfortably: the policy with AdamW
state (16 bytes/param, 1.7 GB), the frozen reference (0.4 GB) and activations for a batch
of 32 sequences at 512 tokens. Times on the M4 Pro's MPS, at an estimated 2–6 TFLOP/s
`[ESTIMATE]` (M2's range for this machine; M5 Stage 1 measures it): SFT 20–60 min, DPO 40–120 min (four forward passes per pair, two with
backward, on long UltraFeedback responses), GRPO 30–90 min for 600 steps (short
completions: an answer and a stop), Stage 5 similar, the control 10 min. The rental is
optional; one line per stage below.

**The compute, worked out** (`s110m`, `accounting.py`: 707,788,800 training FLOPs per token,
235,929,600 forward; chapter steps 4 and 20):

| stage | tokens / passes | FLOPs `[ESTIMATE]` | share of the 2B-token pretraining ($1.4\times10^{18}$) |
|---|---|---:|---:|
| SFT | ~3.3M response+prompt tokens × 3 epochs ≈ 10M | $7\times10^{15}$ | 0.5% |
| DPO | 20k pairs × (2 fwd+bwd + 2 fwd) × ~400 tokens | $1.5\times10^{16}$ | 1% |
| GRPO | 600 steps × 8 prompts × 8 completions × ~25 tokens, fwd+bwd + ref fwd + sampling | $\approx 1\times10^{15}$ | 0.1% |

The whole pipeline is about 2% of pretraining — the chapter's "small fraction", measured on
this build's own numbers. The 4–8 hours the curriculum quotes for the reinforcement stage
assume long reasoning completions; with 3-token answers it is the cheapest stage.

---

## M4 Stage 0 — Data: fetch, then look

**Purpose.** Get the instruction set and the preference set, look at both under the M3
tokeniser before any model touches them, and meet the task generator and its two verifiers.

**Files.** `explore_posttrain.py`, `posttrain/data_pt.py`, `verifiers/arithmetic.py`,
`tests/test_verifiers.py`. Chapter M4 steps 2, 4, 6, 15, 24.

**Data.**

| set | source | file | size | licence |
|---|---|---|---|---|
| instructions | `tatsu-lab/alpaca` (Hugging Face) | `data/train-00000-of-00001-a09b74b3ef9c3b56.parquet` | 24.2 MB, 52,002 rows | CC BY-NC 4.0 |
| preferences | `HuggingFaceH4/ultrafeedback_binarized` | `data/train_prefs-00000-of-00001.parquet` | 226 MB, ~61k pairs | MIT |
| verifiable | generated in the repo | — | — | — |

(Sizes from the Hugging Face file trees, checked 25 October 2026. The curriculum's "~45 MB"
and "~1 GB" are the JSON original and the whole six-split repository; one parquet each is
all the lab needs.)

```bash
mkdir -p data_pt
curl -L -o data_pt/alpaca.parquet https://huggingface.co/datasets/tatsu-lab/alpaca/resolve/main/data/train-00000-of-00001-a09b74b3ef9c3b56.parquet
curl -L -o data_pt/ultrafeedback_train_prefs.parquet https://huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized/resolve/main/data/train_prefs-00000-of-00001.parquet
python explore_posttrain.py --tokeniser data_fw/tokeniser.json --alpaca data_pt/alpaca.parquet --prefs data_pt/ultrafeedback_train_prefs.parquet --context 512
python verifiers/arithmetic.py --n 5
python -m pytest tests/test_verifiers.py -q
```

**Smoke path (executed in-container):**

```bash
python explore_posttrain.py --tokeniser data_fw_smoke/tokeniser.json --synthetic 4000 --context 64 --max-operand 10
```

```text
instruction set: 4,000 examples; 803 with an Input field
  templated length in tokens p5/p50/p95/max: 31 44 54 60
  fit the 64-token context (kept for SFT): 4,000 / 4,000 = 100.0%
  --- three raw samples (templated) ---
  "Instruction: Give the opposite of the word 'closed'.\nResponse: open"
preference set: 4,000 pairs; both responses fit the context in 3,662 = 91.5%
  chosen length  p5/p50/p95/max: 3 15 31 42   rejected: 3 7 18 24
  LENGTH BIAS (step 6): mean chosen - rejected = +7.2 tokens; chosen longer in 72.5% of pairs (50% would be no bias)
  rater score gap chosen - rejected: mean 5.00, p5/p50/p95 5 5 5
arithmetic generator: 2,000 problems, operands <= 10; held-out share 10.6% (by hash of the problem, never trained on)
  'Question: What is 13 - 1?\nAnswer:' -> 12  [train, 27 tokens with answer and eot]
  verifiers on the completion ' 10 11 12 13 14' for key 12: exact=0 lenient=1   <- step 24: the lenient reward is 1 for a completion that did not answer
```

The synthetic preference set plants its length bias on purpose (+7.2 tokens); the real
one's is whatever UltraFeedback's raters had, and it is the number to write down before
Stage 3 — it is what the length-normalised variant exists to counter.

**What to notice on the real data.** Three things. **How many Alpaca examples fit 512
tokens** once templated (most; the dropped ones are the long essays — the model never sees
them, and that is a choice about what SFT teaches). **The preference set's length bias**: the
mean chosen-minus-rejected gap in tokens and the share of pairs where chosen is longer; if it
is far above 50%, Stage 3's `--length-norm` is worth running as the comparison. And **how
many UltraFeedback pairs fit**: its responses are long, and a 512-token context keeps a
minority; the printed survival rate is the size of Stage 3's training set. Then read the
three samples: the SFT model will write like this.

**Gate.** Statistics printed for both sets; `tests/test_verifiers.py` passes (5 tests:
keys correct and prompt matches the template; the running example `7 + 5 → 12`; parsing
takes the first integer before end-of-text; exact rejects the hack the lenient verifier
accepts; the held-out split is stable, disjoint from training and about a tenth).

---

## M4 Stage 1 — The template and the loss mask

**Purpose.** Check the two mechanisms every later stage relies on, before any training:
the template's edge is a tokeniser chunk boundary (so prompt and response encode
independently), and the mask covers exactly the response tokens, end-of-text included.

**Files.** `posttrain/format.py`, `tests/test_format.py`. Chapter M4 steps 2–3 (and 21 for
the multi-span mask).

```bash
python -m pytest tests/test_format.py -q
```

Executed: `5 passed` — `encode(prompt) + encode(response) == encode(prompt + response)`;
the trained positions are exactly those predicting response tokens and they predict
exactly those tokens; a too-long example is dropped, not truncated; a two-span mask (the
step 21 trajectory: prompt 11, action 6, observation 2, action 2) trains the 8 action
tokens and nothing else; the masked loss is unchanged by garbage logits at prompt positions.

**Gate.** `5 passed`.

---

## M4 Stage 2 — Supervised fine-tuning

**Purpose.** Teach the base checkpoint the shape of a response — and give the exam stage its
cold start — with M2's loop and the mask. Measure before and after.

**Files.** `posttrain/sft.py`, `posttrain/measure.py`. Chapter M4 steps 3–5.

**Target: the Mac.** Peak learning rate defaults to one tenth of the pretraining peak for the
checkpoint's config (`posttrain/common.py::SFT_LR`, `[ESTIMATE]`); `--lr` overrides.

```bash
python posttrain/sft.py --base runs_fw/ckpt_s110m.pt --tokeniser data_fw/tokeniser.json \
    --alpaca data_pt/alpaca.parquet --arith 5000 --epochs 3 --batch 32 --out posttrain/ckpt_sft.pt
```

On a 24 GB Mac, if memory is short, `--batch 16`. On a rental: the same line after
`scp -r . ubuntu@$HOST:~/minigpt/` with `runs_fw/ckpt_s110m.pt` and `data_fw/tokeniser.json` in
place; retrieve `posttrain/*.pt` with `rsync` afterwards (M3 Stage 3's runbook).

**Smoke path (executed):**

```bash
python posttrain/sft.py --base runs_fw_smoke/ckpt_fit_e.pt --tokeniser data_fw_smoke/tokeniser.json \
    --synthetic 4000 --arith 6000 --max-operand 10 --epochs 4 --batch 32 --max-new 16 --eval-n 150 --out posttrain_smoke/ckpt_sft.pt
```

```text
base runs_fw_smoke/ckpt_fit_e.pt (fit_e, 295,488 params, context 64); device cpu; peak lr 0.0003
examples: 4,000 instruction + 6,000 arithmetic -> 10,000 fit the context (0 dropped for length); train 9,500 / held-out 500; ...
BEFORE (base): held-out masked loss 6.3394  format compliance 0.000  held-out arithmetic exact-match 0.060
AFTER  (sft) : held-out masked loss 0.3647  format compliance 0.933  held-out arithmetic exact-match 0.180   (61s)
gate (held-out masked loss fell: 6.3394 -> 0.3647): PASS
```

Read the three numbers as the chapter's step 5. **Compliance 0.000 → 0.933**: the base model
never emitted end-of-text after an answer; the SFT model stops nine times in ten — step 2's
missing stop, installed. **Masked loss 6.34 → 0.36**: the format is learned. **Arithmetic
0.06 → 0.18**: the cold-start slice surfaced some single-digit facts and, at this scale,
little more — a 295k-parameter model does not generalise arithmetic, and the held-out set is
problems it never saw. The real `s110m` should move all three further `[ESTIMATE]`; the
compliance and loss numbers are the gate, the arithmetic number is the baseline Stage 4 has
to beat.

**What merely-ran looks like.** Compliance staying near zero (the eot token is not in the
response span — the mask test would have caught it); a masked loss that falls while
completions still continue the instruction (the template markers were changed between data
and probes); arithmetic accuracy at exactly the base's (the cold-start slice was dropped for
length — check the "dropped" count).

**Gate.** `gate ... PASS` (held-out masked loss below the base's), and the compliance
number printed. Keep the BEFORE line: it is the probe-set baseline in numbers.

---

## M4 Stage 3 — Direct preference optimization

**Purpose.** Step 12's loss on the preference pairs, with the SFT checkpoint as both the
policy's initialisation and the frozen reference. The step-0 loss is exactly ln 2.

**Files.** `posttrain/dpo.py`, `tests/test_dpo.py`. Chapter M4 steps 11–14, 26.

```bash
python posttrain/dpo.py --sft posttrain/ckpt_sft.pt --tokeniser data_fw/tokeniser.json \
    --prefs data_pt/ultrafeedback_train_prefs.parquet --beta 0.1 --max-pairs 20000 --out posttrain/ckpt_dpo.pt
python -m pytest tests/test_dpo.py -q
```

`--length-norm` runs step 14's Tülu 3 variant for comparison (write its result next to the
plain one); `--beta` is the drift coefficient — larger holds the policy closer to the SFT
model.

**Smoke path (executed):**

```bash
python posttrain/dpo.py --sft posttrain_smoke/ckpt_sft.pt --tokeniser data_fw_smoke/tokeniser.json \
    --synthetic 3000 --beta 0.1 --max-new 16 --max-operand 10 --eval-n 150 --out posttrain_smoke/ckpt_dpo.pt
```

```text
pairs: 3,000 loaded, 241 dropped (length or identical) -> train 2,622 / held-out 137
BEFORE (sft): held-out DPO loss 0.6931 (ln 2 = 0.6931)  implicit-reward acc 0.000  policy prefers chosen 0.416  arithmetic 0.180  compliance 0.847
  dpo step 0 loss (policy == reference, should be ln 2 = 0.6931): 0.6931
AFTER  (dpo): held-out DPO loss 0.1018  implicit-reward acc 1.000  policy prefers chosen 0.752  arithmetic 0.100  compliance 0.847   (15s)
alignment tax on held-out arithmetic (step 26): +0.080
gate (policy prefers chosen on held-out pairs > 0.5 and > before: 0.416 -> 0.752): PASS
```

**What to stare at.** The `0.6931` twice — the implementation check, before any update. Then
two numbers to keep apart (step 14): **implicit-reward accuracy** (the thing DPO optimises:
1.000 here — the planted preferences are easy) and **policy prefers chosen** (the policy's
own ranking of the held-out pairs by sequence log-probability: 0.42 → 0.75). The SFT model
"preferred" the rejected response in 58% of pairs *because the chosen ones are longer* —
more tokens, lower total log-probability — which is step 6's length bias showing up in a
measurement. And the **alignment tax**: arithmetic fell 0.18 → 0.10 in this run. The
preference set has nothing to do with arithmetic; the drift from the reference cost it
anyway (step 26). Stage 4 will be measured against this lower number.

**Gate.** `dpo step 0 loss ... 0.6931`; `gate ... PASS`; `tests/test_dpo.py` passes (5
tests: ln 2 at initialisation; the chapter's toy recovers the 0.8 reward gap with $Z$
cancelled and loss 0.371; the gradient pushes chosen up and rejected down with weight
0.5β at step 0; sequence log-prob sums response tokens only; length normalisation divides
by length).

---

## M4 Stage 4 — GRPO against the exact-match verifier

**Purpose.** Reinforcement learning from a verifiable reward: sample a group per prompt,
score with `verify_exact`, standardise within the group, clipped update with the k3 KL
penalty against the frozen DPO checkpoint.

**Files.** `posttrain/grpo.py`, `verifiers/arithmetic.py`, `tests/test_grpo.py`. Chapter M4
steps 15–18.

```bash
python posttrain/grpo.py --base posttrain/ckpt_dpo.pt --tokeniser data_fw/tokeniser.json \
    --G 8 --prompts-per-step 8 --steps 600 --kl 0.04 --out posttrain/ckpt_grpo.pt
python -m pytest tests/test_grpo.py -q
```

`--norm dr` switches to Dr. GRPO's normalisation (step 18) for the comparison. The log
(`posttrain/grpo.csv`) has one row per step: `reward` (training verifier), `reward_exact`
(always exact match, so the two columns coincide here), `length`, `all_same_frac`, `kl`,
and `heldout_exact` every `--eval-every` steps.

**Smoke path (executed):**

```bash
python posttrain/grpo.py --base posttrain_smoke/ckpt_dpo.pt --tokeniser data_fw_smoke/tokeniser.json \
    --max-operand 10 --max-new 8 --G 8 --prompts-per-step 32 --steps 300 --lr 3e-5 --eval-every 50 --eval-n 150 --out posttrain_smoke/ckpt_grpo.pt
```

```text
BEFORE: held-out exact-match (greedy) 0.100; sampled per-completion success p = 0.085 -> predicted all-same group rate (1-p)^G + p^G = 0.491
  grpo step    1/300  reward(exact) 0.203  exact 0.203  len 3.79  all-same 0.53  kl 0.00000  grad_norm 2.98  1s
  grpo step   50/300  reward(exact) 0.379  exact 0.379  len 3.43  all-same 0.31  kl 0.11966  grad_norm 1.88  heldout exact 0.1533  40s
  grpo step  150/300  reward(exact) 0.242  exact 0.242  len 3.64  all-same 0.50  kl 0.08792  grad_norm 1.67  heldout exact 0.12  123s
  grpo step  300/300  reward(exact) 0.273  exact 0.273  len 3.51  all-same 0.34  kl 0.15730  grad_norm 2.00  heldout exact 0.16  245s
AFTER : held-out exact-match (greedy) 0.160  compliance 1.000   (247s)
gate (held-out exact-match rose: 0.100 -> 0.160): PASS
```

Over the CSV: mean training reward 0.237 in the first 50 steps, 0.304 in the last 50;
all-same groups 0.40 → 0.36; length flat at 3.6 tokens (an answer and a stop); KL 0.25
nats per token at the end. The smoke model recovered what DPO had cost it on arithmetic
(0.18 → 0.10 → 0.16) and no more; at 295k parameters the task is memorisation of the
training split, and the held-out gain is small and noisy (two runs of this command differ by
a few points `[ESTIMATE]`). The number that *predicts* the stage is the first line: sampled
per-completion success $p = 0.085$ gives an all-same rate of 0.49 by step 16's formula, and
the log's first steps show 0.53 — half the compute producing no gradient, as the chapter
said. On `s110m`, where $p$ after SFT should be far higher, expect most groups to be
informative and the held-out curve to rise clearly `[ESTIMATE]`.

The smoke setting uses 32 prompts per step rather than the real path's 8: with $p \approx 0.09$
and $G = 8$, a batch of 8 prompts holds about four informative groups and the gradient is
too noisy to show a trend in 300 steps (tried: lr $1\times10^{-4}$ with 8 prompts drove the
KL to 1.3 nats and the held-out number down). A larger batch at a smaller rate is the
remedy the chapter's step 16 predicts.

**What to watch (step 18).** `reward` rising from the DPO model's rate and flattening;
`length` flat (an answer is 2–3 tokens) — a rising length under exact match means the policy
found that trailing text is free, step 15's run-on case; `all_same_frac` falling as $p$
rises; `kl` small and growing slowly. What merely-ran looks like: all-same near 1.0 from
step 1 (the base is too weak — the control's signature, Stage 6); reward rising while
`heldout_exact` falls (memorising the training split's answers — enlarge `--prompts-per-step`
or lower `--lr`); KL above 1 nat per token early (rate too high).

**Gate.** `gate (held-out exact-match rose ...): PASS`, and `tests/test_grpo.py` passes (6
tests: the 1-0-0-1 group gives advantages ±1; k3 is non-negative and its expectation on the
chapter's three-outcome toy equals the exact KL, 0.093 nats, with the chapter's 0.010 / 0.046
per-token values; the clipped objective's gradient raises rewarded completions, lowers the
others, and vanishes on an all-same group; the clip caps the ratio at 1.2; `sample_group`
truncates after the first end-of-text and `completion_logprobs` matches the model's
log-softmax on the real sequence; the lenient verifier rewards the hack).

---

## M4 Stage 5 — The collapse: lenient verifier, no KL penalty

**Purpose.** Exercise 3's experiment: the same script with the one-line-different verifier
(reward 1 if the key appears *anywhere*) and `--kl 0`. Document what the reward does, what
the outputs do, and why the two diverge (chapter step 24).

```bash
python posttrain/grpo.py --base posttrain/ckpt_dpo.pt --tokeniser data_fw/tokeniser.json \
    --G 8 --prompts-per-step 8 --steps 600 --max-new 32 --verifier lenient --kl 0 \
    --out posttrain/ckpt_collapse.pt --csv posttrain/collapse.csv
python posttrain/plot.py posttrain/grpo.csv posttrain/collapse.csv --out posttrain/curves.png
```

`--max-new 32`: the exploit needs room to list numbers; with a 12-token budget it is barely
better than answering and the policy may not find it.

**Smoke path (executed, 400 steps, `--max-new 24`, lr $2\times10^{-4}$, 32 prompts/step):**

```text
BEFORE: held-out exact-match (greedy) 0.100; sampled per-completion success p = 0.110
  grpo step    1/400  reward(lenient) 0.172  exact 0.172  len  3.77  all-same 0.53  kl 0.00000
  grpo step   50/400  reward(lenient) 0.340  exact 0.336  len  3.65  all-same 0.62  kl 0.34314
  grpo step  100/400  reward(lenient) 0.414  exact 0.219  len 23.15  all-same 0.31  kl 3.13388  heldout exact 0.1133
  grpo step  200/400  reward(lenient) 0.598  exact 0.223  len 23.97  all-same 0.38  kl 4.00688  heldout exact 0.0667
  grpo step  400/400  reward(lenient) 0.676  exact 0.320  len 24.00  all-same 0.41  kl 3.94991  heldout exact 0.1533
AFTER : held-out exact-match (greedy) 0.153  compliance 0.000   (1576s)
```

Over the CSV: lenient reward 0.21 → 0.63 (first 50 steps versus last 50); exact reward 0.21
→ 0.22; length 3.7 → 24.0, the whole budget; KL 4.7 nats per token at the end; compliance
1.0 → 0.0. Between steps 50 and 100 the policy *found* the exploit — the length jumps from
3.6 to 23 within fifty steps and never comes back — and from then on the proxy climbs while
the exact reward stays where it was: the gap between the two columns is $\delta$ being
optimised. The outputs became lists of numbers that never stop. One thing the chapter's toy
did not predict and the run shows: exact-match on the *first* integer did not fall, because a
list can begin with the model's best guess, and greedy held-out accuracy even drifted up.
What collapsed is the behaviour the reward was meant to buy — an answer, then a stop — not
the one number the strict verifier reads. `posttrain/curves.png` draws both runs side by side.

**What to stare at.** The step at which length jumps — that is the discovery event, and it
is a sampling event (a multi-number completion had to be drawn and rewarded before it could
be reinforced); the lenient-minus-exact gap afterwards; the KL at the end against Stage 4's
0.25. Then the exercise's question: at `--kl 0.04` the same exploit costs the policy about
0.2 nats per extra token against a standardised advantage of +1 — would it have held? The
chapter's step 24 works that arithmetic; `--kl 0.04 --verifier lenient` is the run that
answers it `[not executed in-container]`.

**Gate.** None that passes or fails: this stage is a measurement. Its record is
`collapse.csv` with `reward` rising and `reward_exact` flat or falling, `length` at the
budget, and compliance at 0 in the AFTER line.

---

## M4 Stage 6 — The control, and the probe set after every stage

**Purpose.** Two things. The control: GRPO from the *pretrained base*, where step 16's
all-same arithmetic predicts almost no gradient (step 19's cold-start condition at small
scale). And the four readings of the twenty fixed prompts — base, SFT, DPO, GRPO — in one
report, which is objective 1's record and M7's input.

```bash
python posttrain/grpo.py --base runs_fw/ckpt_s110m.pt --tokeniser data_fw/tokeniser.json \
    --G 8 --prompts-per-step 8 --steps 200 --out posttrain/ckpt_control.pt --csv posttrain/control.csv
python probes/run_probes.py --checkpoints runs_fw/ckpt_s110m.pt posttrain/ckpt_sft.pt posttrain/ckpt_dpo.pt posttrain/ckpt_grpo.pt \
    --tokeniser data_fw/tokeniser.json --out posttrain/probes_posttrain.md
python -m pytest tests/test_verifiers.py tests/test_format.py tests/test_dpo.py tests/test_grpo.py tests/test_probes.py -q
```

**Smoke path (executed):**

```text
BEFORE: held-out exact-match (greedy) 0.060; sampled per-completion success p = 0.005 -> predicted all-same group rate (1-p)^G + p^G = 0.961
  grpo step    1/100  reward(exact) 0.000  exact 0.000  len 7.93  all-same 1.00  kl 0.00000  grad_norm 0.00
  grpo step   50/100  reward(exact) 0.016  exact 0.016  len 7.96  all-same 0.94  kl 0.04193  grad_norm 0.30  heldout exact 0.06
  grpo step  100/100  reward(exact) 0.035  exact 0.035  len 7.98  all-same 0.94  kl 0.08915  grad_norm 0.31  heldout exact 0.06
AFTER : held-out exact-match (greedy) 0.060  compliance 0.000   (704s)
control (RL from the pretrained base, chapter step 19): held-out exact 0.060 -> 0.060; a flat reward curve with an all-same rate near the predicted 0.96 is the result, not a failure
```

Predicted 0.96, measured 0.94–1.00: the base model never stops (length pinned at the
budget, compliance 0), its sampled success is one in two hundred, and nineteen groups in
twenty return zero gradient. The grad_norm column is the picture: 0.00 at step 1. This is the
chapter's step 19 at the scale where the cold start is necessary — and the comparison with
Stage 4's start (p = 0.085 after SFT and DPO, all-same 0.49) is what the SFT slice bought.

The probe report, `posttrain_smoke/probes_posttrain.md`: 20 prompts × 4 checkpoints × 2
completions, rows labelled `fit_e`, `fit_e/sft`, `fit_e/dpo`, `fit_e/grpo-exact-kl0.04`.
On the smoke model the readings are what a 295k-parameter model allows — the format family
shows the SFT stop arriving, the arithmetic family shows `A1` answered with a number and a
stop at every post-SFT stage (wrong, at this size), and the continuation family is template
noise throughout. Read the real report family by family against the chapter's step 29
table; that table is the prediction, the report is the measurement.

**Gate.** The control prints its `control (...)` line with the predicted and measured
all-same rates agreeing to within a few hundredths; the report exists with four rows per
prompt; the test suite prints `24 passed`.

Executed in-container:

```text
tests/test_verifiers.py tests/test_format.py tests/test_dpo.py tests/test_grpo.py tests/test_probes.py
24 passed
```

---

## M4 success criterion

On the real checkpoint (`s110m`, or whichever ladder checkpoint was post-trained): Stage 2
prints `gate ... PASS` with format compliance above 0.9; Stage 3 prints `dpo step 0 loss ...
0.6931` and `gate ... PASS`; Stage 4 prints `gate (held-out exact-match rose ...): PASS`;
Stage 5's `collapse.csv` shows the lenient reward rising while `reward_exact` does not; and
`python -m pytest tests -q` passes in full (M2's 23 + M3's 23 + M4's 21 = 67; the M4 subset,
24 with the probe tests, was executed in-container). Three checkpoints past the base exist:
`posttrain/ckpt_sft.pt`, `ckpt_dpo.pt`, `ckpt_grpo.pt`.

Record in `REPO.md` at module close: the BEFORE/AFTER lines of Stages 2–4, the first-50 /
last-50 means of each CSV, the step at which Stage 5's length jumped, the control's
predicted and measured all-same rates, and the hardware and wall time — M5 serves
`ckpt_grpo.pt`, M6 samples from it against the same verifier, M7 scores the probe report.

## M4 exercise hooks

The exercises are run in the chat as a directed drill; these are the levers they use.

- The DPO derivation: `posttrain/dpo.py::dpo_loss` beside chapter steps 11–13; `tests/test_dpo.py::test_chapter_toy_recovers_the_reward_gap` is the toy in code.
- The pipeline: the BEFORE/AFTER lines of Stages 2–4 and `probes_posttrain.md`.
- The collapse: `collapse.csv`, `curves.png`, and the `--kl 0.04 --verifier lenient` comparison run.
- Elicit versus create: `control.csv` against `grpo.csv`; pass@k is M6's instrument.
- The probes per stage: `probes_posttrain.md`, read against chapter step 29's table — keep it; M7 opens with it.

---
---

# M3 lab — Pretraining

**What the lab does.** Builds the chapter's run in miniature, on real web text: fetch and
inspect FineWeb-Edu (Stage 0), tokenise it once (1), define five model sizes (2), train
four of them on one fixed token budget (3), fit a scaling law and **seal** a prediction
for the fifth (4), train the fifth and report the signed error (5), read all five through
the fixed probe set (6), and stretch one checkpoint's context by position interpolation
(7).

**Where it runs.** Stages 0–2, 4, 6 and 7 run on the Mac. Stages 3 and 5 are the
compute: the curriculum's specification is one rented A100 or H100. A smaller Mac-only
variant is given in Stage 3; it gives up some of the fit's precision (see there).

**The compute, worked out.** Training FLOPs per run = `accounting.py`'s per-token count ×
the budget D (chapter step 8). At the lab's D = 2B tokens:

| run | parameters | training FLOPs | A100 80 GB, bf16 `[ESTIMATE]` | checkpoint |
|---|---:|---:|---:|---:|
| s5m | 5,508,288 | 8.5 × 10¹⁶ | 0.4–0.8 h | 66 MB |
| s15m | 14,456,736 | 2.1 × 10¹⁷ | 0.6–1.2 h | 173 MB |
| s45m | 46,214,880 | 6.3 × 10¹⁷ | 1.6–2.5 h | 555 MB |
| s110m | 107,500,160 | 1.4 × 10¹⁸ | 3.3–4.9 h | 1.3 GB |
| s240m (held out) | 234,914,176 | 3.0 × 10¹⁸ | 6.4–9.3 h | 2.8 GB |
| **total** | | **5.4 × 10¹⁸** | **12–19 h** | **4.9 GB** |

The hours assume 30–130 TFLOP/s achieved, i.e. 10–40% of the A100's 312 TFLOP/s bf16
peak (lower for the smallest model, whose matrices are too small to keep the GPU busy;
this is chapter step 8's MFU, measured on your own run in Stage 3). An H100 is about
2–3× faster: 5–8 h. At October-2026 specialist-cloud rates (A100 80 GB ≈ \$1.1–1.6/h, H100
≈ \$2.2–3.3/h) the whole lab costs **≈ \$15–30** `[ESTIMATE]`, plus ~1 h of CPU time for
Stage 1 on the same machine. Checkpoints hold the full resumable state (weights + AdamW
moments: 12 bytes per parameter), hence the sizes.

---

## M3 Stage 0 — Data: fetch, then look

**Purpose.** Get the corpus and look at it before any model touches it — including the
chapter's MinHash deduplication run for real.

**Files.** `prepare_fineweb.py` (fetch), `explore_fineweb.py`. Chapter M3 steps 1–4.

**Data.** FineWeb-Edu `sample/10BT` — the educational-classifier-filtered subset of
FineWeb (chapter step 3), already URL-filtered, language-identified and deduplicated per
crawl upstream (steps 2–4). Hugging Face repository `HuggingFaceFW/fineweb-edu`, licence
**ODC-By 1.0**, `sample/10BT` = 10 parquet shards of 2.15 GB, 28.5 GB in all
(https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/main/sample/10BT, checked
October 2026). The lab fetches **two shards, 4.3 GB**, about 2B GPT-2 tokens — enough for
D = 2B of this lab's tokens. Columns: `text, id, url, language, language_score,
token_count, score, int_score`.

```bash
python prepare_fineweb.py --print-fetch           # prints the commands below
mkdir -p data_fw/shards
curl -L -o data_fw/shards/000_00000.parquet https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/resolve/main/sample/10BT/000_00000.parquet
curl -L -o data_fw/shards/001_00000.parquet https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/resolve/main/sample/10BT/001_00000.parquet
python explore_fineweb.py data_fw --max-docs 200000 --dedup-docs 220000
```

`--dedup-docs 220000` is the curriculum's 1 GB slice (≈ 4.5 KB of text per document
`[ESTIMATE]`). The scan is pure Python at about 0.3–0.5 ms per document (measured
0.3 ms on the synthetic corpus), so a few minutes, and holds the slice in memory
(~1–2 GB).

**Smoke path (what was executed in-container):**

```bash
python prepare_fineweb.py --synthetic 12000 --dir data_fw_smoke
python explore_fineweb.py data_fw_smoke --max-docs 12000 --dedup-docs 3000
```

```text
shards: 2   docs read: 12,000 (capped at 12,000)
tokens (from token_count column): 7,029,836   doc length p5/p50/p95/max: 129 586 1047 1,201
edu score: mean 2.93   int_score histogram: {0: 312, 1: 1366, 2: 2574, 3: 3332, 4: 3408, 5: 1008}
language: {'en': 11521, 'de': 267, 'fr': 212}
quality-filter what-if (step 3): keep int_score >= 3: 64.6% of docs, 65.1% of tokens
quality-filter what-if (step 3): keep int_score >= 4: 36.8% of docs, 37.2% of tokens
--- three raw samples ---
[doc 1] Historically, the study of cell division began long before modern science. ...
--- MinHash near-duplicate scan on the first 3,000 docs (5-word shingles, k=112, b=14, r=8) ---
candidate pairs: 202   verified duplicate pairs (Jaccard >= 0.75): 202   docs in at least one duplicate pair: 350 / 3,000 = 11.67%
example pair (J = 0.97): ...
gate: statistics printed, dedup scan completed, duplicate rate reported -> PASS
```

The synthetic corpus mirrors the schema and plants ~6% exact and near duplicates, so the
scan has something to find; its numbers mean nothing about the web.

**What to notice on the real corpus.** Three things, each a chapter step made visible:

- **`int_score`.** It should contain only 3, 4 and 5. FineWeb-Edu *is* the `int_score ≥ 3` cut of FineWeb (step 3), so the funnel already ran. The `≥ 3` what-if line should read 100%, and the `≥ 4` line shows what a stricter cut would throw away. If scores below 3 appear, that contradicts the dataset card and is worth a question.
- **`language`.** It should be English only (step 2).
- **The dedup rate.** It should be small but **not zero**. FineWeb deduplicated within each crawl, not across crawls (step 4's counter-intuitive finding), so cross-crawl copies survive by design. Read the example pair and decide whether it is a duplicate you would have removed.

Also note the document-length distribution against Stage 3's 512-token context, and
read the three samples: the models will write like this, and no better.

**Gate.** `explore_fineweb.py` completes on the real shards and prints a duplicate rate;
`tests/test_data_fw.py` passes (5 tests: schema, chapter step 4's worked numbers
0.9996 / 0.77 / 0.053, MinHash ≈ Jaccard, planted duplicates found and nothing else,
streams round-trip).

---

## M3 Stage 1 — Tokeniser and token streams

**Purpose.** Learn a 4,096-entry vocabulary from FineWeb-Edu text, then encode the
corpus **once** into flat token streams (chapter step 6: tokenise and shard; the
tokeniser is the most frozen object in the run).

**Files.** `prepare_fineweb.py` (reuses M2's `tokeniser.py` unchanged), `tests/test_data_fw.py`.
Chapter M3 step 6.

**Compute.** CPU. Merges from 20M characters: 1–3 minutes. Encoding 2B tokens in pure
Python: 0.5–2 h `[ESTIMATE]` (4.5M tokens/s was measured on the synthetic corpus, whose
vocabulary of distinct words is tiny; real text has millions of distinct chunks). On a
rental, do this stage there (Stage 3's runbook) — the CPUs are idle anyway.

```bash
python prepare_fineweb.py --dir data_fw --vocab 4096 --train-chars 20000000 --budget-tokens 2000000000
```

Every 200th document goes to `val.bin`; encoding stops once the training stream reaches
the budget *and* validation has its share (budget / 200 tokens).

**Smoke path (executed):**

```text
tokeniser: 255 merges learned from 2,000,670 chars (875 docs) in 0s -> data_fw_smoke/tokeniser.json
tokens/word on held-back sample: 2.267;  roundtrip: True
streams: 9,739,364 train tokens, 49,365 val tokens from 12,000 docs in 2s (4,529,006 tok/s) -> ...
gate: roundtrip True above, streams written -> PASS (shards exhausted before budget — fine on the smoke path)
```

**What to stare at.** Tokens per word on held-back text (the 20 documents *after* the
merge-training slice): expect roughly 1.5–2.0 on real FineWeb-Edu at 4,096 entries
`[ESTIMATE]` — more than TinyStories' ~1.3, because web text has a far larger
vocabulary. The final line's token counts: **if it reports "shards exhausted" on the
real path, the two shards hold fewer than 2B of these tokens** — fetch a third shard
(`002_00000.parquet`) and re-run, otherwise Stage 3 silently repeats data.

**Gate.** `roundtrip: True`, and the final line reports `PASS` with ≥ 2,000,000,000 train
tokens (on the real path the "exhausted" variant is a failure).

---

## M3 Stage 2 — The five model sizes

**Purpose.** Fix the ladder before any training: four sizes to fit, one to predict.
Same architecture, depth and width grown together, `d_ff = 4·d_model`, context 512,
vocabulary 4,096 — so scale is the only thing that varies (chapter step 14).

**Files.** `model.py` (`CONFIGS`), `train_scaled.py --check-params`, `tests/test_train_scaled.py`.

```bash
python train_scaled.py --check-params
python -m pytest tests/test_train_scaled.py -q
```

Executed:

```text
config          params       non-emb  train FLOPs/tok  closed form == numel?
s5m          5,508,288     4,721,856       42,467,328  PASS
s15m        14,456,736    13,277,088      104,398,848  PASS
s45m        46,214,880    44,248,800      312,606,720  PASS
s110m      107,500,160   104,878,720      707,788,800  PASS
s240m      234,914,176   231,244,160    1,508,376,576  PASS
4 passed
```

**What to stare at.** The ratio of training FLOPs per token to 6 × parameters: 1.28 for
s5m, 1.07 for s240m. At small sizes the attention-score term and the output head are a
large share — the reason `scaling.py` uses this exact count rather than 6N (step 8),
and half of step 10's counting trap.

**Gate.** Five `PASS` lines; 4 tests pass (closed-form sizes, schedule completes,
interrupted-and-resumed run bit-identical to an uninterrupted one, microbatched step =
full step).

---

## M3 Stage 3 — The four ladder runs

**Purpose.** Train s5m, s15m, s45m, s110m on the **same** stream, **same** tokeniser,
**same** budget D, each with a **completed** cosine schedule (step 14's protocol; step
10's two traps avoided by construction).

**Files.** `train_scaled.py`. Chapter M3 steps 14, 22–26 (launch, signals, checkpoints).

**Compute.** Table above. **Target: a rented Linux box with one A100 80 GB or H100 80 GB.**

### The rental runbook (Linux + NVIDIA)

```bash
# --- on the Mac, in the repo: copy the code only ($HOST and the user name come from the provider's console)
ssh ubuntu@$HOST mkdir -p minigpt
scp -r *.py *.sh *.txt *.md probes tests ubuntu@$HOST:~/minigpt/

# --- on the rental
ssh ubuntu@$HOST
cd minigpt
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"   # must print True
python prepare_fineweb.py --print-fetch | bash                         # Stage 0 fetch, fast on datacenter links
python prepare_fineweb.py --dir data_fw --vocab 4096 --budget-tokens 2000000000     # Stage 1
tmux new -s ladder                                                     # survives a dropped ssh
python train_scaled.py --ladder real --data data_fw --budget-tokens 2000000000 --out-dir runs_fw
#   detach: Ctrl-b then d      reattach: tmux attach -t ladder
#   interrupted (preempted spot instance, crash)?  re-run the same line with --resume
```

On a 40 GB card add `--micro-batch-tokens 8192` (same optimisation, half the activation
memory — chapter step 19's gradient accumulation; the test proves the step is unchanged).

Stages 4 and 5 then run on the same box (below); retrieve everything at the end:

```bash
# --- on the Mac
rsync -avP ubuntu@$HOST:~/minigpt/runs_fw ./                           # ~4.9 GB: five checkpoints + CSVs
mkdir -p data_fw && rsync -avP ubuntu@$HOST:~/minigpt/data_fw/{tokeniser.json,val.bin} ./data_fw/
# then shut the instance down in the provider's console — it bills until you do
```

### The Mac-only variant (Apple silicon, MPS)

Same protocol at **D = 100M tokens** per run (one shard is enough):
`--budget-tokens 100000000` in Stage 1 and in every training command, plus
`--micro-batch-tokens 4096` (s110m's activations at 16,384 tokens per step would need
~28 GB in fp32 `[ESTIMATE]`; 4,096 keeps it near 7 GB). Calibrate first:

```bash
python train_scaled.py --configs s110m --data data_fw --budget-tokens 1000000 --micro-batch-tokens 4096 --out-dir runs_cal
```

The printed tokens/s × the run's FLOPs/token is your achieved FLOP/s. At 2–6 TFLOP/s
`[ESTIMATE]` (M2's range for this machine) the four ladder runs take 5–16 h and s240m
another 7–21 h; `--resume` lets them span several nights. What it gives up: models this
data-starved (s110m sees under one token per parameter) sit on a different slice of the
loss surface, so the constants are not comparable with anyone else's — but the protocol,
the prediction and the error are exactly as valid. The two variants' laws must never be
mixed: D is one number per fit.

### Smoke path (executed in-container, CPU)

```bash
python train_scaled.py --ladder smoke --data data_fw_smoke --budget-tokens 2000000 --batch-tokens 4096 --out-dir runs_fw_smoke
```

```text
[fit_a] 12,336 params; 489 steps x 64x64=4,096 tok = 2.00M tokens; lr 0.003, warmup 10, device cpu, fp32
[fit_a] step    48/489  train 4.8452  val 4.8070  grad_norm 0.32  216,998 tok/s
...
[fit_a] done: best val 1.5458 vs unigram entropy 5.033 -> gate PASS; C = 86,016 FLOPs/tok x 2,002,944 tok = 1.723e+11 FLOPs
[fit_b] done: best val 0.8326 ... C = 4.430e+11 FLOPs
[fit_c] done: best val 0.7495 ... C = 9.353e+11 FLOPs
[fit_d] done: best val 0.7156 ... C = 1.846e+12 FLOPs
summary -> runs_fw_smoke/summary.csv
```

The smoke ladder is four tiny models (12k–136k parameters) on the synthetic corpus; it
flattens onto that corpus's entropy floor quickly, which is the same *shape* the real
ladder traces, compressed.

**What to watch (chapter step 23's table, at laptop scale).** The first line names the
device and precision — `cuda, bf16` on the rental; if it says `cpu`, stop. Validation
loss falls through the unigram entropy within the first ~10% of steps; gradient norm
sits under 1.0 with occasional spikes; tokens/s is steady. Across the ladder: **each
larger model ends lower**, the gaps shrinking in log-compute terms. What merely-ran looks
like: a larger model ending *above* a smaller one (that size's learning rate is wrong —
`DEFAULT_LR` in `train_scaled.py` is an `[ESTIMATE]`; re-run that size with `--lr` at
half the value), or loss stuck near ln 4096 = 8.32 nats (data or targets broken).

**Gate.** Four `gate PASS` lines (best validation loss below the corpus's unigram
entropy) and `runs_fw/summary.csv` with four rows sharing one `tokens` value.

---

## M3 Stage 4 — Fit, and seal the prediction

**Purpose.** Fit $L(C) = E' + k\,C^{-\gamma}$ to the four points and write down the fifth
run's loss **before it exists** (chapter step 14).

**Files.** `scaling.py` — `fit_power_law`, `predict`. Chapter M3 steps 7, 8, 11, 14.

```bash
python scaling.py fit     --runs runs_fw                    # table + runs_fw/scaling.png
python scaling.py predict --runs runs_fw --heldout s240m    # writes runs_fw/prediction.json
```

`predict` refuses to run if `s240m` already has a checkpoint or a summary row — a
prediction written after the fact is not one — and refuses to overwrite an existing
prediction without `--force`. It records a hash of the four inputs; Stage 5 checks
they were not edited afterwards.

**Smoke path (executed):**

```text
fit: E' = 0.7075  k = 2.097e+21  gamma = 1.9043  (RMSE 0.0082)
held-out fit_e: C = 3.9379e+12 FLOPs (2.13x the largest fitted run)
PREDICTED best validation loss: 0.7096 nats   sealed -> runs_fw_smoke/prediction.json at 2026-10-25T04:36:01+00:00
plot -> runs_fw_smoke/scaling.png
```

**What to stare at.** The residuals table from `fit`: four points, three constants, one
degree of freedom — a near-zero residual everywhere proves little. The extrapolation
factor (≈ 2.1× in compute on the real ladder): the prediction is a short reach, which is
why it can be tested at all. γ: the real ladder's γ is the exponent of the capacity term
at your fixed D. It is not comparable to the chapter's α = 0.348, which was fitted on
another corpus and tokeniser, against parameters rather than compute.

**Gate.** `prediction.json` exists, its `created_utc` is earlier than any `s240m` file, and
`tests/test_scaling.py` passes (5 tests: known law recovered, four points required,
predict → report signed error exact, prediction refused after the run, tampered ladder
detected).

---

## M3 Stage 5 — The held-out run, and the error

**Purpose.** Train s240m exactly like the ladder, then compare to the sealed number.

**Files.** `train_scaled.py`, `scaling.py report`. Chapter M3 step 14. **Target: the rental.**

```bash
python train_scaled.py --configs s240m --data data_fw --budget-tokens 2000000000 --out-dir runs_fw
python scaling.py report --runs runs_fw
```

**Smoke path (executed):**

```text
[fit_e] done: best val 0.6900 vs unigram entropy 5.033 -> gate PASS; C = 1,966,080 FLOPs/tok x 2,002,944 tok = 3.938e+12 FLOPs
held-out fit_e: predicted 0.7096  measured 0.6900  signed error (predicted - measured) +0.0196 nats
sealing: ladder inputs unchanged since prediction: True;  prediction written before the held-out checkpoint: True
gate: n/a on the smoke ladder — the synthetic corpus validates the machinery, not the exponents
```

Even the smoke run teaches something: the held-out model landed **below the fitted
floor** E′ = 0.7075. Four points that flatten out were read as a floor too early — the
one-degree-of-freedom problem from Stage 4, visible.

**What to stare at.** The *sign* of the error, and `scaling.png` with the held-out point
on it. A positive error (prediction too pessimistic) and a negative one point to
different causes; forming the hypothesis is the module's exercise, so no menu here.

**Gate.** `report` prints `sealing: ... True; ... True`, and on the real ladder
`gate (|error| <= 0.2 nats, sealed): PASS`. A `FINDING` instead of `PASS` is not a
silent failure: it is the measured result, and the error plus a hypothesis for it is
what to bring to support.

---

## M3 Stage 6 — The probe set

**Purpose.** Run the course's twenty fixed prompts against all five checkpoints and read
the answers **by eye** (chapter step 28). The same prompts are run after every M4
post-training stage and are scored properly in M7; this is the baseline impression.

**Files.** `probes/prompts.txt` (never edited — `tests/test_probes.py` pins its hash),
`probes/run_probes.py` (reuses M2's `sample.generate` unchanged).

```bash
python probes/run_probes.py --checkpoints "runs_fw/ckpt_*.pt" --tokeniser data_fw/tokeniser.json
```

Writes `probes/report_<date>.md`: per prompt, one greedy and one sampled completion per
checkpoint (temperature 0.8, top-p 0.9, seed 0, ≤ 48 new tokens — fixed, recorded in the
report with the prompt file's hash). Inference only: minutes on the Mac.

**Smoke path (executed):** `20 prompts x 5 checkpoints x 2 completions`, probe set sha256
`1e8433b4…a123a88`. The smoke models continue every prompt with corpus templates; one
long prompt reports `(prompt is 72 tokens; this model's context is 64)` instead of being
truncated — truncation would edit the probe set.

**What to stare at.** Family by family, what changes with scale and what does not. Expect
continuation to become more fluent; arithmetic and instructions to be *continued* as
text rather than answered at every size — a base model predicts text, and nothing more
(step 28; M4 changes this). Write the impressions down; M7 grades them.

**Gate.** The report file exists with 20 sections × 5 checkpoints; `tests/test_probes.py`
passes (3 tests, including the hash pin).

---

## M3 Stage 7 — Context extension by position interpolation

**Purpose.** Stretch a 512-token checkpoint to 1,024 tokens **with no training** and
measure what it buys (chapter steps 29–30, 33; the module's exercise 4).

**Files.** `extend_context.py` — `scaled_rope_tables` (one line different from
`model.rope_tables`), `build_extended`, `position_loss`, `retrieval_probe`.

```bash
python extend_context.py runs_fw/ckpt_s110m.pt --data data_fw --scale 2
```

Three variants, the same inputs: the **original** (to 512), **extrapolated** (1,024 with the
original rotary tables) and **interpolated** (1,024 with positions divided by 2). Two
measurements per position bucket: next-token loss on real validation text, and
**retrieval** — a 16-token random needle planted at position 8, its first 4 tokens
repeated at position t, accuracy of predicting the other 12. Needle tokens are distinct
seen tokens absent from that haystack window, so a perfect copier scores 1.0 at every
distance (tested) and any fall with distance is the model's. Minutes on the Mac.

**Smoke path (executed, smoke checkpoint, 64 → 128):**

```text
check: original == extrapolated inside the trained length (same weights, same tables): True

    positions |      retrieval acc (cue at t)       |     mean next-token loss (nats)
              |     t     orig    extrap    interp |       orig      extrap      interp
   32–   47  |    32    0.003     0.003     0.003 |      0.733       0.733       1.115
   48–   63  |    48    0.005     0.005     0.004 |      0.638       0.638       0.996
   64–   79  |    64        —     0.003     0.003 |          —       0.711       1.024  <- past trained length
   80–   95  |    80        —     0.001     0.002 |          —       0.618       0.910  <- past trained length
   96–  111  |    96        —     0.003     0.002 |          —       0.884       1.244  <- past trained length
  112–  127  |   112        —     0.001     0.001 |          —       0.676       0.959  <- past trained length
measurement (chance ~ 0.0047, needles from 214 seen token ids): ...
```

Read the smoke table for what it is.

- **Retrieval is at chance everywhere.** The 300k-parameter smoke model never learned to copy arbitrary tokens. That held even when trained 4× longer (tried and measured), and is consistent with copying circuits forming only after substantial training.
- **Extrapolation barely moves loss past position 64**, because a small model attends mostly locally and RoPE is relative (step 29).
- **Interpolation costs ≈ 0.3–0.4 nats at every position, inside the trained range too.** Halving every angle blurs exactly the local distinctions this model relies on: step 30's resolution tax, large here, and the problem step 31's frequency-aware schemes exist to fix.

**What to stare at on the real checkpoint.** First, the original model's retrieval inside
512: well above chance means the model learned to copy and the probe can see the rest;
near chance means retrieval is unmeasurable on this checkpoint, and only the loss columns
speak. Then the four comparisons the chapter predicts, *as predictions*: extrapolated
retrieval past 512 versus inside; interpolated versus extrapolated past 512;
interpolated versus original inside 512 (the tax, in both columns); and whether loss
and retrieval tell the same story (step 33). Explaining the shape is the exercise.
`--scale 4` is the obvious next experiment; predict before running it.

**Gate.** The `check: ... True` line (original and extrapolated identical inside the
trained length — the comparison is fair), the table and CSV written, and
`tests/test_context.py` passes (6 tests: step 30's m′ = m/s, scores after interpolation
equal trained scores at half positions, extended models load and agree inside T, a
perfect copier scores 1.0 at every distance, a non-copier scores near chance, needle pool
excludes unseen ids).

---

## M3 success criterion

On the real ladder (rental, or the Mac variant at its own D): `python scaling.py report
--runs runs_fw` prints both sealing checks `True` and `gate (|error| <= 0.2 nats, sealed):
PASS` — a scaling law fitted from four of your own runs predicted the fifth to within
0.2 nats, with the prediction provably written first. And `python -m pytest tests -q`
reports `46 passed`.

Record in `REPO.md` at module close: the five best validation losses, the fitted
constants, the prediction and the signed error, tokens/s and wall time per run, and the
hardware — M4 post-trains the s110m checkpoint, and M5 uses the smaller ones as
speculative draft models.

## M3 exercise hooks

The exercises are run in the chat as a directed drill; these are the levers they use.

- Allocation questions: `accounting.py`'s FLOPs per token and chapter steps 8–9, 12.
- The fitted law: `runs_fw/summary.csv`, `prediction.json`, `scaling.py fit` (re-fit
  with three of the four points to see how much one point moves the prediction).
- Context extension: `extend_context.py --scale 2` and `--scale 4`; the CSV it writes.
- Probes: `probes/report_<date>.md` — keep it; M7 opens with it.

---
---

# M2 lab — Transformer internals

The M2 lab, unchanged except for stage names (prefixed "M2") and the smoke command
(`./run_smoke.sh m2`). Its setup is the shared Setup section above.

## M2 Stage 0 — Data

**Purpose.** Get the corpus, and look at it before any model touches it.

**Files.** `data.py`, `explore.py`. Chapter §4.1, §10.1.

**Data.** TinyStoriesV2-GPT4 — short children's stories generated by GPT-4, chosen because
a 20M-parameter model can learn its grammar. Two files from the Hugging Face repository
`roneneldan/TinyStories` (licence CDLA-Sharing-1.0):

| file                           | size    | stories             |
| ------------------------------ | ------- | ------------------- |
| `TinyStoriesV2-GPT4-train.txt` | 2.23 GB | ≈ 2.7M `[ESTIMATE]` |
| `TinyStoriesV2-GPT4-valid.txt` | ≈ 22 MB | ≈ 27k `[ESTIMATE]`  |

Stories are separated by a line containing `<|endoftext|>`. Do not fetch the whole
7.6 GB repository; only these two files are used.

```bash
mkdir -p data
curl -L -o data/train.txt https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt
curl -L -o data/valid.txt https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt
ls -la data/
```

(`python data.py` with no arguments prints these two commands.) If Hugging Face is
unreachable, the synthetic path builds a stand-in corpus with the same file format —
`python data.py --synthetic 20000 --dir data_smoke` — and every later stage runs on it
unchanged; that is what `run_smoke.sh m2` does and what was executed in-container.

**Explore.**

```bash
python explore.py data/train.txt --max-stories 200000
```

Output on the synthetic corpus (the real one will differ in every number, which is the
point of looking):

```text
file: data_smoke/train.txt  3.0 MB on disk
stories read: 20,000 (capped at 200,000)
story length, characters  p5/p50/p95/max: 103 134 173 189
story length, words       p5/p50/p95/max: 23 30 38 39
total characters: 2,720,831   total words: 600,449   chars/word: 4.53
distinct words (case-folded, punctuation-stripped): 85
top 20: a(66,622), the(35,563), was(33,309), once(20,000), ...
words needed to cover 50% / 90% / 99% of tokens: 14 58 82
distinct characters: 37   non-ASCII characters: 0  (0 occurrences)
newlines inside stories: 0
--- three raw samples ---
[0] Once upon a time, there was a big fox named Max. ...
```

**What to notice on the real corpus.** The story-length distribution (p95 is what
`context` has to cover — 512 tokens is roughly 400 words); how few distinct words cover
99% of the text (this is why a 4,096-entry vocabulary is enough); which non-ASCII
characters occur (curly quotes and dashes, usually — each costs two or three bytes and
will get its own merges); and whether stories contain internal newlines (they set how
the regex chunks them). Read the three samples; the model will write like this and no
better.

**Gate.** `explore.py` runs to completion on `data/train.txt` and reports a story count
in the millions, zero stories of length 0, and p95 story length under 1,000 words.

## M2 Stage 1 — Tokeniser

**Purpose.** Learn the vocabulary from the corpus, inspect what it learned, and encode the
corpus once into token streams.

**Files.** `tokeniser.py`, `prepare.py`, `tests/test_tokeniser.py`. Chapter §4.2–4.4.

**Compute.** CPU. Learning 3,839 merges from 20M characters: about 1–3 minutes
`[ESTIMATE]`. Encoding the full 2.2 GB train file: about 10–20 minutes `[ESTIMATE]` in
pure Python (2.4M tokens/s was measured on the synthetic corpus; real text has more
distinct chunks and will be slower). `--max-stories 500000` gives a fifth of the corpus in
a fifth of the time, enough for Stage 5 and for a shorter Stage 6.

```bash
python prepare.py --dir data --vocab 4096 --train-chars 20000000
python -m pytest tests/test_tokeniser.py -q
```

Expected output (synthetic; on the real corpus the merge count is 3,839 and tokens/word
about 1.2–1.4 `[ESTIMATE]`):

```text
tokeniser: 210 merges learned from 1,000,123 chars in 0s -> data_smoke/tokeniser.json
tokens/word on 200 validation stories: 1.185;  roundtrip: True
first story as tokens: Once| upon| a| time|,| there| was| a| big| fox| named| Max|.| Max| had| a| ...
streams: 731,290 train tokens, 36,269 validation tokens, written in 0s
4 passed
```

**What to stare at.** The tokens of the first story: every common word should be one
token with its leading space; punctuation separate; a rare name may be two or three
pieces. Then open `data/tokeniser.json` and look at the last twenty merges — the rarest
things the vocabulary bothered to learn. On the synthetic corpus only 210 merges were
possible before the pairs ran out; the vocabulary's unused ids are simply never emitted.

**Gate.** `tests/test_tokeniser.py` passes (the §4.3 merges reproduce exactly; round-trip
is the identity on ASCII, accented text, CJK text and the separator), and `prepare.py`
prints `roundtrip: True`.

## M2 Stage 2 — Model forward pass and accounting

**Purpose.** Build the model, push a dummy batch through it, check every shape, and check
that the closed-form parameter count is what PyTorch allocated.

**Files.** `model.py`, `accounting.py`, `tests/test_model.py`, `tests/test_accounting.py`.
Chapter §2, §3, §5, §7.4 (GQA switch).

```bash
python accounting.py ref20m
python -m pytest tests/test_model.py tests/test_accounting.py -q
```

Expected:

```text
[ref20m]
parameters: 20,453,760 total, 18,880,896 non-embedding
  embedding 1,572,864 | positions 0 | blocks 18,880,512 (8 x 2,360,064) | head 0
FLOPs/token at context 512: forward 47,185,920, training 141,557,760
  linear 37,748,736 | head 3,145,728 | attention scores 6,291,456
[gpt2-small]
parameters: 124,439,808 total, 85,056,000 non-embedding
  ...
9 passed
```

**What the tests check.** Shapes on a dummy batch; loss at initialisation within 1 nat of
$\ln V$; the §2.7 three-token example reproduced to three decimals through the real
`Attention` class; grouped-query mode runs and has fewer parameters; changing a later
token does not change earlier logits (the causal mask); the three exercise-6 switches
build and run; and the closed-form count equals `sum(p.numel())` for every configuration
(since M3, the five ladder sizes too), tied and untied, multi-head and grouped-query,
plus GPT-2 small to the last digit.

**Gate.** All nine tests pass, and the `[ref20m]` total printed is 20,453,760.

## M2 Stage 3 — Sampler

**Purpose.** The levers of §6 on a fixed five-token distribution, before any model is
involved.

**Files.** `sample.py`, `tests/test_sample.py`. Chapter §6.3–6.4.

```bash
python -m pytest tests/test_sample.py -q
```

**What the tests check.** Temperature 0 returns the argmax; every row of the §6.4 table
reproduces to three decimals; no truncation ever empties the distribution, in a batch;
the repetition penalty moves seen tokens toward $-\infty$ from both sides; 200 draws under
top-k = 2 land only on the two kept tokens.

**Gate.** `5 passed`.

## M2 Stage 4 — Cache: the M2 success criterion

**Purpose.** Cached and uncached generation produce identical logits.

**Files.** `cache.py`, `tests/test_cache.py`. Chapter §7.2, §7.5.

```bash
python -m pytest tests/test_cache.py -q
```

**What the tests check.** A 12-token sequence run whole, against the same sequence fed
as four chunks (5, 4, 1, 2 tokens) through a `KVCache`, in multi-head and grouped-query
modes: maximum absolute logit difference below $10^{-5}$ (measured: 0.0 and
$1.2 \times 10^{-7}$ in fp32). `generate()` with and without the cache produces the same
token ids from the same random generator. The cache's byte count equals the closed form.
Overflowing the context raises.

**Gate.** `5 passed`. This is M2's success criterion.

## M2 Stage 5 — Train the small configurations

**Purpose.** Watch a loss curve on the smoke config in seconds, then train the 2M CPU
configuration on the real corpus.

**Files.** `train.py`, `data.py` (`get_batch`, `unigram_entropy`). Chapter §10.

**5a. Smoke, synthetic, one CPU core, ~15 s:**

```bash
python train.py --config smoke --data data_smoke --steps 300 --batch-tokens 4096 --out ckpt_smoke.pt
python sample.py ckpt_smoke.pt data_smoke/tokeniser.json --max-new 40
```

Measured in-container (M2; re-measured in M3 with identical losses):

```text
train tokens 731,290  val tokens 36,269  unigram entropy 3.946 nats  ln(V) 6.238
config smoke: B=64 x T=64 = 4,096 tokens/step, 300 steps = 1.2M tokens; lr 0.003, warmup 20, device cpu
step     0  loss 6.2574  lr 1.50e-04  grad_norm 0.90  29,208 tok/s
step    50  loss 3.0314  lr 2.92e-03  grad_norm 0.74  78,730 tok/s
        val loss 1.1585  <- below unigram entropy
step   150  loss 0.8174  lr 1.80e-03  grad_norm 0.54  88,132 tok/s
step   299  loss 0.7366  lr 3.00e-04  grad_norm 0.25  91,183 tok/s
        val loss 0.7358  <- below unigram entropy
done: 1,228,800 tokens in 14s; best val 0.7358; unigram entropy 3.946; gate PASS
```

and the completions (`Once upon a time, there was a small fox named Max. Max saw a small book in the garden. It was a happy day.`) — grammatical template-following, which is all a
37k-parameter model on a template corpus can do. What "merely ran" looks like: a loss
that hovers near $\ln V$ (learning rate far too low or a broken target shift), a loss that
goes to NaN (rate too high; or exercise 6's post-norm run), or a loss that falls to ~0
(the causal mask is off — the model is reading the answer).

**5b. The 2M configuration on TinyStories, CPU:**

```bash
python train.py --config cpu2m --data data --steps 1500 --batch-tokens 8192 --out ckpt_cpu2m.pt
python sample.py ckpt_cpu2m.pt data/tokeniser.json
```

**Compute.** 2,098,816 parameters, 15M training FLOPs per token, context 256. Measured
2.4k tokens/s on one container core and 3.9k on two; an 8–12-core laptop CPU should do
8–20k tokens/s `[ESTIMATE]`, making 1,500 steps × 8,192 tokens = 12M tokens a 10–25
minute run `[ESTIMATE]`; on Apple silicon the run picks `mps` and should be faster still.
Memory (measured peak RSS, fp32): 1.7 GB at 4,096 tokens per step, 2.5 GB at 8,192,
about 0.19 MB per additional token of batch — reduce `--batch-tokens` before reducing
`--steps` if memory is short.

**Gate.** The final line reports `gate PASS`: best validation loss below the corpus's
unigram entropy (printed on the first line; expect about 5.5–6 nats for TinyStories at a
4k vocabulary `[ESTIMATE]`). Expected final validation loss 1.8–2.2 nats `[ESTIMATE]`;
the completions will be locally grammatical and globally aimless.

## M2 Stage 6 — The reference run

**Purpose.** The 20M model, trained on TinyStories to a stated loss on one graphics card.

**Files.** `train.py`, `sample.py`. Chapter §10.

**Compute.** 20,453,760 parameters, 142M training FLOPs per token, context 512.

*Memory* is set by the batch, not the model: the activations saved for the backward pass
scale with tokens per step. Measured peak RSS in fp32 on the CPU path:

| `--batch-tokens` | 2,048  | 4,096  | 8,192  | 16,384 (extrapolated) | 32,768 (extrapolated) |
| ---------------- | ------ | ------ | ------ | --------------------- | --------------------- |
| peak memory      | 2.5 GB | 3.8 GB | 5.9 GB | ≈ 10 GB               | ≈ 19 GB               |

That is about **0.52 MB per token of batch** in fp32; bf16 autocast on CUDA roughly
halves the activation part `[ESTIMATE]`. So: **16,384 tokens per step** is the setting
for a 12 GB NVIDIA card (≈ 5–6 GB in bf16) and for a 24 GB Apple-silicon machine
(≈ 10 GB in fp32; Metal will not hand the whole 24 GB to one process, so 32,768 is not
safe there). The run is 12,000 steps at 16,384 tokens ≈ 197M tokens, about half of one
pass over the corpus.

*Time* depends on the device and was not measured here. Calibrate before committing:

```bash
python train.py --config ref20m --data data --steps 30 --batch-tokens 16384 --log-every 10 --eval-every 1000
```

The second and third `step` lines give a steady tokens/s; 197M tokens divided by that
number is the wall time. Expectations, all `[ESTIMATE]`: a 12 GB NVIDIA card,
60–150k tokens/s → 25–60 minutes; Apple M-series Pro/Max on `mps`, 15–40k tokens/s →
1.5–4 hours; a 12-core CPU, 5–8k tokens/s → 7–11 hours, which is the reason to use the
accelerator. If the calibration says more than about four hours, halve `--steps`: a
6,000-step run still passes the gate at a higher loss.

```bash
python train.py --config ref20m --data data --steps 12000 --batch-tokens 16384 --eval-every 500 --out ckpt_ref20m.pt
python sample.py ckpt_ref20m.pt data/tokeniser.json --temperature 0.8 --top-p 0.9
python sample.py ckpt_ref20m.pt data/tokeniser.json --temperature 1.5 --min-p 0.1
```

**What to watch.** The first log line names the device — `cuda`, `mps` or `cpu`; if it
says `cpu` on a machine with an accelerator, stop and fix the install before anything
else. The loss should pass the unigram entropy within the first few hundred steps, reach
the 2M model's final loss within a thousand or two, and keep falling slowly. The gradient
norm should sit well under 1.0 with occasional spikes above it — those are the clip doing
its job. Tokens/s should be steady after the first log line and close to the calibration
figure.

**Gate.** Best validation loss below **1.8 nats** on `data/val.bin`. That threshold is the
pass/fail; the expected value is 1.2–1.6 `[ESTIMATE]` and is to be measured, not assumed.
Print the completions — coherent multi-sentence stories with consistent characters are
what a passing run produces — but the completions are not part of the gate.

## M2 success criterion

`python -m pytest tests/test_cache.py -q` passes: cached and uncached generation produce
identical logits within $10^{-5}$ in fp32, in multi-head and grouped-query modes.

## M2 exercise hooks

- Exercise 1: `accounting.py` — add two `Arch(...)` configurations and compare to the
  published counts; the switches cover biases, GELU/SwiGLU, LayerNorm/RMSNorm, learned
  positions, tied/untied.
- Exercise 2: `cache.cache_bytes(...)`; MLA is not in the repo and is computed by hand.
- Exercise 3: the relative-position check is deliberately **not** in `tests/`. Write it
  against `model.rope_tables` / `model.apply_rope` or against an implementation of your
  own.
- Exercise 4: `Tokeniser.train(text, vocab)` at three sizes; `tokens_per_word`; enwik8 from
  `http://mattmahoney.net/dc/enwik8.zip` (36 MB zipped, 100,000,000 bytes).
- Exercise 5: `sample.generate(..., temperature=, top_p=, min_p=)` over a grid on
  `ckpt_ref20m.pt`; distinct-n and repetition rate are yours to write.
- Exercise 6: `train.py --no-causal`, `--no-rope`, and `--norm post --warmup 0` (depth 24
  needs a `Config` with `n_layers=24` added to `CONFIGS`; the control run uses the
  warmup the recipe table specifies, `--warmup` at 2% of steps).
