# minigpt — lab guide

A decoder-only transformer, built in M2 and extended by every technical module after it.
This file is the lab: for each module, stages in dependency order, each with exact
commands, the output that means it worked, and a gate that passes or fails without
opinion. The chapters explain every function; `WALKTHROUGH.md` maps each file and
function to the chapter step that taught it. Nothing here needs the chat that produced it.


| Module                     | Chapter                       | Lab section                              | Status                           |
| -------------------------- | ----------------------------- | ---------------------------------------- | -------------------------------- |
| M2 — Transformer internals | `M2-transformer-internals.md` | [M2 lab](#m2-lab--transformer-internals) | done                             |
| M3 — Pretraining           | `M3-pretraining.md`           | [M3 lab](#m3-lab--pretraining)           | **current: start at M3 Stage 0** |


The M3 lab comes first because it is the one to do now. M2's lab follows unchanged so
the repository still reproduces from scratch.

## Setup

```bash
python3 --version                  # 3.10+ ; executed in-container on 3.12.3 (M2) and 3.13.17 (M3)
python3 -m venv .venv && source .venv/bin/activate   # gives `python` on macOS, which ships python3 only
pip install -r requirements.txt    # torch, numpy, pytest, pyarrow (M3), matplotlib (M3)
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.backends.mps.is_available())"
```

Device selection is automatic everywhere: `cuda`, then `mps` (Apple silicon), then `cpu`;
`--device` overrides. On `cuda`, training uses bf16 autocast (chapter M3 step 25); on
`mps` and `cpu` it runs fp32. If an operation is ever unsupported on `mps`, run with
`PYTORCH_ENABLE_MPS_FALLBACK=1` (that op falls back to the CPU) or pass `--device cpu`.
The container that executed this lab is CPU-only: the `mps` and `cuda` paths were not
executed here. They differ from the CPU path only in device placement and, on `cuda`,
the autocast context — the same code as M2's `train.py`.

**The fastest check that everything works** — both modules on synthetic data, about
4½ minutes on two CPU cores (measured):

```bash
./run_smoke.sh          # both modules;  ./run_smoke.sh m3  for M3 alone (~3½ min)
```

It ends with `46 passed`. Every code path the real stages use is exercised.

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
probes/             M3 Stage 6: the fixed probe set and its runner                M3 step 28
extend_context.py   M3 Stage 7: position interpolation + measurements             M3 steps 29–30, 33
tests/              one file per stage gate (46 tests)                            —
run_smoke.sh        both labs on synthetic data
```

New in M3: `prepare_fineweb.py`, `explore_fineweb.py`, `train_scaled.py`, `scaling.py`,
`extend_context.py`, `probes/`, and `tests/test_{data_fw,train_scaled,scaling,probes,context}.py`.
Modified: `model.py` (five ladder entries added to `CONFIGS`, plus an optional fused
attention path, `Config.attn_impl = "sdpa"`, off by default); `train.py`
(one line: `DEFAULT_LR[...]` → `DEFAULT_LR.get(...)`, so the new config names cannot
raise `KeyError`); `requirements.txt` (pyarrow, matplotlib); `run_smoke.sh` (M3 section,
`m2`/`m3` switch). Every other M2 file is unchanged.

One deviation from the curriculum's repo list: the corpus lives in `data_fw/`, not
`data/`, because M2's TinyStories corpus already occupies `data/`.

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


| run              | parameters  | training FLOPs | A100 80 GB, bf16 `[ESTIMATE]` | checkpoint |
| ---------------- | ----------- | -------------- | ----------------------------- | ---------- |
| s5m              | 5,508,288   | 8.5 × 10¹⁶     | 0.4–0.8 h                     | 66 MB      |
| s15m             | 14,456,736  | 2.1 × 10¹⁷     | 0.6–1.2 h                     | 173 MB     |
| s45m             | 46,214,880  | 6.3 × 10¹⁷     | 1.6–2.5 h                     | 555 MB     |
| s110m            | 107,500,160 | 1.4 × 10¹⁸     | 3.3–4.9 h                     | 1.3 GB     |
| s240m (held out) | 234,914,176 | 3.0 × 10¹⁸     | 6.4–9.3 h                     | 2.8 GB     |
| **total**        |             | **5.4 × 10¹⁸** | **12–19 h**                   | **4.9 GB** |


The hours assume 30–130 TFLOP/s achieved, i.e. 10–40% of the A100's 312 TFLOP/s bf16
peak (lower for the smallest model, whose matrices are too small to keep the GPU busy;
this is chapter step 8's MFU, measured on your own run in Stage 3). An H100 is about
2–3× faster: 5–8 h. At October-2026 specialist-cloud rates (A100 80 GB ≈ 1.1–1.6/h, H100
≈ 2.2–3.3/h) the whole lab costs **≈ 15–30** `[ESTIMATE]`, plus ~1 h of CPU time for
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
([https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/main/sample/10BT](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/main/sample/10BT), checked
October 2026). The lab fetches **two shards, 4.3 GB**, about 2B GPT-2 tokens — enough for
D = 2B of this lab's tokens. Columns: `text, id, url, language, language_score, token_count, score, int_score`.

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

- `int_score`**.** It should contain only 3, 4 and 5. FineWeb-Edu *is* the `int_score ≥ 3` cut of FineWeb (step 3), so the funnel already ran. The `≥ 3` what-if line should read 100%, and the `≥ 4` line shows what a stricter cut would throw away. If scores below 3 appear, that contradicts the dataset card and is worth a question.
- `language`**.** It should be English only (step 2).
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
tmux new -s ladder                                                     # survives a dropped ssh
cd minigpt
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"   # must print True
python prepare_fineweb.py --print-fetch | bash                         # Stage 0 fetch, fast on datacenter links
python prepare_fineweb.py --dir data_fw --vocab 4096 --budget-tokens 2000000000     # Stage 1
python train_scaled.py --configs s15m --data data_fw --budget-tokens 50000000 --out-dir runs_cal --attn sdpa --compile   # calibrate (below)
python train_scaled.py --ladder real --data data_fw --budget-tokens 2000000000 --out-dir runs_fw --attn sdpa --compile
#   detach: Ctrl-b then d      reattach: tmux attach -t ladder
#   interrupted (preempted spot instance, crash)?  re-run the same line with --resume
```

If `pip install -r requirements.txt` fails because the rental's Python is 3.10 (the pinned
numpy needs 3.11+), install `pip install torch==2.14.0 numpy pyarrow matplotlib pytest`
instead.

On a 40 GB card add `--micro-batch-tokens 8192` (same optimisation, half the activation
memory — chapter step 19's gradient accumulation; the test proves the step is unchanged).

**Speed flags: `--attn sdpa --compile`.** Both are off by default, so the default path is
the attention exactly as the chapter derives it. `--attn sdpa` computes the same attention
through PyTorch's fused kernel (`F.scaled_dot_product_attention`) instead of building the
T×T score matrix by hand; `--compile` runs the model through `torch.compile`. Neither
changes the maths, and checkpoints load in `sample.py`, the probes and
`extend_context.py` either way. Without them, s5m measured 250k tokens/s on an H100 PCIe
(≈ 10.6 TFLOP/s, about 1.4% of peak), which would stretch the whole lab towards 140 h.
Use the same flags for all five runs, and `--compile` on CUDA only (untested on `mps`).

**Calibrate before committing.** The `runs_cal` line above trains s15m for 50M tokens
and prints every 5M. Tokens/s × 104,398,848 (s15m's FLOPs/token) is your achieved FLOP/s;
read it from the second line onward, since the first includes about a minute of
compilation. Divide each run's training FLOPs (table above) by it for the wall time. If
the total is more than you want to spend, lower `--budget-tokens` for every run (the
protocol only needs D to be the same across all five).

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

**Purpose.** Fit $L(C) = E' + kC^{-\gamma}$ to the four points and write down the fifth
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
python train_scaled.py --configs s240m --data data_fw --budget-tokens 2000000000 --out-dir runs_fw --attn sdpa --compile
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

On the real ladder (rental, or the Mac variant at its own D): `python scaling.py report --runs runs_fw` prints both sealing checks `True` and `gate (|error| <= 0.2 nats, sealed): PASS` — a scaling law fitted from four of your own runs predicted the fifth to within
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

