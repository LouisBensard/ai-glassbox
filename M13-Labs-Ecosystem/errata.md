# AI Glassbox — Errata

Corrections to delivered chapters and repo docs, found by later modules. Each entry:
where, what it says, what it should say, why, and who found it. Applied at the next
revision of the affected file; until then, this file is authoritative over the text.

| ID | Found in | Affects | Status |
|---|---|---|---|
| E1 | M5 research, 2026-10-26 | M4 chapter (step 4 Example; Sources and numbers), M4 `README.md` ("Where it runs") | open |
| E2 | M5 research, 2026-10-26 | M2 chapter (Common misconceptions) | open |
| E3 | M5 build turn G, 2026-10-26 (logged at M6 start, 2026-11-13) | M5 chapter, "In the repo" line for streaming | applied in the M5 chapter |
| E4 | M5 build turn G (logged 2026-11-13) | M5 chapter, cache-budget count (steps 9–13) | applied in the M5 chapter |
| E5 | M5 build turn G (logged 2026-11-13) | M5 chapter, step 7 (the 890 kernel count) | applied in the M5 chapter |
| E6 | M5 build turn G (logged 2026-11-13) | M5 chapter, step 7 Terms (how overhead composes on a CPU) | applied in the M5 chapter |
| E7 | M5 build turn G (logged 2026-11-13) | M5 chapter, step 13 (the gather's traffic) | applied in the M5 chapter |
| E8 | M5 build turn H (logged 2026-11-13) | M5 chapter, step 36; M5 `bench/cost.py` code comment | chapter applied; code comment open (fixed in M6's build) |
| E9 | M8 research, 2026-11-13 | M4 chapter, step 21 ("In the repo" line) | open |
| E10–E13 | (numbers taken; E10–E12 provisional in `M7-Evaluation/errata-pending.md`) | — | see those files |
| E14 | M13 research, 2026-11-13 | M4 chapter, step 28 (Why; Terms) and Summary claim 17 | open |

---

## E1 — "M3's measured 2–6 TFLOP/s" was never measured

**Where.**
- M4 chapter, step 4, Example: "about 30 minutes on the Mac at M3's measured 2–6 TFLOP/s `[ESTIMATE]`."
- M4 chapter, Sources and numbers: "wall times `[ESTIMATE]` from M3's measured Mac throughput."
- M4 `README.md`, M4 lab, "Where it runs": "Times on the M4 Pro's MPS, at M3's measured 2–6 TFLOP/s `[ESTIMATE]`".

**Should say.** "an estimated 2–6 TFLOP/s `[ESTIMATE]`" (and "from the estimated Mac throughput").

**Why.** No Mac throughput has been measured in the course. M2's README derives the range
from an estimate of 15–40k tokens/s for `ref20m` on Apple-silicon MPS (all `[ESTIMATE]`,
"time ... was not measured here"); M3's README repeats it as "2–6 TFLOP/s `[ESTIMATE]`
(M2's range for this machine)". Every lab was executed in a CPU-only container. "Measured"
and `[ESTIMATE]` side by side is a contradiction; the number is an estimate.

**Resolution in M5.** M5 build Stage 1 (`bench/ceilings.py`) measures the Mac's achieved
matmul FLOP/s, copy bandwidth and per-kernel overhead; that becomes the first measured
figure, recorded in `REPO.md` at M5's close. (The M4 lab text was fixed in M5's README.)

---

## E2 — "A decode step is compute-bound" is corrected without its condition

**Where.** M2 chapter, Common misconceptions: "**A decode step is compute-bound.** It reads
every weight and the whole cache to produce one token; its time is bytes moved divided by
bandwidth. That is why cache size, not FLOPs, drives the attention-variant lineage (§7.2)."

**Should say.** Add the condition: "...its time is bytes moved divided by bandwidth — at batch
sizes below the accelerator's ridge point. Batching makes the weight reads shared: above the
ridge-point batch (about 295 sequences at 16-bit on an H100, derived in M5) the weight-reading
part of the step becomes compute-bound, while the cache-reading part stays bandwidth-bound at
any batch, because each sequence reads its own cache."

**Why.** As written, the correction is unconditional, but M5's objective 3 derives the batch
size at which a decode step becomes compute-bound — the M2 sentence denies that such a batch
exists. Ridge point for an H100 SXM: 989 TFLOP/s dense bf16 ÷ 3.35 TB/s ≈ 295 FLOP/byte
(NVIDIA H100 datasheet; dense = half the listed sparse figure). The cache term's ceiling on
arithmetic intensity, which keeps small multi-head models bandwidth-bound even at large batch,
is worked in M5 step 17.

---

## E3–E8 — corrections made to the M5 chapter during M5's build

These six were found while building and executing the M5 lab, and were applied to the M5
chapter in place at the time (source: `M5/STATE.md`, build turns G and H). They are logged
here because M5's close, which was to record them, did not happen before M6 started.

- **E3 — file name.** The chapter named the streaming server `serve/http.py`. The file as
  built is `serve/http_server.py`.
- **E4 — a cache-budget count.** 9,048 → **9,047** (`tests/test_roofline.py` asserts the
  steps 9–13 budgets 931, 926, 9,047 and 9,000).
- **E5 — step 7's 890 kernels.** The count came from counting every profiler event, which
  double-counts copies nested inside composite operations. The chapter now discloses this
  against `bench/roofline.py::count_kernels`: at `s110m`, 760 operations for a `model.forward`
  decode pass and 787 for `serve/forward.py::forward_step` at any batch from 2.
- **E6 — how the overhead term composes.** On an accelerator, operation launches are
  asynchronous, so time = max(F/Π, B/W, n_k·t_k). On a CPU the same cores issue each operation
  and then do its work, so nothing overlaps: time = n_k·t_k + max(F/Π, B/W). Without the split,
  CPU predictions were 40–60% low at small batch.
- **E7 — the gather's traffic.** This build gathers each row's keys into a contiguous buffer:
  read the cache, write the copy, read the copy — three times the cache bytes a PagedAttention
  kernel moves. Stage 5 predicts with 3 reads and prints the ideal 1 beside it.
- **E8 — step 36's throughput.** 403,419 → **403,446** output tokens/s: the prefill share had
  been rounded to 27.5 µs before it was used. Open: the code comment in
  `bench/cost.py::step36_table` still reads "403,419"; M6's build corrects the comment (the
  computed value was always 403,446, and `tests/test_cost.py` asserts it).

---

## E9 — "s110m cannot hold a tool schema" conflates two failures

**Where.** M4 chapter, step 21, Example, the "In the repo" line: "a tool loop is M8's harness,
and the M8 break (the curriculum's) is that `s110m` cannot hold a tool schema".

**Should say.** "a tool loop is M8's harness; `s110m` was never trained on tool trajectories
(this step is not built), so it cannot choose, sequence or recover from tool calls. A
well-formed call, by contrast, can be enforced at decode time by M5's format mask (M5 steps
30–31) — the same mechanism as a hosted API's strict tool mode."

**Why.** "Cannot hold a schema" reads as "cannot emit a schema-valid call", which is false
for any model served with a constrained-decoding mask: M5 built that mask, and the M5 chapter
(steps 30–31) shows JSON schemas compile to automata or grammars. What no mask supplies is the
choice of tool and arguments and recovery from a bad result; those come from tool-use
post-training (M4 steps 21–23). M8 exercise 4 measures the split by running `minigpt` behind
the harness with the mask off and on. Found in M8 research (contradiction C1 with the
curriculum's build-thread text, approved 2026-11-13).

---

## E14 — "The lag is about four months" is one measurer's figure, and its cause is contested

**Where.** M4 chapter, step 28, Why: "the measured distance has been about four months since
January 2026 ... Distillation *sets the lag's length* ... The lag is the time distillation takes,
not the gap distillation leaves ... the measured lag is months and roughly stable, which is
distillation's signature." Step 28 Terms (capability index). M4 Summary, claim 17, which
repeats the four-month figure.

**Should say.** "Measured lags in 2026 depend on the measurer: about four months on Epoch AI's
Capabilities Index (average of the best open and closed models, January–May 2026); about eight
months for DeepSeek-V4-Pro on CAISI's pre-committed suite with two held-out benchmarks (1 May
2026); about two months on DeepSeek's own chosen benchmarks; four months (CAISI) and six to seven
(Epoch) for GLM-5.3 on cyber tasks. The frontier's compute lead causes the lag; distillation
shortens it. That the lag's stability is distillation's signature is one interpretation
`[CONTESTED]`: open labs' own efficiency, restricted closed releases lowering the visible
frontier, and public-benchmark contamination fit the same data."

**Why.** M4 presented Epoch's figure as *the* lag and the stability as distillation's
signature. M13 research found an independent government measurement of the same quantity at
twice the figure, a per-domain spread for a single model, and no measurement that separates
distillation from the competing explanations. The causal correction in M4 (compute causes the
lag; distillation shortens it) stands. Sources: NIST CAISI, *CAISI Evaluation of DeepSeek V4
Pro*, 1 May 2026; Epoch AI, *Open models lag state-of-the-art closed models by 4 months*,
29 May 2026; NIST CAISI, *CAISI's Assessment of Z.ai's GLM-5.3 Cyber Capabilities*,
17 September 2026. M13 Step 3 now carries the full treatment. Found in M13 research
(contradiction C1, approved 2026-11-13).
