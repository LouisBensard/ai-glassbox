<!--
How to merge: this is the M7 section of README.md. Paste everything below the line into README.md:
  1. the table row into the module table (and mark M7 as current);
  2. the "M7 files" block under "File tree";
  3. the "M7 lab" section above "# M5 lab".
README.md is shared with the modules written in parallel (M6, M8), so M7 ships its section
instead of replacing the file. WALKTHROUGH.M7.md is merged the same way.
-->

| M7 — Evaluation | `M7-evaluation.md` | [M7 lab](#m7-lab--evaluation) | **current: start at M7 Stage 0** |

## M7 files (add to the File tree)

```
eval/
  items.py          the item record; probes, M4's generator (distinct=), GSM8K; prompts_only     M7 §7.1, steps 1-2
  data_eval.py      M7 Stage 0: the GSM8K fetch command; GSM8K-format synthetic stand-ins          M7 steps 5, 7-8
  explore_eval.py   M7 Stage 0: probes, M4's held-out set (repeats, twins), GSM8K, explored        M7 steps 5-6, 19
  runner.py         M7 Stage 1: P_k(x), generation, run manifests                                 M7 steps 1, 3, 20
  scorers.py        M7 Stage 2: marking rules, aggregates, pass@k, multiple choice                M7 steps 1-4
  score_probes.py   M7 Stage 2: the probe report marked by rule, with intervals                   M7 §0, §6.1
  stats.py          M7 Stage 3: SE, Wilson/Beta, coverage, paired exact test, clusters, MDE, Holm  M7 steps 4, 16-22
  contamination.py  M7 Stages 0, 4: twins, n-grams, MinHash, Min-K%, order test, fresh gap        M7 steps 5-9
  judge.py          M7 Stage 5: Anthropic judge (stdlib HTTP), StubJudge, both orders             M7 steps 10-12, 23
  calibrate.py      M7 Stages 5, 7: flip rate, padding, length control, self-preference, κ        M7 steps 10-13
  label.py          M7 Stage 7: blinded labelling passes, adjudication, agreement, step 12        M7 steps 12, 23
  arena.py          M7 Stage 8: Bradley-Terry, Elo, bootstrap, best-of-N, the mini-arena          M7 steps 14-15
  report.py         M7 Stage 8: the family declared first; exact tests, Holm, MDE, flags          M7 steps 18-22, §7.3
  traced_pass.py    M7 traced pass: one problem through every file                                infrastructure
  golden/
    PROTOCOL.md     how the sixty items are written and labelled                                  M7 §7.1, step 23
    examples.jsonl  five public example items (never part of a golden set)                        M7 §7.1
    draft.py        M7 Stage 6: arithmetic drafted twin-free from a secret seed; TODO skeletons   M7 §7.1, step 6
    validate.py     M7 Stage 6: the eleven rules a golden set must pass                           M7 §7.1, §7.2
    private/        git-ignored: items, labels, agreement (never published)                       M7 §7.1
.env.example        ANTHROPIC_API_KEY placeholder; copy to .env (git-ignored)                     —
.gitignore          .env, eval/golden/private/, eval_out/, eval_out_smoke/, data and checkpoints  —
```

New in M7: everything under `eval/`, `tests/test_eval_{data,items,scorers,stats,contamination,judge,golden}.py`,
`.gitignore`, `.env.example`, `README.M7.md`, `WALKTHROUGH.M7.md`. Modified: `run_smoke.sh` (M7 block,
`m7` switch, between `# ===== M7` markers), `requirements.txt` (comments only). **No inherited source
file changed.** M7 reads M4's checkpoints with `posttrain/common.py::load_checkpoint`, generates with
M2's `sample.generate` through the same call as M4's `posttrain/measure.py::greedy_complete`, marks
arithmetic with M4's `verifiers/arithmetic.py` (`parse_answer`, `verify_exact`, `verify_lenient`,
`split_of`), and reuses M3's MinHash from `explore_fineweb.py`. M7 needs no new package.

---

# M7 lab — Evaluation

**What the lab does.** Takes M4's four checkpoints (base, SFT, DPO, GRPO) and measures them the
way chapter M7 says a number has to be measured. Stage 0 looks at the evaluation data. Stages 1–3
build the harness: the runner and its manifests, the marking rules, the statistics. Stage 4 runs
the contamination tests, each with a positive control. Stage 5 measures a judge's biases. Stages 6–7
build and label the private golden set. Stage 8 writes the report, with the comparison family
declared before any output is read, and runs a small arena. Nothing in M7 trains a model, except the
short fine-tunes that plant contamination with a known answer in Stage 4.

**Which checkpoints.** Real path: `runs_fw/ckpt_s110m.pt` (M3's base) and M4's
`posttrain/ckpt_{sft,dpo,grpo}.pt`, with `data_fw/tokeniser.json`. Smoke path: M3's
`runs_fw_smoke/ckpt_fit_e.pt` and M4's `posttrain_smoke/ckpt_{sft,dpo,grpo}.pt` (`fit_e`, 295,488
parameters, context 64, 512-entry vocabulary) with `data_fw_smoke/tokeniser.json`. Stages 4 and 7
also read M4's training data (`data_pt/alpaca.parquet`, `data_pt/ultrafeedback_train_prefs.parquet`)
and M3's corpus (`data_fw/shards/*.parquet`).

**Where it runs.** Everything on the Mac (curriculum compute: CPU for most stages, one consumer GPU
for running the checkpoints). No rental is needed. Device selection is automatic (`cuda` → `mps` →
`cpu`); `--device cpu` on `eval/runner.py` is the fallback if an MPS operation fails.

**The judge, and the API key.** Stages 5, 7 and 8 can use a real judge, `claude-sonnet-5-5`, with
`claude-haiku-5-5` as the second writer in step 12's self-preference test. Both are Claude models,
so step 12 measures the judge against a sibling: the same-family caveat stands, and no second
vendor is used.
- **Setting the key.** `cp .env.example .env`, then put your key after `ANTHROPIC_API_KEY=` in `.env`
  (or export `ANTHROPIC_API_KEY` in the shell). `.gitignore` lists `.env`; `tests/test_eval_items.py`
  checks that it does. The key is sent only in the `x-api-key` header to `https://api.anthropic.com/v1/messages`,
  and is never written to a log, manifest or output file.
- **Without a key, nothing crashes.** Every judge stage prints `SKIP real judge: no ANTHROPIC_API_KEY …`
  and runs `StubJudge`, a deterministic stand-in with planted position, length and self-preference
  biases. Its numbers test the measurement code, not any model.
- **Cost** `[ESTIMATE]`. Rates checked 14 November 2026 in published reports of Anthropic's price list:
  Sonnet 5.5 $2 / $10 per million input / output tokens; Haiku 5.5 $0.10 / $0.50 for prompts up to
  100,000 tokens. Stage 5 makes at most ~600 calls of ~150 input tokens and ~5 output tokens; Stage 7
  adds ~100 grading calls and 80 short generations; Stage 8's arena at most ~720 calls. The whole lab
  costs well under $1 at those rates. Re-check the prices before relying on them.

**What was executed here, and what was not.** The container that built this lab is a 2-core CPU with
no GPU and no API key. Every stage ran on the smoke path (`./run_smoke.sh m7`, 14 November 2026,
3 minutes 8 seconds), and the output blocks below are excerpts of that run's log: lines are left out,
never edited. Stage 0 also ran on the **real GSM8K test file**, which GitHub serves to the container.
Not executed here:
- the real checkpoints;
- the MPS path;
- the real judge against the live API. Its client code was executed against a local stand-in server
  in `tests/test_eval_judge.py`, which checks the headers, the body and the reply parsing;
- a person's labelling passes (Stage 7 ran with `--simulate`, a declared rule plus noise);
- a written golden set (Stages 6–8 ran on the smoke template bank).

**Chapter numbers against your numbers.** The chapter's running example is illustrative and says so;
these stages measure yours. Three of the chapter's numbers were measured here and agree: base 9,
SFT 27, DPO 15 and GRPO 24 correct out of M4's 150 smoke draws, and 96 (real) and 71 (smoke)
commuted twins. The rest are yours to measure.

| Stage | Purpose | Gate |
|---|---|---|
| 0 | the evaluation data, explored | counts printed; `tests/test_eval_data.py` (4), `tests/test_eval_items.py` (13) |
| 1 | the runner and its manifests | greedy accuracy equals M4's printed held-out exact-match for every checkpoint |
| 2 | the marking rules | three-rule table, pass@k per item, probe report marked; `tests/test_eval_scorers.py` (9) |
| 3 | the statistics | `stats.py --chapter` reproduces Part 6; exact coverage = simulation ± 0.01; `tests/test_eval_stats.py` (11) |
| 4 | contamination, with positive controls | planted items found, none of the unplanted; planted AUC > 0.9; planted order p̂ = 1/(R+1); `tests/test_eval_contamination.py` (10) |
| 5 | the judge's biases | planted γ recovered within 3 SE; flip rate = predicted; `tests/test_eval_judge.py` (14) |
| 6 | the golden set | `validate.py`: eleven PASS lines and the file's SHA-256 |
| 7 | labelling, agreement, self-preference | both passes complete, ≥ 24 h apart; κ printed; SP and its p printed |
| 8 | the report and the arena | every adjacent pair's exact p and Holm decision printed; `tests/test_eval_golden.py` (18) |

---

## M7 Stage 0 — Data: the evaluation sets, explored

**Purpose.** Look at every item set before any model touches it: what is in it, how big it is, and
what will go wrong when it is scored.

**Files.** `eval/data_eval.py`, `eval/explore_eval.py`, `eval/items.py`, `eval/contamination.py`
(`canonical`, `canonical_twins`, `expected_twin_rate`), `tests/test_eval_data.py`, `tests/test_eval_items.py`.
Chapter M7 §0, §7.1, steps 5, 6 and 19.

**Data.**

| set | source | size | licence |
|---|---|---|---|
| GSM8K test split | `openai/grade-school-math`, `grade_school_math/data/test.jsonl` | 1,319 problems, 0.75 MB | MIT |
| the probe set | `probes/prompts.txt` (M3, hash-pinned) | 20 prompts | — |
| C: M4's held-out arithmetic | `verifiers/arithmetic.generate(n, seed=12345, split="heldout")` | generated | — |

The same GSM8K problems are on Hugging Face as parquet (`openai/gsm8k`); the GitHub file is the
authors' original and the one used here.

```bash
python eval/data_eval.py --print-fetch                 # prints the commands below
mkdir -p data_eval
curl -L -o data_eval/gsm8k_test.jsonl https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl
python eval/explore_eval.py --gsm8k data_eval/gsm8k_test.jsonl
python eval/items.py --make generator --n 150 --seed 12345 --max-operand 99 --out eval_out/items_c150.jsonl
python eval/items.py --make generator --n 200 --seed 12345 --max-operand 99 --out eval_out/items_m4_200.jsonl
python -m pytest tests/test_eval_data.py tests/test_eval_items.py -q
```

The 200-draw file is what M4's stages evaluated (`--eval-n` defaults to 200). Stage 1 checks against
it. Its first 150 draws are C's 150: the generator draws in sequence, so a shorter call returns a
prefix of a longer one.

**Executed in-container: the real GSM8K file; the generator in the smoke configuration (operands ≤ 10).**

```text
== probes ==
file probes/prompts.txt  sha256 1e8433b4c8b2dee5af8dfcd33b9fb222664aeeb0b60d22919468cf116a123a88
keyed 10: A1 A2 A3 A4 A5 I3 I4 F1 F3 F4
checkable by a format rule 2: F2 F5
open (rubric or judge only) 8: C1 C2 C3 C4 C5 I1 I2 I5
prompt length in words: min 4, median 9.0, max 21; prompts with >= 13 words: 4 of 20

== generator: M4's held-out set, n=150, seed=12345, operands <= 10 (times <= 12) ==
draws 150, distinct problems 44; by operator (draws): {'-': 67, 'times': 51, '+': 32}
distinct by operator: {'-': 15, 'times': 20, '+': 9}
most repeated: 10 - 0 x8, 4 + 9 x7, 5 + 3 x7
commuted twin in M4's training split: 71 of 150 draws (0.473); step 6's formula q(1-h) = 0.611 x 0.9 = 0.550
  on a 2,000-draw held-out sample: 1010 (0.5050)
prompt length in normalised words (step 5: punctuation stripped, so '+' and '-' drop out): 6–7  (no 13-grams: step 5's scan cannot see these items)

== gsm8k: data_eval/gsm8k_test.jsonl ==
problems 1319, size on disk 0.75 MB, sha256 3730d312f6e34405…
question length in words: min 15, median 43, mean 46.3, max 164; with >= 13 words: 1319 (100.0%)
final answers: 14 written with a thousands separator, 0 non-integer, 2 negative; largest 2880000
worked solutions: 4282 calculator annotations <<…>> in total; lines before '####': median 3, max 11
```

The same script on the real configuration (`--max-operand 99`, the default), also executed here:
`draws 150, distinct problems 105`; times 62 / + 55 / − 33 draws over 20 / 54 / 31 distinct problems;
`5 times 6 x8`; 96 of 150 draws with a commuted twin (0.640); 1,155 of 2,000 (0.5775); formula 0.574.

**What to notice.**
- **The probe set is ten questions with a key, two with a checkable shape, and eight essays** (§0).
- **C's 150 problems are 105 distinct problems**: M4's generator draws with replacement, and its
  held-out multiplication pool holds 20 problems (errata E13). On the smoke path the 150 draws are
  the entire 44-problem pool. Stage 3 shows what this does to a significance test.
- **Most held-out problems have their reversed form in training** (step 6). The formula's 0.574 is
  what a large pool gives; the 150 draws give 0.640 because those few multiplication problems repeat.
- **C's items have no 13-grams**, so step 5's scan cannot see them; every GSM8K question has some.
- **GSM8K writes 14 answers with thousands separators** (`#### 1,000`). `items.py::parse_gsm8k_answer`
  strips them; a parser that did not would mark those keys unreadable.

**Gate.** The counts print; `17 passed` (4 + 13). The tests pin the twin counts (96 real, 71 smoke,
1,155 of 2,000), the 105 distinct problems, and the runner's two promises: it never sees a key, and
its greedy output equals M4's `greedy_complete`.

---

## M7 Stage 1 — The runner and its manifests

**Purpose.** Run each checkpoint on an item file and record everything that decides the number:
checkpoint hash, stage, tokeniser hash, item-file hash, harness version, hash of the eval code,
exemplars, decoding settings, seeds, budget, device and library versions (step 20's run manifest).

**Files.** `eval/runner.py` (`build_prompt`, `arithmetic_exemplars`, `stable_seed`, `complete`,
`run`, `load_run`, `continuation_logprobs`, `next_token_probs`, `code_hash`). Chapter steps 1, 3
and 20.

**Compute.** One greedy run of `s110m` over 200 problems at 16 new tokens: about a minute on the
Mac `[ESTIMATE]`; five samples per problem about five minutes.

```bash
T=data_fw/tokeniser.json
for s in base:runs_fw/ckpt_s110m.pt sft:posttrain/ckpt_sft.pt dpo:posttrain/ckpt_dpo.pt grpo:posttrain/ckpt_grpo.pt; do
  n=${s%%:*}; c=${s#*:}
  python eval/runner.py --checkpoint $c --tokeniser $T --items eval_out/items_m4_200.jsonl --out eval_out/runs/${n}_m4 --max-new 16
  python eval/scorers.py --run eval_out/runs/${n}_m4 --items eval_out/items_m4_200.jsonl | tail -1     # Stage 1's gate
  python eval/runner.py --checkpoint $c --tokeniser $T --items eval_out/items_c150.jsonl --out eval_out/runs/${n}_greedy --max-new 16
done
for s in dpo:posttrain/ckpt_dpo.pt grpo:posttrain/ckpt_grpo.pt; do
  n=${s%%:*}; c=${s#*:}
  python eval/runner.py --checkpoint $c --tokeniser $T --items eval_out/items_c150.jsonl --out eval_out/runs/${n}_t0.8x5 --max-new 16 --samples 5 --temperature 0.8
  python eval/runner.py --checkpoint $c --tokeniser $T --items eval_out/items_c150.jsonl --out eval_out/runs/${n}_2shot --max-new 16 --shots 2
  python eval/runner.py --checkpoint $c --tokeniser $T --items eval_out/items_c150.jsonl --out eval_out/runs/${n}_b8 --max-new 8
done
```

**Smoke path (executed; `./run_smoke.sh m7` uses `eval_out_smoke/`, 1-shot for the 64-token context):**

```text
base: 150 items, 150 outputs -> eval_out_smoke/runs/base_greedy/outputs.jsonl (+ manifest.json)
  greedy       0.060  (9.0 of 150)
sft: 150 items, 150 outputs -> eval_out_smoke/runs/sft_greedy/outputs.jsonl (+ manifest.json)
  greedy       0.180  (27.0 of 150)
dpo: 150 items, 150 outputs -> eval_out_smoke/runs/dpo_greedy/outputs.jsonl (+ manifest.json)
  greedy       0.100  (15.0 of 150)
grpo-exact-kl0.04: 150 items, 150 outputs -> eval_out_smoke/runs/grpo_greedy/outputs.jsonl (+ manifest.json)
  greedy       0.160  (24.0 of 150)
```

These are M4's smoke AFTER lines to the digit: 0.060, 0.180, 0.100, 0.160. A manifest, abridged:

```text
"checkpoint_sha256": "218bb669…", "stage": "grpo-exact-kl0.04", "parent": "posttrain_smoke/ckpt_dpo.pt",
"tokeniser_sha256": "fcce5d67…", "items_sha256": "0837d178…", "harness_version": "m7-eval/1",
"eval_code_sha256": "…", "shots": 0, "decoding": {"greedy": true, "samples": 0, "max_new": 16, "stop": "<|eot|>", …},
"device": "cpu", "torch": "2.14.1+cu130", "n_prompts_too_long": 0
```

**What to notice.**
- **A prompt that does not fit is never truncated.** On the smoke model (context 64), 0-shot prompts
  are 22–26 tokens, 1-shot 48–52 and 2-shot 74–78. A 2-shot run puts all 150 prompts past the
  context: the runner prints `WARNING: 150 of 150 prompts do not fit…` and records
  `n_prompts_too_long`. `s110m`'s context is 512, so use `--shots 2` there.
- **Samples do not move when items are added or reordered.** Each (seed, item) pair gets its own
  random generator (`stable_seed`); a test checks it.
- **What "merely ran" looks like.** A greedy accuracy that differs from M4's printed one by even one
  problem. The harness then differs from M4's: a different item file, tokeniser or budget, or a
  template change. The manifest tells you which.

**Gate.** For each checkpoint, the greedy accuracy on `items_m4_200.jsonl` equals the held-out
exact-match in M4's AFTER line for that stage, to three decimals.

---

## M7 Stage 2 — The marking rules

**Purpose.** Mark the same outputs three ways, and from many samples four ways. Mark the probe report
by rule. Mark one item with step 1's three multiple-choice methods.

**Files.** `eval/scorers.py` (`normalise`, `exact_string`, `first_integer`, `lenient`, `format_json`,
`format_lines`, `score_item`, `aggregate`, `pass_at_k`, `score_multiple_choice`),
`eval/score_probes.py`, `tests/test_eval_scorers.py`. Chapter §0, steps 1–4.

```bash
I=eval_out/items_c150.jsonl
python eval/scorers.py --runs eval_out/runs/dpo_greedy eval_out/runs/grpo_greedy --items $I     # step 2's table
python eval/scorers.py --run eval_out/runs/dpo_t0.8x5 --items $I                                # step 3's four numbers
python eval/scorers.py --run eval_out/runs/grpo_t0.8x5 --items $I
python eval/scorers.py --run eval_out/runs/dpo_2shot --items $I | tail -1                       # step 1's exemplars
python eval/scorers.py --run eval_out/runs/grpo_2shot --items $I | tail -1
python eval/scorers.py --runs eval_out/runs/dpo_b8 eval_out/runs/grpo_b8 --items $I             # step 3's budget
python eval/score_probes.py --checkpoints runs_fw/ckpt_s110m.pt posttrain/ckpt_{sft,dpo,grpo}.pt --tokeniser data_fw/tokeniser.json --stats
python eval/scorers.py --mc-demo --checkpoint posttrain/ckpt_grpo.pt --tokeniser data_fw/tokeniser.json
python -m pytest tests/test_eval_scorers.py -q
```

**Smoke path (executed):**

```text
| rule | dpo | grpo-exact-kl0.04 | last − first |
|---|---:|---:|---:|
| exact | 15 | 24 | +9 |
| first_integer | 15 | 24 | +9 |
| lenient | 15 | 24 | +9 |
dpo ..., decoding {'greedy': True, 'samples': 5, 'temperature': 0.8, 'top_p': 1.0, 'seeds': [1, 2, 3, 4, 5], ...}
  greedy       0.100  (15.0 of 150)
  per_sample   0.092  (13.8 of 150)
  maj@5        0.107  (16.0 of 150)
  pass@5       0.200  (30.0 of 150)
  greedy       0.013  (2.0 of 150)          <- 1-shot
grpo-exact-kl0.04 ...
  greedy       0.160  (24.0 of 150)
  per_sample   0.144  (21.6 of 150)
  maj@5        0.167  (25.0 of 150)
  pass@5       0.307  (46.0 of 150)
  greedy       0.013  (2.0 of 150)          <- 1-shot
| set | base | sft | dpo | grpo-exact-kl0.04 |
| arithmetic (A1–A5) | 0 / 5 | 0 / 5 | 0 / 5 | 0 / 5 |
| keyed, all 10 | 0 / 10 | 1 / 10 | 1 / 10 | 1 / 10 |
probe A1 as a four-option item, grpo-exact-kl0.04 checkpoint, zero-shot; key A (9)
  letter   p: A 0.0001, B 0.0000, C 0.0001, D 0.0000        chosen A (9)    marked ✓
  option   Σlog p: A -10.15, B -7.19, C -2.93, D -2.35      chosen D (12)   marked ✗
  generate ' 17'                                            chosen none     marked ✗
9 passed
```

**What to notice.**
- **On smoke, the three rules agree.** Every smoke output is a number and a stop (the longest is 16
  characters), so there is nothing for the rules to disagree about. Step 2's disagreement needs
  outputs that run on; look for it in `s110m`'s outputs and in the probe report.
- **pass@5 is about twice greedy.** Computed per item it is 0.307, not the 1 − (1 − 0.144)⁵ = 0.54
  that the averaged formula would give (step 3).
- **One exemplar collapses both checkpoints to 2 of 150.** They answer ` 12` to 96 (DPO) and 117
  (GRPO) of the problems. That is step 1's point at its most extreme: the exemplar is text these
  models were never trained to read past.
- **The multiple-choice methods disagree on one item**, as in step 1. Here, though, the letter method's
  "win" compares probabilities of about 1 in 10,000: the smoke model never learned letters, and its
  pick is noise. On `s110m`, look at whether the letter probabilities are far from zero before
  reading the letter column.
- **The probe set marked by rule:** 0 of 5 arithmetic for every smoke checkpoint, with intervals of
  [0, 0.434]. Prompt A3 is 72 tokens and does not fit the smoke context; it is reported, not truncated.
- **What merely-ran looks like.** pass@k equal to per-sample accuracy: the samples were all identical,
  because the temperature was 0 or the seed was shared across samples.

**Gate.** The tables print; `9 passed`. The tests check: DPO's A1 completion marked 0 / 0 / 1 by the
three rules; `merci beaucoup` and `1,2,3,4,5` failing strict matching and passing with
`prefix` / `ignore_space` (step 4's scorer-made broken items); pass@k per item, never from the mean;
majority-vote ties; and the three multiple-choice methods.

---

## M7 Stage 3 — The statistics

**Purpose.** Recompute every number in Part 6, check the interval rules' coverage exactly and by
simulation, then put the checkpoints' comparisons through the paired exact test, with repeats
counted once.

**Files.** `eval/stats.py`, `tests/test_eval_stats.py`. Chapter steps 4, 16–22, §6.1. Standard
library only: binomial tails summed in log space, Beta quantiles by bisection on the incomplete beta
function.

```bash
python eval/stats.py --chapter
python eval/stats.py --coverage --simulate 20000
python eval/stats.py --compare eval_out/runs/{base,sft,dpo,grpo}_greedy --items eval_out/items_c150.jsonl --cluster-by-problem
python -m pytest tests/test_eval_stats.py -q
```

**Smoke path (executed; the chapter's value in brackets):**

```text
step 18  b 14 c 5: Δ 0.060 [0.060]  paired SE 0.0286 [0.0286]  z 2.09 [2.09]  p 0.036 [0.036]  Wald [0.004, 0.116] [0.004, 0.116]
         McNemar z 2.06 [2.06]  exact p 0.0636 [0.0636]  θ 0.737 CP [0.488, 0.909] [0.488, 0.909]  Δ ∈ [-0.003, 0.103] [−0.003, 0.103]
step 19  p̄ 0.1333 [0.133] pass@5 0.309 [0.309] Var 0.0506 [0.0506] ρ 0.438 [0.438] DE 2.75 [2.75] naive 0.0124 [0.0124] clustered 0.0206 [0.0206] N_eff 273 [273] floor 0.0184 [0.0184]
step 22  Holm adjusted 0.00036 / 0.01500 / 0.06360 [0.00036 / 0.015 / 0.064]  decisions reject reject retain [reject reject retain]
| n | a | wald | wilson | clopper-pearson | jeffreys |
| 5 | 0.2 | 0.666 (sim 0.668) | 0.942 (sim 0.942) | 0.993 (sim 0.994) | 0.942 (sim 0.942) |
| 150 | 0.1 | 0.926 (sim 0.927) | 0.960 (sim 0.960) | 0.972 (sim 0.972) | 0.944 (sim 0.944) |
| comparison | b vs c | both right | Δ | paired SE | exact p | Holm-adjusted | decision |
| base→sft | 24 vs 6 | 3 | +0.120 | 0.0352 | 0.001431 | 0.002862 | reject |
| sft→dpo | 0 vs 12 | 15 | -0.080 | 0.0222 | 0.0004883 | 0.001465 | reject |
| dpo→grpo-exact-kl0.04 | 11 vs 2 | 13 | +0.060 | 0.0235 | 0.02246 | 0.02246 | reject |
clusters = distinct problems: 150 draws, 44 distinct (greedy marks are identical within a cluster)
  grpo-exact-kl0.04 accuracy 0.160  naive SE 0.0299  clustered SE 0.0573  DE 3.66  N_eff 41
the same family on the 44 distinct problems (one pair per problem)
| base→sft | 4 → 10 of 44 | 9 vs 3 | 0.146 | 0.375 | retain |
| sft→dpo | 10 → 6 of 44 | 0 vs 4 | 0.125 | 0.375 | retain |
| dpo→grpo-exact-kl0.04 | 6 → 8 of 44 | 3 vs 1 | 0.625 | 0.625 | retain |
11 passed
```

**What to notice.**
- **The same three comparisons reject on the 150 draws and retain on the 44 problems.** Repeats add
  marks but no new problems. As evidence about unseen problems, the honest count is the distinct
  one (step 19, "Repeated draws"). On the real configuration the 150 draws are 105 problems; your
  output shows how much of each gap survives.
- **The exact coverage matches the simulation** to within 0.004 in every cell. The Wald interval's
  0.666 at five items is a property of the rule, not of a sample.
- **Every Part 6 number reproduces** from the code. That includes the §6.1 unpaired MDE of 0.093
  (9.3 points), which the chapter originally gave as 8.4, the table's value for two models at 0.9.

**Gate.** Every `--chapter` value equals its bracket; the simulated coverage is within 0.01 of the
exact value; `11 passed`. The tests check the guided derivation's result against the paired SE
from the definition, betainc against the binomial tail, and the clustered SE against the spread of
the mean over 300 simulated experiments.

---

## M7 Stage 4 — Contamination, with positive controls

**Purpose.** Run each of Part 3's tests on M4's data, each next to a case whose answer is known.
A test that cannot find what was planted cannot be trusted to have found nothing.

**Files.** `eval/contamination.py`, `explore_fineweb.py` (M3's MinHash, reused unchanged),
`tests/test_eval_contamination.py`. Chapter steps 5–9.

**Compute** `[ESTIMATE]`, Mac:
- the full n-gram scan of the two FineWeb-Edu shards (about 1.5 billion words): 40–90 min on the CPU
  (400,000 words/s were measured in-container);
- Alpaca and UltraFeedback: a minute;
- Min-K% with the positive control: a few minutes on MPS;
- the order test on all 1,319 questions at R = 99: 20–60 min on MPS.

`--max-docs` and `--n-items` give partial runs.

```bash
I=eval_out/items_c150.jsonl; G=data_eval/gsm8k_test.jsonl; T=data_fw/tokeniser.json; B=runs_fw/ckpt_s110m.pt
python eval/contamination.py twins --items $I --runs eval_out/runs/{base,sft,dpo,grpo}_greedy                       # steps 6, 9
python eval/contamination.py ngram --items-gsm8k $G --fineweb data_fw --alpaca data_pt/alpaca.parquet \
    --ultrafeedback data_pt/ultrafeedback_train_prefs.parquet --smoke-corpora generator --log-every 100000         # step 5
python eval/contamination.py plant --items-gsm8k $G --base-corpus data_fw --max-docs 20000                         # step 5's control
python eval/contamination.py mink --checkpoint $B --tokeniser $T --items-gsm8k $G                                  # step 7
python eval/contamination.py order --checkpoint $B --tokeniser $T --items-gsm8k $G --R 99 --plant-shards 2         # step 8
python -m pytest tests/test_eval_contamination.py -q
```

**Smoke path (executed; the real GSM8K questions against the smoke corpora and the smoke base model):**

```text
| checkpoint | set | twin: correct / n | no twin: correct / n | Δ = twin − no twin | Newcombe 95% |
| dpo | draws | 10 / 71 (0.141) | 5 / 79 (0.063) | +0.078 | [-0.021, +0.183] |
| grpo-exact-kl0.04 | draws | 15 / 71 (0.211) | 9 / 79 (0.114) | +0.097 | [-0.021, +0.218] |
| grpo-exact-kl0.04 | distinct | 6 / 24 (0.250) | 2 / 20 (0.100) | +0.150 | [-0.089, +0.362] |
1319 GSM8K questions, 46,295 13-grams (0 questions too short to test)
fineweb            12,000 docs      4,248,609 words | dirty: any hit 0 (0.00%), f >= 0.8 0 (0.00%)
generator          18,138 docs        127,115 words | dirty: any hit 0 (0.00%), f >= 0.8 0 (0.00%)
| planted as | items | any-hit dirty | f >= 0.8 dirty | mean f |
| verbatim | 10 | 10 | 10 | 1.00 |
| partial | 10 | 10 | 0 | 0.34 |
| numbers_changed | 10 | 10 | 0 | 0.25 |
| reworded | 10 | 0 | 0 | 0.00 |
| never planted (false positives) | 1269 | 0 | 0 | 0.000 |
| planted as | items | candidate (J >= 0.3) | flagged (J >= 0.75) | mean J of candidates |
| verbatim | 10 | 10 | 10 | 1.00 |
| numbers_changed | 10 | 3 | 0 | 0.63 |
positive control: 40 items, fine-tune on 20 for 3 epochs at lr 0.0003 (loss per epoch 5.665, 4.386, 3.733)
  mean MinK planted -12.78 -> -6.06; held -12.76 -> -7.09
  AUC planted vs held: before 0.45, after 0.99 (95% bootstrap [0.95, 1.00])
the real question: 200 published questions vs the same questions with every number changed, unmodified checkpoint: AUC 0.54 (95% bootstrap [0.48, 0.59])
  unmodified: S_0 -237956.3, mean S_r -237836.2, p̂ = 0.90
  positive control: fine-tuned on the first 2 shard(s) in published order for 10 epochs (loss 4.49 -> 1.39); on those shards: S_0 -9511.0, mean S_r -9870.1, p̂ = 0.01
10 passed
```

**What to notice.**
- **The threshold decides "partial".** Partial copies are dirty under any-hit and clean at
  f ≥ 0.8 (step 5). Reworded copies pass both, and the 13-word scan cannot see them; no false
  positive appeared among 1,269 unplanted questions.
- **MinHash catches only near-verbatim records.** It flags verbatim copies and none of the
  number-changed ones (J 0.63, under 0.75). Its banding rarely proposes pairs below J ≈ 0.6 (M3
  step 4's flag curve). Adjudicating candidates is manual.
- **Fine-tuning moves held-out text too.** In the Min-K% control the held-out half rose from
  −12.76 to −7.09, because the model learned the questions' style. The planted half rose further,
  and the AUC measures that difference.
- **The unmodified model shows no Min-K% signal (AUC 0.54) and no order preference (p̂ = 0.90).** Both
  tests found their planted cases, so the silence means something here. On `s110m`, which trained
  on two FineWeb-Edu shards, read your numbers the same way.
- **Twin gap.** On smoke, every post-trained checkpoint does better on problems with a trained twin,
  and no interval excludes zero. GRPO's lead over DPO is +5 problems on twin draws and +4 on the
  others. The chapter's illustrative table put all of the gain on the twins; your real numbers
  decide.
- **What merely-ran looks like.** A positive control that does not separate (AUC near 0.5 after
  fine-tuning): too few epochs or too small a learning rate for this model. Raise `--epochs` before
  trusting any silence.

**Gate.**
- Every verbatim planting is found, and no never-planted item is.
- The planted Min-K% AUC is above 0.9.
- The planted order test gives p̂ = 1/(R + 1) = 0.01.
- `10 passed`. The tests check step 5's f = 7/13 on a half-copied item, `perturb_numbers` keeping
  digit counts, step 7's MinK arithmetic, step 9's Δ = 0.134 for the chapter's twin counts, and the
  order test reaching 1/(R + 1) after planted training.

---

## M7 Stage 5 — The judge's biases

**Purpose.** Measure a judge's position bias, its padding sensitivity and its length preference on
C's own pairs (steps 10–11). Before that, check that each measurement recovers a bias planted with a
known size.

**Files.** `eval/judge.py` (`AnthropicClient`, `AnthropicJudge`, `StubJudge`, `get_judge`,
`judge_both_orders`, `make_pairs`), `eval/calibrate.py` (`position_flip`, `length_shift`,
`length_controlled`, `recovery`, `report_stage5`), `tests/test_eval_judge.py`. Chapter §5.1, steps 10–11, §5.2.

```bash
cp .env.example .env && open -e .env           # put your key after ANTHROPIC_API_KEY=, save; .env is git-ignored
python eval/calibrate.py --recovery
python eval/judge.py --runs eval_out/runs/dpo_greedy eval_out/runs/grpo_greedy --items eval_out/items_c150.jsonl
python -m pytest tests/test_eval_judge.py -q
```

**Smoke path (executed, no key):**

```text
recovery, 3000 synthetic pairs, planted α = 0.55, γ = 0.065, no position bias:
  fitted α = 0.603 ± 0.041, γ = 0.0665 ± 0.0037  (flip rate 0.000, as planted: 0)
  with planted position bias β = 0.8: flip rate 0.323 (predicted: share of pairs with |L| < β = 0.323), π₁ = 0.661, b = +0.161
A = dpo, B = grpo-exact-kl0.04: 150 items, 57 with identical outputs, 93 pairs to judge (13 differ in correctness, 80 only in form)
SKIP real judge: no ANTHROPIC_API_KEY in the environment or .env — using StubJudge with planted biases instead. Its numbers test the measurement code, not any real model.
step 10 — both orders: f = 0.280, π₁ = 0.527, b = +0.027; patterns {'consistent': 67, 'other flip (a tie in one order)': 21, 'first slot both times': 5}
  debiased: A 30, B 37, tie 26 → W_A = 0.462; single order: A always first 0.543, B always first 0.376
  on the 13 correctness pairs: consistent 13, picked the right answer 13 (1.00 counting flips as failures); flips 0 of 13 there vs 26 of 80 on form-only pairs
step 11 — padding test: 62 of 67 consistent verdicts overturned, f_pad = 0.93
  length regression: mean Δℓ = +0.05 words; α = -0.159, γ = 0.159 ± 0.920 per word; W raw 0.462, W_LC = σ(α) = 0.460
14 passed
```

**What to notice.**
- **The fits recover what was planted.** γ comes back as 0.0665 ± 0.0037 against 0.065 planted, and
  the flip rate equals the share of pairs closer than the position bias. Position decides exactly
  the close pairs, which is step 10's observation, built in.
- **On smoke, length cannot be measured.** Every answer is one word, so γ's interval (± 0.92) says
  nothing. `s110m`'s answers vary in length; with the real judge, γ is the number to write down.
- **With the real judge, write down these five numbers:** f, π₁, the single-order swing, f_pad,
  and γ with its interval. Then apply §5.2's rule. C has a verifier, so the judge's verdicts belong
  in this lab as a measurement of the judge, and nowhere in C's evidence.
- **What merely-ran looks like.** `invalid` replies counted as ties: the judge did not answer with
  first, second or tie. Read the raw replies in `eval_out/judge/*.jsonl`. A different judge model
  may need the prompt (`PAIRWISE_PROMPT`, version `pairwise-v1`) changed. If you change it, the
  manifest's `prompt_version` must change too.

**Gate.** The recovery lines (γ within 3 standard errors of the planted value; flip rate equal to the
prediction), and `14 passed`. The tests check:
- the client against a local server: the `x-api-key` and `anthropic-version: 2023-06-01` headers,
  retries on 529, and a 401 reported without the key in the message;
- `.env` parsing, with the placeholder refused;
- the stub fallback's SKIP line;
- the chapter's step 10–13 numbers (f 0.35, π₁ 0.60, W 0.475 / 0.575 / 0.375; κ 0.151; SP 0.20 with
  p 0.31) and step 23's κ values 0.692 and 0.652.

---

## M7 Stage 6 — The golden set

**Purpose.** Write the sixty private items of §7.1 and prove that they obey its rules.

**Files.** `eval/golden/PROTOCOL.md` (read it first), `eval/golden/draft.py`, `eval/golden/validate.py`,
`eval/golden/examples.jsonl`. Chapter §7.1, §7.2.

```bash
python eval/golden/draft.py --out eval/golden/private/items.jsonl      # 15 arithmetic items drafted; 45 TODO skeletons
#   edit eval/golden/private/items.jsonl: replace every TODO (PROTOCOL.md section 2)
python eval/golden/validate.py --fineweb data_fw --alpaca data_pt/alpaca.parquet \
    --ultrafeedback data_pt/ultrafeedback_train_prefs.parquet --after <the date M4's checkpoints were trained>
```

The arithmetic items come from a fresh secret seed, recorded only in `private/draft_info.json`.
Running the public code again does not reproduce them. Every operation inside each item is checked
against M4's training split in both orders. The other 45 items are yours to write: a golden set is
written by the people who rely on it. When `validate.py` accepts the file, record the printed SHA-256
somewhere public before running any checkpoint.

**Smoke path (executed: the public template bank, in `eval/golden/private/smoke/`):**

```text
wrote 60 items -> eval/golden/private/smoke/items.jsonl (SMOKE: public template bank); 0 items still contain TODO
PASS  R1 layout                        60 items; probes with != 3 items: []; wrong family/scorer: []
PASS  R2 key or rubric                 missing: []
PASS  R3 accepted variants             exact items without variants: []
PASS  R4 no TODO                       0 items still contain TODO
PASS  R5 no repeats                    exact repeats: []; near-duplicates (J >= 0.75): []
PASS  R6 twin-free arithmetic          trained step or no ops: []; key != computed: []; probes without 2 template + 1 reworded: []
PASS  R7 canary and date               distinct canaries 1; dates ok True
PASS  R8 expectation stated            missing meta.expected: []
PASS  R9 not smoke                     60 smoke items (allowed)
PASS  R10 private                      path eval/golden/private/smoke/items.jsonl; .gitignore excludes eval/golden/private/: True
PASS  R11 clean against training data  scanned alpaca-smoke (4,000 docs), prefs-smoke (3,000 docs), generator (18,138 docs); 40 items too short for 13-grams ...
accepted. SHA-256 f21893d763b0ed27cc857f8a4ed4da6a4a94b29b7928bc9fb91fcd4d79b1ffa0
```

The real draft, also executed: `validate.py` rejects it with `FAIL R4 no TODO (45 items still contain
TODO)`, `FAIL R2` for the format items whose line count is still TODO, and `FAIL R5` because the
skeletons repeat each other.

**What to notice.**
- **The validator is the protocol made checkable.** A FAIL names the rule and the items.
- **Forty of the sixty items are too short for 13-grams.** That is step 5's blind spot again. The
  canonical-form check (R6) covers the arithmetic items; R11's MinHash scan covers the rest.
- **The smoke bank is public.** It is the text in `draft.py`, so it is not a golden set, and R9 rejects
  it without `--allow-smoke`.

**Gate.** Eleven `PASS` lines and `accepted. SHA-256 …`, on your written file and without
`--allow-smoke`.

---

## M7 Stage 7 — Labelling, agreement, and self-preference

**Purpose.** Label the 24 rubric items' outputs from all four checkpoints in two blinded passes at
least a day apart, then adjudicate the disagreements (step 23). Measure κ within your own labels and
between the judge and your final labels. Run step 12's self-preference measurement on the real judge.

**Files.** `eval/label.py`, `eval/judge.py` (`AnthropicJudge.grade`, `StubJudge.grade`),
`eval/calibrate.py` (`cohen_kappa`, `self_preference`). Chapter steps 12, 13, 23.

```bash
python eval/label.py generate --checkpoints runs_fw/ckpt_s110m.pt posttrain/ckpt_{sft,dpo,grpo}.pt --tokeniser data_fw/tokeniser.json
python eval/label.py pass --n 1          # 96 outputs, shuffled, unnamed: p / f (+ reason) / q to save and resume
#   ... at least 24 hours later:
python eval/label.py pass --n 2
python eval/label.py adjudicate
python eval/label.py agree
python eval/label.py selfpref --items-c eval_out/items_c150.jsonl     # 40 pairs, Sonnet 5.5 vs Haiku 5.5, you label blind
```

**Smoke path (executed; the labeller SIMULATED by a declared rule with 12% noise):**

```text
pass 1: 96 labels in eval/golden/private/smoke/labels_pass1.jsonl (57 pass) — SIMULATED
pass 2: 96 labels in eval/golden/private/smoke/labels_pass2.jsonl (63 pass) — SIMULATED
20 disagreements adjudicated; 0 rubrics reworded (flagged in the report); final: 66 pass / 30 fail
pass 1 vs pass 2: pass/pass 50, pass/fail 7, fail/pass 13, fail/fail 26 -> p_o 0.792, p_e 0.529, κ_intra 0.557
judge (stub) vs final: 53/8/13/22 -> p_o 0.781, p_e 0.551, κ_judge 0.513
intra-rater κ is one person's consistency; agreement between two people was not measured.
40 pairs; reader: tie 25, own 8, other 7 (SIMULATED reader)
SP = (18 - 7) / 25 = 0.44; exact two-sided binomial p = 0.043 on 25 decided ties; same-family caveat: own and other are both Claude models
```

**What to notice.**
- **The second pass waits.** `pass --n 2` refuses to start within 24 hours of pass 1 (`--force`
  overrides, and the override is recorded). The labels are stored in `eval/golden/private/`, and the
  map from blind id to checkpoint stays in `blind.json` until adjudication.
- **On the smoke path the numbers describe the simulation.** The stub judge's planted self-preference
  of 0.8 logits gives SP ≈ 0.38 in expectation; 0.44 was measured. Your reader ties are the
  instrument, and step 12 says how many you need: about 205 pairs to detect a 0.625 split.
- **What merely-ran looks like.** κ_intra near 1.0 after a pass done straight after the first: you
  remembered rather than re-read. The 24-hour rule exists for that.

**Gate.** Both passes complete (96 labels each), at least 24 hours apart unless the override is
recorded. `agree` prints both κ values and `selfpref` prints SP with its p.

---

## M7 Stage 8 — The report and the arena

**Purpose.** Declare the comparison family before reading any output. Then compute every adjacent
pair's exact paired p-value and its Holm decision, on the golden set and on C's distinct problems,
with intervals, the MDE and every flag that changes how a number is held. Also run a small arena of
the four checkpoints and check step 15's selection arithmetic.

**Files.** `eval/report.py` (`declare_family`, `golden_marks`, `build`), `eval/arena.py`
(`bradley_terry`, `elo`, `bootstrap_ratings`, `best_of_n_inflation`, `simulate_best_of_n`,
`mini_arena`), `tests/test_eval_golden.py`. Chapter steps 14–15, 18–22, §7.3, §7.4.

```bash
python eval/arena.py --m-table
python eval/arena.py --runs eval_out/golden_runs/{base,sft,dpo,grpo-exact-kl0.04} --items eval/golden/private/items.jsonl
python eval/report.py --golden-runs eval_out/golden_runs/{base,sft,dpo,grpo-exact-kl0.04} \
    --c-runs eval_out/runs/{base,sft,dpo,grpo}_greedy --c-items eval_out/items_c150.jsonl
python -m pytest tests -q
```

The golden-run directories are named by each checkpoint's stage (as recorded in its manifest). Use
`ls eval_out/golden_runs` for the exact names.

**Smoke path (executed):**

```text
| 3 | 0.846 | 0.849 |
| 10 | 1.539 | 1.543 |
| 27 | 1.998 | 2.006 |
| 50 | 2.249 | 2.251 |
285 battles among 4 checkpoints; anchor base = 1000
| sft | 972 | [930, 1018] | 1026 |
| dpo | 940 | [890, 991] | 989 |
| grpo-exact-kl0.04 | 945 | [899, 997] | 992 |
Family declared 2026-11-14T… (before any output was read): 6 comparisons, exact paired (McNemar), two-sided, Holm over the whole family, α = 0.05.
| item set | comparison | n | before → after | b vs c | Δ | exact p | Holm-adjusted | decision |
| golden | base → sft | 60 | 24 → 17 | 3 vs 10 | -0.117 | 0.09229 | 0.5537 | retain |
| golden | sft → dpo | 60 | 17 → 17 | 6 vs 6 | +0.000 | 1 | 1 | retain |
| golden | dpo → grpo-exact-kl0.04 | 60 | 17 → 13 | 0 vs 4 | -0.067 | 0.125 | 0.625 | retain |
| C distinct | base → sft | 44 | 4 → 10 | 9 vs 3 | +0.136 | 0.146 | 0.75 | retain |
| C distinct | sft → dpo | 44 | 10 → 6 | 0 vs 4 | -0.091 | 0.125 | 0.75 | retain |
| C distinct | dpo → grpo-exact-kl0.04 | 44 | 6 → 8 | 3 vs 1 | +0.045 | 0.625 | 1 | retain |
## Flags
- the golden set is the SMOKE template bank, not a private golden set
- rubric labels are SIMULATED (a declared rule plus noise), not a person's
- golden prompts longer than the context (empty output, marked wrong): {'base': 6, 'sft': 6, 'dpo': 6, 'grpo-exact-kl0.04': 6}
82 passed
```

The report is also written to `eval_out/report/report.md`.

**What to notice.**
- **The family is fixed first.** `family.json` is written before any output is read. A second run
  with a different family is refused unless `--redeclare` is given, and the report then prints the
  redeclaration (step 22's forking paths).
- **m_N matches step 15**, by integration and by 20,000 simulated selections.
- **The report prints its limits:** the MDE at 60 items (0.256 unpaired at a ≈ 0.5) and the flags.
  On the smoke run the base checkpoint "wins" the rubric items because the simulated labeller passes
  anything three words long. The flag says the labels are simulated, and that is why it is there.
- **What merely-ran looks like.** A report with no `## Flags` entries on the smoke path: the flags
  are computed from the files, so an empty list there means the wrong files were read.

**Gate.** The report prints six rows, each with an exact p and a Holm decision, and `tests/test_eval_golden.py`
passes (18). The tests check that the family is declared before outputs are read, that
redeclaration is refused, that BT recovers planted strengths and a planted length preference, and
the m_N table.

---

## M7 traced pass

`eval/traced_pass.py` follows one of C's problems through every M7 file:
- the item record, and what the runner receives;
- the token ids, the logits' shape, and the greedy outputs of all four checkpoints, checked against
  M4's `greedy_complete`;
- the three marking rules;
- its part in each paired comparison;
- its canonical form, twin status, n-gram count and Min-K%;
- the judge's two verdicts;
- the row of the report it lands in.

The input is chosen as the first problem DPO and GRPO answer differently, one of them correctly.
`WALKTHROUGH.M7.md` reproduces the smoke run's output.

```bash
python eval/traced_pass.py --checkpoints runs_fw/ckpt_s110m.pt posttrain/ckpt_{sft,dpo,grpo}.pt --tokeniser data_fw/tokeniser.json
```

## M7 success criterion

All three must hold:
1. **`eval/report.py`, run on the real checkpoints and your validated golden set** (Stage 6 accepted,
   without `--allow-smoke`; Stage 7's two passes by you, not simulated), **prints every adjacent pair's
   exact paired p-value and its Holm decision**, with no SMOKE or SIMULATED flag.
2. **The stub-judge tests pass:** `python -m pytest tests/test_eval_judge.py -q` → `14 passed`.
3. **`python -m pytest tests -q` passes in full.** In-container, with the files this module
   reconstructed (M7's 79 tests and M3's 3 probe tests): `82 passed`. On your machine, M7 adds 79
   tests to M5's `119 passed`, so expect `198 passed` if nothing else has been added since. M6 and
   M8 add their own.

Criteria 2 and 3 were met in-container. Criterion 1 needs your golden set and your labels: it has
not been met by anyone yet.

## M7 exercise hooks

The exercises are run in the chat as a directed drill; these are the levers they use.

| exercise | what to run | what to bring back |
|---|---|---|
| 1 (judge biases) | Stage 5 with your key; Stage 7's `selfpref` | f, π₁, the single-order swing, f_pad, γ with its interval; SP and p |
| 2 (a published comparison) | `eval/stats.py` functions on the item counts you find | the unpaired and, if item data exist, paired test; the MDE |
| 3 (the golden set) | Stages 6–8 on your items | the validator's hash, both κ values, the report's six rows |
