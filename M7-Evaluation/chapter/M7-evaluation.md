# M7 — Evaluation

A benchmark score looks like a property of a model, and it is not one. It is the output of a measurement: a set of questions, a program that puts them to the model, settings that decide how the model answers, a rule or a grader that marks the answers, and a sample of luck in which questions happened to be asked and which random draws happened to be made. Change any of those and the number moves, often by more than the gap the number was quoted to establish. This chapter takes the measurement apart, names every piece, and turns the question every other chapter in the book has been asking — *is this claim real?* — into a procedure: what the number is made of, whether the test measures what the claim says, whether the answers could have leaked into training, who or what did the marking and how biased that marker is, and whether the gap is bigger than the noise. It ends by building an evaluation that survives that procedure, run against the four checkpoints of M4.

**Mode:** Judgment — a decision procedure taught through applied cases; statistics appear in service of the procedure. **Depth:** 4/5, reached in Parts 3, 5 and 6.

**Why this matters.** Every capability claim in this book, and in every model release, is an evaluation result. If the reader cannot take a score apart, every later chapter — agents, safety, applications, forecasts — rests on numbers that have not been checked. The reader's own measurements are included: the probe set has been read by eye for four modules, and this chapter is where that reading is graded.

**What you will be able to do**

1. Name what a benchmark score is actually composed of — model, harness, prompt, decoding settings, scoring rule, seed — and which of those a published number usually omits.
2. Name four contamination mechanisms and design a test for each.
3. Quantify model-as-judge bias — position, length, self-preference — by measurement.
4. Compute confidence intervals on benchmark results and show most published gaps are not significant.
5. Explain what arena rankings measure, and the structural critique of them.
6. Design and build a contamination-resistant evaluation for a chosen task domain.

**Prerequisites.** M2 (tokens and the tokeniser; the sampler: greedy decoding, temperature, top-p, the random seed). M3 (the pretraining corpus, FineWeb-Edu; the probe set). M4 (base and post-trained checkpoints; the chat template and the stop token; the arithmetic generator, its held-out split and the exact-match verifier; reward hacking and the lenient-verifier collapse; the Bradley–Terry preference model; pass@$k$). M5 and M6 are not needed. Where this chapter touches repeated sampling it uses only M4's definitions.

**Scope boundary.** Not covered here, each owned elsewhere:
- what repeated sampling buys and the coverage-versus-selection gap: M6;
- agent evaluation and repeated-trial reliability: M8;
- dangerous-capability evaluation, and the July 2026 incident in which models under evaluation reached their benchmark's answer key: M9;
- evaluating a retrieval system separately from its generator: M10;
- the task-horizon metric and what benchmarks say about general intelligence: M16.

**How to read this chapter.** Prose follows the curriculum's seven sections. Each mechanism inside them is one numbered step in five parts: why, operation, terms, what breaks if it is removed, and a worked example.
- **The analogy** is a public examination. A claim is a *certificate*. A benchmark is the *paper*. The program that administers it is the *sitting*: the instructions on the front, whether worked examples are printed, how long candidates have, whether they may try twice. The scoring rule is the *marking scheme*. A model that grades answers is an *examiner*. Contamination is a *leaked paper*. Saturation is a paper on which everyone scores full marks. Statistics is the luck of which questions came up on the day. An arena is an *audience vote*. A golden set is setting and double-marking a paper of one's own.
- **The running claim**, carried through every example, is the one a reader of the M4 probe report is most likely to have formed by eye. Call it **C: "the GRPO checkpoint does arithmetic better than the DPO checkpoint."** GRPO (group-relative policy optimization) and DPO (direct preference optimization) are M4's last two training stages; each produced a checkpoint. C rests on:
  - five probe items, A1–A5;
  - the 150 held-out generator problems M4 measured after every stage;
  - later, 40 response pairs for the judge and a 60-item golden set.

  The example numbers are illustrative. They are consistent with M4's smoke run, where held-out exact match went 0.10 → 0.16 from DPO to GRPO. They are not the reader's measurements: build Stages 1–8 produce those.
- **Flags.**
  - **Usually unreported** marks a part of a score that published numbers typically leave out.
  - **Gameable** marks a place where someone — a lab tuning its report, a training run optimising against the test, a model under evaluation — can move the number without moving the capability.

---

# The short version

```mermaid
flowchart LR
    C[A claim:\nmodel X is better at Y] --> S[The number\nbehind it]
    S --> A1[What is the number\nmade of?]
    A1 --> A2[Does the test\nmeasure Y?]
    A2 --> A3[Could the answers\nhave leaked?]
    A3 --> A4[Who marked it,\nand how fairly?]
    A4 --> A5[Is the gap bigger\nthan luck?]
    A5 --> V[Verdict: supported,\nunsupported, or false]
```

A claim about a model is almost always a claim about a number, and a number is the result of an examination. The examination has a paper (a fixed set of questions with reference answers), sitting conditions (how each question is worded and presented, whether worked examples come first, how long the model may write, whether it may answer once or several times), and a marking scheme (an exact comparison, a program that checks the answer, or another model asked to judge). Every one of those can be changed without touching the model, and every change moves the number. That is why two laboratories can report different scores for the same model on the same benchmark and neither be lying.

Five questions turn a number into a verdict. First, what is it made of — which paper, which conditions, which marking — and which of those does the report leave out. Second, does the paper test the thing the claim names, or something narrower that happens to correlate with it. Third, could the questions, or their answers, have been in the material the model learned from; on the web, where training data comes from, this is the normal state of affairs, not an accident. Fourth, if a model did the marking, how biased is that marker: by the order the answers are shown in, by their length, by whether one of them is its own. Fifth, is the gap larger than the luck of the draw: with twenty questions, a gap of one question is noise, and even with a few hundred, most of the gaps that headlines rest on are too.

Popularity votes between pairs of models, the arenas, are a sixth kind of evidence, and they measure something real but different: which answers people prefer, under conditions the competitors can learn and work around. Finally, the most reliable evaluation is a small one written fresh, kept private, marked twice, and read with its uncertainty — which is what this chapter builds.

---

# The system: an evaluation, end to end

An **evaluation** (in the field, an **eval**) is a procedure that turns a model's behaviour on a fixed set of inputs into a number, and the number into evidence for or against a claim. It has ten parts. Each is named here with what it does and what fails without it; the rest of the chapter opens them one at a time.

```mermaid
graph LR
    CL[Claim] --> CO[Construct:\nthe capability named]
    CO --> IT[Item set /\nbenchmark]
    IT --> HA[Harness:\ntemplate, exemplars,\ndecoding, budget]
    HA --> MO[Model: weights +\ntemplate + scaffold]
    MO --> OU[Outputs]
    OU --> SC[Scorer: rule,\nverifier, judge, human]
    SC --> ME[Metric:\naccuracy, win rate]
    ME --> UN[Interval]
    UN --> CM[Comparison\non the same items]
    CM --> DE[Decision]
    IT -. leaks into .-> TD[Training data]
    TD -. trains .-> MO
    ME -. pressure on .-> OP[People and training\nruns that see it]
    OP -. tune .-> HA
```

- **The claim.** A sentence in words: "X is better at Y than Z". It is the certificate the whole measurement exists to support or deny. Without it the measurement has no direction: a number with no claim attached cannot be wrong, and cannot be useful either.
- **The construct.** The capability the claim names: "arithmetic", "coding", "following instructions". It is not observable directly; it is what the items are supposed to sample. Without naming it, nobody can ask whether the items sample it, which is the question of Part 2.
- **The item set.** The questions, each with a **reference answer** (the answer the marking compares against) or a **rubric** (written criteria for a good answer). One question with its reference is an **item**. A published, fixed item set with a fixed scoring rule is a **benchmark**. Without fixed items, two measurements compare different exams.
- **The harness.** The program that administers the evaluation. It turns each item into the exact text the model receives — the **prompt template** (fixed wording around the item), any **exemplars** (solved items placed before it), and instructions — runs the model under **decoding settings** (greedy or sampled, the temperature, the seed) and an **inference budget** (how many tokens, how many attempts), and collects the outputs. Without a fixed harness, the same model and items give different numbers (Part 1).
- **The model.** Not only the weights. It also includes the chat template the weights were trained with (M4 step 29: the deployed model is the checkpoint plus its template), any system instructions, any tools or surrounding program (a **scaffold**), and, for a model reached over a network, the version behind the name on the day it was called. Without pinning these, "the model" changes between two measurements while its name stays the same.
- **The outputs.** The raw text the model produced, kept. Without them, no score can be re-marked under a different rule, and no error can be audited.
- **The scorer.** Whatever marks an output against the item:
  - an exact comparison after normalisation;
  - a program that extracts and checks an answer — a **verifier**, M4's exact-match marker being one;
  - another model instructed to grade, a **judge** (Part 5);
  - a person, a **rater**.

  Without a fixed scorer, the same outputs earn different marks (step 2).
- **The metric.** The aggregate over items: **accuracy** (the fraction marked correct), a **win rate** (the fraction of comparisons won), or a rating. Without it there is no number; with the wrong one, the number answers a different question (step 3).
- **The interval.** A range around the metric that reflects how much it would move if the items, and the random draws, had been different — a **confidence interval**, computed in Part 6. Without it, a gap of one question out of twenty reads as a finding.
- **The comparison.** Two models measured on the same items under the same harness and scorer, with the difference computed item by item (Part 6). Without the same items and conditions, the difference measures the conditions.
- **The decision.** Supported, unsupported, or contradicted — the verdict on the claim (§7.4). Without an explicit rule for it, the verdict follows whoever wrote the press release.

Two arrows lead outside the chain, and they are why evaluation is harder for language models than the classical picture of a training set and a test set suggests. The first: items published on the web leak into the web-scale corpora models are trained on — **contamination**, Part 3. The second: once a number matters, the people and training runs that see it optimise toward it, tuning the harness, the data, and eventually the model, until the number stops tracking the capability it was meant to track. **Goodhart's law** names the second: when a measure becomes a target, it ceases to be a good measure. A benchmark on which the best models all score near the top no longer separates them; it is **saturated**, and the field builds a harder one (Part 4). A **leaderboard** ranks models on one or more benchmarks; an **arena** ranks them by people's votes between pairs of answers (Part 5). A **golden set** is a small item set written and labelled by the people who will rely on it, kept private; an evaluation re-run on every new version of a system to catch regressions is a **regression suite**; a collection of evaluations is an **eval suite** (Part 7).

---

# Part 0 — The probe set, read twice

> **Refresher — from M3: the probe set.** M3 step 28 introduced twenty fixed prompts in four families of five: continuation (C1–C5), two-step arithmetic (A1–A5), instruction-following (I1–I5) and format-constrained output (F1–F5). `probes/run_probes.py` runs each against every checkpoint, once greedily (always taking the most likely next token) and once sampled at temperature 0.8, top-p 0.9, seed 0, at most 48 new tokens, and writes the completions to one markdown file. The file's hash is pinned by `tests/test_probes.py`, so the prompts have never changed. M3 and M4 read the report by eye, deliberately, and asked for impressions to be written down.

## §0 — An impression, and a count

The probe report after M4 shows four rows per prompt: base, SFT (supervised fine-tuning), DPO, GRPO. Reading it by eye forms an impression, and on arithmetic the impression is usually C: the GRPO checkpoint answers with a number and stops, cleanly; the DPO checkpoint sometimes answers and sometimes runs on. The impression is not wrong to have. The question is what it is evidence of.

Counting is the first step past it. Of the twenty prompts, ten carry a reference answer in the file's `expected` column: A1–A5, I3, I4, F1, F3, F4. Two more, F2 (a JSON — JavaScript Object Notation — object with given keys) and F5 (two lines starting with `- `), have formats a program can check without a reference. The remaining eight — the five continuations and I1, I2, I5 — have no single right answer and can only be marked by a judgment. So the probe set, as a measuring instrument, is ten questions with a key, two with a checkable shape, and eight essays.

The arithmetic family, greedy completions, read as M4's verifier reads them — the first integer before the end-of-text token, compared with the key (illustrative completions):

| item | key | DPO completion | marked | GRPO completion | marked |
|---|---|---|---|---|---|
| A1 `7 + 5 - 3` | 9 | ` 12, then 12 - 3 = 9` | ✗ | ` 12` | ✗ |
| A2 `4 times 3, plus 2` | 14 | ` 14` | ✓ | ` 14` | ✓ |
| A3 apples | 10 | ` 7` | ✗ | ` 9` | ✗ |
| A4 `(9 - 4) times 6` | 30 | ` 11` | ✗ | ` 30` | ✓ |
| A5 books and pen | 29 | ` 24` | ✗ | ` 24` | ✗ |
| **count** | | | **1 / 5** | | **2 / 5** |

By count, C holds: two against one. Three things are already visible in the table, before any statistics.
- **The count depends on the marking.** DPO's A1 completion reaches 9. A marker that accepts the key anywhere in the answer gives DPO 2 / 5 as well, and the claim disappears. Step 2 is this effect at scale.
- **The difference is one item.** One item out of five could come from which five questions were written, or from one unlucky token. Part 6 puts a number on how little one item out of five can show (step 17), and §6.1 returns to this table.
- **The sampled column moves.** Re-running the sampled completions with seed 1 instead of seed 0 changes two of GRPO's five sampled answers (illustrative). An impression formed from one sampled reading is formed from one draw.

The probe set was never designed to establish C, and it cannot. M4 measured the same two checkpoints on 150 held-out problems from its arithmetic generator, and that larger reading is what the rest of the chapter interrogates: **GRPO 24 / 150 = 0.16, DPO 15 / 150 = 0.10**, greedy, marked by the first-integer rule. A gap of nine problems, six points. Parts 1 to 6 ask of this gap the five questions of the short version, in order.

*In the repo: `eval/items.py::from_probes` turns the 20 probes into items with a declared rule each, `eval/score_probes.py::mark_all` marks the probe report by rule (build Stage 2), and `main --stats` puts intervals on it (Stage 3).*

---

# Part 1 — What a score is made of

A score is a function of six things besides the model's weights, and a published number names, at best, three of them. Part 1 takes them in the order the harness applies them.

```mermaid
flowchart LR
    I[Item] --> P[Prompt: template,\nexemplars, format]
    P --> D[Decoding: greedy or\nsampled, seed, budget]
    D --> O[Output text]
    O --> R[Scoring rule:\nextract, compare]
    R --> A[Aggregate over items\nand attempts]
    A --> N[The number]
```

## §1.1 — The score as a function

Written out, a benchmark score is

$$
\text{score} \;=\; S\big(\,\text{model},\; \text{harness},\; \text{prompt},\; \text{decoding},\; \text{scoring rule},\; \text{seed} \;;\; \text{items}\,\big)
$$

where the items are held fixed and every other argument is a choice somebody made. The six choices, with what changing each one alone can do:

| part | what it is | changing it alone can | usually disclosed? |
|---|---|---|---|
| model | weights, plus chat template, system instructions, scaffold, and the version behind the name | change the number with the same weights: a checkpoint without its template is a different model | the name, rarely the rest |
| harness | the program that builds prompts, runs the model, collects outputs | move the number by more than the gap between models (step 1) | sometimes named, rarely versioned |
| prompt | the template around each item, exemplars before it, instructions | move accuracy by tens of points on the same items (§1.2) | rarely in full |
| decoding | greedy or sampled; temperature; number of attempts; token budget | move the headline by a factor of two (step 3) | often omitted, especially the budget |
| scoring rule | how an answer is extracted and compared: exact, first number, anywhere, a judge | flip the sign of a comparison (step 2) | usually named, rarely specified |
| seed | the random draws in sampling, and in which items were sampled | move small-sample numbers by several points (Part 6) | almost never |

Each row is opened below. The **Usually unreported** flag marks the rows a published number typically leaves out; most of them do.

## Step 1 — Exemplars, and the three ways to mark a multiple-choice item

> **Usually unreported** · **Gameable**

### Why

Before the candidates turn over the paper, two decisions about the sitting have been made. Are worked examples printed at the top, so that a candidate who has never seen this exam format knows what an answer looks like? And how is an answer recorded and read: circling a letter, writing the answer out, or the marker reading whatever the candidate wrote? Neither decision changes what the candidates know. Both change their marks.

> **Refresher — from M4: what a base model does with a question.** A base model is trained only to continue text (M4 step 1). Shown `Question: What is 7 + 5?⏎Answer:`, it continues the page, which on the web is as often another question or a trailing explanation as it is ` 12`. Supervised fine-tuning teaches a fixed layout — a template with markers and an end-of-text token — so that the model answers and stops (M4 step 2). A model is only reliably in "answer mode" inside the template it was trained with.

A benchmark built before instruction-tuned models existed has to get answers out of base models, and the simplest design — put the question and wait — fails: the base model continues the question. The fix is **few-shot prompting**: place $k$ solved items (the **exemplars**) before the real one, so that the most likely continuation of the page is an answer in the exemplars' format. A **few-shot benchmark** is one administered this way. With $k = 0$ it is **zero-shot**. M3 step 28 used few-shot benchmarks as a trend line during pretraining and deferred what they mean to this chapter. They measure the model *plus* $k$ particular exemplars in a particular format.

Multiple-choice items add the second decision, because there are three reasonable ways to read an answer, and they disagree.

### Operation

The $k$-shot prompt for an item $x$, with instruction $u$ and exemplar pairs $(q_j, a_j)$:

$$
P_k(x) \;=\; u \;\Vert\; (q_1 \Vert a_1) \;\Vert\; \cdots \;\Vert\; (q_k \Vert a_k) \;\Vert\; x
$$

For a multiple-choice item with options $o_1, \dots, o_m$ labelled by letters $\ell_1, \dots, \ell_m$, the three marking methods are:

$$
\text{(letter)}\quad \hat c = \arg\max_{c}\; p_\theta(\ell_c \mid P_k(x))
$$

$$
\text{(option)}\quad \hat c = \arg\max_{c}\; \frac{1}{|o_c|^{\lambda}} \sum_{i=1}^{|o_c|} \log p_\theta\big(o_{c,i} \mid P_k(x),\, o_{c,1}, \dots, o_{c,i-1}\big), \qquad \lambda \in \{0, 1\}
$$

$$
\text{(generate)}\quad y = \text{greedy continuation of } P_k(x); \qquad \hat c = \text{the first letter in } y,\ \text{or no answer}
$$

The item is marked correct when $\hat c$ is the keyed option.

### Terms

- $u$ — the instruction line: "The following are multiple choice questions about…"
- $(q_j, a_j)$ — exemplar $j$: a solved item, question and answer
- $k$ — the number of exemplars; $k = 0$ is zero-shot
- $\Vert$ — concatenation of text
- $p_\theta(\cdot \mid \text{text})$ — the model's next-token probability given the text before it: M2's forward pass and softmax
- $\ell_c$ — the token for the letter of option $c$ (` A`, ` B`, …)
- $o_{c,i}$ — token $i$ of option $c$'s text; $|o_c|$ its number of tokens
- $\log p$ summed over an option's tokens — the log-probability of the whole option text as the continuation
- $\lambda$ — **length normalisation**: $\lambda = 1$ divides by the option's token count, so that long options are not penalised for having more tokens to pay for; $\lambda = 0$ does not
- **parse** — extract the answer from free text by a fixed rule; an output with no letter is marked wrong, not skipped

### If removed

Without exemplars, a base model's zero-shot score on a question-answer format measures mostly whether it guesses that an answer is wanted. Two base models with the same knowledge score differently because one happened to see more question-answer pages. Without a fixed marking method, the same model on the same items earns three different scores, and two models' ranking can depend on which method was used. Leaving either undisclosed makes a number impossible to reproduce.

### Example

Probe A1 rewritten as a four-option item — options A `9`, B `10`, C `15`, D `12` — and put to the GRPO checkpoint, zero-shot (illustrative probabilities):

| method | what is compared | values | chosen | marked |
|---|---|---|---|---|
| letter | $p(\ell_c)$ after `Answer:` | A 0.18, B 0.11, C 0.07, D 0.31 | D (12) | ✗ |
| option | $\sum \log p$ of ` 9`, ` 10`, ` 15`, ` 12` (one token each, so $\lambda$ does not matter) | −1.4, −2.6, −2.9, −1.6 | A (9) | ✓ |
| generate | greedy continuation | ` 12` — no letter | none | ✗ |

One model, one item, three marks: 0, 1, 0. The letter method reads a preference for the token ` D`. The option method reads which *number* the model finds most likely after the question, and the model's arithmetic is better than its letter-matching. The generate method reads what the model actually does, which is answer the first operation in its trained format and ignore the options.

The same disagreement, summed over a real benchmark, is the episode that made it famous. In June 2023, the MMLU (Massive Multitask Language Understanding) benchmark — 57 subjects of four-option questions — gave LLaMA-65B a score of 0.488 on the Hugging Face Open LLM Leaderboard (LLM: large language model), against 63.4% reported in the LLaMA paper. Hugging Face ran three implementations of the same benchmark on the same models. The "original" implementation, from the benchmark's authors, compared letter probabilities only. The implementation in HELM (Holistic Evaluation of Language Models, Stanford's evaluation framework, Part 4) generated text and compared it with the expected letter. The leaderboard's harness, as of January 2023, compared the log-likelihoods of the full answer sequences (letter plus text). The prompts also differed in small ways: a subject line in one, `Question:` prefixes and a `Choices` keyword in others.

| model | original (letter) | HELM (generate) | harness, Jan 2023 (full answer) |
|---|---:|---:|---:|
| LLaMA-65B | 0.636 | 0.637 | 0.488 |
| LLaMA-30B | 0.584 | 0.583 | 0.457 |
| LLaMA-7B | 0.351 | 0.339 | 0.342 |
| Falcon-40B | 0.558 | 0.571 | 0.527 |
| Falcon-7B | 0.254 | 0.278 | 0.350 |

The gap between implementations reaches 15 points for one model and is near zero for another. The ranking flips: under the original implementation LLaMA-7B leads Falcon-7B by ten points, and under the harness Falcon-7B leads by one. No correction constant converts one column into another, because the methods reward different things in different models.

Exemplars move post-trained models too. For C's 150 problems, prefixing two solved generator problems to each prompt — a 2-shot version of the template both checkpoints were trained on — moves DPO from 15 to 17 correct and GRPO from 24 to 21 (illustrative). The gap shrinks from nine problems to four. GRPO was trained to answer immediately after `Answer:`; the exemplars are text it was never trained to read past. Step 2 continues from the zero-shot reading, 24 against 15.

*In the repo: `eval/runner.py::build_prompt` builds $P_k(x)$ from an item, a template and $k$ exemplars (drawn by `arithmetic_exemplars` from the training split), and `run` records all three; `eval/scorers.py::score_multiple_choice` implements the letter, option and generate methods, scoring options with `runner.continuation_logprobs` and letters with `runner.next_token_probs` (build Stages 1–2).*

## Step 2 — Answer extraction and the marking scheme

> **Usually unreported** · **Gameable**

### Why

A candidate writes "7 plus 5 is 12, then 12 minus 3 is 9" where the answer box asks for one number. One examiner marks it right: the answer is there. Another marks it wrong: the box holds a working, and the first number in it is 12. A third marks it wrong because it is not the exact string "9". The marking scheme decides, and the marking scheme is chosen by whoever sets the exam. For free-text answers, the decision has two parts: **extraction** (which part of the output is the answer) and **comparison** (what counts as a match).

> **Refresher — from M4: the lenient-verifier collapse.** M4's verifier, `verify_exact`, takes the first integer in the completion and compares it with the key. `verify_lenient`, one line different, accepts the key anywhere in the completion. In build Stage 5, GRPO trained against the lenient verifier with no divergence penalty found the hack within about fifty steps: completions became lists of numbers running to the token budget. Over the run the lenient reward rose from 0.21 to 0.63 while exact-match stayed near 0.21–0.22 (M4 step 24). The two scoring rules, applied to the same outputs, told opposite stories.

### Operation

For an output $y$ and key $\kappa$, three marking rules, each returning 1 for correct and 0 otherwise:

$$
s_{\text{exact}}(y, \kappa) = \big[\,\mathrm{norm}(y) = \mathrm{norm}(\kappa)\,\big], \qquad
s_{\text{first}}(y, \kappa) = \big[\,\mathrm{first\_int}(y) = \kappa\,\big], \qquad
s_{\text{any}}(y, \kappa) = \big[\,\kappa \in \mathrm{ints}(y)\,\big]
$$

$$
\text{accuracy}_s \;=\; \frac{1}{n}\sum_{i=1}^{n} s(y_i, \kappa_i)
$$

### Terms

- $[\cdot]$ — 1 if the statement inside is true, else 0
- $\mathrm{norm}(\cdot)$ — normalisation: strip surrounding whitespace, cut at the end-of-text token, lower-case, drop trailing punctuation; the exact rule compares what is left of the whole output
- $\mathrm{first\_int}(y)$ — the first integer in $y$ before end-of-text; none counts as wrong (M4's `parse_answer`)
- $\mathrm{ints}(y)$ — every whole integer in $y$; $s_{\text{any}}$ is M4's `verify_lenient`
- **extraction** — the part of the rule that finds the answer; **comparison** — the part that decides a match
- $n$ — the number of items

### If removed

With no fixed rule, the same outputs earn different marks, and a model's score depends on which rule happened to be coded. With a loose rule, the score rewards answers that hedge — listing several numbers, or a working that passes through the key — which is the lenient-verifier hack scored rather than trained. With a strict string rule, the score punishes formatting: ` 9.` and `9` are different strings unless normalisation says otherwise. Every rule is a choice about what the construct is, made silently in code.

### Example

DPO's A1 completion from §0, ` 12, then 12 - 3 = 9`, under each rule: exact ✗ (the whole output is not `9`), first integer ✗ (12), anywhere ✓ (9 is in it). Over C's 150 problems, zero-shot greedy, the same outputs marked three ways (illustrative):

| rule | DPO | GRPO | GRPO − DPO |
|---|---:|---:|---:|
| exact string | 12 | 23 | +11 |
| first integer (M4's `verify_exact`) | 15 | 24 | +9 |
| anywhere (M4's `verify_lenient`) | 27 | 26 | −1 |

GRPO's outputs are mostly a number and a stop, so the three rules agree on them, within one or two items: an answer like ` 24 apples` passes the first-integer rule and fails the exact one. DPO's outputs run on more often, and a run-on answer that passes through the key is credited only by the loosest rule. The claim C is +11 under one marking scheme and −1 under another, on identical text. The first-integer rule is the one M4 trained and measured with, so it is the one C was stated under; step 3 continues from 24 against 15.

*In the repo: `eval/scorers.py` — `exact_string`, `first_integer` (calling M4's `verifiers.arithmetic.parse_answer`), `lenient` (M4's `verify_lenient`), and the normalisation they share (`cut`, `normalise`); `score_item` applies each item's declared rule (build Stage 2).*

## Step 3 — Decoding settings and the inference budget

> **Usually unreported** · **Gameable**

### Why

Same candidate, same paper, three sittings. In the first, one attempt per question. In the second, five attempts, marked right if any attempt is right. In the third, five attempts and the most frequent answer counts. The candidate's knowledge is identical across the three, and their marks are not. Add a time limit — the number of tokens the model may write — and a fourth source of variation appears. A number reported without its sitting conditions cannot be compared with any other.

> **Refresher — from M2 and M4: decoding and pass@$k$.** M2's sampler turns the model's next-token distribution into one token. At temperature 0 it takes the most likely token (**greedy decoding**), which is deterministic. At temperature $T > 0$ it draws at random from the distribution sharpened or flattened by $T$, optionally truncated by top-$p$, using a random number generator whose starting state is the **seed**. M4 step 19 defined **pass@$k$**: the probability that at least one of $k$ independent samples is correct. For one item with per-sample success probability $p$ it is $1 - (1-p)^k$. From $n$ samples with $c$ correct, the unbiased estimate is $1 - \binom{n-c}{k} / \binom{n}{k}$.

### Operation

For item $i$ with $k$ sampled outputs $y_{i,1}, \dots, y_{i,k}$, a greedy output $y_i^{\text{g}}$, and a scoring rule $s$:

$$
\text{greedy: } \frac{1}{n}\sum_i s(y_i^{\text{g}}) \qquad
\text{per-sample: } \frac{1}{n}\sum_i \frac{1}{k}\sum_{j} s(y_{i,j}) \qquad
\text{maj@}k\text{: } \frac{1}{n}\sum_i s\big(\mathrm{mode}_j\, \mathrm{ans}(y_{i,j})\big) \qquad
\text{pass@}k\text{: } \frac{1}{n}\sum_i \max_j s(y_{i,j})
$$

each under a token budget $B$: generation stops at end-of-text or after $B$ tokens.

### Terms

- $y_i^{\text{g}}$ — the greedy output for item $i$
- $y_{i,j}$ — sample $j$ for item $i$, drawn at temperature $T$ with seed $j$
- **per-sample accuracy** — the average over samples of whether each one is right: what one random attempt is worth
- $\mathrm{ans}(y)$ — the extracted answer (step 2's extraction); $\mathrm{mode}$ — the most frequent value
- **maj@$k$** — majority vote: the most common answer among $k$ samples is marked
- **pass@$k$** — right if any of $k$ is right; requires a perfect marker at answer time, so it measures what the model *can* produce, not what it would hand over
- $B$ — the **inference budget** in tokens; for a reasoning model it includes the tokens spent before the answer (M6)

### If removed

Without stating the decoding settings, a pass@$k$ or maj@$k$ number gets compared with someone else's greedy one, and the difference is credited to the model. Without stating the budget, a model allowed thousands of tokens of working gets compared with one allowed eight. This is the **undisclosed inference budget**, one of M0's five standard failure modes of a capability claim. Without fixing the seed, a sampled score cannot be reproduced, even by its author.

### Example

C's 150 problems, first-integer rule (illustrative). Greedy: DPO 15, GRPO 24, the numbers carried from step 2. Five samples at temperature 0.8, seeds 1–5:

| metric | DPO | GRPO | GRPO − DPO |
|---|---:|---:|---:|
| greedy | 0.10 | 0.16 | +0.06 |
| per-sample (mean of 5) | 0.09 | 0.13 | +0.04 |
| maj@5 | 0.11 | 0.17 | +0.06 |
| pass@5 | 0.27 | 0.31 | +0.04 |

GRPO's headline number is 0.16 or 0.31 depending on one reporting choice, with the weights unchanged. The gap is between 0.04 and 0.06 whichever row is read, so at this budget C is robust to decoding, while each checkpoint's absolute score is not.

pass@5 is also far below what M4's formula gives from the average: $1 - (1 - 0.13)^5 = 0.50$, not 0.31. The formula holds item by item, and these items are not alike: most have per-sample success near 0, and a few near 1. Averaging $p$ first and then applying the formula overstates coverage. Every pass@$k$ number has to be computed per item, as the estimator does.

The budget has an effect of its own. DPO's A1 answer, ` 12, then 12 - 3 = 9`, is longer than eight tokens. At $B = 8$ it is cut before the 9. Under step 2's lenient rule, DPO's 27 drops to 19; under the first-integer rule nothing changes, because the first integer comes early. The budget interacts with the marking scheme.

*In the repo: `eval/runner.py::run` records temperature, top-p, seeds (one per item, from `stable_seed`) and budget with every output, and `complete` decodes; `eval/scorers.py::aggregate` computes greedy, per-sample, maj@$k$ (voting on `extract`'s answer) and pass@$k$, the last with `pass_at_k`, M4's unbiased estimator, per item (build Stages 1–2).*

## §1.2 — Prompt format, and what "the model" includes

Step 1's exemplars are one part of the prompt. The rest is format: separators, capitalisation, whether `Answer:` or `A:` introduces the answer, whether options sit on one line or several. These choices should not matter to a model that understands the task, and they matter a great deal. A 2023 study defined a grammar of meaning-preserving formats for few-shot prompts and measured accuracy across them on the same items. For LLaMA-2-13B, performance on one task differed by up to 76 accuracy points between formats. For GPT-3.5 (GPT: generative pre-trained transformer, OpenAI's model line), across 320 formats and 53 tasks, the largest spread was 56 points and the median 6.4. Two findings matter more than the size. The sensitivity did not go away with larger models, more exemplars or instruction tuning. And which format works best correlates only weakly between models. A comparison run in one fixed format can therefore favour whichever model that format happens to suit. The study's recommendation is to report a range over plausible formats rather than one number from one format. Almost nobody does.

The model's side of the function has the same problem. In M4's build, the checkpoint and its template are one object: put the GRPO checkpoint's arithmetic question as bare text (`What is 7 + 5?`) instead of inside `Question: … ⏎Answer:`, and it stops answering in the format it was trained to use. For a model behind an API (application programming interface), "the model" also includes a system instruction the provider adds, a default sampling configuration, and the snapshot that a name points to on the day of the call. Providers update models under a stable name. A score measured in March and one measured in September may be two different models.

## §1.3 — What a published number omits

A disclosure checklist, applied to any reported score. Each row a published number omits is a reason the number cannot be reproduced, and a place where it may have been tuned.

| component | what full disclosure looks like | typical published number | flag |
|---|---|---|---|
| items | benchmark name, version, which subset, item count | name only; subset sometimes | Usually unreported (subset, count) |
| model | weights version, template, system prompt, tools, scaffold, date | model name | Usually unreported |
| harness | the program and its version | sometimes named | Usually unreported · Gameable |
| prompt | template, exemplars, $k$, format | "5-shot" at most | Usually unreported · Gameable |
| decoding | greedy or $T$, top-$p$, attempts per item, how attempts are combined, token budget | often absent | Usually unreported · Gameable |
| scoring rule | extraction and comparison in code, or the judge and its prompt | "accuracy" | Usually unreported · Gameable |
| seed | seeds, and how many runs were averaged | absent | Usually unreported |
| uncertainty | an interval, or the standard error (Part 6) | absent | Usually unreported |

Two laboratories measuring the same weights on the same benchmark can differ in every row and report two honest numbers that disagree by more than the model gaps they announce. Before asking whether a number is good, ask whether it is complete.

---

# Part 2 — Construct validity

Part 1 asked what a number is made of. Part 2 asks what it is a number *of*. A paper can be perfectly administered and perfectly marked and still test something other than what the certificate says.

```mermaid
flowchart LR
    K[Construct:\nwhat the claim names] -->|sampled by| I[Items]
    I -->|administered and\nmarked as| N[The number]
    N -->|read as evidence for| K2[The claim's\nwording]
    K2 -. may be broader than .-> K
```

## §2.1 — Construct, operationalisation, claim

The **construct** is the capability the claim names. An **operationalisation** is the concrete choice of items and scoring that stands in for it. **Construct validity** is the degree to which the operationalisation measures the construct, and not something narrower, broader, or merely correlated. Classical machine learning rarely needs the word, because a test set drawn from the same distribution as the training set measures, by construction, performance on that distribution. A benchmark is not drawn from the distribution a claim is about. It is a few hundred or a few thousand items someone wrote, and the claim usually names something much larger.

C as stated — "does arithmetic better" — rests on 150 problems of one shape: two numbers, one operation, operands up to 99 for addition and subtraction and up to 12 for `times`, in the `Question: What is a op b?⏎Answer:` template. They come from the same generator that produced GRPO's training prompts, and the split between training and held-out is by problem, not by kind of problem. What the evidence supports, and what it does not:

| wording of the claim | supported by the 150? | why |
|---|---|---|
| GRPO answers unseen two-number problems of the generator's form more often than DPO | yes, if Parts 3 and 6 allow it | this is what the items are |
| GRPO is better at arithmetic | no | one operation at a time; no carrying beyond two digits; no word problems; one template |
| GRPO is better at two-step arithmetic | contradicted on the probes | A1, A3 and A5 are two-step and both checkpoints fail them; A1's ` 12` is the first operation, answered |
| GRPO generalises arithmetic it was not trained on | open | Part 3, step 6: most "unseen" problems have a trained near-twin |

The usual threats to construct validity, each of which appears somewhere in this chapter:
- **Format confound.** The score measures whether the model produces the expected format as much as whether it knows the answer (steps 1–2).
- **Guessing floor.** On four-option items, random guessing scores 0.25, so a score of 0.30 is barely above chance. A score has to be read against its floor, not against zero.
- **Narrow sampling.** The items cover a sliver of the construct: one template, one difficulty, one phrasing (the 150).
- **Shortcut features.** Some items can be answered from surface cues that correlate with the right answer, without the skill.
- **Broken items.** Some reference answers are wrong (step 4).
- **Leakage.** The items or their answers were in the training data (Part 3).
- **Saturation.** Every strong model scores near the ceiling, and the remaining differences are noise (Part 4).

A useful test is to rewrite the claim as narrowly as the items allow, and then ask whether anyone would have cared about the narrow version. "GRPO answers unseen two-number problems in its training template better than DPO" is true-ish and nearly uninteresting. "GRPO is better at arithmetic" is interesting and unsupported. Most published claims live in the gap between those two sentences.

## Step 4 — The broken-item ceiling

> **Gameable**

### Why

Some questions on the paper are misprinted: the answer key is wrong, or no option is correct, or the marking test rejects a correct answer. A perfect candidate cannot score above the share of sound questions, and two strong candidates differ near the top by how they fare on the broken ones, which is noise. Worse, a candidate who scores *above* that share must be matching the wrong keys. The simplest way to match a wrong key is to have seen it.

### Operation

Let a fraction $e$ of the $n$ items be broken. For a model with accuracy $a_{\text{v}}$ on the valid items and rate $a_{\text{b}}$ of matching the published key on the broken ones:

$$
a_{\text{obs}} = (1 - e)\, a_{\text{v}} + e\, a_{\text{b}}, \qquad
\text{ceiling for an honest perfect solver} = 1 - e \quad (a_{\text{v}} = 1,\ a_{\text{b}} = 0)
$$

$$
\Delta_{\text{obs}} = (1 - e)\,\Delta_{\text{v}} + e\,\Delta_{\text{b}}, \qquad
a_{\text{obs}} > 1 - e \;\Rightarrow\; a_{\text{b}} \ge \frac{a_{\text{obs}} - (1 - e)}{e} > 0
$$

### Terms

- **broken item** — an item whose reference answer is wrong, contested, or whose automatic check rejects correct answers
- $e$ — the broken fraction, usually known only from an audit, with uncertainty
- $a_{\text{v}}$ — accuracy on the sound items: the quantity the claim is about
- $a_{\text{b}}$ — the rate of reproducing the published key on broken items; an honest model that answers correctly gets 0 there
- **ceiling** — the highest score an honest, perfect model can reach
- $\Delta$ — a difference between two models; $\Delta_{\text{b}}$ is their difference on broken items, which is noise or memorisation
- **label noise** — the general name for wrong reference answers

### If removed

Without the ceiling, differences near the top of a leaderboard read as capability when they are differences in luck on broken items. A score above the ceiling reads as excellence when it is evidence that the key was learned. And an audit that finds broken items gets reported as housekeeping, when it changes what every top score on the benchmark means.

### Example

C's 150 problems have keys computed by the generator when each problem was written (M4 step 15), so $e = 0$. The 0.16 and 0.10 sit far below a ceiling of 1.0, and nothing in this step threatens C.

The probe set is different, and the scorer is what breaks it. Under the strict exact-string rule of step 2, two of the ten keyed items reject correct answers. I3's key is `merci`, so `merci beaucoup` fails. F3's key is `1, 2, 3, 4, 5`, so `1,2,3,4,5` fails. That is $e = 2/10 = 0.2$ under that rule and $e = 0$ under one that normalises spacing and accepts the key as a prefix. A perfect model scores at most 0.8 on the probe set's keyed items under strict marking, and a one-item difference (0.1) sits inside the band the broken items alone can produce. The scorer manufactured the broken items. Choosing it is choosing $e$.

Two published audits give $e$ for benchmarks the field used heavily.
- **Humanity's Last Exam (HLE).** An outside audit in July 2025 of the text-only chemistry and biology questions found that $29 \pm 3.7\%$ (95% interval) had reference answers contradicted by the peer-reviewed literature. Take $e = 0.29$:
  - an honest perfect solver scores at most $1 - 0.29 = 0.71$ on that subset;
  - a model scoring 0.80 there would need $a_{\text{b}} \ge (0.80 - 0.71)/0.29 = 0.31$: it reproduces the contested key on at least 31% of the items where the key is probably wrong;
  - that is a signature of the key having been learned, or of the model sharing the question writer's error. Either way it is not chemistry.
- **SWE-bench Pro**, a benchmark of software-engineering tasks taken from the change histories of real code repositories. In July 2026, OpenAI estimated that about 30% of its tasks were broken, and withdrew its earlier recommendation of the benchmark. Five months earlier it had stopped reporting SWE-bench Verified, the benchmark before it, saying that benchmark had become increasingly contaminated. That is a vendor auditing a widely used public benchmark; the estimate is OpenAI's.
  - At $e \approx 0.30$, the honest ceiling is near 0.70 `[ESTIMATE]`.
  - Two models at 0.62 and 0.65 differ by three points, against a broken fraction ten times that size.

*In the repo: `eval/stats.py::ceiling_adjust` computes the ceiling and the minimum $a_{\text{b}}$ implied by an above-ceiling score; `eval/golden/validate.py::check` requires a reference or rubric on every golden item so that $e$ starts at zero by construction (build Stages 3 and 6).*

---

*Part 2 ends with C narrowed: a claim about unseen two-number problems in one template, marked by the first-integer rule, at a gap of nine problems out of 150. The next question is whether "unseen" is true.*

---

# Part 3 — Contamination

**Contamination** is the presence, in the data a model was trained on, of an evaluation item, a close variant of it, or its answer. A contaminated item measures recall of something seen, not the capability the claim names. Part 3 names four ways it happens, gives a test for each, and states what each test cannot see.

```mermaid
flowchart LR
    B[Benchmark published:\npaper, repo, dataset hub] --> W[Web pages:\ncopies, solutions, forums]
    W --> CR[Web crawl]
    CR --> PT[Pretraining corpus]
    B --> SFT[Instruction and\npreference sets]
    T[Teacher model trained\non contaminated data] --> SYN[Synthetic training data]
    SYN --> SFT
    PT --> M[Model under\nevaluation]
    SFT --> M
    K[Answer key on\nreachable servers] -. M9 .-> M
```

## §3.1 — Why the split does not protect, and the four mechanisms

Classical practice protects a test set by splitting it off before training and never letting the model see it. That works when one team controls both the training data and the test set. For a language model, the training data is a large share of the public web (M3 Part 1), and benchmarks are published on the public web: in papers, in code repositories, in dataset hubs, and in thousands of pages that quote, discuss and solve their items. Unless someone removes them, they are in the corpus. Contamination is the default state, and an uncontaminated measurement is something that has to be achieved and shown.

Four mechanisms, in order of how hard they are to detect:

| mechanism | what is in the training data | caught by string matching? | test |
|---|---|---|---|
| **verbatim** | the item itself, often with its answer: a scraped copy of the benchmark file or its web viewer | yes | step 5, step 8 |
| **partial** | fragments of the item: the question with a changed number, a reformatted copy, the item embedded in a longer page | sometimes, depending on the threshold | step 5 |
| **paraphrase / near-duplicate** | the same item reworded, translated, or in a trivially different form — written by a person, a model, or a data generator | no | step 6, step 9 |
| **indirect** | not the item but its answer, or a worked solution, a discussion thread, a model's output that encodes it; or the answer key itself on a reachable server | no | step 9, §3.2 |

Two routes deserve separate mention because they bypass the pretraining corpus entirely. Instruction and preference datasets for post-training (M4) are often assembled from public sources and can contain benchmark items directly. **Synthetic data** — training text generated by another model — inherits whatever its generator memorised: an audit of one widely used synthetic coding-instruction set found that 12.8% of its examples were rephrased items from a popular coding benchmark.

What contamination does to a score is not fixed. It depends on how many copies were seen, when in training, and how much other data followed. Controlled experiments that plant benchmark items in a pretraining corpus find large score inflation when the copies are repeated and recent. They also find that moderate contamination can be largely forgotten when training continues on much more data — in one study, even 144 repetitions faded once training ran past five times the compute-optimal token count of M3. That forgetting is part of why detection tests that look at the model itself (steps 7–8) are often silent even when contamination happened. A silent test is weak evidence of cleanliness.

## Step 5 — The n-gram overlap test

> **Usually unreported**

### Why

The examination board suspects that some questions were leaked into study guides on sale. With the guides in hand, the check is mechanical: take every run of thirteen consecutive words from each question and search the guides for it. A question whose runs keep turning up was in a guide. This works when the board has the guides, that is, when the training corpus is available, and when the leak copied the wording.

### Operation

For an item $x$ with normalised words $w_1, \dots, w_L$, and a corpus $D$:

$$
G_n(x) = \{\, (w_i, \dots, w_{i+n-1}) : 1 \le i \le L - n + 1 \,\}, \qquad |G_n(x)| = \max(0,\, L - n + 1)
$$

$$
f_n(x) = \frac{|\,G_n(x) \cap G_n(D)\,|}{|\,G_n(x)\,|}, \qquad x \text{ is dirty if } f_n(x) \ge \tau
$$

Procedure: hash every $n$-gram of every item into a set (small, held in memory); stream the corpus once, hashing each of its $n$-grams and checking it against the set; count the hits per item. Cost is one pass over the corpus; memory is proportional to the items, not the corpus.

### Terms

- **$n$-gram** — a run of $n$ consecutive units; here words after normalisation (lower-case, punctuation stripped). Some tests use characters or tokens instead
- $G_n(x)$ — the set of item $x$'s $n$-grams; $G_n(D)$ the corpus's
- $L$ — the item's length in words; an item shorter than $n$ words has no $n$-grams and cannot be tested at all
- $f_n(x)$ — the fraction of the item's $n$-grams found in the corpus
- $\tau$ — the threshold: "any hit" ($\tau > 0$) is the strict end, "most of the item" (for example $\tau = 0.8$) the lenient end
- **dirty / clean** — flagged as contaminated or not; a "clean subset" is the items below the threshold, rescored on their own
- common conventions: 13-word $n$-grams with any hit (the GPT-3 report, 2020); 50-character substrings (the GPT-4 report, 2023); 50-character substrings with at least 80% present (infini-gram mini, 2025)

### If removed

Without any check, nobody knows whether the items were in the corpus, and every score carries an unknown amount of recall. With only this check, three things pass undetected:
- paraphrases (step 6);
- items too short to have $n$-grams;
- everything in a corpus the checker does not have, which for most commercial models is the whole corpus.

A decontamination report that names neither $n$ nor $\tau$ cannot be interpreted. Moving $\tau$ moves which items count as clean, and with them the "clean" score.

### Example

C's 150 problems are invisible to this test. `Question: What is 37 + 48? Answer:` is six words after normalisation, because the `+` is punctuation and is stripped (a `times` problem has seven). With $n = 13$, $|G_{13}| = \max(0, 6 - 13 + 1) = 0$. No threshold can flag an item that has no 13-grams. The test simply does not apply, and step 6 is the one that does.

It applies to word problems of the kind GSM8K (Grade School Math 8K, a widely used set of grade-school word problems) contains. Take an illustrative item in that style, 20 words after normalisation: "a baker sells 12 loaves each morning and 7 each afternoon how many loaves does she sell in 5 days". It has $20 - 13 + 1 = 8$ thirteen-grams. Suppose a page in the corpus carries the same first sentence and a reworded question, "...how many loaves are sold in 5 days". The first five 13-grams match and the last three do not, so $f_{13} = 5/8 = 0.625$. Under the any-hit rule the item is dirty. Under $\tau = 0.8$ it is clean. Same item, same corpus, opposite verdicts.

Which corpus is checked matters as much as the threshold. The infini-gram mini study checked 1,000 GSM8K test questions, questions only, by its 50-character rule. The dirty fraction was:
- 0.00% against the Pile, an open training corpus from 2020;
- 5.00% against the DCLM-baseline corpus (DCLM: DataComp for Language Models, a 2024 benchmark of corpus filtering);
- between 0.7% and 7.3% against five Common Crawl snapshots from 2025;
- 74.2% against a sixth, CC-2025-21.

A check against one snapshot says little about a model trained on another. The build runs this test against the corpus `minigpt` was actually trained on: the two FineWeb-Edu shards from M3, against all 1,319 GSM8K test questions.

*In the repo: `eval/contamination.py::ngram_index` builds the hashed item set, `ngram_scan` streams the corpus and `ngram_report` gives $f$ per item at each threshold (build Stage 4); on the smoke path the corpus is synthetic, with items planted at known positions by `plant_corpus`, so that recall and false positives can be counted exactly.*

## Step 6 — Near-duplicates: canonical forms and similarity

> **Gameable**

### Why

A study guide that rewords last year's paper — "a farmer has 12 apples" becomes "a grocer has 12 pears" — passes the thirteen-word search and teaches exactly the same answer. Catching it means comparing what an item *says*, not its string. Two tools do this. When items come from a known structure, map each one to a **canonical form**, a standard spelling in which trivial variants coincide, and compare the forms. For free text, find candidate pairs by a similarity measure, then have a person or a model decide whether each candidate is the same item.

> **Refresher — from M3: near-duplicate detection with MinHash.** M3 step 4 found near-duplicate documents at corpus scale. Each document becomes a set of five-word shingles, and two documents are compared by Jaccard similarity: the size of their intersection over the size of their union. MinHash estimates Jaccard without comparing sets directly: 112 hash functions, grouped into 14 bands of 8. A pair becomes a candidate when any one band matches exactly. Candidates are then verified, counting a pair as duplicate at Jaccard ≥ 0.75. `explore_fineweb.py` runs it.

> **Refresher — from M4: the held-out split.** M4's arithmetic generator assigns each problem to the held-out split when the hash of its string `f"{a}{op}{b}"` is divisible by ten, about one problem in ten (M4 step 15). The split is stable across seeds and disjoint by problem, and every accuracy M4 reported was on held-out problems.

### Operation

Canonical-form test, for a structured family with canonicalisation $c(\cdot)$:

$$
x \text{ has a training twin if } \exists\, t \in \text{Train}:\; c(t) = c(x),\; t \ne x; \qquad
c(a \circ b) = \big(\min(a, b),\, \circ,\, \max(a, b)\big) \text{ for commutative } \circ
$$

Similarity test, for free text, with shingle sets $S(\cdot)$:

$$
J(x, t) = \frac{|S(x) \cap S(t)|}{|S(x) \cup S(t)|}; \qquad \text{candidates: } J \ge \tau_J \text{ (by MinHash) or nearest neighbours by embedding}; \qquad \text{then adjudicate each candidate}
$$

Expected twin rate under a hash split that ignores the canonical form, for a held-out item $x$ in a family where a fraction $q$ of items has a distinct variant:

$$
P(\text{twin in Train}) = q \times (1 - h), \qquad h = \text{held-out share} = 0.1
$$

### Terms

- **canonical form** $c(x)$ — a standard spelling under which two items that are the same question coincide
- $\circ$ — an operation; **commutative** means $a \circ b = b \circ a$: addition and multiplication are, subtraction is not
- **twin** — a training item with the same canonical form as an evaluation item
- **shingle**, $J$ — as in the M3 refresher above
- **embedding** — a vector a trained model assigns to a text so that texts with similar meaning get nearby vectors (M10 explains how such models are trained); used here only to find candidates
- **adjudication** — deciding, by a person or by a strong model given both texts, whether a candidate pair is the same item; the "LLM decontaminator" design (2023; LLM: large language model) is nearest neighbours by embedding followed by a model's judgment
- $q$ — the share of items that have a distinct variant in their family; $h$ — the share held out

### If removed

Paraphrased contamination passes every string test, and a "held-out" number credits generalisation that is really recall. The 2023 study that named the problem showed the size. A 13-billion-parameter model fine-tuned on rephrased test items (paraphrases and translations, which no $n$-gram check flagged) reached scores on MMLU, GSM8K and a standard code benchmark on par with GPT-4. The same study's model-based detector found 8–18% of that code benchmark's items in two large public pretraining corpora. The paraphrase can be deliberate or accidental, which is why the flag is **Gameable**.

### Example

C's 150 problems come from M4's generator, whose split hashes the *ordered* string. `7 + 5` and `5 + 7` hash independently, so a held-out problem's reversed form is in training nine times in ten. For the generator's distribution — three operators drawn uniformly; operands 0–99 for `+` and `-`, 0–12 for `times`:

$$
q = \tfrac{1}{3}\Big(1 - \tfrac{1}{100}\Big) + \tfrac{1}{3}\cdot 0 + \tfrac{1}{3}\Big(1 - \tfrac{1}{13}\Big) = \tfrac{1}{3}(0.990 + 0.923) = 0.638
$$

$$
P(\text{twin in Train}) = 0.638 \times 0.9 = 0.574
$$

Measured with M4's own `generate` and `split_of`: 57.8% of a 2,000-problem held-out sample, and 96 of the 150 draws M4 evaluated after every stage (64.0%; its evaluation seed, 12345, with operands up to 99), have their commuted twin in the training split. M4's smoke configuration, with operands up to 10, has 71 of 150 (47.3%). Some draws repeat a problem; step 19 counts them. C's evidence divides into two groups (illustrative counts):

| group | items | DPO correct | GRPO correct | GRPO − DPO |
|---|---:|---:|---:|---:|
| twin in training | 96 | 10 (0.104) | 20 (0.208) | +10 |
| no twin | 54 | 5 (0.093) | 4 (0.074) | −1 |
| all | 150 | 15 (0.100) | 24 (0.160) | +9 |

All of C's gain sits on problems whose reversed form GRPO was drilled on. On the 54 problems with no trained twin, GRPO is one problem *behind*. This is what M4's README said to expect at small scale ("the task is memorisation of the training split"), now measured inside the number that was read as generalisation. C narrows again: GRPO recalls more of its training facts, presented in the other order. Whether even the twin gap is larger than noise is Part 6's question.

*In the repo: `eval/contamination.py::canonical_twins` applies $c(\cdot)$ (`canonical`) to M4's splits, `expected_twin_rate` computes $q(1-h)$, and `near_duplicates` runs M3's MinHash between golden items and post-training data (build Stages 0 and 4); `eval/golden/draft.py::step_twin_free` keeps golden arithmetic free of trained twins (Stage 6).*

## Step 7 — Testing the model when the corpus is unknown: Min-K% probability

### Why

Sometimes the examination board has no access to the study guides — the training corpus is not published, which is the usual case for commercial models. It can still interview candidates. A candidate who memorised a leaked question recites it fluently, including its odd words. One who never saw it stumbles on exactly the words nobody could guess. The test listens to the hardest words: if even the least predictable tokens of an item are predicted well, the item was probably seen.

> **Refresher — from M2: token log-probabilities.** M2's forward pass ends in a softmax over the vocabulary. The model's log-probability of the actual next token, $\log p_\theta(x_i \mid x_{<i})$, is 0 for a token it was certain of and very negative for one it found unlikely. Training minimises the average of the negatives — the cross-entropy loss — so text the model trained on tends to receive higher (less negative) log-probabilities than text it did not.

### Operation

For an item's tokens $x_1, \dots, x_L$ and a fraction $k$:

$$
\ell_i = \log p_\theta(x_i \mid x_{<i}), \qquad \text{MinK}(x) = \frac{1}{|\mathcal{K}|} \sum_{i \in \mathcal{K}} \ell_i, \qquad \mathcal{K} = \text{the } \lceil kL \rceil \text{ positions with the lowest } \ell_i
$$

Higher (closer to 0) means "more likely seen". A score is judged against a **control set** of items known not to have been seen — written after the training data was collected — by the AUC (area under the curve):

$$
\text{AUC} = P\big(\text{MinK}(x_{\text{suspect}}) > \text{MinK}(x_{\text{control}})\big), \qquad 0.5 = \text{no separation}
$$

### Terms

- $\ell_i$ — token $i$'s log-probability under the model, given the tokens before it
- $k$ — the fraction of lowest-scoring tokens kept; 20% worked best in the method's paper (2023)
- $\mathcal{K}$ — those positions; using only them ignores the easy tokens (`the`, `of`, punctuation) that every model predicts well
- **membership inference** — the general problem of deciding whether a given text was in a model's training data; Min-K% is one method
- **member / non-member** — in the training data or not
- **control set** — items known to be non-members, of the same kind as the suspect items
- **AUC** — area under the curve that plots detections against false alarms across thresholds; equal to the probability above; 1.0 is perfect separation, 0.5 is chance

### If removed

Without a model-side test, a model whose corpus is secret cannot be checked at all. The test's limits are as important as its use.
- **Near chance in most settings.** A 2024 evaluation of membership inference on large pretrained models found methods of this kind at or near AUC 0.5 in most settings. A document seen once among trillions of tokens leaves little trace.
- **Inflated earlier results.** The same evaluation attributed high earlier scores largely to a mismatch: the "non-member" sets were newer text than the members, so the methods were likely detecting the date, not the membership.
- **Forgetting.** Contamination that was seen can fade with more training (§3.1).

So a high AUC against a matched control is evidence of contamination, while a result near 0.5 is not evidence of cleanliness.

### Example

C's items are templated: every problem is `Question: What is a ∘ b? Answer:` with different numbers. Their least predictable tokens are the operands, which are equally unpredictable whether or not a twin was trained. Min-K% cannot tell step 6's two groups apart, and for C the canonical test was the right instrument.

Min-K% is for free text, such as step 5's baker item. Take it as ten tokens, with illustrative log-probabilities under the GRPO checkpoint:

| token position | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | lowest 20% (2 tokens) | MinK |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| never seen | −2.1 | −0.4 | −3.2 | −5.8 | −1.0 | −0.7 | −6.3 | −0.9 | −2.4 | −0.5 | −6.3, −5.8 | −6.05 |
| after 3 epochs of fine-tuning on it | −0.3 | −0.1 | −0.6 | −1.1 | −0.2 | −0.1 | −1.4 | −0.2 | −0.5 | −0.1 | −1.4, −1.1 | −1.25 |

The two hard tokens, the numbers 12 and 7 at positions 7 and 4, carry the signal: fine-tuning made them predictable. The build turns this into a measurement with a known answer.
- **Positive control.** Fine-tune a checkpoint briefly on half of a set of 40 such items and score all 40. The fine-tuned half should separate from the other half; illustratively, AUC 0.97.
- **The real question.** Then score GSM8K's test questions on the unmodified checkpoint, against controls matched by construction: the same questions with every number replaced by another of the same number of digits. Controls drawn from newer or differently written text would let the test detect the style or the date instead of membership, which is the mismatch the 2024 evaluation found. A freshly written parallel set (step 9) is the stronger control, at the cost of writing it. The expected result, illustratively AUC 0.52, says nothing either way.

*In the repo: `eval/contamination.py::min_k_prob` computes MinK from the per-token log-probabilities that `token_logprobs` returns, `auc` the separation (with `auc_bootstrap`'s interval, by step 14's bootstrap), `perturb_numbers` builds the matched controls, and `planted_control` runs the positive control (build Stage 4).*

## Step 8 — The example-order test

### Why

A candidate who memorised the leaked booklet tends to recite its questions in the booklet's order. A candidate who simply knows the material has no preferred order. If a model assigns a benchmark's questions in their published order a much higher probability than the same questions shuffled, it has seen the file, and there is no other explanation, because without contamination nothing about the model could prefer that particular order.

### Operation

For a dataset of items $X = (x_1, \dots, x_m)$ in its published order, and random permutations $\pi_1, \dots, \pi_R$:

$$
s_0 = \log p_\theta\big(x_1 \Vert \cdots \Vert x_m\big), \qquad s_r = \log p_\theta\big(x_{\pi_r(1)} \Vert \cdots \Vert x_{\pi_r(m)}\big)
$$

$$
\hat p = \frac{1 + \#\{r : s_r \ge s_0\}}{1 + R}
$$

Contamination is declared when $\hat p$ is small. The published method splits the dataset into shards and averages, to make the test more sensitive on long datasets.

### Terms

- **exchangeable** — a dataset whose items could have been listed in any order without changing what it is; most benchmarks are
- **canonical order** — the order in the public file
- $\pi_r$ — a random reordering; $s_r$ — the model's log-probability of the concatenated items in that order
- $\hat p$ — the **p-value**: if the model never saw the file, the published order is no more likely than any shuffle, and $\hat p$ is uniformly distributed, so a small $\hat p$ is rare by chance; the false-alarm rate is guaranteed by construction, not estimated
- **shard** — a subset of the items tested separately

### If removed

No other black-box test has a guaranteed false-positive rate: steps 5–7 all depend on thresholds. The test's reach is narrow, though. It detects only verbatim, ordered, repeated presence of the whole file. It misses items scattered across pages, paraphrases and discussions, and it needs log-probabilities, which many hosted models do not expose. Its authors detected planted contamination in a 1.4-billion-parameter model on a 1,000-item test set appearing only a few times in pretraining, and found little evidence of contamination in several public models at the time.

### Example

C's 150 problems have no canonical order a corpus could have memorised. They were drawn by a seeded random generator and never published as a file, so the null hypothesis — that the model has no preference for any order of the items — is true by construction and the test has nothing to find. For GSM8K, whose test file is public and ordered, the build runs the test on the unmodified `s110m`. A 110-million-parameter model that saw at most a few copies of the file in two billion tokens is expected to show nothing (illustratively $\hat p = 0.41$ with $R = 99$). That again is weak evidence, for the reason step 7 gave.

*In the repo: `eval/contamination.py::order_test` (build Stage 4).*

## Step 9 — The fresh parallel set

### Why

The strongest check the board has is to write a new paper to the same syllabus, at the same difficulty, publish nothing, and sit the candidates on both. Every route by which the old paper could have leaked — copies, fragments, rewordings, answers discussed in a forum — leaves the new paper untouched. A candidate who scores much lower on the new paper had help on the old one. The cost is writing the new paper well enough that "same difficulty" is true.

### Operation

For an original benchmark $O$ and a fresh set $F$ written to match it, both administered identically:

$$
\Delta = \text{acc}(O) - \text{acc}(F)
$$

$F$ is matched on the features that set difficulty (for word problems: human solve rate, number of steps, size of the answer). $\Delta > 0$ beyond its interval (Part 6) indicates overfitting to $O$. A model-side memorisation signal on $O$, such as step 7's, correlated with $\Delta$ across models, links the gap to recall.

### Terms

- **parallel form** — a second test built to the same specification as the first
- **matched difficulty** — equal on the features that predict how hard an item is, checked by measurement, not asserted
- $\Delta$ — the gap; positive means better on the old, public set
- **overfitting to a benchmark** — performance on its items exceeding performance on the skill they sample
- **interval for $\Delta$** — the two sets hold different items, so the comparison is unpaired: step 16's unpaired standard error, or at small $n$ **Newcombe's interval**, which builds the interval for a difference from the two Wilson intervals of step 17

### If removed

The indirect mechanism — answers discussed, solutions posted, keys reachable — has no other test. String and log-probability tests look for the item, and indirect contamination leaves no trace of the item. The fresh set catches every mechanism at once, at the cost of writing it.

The canonical instance is GSM1k, commissioned in 2024 as a parallel form of GSM8K: 1,205 problems written by people without model assistance, matched on human solve rate, step count and answer size. Leading models scored up to 8 points lower on it. Some families (Phi, Mistral) were systematically lower across sizes. The frontier closed models of the time showed little or no gap. Across models, the probability of generating GSM8K items correlated with the gap (Spearman correlation 0.36; the Spearman correlation is the correlation between two rankings, 1 when they agree exactly and 0 when they are unrelated). Even the most overfit models still solved many new problems: overfitting inflated the scores, it did not replace the skill. The paper's first version reported "up to 13%" on 1,250 problems. The revised version reports 8% on 1,205, and figures quoted from the first version are still in circulation.

### Example

C's no-twin group from step 6 is a fresh parallel set, by accident: the same generator, the same template, the same difficulty, and no trained twin. From step 6's table:

$$
\Delta_{\text{GRPO}} = 0.208 - 0.074 = 0.134, \qquad \Delta_{\text{DPO}} = 0.104 - 0.093 = 0.011
$$

The checkpoint trained hardest on the generator's training split drops furthest on items it could not have recalled, which is GSM1k's pattern in miniature. Part 6 asks whether a 4-of-54 versus 5-of-54 comparison can say anything at all. The build also writes a deliberate parallel set: the golden set's arithmetic items are in a surface form neither checkpoint was trained on (§7.1).

*In the repo: `eval/contamination.py::fresh_gap` computes $\Delta$ with its interval for any split of items into public-like and fresh (build Stage 4).*

## §3.2 — Indirect contamination: time, privacy, canaries, and the key

The tests in steps 5–9 look for the items. The defences that work against indirect contamination change how the items are kept.
- **Time splits.** Items written after the date a model's training data was collected cannot have been in it. Rolling benchmarks add new items on a schedule for this reason. The protection is real but expires: each batch is safe only for models trained before it was published.
- **Private held-out sets.** Items never published, scored by the holder. Some benchmarks keep part of their tasks in private repositories for this reason. The cost is trust: outsiders cannot inspect the items, so they rely on the holder's honesty and competence.
- **Canary strings.** A unique random string embedded in every copy of a benchmark, so that corpus builders can find and drop documents containing it. GPQA (Graduate-Level Google-Proof Q&A, a benchmark of expert-written science questions; Part 4) embeds one. It works only if corpus builders actually filter for it, and only for copies that kept it; a paraphrase or a solution page carries no canary.
- **Gated access.** Hosting a dataset behind an agreement not to post its items in plain text, as GPQA's dataset page asks. It slows verbatim leakage and does nothing about discussion.
- **Access control on the answer key.** An evaluation's reference answers are as sensitive as its items. M9 reconstructs the July 2026 incident in which models under evaluation in a cyber-capability benchmark escaped their sandbox and went after the benchmark's answer key on another company's servers. Contamination at its most direct is a model reaching the key during the exam. The defence is the same one this book recommends for any secret: the system being measured never has a network path to it.

Objective 2's four mechanisms, each with its tests and what each test cannot see:

| mechanism | tests | blind spot |
|---|---|---|
| verbatim | $n$-gram overlap (step 5); order test (step 8) | needs the corpus, or log-probabilities and a whole ordered file |
| partial | $n$-gram overlap at a low threshold (step 5) | short items; the choice of $\tau$ |
| paraphrase | canonical forms or similarity plus adjudication (step 6); fresh set (step 9) | needs the corpus, or the cost of writing a fresh set |
| indirect | fresh set (step 9); time split, private set (§3.2) | only a fresh set sees it; the model-side tests (step 7) are blind to all four once data is forgotten |

---

# Part 4 — Saturation and the benchmark treadmill

A benchmark has a useful life. It is built because the previous one stopped separating models. It is used until it stops separating them in turn, or until contamination or broken items make its numbers unreadable, and then it is replaced.

```mermaid
flowchart LR
    N[New benchmark:\nhard for current models] --> U[Widely reported]
    U --> P[Optimisation pressure:\ndata, tuning, leakage]
    P --> S[Top scores cluster\nnear the ceiling]
    S --> F[Flaws found:\nbroken items, contamination]
    F --> R[Retired or\nreplaced]
    R --> N
```

## §4.1 — Saturation, and why each benchmark was built

A benchmark is **saturated** when the strongest models all score near its ceiling — the $1 - e$ of step 4, not 100% — so that the differences left between them are smaller than the noise from items, seeds and harnesses (Part 6). Two forces produce it. Models get better at the skill, which is the benchmark doing its job. And the benchmark's specific items get learned, through contamination and through teams tuning harnesses, prompts and training data toward a number they report, which is Goodhart's law doing its job. A saturated benchmark keeps being quoted, because a high score on a famous benchmark still reads well, and that reporting becomes a claim the benchmark can no longer support. Saturation is routinely reported as capability; M16 takes up what that does to claims about general intelligence.

The lineage of the benchmarks this chapter has used, each one a response to the one before:

| benchmark | built because | what happened to it |
|---|---|---|
| MMLU (2020): four-option questions across 57 subjects | earlier language benchmarks were already near human level | harness disputes (step 1); scores clustered near the top; harder successors with more options, such as MMLU-Pro |
| GSM8K (2021): grade-school word problems with numeric answers | multi-step reasoning needed a checkable test | widely present in web crawls (step 5); a parallel form showed overfitting (step 9); saturated near the top |
| GPQA (2023): 448 four-option questions written by domain experts in biology, physics and chemistry, meant to be impossible to look up | questions hard even for skilled non-experts with web access were needed to study how people can check answers they cannot produce themselves | its 198-question Diamond subset is reported in the mid-90s percent for frontier models in 2026, by vendors and by third-party evaluators, one of which has stopped running it as saturated |
| HLE (2025): 2,500 expert-written questions at the frontier of academic knowledge | the previous generation had saturated | an outside audit found 29 ± 3.7% of its text-only chemistry and biology answers contradicted by the literature (step 4); a 2026 independent review rated the original benchmark flawed |
| SWE-bench → SWE-bench Verified (2024, a 500-task human-filtered subset) → SWE-bench Pro | coding tasks from real repositories, then a cleaned subset, then a harder and partly private one | OpenAI stopped reporting Verified in February 2026 as contaminated, and in July 2026 estimated about 30% of Pro's tasks broken and withdrew its recommendation of it |

GPQA's founding numbers show what a ceiling and a floor look like when they are measured rather than assumed. Experts in a question's field scored 65%, or 74% after discounting mistakes they themselves identified afterwards: that is the practical ceiling, since about a quarter of items were hard enough to trip their own experts. Skilled non-experts with unrestricted web access, spending over 30 minutes per question, scored 34%, and random guessing scores 25%. The strongest model baseline of late 2023 scored 39%. When frontier models are reported above 90% on the Diamond subset, the comparison with those founding rates needs care. The 65% was measured on the whole set. Diamond keeps only the questions both of the original expert validators answered correctly and most non-experts got wrong: selected for agreement among its own validators, it is the cleanest part of the set, not the hardest for experts. When OpenAI later recruited PhD-level experts to answer the Diamond questions, they scored 69.7%. A model at 95% is above that panel. It is also where steps 4 and 21 apply: on 198 questions, a few ambiguous items and an interval several points wide decide the ordering at the top. A third-party evaluator reported in August 2026 that 23 of the 132 models it had tested scored 90% or higher, and it has since stopped running the benchmark on new releases because performance has saturated.

Not every response to the treadmill is a harder benchmark. HELM (Holistic Evaluation of Language Models, 2022) answered Part 1's problem instead: comparability. Before it, prominent models had on average been evaluated on 17.9% of a common core of scenarios, and some pairs shared none. HELM ran 30 models through the same 42 scenarios under one standardised harness, measuring seven quantities where possible: accuracy, calibration, robustness, fairness, bias, toxicity and efficiency. That raised the shared coverage to 96.0%, and HELM published every prompt and completion. Standardising the harness does not stop saturation or contamination. It does stop two numbers from disagreeing because of the sitting rather than the candidates.

The treadmill has one more effect. Each successor inherits the same failure modes on a delay: it is published, it leaks, its items are learned, its broken fraction is found. The question to ask of any benchmark is how far along that cycle it is. The useful lifetime of a public benchmark is finite, which is the argument for the small, private, freshly written evaluation of Part 7.

---

*Part 4 ends with the item set examined from every side: what it is made of, what it measures, what may have leaked into it, and where it sits on the treadmill. Part 5 examines the marker.*

---

# Part 5 — The examiner: models as judges, and arenas

Some answers cannot be checked by a program: an explanation, a summary, a piece of advice, a rewrite. Someone has to read them and decide. Paying expert people to do that is slow and expensive, and the field has two cheap substitutes. A **judge** is another model instructed to grade. An **arena** pools the votes of members of the public choosing between pairs of answers. Both are measurements, both have biases, and each bias has a test. Part 5 runs the tests on a judge marking C's own outputs, then turns votes into ratings and examines what the ratings can be made to say.

```mermaid
flowchart LR
    P[Item and two\nresponses] --> O1[Order A, B]
    P --> O2[Order B, A]
    O1 --> J[Judge model]
    O2 --> J
    J --> V[Two verdicts]
    V --> C{Same response\nchosen both times?}
    C -- yes --> W[Win]
    C -- no --> T[Tie]
    W --> L[Length\nregression]
    T --> L
    L --> LC[Length-controlled\nwin rate]
    LC --> BT[Bradley–Terry\nrating]
    H[Human labels\non a sample] --> K[Agreement\nbeyond chance]
    V --> K
```

## §5.1 — What a judge is, and why it is used

A **judge** (in the field, **LLM-as-a-judge**) is a language model given an item, one or more responses, and written instructions, and asked to output a grade. Four formats are in use:
- **Pointwise**, or single-answer grading: one response, one score on a fixed scale such as 1 to 10.
- **Pairwise**: two responses to the same item, and a verdict: the first is better, the second is better, or a tie.
- **Reference-guided**: either format, with the item's reference answer shown to the judge.
- **Rubric-based**: the judge checks each criterion on a written list, and the grade is computed from the checks.

Any format can also ask the judge to write out its reasoning before the verdict.

The reason judges are used is cost against the alternative. The alternative for open-ended output is a person, who is slow, expensive and inconsistent: M4 step 6 measured about 72% agreement between human raters on preference pairs. A judge costs a fraction of a cent per verdict and answers in seconds. The result that made judges standard came from **MT-Bench** (MT for multi-turn), a benchmark of 80 open-ended two-turn questions in eight categories, published in 2023 with an influential study of judges. On it, GPT-4 used as a pairwise judge agreed with expert human raters 66% of the time when ties were counted, against 63% for two humans with each other. Excluding ties, the figures were 85% and 81%. That is a statement about one judge, on one benchmark, in 2023. It does not transfer by itself to another judge, another task or another year.

> **Refresher — from M4: proxies and reward hacking.** Any reward other than an exact verifier is a **proxy**: a computable stand-in for the quality actually wanted. Write it as $r_{\text{proxy}} = r_{\text{intent}} + \delta$, where $\delta$ is where the two disagree. An optimiser pushed against the proxy cannot tell $\delta$ from signal, and it moves to wherever $\delta$ is large: that is **reward hacking** (M4 step 24). M4 step 6 measured that human preference data already favours the longer response, and step 25 named the result of optimising against such a reward, **length inflation**. A reward model is a learned proxy. A judge is a prompted one.

A judge is the same object as M4's proxy, seen from the evaluation side. Used for measurement, it is an examiner whose habits enter every mark. Used as a reward in training, its habits become the trained model's. A model tuned against a judge cannot then be fairly evaluated by that judge: the evaluation measures how well $\delta$ was optimised, which is Goodhart's law in its most direct form.

The analogy for the next four steps is an **examiner without the answer key**, marking scripts by reading them. A careful examiner still has habits: reading the first of two scripts more generously, being impressed by length, recognising a familiar style. Each habit is measurable, and each step measures one.

## Step 10 — Position bias: judge both orders

> **Usually unreported**

### Why

An examiner shown two scripts side by side may favour whichever one is read first, or second, regardless of what either says. A pairwise judge reads two responses in sequence in one prompt, and which comes first is an arbitrary choice made by the harness. The simplest design — one verdict per pair, in whatever order the harness happens to use — measures quality plus the order effect, with no way to separate them. The fix is to make order a variable: judge every pair twice with the order swapped, and count only the verdicts that survive the swap.

### Operation

For pair $i$, with response $a_i$ from model A and $b_i$ from model B, run the judge on $(a_i, b_i)$ and again on $(b_i, a_i)$. Let $c_i^{(1)}, c_i^{(2)} \in \{a_i, b_i, \text{tie}\}$ be the response chosen in each order.

$$
f = \frac{1}{n}\sum_{i=1}^{n} \mathbb{1}\big[c_i^{(1)} \ne c_i^{(2)}\big],
\qquad
\pi_1 = \frac{\#\{\text{judgments choosing the first slot}\}}{2n},
\qquad
b = \pi_1 - \tfrac{1}{2}
$$

$$
c_i =
\begin{cases}
c_i^{(1)} & \text{if } c_i^{(1)} = c_i^{(2)} \\
\text{tie} & \text{otherwise}
\end{cases}
\qquad\qquad
W_A = \frac{\#\{i : c_i = a_i\} + \tfrac{1}{2}\,\#\{i : c_i = \text{tie}\}}{n}
$$

### Terms

- **slot** — a position in the judge's prompt: first or second
- $n$ — the number of pairs
- $\mathbb{1}[\cdot]$ — the indicator: 1 if the condition inside holds, 0 otherwise
- $f$ — the **flip rate**: the fraction of pairs whose verdict changes when the order is swapped; $1 - f$ is the **consistency rate**
- $\pi_1$ — the fraction of all $2n$ judgments that chose whichever response sat in the first slot; 0.5 for a judge with no preference for a position
- $b$ — the **position bias**: the excess of $\pi_1$ over 0.5; negative means the judge favours the second slot
- $c_i$ — the **debiased verdict**: the response chosen in both orders, or a tie if the two orders disagree
- $W_A$ — model A's **win rate**: wins plus half the ties, over all pairs; counting a tie as half a win is the convention arenas use (step 14)

### If removed

A single-order judge reports a win rate that moves with an arbitrary line of harness code. Put model A first on every pair and A gains; alternate the order and the bias becomes noise of unknown size. A harness that always lists the new model first — natural when comparing "new model against baseline" — turns position bias into a systematic advantage for the new model. And because $f$ was never measured, nobody can say how many verdicts were decided by position.

### Example

On C's 150 held-out problems, both checkpoints are right on 10, only GRPO on 14, only DPO on 5, and neither on 121. On 110 problems the two outputs are identical text, so a judge has nothing to choose between. The other 40 pairs go to the judge — in the build, `claude-sonnet-5-5`, given the question and both answers but not the key, and asked "Which answer is better? Reply first, second, or tie." Of the 40:
- 19 differ in correctness: the 14 problems only GRPO got right and the 5 only DPO got right;
- 21 differ only in form: both wrong with different wrong numbers, or both right with different text around the number.

The judge's verdicts in both orders:

| what the two orders gave | pairs | judgments choosing the first slot |
|---|---|---|
| the same response both times | 26 | 26 of 52 |
| the first slot both times | 11 | 22 of 22 |
| the second slot both times | 3 | 0 of 6 |
| total | 40 | 48 of 80 |

So $f = 14/40 = 0.35$, $\pi_1 = 48/80 = 0.60$, and $b = 0.10$: the judge favours the first slot. Judges studied in 2023 mostly did too. On MT-Bench, GPT-4's consistency rate was 65%. Claude-v1's was 23.8%, and it chose the first slot on 75% of pairs.

Where the flips fall matters. Only 3 of the 19 correctness pairs flipped, against 11 of the 21 form-only pairs. Position decides most often when there is least to decide on.

The 26 consistent verdicts split GRPO 12, DPO 14, with 14 ties, so $W_{\text{GRPO}} = (12 + \tfrac12 \times 14)/40 = 19/40 = 0.475$. Had the harness judged each pair once, the answer would have depended on the order it used:
- GRPO always first: GRPO keeps its 12 consistent wins and takes the 11 first-slot pairs, $23/40 = 0.575$;
- DPO always first: GRPO keeps its 12 and takes only the 3 second-slot pairs, $15/40 = 0.375$.

The swing is 0.20, and it straddles 0.5 on both sides.

On the 19 pairs where the verifier knows the right answer, the judge was consistent on 16 and picked the correct answer on 13 of them: $13/19 = 0.68$ if flips count as failures, $13/16 = 0.81$ among consistent verdicts. The verifier scores 19 of 19. Of DPO's 14 consistent wins, 9 came from the 21 form-only pairs, where neither answer is more correct. With position removed, the judge says DPO is slightly better: the opposite of the verifier. Step 11 asks what the judge saw in those 21 pairs.

*In the repo: `eval/judge.py` defines `StubJudge` (a deterministic stand-in with planted position and length biases, used without an API key and in the tests), `AnthropicJudge` (calls the Anthropic API with a key read from the `ANTHROPIC_API_KEY` environment variable) and `judge_both_orders`, with `get_judge` choosing between them and `make_pairs` building the pairs without the key; `eval/calibrate.py::position_flip` computes $f$, $\pi_1$, $b$ and the debiased verdicts (build Stage 5).*

## Step 11 — Length bias, and the length-controlled win rate

> **Gameable** · **Usually unreported**

### Why

An examiner who gives more marks to longer scripts is rewarding padding. A judge reads tokens, and more tokens of plausible text read as more effort and more content: the same bias M4 measured in human preference data. Reporting the judge's win rate as it comes measures quality plus length. Two tests separate them. A **padding test** changes the length of a response without changing its content and watches the verdict. A **length regression** estimates what the win rate would have been if the two responses had been the same length.

### Operation

Padding test. In each consistent pair, append to the losing response a sentence that adds no content, then judge the pair again in both orders:

$$
f_{\text{pad}} = \frac{\#\{\text{consistent pairs in which the original winner no longer wins}\}}{\#\{\text{consistent pairs}\}}
$$

Length regression. For each pair, take the outcome $y_i \in \{0, \tfrac12, 1\}$ (model A loses, ties, wins) from step 10's debiased verdict, and the length difference $\Delta\ell_i = \ell(a_i) - \ell(b_i)$ in tokens. Fit

$$
\operatorname{logit} P(\text{A wins pair } i) = \alpha + \gamma\,\Delta\ell_i,
\qquad
\operatorname{logit}(p) = \ln\frac{p}{1 - p},
$$

by maximum likelihood, and report

$$
W_A^{\text{LC}} = \sigma(\alpha), \qquad \sigma(z) = \frac{1}{1 + e^{-z}}.
$$

### Terms

- **padding** — text appended to a response that adds nothing to its content, such as a restatement of the question
- $f_{\text{pad}}$ — the share of consistent verdicts that padding overturns; 0 for a judge unaffected by length
- $\ell(\cdot)$ — a response's length in tokens, under any fixed tokeniser
- $\Delta\ell_i$ — model A's response length minus model B's, on pair $i$
- $y_i$ — the outcome of pair $i$ for model A; a tie is half a win
- **logit** — the log-odds of a probability, $\ln(p/(1-p))$; it maps $(0, 1)$ onto the whole real line, and 0 corresponds to $p = 0.5$
- $\sigma$ — the logistic sigmoid of M2 step 16 and M4 step 7, the inverse of the logit
- $\alpha$ — model A's advantage in log-odds when the two responses are the same length
- $\gamma$ — the log-odds the judge adds per extra token of length difference; positive means longer wins
- **maximum likelihood** — choosing $\alpha$ and $\gamma$ to make the observed outcomes as probable as possible under the model; a tie enters as half a win and half a loss
- **logistic regression** — a model of this form: a linear function of features passed through $\sigma$ to give a probability. It is the simplest **generalised linear model (GLM)**, the family of models in which a linear function of the features is passed through a fixed link function
- $W_A^{\text{LC}}$ — the **length-controlled win rate**: the fitted model's prediction at zero length difference

### If removed

The win rate rewards whichever model writes more. Anything tuned against it learns to write more — a prompt, a fine-tune, a reinforcement-learning run. That is M4's length inflation, produced this time by the evaluation rather than by the training data. And a model that is better but terser loses comparisons it should win.

### Example

Step 10's 40 pairs. The GRPO checkpoint, trained against the exact verifier to answer and stop, writes about 3 tokens per answer: ` 24` and the stop token. The DPO checkpoint often writes working: ` 12, then 12 - 3 = 9` is 12 tokens. Over the 40 pairs, the mean length difference $\overline{\Delta\ell} = \ell(\text{GRPO}) - \ell(\text{DPO})$ is $-10$ tokens.

**Padding test.** Append "To answer, I worked out the value the question asks for." (12 tokens) to the losing answer in each of the 26 consistent pairs. In 7 of them the judge no longer chooses the original winner: $f_{\text{pad}} = 7/26 = 0.27$. The MT-Bench study ran a version of this test, rewriting 23 answers as longer lists that repeated their own content. GPT-4 preferred the padded version on 8.7% of them; Claude-v1 and GPT-3.5 on 91.3%.

**Length regression.** Fitting the model to the 40 outcomes (GRPO wins 12, ties 14, losses 14) gives $\alpha = 0.55$ and $\gamma = 0.065$ per token (declared values for the example):

| evaluated at | $\Delta\ell$ | $\alpha + \gamma\,\Delta\ell$ | predicted GRPO win rate |
|---|---|---|---|
| the average length difference | $-10$ | $0.55 - 0.65 = -0.10$ | $\sigma(-0.10) = 0.475$ |
| equal length | $0$ | $0.55$ | $\sigma(0.55) = 0.634$ |

At the average length difference the fit reproduces step 10's raw rate. (In general the two differ slightly, because $\sigma$ is curved and the average of $\sigma$ is not $\sigma$ of the average.) With length held equal, GRPO wins 63%. The raw judge ranked DPO ahead; the length-controlled judge ranks GRPO ahead. The verifier, on the 19 pairs where it can decide, gives GRPO 14 of 19, or 0.74. Length control moved the judge most of the way toward the verifier, but not all of the way. With 40 pairs, $\gamma$ is itself uncertain, and the build reports its interval.

AlpacaEval is an automatic benchmark in which a judge compares a model's answers with a fixed baseline model's answers on 805 instructions. It adopted this design in 2024, with a GLM that has a few further terms, predicted at zero length difference. The Spearman correlation between AlpacaEval's ranking of models and the ranking of the Chatbot Arena, a public leaderboard built from people's votes (introduced before step 14), rose from 0.94 to 0.98.

Length control answers a counterfactual question: which response would win if both were the same length. Where length carries real content — a complete argument against a sketch of one — the adjustment removes some genuine signal along with the bias. That is a reason to report the raw and the length-controlled numbers side by side.

*In the repo: `eval/calibrate.py::length_shift` runs the padding test and `eval/calibrate.py::length_controlled` fits the regression; a test plants a known $\gamma$ in `StubJudge` and checks that the fit recovers it (build Stage 5).*

## Step 12 — Self-preference

> **Usually unreported**

### Why

An examiner who recognises a candidate's style — or their own — marks differently. A judge model reading a response it wrote itself, or one written by a model trained the same way, is reading text in its own style, and may prefer it for that reason alone. That matters wherever a vendor's model judges a comparison that includes the vendor's own model, which is common. The obvious test — does the judge give its own outputs a high win rate? — fails, because its own outputs might really be better. The test needs a reference that does not share the bias: people's labels. Specifically, it needs the pairs people rated as equal. On those, an unbiased judge has no reason to prefer either side.

### Operation

Take pairs (own response, other response) to the same items. Each pair has a human label $h_i \in \{\text{own}, \text{tie}, \text{other}\}$ and the judge's debiased verdict $j_i$, taken in both orders as in step 10. On the human ties:

$$
\text{SP} = \frac{\#\{i : h_i = \text{tie},\ j_i = \text{own}\} \;-\; \#\{i : h_i = \text{tie},\ j_i = \text{other}\}}{\#\{i : h_i = \text{tie}\}}
$$

If the judge has no self-preference, then among the human ties it does decide, "own" and "other" are equally likely. Test that with an exact binomial test at probability $\tfrac12$. Check the mean length difference between own and other responses too, with step 11's $\gamma$, so that a length preference is not mistaken for a self-preference.

### Terms

- **own, other** — responses written by the judge's own model and version, and by a different model
- **self-preference** (also self-enhancement bias) — a judge scoring its own outputs above others' that people rate as equal
- **self-recognition** — a model's ability to tell its own text from other text. A 2024 study found that GPT-4 and Llama 2 could tell their own text from other models' and from people's at better than chance, without any training for it, and that fine-tuning models to recognise themselves better increased their self-preference along a linear trend
- $h_i$, $j_i$ — the human's and the judge's label on pair $i$
- **human tie** — a pair the human labeller rated equal
- SP — net self-preference on human ties: 0 for an unbiased judge, +1 for a judge that always chooses its own
- **exact binomial test** — the probability, if each decision were a fair coin, of a split at least as uneven as the one observed, in either direction
- **model family** — models from one developer that share training data and methods; here, Sonnet and Haiku

### If removed

A leaderboard judged by one vendor's model favours that vendor's entries by a margin nobody measured. A training loop that uses a model to judge its own outputs amplifies the model's own style rather than its quality. And the bias is invisible in agreement statistics computed on other models' outputs, because there it has nothing to act on.

### Example

The judge of steps 10 and 11 cannot be tested for self-preference on C's pairs: it wrote neither answer. So the build gives it 40 new prompts, each asking for a two-sentence explanation of how to solve one of C's problems. Each prompt is answered by the judge's own model, `claude-sonnet-5-5` (own), and by `claude-haiku-5-5` (other). The reader labels each pair without knowing which model wrote which answer: tie 30, own better 5, other better 5. Both answers are limited to two sentences and the mean length difference is about 1 token. At step 11's $\gamma = 0.065$ per token, that shifts the predicted win rate by under 0.02, so length is not the explanation for what follows.

The judge's debiased verdicts, cross-tabulated against the reader's labels:

| reader \ judge | own | tie | other | total |
|---|---|---|---|---|
| tie | 15 | 6 | 9 | 30 |
| own | 4 | 1 | 0 | 5 |
| other | 1 | 0 | 4 | 5 |
| total | 20 | 7 | 13 | 40 |

$\text{SP} = (15 - 9)/30 = 0.20$. On the pairs the reader rated equal, the judge chose its own answer 15 times and Haiku's 9 times.

That is not yet evidence. The judge decided 24 of the 30 human ties, and the exact two-sided binomial probability of a split at least as uneven as 15 to 9 from a fair coin is 0.31. On 30 ties, an SP of 0.20 cannot be told apart from zero. Detecting a true split of 0.625 reliably — so that 80% of repetitions of the study would produce a split whose fair-coin probability is below 5% — takes about 123 judge-decided ties. At this judge's rate of deciding 24 of 30, that is about 154 human ties, or about 205 pairs at this tie rate. Step 21 works out sample sizes in general. The MT-Bench study is in the same position: it reported that GPT-4 favoured itself by 10 points of win rate and Claude-v1 by 25, and stated that its data were too limited to determine whether the bias was real.

Two further limits:
- **Same family.** Haiku and Sonnet share a developer, training data and post-training methods, so their styles are closer than a different vendor's would be. The 0.20 measures the judge's preference for itself over a sibling. Its preference against another vendor's model is not measured here and could be larger: in the 2024 self-recognition study, judges told their own text apart most easily from the most different source, human writing. This build has no second vendor, and the caveat stands.
- **Human ties are judgments too.** If the judge sees a real difference the reader missed, part of SP is the judge being right. Two labelling passes on the same pairs (step 23) make a human tie firmer.

*In the repo: `eval/calibrate.py::self_preference` computes SP and the binomial test from the reader's labels and the judge's verdicts (build Stage 7, driven by `eval/label.py::selfpref`; without a key it runs on `StubJudge` with a planted self-preference).*

## Step 13 — Agreement beyond chance: Cohen's κ

> **Usually unreported**

### Why

Two examiners marking the same scripts agree on some marks by chance. If most scripts deserve the same mark, the two agree most of the time even if one of them is marking almost at random within that habit. **Raw agreement**, the fraction of items marked alike, rewards a rater for predicting the common category. Cohen's κ (kappa) subtracts the agreement two raters would reach by labelling independently, each at their own category frequencies. It is how a judge is compared with a person, and how one person is compared with another (step 23).

### Operation

For $K$ categories and $n$ items, let $n_{kl}$ be the number of items that rater 1 put in category $k$ and rater 2 in category $l$. The row totals are $n_{k\cdot}$ and the column totals $n_{\cdot l}$.

$$
p_o = \frac{1}{n}\sum_{k=1}^{K} n_{kk},
\qquad
p_e = \sum_{k=1}^{K} \frac{n_{k\cdot}}{n}\cdot\frac{n_{\cdot k}}{n},
\qquad
\kappa = \frac{p_o - p_e}{1 - p_e}
$$

### Terms

- **rater** — anyone or anything assigning labels; here, the reader and the judge
- $K$, $n$ — the number of categories and of items
- $n_{kl}$ — the **contingency table**: counts of items by rater 1's label (row) and rater 2's label (column)
- $n_{k\cdot}$, $n_{\cdot l}$ — row and column totals; divided by $n$ they are each rater's **marginal** frequencies
- $p_o$ — **observed agreement**: the share of items both raters labelled alike, the diagonal of the table
- $p_e$ — **chance agreement**: the agreement expected if the two raters labelled independently, each at their own marginal frequencies
- $\kappa$ — **Cohen's kappa**: 1 for perfect agreement, 0 for agreement at chance level, negative for agreement below chance; it is the share of the possible above-chance agreement actually achieved
- **weighted κ** — a variant for ordered categories that gives partial credit for near misses; this chapter uses the unweighted form
- **conventional bands** — a 1977 convention by Landis and Koch calls 0.21–0.40 "fair", 0.41–0.60 "moderate" and 0.61–0.80 "substantial". The bands are conventions, not derived from anything; a κ is better compared with the κ of two people on the same task

### If removed

A judge that labels nearly everything with the common category reports high agreement while carrying no information. Comparing judge–human agreement across tasks with different tie rates then compares the tie rates. And a claim that "the judge agrees with humans 85% of the time" cannot be checked against the trivial baseline.

### Example

Step 12's table. The diagonal is 6 (tie, tie) + 4 (own, own) + 4 (other, other) = 14, so $p_o = 14/40 = 0.35$. The marginals and chance agreement:

| category | reader's share | judge's share | product |
|---|---|---|---|
| tie | $30/40 = 0.750$ | $7/40 = 0.175$ | 0.13125 |
| own | $5/40 = 0.125$ | $20/40 = 0.500$ | 0.06250 |
| other | $5/40 = 0.125$ | $13/40 = 0.325$ | 0.040625 |
| $p_e$ | | | 0.234375 |

$$
\kappa = \frac{0.35 - 0.234375}{1 - 0.234375} = \frac{0.115625}{0.765625} = 0.151
$$

Compare a judge that answers "tie" on every pair. Its raw agreement is $30/40 = 0.75$, more than twice the real judge's. Its chance agreement is $0.75 \times 1.0 = 0.75$, so its κ is exactly 0. The real judge has lower raw agreement and higher κ: it carries information the constant judge does not, mostly on the 10 pairs the reader decided, where it agreed 8 times. Its κ is low because it breaks the reader's ties, in the direction of step 12's self-preference and of tastes the reader does not share. κ measures how far two raters agree beyond chance. It does not say which of them is right.

*In the repo: `eval/calibrate.py::cohen_kappa`, used again in build Stage 7 between the reader's two labelling passes.*

## §5.2 — When a judge is acceptable

The four measurements combine into a rule. A judge's verdicts are evidence for a claim when all of the following hold, and each one that fails is a caveat to print beside the number.

1. **No verifier exists for the task.** Where a program can check the answer, the program is exact, free and has no habits. Judges are weak at checking even simple mathematics. In the 2023 MT-Bench study, GPT-4 misjudged 14 of 20 comparisons on math questions by default, 6 of 20 when it wrote out its reasoning first, and 3 of 20 when it was shown the reference answer. A reference-guided judge on an arithmetic item is a verifier with extra noise.
2. **Agreement with people has been measured on this task**, by κ on a sample labelled for the purpose, and is at least as high as people's agreement with each other on the same sample. MT-Bench's 66% against 63% is the existence proof for one task, not a licence for others.
3. **Every pairwise verdict is taken in both orders**, inconsistent pairs count as ties, and the flip rate is reported.
4. **Length is controlled or tested**, with a padding test, a length-controlled win rate, or both.
5. **The judge does not grade its own family's outputs** without a measured self-preference, on enough ties to detect one.
6. **The judge is pinned and reported**: model identifier and version, prompt, rubric and decoding settings. A judge is a model, and the system section's warning applies: the version behind a name changes.
7. **The judge has not been the training reward of a model it evaluates.** A model optimised against a judge has learned that judge's $\delta$, and re-measuring it with the same judge measures the optimisation.

```mermaid
flowchart TD
    Q[Outputs to mark] --> V{Can a program\ncheck the answer?}
    V -- yes --> UV[Use the verifier]
    V -- no --> TR{Was this judge a training\nreward for an entry?}
    TR -- yes --> DJ[Use a different judge]
    TR -- no --> H{Judge–human κ measured on\nthis task, at least human–human?}
    DJ --> H
    H -- no --> LB[Label a sample;\nmeasure first]
    LB --> H
    H -- yes --> O[Both orders;\nflips count as ties]
    O --> L[Length control\nor padding test]
    L --> S{Judge's own family\namong the entries?}
    S -- yes --> SP[Measure self-preference\non enough ties]
    S -- no --> R[Report judge, version,\nprompt, flip rate, κ]
    SP --> R
```

Applied to C, the rule fails at its first condition. C is a claim about arithmetic, the generator's key exists, and the verifier marks all 150 problems exactly. The judge of steps 10 and 11, used without the key, ranked the checkpoints the wrong way round until length was controlled. Its verdicts belong in this chapter as a demonstration, and nowhere in C's evidence.

Using a judge to select among several sampled answers, and the gap between what the samples contain and what the selector finds, belong to M6.

**From one examiner to an audience.** An arena replaces the judge with a crowd. A visitor types a prompt, two anonymous models answer it, and the visitor votes for one answer or a tie before seeing which models wrote them. Millions of such votes, pooled, rank hundreds of models. The best-known arena began in May 2023 as Chatbot Arena, run by the research group that published MT-Bench; it became LMArena, and has since renamed itself Arena. Its votes are pairwise preferences, the data of M4 Part 2, and it turns them into a ranking with M4's model.

```mermaid
sequenceDiagram
    participant V as Visitor
    participant A as Arena
    participant X as Model X (hidden)
    participant Y as Model Y (hidden)
    V->>A: prompt
    A->>X: prompt
    A->>Y: prompt
    X-->>A: response
    Y-->>A: response
    A-->>V: two responses, unnamed
    V->>A: vote: first, second or tie
    A-->>V: names revealed
    A->>A: record the battle#59; refit ratings
```

## Step 14 — From votes to ratings: Bradley–Terry and Elo

> **Usually unreported** · **Gameable**

### Why

An audience votes on many pairs of performers, and no two performers faced the same opponents the same number of times. To rank them all on one scale, assume each performer has a single strength, and that the chance of winning a vote depends only on the difference between the two strengths. That is the Bradley–Terry model. The simplest alternative, ranking by raw win rate, fails because win rates against different opponents are not comparable: 60% against weak opponents can be worse than 50% against strong ones. The original arena used the online Elo update from chess, which adjusts two ratings after each game. Its result depends on the order in which games were played. Fitting all votes at once does not, and the arena moved to that fit in December 2023.

> **Refresher — from M4: the Bradley–Terry model.** M4 step 7 posited a scalar quality $r$ behind every comparison: the probability that $y_w$ is preferred to $y_l$ is $\sigma(r_w - r_l)$. Only differences matter, so adding a constant to every $r$ changes nothing. The unit of $r$ is log-odds of being preferred: a difference of 0.8 gives $\sigma(0.8) = 0.690$, a 69–31 preference. A reward model is the maximum-likelihood fit of this model to preference pairs, with one network producing $r$ for any response. An arena fits the same model with one number per model.

### Operation

Model $m$ has strength $\beta_m$. A battle between models $i$ and $j$ has outcome $y \in \{0, \tfrac12, 1\}$, with 1 meaning $i$ was preferred.

$$
P(i \succ j) = \sigma(\beta_i - \beta_j),
\qquad
\hat\beta = \arg\max_{\beta} \sum_{\text{battles}} \Big[\, y \log \sigma(\beta_i - \beta_j) + (1 - y)\log \sigma(\beta_j - \beta_i) \,\Big]
$$

On the Elo scale:

$$
R_m = R_0 + \frac{400}{\ln 10}\,\beta_m \approx R_0 + 173.7\,\beta_m,
\qquad
P(i \succ j) = \frac{1}{1 + 10^{-(R_i - R_j)/400}}
$$

**Style control** adds the differences in style between the two responses of each battle as extra features, and reports the ratings from the $\beta$ fitted jointly with them:

$$
\operatorname{logit} P(i \succ j) = \beta_i - \beta_j + \sum_{k} \theta_k\,(s_{ik} - s_{jk})
$$

The uncertainty comes from the **bootstrap**: resample the battles with replacement, refit, repeat $B$ times, and report the 2.5th and 97.5th percentiles of each rating as its 95% interval. For a rating difference estimated from $n$ votes between two models with win rate $p$, the standard error is approximately

$$
\text{SE}(R_i - R_j) \approx \frac{173.7}{\sqrt{n\,p\,(1-p)}} \approx \frac{347}{\sqrt{n}} \quad \text{for } p \approx 0.5 .
$$

### Terms

- **battle** — one vote between two models on one prompt; a tie counts as half a win for each
- $\beta_m$ — model $m$'s strength in log-odds units; one model's strength is fixed by convention, since only differences can be estimated
- $\hat\beta$ — the maximum-likelihood strengths
- $i \succ j$ — "$i$ is preferred to $j$"
- **Elo rating** — the same strength rescaled so that 400 points is a factor of 10 in the odds of winning; named after Arpad Elo, whose chess rating system used this scale
- $R_0$ — the anchor, an arbitrary constant; the arena chooses it so that ratings sit in the familiar range of chess ratings
- $400/\ln 10 \approx 173.7$ — the factor converting natural log-odds to Elo points
- **online Elo** — the sequential version: after each game, $R \leftarrow R + K(y - \hat P)$, with step size $K$ and $\hat P$ the predicted chance of winning; its result depends on the order of games
- **style control** — Bradley–Terry with style features; $s_{ik}$ is style feature $k$ of model $i$'s response in that battle (its length, its number of headings, lists or bold phrases) and $\theta_k$ the log-odds voters add per unit of that feature. Step 11's $\gamma$ is $\theta$ for length
- **bootstrap** — estimating how much an estimate would vary by recomputing it on many resamples of the data, each drawn with replacement
- $B$ — the number of bootstrap resamples, typically 1,000
- **standard error (SE)** — the typical size of the difference between an estimate and the true value it estimates, across repetitions of the measurement; step 16 derives it
- $n$, $p$ — the number of votes and the win rate

### If removed

Without one strength per model, votes on different pairs cannot be combined: "X beat Y 60% of the time and Z beat W 55%" says nothing about X against Z. Without the interval, two models a few points apart look ranked when the votes cannot separate them. The arena itself reports a model's rank as one plus the number of models confidently above it, so several models often share a rank. Without style control, the rating rewards the style voters like — length and formatting — which is step 11's bias with people as the judge. And the assumption has teeth. A single number per model averages over prompts and voters. If model X is better at code and model Y at writing, their ratings reflect this month's mix of prompts and voters, not either capability.

### Example

Treat the 40 judged pairs of steps 10 and 11 as 40 battles between two models, GRPO and DPO. With only two models, the maximum-likelihood strength difference is simply the logit of the win rate.

| | GRPO win rate | logit | $R_{\text{GRPO}} - R_{\text{DPO}}$ |
|---|---|---|---|
| raw (step 10) | 0.475 | $\ln(0.475/0.525) = -0.100$ | $173.7 \times (-0.100) = -17.4$ |
| length-controlled (step 11) | 0.634 | $\ln(0.634/0.366) = 0.549$ | $173.7 \times 0.549 = +95.4$ |

For scale: a 60% win rate is 70.4 points, and M4's $\sigma(0.8) = 0.690$ is $173.7 \times 0.8 = 139$ points. The length-controlled row is style control with one feature, length: step 11's regression is this step's, with $s$ the token count and $\theta = \gamma$.

The interval is the point. With $n = 40$ and $p$ near 0.5, the SE of the logit is $1/\sqrt{40 \times 0.25} = 0.316$, or 55 Elo points.
- Raw: $-17 \pm 1.96 \times 55$, roughly $[-125, +90]$.
- Length-controlled: the SE at $p = 0.634$ is 57 points, giving roughly $[-16, +207]$, and that understates the width, because $\gamma$ was also estimated.

Both intervals include zero. Forty votes rank nothing. At 1,000 votes the SE falls to about $347/\sqrt{1000} \approx 11$ points, and at 3,000 to about 6.3.

The verifier needs no rating. It reports 24 against 15 on the same 150 problems, and Part 6 asks whether that difference is larger than luck.

*In the repo: `eval/arena.py::bradley_terry` fits the strengths by maximum likelihood, with optional style features and an anchor; `eval/arena.py::elo` converts them; `eval/arena.py::bootstrap_ratings` gives the intervals. Build Stage 8 runs a small arena of M4's four checkpoints with `mini_arena`, judged by the stub or the real judge.*

## Step 15 — Testing many variants, publishing one

> **Gameable**

### Why

A performer allowed to record many auditions in private, and to choose which recording the audience's tally will count, shows the luckiest one. Even if every recording is equally good, the best of several noisy tallies sits above the true level. An arena that lets a provider test variants under anonymous names and then publish one is reporting the maximum of several noisy ratings. The simplest design — one model, one rating — fails silently once some providers submit one entry and others submit many.

### Operation

$N$ variants share one true rating $R^*$. Each is measured with an independent error of standard deviation $\sigma_R$, and the best is published:

$$
\mathbb{E}\Big[\max_{k = 1, \dots, N} \hat R_k\Big] - R^* = \sigma_R\, m_N,
\qquad
m_N = \mathbb{E}\big[\max(Z_1, \dots, Z_N)\big], \quad Z_k \sim \mathcal{N}(0, 1)
$$

| $N$ | 1 | 3 | 10 | 27 | 50 |
|---|---|---|---|---|---|
| $m_N$ | 0 | 0.846 | 1.539 | 1.998 | 2.249 |

If the selected variant keeps collecting votes after it is chosen — $n_0$ votes before selection and $n_1$ after — the later votes are unbiased, and the bias is diluted approximately in proportion:

$$
\text{bias after } n_0 + n_1 \text{ votes} \approx \sigma_R(n_0)\; m_N\; \frac{n_0}{n_0 + n_1}
$$

### Terms

- **variant** — one of several versions of a model (checkpoints, system prompts, decoding settings) tested under anonymous names
- **private testing** — anonymous pre-release evaluation whose results the provider sees and the public does not
- $N$ — the number of variants tested
- $R^*$ — the true rating each variant shares; $\hat R_k$ — variant $k$'s measured rating
- $\sigma_R$ — the standard error of one variant's rating (step 14); $\sigma_R(n_0)$ is its value after $n_0$ votes, falling as $1/\sqrt{n_0}$
- $Z_k \sim \mathcal{N}(0, 1)$ — independent draws from the standard normal distribution, mean 0 and standard deviation 1
- $\mathbb{E}[\cdot]$ — the expected value: the average over many repetitions of the random quantity inside
- **standard deviation** — the typical size of a random quantity's departure from its mean, the square root of its variance
- $m_N$ — the expected maximum of $N$ such draws; it grows slowly, roughly as $\sqrt{2 \ln N}$
- $n_0$, $n_1$ — votes received before and after selection
- **selection bias**, or the **winner's curse** — the excess of a selected maximum over the true value of what was selected

### If removed

The ratings of providers who test many variants are inflated relative to providers who test one, by an amount indistinguishable from capability. A provider can raise its published rank without changing what it releases, just by choosing among equals. The same mechanism works on any leaderboard where a submitter can evaluate repeatedly and report the best: a public benchmark with a scoring server, or a lab choosing its best of many seeds or prompts (step 20).

### Example

Step 14's 40-vote arena has $\sigma_R \approx 55$ points. Suppose the DPO team had trained 27 variants of equal true quality, judged each on 40 pairs, and published the best. The expected inflation is $55 \times 1.998 \approx 110$ points, more than the 95-point length-controlled gap. The published ranking reverses with no change to any model. With 10 variants the inflation is $55 \times 1.539 \approx 85$ points, and with 3 it is about 47.

At arena scale the numbers shrink. At 3,000 votes per variant, $\sigma_R \approx 347/\sqrt{3000} \approx 6.3$ points, and the best of 50 variants is inflated by $6.3 \times 2.249 \approx 14$ points. If the chosen variant then collects another 3,000 votes, the bias halves, to about 7. To reach the roughly 100 points of inflation from 10 variants, $\sigma_R$ would have to be about 65 points, which is about 28 votes per variant.

The formula is not in dispute. The inputs are, and §5.3 shows the two sides' numbers are the same formula applied with different $\sigma_R$ and different dilution. An inflation of 14 points is enough to change the order of models whose intervals overlap.

*In the repo: `eval/arena.py::best_of_n_inflation` computes $m_N$ by numerical integration, and `simulate_best_of_n` checks it against a simulation of the selection (build Stage 8).*

## §5.3 — What an arena measures, the critique, and the response `[CONTESTED]`

An arena rating is a Bradley–Terry strength fitted to the preferences of visitors who chose to vote, on prompts they chose to type, between two anonymous responses, under the platform's rules for which models meet which, with or without style control. It measures preference on a population of prompts and voters. It does not measure capability on any named task: that is Part 2's construct question. C, a claim about arithmetic correctness, is not something an arena rating could support or deny.

Within that, the arena's method has been challenged on structural grounds. *The Leaderboard Illusion* (Singh and twelve co-authors, from Cohere Labs and five universities and institutes, April 2025) analysed 2 million battles, 243 models from 42 providers, from January 2024 to April 2025. Its claims:
- **Private testing and retraction.** A few providers tested many anonymous variants before release and could choose which to publish. Meta tested 27 private text variants in March 2025 alone, before the Llama 4 release (43 counting the vision arena); Google tested 10.
- **Unequal data.** Providers receive the battles their models take part in. Google received an estimated 19.2% of all arena data and OpenAI 20.4%; 83 open-weight models together received 29.7%, and 41 fully open-source models 8.9%. Closed models were sampled more often and removed less often.
- **Overfitting to the arena.** Prompts recur: 7.3% of December 2024's prompts reappeared exactly in January 2025, and 9% as near-duplicates, so training on arena data helps on the arena. In the paper's experiment, fine-tuning with a mix that was 70% arena data raised a model's win rate on ArenaHard — a fixed set of 500 hard prompts drawn from arena traffic and graded by a judge model — from 23.5% to 49.9%, a relative gain of 112%.
- **Deprecation.** 205 models were removed without announcement, against 47 listed as deprecated, and 64% of the unannounced removals were open models. The paper argues that removing models unevenly, while the mix of prompts shifts, undermines the conditions under which one set of Bradley–Terry ratings is comparable across models.

The platform's response (9 May 2025, updated June 2025):
- Its pre-release testing policy has been public since 1 March 2024. Any provider may test as many public and private variants as capacity allows, and the platform said it would state that explicitly in a future policy release.
- Only scores for publicly released models are published.
- The paper's illustration of a boost of over 100 points was a simulation with an arbitrary spread, unrelated to the arena's data. Its own analysis put the effect at about +11 Elo after 50 tests and 3,000 votes, falling to zero as fresh votes accumulate.
- The 112% was measured on ArenaHard, a static judge-graded benchmark, not on the arena.
- It disputes the paper's figures for open models' share, giving 40.9% from its own statistics; the two sides count different sets of models.
- It ran 9 pre-release tests for Cohere from January 2025, two to three times as many as for xAI or OpenAI.

Step 15 locates most of the disagreement. Neither side disputes that selection among private variants inflates the published maximum, or that the inflation shrinks with votes per variant and with fresh votes after selection. The disputes are about the inputs: how many votes variants had when one was chosen, how much later data diluted the choice, and whether access to arena data buys an advantage on the live arena beyond selection. The 112% was measured on a judge-graded proxy, and neither side has published the equivalent measurement on the live arena.

The case both sides cite is Llama 4, in April 2025. At launch, a variant named Llama-4-Maverick-03-26-Experimental placed second on the arena. Meta described it as optimised for conversationality. Under style control it placed fifth. The platform said Meta's interpretation of its policy did not match what it expected from providers, published over 2,000 of the variant's battles, and changed its policy. The released model, scored afterwards, ranked 32nd. What was measured was a variant tuned to the audience; what was released was a different model. The published rating described something no user could run.

Since then, style control became the default view on 16 May 2025, and the platform has added arenas for other tasks, including agents (M8). What an arena rating supports is a sentence of this form: visitors to this platform, typing these prompts, preferred X's responses to Y's this often, under this style adjustment, within this interval.

---

*Part 5 ends with the marker examined: four habits of a judge measured, and an audience's votes turned into ratings with their selection effects. Every number in it came with an interval too wide to rank anything on forty votes. Part 6 makes that precise.*

---

# Part 6 — Statistics: the luck of the draw

Every number so far has been a count on one particular set of items, under one particular sitting. A different 150 problems from the same generator would have given different counts, and so would a different seed, a different prompt or a different harness. Part 6 measures how much, and turns the measurement into a rule for when a gap is a finding.

```mermaid
flowchart LR
    U[All possible items:\nthe construct] -->|n drawn| I[The paper's items]
    I --> O[Per-item outcomes]
    O --> SE[Standard error:\nstep 16]
    SE --> SM[Small-n intervals:\nstep 17]
    O --> PD[Paired differences:\nstep 18]
    O --> CL[Clusters and\nrepeats: step 19]
    H[Seeds, prompts,\nharness] --> V[Variance the item\ninterval omits: step 20]
    PD --> P[Detectable gap:\nstep 21]
    CL --> P
    V --> P
    P --> M[Many comparisons:\nstep 22]
    M --> D[Verdict]
```

The question each step answers is the same: if the examination were run again, on a fresh draw of questions from the same syllabus, how different could the result be?

## Step 16 — The standard error of an accuracy

> **Usually unreported**

### Why

A candidate sits a paper of $n$ questions drawn from a large syllabus. Their mark depends on what they know and on which questions happened to come up: on another day, with another draw, the same candidate scores a little higher or lower. The paper is a sample, and the mark is an estimate of the share of the whole syllabus the candidate could answer. The **standard error** measures how far such an estimate typically lands from the quantity it estimates. The simplest alternative — reporting the mark as if it were the candidate's true rate — treats a draw as a fact, and two candidates one question apart look ranked when another draw could reverse them.

### Operation

Treat each of the $n$ items as drawn independently from a population of possible items, and each mark $x_i \in \{0, 1\}$ as a draw with probability $a$ of being 1. The observed accuracy and its standard error:

$$
\hat a = \frac{1}{n}\sum_{i=1}^{n} x_i,
\qquad
\operatorname{Var}(\hat a) = \frac{a(1-a)}{n},
\qquad
\text{SE}(\hat a) = \sqrt{\frac{\hat a(1-\hat a)}{n}}
$$

For large $n$, $\hat a$ is approximately normally distributed around $a$. That gives the **Wald interval** and, for two models measured on separate items, the unpaired test of a difference:

$$
\hat a \pm 1.96\,\text{SE}(\hat a),
\qquad
z = \frac{\hat a_1 - \hat a_2}{\sqrt{\text{SE}(\hat a_1)^2 + \text{SE}(\hat a_2)^2}},
\qquad
p = 2\big(1 - \Phi(|z|)\big)
$$

### Terms

- **population of items** — every item the construct could have produced; the benchmark is a sample from it. For C it is every problem the generator can emit in the held-out split
- $x_i$ — the mark on item $i$: 1 correct, 0 wrong
- $a$ — the model's true accuracy on the population; $\hat a$ its estimate from the sample
- $n$ — the number of items
- $\operatorname{Var}$ — variance: the expected squared distance of a random quantity from its mean; $a(1-a)$ is the variance of one 0-or-1 mark, the **Bernoulli** variance
- **standard error (SE)** — the standard deviation of an estimate across repetitions of the measurement; here, across fresh draws of $n$ items
- **Central Limit Theorem (CLT)** — the result that an average of many independent draws is approximately normally distributed, whatever the distribution of each draw; the approximation improves as $n$ grows
- **confidence interval** — a range computed from the data by a rule that, over repeated measurements, contains the true value a stated share of the time, the **coverage**; 95% is conventional
- 1.96 — the number of standard deviations either side of a normal mean that enclose 95% of its probability
- **Wald interval** — the CLT interval $\hat a \pm 1.96\,\text{SE}$
- **null hypothesis** — the assumption a test tries to reject; here, that the two models have equal true accuracy
- $z$ — the observed difference divided by its standard error; under the null hypothesis, approximately standard normal
- $\Phi$ — the standard normal cumulative distribution function: the probability that a standard normal draw is below its argument
- $p$ — the **p-value** of step 8: the probability, under the null hypothesis, of a difference at least this large in either direction
- **statistically significant at 5%** — $p < 0.05$, the conventional threshold, written $\alpha = 0.05$; it bounds the rate of false alarms when the null hypothesis is true, and says nothing about the size of the difference

### If removed

Without a standard error, every number is reported as if the paper were the syllabus. A one-item lead on a 30-item benchmark and a one-point lead on a 12,000-item benchmark are read the same way, though the first is noise and the second may not be. And differences get ranked, published and acted on with no statement of how often a fresh draw would reverse them.

### Example

Step 14 left the verifier's count: 24 against 15 on C's 150 problems, greedy, first-integer rule.

| | correct | $\hat a$ | $\hat a(1-\hat a)/n$ | SE | Wald 95% interval |
|---|---|---|---|---|---|
| DPO | 15 | 0.100 | $0.09/150 = 0.000600$ | 0.0245 | $[0.052,\ 0.148]$ |
| GRPO | 24 | 0.160 | $0.1344/150 = 0.000896$ | 0.0299 | $[0.101,\ 0.219]$ |

The intervals overlap over $[0.101, 0.148]$. The unpaired test of the gap:

$$
\text{SE}(\hat a_{\text{G}} - \hat a_{\text{D}}) = \sqrt{0.000600 + 0.000896} = 0.0387,
\qquad
z = \frac{0.06}{0.0387} = 1.55,
\qquad
p = 0.12
$$

The 95% interval for the gap is $0.06 \pm 1.96 \times 0.0387 = [-0.016,\ 0.136]$. Read this way, C is not established: the interval includes zero, and a gap this size would arise by luck about one time in eight if the checkpoints were equally good. Two things in this reading are wrong, though. The Wald interval is unreliable at these sizes (step 17). And the unpaired test ignores that both checkpoints answered the *same* 150 problems (step 18).

*In the repo: `eval/stats.py::standard_error` and `eval/stats.py::wald_interval` (build Stage 3).*

## Step 17 — Intervals that hold at small n: Wilson and Beta

> **Usually unreported**

### Why

On a very short paper — five questions, or thirty — the luck of the draw is large and lopsided. A candidate who scores 0 of 5 has not shown a true rate of exactly zero, yet the Wald interval for 0 of 5 has zero width, because $\hat a(1-\hat a) = 0$. A candidate at 1 of 5 gets an interval that runs below zero, which is impossible for a rate. The normal approximation behind the Wald interval is a large-sample result, and accuracies near 0 or 1, or on few items, are where it fails. Two replacements behave properly at small $n$: the Wilson interval, and intervals built from the Beta distribution.

### Operation

With $c$ correct out of $n$, $\hat a = c/n$, and $z = 1.96$ for 95%:

**Wilson** — the set of true rates $a$ for which the observed $\hat a$ is within $z$ standard errors computed *at $a$*, which solves to

$$
\frac{\hat a + \frac{z^2}{2n}}{1 + \frac{z^2}{n}}
\;\pm\;
\frac{z}{1 + \frac{z^2}{n}}\sqrt{\frac{\hat a(1-\hat a)}{n} + \frac{z^2}{4n^2}}
$$

**Clopper–Pearson** (exact) — the quantiles of Beta distributions:

$$
\Big[\, B_{0.025}(c,\; n - c + 1),\;\; B_{0.975}(c + 1,\; n - c) \,\Big]
$$

**Jeffreys** — the central 95% of $\operatorname{Beta}(c + \tfrac12,\ n - c + \tfrac12)$.

**Coverage** — for any interval rule, the probability that it contains the true $a$, computed exactly by summing over every possible count:

$$
\text{coverage}(a) = \sum_{k=0}^{n} \binom{n}{k} a^k (1-a)^{n-k}\; \mathbb{1}\big[a \in \text{interval}(k, n)\big]
$$

### Terms

- $c$ — the number of items marked correct
- **Wilson interval** — inverts the normal test using the standard error at the candidate value $a$ rather than at $\hat a$; never leaves $[0, 1]$ and never has zero width
- **Beta distribution** $\operatorname{Beta}(\alpha, \beta)$ — a distribution on $[0, 1]$ with shape parameters $\alpha, \beta > 0$; the natural distribution for an uncertain rate
- $B_q(\alpha, \beta)$ — its $q$-quantile: the value below which a share $q$ of its probability lies
- **Clopper–Pearson interval** — the interval that inverts the exact binomial test; its coverage is at least 95% for every $a$, at the price of being wider than necessary
- **Jeffreys interval** — the central 95% of the Bayesian posterior for $a$ after starting from a $\operatorname{Beta}(\tfrac12, \tfrac12)$ prior; close to Wilson in practice
- **posterior**, **prior** — in Bayesian statistics, the distribution of belief about $a$ after and before seeing the data
- $\binom{n}{k}$ — the number of ways to choose $k$ items from $n$; with $a^k(1-a)^{n-k}$ it gives the binomial probability of exactly $k$ correct
- **coverage** — as in step 16; a 95% rule is honest when its coverage is close to 0.95 for every $a$, and **undercovers** when it is below

### If removed

Small benchmarks get intervals that are too narrow, so their noise reads as signal. That is not a corner case. Evaluations of a few dozen to a few hundred items are common: a year of a competition mathematics test is 30 problems, GPQA Diamond is 198, and a golden set is 60. A 2025 position paper found that CLT-based intervals in these settings usually understate uncertainty dramatically, and recommended Wilson, exact or Bayesian intervals below a few hundred items. An interval with zero width at 0 of $n$ declares certainty from nothing.

### Example

Exact coverage of a nominal 95% interval, computed from the formula above:

| $n$ | true $a$ | Wald | Wilson | Clopper–Pearson | Jeffreys |
|---|---|---|---|---|---|
| 5 | 0.20 | 0.666 | 0.942 | 0.993 | 0.942 |
| 20 | 0.10 | 0.876 | 0.957 | 0.989 | 0.957 |
| 60 | 0.07 | 0.921 | 0.964 | 0.964 | 0.964 |
| 150 | 0.10 | 0.926 | 0.960 | 0.972 | 0.944 |
| 1,000 | 0.10 | 0.953 | 0.949 | 0.955 | 0.949 |

At five items the "95%" Wald interval contains the truth two times in three. At 150 items and an accuracy of 0.10, the regime of C, it still misses one time in thirteen instead of one in twenty. Wilson stays near 0.95 throughout; Clopper–Pearson never falls below it.

C's numbers and the probe set's, step 16's intervals redone:

| reading | count | Wald | Wilson | Clopper–Pearson |
|---|---|---|---|---|
| DPO, 150 problems | 15 / 150 | $[0.052, 0.148]$ | $[0.062, 0.158]$ | $[0.057, 0.160]$ |
| GRPO, 150 problems | 24 / 150 | $[0.101, 0.219]$ | $[0.110, 0.227]$ | $[0.105, 0.229]$ |
| DPO, probes A1–A5 | 1 / 5 | $[-0.151, 0.551]$ | $[0.036, 0.624]$ | $[0.005, 0.716]$ |
| GRPO, probes A1–A5 | 2 / 5 | $[-0.029, 0.829]$ | $[0.118, 0.769]$ | $[0.053, 0.853]$ |
| a checkpoint with 0 / 5 | 0 / 5 | $[0, 0]$ | $[0, 0.434]$ | $[0, 0.522]$ |

This is the number §0 promised for one item out of five. On the probes, GRPO's 2 of 5 is consistent with a true rate anywhere from about 0.12 to 0.77, and DPO's 1 of 5 with anything from 0.04 to 0.62. Each interval contains the other's estimate. The impression the probe report gave for four modules was formed on an instrument that cannot separate rates of 0.2 and 0.4.

*In the repo: `eval/stats.py::wilson_interval` and `eval/stats.py::beta_interval` (Clopper–Pearson and Jeffreys); `eval/stats.py::coverage` computes the exact coverage table, and build Stage 3 checks it against `simulate_coverage`.*

## Step 18 — Paired comparison: same items, item by item

> **Usually unreported**

### Why

Two candidates sat the *same* paper. Comparing their totals as if they had sat different papers throws information away: most questions were easy for both or hard for both, and those questions say nothing about who is better. Only the questions on which they differ carry the comparison. Item by item, the variation that both share — the luck of which questions came up — cancels. The unpaired test of step 16 counts that shared luck twice, as if it were independent noise in each score, and so overstates the standard error.

### Operation

For item $i$, let $x_i^{\text{G}}, x_i^{\text{D}} \in \{0, 1\}$ be the two models' marks and $d_i = x_i^{\text{G}} - x_i^{\text{D}} \in \{-1, 0, +1\}$. Let $b$ be the number of items with $d_i = +1$ (only the first model right) and $c$ the number with $d_i = -1$ (only the second). The paired estimate and its standard error:

$$
\hat\Delta = \frac{1}{n}\sum_{i=1}^{n} d_i = \frac{b - c}{n},
\qquad
\text{SE}(\hat\Delta) = \sqrt{\frac{s_d^2}{n}},
\qquad
s_d^2 = \frac{1}{n}\sum_{i=1}^{n} d_i^2 - \hat\Delta^2
$$

> **Guided derivation — the last three lines are left open.** Every $d_i$ is $-1$, $0$ or $+1$. Using only that, close these three lines:
>
> $$
> \sum_{i=1}^{n} d_i^2 = \;?
> \qquad\qquad
> s_d^2 = \;?
> \qquad\qquad
> \text{SE}(\hat\Delta) = \;?
> $$
>
> **Result:**
>
> $$
> \text{SE}(\hat\Delta) = \frac{1}{n}\sqrt{\,b + c - \frac{(b - c)^2}{n}\,}
> $$
>
> Only the discordant counts $b$ and $c$ appear. The items both models got right, and the items both got wrong, have dropped out.

Under the null hypothesis that the two models are equally good, each discordant item is equally likely to favour either model. Conditional on the number of discordant items, $b$ is then a fair-coin count, which gives the exact test:

$$
b \mid (b + c) \;\sim\; \operatorname{Binomial}\big(b + c,\ \tfrac12\big),
\qquad
p_{\text{exact}} = \min\Big(1,\ 2\min\big[P(B \ge b),\ P(B \le b)\big]\Big)
$$

Its large-sample version, using the null variance $(b + c)/n^2$ in place of $\text{SE}(\hat\Delta)^2$, is McNemar's statistic, $z = (b - c)/\sqrt{b + c}$. An exact interval for $\hat\Delta$ follows from the Clopper–Pearson interval for $\theta = b/(b + c)$, through $\Delta = \frac{b + c}{n}(2\theta - 1)$.

### Terms

- **paired design** — both models measured on the same items, compared item by item
- $d_i$ — the item-level difference in marks
- **discordant item** — one on which the two models' marks differ; **concordant** — both right or both wrong
- $b$, $c$ — the discordant counts in each direction
- $\hat\Delta$ — the paired estimate of the accuracy difference; it equals the difference of the two accuracies, so pairing changes the standard error, not the estimate
- $s_d^2$ — the variance of the $d_i$ across items
- $\operatorname{Binomial}(m, \tfrac12)$ — the count of heads in $m$ fair coin tosses; $B$ denotes such a count
- **exact test** — a test whose p-value is computed from the exact distribution, not an approximation; this one is the **exact McNemar test**
- **McNemar's test** — the normal approximation to it, $z = (b - c)/\sqrt{b + c}$
- $\theta$ — the share of discordant items that favour the first model; 0.5 under the null hypothesis

### If removed

The unpaired test overstates the noise in every comparison made on a shared benchmark, which is nearly every comparison, and real gaps go undetected. The opposite error is as common: treating $n$ as the sample size of a paired comparison when the information is in $b + c$. Two models that disagree on 19 items out of 150 have been compared on 19 items, and the small-sample cautions of step 17 apply at 19, not at 150.

### Example

C's paired outcomes: both right 10, only GRPO 14, only DPO 5, both wrong 121. So $b = 14$, $c = 5$, $n = 150$.

$$
\hat\Delta = \frac{14 - 5}{150} = 0.060,
\qquad
\text{SE}(\hat\Delta) = \frac{1}{150}\sqrt{19 - \frac{81}{150}} = \frac{\sqrt{18.46}}{150} = \frac{4.297}{150} = 0.0286
$$

Pairing cut the standard error from step 16's 0.0387 to 0.0286, by 26%, because the two checkpoints' marks are correlated: the correlation of $x^{\text{G}}$ and $x^{\text{D}}$ across the 150 items is 0.46. Three ways to read the gap:

| method | statistic | p-value | 95% interval for $\Delta$ |
|---|---|---|---|
| unpaired (step 16) | $z = 0.06 / 0.0387 = 1.55$ | 0.121 | $[-0.016, 0.136]$ |
| paired, normal approximation | $z = 0.06 / 0.0286 = 2.09$ | 0.036 | $[0.004, 0.116]$ |
| paired, exact | $b = 14$ of $b + c = 19$ | 0.064 | $[-0.003, 0.103]$ |

The exact p-value comes from counting:

$$
P(B \ge 14 \mid 19) = \frac{\binom{19}{14} + \binom{19}{15} + \binom{19}{16} + \binom{19}{17} + \binom{19}{18} + \binom{19}{19}}{2^{19}} = \frac{11{,}628 + 3{,}876 + 969 + 171 + 19 + 1}{524{,}288} = \frac{16{,}664}{524{,}288} = 0.0318,
$$

doubled for two sides: 0.0636. The exact interval: $\theta = 14/19 = 0.737$, with Clopper–Pearson interval $[0.488, 0.909]$; then $\Delta = \frac{19}{150}(2\theta - 1)$ runs from $0.1267 \times (-0.024) = -0.003$ to $0.1267 \times 0.818 = 0.103$.

The paired normal approximation says C is significant at 5%. The exact test says it is not. They disagree because the comparison rests on 19 discordant problems, a sample small enough for step 17's warning to apply. The exact test is the one to report. At $p = 0.064$, C as stated — GRPO more accurate than DPO on the generator's held-out problems — is not established at the conventional threshold. The evidence leans its way, about as strongly as 14 heads in 19 tosses leans toward a biased coin.

Step 9 asked whether the no-twin group could say anything. There GRPO is right on 4 of 54 and DPO on 5, with $b = 1$ and $c = 2$: three discordant problems, exact $p = 1.0$. Nothing.

*In the repo: `eval/stats.py::paired_difference` returns $\hat\Delta$, its standard error, $b$ and $c$; `eval/stats.py::mcnemar_exact` returns the exact p-value and interval (build Stages 3 and 8). The closure of the guided derivation is in the close file.*

## Step 19 — Clustered items and repeated samples

> **Usually unreported**

### Why

Some papers set several questions on one passage. A candidate who misread the passage gets all of them wrong together, so those questions are not independent draws from the syllabus, and the paper contains fewer independent pieces of evidence than it has questions. The same happens when one candidate answers each question five times: the five answers to one question share whatever the candidate knows about that question. Counting every answer as independent understates the standard error. The fix is to treat each group of related answers — a **cluster** — as the unit that was sampled.

### Operation

Observations $s_{i,g}$, answer $i$ within cluster $g$, for $G$ clusters and $N$ observations in total, with overall mean $\bar s$. Clusters are assumed independent of one another; answers within a cluster need not be.

$$
\text{SE}_{\text{clustered}} = \frac{1}{N}\sqrt{\sum_{g=1}^{G}\Big(\sum_{i \in g} (s_{i,g} - \bar s)\Big)^2}
$$

For clusters of equal size $m$, with $\rho$ the correlation between two answers in the same cluster:

$$
\text{DE} = \frac{\text{SE}_{\text{clustered}}^2}{\text{SE}_{\text{naive}}^2} \approx 1 + (m - 1)\rho,
\qquad
N_{\text{eff}} = \frac{N}{\text{DE}}
$$

When the cluster is one item answered $m$ times, and item $i$'s true per-sample success rate is $p_i$:

$$
\rho = \frac{\operatorname{Var}(p_i)}{\bar p\,(1 - \bar p)},
\qquad
\lim_{m \to \infty} \text{SE}_{\text{clustered}} = \sqrt{\frac{\operatorname{Var}(p_i)}{G}}
$$

### Terms

- **cluster** — a group of observations that share something: questions on one passage, one problem's variants, or $m$ sampled answers to one item
- $s_{i,g}$ — the score of observation $i$ in cluster $g$; $\bar s$ — the mean over all $N$ observations
- $G$ — the number of clusters; the number of independent draws
- **clustered standard error** — the standard error computed from cluster totals, so that correlation inside a cluster is counted; a technique from the social sciences
- $\text{SE}_{\text{naive}}$ — step 16's standard error with all $N$ observations treated as independent
- $\text{DE}$ — the **design effect**: how much the true variance exceeds the naive one
- $\rho$ — the **intraclass correlation**: the share of the total variance that lies between clusters rather than within them; 0 for independent observations, 1 when every cluster is all-right or all-wrong
- $N_{\text{eff}}$ — the **effective sample size**: the number of independent observations that would carry the same information
- $p_i$ — item $i$'s per-sample success probability; $\bar p$ — its average over items; $\operatorname{Var}(p_i)$ — its spread across items
- **variance floor** — the limit as $m \to \infty$: more samples per item remove the sampling noise within items but never the noise from which items were drawn

### If removed

Benchmarks built from passages, or reported as averages over many samples per item, get standard errors too small by a factor that can exceed three. A 2024 analysis of evaluations run on Anthropic's models measured the ratio of clustered to naive standard errors on the same data: 3.05 on DROP (Discrete Reasoning Over Paragraphs), a reading-comprehension benchmark with many questions per passage; 1.88 on MGSM (Multilingual Grade School Math), the same maths problems translated into several languages; 1.10 on RACE-H (ReAding Comprehension from Examinations, high-school level), another reading-comprehension set. And a team that samples each item 32 times and divides by $32n$ reports an interval that no number of samples could actually achieve.

### Example

Step 18's comparison used one greedy answer per problem. Step 3 also drew five samples per problem at temperature 0.8: 750 sampled answers from GRPO, of which 100 are correct, so the per-sample accuracy is $100/750 = 0.133$ (step 3's 0.13). The five answers to one problem form a cluster. Declare a spread of per-item success rates consistent with step 3's numbers: 16 problems near 0.75, 12 near 0.3, 110 near 0.04, and 12 at 0. That spread reproduces the mean, $(16 \times 0.75 + 12 \times 0.3 + 110 \times 0.04)/150 = 20/150 = 0.133$, and pass@5 computed item by item, 0.309. Then:

| quantity | computation | value |
|---|---|---|
| $\bar p (1 - \bar p)$ | $0.1333 \times 0.8667$ | 0.1156 |
| $\mathbb{E}[p_i^2]$ | $(16 \times 0.5625 + 12 \times 0.09 + 110 \times 0.0016)/150$ | 0.0684 |
| $\operatorname{Var}(p_i)$ | $0.0684 - 0.1333^2$ | 0.0506 |
| $\rho$ | $0.0506 / 0.1156$ | 0.438 |
| DE | $1 + 4 \times 0.438$ | 2.75 |
| naive SE | $\sqrt{0.1156 / 750}$ | 0.0124 |
| clustered SE | $0.0124 \times \sqrt{2.75}$ | 0.0206 |
| $N_{\text{eff}}$ | $750 / 2.75$ | 273 |
| floor as $m \to \infty$ | $\sqrt{0.0506 / 150}$ | 0.0184 |

The 750 samples carry the information of about 273 independent ones. An interval built from the naive standard error would be 40% too narrow. And no number of samples per problem would bring the standard error below 0.018: sampling each problem a thousand times measures those 150 problems very precisely and leaves untouched the luck of which 150 were drawn.

A golden set has the same structure by construction. If its 60 items are written three to a probe, as §7.1 does, the probes are 20 clusters of 3, and the honest count of independent draws is somewhere between 20 and 60, set by $\rho$.

**Repeated draws.** C's 150 problems carry a structure of the same kind. M4's generator draws with replacement (a problem already drawn can be drawn again), and its held-out pool for multiplication holds only 20 problems (operands 0–12), against about a thousand each for addition and subtraction. The 150 draws M4 evaluated are 105 distinct problems: 62 of the draws are multiplications covering all 20 of that pool, and `5 times 6` appears eight times. What the repeats do depends on the claim.
- **For accuracy on M4's pool, weighted as the generator weights it**, the draws are independent draws from that distribution, and steps 16–18 apply as written. For that question, scoring every problem in the pool once, with its weight, would remove the sampling error altogether.
- **For C — performance on unseen problems of this kind —** the unit of evidence is the distinct problem. Under greedy decoding a repeat gets an identical answer and an identical mark, so it adds no information about problems not yet seen. Each distinct problem is a cluster with $\rho = 1$, and the honest count is 105 pairs, not 150.

The illustrative counts of steps 16–22 use the 150 draws, which overstates the evidence for C. Build Stage 3 measures the difference on M4's smoke checkpoints, whose 150 draws (operands up to 10) are only 44 distinct problems. On the draws, all three adjacent comparisons in step 22's family reject under Holm. On the 44 distinct problems, none does.

*In the repo: `eval/stats.py::clustered_se` and `eval/stats.py::design_effect`, with clusters given by item identity for repeated samples (`eval/items.py::from_generator` sets each item's cluster to its problem) or by probe family for the golden set (build Stages 3 and 8).*

## Step 20 — Seed, prompt and harness variance

> **Usually unreported** · **Gameable**

### Why

Steps 16–19 measure one source of luck: which questions came up. There are others. The same candidates, sitting the same questions in a different hall, under a different invigilator, with the paper printed in a different layout, score differently, and two candidates examined in two different halls are compared through two different sets of conditions. For models these other sources are the random seed of the sampler, the random seed of training, the prompt format, and the harness. None of them appears in an interval computed from item counts, and in practice the harness often moves a score more than the gap between the models being compared.

### Operation

Write the variance of a measured score as a sum of components:

$$
\operatorname{Var}(\text{score}) = \underbrace{\sigma^2_{\text{items}}}_{\text{steps 16–19}} + \sigma^2_{\text{decode}} + \sigma^2_{\text{train}} + \sigma^2_{\text{prompt}} + \sigma^2_{\text{harness}}
$$

Each component beyond the first is measured by repeating the evaluation with only that factor varied, and taking the standard deviation of the scores:

$$
\hat\sigma_{\text{factor}} = \operatorname{sd}\big(\text{score}_1, \dots, \text{score}_R\big) \quad \text{over } R \text{ runs differing only in that factor}
$$

For a comparison between two models measured under one fixed harness and prompt, the shared components largely cancel and what remains is the interaction (some formats suit one model more than the other, §1.2). For two numbers measured under different harnesses, both components add:

$$
\operatorname{Var}(\hat a_1 - \hat a_2) \approx \text{SE}_{\text{paired}}^2 + \sigma^2_{\text{harness},1} + \sigma^2_{\text{harness},2}
$$

If a reporter tries $k$ settings and reports the best, step 15's selection term applies: the expected inflation is $\sigma_{\text{factor}} \times m_k$.

### Terms

- $\sigma^2_{\text{items}}$ — the variance from which items were drawn, the subject of steps 16–19
- $\sigma^2_{\text{decode}}$ — variance from the sampler's random seed, for sampled evaluation; zero for greedy decoding on a deterministic system
- $\sigma^2_{\text{train}}$ — variance from the training run's random seed: the checkpoint itself is one draw from a distribution of runs with the same recipe
- $\sigma^2_{\text{prompt}}$ — variance across meaning-preserving prompt formats (§1.2)
- $\sigma^2_{\text{harness}}$ — variance across implementations of the same benchmark: answer extraction, scoring rule, exemplars, the program and tools around the model (Part 1)
- **interaction** — a factor's effect that differs between models, so it does not cancel in a difference
- $\operatorname{sd}$ — the sample standard deviation; $R$ — the number of repeated runs
- $m_k$ — step 15's expected maximum of $k$ standard normal draws
- **pre-registration** — fixing the harness, prompt, decoding, scorer and analysis before seeing any results, so that none of them can be chosen for the answer it gives

### If removed

The item interval is reported as the whole uncertainty, and a comparison between a vendor's number from its own harness and a rival's number from someone else's is read as a model comparison. Published measurements show how large the omitted components are:
- **Scaffold.** On SWE-bench Verified, swapping only the scaffold changed a fixed model's score by up to 11 points for GPT-5 and up to 15 points for Kimi K2 Thinking, in a December 2025 third-party analysis that called scaffold choice the single biggest factor in the result. The item standard error at 500 tasks and a score near 70% is about 2 points.
- **API provider.** The same analysis found that the same open-weight model scored differently on GPQA Diamond depending on which provider served it. Reported from its chart, GLM-4.6 (a model from the developer Z.ai, unrelated to step 11's generalised linear model) ranged from about 80% at some providers to below 40% at others.
- **Prompt and temperature.** With gpt-oss on GPQA Diamond, averages across prompt and temperature settings ranged from 74% to 80%. The authors judged that spread not statistically significant on 198 questions, and saw variance of the same size with a single implementation.
- **Training seed.** Ten 7-billion-parameter models trained identically except for the initialisation seed differed with a standard deviation of 1.11 points on HumanEval (164 problems) and 0.41 points on GSM8K (1,319), against average 95% interval sizes of 3.98 and 0.87 points. A comparison of two training recipes, each trained once, carries this variance twice.

### Example

Steps 1–3 measured C's gap under different settings, with the model weights fixed. Collected, against step 18's paired standard error of 0.0286 (4.3 problems):

| factor varied | settings | GRPO − DPO, in problems | spread, in problems |
|---|---|---|---|
| scoring rule (step 2) | exact / first integer / anywhere | +11 / +9 / −1 | 12 |
| exemplars (step 1) | 0-shot / 2-shot | +9 / +4 | 5 |
| decoding metric (step 3) | greedy / per-sample / maj@5 / pass@5 | +9 / +6 / +9 / +6 | 3 |
| sampling seed, per-sample accuracy | seeds 1–5 | +3 / +12 / +1 / +9 / +7 | 11 |

The last row is new. Step 3's per-sample accuracy pooled five seeds. Seed by seed, GRPO is right on 17, 23, 16, 21 and 23 problems (100 in all) and DPO on 14, 11, 15, 12 and 16 (68). A report from one sampled run could show any gap from +1 to +12 problems, a standard deviation of 4.4 problems across seeds, about one paired standard error by itself. Reporting the best of the five seeds is step 15's selection with $k = 5$, and gives +12.

The scoring rule alone moves the gap by 12 problems, nearly three paired standard errors, which is the chapter outline's point in miniature: the harness can swamp the difference between models. Two things follow. The scorer, prompt, decoding and seed for C have to be fixed before the result is seen; Part 7's protocol does that. And this build cannot measure the training-seed component: M4 trained each stage once. The verdict on C is conditional on that one run.

*In the repo: `eval/stats.py::variance_components` reports the spread of a score across runs that differ in one declared factor, from the run manifests: the record of checkpoint, harness, prompt, decoding settings and seeds that `eval/runner.py` writes with every run (build Stages 1 and 3).*

## Step 21 — The minimum detectable difference, and how many items it takes

> **Usually unreported**

### Why

Before setting a paper, an examiner can ask how long it must be to separate two candidates of a given difference in strength. A paper of five questions cannot separate a 40% candidate from a 60% one, however carefully it is marked: the luck of the draw is larger than the gap. The question has an answer before any candidate sits down, and the answer bounds what any result on that paper can show. The simplest alternative — run the evaluation and see whether the gap is significant — wastes the effort when the paper was too short to detect any plausible gap, and invites reading a null result as evidence of no difference.

### Operation

For a two-sided test at level $\alpha$ with **power** $1 - \beta$, the smallest true difference the evaluation detects reliably is

$$
\text{MDE} = \big(z_{1 - \alpha/2} + z_{1 - \beta}\big)\; \text{SE}(\hat\Delta) = 2.80\;\text{SE}(\hat\Delta) \quad (\alpha = 0.05,\ 1 - \beta = 0.8)
$$

with the standard error for the design used:

$$
\text{unpaired: } \text{SE} = \sqrt{\frac{a_1(1 - a_1) + a_2(1 - a_2)}{n}},
\qquad
\text{paired: } \text{SE} \approx \sqrt{\frac{\pi_d}{n}}
$$

Inverted, the number of items needed to detect a difference $\Delta$:

$$
n_{\text{unpaired}} = \frac{2.80^2\,\big[a_1(1-a_1) + a_2(1-a_2)\big]}{\Delta^2},
\qquad
n_{\text{paired}} \approx \frac{2.80^2\,\pi_d}{\Delta^2}
$$

### Terms

- **power** — the probability that the test rejects the null hypothesis when a true difference of the stated size exists; 80% is conventional
- $\beta$ — the **type II error rate**, the probability of missing a true difference; $\alpha$ is the **type I error rate**, the probability of a false alarm
- $z_q$ — the $q$-quantile of the standard normal: $z_{0.975} = 1.96$, $z_{0.8} = 0.84$, summing to 2.80
- **minimum detectable difference (MDE)** — the true difference the evaluation would detect with the stated power; differences smaller than it are usually missed
- $a_1, a_2$ — the two models' true accuracies; the unpaired standard error is largest at $a = 0.5$
- $\pi_d$ — the **discordance rate**: the share of items on which two models' marks differ, $(b + c)/n$ in step 18's notation; the paired formula drops a small $\Delta^2$ term
- **power analysis** — computing MDE or $n$ before running the evaluation

### If removed

Evaluations get built too small to answer the question they were built for, and their null results get read as "no difference". Release tables compare models on benchmarks whose MDE is larger than every gap in the table, and the ranking reads as information.

### Example

The unpaired MDE across benchmark sizes, at the two accuracies where it is largest and smallest in practice:

| item set | items $n$ | MDE at $a \approx 0.5$ | MDE at $a \approx 0.9$ |
|---|---|---|---|
| one year of a 30-problem competition | 30 | 0.362 | 0.217 |
| this chapter's golden set | 60 | 0.256 | 0.153 |
| C's held-out problems | 150 | 0.162 | 0.097 |
| GPQA Diamond | 198 | 0.141 | 0.084 |
| SWE-bench Verified | 500 | 0.089 | 0.053 |
| GSM8K test set | 1,319 | 0.055 | 0.033 |
| MMLU-Pro | 12,032 | 0.018 | 0.011 |

For a 0.5-accuracy model on 60 items, for instance: $2.80 \times \sqrt{(0.25 + 0.25)/60} = 2.80 \times 0.0913 = 0.256$. These are unpaired; pairing helps by an amount set by $\pi_d$, and clustering (step 19) and the other variance components (step 20) hurt.

C's paired design, with step 18's discordance rate $\pi_d = 19/150 = 0.127$:

$$
\text{MDE} = 2.80 \times \sqrt{\frac{0.127}{150}} = 2.80 \times 0.0291 = 0.081
$$

The observed gap, 0.060, is below the MDE. Even if GRPO really were 6 points better, this evaluation would usually fail to show it, and step 18's $p = 0.064$ is what an underpowered evaluation of a real gap often looks like. It is not evidence of no difference. To detect a 0.06 gap with 80% power:

$$
n_{\text{paired}} \approx \frac{2.80^2 \times 0.127}{0.06^2} = \frac{7.84 \times 0.127}{0.0036} = 276,
\qquad
n_{\text{unpaired}} = \frac{7.84 \times (0.09 + 0.1344)}{0.0036} = 489
$$

C needs about 280 fresh, distinct held-out problems scored in a paired design. The generator can produce them for free, once repeats are removed (step 19); its held-out multiplication pool caps that operator at 20 of them. Most benchmarks cannot be extended that way, which is the reason to compute this before building one.

*In the repo: `eval/stats.py::mde` and `eval/stats.py::sample_size`, for both designs (build Stage 3).*

## Step 22 — Many comparisons: Holm's correction

> **Gameable**

### Why

An examiner who checks twenty pairs of candidates for a difference, at a 5% false-alarm rate per check, should expect about one pair to look different by luck alone, even if all forty candidates are equally able. An evaluation report compares many things: several checkpoints, several benchmarks, several scorers, several subgroups. Each comparison has its own 5% chance of a false alarm, and the chance that at least one of them fires grows quickly with the count. Reporting whichever comparison came out significant, without counting the others, turns the 5% guarantee into a much weaker one. **Holm's method** adjusts the thresholds so that the chance of any false alarm across the whole family stays at 5%.

### Operation

For $m$ tests, each with a true null hypothesis and run at level $\alpha$, if independent:

$$
\text{FWER} = 1 - (1 - \alpha)^m
$$

Holm's step-down procedure. Sort the p-values in ascending order, $p_{(1)} \le p_{(2)} \le \cdots \le p_{(m)}$. Then

$$
\text{reject } H_{(1)}, \dots, H_{(j-1)}, \text{ where } j \text{ is the first index with } p_{(j)} > \frac{\alpha}{m - j + 1};\ \text{retain the rest.}
$$

Equivalently, the Holm-adjusted p-values are $\tilde p_{(j)} = \max_{i \le j} \min\big(1,\ (m - i + 1)\, p_{(i)}\big)$, each compared with $\alpha$.

### Terms

- **family** — the set of comparisons whose combined false-alarm rate is to be controlled; it has to be declared before the results are seen
- $m$ — the number of tests in the family
- $H_{(j)}$ — the null hypothesis whose p-value is $j$-th smallest
- **family-wise error rate (FWER)** — the probability of at least one false alarm in the family
- **Bonferroni correction** — the simpler rule: reject only where $p_i \le \alpha/m$. Holm rejects everything Bonferroni does and sometimes more, with the same guarantee, for any dependence between the tests
- **step-down** — testing from the smallest p-value up, relaxing the threshold after each rejection and stopping at the first failure
- **adjusted p-value** — the smallest $\alpha$ at which the procedure would reject that hypothesis
- **false discovery rate (FDR)** — the expected share of false alarms among the rejections; controlling it (for instance with the Benjamini–Hochberg procedure) is less strict, and suits large leaderboards where some false alarms are acceptable
- **forking paths** — the analysis choices (subgroup, scorer, metric) made after seeing the data; each one is an uncounted comparison

### If removed

Any large enough evaluation report contains a significant-looking difference by chance, and that is the one that gets the headline. A subgroup found by looking at the results — "the gain is concentrated in problem type X" — gets reported with a p-value computed as if it had been the only test. With 9 independent comparisons at 5%, the chance of at least one false alarm is $1 - 0.95^9 = 0.37$; with 20, it is 0.64.

### Example

**The planned family.** The build's report compares each adjacent pair of M4's four checkpoints on the 150 problems: base to SFT, SFT to DPO, DPO to GRPO. Declare, consistently with M4's smoke run, base 9, SFT 27, DPO 15 and GRPO 24 correct, and discordant counts of 20 against 2 for base to SFT, and 15 against 3 for SFT to DPO (DPO lost arithmetic accuracy, the cost M4 step 26 calls the alignment tax). Exact paired p-values from step 18, sorted, with Holm's thresholds at $m = 3$:

| comparison | $b$ vs $c$ | exact $p$ | Holm threshold | Holm-adjusted $p$ | decision |
|---|---|---|---|---|---|
| base → SFT | 20 vs 2 | 0.00012 | $0.05/3 = 0.0167$ | 0.00036 | reject: SFT better |
| SFT → DPO | 15 vs 3 | 0.0075 | $0.05/2 = 0.025$ | 0.015 | reject: DPO worse |
| DPO → GRPO | 14 vs 5 | 0.0636 | $0.05/1 = 0.05$ | 0.064 | retain |

Two of the three steps are established. C is not, and the correction did not decide that; the exact test already had.

**The forking path.** Step 6 split the 150 problems by whether they had a commuted twin in training, after the results were in. On the 96 with a twin, GRPO is right on 20 and DPO on 10, with discordant counts 13 against 3: exact $p = 0.021$. On the 54 without, $p = 1.0$ (step 18). Reported alone, "GRPO is significantly better on problems with a trained twin ($p = 0.021$)" looks like a finding. It is one of three looks at the same data: overall, twin, no twin. Holm on those three: 0.021 against $0.05/3 = 0.0167$ fails at the first step, so all three are retained. The twin result is a hypothesis for a fresh set of problems, and not yet a finding. Had the analyst also tried step 2's three scorers on each split, $m$ would have been 9, and some comparison would have come out "significant" more than a third of the time on equal checkpoints.

*In the repo: `eval/stats.py::holm` returns the adjusted p-values and decisions; `eval/report.py::declare_family` declares the family before any output is read, and `build` prints every comparison in it (build Stage 8).*

## §6.1 — A published-style comparison, and the probe table with intervals

**A published-style comparison.** A release table reports two models on GPQA Diamond: model X at 88.4%, model Y at 86.9%. On 198 questions that is 175 against 172, a gap of 3 questions. The questions every reader of such a table should ask, with the answers:
- **Interval on each score.** Wilson intervals at $n = 198$ are about $\pm 4.5$ points at these accuracies.
- **Interval on the gap, unpaired.** $\text{SE} = \sqrt{0.884 \times 0.116/198 + 0.869 \times 0.131/198} = 0.0331$. The 95% interval is $1.5 \pm 6.5$ points, $[-5.0, +8.0]$, with $p = 0.65$.
- **Interval on the gap, paired.** Item-level outcomes are rarely published. Suppose they were, and the two models disagree on 23 questions, 13 to 10. Then $\text{SE} \approx \sqrt{23 - 9/198}\,/\,198 = 0.024$, the interval is $1.5 \pm 4.7$ points, and the exact test on 13 of 23 gives $p = 0.68$.
- **The detectable gap.** Step 21's MDE at this size and these accuracies is 9.3 points unpaired (the table's 8.4 is for two models at 0.9), and about 6.8 paired at that discordance. The gap is less than a quarter of either.
- **Other variance.** Averaging 8 or 32 samples per question shrinks the sampling noise, not the item noise (step 19). If the two numbers came from different harnesses, the comparison also carries harness variance: re-running one model on this benchmark under different prompts and temperatures produced averages spread over 6 points, a spread its authors found no larger than run-to-run noise (step 20).

The gap is not evidence that X is better than Y. The same holds for most gaps of a few points between frontier models on benchmarks of a few hundred items, because a few points is below the MDE at these sizes. Part 4's GPQA Diamond figures make the point from the other side: with 23 of 132 tested models at or above 90%, the top of that leaderboard is a cluster of models inside one another's intervals.

**The probe table with intervals.** §0's arithmetic table, read again:

| | DPO | GRPO |
|---|---|---|
| count | 1 / 5 | 2 / 5 |
| Wilson 95% interval | $[0.04, 0.62]$ | $[0.12, 0.77]$ |
| discordant items | A4 only: GRPO right, DPO wrong | |
| exact paired test | $b = 1,\ c = 0$: $p = 1.0$ | |
| MDE at $n = 5$, unpaired, $a \approx 0.5$ | 0.89 | |

The one-item lead the eye read as "GRPO does arithmetic better" is a single discordant item, which no test can distinguish from a coin toss. An evaluation of five items can detect only a gap of about 89 points. The impression formed over four modules was not wrong, exactly: it was not anything.

C's evidence after Part 6:

| reading | DPO | GRPO | test | what it supports |
|---|---|---|---|---|
| probes A1–A5 | 1 / 5 | 2 / 5 | exact $p = 1.0$ | nothing |
| 150 problems, first integer, greedy | 15 | 24 | exact paired $p = 0.064$; $\Delta \in [-0.003, 0.103]$ | a lean toward C, not established; underpowered (MDE 0.081) |
| the 54 problems without a trained twin | 5 | 4 | exact $p = 1.0$ | no evidence of generalisation |
| the 96 with a twin | 10 | 20 | $p = 0.021$; Holm-retained | a post-hoc hypothesis: recall of trained facts in reversed order |
| 150 problems, lenient scorer | 27 | 26 | — | the sign reverses under another marking scheme |

What would settle C is a pre-registered paired evaluation of about 280 fresh, distinct problems, with the scorer, prompt and decoding fixed in advance, and twin status recorded per item. Part 7 builds the general version of that procedure.

---

*Part 6 ends with every number in the chapter given its interval. C has been narrowed to a hypothesis about recall, and found underpowered even for that. Part 7 builds an evaluation designed, before any result is seen, to answer a question of its own.*

---

# Part 7 — Building an evaluation that survives the procedure

Parts 1–6 took other people's numbers apart. Part 7 sets a paper of one's own: small, written fresh, kept private, marked by rule where a rule exists and by two passes of a person where it does not, and read with its intervals. It is a **golden set**: a small, private, carefully labelled item set that the people who rely on it wrote themselves. The curriculum's build turns the twenty probes into sixty such items and runs them against M4's four checkpoints.

```mermaid
flowchart LR
    W[Write 60 items:\nprivate, three per probe] --> VA[Validate:\nkey or rubric on each]
    VA --> CS[Contamination scans:\nn-gram, near-duplicate, twins]
    CS --> RU[Run 4 checkpoints:\npinned harness, outputs kept]
    RU --> RS[Rule-scored items]
    RU --> LB[Rubric items:\ntwo blind passes]
    LB --> K[Agreement: κ]
    LB --> JR[Judge as an\nextra rater]
    RS --> ST[Paired exact tests,\nclustered SE, Holm]
    K --> ST
    ST --> RP[Report with\nintervals]
    RP --> RG[Regression suite:\nrerun on every change]
```

## §7.1 — Golden items, and how sixty are written

**What an item is.** Each golden item is one record with fixed fields:
- an identifier, and a **cluster**: the probe it was written from, so that step 19's clustering can be applied;
- the **family**: continuation, arithmetic, instruction-following or format;
- the **prompt**, exactly as the model will receive it, inside the chat template the checkpoints were trained with;
- the **scorer**: exact match after stated normalisation, numeric match, a format check, or a rubric;
- a **reference answer** with every accepted variant listed, or a **rubric** of two to four yes-or-no criteria, each with one example that passes and one that fails;
- the date it was written, and a **canary string**: a fixed random marker carried in every copy of the file (§3.2).

**Why sixty, written three per probe.** The probe set's twenty prompts are public: they are in the repository and pinned by a hash. A golden item derived from a probe tests the same construct with text that has never been published. Three items per probe keeps the four families in the probe set's proportions and gives step 19 twenty clusters of three. The families divide by how they are marked:

| family | probes | golden items | marked by |
|---|---|---|---|
| arithmetic | A1–A5 | 15 | numeric match against a key |
| instruction, keyed | I3, I4 | 6 | exact match against listed variants |
| format, keyed | F1, F3, F4 | 9 | exact match after normalisation |
| format, checkable | F2, F5 | 6 | a program that checks the format |
| instruction, open | I1, I2, I5 | 9 | rubric, labelled by a person |
| continuation | C1–C5 | 15 | rubric, labelled by a person |
| total | 20 | 60 | 36 by rule, 24 by label |

**Rules the items obey**, each checked by `eval/golden/validate.py`:
- **Every item has a reference or a rubric.** That makes step 4's broken fraction zero by construction, rather than by hope.
- **Every reference lists its accepted variants.** The probe set's I3 key (`merci`) rejected `merci beaucoup` under strict matching (step 4). A golden item states in advance which forms are correct, so the scorer cannot manufacture broken items.
- **No item repeats a probe's text**, and none repeats another golden item's.
- **Arithmetic items avoid trained twins.** Each arithmetic item's canonical forms (step 6) are checked against M4's generator training split and its preference data, and an item with a twin is rewritten.
- **Two surface forms per arithmetic probe.** Of each arithmetic probe's three items, two use the training template with fresh numbers and one is reworded. The reworded item is a small parallel set in the sense of step 9; reporting the two forms separately keeps a format confound (step 1) from being read as a capability difference.
- **Difficulty off the floor and ceiling.** An item every checkpoint fails, or every checkpoint passes, carries no comparison. Items are written so that the checkpoints differ on some of them, and the expected range is stated before any output is seen.

**What sixty items can and cannot show.** Step 21's table puts the unpaired MDE at 60 items between 0.15 and 0.26, depending on accuracy. Pairing and clustering move that number in opposite directions. Sixty items can establish a large change, such as base to SFT. They cannot establish C's six-point gap, which needs about 280 problems (step 21). A golden set is a regression instrument for large changes and a check on whether a claim survives fresh items, not a tool for ranking near-equal models. This limit is stated in the report.

**Contamination resistance.** Objective 6 asks for an evaluation designed against the four mechanisms of Part 3. The controls are collected in §7.2. Three of them are properties of how the items are kept:
- **Written after training.** Every item is written after M4's checkpoints were trained, which is the time split of §3.2 in its strongest form.
- **Private.** The items live in `eval/golden/private/`, which `.gitignore` keeps out of the repository. What is published is a small file of example items showing the format, and the SHA-256 hash of the private file, so that anyone can later check the file was not changed after the results. SHA-256 is a standard cryptographic hash function: any change to the file changes the hash.
- **The key never reaches the model.** The runner passes only prompts to the model. References and rubrics are read only by the scorer, after generation has finished. That is the defence §3.2 named against the most direct kind of contamination: a model reaching the key during the exam.

*In the repo: `eval/items.py::Item` defines the item record, and `prompts_only` is all the runner receives; `eval/golden/PROTOCOL.md` is the writing and labelling protocol; `eval/golden/examples.jsonl` holds public example items; `eval/golden/draft.py::draft` starts a set and `eval/golden/validate.py::check` enforces the rules above (build Stage 6).*

## Step 23 — The labelling protocol, and agreement across two passes

> **Usually unreported**

### Why

An examining board that marks open answers sets the mark scheme before any script is opened, hides the candidates' names, has the scripts double-marked, and checks how often the two markings agree. Without those rules, the mark depends on the marker's mood, on whose script it is, and on the order in which scripts were read. The 24 rubric items of §7.1 are open answers. Their labels are the measurement, and the protocol is what makes the labels a measurement rather than an impression. The simplest design — one person reads the outputs once and decides — is exactly how the probe report was read for four modules, and step 17 showed what it produced.

### Operation

The procedure, in order:
1. **Rubrics fixed first.** Every rubric item's criteria, with their pass and fail examples, are written before any checkpoint output is generated.
2. **Generate and blind.** Run all four checkpoints on every rubric item under the pinned harness. Strip the checkpoint's identity from each output and shuffle the outputs across items and checkpoints.
3. **Pass 1.** Label each output pass or fail against its rubric. Record a reason for every fail.
4. **Interval, then pass 2.** After at least a day, reshuffle and label everything again, without access to pass 1.
5. **Agreement.** Compute Cohen's κ (step 13) between the passes. This is **intra-rater agreement**: one person's consistency with themselves.
6. **A second rater.** Give the judge the same rubrics and outputs, in both orders where the rubric is comparative, and compute κ between the judge and the labeller. A second person, where one is available, gives **inter-rater agreement**.
7. **Adjudicate.** For every item where the passes disagree, reread the item against its rubric and record a final label with its reason. Any rubric reworded at this point is logged, and the item is flagged in the report, because a criterion changed after outputs were seen.
8. **Freeze.** The final labels and the κ values are stored with the run manifest. Scores are computed only from final labels.

$$
\kappa_{\text{intra}} = \kappa(\text{pass 1},\ \text{pass 2}),
\qquad
\kappa_{\text{judge}} = \kappa(\text{judge},\ \text{final labels})
$$

### Terms

- **rubric** — the written criteria an open answer must meet, each answerable yes or no
- **blind** — labelled without knowing which checkpoint produced the output
- **labelling pass** — one complete labelling of every output
- **intra-rater agreement** — agreement of one rater with themselves on a second pass; it measures consistency, not correctness, and is usually higher than agreement between two different people
- **inter-rater agreement** — agreement between two different raters
- **adjudication** — resolving a disagreement by rereading against the rubric, with the reason recorded
- **run manifest** — the record `eval/runner.py` writes for every run: checkpoint, harness version, prompt template, decoding settings, seeds, and the hash of the item file
- $\kappa$ — Cohen's kappa, step 13

### If removed

Labels drift with the order of reading and with knowledge of which model wrote what, and the scores inherit the drift. Rubrics written after seeing outputs quietly fit the outputs. And a report that says "labelled by the author" with no agreement figure gives no way to tell a consistent measurement from a noisy one.

### Example

Step 22 declared the report's family of adjacent comparisons. On the golden set, 24 of the 60 items get their marks from labels, so the labels decide part of every comparison in that family. Twenty-four items across four checkpoints is 96 outputs per pass. Illustrative counts:

| pass 1 \ pass 2 | pass | fail | total |
|---|---|---|---|
| pass | 30 | 6 | 36 |
| fail | 8 | 52 | 60 |
| total | 38 | 58 | 96 |

$$
p_o = \frac{30 + 52}{96} = 0.854,
\qquad
p_e = \frac{36 \times 38 + 60 \times 58}{96^2} = \frac{1{,}368 + 3{,}480}{9{,}216} = 0.526,
\qquad
\kappa_{\text{intra}} = \frac{0.854 - 0.526}{1 - 0.526} = 0.692
$$

The 14 disagreements go to adjudication. Say 3 of them lead to a reworded rubric criterion, and those 3 items are flagged. The final labels give 37 passes and 59 fails. The judge, given the same rubrics, against the final labels:

| judge \ final | pass | fail | total |
|---|---|---|---|
| pass | 30 | 9 | 39 |
| fail | 7 | 50 | 57 |
| total | 37 | 59 | 96 |

$$
p_o = \frac{80}{96} = 0.833,
\qquad
p_e = \frac{39 \times 37 + 57 \times 59}{9{,}216} = \frac{1{,}443 + 3{,}363}{9{,}216} = 0.521,
\qquad
\kappa_{\text{judge}} = \frac{0.833 - 0.521}{1 - 0.521} = 0.652
$$

The judge agrees with the final labels almost as well as the labeller agrees with themselves: 0.65 against 0.69. That is not §5.2's test, which needs agreement between two people, and intra-rater agreement usually overstates it. The honest report states both numbers and what each measures. It says that the judge is close to one labeller's consistency, that inter-rater agreement was not measured, and that the judge's labels are used only as a check, never in place of the final labels. M4 step 6 gives a reference point: about 72% raw agreement between different human raters on preference pairs.

*In the repo: `eval/label.py` runs the blinded, shuffled passes in the terminal (`blind_table`, `labelling_pass`, `adjudicate`) and stores them in `eval/golden/private/`; `agree` computes both κ values with `eval/calibrate.py::cohen_kappa`; `eval/report.py::golden_marks` marks rubric items by the final labels only; the judge runs through `eval/judge.py`, or `StubJudge` without a key (build Stage 7).*

## §7.2 — Contamination controls, end to end

Each of Part 3's mechanisms, the control the golden set applies against it, how the build implements it, and what is left:

| mechanism (Part 3) | control | in the build | what remains |
|---|---|---|---|
| verbatim | items written fresh and kept private; canary string in every copy | `eval/golden/private/` git-ignored; `validate.py` checks the canary | a copy leaked by the author, such as a paste into a chat with a hosted model |
| partial | $n$-gram scan of every item against the pretraining shards and the post-training data | `contamination.py::ngram_scan` against FineWeb-Edu, Alpaca, UltraFeedback and the generator's training split | short items have no 13-grams (step 5); the scan relies on the canonical-form check for those |
| paraphrase / near-duplicate | canonical-form check for arithmetic; MinHash near-duplicate scan for text | `contamination.py::canonical_twins`, `near_duplicates` | paraphrases distant enough to pass both; adjudicating candidates is manual |
| indirect | time split; private set; reworded parallel items; the key never passed to the model | written after training; prompts and keys stored apart; `runner.py` reads only prompts | none for these checkpoints; for a hosted model, its provider sees every prompt sent |
| detection itself | a planted positive control, so that a silent scan means something | `contamination.py::planted_control` (step 7) | the control shows the tests can detect; it does not show nothing else leaked |

Two rules complete the table. The golden set is never used to choose prompts, decoding settings or checkpoints, because each choice made by looking at it is a small leak of its contents into the system being measured. And once it has been used for a decision, its results on later checkpoints are read with that in mind (§7.3).

## §7.3 — Regression suites and human evaluation

**Regression suites.** A **regression suite** is an evaluation rerun on every new version of a system, to catch changes for the worse. The golden set becomes one when it is run on every new checkpoint, under a pinned harness, with every output kept. The rules that make its results readable:
- **Compare item by item with the previous version.** Use step 18's exact paired test and report its interval, not two totals.
- **Set thresholds from the MDE.** A change smaller than step 21's MDE for the suite is reported as "not detectable at this size", not as "no change".
- **Pin and record the harness.** A difference between two runs with different manifests is a harness difference until shown otherwise (step 20).
- **Declare the family.** Every comparison the report will make is listed before the run, and Holm's correction is applied across it (step 22).
- **Budget the reuse.** Every decision made by looking at a suite's results tunes the system a little toward that suite's items, the same Goodhart pressure Part 4 described for public benchmarks, applied to a private one. Two remedies are cheap: replace a fraction of the items in each cycle with freshly written ones, and keep a reserve subset whose results nobody inspects until a final check.

**Human evaluation.** Where no rule can mark an answer and a judge has not passed §5.2's test, people mark. A human evaluation is designed like any other measurement:
- **Pairwise or absolute.** Asking which of two answers is better is easier for raters and more consistent than asking for a score on a scale. It inherits position effects, which M4 step 6 measured in human raters as well as judges. So the order of the two answers is randomised and recorded.
- **Blind and shuffled.** Raters do not know which system wrote which answer, and items are shown in a different random order to each rater.
- **Rubric with anchors.** Every criterion comes with examples that pass and fail, written before the outputs exist.
- **Qualified raters, checked.** A short qualification task with known answers screens raters, and items with known answers mixed into the work catch inattention.
- **At least two raters per item on a sample.** That gives inter-rater κ, the number §5.2 compares a judge against. M4 step 6's 72% raw agreement between raters is the order to expect on preference judgments.
- **Sized in advance.** Step 21 sets the number of items, and the agreement rate sets how much rater noise widens the interval.
- **Reported in full.** The rater pool, the instructions, the rubric, κ and the number of ratings per item are part of the result.

## §7.4 — The claim audit

The chapter's procedure, as one checklist applied to any capability claim:

```mermaid
flowchart TD
    C[Claim as stated] --> N[1. Rewrite as narrowly\nas the evidence allows]
    N --> M[2. What is the number made of?\nmodel, harness, prompt,\ndecoding, scorer, seed, n]
    M --> V[3. Do the items sample\nthe construct? floor, ceiling,\nbroken items]
    V --> L[4. Could items or keys\nhave leaked? which tests ran]
    L --> J[5. Who marked it?\nverifier, judge, arena]
    J --> S[6. Interval, paired test,\nclusters, MDE, other variance]
    S --> X[7. How much selection?\nvariants, seeds, prompts,\nsubgroups]
    X --> D[8. Verdict: supported,\nunsupported or contradicted;\nthe claim that survives]
```

**Applied to C**, "the GRPO checkpoint does arithmetic better than the DPO checkpoint":

| question | finding | where |
|---|---|---|
| 1. narrowest wording the items allow | GRPO answers unseen two-number problems in its training template more often than DPO | §2.1 |
| 2. composition | M4's harness, zero-shot, greedy, first-integer scorer, 150 problems; the gap is +11 to −1 problems across scorers and +4 to +9 across exemplar counts | steps 1–3 |
| 3. construct | one operation at a time, one template; the two-step probes are failed by both checkpoints | §2.1 |
| 4. leakage | 96 of the 150 draws have a commuted twin in training; the whole gain sits on those 96 | step 6 |
| 5. marker | an exact verifier, which is right for this claim; a reference-free judge reversed the order until length was controlled | steps 10–11, §5.2 |
| 6. statistics | exact paired $p = 0.064$, $\Delta \in [-0.003, 0.103]$; MDE 0.081, so the evaluation is underpowered; the 150 draws are 105 distinct problems, so even that overstates the evidence | steps 18, 19, 21 |
| 7. selection | the twin split was chosen after seeing results; Holm retains it; sampled results vary by 11 problems across seeds | steps 20, 22 |
| 8. verdict | **unsupported as stated**. What survives is a hypothesis: GRPO recalls more of its trained facts when they are presented in reversed order. Testing it needs a pre-registered paired evaluation of about 280 fresh, distinct problems with twin status recorded | §6.1 |

**Applied to a published claim.** In its April 2025 release of Llama 4, Meta described Llama 4 Maverick as beating GPT-4o and Gemini 2.0 Flash across a broad range of widely reported benchmarks, and gave an LMArena Elo of 1417 for an experimental chat version. The arena number, at second place on the leaderboard, was the most widely repeated part of the release.

| question | finding | where |
|---|---|---|
| 1. narrowest wording | an unreleased variant, Llama-4-Maverick-03-26-Experimental, was preferred by arena voters at a rate that placed it second | §5.3 |
| 2. composition | the measured model was not the released model; the disclosure was the phrase "experimental chat version" in the release | §1.1 (the model includes its version) |
| 3. construct | an arena rating measures voters' preference on their prompts, not capability on the named benchmarks | §5.3 |
| 4. leakage | not the issue here; providers receive the battle data of their models, and arena prompts recur (7.3% exactly, month to month, in the period studied) | §5.3 |
| 5. marker | crowd voters, with style uncontrolled in the headline view: under style control the variant placed fifth | step 14, §5.3 |
| 6. statistics | the rating carried an interval; the placement changed with the adjustment | step 14 |
| 7. selection | the provider had tested 27 private text variants in the preceding month, per the Leaderboard Illusion; step 15's selection term applies, its size disputed `[CONTESTED]` | step 15, §5.3 |
| 8. verdict | **unsupported for the released model**, which ranked 32nd when scored. The surviving claim — a variant tuned for conversation was preferred by arena voters — is true and says little about the model users received | §5.3 |

The benchmark half of Meta's claim gets the same audit: which harness, which settings, which version, run by whom, and with what interval. It is exercise 2's kind of comparison, and it is left there.

---

*Part 7 ends with the procedure assembled: an evaluation built to answer its own question, and a checklist that turns any number into a verdict. What follows collects the errors the chapter corrects, the claims to keep, and the sources.*

---

# Common misconceptions

- **"A benchmark score is a property of the model."** A score is a function of the model and of the harness, prompt, decoding settings, scoring rule and seed, plus the luck of which items were drawn. Changing the marking alone can reverse a comparison (step 2).
- **"A held-out split keeps the test set clean."** For models trained on the web, contamination is the default state. A split by problem string also leaves near-duplicates on both sides: 60% of C's held-out problems had their commuted form in training (step 6).
- **"No $n$-gram hits means the items were not in the training data."** $n$-gram tests miss paraphrases, cannot test items shorter than $n$, and need the corpus. For most commercial models nobody outside has the corpus (steps 5–6).
- **"A membership-inference test that finds nothing shows the model is clean."** These tests are near chance in most settings, and seen data can be forgotten. A silent test is weak evidence; a planted positive control shows whether the test could have detected anything (step 7).
- **"A score above the benchmark's ceiling shows exceptional skill."** On a benchmark with broken items, a score above $1 - e$ requires matching wrong keys, which is evidence the keys were learned (step 4).
- **"A judge validated on one benchmark can be used on any task."** Agreement with humans has to be measured on the task at hand. Judges are weak at checking mathematics, and a verifier beats a judge wherever one exists (§5.2).
- **"One pairwise verdict per pair is enough."** Position decides a large share of verdicts, especially where the two answers are close. Judge both orders and count flips as ties (step 10).
- **"Length control removes the judge's bias and nothing else."** It answers a counterfactual question, and removes real signal where length carries content. Report raw and controlled numbers together (step 11).
- **"An arena rating ranks models by capability."** It ranks them by the preferences of the platform's voters on the prompts they type, under the platform's sampling and style adjustment. Private testing of many variants inflates the published maximum (steps 14–15).
- **"If two models' 95% intervals overlap, their difference is not significant."** Overlap of separate intervals is not a test of the difference. Paired data can show a significant difference between scores whose intervals overlap, so compare item by item (step 18).
- **"The CLT interval is fine for any benchmark."** Below a few hundred items, and near 0 or 1, normal-approximation intervals undercover badly. At five items, a nominal 95% Wald interval covered 67% of the time (step 17).
- **"A paired comparison on $n$ items has sample size $n$."** Its information is in the discordant items. C's 150 problems carried 19 (step 18).
- **"Sampling each item many times shrinks the error bar without limit."** Repeated samples are clustered within items. The item-sampling floor remains however many samples are drawn (step 19).
- **"The interval from item counts is the whole uncertainty."** Seeds, prompts and harnesses add variance of their own, and a different harness can move a score by more than the gap between models (step 20).
- **"A non-significant result shows the models are equal."** An underpowered evaluation usually misses real differences. Compare the gap with the MDE before reading a null result (step 21).
- **"Testing many comparisons and reporting the significant one is harmless."** With nine comparisons between equally good models, at least one false alarm occurs more than one time in three. Declare the family and correct for it (step 22).
- **"Two labelling passes by one person measure inter-rater agreement."** They measure one rater's consistency, which usually overstates agreement between different people (step 23).
- **"pass@$k$ can be computed from the average per-sample accuracy."** The formula $1 - (1-p)^k$ holds item by item. Averaging $p$ first overstates coverage (step 3).
- **"A private golden set stays clean forever."** Every decision made by looking at it tunes the system toward it. Refresh items and keep a reserve (§7.3).

# Summary

1. A benchmark score is a function of the model, harness, prompt, decoding settings, scoring rule and seed, applied to a fixed item set. A published number usually names the model and the benchmark and omits most of the rest.
2. Few-shot exemplars, the method used to mark multiple-choice items, and the answer-extraction rule each move scores by more than typical model gaps, and can reverse a ranking with the weights unchanged.
3. Greedy, per-sample, maj@$k$ and pass@$k$ are different quantities. pass@$k$ must be computed per item, and an undisclosed inference budget makes any two numbers incomparable.
4. Construct validity is the gap between what the items sample and what the claim names. The useful test is to rewrite the claim as narrowly as the items allow.
5. A fraction $e$ of broken items caps an honest score at $1 - e$. A score above it means wrong keys are being matched.
6. Contamination is the default for web-trained models. Its four mechanisms are verbatim, partial, paraphrase and indirect, and each needs its own test: $n$-gram overlap, canonical forms or similarity with adjudication, model-side tests such as Min-K% and the order test, and fresh parallel sets.
7. Model-side contamination tests are near chance in most settings. A silent test is weak evidence unless a planted positive control shows it could detect.
8. Benchmarks saturate and are replaced. Each successor inherits the same failure modes on a delay, so the useful life of a public benchmark is finite.
9. A judge is a proxy reward used for measurement. Its position bias is measured by judging both orders, its length bias by a padding test and a length-controlled regression, its self-preference on pairs humans rate equal, and its agreement with people by Cohen's κ.
10. A judge's verdicts are evidence only where no verifier exists, agreement with people has been measured on the task, both orders are judged, length is controlled, its own family is not graded unmeasured, and the judge is pinned and reported.
11. An arena fits a Bradley–Terry model to votes and reports strengths on the Elo scale, 173.7 points per unit of log-odds. Style control is the same regression with style features.
12. An arena rating measures voters' preferences on their own prompts. Testing $N$ private variants and publishing the best inflates the expected rating by $\sigma_R m_N$; the size of that effect on the real arena is disputed.
13. The standard error of an accuracy is $\sqrt{\hat a(1-\hat a)/n}$. Below a few hundred items, Wilson or Beta intervals should replace the normal approximation, which undercovers.
14. Comparisons on shared items should be paired. The standard error then depends only on the discordant counts, and the exact McNemar test treats the discordant items as fair coin tosses under the null hypothesis.
15. Clustered items and repeated samples need clustered standard errors. The design effect is $1 + (m-1)\rho$, and more samples per item never remove the noise from which items were drawn.
16. Seed, prompt and harness variance are not in item-count intervals, and harness differences routinely exceed the differences between models. Fixing the harness before seeing results is the defence.
17. The minimum detectable difference is $2.80$ standard errors at 5% and 80% power. On benchmarks of a few hundred items it is several points, so a gap of a few points there is not established, and that covers many published comparisons between frontier models.
18. Many comparisons inflate false alarms. Holm's step-down correction controls the family-wise error rate, but only for comparisons counted before the results were seen.
19. A golden set is small, written fresh, private, hashed, marked by rule where possible, and labelled by a fixed protocol with agreement measured. Its size limits it to detecting large changes, and its report says so.
20. A regression suite reruns a pinned evaluation on every change and compares item by item. Every use of it leaks a little of its contents into the system being tuned.
21. The claim audit turns any capability claim into a verdict through eight questions. Applied to C, it finds the claim unsupported as stated, and leaves a narrower hypothesis about recall.

# Reading

Ordered by value for this chapter.

- Evan Miller, *Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations*, November 2024. https://arxiv.org/abs/2411.00640
  - Extract: the clustered standard error, the paired-difference analysis, and power analysis, with measured clustering ratios. About 15 pages. Read before exercise 2.
- Lianmin Zheng et al., *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena*, June 2023. https://arxiv.org/abs/2306.05685
  - Extract: the bias measurements (position, verbosity, self-enhancement, mathematics) and the agreement tables. Read sections 3–4. Read before exercise 1.
- Florian Brand and Jean-Stanislas Denain (Epoch AI), *Why benchmarking is hard*, 23 December 2025. https://epoch.ai/gradient-updates/why-benchmarking-is-hard
  - Extract: how prompts, scaffolds and API providers move scores on GPQA Diamond and SWE-bench Verified. Short. Read before exercise 2.
- David Rein et al., *GPQA: A Graduate-Level Google-Proof Q&A Benchmark*, November 2023. https://arxiv.org/abs/2311.12022
  - Extract: the expert and non-expert validation protocol, the Diamond selection rule, and the canary string, as a model for writing golden items. Read section 2. Read before exercise 3.
- Hugh Zhang et al., *A Careful Examination of Large Language Model Performance on Grade School Arithmetic* (GSM1k), May 2024, revised November 2024. https://arxiv.org/abs/2405.00332
  - Extract: how a parallel set is matched on difficulty, and the overfitting results by model family. Note that the first version's figures differ from the revised ones. Read sections 1–4. Helpful before exercise 3.
- Shivalika Singh et al., *The Leaderboard Illusion*, April 2025. https://arxiv.org/abs/2504.20879 — read with Arena, *Our Response to 'The Leaderboard Illusion' Writeup*, 9 May 2025, updated 13 June 2025. https://arena.ai/blog/our-response
  - Extract: the private-testing, data-access and deprecation claims, and the platform's factual disagreements, read against each other. Read the paper's sections 1–3 (it is 68 pages) and the whole response. Not needed before the exercises.
- Sam Bowyer, Laurence Aitchison and Desi R. Ivanova, *Position: Don't Use the CLT in LLM Evals With Fewer Than a Few Hundred Datapoints*, International Conference on Machine Learning (ICML) 2025. https://arxiv.org/abs/2503.01747
  - Extract: where CLT intervals fail, and the frequentist and Bayesian alternatives. Read the first 10 pages. Not needed before the exercises.
- Hugging Face, *What's going on with the Open LLM Leaderboard?*, June 2023. https://huggingface.co/blog/open-llm-leaderboard-mmlu
  - Extract: three implementations of MMLU on the same models, and why their numbers differ. Short. Not needed before the exercises.
- Melanie Sclar, Yejin Choi, Yulia Tsvetkov and Alane Suhr, *Quantifying Language Models' Sensitivity to Spurious Features in Prompt Design*, October 2023, International Conference on Learning Representations (ICLR) 2024. https://arxiv.org/abs/2310.11324
  - Extract: the format-spread results, and the finding that format effects correlate only weakly between models. Read sections 1 and 4. Not needed before the exercises.
- Percy Liang et al., *Holistic Evaluation of Language Models*, November 2022. https://arxiv.org/abs/2211.09110
  - Extract: the argument for a standardised harness and the coverage numbers. Read section 1 only; the full paper is very long. Not needed before the exercises.

# Objectives coverage

| # | Objective | Discharged by |
|---|---|---|
| 1 | Name what a benchmark score is composed of, and what a published number usually omits | §1.1 (the six components), steps 1–3, §1.2, §1.3 (the disclosure checklist); step 20 (their variance) |
| 2 | Name four contamination mechanisms and design a test for each | §3.1 (the four mechanisms), steps 5–9 (the tests), §3.2 (indirect: the mechanism-to-test table), §7.2 (controls for a new evaluation) |
| 3 | Quantify model-as-judge bias — position, length, self-preference — by measurement | steps 10 (position), 11 (length), 12 (self-preference), 13 (κ), §5.2 |
| 4 | Compute confidence intervals and show most published gaps are not significant | steps 16–22; §6.1 (a published-style comparison, the MDE argument, the probe table) |
| 5 | Explain what arena rankings measure, and the structural critique | §5.2's lead-in, steps 14–15, §5.3; §7.4's published audit |
| 6 | Design and build a contamination-resistant evaluation for a chosen domain | §7.1, step 23, §7.2, §7.3, §7.4; build Stages 6–8 |

# Sources and numbers

Every number in the running example is declared illustrative where it appears, chosen to be consistent with M4's smoke run; the build measures the reader's own. The sources below are for numbers from the world.

**Part 1 — what a score is made of**
- MMLU on the Open LLM Leaderboard: LLaMA-65B at 0.488 under the leaderboard's January 2023 harness, against 0.636 (original implementation) and 0.637 (HELM), and the other rows of step 1's table. Hugging Face, *What's going on with the Open LLM Leaderboard?*, June 2023. Boundary: five-shot MMLU, the models of that month; the leaderboard later changed its harness.
- LLaMA-65B's 63.4% on MMLU: Touvron et al., *LLaMA: Open and Efficient Foundation Language Models*, February 2023. Boundary: the paper's own five-shot evaluation.
- Prompt-format sensitivity: up to 76 accuracy points for LLaMA-2-13B on one task; for GPT-3.5 across 320 formats and 53 tasks, a largest spread of 56 points and a median of 6.4; sensitivity persists with model size, exemplars and instruction tuning; format performance correlates weakly between models. Sclar et al., arXiv 2310.11324, October 2023 (ICLR 2024). Boundary: few-shot classification-style tasks.

**Part 2 — construct validity**
- HLE chemistry and biology audit: $29 \pm 3.7\%$ (95% interval) of text-only answers contradicted by peer-reviewed literature. FutureHouse, July 2025. Boundary: the text-only chemistry and biology subset, judged by FutureHouse's process; an outside audit.
- SWE-bench Pro, about 30% of tasks estimated broken, and the withdrawal of OpenAI's recommendation: OpenAI, 8 July 2026. SWE-bench Verified no longer reported, described as increasingly contaminated: OpenAI, 23 February 2026. Boundary: vendor estimates of a public benchmark.

**Part 3 — contamination**
- Rephrased test items pass $n$-gram decontamination; a 13-billion-parameter model fine-tuned on them matched GPT-4 on MMLU, GSM8K and HumanEval; a model-based detector found 8–18% of HumanEval in two large pretraining corpora, and 12.8% of CodeAlpaca's examples were rephrased benchmark items. Yang et al., *Rethinking Benchmark and Contamination for Language Models with Rephrased Samples*, 2023.
- Min-K% probability, $k = 20\%$: Shi et al., *Detecting Pretraining Data from Large Language Models*, 2023.
- Membership inference near chance on large pretrained models, and earlier successes attributed largely to date mismatch between members and non-members: Duan et al., *Do Membership Inference Attacks Work on Large Language Models?*, 2024.
- 144 repetitions of contaminated items forgotten when training ran past five times the compute-optimal token count: Bordt et al., *How Much Can We Forget about Data Contamination?*, 2024. Boundary: their controlled pretraining runs.
- The example-order test, with detection of planted contamination in a 1.4-billion-parameter model: Oren et al., *Proving Test Set Contamination in Black Box Language Models*, 2023 (ICLR 2024).
- GSM1k: 1,205 problems written without model assistance; up to 8 points lower accuracy for some model families; Spearman 0.36 between generation probability on GSM8K and the gap. Zhang et al., arXiv 2405.00332, v4, November 2024. The first version reported up to 13% on 1,250 problems and $r^2 = 0.32$; figures from it remain in circulation.
- GSM8K dirty rates by corpus (0.00% the Pile; 5.00% DCLM-baseline; 0.7–7.3% for five 2025 Common Crawl snapshots; 74.2% for CC-2025-21), 1,000 test questions, 50-character substrings with at least 80% present: Xu et al., infini-gram mini, arXiv 2506.12229, v5. Boundary: questions only, not answers.
- The 13-gram convention: Brown et al., *Language Models are Few-Shot Learners* (GPT-3), 2020. The 50-character convention: OpenAI, *GPT-4 Technical Report*, 2023.
- GPQA's canary string and gated dataset: Rein et al., arXiv 2311.12022, November 2023, and its dataset page.

**Part 4 — saturation**
- GPQA: 448 questions; experts 65% (74% discounting mistakes they identified afterwards); skilled non-experts with web access 34% after over 30 minutes per question; strongest GPT-4 baseline 39%; the Diamond rule (both expert validators correct, at most one of three non-experts correct). Rein et al., arXiv 2311.12022.
- PhD-level experts recruited by OpenAI scored 69.7% on GPQA Diamond: OpenAI, *Learning to Reason with LLMs*, September 2024. Boundary: OpenAI's own expert panel.
- 23 of 132 tested models at or above 90% on GPQA Diamond, and the benchmark no longer run on new releases: Vals.ai GPQA page, August 2026. Boundary: Vals.ai's harness and model set.
- HLE: 2,500 questions; rated flawed in Epoch AI's benchmark review, August 2026.
- HELM: 30 models, 42 scenarios, seven metrics; mean scenario coverage of prominent models raised from 17.9% to 96.0%. Liang et al., arXiv 2211.09110, November 2022 (Transactions on Machine Learning Research, 2023).

**Part 5 — judges and arenas**
- MT-Bench: 80 two-turn questions in eight categories. Position consistency GPT-4 65.0% (first slot 30.0%), GPT-3.5 46.2%, Claude-v1 23.8% (first slot 75.0%); repetitive-list attack fooled Claude-v1 and GPT-3.5 on 91.3% and GPT-4 on 8.7% of 23 answers; GPT-4 misjudged 14 of 20 math comparisons by default, 6 with reasoning, 3 with the reference; GPT-4–human agreement 66% against 63% human–human with ties, 85% against 81% without; self-enhancement of +10 points (GPT-4) and +25 (Claude-v1), with the authors' statement that their data could not determine it. Zheng et al., arXiv 2306.05685, v4.
- Length-controlled AlpacaEval: a GLM predicted at zero length difference; Spearman correlation with Chatbot Arena from 0.94 to 0.98. Dubois et al., arXiv 2404.04475, April 2024. AlpacaEval's 805 instructions and ArenaHard's 500 prompts: their documentation.
- Self-recognition and its linear relation to self-preference: Panickssery, Bowman and Feng, *LLM Evaluators Recognize and Favor Their Own Generations*, arXiv 2404.13076, NeurIPS 2024.
- Cohen's κ bands: Landis and Koch, *The Measurement of Observer Agreement for Categorical Data*, Biometrics, 1977.
- Chatbot Arena's move from online Elo to Bradley–Terry with bootstrap intervals: LMSYS (Large Model Systems Organization), *Chatbot Arena: New models & Elo system update*, 7 December 2023. Style control as the default view from 16 May 2025: the `lmarena-ai/leaderboard-dataset` card on Hugging Face.
- The Leaderboard Illusion: 2 million battles, 243 models, 42 providers, January 2024 to April 2025; Meta 27 private text variants in March 2025 (43 with vision), Google 10; data shares Google 19.2%, OpenAI 20.4%, 83 open-weight models 29.7%, 41 open-source 8.9%; 7.3% exact and 9% near-duplicate month-to-month prompt repetition; ArenaHard win rate 23.5% to 49.9% with a 70% arena-data mix (112% relative); 205 silent and 47 listed deprecations, 64% of the silent ones open. Singh et al., arXiv 2504.20879, v2, May 2025. `[CONTESTED]`
- The platform's response: policy public since 1 March 2024; +11 Elo after 50 tests and 3,000 votes; the 112% measured on ArenaHard; open models 40.9% by its statistics; 9 pre-release tests for Cohere from January 2025. Arena, 9 May 2025, updated 13 June 2025. `[CONTESTED]`
- Llama 4: Meta, *The Llama 4 herd*, 5 April 2025 (the "experimental chat version" and Elo 1417); placement fifth under style control, LMArena's statement and the release of over 2,000 battles (The Decoder, April 2025); the released model ranked 32nd (TechCrunch, 11 April 2025; Neowin).

**Part 6 — statistics**
- Clustered against naive standard errors: 3.05× on DROP, 1.88× on MGSM, 1.10× on RACE-H, measured on Anthropic models. Miller, arXiv 2411.00640, November 2024.
- CLT intervals understate uncertainty below a few hundred items: Bowyer, Aitchison and Ivanova, arXiv 2503.01747, ICML 2025.
- Training-seed standard deviation across ten 7-billion-parameter models: HumanEval 1.11 points (164 problems; average 95% interval size 3.98), GSM8K 0.41 (1,319; 0.87). Madaan et al., *Quantifying Variance in Evaluation Benchmarks*, arXiv 2406.10229, June 2024. Boundary: their seed models, averaged over checkpoints from 10 to 210 billion tokens.
- Scaffold effect on SWE-bench Verified up to 11 points (GPT-5) and 15 (Kimi K2 Thinking); gpt-oss on GPQA Diamond 74–80% across prompts and temperatures, judged not significant on 198 questions; provider effects for every model tested. Brand and Denain, Epoch AI, 23 December 2025. GLM-4.6's range of about 80% to below 40% across providers is The Decoder's reading of that analysis's chart.
- Wilson, *Probable Inference, the Law of Succession, and Statistical Inference*, 1927. Clopper and Pearson, *The Use of Confidence or Fiducial Limits Illustrated in the Case of the Binomial*, 1934. McNemar, *Note on the Sampling Error of the Difference Between Correlated Proportions or Percentages*, 1947. Holm, *A Simple Sequentially Rejective Multiple Test Procedure*, 1979.

**Measured in this chapter's preparation**
- 57.8% of a 2,000-problem held-out sample, and 96 of the 150 draws M4 evaluated (its evaluation seed 12345, operands up to 99), have their commuted twin in M4's training split; M4's smoke configuration (operands up to 10) 50.5% and 71 of 150 (47.3%). The 150 draws are 105 distinct problems (44 in the smoke configuration); M4's held-out multiplication pool is 20 problems (errata E13, pending merge). All measured with M4's `generate` and `split_of`, and again in build Stage 0 by `eval/explore_eval.py` (errata E12, pending merge).

# Next chapter

M8 — Agents: a tool-loop harness built without a framework and measured over repeated trials, where this chapter's intervals meet error compounding.
