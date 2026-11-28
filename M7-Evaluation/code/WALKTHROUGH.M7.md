<!--
How to merge: this is the M7 section of WALKTHROUGH.md. Append everything below the line to
WALKTHROUGH.md (after the M5 section). WALKTHROUGH.md is extended by every module, never replaced.
-->

# M7 — Evaluation: chapter to code

## File-to-step table

| file | chapter M7 | stage |
|---|---|---|
| `eval/items.py` | §7.1 (the item record), steps 1–2 (prompts and keys kept apart), step 19 (clusters) | 0 |
| `eval/data_eval.py` | steps 5, 7, 8 (GSM8K as the contamination target) | 0 |
| `eval/explore_eval.py` | §0, steps 5, 6, 19 | 0 |
| `eval/runner.py` | steps 1 (P_k(x)), 3 (decoding, budget, seeds), 20 (the run manifest) | 1 |
| `eval/scorers.py` | steps 1 (multiple choice), 2 (marking rules), 3 (aggregates, pass@k), 4 (scorer-made broken items) | 2 |
| `eval/score_probes.py` | §0, §6.1 (the probe table with intervals) | 2–3 |
| `eval/stats.py` | steps 4, 16–22, §6.1 | 3 |
| `eval/contamination.py` | steps 5–9 | 0, 4 |
| `eval/judge.py` | §5.1, steps 10–12, step 23 (the judge as a rater) | 5, 7 |
| `eval/calibrate.py` | steps 10–13 | 5, 7 |
| `eval/golden/draft.py`, `validate.py`, `PROTOCOL.md`, `examples.jsonl` | §7.1, §7.2, step 6 | 6 |
| `eval/label.py` | steps 12, 13, 23 | 7 |
| `eval/arena.py` | steps 14–15 | 8 |
| `eval/report.py` | steps 18, 19, 21, 22, §7.3, §7.4 | 8 |
| `eval/traced_pass.py` | the whole harness, one input | traced pass |

**Dependency order.** M7 sits on M2–M4 and changes none of them:
- **The base.** `items.py` uses M4's `verifiers/arithmetic.py` (`generate`, `split_of`) and M3's probe
  file. `runner.py` uses M4's `posttrain/common.py` (`load_checkpoint`, `pick_device`), M2's
  `sample.generate` and `tokeniser.py`.
- **Marking and statistics.** `scorers.py` uses M4's `parse_answer`, `verify_exact` and
  `verify_lenient`; `stats.py` uses nothing but the standard library.
- **Contamination.** `contamination.py` uses `split_of`, M3's `prepare_fineweb.iter_docs` and
  `explore_fineweb` (MinHash), and M4's `posttrain/data_pt.py` loaders.
- **The judge and labels.** `judge.py` uses only the standard library (`urllib`) for the API.
  `calibrate.py`, `label.py`, `arena.py` and `report.py` build on the files above.

---

## `eval/items.py`

**Purpose.** One record for every kind of question, and the rule that the runner never sees a key.

| function | inputs → outputs | step | decision |
|---|---|---|---|
| `Item` | dataclass: id, family, prompt, scorer, reference, accepted, rubric, cluster, meta | §7.1 | Prompt, key, variants and rubric in one record, so an item can be moved, hashed and checked as a unit; the scorer is named per item, so a mixed set (the golden set) is marked by one loop. |
| `Item.__post_init__` | → raises on an unknown scorer | §7.1 | A typo in a scorer name would silently mark everything wrong; it fails at load instead. |
| `_probe_scorer(pid, family, expected)` | → scorer name and meta | §0 | The probe file's `expected` column decides: arithmetic → first integer, keyed → exact, F2 / F5 → format rules, the rest → rubric. Ten keyed, two checkable, eight open. |
| `from_probes(path)` | → 20 items | §0 | Parses exactly as M3's `run_probes.load_prompts` does; the file is never edited (its hash is pinned). |
| `from_generator(n, seed, max_operand, split, distinct)` | → n items | steps 6, 19 | `seed=12345, split="heldout"` is the set every M4 stage reported. `cluster` = the problem, so repeats are visible to step 19. `distinct=True` keeps the first n distinct problems of the same seeded sequence (errata E13); if the pool is smaller, all of it, with a warning. |
| `parse_gsm8k_answer(answer)` | → int or float | Stage 0 | The text after the last `####`, with `,` and `$` stripped: 14 of 1,319 answers have thousands separators. |
| `from_gsm8k(path, template)` | → items in M4's question template | steps 5, 7, 8 | GSM8K as scored by the same first-integer rule as C. |
| `save_jsonl(items, path)`, `load_jsonl(path)` | ↔ JSON Lines; save returns the SHA-256 | §7.1 | One object per line, so a diff shows exactly which item changed. |
| `file_sha256(path)` | → hex digest | §7.1, step 20 | The item file's hash goes into every manifest; the golden set's hash is what gets published. |
| `prompts_only(items)` | → [(id, prompt)] | §7.1, §3.2 | The runner's only input. References, variants and rubrics stay with the scorer, so the key cannot reach the model during the exam. |

## `eval/data_eval.py`

**Purpose.** Stage 0's single download, and a stand-in with the same format.

| function | inputs → outputs | step | decision |
|---|---|---|---|
| `synth_problem(rng)` | → {question, answer} | infrastructure (smoke data) | Three templated problem kinds with `<<a*b=c>>` annotations and `#### N` lines, some with thousands separators: the same parsing paths as the real file. Never negative, never giving away more than is held. |
| `write_synthetic(out_dir, n, seed)` | → path | infrastructure (smoke data) | Deterministic given the seed. |
| `load_gsm8k(path)` | → list of dicts | Stage 0 | No transformation: exploration sees the raw rows. |

## `eval/explore_eval.py`

**Purpose.** Stage 0: what is in each item set, how big it is, what will break when it is scored.

| function | inputs → outputs | step | decision |
|---|---|---|---|
| `words(s)` | → whitespace words | Stage 0 | Raw lengths for the probe and GSM8K summaries; the n-gram statement uses `contamination.words` (step 5's normalisation), which is why C's items count 6–7 words there. |
| `probes_section()` | prints | §0 | The 10 / 2 / 8 split, from the items themselves. |
| `generator_section(n, seed, max_operand)` | prints | steps 6, 19 | Distinct problems, draws per operator, the most repeated problem, the twin count against the formula, and the 2,000-draw rate: the two facts (repeats, twins) that change how C's number is read. |
| `gsm8k_section(path)` | prints | step 5 | Length distribution against n = 13, answer-format quirks, the annotation count, two raw samples. |

## `eval/runner.py`

**Purpose.** The half of the harness that talks to the model, and the record of how it did.

| function | inputs → outputs | step | decision |
|---|---|---|---|
| `build_prompt(item_prompt, exemplars, instruction, sep)` | → P_k(x) | 1 | u ‖ (q₁ ‖ a₁) ‖ … ‖ x, with exemplar answers written as M4 trained answers: a space, then the answer. |
| `arithmetic_exemplars(k, seed, max_operand)` | → k solved problems | 1 | Drawn from the generator's **training** split: exemplars never come from the items being measured. |
| `stable_seed(seed, item_id)` | → int | 3 | One generator per (seed, item): a sample does not change when items are added, removed or reordered (tested). |
| `complete(model, tok, prompt, max_new, device, temperature, top_p, generator)` | → decoded output with the end-of-text marker | 1, 3 | At temperature 0 this is M4's `greedy_complete`, line for line (tested), so a greedy run reproduces M4's printed accuracy. A prompt longer than the context returns `""` rather than being truncated. |
| `continuation_logprobs(model, tok, context, continuation, device)` | → per-token log p | 1 | Context and continuation are encoded separately and concatenated, so the option's tokens are the same whatever precedes them. |
| `next_token_probs(model, tok, text, device)` | → (vocabulary,) probabilities | 1 | The distribution after `text`; the multiple-choice demo prints from it. |
| `code_hash()` | → SHA-256 of every `eval/*.py` | 20 | Any change to the harness changes the manifest. |
| `run(model, tok, prompts, out_dir, manifest, …)` | → records; writes `outputs.jsonl`, `manifest.json` | 3, 20 | Each output line carries its prompt's token count and whether it fit. The manifest records the harness version, code hash, exemplars, decoding settings, seeds, budget, device, versions, times and `n_prompts_too_long`. A run that silently dropped prompts would look like a worse model. |
| `load_run(run_dir)` | → (manifest, records) | 20 | The pair every later stage reads. |
| `main()` | command line | infrastructure | Stage 1's driver. |

## `eval/scorers.py`

**Purpose.** The marking half of the harness: rules that return 1 or 0, and the aggregates over them.

| function | inputs → outputs | step | decision |
|---|---|---|---|
| `cut(output)` | → text before `<|eot|>` | 2 | What the model handed over; everything after the stop is not part of the answer. |
| `normalise(text, collapse_space)` | → normalised string | 2 | Strip, cut, lower-case, drop trailing punctuation, collapse spaces: step 2's norm(·), exactly. |
| `exact_string(output, key, accepted, prefix, collapse_space, ignore_space)` | → 0 / 1 | 2, 4 | Strict by default. `prefix` (at a word boundary) and `ignore_space` are the two loosenings that repair step 4's scorer-made broken items (I3, F3); `accepted` is the right fix, listed in advance. |
| `first_integer(output, key)` | → 0 / 1 | 2 | M4's `verify_exact`, called, not copied. |
| `lenient(output, key)` | → 0 / 1 | 2 | M4's `verify_lenient`: the key anywhere. |
| `format_json(output, keys)` | → 0 / 1 | §7.1 (F2) | Exactly the listed keys, nothing after the object but whitespace: the stop is part of the format. |
| `format_lines(output, n, prefix)` | → 0 / 1 | §7.1 (F5) | Exactly n non-empty lines, each starting with the prefix. |
| `score_item(item, output, scorer)` | → 0 / 1 / None | 2 | Dispatch on the item's scorer, or an override for step 2's comparison; `None` means a rule cannot mark it (rubric items). |
| `extract(item, output, scorer)` | → the answer a rule reads | 3 | ans(y) for majority voting: the first integer for numeric rules, the normalised text otherwise. |
| `pass_at_k(n, c, k)` | → unbiased estimate | 3 | 1 − C(n−c, k)/C(n, k) as a product, 1 when fewer than k failed; M4 step 19's estimator, the same as M6's `reasoning/passk.py`. |
| `group_outputs(recs)` | → id → {greedy, samples} | 3 | One pass over a run file. |
| `aggregate(items, recs, scorer, k)` | → greedy, per-sample, maj@k, pass@k | 3 | pass@k per item, then averaged, never from the mean (tested against a case where the two differ). maj@k breaks ties by first occurrence (tested). |
| `item_marks(items, recs, scorer, which)` | → id → 0 / 1 | 18 | The per-item vector the paired tests need. |
| `score_multiple_choice(model, tok, prompt, options, key_index, method, length_norm, …)` | → method, values, choice, correct | 1 | The letter, option and generate methods on one item; `length_norm` is λ. |
| `_scorer_table(items, runs)` | prints | 2 | Step 2's three-rule table for any runs. |
| `_mc_demo(checkpoint, tokeniser)` | prints | 1 | Probe A1 as a four-option item, the three methods side by side. |

## `eval/score_probes.py`

**Purpose.** The probe report, marked by rule rather than read by eye (§0), with intervals (§6.1).

| function | inputs → outputs | step | decision |
|---|---|---|---|
| `show(text, w)` | → one-line cell | infrastructure | Table formatting. |
| `mark_all(models, tok, device, max_new)` | → (item, outputs, marks) per probe | §0 | Greedy at the probe set's own 48-token budget. A prompt longer than the context gets a visible placeholder and is marked wrong, never truncated (M3's rule). |
| `main()` | prints | §0, step 4, §6.1 | The marked table, the family counts, I3 and F3 under strict and loosened matching, and with `--stats` Wilson intervals and adjacent exact paired tests on the five arithmetic items. |

## `eval/stats.py`

**Purpose.** Part 6, standard library only.

| function | inputs → outputs | step | decision |
|---|---|---|---|
| `z(conf)` | → quantile | 16 | `statistics.NormalDist`: 1.96 at 95%. |
| `standard_error(x, n)` | → √(p̂(1−p̂)/n) | 16 | The Bernoulli SE. |
| `wald_interval(x, n, conf)` | → interval | 16 | Clipped to [0, 1] for display; coverage is computed on the same rule. |
| `wilson_interval(x, n, conf)` | → interval | 17 | The closed form; never zero width, never outside [0, 1]. |
| `_betacf(a, b, x)` | → continued fraction | 17 | Modified Lentz, the standard evaluation of the incomplete beta; infrastructure for `betainc`. |
| `betainc(a, b, x)` | → I_x(a, b) | 17 | The Beta distribution function, via the continued fraction on the side where it converges fast; tested against the binomial tail identity. |
| `beta_ppf(q, a, b)` | → quantile | 17 | Bisection to 2⁻¹⁰⁰: slow but exact enough, with no scipy. |
| `beta_interval(x, n, conf, kind)` | → Clopper–Pearson or Jeffreys | 17 | The edge cases (0 and 1 at x = 0 or n) are explicit. |
| `binom_pmf(k, n, p)`, `binom_cdf(k, n, p)` | → probabilities | 17, 18 | Log-space, exact for every n used here. |
| `_intervals(rule, n, p, conf)` | → interval per count | 17 | Computed once per count with non-negligible probability; this is what keeps `coverage` at n = 1,000 fast. |
| `coverage(rule, n, p, conf)` | → exact coverage | 17 | Σ P(X = x) [p ∈ interval(x)]: the chapter's table, to three decimals (tested). |
| `simulate_coverage(rule, n, p, reps, seed, conf)` | → simulated coverage | 17 | The check the chapter promised: the same probability, drawn. |
| `paired_difference(old, new, conf)` | → Δ, SE, b, c, z, Wald, p | 18 | SE from the definition (population variance of the dᵢ), so the test's closed form (b + c − (b − c)²/n) is checked against it, not assumed. b = later model right only. |
| `mcnemar_exact(b, c, n, conf)` | → exact p, θ, CP interval, Δ interval | 18 | p = min(1, 2 P(X ≤ min(b, c))); Δ's interval mapped from θ's Clopper–Pearson interval. b + c = 0 returns p = 1. |
| `clustered_se(scores, clusters)` | → mean, naive SE, clustered SE, DE, N_eff | 19 | Step 19's formula from cluster totals of deviations; no small-sample correction, as in the chapter. |
| `design_effect(m, rho)` | → 1 + (m − 1)ρ | 19 | |
| `icc_from_rates(rates, m)` | → ρ, floor, DE, SEs | 19 | Step 19's declared spread reproduced exactly (tested). |
| `variance_components(results, factor)` | → per-group range and sample sd | 20 | Runs that agree on every other factor form a group, so a spread is attributed to one factor only. |
| `mde(n, a1, a2, pi_d, alpha, power)` | → MDE | 21 | Exact quantiles (2.8016), not the chapter's rounded 2.80. |
| `sample_size(delta, a1, a2, pi_d, alpha, power)` | → items needed, unrounded | 21 | Unrounded: the chapter's 276 and 489 come from the rounded 2.80; exact gives 276.2 and 489.2. |
| `holm(pvals, alpha)` | → adjusted p and decision per test, input order | 22 | Step-down with the running maximum; decisions stop at the first failure (tested on the chapter's two families and a four-test case). |
| `fwer(m, alpha)` | → 1 − (1 − α)ᵐ | 22 | |
| `ceiling_adjust(observed, e)` | → ceiling, minimum a_b | 4 | Step 4's HLE numbers (0.71, 0.31). |
| `_chapter()` | prints | 4, 16–22, §6.1 | Every Part 6 number beside the chapter's: the build's check on the chapter. |
| `_coverage(sim)` | prints | 17 | Exact and simulated side by side. |
| `_compare(run_dirs, items, alpha, cluster)` | prints | 16–19, 22 | Accuracies with Wilson intervals, the declared family with exact tests and Holm; with `--cluster-by-problem`, clustered SEs and the same family on distinct problems. |

## `eval/contamination.py`

**Purpose.** Part 3's tests, each runnable against a planted case with a known answer.

| function | inputs → outputs | step | decision |
|---|---|---|---|
| `canonical(a, op, b)` | → (min, op, max) for + and times | 6 | c(·). |
| `canonical_twins(problems, train)` | → twin flag per problem | 6 | With `train=None`, Train is M4's whole training split as `split_of` defines it; with a list, the problems a run actually used (tested to agree on the small smoke split). |
| `expected_twin_rate(max_operand, max_times_operand, h)` | → q and q(1 − h) | 6 | 0.638 × 0.9 = 0.574 (tested). |
| `words(text)` | → normalised words | 5 | Lower-case, punctuation stripped (`+` and `-` vanish: C's items are 6–7 words). |
| `_word_ids(ws, cache)`, `_gram_hashes(ids, n)` | → uint64 per word, per n-gram | 5 | Infrastructure for speed: a polynomial hash of each window, vectorised with numpy (about 400,000 words/s in-container). |
| `ngram_index(texts, n)` | → hashed item grams | 5 | The small side in memory; items shorter than n have zero grams and are reported as untestable. |
| `ngram_scan(index, corpus, log_every)` | → grams hit and documents per item | 5 | One pass over the corpus. Every hash hit is verified word by word, so a hash collision cannot count as contamination. |
| `ngram_report(index, scan, taus)` | → f per item, dirty counts at each τ | 5 | τ = 0 is any-hit; both thresholds are printed, because the threshold decides "partial". |
| `corpus_iter(kind, path, max_docs)` | → texts | 5 | M3's FineWeb shards, M4's Alpaca and UltraFeedback, their smoke stand-ins, and M4's whole generator training split, all as plain text streams. |
| `perturb_numbers(text, rng)` | → same text, every number changed, digit count kept | 7 | The matched control: the same item with its least predictable tokens replaced. |
| `reword(text, rng, every)` | → one word in every six replaced | 5, 6 | A crude paraphrase: no 13-word window survives, which is the blind spot being demonstrated. |
| `plant_corpus(base_texts, items, per_kind, seed)` | → documents, ground truth | 5 | Verbatim, partial (first 60%), numbers-changed, reworded and absent, placed inside existing pages as leaks usually are. |
| `near_duplicates(items, records, threshold, candidates_only)` | → (item, record, J, flagged) | 6 | M3's MinHash, banding unchanged: any shared band proposes, exact Jaccard decides, candidates kept for adjudication. |
| `token_logprobs(model, tok, text, device, max_batch)` | → log p per token | 7, 8 | Texts longer than the context are scored in windows overlapping by half a context, batched; the result equals the direct computation on short texts (tested). |
| `min_k_prob(logprobs, k)` | → MinK | 7 | Mean of the ⌈kL⌉ lowest. |
| `auc(suspect, control)` | → P(suspect > control), ties ½ | 7 | The Mann–Whitney form, exact. |
| `auc_bootstrap(suspect, control, B, seed)` | → 95% interval | 7, 14 | Step 14's bootstrap, applied to the AUC. |
| `_train_lm(model, tok, texts, device, epochs, lr, seed)` | → loss per epoch | infrastructure (plants contamination) | Plain next-token training on a copy of the model; used only to create a known answer for steps 7 and 8. |
| `planted_control(model, tok, texts, device, …)` | → AUC before and after, means, the fine-tuned copy | 7 | The positive control. The held-out half is scored too: fine-tuning moves it as well (measured), and the AUC is the difference. |
| `_sequence_logprob(model, tok, items, device, sep)` | → log p of a concatenation | 8 | s(·). |
| `order_test(model, tok, items, device, R, shard_size, seed)` | → S₀, mean S_r, p̂ | 8 | Shards shuffled independently, statistic summed over shards; exchangeability makes p̂ exact. Planted order reaches 1/(R + 1) (tested). |
| `fresh_gap(marks_public, marks_fresh, conf)` | → Δ, Wald and Newcombe intervals | 9 | Unpaired, because the two sets hold different items; Newcombe's interval combines the two Wilson intervals (step 9's Terms). |
| `_load_model`, `_gsm8k_questions` | → model, tokeniser; questions | infrastructure | |
| `cmd_twins`, `cmd_ngram`, `cmd_plant`, `cmd_mink`, `cmd_order`, `main` | command line | 5–9 | Stage 4's drivers; each prints its planted control next to the real question. |

## `eval/judge.py`

**Purpose.** The examiner: a real judge when a key exists, a stub with planted biases when it does not.

| function | inputs → outputs | step | decision |
|---|---|---|---|
| `format_rubric(rubric)`, `parse_grade(text)` | → prompt text; pass / fail / invalid | 23 | The rubric with its pass and fail examples, shown to the judge as to the labeller. |
| `load_api_key(env_path)` | → key or None | infrastructure (secrets) | Environment first, then `.env`. The `.env.example` placeholder counts as no key. The key is never printed. |
| `JudgeError` | exception | infrastructure | Errors carry the HTTP status and the API's message, never the key (tested). |
| `AnthropicClient`, `.__init__`, `.__repr__`, `.message(model, user, system, max_tokens, temperature)` | → reply text | §5.1 | POST `/v1/messages` with `x-api-key` and `anthropic-version: 2023-06-01`, standard library only. Retries 429/5xx/529 with backoff and `retry-after`. `ANTHROPIC_BASE_URL` redirects it (used by the tests' local server). `repr` hides the key. |
| `parse_verdict(text)` | → first / second / tie / invalid | 10 | The first of the three words; anything else is invalid and counts as a tie. |
| `AnthropicJudge`, `.__init__`, `.describe`, `.pairwise`, `.grade` | → verdicts | 10–12, 23 | Temperature 0, pinned model and prompt version (`pairwise-v1`). `describe` is what goes into every judge manifest (§5.2 rule 6). |
| `_hash01(*parts)` | → uniform in (0, 1) | infrastructure | Deterministic randomness for the stub. |
| `StubJudge`, `.__init__`, `.describe`, `.latent`, `.pairwise`, `.grade` | → verdicts with planted biases | 10–12 | z = L(first, second) + β, with L = s·Δq + γ·Δℓ + σ·Δown + ε and ε antisymmetric. With β = 0 and no tie band the verdict is order-free and exactly logistic, so step 11's fit must recover γ. With β > 0 position decides exactly the pairs with \|L\| < β. Both are tested. |
| `get_judge(force_stub, stub_kwargs, model)` | → a judge | §5.2 | The real one if a key exists, otherwise the stub with one SKIP line: never a crash. |
| `judge_both_orders(judge, pairs, log_every)` | → slot verdicts translated to a / b / tie | 10 | Each pair twice, order swapped; the translation from slots back to responses is where single-order bugs hide. |
| `make_pairs(items, recs_a, recs_b)` | → pairs whose outputs differ | 10 | The question without the template's `Answer:` line, the answers without the stop marker, and never the key. |
| `main()` | command line | infrastructure | Stage 5's driver (`calibrate.report_stage5`). |

## `eval/calibrate.py`

**Purpose.** The four measurements of a judge (steps 10–13).

| function | inputs → outputs | step | decision |
|---|---|---|---|
| `sigmoid(x)` | → σ(x) | 11 | Written to avoid overflow for large \|x\|. |
| `position_flip(results)` | → f, π₁, b, debiased verdicts, W, single-order W | 10 | Single-order win rates for both orders are reported, so the swing that both orders remove is visible (the chapter's 0.575 / 0.375, tested). |
| `length_shift(judge, pairs, results, pad)` | → f_pad | 11 | Pads the loser of every consistent pair with step 11's sentence and judges both orders again. |
| `length_controlled(y, dl, iters)` | → α, γ, SEs, W_raw, W_LC | 11 | Damped Newton on the two-parameter likelihood with ties as half a win. If Δℓ is constant, γ is not identified (α is the logit of the mean). If the outcomes separate, γ is reported not identified rather than as a huge number. |
| `self_preference(human, judge)` | → table, SP, exact binomial p | 12 | Only the reader's ties enter SP; the chapter's 0.20 and p = 0.31 are tested. |
| `cohen_kappa(r1, r2, categories)` | → p_o, p_e, κ, table | 13 | The chapter's 0.151, its always-tie judge's 0, and step 23's 0.692 and 0.652 are tested. |
| `recovery(n, gamma, alpha, beta, seed)` | prints | 10, 11 | Plants α and γ, recovers them; plants β, predicts and measures the flip rate. |
| `report_stage5(run_a, run_b, items, …)` | prints, writes verdicts and a manifest | 10, 11 | The stub's declared taste is correctness by the verifier plus planted biases. The real judge sees no key. |

## `eval/golden/draft.py`

**Purpose.** Start a golden set without publishing it.

| function | inputs → outputs | step | decision |
|---|---|---|---|
| `_trained(x, op, y, max_operand)` | → bool | 6 | In the generator's range and in its training split. |
| `step_twin_free(x, op, y, max_operand)` | → bool | 6 | Neither the operation nor its commuted form was trained; operations outside the generator's range were never generated and pass. |
| `_ops(probe, a, b, c)` | → single operations, key | 6, §7.1 | The steps inside each two-step probe, so every step can be checked and the key is computed, never typed. |
| `_arith_prompt(probe, form, a, b, c, rng)` | → prompt | §7.1, step 9 | The probe's own wording for two items, a reworded form for the third: a small parallel set. |
| `draft_arithmetic(probe, form, rng, max_operand, used, tries)` | → prompt, key, meta | §7.1 | Random search for twin-free numbers, no repeated triple. |
| `_rubric(kind)`, `_item(...)` | → rubric, record | §7.1 | Two to three yes-or-no criteria, each with a passing and a failing example. |
| `draft(smoke, max_operand, seed, written)` | → items, info | §7.1 | Real: a secret seed (recorded only in `private/`) and 45 TODO skeletons. Smoke: a public template bank, every item marked smoke. |
| `main()` | command line | infrastructure | Refuses to overwrite an existing golden set without `--force`. |

## `eval/golden/validate.py`

**Purpose.** §7.1's rules and §7.2's controls, each passing or failing without opinion.

| function | inputs → outputs | step | decision |
|---|---|---|---|
| `_key_of(ops)` | → the last operation's result | 6 | R6 recomputes every arithmetic key. |
| `check(items, path, allow_smoke, after, corpora, max_operand)` | → (rule, ok, detail) × 11 | §7.1, §7.2 | R1 layout; R2 key or rubric; R3 variants; R4 no TODO; R5 no repeats (exact or MinHash J ≥ 0.75, against probes, examples and each other); R6 twin-free and keyed; R7 one canary and a date; R8 stated expectation; R9 not smoke; R10 in the git-ignored directory; R11 no 13-gram or near-duplicate in the training data. Each rule is tested with its violation. |
| `main()` | prints; writes `items.sha256` on acceptance | §7.1 | The hash to publish. |

## `eval/label.py`

**Purpose.** Step 23's protocol in the terminal, and step 12's measurement.

| function | inputs → outputs | step | decision |
|---|---|---|---|
| `_p`, `_load_items`, `_jsonl` | paths, records | infrastructure | |
| `generate(checkpoints, tokeniser, items, runs, max_new)` | → run directories | 23 | Every checkpoint on every golden prompt, greedy, at the probe set's 48-token budget, with manifests. |
| `_rubric_outputs(items, runs)` | → (item, stage, output) | 23 | Rubric items only: the 36 rule items are marked by rule. |
| `blind_table(items, runs, private)` | → outputs under opaque ids | 23 | The map from id to checkpoint is shuffled by a secret seed and kept in `private/blind.json`, never shown while labelling. |
| `simulated_truth(item, output)` | → bool | infrastructure (smoke) | The declared rule the simulated labeller applies: at least three words and not a copy of the instruction. It is deliberately crude, and the report flags it. |
| `_flip(seed, key, p)` | → bool | infrastructure (smoke) | The simulated labeller's noise, keyed on (pass, item, checkpoint) so a smoke run is reproducible. |
| `labelling_pass(n, items, runs, simulate, force, private, noise, reader)` | → labels | 23 | Shuffled order per pass; `q` saves and resumes; pass 2 refuses to start within 24 hours unless forced, and the override is recorded. |
| `adjudicate(items, simulate, private, reader)` | → final labels | 23 | Every disagreement gets a final label, a reason and a "criterion reworded?" flag; agreements carry over unchanged. |
| `agree(items, force_stub, private)` | → κ values | 13, 23 | κ_intra between the passes and κ_judge between the judge and the final labels, with the sentence that one person's consistency is not agreement between people. |
| `selfpref(items_c, n, simulate, force_stub, out_dir, reader, seed)` | → SP | 12 | 40 explanation prompts from C's problems, answered by Sonnet 5.5 (own) and Haiku 5.5 (other). The reader labels them blind, in random order. The judge judges both orders. |
| `main()` | command line | infrastructure | `--private` and `--runs` keep the smoke path away from a real golden set. |

## `eval/arena.py`

**Purpose.** Votes to ratings, and what selection does to them.

| function | inputs → outputs | step | decision |
|---|---|---|---|
| `_solve(A, b)` | → x | infrastructure | Gaussian elimination for the small Newton systems. |
| `bradley_terry(battles, models, anchor, n_features, ridge, iters)` | → β, θ | 14 | Newton on the full likelihood with ties as half wins; the anchor is fixed at 0; a 10⁻⁴ ridge keeps an unbeaten model finite. Style features (length here) are step 11's regression inside step 14's model. Planted strengths and a planted length preference are recovered (tested). |
| `elo(beta, R0)` | → R₀ + 173.7β | 14 | 400 / ln 10. |
| `bootstrap_ratings(battles, models, B, seed)` | → 95% interval per model | 14 | Battles resampled with replacement and the model refitted each time. |
| `best_of_n_inflation(N)` | → m_N | 15 | ∫ z N φ Φ^{N−1} by the trapezoid rule on [−8, 8]: 0.846, 1.539, 1.998, 2.249 (tested). |
| `simulate_best_of_n(N, sigma, reps, seed)` | → mean maximum | 15 | The same selection, drawn. |
| `mini_arena(run_dirs, items, force_stub, length_feature, B, out)` | → ratings | 14 | Every pair of checkpoints on every golden prompt where their outputs differ, judged in both orders, one battle per debiased verdict. |
| `main()` | command line | infrastructure | |

## `eval/report.py`

**Purpose.** The report, in the order the chapter requires.

| function | inputs → outputs | step | decision |
|---|---|---|---|
| `declare_family(stages, item_sets, alpha, out, redeclare, hashes)` | → `family.json` | 22 | Written from the manifests' stage names before any output is read. A different family later is refused, or with `--redeclare` recorded and printed: step 22's forking paths made visible. |
| `golden_marks(run_dir, items, final_labels)` | → stage, marks | 23, §7.1 | Rule items by their scorer; rubric items by final labels only, never by the judge. |
| `build(golden_runs, c_runs, golden_items, c_items, …)` | → report text, `report.md` | 18, 19, 21, 22, §7.3 | Accuracies with Wilson intervals and SEs clustered by probe; the declared family (golden and C distinct, Holm over all six); C's draws as a labelled secondary; MDE at this size; κ; arena; self-preference; and every flag (smoke items, simulated labels, reworded rubrics, prompts too long). |
| `main()` | command line | infrastructure | |

## `eval/traced_pass.py`

| function | inputs → outputs | step | decision |
|---|---|---|---|
| `main()` | prints | infrastructure (the traced pass) | Picks the first problem on which DPO and GRPO disagree, one of them correctly, so that every stage has something to show. |

---

## The M7 traced pass

One problem through every file. Smoke path, executed in-container (`python eval/traced_pass.py
--checkpoints runs_fw_smoke/ckpt_fit_e.pt posttrain_smoke/ckpt_{sft,dpo,grpo}.pt --tokeniser
data_fw_smoke/tokeniser.json --max-operand 10`):

```text
== 1. eval/items.py — the item record
from_generator(150, seed=12345, max_operand=10)[22] = Item(id='g12345-0022', family='arithmetic', scorer='first_integer', reference='14', cluster='7 + 7')
  prompt 'Question: What is 7 + 7?\nAnswer:'; draws of this problem among the 150: 2
prompts_only -> ('g12345-0022', 'Question: What is 7 + 7?\nAnswer:')   # the key '14' is not in what the runner receives

== 2. eval/runner.py — prompt, tokens, forward pass, greedy decode
build_prompt(prompt, exemplars=[]) == prompt: True  (k = 0 exemplars)
tokeniser.encode -> 23 ids: [81, 117, 350, 276, 58, 32, 87, 104, 261, 320, 32, 55, 32, 43, 32, 55, 63, 10, 65, 110, 434, 256, 58]
grpo-exact-kl0.04: model(ids) -> logits (1, 23, 512) (batch, positions, vocabulary); next-token top 3: ' ' 0.997, ' s' 0.001, ' n' 0.000
  base               greedy output ' 7 is alu. Exay!! pattern matter'  (identical to M4's greedy_complete: True)
  sft                greedy output ' 14<|eot|>'  (identical to M4's greedy_complete: True)
  dpo                greedy output ' 14<|eot|>'  (identical to M4's greedy_complete: True)
  grpo-exact-kl0.04  greedy output ' 12<|eot|>'  (identical to M4's greedy_complete: True)

== 3. eval/scorers.py — three marking rules on the same text
  sft                cut -> ' 14', normalise -> '14'; exact 1, first integer 1, anywhere 1
  grpo-exact-kl0.04  cut -> ' 12', normalise -> '12'; exact 0, first integer 0, anywhere 0

== 4. eval/stats.py — this item's part in each paired comparison (step 18)
  base -> sft: marks 0 -> 1, d = +1: b (only the later checkpoint right)
  sft -> dpo: marks 1 -> 1, d = +0: concordant (drops out of the test)
  dpo -> grpo-exact-kl0.04: marks 1 -> 0, d = -1: c (only the earlier right)

== 5. eval/contamination.py — could this item have leaked?
  canonical(7, '+', 7) = (7, '+', 7); split of the problem 'heldout'; commuted twin in training: False
  words ['question', 'what', 'is', '7', '7', 'answer'] -> 6 words, ngram_index n_grams = [0] (no 13-gram: step 5 cannot test it)
  token_logprobs under base: 22 values, lowest three [-15.81, -15.39, -12.69]; min_k_prob(k = 0.2) = -13.768

== 6. eval/judge.py — the DPO and GRPO answers as one pair, both orders (step 10)
  StubJudge: (DPO first) -> first = a; (GRPO first) -> second = a; debiased verdict a

== 7. eval/report.py — where it lands
  cluster '7 + 7': the first of its draws, so it is this problem's row in the 'C distinct' comparisons; every draw enters the secondary 'C draws' lines (errata E13)
```

Read it as the chapter in one problem:
- The first token is a space (probability 0.997): the template ends at `Answer:`, and M4 trained the
  answer to start with a space.
- GRPO's ` 12` is wrong by every rule, so this problem is one of the c's in DPO → GRPO.
- `7 + 7` has no distinct commuted twin (a = b).
- It is six words, invisible to the 13-gram scan.
- The judge, with the key withheld and position bias planted, still picks DPO's correct ` 14` in both
  orders: the pair differs in correctness, and step 10 found that position decides mostly where
  there is least to decide on.
