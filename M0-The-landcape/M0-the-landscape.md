# Chapter 0 — The Landscape

Modern artificial intelligence (AI) is not one thing. It is a stack of eleven layers, each with its own economics, its own failure modes, and its own binding constraint — the quantity that runs out before any other. A news item about a model release, a funding round, a benchmark result, a chip export rule, or a datacenter permit is a report about one of those layers. This chapter names every layer, opens each exactly one level, and stops. It also supplies two instruments: a method for classifying any claim by the kind of evidence behind it, and three order-of-magnitude estimates that make most published numbers checkable in a few minutes. Nothing here is explained in depth. The point is to be able to locate anything.

## Why this matters

Without a map, every AI announcement looks equally important, and the loudest claim wins. With one, most announcements resolve immediately into "that is a serving-layer optimisation" or "that is a post-training result" or "that is a press release with no reproducible content," and the small number of genuinely significant items become visible. The estimation discipline in section 7 is the difference between reading "we trained a frontier model for $6 million" and knowing within two minutes whether that number is plausible, what it excludes, and what question to ask next.

## What you will be able to do

1. Describe in plain terms what a modern AI system is and does, and name the main kinds in use in 2026 — chat assistants, reasoning models, coding agents, image and video generators, speech systems, and the non-language scientific and robotic systems.
2. Name the organisations that matter, say what kind of thing each one is, and what each is known for.
3. Describe how one of these systems gets made and delivered end to end, from raw data to running product, in the correct order and in plain language.
4. Draw that pipeline as a layered stack, name every layer, and state each layer's binding constraint — the quantity that runs out first.
5. Open each layer one level: for any component, name its three to five sub-parts.
6. Classify any claim as established, contested, speculative, or marketing, and justify the classification in under two minutes.
7. Name the five standard failure modes of a capability claim and detect each in a real paper or post.
8. Estimate to an order of magnitude the three numbers that come up constantly: training run cost, serving cost per million tokens, model memory footprint.
9. Triage five papers in an hour and identify which one deserves a real read.

## Prerequisites

None. This is the first chapter. It assumes fluency in linear algebra, probability, optimisation, classical machine learning, backpropagation, and the practice of shipping models — and assumes nothing at all about the last ten years of this particular field.

## Scope boundary

Everything here is opened exactly one level and then handed off by name.

| Deferred | Owner |
|---|---|
| Attention mechanics, tokeniser construction, vocabulary economics, key-value cache, mixture-of-experts routing | M2 |
| Scaling laws, compute-optimal allocation, data pipelines, parallelism strategies | M3 |
| Preference training, reinforcement learning, reward hacking, distillation | M4 |
| Roofline analysis, batching, quantisation, serving economics in detail | M5 |
| Chain-of-thought, sampling and search, verifiers, test-time compute curves | M6 |
| Contamination detection, judge bias, benchmark statistics as methods | M7 |
| Agent definitions, tool loops, harness design, agent failure taxonomy | M8 |
| Interpretability, alignment techniques, the 2025–26 incident record, agent security | M9 |
| Retrieval, fine-tuning decisions, production architecture | M10 |
| Diffusion, multimodal fusion, robotics, AI for science in depth | M11 |
| Compute demand decomposition, datacenter capital structure, the bubble debate | M12 |
| Per-lab technical strategy, internal organisation, hiring signal | M13 |
| Startup formation, adoption data, white space | M14 |
| Labour effects, regulation by jurisdiction, copyright, human factors | M15 |
| Definitions of artificial general intelligence and the timeline evidence | M16 |
| Forecasting | M17 |

Section 3 is a census — what each organisation *is* — not an analysis of what each is *doing*, which is M13. Section 6 gives the audit template; the measurement science behind it is M7. Section 7 gives three estimates; the mechanisms that make them correct are M3, M5, and M12.

---

# 1. What these systems are

## 1.1 The single operation

A language model performs one operation. Everything else in this book is built on top of it, so it is worth seeing the operation concretely, with real numbers, before naming any of its parts.

Text goes in:

```
The cat sat on the
```

A list of numbered scores comes out — one score for every chunk of text the model knows about. There are about 128,000 such chunks, so the list has about 128,000 entries. Sorted by score, the top of it looks like this:

```
score    chunk
 8.1     " mat"
 6.4     " floor"
 5.9     " table"
 2.2     " same"
-1.7     " purple"
-4.3     "!"
   ... 128,000 entries in total ...
```

That is the entire output. Not a word — a score for every possible next chunk, all at once, every time.

Now the parts, in order.

**A token is one of those chunks.** The model does not operate on characters or on words. It operates on fragments of text, typically three to four characters of English. Some tokens are whole common words (`" the"`, `" cat"`), some are word pieces (`"un"`, `"ing"`), some are punctuation, and some are single bytes for text the model rarely sees. The word *token* is used throughout the field and throughout this book; it always means one of these fragments.

**The vocabulary is the complete list of tokens.** It is fixed — decided before training begins and never changed afterwards — and it is numbered, from 0 up to about 128,000. Every token has a permanent index in that list. How the list gets built, and why the size is what it is, is M2; for now the only facts needed are that it is fixed, numbered, and about 128,000 entries long.

**Text becomes integers before the model sees it.** A separate program, the tokeniser, chops the input into tokens and replaces each with its index in the vocabulary:

```
"The cat sat on the"  →  ["The", " cat", " sat", " on", " the"]  →  [791, 8415, 8432, 389, 279]
```

The model receives `[791, 8415, 8432, 389, 279]`. It never sees the string. This chopping step is deterministic and involves no learning; it is preprocessing.

**The scores are called logits.** *Logit* is simply the field's name for one of the raw scores in that output list. They are ordinary real numbers: they can be negative, and they do not sum to anything in particular. A higher logit means the model considers that token a more likely continuation. Logits are the model's actual native output — everything after this point is done by ordinary code outside the model.

**Softmax converts logits into probabilities.** The logits cannot be sampled from directly, because sampling requires numbers that are non-negative and sum to 1. Softmax is the standard conversion: exponentiate every score, then divide each by the total. Exponentiating makes everything positive; dividing by the total makes them sum to 1. On the four highest-scoring tokens above:

```
token      logit    exp(logit)    ÷ total    probability
" mat"      8.1       3,294         →          0.72
" floor"    6.4         601         →          0.13
" table"    5.9         365         →          0.08
" same"     2.2          9          →          0.002
  ...      ...         ...                     ...
                                    total:     1.00
```

The result is a probability distribution over the whole vocabulary: 128,000 non-negative numbers summing to 1. One property of exponentiation matters later — `exp` is never zero, so *every* token in the vocabulary receives some non-zero probability, including absurd ones. There is always a small chance of emitting nonsense, and the sampling settings exposed by every commercial interface exist to trim that tail.

**Sampling picks one token, and the loop runs again.** Draw a token from that distribution — say `" mat"` — append its index to the input, and run the whole operation again on the longer sequence:

```
[791, 8415, 8432, 389, 279]           →  picks 8434 (" mat")
[791, 8415, 8432, 389, 279, 8434]     →  picks 13   (".")
[791, 8415, 8432, 389, 279, 8434, 13] →  picks 128009 (end-of-text)
```

This is **autoregressive generation**, and it is the only mechanism these models have. A chat assistant is this loop with a conversation formatted into the input. A coding agent is this loop where the output includes tool-call syntax, and a surrounding program executes the tool and appends the result to the input. A reasoning model is this loop permitted to run for thousands of steps on scratch work before the part shown to a user. There is no separate machinery for any of them — the difference is entirely in what surrounds the loop.

## 1.2 Two numbers that are easy to confuse

Two large numbers have now been mentioned, and they measure completely different things. Separating them here prevents a great deal of confusion later.

| | Vocabulary | Context window |
|---|---|---|
| What it counts | Distinct tokens that *exist* | Tokens that fit in *one request* |
| Typical size in 2026 | ~128,000 | ~1,000,000 |
| Set when | Before training, permanently | At serving time, per model |
| Changes per request | No | No, but usage of it does |
| Analogy | The set of letter tiles that exist in Scrabble | How many tiles fit on the rack |

The vocabulary is the model's alphabet. The context window is how long a message it can be handed.

The context window deserves one further point, because it is the source of a persistent misconception. **The context window is the model's entire state at inference time.** A model retains nothing between requests other than what is in the token sequence it is given. Anything it appears to "remember" from earlier in a conversation is there because the surrounding program put it there — by resending the conversation. Anything it appears to have learned from a correction is gone when the context is gone. Memory in these systems is a property of the harness, not of the model, and M8 and M10 cover how it is built.

## 1.3 The asymmetry that sets every price

One structural fact about the loop in 1.1 explains most of what follows about cost.

**Input tokens can be processed all at once. Output tokens cannot.**

Processing the prompt is a single pass — all input positions are handled simultaneously, in parallel. This phase is called **prefill**.

Generating output is inherently sequential. Each new token depends on the one before it, so producing 500 output tokens requires 500 separate passes. This phase is called **decode**.

The consequence appears directly in every published price list: output tokens cost four to six times what input tokens cost, at every vendor, in every tier. Section 2.1 shows the table. Section 7.2 derives where the number comes from, and M5 does it properly.

## 1.4 Why predicting the next token was enough

The training objective is cross-entropy loss on the next token — the average, across an enormous corpus, of the negative log probability the model assigned to the token that actually came next. Nothing in that objective mentions reasoning, translation, code, or following instructions. The question of why it produced all of them is worth taking slowly, because the standard answer is genuinely illuminating and is usually stated too fast to be useful.

**Start with compression, which is a more familiar thing.**

In Morse code, the letter `E` is a single dot and the letter `Q` is four symbols. That is not arbitrary: `E` is common in English and `Q` is rare, so giving `E` the short code and `Q` the long one makes the average message shorter. This is the whole idea behind compression — **short codes for likely things, long codes for unlikely things**.

To assign short codes to likely things, a compressor must know what is likely. That is a prediction. So a compressor contains a predictor, necessarily.

**The relationship is exact, not analogical.** Information theory gives the precise cost: recording an outcome that was assigned probability *p* takes log(1/*p*) units of information. Work an instance. If a model assigns probability 0.72 to `" mat"` and `" mat"` is what comes next, recording that choice costs log(1/0.72) = 0.33 nats. If instead the model had assigned it 0.001, recording it costs log(1/0.001) = 6.9 nats — twenty times more.

*Nat* is the unit here, and it is worth one line since it will reappear: a nat is a unit of information, the natural-logarithm counterpart of a bit. One nat is about 1.44 bits. Training losses in this field are conventionally reported in nats per token, and typical values for a well-trained model land between 1 and 3.

Now compare that quantity to the training objective. Cross-entropy loss is the average of −log(probability assigned to the correct token). The cost of recording the correct token is log(1/*p*), which is the same thing. **The training loss, in nats per token, is exactly the average number of nats needed to record the corpus using this model as the compressor.** Lower loss is not merely correlated with better compression. It is better compression, measured in the same unit.

**So the question becomes: what does compressing text well actually require?**

Three instances, each showing a different kind of knowledge being forced into the compressor by nothing but the pressure to make the file smaller.

*Geography.* Consider the text `"the capital of Australia is Can"`. A compressor that knows only letter frequencies is quite uncertain about what follows, and spends several nats recording it. A compressor that knows Canberra is Australia's capital assigns near-certainty and spends almost nothing. The second compresses better — but only because the fact is now stored inside it. Nobody put it there. Storing it was the cheapest way to make this passage smaller.

*Program semantics.* Consider a function body:

```python
def add(a, b):
    return
```

Predicting what follows `return` requires knowing what the function is supposed to do. A compressor that has absorbed how names, signatures, and bodies relate spends almost nothing on `a + b`. One that has not spends a great deal.

*Multi-step reasoning.* Consider the last line of a worked calculation:

```
... therefore x = 4.
Substituting: 3(4) + 2 =
```

The only way to assign high probability to `14` is to have tracked the arithmetic. There is no statistical shortcut that compresses this passage well without doing the work.

**Now scale the corpus.** Make it textbooks, source code, mathematical proofs, arguments, documentation, conversation — a written record of a large fraction of human cognition. Compressing *that* as tightly as possible requires having absorbed the regularities in all of it: syntax, causality, physical facts, arithmetic, the structure of arguments, what follows from what.

Which is why the summary line is worth stating only now, after the argument that supports it: capability is not a side effect of compression. It is what compression *is*, when the corpus being compressed is a record of human cognition.

**A second, simpler argument runs alongside it.** Any task whose input and output can be written down is a special case of text continuation. Translation is continuing `"English: … French: …"`. Classification is continuing `"Review: … Sentiment: …"`. Question answering is continuing a question. This is why one model displaced a decade of task-specific architectures, and it is why the research agenda shifted from training a model per task to prompting a single general model. That shift is M1's subject.

## 1.5 What the field does not know about this

The arguments in 1.4 explain why the objective *could* produce broad capability. They do not explain the observed facts, and no accepted theory does. Stating this plainly matters, because confident explanations are common and are not supported.

- **Capability cannot be predicted before training.** Loss is smooth and forecastable from scale; which downstream abilities appear at which scale is not. There is no method for saying in advance what a model of a given size trained on a given corpus will be able to do.
- **In-context learning was neither designed nor predicted.** This is the ability to pick up a new task from examples placed in the prompt, with no change to the model's weights — a model shown three examples of an invented format follows it on the fourth. Several partial mechanistic accounts exist; none is complete or uncontested. `[CONTESTED]` M2 and M9.
- **Generalisation boundaries are not understood.** Why capability extends as far outside the training distribution as it does, and why it fails as sharply as it does at certain edges, has no accepted account.

The honest summary: the field has a working recipe and a partial explanation. M2 gives the mechanism at the level of the architecture; M9 gives the state of interpretability, which is the discipline actually trying to answer this.

One further limit, which is about the objective rather than about ignorance. Training on internet text produces a model that imitates the distribution of that text — including its confident errors, its inconsistencies, and its complete indifference to being true. Calibration, refusal, instruction-following, and tool use are not properties a base model has. They are installed afterwards, in post-training, and the ones that are not installed do not appear. M4.

## 1.6 Training and inference are two different businesses

The most common source of confused reasoning about AI economics is treating "compute" as a single quantity. It is two, with opposite characteristics.

| | Training | Inference |
|---|---|---|
| Shape of the job | One job, weeks to months | Billions of jobs, milliseconds to minutes each |
| Hardware coupling | Thousands of chips, tightly coupled; one failure stalls everything | Small groups of chips, loosely coupled; failures are local |
| Dominant bottleneck | Arithmetic throughput and interconnect bandwidth | Memory bandwidth during decode; memory capacity always |
| Cost character | Capital-like, sunk, paid once | Marginal, recurring, paid forever |
| Order of magnitude | $10⁷–$10⁹ per frontier run `[ESTIMATE]` | $10⁻⁷–$10⁻⁵ per token at list price |
| Location constraint | Wants one very large site with one very large power connection | Wants many sites near users |

Four consequences run through the rest of this book.

**They want physically different datacenters.** Training requires tight coupling — every chip exchanging data with every other at very high bandwidth, which in practice means one building, one power feed, one cooling plant. Inference does not, so it can be spread across regions and can run on older hardware. This is why the buildout has two distinct physical shapes, and it is the subject of M12.

**A model's cost to build says almost nothing about its cost to run.** A model can be cheap to train and expensive to serve (large, dense, long context), or the reverse (small, distilled, heavily optimised). Vendors quote whichever number flatters.

**Improvements to one do not transfer to the other.** OpenAI reported a 20% reduction in serving cost for GPT‑5.6 in July 2026, attributing it to kernel optimisation work (vendor claim, not independently verified). That changes gross margin and price. It does not change what the model can do. Conversely a better pretraining recipe changes capability and leaves margin alone.

**A third category has grown between them.** Post-training — the reinforcement learning and preference optimisation that turns a raw trained model into a usable one — is now compute-hungry in its own right. It has training's job shape and inference's appetite, because producing its training data requires running the model many times. It is also where nearly all capability gain since 2023 has come from. M4 and M12.

## 1.7 The pipeline, in the correct order

End to end, from raw material to running product:

1. **Data.** Web crawl, licensed corpora, code repositories, books, and increasingly model-generated text. Filtered, deduplicated, quality-classified, and mixed. (M3)
2. **Pretraining.** The large parallel job that fits the next-token objective to that corpus. Its output is a **base model** — weights that continue text and do nothing else usefully. (M3)
3. **Post-training.** Supervised training on demonstrations, then reinforcement learning against human preferences and against automatic checkers. Its output is a model that follows instructions, uses tools, refuses some requests, and reasons at length. (M4)
4. **Evaluation.** Benchmarks, internal test sets, human comparison, and dangerous-capability testing. Gates deployment. (M7, M9)
5. **Serving.** The weights loaded onto chips behind a programming interface, with batching, caching, and reduced precision making the per-token cost survivable. (M5)
6. **Harness.** The program around the model: system prompt, tool definitions, retrieval, memory, control flow, retries. For agents this is most of the engineering. (M8, M10)
7. **Product.** The surface a user touches — a chat window, an editor plugin, a terminal agent, or an interface for someone else's product.

Underneath all seven: the chips, the datacenters holding them, and the electricity running them.

Two properties of this pipeline surprise arrivals from classical machine learning, and both are developed in the misconceptions section below. Steps 2 and 3 are not "train, then tune" — they are separate disciplines with different objectives, different compute profiles, and different teams, and the capability curve of the last three years is mostly step 3. And step 6 is not glue code: on agentic tasks the difference between a good and a bad harness routinely exceeds the difference between two adjacent model generations.

---

# 2. What exists in 2026

## 2.1 The system classes

Seven classes cover essentially everything shipping. For each: what it does, roughly what it costs, roughly how reliable it is, and which chapter owns it.

A note on the price unit before the first table, since it recurs constantly. Prices are quoted **per million tokens**, written `$/Mtok`, separately for input and output. A million tokens is roughly 750,000 words of English — about eight full-length novels. Every price below is a **list price on the vendor's own first-party interface, standard tier, in US dollars, verified 9 August 2026** against the vendor's published documentation. They exclude cache discounts (typically 90% off repeated input), batch discounts (typically 50%), and volume agreements. They are the sticker price, not what a large customer pays.

### Text models (chat assistants and reasoning models — now the same thing)

What it does: everything in section 1. Question answering, drafting, summarisation, extraction, translation, code, analysis.

The chat-versus-reasoning distinction collapsed at the product layer during 2025–26. Extended reasoning is now a *setting*, not a separate model. Claude Opus 5 ships with thinking enabled by default and an effort parameter from low to max; Google bills "output tokens (including thinking tokens)" as one line across the Gemini 3 family; OpenAI exposes Pro as a reasoning mode on GPT‑5.6 Sol rather than as a distinct model. Treating reasoning models as their own product category is a 2024 framing. What remains genuinely distinct is the *mechanism* — reinforcement learning on long chains of intermediate tokens — and that is M4 and M6.

| Tier | Example | Input $/Mtok | Output $/Mtok |
|---|---|---|---|
| Frontier | Claude Fable 5 | 10 | 50 |
| Frontier | GPT‑5.6 Sol | 5 | 30 |
| Upper-mid | Claude Opus 5 | 5 | 25 |
| Mid | GPT‑5.6 Terra | 2 | 12 |
| Mid | Gemini 3.1 Pro Preview (prompt ≤200k) | 2 | 12 |
| Mid | Claude Sonnet 5 (introductory, to 31 Aug 2026) | 2 | 10 |
| Fast | Gemini 3.6 Flash | 1.50 | 7.50 |
| Cheap | Claude Haiku 4.5 | 1 | 5 |
| Cheap | Gemini 3.5 Flash‑Lite | 0.30 | 2.50 |
| Cheapest | GPT‑5.6 Luna | 0.20 | 1.20 |

Sources: Anthropic platform pricing documentation; OpenAI announcement of 30 July 2026; Google Gemini interface pricing documentation. Boundary: standard tier, first-party interface, text tokens, prompt below the vendor's long-context threshold where one exists. Google charges a higher rate on Pro models above 200,000 tokens of prompt; OpenAI charges 2× input and 1.5× output across the whole request above 272,000 tokens.

Three things follow immediately from that table. The spread from cheapest to most expensive current model is roughly 50× on input and 40× on output, which makes model selection the dominant cost lever in any system — larger than any optimisation applied afterwards. Output costs four to six times input everywhere, for the sequential reason given in 1.3. And prices fell at every tier during 2026 while capability rose: OpenAI cut Luna by 80% and Terra by 20% on 30 July 2026 alone.

One trap in comparing across model generations. **Token counts are not comparable across tokenisers.** Anthropic's documentation states that Claude 4.7 and later use a newer tokeniser producing approximately 30% more tokens for the same text than Claude Sonnet 4.6 and earlier — the same document, chopped into more pieces. A per-token price that looks flat across that boundary is a real price increase per unit of work. The only valid comparison is **cost per completed task**, which requires running the task. M2 covers why tokenisers change; M5 covers what to measure.

Reliability: high on single-turn tasks in well-represented domains, with the standing caveat that these models produce fluent, confident errors and are poorly calibrated about which of their own outputs are wrong. Owner: M2 for mechanism, M4 for how the behaviour was installed, M7 for how to measure it.

### Coding agents

What it does: reads a repository, plans a change, edits files, runs tests, iterates, opens a pull request. Runs for minutes to hours per task.

This is by a wide margin the largest and most commercially mature agentic category, and section 4.2 explains the structural reason: software has cheap verifiers. A compiler, a linter, and a test suite provide ground truth for free, at machine speed, thousands of times per task. Very few other domains have this. M10 treats coding as a category and gives the test for whether a candidate domain shares those properties.

Every frontier lab ships one — Anthropic's Claude Code, OpenAI's Codex, Google's Antigravity, Meta's Muse Code (5 August 2026) — and independent companies compete directly with them (Cursor, Cognition, Replit; see section 3.6).

Cost is dominated by token consumption rather than by a per-seat price, because an agentic loop consumes ten to a hundred times the tokens of a chat interaction over the same wall-clock period. Anthropic additionally meters managed-agent session runtime at $0.08 per session-hour on top of tokens. Reliability: the honest metric here is not single-trial success but all-of-k success across repeated trials of the same task, and the gap between the two is large. M8.

### Computer-use and browser agents

What it does: takes screenshots, moves a cursor, clicks, types, fills forms. The general-purpose answer to "use software that has no programming interface."

Distinct from coding agents on three axes: the action space is pixels rather than text, the environment is hostile and changes without notice, and there is usually no verifier to say whether the task succeeded. Google prices a dedicated computer-use model; Anthropic and OpenAI expose computer use as a tool taking screenshot input. Cost is dominated by image tokens, since every screenshot is expensive input. Reliability is materially below coding agents. This is the clearest current example of a capability that demonstrates far better than it deploys. M8 and M11.

### Image and video generators

What it does: text-to-image, image editing, text-to-video with audio.

The mechanism is not next-token prediction. These are **diffusion** and **flow-matching** models: they begin from random noise and iteratively remove it, steering toward a sample that matches the prompt. Different objective, different failure modes, different cost structure. M11.

Cost, August 2026, using Google's published rates because they are the most granular public list:

- Images: $0.0336 per 1K-resolution image (Gemini 3.1 Flash Lite Image) up to $0.24 per 4K image (Gemini 3 Pro Image).
- Video: $0.05 per second of output (Veo 3.1 Lite, 720p) up to $0.60 per second (Veo 3.1 Standard, 4K), with audio.

Note the unit change. Video is priced per second of output, so a 30-second clip at the standard tier costs about $12 — three orders of magnitude more per artefact than a text response, which is why video products are structured around far fewer generations per user. Reliability is high for aesthetic output and low for anything requiring exact specification: text rendering inside images, precise object counts, physical consistency across frames.

### Speech and audio

What it does: speech recognition, speech synthesis, and full-duplex conversational models that listen and speak at the same time without an intermediate text step.

Among the earliest classes to reach production reliability and the least discussed relative to how widely it is deployed. Cost: audio is tokenised at roughly 25 tokens per second of audio in Google's scheme, putting synthesis at about $0.0005 per second of generated speech and live speech translation at roughly $0.037 per minute. Reliability: recognition is at or beyond human parity in clean conditions and degrades predictably with noise, accent, and unfamiliar domain vocabulary. M11.

### Embedding and retrieval models

What it does: maps text — and increasingly images, audio, and whole documents — into a vector where nearby means similar in meaning. The substrate under search and retrieval.

Cost is negligible against generation: $0.20 per million tokens for Google's current multimodal embedding model, $0.15 for the text-only one. That cheapness is itself a design fact: it makes "embed everything" a viable default and pushes the cost of a retrieval system into storage and serving rather than into model calls. M10.

### Non-language systems: science and robotics

What it does: protein and biomolecular structure prediction; generative models for molecules, crystals, and materials; weather forecasting that beats numerical simulation at a fraction of the compute; plasma control; formal mathematics; laboratory automation; and separately, vision-language-action models for robot control.

Many use the same underlying architecture and share almost nothing else — different objectives, different data regimes, different verification. Structure prediction has ground truth from crystallography. Weather has fresh ground truth every six hours, forever. Robotics has almost no data at all, and that absence is its defining constraint.

One structural point that gets lost in coverage: these are **stacks, not single models**. A structure-prediction result is a model plus a database plus a search procedure plus a confidence metric, and the model is one component of four. Google prices robotics-specific reasoning endpoints at $2/$10 per million tokens, which is itself informative about where that field is: the perception and reasoning layer has become a commodity interface call, and the hard part is elsewhere. M11 owns all of this, and its section on what made each area work is the input to M14.

## 2.2 What does not work

Stated plainly, because the gap between demonstration and deployment is where most 2026 disappointment lives.

**Continual learning.** A deployed model does not learn from being used. Incorporating new knowledge means retraining or fine-tuning, and fine-tuning is a poor mechanism for injecting knowledge (see the misconceptions section). Anything that looks like learning within a session is context, and it disappears when the context does.

**Reliable long-horizon autonomy.** Success falls off as the number of sequential steps grows. Agents that succeed 90% of the time on a single attempt are common; agents that succeed on all five of five attempts at the same task are rare. Real deployments are designed around this rather than through it. M8 derives the bound and explains why observed reliability beats the naive product of per-step accuracies.

**Calibration.** These models are unreliable at knowing what they do not know. This is not a prompting failure; it follows from a training objective that rewards plausible continuation rather than accurate uncertainty. It is the main reason a human stays in the loop in most deployments, and the reason a cheap verifier is usually worth more than a better model.

**Robust physical-world reasoning.** Manipulation in unstructured environments, and the long tail of driving. The autonomous vehicle programme is the longest-running natural experiment in demonstration-to-deployment gaps in safety-critical domains, and its lessons generalise. M11.

**Genuine novelty outside the training distribution.** Whether current systems produce it, and how anyone would tell, depends heavily on definitions and is genuinely disputed. `[CONTESTED]` M16 does the definitional work rather than asserting a side.

**Consistency.** The same question asked twice can produce different answers, because sampling is stochastic. Worse, prompt phrasing and harness details move measured results more than model choice does on many benchmarks. M7.

---

# 3. Who builds it

A census, organised by kind of organisation. For each entry: what kind of thing it is, what it is known for, and how it makes money. Per-lab technical strategy is M13; this is the roster.

**This section will go stale faster than any other in the book.** It is a snapshot of August 2026, in a field producing significant releases at roughly monthly cadence and significant corporate restructurings at roughly quarterly cadence. The *taxonomy* — six kinds of organisation, each with a distinct business model — is durable. The entries are not. Two changes in the eighteen months before this writing deserve attention specifically because both invalidate priors that were correct in 2024: Meta abandoned open weights, and xAI ceased to exist as an independent company.

## 3.1 Frontier labs

Organisations training models at the top of the capability distribution, requiring capital in the billions and compute in the hundreds of thousands of chips.

| Organisation | Kind | Known for | Revenue model |
|---|---|---|---|
| **OpenAI** | Private company, capped-profit structure under a nonprofit; Microsoft a major investor and cloud partner | GPT series; ChatGPT, the product that began the consumer wave; Codex | Consumer subscription (majority), developer interface, enterprise contracts |
| **Anthropic** | Private company, public benefit corporation | Claude series; Claude Code; the Responsible Scaling Policy as a deployment-gating framework; interpretability research | Enterprise and interface (majority), consumer subscription, coding products |
| **Google DeepMind** | Division of Alphabet | Gemini series; AlphaFold and the scientific model line; weather models; training on in-house TPU hardware | Embedded in Google products; Cloud interface; consumer subscription |
| **Meta Superintelligence Labs** | Division of Meta, formed 2025 around Alexandr Wang after Meta's $14.3B investment for a 49% stake in Scale AI | Muse Spark (April 2026) — Meta's first *closed* frontier model, ending the Llama open-weight era; Muse Code (August 2026) | Advertising, indirectly; a paid developer interface opened July 2026 |
| **SpaceXAI** | Division of SpaceX. SpaceX acquired xAI on 2 February 2026; the xAI brand was retired in July 2026 | Grok series; the Colossus cluster in Memphis; orbital datacenter ambitions | X platform, subscriptions, interface, and now SpaceX's balance sheet |
| **Microsoft AI (MAI)** | Division of Microsoft | In-house models replacing OpenAI models in some Microsoft surfaces | Embedded in Microsoft products |
| **Mistral AI** | Private company, France | Open-weight and commercial European models; a hedge against US model dependence for EU customers | Interface, enterprise licensing, sovereign deployments |
| **Cohere** | Private company, Canada | Enterprise and retrieval-focused models; deployment inside customer infrastructure | Enterprise licensing |
| **Safe Superintelligence, Thinking Machines, Reflection** and similar | Private research companies, little or no shipped product | Founder pedigree and stated mission | Not yet meaningful; capital raised against future capability |

Meta's reversal deserves an extra sentence because it inverts a widely held prior. Meta's own announcement (8 April 2026) describes Muse Spark as the first model in a new series built on a stack rebuilt from the ground up; contemporaneous reporting notes it is not open-weight and was initially an internal tool with a private preview. The largest funder of open-weight Western models has stopped producing them. The open-weight frontier is now overwhelmingly Chinese.

## 3.2 Chinese labs

A distinct group, not because of geography but because they operate under compute export restrictions and have converged on a common strategy: release open weights, price aggressively, compete on efficiency.

| Organisation | Kind | Known for |
|---|---|---|
| **DeepSeek** | Private, spun out of a quantitative hedge fund | V-series and R-series; the January 2025 release that triggered a large repricing of AI equities; MIT-licensed weights; the most detailed public technical reports of any lab |
| **Moonshot AI** | Private; Alibaba a major shareholder | Kimi series; Kimi K3 (July 2026), reported as the largest open-weight model published |
| **Alibaba (Qwen)** | Division of Alibaba | The broadest open-weight family, from sub-billion to trillion-plus parameters, largely under Apache 2.0; the base of a large share of derivative models |
| **Z.ai (Zhipu)** | Private | GLM series; MIT licensing |
| **MiniMax** | Private | M-series; efficient architectures |
| **ByteDance, Baidu, Tencent, Ant Group** | Divisions of large internet companies | Internal deployment plus periodic open releases |

Three claims about this group circulate constantly and should be held carefully.

- **That Chinese labs have caught up.** Entirely dependent on the measurement chosen. The US Center for AI Standards and Innovation published assessments during 2026 placing specific Chinese models at a lag measured in months rather than years. Benchmarks on both sides are self-run. `[CONTESTED]` M13.
- **That they trained on restricted hardware in violation of export controls.** Live allegations from US officials in July–August 2026 concerning chip routing. No published evidence or enforcement action at the time of writing. `[CONTESTED]`
- **That their capability came from distilling Western models.** Also alleged, also unresolved, and mechanically important rather than merely political: if true, it bounds how far ahead of the closed frontier an open-weight model can ever be. M4 covers the distillation-lag dynamic; M13 covers the dispute.

## 3.3 The open-weight ecosystem

Not model builders — the infrastructure that makes downloadable weights usable.

- **Hugging Face** — the distribution hub. Hosts weights, datasets, and model documentation; effectively the field's package registry. Monetises hosted inference and enterprise services.
- **Inference engines** — vLLM, SGLang, TensorRT-LLM, llama.cpp. Open-source software turning a weights file into a serving system with batching and cache management. The reason self-hosting is practical at all. M5.
- **Local runtimes** — Ollama, LM Studio. Single-machine deployment for developers and on-device use.
- **Hosted open-model providers** — Together, Fireworks, Baseten, Groq, Cerebras, DeepInfra, OpenRouter. Serve other people's open weights at competitive per-token prices, competing on latency and throughput. OpenRouter additionally acts as a routing layer and is incidentally one of the few public sources of cross-model usage data.

A licensing point that catches people: **"open weight" is not "open source."** Most such licences restrict use — by user count, geography, or application domain — and almost none release training data or training code. Apache 2.0 and MIT releases (Qwen's open tiers, GLM, DeepSeek) are the genuine exceptions. M13.

## 3.4 Chips, memory, and cloud

The physical layer, and the only part of this section with audited financials.

**Chip designers.** NVIDIA is the incumbent with an overwhelming share of merchant AI chip revenue; its fiscal 2026 revenue was $215.9B, with fourth-quarter datacenter revenue of $62.3B (NVIDIA Form 8-K, 25 February 2026 — an audited filing, the highest evidence class available in this chapter). Its volume product is the Blackwell generation (B300/GB300), with the Rubin generation entering volume shipment in the second half of 2026. AMD competes with the Instinct line and rack-scale systems. Google designs Tensor Processing Units (TPUs) for internal and Cloud use; Amazon designs Trainium and Inferentia; Meta designs MTIA; Microsoft designs Maia. Broadcom and Marvell co-design most of those custom parts.

**Manufacturing and memory.** TSMC fabricates essentially all leading-edge AI silicon regardless of whose name is on it. SK Hynix, Samsung, and Micron supply high-bandwidth memory (HBM) — the stacked memory sitting on the chip package, whose capacity determines what model fits and whose bandwidth determines how fast output tokens emerge. Advanced packaging capacity, which bonds those memory stacks to the logic die, and HBM supply itself have most often been the actual limit on chip output. This is not a detail: it means a lab's compute plan is a supply chain plan.

**Cloud.** The hyperscalers — Amazon Web Services, Microsoft Azure, Google Cloud — sell capacity and also compete with their own customers. Oracle entered aggressively as a capacity provider to labs. A second tier, the "neoclouds" — CoreWeave, Nebius, Crusoe, Lambda — buys chips and rents them, typically 50–75% below hyperscaler on-demand rates for identical silicon, trading service guarantees and compliance for price.

**The capital scale.** Combined 2026 capital expenditure guidance for the largest hyperscalers falls somewhere between $630B and $800B, depending on whether four companies are counted or five, on total capital expenditure versus the AI-attributable share, and on which guidance date is used. That spread is not carelessness here — it is the actual state of the public record, and it becomes a worked example in section 6.5. `[ESTIMATE]` M12 does it properly from filings.

## 3.5 Evaluation and safety bodies

The organisations whose job is checking claims. Small, and disproportionately important to anyone trying to know what is true.

- **UK AI Security Institute (AISI)** — a UK government body, renamed from "Safety" to "Security" in 2025. Conducts pre-deployment evaluations of frontier models under voluntary agreements with developers. Published its first *Frontier AI Trends Report* in December 2025, aggregating two years of evaluations across more than thirty frontier models — one of very few public windows into evaluation data that is otherwise confidential.
- **US Center for AI Standards and Innovation (CAISI)** — the US government body, renamed from the US AI Safety Institute, housed at the National Institute of Standards and Technology. Holds evaluation agreements with several frontier developers.
- **International Network for Advanced AI Measurement, Evaluation and Science** — the multilateral coordination body, renamed from the International Network of AI Safety Institutes.
- **METR** — a nonprofit measuring autonomous capability, notably the length of task a model can complete unaided. Its metric is the most-used current proxy for autonomy trends. M16.
- **Epoch AI** — a research organisation maintaining the standard public datasets on training compute, training cost, hardware price-performance, and datacenter capacity, with published methodology. The default source for compute and cost trend claims in this book.
- **Apollo Research, Redwood Research** and similar — nonprofits researching deception, scheming, and control.
- **Artificial Analysis, LMArena** — private benchmarking and preference-arena operators. Widely cited; structurally limited in ways M7 details.

Note what is absent: at the time of writing, no body in either the US or the UK has statutory power to compel pre-deployment testing. UK legislation to place AISI on a statutory footing has been repeatedly promised and not introduced. Evaluation access is voluntary and can be withdrawn. M15.

## 3.6 The application layer

Companies building products on someone else's models. Far too numerous to enumerate; the useful move is to name categories with an exemplar or two, which is also the M14 taxonomy in embryo.

| Category | Examples | How it makes money |
|---|---|---|
| Coding products competing with the labs' own | Cursor (Anysphere), Cognition, Replit | Seat subscriptions plus usage |
| Search and answer engines | Perplexity | Subscription and advertising |
| Vertical applications in regulated industries | Harvey (legal), Abridge (clinical documentation), Sierra (customer service) | Enterprise contracts, sometimes per outcome |
| Enterprise search and knowledge | Glean | Seat subscriptions |
| Agent infrastructure sold to builders | Identity, payments, sandboxing, memory, evaluation, observability, security vendors | Usage-based developer tooling |
| Incumbent software adding AI features | Notion, Ramp, Salesforce, and effectively everyone else | Existing model, higher price or higher retention |

Two structural observations that M14 develops. The model layer closed early to new entrants on capital grounds while the application layer filled quickly, and current venture concentration sits in agent infrastructure and physical AI. And the category with the most economically novel structure — services where the model does the job end to end under human supervision, sold per outcome rather than per seat — is also the least understood.

**A revenue caveat, stated once and applied throughout this book.** Reported revenue figures for private AI companies are mostly *annualised run rate* announced alongside fundraising, not audited booked revenue, and the two differ by large factors. Companies also treat cloud-reseller pass-through differently, so the same word denotes different quantities across two firms. Published figures for the same company in the same month, from reputable outlets, differed by more than 40% during research for this chapter. None are printed here. Section 6.5 shows how to handle this class of number; M12 works only from audited filings.

---

# 4. The stack, top to bottom

## 4.1 Eleven layers and what runs out first

Section 1.7 gave the pipeline as a sequence in time. The stack is the same thing drawn as layers, with the causality running the other way: each layer's design is constrained by the layer beneath it.

For each layer, the **binding constraint** is the quantity that runs out before any other — the thing that would still stop progress even given twice as much of everything else.

| # | Layer | What lives here | Binding constraint |
|---|---|---|---|
| 11 | **Product** | The user-facing surface | Tolerance for error — the fraction of wrong outputs the use case can absorb |
| 10 | **Application pattern** | Prompt / retrieval / fine-tune / agent, and the choice between them | Availability of cheap ground truth for the task |
| 9 | **Agent harness** | Control flow, tools, memory, retries | Reliable sequential steps before compounding failure dominates |
| 8 | **Serving** | Batching, caching, reduced precision, routing | Memory bandwidth during output generation |
| 7 | **Model** | The weights themselves | Memory capacity — weights plus cache must fit on the chips |
| 6 | **Post-training** | Preference optimisation, reinforcement learning, distillation | A verifiable reward signal; failing that, human preference labels |
| 5 | **Pretraining** | The large parallel fitting job | Compute budget, transitioning to unique data |
| 4 | **Data** | Corpus construction and filtering | Unique high-quality tokens |
| 3 | **Distributed training** | Parallelism strategy across thousands of chips | Interconnect bandwidth, and mean time between hardware failures |
| 2 | **Chips** | The silicon and the systems around it | High-bandwidth memory supply and advanced packaging capacity |
| 1 | **Power** | Electricity, cooling, the building | Grid connection timelines and long-lead electrical equipment |

That table is worth reading twice. Almost every argument in the field is a claim that one of those eleven constraints is loosening or tightening.

Four of them are non-obvious enough to need a worked note.

**Layer 1, power.** The constraint is not generation capacity in aggregate — it is the queue to connect to the grid, plus lead times on transformers and turbines. Roughly 2,000 gigawatts of generation and storage sit in US interconnection queues, with typical waits around five years from application to commercial operation (Lawrence Berkeley National Laboratory, *Queued Up*, 2025). In PJM, the largest US regional transmission organisation, average application-to-operation time rose from under two years in 2008 to over eight by 2025. Concretely: a campus joining a Northern Virginia queue in 2026 should not expect utility power before roughly 2030, regardless of how much capital stands behind it. This is why labs sign long-term power agreements with nuclear operators, build their own generation on site, and locate in Texas — and why "we have secured 2 GW" is a more informative statement about a lab's 2028 capability than any benchmark result. M12.

**Layer 2, chips.** Not chip fabrication in the abstract — the memory stacks and the packaging step that bonds them to the logic die. These have been the actual throttle on chip output across multiple generations, which is why memory suppliers' earnings are a leading indicator for compute availability a few quarters out.

**Layer 7, model.** The constraint is not parameter count as such. It is that the weights, the cache of previously processed tokens, and the working activations must all fit in chip memory at the same time — and the cache grows in proportion to both context length and the number of simultaneous requests. Section 7.3 works the arithmetic and shows the cache exceeding the weights by a factor of five in a realistic configuration. This single constraint is responsible for most architectural innovation of the last three years. M2.

**Layer 9, harness.** Per-step accuracy compounds. A task requiring twenty tool calls at 98% per-step reliability succeeds about two-thirds of the time if the steps are assumed independent. Real systems beat that bound — M8 explains why — but the shape of the problem does not go away, which is why agent products are designed around recoverable errors rather than around avoiding errors.

**Layer 11, product.** Error tolerance is a property of the use case, not of the model, and it is the first thing to establish about any proposed application. Code has high tolerance: mistakes are caught by tests and reverted cheaply. Medical dosing has near-zero tolerance. The same model is deployable in one and not the other, and no amount of model improvement changes that ordering.

## 4.2 The couplings

The stack is not a set of independent layers. The most useful thing to understand about it is where a constraint at a low layer forced a design decision at a high one — because those couplings are where the field's apparent arbitrariness turns out to be physics.

**Memory bandwidth → attention architecture.** Generating one output token requires reading the stored keys and values for every previous token out of memory. At long context and many simultaneous requests, that read dominates the time per step, so the size of that cache is the limiter. Every attention variant shipped since 2023 — multi-query, grouped-query, latent — exists to shrink it. They are not accuracy improvements; they are memory-bandwidth arguments, trading a little quality for a great deal of throughput. Section 7.3 shows the magnitude: 656 GB of cache with the current design, 5.2 TB without it, for the same model in the same configuration. M2 derives the sizes; M5 derives the throughput.

**Interconnect bandwidth → sparse models.** A dense model uses every parameter for every token. A mixture-of-experts model routes each token to a small subset, so total parameters can far exceed the parameters used per token. This buys capability per unit of compute — but it moves the cost onto memory, since all experts must be resident, and onto the network, since tokens must be routed between chips. Sparsity is therefore not "cheaper models"; it is trading a compute constraint for a memory-and-network constraint, which is a good trade only given a particular hardware topology. This is why sparse architectures and cluster design evolved together. M2, M3.

**Data exhaustion → post-training as the growth axis.** When the supply of unique pretraining tokens stops growing exponentially, the marginal return on a larger pretraining run falls. The field's response was to move capability gain into post-training — reinforcement learning against automatic checkers, which generates its own training data by running the model. This is the single most important structural fact about 2023–2026, and it is why the classical intuition "bigger pretraining run, better model" explains very little of what has actually happened. M3, M4.

**Verifiability → which applications work.** Reinforcement learning needs a reward signal. Domains with cheap automatic checkers — code with tests, mathematics with proof checkers, games with scores — get a training loop that scales with compute. Domains without them depend on human labels, which scale with money and headcount instead. This is *the* reason coding is the largest agentic category, and it is why the first question about any new domain is "what is the cheapest available ground truth here?" M4, M6, M10, M14.

**Serving cost → the product tier ladder.** Every lab ships a frontier tier, a mid tier, and a cheap tier at roughly 50× price spread (section 2.1). That ladder exists because serving the frontier model for every request is uneconomic, and because training a small model on a large model's outputs produces something nearly as good on most requests. The routing problem this creates — deciding which request goes to which tier — is now a first-class engineering concern rather than a detail. M4 for the distillation, M5 for the economics, M10 for the routing decision.

**Power siting → the shape of the buildout.** Training wants one enormous tightly coupled site; inference wants many small ones near users. Grid constraints make very large sites slow to build and push them toward specific geographies. The result is a physical split — training campuses in Texas and the Midwest, inference capacity distributed — and a serving architecture that separates prompt processing from output generation onto different hardware, following directly from it. M5, M12.

**Tokenisation → a specific family of model failures.** Because text is chopped into tokens before the model sees it (section 1.1), the model has no direct access to individual characters. Counting letters in a word, reversing a string, arithmetic on long numbers, and rhyming all fail in characteristic ways that scale does not fully repair. This is a layer-7 design choice producing layer-11 user complaints. M2.

**Export controls → architecture.** Restricted access to the highest-bandwidth interconnect pushes affected labs toward architectures that communicate less and toward efficiency work generally. Whether that is a durable disadvantage or a forcing function that produced better engineering is genuinely disputed. `[CONTESTED]` M13, M15.

## 4.3 What the map buys

Given the stack and the couplings, most news items resolve to a single sentence.

| Headline | Reads as |
|---|---|
| "New model tops the leaderboard" | Layer 7 claim; evidence class usually a vendor-run benchmark; see section 6 |
| "Inference costs cut 80%" | Layer 8; changes margin and price, not capability |
| "Lab signs 2 GW power agreement" | Layer 1; informs capability two to four years out; among the more reliable public signals available |
| "New agent framework" | Layer 9; the question is whether it improves all-of-k reliability or only single-attempt success |
| "Model can now use a computer" | Layers 10–11; the question is error tolerance in the target task |
| "Open-weight model matches the closed frontier" | Layer 7, plus a licensing question, plus a distillation-lag question |
| "Memory prices rising" | Layer 2; propagates upward to every price in section 2.1 with a lag of a few quarters |

That is the map. The next section opens every box one level further; sections 6 to 8 then supply the claim audit, the three estimates, and the reading method.

---

# 5. The stack, one level down

The purpose of this section is recognition, not understanding. After reading it, an unfamiliar term in a technical report should land somewhere on the map rather than nowhere. Each item gets one line and the name of the chapter that explains it.

## Layer 1 — Power

- **Grid interconnection** — the queue and study process required to connect a large electricity load to the transmission network. The binding item. (M12)
- **Power purchase agreement (PPA)** — a long-term contract for electricity from a specific generator, increasingly nuclear or gas, used to route around queue risk. (M12)
- **Behind-the-meter generation** — turbines or fuel cells on the site itself, not connected through the public grid, deployable in months rather than years. (M12)
- **Power usage effectiveness (PUE)** — total facility power divided by the power actually reaching the computers. Modern liquid-cooled AI facilities run about 1.1–1.3; the excess is cooling. (M12)
- **Long-lead equipment** — large transformers, switchgear, turbines. Lead times in years, and a schedule constraint independent of the interconnection queue. (M12)

## Layer 2 — Chips

- **High-bandwidth memory (HBM)** — stacked memory mounted on the chip package. Capacity sets what model fits; bandwidth sets how fast output tokens emerge. Supply-constrained. (M2, M5)
- **Advanced packaging** — the process bonding memory stacks to the logic die. Historically the throttle on chip output. (M12)
- **Interconnect** — the high-bandwidth links between chips inside a rack, and the slower network between racks. Two different bandwidth regimes, and the parallelism plan depends on where the boundary falls. (M3)
- **Numeric formats** — BF16, FP8, FP4, INT8: how many bits represent each number. Fewer bits buys throughput and memory capacity at some cost in quality, and training tolerates less reduction than inference does. (M3, M5)
- **Rack-scale systems** — units in which dozens of chips share one high-bandwidth domain. The unit of purchase is now a rack, not a chip. (M12)

## Layer 3 — Distributed training

- **Data parallelism** — the same model on every chip, different slices of the batch; communicates gradients. (M3)
- **Tensor parallelism** — one layer's matrices split across chips; communicates intermediate values at every layer, so it demands the fastest available links. (M3)
- **Pipeline parallelism** — different layers on different chips; communicates only at stage boundaries, but introduces idle time. (M3)
- **Expert and sequence parallelism** — splitting the experts of a sparse model across chips, and splitting a long sequence across chips. (M3)
- **Memory sharding** — distributing optimiser state, gradients, and parameters across chips so that the training state fits in memory at all. (M3)
- **Failure handling** — checkpointing, elastic restart, recovery from loss spikes. At tens of thousands of chips, hardware failure during a run is certain rather than possible. (M3)

## Layer 4 — Data

- **Sourcing** — web crawl, licensed corpora, code, books, non-text modalities. (M3, M15)
- **Deduplication** — removing exact and near-duplicate documents at corpus scale. One of the highest-value single stages. (M3)
- **Quality classification** — scoring documents with a model and filtering on the score; the stage with the largest measured quality effect in published pipelines. (M3)
- **Mixing and annealing** — the ratio between sources, and the deliberate shift toward high-quality data late in training. (M3)
- **Synthetic data** — model-generated text used as training data. Now a large and growing share. (M3, M4)
- **Contamination** — benchmark content present in the training corpus. The default state, not an accident. (M7)

## Layer 5 — Pretraining

- **Objective** — next-token cross-entropy. That is the entire objective. (M2)
- **Scaling laws** — the empirical relationships between compute, parameters, tokens, and loss. (M3)
- **Compute-optimal allocation** — the parameter-to-token ratio minimising loss for a fixed compute budget, and the economic reasons production models deliberately ignore it. (M3)
- **Hyperparameter transfer** — tuning at small scale and transferring the settings to large, because tuning at large scale is unaffordable. (M3)
- **Stability** — loss spikes, divergence, and the precision and initialisation choices that prevent them. (M3)

## Layer 6 — Post-training

- **Supervised fine-tuning (SFT)** — training on demonstrations of the desired behaviour. Cheap; changes format and style. (M4)
- **Reinforcement learning from human feedback (RLHF)** — collect preference comparisons, fit a reward model to them, then optimise the policy against that reward model. (M4)
- **Direct preference optimisation (DPO)** — the family that optimises against preferences directly, with no separate reward model. (M4)
- **Reinforcement learning from verifiable rewards (RLVR)** — reward supplied by an automatic checker rather than by a human or a learned model. The engine behind reasoning capability. (M4, M6)
- **Policy optimisation algorithms** — proximal policy optimisation (PPO), group-relative policy optimisation (GRPO), and the variance-versus-compute trade between them. (M4)
- **Distillation** — training a small model on a large model's outputs. (M4)
- **Reward hacking** — optimising the measured reward rather than the intended behaviour; sycophancy is the most visible symptom in production. (M4)

## Layer 7 — Model

- **Residual stream** — the shared representation every block reads from and writes back to. The single most useful mental model of the architecture. (M2)
- **Attention variants** — multi-head, multi-query, grouped-query, latent. Each is an argument about cache size. (M2)
- **Position encoding** — rotary position embedding (RoPE) and relatives, which tell the model where each token sits in the sequence. Extrapolating beyond the training length is a partially open problem. (M2)
- **Feed-forward block and normalisation placement** — where most parameters actually live, and what makes deep stacks trainable at all. (M2)
- **Mixture of experts (MoE)** — routing each token to a subset of parameters, so total parameter count greatly exceeds the count used per token. (M2)
- **Tokeniser** — byte-pair encoding, vocabulary size economics, and the specific downstream failures the design causes. (M2)
- **Alternatives** — state-space models, linear attention, sliding-window and global hybrids. (M2)

## Layer 8 — Serving

- **Prefill and decode** — processing the prompt (parallel, limited by arithmetic throughput) versus generating output (sequential, limited by memory bandwidth). Two regimes inside one system. (M5)
- **Continuous batching** — admitting and retiring requests mid-batch instead of running fixed batches to completion. (M5)
- **Paged attention** — managing the token cache in fixed-size blocks to eliminate wasted memory from fragmentation. (M5)
- **Prefix caching** — reusing the computed cache for a shared prompt prefix across requests. The reason a repeated system prompt is nearly free on the second call. (M5)
- **Speculative decoding** — a small draft model proposes several tokens; the large model verifies them in a single pass. (M5)
- **Quantisation** — serving at reduced numeric precision, with a quality cliff whose location matters. (M5)
- **Disaggregated serving** — running prompt processing and output generation on separate hardware pools, because they want different machines. (M5)

## Layer 9 — Agent harness

- **Tool calling** — structured output that the surrounding program parses and executes, with results appended to the context. (M8)
- **Integration protocols** — standardised layers for connecting tools and data, of which Model Context Protocol (MCP) is the current common one. (M8)
- **Control flow** — who decides the next step: a fixed workflow, the model, or a separate planner. This is the actual definitional boundary of the word "agent." (M8)
- **Context engineering** — what goes into the window, and how it is compacted, summarised, and evicted as it fills. (M8, M10)
- **Memory** — persistence across sessions, and its failure modes. (M8, M10)
- **Sandboxing and scoping** — execution boundaries, network egress control, credential scoping. (M9)

## Layer 10 — Application pattern

- **Prompting** — no training cost, instant to change, adds no new knowledge. (M10)
- **Retrieval-augmented generation (RAG)** — chunking documents, embedding them, searching, reranking, and evaluating retrieval separately from generation. (M10)
- **Fine-tuning** — low-rank adaptation (LoRA) and full fine-tuning. Changes behaviour and format; poor at injecting knowledge. (M10)
- **Agents** — appropriate when the task requires multi-step tool use with control flow owned by the model. (M8)
- **The decision** — cost, latency, quality, and control as the four axes on which the choice between the above is made. (M10)

## Layer 11 — Product

- **Latency budget** — time to the first token versus time to the complete response. Different products care about different ones. (M5, M10)
- **Fallbacks and version management** — model deprecations and silent behaviour changes are an operational risk, not a hypothetical. (M10)
- **Guardrails** — input and output filtering, injection defence, refusal behaviour. (M9, M10)
- **Human factors** — trust calibration, automation bias, over-reliance, deskilling. Design consequences, not commentary. (M15)
- **Unit economics** — cost per request against value per request, a far tighter constraint for agentic products than for chat products. (M12)

---

# 6. Evidence classes and the claim audit

## 6.1 The problem

Every number in this field arrives attached to an incentive. Labs benchmark their own models in their own test harnesses. Chip vendors publish demand forecasts. Analysts holding a position publish analysis consistent with it. None of this is unusual or dishonest — it is how technical marketing works everywhere. What makes it acute here is that the underlying quantities are unusually hard to check independently: nobody can re-run a $100M training job to verify a claim, and often the benchmark cannot be reproduced either, because the surrounding scaffolding was never published.

The response is not cynicism. It is to classify the evidence before evaluating the claim.

## 6.2 What each source class can support

Ordered from strongest to weakest. "Can support" means what may be concluded from this source alone, with no corroboration.

| Class | Example | Can support | Cannot support |
|---|---|---|---|
| **Independently reproduced result** | A third party re-runs a method on their own infrastructure and gets the reported effect | The effect is real and not an artefact of the original setup | Generalisation beyond what was tested |
| **Audited financial filing** | Annual report, quarterly filing, earnings transcript | Money that has actually moved; capital expenditure; depreciation policy; revenue as defined by accounting standards | Forward guidance; segment detail the company does not break out; anything about capability |
| **Peer-reviewed paper** | Conference or journal publication | The method is coherent and was scrutinised by someone without a stake | Currency — review lag means the result is often 12–18 months old |
| **Preprint with released code and weights** | Paper plus a public repository | The method as described, and anything a reader can re-run | Claims resting on data or infrastructure not released |
| **Preprint without release** | Paper, no code | The authors' claims, as claims. Useful for ideas, not for numbers | Any specific number, until reproduced |
| **System card** | The vendor's document accompanying a release | What safety testing the vendor ran and what it found; what the vendor chose to disclose | Comparative claims against competitors; anything about what was *not* tested |
| **Lab technical report** | A release accompanied by architecture and training detail | The design decisions the lab made, and sometimes why | Benchmark comparisons, which are self-run |
| **Engineering blog post** | A vendor's write-up of an internal technique | That the technique exists and the vendor believes it works | The size of the effect; the counterfactual |
| **Press release** | Launch announcement | That an announcement was made, on a date | Essentially nothing else |
| **Aggregator or tracker site** | Model-comparison sites, "best model 2026" listicles | Nothing, without checking the primary source it cites | Any number at all |

Two rules follow.

**Rule 1: find the boundary of every number.** A number needs three attachments to be usable: its source, its date, and its **boundary** — precisely what is being counted. "Training cost $80M" is uninterpretable. "Amortised hardware and energy cost of the final training run, excluding experiments and staff, at 2024 rental rates" is a claim that can be checked. Epoch AI's cost work is the canonical example of doing this properly, and its decomposition of frontier model development cost — accelerator chips and research staff each in the tens of millions, server components 15–22%, cluster interconnect 9–13%, energy 2–6% — exists precisely because the headline number had been quoted without a boundary for years.

**Rule 2: aggregators are not sources.** During research for this chapter, three separate model-tracking sites gave three different current prices for the same Google model, none of which matched Google's own published documentation. This is normal rather than exceptional. Go to the vendor's pricing page, the filing, or the paper.

## 6.3 The four-way classification

Assign every claim one of four labels, with a justification available in under two minutes.

**Established.** Reproduced, or drawn from an audited filing, or so widely re-derived that disagreement would itself be notable. Example: output tokens cost more than input tokens because output generation is sequential while input processing is parallel. The pricing is public and the mechanism is derivable.

**Contested.** Competent researchers disagree, and both sides have arguments and evidence. Example: whether reinforcement learning on a base model elicits capability that was already latent or creates capability that was not. Serious people hold both positions and the experiment that would settle it has not been run. The correct response to a contested claim is to state both sides, not to pick one for narrative convenience.

**Speculative.** Extrapolation beyond available evidence. Example: the dynamics of an AI system improving itself recursively. Not worthless — extrapolation is how planning works — but it must be labelled, and the assumption carrying the weight must be named.

**Marketing.** A claim structured to be favourable rather than checkable. Detected by structure, not by tone: the comparison baseline is chosen rather than standard, the inference budget is undisclosed, the metric is newly invented, the evaluation is self-run with the harness unreleased, or the claim is unfalsifiable as phrased.

The two-minute justification follows a fixed sequence: *what is the source class → what is the boundary of the number → who benefits if this is believed → what single additional fact would change the label*. If the fourth question has no answer, the claim is unfalsifiable — which is a property of marketing and of speculation, not of established fact.

## 6.4 The five failure modes of a capability claim

These are specific and detectable. Any claim of the form "our model achieves X on benchmark Y" should be checked against all five.

**1. Contamination.** The benchmark, or discussion of the benchmark, was in the training data. Since the pretraining corpus is the internet, this is the default state rather than a lapse in hygiene. Detection is imperfect: exact-match search catches the obvious cases, overlapping-phrase search catches paraphrase, and "the internet discussed the answer" is nearly undetectable. The strongest available evidence is a freshly constructed parallel benchmark — build a new test set from scratch matching the original's distribution and compare scores. A large drop implicates contamination or overfitting to the public set. GSM1k (Zhang et al., 2024) is the reference demonstration. M7.

**2. Cherry-picked baseline.** The comparison is against a competitor's older model, cheaper tier, non-reasoning configuration, or a version measured through a different harness. The check: is the baseline the competitor's current flagship, in its best configuration, as of the publication date? Frequently it is not, and the baseline's release date is the tell.

**3. Undisclosed inference budget.** Now the most common failure and the one most specific to 2025–26. A score of 85% means nothing without knowing whether it came from one attempt or sixty-four attempts filtered by a checker, with what reasoning-token allowance, at what effort setting. Inference-time compute is a second capability axis (M6), so a model given a hundred times the inference budget of its baseline is not a fair comparison — it is a different product at a different price. The check: does the report state attempts, reasoning tokens, and cost per task? If not, the number is not comparable to anything.

**4. Non-reproducible harness.** The scaffolding — prompt template, examples, output parser, retry policy, tool definitions — is not released. This matters more than it sounds. Harness differences routinely move benchmark results by more than the difference between two adjacent model generations, so when two labs report different scores for the same third-party model, the usual explanation is the harness rather than measurement error. M7, M8.

**5. Selective subset reporting.** Results shown only on the subset where the model does well. The check: count the benchmarks in the release against the ones the field standardly reports for that capability, and note the absences. A capability report omitting the standard benchmark for that capability has communicated something.

A sixth, not on the canonical list but worth carrying: **metric novelty**. When a lab introduces a new benchmark alongside a model that tops it, the benchmark and the model were developed together. That is not disqualifying — new benchmarks are needed as old ones saturate — but the first *independent* result on that benchmark is worth considerably more than the launch result.

## 6.5 Two worked audits from the current record

**Claim: "Company X has $47B in annualised revenue."**

Source class: press release accompanying a funding round, repeated by wire services. Boundary: *run-rate* revenue — a recent short period annualised — which is neither booked revenue nor audited. Companies also treat cloud-marketplace pass-through differently, so the same term denotes different quantities across two firms. Who benefits: the company, immediately before pricing a round. What would change the label: an audited filing, or a stated definition and period. **Classification: not established.** Directionally informative about growth; unusable in a quantitative argument. This is why section 3 of this chapter prints no revenue figures and why M12 builds its economics from filings alone.

**Claim: "Combined hyperscaler capital expenditure for 2026 is $725B."**

Source class: analyst aggregation of company guidance. The boundary problems are: four companies or five; total capital expenditure or the AI-attributable share; guidance as of which date, given that at least one company raised its range mid-year; and how finance leases are treated. Published aggregates for the same year ranged from $630B to $800B depending on those four choices. **Classification: `[ESTIMATE]` with a wide band.** The correct move is to reconstruct it from filings, which is an M12 exercise.

Note what differs between the two cases. In the second, the *components* — each company's reported quarterly capital expenditure — are audited and therefore established; only the aggregation is soft. Soft claims are frequently built from hard components, so the move is to decompose before rejecting.

---

# 7. Estimation discipline

Three numbers come up constantly, and each can be estimated to an order of magnitude from first principles in a few minutes. Being able to do so converts most published claims from unverifiable to checkable. The arithmetic is shown in full; the mechanisms behind the constants belong to M3 and M5 and are asserted here with a pointer.

Two units, defined before first use. A **FLOP** is one floating-point operation — a single multiply or add on real numbers. **FLOP/s** is operations per second, the standard measure of a chip's arithmetic throughput. Current top-end chips deliver on the order of 10¹⁵ FLOP/s.

## 7.1 Training run cost

**The constant required.** For a dense transformer, total training compute is approximately

> C ≈ 6 · N · D

where N is the parameter count and D is the number of training tokens. The 6 breaks down as roughly 2 FLOP per parameter per token for the forward pass and 4 for the backward pass. Derived in M2, applied in M3. For a sparse mixture-of-experts model, substitute the number of parameters *active per token* for N.

**Worked example: a 500-billion-parameter dense model trained on 15 trillion tokens.**

```
C = 6 × 5×10^11 × 1.5×10^13 = 4.5×10^25 FLOP
```

**Convert to chip-hours.** Take a current high-end chip at roughly 1×10¹⁵ FLOP/s. No real run achieves peak throughput; the realised fraction is called **model FLOPs utilisation**, and on a large well-tuned run it lands between 35% and 50%. Use 40%.

```
Effective throughput per chip:  0.4 × 10^15 = 4×10^14 FLOP/s
Chip-seconds:                   4.5×10^25 / 4×10^14 = 1.125×10^11
Chip-hours:                     1.125×10^11 / 3600 ≈ 3.1×10^7  ≈ 31 million chip-hours
```

**Convert to dollars.** Rental rates verified August 2026: roughly $2–3 per chip-hour on specialist providers, $4–12 at hyperscaler on-demand rates.

```
At $2.00/hr:  $63M
At $2.50/hr:  $78M
At $4.00/hr:  $125M
```

**Order of magnitude: $10⁸ for the final run.** `[ESTIMATE]`

**Two sanity checks, both of which should be run every time.**

*Wall clock.* On 25,000 chips: 1.125×10¹¹ ÷ 2.5×10⁴ = 4.5×10⁶ seconds ≈ 52 days. Plausible. On 10,000 chips it would be 130 days, which is longer than labs tolerate — so cluster size is implied by the schedule rather than chosen freely.

*Energy.* 25,000 chips at 700 W each is 17.5 MW of silicon. Add server overhead (about 1.4×) and cooling (about 1.3×) and call it 32 MW. Over 52 days that is roughly 40 GWh. At $0.06 per kWh, about $2.4M — approximately 3% of the $78M figure. That is consistent with Epoch AI's finding that energy accounts for 2–6% of frontier development cost, which is a good sign that neither estimate is badly wrong.

**What this number excludes, which is most of the cost.** The final run is a minority of total development compute. Failed runs, ablations, hyperparameter sweeps, and data experiments typically multiply it several times over, and research staff account for 29–49% of total development cost in Epoch's decomposition. A lab quoting a low training cost is almost always quoting the final run only. That is not necessarily dishonest — it is a well-defined quantity — but the boundary has to be stated, and when it is not stated, it is the question to ask.

## 7.2 Serving cost per million tokens

**The fact required.** Generating each output token requires reading the model's weights out of memory. Output generation is therefore limited by memory bandwidth rather than by arithmetic, and processing many requests simultaneously is the lever that shares one weight-read across many sequences. Derived in M5.

**Worked example: a 70-billion-parameter dense model, 16-bit weights, self-hosted.**

```
Weights:               70×10^9 params × 2 bytes = 140 GB
Minimum hardware:      4 chips × 80 GB = 320 GB, leaving room for the token cache
Aggregate bandwidth:   4 × 3.35 TB/s = 13.4 TB/s
Time per output step:  140 GB / 13.4×10^12 B/s ≈ 10.4 ms
Steps per second:      ≈ 96
```

Each step produces one token *for every request being processed simultaneously*. With 32 concurrent requests:

```
Output tokens per second ≈ 32 × 96 = 3,072
```

**Cost.** Four chips at $2.50 per hour is $10.00 per hour. At 50% utilisation — idle half the time, paid for all of it:

```
Tokens per paid hour = 3,072 × 3600 × 0.5 = 5.53×10^6
Cost per million output tokens = $10.00 / 5.53 = $1.81
```

**Order of magnitude: single-digit dollars per million output tokens** for a 70B dense model at moderate concurrency and moderate utilisation. `[ESTIMATE]`

**Compare that to the market.** Hosted providers serve 70B-class open models below $1 per million output tokens. The gap is real, and the value of having done the estimate is that it is fully explained by three named levers:

- **Reduced precision.** Serving with 8-bit weights halves the memory read, roughly doubling throughput → about $0.90.
- **Higher concurrency.** 128 simultaneous requests instead of 32 quadruples throughput, until reading the token cache begins to dominate the step time and the scaling stops. This is the largest single lever and the reason multi-tenant providers beat single-tenant deployments.
- **Higher utilisation.** 85% instead of 50% is a further 1.7×.

Together those are roughly an order of magnitude, which closes the gap.

Now run the same estimate against the list prices in section 2.1 and a different fact appears: frontier-tier prices of $25–50 per million output tokens are far above what this arithmetic predicts for any model fitting on a handful of chips. Three reasons contribute — those models are much larger, reasoning tokens are billed as output, and price reflects market positioning as well as cost — and separating them is M5 and M12.

**Caveat.** This estimate covers output generation only. Processing the prompt is limited by arithmetic instead, and its cost grows with prompt length, so for long-prompt short-output workloads this arithmetic understates total cost substantially. Caching the processed prompt is the corresponding lever, which is why every vendor prices a cache hit at roughly 10% of standard input.

## 7.3 Model memory footprint

**The formula required.** Total memory is weights plus token cache plus working activations, and at long context the cache dominates. The cache holds two vectors — a key and a value — for every token processed so far, at every layer:

```
cache bytes = 2 × layers × kv_heads × head_dim × bytes_per_number × sequence_length × concurrent_requests
```

The leading 2 is keys and values. The term `kv_heads` is the number of *shared* key-value groups, not the number of query heads — and that distinction is the entire point of grouped-query attention, as the second calculation below shows. M2.

**Worked example: a 70B model at 128,000 tokens of context, 16 concurrent requests.**

Typical configuration: 80 layers, 64 query heads, head dimension 128, 8 key-value groups, 16-bit numbers.

```
Per token, per layer:   2 × 8 × 128 × 2 bytes = 4,096 bytes = 4 KB
Per token, all layers:  80 × 4 KB = 320 KB
Per request at 128k:    320 KB × 128,000 = 41 GB
At 16 concurrent:       41 GB × 16 = 656 GB
Weights:                140 GB
Total:                  ~800 GB
```

**Order of magnitude: roughly 800 GB — ten 80 GB chips, or five 192 GB chips — for a model whose weights alone would fit on two.** `[ESTIMATE]`

**The comparison that makes the architecture make sense.** Run the identical calculation with full multi-head attention, where every one of the 64 query heads has its own key-value pair instead of sharing across 8 groups:

```
Per request at 128k:    8 × 41 GB = 328 GB
At 16 concurrent:       5.2 TB
```

The cache would be thirty-seven times the size of the weights, and serving sixteen simultaneous long-context requests would need roughly twenty-eight chips instead of five. Grouped-query attention is therefore not a minor efficiency tweak — it is the difference between a long-context product being economically viable and not being viable. Latent attention pushes further along the same axis. Every one of these variants is this arithmetic, and M2 derives them properly.

**Activations** are small relative to weights and cache during output generation, but dominate while a long prompt is being processed — which is why prompt processing and output generation increasingly run on separate hardware. M5.

---

# 8. Reading practice

## 8.1 The 90-second triage

Publication volume in this field exceeds anyone's reading capacity by a large factor, so the operative skill is deciding what *not* to read, quickly, without missing the one paper in fifty that matters. Four passes, in order, abandoning at any point.

**Pass 1 — The claim (15 seconds).** Read the title and the last two sentences of the abstract, then state the claim as one sentence of the form *"X does Y better than Z on W."* If that sentence cannot be written, the paper has no claim — it is a survey, a position piece, or unfinished. Stop.

**Pass 2 — The method delta (20 seconds).** Find the paragraph or figure saying what is different from prior work. Every paper has one, usually the last paragraph of the introduction or the first of the method section. If the delta is "we scaled it up," the questions are by how much and whether the comparison holds compute constant. If the delta is a combination of three known techniques, the interesting content is the ablation rather than the headline.

**Pass 3 — The one table that matters (30 seconds).** Not the main results table. The table that would embarrass the authors if the result were weak: the ablation, the comparison at matched compute or matched inference budget, or the failure analysis. If no such table exists, that absence is the finding. Check the baseline's release date while there — failure mode 2 from section 6.4 lives in this table.

**Pass 4 — What is missing (25 seconds).** Run the five failure modes as a checklist. Is the inference budget stated? Is the harness released? Is the standard benchmark for this capability present? Was the test set built after the model's training cutoff? Are error bars or variance across random seeds reported at all — and if the claimed gap is smaller than plausible seed variance, the paper has not demonstrated its claim regardless of how the numbers look.

## 8.2 The decision rule

After four passes, sort into three piles.

**Read properly.** The claim is significant, the delta is real, the ablation exists, and nothing critical is absent. Roughly one in ten to one in twenty of what arrives.

**File the finding, skip the paper.** The result is worth knowing; the method is not worth the time. Record one sentence and the citation. This is most papers.

**Discard.** Fails the checklist, or the claim is not one that would change any decision even if true.

One adjustment for triaging *release posts* rather than papers, which is increasingly what this field publishes: the same four passes apply, but pass 3 usually fails outright because there is no ablation. That absence is itself the signal. A release post's informative content is its price, its context length, its stated availability, and its system card — all checkable facts — not its benchmark chart.

## 8.3 A reading habit worth building now

Three sources, checked on a fixed schedule, cover more ground than any amount of unstructured scrolling: the vendors' own pricing and model documentation pages (facts, updated continuously), Epoch AI's trend dashboards (compute, cost, and hardware, with published methodology), and the government evaluation bodies' published reports (the only non-vendor capability testing at frontier scale). Everything else is optional.

---

# 9. Common misconceptions

These are the errors competent machine learning practitioners make on arrival, because their instincts are correct in the setting where those instincts formed and wrong in this one. Each is load-bearing, and several recur for the rest of the book.

**"A train/test split protects against leakage."**
It does for a dataset assembled by the person doing the splitting. It does not when the pretraining corpus is the internet, because the test set is very likely inside it. Contamination is the default state of every public benchmark rather than an occasional lapse. This inverts the burden of proof: a benchmark result is uninterpretable unless the evaluator has affirmatively addressed contamination, and "we held out a test set" does not address it. The methods that do — freshly built parallel benchmarks, data postdating the training cutoff, marker strings planted in the corpus — are M7.

**"Overfitting is the enemy, and more epochs is bad."**
Frontier models are deliberately trained far past the point that minimises loss for their compute budget, and repeating data for up to roughly four passes is close to free in loss terms. Overtraining here is a deliberate *economic* choice: a smaller model trained on more tokens costs more to train and less to serve, and when a model will serve trillions of tokens over its lifetime, the serving side dominates the arithmetic. M3 supplies the quantities.

**"More parameters means more overfitting."**
In this regime, loss decreases smoothly with scale, and the classical bias-variance picture does not describe what is observed. This is an empirical fact about a particular setting, not a repeal of statistical learning theory — the data scale, the objective, and the parameterisation are all different from the setting where that intuition was formed. Treat it as a boundary condition on where familiar instincts apply.

**"Validation loss is the objective."**
Nobody ships on loss. Pretraining loss is used to confirm that training is working and to fit scaling laws; it does not determine whether the model is good. Post-training moves deployed capability enormously while barely moving pretraining loss, because it changes which of the model's behaviours are elicited rather than what it has absorbed. The corollary for reading papers: a loss curve is evidence about a training run, not about a product.

**"Fine-tuning teaches the model new facts."**
Mostly it does not. Fine-tuning reliably changes format, style, tone, and task framing. Attempting to inject knowledge with it is a documented failure mode: the model learns to produce confident statements shaped like the training data, including for facts it never absorbed, so measured hallucination *increases*. Where new knowledge is the requirement, retrieval is the mechanism. M10 turns this into an experiment rather than an assertion.

**"Model quality is the product."**
Serving economics and harness quality frequently dominate outcomes. Two teams deploying identical weights can ship products differing more than two adjacent model generations do, through context construction, retrieval quality, tool design, retry policy, and routing. On agentic benchmarks specifically, harness differences routinely exceed model differences.

**"A bigger model gives a better answer."**
Inference-time compute is a second axis. A smaller model sampled thirty-two times and filtered by a checker can beat a larger model sampled once, at lower total cost, wherever a cheap checker exists. This makes "which model is better" ill-posed without specifying the inference budget, and it is why undisclosed inference budget is now the most common failure mode in capability claims. M6.

**"The model is the system."**
Most production failures are not model failures. They come from the harness, from retrieval returning the wrong context, from tool errors, from context overflow, or from the model being handed untrusted content. Debugging accordingly — instrumenting the retrieval and tool layers before blaming the weights — is the highest-value habit to bring into this field. M8, M9, M10.

---

# 10. Summary

1. A language model maps a sequence of tokens to a score for every token in its vocabulary; softmax turns those scores into a probability distribution, one token is sampled, and the loop repeats. Every product built on one is a wrapper around that single operation.
2. The vocabulary is the fixed set of roughly 128,000 text fragments the model knows and is set permanently before training; the context window is how many tokens fit into one request and is roughly a million. They are unrelated quantities, and the context window is the model's entire state at inference time.
3. Input tokens are processed in parallel and output tokens must be generated one at a time, which is why output costs four to six times input at every vendor.
4. Next-token prediction produced broad capability because minimising cross-entropy is exactly compression measured in nats per token, and compressing a record of human cognition requires absorbing the regularities that make it predictable — but the field cannot predict which capabilities appear at which scale, and in-context learning remains only partially explained.
5. Training and inference are two different businesses with opposite cost structures: training is capital-like, sunk, arithmetic-bound, and wants one enormous tightly coupled site; inference is marginal, recurring, bandwidth-bound, and wants many small sites near users.
6. The pipeline runs data → pretraining → post-training → evaluation → serving → harness → product, and nearly all capability gain since 2023 has come from the third stage rather than the second.
7. Seven system classes ship in 2026 — text, coding agents, computer-use agents, image and video, speech, embeddings, and non-language scientific and robotic systems — and the chat-versus-reasoning distinction has collapsed into a per-request setting rather than a separate product.
8. Current list prices span roughly 50× from cheapest to most expensive tier, making model selection the dominant cost lever; token counts are not comparable across tokeniser generations, so cost per completed task is the only valid comparison.
9. What does not work: continual learning, reliable long-horizon autonomy, calibration about what the model does not know, robust physical-world manipulation, and consistency across repeated identical queries.
10. Six kinds of organisation matter — frontier labs, Chinese labs, the open-weight ecosystem, chips and cloud, evaluation and safety bodies, and the application layer — and two 2026 facts invert common priors: Meta exited open weights with a closed frontier model, and xAI ceased to exist as an independent company.
11. The stack has eleven layers, each with a binding constraint: error tolerance, cheap ground truth, reliable sequential steps, memory bandwidth, memory capacity, verifiable reward, compute then data, unique tokens, interconnect bandwidth, memory and packaging supply, and grid connection timelines.
12. The important structure is the couplings: memory bandwidth forced grouped-query attention, interconnect forced the sparse-model trade, data exhaustion forced post-training to become the growth axis, verifiability determined that coding would be the first large agentic category, and grid constraints determined the physical shape of the buildout.
13. Evidence classes are ordered, with reproduced results and audited filings far above preprints, system cards, blog posts, and — usable for nothing — aggregator sites. Every number needs a source, a date, and a boundary.
14. A capability claim fails in five standard ways: contamination, cherry-picked baseline, undisclosed inference budget, non-reproducible harness, and selective subset reporting.
15. Training compute is approximately 6ND, putting a 500B model on 15T tokens at 4.5×10²⁵ FLOP and roughly $10⁸ for the final run at 2026 rental prices — a figure excluding failed runs and staff, which together are the majority of development cost.
16. Serving a 70B dense model self-hosted lands in single-digit dollars per million output tokens, and the order-of-magnitude gap to hosted providers is fully explained by reduced precision, concurrency, and utilisation.
17. The token cache, not the weights, dominates memory at long context: a 70B model at 128k context and 16 concurrent requests needs about 800 GB, of which 656 GB is cache — and would need 5.2 TB without grouped-query attention.
18. Triage in four passes — claim, method delta, the one table that would embarrass the authors, and what is missing — and expect fewer than one in ten arrivals to deserve a full read.

---

# 11. Reading

Ordered. For each: what to extract, roughly how long, and whether it is needed before the exercises.

**1. One current frontier system card and one current lab technical report.** *(90 minutes total; needed before Exercise 3.)*
Read as specimens of their genres, not for their content. From the system card: what safety evaluations were run, what thresholds were referenced, what is conspicuously absent. From the technical report: what architectural and training detail is disclosed versus withheld, noting that every benchmark comparison inside it is self-run. The DeepSeek technical reports are the most informative example of the genre; a US lab's release post is the most typical.

**2. Zhang et al., *A Careful Examination of Large Language Model Performance on Grade School Arithmetic* (GSM1k), 2024.** *(45 minutes; needed before Exercise 3.)*
Extract the method rather than the leaderboard: how to construct a parallel benchmark that tests for contamination, and what the size of the resulting drop implies. The single most useful evaluation paper for developing appropriate suspicion.

**3. Epoch AI, compute and cost estimation methodology, plus the current trend dashboards.** *(60 minutes; needed before Exercise 4.)*
Extract the cost decomposition — hardware, staff, and energy as shares of total development cost — and the definitional boundaries used to produce it. Their published methodology is the model for attaching a boundary to a number. Use the dashboards as the default reference for compute and cost trend claims throughout the rest of the course.

**4. Singh et al., *The Leaderboard Illusion*, 2025.** *(45 minutes; useful but not required before the exercises.)*
Extract the structural critique of arena-style rankings: what private testing and selective submission do to a leaderboard, and why the resulting ordering measures something other than what readers assume. Sets up M7.

**5. Sutton, *The Bitter Lesson*, 2019.** *(10 minutes; not required.)*
Read as a specimen of how a one-page argument became dogma. Extract the argument, then note what it does not say — it is a claim about the relative returns of general methods versus human-encoded knowledge as compute grows, not a claim that architecture is irrelevant or that scaling never stops. It is quoted far beyond its content, and recognising that pattern is worth more than the essay itself.

Deliberately absent: the transformer paper, the scaling law papers, and the reinforcement learning papers. Those are the reading for M1 through M4, and reading them now would mean reading them badly.

---

# 12. Objectives coverage

| # | Learning objective | Section that serves it |
|---|---|---|
| 1 | Describe what a modern AI system is and does, and name the main kinds in use in 2026 | §1.1–1.5, §2.1 |
| 2 | Name the organisations that matter, what kind each is, what each is known for | §3.1–3.6 |
| 3 | Describe how one gets made and delivered end to end, in the correct order | §1.7, §4.1 |
| 4 | Draw the pipeline as a layered stack, name every layer, state each binding constraint | §4.1 |
| 5 | Open each layer one level: name three to five sub-parts of any component | §5 |
| 6 | Classify any claim as established, contested, speculative, or marketing, and justify it | §6.2, §6.3, §6.5 |
| 7 | Name the five standard failure modes of a capability claim and detect each | §6.4 |
| 8 | Estimate to an order of magnitude: training cost, serving cost per million tokens, memory footprint | §7.1, §7.2, §7.3 |
| 9 | Triage five papers in an hour and identify which deserves a real read | §8.1, §8.2 |

---

# 13. Glossary

Defined in mechanism terms.

**Autoregressive generation** — producing a sequence by repeatedly sampling one token from the model's output distribution and appending it to the input.

**Base model** — the weights produced by pretraining alone, before post-training. Continues text; does not follow instructions.

**Binding constraint** — for a layer of the stack, the quantity exhausted before any other, and therefore the one determining what is possible at that layer.

**Boundary (of a number)** — precisely what is being counted. A number without a stated boundary cannot be checked or compared.

**Chip-hour** — one accelerator running for one hour. The standard unit for pricing training and serving compute.

**Context window** — the maximum number of tokens the model can process in a single request. The model's entire state at inference time.

**Decode** — the phase of inference generating output tokens one at a time. Sequential; limited by memory bandwidth.

**FLOP** — one floating-point operation. **FLOP/s** is operations per second, the measure of a chip's arithmetic throughput.

**Grouped-query attention (GQA)** — an attention design in which several query heads share one key-value pair, reducing the token cache in proportion to the sharing factor.

**Harness** — the program surrounding the model: prompt construction, tool definitions and execution, retrieval, memory, control flow, retries.

**High-bandwidth memory (HBM)** — stacked memory on the chip package. Its capacity determines what fits; its bandwidth determines output speed.

**In-context learning** — acquiring a task from examples present in the prompt, with no change to the model's weights.

**Inference** — running a trained model to produce output. Contrast with training.

**Logit** — one of the raw scores the model outputs, one per vocabulary entry. Real-valued, possibly negative, not yet a probability.

**Model FLOPs utilisation (MFU)** — realised useful arithmetic throughput as a fraction of the hardware's peak. Typically 35–50% on large well-tuned training runs.

**Nat** — a unit of information, the natural-logarithm counterpart of a bit; one nat is about 1.44 bits. Training loss is conventionally reported in nats per token.

**Open weight** — the weights are downloadable. Distinct from open source: the licence is often restrictive, and training data and code are almost never released.

**Post-training** — everything done to a base model to make it usable: supervised fine-tuning, preference optimisation, and reinforcement learning against automatic checkers.

**Prefill** — the phase of inference processing the input prompt. Parallel across positions; limited by arithmetic throughput.

**Pretraining** — the large parallel job fitting the next-token objective to a corpus, producing a base model.

**Run-rate revenue** — a recent short period's revenue annualised. Not audited, not booked revenue, and not comparable across companies without a stated definition.

**Softmax** — the conversion from logits to probabilities: exponentiate each score, then divide by the total, producing non-negative numbers summing to one.

**Test-time compute** — resources spent per task at inference: reasoning tokens, repeated attempts, search, and verification. A capability axis independent of model size.

**Token** — the unit of text a model operates on, typically three to four characters of English. Counts are not comparable across tokeniser versions.

**Token cache (key-value cache)** — the stored keys and values from previously processed tokens, retained so generating each new token does not require reprocessing the sequence. Grows in proportion to context length and to concurrent requests.

**Vocabulary** — the fixed, numbered list of all tokens a model knows, about 128,000 entries in current models. Set before training and never changed.

---

# 14. Sources

**Papers**

- Sutton, R. *The Bitter Lesson.* 2019.
- Zhang, H. et al. *A Careful Examination of Large Language Model Performance on Grade School Arithmetic* (GSM1k). 2024.
- Singh, S. et al. *The Leaderboard Illusion.* 2025.
- Cottier, B., Rahman, R., Fattorini, L., Maslej, N., Owen, D. Besiroglu, T. *The Rising Costs of Training Frontier AI Models.* 2024. arXiv:2405.21015. Source of the development-cost decomposition: amortised cost of the most compute-intensive models growing 2.4× per year since 2016 (90% CI 2.0×–2.9×); accelerator chips and staff each in the tens of millions; server components 15–22%; cluster-level interconnect 9–13%; energy 2–6%.

**Vendor pricing and model documentation** — all fetched 9 August 2026; all prices are list, first-party interface, standard tier, US dollars per million tokens unless stated.

- Anthropic, Claude platform pricing documentation. Boundary: Fable 5 $10/$50; Opus 5 $5/$25; Sonnet 5 $2/$10 introductory through 31 August 2026 and $3/$15 thereafter; Haiku 4.5 $1/$5. Cache hits 0.1× input; batch 0.5×. Managed-agent session runtime $0.08 per session-hour. Tokeniser note: Claude 4.7 and later produce approximately 30% more tokens for the same text than Sonnet 4.6 and earlier.
- OpenAI, *Advancing the price-performance frontier with GPT-5.6*, 30 July 2026. Boundary: Terra $2/$12 and Luna $0.20/$1.20 effective 30 July 2026; Sol unchanged; Fast mode replaces Priority Processing. The 20% serving-cost reduction is a vendor claim, not independently verified.
- Google, Gemini developer interface pricing documentation. Boundary: Gemini 3.6 Flash $1.50/$7.50; Gemini 3.1 Pro Preview $2/$12 for prompts ≤200k tokens and $4/$18 above; Gemini 3.5 Flash-Lite $0.30/$2.50; Gemini Embedding 2 text input $0.20; Gemini 3 Pro Image $0.134 per 1K/2K image and $0.24 per 4K; Gemini 3.1 Flash Lite Image $0.0336 per 1K image; Veo 3.1 $0.05–$0.60 per second of video with audio depending on tier and resolution; text-to-speech at 25 audio tokens per second of audio; live speech translation approximately $0.037 per minute. Output prices include reasoning tokens.

**Audited filings**

- NVIDIA Corporation, Form 8-K, 25 February 2026. Fiscal 2026 revenue $215.9B, up 65%; fourth-quarter revenue $68.1B; fourth-quarter datacenter revenue $62.3B, up 75% year over year.

**Corporate and organisational facts**

- Meta, *Introducing Muse Spark*, 8 April 2026. First model from Meta Superintelligence Labs; closed weights. Muse Spark 1.1 released 9 July 2026 with a paid developer interface; Muse Spark 1.2 and Muse Code released 5 August 2026.
- x.ai, *xAI joins SpaceX*, 2 February 2026. SpaceX acquired xAI; the xAI brand was retired in favour of SpaceXAI in July 2026.
- UK AI Security Institute, *Frontier AI Trends Report*, 18 December 2025. First public aggregation of two years of government frontier-model evaluations, covering more than thirty models.
- US Center for AI Standards and Innovation (CAISI) — renamed from the US AI Safety Institute; housed at the National Institute of Standards and Technology.

**Infrastructure**

- Lawrence Berkeley National Laboratory, *Queued Up*, 2025 edition. Boundary: approximately 2,000 GW of generation and storage capacity in US interconnection queues; typical five-year wait from application to commercial operation. Historically only a minority of queued capacity is ever built.
- RMI analysis of PJM Interconnection, 2025. Average application-to-commercial-operation time in PJM rose from under two years in 2008 to over eight years in 2025.
- Chip rental rates, August 2026: approximately $2–3 per chip-hour on specialist providers and $4–12 at hyperscaler on-demand rates for the prior generation; current generation median approximately $6 with a floor near $3.35 on reservation. Aggregated from multiple public rate trackers; treat as a range, not a price. `[ESTIMATE]`

**Deliberately omitted**

- Revenue figures for private AI companies. Published run-rate figures for the same company in the same month differed by more than 40% across reputable outlets during research for this chapter, and run-rate revenue is not audited, not booked revenue, and not consistently defined across firms. See §6.5.
- 2026 hyperscaler capital expenditure aggregates. Published totals ranged from $630B to $800B depending on company count, AI-attributable share, and guidance date. See §6.5; reconstructed from filings in M12.
- Benchmark scores for any model. Every current figure located traced to a vendor-run harness or an aggregator site, with no independent reproduction available. See §6.4, failure modes 3 and 4.

---

# 15. Next chapter

**M1 — How We Got Here.** With the map in place, the next question is why this particular stack exists rather than some other one. M1 returns to 2014, establishes what attention already did before 2017, isolates what the transformer paper actually contributed — it is not attention — and identifies the four non-architectural preconditions that mattered more than the architecture did. It follows this chapter because that argument only lands once each precondition can be located on a specific layer of the stack.
