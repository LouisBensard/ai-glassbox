# M3 — Pretraining

A base model is made in one long, expensive, mostly irreversible act: a corpus is built, a budget is split between model size and training tokens, a cluster is wired into one synchronised learner, and a loss curve is watched for days or weeks until the money runs out. This chapter walks that act end to end as the life of one training run — what has to exist before the first step, what is decided and then frozen, what the machines do, what the humans watch, and what is done to the checkpoint afterwards to stretch its context. The centre of the chapter is the arithmetic that governs the whole activity: the scaling laws that turn "how big a model, trained how long" from taste into calculation, and the parallelism accounting that decides whether the plan fits on the hardware at all. The build trains four models at four sizes, fits that law from scratch, and uses it to predict a fifth run before running it.

**Why this matters.** Every "we trained a better base model" claim is a claim about this process, and most such claims can be sanity-checked in five minutes with the arithmetic taught here. The same arithmetic prices any proposed training project — a startup's, a lab's, or one's own — and separates plausible plans from fantasy. And the scaling law is the single most consequential empirical fact of the field: it is why the last eight years were a capital expenditure race rather than an ideas race.

**What you will be able to do**

1. Describe a pretraining run end to end as a physical activity — corpus, cluster, calendar, checkpoints, evaluation cadence — and name where the budget goes.
2. Derive the compute-optimal parameter-to-token ratio and explain why production models are trained far past it.
3. State the technical criticism of the original compute-optimal fit and say whether it changes any decision. `[CONTESTED]`
4. Explain data-constrained scaling: what repetition does to the exponent, and how many epochs are near-free.
5. Fit a scaling law from four of your own runs, predict the loss of a fifth larger run, and report the error against the measured value.
6. Describe a modern web-data pipeline end to end and say which stage produces the largest measured quality delta.
7. Explain the five parallelism axes in terms of the communication each incurs, and pick a plan for a given cluster topology.
8. Name what is monitored during a training run, what each signal means, and what action each anomaly triggers.
9. Explain how a model trained at short context is extended to long context — position interpolation, frequency-aware scaling, continued pretraining at length — and why measured effective context is routinely shorter than the advertised number.

**Prerequisites.** M2 only: the transformer, tokenisation, the parameter and FLOP (floating-point operation) accounting, and the training recipe — loss, gradients, backpropagation, the AdamW optimiser (Adam with decoupled weight decay), and the loop, all taught in M2 §10.

**Scope boundary.** This chapter ends at a trained base model and its context extension. What is done to that checkpoint to make it a product is M4. What it costs to serve is M5. Whether its capabilities are real is M7 — the probe set built here is deliberately read by eye, and M7 opens with how wrong that reading was. The architecture itself is M2's and is taken as given.

---

## The short version

```mermaid
flowchart TD
    A[Web crawls and other raw text] --> B[Data pipeline:\nfilter, deduplicate, mix]
    B --> C[Corpus: tokens on disk]
    D[Compute budget] --> E[Allocation:\nmodel size vs token count]
    C --> F[The run: one cluster,\none loss curve, days to weeks]
    E --> F
    F --> G[Checkpoints on a cadence]
    G --> F
    F --> H[Final checkpoint:\nthe base model]
    H --> I[Refit: context extension]
    I --> J[Handed to post-training M4]
```

Pretraining is the stage that turns a pile of text and a pile of money into a base model: a model that does nothing but predict the next token (a word or piece of a word, M2's unit of text), trained on as much text as the budget allows. Everything a chat assistant later appears to know — grammar, facts, code, arithmetic habits, styles — enters here, as a side effect of next-token prediction on trillions of words.

The run itself is brief compared to what precedes it. Before the first training step, a corpus has to exist: raw web crawls and other sources pushed through a pipeline that extracts text, throws most of it away for being duplicated or junk, and mixes what survives into a recipe. Separately, a decision has to be made that cannot be unmade: given a fixed amount of computation, how big should the model be and how many tokens should it read? Too big a model reads too little text; too small a model wastes compute re-reading text it has already absorbed. There is a measured, remarkably regular law that answers this, and planning a run means solving it — then deliberately deviating from it, because a smaller model trained longer is cheaper to serve forever after.

Then the run: hundreds or thousands of accelerators, wired together so tightly that they act as one computer, stepping through the corpus for days or weeks while humans on rotation watch a handful of signals — the loss (how wrong the model's next-token predictions are), the gradient norm (how large each update is), the throughput, the hardware failure count — and intervene when one of them misbehaves. Checkpoints — saved copies of the full training state — are written on a schedule chosen by failure arithmetic, because at this scale hardware failures are routine, not exceptional.

What comes out is a checkpoint and a loss number. One more cheap operation — stretching the model's usable context beyond the length it was trained at — and the base model is done, ready for M4.

---

## The system

The system is **pretraining**: the production of a **base model** — a model trained only to predict the next token of ordinary text — by one large **training run**. Everything in this chapter is a component of that run or a decision about it. The components, what each does, and what fails without it:

```mermaid
graph TD
    DP[Data pipeline] -->|corpus| RUN[The run:\ntraining loop at scale]
    AL[Allocation:\nthe scaling law] -->|model size, token count| RUN
    CL[Cluster] -->|accelerators + network| PL[Parallelism plan]
    PL -->|how the work is split| RUN
    RUN --> MON[The watch:\nmonitored signals]
    MON -->|restart / intervene| RUN
    RUN --> CKPT[Checkpoint store]
    CKPT -->|resume after failure| RUN
    RUN --> EVAL[Evaluation cadence\n+ probe set]
    EVAL -->|continue or kill| RUN
    CKPT --> REFIT[Context refit]
    REFIT --> OUT[Base model]
```

**The data pipeline** builds the corpus: sourcing raw text (overwhelmingly from web crawls), filtering it for language and quality, removing duplicates, and mixing the survivors with code, reference text and synthetic material into a final recipe, tokenised and cut into files (shards) on disk before the run starts. Without it, the run trains on raw web sludge — boilerplate, spam, the same page a thousand times — and measured quality drops by amounts that dwarf most architecture choices.

**The allocation decision** splits the compute budget between two quantities that trade against each other: the number of parameters (the model's learned numbers, counted in M2) and the number of tokens it reads. The scaling law is the measured relationship that makes this a calculation. Without it, the split is guesswork, and the field's own history shows what guesswork costs: for two years the largest models were several times too large for their token budgets, leaving capability on the table at identical expense.

**The cluster** is the physical plant: hundreds to tens of thousands of accelerators, each with tens of gigabytes of fast memory, connected by a network whose shape — its **topology**: which links are fast, which are slow — is as much a design input as the chips themselves. Without the network being fast, the accelerators are a warehouse of idle silicon: at this scale no single device can even hold the training state, let alone compute it.

**The parallelism plan** decides how one logical training step is split across all those devices — who holds which parameters, who processes which data, and what must be communicated between them, every step, forever. Without it, nothing runs; with a bad one, the cluster spends more time talking than computing, and the run costs a multiple of what it should.

**The run loop** is M2's training loop — batch, forward, loss, backward, update — unchanged in logic, executed in lockstep by every device. Nothing conceptually new happens here; that is the point, and the refresher blocks below lean on M2 for all of it.

**The watch** is the monitoring: a small set of signals (loss, gradient norm, activation statistics, throughput, hardware failures), each with a meaning and a prescribed action. Without it, a run that silently diverged at step 200,000 burns the remaining budget producing a worthless checkpoint.

**The checkpoint store** writes the full training state on a cadence. Checkpoints serve three masters: failure recovery, the evaluation cadence, and posterity (the final one *is* the product). Without them, every hardware failure — and there will be many — restarts the run from zero.

**The evaluation cadence** runs a fixed, small set of checks against interim checkpoints and feeds the only mid-run decision that matters: continue, or kill. This module introduces the **probe set** — twenty fixed prompts that every checkpoint from here to M7 will be run against — and deliberately stops at reading the outputs by eye.

**The context refit** is the one post-run operation covered here: a trained model's position mechanism is stretched so it can use sequences longer than any it saw in training, cheaply, after the fact.

**Where the budget goes.** Five consumers, in rough order of size `[ESTIMATE — labs do not disclose this split; the ordering is reconstructed from what has been published and is argued, not reported]`: (1) **experimentation** — the ablations, sweeps and abandoned candidate runs that precede the final run, routinely a low multiple of the final run's own cost; (2) **the final run** — the accelerator-hours of the run itself; (3) **restarts and lost work** — failures, rollbacks after spikes, and the gap between the cluster's paper speed and its achieved speed; (4) **data** — licensing, storage, and the very real compute of running filters and classifiers over hundreds of trillions of raw tokens; (5) **evaluation and monitoring** — small in compute, large in people.

**Who decides, and what is frozen.** The architecture, the tokeniser (the fixed vocabulary that cuts text into tokens), the allocation, the parallelism plan and the bulk data mix are fixed before step one and cannot be revisited — changing any of them mid-run invalidates what has been learned or will not load against the checkpoint. What stays adjustable: the stopping step, the tail of the learning-rate schedule, the final data-annealing phase (the best data, saved for the run's last stretch), and the restart decisions the watch makes. The steps below flag the frozen decisions as they occur.

---

# The walk — the life of one training run

**The analogy, used in every step: an ocean crossing by cargo ship.** The corpus is the provisions and fuel, loaded entirely before sailing. The allocation is the manifest — how the fixed tonnage is split between fuel and cargo. The cluster is the engine room: many engines that must turn as one. The run is the crossing; the monitoring is the bridge watch and the ship's log; checkpoints are the positions radioed home, from which the voyage can resume if something breaks. The refit for longer routes happens in dry dock, after arrival.

**The running example: the 8B crossing.** One dense 8-billion-parameter model — width 4,096, 32 blocks, 32 heads, feed-forward width 14,336, vocabulary 131,072 (128k), context 4,096 — trained on 1.6 trillion tokens on 256 NVIDIA H100 accelerators in bfloat16 (a 16-bit number format; step 25). Every step below carries this run's numbers forward. (The sizes are realistic for a 2024–2026 open-weight 8B model; the run is invented so that every intermediate number can be shown, and `[ESTIMATE]` marks the ones that vary in practice.)

**Flags.** Steps marked **Frozen at launch** are decisions that cannot be revisited once the run starts. Steps marked **Budget line** are where one of the five budget consumers above is actually spent.

---

# Part 1 — The provisions: building the corpus

> **Refresher — from M2 §4: tokenisation.** A byte-pair-encoding (BPE) tokeniser cuts text into pieces from a fixed learned vocabulary, frequent strings becoming single tokens and rare strings several. It is learned from a corpus once, then frozen; every downstream capability and failure it causes (arithmetic, spelling, non-English cost) was M2 §4's subject. The repo's `tokeniser.py` is a complete implementation. Every size in this part is counted in its tokens.

The corpus is built, in full, before the run. The pipeline is a funnel: each stage discards most of what enters it, and the order of stages is itself a design decision — cheap filters first, expensive ones on the survivors.

```mermaid
flowchart LR
    A[Web crawl archives\nhundreds of TB each] --> B[Text extraction]
    B --> C[URL address +\nlanguage filter]
    C --> D[Quality filters:\nheuristics, then classifiers]
    D --> E[Deduplication]
    E --> F[Mixing + annealing split]
    F --> G[Tokenise + shard\ntokens on disk]
```

## Step 1 — Sourcing: from web crawl to raw text

### Why

Provisioning starts at the warehouse district, not the ship: before anything is loaded, the raw goods have to exist somewhere in bulk. For language models the warehouse is the web, and almost every open corpus starts from **Common Crawl** — a non-profit that has crawled the public web roughly monthly since 2008 and publishes each crawl as an archive of raw page captures. A simpler design — crawl the web oneself — fails on cost and coverage: operating a planet-scale crawler is its own engineering organisation, which is precisely why nearly everyone starts from the shared archive and differentiates on what they do to it. The first operation is **text extraction**: each captured page is HTML (HyperText Markup Language — the markup web pages are written in), and a parser strips the navigation bars, advertisements, cookie banners and boilerplate to keep the article-shaped text. Extraction quality matters more than it sounds: a sloppy extractor leaves menu text glued to every document, and the model dutifully learns it.

### Operation

$$
\text{crawl archives (page captures)} \;\xrightarrow{\;\text{extraction}\;} \; \text{documents: } \{(\text{text}_i, \text{url}_i, \text{crawl}_i)\}
$$

One crawl is of order $10^9$ pages and hundreds of terabytes compressed; a corpus project processes tens of crawls spanning a decade.

### Terms

- **Common Crawl** — the shared public archive of web crawls; the de-facto raw source behind most open pretraining corpora
- **crawl (dump)** — one roughly-monthly pass over the web, published as one archive
- **page capture** — the raw HTTP (HyperText Transfer Protocol) response for one URL: HTML plus headers, as fetched
- **text extraction** — parsing HTML to recover the main text and discard boilerplate
- **document** — the unit everything downstream operates on: one page's extracted text with its source URL and crawl of origin
- **URL** — uniform resource locator: a page's address, kept as metadata because later stages filter on it

### If removed

With no shared archive, every project re-crawls the web — months of engineering before a single token exists. With crawling but no extraction, the corpus is HTML: the model spends capacity learning tag syntax and cookie-banner text, and a large fraction of the token budget is spent on markup that carries no language.

### Example

The 8B crossing needs 1.6T tokens of provisions. The provisioners start from the published FineWeb processing of **96 Common Crawl dumps** (2013–2024). Raw page captures across those dumps run to petabytes; after text extraction and the basic filtering of the next step, the extracted-text pool that survives is on the order of **36 trillion tokens** `[ESTIMATE — FineWeb's published funnel; the exact figure depends on tokeniser and stage boundaries]`. The funnel has begun: petabytes in, tens of trillions of tokens of candidate text out.

---

## Step 2 — URL filtering and language identification

### Why

The first inspection at the warehouse gate is the cheapest one: read the labels, not the goods. Two label checks run before any expensive processing. **URL filtering** drops documents by address alone — known adult-content domains, spam farms, previously blocklisted sites — because the address is already in hand and string matching costs nearly nothing. **Language identification** then keeps only the target language(s): a small, fast classifier reads each document and scores what language it is in, and documents below a confidence threshold are dropped. The simpler design — skip this and let quality filters catch everything — fails on cost: quality classifiers (small trained models that score each document, step 3) are thousands of times more expensive per document than a language ID model, and running them on text that was never going to be kept is money burned at warehouse scale.

### Operation

$$
\text{keep}(i) \;=\; \big[\,\text{url}_i \notin \text{blocklist}\,\big] \;\wedge\; \big[\, p_{\text{lang}}(\text{text}_i) \ge \theta \,\big]
$$

with $\theta$ a confidence threshold (FineWeb keeps English at $p \ge 0.65$ from a fastText classifier).

### Terms

- $\text{blocklist}$ — a maintained list of domains and URL patterns dropped outright
- $p_{\text{lang}}(\cdot)$ — the language classifier's confidence that the document is in the target language
- **fastText** — a family of very small, very fast text classifiers; the standard tool for this stage precisely because it is cheap enough to run on everything
- $\theta$ — the keep threshold; raising it trades recall (losing real English with odd formatting) for precision
- $[\,\cdot\,]$ — 1 if the condition holds, 0 otherwise; $\wedge$ — logical and

### If removed

Without URL filtering, known-bad content flows into every later stage and some of it survives them — quality classifiers are trained on "educational vs not", not "harmful vs not". Without language ID, a nominally-English corpus is 30–50% other languages `[ESTIMATE]`; the model splits its capacity across them, and at a fixed vocabulary size every language is tokenised worse (M2 §4's cost premium, now self-inflicted).

### Example

The crossing's provisioners run both label checks inside the funnel of step 1: the ~36T-token extracted pool is already the post-URL-filter, post-language-ID, English-only survivor set. What fell at this gate never touched the expensive machinery downstream. Carried forward: **~36T tokens of English candidate text**, still full of junk and duplicates.

---

## Step 3 — Quality filtering: heuristics, then classifiers

> **Budget line** — running the classifier over trillions of tokens (inference: using a trained model rather than training it) is real compute, part of the data share.

### Why

Now the goods themselves are inspected, in two passes of increasing cost. **Heuristic filters** are hand-written rules on surface statistics — documents that are mostly punctuation, lines that repeat, pages shorter than a sentence, text with no terminal punctuation — each rule catching one recognisable species of junk for the price of counting characters. **Model-based quality filters** then score the survivors with a trained classifier: a small model labels each document for some notion of quality — FineWeb-Edu's classifier scores *educational value* on a 0–5 scale, trained on 450k example judgments produced by a large model — and only documents above a threshold are kept. The simpler design, heuristics alone, was the 2020–2023 standard, and the measured gap between it and classifier filtering is the single largest quality delta in the modern pipeline — which is the answer to this module's objective 6. Filtering is also where a corpus goes wrong invisibly: every filter encodes a judgment about what "good text" is, and biases installed here are baked into everything downstream.

### Operation

$$
\text{keep}(i) \;=\; \big[\text{heuristics pass}\big] \;\wedge\; \big[\, s(\text{text}_i) \ge \tau \,\big]
$$

where $s(\cdot)$ is the quality classifier's score and $\tau$ the keep threshold. The measured effect of the classifier stage, from FineWeb's own ablations (identical training setup, 350B-token runs, higher is better):

| Benchmark | FineWeb (heuristics + dedup only) | FineWeb-Edu (+ edu classifier, $s \ge 3$) |
|---|---|---|
| MMLU (57-subject knowledge test) | 33% | 37% |
| ARC (grade-school science) | 46% | 57% |

No architecture change in this book moves a benchmark that much at fixed compute.

### Terms

- **heuristic filter** — a hand-written surface rule (symbol ratio, repeated lines, document length, terminal punctuation); cheap, interpretable, catches gross junk
- **quality classifier** — a small trained model scoring each document; expensive per document, so run after everything cheaper
- $s(\text{text}_i)$ — the classifier's score for document $i$; for FineWeb-Edu, predicted educational value 0–5
- $\tau$ — the keep threshold; FineWeb-Edu keeps $s \ge 3$, which keeps roughly the top tenth of the pool
- **MMLU, ARC** — two standard multiple-choice benchmarks (expanded: Massive Multitask Language Understanding; AI2 Reasoning Challenge, AI2 being the Allen Institute for AI); here they are only measuring sticks for the filter, and what benchmark scores do and do not mean is M7's subject
- **annotation by a large model** — the classifier's training labels come from a frontier model scoring sample documents; cheaper than human labelling at this volume, and it propagates that model's taste

### If removed

Without heuristics, the classifier wastes its budget scoring garbage and the corpus keeps machine-generated spam that happens to look "educational". Without the classifier, the corpus is 2022-grade: the table above is the measured cost, four to eleven points on standard benchmarks at identical training compute — capability thrown away before the run begins.

### Example

The crossing's provisioners run heuristics and the educational classifier over the ~36T-token pool. Deduplication (next step) and the quality stages together cut it to the published **15T-token FineWeb pool**; applying the edu classifier at $s \ge 3$ would cut that to **1.3T tokens** — too small on its own for a 1.6T-token voyage, a tension resolved in the mixing step. Scoring ~36T tokens with even a small classifier is itself a nontrivial accelerator bill, logged under the data budget line `[ESTIMATE: order 10^3 accelerator-hours]`.

---

## Step 4 — Deduplication at scale

### Why

The warehouse holds the same crate many times under different labels: the web is massively self-copying — mirrors, syndicated articles, boilerplate legal text, the same product page with ten colour variants. Loading duplicate crates wastes tonnage, and worse: text seen many times is text the model **memorises** rather than learns from, and memorisation of near-duplicates is where verbatim regurgitation comes from. **Exact deduplication** (hashing whole documents) catches identical copies cheaply but misses the overwhelming majority: near-duplicates differing by a date stamp or a reordered paragraph. The tool for those is **MinHash**: each document is reduced to a short fingerprint such that two documents' fingerprints collide with probability equal to their actual overlap — so similarity search over billions of documents becomes hash-bucket lookup instead of all-pairs comparison, which at $10^{10}$ documents would be $10^{20}$ comparisons and is simply not computable. One genuinely counterintuitive finding, measured by FineWeb: *more* deduplication is not monotonically better. Deduplicating globally across all 96 crawls performed worse than deduplicating within each crawl separately — the oldest copies of widely-mirrored text are disproportionately the good text, and aggressive global dedup preferentially deletes it.

### Operation

Shingle each document into overlapping 5-word pieces; hash the shingle set with $k$ hash functions, keeping each function's minimum — the fingerprint. Split the $k$ minima into $b$ buckets of $r$ rows ($k = b \cdot r$); two documents are duplicate-candidates if **any** bucket matches exactly. For true shingle-overlap $s$ (the Jaccard similarity):

$$
P(\text{flagged}) \;=\; 1 - \left(1 - s^{\,r}\right)^{b}
$$

FineWeb's setting: 5-word shingles, $k = 112$ hashes, $b = 14$ buckets of $r = 8$.

### Terms

- **shingle** — one overlapping $n$-word window of the document; the unit of overlap
- **Jaccard similarity** $s$ — shared shingles over total distinct shingles between two documents: 1 for identical, 0 for disjoint
- **MinHash** — the fingerprinting trick: the probability two documents share a given hash-minimum equals exactly their Jaccard similarity
- $k, b, r$ — total hashes, buckets, rows per bucket; the knobs that shape the keep/flag curve
- $P(\text{flagged})$ — probability a pair at similarity $s$ lands in at least one common bucket and is checked
- **memorisation** — the model reproducing training text verbatim; repetition in the corpus is its main cause

### If removed

The corpus over-represents whatever the web copied most — licence boilerplate, search-engine-optimisation (SEO) spam farms, scraped mirrors — so the model's effective data diversity is far below its token count, and the memorisation rate of repeated passages rises. The model also re-reads the same text without being told, which quietly spends the near-free repetition budget that step 13 will quantify — spending it on boilerplate instead of on the best data.

### Example

With FineWeb's $b=14, r=8$: a near-duplicate pair at $s = 0.90$ is flagged with probability $1-(1-0.90^{8})^{14} = 1-(1-0.430)^{14} \approx 0.9996$ — essentially always caught. A legitimately-similar pair at $s = 0.75$: $0.75^{8}=0.100$, $1-(0.900)^{14} \approx 0.77$ — usually caught. At $s = 0.50$: $0.50^8 = 0.0039$, flagged with probability $1-(0.9961)^{14} \approx 0.053$ — almost always kept. The curve is a soft step around $s \approx 0.75$, which is the design intent. Dedup, run per-crawl, is one of the two stages that take the crossing's pool from ~36T to the **15T-token FineWeb pool** carried into mixing. *In the repo: `explore_fineweb.py` — `minhash_signature`, `dedup_scan`, and `flag_probability` (this Operation, asserted against the three numbers above) — runs exactly this scheme over the curriculum's 1 GB slice and reports the duplicate rate (build Stage 0).*

---

## Step 5 — Mixing, annealing, and synthetic data

> **Frozen at launch** (the bulk mix) — the annealing phase is the one data decision that stays open.

### Why

The hold is not loaded with one commodity. The filtered web pool is the bulk of the provisions, but the manifest deliberately over-weights scarce high-value stores — code, mathematics, reference text — relative to their natural share of the web, because measured downstream ability in those domains tracks their share of the mix. Two refinements to *when* cargo is consumed: **annealing** holds the highest-quality data (the edu-classifier top scores, curated math, instruction-formatted text) for the *end* of the run, while the learning rate decays — the model's last impressions are its best data, and the measured benchmark gains of this scheduling are large relative to its near-zero cost. **Synthetic data** — text generated by an existing model, typically rephrasings of web text or generated textbook-style explanations — supplements domains where real text is scarce; it demonstrably helps at this stage, and its known failure mode is a loss of diversity when a model trains too heavily on model-written text. The simple design — one homogeneous shuffle of everything — forgoes the annealing gain and accepts the web's own domain shares, both measurable losses at zero savings.

### Operation

$$
\text{corpus} = \bigcup_j w_j \cdot S_j \quad \text{with } \sum_j w_j = 1, \qquad \text{schedule: bulk mix for } \sim 90\%, \text{ anneal mix for the final } \sim 10\% \ \text{[ESTIMATE]}
$$

### Terms

- $S_j$ — source $j$: filtered web, code, math, reference, synthetic, …
- $w_j$ — source $j$'s share of training tokens; set by ablation at small scale, not by the sources' natural sizes
- **up-weighting** — giving a source more epochs (full passes over it) or a larger share than its size alone would; how scarce domains are boosted
- **annealing (data)** — switching to the highest-quality mix for the final stretch of training while the learning rate decays; named after metallurgy's slow-cool and distinct from the learning-rate decay of M2 §10's schedule, though the two coincide in time
- **synthetic data** — model-generated training text; a supplement for scarce domains, not a replacement for the web

### If removed

With no mixing control, code and math enter at their small natural web share and the model underperforms on exactly the domains users probe hardest. With no annealing, a measured gain on knowledge and reasoning benchmarks is left unclaimed at essentially zero cost. With unlimited synthetic data and no diversity control, successive model generations narrow toward their own outputs.

### Example

The crossing's manifest `[ESTIMATE — representative of disclosed open recipes]`: 75% filtered web from the 15T pool (1.2T tokens), 12% code (192B), 5% math (80B), 3% reference (48B), 5% synthetic rephrasings (80B) — 1.6T total, drawn from a pool nine times larger, so **under one epoch of the bulk web pool**: repetition is not yet needed, and step 13 covers what happens when it is. The final 160B tokens (10%) are the anneal mix: the edu-classifier's $s \ge 3$ slice plus the curated math. The bulk mix is frozen at launch; the anneal recipe is the one data decision the team may still be arguing about three weeks into the crossing.

---

## Step 6 — Tokenise and shard: tokens on disk

> **Frozen at launch** — the tokeniser, above all else.
> **Budget line** — the data share's last item: encode once, store, serve to the cluster.

### Why

The provisions are loaded in sealed, numbered containers, arranged for the exact order of consumption — nothing is loaded loose, and nothing is re-packed at sea.

The tokeniser refreshed at Part 1's opening is the object being frozen here.

The whole mixed corpus is encoded **once**, before the run, into flat binary files of token ids, cut into **shards** small enough to stream. Encoding on the fly every epoch — the simpler design — re-pays the encoding cost continuously and, worse, puts a text process bound by the CPU (central processing unit — the general-purpose processor beside the accelerators) in the accelerators' serving path; at cluster scale the accelerators would starve. The tokeniser is the single most frozen object in the entire system: it defines what the ids *mean*, so changing it invalidates the embedding table and with it the checkpoint. A mid-run tokeniser change is not expensive — it is impossible.

### Operation

$$
\text{corpus text} \;\xrightarrow{\;\text{BPE, } V = 131{,}072\;}\; \underbrace{(t_1, t_2, \dots, t_D)}_{D \text{ token ids}} \;\longrightarrow\; \text{shards of } \sim 10^8 \text{ tokens, each a flat array of integers}
$$

Storage: $D$ tokens at the smallest integer width that holds $V$.

### Terms

- $V$ — vocabulary size; 131,072 here (production scale), 4,096 in the repo (M2's choice for a tiny corpus)
- $D$ — the total training token count; the quantity the scaling laws of Part 2 denote $D$
- **shard** — one file-sized piece of the token stream; the unit of storage, shuffling and streaming
- **streaming** — reading shards sequentially during training instead of loading the corpus into memory; mandatory when the corpus is terabytes
- **epoch** — one full pass over the corpus; at $D$ tokens drawn from a larger pool, this run makes less than one

### If removed

Without pre-encoding, tokenisation becomes a per-step cost in the accelerators' critical path (work they must wait on before continuing) and throughput is set by CPUs, not accelerators. Without sharding, the stream is one multi-terabyte file — unshardable across data-parallel readers, unresumable mid-file after a failure. Without freezing the tokeniser, there is no run: the first checkpoint written under one vocabulary cannot be resumed under another.

### Example

The crossing's 1.6T tokens at $V = 131{,}072$: ids need 17 bits, so 4-byte integers in practice — $1.6 \times 10^{12} \times 4 \approx 6.4$ TB on disk (the repo's $V = 4{,}096$ fits 2-byte ids, halving this). At roughly 4 characters per token for English `[ESTIMATE]`, the text behind it was ~6.4 trillion characters. Cut into ~16,000 shards of 100M tokens each, replicated near the cluster. The hold is sealed: from here on, the run sees only integers. *In the repo: `prepare_fineweb.py` does exactly this — learns a fresh 4,096-entry tokeniser from a FineWeb-Edu slice with M2's `tokeniser.py` unchanged, then encodes the documents once into `data_fw/train.bin` and `data_fw/val.bin` in M2's uint16 stream format, every 200th document going to validation (build Stage 1).*

---

*Part 1 ends with provisions sealed: 1.6T tokens on disk, mix frozen, tokeniser frozen. Part 2 is the decision that was actually made first — how big a ship to build for this much fuel.*

---

# Part 2 — The manifest: scaling laws

The deepest part of the chapter. One fixed budget buys a trade: a bigger model reading less text, or a smaller model reading more. The trade is governed by a measured law regular enough to plan hundred-million-dollar runs with — and regular enough that the build will reproduce it with four runs on one rented accelerator.

```mermaid
flowchart LR
    C[Fixed compute budget C] --> N[Choose model size N]
    N --> D["Token count follows: D = C / 6N"]
    D --> L["Predicted loss L(N, D)"]
    L --> MIN{Minimise over N}
    MIN -->|compute-optimal| OPT[The Chinchilla point]
    MIN -->|shift smaller, longer| OVER[The overtrained point\nproduction's actual choice]
```

## Step 7 — The loss surface: L(N, D)

### Why

Before the manifest can be optimised, there has to be a function to optimise. The empirical discovery — the most consequential measurement in the field — is that the final loss of a well-trained transformer is predicted, across many orders of magnitude, by just two numbers: parameter count and training tokens. Architecture details, within reason, wash out; naval architecture matters far less than tonnage and fuel. The law's fitted form says the loss is an irreducible floor plus two shrinking penalties — one for finite capacity, one for finite reading.

> **Refresher — from M2 §10: the loss, and its units.** The training loss is cross-entropy: minus the natural logarithm of the probability the model assigned to the true next token, averaged over tokens. Its unit is the **nat** (natural-log units). Loss 2.0 means the model's average probability on the true token is $e^{-2.0} \approx 0.135$. Lower is better; zero is perfect prediction.

### Operation

$$
L(N, D) \;=\; E \;+\; \frac{A}{N^{\alpha}} \;+\; \frac{B}{D^{\beta}}
$$

with constants fitted from hundreds of training runs. The fit used throughout this chapter (the 2024 re-fit of the Chinchilla data — step 11 explains why the re-fit and not the original):

$$
E = 1.82, \quad A = 482.0,\ \alpha = 0.348, \quad B = 2085.4,\ \beta = 0.366
$$

The form is an empirical fit that works, not a derived theorem: additivity of the two penalties, and their power-law shape, are what the data supports over the measured range.

### Terms

- $L$ — final training loss, in nats per token, after a completed learning-rate schedule
- $N$ — parameter count (this fit counts all parameters, embeddings included; the convention matters at small $N$ and step 14 returns to it)
- $D$ — training tokens, Part 1's sealed total
- $E$ — the irreducible loss: the entropy of the text itself under this tokeniser and data distribution; no model reaches below it because the next token is genuinely uncertain
- $A/N^{\alpha}$ — the capacity penalty: what is lost because the model is finite
- $B/D^{\beta}$ — the data penalty: what is lost because the reading is finite
- $\alpha, \beta$ — the exponents: how fast each penalty shrinks; both near $\tfrac13$, meaning a 10× increase in either input shaves the matching penalty by a factor of $10^{0.35} \approx 2.2$
- **scaling law** — the field's name for this family of measured regularities: loss as a smooth, extrapolatable function of scale

### If removed

Without a predictive law there is no planning, only gambling: every run size is a fresh bet, and the only way to know what a 10× larger run yields is to pay for it. The law's existence is what turned "make it bigger" into an engineering activity with a budget sheet — and its specific shape (step 9) is what revealed that the field's biggest models of 2020–2022 were mis-built.

### Example

The crossing's manifest, priced: $N = 8\times10^9$, $D = 1.6\times10^{12}$.

$$
\frac{A}{N^{\alpha}} = \frac{482.0}{(8\times10^9)^{0.348}} = \frac{482.0}{2782} = 0.173, \qquad \frac{B}{D^{\beta}} = \frac{2085.4}{(1.6\times10^{12})^{0.366}} = \frac{2085.4}{29{,}116} = 0.072
$$

$$
L \;=\; 1.82 + 0.173 + 0.072 \;=\; 2.06 \text{ nats}
$$

Two readings worth staring at. The capacity penalty (0.173) is 2.4× the data penalty (0.072): this ship is small for its fuel — deliberately, as step 12 will justify. And both penalties together are a fifth of the floor $E = 1.82$: most of the remaining loss is the genuine unpredictability of text, which no budget removes. (The constants were fitted on a different corpus and tokeniser than the crossing's, so 2.06 is an illustration of the machinery, not a vendor-grade prediction — the build fits its own constants for exactly this reason.)

---

## Step 8 — The compute identity: C ≈ 6ND

### Why

The law of step 7 has two free inputs, but the manifest has one resource: compute. The bridge between them is an identity — the total floating-point work of a training run is almost exactly six operations per parameter per token. Fuel burned = 6 × tonnage × distance. This is what makes the allocation of step 9 a one-variable problem: fix the budget $C$, and choosing $N$ *is* choosing $D$.

> **Refresher — from M2 §2.6: forward FLOPs.** A FLOP is one floating-point operation; one multiply-add counts as two. M2 derived that a transformer's forward pass costs almost exactly $2N$ FLOPs per token — every weight participates in one multiply-add per token — plus an attention-scores term that is small until contexts get long. The repo's `accounting.py` computes both in closed form.

> **Refresher — from M2 §10: what backward costs.** Backpropagation walks the computation graph in reverse; for every matrix multiply in the forward pass it performs two (gradient with respect to the input, and with respect to the weights). Backward therefore costs about twice the forward pass — the "about 2×" already built into `accounting.py`'s training count.

### Operation

$$
C \;\approx\; \underbrace{(2 + 4)}_{\text{forward} + \text{backward}} \times N \times D \;=\; 6\,N\,D \quad \text{FLOPs}
$$

Omitted: the attention-score work, $12\,L_{\text{blocks}}\,T\,d$ per token at full context $T$ — at the crossing's shapes about 13% of $6N$ at the last position and roughly half that averaged over positions, which is why the convention ignores it below ~8k context. Conversion to the calendar:

$$
\text{wall time} \;=\; \frac{C}{n_{\text{gpu}} \times \text{peak} \times \text{MFU}}
$$

### Terms

- $C$ — total training compute, in FLOPs; the budget the whole chapter allocates
- $6 = 2 + 4$ — forward (one multiply-add per weight per token) plus backward (two matmuls for the forward's one)
- $n_{\text{gpu}}$ — accelerator count; **peak** — one accelerator's advertised dense throughput (an H100: $989 \times 10^{12}$ FLOP/s in bfloat16)
- **MFU** — model FLOPs utilisation: the fraction of paper speed actually achieved on useful model math; 35–45% is good at this scale `[ESTIMATE]`, and the gap is communication, memory stalls and restarts — Part 3's subject
- **GPU-hour** — one accelerator — a GPU (graphics processing unit), the accelerator family these runs use — for one hour; the unit rentals are priced in

### If removed

Without the identity, loss-versus-$(N, D)$ cannot be collapsed to loss-versus-money, and the scaling law stays a curiosity instead of a budgeting tool. Without the MFU correction, every schedule is optimistic by ~2.5×: the difference between paper speed and achieved speed is the difference between a 4-day plan and a 9-day crossing.

### Example

$$
C = 6 \times (8\times10^{9}) \times (1.6\times10^{12}) = 7.68\times10^{22} \text{ FLOPs}
$$

The engine room: 256 H100s at 989 TFLOP/s (tera-FLOP per second, $10^{12}$) peak and 40% MFU delivers $256 \times 9.89\times10^{14} \times 0.40 = 1.01\times10^{17}$ FLOP/s. Wall time $= 7.68\times10^{22} / 1.01\times10^{17} = 7.6\times10^{5}$ s $\approx$ **8.8 days** — call it 10–11 calendar days with failures and restarts. The bill: $256 \times 211\,\text{h} \approx 54{,}000$ GPU-hours; at October-2026 market rates ($2.2–3.3 per H100-hour on specialist clouds, median ≈ \$3.25) that is **\$120k–175k `[ESTIMATE]`** of accelerator time for the final run alone — before the experimentation multiple from the system section. *In the repo: `accounting.py flops_per_token` is this identity at exact precision; `scaling.py` uses it rather than $6ND$ so the build's tiny models are counted honestly.*

---

## Step 9 — Compute-optimal allocation: the ~20 tokens per parameter

> **Frozen at launch** — the allocation is the manifest; once the keel is laid, the fuel ratio is set.

### Why

Now the actual decision: for a fixed $C$, what split of tonnage and fuel reaches the lowest loss? Load too much cargo (parameters) and the ship cannot steam far enough (tokens) to use it; load too much fuel and a small hull wastes the crossing re-reading water it has already covered. Before 2022 the field's working answer — derived from the 2020 fit of step 10 — was "tonnage, overwhelmingly": GPT-3 carried 175B parameters just 300B tokens, under 2 tokens per parameter. The 2022 Chinchilla work redid the measurement properly and found the optimum at roughly **balanced scaling**: parameters and tokens should grow together, about 20 tokens per parameter — and proved it by training a 70B model on 1.4T tokens that beat a 280B model (Gopher) trained on the same compute. Half the field's flagship models were, at that moment, several times too large for their fuel.

### Operation

Minimise step 7's law subject to step 8's identity. Substitute $D = C/(6N)$:

$$
L(N) \;=\; E + A\,N^{-\alpha} + B\left(\frac{6N}{C}\right)^{\beta}
$$

Differentiate and set to zero:

$$
\frac{dL}{dN} \;=\; -\alpha A\,N^{-\alpha-1} \;+\; \beta B\,\frac{6^{\beta}}{C^{\beta}}\,N^{\beta-1} \;=\; 0
$$

> **Guided derivation.** From the line above, two or three mechanical steps — isolate $N^{\alpha+\beta}$, then read off $D_{\text{opt}} = C/(6N_{\text{opt}})$ and the ratio $D_{\text{opt}}/N_{\text{opt}}$ — reach the result. Close the gap before reading on; the worked closure is in the module's close file. The result:

$$
N_{\text{opt}} = G\left(\frac{C}{6}\right)^{\!a}, \qquad D_{\text{opt}} = G^{-1}\left(\frac{C}{6}\right)^{\!b}, \qquad a = \frac{\beta}{\alpha+\beta},\quad b = \frac{\alpha}{\alpha+\beta},\quad G = \left(\frac{\alpha A}{\beta B}\right)^{\frac{1}{\alpha+\beta}}
$$

With this chapter's constants: $a = 0.513$, $b = 0.487$, $G = 0.120$ — exponents within noise of $\tfrac12$ each, so $N_{\text{opt}}$ and $D_{\text{opt}}$ both grow like $\sqrt{C}$ and their **ratio is nearly constant: $D_{\text{opt}}/N_{\text{opt}} \approx 20$ tokens per parameter**, drifting only weakly with $C$.

### Terms

- $N_{\text{opt}}, D_{\text{opt}}$ — the loss-minimising split of the budget $C$; the **compute-optimal** (or **Chinchilla-optimal**) point
- $a, b$ — the allocation exponents; $a = b = \tfrac12$ is exactly balanced scaling, and the fit lands within noise of it
- $G$ — the constant that pins the absolute sizes once the exponents set the shape
- **tokens per parameter** — $D/N$, the one-number summary of an allocation; ~20 at the optimum, and the first number to compute when auditing any training claim

### If removed

Allocation reverts to the 2020–2022 state: flagship-scale budgets spent at 2 tokens per parameter, reaching losses a properly balanced run matches at a fraction of the cost. The error is invisible from inside a single run — the loss falls, everything looks healthy — which is why it persisted for two years across multiple labs and is only detectable against the law itself.

### Example

The crossing's budget, allocated optimally: $C/6 = 1.28\times10^{22}$, so

$$
N_{\text{opt}} = 0.120 \times (1.28\times10^{22})^{0.513} \approx 2.6\times10^{10} = 25.7\text{B}, \qquad D_{\text{opt}} = \frac{1.28\times10^{22}}{2.57\times10^{10}} \approx 498\text{B tokens}
$$

— ratio $498/25.7 \approx 19$ tokens per parameter. Predicted loss at the optimum, by step 7's arithmetic: $L = 1.82 + 0.115 + 0.110 = 2.04$ nats. The actual crossing (8B, 1.6T, 200 tokens per parameter) sits at 2.06 nats — **3.2× smaller than optimal, 3.2× more tokens, 0.02 nats worse, same bill.** That 0.02-nat gap being so small is not sloppiness; it is the whole subject of step 12.

---

## Step 10 — Why 2020 got it wrong: Kaplan versus Chinchilla

### Why

The first scaling-law paper (2020, Kaplan et al.) fit the same kind of data and concluded $N_{\text{opt}} \propto C^{0.73}$ — grow the ship aggressively, barely grow the fuel — and the field built GPT-3, Gopher and the 530B-parameter Megatron-Turing NLG (natural-language generation) on that advice. The disagreement with 2022's balanced answer is worth one short step because its causes are methodological, and they are the same traps the build must avoid in step 14. Two mattered most.

> **Refresher — from M2 §10: the learning-rate schedule.** The learning rate is the step size of each update. M2's recipe raises it linearly over a short warmup, then decays it along a cosine curve to about 10% of its peak at the planned final step. The loss keeps falling while the rate decays, so a run's loss is final only once its schedule has completed.

The 2020 runs compared models **mid-schedule**: the learning-rate schedule was not matched to each token budget, and a cosine schedule only delivers its final loss when it completes — so short-budget runs were scored by inflated interim losses, biasing the fit toward "more tokens don't help much". And the 2020 fit counted **non-embedding parameters only**, which at its small end (where embeddings are a large share of the model) bends the curve. Correct both — tune a completed schedule per budget, count consistently — and the 2022 balanced optimum comes out of the same kind of data.

### Operation

$$
\text{2020 fit: } N_{\text{opt}} \propto C^{0.73},\ D_{\text{opt}} \propto C^{0.27} \qquad \text{vs} \qquad \text{2022 fit: } N_{\text{opt}} \propto C^{0.49},\ D_{\text{opt}} \propto C^{0.51}
$$

### Terms

- **Kaplan fit** — the 2020 law; directionally right (scale wins), quantitatively wrong on allocation
- **mid-schedule loss** — a run's loss before its learning-rate decay completes; systematically above the loss the same budget reaches with a matched, completed schedule
- **parameter-counting convention** — total versus non-embedding $N$; immaterial at 8B, decisive at 5M (the build's smallest run is exactly in the danger zone)

### If removed

Skipping this step leaves the two published exponent sets as a bare contradiction, and leaves the build to rediscover both traps the expensive way: fit from unfinished schedules and the prediction for the fifth run misses high; mix counting conventions and the small models drag the exponent.

### Example

What the 2020 exponents would have ordered for the crossing's $C = 7.68\times10^{22}$: roughly a 60–70B-parameter ship on ~200B tokens `[ESTIMATE — anchoring the 2020 fit at GPT-3's own scale]`, about 3 tokens per parameter — a quarter of the fuel the 2022 optimum assigns, on a hull 2.5× the optimal and 8× the actual crossing's. Same bill, measurably worse model: that is what a wrong exponent costs.

---

## Step 11 — The replication dispute `[CONTESTED]`

### Why

A manifest is only as good as the scales the cargo was weighed on, and in 2024 someone re-checked the scales: the Chinchilla paper's own numbers were put under audit — the field's accounting practices applied to its most-cited result — and the audit is this module's objective 3. Besiroglu et al. (Epoch AI) reconstructed the underlying run data from the paper's figures and re-fit the parametric law (the paper's "Approach 3"). Findings: the originally published constants do **not** fit the paper's own data well; the reported confidence intervals were implausibly tight (consistent with a fitting procedure that had not converged); and — the substantive part — the original constants are internally inconsistent with the paper's other two estimation approaches. The re-fit constants are the ones this chapter has been using since step 7, which is why the dispute must be on the table: the chapter's numbers depend on whose fit is believed.

### Operation

The inconsistency, made numeric at the crossing's budget by step 9's formula:

$$
\text{original constants } (\alpha{=}0.34,\ \beta{=}0.28)\ \Rightarrow\ N_{\text{opt}} \approx 13\text{B},\ D_{\text{opt}} \approx 988\text{B} \;\; (\sim 76 \text{ tokens/param})
$$

$$
\text{re-fit constants } (\alpha{=}0.348,\ \beta{=}0.366)\ \Rightarrow\ N_{\text{opt}} \approx 25.7\text{B},\ D_{\text{opt}} \approx 498\text{B} \;\; (\sim 19 \text{ tokens/param})
$$

The paper's non-parametric approaches 1–2, and its own headline table, say ~20 — agreeing with the re-fit, disagreeing with the paper's own published parametric constants by a factor of four in the ratio.

### Terms

- **Approach 3** — Chinchilla's parametric fit of step 7's form; the disputed piece. Approaches 1–2 read the optimum directly off training curves without a parametric form, and are not in dispute
- **replication** — independent re-derivation of a published result from its data; here partially reconstructed from plots, which is itself a caveat
- **confidence interval** — the fitted constants' stated uncertainty; "implausibly tight" was the tell that the optimiser had not converged

### If removed

The chapter would be silently choosing a side — exactly what the module's standards forbid — and the reader would have no defence when the two constant sets, both citable, give conflicting plans.

### Example

Does it change any decision? Audit the crossing: under either constant set, step 12's logic still pushes the design below $N_{\text{opt}}$ and past $D_{\text{opt}}$, and the actual choice (8B / 1.6T) is comfortably on the overtrained side of **both** optima — so for this run, and for essentially all production runs, the dispute moves nothing. What it does change: how much to trust *any* published fitted constants without the data (including this chapter's — hence the build fits its own), and it is a worked demonstration that the claim-audit discipline of M0 applies to the field's most celebrated results, not just its press releases. The honest status line: the re-fit is broadly accepted and no substantive public rebuttal of it is known to this chapter; the ~20 tokens-per-parameter headline was never in danger, because it rested on the undisputed approaches too.

---

## Step 12 — Inference-aware overtraining: why production trains far past optimal

> **Frozen at launch** · **Budget line** — this step commits the final run's compute, the budget's second-largest consumer.

### Why

Step 9's optimum answers the wrong question. It minimises loss per training dollar — the right objective for a research result, the wrong one for a ship that will spend years in service after the crossing. Every token the model ever *serves* costs forward compute proportional to $N$ (the full arithmetic is M5's; the dependence on $N$ is all this step needs). A smaller model is cheaper every single day of its service life, and the loss surface near the optimum is **flat** — step 9's example already showed 3.2× off-optimal costing just 0.02 nats. So production deliberately sails under-tonnaged and over-fuelled: train a smaller $N$ on a larger $D$ at the same $C$, pay a sliver of loss, and collect the serving discount forever. The field's name for it is **overtraining**, and by 2024–2026 it is the norm, not the exception: Llama-3-8B was trained on 15T tokens — **1,875 tokens per parameter, roughly 90× the Chinchilla ratio**.

### Operation

Total lifetime compute, the quantity actually minimised:

$$
C_{\text{life}} \;=\; \underbrace{6\,N\,D}_{\text{training}} \;+\; \underbrace{2\,N\,D_{\text{serve}}}_{\text{inference}}
$$

The inference term is linear in $N$ with a coefficient set by $D_{\text{serve}}$, the tokens the model will ever serve — so the larger the anticipated service, the further below $N_{\text{opt}}$ the minimiser of $C_{\text{life}}$ at fixed quality sits.

### Terms

- $D_{\text{serve}}$ — lifetime served tokens: a forecast, and the softest number in the whole manifest
- $2ND_{\text{serve}}$ — forward passes only ($2N$ per token, step 8's refresher); serving has no backward pass
- **overtraining** — training past $D_{\text{opt}}$ at a given $N$; equivalently, choosing $N < N_{\text{opt}}$ for the budget
- **flat minimum** — the empirical shape of $L$ along the fixed-$C$ line near the optimum: large sideways moves cost little loss, which is what makes the trade cheap
- **inference-aware scaling** — the published extension of step 9 that minimises $C_{\text{life}}$; same machinery, one extra term

### If removed

Training at the loss-optimal point maximises the serving bill at a given quality. On the crossing's numbers that error costs multiple entire training budgets (below); at frontier scale it is the difference between a product with sustainable unit economics and one without — M12's territory, flagged here because the decision is made *here*, at launch, irreversibly.

### Example

Suppose the crossing's model serves $D_{\text{serve}} = 10$T tokens over its life `[ESTIMATE — a mid-sized deployment]`. Serving the **optimal** ship: $2 \times 25.7\text{B} \times 10^{13} = 5.1\times10^{23}$ FLOPs. Serving the **actual** ship: $2 \times 8\text{B} \times 10^{13} = 1.6\times10^{23}$. The saving, $3.5\times10^{23}$ FLOPs, is **4.6× the entire training budget** ($7.7\times10^{22}$) — bought for 0.02 nats of loss and zero extra training cost. One more discount the law cannot see: 8B parameters in 16-bit is 16 GB, which fits a single accelerator at serving time; 25.7B (51 GB) does not fit alongside its working memory, forcing multi-device serving — M5 prices what that costs. The 0.02-nat cheque is cashed at a very favourable exchange rate.

---

## Step 13 — Data-constrained scaling: when the fuel runs out

### Why

Steps 9 and 12 both assume more fuel can always be bought: overtraining pushes $D$ up 10–100×, and eventually the manifest demands more unique text than exists — the filtered high-quality pool is finite, and frontier budgets have already reached its scale. The question becomes: what is **repeated** fuel worth? The classical prior says repetition is dangerous — more epochs means overfitting, the curves every classical practitioner has watched. The measured answer at this scale is the opposite and is this module's objective 4: **up to about 4 epochs, repeated tokens are worth nearly as much as fresh ones**, with value decaying smoothly — not a cliff — as repetition climbs. The 2023 measurement (Muennighoff et al.) fits the decay with one constant, and the practical reading is that the data wall is real but sits several times further out than the unique-token count suggests.

### Operation

Repetition does not change the exponent $\beta$; it caps what $D$ may claim. Replace $D$ in step 7's law by an **effective** token count:

$$
D_{\text{eff}} \;=\; U \;+\; U\,R^{*}\!\left(1 - e^{-R/R^{*}}\right), \qquad R^{*} \approx 15.4 \ \text{(fitted)}
$$

Each successive epoch is worth a factor $\approx e^{-R/R^{*}}$ of a fresh one: 94% on the 2nd epoch, ~82% averaged over 4, ~7% marginal by the 40th.

### Terms

- $U$ — unique tokens available: the pool's true size
- $R$ — repetitions beyond the first pass ($R = 3$ means 4 total epochs)
- $R^{*}$ — the fitted decay constant, ~15.4 epochs: the "half-life" of repeated data's value
- $D_{\text{eff}}$ — what the repeated corpus is worth in fresh-token units; this, not raw $D$, enters the loss law
- **data-constrained regime** — training where $U$ binds and $R > 0$ is forced; the regime frontier runs entered around 2024–2025 `[ESTIMATE]`
- **epoch** — one full pass (Part 1, step 6); the classical "more epochs = overfitting" prior fails here because at this scale the model is far from memorising a trillion-token corpus

### If removed

Planning with raw $D$ when data repeats claims loss the run will not reach — the fifth-run prediction misses, the budget sheet lies. Planning with the classical one-epoch superstition wastes real capability: the step's example shows repetition recovering nearly all of a sizeable loss gap at zero data cost.

### Example

Stress the crossing's manifest: suppose only $U = 400$B unique tokens had survived Part 1's funnel, against the 1.6T budget — $R = 3$, four epochs. Effective fuel: $D_{\text{eff}} = 400\text{B} \times \left(1 + 15.4\,(1 - e^{-3/15.4})\right) = 400\text{B} \times 3.73 = 1.49\text{T}$. Loss by step 7: $L = 1.82 + 0.173 + 2085.4/(1.49\times10^{12})^{0.366} = 1.82 + 0.173 + 0.073 = 2.066$ nats — versus 2.062 with 1.6T fresh tokens, and versus **2.11** if superstition had stopped the run at one epoch of 400B. Four epochs recovered 0.044 of the 0.048-nat gap: repetition bought back 92% of the missing fuel's value, for free. (The real crossing, drawing 1.6T from a 15T pool, never needed this — but its 15T pool itself was someone's $U$.)

---

## Step 14 — Fitting a law from your own runs

### Why

Everything above used someone else's constants, and step 11 showed what trusting those can cost. The build's centre of gravity is fitting the law from scratch: four ships of four sizes on the same route, one curve through their losses, and a wager — the fifth, larger ship's loss, predicted before it sails. The protocol matters more than the curve-fitting, because every trap in it has already appeared in this chapter: unfinished schedules (step 10's first trap), counting conventions at small $N$ (its second), changed data or tokeniser between runs (Part 1's freezes, violated).

### Operation

Train sizes $N_1 < N_2 < N_3 < N_4$, geometrically spaced, each to the **same** token budget $D$ with a **completed** learning-rate schedule, identical data and tokeniser. Fit, in log space:

$$
L(C) \;=\; E' \;+\; k\,C^{-\gamma}, \qquad C_i = (\text{measured FLOPs/token})_i \times D
$$

then evaluate at $C_5$ and compare to the measured $L_5$. (With $D$ fixed this traces one slice of step 7's surface, not the compute-optimal frontier — the fit is of the same family and the extrapolation discipline is identical, at a protocol four runs can afford.)

### Terms

- $E', k, \gamma$ — the three fitted constants: floor, scale, exponent; four points is the minimum that makes the fit honest rather than decorative
- **geometric spacing** — each size a constant multiple of the last, so the points spread evenly in $\log C$; linear spacing bunches them and leaves $\gamma$ unidentified
- **measured FLOPs/token** — `accounting.py`'s exact count in place of $6N$: at 5M parameters the embedding table is most of the model, and the $6N$ shorthand quietly imports step 10's counting trap
- **held-out run** — the fifth, larger size, deliberately kept out of the fit so that it can test the prediction
- **signed error** — predicted minus measured $L_5$, sign kept: a systematic miss (all small models biased one way) and a noisy miss mean different things

### If removed

Objective 5 collapses to taking published constants on faith — the posture step 11 just spent a step dismantling. And without the protocol's constraints the fit silently inherits a 2020-style bias and the prediction misses with no indication why.

### Example

The crossing in miniature, exactly as the build runs it: minigpt at ≈5M, 15M, 45M and 110M parameters, each on the same FineWeb-Edu token budget with a completed cosine schedule and one frozen 4,096-entry tokeniser learned from FineWeb-Edu in Stage 1; four $(C_i, L_i)$ points; the fit; a written-down prediction for the held-out ≈235M run; then the run, and the signed error. The numbers are the reader's to produce — build Stages 2–5. *In the repo: `train_scaled.py` (the four-plus-one runs), `scaling.py` — `fit_power_law`, `predict` (which refuses to run once the held-out run exists) and `report` (the signed error).*

---

*Part 2 ends with the manifest signed: 8B parameters, 1.6T tokens, $7.7\times10^{22}$ FLOPs, ~9 days on 256 engines — and a predicted loss of about 2.06 nats to hold the run accountable to. Part 3 is the engine room: how 256 devices execute one training step.*

---

# Part 3 — The engine room: distributed training

One accelerator cannot hold the crossing's training state, let alone compute it on schedule. The run must be split across 256 devices — and every way of splitting creates communication that did not exist before. This part is an accounting exercise: first what must be stored (step 15), then the five axes along which work can be split, each priced by the bytes it moves (steps 16–20), then the plan that assigns each axis to the part of the network fast enough to carry it (step 21).

```mermaid
graph TD
    MEM[The memory bill:\n16 bytes per parameter + activations] --> WHY[One device cannot hold it]
    WHY --> DP[Data parallel:\nsplit the batch]
    WHY --> SH[Memory sharding:\nsplit the training state]
    WHY --> TP[Tensor parallel:\nsplit each matrix]
    WHY --> PP[Pipeline parallel:\nsplit the layers]
    WHY --> EP_SP[Expert + sequence parallel:\nsplit experts / the sequence]
    DP --> PLAN[The 3D plan:\neach axis on the link that can afford it]
    SH --> PLAN
    TP --> PLAN
    PP --> PLAN
    EP_SP --> PLAN
```

## Step 15 — The memory bill: what training one copy costs

### Why

Before any engine can be assigned work, the harbourmaster weighs the cargo. Serving a model needs only its weights; *training* it needs, per parameter, a small warehouse — and the inventory follows directly from the training machinery M2 §10 taught.

> **Refresher — from M2 §10: what AdamW carries.** AdamW keeps two running statistics per parameter: $m$, the momentum (an average of recent gradients), and $v$, the average of recent squared gradients, used to scale each parameter's step individually. Both are the same size as the parameters themselves and persist for the whole run.

Training at scale runs the model math in **bfloat16** (bf16, a 16-bit floating-point format — step 25 covers why it is safe), but the optimiser's bookkeeping stays in 32-bit: tiny updates accumulated into a 16-bit weight round away to nothing, so a 32-bit **master copy** of the weights is kept and updated, with the 16-bit working copy re-derived from it. The bill below is the standard mixed-precision inventory. The second line of the bill — **activations** — is different in kind: it scales not with the model but with the tokens in flight, because (M2 §10) the backward pass needs the forward pass's intermediate values, all of them, held until used.

### Operation

Per parameter, the fixed state:

| item | precision | bytes/param | the crossing (8B) |
|---|---|---|---|
| working weights | bf16 | 2 | 16 GB |
| gradients | bf16 | 2 | 16 GB |
| Adam $m$ | fp32 | 4 | 32 GB |
| Adam $v$ | fp32 | 4 | 32 GB |
| master weights | fp32 | 4 | 32 GB |
| **total fixed state** | | **16** | **128 GB** |

Plus activations, scaling with tokens per device per step:

$$
\text{activation bytes} \;\approx\; (\text{tokens in flight}) \times L_{\text{blocks}} \times c\,d \qquad c \approx 34 \text{ bytes per hidden unit per layer [ESTIMATE]}
$$

**Activation recomputation** trades this memory for compute: store only each block's input, re-run the forward inside the backward, at roughly one extra forward pass (~33% more FLOPs) for near-elimination of the term.

### Terms

- **bfloat16 (bf16)** — a 16-bit float with fp32's exponent range and less precision; the training workhorse format
- **fp32** — standard 32-bit floating point; where the optimiser's arithmetic lives
- **master weights** — the fp32 copy that actually receives updates; the bf16 copy is derived from it each step
- **mixed precision** — this split: fast math in 16 bits, bookkeeping in 32
- **activations** — every intermediate tensor the backward pass will need; the per-token cost of being mid-step
- **activation recomputation** (also "activation checkpointing") — recompute instead of store; the standard lever when activations, not state, are what overflows
- $c$ — the per-layer constant; ~34 bytes covers the block's main intermediates with attention computed memory-efficiently, more if attention scores are stored

### If removed

Nothing is removed so much as discovered: run the inventory and the crossing's single-device plan is dead on arrival — the fixed state alone is 128 GB against an 80 GB device. Skip the inventory and the discovery happens at launch, as an out-of-memory crash on step one. Every axis in the rest of Part 3 exists to make this bill payable.

### Example

The crossing: fixed state **128 GB** — 1.6× one H100's entire memory, before a single token is processed. Activations: one 4,096-token sequence at $d = 4096$, 32 blocks, $c \approx 34$: $4096 \times 32 \times 34 \times 4096 \approx 18$ GB per sequence in flight `[ESTIMATE]` without recomputation. The per-step workload from Part 2 — 4.19M tokens per step — is a thousand such sequences. The bill cannot be paid by one engine; the next five steps are the ways to split it.

---

## Step 16 — Data parallelism: split the batch

### Why

The most natural split: give every engine the whole blueprint and a different share of the fuel. Each of $k$ devices holds a full copy of the model and training state, processes its own slice of the batch, and — here is the catch — must end every step with **identical** weights, or the copies drift into $k$ different models.

One fact makes the split legal, and it is worth stating because everything in this step rests on it: the batch loss is an average over the batch's tokens, and differentiation is linear, so **the gradient of the batch is the average of the per-slice gradients**. A batch may therefore be cut across machines, each computing the gradient of its own slice, and the averaged result is mathematically identical to what one machine would have computed on the whole batch — provided the averaging happens before anyone updates.

That averaging is the communication: an **all-reduce** — a collective operation after which every participant holds the sum (here, mean) of everyone's tensor — over the full gradient, every step, forever. Its saving grace is overlap: gradients for the last layers are finished while earlier layers are still in backward, so the averaging hides underneath computation that was happening anyway.

### Operation

Device $i$ computes $g_i$ on its slice; then

$$
\bar g = \frac{1}{k}\sum_{i=1}^{k} g_i \quad \text{(all-reduce)}, \qquad \text{every device applies the same AdamW step with } \bar g
$$

Ring all-reduce cost per device: $2\,\frac{k-1}{k}\times(\text{payload bytes}) \approx 2 \times \text{payload}$, independent of $k$.

### Terms

- $k$ — the data-parallel degree: how many full replicas
- **all-reduce** — the collective: everyone contributes a tensor, everyone receives the elementwise sum; the primitive this whole part is priced in
- **ring all-reduce** — the standard implementation: devices pass chunks around a ring; total bytes through each device's links ≈ 2× the payload, regardless of ring size
- **payload** — here the gradient: 2 bytes/param in bf16
- **overlap** — running the all-reduce on already-finished layer gradients while backward continues; what keeps the cost off the critical path

### If removed

No split of the batch at all: one device grinds through 4.19M tokens per step and the crossing takes 256× longer — about six years. Keep the split but drop the all-reduce, and the 256 copies silently diverge within steps; the "model" at the end is 256 disagreeing checkpoints.

### Example

If the crossing ran pure data parallelism (ignore, for this step, that the state does not fit): payload = 16 GB of bf16 gradients, so ≈ 32 GB through each device's network links per step. Across the between-node links — 400 Gb/s ≈ 50 GB/s per device on a standard H100 cluster — that is 0.64 s. Compute per step: $4.19\text{M}/256 = 16{,}384$ tokens per device × 48 GFLOPs/token (giga-FLOPs, $10^9$; that is $6N$) ÷ 396 TFLOP/s effective ≈ 2.0 s. Communication is a third of compute and overlappable behind backward — data parallelism is cheap here, which is why it is the axis every plan uses most of. What it does not do: reduce the 128 GB per-device bill by one byte. That is the next step's job.

---

## Step 17 — Memory sharding: ZeRO and FSDP

### Why

Step 16's replicas are wasteful in an exact, fixable way: all $k$ engines carry identical copies of the same 128 GB of state, yet at any moment each device only *needs* the piece it is currently working on. **Sharding** keeps one copy of the training state, cut into $k$ shards across the data-parallel group, and materialises pieces on demand: parameters are **all-gathered** just before use and freed just after; gradients are **reduce-scattered** so each device keeps only the shard it owns; the optimiser update runs shard-locally. The idea is named **ZeRO** (Zero Redundancy Optimizer) in its original form and **FSDP** (Fully Sharded Data Parallel) in PyTorch's implementation, with three escalating stages: shard the optimiser states only (stage 1), plus gradients (2), plus the parameters themselves (3). The price is communication volume — the step's traffic rises by about half — and the reward is dividing the dominant memory term by $k$.

### Operation

Per-device fixed state at data-parallel degree $k$ (bytes per parameter):

$$
\text{stage 1: } 2 + 2 + \tfrac{12}{k} \qquad \text{stage 2: } 2 + \tfrac{14}{k} \qquad \text{stage 3: } \tfrac{16}{k}
$$

Communication per device per step, in payload-multiples of the parameters: plain data parallelism ≈ 2 (one all-reduce); stage 3 ≈ 3 (all-gather for forward + all-gather for backward + reduce-scatter of gradients) — **1.5× the traffic for 1/k the memory**.

### Terms

- **shard** — one device's $1/k$ slice of a tensor (same word as Part 1's data shards; same meaning, different object)
- **all-gather** — the collective that reassembles a full tensor from everyone's shards, on everyone
- **reduce-scatter** — the collective that sums everyone's tensors and leaves each device holding one shard of the sum; an all-reduce is exactly an all-gather after a reduce-scatter, which is why the cost accounting is comparable
- **ZeRO stage 1 / 2 / 3** — optimiser states sharded / + gradients / + parameters
- **FSDP** — PyTorch's native stage-3 implementation; the name to reach for in code

### If removed

Without sharding, data parallelism's memory bill is step 15's full 128 GB per device no matter how many devices join — the axis scales compute but never memory, and the crossing's state still fits nowhere. Sharding is what lets the *cheap* axis (step 16) also carry the memory problem, shrinking how much of the expensive axes (steps 18–19) the plan is forced to buy.

### Example

The crossing's state across a data-parallel group, per device:

| | $k=8$ | $k=64$ | $k=256$ |
|---|---|---|---|
| plain replicas | 128 GB | 128 GB | 128 GB |
| stage 1 | 44 GB | 33.5 GB | 32.4 GB |
| stage 3 | 16 GB | 2 GB | 0.5 GB |

At stage 3 over all 256 devices the whole fixed state is half a gigabyte per device — the memory problem simply dissolves, at 1.5× step-16 traffic (≈ 48 GB through each device's links per step, ≈ 0.96 s at 50 GB/s, still overlappable behind 2.0 s of compute). Why the chapter does not stop here: materialising every layer's parameters over the between-node network every step is latency-exposed at larger models and longer rings `[ESTIMATE — where the line sits depends on topology]`, and some tensors are better split once, permanently, close to the silicon. That is tensor parallelism.

---

## Step 18 — Tensor parallelism: split each matrix

### Why

> **Refresher — from M2 §2: the block's matrices.** Each of the $L$ blocks has two sub-layers that read the residual stream and add their output back. Attention projects the activations through query, key and value matrices split across heads, mixes positions by softmax-weighted averaging, and projects back through an output matrix $W_O$. The feed-forward multiplies by matrices up to width $d_{\text{ff}}$ (gate and up), applies a nonlinearity, and multiplies by a down-projection back to width $d$. Every one of these is a (tokens × $d$) activation matrix times a weight matrix.

The previous axes split the *data* or the *storage*; this one splits the *arithmetic* itself. Each weight matrix is cut across $t$ devices — one engine turning one crankshaft, each device permanently owning a slice of every layer — and the layer's output is reassembled on the fly. The standard cut (from the Megatron work) is chosen so reassembly is rare: split the feed-forward's first matrices by columns and its last by rows, and one matched pair needs only a single all-reduce at the block's exit; attention splits by heads the same way. The defining property, and the cost: that all-reduce carries **activations**, it sits on the **critical path** (the next layer cannot start without it, so nothing hides it), and it happens **every block, every microbatch, forward and backward**. Tensor parallelism is therefore the axis most sensitive to link latency and bandwidth — it lives or dies by the quality of the wire.

### Operation

Per block, per microbatch: 2 all-reduces in forward (one after attention, one after the feed-forward), 2 in backward. Payload per all-reduce = the activation tensor, $b_{\mu}\, T\, d \times 2$ bytes; ring cost ≈ 2× payload through each device's links. Per device per microbatch:

$$
\text{bytes} \;\approx\; 4 \text{ all-reduces} \times L_{\text{blocks}} \times 2 \times (b_{\mu}\, T\, d \times 2)
$$

Memory: weights, gradients, optimiser state *and* activations all divide by $t$.

### Terms

- $t$ — the tensor-parallel degree: how many devices share each matrix
- $b_{\mu}$ — the microbatch: the number of sequences in one forward/backward pass (defined properly in step 19; here it sets the activation payload)
- **column/row split** — the Megatron pairing that defers reassembly to one sync per sub-block instead of one per matrix
- **critical path** — work the next operation must wait for; communication here cannot overlap with compute the way step 16's could
- **NVLink** — the intra-node interconnect: ~900 GB/s per H100, ~18× the between-node links; the wire tensor parallelism is built for

### If removed

Then every full weight matrix, and every microbatch's full activations, must fit where they are computed. At 8B that is survivable with sharding and recomputation; at 70B+ the *activations of a single layer at a real microbatch* outgrow one device, and no amount of ZeRO (which shards storage, not the arithmetic of one matmul) fixes it. Tensor parallelism is the axis that makes individual layers computable at all — the reason it appears in essentially every frontier plan despite being the most expensive per byte.

### Example

The crossing at $t = 8$, microbatch $b_{\mu} = 4$ sequences of 4,096 tokens: payload per all-reduce $= 4 \times 4096 \times 4096 \times 2 = 134$ MB; per device per microbatch $\approx 4 \times 32 \times 2 \times 134\text{MB} \approx 34$ GB of activation traffic — per microbatch, with 32 microbatches per step coming in step 19. On NVLink at 900 GB/s: ~38 ms per microbatch, tolerable beside its ~250 ms of compute. On the 50 GB/s between-node links the same traffic takes ~0.7 s per microbatch — communication would *exceed* compute ~3×, on the critical path, unhideable. One table, one conclusion: **tensor parallelism stays inside the node**, which on an 8-GPU node caps $t$ at 8 — and that constraint, not preference, is what forces the next axis to exist.

---

## Step 19 — Pipeline parallelism: split the layers

### Why

With $t$ capped at 8 by the wires, a model too large for one node must be cut the remaining way: **by depth**. Stage 1 holds the first group of blocks, stage 2 the next, and a sequence flows through the stages like a hull moving down a slipway. The communication is wonderfully cheap — each stage hands its neighbour one activation tensor per microbatch, point to point, no collective — but the naive version has a scheduling disease: while stage 1 processes the batch, stages 2–4 stand idle, then stage 1 idles while the rest work. The fix is to cut the batch into $m$ **microbatches** and stream them, so all stages work at once on different microbatches — and the residual idleness, the **bubble**, shrinks as $m$ grows. The bubble is pipeline parallelism's defining cost, exactly as the per-block all-reduce was tensor parallelism's.

### Operation

With $p$ stages and $m$ microbatches per step, each stage is busy for $m$ microbatch-slots out of $m + p - 1$:

$$
\text{bubble fraction} \;=\; \frac{p-1}{m+p-1}
$$

Communication per stage boundary: one activation tensor ($b_{\mu} T d \times 2$ bytes) forward and one gradient tensor of the same size backward, per microbatch — point to point.

### Terms

- $p$ — pipeline stages; each holds $L_{\text{blocks}}/p$ consecutive blocks and that slice's state
- $m$ — microbatches per optimiser step; the batch is their union, and gradients accumulate across them before the step (step 16's averaged gradient, assembled in instalments)
- **bubble** — the start-up and drain idleness: the first $p-1$ slots before the last stage has work, mirrored at the end
- **point to point** — one sender, one receiver; no collective, so bandwidth-light and tolerant of slow links
- **microbatch accounting** — $m \times b_{\mu} \times T$ tokens per replica per step; the quantity that must reconcile with Part 2's batch size

### If removed

Without pipelining (and with $t$ capped), every device must hold its full share of *all* layers — for the crossing survivable, for a 70B+ model not, and even at 8B the plan below uses it to keep sharding traffic off the slow links. Without microbatching — $m = 1$ — the bubble is $\frac{p-1}{p}$: at $p = 4$, three-quarters of the engine room idle, a 4× cost increase from scheduling alone.

### Example

The crossing at $p = 4$ stages of 8 blocks, $m = 32$ microbatches: bubble $= \frac{3}{35} = 8.6\%$ — nine percent of the engines' time spent waiting at the slipway's ends, a real but acceptable tax inside the 40% MFU budget. Boundary traffic: 134 MB per microbatch per boundary (step 18's tensor, same shapes), $32 \times 134\text{MB} \approx 4.3$ GB per step per boundary — a hundredth of tensor parallelism's per-step appetite, comfortable on 50 GB/s between-node links. The pattern is now visible: **pipeline crosses nodes because it can afford slow wires; tensor cannot.**

*In the repo: `train_scaled.py --micro-batch-tokens` — the microbatch half of this step without the pipeline: one batch pushed through forward and backward in chunks, gradients accumulating, one optimiser step (tested identical to the unchunked step); it is what fits s110m's batch into a laptop's memory.*

---

## Step 20 — The remaining axes: expert and sequence parallelism

### Why

Two axes complete the set, each tied to an architecture choice the crossing's dense 4k-context model does not make — covered briefly because any plan audit will meet them.

> **Refresher — from M2 §8: mixture-of-experts.** A mixture-of-experts layer replaces one feed-forward block with many ("experts"), a learned router sending each token to its top one or two. Parameters multiply; compute per token does not — that was M2's memory-versus-compute point.

**Expert parallelism** places different experts on different devices: since each token computes in only one or two experts, the natural split is by expert — but now every token must physically travel to its expert's device and back. The communication is an **all-to-all** (every device sends a different slice to every other device), twice per expert layer (dispatch and combine), per microbatch, with volume set by the tokens routed — and routing is data-dependent, so load imbalance (one popular expert's device saturating while others idle) is the characteristic failure, managed by the load-balancing losses M2 §8 named. **Sequence parallelism** (long-context training's axis, also called context parallelism) splits the *sequence itself* across devices — tokens 1–8k on one device, 8k–16k on the next — which is forced at contexts where even one sequence's activations overflow a device; attention then needs each device to see others' keys and values, arranged as a ring that passes key/value blocks around while computation proceeds (**ring attention**).

### Operation

$$
\text{expert: } 2 \text{ all-to-alls per expert layer per microbatch, volume} \approx \text{routed-token activations}; \qquad \text{sequence: ring passes of } K, V \text{ blocks, volume} \approx \tfrac{\text{seq-shard } KV \text{ bytes}}{\text{step}} \times (\text{ring length} - 1)
$$

### Terms

- **expert parallelism** — experts sharded across devices; the token-routing all-to-all is its signature cost
- **all-to-all** — the collective where every device exchanges distinct data with every other; the most network-topology-sensitive primitive in the set
- **sequence (context) parallelism** — the sequence dimension sharded across devices; mandatory once per-sequence activations outgrow a device
- **ring attention** — the overlap scheme: pass key/value blocks around the ring while attending to the block in hand
- **KV** — key/value: the attention keys and values of M2 §7, here the per-device shard of them that travels the ring

### If removed

A mixture-of-experts model without expert parallelism must replicate *all* experts everywhere — forfeiting exactly the parameter scaling the architecture was chosen for. A 1M-token-context run without sequence parallelism cannot execute one forward pass: step 15's activation line, at that $T$, exceeds any single device by itself.

### Example

Neither axis boards the crossing: the model is dense (no experts to shard) and 4,096-token sequences fit comfortably per device (step 15's 18 GB, and less with recomputation). The audit habit the step leaves behind: when a frontier plan is described as "TP8, PP16, EP64, DP across the rest" — tensor-, pipeline- and expert-parallel degrees 8, 16 and 64, data parallelism over the remaining devices — each term is now a priced object — and the one bearing the all-to-all is the one to ask the network questions about.

---

## Step 21 — Picking the plan: topology decides

> **Frozen at launch** — the plan is wired into every checkpoint's sharding layout; changing it mid-run means a reshard-and-restart.

### Why

Five axes, one cluster, and the deciding input is the one quantity that has appeared in every step so far: **what each wire can carry**. The engine room's network is two-tier — inside a node, 8 devices on 900 GB/s NVLink; between nodes, ~50 GB/s per device — an 18× cliff. The assignment rule falls straight out of steps 16–20's price list: the axis with the heaviest, least-hideable traffic gets the fastest wire, and so on down. Tensor parallelism (per-block activation collectives, critical path) takes NVLink; pipeline (light point-to-point) takes the slow links; data parallelism with sharding (heavy but overlappable) spreads over whatever remains. Then the plan is checked against the two budgets that have run through this whole part: memory per device (step 15's bill, divided by the plan) and time per step (compute versus the communication each axis adds).

### Operation

$$
t \times p \times k \;=\; n_{\text{gpu}}, \qquad \text{assign: } t \to \text{intra-node}, \quad p \to \text{inter-node}, \quad k \to \text{the rest, sharded}
$$

then verify: per-device state $\approx \dfrac{16 \text{ B/param} \times N}{t\,p\,(\text{and } /k \text{ for the terms ZeRO shards})}$ + activations $\le$ device memory, and per-step communication per axis $\le$ its link's budget.

### Terms

- $t, p, k$ — the degrees of tensor, pipeline, data parallelism; their product is the cluster
- **two-tier network** — the NVLink island inside each node versus the fabric between nodes; the 18× cliff that does the deciding
- **replica** — one full copy of the model as the plan arranges it: here $t \times p$ devices acting as one model, $k$ such copies
- **3D (or 4D/5D) parallelism** — the field's name for composing the axes; the dimension count is just how many axes are in use

### If removed

A plan chosen without the topology — say tensor parallelism stretched across nodes — runs: nothing crashes, the loss falls, and the step time is 3–5× what it should be `[ESTIMATE — step 18's arithmetic at the crossing's shapes]`. At the crossing's bill that is the difference between \$150k and half a million; at frontier scale, between a quarter and a year of calendar. Mis-planned parallelism is the most expensive invisible mistake in the field: the only symptom is an MFU number nobody is proud of.

### Example

The crossing's plan, assembled from this part's own numbers: $t = 8$ (one node per matrix-slice group — step 18 showed inter-node tensor traffic is ~3× compute), $p = 4$ (stages of 8 blocks across 4-node groups — step 19 priced the boundary at a comfortable 4.3 GB/step, bubble 8.6% at $m = 32$), $k = 8$ replicas of 32 devices each, ZeRO-1 over the replicas. $8 \times 4 \times 8 = 256$. ✓ Memory per device: fixed state $128/(8 \times 4) = 4$ GB, optimiser share further cut by $k$; activations at $b_{\mu} = 4$ per stage per microbatch ≈ 2.3 GB with up to $p$ microbatches in flight ≈ 9 GB; total ≈ 15 GB against 80 — fits with room for recomputation-free training `[ESTIMATE]`. ✓ Time per step: compute 2.0 s (step 16), tensor collectives ~38 ms × 32 microbatches ≈ 1.2 s on NVLink overlapped per-stage, pipeline bubble 8.6%, sharded-DP traffic 0.3 s equivalent behind backward — consistent with the 40% MFU the manifest assumed. ✓ The plan holds; the crossing can sail. *In the repo: nothing — the build's models fit one device whole, which is precisely why its four runs are affordable; this step is the part of the chapter that only arithmetic, not the build, can teach at reader scale.*

---

*Part 3 ends with the engine room wired: 8-way tensor inside each node, 4 pipeline stages, 8 sharded replicas, 40% of paper speed expected. Part 4 boards the ship: the run itself, and the humans watching it.*

---

# Part 4 — The watch: the run from inside

Everything so far was decided at the dock. The run itself is days of a loss curve falling, punctuated by anomalies — and the discipline of this part is that every anomaly has a name, a meaning, and a prescribed action, decided before sailing, because 3 a.m. is no time to design procedure.

```mermaid
stateDiagram-v2
    [*] --> Warmup: launch
    Warmup --> Steady: schedule at peak
    Steady --> Spike: loss jumps
    Spike --> Steady: skip batch / lower LR
    Spike --> Rollback: no recovery
    Rollback --> Steady: resume from checkpoint
    Steady --> Failed: hardware failure
    Failed --> Steady: swap node, resume
    Steady --> Anneal: final 10%
    Anneal --> [*]: budget spent - final checkpoint
```

## Step 22 — Launch: the first thousand steps

### Why

Leaving harbour is the manoeuvre most likely to end on the rocks, and the recipe already knows it.

> **Refresher — from M2 §10: the training recipe.** AdamW with $\beta = (0.9, 0.95)$, weight decay 0.1 on matrices and none on norm gains, gradient clipping at 1.0, and a learning-rate schedule of **linear warmup** (roughly the first 1–2% of steps) rising to a peak that shrinks with model size, then **cosine decay** to ~10% of peak. M2's reason for warmup: at initialisation the loss surface's curvature is misleading and Adam's running statistics ($m$, $v$) are garbage estimated from a handful of batches; full-size steps taken then can wound the model in ways the rest of the run never heals.

At cluster scale nothing about this changes except the stakes and one addition: the first thousand steps are also the **shakedown** — the one window where the crew verifies the *machinery* rather than the model. Throughput against step 21's plan, memory headroom against step 15's bill, loss against a known reference curve for the first few hundred steps. A run that is 15% slow at step 500 will be 15% slow at step 380,000; the only cheap moment to find out is now.

### Operation

$$
\eta(s) = \eta_{\text{peak}}\cdot\frac{s}{s_w} \ \ (s < s_w), \qquad \eta_{\text{peak}} \approx 3\times10^{-4} \text{ at 8B [ESTIMATE]}, \qquad s_w \approx 2{,}000 \text{ of } 381{,}000 \text{ steps}
$$

### Terms

- **shakedown** — the deliberate early window for verifying throughput, memory and loss trajectory against plan; a sea-trial run inside the real run
- $s_w$ — warmup steps; $\eta_{\text{peak}}$ — peak learning rate, the recipe table's size-dependent row
- **reference trace** — a prior run's (or the small-scale sweep's) loss-versus-steps curve; the earliest detector of "configured wrong" as opposed to "unlucky"

### If removed

Launching at full learning rate reproduces M2's exercise-6 divergence — the loss running away to infinity — at 256-GPU prices. Skipping the shakedown converts cheap step-500 discoveries into expensive step-100,000 ones — the MFU shortfall, the memory leak, the mis-set flag all surface eventually, having first consumed budget.

### Example

The crossing launches: warmup to $3\times10^{-4}$ over 2,000 steps (~70 minutes). By step 500 the watch has three verdicts: 2.05 s/step against the plan's 2.0 `[ESTIMATE]` ✓; 68 GB peak memory per device against the 80 GB ceiling ✓; loss fallen from $\ln(131072) = 11.8$ nats at initialisation (M2 §10's init check, now at a 128k vocabulary) through 7.2 and falling on the reference trace ✓. The ship is answering her helm; the watch rotation begins.

---

## Step 23 — The signals, and the action each one triggers

### Why

A bridge has few instruments, deliberately: a watchstander monitors five dials well or fifty badly. The run's telemetry reduces to a handful of signals, each with a healthy range, a known failure signature, and a pre-agreed action — this module's objective 8, and the content is exactly the table below. The design principle: every signal is cheap to compute every step, and every action is rehearsed before launch.

### Operation

| signal | healthy | anomaly | what it means | action |
|---|---|---|---|---|
| training loss | falling on the reference trace | jump of ≫ batch noise | spike: bad batch and/or instability | step 24's ladder |
| | | NaN / Inf | divergence or numeric overflow | rollback, lower peak LR |
| | | flat from step 0 | wiring bug (data, targets, LR) | halt; this is not a training problem |
| validation loss | tracks training loss | gap widening | memorising the stream (rare at <1 epoch; check shard shuffling) | audit data order |
| gradient norm | well under the clip (1.0), occasional spikes | sustained at the clip | every step truncated: instability brewing | lower LR; inspect recent data |
| activation / logit statistics | drifting slowly | max logit or layer norms growing steadily | the slow-motion precursor of divergence | intervene *before* the loss shows it |
| throughput (tokens/s, MFU) | flat at plan | sagging | a sick node, a fragmenting network, a stalling data loader | locate and swap hardware |
| hardware health | step 26's failure rate | rising error rate on one node | failing device; worst case, silent wrong arithmetic | drain and replace the node |

### Terms

- **reference trace** — step 22's comparison curve; "anomalous" is always relative to it
- **validation loss** — the loss on held-out text the model never trains on (M2's val loss); training loss that falls while validation loss does not is the model memorising
- **batch noise** — the normal step-to-step loss jitter from random batch composition; the unit spikes are measured against
- **gradient norm** — the clipped global norm M2's loop already logs; the single best one-number health summary
- **logit statistics** — e.g. the maximum output logit: unbounded logit growth is a known instability signature, visible before the loss moves
- **silent data corruption** — a failing device computing *wrong numbers without erroring*; the nastiest entry on the board because no dial points at it directly

### If removed

An unwatched run fails at the worst possible resolution: discovered days later, diagnosed never. The specific catastrophe each row prevents: budget burned past an unnoticed divergence (row 2), a wiring bug trained to completion (row 3), a sick node silently poisoning gradients shared — by step 16's all-reduce — with every healthy device (last row).

### Example

The crossing's log, day 4: gradient norm pinned at 1.0 for 40 consecutive steps while loss still falls — the brewing-instability signature, second row from the ladder's bottom. Action per the table: peak LR dropped 30%; the norm settles to 0.6 within 200 steps; the loss trace rejoins the reference inside the hour. Total cost: one intervention, zero rollbacks — the dial read early is the cheap one. *In the repo: `train.py` already logs three of these — loss, grad_norm, tokens/s — every `--log-every` steps; the build's Stage 3 runs are watched with the same table at laptop scale.*

---

## Step 24 — Spikes, and what actually kills runs

### Why

Storms at sea: **loss spikes** — the loss jumping sharply over a few steps — are routine in large runs and mostly survivable; the watch's job is grading them. The mechanism, to the field's best understanding `[ESTIMATE — spike dynamics are only partly understood]`, is an interaction: a rare, unlucky stretch of data meets an optimiser state primed for instability (step 23's growing logits and pinned norms), and the update briefly wrecks more than it fixes. The response is a ladder of escalating cost: wait (most spikes self-heal in tens of steps); **skip** — roll back a few hundred steps and resume with the offending batches skipped, which works because the data order, not the data, was the trigger; lower the peak learning rate and continue; and, rarely, accept a permanent scar. What actually *kills* runs is duller than storms: NaN divergences that no rollback-and-lower-LR cures (a configuration wrong at launch), data pipeline bugs discovered mid-run (a mis-sharded corpus, a tokeniser mismatch — Part 1's freezes, violated), broken *resume* logic that corrupts state on the first real failure, and storage or orchestration faults. The sea is survivable; the shipyard's mistakes are not.

### Operation

$$
\text{spike ladder: } \text{wait} \;\to\; \text{rollback } + \text{ skip data} \;\to\; \text{lower } \eta_{\text{peak}} \;\to\; \text{accept the scar}
$$

### Terms

- **loss spike** — a sharp, fast loss rise against the reference trace; graded by whether it self-heals
- **rollback** — resume from a recent checkpoint (step 26's product) with a changed condition — usually the data order
- **skip** — the changed condition: advancing the data stream past the batches at the spike
- **scar** — a permanent small offset in the loss trace after recovery; logged, lived with
- **divergence** — the non-recoverable case: loss to NaN or runaway growth; a launch-configuration verdict, not weather

### If removed

A watch with no spike procedure improvises: the two symmetric failure modes are panic (rolling back a healthy run that would have self-healed, burning step 26's arithmetic for nothing) and denial (riding a divergence for two days because "it recovered last time"). The ladder exists so that neither 3 a.m. judgment is made at 3 a.m.

### Example

The crossing, day 6: loss jumps 0.4 nats in 30 steps — far beyond batch noise. Rung one: thirty minutes' wait; it crests and starts falling, but settles 0.05 nats above the reference. Rung two: rollback to the checkpoint 1.4 hours back (step 26 set that cadence), resume with a 2,000-step data skip; the trace rejoins the reference. Cost: ~1.5 hours × 256 GPUs ≈ 380 GPU-hours, about 0.7% of the voyage — the price of weather, pre-paid by the checkpoint cadence.

---

## Step 25 — Reduced precision: what runs in 16 bits, what must not

### Why

Step 15's bill already assumed the trick this step makes explicit: the engines run on thinner fuel than the bookkeeping. All the matrix math — forward, backward — runs in **bfloat16**, halving memory traffic and roughly doubling matmul throughput on tensor-core hardware; everything *cumulative* stays in fp32. The dividing principle is one sentence: **a single operation can afford rounding; a million accumulated operations cannot.** So the fp32 island holds the master weights and Adam's $m, v$ (a tiny per-step update added into a running value — the textbook accumulation hazard), plus the loss and normalisation reductions (the repo's `RMSNorm` already sums squares in fp32 — the same principle at minigpt scale). The format choice within 16 bits is about *range*: bf16 keeps fp32's exponent and sacrifices precision, so it absorbs training's wild dynamic range without the overflow management its predecessor fp16 (standard IEEE half precision) required (fp16 training needs **loss scaling** — multiplying the loss so small gradients survive, then dividing back — a knob bf16 retired). The frontier's current edge is **fp8** on H100-class hardware for the matmuls themselves, with per-tensor scaling factors maintained on the fly — the same principle, one notch thinner, still banking accumulations in higher precision `[ESTIMATE — fp8 recipes vary by lab and remain an active engineering area]`.

### Operation

$$
\text{bf16: } \underbrace{8 \text{ exponent bits}}_{\text{fp32's range}} + 7 \text{ mantissa bits} \qquad \text{fp16: } 5 + 10 \qquad \text{rule: matmuls in 16 (or 8) bits, accumulations in fp32}
$$

### Terms

- **tensor cores** — the accelerator units that make low-precision matmuls fast; the hardware reason the trick pays
- **dynamic range** — the spread between the largest and smallest magnitudes in play; gradients span it brutally
- **loss scaling** — fp16's workaround for its narrow range; absent from bf16 recipes
- **fp8** — 8-bit floats (two layouts, range-heavy and precision-heavy), used with per-tensor scale factors
- **accumulation** — any long-running sum: optimiser state, norms, the loss itself; the fp32 island's residents

### If removed

All-fp32 training doubles step 15's working set and roughly halves throughput — the crossing becomes an 18-day, \$300k voyage for zero loss benefit. The opposite error, pushing the *accumulations* to 16 bits, fails quietly: per-step weight updates of order $10^{-6}$ round to zero against bf16's 7-bit mantissa, and training silently stalls while every dial except the loss looks healthy.

### Example

The crossing's split is step 15's table read by column: 32 GB of bf16 working tensors (weights + gradients) doing the math, 96 GB of fp32 (master weights, $m$, $v$) doing the remembering. The payoff recap: bf16 matmuls are the reason "peak" in step 8 was 989 TFLOP/s and not fp32's 67 — the entire 9-day schedule rests on this step being safe, and it is safe only because the accumulations never left fp32.

*In the repo: `train.py` and `train_scaled.py` run bf16 autocast on CUDA (NVIDIA cards) and fp32 on mps (Apple silicon's Metal backend) and the CPU; `RMSNorm` sums its squares in fp32 whatever the model's precision — the same rule at minigpt scale.*

---

## Step 26 — Checkpoints: the failure arithmetic

> **Budget line** — restarts and lost work, the budget's third consumer, are spent or saved exactly here.

### Why

At 256 engines, something *will* break — a device, a link, a power supply — and the only question the shipping line can control is how much voyage is lost when it does. A checkpoint is the full training state (step 15's fp32 island; the bf16 copies are re-derivable) written to storage; after a failure, the run resumes from the last one, re-steaming everything since. Cadence is a genuine optimisation with real numbers on both sides: checkpoint too often and the writes themselves tax the run; too rarely and each failure forfeits hours of 256-GPU work. The optimum has a clean closed form — write time and failure rate in, interval out — and the failure rate itself is now a published quantity: Meta's Llama-3 405B run logged **419 unplanned interruptions in 54 days on 16,384 GPUs**, the field's best public anchor for how often the sea actually breaks things.

### Operation

With $\delta$ the checkpoint write time and $M$ the cluster's mean time between failures, the lost-work-plus-write-cost optimum (the Young–Daly interval):

$$
\tau_{\text{opt}} \;=\; \sqrt{2\,\delta\,M}, \qquad M = \frac{\text{MTBF}_{\text{device-population}}}{n_{\text{gpu}}} \text{ in the simple scaling}
$$

Expected loss per failure ≈ $\tau/2$ of cluster time; write overhead ≈ $\delta/\tau$ of the run.

### Terms

- **checkpoint** — the resumable training state: fp32 master weights + Adam $m, v$ (+ the data-stream position and the random generators' states, small but mandatory — resuming with a different shuffle is a silent experiment change)
- $\delta$ — wall-clock write time; kept small by writing shards in parallel, each device saving its own slice of step 17's layout
- $M$ — cluster MTBF (mean time between failures); shrinks linearly as devices multiply
- **Young–Daly interval** — the classic $\sqrt{2\delta M}$ optimum; exact enough for planning, and the reason cadence is arithmetic rather than taste
- **unplanned interruption** — anything that stops the step clock uninvited: device faults, link flaps, host crashes

### If removed

No checkpoints: the first failure restarts a $7.7\times10^{22}$-FLOP voyage from zero — at frontier scale, where step 21's plans run for months on tens of thousands of devices, a run literally cannot finish without them, because the expected time between failures (hours) is shorter than the voyage. Bad cadence is the quieter leak: daily checkpoints on the crossing would stake an expected 12 hours × 256 ≈ 3,000 GPU-hours on each roll of the failure dice, thirty times the optimum's exposure.

### Example

The crossing's arithmetic. Failure rate from the Llama-3 anchor: $419/(54 \times 16{,}384) = 4.7\times10^{-4}$ failures per GPU-day `[ESTIMATE — hardware generation and facility dependent]`, so 256 GPUs fail $0.12$/day: $M \approx 8.3$ days $= 7.1\times10^{5}$ s — about one failure expected in the 9-day voyage. Checkpoint: ~96 GB of fp32 state, sharded writes at ~5 GB/s aggregate, $\delta \approx 30$ s with overhead. Then $\tau_{\text{opt}} = \sqrt{2 \times 30 \times 7.1\times10^{5}} = 6{,}500$ s ≈ **1.8 hours** — which is why step 24's rollback found a checkpoint 1.4 hours old. Overheads: writes $30/6500 \approx 0.5\%$ of the run; expected failure loss $\approx \tfrac{1}{2}(1.8\,\text{h})(256) \approx 230$ GPU-hours once — both noise. The same formula at Llama-3's own scale shows why this step exists: $M \approx 3.1$ hours there, $\tau_{\text{opt}} \approx 20$ minutes — at the frontier, checkpointing is not insurance but a continuous activity, and its engineering (parallel writes, $\delta$) is a named infrastructure specialty. *In the repo: `train.py` already checkpoints on its eval cadence (best-val), which at laptop scale and minute-long runs is the right simplification; `train_scaled.py` adds resumability — state, step, data position — because the build's 110M run is long enough to be interrupted by real life.*

---

## Step 27 — Hyperparameter transfer: tune small, sail big

### Why

The recipe's numbers — peak learning rate above all — are size-dependent, and the crossing cannot be its own sweep: at \$150k per attempt, "try five learning rates" is a \$750k experiment. The field's answer is to make small ships *predictive* of big ones. The blunt instrument is empirical: fit how the best learning rate drifts with size across the small sweeps (it shrinks as models widen) and extrapolate — workable, fragile. The sharper instrument is **µP (Maximal Update Parametrization)**: re-scale the initialisation and per-layer learning rates as functions of width *so that* the optimal hyperparameters stop moving with width at all — tune once at toy scale, transfer the numbers up unchanged. The published demonstrations transfer learning rates across two-plus orders of magnitude of width; adoption is real but uneven, since the re-parametrisation touches initialisation and optimiser code that teams are rightly conservative about `[ESTIMATE — disclosed usage is spotty]`. Either way, this step is where the budget's largest consumer — experimentation, the system section's item (1) — is actually fought.

### Operation

$$
\text{standard: } \eta^{*}(\text{width}) \text{ drifts — fit and extrapolate} \qquad \text{µP: re-parametrise so } \eta^{*}(\text{width}) \approx \text{const — tune small, reuse}
$$

### Terms

- **sweep** — training the same configuration at several hyperparameter values and keeping the best; affordable only at small scale
- **µP** — the re-parametrisation making optima width-stable; "maximal update" names the design criterion (every layer's updates stay the same relative size as width grows)
- **transfer** — running the big model at the small sweep's winning values, with stated trust rather than hope

### If removed

Hyperparameters at scale become folklore plus courage: either the peak LR is guessed conservatively (a slow crossing, capability under-bought) or guessed hot (step 24's divergence, at full fare). The experimentation budget inflates toward multiple shadow crossings — which is, historically, roughly what the pre-transfer era paid.

### Example

The crossing's $3\times10^{-4}$ from step 22 was not taste: it came off a sweep ladder at 50M–400M parameters — pocket change beside the main run — extrapolated one step up the fitted trend `[ESTIMATE]`. The build does the honest miniature: Stage 3's four runs share a recipe whose learning rates come from M2's table and the smoke-scale sweeps behind it, and step 14's protocol already demanded the part that matters — a completed schedule per run, so that what transfers is the *finished* loss, not a mid-schedule mirage.

---

## Step 28 — The evaluation cadence, and the probe set

> **Budget line** — evaluation and monitoring, the budget's fifth consumer: small in FLOPs, decisive in information.

### Why

The last instrument on the bridge answers a different question from all the others. The loss says the ship is moving; evaluation asks whether it is going anywhere worth being — and it feeds the one mid-run decision the manifest left open: **continue, or kill**. On a cadence of checkpoints, the run is measured three ways, in increasing order of meaning and cost: validation loss on held-out shards (cheap, continuous, and the number Part 2's law predicts); a small suite of few-shot benchmarks whose curves-versus-tokens are compared against prior runs (the earliest capability-shaped signal); and raw samples, read by humans. This module adds the course's own standing instrument: the **probe set** — twenty fixed prompts in four families: simple continuation, two-step arithmetic, instruction-following, and format-constrained output. Every checkpoint from this module to M7 answers the same twenty prompts, so that when post-training (M4), sampling settings, and repeated sampling (M6) change the answers, the change is attributable to the intervention and not to a moving target. In this module the outputs are **read by eye, deliberately** — form an impression and keep it, because M7 opens by scoring these same prompts properly and measuring how wrong the impression was.

### Operation

$$
\text{cadence: } \{\text{val loss every } \sim\!500 \text{ steps}\} \;\subset\; \{\text{benchmark suite + probes per checkpoint}\} \;\to\; \text{continue / kill}
$$

### Terms

- **held-out shards** — Part 1 shards excluded from training; the validation stream (the repo's `val.bin`, scaled up)
- **few-shot benchmark** — a fixed task scored with a handful of examples in the prompt; here only a trend-line instrument, with everything it does and does not mean deferred by name to M7
- **kill decision** — abandoning a run whose measured trajectory no longer justifies its remaining budget; the reason interim evaluation exists at all
- **probe set** — the course's twenty fixed prompts, unchanged from here through M7; fixed *because* unchanged comparisons are the entire point

### If removed

Without interim evaluation, the continue/kill decision is made once, at the end, with the budget already spent — the one arrangement under which a doomed run costs its maximum. Without the *fixed* probe set, every later module's "what changed?" dissolves: comparing new outputs on new prompts measures the prompts as much as the model, which is M7's opening lesson arriving two modules early and unlabelled.

### Example

The crossing's cadence: validation loss every 500 steps (tracking toward Part 2's predicted ~2.06), the benchmark suite and samples at every 1.8-hour checkpoint, one standing review per watch rotation. The build's version is Stage 6: `probes/prompts.txt` holds the twenty prompts; `probes/run_probes.py` runs them — greedy and one sampled completion each — against all five checkpoints into one markdown file. Read it by eye. Expect the 5M model to babble, the 110M to hold grammar and lose the plot, arithmetic to fail at every size, and instructions to be continued rather than followed — a base model predicts text, nothing more. Write nothing down yet except impressions; M4 changes them, and M7 grades them. *In the repo: `probes/prompts.txt`, `probes/run_probes.py` (build Stage 6), reusing `sample.generate` unchanged.*

---

*Part 4 ends at the dock: budget spent, schedule completed, a final checkpoint at validation loss ~2.06, twenty probe answers filed. One operation remains before handing the model to M4 — in dry dock.*

---

# Part 5 — The refit: extending context after the fact

The crossing trained at 4,096 tokens. The market sheet will say 32k, 128k, or more — and the gap between those numbers is closed *after* pretraining, cheaply, by modifying the position mechanism and (usually) a short burst of continued training. This part is the mechanics of that refit, and the honest measurement of what it buys.

```mermaid
flowchart LR
    A[Checkpoint trained at 4k] --> B[Position interpolation:\ncompress positions]
    B --> C[Frequency-aware scaling]
    C --> D[Continued pretraining\non long documents]
    D --> E[Advertised: 32k+]
    E --> F[Measured effective context:\nroutinely shorter]
```

## Step 29 — Why trained length is not usable length

### Why

A hull certified for coastal water does not become ocean-rated by sailing further out; nothing breaks at the boundary — it breaks *past* it, and only on the routes that actually cross open water.

> **Refresher — from M2 §5: rotary position.** RoPE (rotary position embedding) stamps each query and key with its position by rotating coordinate pairs — pair $j$ by angle $m\,\theta_j$ at position $m$, with per-pair speeds $\theta_j = 10000^{-2j/d_h}$ — so that attention scores depend only on the *distance* between tokens. M2 already flagged the catch: the mechanism that makes it work is also why it degrades past the training length.

The failure is distribution, not mathematics, and the refresher's last clause says exactly where it lives. The rotation formula evaluates fine at any $m$, and because the score between a query and a key depends only on the **distance** between them, a query at position 6,000 attending to a token ten places back computes the same kind of score it computed countless times in training. What no trained weight has ever seen is a distance of $T_{\text{train}}$ or more: for the slow pairs, the relative angle at such distances lies on an arc of the circle training never reached, and the attention scores computed from it are out-of-distribution. So the damage falls on *long-range* attention — retrieving something from far back, and any head that habitually attends to the start of the sequence. How much that shows in ordinary next-token loss depends on how much the model leans on long-range attention: for large models, the published direct-extrapolation measurements show attention scores blowing up and loss past the trained length climbing steeply; a small model that attends mostly locally can show little loss damage while far-back retrieval still fails. The obvious fix — just pretrain at 32k — fails on cost twice over: attention's quadratic term (step 32 prices it) and the scarcity of genuinely long training documents. Hence the refit: train short, stretch after.

### Operation

$$
q'_t \cdot k'_s \text{ depends on } t - s \text{ only:} \qquad t - s \le T_{\text{train}} - 1: \text{ distances seen in training} \qquad t - s \ge T_{\text{train}}: \text{ never seen}
$$

$$
\text{for pair } j: \text{ trained relative angles } \in [0,\, (T_{\text{train}} - 1)\,\theta_j] \;\Rightarrow\; (t - s)\,\theta_j \text{ beyond that arc is out of distribution (matters only where the arc is less than a full circle)}
$$

### Terms

- $t, s$ — the query's and the key's positions; $t - s$ — the distance one attention link spans
- $T_{\text{train}}$ — the longest sequence length seen in pretraining; the crossing's 4,096
- **trained arc** — the range of relative angles pair $j$ actually took in training: the whole circle for fast pairs, which wrapped many times; a sliver for slow ones
- **extrapolation** — evaluating the position mechanism past $T_{\text{train}}$; well-defined numerically, undefined behaviourally
- **out-of-distribution** — inputs statistically unlike training's; the model's weights encode no policy for them

### If removed

Shipping the raw checkpoint at 32k: everything that must reach more than 4,096 tokens back fails — a definition on page one forgotten by page ten, retrieval from early in a long document gone — while short-range text can still read fluently, which makes the failure easy to miss. In large models next-token loss past the boundary degrades steeply as well; in small ones it may not, which is why loss alone is a weak test of context (step 33's point, arriving early). This step names the disease; the next three are the treatments, in the order production applies them.

### Example

The crossing's checkpoint, at position 8,000 of a 32k request. A query there attending to position 7,990 spans 10 tokens — a distance seen countless times in training; nothing is wrong. The same query attending to position 100 spans 7,900 — nearly twice the largest distance training ever produced (4,095). For the fastest pair ($\theta_0 = 1$ rad/position) that is harmless: its relative angle wrapped the circle hundreds of times within 4,095 positions, so every angle on it was seen. For the slowest pair ($\theta_{63} = 10000^{-126/128} = 1.15 \times 10^{-4}$ rad/position, with $d_h = 128$) training only ever produced relative angles up to $4{,}095 \times 1.15 \times 10^{-4} = 0.47$ rad; the 7,900-token link asks for $0.91$ rad — off the trained arc. Build Stage 7 measures the miniature: a 512-token checkpoint, far-back retrieval and next-token loss by position, before and after step 30's fix.

---

## Step 30 — Position interpolation: compress, don't extrapolate

### Why

The refit's founding trick is one line: if positions beyond the trained range are the problem, *don't visit them*. To run at length $s \cdot T_{\text{train}}$, divide every position by $s$ before computing the rotation — the new, longer sequence is mapped onto the old, trained range of angles, every rotation the model computes is one it has seen, and the out-of-distribution failure of step 29 is gone by construction. The price is resolution: positions now sit $1/s$ as far apart in angle, so fine positional distinctions blur — a measurable tax, modest in large models and potentially large in small ones that lean on fine local position, against extrapolation's cliff. Interpolation alone, with zero further training, avoids the cliff at modest scale factors (the build measures what it buys and what it costs); the production recipe adds a *short* continued-pretraining burst at the new length — the original result needed on the order of only a thousand steps — to let $W_Q, W_K$ re-sharpen against the compressed scale.

### Operation

$$
m' \;=\; \frac{m}{s}, \qquad s = \frac{T_{\text{new}}}{T_{\text{train}}}, \qquad \text{rotation angles become } \frac{m\,\theta_j}{s} \;\in\; [0,\, T_{\text{train}}\theta_j] \ \ \forall\, m \le T_{\text{new}}
$$

Equivalently: every $\theta_j$ divided by $s$ — one line in the rotation-table code, no new parameters.

### Terms

- $s$ — the scale (stretch) factor; 2 for minigpt's 512→1024, 8 for the crossing's 4k→32k
- $m'$ — the compressed position actually fed to the rotation
- **position interpolation (PI)** — this scheme's published name; "interpolation" because all evaluated angles lie *between* trained ones, never beyond
- **resolution loss** — adjacent positions' angular separation shrinking by $s$; the tax, paid mostly by very local distinctions

### If removed

Removal *is* step 29: extrapolation, the cliff. The subtler loss is removing the continued-training burst while keeping interpolation — workable, and Stage 7 measures it — but the resolution tax then goes unpaid-down, and quality at the *original* lengths dips slightly too, since position 100 now computes as 12.5: angles the model knows, density it does not.

### Example

Build Stage 7 runs exactly this on the ladder's `s110m` checkpoint ($T_{\text{train}} = 512$), stretched to 1,024 with $s = 2$: every rotation-table angle halved, nothing else touched, zero training. Three variants — original (to 512), extrapolated, interpolated — read identical inputs, and two things are measured by position: next-token loss on real text, and retrieval: a random 16-token sequence (the "needle") planted near the start, its first tokens repeated later, and the model scored on predicting the rest — copying from far back. The mechanism predicts — to be checked against the measurement, not assumed — that past 512 the extrapolated model's retrieval falls while the interpolated one's holds up better, and that inside 512 interpolation pays a tax against the original in both columns. Retrieval can show any of this only if the model learned to copy at all, which small models acquire only with enough training; the build's synthetic smoke model never did, and its measurement shows the other half of the story instead — extrapolated loss past its trained length stayed inside the in-range spread, while interpolation cost about 0.3–0.4 nats at every position, inside the trained range included. The crossing runs the production version: $s = 8$ to reach 32k, then step 32's short burst. *In the repo: `extend_context.py` — `scaled_rope_tables` (the one changed line against `model.rope_tables`), `build_extended`, and the two measurements `position_loss` and `retrieval_probe`.*

---

## Step 31 — Frequency-aware scaling: NTK and YaRN

### Why

A dry-dock refit that stretches every section of the hull by the same factor overpays: some sections were already built for open water. Uniform interpolation does exactly that. Step 30 compresses *every* rotation pair by $s$ — but step 29 showed the pairs differ: fast pairs ($\theta_j$ large) distinguish neighbours, slow pairs distinguish distant regions. The fast pairs never had a range problem — they wrapped the circle hundreds of times in training, so every relative angle was already seen — yet uniform compression blurs them anyway, and they are where the resolution tax of step 30 actually lands. The refinement family scales pairs *unequally*: **NTK-aware scaling** (NTK: neural tangent kernel, the theory that inspired it) adjusts the rotary base (the 10,000 in $\theta_j = \text{base}^{-2j/d_h}$) rather than the positions, which works out to barely touching fast pairs while strongly stretching slow ones; **YaRN** makes the split explicit — leave pairs that wrapped fully in training untouched, interpolate pairs that did not, ramp smoothly between, plus a small attention-temperature correction — and reaches a given extension with less quality loss and less (sometimes no) continued training. YaRN-family scaling is the common production choice `[ESTIMATE — recipes are often undisclosed]`; the names matter because model cards cite them bare.

### Operation

$$
\text{NTK: base}' = \text{base} \cdot s^{\,d_h/(d_h-2)} \qquad \text{YaRN: per-pair — fast pairs unscaled, slow pairs } \tfrac{\theta_j}{s}, \text{ a ramp between, } + \text{ attention temperature } \approx \sqrt{\tfrac{1}{t}}\text{-style rescale}
$$

### Terms

- **rotary base** — the 10,000 in M2's $\theta_j$ formula; raising it slows all pairs, most strongly the already-slow ones
- **NTK-aware** — the base-adjustment scheme (the name is an inheritance from the neural-tangent-kernel literature that inspired it; the mechanism above stands alone)
- **YaRN** — "Yet another RoPE extensioN": the explicit per-frequency ramp plus temperature fix
- **wrapped in training** — a pair whose angle swept the full circle within $T_{\text{train}}$; the criterion for "needs no scaling"

### If removed

Step 30 alone still works — this step is refinement, not rescue. What is lost: the needless blur on local structure, which at large $s$ is the difference between a refit that needs a fine-tuning burst and one that barely does; at $s = 8$-and-beyond extensions, uniform interpolation's tax on short-range quality becomes the binding complaint.

### Example

The crossing at $s = 8$: its fastest pair wrapped the circle $\approx 4096/(2\pi) \approx 650$ times in training — compressing it is all cost, no benefit; its slowest pair ($\theta_{63} \approx 10000^{-126/128}$) swept only a sliver of the circle and is exactly what must stretch. YaRN's ramp encodes that sentence per pair. Hand-computation of the full table is deliberately *not* this chapter's business — the build measures uniform interpolation (Stage 7), and the per-pair audit of one real model is where support's `DEEPER` lives.

---

## Step 32 — Continued pretraining at length, and the long-document problem

### Why

The refit's last stage is real training at the new length — a short continued-pretraining phase on long sequences so the stretched positions are *trained* rather than merely tolerated. Short is the operative word, forced by two constraints. First, compute: attention's quadratic term, ignorable at 4k (step 8 set it aside at ~7%), stops being ignorable — the example below prices it — so long-length tokens cost multiples of pretraining tokens. Second, data: Part 1's corpus is web pages, median well under 4k tokens; sequences of 32k+ *coherent* tokens come from a thin pool — books, code repositories, long transcripts — and the cheap workaround of concatenating unrelated short documents into long windows trains exactly the wrong lesson, rewarding attention across document boundaries that the separator token exists to forbid. So production refits run tens of billions of tokens, not trillions, on deliberately length-upsampled mixes `[ESTIMATE — disclosed recipes: single-digit percents of pretraining budget]`.

### Operation

Attention-scores share of forward compute per token at the last position (repo's closed form, M2 §2.6):

$$
\frac{4\,L_{\text{blocks}}\,T\,d}{2N + 4\,L_{\text{blocks}}\,T\,d}
$$

### Terms

- **continued pretraining** — more next-token training on a trained checkpoint, here with the stretched position tables and a long-document mix; the same loop, a new regime
- **length upsampling** — over-weighting long documents relative to their natural share, Part 1's mixing lever re-aimed at length
- **document boundary** — the separator-token fence between unrelated texts; concatenation training teaches attention to jump it

### If removed

Interpolation-only refits ship with step 30's unpaid tax: usable but blunted long-range behaviour, and the gap between advertised and effective context (next step) opens widest. Removing only the data discipline — training long on concatenated shorts — produces a model that aces length *benchmarks* while learning to treat document boundaries as decoration: effective-context theatre.

### Example

The one number, from the crossing's own closed form: at $T = 4{,}096$, attention scores are $4 \cdot 32 \cdot 4096 \cdot 4096 = 2.1\times10^{9}$ FLOPs/token against $2N = 1.6\times10^{10}$ — 12% extra, the rounding error step 8 declared it. At $T = 32{,}768$: $1.7\times10^{10}$ — the quadratic term now **matches the entire rest of the model**, and every long-context token costs ~2× a pretraining token. At 128k it is 4.3× the model's own matmuls. That curve is why this phase is a burst and not a second crossing — and the full serving-side consequences of quadratic attention are M5's opening subject, deferred by name.

---

## Step 33 — Effective context: why the advertised number overstates

### Why

The refit done, the sheet says 32k — and the module's objective 9 ends with the honest asterisk: **measured** usable context is routinely shorter than advertised. The gap is a measurement story. The standard demonstration, **needle-in-a-haystack** — plant one distinctive sentence at depth, ask for it back — is nearly the *easiest* possible long-context task: one isolated fact, lexically distinctive, no competition. Refitted models ace it to the full advertised length, and the resulting all-green chart is what the marketing shows. Harder evaluations — multiple needles, aggregation across the window, reasoning chains whose premises are dispersed, distractor-heavy retrieval — degrade far earlier, often by half the advertised length or less; and within the window, performance is position-biased (the published "lost in the middle" pattern: strongest near the start and end of the context, weakest in the middle). None of this is fraud; it is a single easy benchmark standing in for a hard capability — M0's claim-audit failure modes, wearing a context-length costume.

### Operation

$$
\text{effective context}(\text{task}) \;=\; \max\{\,T : \text{accuracy}(T) \ge \text{threshold}\,\} \;\;\ll\;\; T_{\text{advertised}} \ \text{ for non-retrieval tasks, routinely}
$$

### Terms

- **needle-in-a-haystack** — the plant-one-fact retrieval test; a floor check, persistently read as a ceiling
- **effective context** — the task-dependent length at which performance still clears a stated bar; a curve per task family, not one number
- **lost in the middle** — the measured U-shape of accuracy versus the position of the relevant information
- **distractor** — competing near-miss content in the window; the ingredient that separates easy retrieval from real use

### If removed

The chapter would end by quietly endorsing the spec sheet. The practical cost of believing it: systems designed to stuff 128k of context and reason over all of it, degrading in production in exactly the dispersed-evidence cases that matter — a failure M10's context-engineering section inherits, and that this step pre-empts with one habit: ask *which task* the context number was measured on.

### Example

The crossing's refitted 32k checkpoint, graded honestly: single-needle retrieval ✓ to 32k — the chart is green and true. The curve that belongs next to it `[ESTIMATE — magnitudes typical of published multi-task long-context evaluations]`: aggregation and multi-hop tasks holding to perhaps 8k–16k before sliding under threshold, with the mid-window sag throughout. Both charts describe one model; only the pair is an honest answer to "what is its context?" — and the build's miniature closes the loop: Stage 7's retrieval probe *is* a needle test, and knowing now what that does and does not certify is the point of having run it.

---

*Part 5 ends the walk: a base model, trained at 4k, refitted to 32k, its real reach measured rather than assumed — handed to M4, which will teach it to do something other than continue.*

---

## Common misconceptions

**"More epochs means overfitting, so pretraining must never repeat data."** The classical prior, and at this scale it is measured to be wrong: up to about 4 epochs of repetition costs almost nothing against fresh data (step 13's $D_{\text{eff}}$ arithmetic), with value decaying smoothly thereafter. A trillion-token corpus is nowhere near memorised by one more pass; the classical intuition was built on datasets a model could actually exhaust.

**"The best model a budget can buy is the biggest model it can train."** Allocation, not size, is the decision (step 9): at fixed compute, a model too large for its tokens loses to a balanced one — the GPT-3-era mistake. And production then deliberately goes *smaller* than the balanced optimum (step 12), because the serving bill scales with parameters forever.

**"Chinchilla-optimal is how production models are trained."** Almost no shipped model sits at the optimum; the ~20-tokens-per-parameter point minimises training loss per training dollar and ignores inference entirely. Production ratios run 10–100× past it, and the flatness of the loss minimum is what makes that nearly free (steps 9, 12).

**"The 20-tokens-per-parameter ratio is a constant of nature."** It is a fitted summary of specific runs on a specific corpus and tokeniser, its parametric version was mis-fit in the original paper (step 11), and the exact constants should be re-fit, not recited. The robust content is the shape — balanced scaling, a flat minimum — not the digits.

**"Scaling laws predict what a model will be able to do."** They predict next-token loss on the training distribution, and only that. The mapping from loss to capabilities is a separate, much weaker empirical claim; benchmark-versus-scale curves are their own measurements with their own failure modes, which is M7's territory.

**"A training run is mostly about the training."** By budget, experimentation around the run typically exceeds the run (system section), and by measured quality impact, the data pipeline's filtering stage moves benchmarks more than most architecture choices (step 3). The glamorous part — the loss curve falling — is the smallest decision surface in the system.

**"Distributed training means data parallelism."** Data parallelism is one of five axes, and alone it reduces per-device memory by exactly zero bytes (step 16). A real plan composes axes by what each wire can carry — tensor inside the node, pipeline across, sharded data parallelism over the rest (step 21).

**"$C = 6ND$ is exact."** It omits attention-score work, fairly below ~8k context (~7% averaged at the crossing's shapes) and badly at long context, where the quadratic term matches or exceeds the whole model's matmuls (step 32). It also inherits a parameter-counting convention that matters enormously at small $N$ (steps 10, 14).

**"A loss spike means the run is broken."** Spikes are routine weather with a rehearsed response ladder (step 24); what kills runs is duller — wrong launch configuration, data-pipeline bugs, broken resume logic. Conversely, a *flat* loss from step 0 is not weather at all: it is a wiring bug, and waiting on it burns budget.

**"A 128k-context model can use 128k of context."** The advertised number is certified by the easiest possible test (single-needle retrieval); aggregation, dispersed-evidence reasoning and mid-window content degrade far earlier (step 33). Effective context is a curve per task family, not a spec-sheet integer.

---

## Summary

1. Pretraining turns text and money into a base model — a next-token predictor — through one largely irreversible run: corpus built first, allocation and tokeniser frozen at launch, days-to-weeks of synchronised descent, a checkpoint at the end.
2. The corpus is a funnel — extraction, URL and language filters, heuristic then model-based quality filters, MinHash deduplication, mixing and annealing, tokenise-and-shard — and the model-based quality filter is the stage with the largest measured quality delta (FineWeb-Edu vs FineWeb: +4 MMLU, +11 ARC at identical compute).
3. Final loss is predicted by $L(N,D) = E + A N^{-\alpha} + B D^{-\beta}$: an irreducible floor plus two power-law penalties, fitted constants, empirical not derived.
4. Training compute is $C \approx 6ND$ — 2 FLOPs per weight per token forward, 4 backward — and wall time is $C$ divided by (devices × peak × MFU), with achieved MFU around 35–45%.
5. Minimising the law under the identity gives balanced scaling: $N_{\text{opt}}$ and $D_{\text{opt}}$ both grow as roughly $\sqrt{C}$, ratio ≈ 20 tokens per parameter — the Chinchilla result that revealed 2020–2022's flagship models as several times oversized for their data.
6. The 2020 fit disagreed ($N \propto C^{0.73}$) because of unmatched learning-rate schedules and a parameter-counting convention — the same two traps any self-fit law must avoid.
7. The original Chinchilla parametric constants fail to fit the paper's own data (the 2024 replication); the re-fit restores internal consistency at ~20 tokens/parameter. The headline survives; blind trust in published fitted constants does not. `[CONTESTED]` on the margins, settled in practice.
8. Production trains far past the optimum on purpose: the loss minimum is flat (3.2× off-optimal cost the crossing 0.02 nats) while serving cost is linear in $N$ forever — lifetime arithmetic that can save multiple training budgets, which is why ratios like Llama-3-8B's 1,875 tokens/parameter exist.
9. When unique data runs out, repetition is cheap: $D_{\text{eff}} = U + UR^{*}(1 - e^{-R/R^{*}})$ with $R^{*} \approx 15.4$ — about 4 epochs nearly free, diminishing smoothly after, near-zero marginal value by ~40.
10. Training one copy costs ~16 bytes per parameter of fixed state (bf16 working tensors, fp32 master and Adam moments) plus activations scaling with tokens in flight — 128 GB for 8B parameters, more than one accelerator holds.
11. The five parallelism axes are priced by communication: data (one overlappable gradient all-reduce), sharding (1.5× traffic for 1/k memory), tensor (per-block activation collectives on the critical path — NVLink territory), pipeline (cheap point-to-point plus a $\tfrac{p-1}{m+p-1}$ bubble), expert and sequence (all-to-alls and KV rings for MoE and long context). Topology assigns each axis to the wire that can afford it.
12. The watch is a short table of signals with pre-agreed actions — loss, gradient norm, logit statistics, throughput, hardware health — and spikes get a rehearsed ladder (wait, rollback-and-skip, lower LR); what kills runs is configuration and pipeline bugs, not weather.
13. Checkpoint cadence is arithmetic, not habit: $\tau_{\text{opt}} = \sqrt{2\delta M}$, with cluster MTBF shrinking linearly in device count (the Llama-3 anchor: 419 interruptions, 54 days, 16,384 GPUs).
14. Matrix math runs in bf16 (or fp8), accumulations stay fp32 — one operation can afford rounding, a million accumulated ones cannot.
15. Context is extended after training: position interpolation ($m' = m/s$) maps long sequences onto trained angles at a resolution tax; NTK/YaRN scale frequencies unequally to dodge that tax; a short continued-pretraining burst on genuinely long documents finishes the job, kept short because attention's quadratic term matches the whole model's matmuls by ~32k at these shapes.
16. Advertised context is certified by needle retrieval, the easiest task; effective context for aggregation and reasoning is routinely far shorter and position-biased — a claim-audit, not a conspiracy.

---

## Reading

Ordered, most valuable first. None is needed to reach this module's objectives; items 1 and 2 are worth reading before the exercises.

- Hoffmann et al., *Training Compute-Optimal Large Language Models*, 2022. https://arxiv.org/abs/2203.15556
  The Chinchilla paper: read §3 for the three estimation approaches and Table 3 for the allocation — the source of steps 7–9. ~25 pages of main text. Useful before the exercises.
- Besiroglu, Erdil, Barnett & You, *Chinchilla Scaling: A replication attempt*, 2024. https://arxiv.org/abs/2404.10102
  The audit of step 11: how the inconsistency was found and the re-fit constants this chapter uses. Short (~10 pages); read directly against Hoffmann's §3.3. Useful before the exercises.
- Muennighoff et al., *Scaling Data-Constrained Language Models*, 2023. https://arxiv.org/abs/2305.16264
  The repetition law of step 13: §3 for the $D_{\text{eff}}$ formulation, Figure 1 for the whole result. ~15 pages main text.
- Penedo et al., *The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale*, 2024. https://arxiv.org/abs/2406.17557
  The pipeline of Part 1 with every stage ablated — the quality-delta table of step 3 at its source, and the per-dump deduplication finding of step 4. ~20 pages.
- Chen, Wong, Chen & Tian, *Extending Context Window of Large Language Models via Positional Interpolation*, 2023. https://arxiv.org/abs/2306.15595
  Step 30 at its source: the $m/s$ trick, the ~1000-step fine-tune, and the theoretical bound on interpolation versus extrapolation. ~12 pages.
- Peng, Quesnelle, Fan & Shippole, *YaRN: Efficient Context Window Extension of Large Language Models*, 2023. https://arxiv.org/abs/2309.00071
  Step 31's per-frequency ramp, with the NTK lineage explained in §3. ~15 pages; skim the eval tables.
- Kaplan et al., *Scaling Laws for Neural Language Models*, 2020. https://arxiv.org/abs/2001.08361
  The original law, read as history with step 10 in hand: what it got right (smooth power laws over seven orders of magnitude) and where its allocation went wrong. ~20 pages of main text.
- Grattafiori et al. (Llama Team, Meta), *The Llama 3 Herd of Models*, 2024. https://arxiv.org/abs/2407.21783
  Read §3 only (infrastructure and pretraining): the one frontier run described end to end in public — the 419-interruption table behind step 26, the parallelism plan of a real 16k-GPU cluster, and a production overtraining decision in the wild. Long paper; §3 is ~15 pages.

---

## Objectives coverage

| # | Objective | Discharged by |
|---|---|---|
| 1 | The run end to end as a physical activity; where the budget goes | System section (components, five budget consumers, frozen decisions); the walk's spine, steps 1–28; **Budget line** flags on 3, 6, 12, 26, 28 |
| 2 | Derive the compute-optimal ratio; why production trains past it | Steps 8 (identity), 9 (derivation, ~20 tokens/param), 12 (overtraining arithmetic) |
| 3 | The criticism of the original fit; does it change decisions | Steps 10 (background), 11 (the replication, made numeric, with the decision audit) |
| 4 | Data-constrained scaling; repetition and near-free epochs | Step 13 ($D_{\text{eff}}$, $R^{*} \approx 15.4$, worked at 4 epochs) |
| 5 | Fit a law from four runs; predict a fifth; report error | Step 14 (protocol and traps); build Stages 2–5 (execution) |
| 6 | The web-data pipeline; which stage moves quality most | Steps 1–6 (the funnel); step 3 (the classifier, with the measured delta table) |
| 7 | Five parallelism axes by communication; pick a plan | Steps 16–20 (each axis priced), 21 (the topology-driven plan, checked) |
| 8 | What is monitored; what each signal means; what action | Step 23 (the signal table), with 22 (launch checks), 24 (spike ladder), 26 (failure response) |
| 9 | Context extension mechanics; why effective < advertised | Steps 29 (the failure), 30 (interpolation), 31 (NTK/YaRN), 32 (continued pretraining and its costs), 33 (the measurement gap) |

---

## Sources and numbers

Every load-bearing number, with source, date, and boundary. Unlabelled numbers in the chapter that trace to the running example are consequences of the example's stated configuration, not measurements.

- **FineWeb: 96 Common Crawl dumps → 15T tokens; FineWeb-Edu: 1.3T at classifier score ≥ 3; MMLU 33→37, ARC 46→57 at 350B-token ablation runs; MinHash 5-word shingles, 112 hashes, 14 buckets × 8; English kept at fastText ≥ 0.65; per-dump dedup beating global.** Penedo et al. 2024 (arXiv:2406.17557), NeurIPS 2024. Boundary: their pipeline and ablation scale; the ~36T-token intermediate funnel figure is read from their reported stage outputs and marked `[ESTIMATE]` in step 1. Benchmark deltas are on their 1.8B-parameter ablation models — not a claim about frontier scale.
- **FineWeb-Edu `sample/10BT`: 28.5 GB parquet, ODC-By 1.0 (Open Data Commons Attribution License).** Hugging Face repository `HuggingFaceFW/fineweb-edu`, file tree checked October 2026 (revision v1.4.0). The build's data spec.
- **Chinchilla law and constants: original Approach-3 fit ($E{=}1.69, A{=}406.4, B{=}410.7, \alpha{=}0.34, \beta{=}0.28$); Approaches 1–2 and the 70B/1.4T Chinchilla-vs-Gopher result; ~20 tokens/param.** Hoffmann et al. 2022 (arXiv:2203.15556). Boundary: MassiveText data, their tokeniser, ≤16B-parameter fitted runs — constants do not transfer to other corpora, which the chapter says at step 7 and the build acts on.
- **Re-fit constants ($E{=}1.8172, A{=}482.01, B{=}2085.43, \alpha{=}0.3478, \beta{=}0.3658$, chapter-rounded); the inconsistency and implausibly tight intervals.** Besiroglu et al. 2024 (arXiv:2404.10102). The chapter's 76-vs-19 tokens/param contrast at $C = 7.68\times10^{22}$ is computed from both constant sets via step 9's closed form. Status: no substantive public rebuttal known to this chapter as of October 2026; held `[CONTESTED]` at the level of which constants to cite, settled in practice per step 11.
- **Kaplan exponents ($N_{\text{opt}} \propto C^{0.73}$), non-embedding counting, seven-orders-of-magnitude power laws.** Kaplan et al. 2020 (arXiv:2001.08361). The mid-schedule and counting diagnosis of step 10 is the now-standard reading, argued in Hoffmann et al. and subsequent analyses.
- **Data-constrained law: $D_{\text{eff}} = U + UR^{*}(1-e^{-R/R^{*}})$, $R^{*} \approx 15.4$; ~4 epochs near-free; runs to 900B tokens / 9B params.** Muennighoff et al. 2023 (arXiv:2305.16264). Boundary: their corpus and scale; the constant is a fit, not a universal.
- **Llama-3: 405B model, 419 unplanned interruptions over 54 days on 16,384 H100s; Llama-3-8B pretrained on 15T tokens (1,875 tokens/param).** Grattafiori et al. 2024 (arXiv:2407.21783), §3. The failure rate is one cluster, one facility, 2024 hardware — step 26 scales it as an anchor, flagged `[ESTIMATE]`.
- **Position interpolation: $m' = m/s$, extensions to 32k from 2k, fine-tuning within ~1,000 steps.** Chen et al. 2023 (arXiv:2306.15595). **NTK base scaling and YaRN's per-frequency ramp + temperature; ~10× fewer tokens than PI's fine-tune.** Peng et al. 2023 (arXiv:2309.00071).
- **H100: 989 TFLOP/s dense bf16 (SXM, without sparsity); node of 8 with ~900 GB/s NVLink; 400 Gb/s (≈50 GB/s) per-GPU inter-node fabric.** NVIDIA published specifications for the H100 SXM (the socketed-module form factor) and NVIDIA's reference 8-GPU server (DGX/HGX) topologies, 2022–2024. Boundary: "peak" is the dense figure — marketing tables often quote the 2× sparsity number.
- **GPU rental, October 2026: H100 ≈ \$2.2–3.3/hr at specialist clouds, market median ≈ \$3.25, hyperscaler on-demand to \$12+; A100 80GB ≈ \$1.1–1.5/hr specialist, spot lower; H100 prices rose ~22% into September 2026.** CloudZero, Akash/GetDeploying, and Thunder Compute pricing indexes, September–October 2026. Boundary: on-demand list rates; reserved and spot run materially lower; the crossing's \$120k–175k is `[ESTIMATE]` at these rates.
- **MFU 35–45% "good at this scale"; experimentation as a low multiple of the final run; the five-way budget split's ordering; anneal at ~10% of tokens; mix percentages; $\eta_{\text{peak}} \approx 3\times10^{-4}$ at 8B; activation constant $c \approx 34$ bytes.** `[ESTIMATE]` throughout, as marked inline: reconstructed from disclosed recipes (Llama-3 §3, open training reports, Megatron-line papers) rather than reported by any single source. The budget-split ordering in particular is argued, not disclosed — treated accordingly in the system section.
- **Running-example outputs (L = 2.06/2.04 nats, 25.7B/498B optimum, 8.8 days, 128 GB state, 8.6% bubble, $\tau_{\text{opt}} \approx 1.8$ h, attention-share percentages).** Computed in the chapter from the stated configuration and the sourced constants above; they are illustrations of machinery, not measurements of any real system.

---

## Next chapter

M4 takes the base model this run produced — a thing that can only continue text — and walks it through the post-training pipeline that makes it usable: instruction tuning, preference optimisation, and reinforcement learning against a verifier, run on the reader's own M3 checkpoint.
