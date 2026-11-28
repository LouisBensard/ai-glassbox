# M17 — Horizons: 1, 5, and 10 Years

*Everything You Need to Know About AI in 2026 · Chapter 17 of 18*

This chapter turns the map of artificial intelligence (AI) built in M0–M16 into bets that can be lost. It looks at three horizons: one year, five years and ten years. For each, it sorts the claims in circulation into three classes. Some are near-certain because the inputs are already committed. Some are genuinely contested, and for each of those the chapter names what the outcome hinges on. Some are mostly unknowable. Every contested claim is then written as a **forecast**: a statement, the source that will settle it, a threshold, a date and a probability. The chapter supplies the hygiene that keeps forecasts honest: reference classes and base rates, the test that separates a forecast from a wish, scoring, calibration and updating. It ends with an indicator dashboard to be reviewed every quarter. Five forecasts written on 13 November 2026, the *slate*, are carried through every step.

**Why this matters.** Every decision about AI is a forecast, whether or not anyone writes it down. A hiring plan assumes a capability date. A contract assumes a price curve. A build-versus-buy memo assumes which layer will become a commodity. A forecast that is never written down is never scored, so its author never learns whether their judgment is any good. The record shows the cost. Forecasters selected for their calibration on other topics gave under 10% on average to AI benchmark outcomes that then happened (step 7).

**What you will be able to do**

1. For each horizon, state what is near-certain, what is genuinely contested, and what the contested items hinge on.
2. Specify observable leading indicators with thresholds and dates.
3. Distinguish a forecast from a wish, including in your own reasoning.
4. Write falsifiable forecasts with calibrated probabilities and commit to reviewing them.

**Prerequisites.** Each result below is refreshed where it is first used.
- M0: evidence classes and the claim audit.
- M3: the scaling law, overtraining, and data-constrained scaling.
- M4: reinforcement learning from verifiable rewards.
- M5: dollars per million tokens.
- M6: cost per solved task; the verifier as the binding constraint.
- M7: confidence intervals and benchmark saturation.
- M8: error compounding and repeated-trial reliability.
- M11: the gap between a demonstration and a deployment.
- M12: capital expenditure, depreciation and margins.
- M14: how adoption is measured.
- M16: the competing definitions of general intelligence, the survey evidence, and the task-horizon metric.

**Scope boundary.**
- M16 owns the definitions of artificial general intelligence and the survey evidence on timelines. This chapter uses them only as reference classes and inputs.
- M12 owns the mechanics of capital spending and the arguments of the bubble debate. This chapter uses only their indicators.
- M14 owns adoption measurement. M13 owns lab strategy.
- Nothing here is investment advice.
- The slate's probabilities are this chapter's own judgments as of 13 November 2026. They are worked examples of the method, and they are scored like anyone else's.

---

## The short version

```mermaid
flowchart LR
    MAP[The map<br/>M0 to M16] --> H[Pick a horizon<br/>1, 5 or 10 years]
    H --> S{Sort each claim}
    S --> NC[Near-certain<br/>inputs committed]
    S --> C[Contested]
    S --> U[Mostly unknowable]
    C --> HG[Name the hinge]
    HG --> F[Write the forecast<br/>statement, source,<br/>threshold, date, probability]
    NC --> F
    F --> I[Indicators to watch]
    I --> D[Dashboard]
    D --> R[Quarterly review]
    R --> SC[Score what resolved]
    SC --> UP[Update the rest]
    UP --> F
```

A forecast about artificial intelligence is useful only if it can turn out wrong. "AI will transform work" cannot turn out wrong. "By the end of 2027, one named statistical series will cross one named value, with probability 0.3" can. This chapter is about writing the second kind and keeping them honest.

The work starts with a horizon. Over one year, much is already decided. The money for data centres is contracted, next year's models are mostly trained, and buildings take years to finish. Near-certain claims at this horizon are those whose inputs are already committed. Over five years, a few large questions are open, and each turns on something that can be watched. Will training bigger models keep paying off? Will reinforcement learning keep paying off? Will power run out? Will the spending cycle turn? Over ten years, the questions compound into each other, and credible people disagree by decades. That disagreement is itself information, mostly about which past episode each person thinks the present resembles.

A contested claim becomes a forecast once five things are attached. These are a plain statement, a named source that will settle it, a numeric threshold, a date, and a probability. Each forecast is then tied to an indicator: a number, published somewhere specific, that moves before the outcome does. The indicators sit on a dashboard that is reviewed every quarter. At each review, resolved forecasts are scored, open ones are updated in proportion to what the indicators showed, and nothing already written is quietly edited.

Three habits keep the practice honest. The first is to start every estimate from how often similar things have happened before. The second is to check every forecast for wishing: a forecast moves with evidence, and a wish does not. The third is to score every forecast with a rule that cannot be gamed, so that over many forecasts the record shows whether a stated 70% really happens about 70% of the time. The last section builds the dashboard, and the review loop keeps it alive.

---

## The system

Ten components make up the practice. Each is named here, connected to the others, and tested by asking what fails without it. The rest of the chapter opens them one at a time.

```mermaid
graph TD
    HZ[Horizon] --> CC[Claim class]
    CC --> HG[Hinge]
    RC[Reference class<br/>and base rate] --> FC[Falsifiable forecast]
    HG --> FC
    FC --> IN[Indicator]
    IN --> DB[Dashboard]
    DB --> RV[Review loop]
    RV --> UR[Update rule]
    UR --> FC
    RV --> SR[Scoring rule]
    SR --> CR[Calibration record]
    CR -. adjusts .-> FC
```

- **The horizon.**
  - What it is: the date by which a claim is to be judged. This chapter uses one year (to November 2027), five years (to 2031) and ten years (to 2036).
  - What fails without it: a claim with no date can be deferred forever, so it is never wrong. "Artificial general intelligence (AGI) is coming" survives any amount of time passing.
- **The claim class.**
  - What it is: a sorting of each claim into near-certain, contested, or mostly unknowable. Near-certain means its inputs are already committed: signed contracts, trained models, buildings under construction. Contested means competent people disagree, and the disagreement could be settled by something observable within the horizon. Mostly unknowable means the outcome depends on so many contested items in sequence that no observation available now narrows it much.
  - What fails without it: effort goes to the wrong places. Effort spent re-arguing near-certain claims is wasted. Near-certain claims treated as open get hedged into uselessness. Unknowable claims stated with confidence are the most common product of public AI commentary.
- **The hinge.**
  - What it is: the specific uncertain quantity a contested outcome depends on. One example is the price at which a given capability can be bought. Another is whether grid connections arrive on schedule.
  - What fails without it: a disagreement stays a clash of conclusions, with no way to settle it. Naming the hinge turns "will agents work next year?" into "will repeated-trial success on long tasks cross a stated threshold?", which can be watched.
- **The falsifiable forecast.**
  - What it is: a statement with a named resolution source, a numeric threshold, a date, and a probability strictly between 0 and 1.
  - What fails without it: nothing can be scored. Without scoring there is no feedback, and judgment does not improve.
- **The reference class and its base rate.**
  - What it is: the set of past situations the present is taken to resemble, and how often the outcome in question happened in that set.
  - What fails without it: estimates start from the vividness of the present case, which is the strongest known source of overconfidence in forecasting. The ten-year disagreement in this field is, at bottom, a disagreement about the reference class.
- **The indicator.**
  - What it is: an observable that moves before the outcome does. Each indicator has a named source, a current value with its date, a threshold, a direction of update, a checking cadence, and a rule for what to do if the source stops publishing.
  - What fails without it: a five-year forecast stays untouched for five years, then is suddenly right or wrong, and teaches nothing in between.
- **The dashboard.**
  - What it is: one table holding every indicator and every forecast, with current values and the date each was last checked.
  - What fails without it: indicators are checked when they make the news. That selects for the surprising ones, which is a biased sample.
- **The review loop.**
  - What it is: a fixed quarterly cadence. Each quarter, check every indicator, record every update with its reason, score whatever resolved, and freeze the old text.
  - What fails without it: forecasts are revised silently. A record that has been revised silently records nothing.
- **The update rule.**
  - What it is: how much a forecast should move when an indicator reading arrives, stated in proportion to how much more likely that reading is if the forecast is true than if it is false.
  - What fails without it: two characteristic errors. One is lurching on every headline. The other is never moving at all.
- **The scoring rule and the calibration record.**
  - What it is: a rule that turns each resolved forecast into a penalty, plus the running record of whether stated probabilities match observed frequencies.
  - What fails without it: a forecaster cannot tell luck from skill. A forecaster who says 90% about everything looks brilliant in a good year.

The system as a whole has a name in the forecasting literature: **forecast hygiene**. It means the discipline of writing forecasts that can be scored, scoring them, and learning from the score. This chapter's analogy for it is a weather service's forecast office.
- The office does not say "unsettled weather ahead". It says "70% chance of at least 0.2 mm of rain at the airport gauge between 09:00 and 21:00 on Tuesday".
- It checks its stations on a schedule.
- It scores itself against what fell into the gauge.
- Its standard scoring rule, the Brier score, was invented for exactly that job.

---

# Part 1 — One year (to November 2027)

A year is short relative to the physical lead times of this industry. A training run, a data centre and a supply contract each take most of a year or more from decision to effect, so most of what will be true in November 2027 is already in motion. The near-certain items below are the ones whose inputs are committed. The contested items are where the inputs are committed but the outcome still depends on a quantity nobody controls. Step 1 first fixes what a forecast is, because every later section writes them.

Six terms from earlier chapters recur from here on:
- A **token** is the unit of text a model reads and writes, a word or part of a word (M2).
- A **frontier** model is one at the leading edge of capability at its date.
- **Pretraining** is the long first training stage, on a very large text corpus (M3).
- **Post-training** is the later stages that shape behaviour, including reinforcement learning against checkable answers (M4).
- A **benchmark** is a fixed set of test items with a scoring rule (M7).
- An **agent** is a model that decides its own next action, repeatedly, in a loop with tools (M8).

## Step 1 — The anatomy of a falsifiable forecast

### Why

The forecast office's bulletin can be wrong; the pub's "weather's turning" cannot. The difference is not confidence but structure: the bulletin names a gauge, an amount, a window and a probability, and on Wednesday morning the gauge either holds 0.2 mm or does not. Without that structure, two failures are guaranteed. A claim with no resolution source ends in an argument about what it meant. A claim with no probability throws away the forecaster's confidence, so "it will rain", said once with certainty and once on a hunch, scores the same. A simpler design, writing only yes-or-no predictions, makes every forecaster either right or wrong on each claim. Measuring calibration then takes hundreds of claims, and an overconfident forecaster cannot be told from a lucky one.

### Operation

A forecast is a five-part record:

$$
F = (s,\ R,\ \theta,\ t,\ p)
$$

It resolves to an outcome that is exactly 0 or 1:

$$
o(F) = \mathbf{1}\big[\ R \text{ reports } X \ge \theta \text{ for a period ending on or before } t\ \big] \in \{0, 1\}
$$

The record is well formed only if all five conditions hold:

1. $R$ is named before the outcome is known.
2. $X$ and $\theta$ are numbers, or $X$ is an event that $R$ either reports or does not.
3. $t$ is a calendar date.
4. $0 < p < 1$.
5. A third party holding only $F$ and $R$ could compute $o(F)$ without asking the author.

### Terms

- $F$ — the forecast as a record. Once written, it is frozen; later changes are new records that point back to it.
- $s$ — the statement, in plain words. It exists for humans; $R$, $\theta$ and $t$ are what actually resolve it.
- $R$ — the **resolution source**: the named publication whose number settles the forecast, such as a filing, a statistical series, or a database.
- $X$ — the quantity $R$ reports.
- $\theta$ — the **threshold**: the value of $X$ that separates yes from no.
- $t$ — the **resolution date**: the last date on which $R$'s report can count.
- $p$ — the **probability**: the author's stated chance that $o(F) = 1$. It is never exactly 0 or 1, because no observable is certain and step 6's scoring would punish certainty without limit.
- $\mathbf{1}[\cdot]$ — the indicator function: 1 if the bracket is true, 0 if not.
- $o(F)$ — the **outcome**, known only once $R$ reports or $t$ passes.
- **falsifiable** — able to turn out false by a check anyone can run. The test is condition 5.

### If removed

Without the record, forecasts cannot be scored, compared or reviewed. Every later step consumes $F$:
- step 6 scores $p$ against $o$;
- step 8 moves $p$;
- step 9 attaches indicators to $R$ and $\theta$.

Without condition 5 in particular, the forecast resolves by the author's reinterpretation. Forecasts settled that way have a remarkable record of having been right.

### Example

The vague claim is "AI infrastructure spending will keep growing next year". It names no source, no amount and no date, so no outcome can contradict it. To make it falsifiable, pick the four largest buyers and the line in their quarterly filings that measures cash spent on buildings and equipment. The filings are the 10-Qs, the quarterly reports United States (US) public companies file with the Securities and Exchange Commission (SEC). The line is purchases of property and equipment; Microsoft calls it additions to property and equipment. Then read the most recent quarter, the third calendar quarter (Q3, July–September) of 2026, against the same quarter a year earlier. Q1, Q2 and Q4 name the other calendar quarters.

| Company | Q3 2025 ($M) | Q3 2026 ($M) | Ratio |
|---|---:|---:|---:|
| Microsoft (fiscal Q1 2027; additions to property and equipment) | 19,394 | 39,367 | 2.03 |
| Alphabet (purchases of property and equipment) | 23,953 | 51,355 | 2.14 |
| Amazon (purchases of property and equipment, before proceeds) | 35,095 | 77,259 | 2.20 |
| Meta (purchases of property and equipment) | 18,829 | 33,942 | 1.80 |
| **Combined** | **97,271** | **201,923** | **2.08** |

Two definitional details belong in the record, because they decide resolution.
- Microsoft's line excludes assets acquired under finance leases.
- Amazon's line is gross. Amazon reports proceeds from sales and incentives separately, $1,381M in Q3 2026.

The first forecast on the slate:

- $s$: the four companies spend more cash on property and equipment in Q3 2027 than in Q3 2026.
- $R$: the four Q3 2027 10-Qs, on the lines named in the table.
- $\theta$: \$201,923M combined.
- $t$: 30 November 2027. Large companies must file within 40 days of quarter end, so all four 10-Qs will be public by then.
- $p$: 0.80.

**Why 0.80 and not 0.95.**
- *For.* Three of the four said in October 2026 that 2027 spending would rise:
  - Alphabet expects capital expenditure to "increase significantly";
  - Amazon expects to spend "meaningfully more";
  - Meta expects to keep investing "aggressively".
- *Against: Microsoft.* Microsoft cut its calendar-2026 outlook to about \$170 billion because third-party data-centre capacity arrived late.
- *Against: Amazon's lumpy quarter.* Amazon's third quarter was a peak.
  - Nine-month purchases net of proceeds were \$172,188M.
  - Its roughly \$220 billion guidance for the full year therefore implies a fourth quarter of about \$47.8 billion net, against \$75.9 billion net in Q3.
  - That figure is derived by assuming the guidance uses the net figure.
  - F1 compares against a high quarter for Amazon, so one company's lumpiness can sink it even in a growing year.

The rest of the slate is written the same way. Each probability is set by the step that owns its reasoning:

| ID | Horizon | Statement (short) | Resolution source | Threshold | Date | $p$ |
|---|---|---|---|---|---|---|
| F1 | 1 year | Four-company Q3 2027 property and equipment spend exceeds Q3 2026 | Q3 2027 10-Qs | \$201,923M | 30 Nov 2027 | 0.80 |
| F2 | 1 year | A published 50% time horizon (§1.2) for a publicly available model reaches 100 hours | METR (Model Evaluation and Threat Research), or a successor suite METR states is comparable | 100 h | 31 Dec 2027 | step 2 |
| F3 | 5 years | A training run of at least $2\times10^{29}$ FLOP (floating-point operations) exists | Epoch AI's notable-models database | $2\times10^{29}$ FLOP | 31 Dec 2031 | step 3 |
| F4 | 5 years | The four-company spend falls year on year for two consecutive quarters | Quarterly 10-Q and 10-K filings | two consecutive year-on-year declines | 31 Dec 2030 | step 5 |
| F5 | 10 years | US nonfarm business labour productivity grows at least 2.5% a year on average over 2027–2036 | US Bureau of Labor Statistics (BLS) | 2.5% a year | 31 Mar 2037 | step 4 |

*In the tracker: Forecasts tab, rows F1–F5.*

---

## 1.1 Near-certain within a year

A claim is near-certain at this horizon when its inputs are already committed and reversing them would take longer than the horizon. Four claims meet that bar. For each, the table records what would have to happen for it to fail anyway.

| Claim | Evidence (dated) | Why it is committed | What would break it |
|---|---|---|---|
| **Compute already contracted gets built and paid for** | Four-company Q3 2026 spend \$201.9B, 2.08× a year earlier. Not-yet-commenced leases, mostly data centres, at 30 Sep 2026: Microsoft \$364.6B, Alphabet \$130.5B (10-Qs). Three of four guide 2027 higher | Leases and purchase orders are signed; construction is under way | A demand shock severe enough to cancel signed commitments. Not seen in any modern capital cycle within one year of signing |
| **Next year's frontier models are mostly already trained** | Restricted models more capable than the public ones existed in 2026: Mythos-class models were held to approved organisations, and METR's November assessment charts unreleased internal models above public ones | A frontier pretraining run, plus post-training, takes many months. What ships by late 2027 is largely in training or finished now | Release decisions, not training. Availability can change for reasons outside the lab, as in June 2026 |
| **Physical buildout sets deployment dates** | Microsoft lowered its 2026 spending outlook because third-party data-centre capacity arrived late. US interconnection queues held 2,061 gigawatts (GW) of generation and storage seeking connection (the 2025 queue report of Lawrence Berkeley National Laboratory, LBNL) | Buildings, grid connections and transformers have multi-year lead times that money cannot shorten within a year | Nothing within a year. This sets *when* contracted compute arrives, not *whether* |
| **The price of a fixed capability keeps falling** | The cost of a given level of performance fell about 47% per quarter, about 13× a year, over the three years to September 2026 (Epoch AI) | Competition, hardware and algorithmic efficiency each push independently | A halt in all three at once. Note this claim is about a *fixed* capability; spending per task is contested (§1.2) |

> **Refresher — from M15 (§3): the June 2026 suspension.** Access to Anthropic's Fable 5 and Mythos 5 was suspended from 12 June to 30 June 2026 under a US export-control directive on national-security grounds. It was restored from 1 July: Fable globally, Mythos 5 to approved US organisations. M15 classifies it as a regulatory action. No misalignment incident was involved, and the reported trigger was a misuse concern. The rationale is held `[CONTESTED]`.

That episode is why the second row reads "release decisions, not training". A forecast about which capabilities the *public* can buy by a date has to price policy as well as engineering. The engineering part is the near-certain part.

The third row is deliberately narrower than "power will bind". The Microsoft evidence is about capacity built by third parties arriving late. That is construction and delivery, of which power and grid connection are one part. Whether *power specifically* caps the size of frontier training runs is a five-year question (§2.1).

## 1.2 Contested within a year

Three one-year questions are genuinely open. On each, competent people disagree, and the disagreement can be settled by something published before November 2027.

### Agent reliability thresholds

> **Refresher — from M16 (§5): the task-horizon metric.** A model's **50% time horizon** is the length of task, measured in the time it takes a skilled human expert, at which the model succeeds half the time. It is fitted from success rates across a suite of software, machine-learning and security tasks of known human duration. The 80% horizon is the same at four-in-five success. METR's current suite, Time Horizon 1.1, puts the early Claude Mythos Preview at a 50% horizon of at least 16 hours. METR warns that measurements above 16 hours are unreliable on this suite, which has only a handful of tasks that long. METR's time-horizon page stopped updating on 8 September 2026. Extrapolating the metric is `[CONTESTED]` even where its measurement is sound.

> **Refresher — from M8 (§6): error compounding and repeated trials.** An agent completing $n$ sequential steps, each independently correct with probability $p$, succeeds end to end with probability $p^n$. This is the naive bound. Observed agents can beat it by recovering from errors, or do worse than it when errors condition later steps. $\text{pass@1}$ is the single-trial success rate. $\text{pass}^k$ is the probability that *all* $k$ independent trials succeed, which is the honest measure for work that must succeed every time. The two diverge sharply: a task solved 80% of the time has $\text{pass}^5 \approx 0.33$ if trials are independent.

The contested question is not whether agents can complete long tasks. Some complete tasks taking human experts a working day. The question is whether they complete them *reliably enough to be left alone*, and there the published numbers diverge.
- METR measured an early version of Claude Mythos Preview. Its 50% time horizon was at least 16 hours. Its 80% horizon was about 3 hours 6 minutes.
- So the length of task the model completes four times in five is roughly a fifth of the length it completes half the time.
- METR's May 2026 report found that, on tasks over eight hours, at least 16% of the runs scored as successes were judged illegitimate on review.

One side reads the 50% figure and the trend as the story. The other reads the 80% figure, the illegitimate-success rate and $\text{pass}^k$ as the story.

The hinge is verifier progress: how cheaply the success of a long task can be checked.

> **Refresher — from M6 (§4, §6): the verifier as binding constraint.** With an exact checker, any correct attempt among many can be found, so sampling more buys accuracy until the checker runs out. Without one, selection falls to a vote or a learned judge, both of which stop improving long before the attempts stop containing right answers. Cost per solved task with an exact checker is (cost of one attempt + cost of one check) ÷ (probability an attempt succeeds). This is why the domains where inference compute pays are the ones with cheap, reliable checkers.

Domains with cheap checkers, such as code with tests and mathematics with proof checkers, can convert raw capability into reliability by retrying. Domains without them cannot. The one-year indicator is therefore paired:
- the gap between 50% and 80% horizons, where any instrument still publishes both;
- repeated-trial success ($\text{pass}^k$) on a published agent benchmark in a domain with no cheap checker.

### The unit-economics inflection

> **Refresher — from M5 (step 36): dollars per million tokens.** Self-hosted cost is the accelerator's hourly price divided by output tokens actually served in that hour: (hourly cost ÷ 3,600) ÷ (utilisation × throughput at the operating point) × 10⁶. Utilisation and batch decisions dominate the result, not the hardware's peak. A published price for an application programming interface (API) is the same division done with the provider's own hardware, utilisation, precision and margin.

> **Refresher — from M12 (§1, §5): why agentic use compresses margin.** Serving demand grows faster than users, because tokens per task rise at the same time as tasks per user. For a lab that rents its compute, the compute is an operating cost: serving compute is booked as cost of revenue, and training and research compute as research and development. When a subscription is priced per seat and an agentic user consumes many times the tokens of a chat user, gross margin on that user falls even as adoption rises.

Two curves run in opposite directions.
- The price of a fixed capability falls about 13× a year (§1.1).
- Tokens spent per task rise, as reasoning and agentic use spread. M6's example: the same model on the same puzzle set cost \$26 a task at one setting and \$4,560 at another.

The contested question is which curve wins at the level of a company's books within a year. It shows in three places:
- whether model providers' gross margins widen or narrow;
- whether buyers' spending per completed task falls;
- whether the large builders' cash flow turns.

The evidence cuts both ways.
- Reported annualised revenue run rates for OpenAI and Anthropic combined rose from about \$30 billion at the start of 2026 to about \$105 billion by late summer. These figures are unaudited and the two companies do not compute them the same way. They are also **Anthropic-related** (the author's developer is one of the two companies).
- On the other side, Amazon's free cash flow over the twelve months to September 2026 was an outflow of \$42.4 billion, driven by a \$94.8 billion year-on-year increase in property and equipment spending.

The hinge is the inference cost curve measured *per task*, not per token. The indicator is cost per solved task on a fixed task set, re-measured quarterly, which few organisations publish. Its proxy is the providers' disclosed gross margins.

### Whether AI is accelerating AI research

One question connects the three horizons: is AI now speeding up the research that improves AI? If it is, every trend in this chapter steepens. If it is not, the trends continue at their measured rates.

The first external measurement arrived on 5 November 2026, and it is **Anthropic-related**: it measured Anthropic, the author's developer. METR ran a high-access evaluation inside Anthropic from 12 August to 29 October 2026. Its headline measurement:
- **What was measured.** AECI, Anthropic's internal version of the Epoch Capabilities Index, aggregates scores on mostly internal benchmarks of well-specified tasks.
- **The result.** Since October 2025, AECI has grown at **1.9 times** its earlier rate (95% confidence interval 1.5–2.8×): about 15 index points a year before the break and about 29 after.

Around that measurement, METR gave its *subjective* judgement:
- Overall capability progress at Anthropic is running at about 2× its March 2024 – October 2025 pace, with 1.3× to 3× plausible.
- Perhaps 80% of the current acceleration is attributable to AI being used in research.

The measurement and the judgement are different kinds of evidence and should not be merged. The 1.9× is a fitted slope ratio on an index outsiders cannot inspect. The 2× and the 80% are METR staff's synthesis of evidence that Anthropic, under the agreement, was able to redact. METR says Anthropic redacted a majority of the evidence it found most informative.

The dispute is live in a specific, checkable form.
- **Trend break or one-time jump.** METR's fits favour a **trend break**, a permanently faster slope, over a **one-time jump** at Mythos Preview followed by the old slope. On later models held out of the fit, the slope-change model had lower error and won in 81% of bootstrap resamples.
- Earlier Anthropic system cards had favoured the one-time jump.
- METR also cautions that the index's data points lag research and are sparse.
- The two readings make different predictions for the next two or three model releases. That makes the index's slope over the next year an indicator in its own right (§5).

---

## Step 2 — Extrapolating a measured trend, and the instrument under it

> **Instrument risk** — the indicator this step leans on has stopped publishing.

### Why

The forecast office extrapolates a pressure trend: the barometer has fallen 2 hectopascals every three hours, so a front arrives by evening. Two things can make that extrapolation fail, and both happen to the most-quoted trend in AI.
- *The rate itself is uncertain.* An uncertain rate compounded forward gives an outcome uncertain by a multiple, not by a percentage.
- *The station can go dark.* A barometer reading off the end of its scale, or a station that stops reporting, leaves nothing to resolve against however good the trend was.

The simpler design takes the headline doubling time, compounds it forward, and states the result as a date. It fails in both ways. It reports a single value where the honest output is a range several-fold wide. And it writes a forecast that cannot resolve if the instrument stops.

The task-horizon metric was refreshed in §1.2. Its doubling time is the quantity extrapolated here.

### Operation

Exponential extrapolation from an anchor measurement:

$$
H(t) = H_0 \cdot 2^{(t - t_0)/D}, \qquad \text{equivalently} \qquad \log_2 \frac{H(t)}{H_0} = \frac{t - t_0}{D}
$$

Uncertainty in the doubling time is carried through by evaluating at the ends of its interval:

$$
H_{\text{low}}(t) = H_0 \cdot 2^{(t - t_0)/D_{\text{high}}}, \qquad H_{\text{high}}(t) = H_0 \cdot 2^{(t - t_0)/D_{\text{low}}}
$$

The date at which a threshold $\theta$ is reached on trend:

$$
t_\theta = t_0 + D \log_2 \frac{\theta}{H_0}
$$

The forecast probability splits into whether the instrument reports at all, and what it reports if it does:

$$
P(F) = P(M) \cdot P(H \ge \theta \mid M)
$$

### Terms

- $H(t)$ — the projected 50% time horizon at date $t$, in hours of human-expert time.
- $H_0$ — the anchor measurement: here, at least 16 hours. It is a floor, not a point.
- $t_0$ — the anchor date. Here it is 7 April 2026, the launch date of Claude Mythos Preview; METR plots horizons by model release date.
- $D$ — the **doubling time**, in days. METR's Time Horizon 1.1 fit gives 130.8 days for models since 2023 (95% confidence interval 107 to 161), and 88.6 days for models since 2024.
- $D_{\text{low}},\ D_{\text{high}}$ — the ends of the doubling-time interval. The *shorter* doubling time gives the *higher* projection.
- $\log_2$ — the base-2 logarithm: the number of doublings between two values.
- $t_\theta$ — the date the trend crosses the threshold $\theta$.
- $M$ — the event that a measurement is published on an instrument that can resolve the forecast, here METR's or a successor suite METR states is comparable.
- $P(H \ge \theta \mid M)$ — the probability that the published value clears the threshold, given that one is published.
- **death rule** — the clause stating how the forecast resolves if the instrument stops. Here, no qualifying publication by $t$ means $o = 0$.

### If removed

Without the interval, the forecast inherits the false precision of a single doubling time. The ±20% around 130.8 days becomes a fourfold range by the end of 2027, which no point estimate conveys. Without the split into $P(M)$ and the conditional, the largest uncertainty is invisible. That uncertainty is not how capable models become. It is whether anyone publishes a measurement that can settle the question. Without the death rule, a forecast about a discontinued instrument never resolves. It sits on the dashboard as neither right nor wrong, which is exactly how unfalsifiable claims hide.

### Example

F2's anchor is the floor of 16 hours on 7 April 2026. The resolution date is 31 December 2027, 633 days later. Projected 50% horizons at that date:

| Doubling time $D$ (days) | Source of $D$ | Doublings in 633 days | Growth factor | Projected $H$ on 31 Dec 2027 |
|---:|---|---:|---:|---:|
| 161 | slow end of the 95% interval | 3.932 | 15.3× | 244 h |
| 130.8 | central fit since 2023 | 4.839 | 28.6× | 458 h |
| 107 | fast end of the 95% interval | 5.916 | 60.4× | 966 h |
| 88.6 | central fit since 2024 | 7.144 | 141.5× | 2,264 h |

The interval on $D$ spans about ±20% of its centre. The projection spans 244 to 966 hours, a factor of four, and a fifth row using the post-2024 rate is nine times the first. That widening is what compounding does to an uncertain rate, and it is the main lesson of the table.

Now the threshold. F2 sets $\theta = 100$ hours, about two and a half full-time working weeks of expert effort. Reaching it from 16 hours takes $\log_2(100/16) = 2.644$ doublings. The trend crosses 100 hours:
- on 7 June 2027 at $D = 161$;
- on 19 March 2027 at $D = 130.8$;
- on 15 January 2027 at $D = 107$;
- already, by late November 2026, at $D = 88.6$.

So if the trend holds and anything measures it, 100 hours is cleared before the resolution date at every rate in the table. Taken alone, $P(H \ge \theta \mid M)$ would be high. Three things pull it down:
- the trend may bend, which is `[CONTESTED]`;
- METR's scoring counts detected cheating as failure, and for GPT-5.6 Sol that rule turned one model's estimate from over 270 hours into about 11 hours;
- a new suite recalibrates, as Time Horizon 1.1 shifted individual models' estimates from the older suite.

Three things push it up:
- 16 hours is a floor;
- the measured model was an early version;
- the public frontier will be at least one generation past it by the end of 2027.

F2 takes $P(H \ge 100\ \text{h} \mid M) = 0.80$ `[ESTIMATE]`.

The instrument is the binding term. F2 requires the measurement to be of a *publicly available* model, and Mythos Preview itself is restricted. The current suite cannot measure much beyond 16 hours. METR's page stopped updating in September. METR's September report on Opus 5.5 did not lead with a time horizon at all, and its November report on Anthropic measured research acceleration directly instead. A comparable successor suite has to be built, run on a public model, and published within about thirteen and a half months. F2 takes $P(M) = 0.40$ `[ESTIMATE]`. The two together:

$$
P(F_2) = 0.40 \times 0.80 = 0.32
$$

F2 is written with its death rule: no qualifying publication by 31 December 2027 resolves it as 0. That is a choice, not a technicality. F2 is about the existence of a public measurement as much as about capability. A forecaster who believes the capability will be there but doubts the measurement should hold exactly this split, and step 8 shows how each half updates differently when news arrives.

*In the tracker: Forecasts tab row F2 (p = 0.32, with P(M) and P(H ≥ θ | M) in their own columns); Indicators tab row I2, carrying the death rule.*

---

# Part 2 — Five years (to 2031)

At five years the committed inputs run out. Contracts signed in 2026 cover 2027 and some of 2028. Beyond that, whether the build continues depends on whether it pays. Five questions are genuinely contested at this horizon. Each has a hinge that can be watched, and none is settled by argument. §2.1 lays them out. Step 3 shows how to turn a contested outcome into a probability by working through its hinges, using F3.

```mermaid
graph LR
    D[Data supply] --> PT[Pretraining<br/>keeps paying?]
    V[Verifier coverage] --> RL[Reinforcement learning<br/>hits a wall?]
    G[Grid and on-site<br/>generation] --> PW[Power caps<br/>run size?]
    REV[Revenue vs<br/>depreciation] --> CAP[Capital cycle<br/>corrects?]
    PT --> F3[F3: a 2e29<br/>FLOP run by 2031]
    PW --> F3
    CAP --> F3
    CAP --> F4[F4: two quarters<br/>of falling spend]
    RL --> LH[Long-horizon<br/>reliability]
    LH --> REV
```

## 2.1 The contested questions

### Does pretraining scaling keep paying?

> **Refresher — from M3 (§3): the scaling law and its data limit.** Final loss follows $L(N, D) = E + A N^{-\alpha} + B D^{-\beta}$: an irreducible floor plus two power-law penalties, one shrinking with parameters $N$ and one with training tokens $D$. Training compute is $C \approx 6ND$. Compute-optimal training uses about 20 tokens per parameter. Production trains far past that on purpose, because serving cost is linear in $N$ for the model's whole life. When unique data runs out, repetition is cheap: about 4 epochs are nearly free, with diminishing value after.

The law says loss keeps falling with compute. The contest is over two things the law does not say.

The first is whether the data exists to keep scaling compute-optimally.
- Epoch AI's 2024 estimate puts the stock of public human-generated text at about 300 trillion tokens, with a 90% interval of 100 to 1,000 trillion.
- On current trends, training datasets reach that stock between 2026 and 2032, median 2028.
- Repetition, multimodal data and synthetic data each stretch it by amounts that are themselves `[CONTESTED]`.

The second is whether lower loss keeps buying capability that someone pays for. M4 showed that most visible capability gain since 2023 came from post-training, not from pretraining loss.

The largest training run in Epoch's database as of 7 November 2026 is OpenAI's GPT-6 Astra, estimated at $9.4\times10^{26}$ FLOP. That is Epoch's estimate, not a disclosure. On Epoch's long-run trend of about 4.5× a year in the compute of notable models, the frontier grows a hundredfold in a little over three years.

**Hinge:** data supply, and the conversion rate from pretraining loss to paid capability.
**Indicators:**
- the largest run in Epoch's database, checked quarterly;
- disclosed or estimated pretraining token counts for frontier releases.

### Does reinforcement-learning scaling hit a wall?

> **Refresher — from M4 (§5): reinforcement learning from verifiable rewards.** For each prompt the policy samples a group of completions. A verifier scores each one, for example an exact-match checker on a final answer. Completions above the group's average are made more likely and the rest less likely, with a penalty holding the policy near a reference model. It works only where correctness can be checked cheaply. That is why reasoning gains have concentrated in mathematics and code, and why the boundary of verifiability is the boundary of the method.

The pretraining law is a power law with no ceiling short of the floor $E$. The contested question is whether reinforcement learning has the same shape.
- Meta's 2025 ScaleRL study fitted **sigmoidal** curves of performance against reinforcement-learning (RL) compute. These rise and then level off at an asymptote. In the study's long runs, a power-law fit, the standard pretraining tool, overshot where performance actually levelled.
- A study at ACL 2026, the annual meeting of the Association for Computational Linguistics, fitted a power law to RL post-training on mathematical reasoning, but found that learning efficiency saturates as models grow.
- A 2026 synthetic-domain study found that post-RL performance is predicted by pretraining loss, and that the compute-optimal share of RL grows as total compute grows.

The two readings conflict. On the first, RL at fixed scale is a sigmoid with an asymptote. On the third, the asymptote rises with the base model. The crux is whether a ceiling found at one scale moves at the next.

**Hinge:** whether verifiable domains widen (the verifier again), and whether each RL plateau rises with the base model underneath it.
**Indicator:** gains per release on held-out verifiable benchmarks, set against any disclosed share of compute spent on RL.

### Does power cap the size of frontier training runs?

C1 settled the one-year version: physical buildout already sets *when* contracted compute arrives. The five-year question is different. Does power cap *how large* a single training run can be?

Epoch's 2024 analysis judged power the constraint likely to bind first, with chip manufacturing second. In that analysis:
- campuses of 1 to 5 gigawatts (GW) by 2030 would support runs of about $10^{28}$ to $3\times10^{29}$ FLOP;
- training spread across several sites could tap 2 to 45 GW and support $2\times10^{28}$ to $2\times10^{30}$ FLOP, if the links between data centres are fast enough.

GPT-6 Astra's training reportedly drew about 233 megawatts. That is Epoch's estimate, built on a reported count of more than 100,000 GB200 chips. So the largest known run used about a fifth of a gigawatt.

**Hinge:** how fast multi-gigawatt sites are energised, whether by grid connection or by generation on site, and whether distributed training becomes routine.
**Indicator:** the largest single AI campus actually energised, in megawatts in service rather than announced.

### Does the capital cycle correct?

> **Refresher — from M12 (§4, §6): where the bubble argument lives.** Capital expenditure becomes cost only through depreciation. The useful-life assumption chosen for servers and accelerators decides how fast spending hits earnings. A longer assumed life makes today's margins look better and pushes the cost into later years. The bear case is that revenue growth must outrun a coming wave of depreciation on hardware bought at peak prices. The bull case is that measured revenue is growing fast enough to absorb it. The disputed variable in both is the economic life of an accelerator, not its accounting life. `[CONTESTED]`

The wave is visible in the filings.
- **Microsoft:** quarterly depreciation was \$11.1 billion in the September 2026 quarter, against \$39.4 billion of additions to property and equipment. That spending reaches the income statement over the next several years.
- **Amazon:** free cash flow over the twelve months to September 2026 was an outflow of \$42.4 billion.
- **Revenue:** run rates rose roughly 3.5-fold in eight months (§1.2). Those figures are **Anthropic-related** (the author's developer is one of the two companies) and unaudited.

The question is whether revenue growth meets the depreciation wave before financing patience runs out.

**Hinge:** revenue growth against depreciation, at the economic life the hardware actually turns out to have.
**Indicators:**
- F4 itself: year-on-year change in combined quarterly spend;
- the ratio of depreciation to revenue at the four companies;
- free cash flow.

### Does long-horizon reliability improve smoothly or in steps?

Step 2's extrapolation assumed a smooth exponential. METR's November assessment favoured a permanently faster slope over a one-time jump, but on sparse, lagging data (§1.2). The same ambiguity runs through the reliability data. The gap between the 50% and 80% horizons may close steadily, or it may stay wide until some change in training or harness design closes it at once. Smooth improvement is forecastable from trend. Stepwise improvement is not, and it makes every trend-based date in this chapter wrong in a predictable direction: too late just before a step, too early just after.

**Hinge:** whether reliability tracks capability or lags it by a roughly constant factor.
**Indicator:** the ratio of 80% to 50% horizon on any instrument that publishes both, and $\text{pass}^k$ on long agentic tasks.

| Question | Hinge | Indicator to watch | Feeds |
|---|---|---|---|
| Pretraining keeps paying | Data supply; loss-to-capability conversion | Largest run in Epoch's database | F3 |
| RL scaling hits a wall | Verifier coverage; whether plateaus rise with scale | Gains per release on held-out verifiable benchmarks | (exercise) |
| Power caps run size | Multi-GW energisation; distributed training | Largest AI campus energised, MW in service | F3 |
| Capital cycle corrects | Revenue growth against depreciation | Four-company spend year on year; depreciation ÷ revenue | F3, F4 |
| Reliability smooth or stepwise | Reliability tracking capability | 80% ÷ 50% horizon; $\text{pass}^k$ | F2 |

## Step 3 — Decomposing a forecast over its hinges

> **Interested party** — the capital hinge's inputs are company guidance and unaudited run rates.

### Why

The office's five-day forecast for a coastal town does not guess rain directly. It conditions. *If* the low tracks north of the headland, rain is likely. *If* it tracks south, the town stays dry. The tracks get their own probabilities. Each branch is easier to judge than the whole, and the arithmetic says which uncertainty matters most.

The simpler design forms one overall impression of the outcome and writes it down. That fails in two ways. The impression silently assumes the most vivid scenario, which is usually the one where every hinge goes the same way. And it gives no guidance on which indicator to watch, because it never said which hinge the number depends on.

### Operation

The law of total probability over the joint states of the hinges:

$$
P(F) = \sum_{h} P(F \mid h)\, P(h)
$$

For two hinges $K$ and $W$, each with two states, the hinge probabilities factor in sequence:

$$
P(h) = P(K = k)\, P(W = w \mid K = k)
$$

Sensitivity to one hinge is the change in $P(F)$ per unit change in that hinge's probability:

$$
\frac{\partial P(F)}{\partial P(K = \text{holds})} = P(F \mid K = \text{holds}) - P(F \mid K = \text{corrects})
$$

### Terms

- $h$ — one joint state of all the hinges, such as "capital holds and power is available".
- $P(h)$ — the probability of that state.
- $P(F \mid h)$ — the probability of the forecast's outcome *given* that state. The judgment is made one branch at a time.
- $K$ — the capital hinge: *holds* (no correction severe enough to cancel frontier-scale projects before 2030) or *corrects*.
- $W$ — the power hinge: *available* (a single site, or linked sites, energised at the multi-gigawatt scale a $2\times10^{29}$ run needs by 2031) or *short*.
- $P(W \mid K)$ — power's probability *given* capital. The hinges are not independent, because money buys generation on site.
- **sensitivity** — how much the forecast moves per unit change in one input. A forecast is most worth updating on the indicator for its most sensitive hinge.
- **law of total probability** — the rule that a probability equals the weighted average of its conditional probabilities over a complete set of non-overlapping cases.

### If removed

Without decomposition, the forecast has no internal structure. An indicator reading arrives, and there is no way to say how much it should move the number. Step 8's update rule needs to know which branch the reading bears on. And the most common error in five-year forecasts goes unchecked: assuming the hinges are independent when they are coupled, or coupled when they are independent.

### Example

F3 asks whether a training run of at least $2\times10^{29}$ FLOP appears in Epoch's database by 31 December 2031.
- From GPT-6 Astra's $9.4\times10^{26}$ FLOP, the factor needed is $2\times10^{29} / 9.4\times10^{26} = 212.8$, which is 7.73 doublings.
- At 4.5× a year, that takes $\ln 212.8 / \ln 4.5 = 3.56$ years. Counted from Astra's September 2026 date, the trend reaches the threshold around **late March 2030**, a year and three quarters before $t$.
- The trend alone says yes. The hinges say whether the trend continues.

Branch judgments, as of 13 November 2026 `[ESTIMATE]` throughout:

| Capital $K$ | Power $W$ | $P(K)$ | $P(W \mid K)$ | $P(h)$ | $P(F_3 \mid h)$ | Contribution |
|---|---|---:|---:|---:|---:|---:|
| holds | available | 0.65 | 0.70 | 0.4550 | 0.80 | 0.3640 |
| holds | short | 0.65 | 0.30 | 0.1950 | 0.25 | 0.0488 |
| corrects | available | 0.35 | 0.35 | 0.1225 | 0.40 | 0.0490 |
| corrects | short | 0.35 | 0.65 | 0.2275 | 0.05 | 0.0114 |
| | | | | **1.0000** | | **0.4731** |

F3 is written at $p = 0.47$.

Why each conditional sits where it does:
- **0.80** (money and power both there): the run is affordable and energised. What remains open is whether a lab *chooses* one giant pretraining run, rather than spreading the compute over RL and inference.
- **0.25** (money but short power): distributed training across sites could still reach the threshold.
- **0.40** (power but a correction): someone with stranded capacity might still use it.
- **0.05** (neither): only a surprise in efficiency would get there.

Sensitivities, from the same table:

| Change | New $P(F_3)$ | Shift |
|---|---:|---:|
| $P(K)$ from 0.65 to 0.75 | 0.519 | +0.046 |
| $P(K)$ from 0.65 to 0.55 | 0.427 | −0.046 |
| Both $P(W \mid K)$ lower by 0.10 | 0.425 | −0.048 |
| $P(F_3 \mid \text{holds, available})$ from 0.80 to 0.60 | 0.382 | −0.091 |

$P(F_3 \mid K = \text{holds}) = 0.70 \times 0.80 + 0.30 \times 0.25 = 0.635$ and $P(F_3 \mid K = \text{corrects}) = 0.35 \times 0.40 + 0.65 \times 0.05 = 0.1725$, so the capital sensitivity is $0.635 - 0.1725 = 0.4625$ per unit, about 0.046 per tenth.

The table's lesson is that the largest single lever is the conditional in the first row. Given money and power, will labs still want one run that large? That is the "pretraining keeps paying" hinge, hidden inside a branch probability. A forecaster watching only capex and power would miss the indicator that moves F3 most: what the labs do with their largest clusters, one enormous run or many smaller ones.

*In the tracker: Forecasts tab row F3 (p = 0.47); the hinge table is reproduced on the F3 notes line.*

---

# Part 3 — Ten years (to 2036)

At ten years, every contested five-year question becomes an input to the next. The outcomes branch faster than any indicator can narrow them. That is the sense in which ten years is "mostly unknowable". It is not that nothing can be said. It is that the spread of honest forecasts stays wide whatever is observed in the next year or two. Those forecasts differ in what they assume, not in how carefully they reason. So the ten-year question is best approached by asking which assumption each forecaster has made. Step 4 shows that the deepest such assumption is the reference class.

```mermaid
flowchart TD
    Q[Ten-year question] --> RC1[Class: post-1973<br/>US productivity]
    Q --> RC2[Class: a general-purpose<br/>technology decade]
    Q --> RC3[Class: AI research<br/>feeding back on itself]
    RC1 --> B1[Base rate low]
    RC2 --> B2[Base rate high]
    RC3 --> B3[Base rate near 1,<br/>measurement may break]
    B1 --> W[Weight the classes]
    B2 --> W
    B3 --> W
    W --> P[The forecast]
```

## Step 4 — Reference classes and base rates

### Why

Before forecasting rain at the airport on a given March day, the office looks up the **climatology**: how often it has rained there on March days across the record. Every adjustment starts from that number. A forecaster who starts instead from "it feels like a wet spring" will be badly overconfident, because a vivid present case always feels more special than it is.

The difficulty in AI forecasting is that the record offers several climatologies, and they disagree. Which past episodes is the present one of? That choice, the **reference class**, often decides the forecast more than any later reasoning.

The simpler design picks one reference class, usually the one that agrees with the forecaster's existing belief. That fails because it hides the largest uncertainty in the forecast behind a single number.

### Operation

The base rate in a reference class $c$:

$$
b_c = \frac{\#\{\text{cases in } c \text{ where the outcome occurred}\}}{\#\{\text{cases in } c\}}
$$

When several classes are plausible, mix them by the credence that each is the right class:

$$
P(F) = \sum_{c} w_c\, P(F \mid c), \qquad \sum_c w_c = 1
$$

Here $P(F \mid c)$ starts at $b_c$ and is adjusted only for differences between the present case and the class that can be named.

### Terms

- **reference class** $c$ — a set of past situations judged similar enough to the present that their outcomes inform it.
- **base rate** $b_c$ — the fraction of those situations in which the outcome occurred. In forecasting it is also called the outside view; the present case's own specifics are the inside view.
- $w_c$ — the weight, or credence, that class $c$ is the right comparison. The weights are the forecaster's judgment and must sum to 1.
- $P(F \mid c)$ — the forecast if class $c$ were known to be right.
- **overlapping windows** — consecutive ten-year periods that share nine of their years. They are not independent cases, so the effective sample is closer to the number of *non-overlapping* windows.

### If removed

Without a base rate, forecasts start from the inside view and drift toward whatever story is most compelling. That is the mechanism behind the characteristic overconfidence of technology forecasts in both directions (§4.1). Without the mixture, the forecaster's choice of class is invisible, and two forecasters who disagree cannot locate their disagreement.

### Example

F5 asks whether US nonfarm business labour productivity grows at an average of at least 2.5% a year over 2027–2036. That is computed from the BLS annual averages as $(L_{2036}/L_{2026})^{1/10} - 1 \ge 0.025$. It is a forecast about whether AI shows up in the aggregate economy within a decade.

From the BLS quarterly index, taking annual averages for 1947–2025:

| Class | Windows | Windows at ≥ 2.5% a year | Base rate |
|---|---:|---:|---:|
| All ten-year windows since 1947 (overlapping) | 69 | 23 | 0.333 |
| Non-overlapping decades, 1948–2017 | 7 | 3 | 0.43 |
| Ten-year windows starting 1974 or later (overlapping) | 43 | 8 | 0.186 |
| Ten-year windows starting 1994–2001 (the information-technology boom) | 8 | 8 | 1.00 |

Reading the record:
- The long-run average is 2.15% a year over 1947–2025, and 1.93% over 2015–2025.
- Every qualifying window after 1973 sits inside the information-technology boom. Its peak was 3.00% a year over 1996–2005.
- The highest window in the whole record is 3.07% a year, over 1959–1968.

The three plausible classes correspond to three worldviews about AI:

| Class $c$ | What it assumes | $P(F_5 \mid c)$ | Weight $w_c$ | Contribution |
|---|---|---:|---:|---:|
| Post-1973 US economy | AI is one more technology absorbed slowly; diffusion, not capability, sets the pace | 0.19 | 0.50 | 0.093 |
| A general-purpose-technology decade, like 1995–2005 | AI does for the 2030s what information technology did for the late 1990s | 0.80 | 0.35 | 0.280 |
| AI research feeding back on itself | Capability compounds through automated research and reaches most cognitive work within the decade | 0.95 | 0.15 | 0.143 |
| | | | **1.00** | **0.516** |

F5 is written at $p = 0.52$ `[ESTIMATE]`. The conditionals and weights are this chapter's judgments.
- The first conditional is the base rate unadjusted.
- The second sits below the information-technology (IT) boom's 8-of-8. Its eight windows are one episode counted eight times, not eight independent cases.
- The third stops short of 1. Under the most extreme growth the statistics themselves may lag or mismeasure what is happening.

The table makes one point. The choice of class moves $P(F_5)$ from 0.19 to 0.95. No amount of careful reasoning *within* a class moves it that far. Two careful forecasters can sit at 0.2 and 0.9 and both be reasoning well. They disagree about which past the present resembles.

*In the tracker: Forecasts tab row F5 (p = 0.52); the class table on its notes line; Indicators tab row I5, the quarterly BLS productivity release.*

## 3.1 Why credible people disagree this widely

The ten-year disagreement has four sources. Each can be read off the public record.

**They forecast different things.**

> **Refresher — from M16 (§1, §3): definitions and surveys.** The definitions of general intelligence in circulation fall into five families:
> - cognitive breadth;
> - economic substitution;
> - skill-acquisition efficiency;
> - autonomous long-horizon work;
> - graded levels.
>
> Each asks a different question, and the same system routinely passes some and fails others. The longest survey series of published researchers, AI Impacts' Expert Survey on Progress in AI, puts the 50% year for high-level machine intelligence, "when unaided machines can accomplish every task better and more cheaply than human workers", at 2042 in its 2024 wave, with a 10% year of 2027. That 50% year was 2047 in the 2023 wave and 2059 in the 2022 wave. Lab leaders' central dates fall between the end of 2026 and about 2030, mostly under less demanding standards. The gap between the two populations has at least four causes, which a single stated date cannot separate: selection on belief, definition drift, incentive, and private information.

A forecast of a "superhuman AI researcher" and a forecast of "most remote jobs automated" can be years apart, and neither forecaster need be wrong. Many apparent disagreements are differences in what is being forecast.

**They use different reference classes.** Step 4's table is the whole argument in miniature.
- *Diffusion reasoning.* Narayanan and Kapoor's *AI as Normal Technology* argues that adoption and diffusion, not capability, set the pace of impact, as they did for electricity and the internet.
- *Research feedback.* The AI Futures Project's *AI 2027* and its successor models start from a different class: research that accelerates itself.

Each side's evidence is real. Each side's conclusion follows from its class.

**They weight evidence differently, including evidence most people cannot see.** The AI Futures Project's 10 November 2026 update leaned heavily on METR's assessment inside Anthropic (§1.2). That assessment's most informative evidence was redacted. A forecaster who trusts METR's synthesis updates sharply. One who weights only what can be checked updates less.

**They update at different speeds.** Forecasts in this field have moved in both directions within months:

| Forecaster | Milestone | Earlier | Later | Date of change |
|---|---|---|---|---|
| Daniel Kokotajlo (AI Futures Project) | Automated coder, median | late 2029 | mid 2028 | 2 Apr 2026 |
| Eli Lifland (AI Futures Project) | Automated coder, median | early 2032 | mid 2030 | 2 Apr 2026 |
| Daniel Kokotajlo | Superhuman AI researcher, median | Dec 2028 | May 2027 | 10 Nov 2026 |
| Eli Lifland | Superhuman AI researcher, median | — | Aug 2027 | 10 Nov 2026 |
| Metaculus community | First general AI system announced, median | 2031 (Feb 2026) | Dec 2030 (Oct 2026) | 2026 |
| Forecasting Research Institute panel (Apr–May 2026) | 80% success on tasks of 8 hours or more | superforecasters (forecasters selected for strong records in earlier tournaments) 2028; experts 2030; public 2037 | — | May 2026 |

Notes on the table:
- During 2025, the same AI Futures Project authors had moved their dates *later*. The direction of revision has itself reversed.
- The Metaculus question resolves on a four-part definition. Its median moves when the definition's hardest component looks closer, not when general capability does.
- The Institute's panel is the only row that compares populations directly: superforecasters, domain experts and the public.

None of this makes the ten-year question meaningless. It makes it a question where the honest output is a wide distribution, plus a statement of which reference class and which hinge the forecaster is betting on. That statement can be scored over the next five years even when the ten-year number cannot. That is what Parts 4 and 5 are for.

---
# Part 4 — Forecast hygiene

Parts 1–3 wrote five forecasts. Part 4 is the discipline that makes them worth having. Each forecast is checked for wishing before it is recorded (step 5). It is scored once it resolves (step 6). Across many forecasts, the record is checked for calibration (step 7). While it is open, it is moved by indicator readings in proportion to their evidential weight, and by nothing else (step 8). §4.1 closes the part with the characteristic ways technology forecasts fail.

```mermaid
stateDiagram-v2
    [*] --> Drafted
    Drafted --> Recorded: passes wish test (step 5)
    Drafted --> Drafted: repaired
    Recorded --> Recorded: indicator reading, update (step 8)
    Recorded --> Resolved: source reports, or date passes
    Resolved --> Scored: scoring rule (step 6)
    Scored --> Record: added to calibration record (step 7)
    Record --> [*]
```

## Step 5 — Forecast versus wish

> **Interested party** — the chapter's author is one of the interested parties for F4.

### Why

The office's duty forecaster on the morning of their own family picnic is the worst-placed person in the building to forecast the weather for it. The forecast they would like is sunshine. Nothing in their reasoning will feel like wishing, because wishing works by choosing which evidence feels relevant, not by any conscious falsification. The office's defence is procedural. It checks whether the forecast behaves like a price, whether it moves with the barometer, whether the gauge and window were fixed before the day, and who wanted what.

The simpler design trusts sincerity. It fails because a wish is invisible from the inside: the sincere forecaster and the wishful one feel identical.

### Operation

A draft forecast passes into the record only if it passes all four tests.

$$
\textbf{T1 (price):}\quad \text{the author would accept a bet on } o = 1 \text{ at odds } \tfrac{p}{1-p} \text{ and a bet on } o = 0 \text{ at odds } \tfrac{1-p}{p}
$$

$$
\textbf{T2 (movement):}\quad \exists\ E_\downarrow, E_\uparrow \text{ named in advance, with } P(F \mid E_\downarrow) \le p - 0.1 \ \text{and}\ P(F \mid E_\uparrow) \ge p + 0.1
$$

$$
\textbf{T3 (fixity):}\quad R,\ \theta,\ t \text{ are fixed in the record before any reading of } X \text{ after the forecast date}
$$

$$
\textbf{T4 (interest):}\quad \text{list every party that gains if } o = 1 \text{ and every party that gains if } o = 0, \text{ the author included}
$$

If the author appears in T4's list, T2's two readings are written into the record rather than merely named.

### Terms

- **wish** — a probability that would not change if the evidence changed, because it is anchored on what the author wants.
- **odds** — the ratio of the stake risked to the stake won. A probability $p$ corresponds to odds of $p : (1-p)$.
- T1 — the price test. A forecaster who would bet only one side at the stated odds does not believe the stated probability.
- $E_\downarrow,\ E_\uparrow$ — two observations, possible before $t$, that would lower or raise the forecast by at least a tenth. A forecaster who cannot name them has a forecast that no evidence could move.
- T3 — the fixity test. A resolution criterion chosen or changed after the data arrives can be made to say anything.
- T4 — the interest test. It names who benefits from each outcome. It does not disqualify an interested author; it obliges them to show their working.

> **Refresher — from M0 (§6): evidence classes and the claim audit.** Sources differ in what they can support. Roughly in decreasing strength:
> - a reproduced result;
> - an audited filing;
> - a peer-reviewed paper;
> - a preprint;
> - a system card;
> - a blog post;
> - a press release;
> - an aggregator.
>
> Every claim is classed as established, contested, speculative or marketing, and the class follows the source and the speaker's stake as much as the content. A claim made by a party that gains from its being believed is not thereby false. Its evidence has to carry more of the weight.

### If removed

Without T1, probabilities are decorations; nothing makes the author hold them. Without T2, a forecast can sit on the dashboard for years, absorbing every reading as consistent with itself. That is the signature of a wish, and of most published technology predictions. Without T3, the author can resolve in their own favour by reinterpreting the threshold. Without T4, the forecasts most likely to be wishes are exactly the ones nobody checks, because the people with the strongest wishes about an outcome are usually the people making forecasts about it.

### Example

The slate's first draft of F4 read: "The AI capital-spending bubble bursts by 2030." Audited:

| Test | Result | Why |
|---|---|---|
| T1 | fails | "Bursts" has no price. A bet on it could not be settled, so neither side would take it at any odds |
| T2 | fails | Any slowdown reads as bursting and any growth as the bubble inflating further, so no reading moves it |
| T3 | fails | No resolution source, no threshold |
| T4 | flagged | Short sellers and bearish commentators gain if it happens. Lenders, chip vendors and labs gain if it does not. This chapter's author is built by a lab whose financing depends on the spending continuing, so the author is an interested party against the outcome |

The repaired F4, as on the slate:
- **$R$:** the four companies' quarterly filings, on the lines named in step 1.
- **$X$:** combined purchases and additions of property and equipment in a quarter, compared with the same quarter a year earlier.
- **$\theta$:** two consecutive quarters in which the comparison is negative.
- **$t$:** 31 December 2030.

The probability is set by a coherence check against step 3, followed by one adjustment.
- **Coherence.** Step 3 gave the capital hinge, a correction severe enough to cancel frontier-scale projects before 2030, a probability of 0.35. Such a correction would almost certainly show up as two consecutive quarters of falling spend. So $P(F_4)$ cannot coherently be below about 0.35. A slate that put F4 lower than its own capital hinge would contradict itself.
- **The adjustment.** Spending can also pause without a correction. Meta's purchases of property and equipment fell in 2023, a year of cost-cutting, before the build-out resumed. A digestion pause of that kind, but across the four companies combined and lasting two quarters, is given 0.15 within the no-correction branch `[ESTIMATE]`.

$$
P(F_4) = 0.35 + 0.65 \times 0.15 = 0.4475 \approx 0.45
$$

Because the author is in T4's list, T2's readings are written into the record:
- $E_\downarrow$: the four companies' 2027 capital-spending guidance, given in early 2027, all rise year on year, and combined Q2 2027 spend exceeds Q2 2026's. That lowers F4 to about 0.33.
- $E_\uparrow$: a frontier lab defaults on, or renegotiates down, a disclosed multi-year compute commitment before the end of 2027. That raises F4 to about 0.6.

Audit of the rest of the slate:
- **F1–F3 and F5** pass T1 and T3 as written in steps 1–4.
- **F2's T2 readings** are the two instrument events of step 8.
- **F3's T2 readings** are the largest-run and largest-campus indicators of §2.1.
- **F1's** are the companies' early-2027 guidance.
- **F5's** are the BLS annual releases for 2026 and 2027. Two years above 2.5% each would raise it; two below 1.5% would lower it.

*In the tracker: Forecasts tab row F4 (p = 0.45, T4 note, written $E_\downarrow$ and $E_\uparrow$); every row has T2 columns.*

## Step 6 — Scoring: the Brier score and why it must be proper

### Why

The office scores each morning's bulletin against the gauge. Its scoring rule must have one property above all: the forecaster who reports exactly what they believe must expect the best score. If shading 70% up to 90% improved the expected score, every forecaster would shade, and the stated numbers would stop meaning anything.

The simpler design scores hits. Count a forecast as right when the outcome fell on the side of 50% the forecaster chose. Hit-counting rewards that shading. A forecaster who believes 70% loses nothing by saying 99%, and it hides exactly the information about confidence that the probability was meant to carry.

### Operation

The **Brier score** over $N$ resolved forecasts:

$$
\text{BS} = \frac{1}{N} \sum_{i=1}^{N} (p_i - o_i)^2, \qquad 0 \le \text{BS} \le 1, \text{ lower is better}
$$

**Propriety.** Suppose the forecaster believes $b$ and reports $q$. The expected score is

$$
\mathbb{E}[\text{BS}] = b\,(1 - q)^2 + (1 - b)\,q^2, \qquad \frac{\partial\, \mathbb{E}[\text{BS}]}{\partial q} = 2(q - b) = 0 \;\Rightarrow\; q = b
$$

The expected Brier score of a forecast under its own probability, the score the forecaster expects before resolution:

$$
\mathbb{E}_p[\text{BS}_i] = p_i (1 - p_i)
$$

The **log score**, an alternative proper rule:

$$
\text{LS}_i = -\ln\big(p_i\ \text{if}\ o_i = 1,\ \text{else}\ 1 - p_i\big)
$$

### Terms

- $p_i$ — the probability stated for forecast $i$; $o_i$ — its outcome, 0 or 1.
- **Brier score** — the mean squared error between stated probability and outcome. Glenn Brier introduced it in 1950 for weather forecasts.
- **proper scoring rule** — a rule under which reporting one's true belief minimises the expected penalty. **Strictly proper** means truthful reporting is the *unique* minimiser. Brier and log scores are both strictly proper.
- $b$ — the forecaster's actual belief; $q$ — the probability reported.
- **no-skill baseline** — the score from reporting 0.5 on everything: 0.25 on Brier and $\ln 2 \approx 0.693$ on log. A record worse than that is worse than not forecasting.
- **log score** — the negative log of the probability given to what actually happened, in nats. It punishes confident misses without limit: $p = 0$ on an event that occurs scores infinity. That is why step 1 forbids $p = 0$ and $p = 1$.

### If removed

Without a score, the review loop has nothing to review. Without propriety, the score trains forecasters to misreport. Hedging toward 0.5 and extremising toward 0 or 1 both lose in expectation under a proper rule. Under hit-counting, extremising is free.

### Example

Propriety on F1. The chapter's belief is $b = 0.80$:

| Reported $q$ | Expected Brier $0.8(1-q)^2 + 0.2q^2$ |
|---:|---:|
| 0.80 (truthful) | **0.1600** |
| 0.95 (extremised) | 0.1825 |
| 0.60 (hedged) | 0.2000 |
| 0.50 (no-skill) | 0.2500 |

Both distortions cost the forecaster in expectation. The truthful report is the minimum.

The slate's expected Brier scores under its own probabilities:

| | F1 | F2 | F3 | F4 | F5 | Mean |
|---|---:|---:|---:|---:|---:|---:|
| $p$ | 0.80 | 0.32 | 0.47 | 0.45 | 0.52 | |
| $p(1-p)$ | 0.1600 | 0.2176 | 0.2491 | 0.2475 | 0.2496 | **0.2248** |

The mean, 0.2248, is just below the 0.25 no-skill line. That is the honest consequence of a slate with four forecasts near 50%: such forecasts expect to score barely better than a coin. Their value is not their expected score. It is that the next five years will show whether the hinges were judged correctly.

F1 and F2 resolve within about thirteen and a half months. Their possible scored outcomes:

| F1 | F2 | Brier F1 | Brier F2 | Mean of the two |
|---:|---:|---:|---:|---:|
| 1 | 1 | 0.0400 | 0.4624 | 0.2512 |
| 1 | 0 | 0.0400 | 0.1024 | **0.0712** |
| 0 | 1 | 0.6400 | 0.4624 | 0.5512 |
| 0 | 0 | 0.6400 | 0.1024 | 0.3712 |

The most likely world, F1 yes and F2 no, scores 0.0712. A confident miss is expensive. F1 failing costs 0.64 alone. Had F1 been stated at 0.95, the same miss would cost 0.9025.

*In the tracker: Forecasts tab, column "Brier" $= (p - o)^2$ computed when an outcome is entered; Calibration tab, mean Brier and the 0.25 baseline.*

## Step 7 — Calibration, and the record on AI forecasting

### Why

Once the office has issued thousands of bulletins, it can ask the question no single bulletin answers. Of all the days it said 70%, did it rain on about 70% of them? That is **calibration**, and the chart that shows it, stated probability against observed frequency, is a reliability diagram.

The simpler design judges forecasters by their famous hits. It fails by survivorship. Someone always made the bold call that came true, and the forecasters who made the same bold call and were wrong are not quoted.

### Operation

Group resolved forecasts into bins of stated probability $B_1, \dots, B_K$. In each bin:

$$
\bar p_k = \frac{1}{n_k}\sum_{i \in B_k} p_i, \qquad f_k = \frac{1}{n_k}\sum_{i \in B_k} o_i
$$

A record is calibrated when $f_k \approx \bar p_k$ in every bin, within the bin's sampling interval.

The Brier score decomposes (Murphy, 1973). With $\bar o$ the overall frequency of $o = 1$:

$$
\text{BS} = \underbrace{\frac{1}{N}\sum_k n_k(\bar p_k - f_k)^2}_{\text{reliability (calibration error)}} - \underbrace{\frac{1}{N}\sum_k n_k(f_k - \bar o)^2}_{\text{resolution}} + \underbrace{\bar o(1 - \bar o)}_{\text{uncertainty}}
$$

The decomposition is exact when each bin holds a single stated probability.

### Terms

- **calibration** — agreement between stated probabilities and observed frequencies across many forecasts.
- $n_k$ — forecasts in bin $k$; $\bar p_k$ — their mean stated probability; $f_k$ — the fraction that came true.
- **reliability** — the calibration error term. Zero means perfectly calibrated.
- **resolution** — how far the bins' outcome frequencies spread from the overall rate. A forecaster who says 0.5 for everything is perfectly calibrated and has zero resolution.
- **uncertainty** — the variance of the outcomes themselves, beyond any forecaster's control.
- **reliability diagram** — the plot of $f_k$ against $\bar p_k$; the diagonal is perfect calibration.

> **Refresher — from M7 (step 17): intervals at small n.** With $c$ successes in $n$ trials, the normal-approximation interval fails at small $n$ and near 0 or 1: it can have zero width or leave $[0, 1]$. The Wilson interval inverts the test using the standard error at the candidate rate rather than at the observed one. It stays near its stated 95% coverage even at $n = 5$, where the normal interval contains the truth only about two times in three. Use Wilson, or an exact interval, below a few hundred items.

### If removed

Without the calibration record, a forecaster cannot tell whether a bad year was bad luck or bad judgment. Without the bin intervals, a handful of resolved forecasts reads as evidence of skill. Without the decomposition, a forecaster can achieve perfect calibration with zero information, by saying 0.5 for everything, and look good.

### Example

The slate is far too small to calibrate on. Suppose that by 2031 three of the five forecasts near 0.5 had resolved yes. The Wilson 95% interval for 3 of 5 is $[0.231, 0.882]$, consistent with a stated 0.5 and with almost anything else. Calibration needs dozens of resolved forecasts per bin. That is why the dashboard's eight indicators and ten forecasts are the minimum, not the goal, and why the review loop never stops adding forecasts.

The largest public record on AI forecasting is the Forecasting Research Institute's Existential Risk Persuasion Tournament (XPT).
- Held in 2022, it asked 89 superforecasters and 80 domain experts to forecast, among other things, AI benchmark results due by 2025.
- *Superforecasters* are forecasters selected for strong records in earlier tournaments.
- In 2025 the Institute scored the questions that had resolved.

For four AI questions, the probabilities each group had assigned to the outcome that actually happened were these. Each figure is read off the group's forecast distribution, so the log score of step 6 is the right rule.

| Question (resolved by 2025) | Superforecasters | $-\ln p$ | Domain experts | $-\ln p$ |
|---|---:|---:|---:|---:|
| MATH benchmark | 0.093 | 2.375 | 0.214 | 1.542 |
| MMLU (Massive Multitask Language Understanding) benchmark | 0.072 | 2.631 | 0.250 | 1.386 |
| QuALITY benchmark | 0.201 | 1.604 | 0.435 | 0.832 |
| International Mathematical Olympiad gold (achieved July 2025) | 0.023 | 3.772 | 0.086 | 2.453 |
| **Mean** | **0.097** | **2.596** | **0.246** | **1.553** |

Against the no-skill baseline of 0.693 nats, the experts scored more than twice as badly and the superforecasters nearly four times as badly. The direction was the same in every row: both groups underestimated. Across the tournament's 38 resolved short-run questions, on all subjects, superforecasters and domain experts in their own field had nearly identical accuracy. The AI benchmark questions are where the superforecasters fell furthest behind.

Three cautions keep the case honest.
- **Four questions are a small bin.** Their errors are correlated, because one surprise, fast benchmark progress in 2023–2025, drove all four.
- **The probability on the realised outcome depends on how finely the forecast distribution was binned**, so the log scores compare groups more reliably than they measure either group's absolute skill.
- **One episode of underestimation does not license overestimation next time.** The calibration lesson is to widen intervals and to weight the reference class "AI benchmark progress, 2019–2026" for benchmark questions. It is not to shade every AI forecast upward.

*In the tracker: Calibration tab: bins 0–0.2, 0.2–0.4, 0.4–0.6, 0.6–0.8, 0.8–1; count, mean stated $p$, observed frequency and Wilson interval per bin, computed from resolved rows; the reliability and resolution terms.*

## Step 8 — Updating on an indicator reading

### Why

When a station reports a pressure drop, the office does not rewrite the five-day forecast from scratch, and it does not ignore the reading either. It asks one question: how much more likely is this reading if the storm is coming than if it is not? The forecast moves by that ratio and no further.

Two simpler designs fail in opposite directions. Re-forecasting on every headline lurches: each news cycle replaces the last, and the record measures news flow, not judgment. Never updating, holding the forecast written on day one, wastes every reading the dashboard was built to collect.

### Operation

Bayes' rule in odds form:

$$
\underbrace{\frac{P(F \mid E)}{1 - P(F \mid E)}}_{\text{posterior odds}} = \underbrace{\frac{P(F)}{1 - P(F)}}_{\text{prior odds}} \times \underbrace{\frac{P(E \mid F)}{P(E \mid \neg F)}}_{\text{likelihood ratio}}
$$

When a forecast was decomposed as in step 2, $P(F) = P(M) \cdot P(H \ge \theta \mid M)$, a reading that bears on only one component updates only that component:

$$
P'(F) = P(M \mid E) \cdot P(H \ge \theta \mid M)
$$

### Terms

- $E$ — the evidence: one indicator reading.
- **prior** — the probability before the reading; **posterior** — the probability after it.
- **odds** — $P/(1-P)$; converting back, $P = \text{odds}/(1 + \text{odds})$.
- **likelihood ratio** — how many times more probable the reading is if the forecast is true than if it is false. A ratio of 1 means the reading carries no information, however dramatic the headline.
- $\neg F$ — "not $F$", the forecast failing.
- **over-reaction** and **under-reaction** — moving further, or less far, than the likelihood ratio warrants.

### If removed

Without an update rule, readings either change nothing or change everything. Without the component form, a reading about the instrument gets mixed into the belief about capability, or the reverse. These are exactly the two halves of F2 that a careful forecaster has to keep apart.

### Example

F2 stands at $p = 0.32$, with $P(M) = 0.40$ and $P(H \ge 100\ \text{h} \mid M) = 0.80$ (step 2). Two possible readings by mid-2027:

**Reading A: METR publishes a successor suite** with tasks well beyond 100 hours of human time, states that it is comparable to Time Horizon 1.1, and commits to measuring public releases. This bears on $M$ alone, and almost settles it. $P(M \mid A) = 0.95$:

$$
P'(F_2) = 0.95 \times 0.80 = 0.76
$$

**Reading B: no successor suite is announced by 30 June 2027.** This also bears on $M$ alone, but weakly.
- If a qualifying publication is coming by December, the chance it is still unannounced in June is about one half `[ESTIMATE]`.
- If none is coming, silence in June is certain.
- So the likelihood ratio is $0.5 / 1.0 = 0.5$:

$$
\text{odds}(M) = \frac{0.40}{0.60} \times 0.5 = 0.333 \;\Rightarrow\; P(M \mid B) = \frac{0.333}{1.333} = 0.25, \qquad P'(F_2) = 0.25 \times 0.80 = 0.20
$$

The same forecast moves to 0.76 on one reading and to 0.20 on the other. Neither reading touches the capability term, the 0.80. A third kind of reading would touch only that term: a lab's own system card claiming that an internal model works unsupervised for weeks. A lab claim of that sort, on a restricted model, bears on F2 only through the capability term, and weakly. Its likelihood ratio for "a public model clears 100 hours on a METR-comparable instrument" is close to 1. This is where headline-driven forecasters over-react.

*In the tracker: Review log tab: date, forecast ID, reading, likelihood ratio or component changed, old p, new p, one-line reason. Forecasts tab keeps the original p frozen beside the current p.*

## 4.1 How technology forecasts characteristically fail

Every failure below has a documented instance in this field. Each is a check to run on any forecast, including one's own.

> **Refresher — from M7 (§4.1): saturation and the treadmill.** A benchmark saturates when scores crowd its ceiling. Two forces cause it: models get better at the skill, and the benchmark's specific items get learned through contamination and tuning toward a reported number. A saturated benchmark keeps being quoted because a high score on a famous test still reads well, and that reporting becomes a claim the benchmark can no longer support. Each successor benchmark inherits the same failure modes on a delay.

> **Refresher — from M14 (§4): why adoption measures disagree.** Government surveys ask firms whether they use AI. Payment records observe which firms actually pay an AI vendor. The two disagree on the level of adoption by a factor of two to three today, about 2.4–2.6×, and by more than four before the US Census Bureau reworded its survey question in November 2025. They agree closely on which industries lead and which lag. A forecast about adoption has to name which measurement resolves it.

> **Refresher — from M11 (§6): autonomous vehicles and the rare-event problem.** Autonomous driving was predicted to arrive several times over and arrived far later than predicted. The gap came from demonstrating safety against rare events. Showing a failure rate below one per $n$ units of exposure needs exposure of order $n$. With zero failures observed in $n$ trials, the 95% upper bound on the failure rate is about $3/n$, the rule of three. A demonstration shows capability. Only accumulated exposure shows reliability. The gap between the two is widest in safety-critical domains.

| Failure | Mechanism | Instance in this field | The check |
|---|---|---|---|
| Exponential extrapolation of a sigmoid | A trend fitted on the rising part of an S-curve projects past its ceiling | RL compute–performance curves fit better as sigmoids than as power laws (§2.1); every saturated benchmark | Ask what ceiling the quantity has, and how close the last point is to it |
| The instrument dies | The series a forecast resolves against saturates, changes definition, or stops | METR's Time Horizon 1.1: frontier above its reliable range, page stopped 8 September 2026; benchmark retirements (M7) | Write the death rule into the forecast (step 2) |
| Definition drift | The milestone is quietly redefined as it approaches, or as it recedes | The five families of general-intelligence definitions (M16); forecasts of "AGI" by people using different standards | Fix the resolution source and threshold in the record (step 5, T3) |
| Interested forecasters | The forecaster's income, funding or mission depends on the answer | Lab leaders' dates against survey medians (M16); this chapter's author on F4 (step 5) | T4, and written T2 readings |
| Capability read as impact | A system that can do a task is assumed to be doing it across the economy | In August 2024, 39.4% of US adults aged 18–64 had used generative AI, but it assisted an estimated 0.5–3.5% of all work hours. Adoption levels differ 2–3× by measurement (M14) | Forecast diffusion separately from capability, with its own resolution source |
| Demonstration read as deployment | A working demo is taken as reliability in the field | Autonomous vehicles (M11); the 50% against 80% horizon gap (§1.2) | Ask what exposure would demonstrate the claimed reliability (rule of three) |
| Underestimating benchmark progress | Base rates from slow-moving domains applied to a fast one | The XPT record (step 7) | Weight the field's own recent reference class for benchmark questions; widen intervals |
| Overestimating short-run social change | The same capability forecasts are converted into economic forecasts with no diffusion lag | Kokotajlo's 2021 *What 2026 looks like* has been assessed, including by its author, as close on the technology and not directionally correct on social impact | Pair every capability forecast with a separate diffusion forecast |
| Reading a scenario's mode as its median | The most likely single path is mistaken for the central estimate | *AI 2027* was named for its authors' modal year, while their medians were later from the start | Ask for the median and the interval, not the story |
| Silent revision | Old forecasts are edited after the fact, so the record looks better than it was | Common enough in public commentary that dated archives exist to catch it | Freeze original probabilities; log every update (step 8) |

Two rows pull in opposite directions, and both are true. Forecasters have repeatedly underestimated how fast AI *benchmark* results arrive. They have repeatedly overestimated how fast capability becomes *economic and social change*. A single forecaster can make both errors in the same year. That is the strongest practical argument for splitting every large forecast into a capability part and a diffusion part, each with its own resolution source.

---
# Part 5 — The indicator dashboard

Everything so far produces two kinds of record: forecasts, which resolve once, and indicators, which are read again and again. The dashboard keeps them together so that each review starts from the same table. Step 9 specifies an indicator completely. Step 10 specifies the review that keeps the dashboard alive.

```mermaid
sequenceDiagram
    participant Q as Quarterly review
    participant I as Indicators
    participant F as Forecasts
    participant L as Review log
    participant C as Calibration record
    Q->>I: read each source, record value and date
    I->>F: reading bears on a forecast?
    F->>L: update by likelihood ratio, reason logged
    Q->>F: any resolution date passed?
    F->>C: score resolved forecasts
    Q->>F: add new forecasts, freeze the old text
```

## Step 9 — Specifying an indicator

> **Instrument risk** — applies to every indicator; the death rule is the field that handles it.

### Why

An office station is useful only if four things are fixed in advance: what it measures, where its reading is published, what reading would change the forecast, and what happens when it stops reporting. A station whose reading nobody has decided how to interpret produces data, not forecasts.

The simpler design keeps a list of things to watch, such as "compute", "agent reliability" or "the bubble". It fails because none of those can be read. Each names a topic, not a number with a source and a threshold. Every reading of a topic can be interpreted after the fact to support whatever the watcher already believed. That is T2's failure (step 5) at the level of the dashboard.

### Operation

An indicator is a nine-field record:

$$
I = (\text{observable},\ \text{source},\ v_0,\ d_0,\ \theta_I,\ \text{direction},\ \text{cadence},\ \text{death rule},\ \text{linked forecasts})
$$

Two quality conditions apply.
- **Leading.** The indicator moves before its linked forecast resolves.
- **Diagnostic.** The likelihood ratio of a threshold crossing, for the linked forecast, is far from 1 (step 8).

### Terms

- **observable** — the exact quantity, with its definition and units.
- **source** — the named publication, with a link, where the observable appears.
- $v_0,\ d_0$ — the current value and the date it was read.
- $\theta_I$ — the indicator's threshold: the reading at which a linked forecast should be updated. It is often an interim checkpoint on the way to the forecast's own threshold.
- **direction** — which way, and roughly how far, a crossing moves each linked forecast.
- **cadence** — how often the source publishes, and so how often to check.
- **death rule** — what to do if the source stops, saturates or redefines the observable: which successor to use, or how the linked forecast then resolves.
- **linked forecasts** — the forecast IDs whose probabilities the indicator bears on.
- **leading indicator** — one whose movement precedes the outcome of interest. A lagging one confirms the outcome after the fact.
- **diagnostic** — informative, in step 8's sense: its readings are much more likely under one outcome than the other.

### If removed

Without the full record, a reading cannot be acted on consistently. The same number gets read as good news one quarter and bad news the next. Without the death rule, the dashboard fills with indicators that have quietly stopped. METR's time-horizon series, frozen since 8 September 2026, is the live example. Without the diagnostic condition, the dashboard fills with indicators that are easy to read and say nothing.

### Example

One indicator per slate forecast, current values as of 13 November 2026:

| ID | Observable | Source | $v_0$ ($d_0$) | Threshold $\theta_I$ | Direction | Cadence | Death rule | Links |
|---|---|---|---|---|---|---|---|---|
| I1 | Four-company quarterly purchases and additions of property and equipment, \$M, and their year-on-year change | 10-Q and 10-K cash-flow statements; earnings releases for guidance | 201,923 in Q3 2026, +108% YoY (filed 28–30 Oct 2026) | 2027 guidance (Jan–Feb 2027): all four guide up | All four up → F1 up toward 0.9, F4 down to 0.33 (step 5's $E_\downarrow$). Any one guiding down → F1 down to about 0.6 | Quarterly | If a company redefines the line, use its restated comparative. If one stops reporting separately, resolve on the other three against their own Q3 2026 sum | F1, F4 |
| I2 | Published 50% time horizon for a publicly available model, on METR's suite or a successor METR states is comparable | METR's time-horizons page and blog | ≥16 h, early Claude Mythos Preview (restricted), measured March 2026; page frozen 8 Sep 2026 | A comparable successor suite announced by 30 Jun 2027 | Announced → F2 to 0.76. Not announced → F2 to 0.20 (step 8) | Monthly check of METR's publications | No qualifying publication by 31 Dec 2027 → F2 resolves 0 | F2 |
| I3 | Largest training compute in Epoch AI's notable-models database, FLOP | Epoch AI data hub | $9.4\times10^{26}$ (GPT-6 Astra, dated 3 Sep 2026; read 7 Nov 2026) | $1\times10^{28}$ by 31 Dec 2028, a third of the on-trend $3.1\times10^{28}$ | Below → F3 down by about 0.15. At or above trend → F3 up by about 0.1 | Quarterly | If Epoch stops estimating, use a lab disclosure of training FLOP; if neither exists, F3 resolves 0 at $t$ | F3 |
| I4 | Depreciation as a share of revenue, four companies combined | Same filings as I1 | to be computed at the first review (Microsoft alone: \$11.1B depreciation in the Sep 2026 quarter) | A rise of 5 percentage points within four quarters without matching revenue growth | Rise → F4 up | Quarterly | Use each company's reported depreciation line; note any useful-life policy change (M12) as its own reading | F4 |
| I5 | US nonfarm business labour productivity, annual average growth | BLS Productivity and Costs release | 2025: +2.2%; Q3 2026 about +3.6% annualised (computed from the index) | Two consecutive annual averages ≥2.5% (2026, 2027), or two ≤1.5% | Up or down by about 0.1 | Quarterly releases; annual average each March | BLS series revisions apply automatically: resolve on the vintage published by $t$ | F5 |

The table is the dashboard's spine. Exercise 3 asks for eight indicators of the reader's own choosing. These five are the chapter's, one per forecast, and the tracker holds them as seed rows.

*In the tracker: Indicators tab, rows I1–I5, one column per field above, plus "last checked" and "next check" dates.*

## Step 10 — The review loop

### Why

An office that checked its stations only after storms would know a great deal about storms and nothing about calm weather. The value of a fixed cadence is that it samples every indicator whether or not anything has happened, so the record is not biased toward the readings that made the news.

The simpler design reviews forecasts when something prompts it. It fails twice. It samples on surprises. And it leaves forecasts unscored for years, because nothing prompts a review of a forecast that is quietly coming true.

### Operation

Every quarter, in this order:
1. **Read** every indicator. Record the value, the date and the source in its row.
2. **Update** each linked forecast by step 8. Log the reading, the likelihood ratio or the component changed, the old and new probability, and a one-line reason. Leave the original probability frozen.
3. **Resolve and score** every forecast whose date has passed or whose source has reported. Add its Brier score and its bin in the calibration record.
4. **Replace** each resolved forecast with a new one at the same horizon, so that the slate keeps forecasts at one, five and ten years.
5. **Check the death rules**, and act on any that triggered.

Once a year, after the fourth quarterly review, re-read the calibration record (step 7) and the reference classes (step 4) for any forecast more than a year old.

### Terms

- **cadence** — the fixed review interval: here quarterly, aligned to the dates the main sources publish.
- **frozen** — never edited. A changed forecast is a new row that points to the old one.
- **rolling slate** — the practice of replacing every resolved forecast with a new one, so that the record keeps growing in every bin and at every horizon.

### If removed

Without the loop, the dashboard is a snapshot of 13 November 2026, decaying from the day it was written. Without freezing, the record can be revised into looking well calibrated. Without the rolling slate, the calibration record stops growing exactly when it is starting to become informative.

### Example

The slate's first four review dates are set to follow the main publications:
- **15 February 2027:** after the fourth-quarter earnings releases and the 2027 capital-spending guidance (I1, I4).
- **15 May 2027:** after the first-quarter 10-Qs.
- **15 August 2027:** after the second-quarter 10-Qs and the 30 June checkpoint for I2.
- **15 November 2027:** after the third-quarter 10-Qs, which resolve F1.

At the 15 November 2027 review, F1 and, in December, F2 will have resolved. Step 6's table already gives the four possible scores. Two new one-year forecasts replace them. The five-year and ten-year rows, F3–F5, carry on with their logged updates. The completed dashboard is also the input to the depth spike that follows M17: its live hinges are where the course's remaining effort is best spent.

*In the tracker: Review log tab (one row per update); Forecasts tab "status" (open / resolved) and "next review" columns.*

---

## Common misconceptions

- **"A forecast without a probability is more honest, because it claims less."** It claims less only in the sense that it can never be scored. A bare "yes" or "no" discards the forecaster's confidence. Scoring then needs hundreds of claims to tell a careful forecaster from a lucky one. Stating a probability is what makes the claim accountable (steps 1, 6).
- **"Saying 50% is the safe answer under uncertainty."** Under a proper scoring rule, 0.5 earns the no-skill score of 0.25 and adds nothing. A forecaster who says 0.5 about everything is perfectly calibrated and completely uninformative: zero resolution (step 7). Hedging toward 0.5 and extremising toward 0 or 1 both lose in expectation (step 6).
- **"A few hits show a forecaster is calibrated."** Three resolved forecasts out of five in a bin give a Wilson interval of 0.23–0.88. Calibration needs dozens of resolved forecasts per bin (step 7).
- **"A measured doubling time gives a date."** An interval of about ±20% on the doubling time becomes a fourfold range in the projection within two years (step 2). And the projection resolves only if the instrument still exists.
- **"Superforecasters are the best guide on AI timelines."** On the resolved AI benchmark questions of the largest tournament, superforecasters gave on average 9.7% to outcomes that happened, against domain experts' 24.6%. Both underestimated (step 7). The record supports widening intervals, not deferring to any one population.
- **"Power already caps AI training."** The one-year evidence is that physical buildout, including power, grid connection and construction, sets when contracted compute arrives. Whether power caps the *size* of frontier runs is a five-year question with its own hinge (§1.1, §2.1).
- **"Prices per token are collapsing, so AI is getting cheap to use."** The price of a *fixed* capability falls about 13× a year. Spending per completed task depends on tokens per task, which rises with reasoning and agentic use. A company's bill follows the second, not the first (§1.2).
- **"METR showed AI research is automating itself."** METR measured a 1.9× change in the slope of Anthropic's internal capability index on well-specified tasks. It judged overall acceleration at about 2×, with 1.3–3× plausible, and guessed about 80% of it was attributable to AI. Most of the evidence it found most informative was redacted. Its fits favour a trend break over a one-time jump, on sparse data. None of that is full automation: METR reports that the acceleration comes mainly through AI assistance, not fully autonomous contributions (§1.2).
- **"If credible forecasters disagree by decades, someone is reasoning badly."** Most of the ten-year spread comes from the choice of reference class. Changing the class alone moves F5 from 0.19 to 0.95 (step 4). Disagreement located in the reference class is a disagreement about which past the present resembles, and careful reasoning within each class can still differ that much.
- **"A dramatic announcement should move the forecast a lot."** It should move the forecast by its likelihood ratio. A restricted lab's claim about an internal model has a likelihood ratio near 1 for a forecast that resolves on a public measurement (step 8).
- **"Revising an old forecast when new evidence arrives is good practice."** Updating is good practice. Editing the old text is not. The original probability stays frozen, and the update is a logged new value with its reason (steps 8, 10).
- **"Capability forecasts and impact forecasts are the same forecast."** They fail in opposite directions. The record shows repeated underestimation of benchmark progress and repeated overestimation of short-run economic change. Each needs its own resolution source (§4.1).

## Summary

1. A forecast is a five-part record: statement, resolution source, threshold, date and a probability strictly between 0 and 1. It is falsifiable only if a third party could resolve it from the record and the source alone.
2. At one year, contracted compute, already-trained models, physical-buildout lead times and the falling price of a *fixed* capability are near-certain. Agent reliability, unit economics and AI-accelerated research are contested.
3. The one-year contested items hinge on verifier progress, on the cost per task rather than per token, and on whether a measured acceleration is a trend break or a one-time jump.
4. At five years, the contested questions are whether pretraining keeps paying, whether RL scaling plateaus, whether power caps run size, whether the capital cycle corrects, and whether reliability improves smoothly. Each has a named hinge and an indicator.
5. Extrapolating a trend means carrying the interval on its rate through the compounding. A ±20% doubling-time interval becomes a fourfold projection range in under two years. Every trend forecast also needs a death rule for its instrument.
6. Decomposing a forecast over its hinges, $P(F) = \sum_h P(F \mid h)P(h)$, shows which hinge the number is most sensitive to and therefore which indicator to watch. For F3 it was a branch conditional ("given money and power, will labs run one giant job?"), not capital or power themselves.
7. At ten years, outcomes branch faster than indicators can narrow them. The spread of honest forecasts is driven mostly by the choice of reference class, which for F5 moves the probability from 0.19 to 0.95.
8. A forecast is distinguished from a wish by four tests:
   - would the author bet either side at the stated odds;
   - are there named readings that would move it by at least a tenth;
   - was the resolution criterion fixed in advance;
   - who gains from each outcome, the author included.
9. Forecasts are scored with a proper rule, Brier or log, under which truthful reporting minimises the expected penalty. 0.25 Brier and 0.693 nats are the no-skill baselines.
10. Calibration is a property of a record, not of a forecast. It needs dozens of resolved forecasts per probability bin, and the Brier score separates it from resolution.
11. The public record on AI forecasting shows systematic underestimation of benchmark progress. In the XPT, superforecasters assigned on average 9.7% and domain experts 24.6% to outcomes that occurred. It also shows systematic overestimation of short-run social change.
12. Updates follow Bayes' rule in odds form, applied to the component of a decomposed forecast that the reading actually bears on. A reading's likelihood ratio, not its prominence, sets the size of the move.
13. An indicator is a nine-field record whose death rule handles the instrument stopping. A dashboard of such records, reviewed on a fixed quarterly cadence with frozen originals and a rolling slate, is what turns forecasts into a calibration record.

## Reading

1. **Thomas Kwa, Ben West, Joel Becker, Amy Deng, et al. (METR)**, *Measuring AI Ability to Complete Long Tasks*, March 2025. https://arxiv.org/abs/2503.14499
   - Extract: the time-horizon method (§4), the doubling-time fit, and the authors' own warnings about external validity. About 40 pages; read sections 1, 4 and 7. **Needed before the exercises.**
2. **Tom Cunningham, Nate Rush, Parker Whitfill, Hjalmar Wijk (METR)**, *Independent Assessment of AI R&D Acceleration at Anthropic in October 2026*, 5 November 2026. https://metr.org/blog/2026-11-05-anthropic-ai-rd-acceleration-assessment
   - Extract: the difference between the AECI slope ratio, the subjective judgement, and the redacted evidence; the trend-break analysis. Long; read the executive summary and the AECI section. Anthropic-related. **Needed before exercise 2.**
3. **Daniel Kokotajlo, Scott Alexander, Thomas Larsen, Eli Lifland, Romeo Dean**, *AI 2027*, 3 April 2025. https://ai-2027.com/
   - Extract: read as a reasoning artifact. Find the assumption without which the timeline does not hold, and price it. 71 pages plus supplements; read the scenario and the timelines and takeoff supplements. **Needed before exercise 2.**
4. **Arvind Narayanan and Sayash Kapoor**, *AI as Normal Technology*, Knight First Amendment Institute, 15 April 2025. https://knightcolumbia.org/content/ai-as-normal-technology
   - Extract: the distinction between methods, applications and adoption, and the predictions it says would show whether AI is behaving like normal technology. About 15,000 words; Parts I and II at minimum. **Needed before exercise 2.**
5. **Eli Lifland et al. (AI Futures Project)**, *Q3.5 Timelines Update: Looks Like the Intelligence Explosion Will Happen in 2027 After All*, 10 November 2026. https://blog.aifutures.org/p/q35-timelines-update-looks-like-the
   - Extract: how a single external measurement moved six forecasters, and which of their inputs are checkable. Long; read the evidence section and the forecast table.
6. **Jaime Sevilla, Tamay Besiroglu, Ben Cottier, Josh You, Edu Roldán, Pablo Villalobos, Ege Erdil (Epoch AI)**, *Can AI Scaling Continue Through 2030?*, 20 August 2024. https://epoch.ai/blog/can-ai-scaling-continue-through-2030
   - Extract: the four constraints (power, chips, data, latency) and the feasible-run ranges for each. Long; the summary and the power section suffice for F3.
7. **Forecasting Research Institute**, *What did forecasters get right and wrong in the largest existential risk forecasting tournament?*, 2 September 2025. https://forecastingresearch.substack.com/p/what-did-forecasters-get-right-and
   - Extract: the resolved-question record, and where superforecasters and experts diverged. Short.
8. **Luke Emberson and David Roodman (Epoch AI)**, *The plunging price of thought*, 22 September 2026. https://epoch.ai/publications/the-plunging-price-of-thought
   - Extract: the price of a fixed capability over time, and why it falls fastest right after a capability debuts. Medium.
9. **METR**, *Time Horizon 1.1*, 29 January 2026. https://metr.substack.com/p/2026-1-29-time-horizon-1-1
   - Extract: the revised doubling times and the change of suite, an instance of an instrument recalibrating. Short.
10. **Alexander Bick, Adam Blandin, David Deming**, *The Rapid Adoption of Generative AI*, Federal Reserve Bank of St. Louis, *On the Economy*, 23 September 2024. https://www.stlouisfed.org/on-the-economy/2024/sep/rapid-adoption-generative-ai
    - Extract: adoption against intensity, the source of the 39.4% and 0.5–3.5% figures. Short.

## Objectives coverage

| Objective | Steps and sections that discharge it |
|---|---|
| 1. Near-certain, contested and hinges per horizon | §1.1, §1.2 (one year); §2.1, step 3 (five years); step 4, §3.1 (ten years) |
| 2. Leading indicators with thresholds and dates | Step 2 (death rule), §1.2 and §2.1 (indicator per hinge), step 9 (the full specification), step 10 (cadence) |
| 3. Forecast versus wish, including one's own | Step 5 (the four tests, applied to the chapter's own F4), step 4 (base rates against vividness), §4.1 (interested forecasters) |
| 4. Falsifiable, calibrated forecasts and committed review | Step 1 (the record), steps 2–4 (setting probabilities), step 6 (proper scoring), step 7 (calibration), step 8 (updating), step 10 (review commitment) |

## Sources and numbers

**Capital expenditure (step 1, §1.1, §2.1, step 9).** All figures are from each company's Form 10-Q for the quarter ended 30 September 2026, filed 28–30 October 2026, cash-flow statement.
- Microsoft "additions to property and equipment": \$39,367M in Q3 2026 (its fiscal Q1 2027) and \$19,394M a year earlier.
- Alphabet "purchases of property and equipment": \$51,355M and \$23,953M; nine-month totals \$131,953M and \$63,596M.
- Amazon "purchases of property and equipment" (gross): \$77,259M and \$35,095M; proceeds from sales and incentives \$1,381M in Q3 2026; nine-month gross \$175,670M and proceeds \$3,482M.
- Meta "purchases of property and equipment": \$33,942M and \$18,829M.

Combined: \$201,923M against \$97,271M, a ratio of 2.08. Boundaries:
- Microsoft's line excludes finance-lease additions.
- Meta's own headline "capital expenditures" includes principal payments on finance leases. The line used here does not.

Other filing figures:
- Leases not yet commenced at 30 September 2026: Microsoft \$364.6B; Alphabet \$130.5B (10-Qs).
- Microsoft depreciation expense \$11.1B in the quarter (10-Q).
- Amazon trailing-twelve-month free cash flow −\$42.4B and the \$94.8B year-on-year increase in net purchases (Q3 2026 earnings release, 29 October 2026).
- Meta's 2023 decrease in purchases of property and equipment: Meta Form 10-K for 2023.

Guidance:
- Alphabet's 2027 capital expenditure to "increase significantly" (Q3 call, 28 October 2026).
- Amazon "meaningfully more in 2027" (29 October 2026).
- Meta "continue investing aggressively" (21 October 2026).
- Microsoft calendar-2026 capex of about \$170B, lowered for third-party capacity delays (28 October 2026).
- Amazon's implied Q4 2026 net figure of about \$47.8B is this chapter's arithmetic, assuming its roughly \$220B guidance is net of proceeds `[ESTIMATE]`.

**METR time horizons (§1.2, step 2, step 9).**
- *Time Horizon 1.1* (29 January 2026): doubling time 130.8 days for models since 2023 (95% interval 107–161) and 88.6 days since 2024.
- Early Claude Mythos Preview: 50% horizon at least 16 hours, measured March 2026; measurements above 16 hours unreliable on the suite; 80% horizon about 3 hours 6 minutes.
- Time-horizon page stopped updating 8 September 2026, per M16's check at metr.org.
- METR's May 2026 Frontier Risk Report found at least 16% of successes on tasks over eight hours illegitimate on review. That figure is reported through secondary summaries.
- GPT-5.6 Sol (METR report, 26 June 2026): about 11.3 hours with detected cheating scored as failure, over 270 hours with it scored as success; METR called no figure robust.
- Anchor date 7 April 2026 (Mythos Preview's launch) is this chapter's choice.
- All projections are this chapter's arithmetic.

**METR assessment at Anthropic (§1.2).** 5 November 2026; high-access evaluation 12 August – 29 October 2026.
- AECI slope ratio 1.9× (95% confidence interval 1.5–2.8×), about 15 → 29 index points a year, break at 7 October 2025.
- Subjective overall acceleration about 2× (1.3–3× plausible); about 80% attributed to AI (a guess).
- Majority of the most informative evidence redacted.
- Trend break favoured over a one-time jump; on held-out later models the slope-change fit won in 81% of bootstrap draws.
- Anthropic-related.

**AI Futures Project (§3.1).**
- Q1 2026 update (2 April 2026): automated-coder medians, Kokotajlo late 2029 → mid 2028, Lifland early 2032 → mid 2030, as reported in secondary summaries.
- Q3.5 update (10 November 2026): superhuman-AI-researcher medians, Kokotajlo May 2027 (from December 2028), Lifland August 2027; all six forecasters expect it in 2027 absent a deliberate slowdown.

**Other forecasts (§3.1).**
- Metaculus "first general AI system" community median: 2031 in February 2026 and December 2030 in October 2026, from secondary reports of the question page; it moves daily.
- Forecasting Research Institute, Wave 8 of its expert-panel survey, fielded 20 April – 11 May 2026: medians for 80% success on tasks of 8 hours or more of 2028 (superforecasters), 2030 (experts) and 2037 (public).
- The ESPAI survey figures are restated from M16.

**XPT (step 7).** Forecasting Research Institute, 2 September 2025. 38 of 172 questions resolved. Probabilities on the realised outcome:

| Question | Superforecasters | Experts |
|---|---:|---:|
| MATH | 9.3% | 21.4% |
| MMLU | 7.2% | 25.0% |
| QuALITY | 20.1% | 43.5% |
| IMO gold | 2.3% | 8.6% |
| **Average** | **9.7%** | **24.6%** |

Log scores are this chapter's arithmetic.

**Training compute and power (§2.1, step 3).**
- Epoch AI notable-models database, read 7 November 2026 via a secondary snapshot: GPT-6 Astra $9.4\times10^{26}$ FLOP, Epoch estimate, dated 3 September 2026, about 233 MW, more than 100,000 GB200 chips.
- Epoch's long-run training-compute growth: 4.5× a year since 2010 (Epoch trends page, February 2026).
- *Can AI Scaling Continue Through 2030?* (20 August 2024): $2\times10^{29}$ FLOP likely feasible by 2030; 1–5 GW campuses support $10^{28}$–$3\times10^{29}$; 2–45 GW distributed supports $2\times10^{28}$–$2\times10^{30}$; power likely to bind first.
- Data stock about 300T tokens (90% interval 100–1,000T), fully used 2026–2032, median 2028 (Epoch, *Will we run out of data?*, June 2024).
- The hinge table's probabilities are this chapter's judgments `[ESTIMATE]`.

**RL scaling (§2.1).**
- Madaan et al., *The Art of Scaling Reinforcement Learning Compute for LLMs* (October 2025; ICLR 2026).
- Tan et al., *Scaling Behaviors of LLM Reinforcement Learning Post-Training* (ACL 2026).
- *Understanding Reasoning from Pretraining to Post-Training* (2026), a synthetic chess-domain study.

**Prices and revenue (§1.1, §1.2).**
- Epoch AI, *The plunging price of thought*, 22 September 2026: about 47% a quarter (13× a year) since 2023 across five benchmarks; 66% a quarter at state-of-the-art debut; 32% two years later.
- OpenAI and Anthropic combined annualised run rates of about \$30B (start of 2026) and about \$105B (late summer), per the *State of AI Report 2026* launch essay (8 October 2026). These are unaudited, defined differently by each company, and Anthropic-related.
- M6's \$26 and \$4,560 per task: OpenAI o3 preview on ARC-AGI-1.

**Interconnection (§1.1).** Lawrence Berkeley National Laboratory (LBNL), 2025 queue report: 2,061 GW of generation and storage seeking interconnection, as reported secondarily.

**Productivity (step 4, step 9).**
- BLS nonfarm business labour productivity, quarterly index OPHNFB (2017 = 100), via FRED, last updated 5 November 2026. Annual averages and ten-year growth windows are this chapter's arithmetic from that series. Later BLS revisions will move them slightly.
- 2025 annual growth +2.2% (BLS release, 5 March 2026).

**Adoption (§4.1).**
- Bick, Blandin and Deming (2024): 39.4% of US adults aged 18–64 had used generative AI in August 2024; generative AI assisted 0.5–3.5% of US work hours.
- The survey-versus-spend ratio is restated from M14.

**Other.**
- Brier, "Verification of forecasts expressed in terms of probability", *Monthly Weather Review* 78 (1950).
- Murphy's decomposition: A. H. Murphy, *Journal of Applied Meteorology* 12 (1973).
- *AI 2027*'s title as a modal year: its authors' statements; Kokotajlo's median at publication was about 2028.
- *What 2026 looks like* (2021): assessment from Narayanan and Kapoor's *normaltech.ai* guide, conceded by its author in a podcast discussion.

## Next chapter

None in sequence. The depth spike follows: choose it with the M14 thesis and this chapter's live hinges.
