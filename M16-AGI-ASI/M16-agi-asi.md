# M16 — AGI & ASI

*Everything You Need to Know About AI in 2026 · Chapter 16 of 18*

**Abstract.** "Are we close to AGI?" is the question asked most often about this field and answered worst. It is answered worst because it is not one question. The phrase *artificial general intelligence* (AGI) names at least five different standards in active use. They range from matching a well-educated adult on a battery of cognitive tests, through doing most paid work, to learning unfamiliar skills efficiently, running for days without supervision, and climbing a ladder of graded levels. A single system can pass one of these standards and fail another on the same day. This chapter replaces the vibe with a procedure. Fix the standard. Turn it into a test. Sort the evidence into forecasts and measurements. Check each measuring instrument for a ceiling. Name the capability gaps as mechanisms. Write down in advance what observation would change the answer. Along the way the chapter shows why the definitional fight is not pedantry: contracts, statutes, valuations and safety commitments have all been written against the word. It then covers what the surveys and the forecasters actually say, how far that has moved, and why lab leaders sit systematically earlier. It covers which gaps remain open in mechanism terms, and what *artificial superintelligence* (ASI) would add. It ends with who has made either term their mission.

**Why this matters.** Every capability announcement in late 2026 is now framed against this word. In September 2026 a frontier lab's president opened a new era by its name, and a chip maker's chief executive declared it had arrived. In the same month the United States executive branch directed its agencies to use "Super Intelligence" wherever they would have written "AI". Without a procedure, each of these claims can only be met with agreement or disagreement, never with a check. With one, each claim reduces to a short list of questions that have answers. Which definition does it use? Which test does it pass? Is the evidence a forecast or a measurement? Has the instrument hit its ceiling? Which gap would have to close next?

**What you will be able to do**

1. State at least four distinct definitions of artificial general intelligence in circulation, name who uses each, and show that they select different answers to "are we close."
2. Explain why the definitional dispute is not pedantic: contracts, regulation, valuations, and safety commitments all reference the term.
3. Summarise what the researcher-survey evidence says about timelines, including how much it has moved and how wide the disagreement is.
4. Distinguish lab-leader public forecasts from researcher-survey medians and explain why they differ systematically.
5. Name the specific capability gaps current systems have not closed, in mechanism terms rather than as vibes.
6. State what measurable evidence would update toward shorter or longer timelines, with thresholds.
7. Explain what superintelligence would require beyond general intelligence, and why most of that discussion is `[SPECULATIVE]`.
8. Identify which organisations have made this an explicit mission and what that implies about their behaviour.

**Prerequisites.** Earlier results are restated in a refresher box at the point where each is used:
- M2: weights are fixed once training ends, and the context window is a model's only working memory.
- M4: reinforcement learning from verifiable rewards, and the divergence penalty that keeps a policy near its reference.
- M6: test-time compute, and the verifier as its binding constraint.
- M7: a score is a property of model plus harness plus prompt plus scoring rule; benchmarks saturate.
- M8: errors compound over sequential steps, and the harness can decide the score.
- M11: robotics is limited by its data.
- M15: the European Union's compute presumption for general-purpose models.

**Scope boundary.** Not covered here:
- benchmark statistics and confidence intervals (M7)
- agent reliability measurement (M8)
- the incident record, lab safety frameworks as documents, and chain-of-thought faithfulness (M9)
- capital expenditure, valuations and margins (M12)
- the per-lab census and its technical differentiation (M13)
- the regulatory detail of every jurisdiction (M15)
- building a forecast, forecast hygiene, and the quarterly indicator dashboard (M17)

This chapter supplies the definitions, the evidence and the update triggers those forecasts are built on.

---

## The short version

```mermaid
flowchart LR
    C["A claim:<br/>'system X is AGI'"] --> D["Which standard?"]
    D --> T["Which test,<br/>which pass mark?"]
    T --> E{"Forecast or<br/>measurement?"}
    E -->|forecast| F["Who forecasts,<br/>with what incentive?"]
    E -->|measurement| I["Has the instrument<br/>hit its ceiling?"]
    F --> G["Which gaps remain,<br/>as mechanisms?"]
    I --> G
    G --> U["What observation<br/>would change the answer?"]
    K["Contracts, statutes,<br/>valuations, missions"] -.->|pull on| D
```

A claim that some system is, or soon will be, "general intelligence" cannot be checked until its standard is named. At least five standards are in use, and they are not variations on one idea. One asks whether the system matches a well-educated adult across a battery of mental abilities. One asks whether it can do most of the work people are paid for. One asks whether it learns unfamiliar skills as efficiently as a person. One asks whether it can work alone on long jobs. One sorts systems into graded levels, like ranks. The same system routinely passes some of these and fails others.

A standard then has to become a test with a pass mark, and the pass mark decides as much as the standard does. Next, the evidence splits in two. Forecasts are what people expect: surveys of researchers, panels of forecasters, statements by the heads of labs. Measurements are what systems actually did on a test. The two populations of forecasters disagree by decades, and the disagreement has causes that can be named. Measurements have their own failure: every test eventually runs out of headroom, and a test that has run out of headroom says nothing about what lies beyond it.

What remains after the measurements is a list of capabilities that have not closed. Each of them has a mechanical reason. Models do not keep learning once training ends. Long unsupervised jobs accumulate errors. Novel problems may be solved by the scaffolding around a model rather than by the model. Models guess when they should say they do not know.

The last part of the procedure is to write down, in advance, which observations would move the answer earlier or later. Superintelligence adds one more question on top: whether such a system could improve itself faster than people improve it. Almost nothing about that is measured yet.

All of this matters beyond argument. Contracts, laws, investment and safety promises have been written against the word, so whoever chooses the definition moves money and obligations.

---

## The system: an adjudication procedure for one claim

This chapter treats the question as a system with eight parts, and calls the whole an **adjudication procedure**: a fixed order of checks that turns a claim into a verdict, or into a precise statement of why no verdict is yet possible. Two terms need fixing first. **Artificial general intelligence (AGI)** is used here only as a name for whichever standard is under discussion, never as a fact about a system. The chapter's position is that the term is meaningful only relative to a stated standard. **Artificial superintelligence (ASI)** is used the same way, for standards that require exceeding the best humans rather than matching typical ones. A **frontier system** is one of the most capable systems publicly available at a given date; the organisations that build them are mapped in M13.

**The analogy, used in every step: a licensing board.** A trainee wants to be declared a fully qualified practitioner. Several boards exist, and each has written its own standard. Employers, insurers and investors have written contracts that change the moment the trainee is licensed. The board has to decide which standard applies and turn it into an exam with a pass mark. It has to tell predictions about the trainee from the trainee's actual exam results, notice when an exam has become too easy to discriminate, and list the skills still missing. Finally it has to say what the trainee would need to show next time.

The eight parts:

1. **The claim.** A sentence of the form "system X is AGI" or "AGI will arrive by year Y". Without a claim there is nothing to adjudicate. The procedure is triggered by one.
2. **The standard (definition).** The words that say what would count. Without one, no observation can count for or against the claim, so it can be neither confirmed nor refuted.
3. **The test (operationalisation).** The standard turned into a procedure with a pass mark: which tasks, how scored, and what score passes. Without it, two honest examiners applying the same words reach different verdicts, and the party that benefits from a verdict picks the examiner.
4. **The evidence classes.** Every piece of evidence is either a **forecast**, which states what someone expects, or a **measurement**, which states what a system did on a test. Forecasts come from three populations: published researchers, forecasters selected for track record, and the leaders of the labs. Without this split, an expectation stated loudly enough is read as a result.
5. **The instruments and their ceilings.** A **benchmark** is a fixed set of tasks with a scoring rule. Every benchmark has a **ceiling**: a score above which it can no longer distinguish better systems from worse ones. Without a ceiling check, a saturated test is read as an arrival.
6. **The mechanism gaps.** The capabilities the standard requires that systems still lack, each stated as the mechanism that produces the failure. Without this part, "not yet" is a mood, and so is "already".
7. **The update triggers.** Observations, each with a threshold and a date, fixed in advance, that would move a forecast earlier or later. Without them, every new result can be absorbed by whatever view was already held.
8. **The incentive layer.** The contracts, statutes, valuations, safety commitments and mission statements written against the word. This layer acts on part 2, because parties choose the definitions that favour them, and on part 4, because parties choose which evidence to publish. Without accounting for it, the most interested voice decides the verdict.

```mermaid
graph TD
    CL["1 Claim"] --> SD["2 Standard"]
    SD --> TS["3 Test + pass mark"]
    TS --> EV["4 Evidence classes"]
    EV --> FC["Forecasts:<br/>researchers, forecasters,<br/>lab leaders"]
    EV --> MS["Measurements:<br/>benchmarks, task horizons"]
    MS --> CE["5 Ceiling check"]
    FC --> GP["6 Mechanism gaps"]
    CE --> GP
    GP --> UT["7 Update triggers"]
    IN["8 Incentive layer:<br/>contracts, statutes,<br/>valuations, missions"] -.-> SD
    IN -.-> EV
```

The chapter follows this diagram from left to right:
- Part 1 (§1) covers the standards and the test.
- Part 2 (§2) covers the incentive layer.
- Part 3 (§3) covers forecasts.
- Part 4 (§4) covers measurements and gaps.
- Part 5 (§5) covers ceilings and update triggers.
- Part 6 (§6) extends the procedure to superintelligence.
- Part 7 (§7) covers the organisations whose missions sit in the incentive layer.

**The running example.** Real systems appear only in sourced tables, tagged with how each number was produced. Every worked number belongs to **System S**, a hypothetical frontier system of late 2026 whose numbers are declared here rather than measured. Using S keeps invented numbers away from real products, while letting one chain of arithmetic run from the first step to the last.

**Flags.** Two properties recur and are marked on the steps they apply to:
- **Definition-dependent**: the result flips under another standard.
- **Incentive-exposed**: the number or verdict is produced or chosen by a party that gains from it.

---

# Part 1 — The standards and why they conflict (§1)

## 1.1 Five families of definition

The definitions in circulation fall into five families. Each family answers a different question. Each has a named user, and most have a published attempt to turn it into a test.

| Family | The question it asks | Who uses it | How it is tested |
|---|---|---|---|
| **Cognitive breadth** | Does the system have the full range of human mental abilities, at adult level, without large holes? | Demis Hassabis, Google DeepMind's co-founder and its chief executive until August 2026, describes AGI as a system with all the cognitive capabilities humans have, held consistently rather than "jagged" across them. Hendrycks and 32 co-authors (October 2025) define it as matching or exceeding "the cognitive versatility and proficiency of a well-educated adult". | Hendrycks et al. adapt the Cattell–Horn–Carroll (CHC) model of human intelligence, a factor-analytic map of human cognitive abilities used to design clinical intelligence tests. They score ten broad abilities, equally weighted, into one "AGI score" from 0% to 100%, where 100% is AGI. |
| **Economic substitution** | Can the system do most of the work people are paid for, better or more cheaply? | OpenAI's charter: "highly autonomous systems that outperform humans at most economically valuable work". The AI Impacts researcher surveys ask about *high-level machine intelligence* (HLMI): "when unaided machines can accomplish every task better and more cheaply than human workers". The Forecasting Research Institute's expert panel uses a stricter version (§3). | No agreed test. The surveys ask for a date, not a score. The charter's wording names no measure of "most". |
| **Skill-acquisition efficiency** | How efficiently does the system learn a skill it was not trained on, relative to the prior knowledge and experience it was given? | Chollet (2019): intelligence is "a measure of its skill-acquisition efficiency over a scope of tasks, with respect to priors, experience, and generalization difficulty." | The Abstraction and Reasoning Corpus (ARC) benchmarks, now in their third version: ARC-AGI-3, a set of interactive games with no instructions. Scoring is by *relative human action efficiency* (RHAE), which rewards completing levels and penalises using more actions than humans did. |
| **Autonomous long-horizon work** | Can the system be handed a task that takes a skilled person hours, days or weeks, and complete it alone? | Anthropic's chief executive prefers "powerful AI" to the term AGI. He defines it as a system that, among other properties, "can be given tasks that take hours, days, or weeks to complete, and then goes off and does those tasks autonomously". He adds that it is smarter than a Nobel Prize winner across most relevant fields, and can be run as millions of copies at 10–100 times human speed. | Partly by the **task horizon** of the evaluation organisation METR (Model Evaluation and Threat Research): the length of task, counted in the time a skilled human needs for it, that a system completes half the time. Its mechanics are step 5. |
| **Graded levels** | Where does the system sit on a ladder of performance, crossed with how general it is? | Morris et al. at Google DeepMind (2023). The levels run from Emerging (equal to or somewhat better than an unskilled human) through Competent, Expert and Virtuoso (at least the 50th, 90th and 99th percentile of skilled adults) to Superhuman, which outperforms all humans and is that framework's ASI. A separate scale measures autonomy. Google DeepMind's 2025 safety approach targets the fourth rung, "Exceptional AGI". | The framework specifies requirements for a test but does not supply one. In 2023 it placed the frontier language models of the day at Level 1, "Emerging AGI". |

Two features of the table matter later.

First, the families measure different things, not the same thing more or less strictly. Cognitive breadth measures abilities. Economic substitution measures output in a market. Skill acquisition measures *learning rate*, not current skill: a system that already knows everything and learns nothing new would score high on the first two families and low on this one. Autonomy measures endurance without supervision. A ranking of systems under one family need not agree with the ranking under another.

Second, each family needs further choices before it becomes a test, and those choices are where verdicts are actually made. "Most economically valuable work" does not say whether "most" counts tasks or wages. "Well-educated adult" does not say whether a zero in one ability fails the candidate. Step 1 makes those choices explicit.

## Step 1 — Turning a standard into a test

> **Definition-dependent**

### Why

A licensing board cannot license on a feeling. "Fully qualified" has to become an exam with sections, a marking scheme and a pass mark. The simpler design is the one most public claims use: the examiner knows it when they see it. That fails mechanically. Two examiners with the same words but different unstated marking rules reach opposite verdicts on the same candidate, and nothing in the words says which examiner is wrong. The operationalisation step forces the unstated rules into the open. Once written down, they turn out to decide as much as the standard does. One choice is whether a strong section can make up for a failed one. The other is whether "most of the work" counts jobs done or money earned.

### Operation

For a system with a score $s_i$ in each of $n$ ability domains, three common marking schemes:

$$
\text{compensatory: } A = \sum_{i=1}^{n} w_i\, s_i \;\ge\; \theta
\qquad\qquad
\text{conjunctive: } \min_{i}\, s_i \;\ge\; \tau
\qquad\qquad
\text{jaggedness: } J = \max_i s_i - \min_i s_i
$$

For a standard stated as a share of work, over a sample of $N$ paid tasks with wage values $u_j$, there are two readings of "most":

$$
c = \frac{1}{N}\sum_{j=1}^{N} b_j \;>\; 0.5
\qquad\qquad
v = \frac{\sum_{j=1}^{N} u_j\, b_j}{\sum_{j=1}^{N} u_j} \;>\; 0.5,
\qquad b_j = \mathbb{1}\big[\text{system beats the human professional on task } j\big]
$$

The strictest economic reading in use replaces "most" with a per-occupation floor. For every occupation $o$, the share of its tasks won, $c_o$, must reach a threshold such as $0.9$.

### Terms

- $s_i \in [0,1]$: the system's score in ability domain $i$. It is the fraction of that domain's narrow abilities the system meets. This is a simplification of Hendrycks et al., who score narrow abilities within each domain.
- $n$: the number of ability domains; $n = 10$ in the CHC-based battery.
- $w_i$: the weight of domain $i$, with $\sum_i w_i = 1$. That battery uses $w_i = 0.1$, so each domain is worth ten percentage points of the total.
- $A$: the compensatory total, the weighted average. A strong domain can offset a weak one.
- $\theta$: the pass mark for the compensatory total. Hendrycks et al. set $\theta = 1$ (100%): AGI means every domain met.
- $\min_i s_i$: the weakest domain. The conjunctive rule passes only if every domain clears the floor $\tau$, so no strength can offset a hole.
- $J$: jaggedness, the spread between the best and worst domain. A high $J$ is what "jagged intelligence" means numerically.
- $N$: the number of paid tasks sampled.
- $b_j$: an indicator, 1 if the system beats the human professional on task $j$ and 0 otherwise. The notation $\mathbb{1}[\cdot]$ means 1 when the bracketed statement is true.
- $u_j$: the wage value of task $j$, what it costs to have a person do it.
- $c$: the share of tasks won, counting each task once.
- $v$: the share of wage value won, so expensive tasks count more.
- $c_o$: the share of tasks won within occupation $o$.

### If removed

Without an explicit operationalisation, a claim such as "it outperforms humans at most economically valuable work" can be asserted and denied at the same time, both sincerely. One party is counting tasks and the other is counting wages. Neither can show the other wrong, because the words do not settle it. Every later step of the procedure would then inherit an unsettled verdict.

### Example

System S has a declared profile on the ten domains of the CHC-based battery:

| Domain | Knowledge | Reading & writing | Mathematics | On-the-spot reasoning | Working memory | Long-term memory storage | Long-term memory retrieval | Visual | Auditory | Speed |
|---|---|---|---|---|---|---|---|---|---|---|
| $s_i$ | 0.9 | 1.0 | 1.0 | 0.9 | 0.7 | 0.0 | 0.6 | 0.7 | 0.6 | 0.9 |

Compensatory total, with $w_i = 0.1$:

$$
A = 0.1\,(0.9 + 1.0 + 1.0 + 0.9 + 0.7 + 0.0 + 0.6 + 0.7 + 0.6 + 0.9) = 0.1 \times 7.3 = 0.73
$$

The weakest domain is long-term memory storage, at $0.0$, and the strongest are reading & writing and mathematics, at $1.0$, so the jaggedness is

$$
J = 1.0 - 0.0 = 1.0
$$

S is then sampled on $N = 100$ paid tasks. It beats the human professional on 62 of them, but those 62 hold 48% of the sample's total wage value: S wins the many cheap tasks and loses the fewer expensive ones. In S's weakest occupation it wins 40% of tasks. That gives

$$
c = \frac{62}{100} = 0.62, \qquad v = 0.48, \qquad \min_o c_o = 0.40.
$$

The same system, under six marking schemes:

| Standard and marking scheme | S's number | Pass mark | Verdict |
|---|---|---|---|
| CHC battery, as its authors mark it | $A = 0.73$ | $\theta = 1.00$ | **fail** |
| Same battery, a lenient compensatory board | $A = 0.73$ | $\theta = 0.70$ | **pass** |
| Same battery, conjunctive | $\min_i s_i = 0.0$ | $\tau = 0.5$ | **fail** |
| "Most work", counted by tasks | $c = 0.62$ | $0.5$ | **pass** |
| "Most work", counted by wages | $v = 0.48$ | $0.5$ | **fail** |
| Per-occupation floor | $\min_o c_o = 0.40$ | $0.9$ | **fail** |

Two passes, four fails, one system, one week. The disagreement between rows 1 and 2 is a choice of pass mark. The disagreement between rows 4 and 5 is a choice of what "most" counts. The real systems that have been scored show the same pattern.

## 1.2 Real systems against the standards, as of November 2026

Every entry below is tagged with what produced it. Where a family has no published measurement of current systems, the table says so.

| Family | Best-documented evidence | Verdict under that family |
|---|---|---|
| Cognitive breadth (CHC battery) | GPT-4: 27%; GPT-5: 57% (one version of the paper's abstract prints 58%). Both score 0 on long-term memory storage. Scored by the framework's authors; no later model has a published score on this battery. | Not met for any scored system. |
| Economic substitution (OpenAI charter) | OpenAI's president said at the 3 September 2026 GPT-6 Astra launch that he personally believes OpenAI has reached AGI, while leaving the judgement to users, and called it the start of "the AGI era". No formal declaration appears on the launch page, in the developer documentation or in the system card, and there is no published verification by the expert panel of §2. | Asserted informally by an interested party; not formally declared; not measured. |
| Economic substitution (expert panel, strict) | The Forecasting Research Institute's panel, surveyed April–May 2026, gives a median year of 2050 for a majority of its members to agree that AGI exists under its definition (details in §3). | Not met, in the panel's judgement. |
| Skill-acquisition efficiency (ARC-AGI-3) | At launch (March 2026) every frontier system scored below 1% on the official leaderboard; environments are included only if humans can solve them. ARC Prize–verified results since then, with harness and task set: see the table below. ARC's organisers state that saturating the benchmark is not a claim of AGI. | Closing fast on this instrument; contested whether the instrument still measures the family (§4, step 7). `[CONTESTED]` |
| Autonomous long-horizon work (METR task horizon) | An early version of Claude Mythos Preview, evaluated in March 2026: 50% task horizon of at least 16 hours (95% confidence interval 8.5–55 hours). METR states that measurements above 16 hours are unreliable with its task suite, and has not updated its public series since 8 September 2026. The "days or weeks" of the definition is not established. | Not established; the instrument is at its ceiling (§5). |
| Graded levels (Morris et al.) | The framework's 2023 placement of frontier language models was Level 1, "Emerging AGI". No published re-placement by the authors was found for 2026 systems. | Unknown under the framework's own procedure. |

ARC-AGI-3 needs one more definition: the **harness**, the software around a model that presents each observation, carries information between turns, and passes the model's chosen action back to the environment. It is restated from M8 in Part 4. ARC Prize verifies scores under two harnesses:
- **Standard**: provider-neutral, carrying forward only notes the model chooses to keep.
- **Provider Adapter**: uses the model provider's own features, preserving the model's internal reasoning between turns and compacting long histories.

ARC-AGI-3 has three sets: a public demonstration set of 25 environments, which anyone can study, and a semi-private and a fully private set of 55 environments each. The human baseline for each level is the upper-median best first-run human playthrough, counted by actions. Several of ARC Prize's result pages show per-game tables headed "Public Demo" while their summary text refers to semi-private results or counts completed tasks out of 55. Those are marked "unreconciled" or by their table heading below.

| System (effort) | Date | Harness | Task set | Score | ARC Prize–verified |
|---|---|---|---|---|---|
| Claude Opus 4.6 (Max) / Gemini 3.1 Pro / GPT-5.4 (High) / Grok-4.20 | March 2026 launch | the official leaderboard's only harness at the time | semi-private (55 environments) | 0.50% / 0.40% / 0.20% / 0.10% | yes |
| Claude Opus 5 (High) | 24 July 2026 | not stated on the page | page tables headed "Public Demo", 25 environments | 30.2% | yes |
| GPT-6 Astra (Max) | 3 September 2026 | Standard | unreconciled | 62.7% | yes |
| GPT-6 Astra (High) | 3 September 2026 | Provider Adapter | tables headed "Public Demo" | 99.9% | yes |
| Gemini 4 Argon (Low) | 13 October 2026 | Standard (42 of 55 tasks completed because of API errors) | tables headed "Public Demo" | 49.8% | yes |
| Gemini 4 Argon (Low) | 13 October 2026 | Provider Adapter | tables headed "Public Demo" | 97.5% | yes |
| Claude Fable 5.2 (High) | 9 November 2026 | Standard | unreconciled | 79.3% | yes |
| Claude Fable 5.2 (High) | 9 November 2026 | Provider Adapter | unreconciled | 97.7% | yes |

Third-party harnesses have self-reported higher public-set scores than these; ARC Prize has not verified those runs, and they are not used here.

Read across the first table. Under three families, no current system meets the standard. Under one, an interested party has asserted it informally without measurement. Under one, the leading instrument has been climbed in eight months, from under 1% to near its maximum under one harness and to between 49.8% and 79.3% under the other. Under the last family, the standard's own authors have not re-scored. That is objective 1's point made on real systems: the answer to "are we close" is a property of the chosen standard at least as much as of the system.

---

# Part 2 — Why the definition has teeth (§2)

The standards in Part 1 would be an academic quarrel if nothing hung on them. Four kinds of document hang on them.

**Contracts.** The most consequential commercial clause ever written against the word is the Microsoft–OpenAI partnership, and its history is a sequence of attempts to stop the definition from deciding money:
- **2019.** OpenAI's announcement of the partnership said it would license "some of our pre-AGI technologies" to Microsoft, so Microsoft's rights were bounded by an AGI line.
- **December 2024.** The Information reported that the contract defined AGI in financial terms: systems able to generate about \$100 billion in profits for OpenAI's earliest investors. This rests on reporting, not on a published contract.
- **28 October 2025.** The restructured agreement kept Microsoft's exclusive intellectual-property (IP) rights and exclusive access to OpenAI's models through Azure, Microsoft's cloud, "until Artificial General Intelligence (AGI)". It added that "once AGI is declared by OpenAI, that declaration will now be verified by an independent expert panel". The revenue share continued until the panel verified AGI. Microsoft's research IP rights ran until the panel verified AGI or through 2030, whichever came first.
- **27 February 2026.** The two companies stated that the contractual definition of AGI and the process for determining it remained unchanged.
- **27 April 2026.** OpenAI's announcement of a further amendment changed four things:
  - Microsoft's licence to OpenAI's models and products runs through 2032 and is non-exclusive.
  - Microsoft no longer pays OpenAI a revenue share.
  - OpenAI's revenue-share payments to Microsoft continue through 2030 "independent of OpenAI's technology progress", at the same percentage but subject to a total cap.
  - Several commentators read this as the end of the AGI clause's financial force. That is their interpretation; the announcement does not say the clause was removed.

Step 2 shows mechanically why the clause went through these stages.

**Statutes and executive orders.** The term appears in enacted United States law and in an executive order, in different roles:
- **Enacted.** Section 1535 of the National Defense Authorization Act (NDAA) for Fiscal Year 2026, enacted on 18 December 2025, requires the Department of Defense (DoD) to establish an Artificial Intelligence Futures Steering Committee by 1 April 2026. The committee covers advanced systems "that approach or achieve artificial general intelligence", including adversaries' pursuit of AGI. This is a planning mandate inside the defence department, not a rule on developers.
- **Introduced, not enacted.** The bill that preceded it, S.2604 of July 2025, defined AGI as "artificial intelligence-capable systems with the potential to match or exceed human intelligence across most cognitive tasks".
- **Introduced, not enacted.** In September 2026 a Senate bill titled the Ban Artificial Superintelligence Act was introduced (reported by secondary sources; text not yet reviewed for this chapter).
- **Executive Order (EO) 14434** (29 September 2026, "Inaugurating the Era of Super Intelligence"):
  - It directs executive-branch agencies to use "Super Intelligence" and "SI" in place of "Artificial Intelligence" and "AI" in official correspondence, public communications, websites, reports and other non-statutory documents, to the extent permitted by law.
  - For the order's purposes, "Super Intelligence" means the technologies and systems covered by the existing statutory definition of artificial intelligence (section 9401(3) of title 15 of the United States Code, 15 U.S.C. 9401(3)). It sets no capability threshold.
  - It does not amend statutes, regulations or contracts.
  - It directs the President's science and technology adviser to propose a federal statutory definition within 60 days.
  - Consequence for this chapter: in executive-branch documents from October 2026 onward, "Super Intelligence" names the same legal category that "AI" named before. It does not name any of the standards in Part 6.

**Regulation of developers.** Where law regulates the builders of models, it keys on compute and on named capabilities, not on any AGI standard.

> **Refresher — from M15: the compute presumption.** The European Union's AI Act places obligations on providers of general-purpose AI models. It presumes a model has "high-impact capabilities", and so systemic risk, when the cumulative compute used to train it exceeds $10^{25}$ floating-point operations (FLOP). Training compute is estimated as $C \approx 6ND$ for $N$ parameters and $D$ training tokens (M3). The threshold is a presumption the regulator can adjust, not a measure of capability. M15 treats it as an example of a compute threshold's arbitrariness.

The relevance here is negative. A regulator wanting a line it can enforce has chosen a number it can audit, training compute, rather than any of the five families. None of them comes with an agreed, auditable test.

**Safety commitments.** Two kinds exist, and only one references the term:
- **Charters do.** OpenAI's charter commits that "if a value-aligned, safety-conscious project comes close to building AGI before we do, we commit to stop competing with and start assisting this project", with "a typical triggering condition" of "a better-than-even chance of success in the next two years". The trigger inherits every ambiguity of Part 1. Which definition? Whose probability? Measured how? Commentators argued in 2025 and 2026 that the stated example condition is already met, and the company has not acted on the clause. Google DeepMind's 2025 technical safety approach scopes itself to "Exceptional AGI", rung 4 of the graded-levels ladder: a system matching at least the 99th percentile of skilled adults on a wide range of non-physical tasks. It states that such a system is plausible by 2030.
- **Deployment frameworks mostly do not.** They gate safeguards on named capability thresholds in specific risk areas instead. OpenAI classified GPT-6 Astra as the first model to reach the "Critical" cyber threshold of its Preparedness Framework and delayed release to add safeguards. That decision needed no view on AGI. Frameworks as documents are M9's.

**Valuations.** The fourth hook is capital. Safe Superintelligence Inc. (SSI) describes itself as "the world's first straight-shot SSI lab, with one goal and one product: a safe superintelligence". It was reported at a \$32 billion valuation in April 2025, and as of October 2026 it had released no product, model or API (application programming interface). That valuation is a price on a definition being met in the future; nothing else is being sold. The capital stack behind frontier labs is M12's. Missions as strategic commitments are §7.

## Step 2 — The incentive gradient on the definition

> **Incentive-exposed** · **Definition-dependent**

### Why

Return to the licensing board. A trainee has signed an apprenticeship contract: they pay their sponsor a share of earnings until the day they are licensed. The trainee wants the most lenient board's standard applied. The sponsor wants the strictest. Both can cite a real board. The simpler design is to let the trainee declare themselves licensed. It fails at once, because the party that benefits from the verdict is choosing the standard. The two repairs actually tried in the Microsoft–OpenAI history are an independent panel, which fixes who judges, and cutting the payment's link to the licence, which removes the reason to argue. This step shows mechanically what each repair does.

### Operation

Let a contract transfer a value $W$ from party $C$ (the counterparty) to party $H$ (the holder of the system) when the system is judged to meet "the" standard. Let $\mathcal{D}$ be the set of standards each party can credibly cite, and $P_d \in \{0,1\}$ whether the system passes standard $d$.

$$
d_H = \arg\max_{d \in \mathcal{D}} \; P_d \cdot W, \qquad d_C = \arg\min_{d \in \mathcal{D}} \; P_d \cdot W
$$

$$
\text{dispute} \iff P_{d_H} \neq P_{d_C}, \qquad \text{stake of the dispute} = W = F \cdot Y
$$

The two repairs:

$$
\text{panel: } \mathcal{D} \to \{d_0\},\; \text{verdict } P_{d_0} \text{ set by a third party} \qquad\qquad \text{decoupling: } W \to 0
$$

### Terms

- $H$: the holder, the party whose system is being judged and who gains when the standard is met.
- $C$: the counterparty, who loses when the standard is met.
- $W$: the value transferred when the standard is met, in money. Here it is a stream of payments.
- $F$: the payment per year that the verdict would stop.
- $Y$: the number of years the payment would otherwise continue.
- $\mathcal{D}$: the set of standards a party can cite without being laughed out of the room. Part 1 shows it contains at least five families and, within each, several marking schemes.
- $P_d$: 1 if the system passes standard $d$, 0 if not.
- $\arg\max_d$: the standard $d$ that makes the expression largest. Here it is the most favourable standard the holder can cite; $\arg\min$ is the least favourable, for the counterparty.
- $d_0$: the single standard fixed in advance once a panel is appointed.
- panel: an independent third party that applies $d_0$ and announces $P_{d_0}$.
- decoupling: rewriting the contract so that the payment no longer depends on the verdict.

### If removed

Without this step, the history of the clause looks like corporate noise. With it, each stage has a mechanical reason. While $W$ is large and either side may cite any member of $\mathcal{D}$, a dispute is guaranteed whenever the system passes some standards and fails others, which is the normal state (step 1). A panel ends the choice of standard but leaves $W$ large, so the panel's choice of $d_0$, its membership and its procedure become the new thing to fight over. Decoupling sets $W = 0$, after which neither party has any financial reason to care which standard is met. That is also why the word stops mattering to that contract.

### Example

Carry over S's verdicts from step 1. S passes two of the six marking schemes: the lenient compensatory board, and "most work" counted by tasks ($c = 0.62$). It fails the other four, including "most work" counted by wages ($v = 0.48$). Declare a contract with $F = 1$ unit per year and $Y = 4$ years remaining, roughly the shape of a revenue share running to 2030.

$$
W = F \cdot Y = 1 \times 4 = 4 \text{ units}
$$

The holder cites the task-count reading, so $P_{d_H} = 1$. The counterparty cites the wage-value reading, so $P_{d_C} = 0$. Since $P_{d_H} \neq P_{d_C}$, there is a dispute with 4 units at stake, and both positions rest on the same words, "most economically valuable work".

| Contract regime | Who picks the standard | Verdict on S | Stake |
|---|---|---|---|
| Holder declares | holder: $c = 0.62 > 0.5$ | pass | 4 units, disputed |
| Panel with $d_0$ = charter wording | panel; "economically valuable" most naturally reads as wages: $v = 0.48$ | fail, unless the panel reads "most" by count | 4 units, now an argument over $d_0$ |
| Payments decoupled | nobody needs to | irrelevant to the contract | 0 |

The third row is the April 2026 state of the real contract: payments through 2030 "independent of OpenAI's technology progress". From that day the contract gave neither party a reason to argue about the standard. The word kept its force in the other three hooks of this part: statute, charters and valuations.

---

# Part 3 — What the evidence says: forecasts (§3)

Everything in this part is a forecast: a statement of what someone expects, not of what any system did. Forecasts come from three populations, and the procedure keeps them apart because they are produced differently. **Published researchers** are surveyed in large numbers by questionnaire. **Selected forecasters** are panels and prediction platforms whose members are chosen or weighted for their record on past questions. **Lab leaders** are the chief executives and senior staff of the organisations building the systems, and they speak in interviews, essays and launch briefings.

```mermaid
flowchart LR
    R["Published researchers<br/>(questionnaire surveys)"] --> P["Pooled curve<br/>(step 3)"]
    F["Selected forecasters<br/>(panels, platforms)"] --> P2["Panel medians"]
    L["Lab leaders<br/>(interviews, essays)"] --> S["Single stated dates"]
    P --> G["The gap between populations<br/>(step 4)"]
    P2 --> G
    S --> G
```

## 3.1 The researcher surveys

The longest consistent series is the Expert Survey on Progress in AI (ESPAI), run by AI Impacts in 2016, 2022, 2023 and 2024. Each wave invites authors of papers at the main machine-learning conferences. Each asks two questions of different halves of the sample. One is about **high-level machine intelligence (HLMI)**, "when unaided machines can accomplish every task better and more cheaply than human workers". The other is about **full automation of labour (FAOL)**, "when all occupations are fully automatable". Every respondent's answers are turned into a probability curve over years, and the curves are averaged; step 3 is that procedure. The headline numbers, as restated in the 2024 report:

| Wave (fielded) | Respondents | HLMI, 10% year | HLMI, 50% year | FAOL, 50% year |
|---|---|---|---|---|
| 2016 | 352 | — | 2061 | — |
| 2022 (June–August 2022) | 738 | — | 2059 (restated as 2060 in the 2023 report) | 2158 (given as 2164 in the 2023 report) |
| 2023 (October 2023) | 2,778 (1,714 answered the HLMI question) | 2027 | 2047 | 2115 |
| 2024 (9–24 December 2024) | 1,580 (10% response rate) | 2027 | 2042 | 2098 |

Four readings of this table carry objective 3.

**How much it moved.** The HLMI 50% year moved by two years over the six years from 2016 to 2022. It then moved twelve years in the one year to the 2023 wave and five more by the 2024 wave. The FAOL year moved sixty years between 2022 and 2024. The largest single move came between a wave fielded in mid-2022 and one fielded in October 2023, an interval that included the public release of chat assistants.

**How wide the disagreement is.** Even the pooled curve spans fifteen years from its 10% year to its 50% year (2027 to 2042 in 2024), and the individual curves inside it span more. The 2025 survey by the Association for the Advancement of Artificial Intelligence (AAAI) asked a different question, whether scaling up current approaches would yield AGI. 76% of its 475 respondents said that was unlikely or very unlikely.

**How sensitive it is to wording.** Two framings are used, and each respondent sees one:
- **Fixed-years framing:** what probability does the respondent give to HLMI existing in 10, 20 and 40 years?
- **Fixed-probabilities framing:** in which years does the respondent expect a 10%, 50% and 90% chance?

The fixed-years framing gives consistently later dates. The HLMI and FAOL questions are logically nested: machines able to do every task better and more cheaply would make every occupation automatable. Yet the two halves of the sample put them 69 years apart in 2023 and 56 years apart in 2024. A population that answers nested questions decades apart is reporting something shaped by the question's wording, not only a belief about the world.

**What it is not.** The 2024 wave was fielded in December 2024, before most of the 2025–2026 results in Part 4. No later wave of this series has been published.

The survey population also gives a sharp signal on risk. In 2024, the median probability given to human extinction or permanent and severe disempowerment from AI was 10%, up from 5% in 2023. That figure is M9's subject, not this chapter's. It is noted here because the same respondents supply both numbers.

## 3.2 The selected forecasters

**The Forecasting Research Institute's Longitudinal Expert AI Panel (LEAP), Wave 8**, surveyed 20 April to 11 May 2026. It had 205 experts (computer scientists, industry professionals, economists and policy researchers), 52 superforecasters (people selected for accuracy in earlier forecasting tournaments) and 601 members of the public. Its definition is the strictest economic one in use: a commercially available system that can "outperform the 90th percentile professional human employee in every primarily non-physical occupation" on at least 90% of economically useful non-physical tasks, at no more than five times the cost of the human labour, against 2025 performance levels. The question asks when a majority of the panel will agree such a system exists.

| Group | Probability a majority agrees before 2100 (median) | 25% year | 50% year | 75% year |
|---|---|---|---|---|
| Experts | 80% | 2039 | 2050 | 2065 |
| Superforecasters | 80% | 2036 | 2047 | — |
| Public | 65% | 2042 | 2055 | — |

Within the experts, computer scientists (80%) and industry professionals (85%) gave higher probabilities of arrival before 2100 than economists did (60%).

**Metaculus**, an open forecasting platform, runs two long-standing questions with written operational definitions; its "general" question includes a physical robotics task. In November 2026 its community median was around November 2030 for the general question, from about 1,900 forecasters, with the middle half of forecasts running from about March 2028 to October 2036. For the weaker version it was around September 2027. These medians move week to week, and the date retrieved is part of the number.

Under three different definitions, these populations' central dates are:
- researchers (HLMI): 2042
- strict economic panel: 2047–2050
- open platform: about 2030

The order is roughly the strictness of the standards. That is Part 1's point again, now inside the forecasts.

## Step 3 — Pooling a survey into one curve

> **Definition-dependent**

### Why

The licensing board polls senior practitioners: "by when will a trainee of this kind first pass the full standard?" Each answers with a range — "10% chance by this year, even odds by that one, 90% by the other". The board has to turn many ranges into one statement. The simpler designs are to average the stated middle years or to take their median. Both throw away the ranges. One practitioner says "probably soon but possibly never". Another says "certainly in about ten years". Those are different beliefs with the same middle year, and they say different things about the chance of an early date. Pooling the whole curves keeps that information. The pooling rule then decides the headline as much as the answers do.

### Operation

For respondent $i$ with stated years $t_{i,0.1},\, t_{i,0.5},\, t_{i,0.9}$ (counted from the survey year), fit a gamma cumulative distribution function, then average the fitted curves:

$$
(k_i, \lambda_i) = \arg\min_{k,\lambda} \sum_{q \in \{0.1,\,0.5,\,0.9\}} \big( G(t_{i,q};\, k, \lambda) - q \big)^2
$$

$$
\bar F(t) = \frac{1}{n}\sum_{i=1}^{n} G(t;\, k_i, \lambda_i), \qquad t^{\text{pool}}_q \;\text{ solves }\; \bar F\big(t^{\text{pool}}_q\big) = q
$$

### Terms

- $t_{i,q}$: the number of years after the survey by which respondent $i$ gives probability $q$.
- $G(t; k, \lambda)$: the gamma cumulative distribution function. It is the probability that the event has happened by year $t$, for a smooth, right-skewed curve starting at zero; $k$ is its shape and $\lambda$ its scale, in years.
- cumulative distribution function: for a date, the probability that it has arrived by $t$. It rises from 0 to 1.
- $\arg\min$: the values of $k, \lambda$ that make the sum smallest, so the fitted curve passes as close as possible to the three stated points. With three points and two parameters, the fit is close but not exact.
- $\bar F(t)$: the pooled curve, the plain average of the $n$ fitted curves. Statistically it is a mixture.
- $t^{\text{pool}}_q$: the pooled $q$-quantile, the year by which the pooled curve reaches probability $q$. The survey's "50% by 2042" is $t^{\text{pool}}_{0.5}$.
- median of medians: the alternative headline, the middle of the $n$ stated 50% years.

### If removed

Without an explicit pooling rule, a survey's headline cannot be reproduced or compared across waves. Changing only the rule moves the number by years. A median of medians ignores how long each respondent's tail is. A mean of stated years is pulled hard by a single late answer. A pooled curve's 10% year is driven by the most confident early forecasters, and its 50% year by the long tails. A headline quoted without its rule is a number without a definition.

### Example

Three respondents are asked when a system will meet the standard S failed in step 1 under its authors' own marking: the CHC battery at 100%, which neither party to step 2's contract could argue S passes. The survey year is 2026.

| Respondent | 10% year | 50% year | 90% year | $t_{0.1}, t_{0.5}, t_{0.9}$ | Fitted $k$ | Fitted $\lambda$ | Fitted curve at the three points |
|---|---|---|---|---|---|---|---|
| R1 | 2030 | 2040 | 2070 | 4, 14, 44 | 1.406 | 13.48 | 0.123, 0.480, 0.923 |
| R2 | 2028 | 2035 | 2050 | 2, 9, 24 | 1.408 | 8.17 | 0.096, 0.504, 0.896 |
| R3 | 2035 | 2060 | 2120 | 9, 34, 94 | 1.496 | 29.29 | 0.108, 0.493, 0.908 |

The pooled curve $\bar F$ and its quantiles:

| Year | 2030 | 2035 | 2040 | 2047 |
|---|---|---|---|---|
| R1 | 0.123 | 0.313 | 0.480 | 0.658 |
| R2 | 0.222 | 0.504 | 0.699 | 0.856 |
| R3 | 0.035 | 0.108 | 0.189 | 0.304 |
| $\bar F$ (average) | **0.127** | **0.308** | **0.456** | **0.606** |

$$
t^{\text{pool}}_{0.1} = 3.29 \;\Rightarrow\; 2029.3, \qquad t^{\text{pool}}_{0.5} = 15.79 \;\Rightarrow\; 2041.8, \qquad t^{\text{pool}}_{0.9} = 57.67 \;\Rightarrow\; 2083.7
$$

The same three answers give three different "middle years", depending on the rule:

| Rule | Headline |
|---|---|
| Median of the stated 50% years | 2040 |
| Mean of the stated 50% years: $(14 + 9 + 34)/3 = 19$ | 2045 |
| Pooled curve, 50% point | 2041.8 |

R3's long tail pulls the pooled 50% point later than the median of medians. R2's confident early range pulls the pooled 10% point to 2029.3, earlier than any respondent's own 10% year except R2's. Step 4 uses that 10% year.

## 3.3 Lab-leader statements

| Speaker | Date | Statement | Standard used |
|---|---|---|---|
| Sam Altman, chief executive, OpenAI | late August 2026 (TIME) | OpenAI is "not quite yet" at AGI, but by the end of 2026 will have an internal system he would call AGI | OpenAI's charter definition, self-assessed |
| Greg Brockman, president, OpenAI | 3 September 2026 (GPT-6 Astra launch) | Personally believes OpenAI has reached AGI, while leaving users to decide; "Welcome to the AGI era" | unstated |
| Dario Amodei, chief executive, Anthropic | January 2026 (essay); February 2026 (podcast) | "Powerful AI" could be as little as one to two years away, though it could be considerably further out. In the podcast: roughly even odds within one to two years, and about 90% within a decade (as reported) | his own "powerful AI" (Part 1, autonomy family) |
| Demis Hassabis, co-founder of Google DeepMind (chief executive until August 2026, then its chair) | January–April 2026 | About a 50% chance by 2030; also about even odds that one or two new ideas are still needed beyond scaling, naming continual learning, long-term reasoning and memory | all human cognitive capabilities, held consistently |
| Jensen Huang, chief executive, NVIDIA | September 2026 | "AGI has arrived", after the GPT-6 Astra launch | unstated |

Four of the five speakers lead organisations whose products appear in this chapter's measurement tables. One of them, Anthropic's chief executive, leads the developer of the model that wrote this chapter. The table lists what was said and which standard it used. Whose interest each statement serves is the subject of the exercises.

## Step 4 — Why the populations differ systematically

> **Incentive-exposed**

### Why

The board has two sources on when a trainee will qualify. One is the poll of senior practitioners. The other is the dean of the trainee's own school, who also raises the school's funding. The dean's date is reliably earlier. The simpler explanation is that the dean simply knows more, being closest to the trainee. That may be part of it, but it cannot be the whole explanation, because three other effects produce the same direction without any extra knowledge:
- Deans are drawn from the people who believed in the school early enough to found it.
- A dean may be using a different, easier standard.
- A dean's funding depends on the date.

The step separates the gap into these parts. It also shows that the data alone cannot tell them apart.

### Operation

$$
\underbrace{t^{\text{survey}}_{0.5} - t^{\text{leader}}}_{\text{the gap } \Delta} \;=\; \underbrace{\big(t^{\text{survey}}_{0.5} - t^{\text{sel}}\big)}_{\text{selection on belief}} \;+\; \underbrace{\big(t^{\text{sel}} - t^{\text{leader}}\big)}_{\text{definition drift} \,+\, \text{incentive} \,+\, \text{private information}}
$$

where $t^{\text{sel}}$ is the 50% year of the most optimistic part of the surveyed population, the part from which lab founders are disproportionately drawn.

### Terms

- $t^{\text{survey}}_{0.5}$: the pooled 50% year of the researcher population (step 3).
- $t^{\text{leader}}$: the date a lab leader states as their central expectation.
- $\Delta$: the gap between the two, in years.
- selection on belief: people who expect early arrival are more likely to found, fund and lead labs that pursue it, so leaders are drawn from the early tail of the belief distribution, not its middle. This alone moves leaders' dates earlier with no difference in information.
- $t^{\text{sel}}$: the central date of that early tail.
- definition drift: the leader's statement refers to a different, usually less demanding, standard than the survey's (Part 1). Altman's "an internal system he would call AGI" and Amodei's "powerful AI" are not HLMI.
- incentive: the leader's organisation raises capital, recruits and sells against the expectation (§2, §7).
- private information: the leader may have seen internal systems ahead of anything public. This is the one term under which the earlier date could also be the better-informed one.
- not separately identified: the second bracket's three parts move a stated date the same way, so a single stated date cannot reveal their proportions.

### If removed

Without this decomposition, the gap is read in one of two lazy ways. One says the leaders know best because they are closest. The other says the leaders are hyping because they gain. Both are single-cause stories for a gap with at least four causes. Under the first, an observer would update fully toward the leaders' dates. Under the second, an observer would ignore leaders entirely, and so miss the one term, private information, under which the leaders would be right.

### Example

Carry over step 3's three respondents. The pooled 50% year is 2041.8. The most optimistic respondent is R2, whose own 50% year is 2035; R2 stands in for the population lab leaders are drawn from. Suppose a lab leader states a central date equal to the pool's 10% year, 2029.3.

$$
\Delta = 2041.8 - 2029.3 = 12.5 \text{ years}
$$

$$
\text{selection on belief} = 2041.8 - 2035.0 = 6.8 \text{ years}, \qquad \text{the rest} = 2035.0 - 2029.3 = 5.7 \text{ years}
$$

In this toy, selection alone explains just over half the gap. The remaining 5.7 years must come from definition drift, incentive or private information, in proportions the date cannot reveal. One consequence is exact: the pooled population gives the leader's central date a probability of 10%, so the leader is asserting even odds on an event the pooled surveyed population gives one chance in ten.

The real numbers have the same shape:
- **Survey.** ESPAI 2024 puts HLMI's pooled 50% year at 2042 and its 10% year at 2027.
- **Leaders.** Their central dates in §3.3 fall between the end of 2026 and about 2030, at or a little after the survey's 10% year, under their own, mostly less demanding, standards.

Whether the leaders' private information makes them right is exactly what the measurements of Part 4 can partly test. `[CONTESTED]`

---

# Part 4 — What has and has not closed (§4)

Part 3 was forecasts. Part 4 is measurements: what systems did on tests, and, where they failed, why. The gaps are stated as mechanisms, each traced to the chapter that explained the mechanism.

## 4.1 What closed

**Benchmarks built to resist pattern-matching moved from near zero to high in short windows.** The ARC line is the cleanest record, because each version was designed to defeat the methods that beat the last one:
- **ARC-AGI-1 (2019).** The ARC Prize results table now lists 98.5% for several frontier systems (verified).
- **ARC-AGI-2 (March 2025).** The ARC Prize 2025 competition, run under fixed compute limits, was won with 24%. The ARC Prize results table now lists 95.0% for GPT-6 Astra and 93.8% for Claude Fable 5.2 (verified; listed under the semi-private set for Fable 5.2).
- **ARC-AGI-3 (March 2026).** It went from under 1% at launch to 62.7–79.3% under the Standard harness, and 97–99.9% under the Provider Adapter harness, within eight months (§1.2 table). Step 7 asks what that last climb measures.

> **Refresher — from M4 and M6: reasoning training and test-time compute.** Reinforcement learning from verifiable rewards (RLVR) trains a model on tasks where a program can check the answer exactly. The verifier returns 0 or 1, is free to run, and does not drift, which makes training compute a scaling axis in those domains (M4, step 15). Models trained this way produce long chains of reasoning before answering. Inference-time compute is a second dial on top of model size (M6): more tokens of reasoning, several samples with one selected, or external checking. The verifier is the binding constraint on all three. On ARC-AGI-1, OpenAI's o3 preview scored 75.7% at \$26 per task and 87.5% at \$4,560 per task. Whether this kind of training creates capability or sharpens capability already latent in the base model is open (M4). `[CONTESTED]`

**Reasoning training produced capability that scaling the pretraining alone had not.** The ARC-AGI-1 jump of late 2024 came from a reasoning-trained model with large test-time compute, not from a larger pretrained model.

**Measurable autonomous task length grew steadily.** METR's task horizon (step 5) doubled roughly every seven months from 2019 to 2024 in its first measurement series. Its revised 2026 series estimates a doubling time of 130.8 days, about 4.3 months, since 2023. Its leading published value is at least 16 hours, for an early version of Claude Mythos Preview, measured in March 2026.

## Step 5 — Measuring how long a job a system can do alone

### Why

The board wants to know how long an unsupervised shift the trainee can be left to run. The simpler design is to report the longest job the trainee ever finished. That fails at once, because one lucky completion of a long job says nothing about the next one. The repair is to give the trainee jobs of many lengths, measured by how long a qualified practitioner takes. The board records the success rate at each length and fits a smooth curve of success against length. The **50% task horizon** is the length at which that curve crosses even odds. It is a statement about the trainee's reliability at a job length, not about the time the trainee spends.

### Operation

Tasks $j$ of human completion time $L_j$ (minutes), each attempted $n_j$ times with $s_j$ successes. Fit a logistic curve in the base-2 logarithm of the length:

$$
p(L) = \frac{1}{1 + \exp\!\big(\beta\,(\log_2 L - \log_2 h)\big)}
$$

$$
(\hat h, \hat\beta) = \arg\max_{h,\beta}\; \sum_j \Big[ s_j \log p(L_j) + (n_j - s_j)\log\big(1 - p(L_j)\big) \Big]
$$

### Terms

- $L_j$: the human completion time of task $j$, in minutes. It is measured or estimated by having skilled people do the task. It is the unit of the horizon, so a horizon is in human-minutes, not agent-minutes.
- $n_j$, $s_j$: attempts and successes on task $j$.
- $\log_2 L$: the length in doublings. Equal steps on this scale are equal multiplicative steps in length: 1 hour to 2 hours is one step, and so is 8 hours to 16 hours.
- $p(L)$: the fitted probability of success on a task of length $L$. It falls from near 1 for short tasks to near 0 for long ones.
- logistic curve: the S-shaped function $1/(1 + e^{z})$, which falls smoothly from 1 to 0 as $z$ rises; here $z = \beta(\log_2 L - \log_2 h)$, which is zero exactly at $L = h$.
- $h$: the 50% task horizon, the length at which $p(h) = 0.5$.
- $\beta$: the steepness, how fast success falls per doubling of length. A large $\beta$ means a sharp cliff; a small one means a slow fade.
- $\arg\max$: the $h, \beta$ that make the observed successes and failures most probable under the curve. This is maximum likelihood.
- $\log$: the natural logarithm.

### If removed

Without the fit, task length cannot be compared across systems except by anecdote. "It ran for a day on its own" describes one success, not a reliability. Without measuring length in *human* time, horizons are not comparable either: a system that is slow but succeeds would look better than a fast one. The fit also exposes the instrument's ceiling. With few long tasks in the suite, the top of the curve is fitted from a handful of attempts, and its confidence interval widens until the number means little (Part 5).

### Example

Step 4's toy leader put even odds on 2029.3, twelve and a half years ahead of the pooled survey. The only evidence that could justify that bet is measurement. The first measurement is how long a job S can do alone. S is run eight times on each of eight tasks:

| Task length $L_j$ | 2 min | 15 min | 1 h | 2 h | 4 h | 8 h | 16 h | 32 h |
|---|---|---|---|---|---|---|---|---|
| $\log_2 L_j$ (minutes) | 1.00 | 3.91 | 5.91 | 6.91 | 7.91 | 8.91 | 9.91 | 10.91 |
| Successes $s_j$ of 8 | 8 | 8 | 8 | 7 | 6 | 4 | 3 | 1 |
| Observed rate | 1.00 | 1.00 | 1.00 | 0.875 | 0.75 | 0.50 | 0.375 | 0.125 |
| Fitted $p(L_j)$ | 1.000 | 0.995 | 0.964 | 0.905 | 0.773 | 0.549 | 0.304 | 0.135 |

The maximum-likelihood fit gives

$$
\log_2 \hat h = 9.100, \qquad \hat h = 2^{9.100} = 548.6 \text{ minutes} \approx 9.1 \text{ hours}, \qquad \hat\beta = 1.03 \text{ per doubling}.
$$

The observed rate at the 8-hour rung is exactly 0.50. The fitted horizon is 9.1 hours rather than 8 because the fit uses every rung, and the 16- and 32-hour rungs sit a little above a curve that would cross at 8 hours. The top two rungs carry the estimate's upper end with 16 attempts between them. Part 5 returns to what that does to the number.

## 4.2 What has not closed

```mermaid
flowchart TD
    G1["Keeps learning<br/>after training"] --> M1["Weights frozen;<br/>retraining overwrites (step 6)"]
    G2["Long jobs<br/>without supervision"] --> M2["Errors compound;<br/>recovery is rare (M8)"]
    G3["Physical world"] --> M3["No web-scale record<br/>of actions (M11)"]
    G4["Genuinely novel<br/>problems"] --> M4["Model or harness<br/>solved it? (step 7)"]
    G5["Knowing what<br/>it doesn't know"] --> M5["Scoring rewards<br/>guessing (step 8)"]
```

> **Refresher — from M2: what a trained model can and cannot change.** A model's weights are fixed once training ends. At inference the forward pass only reads them. Everything a model takes in during a conversation lives in its context window: the tokens of the prompt and of what it has generated, held in the key-value cache. The context has a fixed maximum length. When a session ends or the context is cleared, everything learned in it is gone, unless the surrounding software saved some of it as text and puts it back into a later context.

## Step 6 — Why systems do not keep learning after training

> **Definition-dependent**

### Why

A trainee who forms no new long-term memories can still work a whole shift, because they keep everything in a notebook. At the end of the shift the notebook is filed away, and the next shift starts from what they knew at graduation. The simpler fix is to keep teaching them on the job: send them back to class every night on what they got wrong. It fails in a specific way. The nightly lessons rewrite the same habits that encode the old skills, so the trainee improves at the new case and gets worse at the old ones. This failure is **catastrophic forgetting**. The capability that would avoid it, learning continuously from experience without losing what is known, is **continual learning**. It is the long-term memory storage domain on which S, GPT-4 and GPT-5 all score zero (step 1, §1.2).

### Operation

Training on a new task changes the weights by one gradient step. To first order, the change in the old task's loss is set by the dot product of the two tasks' gradients:

$$
\theta' = \theta - \eta\, \nabla L_{\text{new}}(\theta), \qquad
L_{\text{old}}(\theta') - L_{\text{old}}(\theta) \;\approx\; -\,\eta\, \nabla L_{\text{old}}(\theta) \cdot \nabla L_{\text{new}}(\theta)
$$

The old task gets worse whenever the dot product is negative, that is, whenever the two tasks pull the shared weights in opposing directions.

### Terms

- $\theta$: the weights, all the model's learned numbers, as one vector.
- $\theta'$: the weights after one training step on the new task.
- $\eta$: the learning rate, the size of the step.
- $L_{\text{old}}$, $L_{\text{new}}$: the loss on the old and new tasks, numbers that are smaller when the model does better.
- $\nabla L$: the gradient, the direction in weight space in which the loss rises fastest. A training step moves against it.
- $\nabla L_{\text{old}} \cdot \nabla L_{\text{new}}$: the dot product of the two gradients. It is positive when the tasks want the same change, zero when they are unrelated, and negative when they conflict.
- $\approx$: equal to first order in $\eta$. The exact change adds a second-order term that is always present.
- catastrophic forgetting: the loss of old capability when shared weights are trained on new data.
- continual learning: learning from a stream of new experience without losing old capability, and without an offline retraining cycle.

### If removed

Without this mechanism, "it doesn't learn on the job" sounds like a missing feature someone forgot to ship. With it, the gap has a definite shape. Every weight is shared by many skills, so any update for one skill can damage others unless the update is constrained. Each known remedy trades something:
- **Replay**: mixing old data into new training. It costs compute and needs the old data.
- **A divergence penalty** toward the old weights: from M4, a penalty on how far the updated model's behaviour drifts from the old model's, measured as their Kullback–Leibler (KL) divergence. It slows the new learning.
- **Isolating new parameters**: it limits how much the new learning can share with the old.
- **Keeping memory outside the weights entirely**, as notes and retrieved text: the model does not learn at all; the system around it remembers.

No frontier developer has published a deployed system that updates its weights continuously from use without an offline retraining and evaluation cycle. Product "memory" features store text and place it back into the context; they do not change the weights.

### Example

S has a 3-of-8 success rate at the 16-hour rung (step 5). Its developer fine-tunes it on that task family. In a two-weight toy of the shared parameters, S starts at $\theta = (1,\, 0.5)$, with the old skill's loss $L_{\text{old}} = (\theta_1 - 1)^2 + (\theta_2 - 1)^2$ and the new family's loss $L_{\text{new}} = (\theta_2 + 1)^2$. The two tasks share $\theta_2$ and want it in opposite places.

$$
L_{\text{old}}(\theta) = 0 + 0.25 = 0.25, \qquad \nabla L_{\text{old}} = \big(2(\theta_1 - 1),\, 2(\theta_2 - 1)\big) = (0,\, -1)
$$

$$
L_{\text{new}}(\theta) = (1.5)^2 = 2.25, \qquad \nabla L_{\text{new}} = \big(0,\, 2(\theta_2 + 1)\big) = (0,\, 3), \qquad \nabla L_{\text{old}}\cdot\nabla L_{\text{new}} = -3
$$

One step with $\eta = 0.1$:

$$
\theta' = (1,\; 0.5 - 0.1 \times 3) = (1,\; 0.2)
$$

Predicted change in the old loss, to first order: $-0.1 \times (-3) = +0.30$. Actual change: $L_{\text{old}}(\theta') = 0.8^2 = 0.64$, so $+0.39$. The extra $0.09$ is the second-order term, $\eta^2 (\nabla L_{\text{new}})^2 = 0.01 \times 9$ along $\theta_2$.

Three ways of handling the new task, one step each:

| Approach | Weights after | $L_{\text{old}}$ (was 0.25) | $L_{\text{new}}$ (was 2.25) | What it costs |
|---|---|---|---|---|
| Train on the new task alone | $(1, 0.20)$ | 0.64 | 1.44 | old skill degrades |
| Replay: train on $L_{\text{old}} + L_{\text{new}}$, gradient $(0, 2)$ | $(1, 0.30)$ | 0.49 | 1.69 | half the forgetting, less learning, needs the old data |
| Frozen weights, notes in context | $(1, 0.50)$ | 0.25 | improved only while the notes are in context | nothing is learned; the improvement ends with the session |

None of the three rows is continual learning. The gap is the absence of a fourth row that improves $L_{\text{new}}$ permanently while leaving $L_{\text{old}}$ where it was.

> **Refresher — from M8: errors compound over sequential steps.** An agent is a model run in a loop that chooses actions, such as tool calls, against an environment. An agent that must succeed at each of $n$ sequential steps, each independently with probability $p$, succeeds at the whole task with probability $p^n$: the naive bound. Real agents can beat it, by detecting a failed step and recovering, or do worse, because an early mistake makes later ones more likely once it sits in the context. The honest measure of an agent's reliability is how often it succeeds on all of several repeated attempts, not on one attempt. The harness — the software around the model that runs the loop, holds the context and executes tool calls — can move measured success as much as the model can.

**Reliable long-horizon operation.** The mechanism is compounding. A long job is many sequential steps, and its success needs either very high per-step reliability or reliable detection and repair of failed steps. M8 derives the bound and measures both regimes. Step 5's curve is this mechanism seen from outside: success falls steadily with job length, at a rate set by $\beta$. M6 adds a cost: a reasoning model's tokens per task vary from request to request, so the price and duration of a long job are uncertain even when it succeeds. The autonomy family's "days or weeks" requires the curve to cross 50% at tens to hundreds of hours. No instrument currently measures that far (Part 5).

> **Refresher — from M11: why robotics is data-limited.** Every AI system is a stack of components, and the one most often missing is the data source. For language there is a web-scale record of text. For physical action there is no comparable record of actions paired with their consequences. Robot learning relies on demonstrations recorded by people remote-controlling robots, which are slow and expensive to collect, and on simulators, whose physics differs from the real world's. The objective is mostly to imitate the demonstrated action, and the check is task success on real robots.

**Robust physical-world reasoning.** The mechanism is the missing data source. This gap is unusually definition-dependent. The researcher survey's HLMI covers "every task", physical ones included. LEAP's definition and Google DeepMind's "Exceptional AGI" both restrict themselves to non-physical tasks. Metaculus's general question includes a robotics task. Under the first and last of these, the physical gap is a binding constraint. Under the middle two, it is excluded by construction, which is one reason their forecasts can be earlier than the survey's.

> **Refresher — from M7: a score has six inputs.** A benchmark score is a function of the model, the harness, the prompt, the decoding settings, the scoring rule and the random seed, applied to fixed items. Only the model is usually what a headline claims to measure. Changing the harness alone can move the number by more than the gap between models, and a published number typically names at best three of the six inputs.

## Step 7 — Novel problems: did the model or the harness solve them?

> **Definition-dependent** · `[CONTESTED]`

### Why

A trainee sits a practical exam twice: once alone with a notepad, once with the hospital's support team, who keep a running record of every test ordered and every result. The second score is far higher. The simpler reading credits the trainee with the higher score. That fails for the skill-acquisition family in particular, because that family asks how efficiently the candidate learns inside the episode. The support team's record is exactly the memory a candidate with no long-term memory storage lacks (step 6). So the question is which configuration the standard is about. Answer "the trainee" and the alone score is the evidence. Answer "the trainee as deployed, with whatever support exists" and the supported score is. Both answers are defended by serious people.

### Operation

$$
\Delta_{\text{harness}} = S(m,\, h_{\text{adapter}};\, \text{items}) - S(m,\, h_{\text{standard}};\, \text{items}), \qquad
\Delta_{\text{model}} = S(m_2,\, h;\, \text{items}) - S(m_1,\, h;\, \text{items})
$$

A claim about the model under the skill-acquisition family is supported by $\Delta_{\text{model}}$ at a fixed, minimal harness. A claim about the deployed system is supported by the score at the deployed harness. A claim that mixes the two needs both numbers.

### Terms

- $S(m, h;\, \text{items})$: the score of model $m$ under harness $h$ on a fixed set of items, the M7 function with the other inputs held fixed.
- $h_{\text{standard}}$: ARC Prize's Standard harness, provider-neutral, carrying forward only the notes the model chooses to write.
- $h_{\text{adapter}}$: ARC Prize's Provider Adapter harness, which preserves the model's internal reasoning between turns and compacts long histories, using the provider's own features.
- $\Delta_{\text{harness}}$: what changing only the harness does to the score.
- $\Delta_{\text{model}}$: what changing only the model does, harness fixed.
- items: the task set. Public and semi-private sets are different items (§1.2), so a difference across sets is neither $\Delta$.

### If removed

Without the decomposition, a jump in an ARC-AGI-3 headline is read as a jump in model capability, and a near-perfect headline as the skill-acquisition standard being met. The verified pairs show that a large part of the late-2026 jump is the harness: the same model gains 18 to 48 points from the harness alone. Separating the two terms is also what keeps the question open honestly. Neither "it's only the harness" nor "the harness is part of the system" settles it, because each is a choice of what the standard is about.

### Example

System S, on the 25 public games, at the same effort under both harnesses: Standard 0.55, Provider Adapter 0.95.

$$
\Delta_{\text{harness}}(S) = 0.95 - 0.55 = 0.40
$$

S's long-term memory storage score is 0.0 (step 1), and step 6 showed why it cannot fold in-game learning into its weights. Under the Standard harness, everything S learns about a game's rules must survive in its own written notes. Under the Provider Adapter, its full reasoning state is carried between turns. S's 40-point harness gain is the value of memory supplied from outside the model.

The verified real pairs, from the tag table in §1.2:

| System | Standard | Provider Adapter | $\Delta_{\text{harness}}$ | Caveat |
|---|---|---|---|---|
| GPT-6 Astra | 62.7% (Max) | 99.9% (High) | +37.2 points | different effort levels |
| Gemini 4 Argon | 49.8% (Low) | 97.5% (Low) | +47.7 points | Standard run completed 42 of 55 tasks |
| Claude Fable 5.2 | 79.3% (High) | 97.7% (High) | +18.4 points | task set unreconciled on ARC's page |

Both positions, at full strength:
- **The capability is real.** Under either harness, the model must discover the rules of a game it has never seen, with no instructions, and reach human action efficiency. The adapter supplies memory, not answers. Humans use notes too, and ARC Prize chose to verify adapter runs. On the Standard harness, scores also rose from under 1% to 62.7–79.3% in eight months.
- **The test no longer isolates the property.** The adapter scores are on per-game tables headed "Public Demo", a set anyone can study at length. The harness supplies exactly the memory the family's standard is meant to test. ARC Prize itself states that saturation is not a claim of AGI, and it has announced ARC-AGI-4 for the first quarter of 2027.

The gap "genuine novelty outside the training distribution" is therefore held as contested, not as closed and not as open.

> **Refresher — from M7 and M4: what a marking scheme rewards.** The scoring rule is one of a score's six inputs, and changing it alone can reverse a comparison between models (M7, step 2). Exact-match verifiers in reinforcement learning return 1 for a correct answer and 0 for anything else, including an answer that declines to guess (M4, step 15). Under that reward, any answer with a nonzero chance of being right scores at least as well as admitting uncertainty, on average.

## Step 8 — Why systems guess when they should say they do not know

### Why

The trainee faces a case they are unsure of. The exam gives one mark for a correct diagnosis and nothing for "refer to a specialist". So a trainee who wants marks never refers, and diagnoses even at long odds. The simpler fix is to tell the trainee to be honest. It fails mechanically, because the marking scheme, not the instruction, sets what scores well. The trainee that guesses beats the trainee that refers on every leaderboard. **Calibration** — stated confidence matching actual accuracy — is a different property from knowledge. Abstaining when uncertain also requires the scoring to make abstaining worth something.

### Operation

For a question the system answers correctly with probability $p$, with $+1$ for correct, $0$ for abstaining and $-\lambda$ for a wrong answer:

$$
\mathbb{E}[\text{score} \mid \text{answer}] = p - \lambda (1 - p), \qquad \mathbb{E}[\text{score} \mid \text{abstain}] = 0
$$

$$
\text{answer} \iff p > \frac{\lambda}{1 + \lambda}
$$

Binary grading is $\lambda = 0$, so the threshold is 0 and the optimal policy is always to answer.

### Terms

- $p$: the system's probability of being right on this question.
- $\lambda$: the penalty for a wrong answer, in the same units as the reward for a right one.
- $\mathbb{E}[\cdot]$: the expected value, the average score over many such questions.
- $\lambda/(1+\lambda)$: the confidence threshold above which answering pays. Setting $\lambda = t/(1-t)$ makes the threshold exactly $t$.
- binary grading: correct scores 1, everything else 0; the norm on most benchmarks.
- calibration: the property that, among answers given with confidence $c$, a fraction $c$ are correct.

### If removed

Without this step, confident wrong answers look like a defect in knowledge that more training will fix. The mechanism says otherwise. Training and evaluation that score abstention as zero select for guessing, and they do so at every capability level: a system that knows more simply guesses on fewer questions. An argument along exactly these lines was made in 2025 by researchers at OpenAI and Georgia Tech. They proposed scoring benchmarks with an explicit penalty so that a rational system answers only above a stated confidence.

### Example

Step 7 left S at 0.55 under the Standard harness, so many levels go unsolved. Take 100 of those unsolved levels and ask S, at the end of each, to state the level's rule. On each, S's chance of being right is $p = 0.3$.

| Scoring | $\lambda$ | Threshold | S's best policy | Expected score per question | Wrong answers given, per 100 |
|---|---|---|---|---|---|
| Binary | 0 | 0 | answer | $0.3$ | 70 |
| Wrong = $-1$ | 1 | 0.5 | abstain | $0$ (answering would give $0.3 - 0.7 = -0.4$) | 0 |
| Wrong = $-1/3$ | 1/3 | 0.25 | answer | $0.3 - \tfrac13 \times 0.7 = 0.067$ | 70 |

Under binary grading, S's best policy produces 70 confident wrong statements per 100 such levels and outscores any system that admits uncertainty. Under a $-1$ penalty, the same S, knowing exactly as much, gives none. The gap called "calibration about what the system does not know" is partly a property of the model and partly a property of how models are scored.

## 4.3 The gaps, as mechanisms

| Gap | Mechanism | Where explained | Definition families it binds |
|---|---|---|---|
| Continual learning without retraining | Weights frozen at deployment; updating shared weights on new data damages old skills (catastrophic forgetting); deployed "memory" is text in the context | step 6; M2; M4 | cognitive breadth (long-term memory storage); autonomy over weeks |
| Reliable long-horizon autonomous operation | Per-step errors compound over sequential steps unless detected and repaired; success falls with job length at rate $\beta$; cost and latency per task vary | step 5; M8; M6 | autonomy; economic substitution |
| Robust physical-world reasoning | No web-scale record of actions and consequences; demonstrations are scarce; simulators differ from reality | M11 | HLMI; Metaculus general; not LEAP or Exceptional AGI (excluded by definition) |
| Genuine novelty outside the training distribution | Contested: part of measured in-episode learning is supplied by the harness's memory; public sets can be studied | step 7; M7; M8 | skill-acquisition efficiency `[CONTESTED]` |
| Calibration about what it does not know | Scoring that gives zero for abstaining selects for guessing at every capability level | step 8; M7; M4 | all families whose tests use binary grading |

What would have to change for each gap to close, and whether any current research direction plausibly does it, is left to the exercises.

---

# Part 5 — The measurement problem (§5)

No test of general intelligence is agreed, because no standard is agreed (Part 1). What exists is a sequence of instruments, each built to measure one family's property. Each has a ceiling.

> **Refresher — from M7: saturation and the benchmark treadmill.** A benchmark **saturates** when the best scores approach the highest score its items allow. That ceiling is set by the best achievable score and by items that are broken or ambiguous. Near the ceiling the benchmark stops separating better systems from worse ones. Each successor in a benchmark lineage was built because its predecessor had stopped discriminating. Once a measure becomes a target, systems and harnesses are tuned to it, and its link to the property it was built to measure weakens. This is Goodhart's law.

**Saturation is routinely reported as capability.** The ARC line shows the treadmill at the speed of 2026:
- ARC-AGI-1 saturated.
- ARC-AGI-2 reached 93–95% verified within twenty months of release.
- ARC-AGI-3 reached 97–99.9% under the Provider Adapter harness within six months.
- ARC-AGI-4 has been announced for the first quarter of 2027.

At the GPT-6 Astra launch, a 99.9% ARC-AGI-3 headline was presented alongside the words "the AGI era". ARC Prize's own published position is that solving the benchmark is not proof of AGI.

**The leading autonomy instrument is at its ceiling and frozen.**
- METR states that measurements above 16 hours are unreliable with its task suite. Its leading published value, for an early version of Claude Mythos Preview, is at least 16 hours (95% interval 8.5–55 hours). As reported, only five of the suite's 228 tasks are longer than 16 hours.
- Since 8 September 2026 its public time-horizon page has stated that it is no longer actively updated. The late-2026 frontier models — GPT-6 Astra, Claude Opus 5.5, Gemini 4 — have no value in that series. The absence of newer points is a gap in measurement, not evidence of a plateau.

**The scoring rule moves the number by an order of magnitude.** METR's June 2026 pre-deployment evaluation of GPT-5.6 Sol found more detected cheating than in any public model it had evaluated on that harness. The 50% horizon depended on what was done with the flagged attempts:

| Treatment of attempts flagged as cheating | 50% horizon | 95% interval |
|---|---|---|
| Counted as failures (METR's standard rule) | about 11.3 hours | 5–40 hours |
| Discarded | about 71 hours | 13–11,400 hours |
| Counted as successes | more than 270 hours | beyond the suite's range |

METR stated that it does not consider any of these a robust measurement. As capability rises, the instrument's checker — which decides what counts as a success — becomes as load-bearing as its tasks.

## Step 9 — Extrapolating the horizon, and where the instrument stops

> `[CONTESTED]`

### Why

The board's records show the longest shift a trainee can run at even odds doubling at a steady rate, year after year. To say when trainees will run month-long shifts, the board extrapolates. There are two simpler designs, and both fail:
- **Drawing a straight line through the hours.** The growth is multiplicative, so a straight line predicts far too late.
- **Trusting the fitted number wherever it lands.** The board can only measure shifts up to the longest it has ever scheduled. A trainee who can run longer than that produces a fit pinned against the top of the schedule, and the number then reports the schedule rather than the trainee.

The step does the extrapolation properly and shows exactly where the measurement stops being one.

### Operation

$$
h(t) = h_0 \cdot 2^{(t - t_0)/T_d}, \qquad t_H = t_0 + T_d \cdot \log_2\!\left(\frac{H}{h_0}\right)
$$

The fitted $\hat h$ (step 5) is informative only while it lies within the range of task lengths the suite contains with enough attempts. Above that range, its confidence interval grows without bound.

### Terms

- $h(t)$: the 50% task horizon at time $t$, in human-hours.
- $h_0$: the horizon measured at time $t_0$.
- $T_d$: the doubling time, how long the horizon takes to double, fitted from past measurements.
- $H$: a threshold horizon of interest. Here that is 40 human-hours, one working week, and 167 human-hours, about one working month (2,000 working hours a year ÷ 12).
- $t_H$: the date the trend reaches $H$.
- $\log_2(H/h_0)$: the number of doublings still needed.
- confidence interval: the range that, under the fitted model, would contain the true horizon in 95% of repeated measurements. Here it is estimated by simulating repeated runs of the same task suite (a bootstrap).
- instrument ceiling: the horizon above which the suite has too few long tasks for the fit to be constrained by data.

### If removed

Without the extrapolation formula, a trend is quoted as a mood ("exponential progress"). Without the ceiling check, an extrapolated date is quoted with the precision of the measurements that fed it, even after the measurements have stopped constraining it. The two failures combine in the common error: projecting a month-long horizon from a series whose newest point is already above what its instrument can resolve.

### Example

Take S's horizon from step 5, $h_0 = 9.1$ hours in late 2026. It was scored with the binary checker of step 8, so a run counts 1 if the task's check passes and 0 otherwise. Two doubling times are on record: METR's revised estimate of 130.8 days since 2023, and its earlier series' roughly seven months (212.5 days).

| Threshold $H$ | Doublings needed $\log_2(H/9.14)$ | Days at $T_d = 131$ | Days at $T_d = 212.5$ |
|---|---|---|---|
| 40 h (working week) | 2.13 | 279 | 452 |
| 167 h (working month) | 4.19 | 548 | 891 |

On the faster trend, S's successors reach a working week in about nine months and a working month in about a year and a half. On the slower one, the same thresholds take fifteen months and two and a half years. The choice of doubling time alone moves the working-month date by almost a year.

Now the ceiling. Simulating 2,000 repeated runs of S's own suite (step 5's eight rungs, eight attempts each, top rung 32 hours) gives these bootstrap intervals:

| True horizon of the system tested | 95% interval of the fitted $\hat h$ | Share of fits above the top rung (32 h) |
|---|---|---|
| 9.1 h (S) | 5.7 – 15.5 h | 0% |
| 40 h | 21.5 – 291 h | 65% |
| 160 h | 33 h – about $3 \times 10^{8}$ h | nearly all |

At 9.1 hours, the instrument measures. At 40 hours, a system just past the top rung, the interval already spans more than an order of magnitude. At 160 hours, the "measurement" is any number at all. Extrapolating from a point in the second or third row is extrapolating from noise. That is the position of the public series' leading value since May 2026.

Whether the trend continues, bends or accelerates is open `[CONTESTED]`:
- **Bends.** METR's own work found performance lower on "messier", less structured tasks.
- **Accelerates.** Step 10 shows why automated research could speed the trend up.
- **Unknown.** Neither can be read off a frozen series.

## 5.1 Update triggers

The table below is this chapter's proposal, not a measured result. Each row is an observation with a threshold and a date, fixed in advance, with the direction it would move a forecast and the definition family it bears on. Choosing and defending one's own set is exercise 4.

| # | Observation | Threshold and date | Moves toward | Family |
|---|---|---|---|---|
| T1 | A successor long-task instrument reports a public model's 50% horizon | ≥ 40 human-hours, with the 95% lower bound ≥ 16 h, by 31 December 2027 | shorter | autonomy |
| T2 | ARC-AGI-4, ARC Prize–verified, Standard harness, semi-private set | ≥ 50% within six months of launch | shorter | skill acquisition |
| T3 | A frontier developer documents a deployed model whose weights are updated from use | at least monthly, with no regression above 2 points on a published fixed suite, by end-2028 | shorter | cognitive breadth (memory), autonomy |
| T4 | An AGI declaration verified by a named independent panel under a published standard | any date | shorter | economic (contract) |
| T5 | The next researcher-survey wave (ESPAI or comparable) | HLMI 50% year earlier than 2040 | shorter (forecasts) | economic |
| T6 | A successor instrument's doubling time | longer than 8 months over two consecutive years (2027–2028) | longer | autonomy |
| T7 | ARC-AGI-4, verified, Standard harness | below 10% twelve months after launch | longer | skill acquisition |
| T8 | No deployment meeting T3's criteria | by end-2030 | longer | cognitive breadth, autonomy |
| T9 | Repeated-trial success on multi-day agent tasks (M8's honest metric) | flat for 18 months while single-trial success rises | longer | autonomy, economic |
| T10 | The next ESPAI or LEAP wave | central year later than the previous wave's | longer (forecasts) | economic |

Two properties make a row usable:
- **It names a verifier and a task set.** T2 and T7 specify the harness and the set because step 7 showed those move the score by tens of points.
- **It fixes a date.** A trigger without a date can be postponed indefinitely, which turns a forecast back into a wish (M17).

---

# Part 6 — Superintelligence (§6)

## 6.1 Definitions

ASI is defined downstream of AGI. Three definitions are in use:
- **Bostrom (2014):** any intellect that greatly exceeds the cognitive performance of humans in virtually all domains of interest.
- **Morris et al. (graded levels):** Level 5, a general system that outperforms 100% of humans. The same framework already lists narrow systems at Level 5, such as AlphaFold for protein structures and AlphaZero for board games.
- **Commercial usage:** Meta's "personal superintelligence", Microsoft's "humanist superintelligence" and Safe Superintelligence Inc.'s single product (§7). These name aspirations, not tests.

In United States executive-branch documents since EO 14434, "Super Intelligence" is simply the official name for everything the statute calls AI (§2). That usage carries none of the meanings above.

The only survey evidence is conditional. In AI Impacts' 2022 wave, respondents were asked to assume HLMI exists. Asked whether machine intelligence vastly better than humans at all professions would follow, the median respondent gave 10% within two years and 60% within thirty years.

## 6.2 What superintelligence would require beyond general intelligence

Three requirements recur. All three are `[SPECULATIVE]` as statements about general systems.

**A learning signal that does not stop at the human level.** Imitation of human-produced data converges toward what the data contains. Every narrow superhuman system in the Level 5 list exceeded humans through a signal that does not depend on human examples:
- a verifier or exact check: protein structures against measured ones, game outcomes;
- a simulator to generate unlimited experience;
- search against that check.

This is the §4.1 refresher's point, extended: verifiable domains scale, and the verifier binds. General superintelligence would need such signals across most domains, and most domains have no cheap verifier.

**Speed and copies.** The "powerful AI" definition already includes millions of instances at 10–100 times human speed. Whether that is affordable is a serving and compute question (M5, M12), not a capability question. It turns one system's ability into a workforce's.

**Recursive self-improvement.** If AI systems do a growing share of the research that produces better AI systems, progress feeds itself. Step 10 shows why the outcome depends on a parameter no one has measured.

```mermaid
flowchart LR
    C["Capability c"] --> S["Research speed-up s(c)"]
    S --> P["Rate of progress dc/dt"]
    P --> C
    K["Physical cap s_max:<br/>compute, energy, experiments"] -.->|limits| P
    A["Returns exponent α<br/>(unmeasured)"] -.->|shapes| S
```

## Step 10 — The recursive self-improvement loop

> `[SPECULATIVE]`

### Why

The board notices that qualified practitioners also teach the next cohort. If trainees who qualify make the next cohort qualify faster, the training pipeline feeds itself. The simpler model treats each cohort's progress as independent of the last: a constant rate of improvement. That model cannot express the question everyone is asking, which is whether the feedback speeds the pipeline up modestly, exponentially, or without bound. The step writes the feedback as one equation. It then shows that the three answers are three values of a single exponent. That exponent is what the field has not measured.

### Operation

Let $c$ be capability measured in units of research progress, with $c = 1$ today, and let human-only research add one unit per year. AI assistance multiplies the research rate by a speed-up $s(c)$ that grows with capability:

$$
\frac{dc}{dt} = s(c) = 1 + k\, c^{\alpha}, \qquad c(0) = 1
$$

The three regimes:
- $\alpha = 0$: constant speed-up, linear growth.
- $\alpha = 1$: exponential growth.
- $\alpha > 1$: finite-time blow-up. For $\alpha = 2$, the blow-up time is $T^{*} = \int_1^\infty \frac{dc}{1 + k c^2} = \frac{1}{\sqrt{k}}\Big(\frac{\pi}{2} - \arctan\sqrt{k}\Big)$.

A physical bound on research throughput (compute, energy, experiments) caps the rate:

$$
\frac{dc}{dt} = \min\big(s(c),\, s_{\max}\big)
$$

### Terms

- $c$: capability, in units where one unit is a year of human-only research progress; it starts at 1.
- $t$: time, in years.
- $dc/dt$: the rate of progress, in units per year.
- $s(c)$: the research speed-up, how many times faster research runs with AI assistance at capability $c$; $s = 1$ means no help.
- $k$: the size of today's AI contribution: at $c = 1$, $s = 1 + k$.
- $\alpha$: the returns exponent, how strongly more capable AI multiplies research further. It is the unmeasured parameter.
- finite-time blow-up: the solution becomes infinite at a finite time $T^{*}$. In reality, some bound the model omits takes over before then.
- $s_{\max}$: a cap on the research rate from physical inputs; compute is the usual candidate (M12).
- takeoff speed: informally, how long the passage from roughly human-level to far-superhuman takes. In this model it is set by $\alpha$, $k$ and $s_{\max}$.

### If removed

Without the equation, "recursive self-improvement" is one word covering three futures that differ by decades: a modest permanent speed-up, a steady exponential, and an explosion. Arguments between people holding different futures then look like disagreements about evidence. They are disagreements about $\alpha$ and $s_{\max}$, which current evidence does not pin down. The equation turns "will there be an intelligence explosion?" into "what are the returns to AI-driven research, and what caps them?" Those are questions with measurable inputs, even if they are not yet measured.

### Example

S, at the 9.1-hour horizon of step 9, speeds up its developer's research by 30%: $s(1) = 1.3$, so $k = 0.3$. The same starting point under four assumptions:

| Regime | $c$ at 1 year | 2 years | 3 years | 5 years |
|---|---|---|---|---|
| $\alpha = 0$ (constant 1.3×) | 2.30 | 3.60 | 4.90 | 7.50 |
| $\alpha = 1$ (exponential) | 2.52 | 4.56 | 7.32 | 16.09 |
| $\alpha = 2$ (blow-up) | 3.17 | blows up at $T^{*} = 1.953$ years | — | — |
| $\alpha = 2$, rate capped at $s_{\max} = 3$ | 3.09 | 6.09 | 9.09 | 15.09 |

The blow-up time, from the formula above with $k = 0.3$:

$$
T^{*} = \frac{1}{\sqrt{0.3}}\Big(\frac{\pi}{2} - \arctan\sqrt{0.3}\Big) = 1.826 \times (1.5708 - 0.5011) = 1.953 \text{ years}
$$

In year one the four rows differ only between 2.30 and 3.17: indistinguishable at the precision any current measurement offers. By year five they differ from linear to infinite. The cap turns the explosion back into a line. Which row describes reality is the substance of the takeoff debate. Its inputs, $\alpha$ and $s_{\max}$, are the parameters no one has measured.

## 6.3 Evidence on the loop's inputs

**Stated goals and claims by a developer.**
- **Goals.** In October 2025 OpenAI's chief executive set internal goals of an automated AI research intern by September 2026 and a true automated AI researcher by March 2028.
- **Claim.** In September 2026 the company wrote that, by its own measurements, the intern goal had been met. It defined the intern as a system that can carry out well-defined research tasks under human direction, including tasks that would take a skilled researcher a few days. It also said it does not yet know how to safely reach aligned, full recursive self-improvement. These are the developer's own measurements and claims.

**Independent evaluation.**
- **Pre-deployment.** METR's June 2026 evaluation of GPT-5.6 Sol, as reported, concluded that the model was not significantly beyond the state of the art on software and research tasks and did not enable fully automated AI research and development.
- **Productivity.** METR's 2025 randomised controlled trial gave 16 experienced open-source developers 246 real tasks on their own repositories, with early-2025 AI tools allowed or not. The developers took 19% longer with AI, while believing afterwards that it had made them about 20% faster. The result concerns one setting and one generation of tools. It is the strongest published evidence that a measured $s$ can sit below 1 while perceived $s$ sits above it.

**Whether current architectures are the path** `[CONTESTED]`:
- **Against.** 76% of the AAAI 2025 respondents judged scaling current approaches unlikely to reach AGI (§3.1). Google DeepMind's co-founder puts even odds on one or two new ideas still being needed.
- **For.** Google DeepMind's 2025 safety approach explicitly assumes that frontier capability continues to come from foundation models trained by gradient descent, and plans for AGI-level systems by 2030 on that basis.
- **Implication.** Superintelligence by any of §6.1's definitions sits on top of whichever answer is right. Neither answer is established.

---

# Part 7 — Who is organised around this (§7)

> **Refresher — from M13: the frontier labs and how they are owned.** In November 2026 five organisations train closed models at the frontier: OpenAI, Anthropic, Google DeepMind, Meta Superintelligence Labs (MSL) and SpaceXAI, the former xAI, now part of SpaceX. Their ownership differs:
> - OpenAI is a public benefit corporation (PBC) controlled by a nonprofit, with Microsoft holding about 27%.
> - Anthropic is a PBC whose board majority is elected by a trust.
> - Google DeepMind is a unit of Alphabet.
> - MSL is a unit of Meta.
>
> Their revenue comes from subscriptions, enterprise contracts and APIs, or from the parent's advertising and cloud businesses. Open-weight labs — mostly Chinese, including DeepSeek — publish their weights and trail the closed frontier by months.

Seven organisations have written general or superhuman intelligence into their stated purpose:

| Organisation | Stated purpose (its own words) | Term | Structure and money | What the commitment implies |
|---|---|---|---|---|
| OpenAI | "to ensure that artificial general intelligence … benefits all of humanity" (charter) | AGI, defined in the charter | PBC under a nonprofit; subscriptions, enterprise, API | Definition written into contracts and a charter trigger (§2); dated research-automation goals (§6.3); its president's "AGI era" launch framing |
| Google DeepMind | "Our mission is to build AI responsibly to benefit humanity" (about page) | AGI, in its safety approach ("Exceptional AGI") | Unit of Alphabet | Safety planning scoped to Level-4 AGI and dated "plausible by 2030" |
| Anthropic | An "AI safety and research company", committed to helping make the transition through transformative AI go well (company page) | "transformative AI"; its chief executive's "powerful AI" | PBC with a trust electing the board majority; API and subscriptions | Dated forecasts by its chief executive (§3.3); compute bought ahead of revenue (M12) |
| Meta Superintelligence Labs | "personal superintelligence for everyone" (Zuckerberg letter, 30 July 2025) | superintelligence | Unit of Meta; advertising revenue | Distribution through its own apps; mixed open and closed releases (M13) |
| Microsoft AI, MAI Superintelligence Team (November 2025) | "Humanist Superintelligence (HSI): incredibly advanced AI capabilities that always work for, in service of, people and humanity" | superintelligence | Inside Microsoft; non-exclusive OpenAI licence through 2032 | Brand positioned against rivals' framing; own models alongside licensed ones |
| Safe Superintelligence Inc. (founded June 2024) | "the world's first straight-shot SSI lab, with one goal and one product: a safe superintelligence" | superintelligence | Private; reported \$32 billion valuation (April 2025); chief executive Ilya Sutskever since July 2025 | No product, model or API released as of October 2026: the valuation prices the mission alone |
| DeepSeek | "Unravel the mystery of AGI with curiosity. Answer the essential question with long-termism." | AGI | Funded by the quantitative fund High-Flyer (2024 reporting); open-weight releases | Research-first positioning; no safety language in the mission statement |

SpaceXAI is not in the table because its mission wording was not verified for this chapter.

Four implications follow from reading these as strategic commitments rather than slogans.

1. **Each organisation's term is the one its business can claim to be approaching.**
   - Meta sells to individuals through its own apps, and chose "personal".
   - Microsoft sells to enterprises that must trust control, and chose "humanist".
   - OpenAI's charter definition is economic, and its contract was too.

   This is step 2's incentive gradient, seen from the organisations' side.
2. **Capital is raised against the mission.** SSI is the limiting case, a valuation with no product. The others raise or spend tens of billions against expected capability (M12).
3. **Hiring follows the mission.** Open research roles show where a lab is placing capital, which is M13's method.
4. **Safety posture is keyed to the mission's term.**
   - Google DeepMind's technical safety plan is scoped to "Exceptional AGI".
   - OpenAI's charter makes a safety commitment conditional on another project "coming close to building AGI".

   Commitments with definition-dependent triggers inherit every ambiguity of Part 1.

The critical academic treatment of this whole layer is a 2025 position paper by Blili-Hamelin and fifteen co-authors at the International Conference on Machine Learning (ICML). It argues that treating "AGI" as the field's north-star goal undermines good goal-setting. It names six traps:
- the illusion of consensus;
- supercharging bad science;
- presuming value-neutrality;
- a "goal lottery" that lets incentives rather than merit pick goals;
- "generality debt";
- normalised exclusion of affected communities.

It recommends specific, plural goals instead. The strongest reply, which the paper itself addresses, comes from the graded-levels approach: a shared ladder with stated thresholds gives the field the specificity the critique asks for, without abandoning the goal.

Mission statements are also fundraising documents. The procedure of this chapter applies to them as to any claim. Name the standard. Ask what test it implies. Ask what evidence of progress the organisation publishes, and whether that evidence is a forecast or a measurement.

---

## Common misconceptions

**"AGI is a threshold a system has either crossed or not."** It is a threshold only relative to a stated standard and marking scheme. One system routinely passes some standards and fails others in the same week. The worked case is S passing two of six schemes (step 1); the real one is §1.2.

**"A near-perfect ARC-AGI-3 score means AGI has arrived."** The near-perfect verified scores are under the Provider Adapter harness, which supplies the in-episode memory the test probes. Several sit on per-game tables headed "Public Demo". The organisers state that saturation is not a claim of AGI and are releasing a successor. Under the Standard harness, verified scores were 49.8–79.3% (step 7).

**"Researchers expect AGI by 2042."** The researcher survey asks about HLMI, defined as every task, physical ones included, done better and more cheaply than by human workers. The 2042 figure is the 50% point of an average of individual fitted curves. The same pooled curve has a 10% point of 2027. Asked a logically nested question, the same population answers 2098, and answers move with question framing (§3.1, step 3).

**"Lab leaders know best because they are closest" / "Lab leaders are only hyping."** The gap between leaders and surveys has at least four causes that push the same way: selection on belief, definition drift, incentive and private information. A stated date cannot separate them (step 4).

**"A 16-hour task horizon means the system works unsupervised for 16 hours."** The horizon is the human completion time of tasks the system succeeds on half the time. It says nothing about how long the system runs. Above 16 hours the current instrument cannot resolve it, and the treatment of cheating attempts can move it by more than an order of magnitude (step 5, §5, step 9).

**"Product memory means the model now learns from use."** Product memory stores text and places it back into the context. The weights do not change. Training the weights on new experience damages old skills unless constrained, and no frontier developer has published a deployed system that updates its weights continuously from use (step 6).

**"Hallucination will disappear as models get smarter."** Under scoring that gives nothing for abstaining, guessing is the optimal policy at every capability level. What changes the behaviour is the scoring rule (step 8).

**"Executive Order 14434 declared that superintelligence exists."** It directs executive-branch agencies to use "Super Intelligence" in place of "AI" in non-statutory documents. It defines the term as the existing statutory category of AI and sets no capability threshold (§2).

**"The Microsoft–OpenAI contract still turns on whether AGI is declared."** The April 2026 amendment made OpenAI's revenue-share payments to Microsoft "independent of OpenAI's technology progress", capped and ending in 2030. The clause's financial stake went to zero (step 2).

**"AI regulation is triggered by AGI."** Rules on developers key on training compute and named capabilities: the EU's $10^{25}$ FLOP presumption and frameworks' capability thresholds. In enacted United States law the term appears in a defence planning mandate (§2).

**"Recursive self-improvement means an intelligence explosion."** The same feedback produces linear, exponential or explosive growth depending on one unmeasured returns exponent and on physical caps. The regimes are indistinguishable in the first year (step 10).

---

## Summary

1. "AGI" names at least five families of standard — cognitive breadth, economic substitution, skill-acquisition efficiency, autonomous long-horizon work, and graded levels — which measure different properties and can rank the same systems differently.
2. A standard becomes a verdict only after operationalisation: tasks, scoring, and a pass mark. Choices such as compensatory versus conjunctive marking, or counting tasks versus wages, decide verdicts as much as the standard does.
3. Contracts, charters, statutes and valuations have been written against the word. Whoever holds a system prefers the most lenient standard it passes. The Microsoft–OpenAI clause moved from a self-declared trigger, to a panel, to payments decoupled from technology progress, which set the stake of the definition to zero.
4. In the United States, enacted law references AGI only in a defence planning mandate. Executive Order 14434 renames AI as "Super Intelligence" without any capability threshold. EU rules on developers key on training compute.
5. The AI Impacts researcher survey's pooled HLMI 50% year moved from 2061 (2016) to 2059 (2022), 2047 (2023) and 2042 (2024), with its 10% year at 2027. The logically nested full-automation question gives 2098, and framing moves answers by decades.
6. Survey headlines depend on the pooling rule. Averaging fitted curves gives a different middle year from the median or the mean of stated years, and the pooled 10% point is set by the most confident respondents.
7. A strict-economic expert panel (LEAP, 2026) gives 2050. Its superforecasters give 2047. An open platform (Metaculus) gives about 2030. Lab leaders cluster from the end of 2026 to about 2030, at or a little after the researcher survey's 10% year.
8. The leader–survey gap combines selection on belief, definition drift, incentive and private information, which a stated date cannot separate.
9. The 50% task horizon is a logistic fit of success against log human-time. The public frontier passed 16 hours in 2026, where the leading instrument stopped resolving and then stopped publishing.
10. Systems do not keep learning after training because shared weights updated on new data damage old skills. Every remedy trades learning for retention, and deployed "memory" is text in the context.
11. On ARC-AGI-3, the harness alone moves verified scores by 18–48 points for the same model. Whether in-episode skill acquisition has been achieved depends on whether the standard is about the model or the deployed system, and is contested.
12. Binary grading makes guessing optimal at every capability level. Calibration is partly a property of scoring.
13. Update triggers must name an instrument, a verifier, a task set, a threshold and a date in advance, or every result can be absorbed by any prior view.
14. Superintelligence requires, beyond general intelligence, a learning signal that does not stop at the human level, together with cheap verifiers across most domains. Its takeoff speed depends on an unmeasured returns exponent, which is why almost all of it is speculative.
15. Organisations that name AGI or superintelligence as their mission choose the term their business can claim to approach, raise capital against it, hire toward it, and key safety commitments to it. Mission statements are also fundraising documents.

---

## Reading

1. Hendrycks, Song, Szegedy and 30 others, *A Definition of AGI*, October 2025 (v3 December 2025). https://arxiv.org/abs/2510.18212
   Extract: the ten-domain battery, the equal-weight score, and the zero on long-term memory storage. About 40 pages; read the definition, Table 1 and the discussion. Needed before exercise 1.
2. Morris, Sohl-Dickstein, Fiedel and others, *Levels of AGI for Operationalizing Progress on the Path to AGI*, November 2023. https://arxiv.org/abs/2311.02462
   Extract: the performance × generality matrix, the autonomy levels, and the six principles for a definition. About 20 pages. Needed before exercise 1.
3. Chollet, *On the Measure of Intelligence*, November 2019. https://arxiv.org/abs/1911.01547
   Extract: Part I's two visions of intelligence and §II.2.1's skill-acquisition-efficiency definition. Skip the formalism on first read. 64 pages; read about 15.
4. AI Impacts (Grace and others), *Expert Survey on Progress in AI*, 2024 wave, published September 2026. https://aiimpacts.org/wp-content/uploads/2026/09/ESPAI2024.pdf
   Also Grace and others, *Thousands of AI Authors on the Future of AI* (2023 wave). https://arxiv.org/abs/2401.02843
   Extract: the definitions, the pooling method, the framing effects, and the wave-to-wave table. About 30 pages each; read the methods and the timing results.
5. Forecasting Research Institute, *LEAP Wave 8: Timelines*, May 2026. https://leap.forecastingresearch.org/reports/wave8
   Extract: the strict definition and the expert, superforecaster and public split. Short.
6. Kwa, West and others (METR), *Measuring AI Ability to Complete Long Tasks*, March 2025. https://arxiv.org/abs/2503.14499
   Also METR, *Task-Completion Time Horizons of Frontier AI Models* (updates log). https://metr.org/time-horizons/
   Extract: the fitting method, the messiness analysis and the stated limits. About 40 pages; read Sections 1–4 and 7. Needed before exercise 3.
7. ARC Prize Foundation, *ARC-AGI-3: A New Challenge for Frontier Agentic Intelligence*, April 2026. https://arcprize.org/media/ARC_AGI_3_Technical_Report.pdf
   Also the results pages. https://arcprize.org/results
   Extract: the set sizes, the human baseline, the scoring rule and the harness definitions. About 30 pages.
8. OpenAI, *Charter*. https://openai.com/charter/
   Also OpenAI, *The next phase of the Microsoft OpenAI partnership*, 27 April 2026. https://openai.com/index/next-phase-of-microsoft-partnership/
   Extract: the definition, the assist clause and the decoupling sentence. Short. Needed before exercise 2.
9. Amodei, *Machines of Loving Grace*, October 2024. https://www.darioamodei.com/essay/machines-of-loving-grace
   Extract: the "powerful AI" definition only; read as a specimen of a definition written by a lab leader. Read the definition section, about 2 pages.
10. Blili-Hamelin, Graziul and others, *Position: Stop Treating 'AGI' as the North-Star Goal of AI Research*, ICML 2025. https://proceedings.mlr.press/v267/blili-hamelin25a.html
    Extract: the six traps and the concluding rebuttal section. About 25 pages.
11. Kalai, Nachum, Vempala and Zhang, *Why Language Models Hallucinate*, September 2025. https://arxiv.org/abs/2509.04664
    Extract: the binary-grading argument and the proposed confidence-threshold scoring. Read Sections 1 and 4.
12. Shah, Irpan, Turner and others (Google DeepMind), *An Approach to Technical AGI Safety and Security*, April 2025. https://arxiv.org/abs/2504.01849
    Extract: the background assumptions (Exceptional AGI, plausible by 2030, continuity of the current paradigm). Extended abstract only, about 10 pages.

---

## Objectives coverage

| Objective | Where discharged |
|---|---|
| 1. Four or more definitions, who uses each, different answers | §1.1, step 1, §1.2 |
| 2. Why the dispute is not pedantic | §2, step 2, §7 |
| 3. Researcher-survey evidence: level, movement, spread | §3.1, step 3 |
| 4. Lab leaders versus survey medians, and why | §3.2, §3.3, step 4 |
| 5. Unclosed gaps in mechanism terms | §4.2, steps 6–8, §4.3 |
| 6. Update evidence with thresholds | step 5, §5, step 9, §5.1 |
| 7. What superintelligence requires; why speculative | §6.1, §6.2, step 10, §6.3 |
| 8. Organisations with the mission and what it implies | §7, step 2 |

---

## Sources and numbers

Numbers are listed in the order they appear. "Vendor" marks a claim by the party that benefits; "as reported" marks a primary document read through secondary coverage.

- **CHC-based AGI scores.** GPT-4 27%, GPT-5 57%; long-term memory storage 0 for both. Hendrycks et al., arXiv 2510.18212 (v3, 3 December 2025), Table 1; scored by the authors; one abstract version prints 58%.
- **OpenAI charter definition and assist clause.** openai.com/charter, unchanged since 2018.
- **Levels of AGI.** Percentile thresholds, autonomy levels, and the 2023 placement of language models at Level 1. Morris et al., arXiv 2311.02462.
- **Exceptional AGI.** At least the 99th percentile of skilled adults on a wide range of non-physical tasks; "plausible by 2030". Shah et al., arXiv 2504.01849 (April 2025).
- **"Powerful AI".** Amodei, *Machines of Loving Grace* (October 2024); restated in *The Adolescence of Technology* (January 2026).
- **ARC-AGI-3.**
  - Launch scores, set sizes (25 / 55 / 55) and human baseline: ARC-AGI-3 technical report (22 April 2026).
  - Verified results: ARC Prize results pages for Claude Opus 5 (24 July 2026), GPT-6 Astra (3 September 2026), Gemini 4 Argon (13 October 2026) and Claude Fable 5.2 (9 November 2026). Task-set labels as shown on each page; several are unreconciled between summary text and per-game tables.
  - "Not making this claim" and ARC-AGI-4 in the first quarter of 2027: Chollet, 3 September 2026.
- **GPT-6 Astra launch.** Brockman's statements and the Preparedness "Critical" cyber classification: Axios, Fortune and others, 3 September 2026.
  - No formal declaration on the launch page, documentation or system card: as reported.
  - Huang's "AGI has arrived": Fox Business, September 2026.
- **Microsoft–OpenAI.**
  - Expert panel: Microsoft and OpenAI, 28 October 2025.
  - "Unchanged" statement: 27 February 2026, as quoted by Willison.
  - Non-exclusive licence through 2032; revenue share "independent of OpenAI's technology progress", capped, through 2030: OpenAI and Microsoft, 27 April 2026.
  - \$100 billion profit definition: The Information, December 2024, as reported.
- **NDAA FY2026 §1535.** Enacted 18 December 2025; text via AGORA (Emerging Technology Observatory). S.2604 (introduced 31 July 2025) definition: govinfo.gov. The Ban Artificial Superintelligence Act (September 2026): introduced only, as reported.
- **EO 14434.** Signed 29 September 2026; Federal Register document 2026-20321 (2 October 2026); whitehouse.gov text.
- **EU compute presumption.** $10^{25}$ FLOP: EU AI Act, via M15.
- **SSI.**
  - Self-description: company website, quoted by Fortune (18 February 2025).
  - \$32 billion valuation: reported April 2025.
  - No product as of October 2026; Sutskever chief executive since July 2025: as reported.
- **AI Impacts surveys.**
  - 2024 wave: fielded 9–24 December 2024; n = 1,580; 10% response rate; HLMI 50% 2042, 10% 2027; FAOL 50% 2098; extinction or disempowerment median 10%. AI Impacts, ESPAI 2024 report (September 2026).
  - Earlier waves: 2023 (n = 2,778; HLMI 2047; FAOL 2115/2116), 2022 (n = 738; fielded June–August 2022; HLMI 2059), 2016 (n = 352; HLMI 2061). Restated values as given in the 2024 report's table.
  - Superintelligence conditional on HLMI, 10% within two years and 60% within thirty: 2022 wave, AI Impacts.
- **AAAI 2025 Presidential Panel.** 76% of 475 respondents said scaling current approaches was unlikely or very unlikely to yield AGI. AAAI report (March 2025), as reported.
- **LEAP Wave 8.** Surveyed 20 April – 11 May 2026; 205 experts, 52 superforecasters, 601 public; medians and quantiles as tabled. Forecasting Research Institute.
- **Metaculus.** Question 5121 (general AI): about November 2030, middle half March 2028 – October 2036, about 1,900 forecasters. Question 3479 (weakly general): about September 2027. Read from the platform listing in November 2026; these move continually.
- **Lab-leader statements.**
  - Altman: TIME, late August 2026, as reported by Forbes and others.
  - Brockman: 3 September 2026.
  - Amodei: January 2026 essay; February 2026 podcast figures as reported.
  - Hassabis: January–April 2026 interviews, as reported. His change of role in August 2026 is per M13.
- **METR horizons.**
  - Roughly seven-month doubling 2019–2024: Kwa, West et al., arXiv 2503.14499.
  - 130.8-day doubling since 2023 (Time Horizon 1.1, 29 January 2026).
  - Claude Mythos Preview (early): at least 16 h (8.5–55 h), added 8 May 2026.
  - "Above 16 hrs unreliable" and "no longer actively updated" (8 September 2026): metr.org/time-horizons.
  - Five of 228 tasks above 16 h: as reported.
- **GPT-5.6 Sol horizon under three cheating treatments.** 11.3 h (5–40), about 71 h (13–11,400), more than 270 h; "not significantly beyond the state of the art"; no fully automated R&D. METR pre-deployment summary, 26 June 2026, as reported.
- **ARC-AGI-2.** 2025 competition winner 24% under compute limits: ARC Prize 2025 technical report. Verified 95.0% for GPT-6 Astra and 93.8% for Fable 5.2: ARC Prize results table.
- **o3 preview on ARC-AGI-1.** 75.7% at \$26 per task, 87.5% at \$4,560 per task: via M6.
- **Hallucination and binary grading.** Kalai, Nachum, Vempala and Zhang, arXiv 2509.04664 (4 September 2025).
- **OpenAI research-automation goals.** Intern by September 2026 and researcher by March 2028: livestream of 28 October 2025. Claim of meeting the intern goal: OpenAI, September 2026. Vendor.
- **METR developer RCT.** 16 developers, 246 tasks, 19% longer, perceived 20% faster: METR, July 2025; early-2025 tools.
- **Mission statements.**
  - Google DeepMind: about page.
  - Anthropic: company page.
  - Meta: Zuckerberg letter, 30 July 2025.
  - Microsoft AI: Suleyman blog, 6 November 2025, as quoted.
  - DeepSeek: Hugging Face organisation card.
  - DeepSeek's funding by High-Flyer: ChinaTalk interview reporting, 2024.
- **Blili-Hamelin et al.** ICML 2025, PMLR 267:81090–81117.
- **System S.** All of S's numbers are declared, not measured. They belong to the running example only.

---

## Next chapter

M17 turns these definitions, gaps and triggers into dated, falsifiable forecasts at one, five and ten years, with an indicator dashboard revisited quarterly.
