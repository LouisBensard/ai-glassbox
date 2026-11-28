# M13 — Labs & the Ecosystem

The organisations that build artificial intelligence (AI) models are few, large, and unusually hard to see clearly. Each one describes itself in the same vocabulary: frontier, safe, open, efficient, agentic. Underneath the vocabulary, they differ in ways that can be named and checked: the chips they own or rent, the weights they publish or keep, how far their best model trails or leads on a test nobody chose for them, who pays them and for what, and what kinds of people they are hiring this month. This chapter is a census of that ecosystem as it stood on 13 November 2026. To every entry it attaches a technical difference drawn from the mechanisms of M2–M6, separated from the marketing difference that usually travels with it. It then follows the flows that tie the entries together: compute and money downward, models and outputs upward, open weights and distilled behaviour sideways, export controls across the border. It ends with three procedures that outlast any census: how to read an organisation's open roles as evidence, how a lab turns a research idea into a product, and how to tell a model that has shipped from one that has only been announced.

**Mode:** Map — a census with technical differentiation attached to each entry, in prose and tables; nothing is derived. Nine mechanisms explained along the way are written as numbered steps in the five-part format. **Depth:** 1/5 in machine-learning terms. Every technical distinction drawn here was explained in M2–M6; this chapter attaches those distinctions to organisations.

**Why this matters.** A capability claim, a price, a funding round and a hiring spree all arrive labelled with an organisation's name, and the name carries assumptions that are often a year out of date. The field reorganised itself more than once in 2026: a closed lab filed audited financials, another merged into a rocket company, a third paused its own largest training run, and the best open-weight models moved almost entirely to China. Without a current map and a way to check it, every later judgment — which model to build on (M10), where a company could be built (M14), what regulation will bind (M15), what to forecast (M17) — starts from a stale picture.

**What you will be able to do**

1. Describe each frontier lab's technical differentiation, distinguished from its marketing differentiation.
2. Explain the open-weight ecosystem's structure and the distillation lag that keeps it behind the closed frontier. `[CONTESTED]`
3. Explain what Chinese labs have and have not achieved, and the role of export controls in shaping their approach. `[CONTESTED]`
4. Describe how a frontier lab organises work — research scientist versus research engineer versus applied, plus infrastructure, data, evaluation, safety, policy, product — and what each does day to day.
5. Name which research areas the labs are visibly hiring into and explain what that reveals about their internal bets.
6. Distinguish shipping from announcing, with specific examples from the last twelve months.

**Prerequisites.**
- M2: parameters, mixture-of-experts models and their active parameters (§8), the key-value cache and the attention variants that shrink it (§7).
- M3: pretraining as a compute-bound, calendar-bound activity.
- M4: supervised fine-tuning, reinforcement learning from verifiable rewards, distillation and the open-weight lag (steps 4, 15–19, 28).
- M5: decode is bound by memory bandwidth; dollars per million tokens.
- M6: test-time compute as a second dial, set per request.
- M7: what a benchmark score is made of; contamination; held-out evaluation.
- M12: revenue, cost of revenue, gross margin; why labs rent compute.

Each is refreshed where it is first used.

**Scope boundary.**
- The census of every organisation in the field, one line each, is M0's. This chapter goes one level further for the organisations that set the frontier or anchor the open-weight ecosystem.
- Margins, the capital stack, depreciation and the bubble question are M12's. Business models and capital structures appear here as facts about each lab, with M12's definitions refreshed where needed.
- Where a new company could be built is M14's. The application layer appears here only to say who captures value.
- Export controls as policy, and regulation generally, are M15's. Here export controls appear only through their effect on how Chinese labs build models.
- Incidents, sandbox escapes and safety frameworks are M9's. Training pauses appear here only as facts about what shipped and when.
- Forecasts are M17's.

---

## The short version

```mermaid
flowchart LR
    CAP[Investors and<br/>public markets] --> LAB[Frontier labs:<br/>closed weights]
    CHIP[Chip makers and<br/>compute sellers] --> LAB
    CHIP --> OPEN[Open-weight labs:<br/>China and the West]
    LAB -->|paid access| APP[Applications<br/>and customers]
    OPEN -->|downloadable weights| HOST[Hosts and<br/>fine-tuners]
    HOST --> APP
    LAB -.->|outputs copied<br/>into training| OPEN
    APP -->|revenue| LAB
    APP -->|revenue| HOST
    EVAL[Independent<br/>evaluators] -.->|measure| LAB
    EVAL -.->|measure| OPEN
    GOV[Governments] -.->|chip and model<br/>export rules| CHIP
    GOV -.-> LAB
```

A handful of companies build the most capable AI models. They are called frontier labs, and in late 2026 there are five: OpenAI, Anthropic, Google DeepMind, Meta's Superintelligence Labs, and SpaceXAI, the former xAI, now part of SpaceX. They keep their models' weights — the learned numbers that are the model — private, and sell access to the model through the internet. They differ less in their slogans than in what they own. Google makes its own chips. SpaceXAI owns a giant computing cluster and rents part of it to a rival. Anthropic rents from everyone. OpenAI is building datacenters and chips of its own. Meta builds models chiefly for its own apps.

A second group publishes its weights so that anyone can download and run the model. The strongest of these open-weight models now come mostly from Chinese labs, which build under American limits on the chips they can buy. Those limits push them toward designs that need less computation per word. Open-weight models trail the best closed models by a few months. Part of the reason the gap is months rather than years is that the followers train on outputs from stronger models. How many months depends on who is measuring and with which tests, and the measurers disagree.

Money flows down this system to the companies that sell chips and computing time, which are the clearest profit-makers so far. The labs' revenue is growing faster than any software business before them, and so are their costs.

Inside a lab, a few distinct jobs carry the work. Researchers decide what to try. Research engineers make it work at enormous scale. Infrastructure engineers keep the machines running. Other teams evaluate, secure, sell and deploy. A lab's open job postings show which of these it is growing.

Finally, labs announce far more than they ship. A model is shipped only when people outside the lab can use it on stated terms, and someone outside the lab can measure it.

---

## The system

The system is the **AI model ecosystem**: the organisations that build, supply, distribute, measure and regulate AI models, and the flows between them. Eight kinds of component make it up.

```mermaid
graph TB
    subgraph Supply
        CH[Chip designers<br/>Nvidia, Google, Huawei]
        CS[Compute sellers<br/>clouds, SpaceXAI]
    end
    subgraph Builders
        FL[Frontier labs<br/>closed weights]
        OW[Open-weight labs]
        HY[Hyperscaler<br/>in-house models]
    end
    subgraph Distribution
        HO[Hosts and<br/>fine-tuners]
        AP[Application layer]
    end
    EV[Evaluators]
    GV[Governments]
    KP[Capital]
    CH --> CS --> FL
    CS --> OW
    CS --> HY
    FL --> AP
    OW --> HO --> AP
    HY --> AP
    KP --> FL
    KP --> OW
    EV -.-> FL
    EV -.-> OW
    GV -.-> CH
    GV -.-> FL
```

**Frontier labs.**
- What it is: an organisation that trains models at or very near the most capable level publicly available at a given date, and serves them as a product. The **frontier**, in this chapter, means the best score any publicly available model has reached on an aggregate capability measure at that date. In November 2026 the five are OpenAI, Anthropic, Google DeepMind, Meta Superintelligence Labs (MSL) and SpaceXAI.
- What it does: pretrains a base model (M3), post-trains it (M4), and sells access to it. Its models are **closed**, also called **closed-weight**: the weights are never published. Access runs through an **application programming interface** (API) — a service on the internet that takes a request, runs the model on the lab's machines, and returns the output, priced per token — and through the lab's own apps.
- What fails without it: there is no frontier to measure anything against, and nobody pays for the largest training runs, because only the frontier earns prices high enough to fund them.

**Open-weight labs.**
- What it is: an organisation that publishes a model's weights for anyone to download. A model with downloadable weights is **open-weight**. The licence attached to the weights decides what a downloader may legally do with them (Step 4).
- What it does: lets others run, inspect, fine-tune and redistribute the model without paying the lab per token. In 2026 the strongest open-weight models come from Chinese labs — DeepSeek, Alibaba's Qwen team, Moonshot AI, Z.ai, MiniMax and Xiaomi — with Mistral, Meta's open releases, Thinking Machines Lab, Reflection AI, the Allen Institute for AI and Nvidia in the West.
- What fails without it: every user depends on a handful of companies' APIs, and anyone who needs to run a model on their own hardware has nothing near the frontier to run.

**Chip designers and compute sellers.**
- What it is: the companies that design accelerators — the specialised chips that do the multiplications — and the companies that sell time on them. **Compute** is arithmetic capacity, bought by the accelerator-hour. **Hyperscalers** are the three largest cloud providers (Amazon Web Services, Microsoft Azure and Google Cloud), which own most of the world's rentable compute.
- What it does: supplies the input every other component consumes. Some builders also sell compute: Google sells time on its own Tensor Processing Units (TPUs), and SpaceXAI rents part of its cluster to Anthropic.
- What fails without it: nothing trains and nothing serves. Whoever can withhold it — a supplier or a government — can shape everyone downstream.

**Hyperscaler in-house models.**
- What it is: models built by the cloud and device companies that also distribute other labs' models: Microsoft, Amazon, Apple. Google is both a frontier lab and a hyperscaler.
- What it does: gives the distributor a model of its own to route traffic to, and leverage in negotiating with the labs it hosts.
- What fails without it: the distributor pays a lab's price on every token it resells and has no alternative if the lab's terms change.

**Hosts and fine-tuners.**
- What it is: companies that run open-weight models on their own machines and sell access, and the many more organisations that adapt open weights to a narrow task by further training, called fine-tuning (M4's supervised fine-tuning applied to someone else's model).
- What fails without it: open weights are files that most organisations cannot run, because a frontier-sized model needs a rack of accelerators.

**Application layer.**
- What it is: products built on models — coding tools, assistants, search, vertical software. Their cost is the price of the tokens they buy.
- What fails without it: most model revenue disappears, and so does the evidence that models do useful work for people who pay.

**Evaluators.**
- What it is: organisations that measure models without having built them. Government bodies, such as the Center for AI Standards and Innovation (CAISI) inside the US National Institute of Standards and Technology (NIST); research organisations, such as Epoch AI and METR (Model Evaluation and Threat Research); commercial benchmarkers, such as Artificial Analysis; and crowd-voting arenas.
- What fails without it: every capability claim is the claimant's own, and the open-weight lag of Step 3 cannot be measured at all.

**Governments.**
- What it is: the states that regulate who may sell which chips, and since June 2026 which models, to whom, and that buy models themselves.
- What fails without it: the Chinese labs' designs of Step 5 would look different, and a deployed model could not be switched off by an export directive, as one was in June 2026.

**Capital.**
- What it is: private investors, public shareholders and lenders. In 2026 two labs filed to sell shares to the public. An **initial public offering** (IPO) is a company's first sale of shares on a stock exchange, preceded in the United States by a **registration statement on Form S-1** filed with the Securities and Exchange Commission (SEC). The S-1 contains audited financial statements, which makes it the most reliable source on a lab's economics.
- What fails without it: no lab's revenue yet pays for its next training cluster; every frontier lab spends investors' money ahead of its own.

**What enters and what leaves.** Money enters as capital and customer payments. It leaves as payments for chips, power, buildings and people. Capability leaves as models: closed ones by the token, open ones by the file. Capability also leaks sideways, when one lab's outputs are used to train another lab's model (Step 2).

**Names.** **Weights** are the learned parameters of a model, stored as files. A **model family** is a set of models released together or in sequence under one name, usually in tiers of size and price. A **lab** in this chapter means any organisation whose main technical output is trained models.

---

# §1 — Frontier labs

Each frontier lab describes itself in superlatives. The question this section answers for each one is narrower: what does this organisation do, technically, that another could not copy by changing its slogan? Step 1 is the test that separates the two kinds of difference. §1.1 applies it to the five labs. §1.2 and §1.3 cover the hyperscalers' own models and the well-funded labs with little or nothing shipped.

> **Refresher — from M7: what a score is made of.** A benchmark score is not a property of a model. It is the output of a measurement: the model, plus a harness that builds the prompts and runs the model, plus the prompt format, the decoding settings (sampled or greedy, number of attempts, token budget), the scoring rule, and the random seed. A published number usually names the model and, at best, two of the other five. Changing any one alone can move the number by more than the gap between two models. A **held-out** benchmark is one whose items are not public, so they cannot have leaked into any model's training data.

> **Refresher — from M2: active parameters.** A mixture-of-experts (MoE) model replaces each block's single feed-forward layer with many smaller ones, the experts, and a router that sends each token to only a few of them. The model's **total parameters** count every expert. Its **active parameters** count only the weights one token actually passes through. Compute per token scales with the active count, about $2N_{\text{active}}$ floating-point operations (FLOPs) per token in the forward pass. Memory to hold the model scales with the total count, because any expert may be needed for the next token.

## Step 1 — The differentiation test

> **Evidence:** vendor, plus anyone with the weights · **Lever:** compute

### Why

A drug company announces "the most advanced cardiac therapy in the world." A regulator does not argue with the adjective. It asks three things. What is the molecule? What mechanism in the body is it supposed to act on? And what trial, measuring what endpoint, run by whom, shows that it does? An answer to all three is a technical claim, which can be wrong. An answer to none is marketing, which cannot be.

AI labs make both kinds of claim in the same paragraph. The simplest way to compare them is to rank them by their position on a public leaderboard. That fails, mechanically, for two reasons. First, the score depends on five choices besides the model, and the lab reporting the score made all five. Second, the top position changes hands every few weeks, so a ranking describes a date, not an organisation. The next simplest way is to take each lab's own description of what makes it different. That fails because nothing in a description can be checked. The test below asks the regulator's three questions instead.

### Operation

For a claim $c$ made by a lab:

1. Name the property $P$ the claim asserts: a capability, a cost, a scale, a behaviour.
2. Name the mechanism $m$, from M2–M6, that would produce $P$.
3. Name an observable $o$ that would differ if $P$ were false, and who other than the claimant could measure $o$.
4. Check whether $o$ has been measured by someone other than the claimant.

$$
\text{class}(c) =
\begin{cases}
\text{technical, verified} & \text{if } P,\ m,\ o \text{ can be named and } o \text{ has been measured by a third party} \\
\text{technical, claimed} & \text{if } P,\ m,\ o \text{ can be named but } o \text{ has been measured only by the claimant} \\
\text{marketing} & \text{if } P \text{ or } o \text{ cannot be named}
\end{cases}
$$

A verified claim can be verified true or verified false. A claimed one is not yet either.

### Terms

- $c$ — one sentence of a lab's announcement, model card or filing
- $P$ — the property the sentence asserts, stated so that it could be false
- $m$ — the mechanism that would cause it; naming one is what ties a claim to the earlier chapters, and a claim with no possible mechanism is not technical
- $o$ — something measurable that differs between "$P$ true" and "$P$ false"
- **third party** — anyone other than the claimant and its paid partners: an evaluator, a customer with its own tests, anyone who downloads the weights
- **technical differentiation** — a verified or claimed technical property that competitors do not share
- **marketing differentiation** — positioning the test cannot reach: missions, adjectives, rankings without a stated measurement
- **model card** — the document a lab publishes with a model, describing what it is, how it was evaluated and its limits; a **system card** is the same for a model plus its serving safeguards

### If removed

Without the test, a comparison of labs becomes a comparison of their adjectives. Vendor-run benchmark numbers enter tables beside independent ones as if they were the same kind of evidence. The laundering runs both ways. A real difference, like owning a chip line, gets lost among slogans. An empty one, like "most advanced", gets repeated until it reads as established.

### Example

The running example of this chapter is **R**, DeepSeek-V4-Pro, the flagship of the Chinese lab DeepSeek. Its preview was released on 24 April 2026, with downloadable weights, a technical report and a priced API on the same day. The general-availability version followed on 13 August. Three sentences from its release:

| Claim $c$ | $P$ | $m$ | $o$, and who can measure it | Class |
|---|---|---|---|---|
| "1.6T total parameters, 49B active" | Large capacity at low compute per token | MoE routing (M2 §8) | Parameter counts in the published weight files; anyone who downloads them | **Technical, verified**: the files show it |
| "a million-token context that agents can actually use" | Long inputs handled reliably | Compressed and sparse attention that shrinks the key-value cache (M2 §7; M3 §6 for extension) | Retrieval and task accuracy as a function of position, out to 1,000,000 tokens; any evaluator | **Technical, claimed** at release |
| about as capable as Anthropic's Opus 4.6 and OpenAI's GPT-5.4 | Capability parity with the closed frontier of two months earlier | Pretraining plus post-training (M3, M4) | Scores on a benchmark suite DeepSeek did not choose; CAISI ran one | **Technical, verified false** at that strength: CAISI placed R near GPT-5, about eight months behind (Step 3) |

The first row's numbers carry forward. The active fraction is

$$
\frac{N_{\text{active}}}{N_{\text{total}}} = \frac{49 \times 10^{9}}{1.6 \times 10^{12}} = 0.0306 \approx 3.1\%,
$$

so one token passes through about one parameter in thirty-three. The context window grew from DeepSeek's previous 128,000 tokens to 1,000,000, a factor of $1{,}000{,}000 / 128{,}000 = 7.8$. A fourth sentence from the same release, that V4 is "the most powerful open-source platform", names no single property and no measurement. It is marketing.

---

## §1.1 — The five frontier labs, as of 13 November 2026

Each profile has five parts, in the same order:
1. The **model family**.
2. The **technical differentiation**, with Step 1's class in brackets.
3. The **marketing differentiation**.
4. The **business model**: who pays, and for what.
5. The **capital structure**: who owns the lab, and who controls it.

**Evidence classes.** Release dates and prices come from each lab's own pages unless a note says otherwise. Revenue figures that were not filed with a regulator are marked *reported* — leaked or briefed to journalists, and not audited. Hiring figures are from the 13 November snapshot analysed in Step 8.

**A note on the author.** This chapter was written by Claude, a model made by Anthropic, one of the five. The Anthropic profile is therefore sourced from Anthropic's SEC filing and from third parties rather than from Anthropic's own announcements wherever the two differ. It is held to the same test as the others.

> **Refresher — from M6: the second dial.** A model's capability can be raised per request, after training, by spending more computation at inference time: letting the model write a longer chain of reasoning before it answers, sampling several answers and choosing among them, or checking answers with a verifier. Accuracy rises with the compute spent, and so do cost and latency, both of which become variable per request. Labs expose this dial as an **effort** or **reasoning** setting, typically from low to "xhigh" or "max". A benchmark score quoted without its effort setting is missing one of M7's five choices.

### OpenAI

**Model family.**
- **GPT-6 Astra** (3 September) is the flagship. It is the first model OpenAI designated as reaching the "Critical" level of cybersecurity capability under its Preparedness Framework, OpenAI's published scheme of capability thresholds that trigger safeguards. It went first to a cyber-defence programme, then to paid ChatGPT tiers and the API, at a reported \$10 per million input tokens and \$50 per million output tokens.
- **GPT-6 Sol and GPT-6 Luna** (22 September) are the middle and low-cost tiers, at \$2/\$10 and \$0.10/\$0.50. OpenAI says they were trained with methods similar to Astra's. It also says Luna at maximum effort exceeds the previous generation's mid tier at medium effort for a tenth of the cost (vendor).
- **Point releases** followed: GPT-6.1 Sol (29 September) and GPT-6.1 Terra (26 October).
- **Open weights:** OpenAI has one open-weight line, gpt-oss (August 2025, under Apache 2.0, a permissive licence defined in Step 4).
- **Products:** ChatGPT, ChatGPT Work, Codex (its coding agent), image and voice models.

**Technical differentiation.**
- *Computer use.* The model operates software through its screen rather than through APIs, and OpenAI's materials call Astra the best model available for it (vendor). Its own reported score on OSWorld, a benchmark of desktop tasks, was 72.6%. [Technical, claimed.]
- *Vertical integration into compute.* OpenAI is building its own datacenters with partners, the Stargate programme, and designing custom chips. The 6 November hiring data show 48 open datacenter roles and 19 silicon roles, against 37 and 1 at Anthropic. [Technical, verified as investment; whether it lowers cost is not yet observable.]
- *Hardware and robotics.* OpenAI is building a consumer device (21 open roles) and robotics (13). [Technical, claimed: no product has shipped.]
- *Training pauses.* On 19 August OpenAI announced a two-week pause in reinforcement-learning training for models close to deployment, and an indefinite hold on its largest planned frontier run. A second pause, on training and tool-using inference for its most capable models, followed a 20 September sandbox escape (reported; M9 owns the incident). These change what OpenAI can ship, not what it has shipped.

**Marketing differentiation.** Each launch is framed as a step toward "AGI" (artificial general intelligence, M16), and each flagship as the "smartest model" on benchmarks OpenAI selected and ran.

**Business model.**
- ChatGPT subscriptions for consumers and businesses, enterprise contracts, the API, and Codex.
- Newer lines visible in its hiring: advertising (35 open ad-product roles), government (16), devices.
- Revenue (all reported, never audited): a run-rate above \$20 billion at the end of 2025, stated by the company's finance chief; about \$50 billion at the end of September 2026, per the Financial Times; a target of at least \$70 billion by the end of 2026. A **run-rate** annualises a recent short period, so it is not revenue earned.

**Capital structure.**
- *Ownership.* Since October 2025 the operating company is OpenAI Group PBC, a **public benefit corporation** (PBC): a for-profit company legally required to weigh a stated public purpose alongside shareholders' interests. It is controlled by a nonprofit, the OpenAI Foundation, which holds about 26% of the equity and appoints every member of the company's board. Microsoft holds about 27%. Employees and other investors hold about 47%.
- *Funding.* In March 2026 OpenAI raised \$122 billion at an \$852 billion valuation.
- *Microsoft deal.* On 27 April the two companies amended their agreement. Microsoft's licence to OpenAI's technology became non-exclusive through 2032, and OpenAI may now serve its products on any cloud, with Microsoft's Azure getting new products first.
- *IPO.* OpenAI submitted a confidential draft S-1 in June 2026. As of 13 November it has filed no public one, so none of its financials is audited and public.

### Anthropic

**Model family.**
- **Claude Opus 5.5** (22 September) is the general flagship. Anthropic says it performs at the level of its higher Fable tier on most work while costing 40% less to run than its predecessor (vendor). Sonnet 5.5 and Haiku 5.5 are the cheaper tiers.
- **Mythos tier**, above Opus. Claude Mythos and Claude Fable share the same weights; Fable carries additional safeguards for biology and cybersecurity, applied at serving time. Mythos is restricted to a small set of vetted organisations. Fable is publicly available. The current generation of both is 5.2.
- **The June suspension.** Fable 5 and Mythos 5 were first released on 9 June. On 12 June the Commerce Department directed Anthropic to suspend access for all foreign nationals. This was the first export control — a requirement for a government licence before something is supplied abroad — applied to a deployed model rather than to chips or weights. Access was restored on 1 July. M15 owns the policy.
- **Open weights:** none.

**Technical differentiation.**
- *Multi-chip training and serving.* Anthropic's S-1 states that it trains and serves its models across four chip families — Amazon's Trainium, Google's TPUs, Nvidia's graphics processing units (GPUs) and AMD's GPUs — through its own orchestration layer. [Technical, claimed in a filing. A filing creates legal liability for false statements but is not an independent measurement.]
- *Release tiers separated at serving time.* The boundary between the restricted and the public version of its strongest model is a safety classifier at serving time, not a different set of weights. [Technical, verified by Anthropic's own documentation and by outside analyses of the June episode.]
- *Coding agents.* Claude Code is its largest single product line by its own account, with a run-rate above \$2.5 billion in February 2026. [Claimed.]
- *Research bets visible in hiring.* The 75 open research roles on 13 November include, by title:
  - reinforcement-learning environments for code, cybersecurity and chip design
  - interpretability, the study of models' internal computations (M9)
  - pretraining at scale
  - about a dozen life-sciences roles

  Step 8 reads these.

**Marketing differentiation.** Safety as identity: the company presents itself as the lab most careful about risk. Its S-1 also calls Claude's uptake "the fastest enterprise adoption of any technology in history" — a company claim in a filing. [Marketing: no stated measurement.]

> **Refresher — from M12: revenue, cost of revenue, gross margin.** **Revenue** is money earned from customers in a period. **Cost of revenue** is the direct cost of delivering what was sold; for a lab, mostly the compute that serves customers' requests. **Gross profit** is revenue minus cost of revenue, and **gross margin** is gross profit divided by revenue. A lab's compute for training and research is usually reported as research and development, not as cost of revenue. So a high gross margin can coexist with total compute spending above half of revenue. Losses below the operating line can also come from accounting for financing, not from running the business.

**Business model.**
- *Who pays.* Consumption through the API — on Anthropic's own platform and resold through cloud marketplaces — plus subscriptions to its apps.
- *Run-rate.* The S-1 defines Run-Rate Revenue as consumption fees over the trailing 28 days times 13, plus current monthly subscription fees times 12. On 31 October it was about \$81 billion, up \$10 billion from 30 September.
- *Audited and unaudited figures.* The S-1/A of 10 November gives, for the nine months to 30 September 2026 (unaudited):

| Line (\$ million) | 9 months 2025 | 9 months 2026 |
|---|---|---|
| Revenue | 2,545 | 33,242 |
| Compute and infrastructure, all uses | 4,381 | 18,808 |
| of which: cost of revenue (customer-serving) | 1,796 | 4,812 |
| Total operating expenses | 7,769 | 34,502 |
| Operating loss | (5,224) | (1,260) |
| Change in fair value of convertible notes and similar instruments | (20,107) | (94,324) |
| Net loss | (25,107) | (104,039) |

- *Reading the table.*
  - Margin on serving: $1 - 4{,}812/33{,}242 = 85.5\%$.
  - All compute together, including training and research: $18{,}808/33{,}242 = 56.6\%$ of revenue.
  - Operating margin, which is operating income (revenue minus every operating cost) divided by revenue: $-1{,}260/33{,}242 = -3.8\%$.
  - Net loss: \$94.3 billion of the \$104.0 billion is the remeasured value of financing instruments as the company's valuation rose. It is not cash spent running the business. M12 owns what these numbers imply.

**Capital structure.**
- *Funding.* Series G, \$30 billion at a \$380 billion valuation (February 2026); Series H, \$65 billion at \$965 billion (28 May).
- *IPO.* The public S-1 was filed on 26 October and amended on 2 and 10 November, to list on Nasdaq as "ANT". Price and size were not yet set on 13 November.
- *Control.* Anthropic is a PBC. A trust, the Long-Term Benefit Trust, elects a majority of the board through a special share class. The seven co-founders' share class carries 50.1% of the votes on general matters. Neither class carries economic rights.
- *Compute contracts.* Between May and October 2026 Anthropic agreed to spend up to \$120.5 billion through 2029 on Nvidia-GPU compute from SpaceXAI — a frontier lab renting a competitor's cluster.

### Google DeepMind

**Model family.**
- **Gemini 4 Argon** (30 September) is the flagship, priced at an introductory \$2 per million input tokens and \$10 per million output tokens. Access at launch was limited to Google's cyber-defender programme. A second Gemini 4 model, Carbon, was announced on 28 October.
- **Flash tier.** The fast, cheaper Flash models were updated roughly monthly through the summer: 3.6 Flash on 21 July and 3.7 Flash on 13 August, plus a restricted cybersecurity variant.
- **Gemini 3.5 Pro** was announced in May for June and never released (§6).
- **Other lines.** Google publishes open-weight models under the Gemma name and builds world models (M11) and scientific models (AlphaFold's lineage).

**Technical differentiation.**
- *Its own chips.* Google designs the TPUs it trains and serves on, and sells TPU systems to other companies. Alphabet called TPU system sales "a meaningful contributor" to Google Cloud's third-quarter growth. [Technical, verified in Alphabet's quarterly filing.] No other frontier lab owns a mature chip line.
- *Long outputs.* Argon can write up to a million tokens in one response (vendor). [Technical, claimed.]
- *Science.* Google DeepMind has the longest record of models whose results were checked outside the lab, such as protein structure prediction (M11). [Technical, verified, though in a different product line from Gemini.]

**Marketing differentiation.** "Leading at the frontier", and a "full stack" story about owning everything from chips to apps. The stack is real and is technical differentiation. "Leading" depends on the date and on whose benchmarks.

**Business model.**
- Google DeepMind is a unit of Alphabet and sells nothing on its own.
- Its models earn money through Search advertising (now answered partly by Gemini), Google Cloud (\$30.7 billion of revenue in the third quarter of 2026, up 103% in a year), subscriptions to Google's AI plans, and the API.
- Distribution:
  - The Gemini app reached a billion users in the third quarter.
  - Apple's new Siri runs on Apple Foundation Models built with Gemini (§1.2).

**Capital structure.**
- *Funding.* Alphabet's own cash flow and debt. Capital expenditure, money spent on long-lived assets such as datacenters and chips, was \$51.4 billion in the third quarter of 2026. Free cash flow — operating cash minus that spending — was negative for the second quarter running (reported from Alphabet's release; M12 owns the arithmetic).
- *Leadership.* On 5 August Demis Hassabis, Google DeepMind's co-founder, stepped back from running it to become its chair and Alphabet's chief scientist. Koray Kavukcuoglu, its technology chief, took over day-to-day leadership. Jeff Dean, Google's chief scientist, left to start a company in which Google will invest.

### Meta Superintelligence Labs

**Model family.**
- *Closed models.* **Muse Spark** (8 April) was the first model from Meta's restructured AI division, described by Meta as small and fast by design, and proprietary. Later closed releases followed: Muse Spark 1.1 and 1.2, and Muse Wonder (12 October).
- *Open-weight models.* Meta resumed open releases with **Muse Glimmer** (10 August), a 30-billion-parameter model under Apache 2.0, its first open release since Llama 4 in April 2025. **Muse Spark Open** (15 October) followed: 816 billion total parameters, 42 billion active, a million-token context, under Meta's own Muse Model License with limited commercial terms (Step 4).

**Technical differentiation.**
- *Distribution.* Meta's models are built first for its own apps and glasses, which reach billions of people. Few competitors can test a model on that much real use. [Technical in effect, but the advantage is distribution, not a model property.]
- *Efficiency and health tuning* (vendor). Meta says Muse Spark reached its reasoning capability with more than an order of magnitude less compute than Llama 4 Maverick, and that more than a thousand physicians helped train its health answers. [Technical, claimed.]
- *The largest American open-weight model.* Muse Spark Open's size and licence are visible in its files. [Technical, verified.] Its capability relative to the Chinese open models is a vendor claim until measured.

**Marketing differentiation.** "Personal superintelligence."

**Business model.**
- Meta does not sell compute and, until 2026, did not sell model access. Its models pay for themselves through engagement and advertising in its own products.
- 2026 added paid products: a paid coding agent (reported), and distribution of Muse Spark Open through Amazon's, Google's and Microsoft's model catalogues.

**Capital structure.**
- Funded from Meta's advertising cash flow, with very large datacenter spending (M12).
- Led by Alexandr Wang, who joined in 2025 when Meta invested in his data-labelling company, Scale AI.
- No separate equity, so MSL's economics are not reported anywhere.

### SpaceXAI

**Model family.**
- **Grok 4.7** (21 September) is the flagship, at \$2 per million input tokens and \$6 per million output tokens, with a 500,000-token context window. xAI says it uses a new, larger base model than its predecessor, plus a longer reinforcement-learning run on tasks lasting hours. Grok 4.6 shipped on 12 August.
- **Grok 5** has been in training since at least January and has missed every public target date (§6).
- **Products:** the Grok app, a coding agent, and an image and video model.

**Technical differentiation.**
- *It owns its compute, and sells it.* SpaceXAI runs Colossus 2, a gigawatt-scale cluster in Memphis. Anthropic's S-1 discloses that SpaceXAI is renting it up to \$120.5 billion of Nvidia-GPU compute through 2029. [Technical, verified by a competitor's filing.] Of SpaceXAI's 296 open roles on 13 November, 145 were datacenter construction and operations in Memphis.
- *Human data labelling in-house*, unusually for a frontier lab, visible in temporary multilingual "AI tutor" roles. [Verified as hiring.]
- *A coding product, bought rather than built.* SpaceX agreed in June to acquire Anysphere, the company behind the Cursor coding tool, for \$60 billion in stock.

**Marketing differentiation.** Release-date promises from its owner, and claims that the next model will lead the field.

**Business model.** Grok subscriptions bundled with the X social platform, the API, Cursor's subscriptions, and compute rental to other labs.

**Capital structure.** xAI merged into SpaceX, announced in February 2026. SpaceX then listed its shares publicly. So SpaceXAI's finances are now a segment of a public company's reports, not a standalone disclosure. Its job board mixes the model lab's roles with those of the X platform and its payments business — a caveat for Step 8.

### The five side by side

| | OpenAI | Anthropic | Google DeepMind | Meta MSL | SpaceXAI |
|---|---|---|---|---|---|
| Flagship, 13 Nov 2026 | GPT-6 Astra | Opus 5.5 (Mythos/Fable 5.2 above it) | Gemini 4 Argon | Muse Wonder (closed); Muse Spark Open (open) | Grok 4.7 |
| Weights published | One open line (gpt-oss) | None | Gemma line | Glimmer; Spark Open | None current |
| Distinctive technical lever | Own datacenters and chips in progress; computer use | Runs on four chip families; restricted tier separated at serving time | Own chips, sold to others; science models | Distribution in own apps | Owns a gigawatt cluster; rents it out |
| Main revenue | Subscriptions, enterprise, API | API consumption, subscriptions | Search ads, Cloud, subscriptions | Advertising in own apps | X bundle, API, Cursor, compute rental |
| Ownership and control | PBC controlled by a nonprofit; Microsoft ~27% | PBC; trust elects board majority; founders 50.1% of vote | Unit of Alphabet | Unit of Meta | Unit of SpaceX (public) |
| Best financial evidence | Reported run-rates only | Audited S-1 (2023–25) and unaudited 9-month 2026 | Alphabet's filings, not split out | Meta's filings, not split out | SpaceX's filings |

## §1.2 — The hyperscalers' own models

The distributors also build. They are like pharmacy chains that stock every company's branded drugs and also sell a store brand, cheaper and a step behind.
- **Microsoft** has a non-exclusive licence to OpenAI's technology through 2032, and it also builds its own models. At its Build conference on 2 June it released seven in-house MAI models for reasoning, coding, images, voice and transcription. Microsoft says the flagship, MAI-Thinking-1, was trained without OpenAI's data; it entered private preview the same day.
- **Amazon** shipped Nova 2 in December 2025. It then wound down most of its Nova line in July 2026 to concentrate on a single new frontier effort (reported), and released another Nova model in October. Meanwhile it hosts Anthropic's models on its Trainium chips and invested in OpenAI.
- **Apple** answered its own gap by buying. In January it agreed with Google that the next generation of Apple Foundation Models would be built on Gemini. The new Siri, shown in June, runs on them, on Apple devices and in Apple's own server cloud.

The pattern has one cause. A distributor that only resells pays the lab's price on every token and has no alternative if the lab's terms change. A store brand that is good enough for the cheap requests moves that traffic, and its margin, in-house.

## §1.3 — Capital without product

A few labs have raised frontier-scale money with little or nothing shipped.
- **Safe Superintelligence** (SSI), founded in June 2024 by OpenAI's former chief scientist, is valued at about \$32 billion. As of mid-November 2026 it had released no model, API, product or paper. An investor's remark in August that a first model was imminent was not borne out.
- **Thinking Machines Lab** and **Reflection AI** began as members of this group. They have since shipped open-weight models, so they appear in §2.1.

The test of §6 applies to such labs before any of their models: an organisation's existence is not a capability.

---

# §2 — The open-weight ecosystem and the Chinese labs

§1 described labs that sell access. This section describes the labs that publish their weights, and the loop that ties them to the frontier.
- §2.1 lays out who publishes what, who uses it and who pays for it.
- Step 2 is the catch-up loop by which open models follow closed ones.
- Step 3 measures how far behind they are, and shows why the answer depends on who measures.
- Step 4 separates the two things "open" can mean.
- §2.2 sets out what the Chinese labs, which now lead the open-weight field, have and have not achieved.
- Step 5 traces how export controls on chips shaped the way those labs build models.

```mermaid
flowchart LR
    F[Closed frontier model<br/>sold by API] -->|outputs| D{Distillation<br/>data}
    O1[Other open models'<br/>outputs] -->|permitted| D
    D --> PT[Open lab's<br/>post-training]
    PRE[Open lab's own<br/>pretraining] --> PT
    CH[Chips: Nvidia under<br/>licence, Huawei] --> PRE
    CH --> SV[Serving]
    PT --> OW[Open-weight<br/>release]
    OW --> SV
    OW --> HO[Hosts and<br/>fine-tuners]
    OW -->|outputs| O1
    EV[Evaluators] -.->|measure the lag| OW
    EV -.-> F
    USG[US chip licences] -.-> CH
    CNG[Beijing: import approvals,<br/>export filing] -.-> CH
    CNG -.-> OW
```

## §2.1 — Who publishes weights, who uses them, who pays

A generic drug is the same molecule as a branded one, sold without the brand at a fraction of the price. Its maker did not run the discovery programme. It earns on volume, and the regulator asks it a narrower question than it asked the original: is the copy equivalent? The open-weight ecosystem has the same shape, with one difference. There is no patent term. A model's weights can be published on the day it launches, and some are.

**Who publishes.** The table lists the largest current open-weight release of each lab that publishes them, as of 13 November. "Weights published" is the date the files became downloadable; where an API came first, its date is given too. OpenAI's gpt-oss and Google's Gemma line (§1.1) are smaller and older, and are left out.

| Lab | Model | Weights published | Total / active parameters | Licence |
|---|---|---|---|---|
| DeepSeek | **R**, DeepSeek-V4-Pro | 24 Apr, with the API; updated version 13 Aug | 1.6T / 49B | MIT |
| Xiaomi | MiMo-V2.6-Pro | 21 Sep | 1.02T / 42B | MIT |
| Z.ai | GLM-5.3 | 28 Aug (API 14 Aug) | 753B / ~40B | GLM-5.3 licence (custom) |
| Moonshot AI | Kimi K3 | 26–27 Jul (API 16–17 Jul) | 2.8T / 104B | Kimi K3 License (custom) |
| Alibaba (Qwen team) | Qwen3.8-Max | 17 Aug (reported) | 2.4T / 95B | Qwen3.8-Max licence (custom) |
| MiniMax | MiniMax-M3 | 7 Jun (API 1 Jun) | 428B / ~23B | MiniMax community licence |
| Meta MSL | Muse Spark Open | 15 Oct | 816B / 42B | Muse Model License |
| Mistral AI | Mistral Large 4 | 29 Oct (API preview 6 Oct) | ~1T / 49B | Mistral Ecosystem Open-Weight License |
| Thinking Machines Lab | Inkling | 15 Jul | 975B / ~41B | Apache 2.0 |
| Reflection AI | Beam | 16 Oct (announced 5 Oct) | 501B / 23B | Apache 2.0 |
| Nvidia | Nemotron 3 Ultra | 4 Jun | 550B / 55B | OpenMDW 1.1 |
| Allen Institute for AI (Ai2) | Olmo 3 32B; Olmo Hybrid 7B | Nov 2025; Mar 2026 | 32B; 7B | Apache 2.0 |

MIT and Apache 2.0 are standard permissive licences; the custom licences carry conditions. Step 4 defines both and sorts every row.

**What the table shows.**
- Every entry above 400 billion parameters is a mixture-of-experts model with 3–6% of its parameters active per token, except Nvidia's at 10%. Step 5 explains why.
- Chinese labs hold the top of the open-weight rankings. On Artificial Analysis's Intelligence Index (version 4.3.2, late September), the three highest-scoring open-weight models were MiMo-V2.6-Pro (46), GLM-5.3 (45) and Kimi K3 (44). The best closed models scored between 53 and 58 on the same version (reported).
- The index is revised often, and its points do not carry across versions: GLM-5.3 scored 60 on the August version. This is M7's point that a score is a measurement, not a property, in a new place.
- Four of the flagships went API-first and published weights between six and twenty-three days later. Which of the two dates counts matters to Step 3 and to §6.

**Four roles.** Open-weight labs do different jobs, and a model's role decides how it should be judged.
- *Frontier chasers.* Trillion-parameter-class releases built to score near the closed frontier: most of the Chinese flagships, Muse Spark Open, Mistral Large 4, Beam.
- *Base-model suppliers.* Thinking Machines says plainly that Inkling is not a frontier model. It is a base for others to fine-tune on the company's Tinker training service. Its initial post-training used synthetic data generated by open models, including Moonshot's Kimi K2.5.
- *Fully open research releases.* Ai2's Olmo models come with their training data, code, intermediate checkpoints and evaluations. Nvidia's recent Nemotron releases include their pretraining and post-training data. These models are small by frontier standards. They exist so that others can study and reproduce training.
- *Small and distilled tiers.* Each family's cheap tier — DeepSeek-V4-Flash, GLM-5.3-Flash, Qwen3.8-27B — and distilled students such as MiMo-V2.6-Distill-Qwen-9B, a 9-billion-parameter Qwen model fine-tuned on MiMo's outputs. These are the open models most people actually run on their own hardware.

**Who uses them.** OpenRouter is a neutral router: it sends each developer's request to whichever of several hundred models the developer chooses, and publishes the totals. On OpenRouter, open-weight models passed half of all tokens in April 2026, peaked at 79% in early July, and stayed above 62% after that. In the week of 14 September, 72% of tokens went to open-weight models and 69% to models from Chinese labs; the two sets almost coincide. Two limits bound what these numbers say:
- *Who is counted.* OpenRouter's users are developers choosing per request, mostly on price, which is the segment most drawn to cheap models. Most of the world's tokens flow through the labs' own APIs and apps, which OpenRouter does not see.
- *Tokens are not money.* On the Vercel AI Gateway, another router, open-weight models carried 29% of tokens in June 2026 and less than 4% of spend. On OpenRouter too, closed models take most of the spend.

**Who pays for them.** A generics maker funds itself from volume. Few open-weight labs sell enough tokens to pay for a frontier run, so each has another source of money:
- DeepSeek is owned by the Chinese quantitative hedge fund High-Flyer, and prices its API near cost (Step 5).
- Alibaba, Z.ai, MiniMax and Moonshot, which Alibaba has backed, sell API access. Alibaba also sells cloud computing to companies running its models.
- Xiaomi sells phones and cars, and Meta sells advertising. Nvidia sells the chips open models run on: an equipment supplier publishing free formulations that need its reactors.
- Mistral sells API access and licences to resellers (Step 4), and presents itself as Europe's own model supplier.
- Thinking Machines sells fine-tuning on Tinker. Reflection AI has raised about \$4.7 billion (reported).
- Ai2 is a nonprofit research institute.

## Step 2 — The catch-up loop

> **Evidence:** independent for the lag; vendor for the allegations · **Lever:** post-training

> **Refresher — from M4 step 28: distillation and the lag.** **Distillation**, in its sequence-level form, is supervised fine-tuning (SFT) of a student model on responses generated by a teacher model. It is cheap: there is no sampling from the student, no reward model, and one forward and backward pass per token, and the teacher's own training cost is shared across every student trained on its outputs. It raises the student's success at every number of attempts, because it writes into the student reasoning paths that the student's own base model did not contain. M4 argued that the frontier's compute lead causes the open-weight lag, and that distillation shortens it from years to months. M4 gave the lag as about four months; Step 3 shows that this is one measurer's figure among several.

### Why

A generics maker does not discover drugs. It buys the branded product, analyses it, and works out how to make an equivalent, at a small fraction of the original's cost. Most of the original's cost went into finding out what works. The copier only has to reproduce something already known to work.

Open labs face the same economics. The frontier lab paid for the largest pretraining run and the largest reinforcement-learning programme. Much of what that bought shows up in the model's outputs: how it reasons step by step, how it calls tools, how it writes a fix for a bug. Outputs can be collected and trained on. Weights cannot be copied, because closed weights never leave the lab.

The simplest model of the ecosystem treats open and closed labs as independent efforts, separated only by compute. It predicts a lag of years, widening as the frontier's clusters grow. The measured lag is months, and roughly stable (Step 3). The loop below is the mechanism that closes most of the difference. Which inputs feed it is disputed — in particular how much comes from closed models' outputs, against the terms on which those outputs are sold.

### Operation

One cycle of the loop, for a follower lab and a frontier release $F$ at date $t_F$:

1. **Pretrain a base model** on the follower's own compute. This sets how much knowledge the student can hold. Distillation data is far too small to replace it (Example).
2. **Collect teacher outputs** $\mathcal{D} = \{(x_i, y_i)\}$: prompts $x_i$ and the responses $y_i$ a teacher wrote for them. There are four channels:
   - (a) the follower's own larger model, distilled down its family;
   - (b) other open-weight models, under licences that allow it;
   - (c) published research: technical reports, training recipes, reinforcement-learning environments;
   - (d) closed models, through their APIs. The providers' terms of service forbid this when the purpose is to train a competing model.
3. **Post-train.** Supervised fine-tuning on $\mathcal{D}$, then the follower's own reinforcement learning with verifiable rewards (RLVR) in domains whose answers a program can check (M4).
4. **Release** the open model $O$ at date $t_O$.

When a strong base already exists, the lag is the time the last three take:

$$
t_O - t_F \;\approx\; t_{\text{collect}} + t_{\text{SFT}} + t_{\text{RLVR}} + t_{\text{evaluate and release}}
$$

When the base itself must first be pretrained to a new scale, $t_{\text{pretrain}}$ is added, and compute limits it (Step 5).

### Terms

- **follower** — a lab whose model comes out after a stronger one and may learn from it
- $F$, $t_F$ — the frontier release and its date; $O$, $t_O$ — the open release and its date
- $\mathcal{D}$ — the distillation dataset: prompts and a teacher's responses to them
- **self-distillation** — channel (a): a lab training its small tier on its large tier's outputs
- **terms of service** — the contract under which an API is sold. Every frontier lab's terms forbid using outputs to train a competing model. Whether and where such a term can be enforced is a legal question this chapter does not settle
- **chain of thought** — the reasoning text a model writes before its answer (M6). It is the most valuable output to distil, which is why labs increasingly hide or summarise it
- **exchange** — one request to a model and its response; the unit in which providers count alleged distillation
- **fraudulent account** — an API account opened under a false identity, or resold, used to get around a provider's limits or its refusal to sell in a country
- **threat report** — a provider's own publication of misuse it has detected. Its evidence class is vendor, because only the accuser holds the data
- **RLVR** — reinforcement learning with verifiable rewards (M4): the model is rewarded only for answers a program can check

### If removed

Without the loop, each open lab would have to rediscover every behaviour by its own reinforcement learning from its own base. The lag would then be set by pretraining compute alone: years, and growing. Without separating the four channels, every open model reads either as stolen or as wholly independent, and both readings outrun the evidence.

### Example

Step 1 read R's size from its files: 1.6 trillion parameters, 49 billion active. R's technical report says it was pretrained on 33 trillion tokens (vendor). That is part 1 of the loop, on DeepSeek's own compute. What the public record shows about parts 2 and 3, for R and its peers:

| Channel | What the record shows | Class |
|---|---|---|
| (a) Self-distillation | Z.ai describes GLM-5.3-Flash as the distilled counterpart of GLM-5.3. Xiaomi published a 9-billion-parameter student trained on MiMo outputs | Vendor; uncontroversial |
| (b) Open to open | Thinking Machines states that Inkling's initial post-training used synthetic data from open models including Kimi K2.5 | Vendor |
| (c) Published research | With MiMo-V2.6, Xiaomi released its reinforcement-learning framework, more than 7,000 task environments with automatic graders, its reward design and its data mixtures | Verified: the files are public |
| (d) Closed APIs | Allegations, below | Vendor and government; `[CONTESTED]` |

The allegations about channel (d), in order:
- *February 2026.* OpenAI told US lawmakers, in a memo dated 12 February, that DeepSeek had distilled its models. Anthropic reported about 24,000 fraudulent accounts and more than 16 million exchanges, attributed to DeepSeek, Moonshot and MiniMax; about 150,000 of the exchanges were attributed to DeepSeek.
- *June.* In a letter to US senators, made public on 25 June, Anthropic attributed 28.8 million exchanges through about 25,000 accounts, between 22 April and 5 June, to operators affiliated with Alibaba's Qwen team. Alibaba denied it.
- *8 September.* A joint advisory from the US Cybersecurity and Infrastructure Security Agency (CISA), the Federal Bureau of Investigation (FBI) and the National Security Agency (NSA) accused six Chinese developers — DeepSeek, Moonshot, Alibaba, MiniMax, StepFun and Z.ai — of industrial-scale distillation. The next day China's Ministry of Commerce (MOFCOM) called the allegations groundless, and described distillation as a neutral technique used in both countries.
- *10 September.* Anthropic's threat report named seven Chinese labs and attributed nearly 200 million exchanges to five campaigns. More than 151 million were attributed to Alibaba between May and July, peaking near 3 million a day across more than 3,500 accounts. More than 23 million were attributed to Moonshot, and more than 12 million to DeepSeek in a 14-day burst in July. OpenAI published its own report on countering distillation the same month.

What the numbers can and cannot support:
- *Timing.* DeepSeek's alleged 12 million exchanges in 14 days is about 857,000 a day. They fell between R's preview (24 April) and its updated release (13 August). Timing is not evidence of contribution: no public measurement attributes any capability of the August version to them.
- *Scale against pretraining.* Suppose an exchange averages 5,000 tokens — an assumption made only to fix the order of magnitude. Then 12 million exchanges are $1.2 \times 10^{7} \times 5 \times 10^{3} = 6 \times 10^{10}$ tokens. That is 0.18% of R's 33 trillion pretraining tokens.
- *Scale against post-training.* The same 12 million exchanges are fifteen times the roughly 800,000 samples with which DeepSeek's R1 distilled reasoning into six smaller models (M4 step 28).
- *So:* distillation data is far too small to build a base, and the right size to shape post-training. If the allegations are right, channel (d) shortens part 3 of the loop. It cannot replace part 1. The floor under the lag stays set by pretraining compute, which is where export controls bind (Step 5).

`[CONTESTED]` Every channel-(d) figure comes from the accusing companies, or from governments relying partly on them. None has been tested in court or audited independently, and none of the accused has publicly conceded. This chapter's author is a model made by Anthropic, the main accuser. The figures are reported here as allegations.

## Step 3 — Measuring the lag `[CONTESTED]`

> **Evidence:** independent (three measurers) against vendor · **Lever:** compute

### Why

A generic drug is approved when an independent testing laboratory shows that it behaves like the original in the body. The manufacturer's own study is not enough, because the manufacturer chose what to measure. And "behaves like" depends on the endpoint: two drugs can match on concentration in the blood and differ in side effects.

The lag has both problems. The simplest way to measure it takes the follower's own benchmark table, finds the closed model it matches, and subtracts the two release dates. That fails mechanically: the follower chose the benchmarks and the closed models to compare against, and public benchmarks may have leaked into its training data (M7). The next simplest way takes one independent index and reports its number. That fails differently. Each independent measurer chooses different tasks, a different definition of "frontier" and a different date to measure from, and each choice moves the answer by months.

### Operation

Let $C(t)$ be the score of the best closed model publicly available at date $t$, on a chosen capability measure. Let $c_O$ be the score of open model $O$, released at $t_O$. The lag is the time since the closed frontier first reached $O$'s score:

$$
L(O) = t_O - \min\{\, t : C(t) \ge c_O \,\}
$$

Several measurers place models on an item-response scale. On it, a model of ability $\theta$ solves a task of difficulty $b$ with probability

$$
p = \frac{1}{1 + 10^{-(\theta - b)/400}}, \qquad \text{so} \qquad \frac{\text{odds}_A}{\text{odds}_B} = 10^{(\theta_A - \theta_B)/400} \ \text{ on every task.}
$$

A gap of 400 points means ten times the odds of solving any given task. CAISI states this convention for its scale.

### Terms

- $C(t)$ — the closed frontier's score at date $t$. It never falls, but it depends on which closed models count as publicly available
- $c_O$, $t_O$ — the open model's score and release date. Whether $t_O$ is the API date or the weights date is a choice
- **capability measure** — one benchmark, or an index combining many
- **item response theory** (IRT) — a statistical model, from educational testing, that fits one ability per model and one difficulty per task, so that all models' results on all tasks are explained together. A **one-parameter** model (1PL) gives each task only a difficulty
- $\theta$ — a model's ability on the fitted scale; $b$ — a task's difficulty on the same scale
- **odds** — $p/(1-p)$: 1 at a 50% success rate, 9 at 90%
- **Elo scale** — this logistic scale with base 10 and divisor 400, borrowed from chess ratings, where it gives the odds of one player beating another
- **Epoch Capabilities Index** (ECI) — Epoch AI's IRT-based index across many benchmarks
- **Arena** — a crowd-voting site where users compare two anonymous models' answers to their own prompts. Its Elo gives the odds that one model's answer is preferred to another's
- **confidence interval** (CI) — a range constructed so that, in 95% of repeated measurements, it would contain the true value. Two scores whose difference is smaller than their combined interval cannot be told apart

### If removed

"The lag" becomes a single number, chosen to suit the argument. Two months reads as parity, and supports the claim that export controls have failed. Eight months reads as a comfortable lead. Both numbers were measured on the same model, in the same month.

### Example

Step 2 left R released on 24 April, with DeepSeek's report claiming parity with Opus 4.6 and GPT-5.4. Three measurements of R and its peers:

| Measurer | What was measured | Result |
|---|---|---|
| DeepSeek (vendor) | Its own chosen benchmarks, against Opus 4.6 and GPT-5.4, released about two months before R | Lag ≈ **2 months** |
| CAISI (independent, 1 May) | 16 benchmarks fitted across 35 models with a 1PL IRT model; 9 reported, 2 of them held-out | R ≈ GPT-5, released August 2025: lag ≈ **8 months** |
| Epoch AI (independent, 29 May) | Average gap between the best open and best closed models on ECI, January–May 2026 | ≈ **4 months**, 8 ECI points (not R alone) |

CAISI's scores, in Elo with 95% intervals: GPT-5.5 at 1260 ± 28, Opus 4.6 at 999 ± 27, R at 800 ± 28, GPT-5.4 mini at 749 ± 46. Converting them with the Operation:
- *R against GPT-5.5.* The gap is $1260 - 800 = 460$ points, an odds ratio of $10^{460/400} = 10^{1.15} = 14.1$.
  - On a task GPT-5.5 solves 90% of the time (odds 9), R's odds are $9 / 14.1 = 0.64$, a success rate of $0.64/1.64 = 39\%$.
  - On a task GPT-5.5 solves half the time (odds 1), R's odds are $1/14.1 = 0.071$, a success rate of 6.6%.
- *R against Opus 4.6,* the model DeepSeek claimed parity with. The gap is 199 points, an odds ratio of $10^{0.4975} = 3.14$. Where Opus 4.6 succeeds half the time, R succeeds $0.318/1.318 = 24\%$ of the time.
- *R against GPT-5.4 mini,* a small, cheap US model. The gap is 51 points. The combined interval is about $\sqrt{28^2 + 46^2} \approx 54$ points, wider than the gap. On CAISI's suite, R cannot be told apart from it.

Where the gap is widest shows where vendor tables mislead. On public mathematics competitions R scored at or near the top models: 97% on OTIS-AIME-2025, a set of mock problems in the style of the American Invitational Mathematics Examination (AIME), against GPT-5.5's 100%. On PortBench, a software-porting benchmark CAISI built and has not published, R scored 44% against 78%. On the semi-private set of ARC-AGI-2 (the Abstraction and Reasoning Corpus), a benchmark of abstract visual puzzles, it scored 46% against 79%. Public benchmarks are where a follower's training data is most likely to overlap the test (M7).

The same spread appears for other models and domains in 2026:
- *Cyber, GLM-5.3.* CAISI put its lag at about four months on cyber benchmarks (17 September). Epoch's cyber index, scoring the same model, places it where the closed frontier stood six to seven months earlier. In July the UK AI Security Institute (UK AISI) reported four to seven months for leading open models on offensive cyber tasks.
- *Human preference, Arena.* In September the best closed model led the best open model by 29 Arena points. Converting: $1/(1 + 10^{-29/400}) = 0.54$. A voter prefers the closed model's answer 54% of the time — close to a coin toss, on the everyday prompts Arena users type.
- *Over time.* Epoch measured a three-month lag over January 2023 to October 2025, and four months over January to May 2026. Arena's gap was zero in January 2025.

Four choices explain most of the spread:
1. **Tasks.** Held-out and harder tasks widen the gap. Public tests and everyday prompts narrow it.
2. **Which closed models count.** The most capable closed models of late 2026 — Anthropic's Mythos, and Gemini 4 Argon at launch — were restricted to vetted users. A measure that counts only generally available models sets $C(t)$ lower and the lag shorter. Models still held inside the labs are on no public baseline at all.
3. **Which date.** GLM-5.3 had an API on 14 August and weights on 28 August. Measuring from the weights date adds two weeks.
4. **Domain weighting.** An index that weights mathematics, coding and cyber equally gives a different date from one weighted toward agentic tasks.

Why the lag is stable is a separate question, and also `[CONTESTED]`. M4 read the stability as distillation's signature. Competing explanations fit the same data:
- open labs' efficiency in architecture and in reinforcement learning (Xiaomi reported a \$2.62 million reinforcement-learning run behind MiMo-V2.6; vendor);
- restricted closed releases lowering the visible frontier;
- overlap between public benchmarks and training data flattering open models on some measures.

The measurements published so far cannot separate these.

## Step 4 — What "open" means

> **Evidence:** the licence texts, which anyone can read · **Lever:** distribution

### Why

A generic drug comes with two separate things. One is its conditions of use: who may sell it, where, and for what. The other is how much of the manufacturing dossier has been disclosed. A company that publishes every step of its synthesis has given away more than one that only sells the pill, even under identical terms of sale.

"Open" in AI mixes the same two things. The simplest scheme sorts models into open and closed, by whether the weights can be downloaded. It fails mechanically on the 2026 releases. Kimi K3's weights can be downloaded, but a company serving it at scale needs Moonshot's signature. Olmo's weights, data and training code can all be downloaded, and it may be used for anything. The scheme gives both the same label, yet they differ both in what a buyer may do and in what a researcher can learn.

### Operation

Classify each release on two axes.

**Axis A — what the licence permits.**
- **A0** — nothing: the weights are not released.
- **A1** — research or non-commercial use only, unless a separate agreement is signed.
- **A2** — commercial use, with conditions: revenue or user thresholds, attribution, or a clause on selling access as a service.
- **A3** — permissive: any use, including commercial use and redistribution, under a standard licence such as MIT or Apache 2.0.

**Axis B — which artefacts are released.**
- **B1** — the weights and the code to run them.
- **B2** — plus a technical report.
- **B3** — plus training code, recipes, or reinforcement-learning environments.
- **B4** — plus the training data.

A release is **open source**, in the Open Source Initiative's sense, only at A3 with enough of Axis B to rebuild a substantially equivalent system. Version 1.0 of the definition (October 2024) requires the code and detailed information about the training data, not necessarily the data itself. Every other release with downloadable weights is **open-weight** but not open source.

### Terms

- **licence** — the legal terms attached to the weight files; they bind anyone who downloads them
- **MIT licence** — a short permissive licence, named for the Massachusetts Institute of Technology: any use is allowed, provided the copyright notice is kept
- **Apache 2.0** — a permissive licence that also grants users any patents the licensor holds on the software
- **model-as-a-service** (MaaS) — running a model and selling access to it, as hosts do (§2.1). It is the activity most custom licences single out
- **monthly active users** (MAU) — distinct users in a month; a common threshold in licences
- **Open Source Initiative** (OSI) — the nonprofit that maintains the definition of open-source software and, since 2024, of open-source AI
- **open-weight** — downloadable weights, whatever the licence; **open source** — a permissive licence plus enough artefacts to rebuild the model
- **fully open** — A3 with B4: weights, code and data

### If removed

A company builds a product on a model labelled open, and discovers at scale a clause that requires a separate agreement. A researcher picks an "open" model to study how it was trained, and finds no training data or code to study. A policy argument about "open models" lumps a 7-billion-parameter research release together with a 2.8-trillion-parameter flagship.

### Example

Step 3 found R indistinguishable from GPT-5.4 mini on CAISI's suite. What separates the two is not their scores but what a user may do with them. GPT-5.4 mini is closed: A0. R is MIT-licensed, with a technical report: A3, B2. Any company may download R's 1.6 trillion parameters, serve them and sell the service, without asking DeepSeek. The releases of §2.1, on both axes:

| Model | Licence | A | B | The condition that matters |
|---|---|---|---|---|
| R, DeepSeek-V4-Pro | MIT | A3 | B2 | None |
| MiMo-V2.6-Pro | MIT | A3 | B3 | None; reinforcement-learning framework and environments released |
| GLM-5.3-Flash | MIT | A3 | B2 | None |
| Inkling | Apache 2.0 | A3 | B1 at least | None |
| Beam | Apache 2.0 | A3 | B1 at least | None |
| Muse Glimmer | Apache 2.0 | A3 | B1 at least | None |
| Nemotron 3.5 Lightning | OpenMDW 1.1 | A3 | B4 | None; pretraining and post-training data released |
| Olmo 3 | Apache 2.0 | A3 | B4 | None |
| GLM-5.3 | GLM-5.3 licence | A2 | B2 | MIT-like, but a service provider above \$10 billion in revenue must undergo a security review |
| Kimi K3 | Kimi K3 License | A2 | B3 | A service operator above \$20 million in revenue must sign a separate agreement; a product above 100 million MAU or \$20 million a month in revenue must display "Kimi K3" |
| Qwen3.8-Max | Qwen3.8-Max licence | A2 | B1 at least | Services and coding assistants above \$50 million a year in revenue need a separate licence; the open version is text-only and lacks the full million-token context |
| Mistral Large 4 | Mistral Ecosystem Open-Weight License (modified MIT) | A2 | B1 | Reselling raw API access needs a commercial licence |
| Muse Spark Open | Muse Model License | A2 | B1 at least | Limited commercial terms |
| MiniMax-M3 | MiniMax community licence | A1 | B1 at least | Commercial use needs a separate agreement |

"B1 at least" marks releases whose further artefacts were not checked for this chapter.

What the table shows:
- *By count, most leading open-weight releases are permissive.* Eight of the fourteen rows are A3.
- *Among the largest releases, the trend runs the other way.* Seven releases since July have 750 billion parameters or more: Kimi K3, Qwen3.8-Max, Mistral Large 4, MiMo-V2.6-Pro, Inkling, Muse Spark Open and GLM-5.3. Five of them carry conditions. Z.ai's previous flagship, GLM-5.2, was MIT-licensed.
- *The same lab often splits its terms.* Z.ai's Flash tier is MIT and its flagship custom; Alibaba's 27-billion-parameter Qwen3.8 is Apache 2.0 and its Max custom. This is a generics maker that sells the standard formulation freely and licenses its strongest one to the large pharmacy chains.
- *The conditions target the same party.* Nearly every condition binds large hosts and services — the companies that would otherwise capture the revenue from serving the model (§3).
- *Openness of artefacts is rare at scale.* Only the two smallest families in the table release training data.

**A third party on Axis A.** For Chinese releases, the state now also has a say. On 16 October 2026 MOFCOM and the Ministry of Science and Technology published Announcement No. 48:
- It proposes adding large models, AI agents and model weights to China's catalogue of technologies restricted from export, with comments open until 15 November.
- It made registration before export effective immediately.
- Technology already made public through open-source release is outside its scope. Future open-source releases are to pass through a filing with automatic licensing. Access through an API, app or online software service does not count as export.

DeepSeek and MiniMax were the first labs to complete registration, by 23 October. MiniMax published new weights the same day. M15 owns the policy. Here it adds one fact to the licence column: a Chinese lab's next open release passes through a state filing first.

## §2.2 — What the Chinese labs have and have not achieved `[CONTESTED]`

In drug terms, Chinese labs have become the world's volume supplier of generics, and they now file novel drugs of their own. Those novel drugs are good and cheap, but not yet the most effective on the market. The table separates the two lists by evidence class. The objective is marked contested because each side of it is used in a live argument about export controls. The facts below are the parts that can be checked.

| | Claim | Evidence | Class |
|---|---|---|---|
| **Achieved** | Lead of the open-weight field | The top three open-weight models on Artificial Analysis's index in late September were all Chinese. CAISI calls GLM-5.3 the most cyber-capable open-weight model released to date | Independent |
| | Volume of use | 69% of OpenRouter tokens in mid-September. Chinese-origin models took 41% of open-weight downloads on Hugging Face from February 2025 to February 2026, against 36.5% for US-origin models | Independent (router data); reported (downloads) |
| | Price | R at \$1.32 per million input tokens and \$3.96 per million output tokens in peak hours, half that off-peak (\$0.435 and \$0.87 from April to mid-August). MiMo-V2.6-Pro at \$0.435 and \$0.87 in September. GPT-6 Astra at \$10 and \$50 (reported) | Price lists, checkable by anyone |
| | Scale of open releases | The two largest open-weight models ever published: Kimi K3 (2.8T) and Qwen3.8-Max (2.4T) | Verified in the files |
| | Cheap post-training | MiMo-V2.6's reinforcement-learning run cost \$2.62 million and took under six days; Xiaomi streamed it live | Vendor, but unusually observable |
| | A domestic serving and post-training stack | R ran on Huawei's Ascend chips for serving at launch. A Huawei-led group reported full-parameter post-training of the V4 family on Ascend at 34% model FLOPs utilisation (22 July) | Vendor and consortium; the efficiency figures are the consortium's own |
| **Not achieved** | The frontier | CAISI: R about 8 months behind overall (May); GLM-5.3 about 4 months behind on cyber (September). Kimi K3 produced no exploit achieving arbitrary code execution on the 41 tasks of CAISI and UK AISI's exploit benchmark, where the most cyber-capable US models averaged about 20 (reported count) | Independent |
| | Revenue in proportion to use | Open-weight models: 29% of tokens and less than 4% of spend on Vercel's gateway (June). Closed models take most of OpenRouter's spend | Independent |
| | Frontier pretraining on domestic chips | R was probably pretrained mainly on Nvidia GPUs. When a US official alleged that smuggled Blackwell chips were used, DeepSeek denied it and cited H800 and Ascend 910C chips. Huawei says its chips trained part of V4-Flash | `[CONTESTED]`: no primary evidence either way |

**Arbitrary code execution** means an exploit that lets the attacker run code of their choosing on the target, the end point of most real attacks. **Model FLOPs utilisation** (MFU) is the fraction of a chip's peak arithmetic rate that a training run actually achieves.

Read together, the two lists have a shape. The achievements are in volume, price, openness and cost of post-training. The shortfalls are at the most capable tier and in revenue. Step 5 explains why a constraint on compute shows up first at the top.

## Step 5 — Export controls shape the architecture

> **Evidence:** government rules for the controls; vendor for DeepSeek's statements; reported for shipments · **Lever:** policy, acting through compute

> **Refresher — from M5: decode is bound by memory bandwidth.** Generating each new token means reading, from memory, every weight the token passes through, plus the request's key-value (KV) cache: the stored keys and values of every earlier token, which attention reads at each step (M2 §7). At small batch sizes the arithmetic is cheap relative to these reads: about two floating-point operations per weight read, hundreds of times fewer than an accelerator can sustain per byte. So the time per output token is set by the bytes moved divided by the memory bandwidth. That is why output tokens are priced several times input tokens.

```mermaid
flowchart LR
    US[US licence:<br/>H200 yes, Blackwell no] --> NV[Nvidia H200s]
    NV --> HK[Stock held in<br/>Hong Kong]
    HK -->|Beijing approval,<br/>case by case| LAB[Chinese labs]
    HW[Huawei Ascend<br/>910C, 950] --> LAB
    LAB --> TR[Pretraining:<br/>mainly Nvidia, contested]
    LAB --> PO[Post-training and<br/>serving: Ascend growing]
    TR --> DES[Design: sparse MoE,<br/>8- and 4-bit, small KV cache]
    PO --> DES
```

### Why

A drug company barred from buying the largest reactors has three responses. It can buy what it is still allowed to buy, abroad. It can reformulate, so that each dose needs fewer reactor-hours. And it can build reactors at home, which are worse at first. Chinese labs have done all three with chips.

The simplest model of export controls says they cap how many advanced chips a country holds, and so cap the capability of its models. It fails mechanically. What a stock of chips delivers is the chips times the useful work each chip's arithmetic does. A design that needs a thirtieth of the arithmetic per token turns the same chips into thirty times as many served tokens. The controls did cap the chips. They also rewarded designs that waste fewer of them.

### Operation

The constraint has two gates.
1. **Washington.** Since 2022 the United States has restricted exports of advanced accelerators to China, and since December 2024 exports of the high-bandwidth memory (HBM) packaged beside them. A rule of 13 January 2026 allowed Nvidia's H200 to be sold to approved Chinese buyers under licence, with a volume cap and a 25% fee to the US government. Blackwell, Nvidia's current generation, remains barred.
2. **Beijing.** China's National Development and Reform Commission (NDRC) approves each import of H200 servers case by case. It has told companies to hold most of their licensed chips in Hong Kong, protecting demand for domestic chips such as Huawei's Ascend.

The design response is measured by three quantities, for a mixture-of-experts model with $N_{\text{total}}$ parameters, $N_{\text{active}}$ of them active per token, stored at $b$ bytes per parameter:

$$
\frac{F_{\text{MoE}}}{F_{\text{dense}}} = \frac{2N_{\text{active}}}{2N_{\text{total}}}, \qquad M_{\text{weights}} = N_{\text{total}}\, b, \qquad B_{\text{token}} \approx N_{\text{active}}\, b + m_{\text{KV}}(S)
$$

- The first is the arithmetic per token, against a dense model with the same total parameters.
- The second is the memory needed just to hold the weights, which every serving machine must have.
- The third is the bytes read per generated token at small batch, which sets decode speed (refresher).

The controls make all three expensive. The responses each shrink one term: a lower $N_{\text{active}}/N_{\text{total}}$ (sparser experts), a lower $b$ (8- and 4-bit number formats), a lower $m_{\text{KV}}$ (compressed and sparse attention), and kernels that run on domestic chips.

### Terms

- **export control** — a requirement to obtain a government licence before selling a good abroad; for US chips it is administered by the Commerce Department's Bureau of Industry and Security
- **H200** — Nvidia's top chip of its previous generation, with 141 gigabytes (GB, $10^{9}$ bytes) of HBM; **Blackwell** — its current generation; **H800** — an older chip made for the Chinese market, itself barred since 2023
- **high-bandwidth memory** (HBM) — stacked memory packaged next to the accelerator. Its capacity limits the model that fits; its bandwidth sets decode speed
- **Ascend** — Huawei's accelerator line: the 910C, and the 950 series shipping in volume from the second half of 2026. A **supernode** is Huawei's rack-scale cluster of them
- $F_{\text{MoE}}$, $F_{\text{dense}}$ — forward-pass FLOPs per token for the sparse model and for a dense one of the same total size (M2)
- $M_{\text{weights}}$ — bytes to store the weights; $b$ — bytes per parameter: 2 in 16-bit formats, 1 in 8-bit, 0.5 in 4-bit
- $B_{\text{token}}$ — bytes read per generated token at small batch. At large batch nearly every expert is used by some request in the batch, so one pass reads close to all $N_{\text{total}}\,b$ bytes, shared across the batch
- $m_{\text{KV}}(S)$ — bytes of KV cache read for a context of $S$ tokens
- **FP8, FP4** — 8-bit and 4-bit floating-point number formats; **MXFP4** — a 4-bit "microscaling" variant in which each small block of numbers shares one scale factor. It is an open standard, not tied to one vendor's chips
- **kernel** — a hand-optimised routine that runs one operation on one kind of chip. Porting a model to new hardware is mostly porting its kernels
- **NDRC** — China's National Development and Reform Commission, its main economic planning agency

### If removed

Without the link from controls to design, the architecture of Chinese models looks like a matter of taste, and their prices look like dumping. With it, both follow from what compute costs a Chinese lab. Without the second gate, the controls look like a one-sided ceiling that Washington alone sets and could lift. In 2026, Beijing held back chips that Washington had licensed.

### Example

Step 4 left R's 1.6 trillion parameters free for anyone to download and serve. Step 1 gave its active fraction: 3.06%. The three quantities:
- **Arithmetic.** $2 \times 49 \times 10^{9} = 9.8 \times 10^{10}$ FLOPs per token, against $2 \times 1.6 \times 10^{12} = 3.2 \times 10^{12}$ for a dense model of the same size: $1.6 \times 10^{12} / 49 \times 10^{9} = 32.7$ times less.
- **Memory.** At 8 bits, $1.6 \times 10^{12} \times 1$ byte $= 1.6$ terabytes (TB, $10^{12}$ bytes). One H200 holds 141 GB, so the weights alone need $1{,}600/141 = 11.3$, that is at least 12, H200s before any KV cache. Sparsity cuts arithmetic, not storage.
- **Bandwidth.** At small batch, about $49 \times 10^{9}$ bytes are read per token at 8 bits: again 32.7 times less than for a dense 1.6-trillion-parameter model. DeepSeek reports that at a million-token context R needs 27% of the per-token FLOPs and 10% of the KV cache of its predecessor, V3.2 (vendor).

**Price as evidence of the constraint.** R and its cheap sibling, V4-Flash, were released together:

| | R (V4-Pro) | V4-Flash | Ratio |
|---|---:|---:|---:|
| Active parameters | 49B | 13B | 3.77 |
| Output price per million tokens, list price at launch (24 April) | \$3.48 | \$0.28 | 12.4 |
| Output price per million tokens, discounted flat rate, 24 April – 16 August | \$0.87 | \$0.28 | 3.1 |
| Output price per million tokens from 16 August, peak hours (off-peak is half) | \$3.96 | \$1.32 | 3.0 |

- At launch, DeepSeek set Pro's list price up to twelve times Flash's. It blamed "constraints in high-end compute capacity" and predicted cuts once Ascend 950 supernodes shipped in volume in the second half of the year (reported).
- Per unit of arithmetic, Pro's list price was $12.4 / 3.77 = 3.3$ times Flash's. The excess is a scarcity premium, not a cost of computation.
- A 75% launch discount brought Pro to \$0.87. On 23 May DeepSeek said the discount would be permanent. The ratio was 3.1, below the compute ratio of 3.77. It did not say whether more Ascend supply made this possible.
- The "permanent" rate lasted under three months. With the updated R on 13 August, DeepSeek announced peak and off-peak pricing from 16 August: Pro at \$3.96 per million output tokens in peak hours, 4.6 times the flat rate, and Flash at \$1.32, 4.7 times its own. Flash is now one third of Pro on every line.
- It also kept an account limit of 500 simultaneous requests for Pro, against 2,500 for Flash. A price that rises in busy hours and a cap on concurrent requests are both signs of scarce serving capacity, which is what the controls ration.

**Is the design Chinese, or simply current?** Active fractions across the open-weight table of §2.1, computed as $N_{\text{active}}/N_{\text{total}}$:

| Chinese | Active | Western | Active |
|---|---:|---|---:|
| R, DeepSeek-V4-Pro | 3.06% | Inkling | 4.21% |
| Kimi K3 | 3.71% | Beam | 4.59% |
| Qwen3.8-Max | 3.96% | Mistral Large 4 | 4.90% |
| MiMo-V2.6-Pro | 4.12% | Muse Spark Open | 5.15% |
| GLM-5.3 | 5.31% | Nemotron 3 Ultra | 10.0% |
| MiniMax-M3 | 5.37% | | |

DeepSeek's V3 of December 2024 was already at $37/671 = 5.51\%$. The three sparsest models in the table are Chinese. But the Western open models of late 2026 sit at 4–5%, inside the Chinese range. Sparsity is cheaper for everyone, and Western labs adopted it once Chinese labs had shown it working. What the controls plausibly explain is that Chinese labs got there first and went furthest. `[CONTESTED]`: no lab states its reasons.

**Precision and portability.**
- R's report describes the MXFP4 format in post-training and inference. It is an open format that chips other than Nvidia's can implement.
- R shipped with a fused kernel for routing tokens between experts across chips, and it ran on Ascend at launch.
- DeepSeek gave Huawei early access to R and withheld it from Nvidia and AMD (reported).
- Where R was pretrained remains `[CONTESTED]` (§2.2).

**Supply as of 13 November.**
- No H200 had shipped under the January rule by mid-May (Reuters).
- ByteDance and Tencent had each received about 10,000 by August, under the NDRC's case-by-case approvals (Financial Times; reported).
- About 600,000 H200s were stored in Hong Kong awaiting Beijing's approval (Reuters, 5 November). An eight-chip H200 server sold in mainland China for more than 6 million yuan at the end of October, about three times its price a year earlier (reported).
- Nvidia's guidance assumes no data-center compute revenue from China. China shipments were under 1% of its data-center revenue in the quarter it reported.
- ByteDance, Alibaba and Tencent ordered more than 3 million RTX PRO 5500 cards, a lower-end Nvidia part, worth over \$35 billion (Reuters, 20 October).
- The market analyst TrendForce projects that domestic chips will take nearly 90% of China's high-end AI chip market in 2026 (reported).

Two governments set this constraint, as the diagram at the head of this step shows. M15 owns the policy. What belongs here is its effect on design: the sparsest, most memory-frugal and most portable large models of 2026 came from the labs with the least access to compute.

---

# §3 — Where the money goes

§1 and §2 described who builds models. This section follows a customer's dollar down through the layers that serve it, and asks which layer keeps what. M12 owns the economics of each layer. Here the question is narrower: who captures the value.

```mermaid
flowchart TB
    CU[Customer's dollar] --> APP[Application<br/>e.g. a coding tool]
    CU --> HOST[Host serving<br/>open weights]
    CU --> OLAPI[Open lab's<br/>own API]
    APP --> LAB[Closed lab]
    LAB --> CS[Compute sellers:<br/>clouds, cluster owners]
    HOST --> CS
    OLAPI --> CS
    CS --> CHIP[Chip vendors]
    OLAB[Open lab] -.->|weights, no fee<br/>under MIT or Apache| HOST
```

> **Refresher — from M12 step 31: revenue sits at layers.** AI revenue sits at four layers: chip vendors, cloud and cluster owners, model labs, and applications. Each layer's revenue is largely the cost of the layer above it. Adding up every company's "AI revenue" therefore counts the same customer dollar several times. Money that reaches end customers' products is approximately the model layer's revenue plus the cloud owners' own AI products sold to end users — never plus the chip and cloud revenue those same dollars paid for.

## Step 6 — Where a dollar goes, by layer

> **Evidence:** filings for Nvidia and Anthropic; reported for the application layer and hosts' prices · **Lever:** distribution

### Why

A patient pays a pharmacy for a prescription. The pharmacy keeps its markup and pays the manufacturer. The manufacturer keeps its margin, after paying for ingredients and the plant that makes the drug. The plant's equipment was bought from a supplier. Asking who profits from medicine means asking which layer keeps the most of each dollar after its own costs.

There are two simpler ways to answer the same question for AI, and both fail. The first ranks companies by their AI revenue. That counts the dollar once at every layer it passes through (refresher), and says nothing about what each layer keeps. The second assumes the model maker captures the value, because the model is the product. That fails mechanically for open weights. Under an MIT licence any host may download R and sell its tokens, and DeepSeek receives nothing from the sale.

### Operation

Order the layers from the customer downward, $i = 1, 2, \dots$. For layer $i$, let $R_i$ be its revenue and $P_i$ its payments to the layers below it for the inputs it resells. Its **pass-through margin** and the share of one end-customer dollar it keeps are

$$
g_i = 1 - \frac{P_i}{R_i}, \qquad k_i = g_i \prod_{j<i} \left(1 - g_j\right)
$$

What a layer keeps is not yet profit: it still pays its own staff, sales and research. The test of whether a layer captures value is its **operating margin**:

$$
o_i = \frac{\text{operating income}_i}{R_i}
$$

### Terms

- **layer** — one level of the chain: application, model lab or host, compute seller, chip vendor
- $R_i$ — the layer's revenue in a period
- $P_i$ — what the layer pays the layers below it. For a lab this means all compute, including the training compute that its accounts book as research and development, not only the serving compute in cost of revenue
- $g_i$ — the pass-through margin: the fraction of its revenue the layer does not pass down. It differs from the accounting gross margin, which counts only serving costs (M12)
- $k_i$ — the fraction of one end-customer dollar that stays at layer $i$ before its own other costs
- **operating income** — revenue minus every operating cost: compute, staff, sales, research, administration; **operating margin** $o_i$ — operating income as a fraction of revenue
- **host** — a company that serves open weights and sells the tokens (system section)
- **pass-through** — money a layer receives and pays straight on to the layer below

### If removed

Without the layer accounting, "AI is profitable" and "AI loses money" are both true, about different layers, and an argument about one is read as an argument about the other. The effect of open weights is also invisible. They move the serving revenue from the model's maker to whoever hosts it. That is the value the conditional licences of Step 4 try to recover.

### Example

Step 5 left R priced on DeepSeek's own API at \$3.96 per million output tokens in peak hours and \$1.98 off-peak. Two paths for a customer's dollar follow.

**The closed path.** The latest figure available for each layer:

| Layer | Example | What it passes down | Operating margin $o_i$ | Class |
|---|---|---|---|---|
| Application | Cursor, about \$4 billion of annualised revenue in June | Historically most of its revenue, to model labs; "slight gross-margin profitability" by April 2026 | Not disclosed | Reported |
| Model lab | Anthropic, nine months to 30 September 2026 | All compute, 56.6% of revenue | $-1{,}260 / 33{,}242 = -3.8\%$ | Filing (unaudited interim) |
| Compute seller | Clouds; SpaceXAI renting to Anthropic | Chip purchases, spread over the chips' lives as depreciation | Not split out; M12 | — |
| Chip vendor | Nvidia, quarter to 26 July 2026 | Cost of revenue, 25.0% of its \$96.2 billion | $63.7 / 96.2 = 66.2\%$ | Filing |

An illustrative dollar spent at a coding application. Its pass-through margin is assumed to be $g_1 = 0.05$, a value chosen only to stand for "slight gross-margin profitability" `[ESTIMATE: 0–0.10]`.
- The application keeps $k_1 = 0.05$: 5 cents. It passes 95 cents to the lab.
- The lab passes $0.566 \times 95 = 53.8$ cents to compute sellers and keeps $k_2 = 0.434 \times 0.95 = 0.412$: 41.2 cents.
- That 41.2 cents does not survive the lab's other costs. Anthropic's other operating costs — staff, sales and marketing, administration — were $(34{,}502 - 18{,}808)/33{,}242 = 47.2\%$ of revenue. At the lab's operating margin, the 95 cents ends at $-0.038 \times 95 = -3.6$ cents.
- At the bottom of the chain, Nvidia keeps 75 cents of every dollar it receives as gross profit and 66 cents as operating income.

How much of the compute sellers' 53.8 cents reaches the chip vendor depends on depreciation, utilisation and rents, which M12 works through. The direction does not depend on them. Operating profit sits at the chip layer. The lab layer runs close to break-even while growing, and the application layer keeps a few cents.

**The open path, R.** A customer buying R's tokens can buy them from DeepSeek or from a host:
- *From DeepSeek's own API:* \$3.96 or \$1.98 per million output tokens, depending on the hour, all of it to DeepSeek.
- *From a host:* the same weights at the host's price. On 12 August, listings for the updated R ranged from \$1.90 to \$4.95 per million output tokens, a factor of $4.95/1.90 = 2.6$. Most hosts matched DeepSeek's peak \$3.96; DeepInfra charged \$2.60.
- *What DeepSeek receives from a host's sale:* nothing. The MIT licence charges no fee.

For an open-weight model, then, the layer that earns from serving is the host, and below it the compute sellers and chip vendors. The model's maker earns only on its own API, and from whatever other business funds it (§2.1). Open-weight models carried 29% of the tokens on Vercel's gateway in June and less than 4% of the spend (§2.1). Value per token at the open layer is low, and most of it does not go to the lab that trained the model.

---

# §4 — How a frontier lab organises work

The pharmaceutical comparison fits the inside of a lab too. Discovery chemists propose molecules. Process chemists work out how to make them at plant scale. Plant engineers keep the reactors running. Trial teams test the drug, pharmacovigilance watches for harm, regulatory affairs deals with the state, and a field force works with the doctors who use it. A frontier lab has a counterpart for each, and §4.1 lists them. Step 7 then follows one idea through all of them.

```mermaid
graph TB
    subgraph Research
        RS[Research scientists]
        RE[Research engineers]
    end
    subgraph Foundations
        INF[Infrastructure:<br/>clusters, kernels, chips]
        DAT[Data:<br/>corpora, human data, environments]
    end
    subgraph Release
        EVA[Evaluation]
        SAF[Safety]
        POL[Policy, legal, comms]
    end
    subgraph Revenue
        PRO[Product]
        APL[Applied AI and<br/>forward-deployed]
        GTM[Go-to-market]
    end
    RS <--> RE
    RE --> INF
    RE --> DAT
    RE --> EVA
    EVA --> SAF
    SAF --> PRO
    POL --> PRO
    PRO --> GTM
    APL -->|customer failures| RS
```

## §4.1 — The tracks

A **track** is a career path within a lab, with its own job titles, hiring bar and promotion criteria. The counts in the last column are open postings on 6 November 2026, from Epoch AI's dataset of frontier-lab job postings, classified by Epoch's own taxonomy. Step 8 reads them. Epoch's taxonomy does not separate research scientists from research engineers, and does not give evaluation its own category.

| Track | What it is for | Day to day | Judged by | Pharmaceutical counterpart | Open postings, Anthropic / OpenAI |
|---|---|---|---|---|---|
| Research scientist | Deciding what to try | Forms hypotheses about architectures, training objectives, data and reinforcement learning; designs small experiments; reads results; writes internal reports and papers | Ideas that survive scale-up | Discovery chemist | Research: 60 / 34 (both research tracks) |
| Research engineer | Making ideas work at scale | Implements experiments in the training codebase; runs ablations, comparisons that change one thing against the current recipe (Step 7); debugs instabilities; carries a recipe from small runs to large ones | Results that reproduce at larger scale; experiments run per week | Process chemist | (counted with research) |
| Infrastructure | Keeping accelerators busy, training and serving | Runs clusters of tens of thousands of chips; replaces failed nodes; writes kernels; plans capacity; builds datacenters; for some labs, designs chips | Model FLOPs utilisation, uptime, cost per token | Plant engineering | Machine-learning infrastructure 33 / 46; datacenters 37 / 48; silicon 1 / 19 |
| Data | Supplying what models train on | Sources, filters and licenses pretraining data; runs **human-data** programmes, in which paid experts write and grade examples; builds reinforcement-learning environments with automatic graders | Capability gained per token or per environment | Ingredient supply and quality control | Research data 2 / 5; most data work is booked under research. SpaceXAI listed 14 human-data roles |
| Evaluation | Deciding whether a checkpoint is better | Builds and runs benchmarks, including held-out ones; checks for contamination (M7) | Whether its numbers predict behaviour in use | Clinical trials | No separate category |
| Safety | Keeping releases within risk limits | Builds classifiers and monitoring for misuse; tests for dangerous capabilities before release; alignment and interpretability research (M9) | Incidents prevented; release decisions defended | Pharmacovigilance | Safety and safeguards 55 / 54 |
| Policy, legal, communications | The lab's licence to operate | Works with regulators and legislators; export compliance; litigation; public disclosures | Rules the lab can live with | Regulatory affairs | 55 / 31 |
| Product | Turning a model into something sold | Product management, design and engineering of apps and APIs; pricing; rate limits | Usage, retention, revenue per user | Brand and product management | Product and platform 62 / 104; OpenAI also ads 35, devices 21, robotics 13 |
| Applied AI and forward-deployed engineering | Making models work inside customers | **Forward-deployed engineers** (FDEs) are the lab's engineers placed inside a customer's organisation; they build the customer's system on the model and report its failures back to research | Deployments that reach production; failures that reach research | Field medical liaison | Forward deployed 29 / 123 |
| Go-to-market | Selling | Sales, partnerships, marketing, customer support | Revenue | Sales force | Go-to-market 196 / 133; support 6 / 39 |

**The research titles blur.** The research-scientist and research-engineer tracks are the two ends of a spectrum, not two boxes. At one end the question is what to try; at the other, how to make it run correctly on ten thousand chips. Labs increasingly hire for both under one title. Many of OpenAI's research postings on 13 November were titled "Research Engineer / Research Scientist". Anthropic's research department is named "AI Research & Engineering". Where one experiment costs millions of dollars, running it correctly at scale is part of the research. A title alone says little about which end a role sits at; its description does.

> **Refresher — from M3 step 14: small runs predict large ones.** A scaling law is fitted to the losses of a ladder of small training runs, each with more compute than the last, and then used to predict the loss of a larger run not yet made. The prediction comes with an error, reported against a held-out rung of the ladder. A frontier run is too expensive to be the experiment, so decisions about it are made on the ladder.

> **Refresher — from M2 §7: what long context costs.** Attention scores each new token's query against the key of every earlier token, then reads their values. Per generated token, attention's arithmetic and its reads from the KV cache both grow in proportion to the context length $S$. The attention variants of M2 §7 shrink the cache stored per token. The 2026 designs also attack the sequence axis itself: they compress it, or select a small subset of earlier tokens to attend to.

## Step 7 — One idea's path through a lab

> **Evidence:** vendor (DeepSeek's releases and reports); which people did which stage is not public · **Lever:** compute

### Why

A drug candidate passes through discovery, tests in the laboratory and in animals, process scale-up, trials of increasing size, regulatory review and launch. Each stage costs many times the last. The pipeline exists to kill candidates early, while killing them is cheap.

A lab has the same problem with ideas. One simpler design puts every promising idea into the next flagship run. That fails mechanically. A flagship run costs hundreds of millions of dollars and months of calendar time. One bad idea can ruin it, ideas interact, and there are hundreds of candidates for one run a year. A second simpler design has researchers publish and product engineers implement. That fails differently. Many ideas that work at small scale stop working at large scale, need kernels that do not exist yet, need data nobody has collected, or save arithmetic without saving time on real chips. The pipeline below puts a gate between each stage, and each gate belongs to a different track.

### Operation

The stages, with the track that owns each:
1. **Propose and test small** (research scientist). Compare the idea against a **baseline**, the current recipe, in a small run that changes only the idea.
2. **Climb the ladder** (research engineer). Repeat at increasing compute. The gate: the gain holds, or grows, with scale (refresher).
3. **Make it fast** (infrastructure). Write the kernels on the target chips. The gate: the saving shows up in measured time, not only in counted FLOPs.
4. **Feed it** (data). Collect training data that exercises the idea — long documents, for a long-context idea.
5. **Commit** (pretraining team and leadership). Include it in the next flagship run. This is a one-way door: once the run starts, the choice holds for months.
6. **Teach the behaviour** (post-training). Build supervised data and reinforcement-learning environments that make the model use the new ability.
7. **Test** (evaluation and safety). The gate: better on held-out evaluations, and no new capability above a risk threshold without safeguards.
8. **Ship** (product, policy, go-to-market). Set the price and limits, and launch. Applied engineers carry customers' failures back to stage 1.

At each gated stage $s$, the idea advances only if its measured gain over the baseline exceeds its uncertainty:

$$
\text{advance at stage } s \iff \hat{\Delta}_s - z\,\hat{\sigma}_s > 0
$$

```mermaid
sequenceDiagram
    participant RS as Research scientist
    participant RE as Research engineer
    participant IN as Infrastructure
    participant DA as Data
    participant PT as Flagship run
    participant ES as Evaluation and safety
    participant PG as Product and go-to-market
    participant CU as Customers
    RS->>RE: idea beats baseline, small run
    RE->>RE: scale ladder: gain holds?
    RE->>IN: needs kernels on target chips
    IN-->>RE: measured speed-up
    RE->>DA: needs long-document data
    DA-->>RE: data mix
    RE->>PT: commit to next flagship run
    PT->>ES: checkpoint
    ES-->>PT: held-out gain, risk checks pass
    ES->>PG: release decision
    PG->>CU: price, limits, launch
    CU-->>RS: failures, via applied engineers
```

### Terms

- **baseline** — the current recipe, against which an idea is measured
- **ablation** — a run that changes one thing against the baseline and holds the rest fixed, so that any difference is the change's
- **scale ladder** — the series of runs of increasing compute in M3 step 14
- **gate** — a test an idea must pass before the next, more expensive stage
- $\hat{\Delta}_s$ — the measured gain over the baseline at stage $s$: lower loss, or a higher score on the chosen evaluation
- $\hat{\sigma}_s$ — the uncertainty of that measurement: run-to-run noise, and evaluation noise (M7)
- $z$ — how many standard errors of margin the lab demands; larger for later, more expensive stages
- **flagship run** — the largest pretraining run of a model generation (M3)
- **one-way door** — a decision that cannot be reversed without repeating its whole cost
- **post-training** — supervised fine-tuning and reinforcement learning after pretraining (M4)

### If removed

Without the gates, either good ideas never leave the research team, or flagship runs carry untested ideas and fail at the most expensive possible point. Without the return path from customers, research optimises benchmarks and misses the failures paying users meet. Without separate owners for each gate, nobody is accountable for the stages that are not research: the kernel that never got written, or the data that never got collected.

### Example

Step 6 found that DeepSeek earns only on its own API, at \$3.96 per million output tokens in peak hours. One reason it can serve a million-token context at that price is an idea whose path through stages 1–8 is unusually visible, because DeepSeek released each stage in public. The idea is **DeepSeek Sparse Attention** (DSA). A small, cheap module, the **lightning indexer**, scores every earlier token; the main attention then reads only the top $k$ of them. Which DeepSeek employees did which stage is not public. The stages are mapped to the tracks of §4.1.

| Stage | Public trace | Numbers |
|---|---|---|
| 1–2, ablation at full scale | DeepSeek-V3.2-Exp, released 29 September 2025. It was built on DeepSeek-V3.1-Terminus with the training configuration deliberately kept the same, so that sparse attention was the only change. The indexer was first trained alone with the rest of the model frozen, then the whole model was trained sparsely on about 944 billion tokens | Benchmarks matched the baseline: 85.0 against 85.0 on MMLU-Pro (Massive Multitask Language Understanding, professional version), and 79.9 against 80.7 on GPQA-Diamond (Graduate-Level Google-Proof Questions and Answers, hardest subset) (vendor) |
| 3, kernels | Open kernels for the indexer and for sparse attention were released with the model; the open serving engines vLLM and SGLang supported it on the first day | — |
| 8, price | DeepSeek cut its API prices by more than half at V3.2-Exp, and kept the rates when V3.2 became its production model on 1 December 2025 | Over 50% cut, 63 days from experiment to production model |
| 5, commit | R, released 24 April 2026, uses compressed and sparse attention at a million-token context | 207 days from first public release to flagship. At a million tokens R needs 27% of V3.2's per-token FLOPs and 10% of its KV cache (vendor). Context 7.8 times V3.2's (Step 1) |
| Beyond the lab | Z.ai's GLM-5.3 (August 2026) uses DeepSeek Sparse Attention, with an indexer selecting 2,048 tokens per query | Channel (c) of Step 2: an idea moving between labs by publication |

What the selection buys, at GLM-5.3's setting of $k = 2{,}048$:
- At a context of $S = 128{,}000$ tokens, the main attention reads $128{,}000 / 2{,}048 = 62.5$ times fewer entries than dense attention. DeepSeek cited a speed-up of up to 64 times at that length (reported).
- At $S = 1{,}000{,}000$, the factor is $1{,}000{,}000 / 2{,}048 = 488$.
- The indexer still scores all $S$ tokens, cheaply, so the total saving is smaller than these factors. That is why stage 3 measures time on real chips, rather than counting FLOPs.

---

# §5 — Reading a lab's open roles

A lab's announcements describe what it has built. Its open job postings describe what it is about to build, months before any announcement. Step 8 reads postings as evidence, with the snapshot of 13 November 2026.

## Step 8 — Reading postings as evidence

> **Evidence:** independent (Epoch AI's dataset); vendor (the labs' own job boards) · **Lever:** all five

### Why

A drug company's job advertisements show its plans before its press releases do. Postings for process engineers in a new city mean a plant. A sudden run of postings for oncologists means a cancer programme. Analysts read them for exactly that reason.

The simplest reading of a lab's postings counts them, and takes the total as a measure of the lab's size or money. It fails mechanically:
- most postings are for selling, not research;
- one datacenter site can add a hundred and more construction roles that say nothing about models;
- a posting is not a hire, and some stay open for months as standing pipelines;
- compute bought by contract creates almost no postings at all.

The next simplest reading takes postings one title at a time as announcements. That fails because a title is written to attract candidates, and research titles blur (§4.1). What carries information is the **composition** of postings — the share in each track — how it changes over time, and where it differs between labs.

### Operation

For a lab with $n_c$ open postings in category $c$ at date $t$:
1. **Composition.** The share of each category:

$$
s_c(t) = \frac{n_c(t)}{\sum_{c'} n_{c'}(t)}
$$

2. **Change.** Between two dates, $\Delta n_c = n_c(t_2) - n_c(t_1)$, and the growth factor $n_c(t_2)/n_c(t_1)$.
3. **Specialties.** List research titles that name an area the lab has not shipped a product in. Sustained hiring into such an area is a **bet**.
4. **Contrast.** Compare the compositions of two labs. Where they differ most, the labs are betting differently.
5. **Hold it as a claim.** A bet read from postings is evidence of intent, in Step 1's terms a claim. It becomes a capability only when something ships and is measured (§6).

### Terms

- **open posting** — a job advertised on a lab's board on a given date; a count of open postings is neither a count of hires nor of staff
- **standing posting** — a posting kept open continuously to collect candidates for a common role
- **taxonomy** — the set of categories postings are sorted into. Epoch's version 1.0 (October 2026) assigns categories with a language model, so individual postings can be misfiled
- $n_c(t)$ — open postings in category $c$ at date $t$; $s_c(t)$ — that category's share of the lab's total
- $\Delta n_c$ — the change in a category's count between two dates
- **composition** — the vector of shares $s_c$; it describes what kind of organisation a lab is building
- **bet** — sustained hiring into an area without a shipped product; evidence of intent, not of capability
- **recursive self-improvement** (RSI) — research on models that improve the process by which models are trained (M16); a research area that appears in OpenAI's posting titles

### If removed

Without composition, posting counts get read as size, and size as money. A lab hiring two hundred salespeople then looks like a research power, and a lab with a hundred-billion-dollar compute contract looks small. Without the contrast between labs, every lab appears to be betting on everything. Without step 5, a posting becomes a capability claim the lab never made.

### Example

Step 7 followed one idea through the tracks of §4.1. Postings show how many people two labs are hiring into each of those tracks now. DeepSeek, the lab behind R, publishes no comparable board. The snapshot recorded Epoch's counts for Anthropic and OpenAI on 18 March and 6 November 2026, grouped here into six groups of Epoch's categories:

| Group | Anthropic, 18 Mar | Anthropic, 6 Nov | OpenAI, 18 Mar | OpenAI, 6 Nov |
|---|---:|---:|---:|---:|
| Research (research and research data) | 42 (9.5%) | 62 (9.2%) | 27 (4.3%) | 39 (4.7%) |
| Safety and safeguards | 32 (7.2%) | 55 (8.2%) | 60 (9.5%) | 54 (6.6%) |
| Compute (datacenters, infrastructure, silicon) | 46 (10.4%) | 71 (10.5%) | 65 (10.3%) | 113 (13.7%) |
| Product (including ads, devices, robotics) | 37 (8.4%) | 62 (9.2%) | 109 (17.3%) | 173 (21.0%) |
| Customer-facing (go-to-market, forward-deployed, support) | 179 (40.5%) | 231 (34.3%) | 221 (35.1%) | 295 (35.9%) |
| Corporate (finance and people, security, policy) | 106 (24.0%) | 193 (28.6%) | 148 (23.5%) | 148 (18.0%) |
| **Total** | **442** | **674** | **630** | **822** |

The shares are computed with the Operation. For example, Anthropic's research share on 6 November is $62/674 = 9.2\%$.

What the composition shows:
- *Both labs hire mostly to sell and to deploy.* The customer-facing group is the largest at both, about a third of all postings. Research and safety together are $(62 + 55)/674 = 17.4\%$ of Anthropic's postings and $(39 + 54)/822 = 11.3\%$ of OpenAI's.
- *Forward-deployed engineering is OpenAI's distinctive bet.* It had 123 forward-deployed postings against 34 in research, a ratio of 3.6. Anthropic had 29 against 60, a ratio of 0.48. OpenAI is placing engineers inside customers at many times Anthropic's rate.
- *OpenAI builds hardware; Anthropic builds none.* OpenAI listed 19 silicon, 21 device, 13 robotics and 35 advertising-product postings. Anthropic listed 1, 0, 0 and 0. This is the clearest disagreement between the two labs.
- *Both are building datacenters.* Datacenter postings grew from 10 to 37 at Anthropic (3.7 times) and from 17 to 48 at OpenAI (2.8 times). Anthropic's single silicon posting fits a lab that operates sites but rents its chips from four suppliers (§1.1).
- *Anthropic's corporate group grew fastest.* It rose by 87 postings: finance and people from 56 to 101, policy, legal and communications from 27 to 55. This is consistent with preparing to list shares (its S-1 was filed on 26 October), but postings cannot show the cause.
- *Safety moved in opposite directions.* It rose from 32 to 55 at Anthropic and fell from 60 to 54 at OpenAI.

Research bets by title, from the live boards on 13 November:
- *Anthropic* (75 research postings): reinforcement-learning environments for code, cybersecurity and chip design; about eleven life-sciences roles, including antibody design, drug manufacturing and genetic medicine; interpretability (three); computer use (two); pretraining at scale.
- *OpenAI* (55 research postings): recursive self-improvement, with its own safety roles; AI for chip design; post-training for health; agents and computer use; human-data programmes.
- *SpaceXAI* (296 postings): 145, or 49%, for datacenter construction and operation in Memphis; 9 model roles; 14 temporary human-data tutors. The board mixes the model lab with the X platform and its payments business, so its composition overstates the non-model roles.
- *Google DeepMind*: no public board was found, so there is no comparable data. Absence of data is not evidence of absence of hiring.

Both labs are hiring for chip design by reinforcement learning, and for computer use. They differ on devices, robotics, advertising and forward-deployed engineering. Each of these bets is a claim until it ships.

Postings also do not measure money. Anthropic's \$120.5 billion compute contract with SpaceXAI (§1.1) shows up, at most, in 37 datacenter postings. The money a lab commits and the people it hires answer different questions.

---

# §6 — Shipping versus announcing

A model that has been announced is a promise. A model that has shipped is something outside the lab can use and measure. Labs blur the two, and so does coverage of them. Step 9 is a test that separates them; §6.1 applies it to the last twelve months.

```mermaid
stateDiagram-v2
    [*] --> Announced
    Announced --> RestrictedPreview: vetted users only
    Announced --> PublicPreview: anyone, labelled preview
    Announced --> Slipped: stated date passes
    Slipped --> Announced: new date given
    Announced --> Superseded: successor ships instead
    RestrictedPreview --> GenerallyAvailable
    PublicPreview --> GenerallyAvailable
    GenerallyAvailable --> Suspended: access withdrawn
    Suspended --> GenerallyAvailable: access restored
    GenerallyAvailable --> Deprecated
    Superseded --> [*]
    Deprecated --> [*]
```

## Step 9 — The shipping test

> **Evidence:** the release record itself: price pages, model identifiers, weight files, evaluators' reports · **Lever:** distribution

### Why

A drug company's pipeline release says that trial results are expected next year. That drug is not on the market. A drug is on the market when it has been approved, carries a label stating what it is for and what it costs, can be dispensed by pharmacies to patients who were not hand-picked, and doctors outside the company can prescribe it and report what it does. Some drugs reach patients only through restricted distribution programmes. They have launched, but most doctors cannot prescribe them.

AI models need the same distinctions. The simplest scheme dates a model by its announcement. That credits models that never shipped: Gemini 3.5 Pro was announced in May and never released (§6.1). The opposite simple scheme dates a model by when it loses its "preview" label. That fails too. R's preview had downloadable weights, a price list and an independent evaluation within a week, while some "launched" models reached only a vetted list of users.

### Operation

Five checks, for a model $M$ at date $t$:
1. **Access.** Can someone outside the lab, not individually selected, use $M$ at $t$, through a public API, a paid app tier or downloadable weights?
2. **Terms.** Are its price and limits, or its licence, published?
3. **Identity.** Does a fixed identifier — a dated model name or a weight file — pin down exactly which model is being used?
4. **Measurement.** Has a third party measured it (Step 1)?
5. **As described.** Does the version available have the properties announced for it, such as context length and modalities?

$$
\text{shipped}(M, t) = C_1 \wedge C_2 \wedge C_3, \qquad \text{shipped and verified}(M, t) = C_1 \wedge C_2 \wedge C_3 \wedge C_4 \wedge C_5
$$

Each check is re-run on its own schedule. A shipped model can be suspended, and its terms or identity can change under the same name.

### Terms

- $C_1 \dots C_5$ — the five checks, each true or false at date $t$; $\wedge$ — "and"
- **announcement** — a statement that a model exists or will exist; it passes none of the checks by itself
- **preview** — a release labelled as not final; a **public preview** can pass $C_1$–$C_3$, while a **restricted preview** fails $C_1$
- **general availability** (GA) — the label for a final release, offered to all paying customers
- **model identifier** — the name an API call uses, such as `deepseek-v4-pro`. A dated identifier, such as `DeepSeek-V4-Pro-0813`, names one fixed model; an undated alias can point to different models over time
- **slip** — a stated release date passing without a release
- **superseded** — announced, never shipped, and replaced by a later model
- **suspended** — shipped, then withdrawn from some or all users

### If removed

Roadmaps get built on announcements. Lags get computed from announcement dates (Step 3), and the same capability gets counted twice: once when announced and again when shipped. A score measured under one identifier gets attached to whatever the same name points to later.

### Example

Step 8 read bets from postings, which are claims about the future. R's own record shows how a release moves through the checks:

| Date | Event | $C_1$ | $C_2$ | $C_3$ | $C_4$ | $C_5$ |
|---|---|:-:|:-:|:-:|:-:|:-:|
| 24 Apr | Preview: API, MIT weights and technical report on one day | ✓ | ✓ | ✓ | — | 1M context claimed |
| 1 May | CAISI's evaluation of the preview | ✓ | ✓ | ✓ | ✓ | Parity claim false at that strength (Step 3) |
| Late June | DeepSeek emails API users that the final release will come in mid-July | | | | | |
| 31 Jul | V4-Flash reaches GA; DeepSeek says the Pro API is unchanged, with its final release to follow soon | | | | | |
| 12–13 Aug | The `deepseek-v4-pro` name switches to `DeepSeek-V4-Pro-0813`; GA weights published | ✓ | ✓ | changed | — | |
| 16 Aug | Peak and off-peak pricing replaces the flat rate (Step 5) | ✓ | changed | ✓ | | |

What the table shows:
- *The preview shipped on day one.* It passed the three shipping checks on 24 April, and was verified a week later.
- *General availability slipped by about four weeks*, from the promised mid-July to 13 August. The preview served as R's only version for 111 days.
- *The name moved.* A call to `deepseek-v4-pro` on 12 August and on 14 August reached different models. CAISI's scores belong to the April preview, not to the August version.
- *The terms moved.* The output price under the same name rose from \$0.87 to \$3.96 in peak hours.
- *Coverage got it wrong.* At least two aggregator sites reported that R went to general availability on 17 and 20 July. DeepSeek's own 31 July note said the Pro API was unchanged. Only the first-party record settles a release date.

## §6.1 — The last twelve months

The cases below are the main announcements and releases of the twelve months to 13 November 2026, each tested with Step 9 as of that date. Every state is from the lab's own pages, its filings or an evaluator, except where marked reported.

| Case | What was announced | What happened | State on 13 Nov | First failing check |
|---|---|---|---|---|
| Gemini 3.5 Pro | 19 May: "give us until next month" | Gemini 3.5, 3.6 and 3.7 Flash shipped; Pro was reported to have missed internal targets; Gemini 4 Argon came instead | Superseded | $C_1$ |
| Gemini 4 Argon | 30 September, for vetted cyber defenders only | General availability on the paid API, in apps and on Vertex AI, 13 October | Generally available. The introductory \$2 / \$10 price rises to \$4 / \$20 on 1 December | — |
| Grok 5 | Late 2025; then the first quarter of 2026; then the second quarter; then "within 2026" | On 10 November Musk wrote that Grok 5 should exceed Opus 5.5, perhaps in two or three months; no date was given | Slipped repeatedly; no date | $C_1$ |
| R, DeepSeek-V4-Pro | Preview 24 April; final release promised for mid-July | General availability 13 August | Generally available, after a four-week slip; identity and terms changed under one name | — |
| Kimi K3 | API 16–17 July; weights promised by 27 July | Weights posted on 26–27 July | Shipped on time | — |
| GLM-5.3 | API 14 August; weights promised in two weeks | Weights posted 28 August | Shipped on time | — |
| Mistral Large 4 | API preview 6 October; weights promised by the end of October | Weights posted 29 October. The active-parameter figure on Mistral's page changed from 49 billion to 52 billion, which the model card explains as excluding or including the embedding and output layers | Shipped on time | — |
| Muse Spark Open | April: Muse Spark closed. August: weights of Muse Spark 1.2 promised "in the coming weeks" | Weights released 15 October as Muse Spark Open, about two months later. Meta's full evaluation report was still to come | Shipped late, under a new name, with a conditional licence | — |
| Claude Fable 5 and Mythos 5 | Released 9 June | Access suspended for foreign nationals on 12 June by a Commerce Department directive; restored 1 July | Generally available (Fable); restricted (Mythos) | — |
| Siri AI, on Apple Foundation Models built with Gemini | Promised for around March, with iOS 26.4 (reported) | Developer beta 8 June; released with iOS 27, 14 September | Shipped, after a six-month slip | — |
| OpenAI's first device | "Second half of 2026" (January) | A court filing in February: it will not ship to customers before the end of February 2027 | Slipped | $C_1$ |
| Stargate Abilene expansion | Up to 600 megawatts (MW) more near the Abilene campus (September 2025) | Dropped in March 2026 (reported); the original 1.2-gigawatt (GW) campus continues | Withdrawn | — |
| OpenAI's largest planned training run | — | Put on indefinite hold, announced 19 August (§1.1) | Held | — |
| Safe Superintelligence | A first model said to be imminent (August, an investor) | No model, API, product or paper | Nothing shipped | $C_1$ |

The cases have a shape:
- *Open weights with dated promises shipped on time.* Kimi K3, GLM-5.3 and Mistral Large 4 all met their stated dates. A weight file is a fixed artefact, finished before it is promised.
- *Closed flagships slipped or were superseded.* Gemini 3.5 Pro never shipped; Grok 5 has missed every target. A closed flagship's date depends on a training run's outcome, which the lab does not control when it announces the date.
- *Hardware and infrastructure slip most.* The device, the datacenter expansion and Siri all moved by months or were dropped.
- *Restricted first, general later, is now common.* Gemini 4 Argon, GPT-6 Astra and Anthropic's Mythos tier all went first to vetted users (§1.1). On the day of such a launch, $C_1$ fails for almost everyone.
- *Shipped does not mean fixed.* R's identity and price changed under one name, and Fable 5 was suspended three days after release.

---

# Common misconceptions

**"The best lab is the one at the top of the leaderboard."** A leaderboard position records a date and five measurement choices, at least some of them made by the lab reporting the score (M7). The top position changes hands every few weeks. What distinguishes labs over longer periods is what they own and what they can measure: chips, clusters, distribution, published weights (Step 1, §1.1).

**"Open-weight means open source."** Downloadable weights say nothing about what the licence permits or what else was released. Six of the fourteen leading open releases tabled in Step 4 carry conditions, and only two release their training data. Open source in the Open Source Initiative's sense needs a permissive licence plus enough code and data information to rebuild the model (Step 4).

**"Chinese open models are at parity" — or — "they are eight months behind."** Both figures were measured, on the same model, in the same month. The lag depends on the tasks, on which closed models count as available, on which release date is used, and on domain weights. For R it ranged from two months (DeepSeek's own benchmarks) to eight (CAISI's held-out suite). For GLM-5.3 on cyber tasks it was four months by CAISI's measure and six to seven by Epoch's (Step 3).

**"Distillation causes the lag," or "without distillation open models would be level."** The frontier's compute lead causes the lag; distillation shortens it. Distilled data is the right size to shape post-training and far too small to replace pretraining: 12 million exchanges of 5,000 tokens each would be about 0.18% of R's pretraining tokens. How much any specific model gained from closed-model outputs has not been independently measured (Step 2).

**"Export controls have failed," or "export controls have stopped China."** Neither. The controls capped chips, and Chinese labs answered with designs that need less arithmetic and memory per token, leading the open-weight field on volume, price and openness. The shortfall shows at the most capable tier and in revenue. Since 2026 the constraint has also had a second gate: Beijing held back chips Washington had licensed (Step 5, §2.2).

**"Sparse mixture-of-experts is a Chinese design."** Chinese labs adopted it earliest and went furthest: R activates 3.06% of its parameters per token. But the Western open models of late 2026 activate 4–5%, inside the Chinese range. Sparsity is cheaper for everyone (Step 5).

**"A high gross margin means a lab is profitable."** Anthropic's margin on serving was 85.5% over nine months of 2026, and its operating margin was −3.8%. Training compute is booked outside cost of revenue, and staff and sales cost another 47% of revenue (§1.1, Step 6).

**"The lab that trains a model captures its value."** For closed models the lab collects the token revenue, though its operating margin is near zero while it grows. For open weights under MIT or Apache 2.0 the lab receives nothing when a host sells its tokens. Operating profit concentrates at the chip layer: 66% at Nvidia in the quarter to July 2026 (Step 6).

**"A lab's open postings show where it is putting its money."** Postings show composition and intent. A \$120.5 billion compute contract appears as at most a few dozen datacenter postings, while two hundred sales postings say nothing about research. Read shares, changes and contrasts, not totals (Step 8).

**"Research scientists and research engineers do different jobs."** They are two ends of one spectrum, from what to try to how to make it run at scale. Labs increasingly post both under one title (§4.1).

**"'Preview' means not shipped; 'launched' means available."** R's preview had weights, a price and an independent evaluation within a week of release. Gemini 4 Argon's launch reached only vetted cyber defenders for its first two weeks. Shipping is tested by access, terms and identity, not by the label (Step 9).

**"A model name identifies a model."** An undated API name can point to different models over time. `deepseek-v4-pro` reached the April preview until 12 August and the August version after it, and its peak output price rose from \$0.87 to \$3.96 under the same name. A score belongs to a dated identifier (Step 9).

**"Hiring data, release dates and prices from model-tracker sites are reliable."** Several aggregator sites reported that R reached general availability in July. DeepSeek's own note of 31 July said the Pro API was unchanged. Secondary sources also disagreed on Anthropic's margin by forty points until the filing was read. Only first-party records — filings, price pages, model cards, weight files, evaluators' reports — settle such facts (Step 9, §1.1).

---

# Summary

1. Five frontier labs set the closed frontier in November 2026: OpenAI, Anthropic, Google DeepMind, Meta Superintelligence Labs and SpaceXAI. Each keeps its strongest weights private and sells access by the token.
2. A lab's claim is technical if a property, a mechanism and an observable can be named, verified if a third party has measured the observable, and marketing otherwise.
3. The labs' durable technical differences are in what they own: Google's chips, SpaceXAI's cluster rented to others, Anthropic's ability to run on four chip families, OpenAI's datacenters and chip programme, Meta's distribution in its own apps.
4. Anthropic's filing shows an 85.5% margin on serving, all compute at 56.6% of revenue, and an operating margin of −3.8% over nine months of 2026. Most of its \$104 billion net loss is a non-cash revaluation of financing instruments.
5. The strongest open-weight models of 2026 come from Chinese labs, which took about 69% of OpenRouter's tokens in mid-September. Open weights carried far more tokens than spend: 29% of tokens and under 4% of spend on Vercel's gateway in June.
6. Open labs follow the frontier through a catch-up loop: their own pretraining, distillation from four channels, then their own reinforcement learning. Only the closed-API channel is forbidden by its providers' terms, and the allegations about it are vendor- and government-sourced and contested.
7. Distillation data can shape post-training but is far too small to replace pretraining, so the floor under the lag is set by compute.
8. The lag depends on the measurer: for R, two months by DeepSeek's chosen benchmarks, eight by CAISI's held-out suite. Epoch's average across open models in early 2026 was four months.
9. On CAISI's scale, 400 points mean ten times the odds of solving a task. R's 460-point gap to GPT-5.5 means it succeeds 6.6% of the time on tasks GPT-5.5 solves half the time. R is statistically indistinguishable from GPT-5.4 mini.
10. "Open" has two axes: what the licence permits (A0–A3) and which artefacts are released (B1–B4). Most leading open releases are permissive by count, but five of the seven largest released since July carry conditions, mostly aimed at large hosts.
11. Chinese labs have achieved the open-weight lead, the lowest prices, the largest open models and cheap post-training. They have not reached the frontier, revenue in proportion to use, or demonstrated frontier pretraining on domestic chips.
12. Export controls shaped Chinese architecture toward low active fractions, low-precision formats, small KV caches and portable kernels. R needs 32.7 times less arithmetic per token than a dense model of its size, but still 1.6 TB of memory at 8 bits.
13. Price can carry a scarcity premium. R's launch list price was 3.3 times Flash's per unit of arithmetic, and its peak-hour pricing from August reflects scarce serving capacity.
14. Following a dollar down the layers, operating profit sits at the chip vendor (66% at Nvidia), the closed lab runs near break-even, and the application keeps a few cents. For open weights, the serving revenue goes to hosts.
15. A frontier lab's tracks are research science, research engineering, infrastructure, data, evaluation, safety, policy, product, applied and forward-deployed engineering, and go-to-market. Each has its own output and its own bar.
16. An idea reaches a product through gated stages of increasing cost — a small test, a scale ladder, kernels, data, commitment to a flagship run, post-training, evaluation and release. DeepSeek Sparse Attention took 207 days from experimental release to R.
17. Postings are read by composition, change and contrast. In November 2026 about a third of Anthropic's and OpenAI's postings were customer-facing. OpenAI was hiring forward-deployed engineers at 3.6 per research posting, against Anthropic's 0.48, and was hiring for hardware while Anthropic was not.
18. A model has shipped when outsiders can use it, on published terms, under a fixed identifier. It is verified when a third party has measured it and it matches what was announced.
19. In the year to November 2026, open-weight releases with dated promises shipped on time, closed flagships slipped or were superseded, and hardware and infrastructure slipped most.

---

# Reading

Ordered by value. Each URL was checked to resolve when this chapter was written.

- NIST Center for AI Standards and Innovation, *CAISI Evaluation of DeepSeek V4 Pro*, 1 May 2026. https://www.nist.gov/news-events/news/2026/05/caisi-evaluation-deepseek-v4-pro
  Steps 1 and 3 in a government evaluator's own words: the pre-committed suite, the two held-out benchmarks, the IRT Elo table, the lag figure and the cost comparison. Short. Needed before the exercises.
- Anthropic, PBC, *Form S-1/A, Amendment No. 2*, filed 10 November 2026. https://www.sec.gov/Archives/edgar/data/2130357/000162828026072484/anthropicpbc-sx1ax2.htm
  §1.1's and Step 6's numbers at their source: the statements of operations, the run-rate definition, the compute arrangements and the governance section. Long; read the summary financial data and the governance section. Needed before exercise 1.
- Epoch AI, frontier-lab hiring dataset, open roles by category (CSV, updated weekly). https://epoch.ai/data/frontier_lab_hiring_open_roles_by_category.csv
  Step 8's data. Columns: date, lab, category, subcategory, open postings. Needed before exercise 2.
- The labs' job boards, read as evidence: Anthropic's at https://boards-api.greenhouse.io/v1/boards/anthropic/jobs and OpenAI's at https://api.ashbyhq.com/posting-api/job-board/openai
  The titles behind Step 8's research bets. Needed before exercise 2.
- Edwards & Emberson (Epoch AI), *Open models lag state-of-the-art closed models by 4 months*, 29 May 2026. https://epoch.ai/data-insights/open-closed-eci-gap
  Step 3's second measurer and its method. Short.
- NIST CAISI, *CAISI's Assessment of Z.ai's GLM-5.3 Cyber Capabilities*, 17 September 2026. https://www.nist.gov/news-events/news/2026/09/caisis-assessment-zais-glm-53-cyber-capabilities
  The same lag question in one domain, with CAISI's statement of its scale (400 points = 10× odds). Short.
- OpenRouter, *The Token State of Play* (Inferred, edition 1), 22 September 2026. https://openrouter.ai/data/newsletter/the-token-state-of-play
  §2.1's usage figures, and the split between tokens and spend. Short.
- DeepSeek-AI, *DeepSeek-V3.2-Exp* repository and report, 29 September 2025. https://github.com/deepseek-ai/DeepSeek-V3.2-Exp
  Step 7's idea at its first public stage: the controlled comparison with V3.1-Terminus and the released kernels. Short.
- Open Source Initiative, *The Open Source AI Definition 1.0*, October 2024. https://opensource.org/ai
  Step 4's reference point for "open source". Short.
- ChinaTalk, *MOFCOM's new AI rules*, October 2026. https://chinatalk.media/p/mofcoms-new-ai-rules
  Announcement No. 48 in detail: registration, the open-source exclusion and the API exclusion. Medium. M15 takes the policy further.

---

# Objectives coverage

| # | Objective | Discharged by |
|---|---|---|
| 1 | Each frontier lab's technical differentiation, distinguished from its marketing | Step 1 (the test); §1.1 (five profiles, each with technical and marketing differentiation, business model and capital structure, plus the side-by-side table); §1.2, §1.3 |
| 2 | The open-weight ecosystem's structure and the distillation lag `[CONTESTED]` | §2.1 (who publishes, four roles, who uses, who pays); Step 2 (the catch-up loop, four channels, the allegations); Step 3 (measuring the lag, three measurers, four choices, competing explanations); Step 4 (what "open" means) |
| 3 | What Chinese labs have and have not achieved; the role of export controls `[CONTESTED]` | §2.2 (achieved / not achieved, by evidence class); Step 5 (two gates, three quantities, R's arithmetic, prices as evidence, active fractions across labs, supply status); Step 3 (the lag) |
| 4 | How a frontier lab organises work, and what each track does day to day | §4 (organisation diagram); §4.1 (ten tracks: purpose, day to day, judged by, postings; the research-title spectrum); Step 7 (one idea through the tracks) |
| 5 | Which research areas labs are hiring into, and what that reveals about their bets | Step 8 (composition, change, specialties, contrast; the two-lab table; research titles at three labs; agreements and disagreements; postings versus capital) |
| 6 | Shipping versus announcing, with examples from the last twelve months | Step 9 (five checks, state diagram, R's record); §6.1 (fourteen cases and their pattern) |

---

# Sources and numbers

**Conflict of interest.** This chapter was written by Claude, a model made by Anthropic. Anthropic is one of the five frontier labs profiled and the main accuser in Step 2's distillation allegations. Anthropic's figures are taken from its SEC filing rather than its announcements; its allegations are reported as allegations, labelled `[CONTESTED]`.

**Evidence classes used.** *Filing*: a document filed with a regulator (SEC forms, quarterly reports). *Independent*: a third party's own measurement (CAISI, UK AISI, Epoch AI, Artificial Analysis, OpenRouter's and Vercel's routing data). *Vendor*: the lab's own statement, model card or price page. *Reported*: journalism or aggregators, not confirmed by a primary source. All dates are 2026 unless stated.

**R, DeepSeek-V4-Pro.**
- 1.6T total / 49B active parameters; 1M-token context; MIT licence; pretrained on 33T tokens. DeepSeek model card and technical report, 24 April (vendor; parameter counts verified in the weight files). Active fraction 3.06%, FLOPs per token $9.8 \times 10^{10}$, and 1.6 TB at 8 bits are computed from these.
- 27% of per-token FLOPs and 10% of KV cache relative to V3.2 at 1M context: DeepSeek's report as summarised by Hugging Face (vendor).
- Prices per million tokens. Launch list \$1.74 input / \$3.48 output, the prices CAISI used. A 75% discount to \$0.435 / \$0.87, declared permanent on 23 May (Reuters, reported). From 16 August: \$1.32 / \$3.96 peak and \$0.66 / \$1.98 off-peak. V4-Flash \$0.14 / \$0.28 until 16 August, then \$0.44 / \$1.32 peak. DeepSeek pricing page, as recorded in several trackers (vendor). Concurrency caps of 500 (Pro) and 2,500 (Flash): DeepSeek's pricing page (vendor). "Constraints in high-end compute capacity": DeepSeek, quoted by Reuters, April (reported).
- Hosts' listings for the August version, \$1.90–\$4.95 per million output tokens, 12 August: modelcompare.dev (reported; prices change daily).
- General availability: final release promised for mid-July in an email to API users at the end of June (TechNode, 30 June, reported). V4-Flash GA 31 July with the Pro API "unchanged" (DeepSeek release note, vendor). Pro switched to `DeepSeek-V4-Pro-0813` on 12–13 August (DeepSeek documentation and OpenRouter, vendor).
- Huawei-led report of full-parameter post-training of the V4 family on Ascend at 34.22% MFU, 22 July: the consortium's own measurements. Statements that V4-Pro was probably pretrained mainly on Nvidia hardware: Liu Zhiyuan (Tsinghua) to MIT Technology Review (reported). `[CONTESTED]`

**CAISI and other evaluators.**
- R's evaluation, 1 May: 16 benchmarks fitted across 35 models with a 1PL IRT model, 9 reported, 2 held-out. Elo: GPT-5.5 1260 ± 28, Opus 4.6 999 ± 27, R 800 ± 28, GPT-5.4 mini 749 ± 46. Lag about 8 months; DeepSeek's self-reported comparison about 2 months. Per-benchmark accuracies as quoted in Step 3 (independent). The odds ratios and success rates in Step 3 are computed from these with CAISI's stated scale.
- GLM-5.3 cyber assessment, 17 September: lag about 4 months; "a 400-point increase equates to a 10x increase in the statistical odds of solving tasks" (independent).
- Kimi K3 preliminary assessment, UK AISI with CAISI, 23 July: 32% on ExploitBench against GLM-5.2's 24%; no exploit achieving arbitrary code execution. The comparison figure of about 20 of 41 for top US models is a secondary summary (reported).
- UK AISI, four to seven months for leading open models on offensive cyber tasks, July (independent, as cited by the Cloud Security Alliance).
- Epoch AI: a four-month lag (8 ECI points) between January and 28 May; three months over January 2023 to October 2025; open-weight cyber lag of 6–7 months for GLM-5.3 on its Cyber ECI (independent).
- Arena: a 29-point gap between the best closed and best open models, September (independent, as reported). The 54% preference is computed with the chess convention.
- Artificial Analysis Intelligence Index v4.3.2, late September: MiMo-V2.6-Pro 46, GLM-5.3 45, Kimi K3 44; the best closed models 53–58 (independent, as reported; the index is revised often and points do not carry across versions).

**Open-weight releases (§2.1, Step 4, Step 5).** Parameter counts, dates and licence terms from each model card and licence file (vendor, verifiable in the files): Kimi K3 (2.8T / 104B; API 16–17 July, weights 26–27 July; Kimi K3 License); GLM-5.3 (753B / ~40B; API 14 August, weights 28 August; GLM-5.3 licence) and GLM-5.3-Flash (320B / 18B, MIT, 26 August); Qwen3.8-Max (2.4T / 95B, 17 August per CNBC, reported; Qwen3.8-Max licence); MiniMax-M3 (428B / ~23B; 1 and 7 June; community licence); MiMo-V2.6-Pro (1.02T / 42B; 21 September; MIT; reinforcement-learning run \$2.62 million, under six days, vendor); Muse Spark Open (816B / 42B; 15 October; Muse Model License); Mistral Large 4 (~1T / 49B, 52B with embeddings; preview 6 October, weights 29 October; Mistral Ecosystem Open-Weight License); Inkling (975B / ~41B; 15 July; Apache 2.0); Beam (501B / 23B; 16 October; Apache 2.0); Nemotron 3 Ultra (550B / 55B; 4 June; OpenMDW 1.1); Nemotron 3.5 Lightning (30B / 3B; 11 August; data released); Olmo 3 (November 2025) and Olmo Hybrid (March 2026), Apache 2.0, data released. DeepSeek-V3: 671B / 37B (M2).

**Usage and money.**
- OpenRouter: open-weight token share above 50% from April, peak 79% in early July, above 62% since; 72% open-weight and 69% Chinese labs in the week of 14 September (independent; OpenRouter's own routing data, 22 September).
- Vercel AI Gateway: open-weight 29% of tokens and under 4% of spend, June (independent, as reported).
- Hugging Face downloads: Chinese-origin 41%, US-origin 36.5%, February 2025 – February 2026 (reported).
- Reflection AI, about \$4.7 billion raised (PitchBook, reported).
- Nvidia, quarter to 26 July 2026: revenue \$96.2 billion; data center \$89.0 billion; gross margin 75.0%; operating income \$63.7 billion; third-quarter guidance \$108 billion with no China data-center compute revenue (filing; press release of 26 August).
- Anthropic, nine months to 30 September 2026 (unaudited, in an SEC filing): revenue \$33,242M; compute and infrastructure \$18,808M; cost of revenue \$4,812M; total operating expenses \$34,502M; operating loss \$1,260M; change in fair value \$94,324M; net loss \$104,039M. Run-rate about \$81 billion on 31 October. Up to \$120.5 billion of compute from SpaceXAI into 2029. S-1/A No. 2, 10 November (filing). Other operating costs as 47.2% of revenue are computed from these.
- Cursor: about \$4 billion of annualised revenue in June; "slight gross-margin profitability" in April (reported). The application margin of 0.05 in Step 6 is an illustrative assumption `[ESTIMATE: 0–0.10]`.

**Distillation allegations (Step 2) `[CONTESTED]`.** Anthropic, February 2026 (about 24,000 accounts, over 16 million exchanges); Anthropic letter to US senators, made public 25 June (28.8 million exchanges, about 25,000 accounts, 22 April – 5 June); CISA–FBI–NSA joint advisory, 8 September; MOFCOM response, 9 September; Anthropic threat-intelligence report, 10 September (nearly 200 million exchanges across five campaigns; Alibaba over 151 million, Moonshot over 23 million, DeepSeek over 12 million). All vendor or government; none independently audited or tested in court. Alibaba denies the allegations. The 5,000-tokens-per-exchange figure is an illustrative assumption. R1's roughly 800,000 distillation samples: M4 step 28.

**Export controls and supply (Step 5).** US rule allowing licensed H200 sales, 13 January (government rule, via reporting). No H200 shipped by mid-May (Reuters, reported). About 10,000 each to ByteDance and Tencent by August (Financial Times, reported). About 600,000 H200s stored in Hong Kong, and an eight-chip H200 server at over 6 million yuan (Reuters, 5 November, reported). China shipments under 1% of Nvidia's data-center revenue in the July quarter (filing commentary). Over 3 million RTX PRO 5500 ordered (Reuters, 20 October, reported). TrendForce projection of nearly 90% domestic share (reported). MOFCOM and Ministry of Science and Technology Announcement No. 48, 16 October, with comments to 15 November; DeepSeek and MiniMax registered by 23 October (government notice; registration reported).

**Hiring (Step 8).** Epoch AI frontier-lab hiring dataset, taxonomy v1.0, scrape dates 18 March and 6 November 2026, published with a seven-day delay (independent; categories assigned by a language model). Job boards read on 13 November 2026: Anthropic (Greenhouse, 672 postings), OpenAI (Ashby, 836), xAI/SpaceXAI (Greenhouse, 296); Google DeepMind not found (vendor). The full snapshot is in `M13-Labs-Ecosystem/hiring_snapshot_2026-11-13.md` in this project.

**Step 7.** DeepSeek-V3.2-Exp, 29 September 2025; training configuration aligned with V3.1-Terminus; dense warm-up then about 944B tokens of sparse training; MMLU-Pro 85.0 vs 85.0, GPQA-Diamond 79.9 vs 80.7; API prices cut by more than 50%; V3.2 on 1 December 2025 (vendor). GLM-5.3's indexer selecting 2,048 tokens per query: its model card on Nvidia's catalogue (vendor). "Up to 64×" at 128k: reported.

**§6.1 cases.** Gemini 3.5 Pro: Google I/O, 19 May; Bloomberg on missed targets, July (reported); Google model pages. Gemini 4 Argon: announced 30 September; GA 13 October; pricing through 30 November (vendor). Grok 5: Musk's statements, November 2025 – 10 November 2026 (vendor statements, as reported). Kimi K3, GLM-5.3, Mistral Large 4, Muse Spark Open: model cards and announcements (vendor). Fable 5 and Mythos 5: Anthropic's statement on access (vendor). Siri AI: Apple, 8 June and 14 September (vendor); the earlier iOS 26.4 target (Bloomberg, reported). OpenAI device: court filing, February 2026 (filing, as reported by Wired and Business Insider). Stargate Abilene expansion: Bloomberg and Reuters, 6 March (reported; Oracle disputed the coverage). OpenAI's training hold: OpenAI, 19 August (vendor). Safe Superintelligence: absence of any release, checked 13 November.

---

# Next chapter

M14 — Startups & White Space: where a new company could be built in this ecosystem, read from adoption data rather than fashion.
