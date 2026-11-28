# M14 — Startups & White Space

**Abstract.** This chapter is a procedure for answering one question with evidence: *where could a new AI company be built, and why has nobody built it yet?* It reads three public signals (an accelerator's requests and batch, its company directory, and quarterly funding reports) to locate where founders and capital are already concentrated. It reads two kinds of adoption data, government surveys and payment records, which disagree by a factor of two to three, and says which to trust for which question. It then runs an explicit six-stage filter over sectors to produce candidate spaces, diagnoses why each candidate is unserved, and ends in a written thesis with a stated falsifier. The arithmetic throughout is the arithmetic of labour costs, token prices, and margins. No machine-learning mechanism beyond what earlier chapters established is used.

**Why this matters.** Most startup ideas in AI are chosen by fashion: what the last batch built, what a well-known investor posted, what demoed well. Fashion produces crowding, and crowding destroys margins faster in this field than in most, because every entrant buys the same models at the same per-token price. A filter run on data finds spaces that fashion skips, and the same filter, run honestly, also kills most ideas before money is spent on them.

**What you will be able to do**

1. Describe the arc of AI startup formation from roughly 2023 to now and explain what drove each shift.
2. Taxonomise what AI startups actually sell into a small number of categories and place any company in one.
3. Read an accelerator batch, a requests-for-startups list, and a quarterly funding report as evidence, and identify where the herd is.
4. Cite the primary sources on AI adoption by sector, explain why they disagree by a factor of two, and say which measurement to trust for which question.
5. Derive candidate white space from data using an explicit filter, and defend why each candidate is unserved.
6. Distinguish "unserved because nobody tried" from "unserved for a structural reason," and name the recurring structural reasons.
7. Write an investable thesis for a specific space and state what would falsify it.

**Prerequisites.** M3 (what a training run costs and why), M5 (per-token pricing), M6 (verifiers as the binding constraint), M7 (confidence intervals), M8 (what an agent is), M11 (what made the non-language areas work), M12 (unit economics for a company that buys tokens), M13 (who captures value at which layer). Each result used is restated in a refresher box immediately before it is used.

**Scope boundary.** This chapter does not cover how compute is financed or why lab margins differ from software margins (M12), the census of labs and their technical differentiation (M13), the mechanisms of non-language systems (M11), regulation, liability law and human factors in depth (M15), or how to build and evaluate an application (M10, M7). It uses one result from each, restated, and points to the owning chapter for the rest.

**Labels and flags.** `[CONTESTED]`, `[SPECULATIVE]` and `[ESTIMATE]` mark claims whose status changes how they should be held; unlabelled means established. Two flags recur on steps:
- **Source class:** what kind of record a number comes from: government statistics, payment records, a vendor-run survey, a company directory, a funding database, or a company's own disclosure. Each kind counts something different.
- **Interested party:** the source of a number earns money from how that number is read. The number is not thereby wrong, but it is held at arm's length. This chapter's author is a model made by Anthropic; every Anthropic figure carries this flag.

---

## The short version

```mermaid
flowchart LR
    S["Public signals:<br/>requests, batches,<br/>funding reports"] --> H["Herd map:<br/>where everyone is"]
    A["Adoption data:<br/>surveys vs payments"] --> G["Adoption gaps:<br/>where AI is not used"]
    L["Labour statistics:<br/>who does what, at what wage"] --> F
    H --> F["Six-stage filter"]
    G --> F
    M["Non-language areas<br/>(M11)"] --> F
    F --> C["Candidate spaces"]
    C --> D["Why unserved?<br/>untried vs structural"]
    D --> T["Thesis +<br/>falsifier"]
    T --> X["Adversarial check:<br/>who else is here?"]
    X -->|"several, unanswered"| F
```

A new company has to be built somewhere: in some industry, for some buyer, doing some job. The question is how to choose that place with evidence rather than by fashion.

The procedure has three inputs. The first is where everyone else is going. Accelerators publish what they want to fund, list the companies they did fund, and funding databases report where the money went each quarter. Read together, these show where founders and investors are crowded. Crowded places can still be good places, but a new entrant there must explain why it wins against everyone already present.

The second input is where AI is and is not being used. Two kinds of measurement exist. Government surveys ask businesses whether they use AI. Payment records count which businesses actually pay an AI vendor. They disagree by a factor of two to three on how much adoption there is, but they agree closely on which industries lead and which lag. The lagging industries are where to look.

The third input is where the money in work is: which jobs employ many people at high wages, so that doing that work faster or cheaper is worth a lot.

A six-stage filter combines the three. It asks, in order: is there a large pool of labour spending; can the work be checked cheaply; does the data exist; is a mistake survivable; is adoption low; and is there something structural stopping anyone from serving it. What survives is a candidate.

A candidate that nobody serves is either a gap nobody has tried, or a gap that something real is blocking. The difference decides whether to build now, later, or never. The output is a written thesis that names who pays, why now, why the existing vendors and the model providers will not take it, and the specific observation that would prove the thesis wrong.

---

## The system

```mermaid
graph TD
    subgraph Signals["Where the herd is"]
        RFS["Requests for Startups<br/>(stated intent)"]
        DIR["Company directory<br/>(what was funded)"]
        FUND["Quarterly funding reports<br/>(where capital went)"]
    end
    subgraph Adoption["Where AI is used"]
        SUR["Government survey<br/>(BTOS)"]
        SPD["Payment records<br/>(spend indices)"]
        VND["Vendor usage and<br/>vendor surveys"]
    end
    OEWS["Labour statistics<br/>(employment x wage)"]
    TAX["Taxonomy of what<br/>startups sell"]
    FIL["Six-stage filter"]
    BLK["Blocker diagnosis"]
    THE["Thesis"]
    FAL["Falsifier"]
    ADV["Adversarial check"]
    RFS --> HERD["Herd map"]
    DIR --> HERD
    FUND --> HERD
    SUR --> GAP["Adoption picture"]
    SPD --> GAP
    VND --> GAP
    TAX --> HERD
    HERD --> FIL
    GAP --> FIL
    OEWS --> FIL
    FIL --> BLK
    BLK --> THE
    THE --> FAL
    THE --> ADV
```

The system is a **white-space analysis**: a repeatable procedure that turns public data into a short list of places where a new company could be built and that are not currently served. *White space* is the investors' name for such a place: a market that should exist on the evidence, with no one occupying it. The *herd* is the opposite: the set of spaces where founders and capital are already concentrated. Every component below either locates the herd, locates the gaps, or tests whether a gap is real.

**Requests for Startups (RFS).** An *accelerator* is an investor that funds many very young companies at once, in a fixed-length programme called a *batch*, in exchange for a small share of each. The best-known is Y Combinator (YC), which runs four batches a year. Before each batch it publishes a list of ideas its partners want to fund, called Requests for Startups. Each request is signed by a partner and describes a space and the reasoning behind it. The list is a statement of intent by people who will write cheques. Without it, the analysis sees only what was funded, never what investors are looking for next, so it always lags the herd by one batch.

**The company directory.** YC publishes every company it has funded, with its batch, a one-line description, and industry tags. This is ground truth on what the batch contains. Without it, batch composition can only be learned from third-party write-ups, which classify the same companies differently and disagree with each other by large factors (Part 3 shows this).

**Quarterly funding reports.** *Venture capital* (VC) is money invested in young private companies in exchange for a share of ownership, paid in steps called *rounds*: a *seed* round first, then Series A, B and so on, each usually larger. Several commercial databases count every disclosed round and publish quarterly totals: how much money, to which sectors, in rounds of which sizes. Without them, the analysis sees where founders are going but not where capital is going, and the two diverge: a few very large rounds can dominate a quarter's total while most founders are elsewhere.

**Adoption data.** *Adoption* here means whether a business uses AI at all, and how intensively. It is measured in two independent ways. A government survey (the US Census Bureau's Business Trends and Outlook Survey, BTOS) asks a representative sample of employer businesses whether they used AI recently. *Spend indices* count businesses that paid an AI vendor, read from a payments company's transaction records. Vendors also publish usage data from their own products. Without adoption data, there is no way to tell an industry that has already adopted from one that has not, and the filter's fifth stage cannot run.

**Labour statistics.** The US Bureau of Labor Statistics (BLS) publishes, for about 830 occupations, how many people are employed and what they are paid, in the Occupational Employment and Wage Statistics (OEWS). Multiplying the two gives the annual wage bill for an occupation: the money currently spent on that work. Without it, the analysis cannot say whether a gap is worth filling.

**The taxonomy.** Six categories of what AI startups sell (Part 2). It turns a list of company descriptions into a distribution: how many of the herd are selling tools to other AI builders, how many are selling finished work. Without it, a batch reads as two hundred unrelated ideas.

**The filter.** Six questions applied in a fixed order to each candidate space (Part 5). Without it, candidate selection reverts to intuition, and intuition reproduces the herd.

**The blocker diagnosis.** For each candidate the filter passes, the question of why it is still unserved, answered as either "nobody tried" or one of six recurring structural reasons (Part 6). Without it, a structural blocker is mistaken for an opportunity, and capital is spent discovering the blocker.

**The thesis and its falsifier.** A *thesis* is a written argument that a specific company should exist: what it sells first (the *wedge*), who pays, why this is possible now and was not before, why the companies already selling to that buyer (the *incumbents*) will not do it, and why the companies that make the models (the *model providers*) will not do it either. A *falsifier* is an observation, with a threshold and a date, that would prove the thesis wrong (Part 7). Without the falsifier, the thesis cannot fail, and a thesis that cannot fail cannot be tested or abandoned on evidence.

**The adversarial check.** A search for existing companies already attacking the candidate. If several exist and the thesis cannot say why each is wrong, the candidate is discarded. Without it, white space is declared on spaces that are merely unfamiliar to the analyst.

### The running case

One case runs through the whole chapter: six candidate spaces, chosen to span the industries that lead and lag in adoption, one non-language area, and one space where the herd is already present. Each part carries their numbers forward. Part 5 runs the full filter on them; Part 7 writes the thesis for the survivor.

| | Candidate space | Sector | The work it would take over |
|---|---|---|---|
| A | Estimating and quantity takeoff for specialty-trade contractors (electrical, plumbing, mechanical) | Construction | Reading drawings, counting materials, pricing a bid |
| B | Back-office work for independent restaurants | Accommodation and food services | Invoice entry, inventory costing, payroll preparation |
| C | Document and dispatch work at freight brokers | Transportation and warehousing | Load matching, carrier paperwork, tracking updates |
| D | Appeals of denied medical insurance claims | Health care | Reading denial reasons, assembling records, writing appeals |
| E | Plan review for municipal building permits | Local government | Checking submitted drawings against building codes |
| F | Crop scouting from drone and satellite imagery | Agriculture | Finding pests, disease and water stress in fields (a non-language area) |

*Quantity takeoff* is the estimator's job of reading a set of construction drawings and counting every item the job needs: metres of conduit, number of outlets, fixtures, fittings. The count, multiplied by prices, becomes the bid.

---

# Part 1 — The arc, 2023 to now

```mermaid
flowchart LR
    P1["2023<br/>Thin layers on<br/>new model APIs"] --> P2["2024<br/>Model layer closes<br/>to small capital;<br/>apps fill"]
    P2 --> P3["2025<br/>Agents and<br/>agent infrastructure"]
    P3 --> P4["2026<br/>Physical AI and defence<br/>reach parity;<br/>neolabs raise billions"]
```

## 1 — The arc in four phases

Four shifts structure the period. Each has a driver that can be named: capital, the price of using a model, a capability that became reliable, or demand from buyers.

| Phase | What was founded | What drove it | What ended or changed it |
|---|---|---|---|
| **2023** | Thin products built directly on a newly released model's application programming interface (API): a chat window, a prompt, a user interface. Also a wave of independent model labs | A capable model became rentable per token by anyone (capability + price) | Each new model release absorbed the features the thin products sold; the independent labs ran into training costs |
| **2024** | Applications that own a workflow in a profession: coding tools, legal drafting, medical scribing. Several independent model labs were absorbed by large technology companies through licensing-and-hiring deals rather than acquisitions | Training costs rose roughly 2.4–3.5× a year, so only billion-dollar funding could stay at the frontier (capital). Per-token prices for a fixed capability fell more than tenfold a year (price) | Reliability of multi-step tool use (capability) |
| **2025** | Agents: products where the model chooses and executes a sequence of actions. Then the infrastructure agents need: sandboxes, payments, identity, memory, monitoring, evaluation, security | Post-training on tool use made multi-step operation work often enough to sell (capability, M4) | Demand from industries that software had not reached; government and defence demand |
| **2026** | Physical AI (robotics, autonomous machines), defence hardware, energy and data-centre supply chain, training data for robots. Also a new wave of well-funded independent labs (neolabs) | Capital concentrated in AI (64–88% of venture dollars per quarter, depending on quarter and database); public demand signals from defence and infrastructure (demand); robot training data identified as the bottleneck | In progress |

The two quantitative claims in that table, why the model layer closed and why the application layer filled, are mechanisms and get the next two steps. The 2025–2026 shift is shown in data in unit 4.

---

## Step 2 — Why the frontier model layer closed to small capital

> **Source class:** compute-cost estimate; funding database
> **Interested party:** none for the cost estimate; the funding figures are counts by commercial databases

### Why

A prospector can work two kinds of ground. Panning a stream needs a pan. Sinking a deep shaft needs a mining company's capital before the first ounce comes out. The *frontier model layer*, the business of training the most capable general-purpose models, is a deep shaft. The simpler belief, common in 2023, was that a strong research team with a normal startup's funding could build a competitive general model, as a strong team can build competitive software. That fails mechanically: the cost of one competitive training run grows several-fold each year, and it is paid in full before any revenue arrives. Once the cost of one run exceeds the largest round a typical startup can raise, the layer closes to typical startups. It does not close to everyone. Teams able to raise billions before shipping a product, called *neolabs* (new labs), still enter, and so do companies building specialised models that do not need frontier-scale runs.

### Operation

> **Refresher — from M3: what a training run costs.** Pretraining compute is $C \approx 6ND$ floating-point operations (FLOP), where $N$ is the parameter count and $D$ the number of training tokens: about 2 operations per parameter per token forward and 4 backward. The compute-optimal ratio is about 20 tokens per parameter, and production models are trained far past it on purpose, because serving cost grows with $N$ for the model's whole life. Dollar cost is compute divided by achieved throughput, times the hourly price of the hardware. So the dollar cost of a run rises with both model size and data, and frontier runs grow in both every year.

The entry condition for a new frontier lab:

$$
R_{\text{first}} \;\ge\; K_{\text{run}}(t) \;+\; K_{\text{exp}} \;+\; K_{\text{staff}}, \qquad K_{\text{run}}(t) = K_{\text{run}}(t_0)\cdot g^{\,t - t_0}
$$

Because $K_{\text{exp}}$ and $K_{\text{staff}}$ are both positive, $K_{\text{run}}$ alone is a lower bound on the money needed. The closure ratio compares that lower bound with the money a typical new company raises:

$$
\rho(t) \;=\; \frac{K_{\text{run}}(t)}{S_{\text{median}}}
$$

### Terms

- $R_{\text{first}}$: the money a new lab must raise before it can release one competitive model, in dollars
- $K_{\text{run}}(t)$: the amortised hardware and energy cost of the single final training run of a frontier model released at time $t$, in dollars. *Amortised* means the hardware's purchase price spread over its useful life and charged for the hours the run used it
- $K_{\text{exp}}$: compute spent on experiments before the final run: smaller runs, ablations, failed attempts. M12 decomposes it; here it is only known to be positive
- $K_{\text{staff}}$: research staff compensation over the development period. In published breakdowns for frontier models, staff is 29–49% of total development cost
- $g$: the yearly growth factor of $K_{\text{run}}$: measured at 2.4× per year since 2016 for amortised cost (95% confidence interval 2.0–3.1×), and 3.5× per year since 2020 for frontier language models specifically
- $t - t_0$: years elapsed since the reference run
- $S_{\text{median}}$: the median US seed round, in dollars. A *seed round* is a company's first priced or formally documented outside investment
- $\rho(t)$: how many median seed rounds one frontier training run costs. When $\rho \gg 1$, the layer is closed to companies funded the normal way
- **frontier model**: a model at or near the best measured capability at its release date
- **neolab**: an independent research lab founded by researchers from the established labs, raising very large sums before it has a product
- **open-weight model**: a model whose trained parameters are published for anyone to download and run, often under a licence with conditions (M13)

### If removed

Without this step, a founder reading the 2023 arc would conclude that the model layer is simply competitive, like any software market, and would plan to compete in it on a seed round. The plan fails at the first training run: the money is spent on a model that is a year behind on release, because the incumbents' next run, already funded, is several times larger. The step also explains the 2024 absorptions of independent labs by large technology companies: once $\rho$ is in the hundreds, a lab without billions either raises them or sells.

### Example

The reference run: Grok 4 (xAI, July 2025), the largest training run with a published compute estimate at the time, about $5 \times 10^{26}$ FLOP, cost an estimated $490 million in amortised hardware and energy `[ESTIMATE]`.

| Quantity | Value | How |
|---|---|---|
| $K_{\text{run}}(2025)$ | $490M | Estimate for the mid-2025 frontier run |
| $K_{\text{run}}(2026)$ at $g = 2.4$ | $1.18B | $490M × 2.4 |
| $K_{\text{run}}(2026)$ at $g = 3.5$ | $1.72B | $490M × 3.5 |
| $S_{\text{median}}$ (US, 2026 to date) | $3.0M | Median seed deal value |
| $\rho(2025)$ | 163 | $490M ÷ $3.0M |
| $\rho(2026)$ at $g = 2.4$ | 392 | $1.18B ÷ $3.0M |

So a 2026 frontier run costs $1.2–1.7 billion `[ESTIMATE]`, about 400–570 median seed rounds, before any experiments or salaries. The lab that enters anyway does so by raising like a mining company. Thinking Machines Lab raised a $2 billion seed round in July 2025 at a $12 billion valuation, enough for about four runs at the 2025 reference cost ($2B ÷ $490M = 4.1). Reflection AI raised $2 billion in October 2025 at an $8 billion valuation, and Safe Superintelligence raised $5 billion in the third quarter (Q3) of 2026. In Q3 2026, 27 companies raised rounds of $1 billion or more, a record, and together they took about a third of all venture money raised worldwide that quarter.

The second route stays open at seed scale. A team building candidate A does not need a frontier model. It can rent one per token (step 3), or adapt an existing open-weight model to its domain by post-training it (M4). A post-training job on 8 rented H100 accelerators for 14 days uses $8 \times 14 \times 24 = 2{,}688$ accelerator-hours; at $2.90 per hour (one provider's published price for a dedicated H100, checked 26 October 2026, from M5) that is $7,795 `[ESTIMATE: the job size is illustrative]`, about 0.26% of a median seed. This is the route YC's current requests describe as vertical foundation models and companies owning their own specialised models. The shaft is closed; the stream is not.

Candidate A's founding budget, carried forward: **$3.0M seed, no model training**.

---

## Step 3 — Why the application layer filled fast

> **Source class:** vendor price list; government wage statistics; compute-cost estimate
> **Interested party:** the token price is Anthropic's list price

### Why

Once a deep shaft is producing, the mining company sells ore to anyone at a posted price per tonne. Every small prospector can now set up a workshop and turn bought ore into finished goods. The workshops multiply quickly, because opening one costs almost nothing, and they all buy the same ore at the same price. That is the *application layer*: companies that build products for a particular user or job on top of a model they rent. The simpler belief was that a company built on a rented model has no business at all ("a thin wrapper"). That belief is half right. The model is the same for every competitor, so it cannot be the advantage. But the cost of the model per unit of work is so small relative to the value of the work that a company can be built on everything around the model: the workflow, the data, the customer, and the checking of the output. The low entry cost is also why the layer crowded: every competitor, and the model provider itself, can enter at the same price.

### Operation

> **Refresher — from M5: per-token pricing.** A hosted model is billed per token: a price per million input tokens and a higher price per million output tokens, because each output token needs a forward pass of its own while input tokens share passes. The bill for one request is $P \cdot c_{\text{in}} + O \cdot c_{\text{out}}$, with $P$ input tokens and $O$ output tokens. Images are billed as tokens too, by area. A self-hosted model has the same structure, with the hourly hardware price divided by tokens served.

The cost of the model's work on one unit of the job, and its ratio to the cost of a person doing that unit:

$$
k_{\text{model}} = n_{\text{pass}}\,P_{\text{pass}}\,c_{\text{in}} + O\,c_{\text{out}}, \qquad
k_{\text{labour}} = \frac{h \cdot w}{s}, \qquad
\phi = \frac{k_{\text{model}}}{k_{\text{labour}}}
$$

An image of width $W$ and height $H$ pixels costs $\lceil W/28 \rceil \times \lceil H/28 \rceil$ tokens, after the image is scaled down to fit the model's per-image cap.

### Terms

- $k_{\text{model}}$: model cost for one unit of work (here, one bid), in dollars
- $n_{\text{pass}}$: how many times the model reads the full input while doing the job (checking, re-reading, correcting)
- $P_{\text{pass}}$: input tokens in one full read of the material
- $O$: output tokens produced over the whole job
- $c_{\text{in}}, c_{\text{out}}$: price per input and per output token, in dollars
- $k_{\text{labour}}$: fully loaded cost of a person doing the same unit, in dollars
- $h$: hours a person takes for one unit
- $w$: mean hourly wage for the occupation, from OEWS
- $s$: the share of an employer's total compensation cost that is wages; the rest is benefits. Dividing by $s$ converts wage into the full cost to the employer
- $\phi$: the model's cost as a fraction of the person's. When $\phi$ is a fraction of a percent, the price of the model does not decide the economics; everything else does
- $\lceil x \rceil$: $x$ rounded up to the next whole number
- **application layer**: companies that sell a product to an end user or business and rent the model that powers it
- **thin wrapper**: an application whose only content is a prompt and an interface around a rented model, with nothing a competitor or the provider could not copy in days

### If removed

Without this step, the crowding of 2024–2026 looks like fashion alone. It is also arithmetic. Entry costs almost nothing, so the number of entrants into any visible opportunity grows until something other than the model separates them. And without the ratio $\phi$, a founder prices the product against the model cost (a markup on tokens) instead of against the labour it replaces, and leaves almost all the value on the table, or competes on token price against every other workshop buying the same ore.

### Example

Candidate A, one bid for a small commercial electrical job. The material: 30 drawing sheets and 40 pages of written specifications `[ESTIMATE: package sizes vary by an order of magnitude]`.

| Quantity | Value | How |
|---|---|---|
| Tokens per drawing sheet | 4,704 | A 24×36-inch sheet scanned at high resolution is scaled to 2,352×1,568 pixels, the largest 3:2 size under the current models' cap of 4,784 visual tokens: $84 \times 56 = 4{,}704$ |
| Drawing tokens per read | 141,120 | 30 × 4,704 |
| Specification tokens per read | 28,000 | 40 pages × 700 tokens per page `[ESTIMATE]` |
| $P_{\text{pass}}$ | 169,120 | 141,120 + 28,000 |
| $n_{\text{pass}}$ | 3 | `[ESTIMATE]`: one takeoff pass, one check, one pricing pass |
| Input tokens | 507,360 | 3 × 169,120 |
| $O$ | 25,000 | `[ESTIMATE]`: quantities, line items, notes |
| $k_{\text{model}}$ at $2 / $10 per million | **$1.26** | 0.50736 × $2 + 0.025 × $10 = $1.0147 + $0.25 |
| $w$, cost estimators | $41.06/h | OEWS, May 2025 |
| $h$ | 8 h | `[ESTIMATE: 6–12 h for a job of this size]` |
| Wages for the bid | $328.48 | 8 × $41.06 |
| $s$ | 0.700 | Wages are 70.0% of private-industry compensation cost (June 2026) |
| $k_{\text{labour}}$ | **$469.26** | $328.48 ÷ 0.700 |
| $\phi$ | **0.27%** | $1.26 ÷ $469.26 |

The model's share of the cost of a bid is about a quarter of one percent, and falling. The price of a fixed level of model performance has fallen about 13× a year since 2023 on one recent estimate, which would put the same bid's model cost near $0.10 a year from now `[ESTIMATE]`. Two consequences follow, and both recur through the chapter. Entry into estimating requires no capital beyond engineers' salaries, so crowding is limited only by how visible the opportunity is. And whatever separates a winner here must be something other than the $1.26: whether the takeoff is right, who checks it, who carries the cost of a wrong bid, and who already has the contractor's attention.

Carried forward: **$k_{\text{model}} = \$1.26$ per bid; $k_{\text{labour}} = \$469.26$ per bid; $w = \$41.06$/h; $s = 0.700$**.

---

## 4 — Agents first, then the physical turn

> **Refresher — from M8: what an agent is.** An *agent* is a system in which the model decides what happens next, repeatedly, against an environment that changes as it acts: it emits a tool call, receives the result, and chooses the next action, until it decides to stop. That control-flow property is the definition. A retrieval pipeline, where the code fixes the sequence of steps and the model only fills one in, is not an agent. A coding assistant that edits files, runs tests and reads the failures in a loop of its own choosing is.

Agents created a second market around them. An agent that acts needs things a chat window did not: a sandboxed computer to run in, a way to pay, an identity that other systems will accept, memory across sessions, monitoring of what it did, tests of whether it works, and defences against hostile content in what it reads. Companies selling these to agent builders are *agent infrastructure*. The stated thesis behind this wave, put most directly by Box's chief executive Aaron Levie, is that AI agents will become the biggest users of software. That is a bet about the future, not an observation. `[CONTESTED]`

The YC directory shows what happened next. Two series, counted on 13 November 2026 across the eight batches since January 2025: companies whose directory entry contains a word beginning with "agent" (agent, agents, agentic), and companies YC itself tags as *Industrials* (manufacturing and robotics, defence, energy, aviation and space, agriculture).

| Batch | Companies | Entry mentions "agent" | Share | Tagged Industrials | Share |
|---|---|---|---|---|---|
| Winter 2025 | 165 | 70 | 42.4% | 18 | 10.9% |
| Spring 2025 | 144 | 66 | 45.8% | 15 | 10.4% |
| Summer 2025 | 166 | 88 | 53.0% | 15 | 9.0% |
| Fall 2025 | 145 | 72 | 49.7% | 15 | 10.3% |
| Winter 2026 | 198 | 88 | 44.4% | 28 | 14.1% |
| Spring 2026 | 192 | 97 | 50.5% | 27 | 14.1% |
| Summer 2026 | 227 | 98 | 43.2% | 56 | 24.7% |
| Fall 2026 (still being added) | 233 | 113 | 48.5% | 54 | 23.2% |

Two things are visible. First, agents did not recede: roughly 42–53% of every batch has mentioned agents since early 2025, with no trend. They stopped being a distinct category and became how software is described. Second, the physical turn is real and abrupt: the Industrials share more than doubled between Spring and Summer 2026, from about 14% to about 25%. The capital data agrees. Crunchbase's Q3 2026 global report puts aerospace, robotics, data centres, semiconductors and energy each at $10 billion or more worldwide for the quarter; its robotics-specific report counts $9.9 billion for robotics, a definitional difference of the kind Part 3 examines. Robotics funding for the first three quarters of 2026 was up about 185% on the year before. YC's current requests point the same way: abundant space access, robots made in the US, financing for robots and data centres, the data-centre supply chain, AI for municipal government, and AI deployed fully on-premises for defence, banks and hospitals.

Inside the physical turn sits a third cluster: companies that collect *training data for robots*. A language model learned from text that already existed on the internet. No comparable record exists of physical tasks performed by machines, so it has to be produced: people operating robot arms remotely (*teleoperation*), people wearing sensors while they work, and simulation. Companies selling that data to robot builders raised $60–70 million rounds in mid-2026. This is category (e) in the taxonomy below.

A caution on the agent series: a keyword count is crude. It counts a company that mentions agents once alongside one built entirely around them, and misses one that describes its agent without the word. It is used here because it can be reproduced exactly from the primary source in a minute, and because its trend, which is the point, does not depend on where the line is drawn. Part 3 shows how far third-party classifications of the same batches diverge.

---

# Part 2 — What these companies sell

```mermaid
flowchart TD
    Q1{"Who pays?"} -->|"AI builders"| Q2{"For what?"}
    Q2 -->|"compute, chips,<br/>power, datacentres"| F["(f) Infrastructure<br/>below the model"]
    Q2 -->|"training data,<br/>environments, simulation"| E["(e) Data and<br/>simulation"]
    Q2 -->|"software to build,<br/>run, test, secure"| A["(a) Tools for<br/>AI builders"]
    Q1 -->|"a business or<br/>person using the result"| Q3{"Is access to the industry<br/>gated by regulation<br/>or locked data?"}
    Q3 -->|"yes"| D["(d) Vertical,<br/>regulated or data-locked"]
    Q3 -->|"no"| Q4{"Sells the finished<br/>work, or a tool?"}
    Q4 -->|"finished work"| C["(c) AI-native<br/>service"]
    Q4 -->|"a tool"| B["(b) AI-enhanced software<br/>vs a software incumbent"]
```

## 5 — Six categories

The categories classify by *what is sold to whom*, not by technology. Two companies using the same model can sit in different categories; one company can move between them as it grows.

| | Category | What is sold | Typical buyer | How it charges | Examples (YC Winter and Fall 2026) |
|---|---|---|---|---|---|
| (a) | Tools sold to AI builders | Software that helps other companies build, run, test, pay for, or secure AI systems | Engineering teams at AI companies and at companies building agents | Usage or seats | Canary ("adversarial AI that breaks your AI"); Maven (payments for conversational agents); Maritime (managed cloud for AI agents); Superserve (virtual machines for long-running agents) |
| (b) | AI-enhanced software displacing a software incumbent | A software product, sold for a person to use, that does what an existing product does with AI at its core | The same buyer who buys the incumbent today | Per seat, per month | Fixture (an agentic customer-relationship-management tool for startups); Proto (a design tool); Aurorin CAD (an AI coding-style assistant for mechanical engineering design) |
| (c) | AI-native services | The finished work itself, done mostly by models under human supervision: the bookkeeping closed, the ads managed, the case prepared | A business that would otherwise hire people or a services firm | Per unit of work or per outcome | Adside.ai (an AI agency that manages paid advertising); Wayco (an AI operator for medical-legal cases); MochaCare (an agentic management service for care organisations) |
| (d) | Vertical applications in regulated or data-locked industries | A product or service for one industry where entering requires a licence, compliance approval, or access to data that outsiders cannot obtain | A firm in health care, lending, insurance, government, defence | Contract | Copperlane (agentic mortgage origination); Kairos Health (an AI front desk for dental practices); Cesara (transactions for health systems) |
| (e) | Data and simulation | Training data, evaluation sets, environments for reinforcement learning (M4), simulation, for domains where data is the bottleneck | Model builders, robotics companies | Per dataset or contract | TensorTest (evaluations, environments and training data for creative tasks); The Agentic Data Co. (training data for speech models); robot teleoperation-data companies |
| (f) | Infrastructure below the model | Compute, chips, power, cooling, data centres and their supply chain | Labs, cloud providers, data-centre operators | Capacity contracts | Aikido Technologies (marine data centres); Nines (robots that service data-centre hardware) |

*Software as a service* (SaaS) is the model category (b) inherits: software rented per user per month, its marginal cost near zero. Category (c) is the reverse of that model: what is sold is the work, and every unit of work has a real marginal cost in tokens and in human checking. That cost structure is what makes (c) economically novel, and it is the subject of the next step.

The robots of the physical turn are placed the same way as everything else. A company that sells robots for a customer to operate is selling a tool, (b), even though the tool is a machine. A company that sells shelves restocked or parts inspected, charging per unit, is selling the work, (c). A company selling robot training data is (e).

---

## Step 6 — Category (c): what an AI-native service sells and what it earns

> **Source class:** government wage and compensation statistics; vendor price list
> **Interested party:** the token price is Anthropic's list price

### Why

A workshop can sell its tools to other prospectors, or it can take ore in and hand back finished, assayed metal at a price per ounce. The first is selling software; the second is selling the job. An *AI-native service* sells the job. The simpler design, and the one software founders reach for first, is to sell the model-powered tool per seat, as SaaS is sold. That fails for a mechanical reason when the buyer's alternative is a person: a tool priced per seat captures a small fraction of the labour it saves, because the seat price is anchored to other software, not to the wage bill. Selling the work lets the price be anchored to what the buyer pays for the work today. The cost is that the seller now owns the result: every unit needs checking by someone qualified, and a wrong unit is the seller's problem. The economics of category (c) are governed by how much human checking each unit needs, not by the model's price.

### Operation

> **Refresher — from M12: unit economics for a company that buys tokens.** *Gross margin* is revenue minus the *cost of revenue* (the costs that scale with each unit sold), divided by revenue. For a company that rents a model, tokens are a cost of revenue, unlike classical software whose marginal cost is near zero. Agentic and reasoning use raise tokens per task, because the model reads its growing context again at every step and writes intermediate work. A seller charging a flat price per user therefore sees gross margin compress as usage shifts toward agents, even while revenue rises; a seller charging per unit of work lets revenue rise with the cost.

$$
p = \alpha \cdot k_{\text{labour}}, \qquad
c_{\text{unit}} = k_{\text{model}} + r \cdot \frac{w}{s}, \qquad
m = \frac{p - c_{\text{unit}}}{p}, \qquad
r_{\text{break-even}} = \frac{p - k_{\text{model}}}{w/s}
$$

### Terms

- $p$: the price charged per unit of work (here, per bid), in dollars
- $\alpha$: the fraction of the buyer's current labour cost the service charges. Below 1 so the buyer saves money; how far below is a competitive choice
- $c_{\text{unit}}$: the seller's cost per unit: model tokens plus human review
- $r$: hours of a qualified person's review per unit
- $w/s$: the loaded hourly cost of the reviewer (wage divided by the wage share of compensation, step 3)
- $m$: gross margin, as a fraction of price
- $r_{\text{break-even}}$: the review hours per unit at which margin reaches zero
- **outcome pricing**: charging per unit of finished work or per result, rather than per user per month
- **seat pricing**: charging per user per month for access to software
- **human in the loop**: a qualified person checks, corrects or signs off each unit before it is delivered

### If removed

Without this step, category (c) looks like category (b) with a different invoice, and its founders budget like a software company: they assume a gross margin near software's and plan to scale without hiring. Then review hours arrive with every customer, margin is set by those hours, and the company finds it is a services firm with a software valuation. The opposite error also follows: a founder who sees the 0.27% model share from step 3 and concludes the business is almost pure margin, forgetting that the reviewer is the cost.

### Example

Candidate A sold as a service: the contractor sends drawings, receives a priced takeoff, and pays per bid. Numbers carried from step 3.

| Quantity | Value | How |
|---|---|---|
| $k_{\text{labour}}$ | $469.26 | Step 3 |
| $\alpha$ | 0.40 | Chosen: the contractor saves 60% on each bid |
| $p$ | **$187.70** | 0.40 × $469.26 |
| $k_{\text{model}}$ | $1.26 | Step 3 |
| $w/s$ | $58.66/h | $41.06 ÷ 0.700 |
| $r$ | 1.0 h | `[ESTIMATE]`: a qualified estimator checks every bid |
| $c_{\text{unit}}$ | $59.92 | $1.26 + 1.0 × $58.66 |
| $m$ | **68.1%** | ($187.70 − $59.92) ÷ $187.70 |

The sensitivity is where the lesson is:

| Change from the base case | $c_{\text{unit}}$ | $m$ |
|---|---|---|
| Base case | $59.92 | 68.1% |
| Model cost ×10 (an agentic workflow with many retries) | $71.31 | 62.0% |
| Review doubles to 2.0 h | $118.57 | 36.8% |
| No human review at all | $1.26 | 99.3% |
| Break-even review time, $r_{\text{break-even}}$ | — | 0% at 3.18 h |

A tenfold rise in model cost moves margin by 6 points. A doubling of review time moves it by 31. The model is not the cost driver; the reviewer is. The valuable research in category (c) is therefore whatever lowers review time per unit without raising the error rate: verifiers that check the output automatically (M6), structured outputs a reviewer can scan, and routing only the uncertain units to a person. The same table also shows why the space is attackable by the model provider: the provider pays less than list price for tokens, but the review cost, which dominates, is the same for everyone. Part 7 returns to this.

Carried forward: **$p = \$187.70$ per bid; $m = 68.1\%$ at 1.0 h review; break-even at 3.18 h**.

---

## Step 7 — The placement rule

> **Source class:** company directory

### Why

A claims registry is only useful if every claim is filed under one heading by a rule anyone can apply. A registrar who files by impression puts the same claim under different headings on different days, and the registry's totals mean nothing. The simpler approach, placing each company by whichever category "feels closest", fails in exactly this way: the six categories overlap at their edges, so two people classifying the same batch by feel produce different distributions, and the difference is noise, not information. A fixed order of questions removes the ambiguity. Where a company could sit in two categories, the rule says which wins and why: the category whose constraint governs the company's economics.

### Operation

Ask in order; the first "yes" places the company.

$$
\text{place}(x) =
\begin{cases}
\text{(f)} & \text{buyer is an AI builder and } x \text{ sells compute, chips, power or facilities} \\
\text{(e)} & \text{buyer is an AI builder and } x \text{ sells training or evaluation data, environments or simulation} \\
\text{(a)} & \text{buyer is an AI builder and } x \text{ sells software} \\
\text{(d)} & \text{buyer is an end user and serving it requires a licence, approval, or locked data} \\
\text{(c)} & \text{buyer is an end user and } x \text{ sells finished work per unit or outcome} \\
\text{(b)} & \text{otherwise: buyer is an end user and } x \text{ sells a tool for a person to use}
\end{cases}
$$

### Terms

- $x$: the company being placed, judged by what it sells today, not by its stated ambition
- **buyer**: whoever pays the invoice, not whoever uses the product
- **AI builder**: a company whose own product is an AI system or agent
- **end user**: a business or person who uses the result of an AI system to do something else
- **licence, approval, or locked data**: a requirement that an outsider cannot meet by writing software: a lending licence, a medical compliance regime, a security clearance, access to records held by an incumbent or a government
- **precedence**: why (d) is asked before (c) and (b): in a regulated or data-locked industry, the licence or the data, not the product form, decides who can compete and at what cost

### If removed

Without a fixed order, a company such as "agentic mortgage origination" is placed under (c) by one reader (it sells finished work) and under (d) by another (it is in lending), and the batch distribution in exercise 1 cannot be compared against a published one. The disagreement then gets read as a disagreement about the market when it is only a disagreement about filing.

### Example

The six candidates, as a company would most naturally be built on each:

| Candidate | First "yes" | Placed |
|---|---|---|
| A, sold per bid as in step 6 | Sells finished work per unit | (c) |
| A, sold as estimating software per seat | Sells a tool | (b) |
| B, restaurant back office | Sells finished work (books closed, invoices entered) | (c) |
| C, freight-broker documents | Sells finished work per load | (c) |
| D, insurance claim appeals | Handles protected health information under health-privacy rules | (d) |
| E, municipal plan review | Buyer is a government with procurement and liability rules | (d) |
| F, crop scouting | Sells field reports per acre to farms | (c) |

Candidate A appears twice, and the table makes the choice explicit: the same capability sold per seat sits in (b), where the price anchor is estimating software; sold per bid it sits in (c), where the price anchor is step 6's $469.26. And three real companies from the directory:

- **Maven** (Winter 2026), payments for conversational agents. The buyer is an agent builder; it sells software: **(a)**.
- **Adside.ai** (Fall 2026), an AI agency that manages paid advertising. The buyer is an advertiser; no licence is involved; it sells the managed campaign: **(c)**.
- **Copperlane** (Winter 2026), agentic mortgage origination. The buyer is a borrower or lender in a licensed industry: **(d)**, even though it also sells finished work, because the lending licence and its compliance regime, not the agent, decide who can compete.

Carried forward into Part 3: **A placed in (c) at $187.70 per bid; D and E in (d); B, C and F in (c)**.

---

# Part 3 — Reading the sources

```mermaid
flowchart LR
    R["Requests for Startups<br/>(what partners will fund)"] --> H["Herd map"]
    D["Company directory<br/>(what was funded)"] --> H
    F["Funding reports<br/>(where capital went)"] --> H
    T["Taxonomy<br/>(Part 2)"] --> D
    H --> Q{"Candidate in<br/>the herd?"}
    Q -->|"yes"| W["Needs a reason<br/>to win against it"]
    Q -->|"no"| G["Go to adoption data<br/>(Part 4)"]
```

The three public signals answer three different questions. Requests say where the investors with the most deal flow *intend* to go. The directory says where they *went* last batch. Funding reports say where *money* went across the whole market. Each can be misread in a characteristic way, and each step below names the misreading.

## Step 8 — Requests for Startups as signed theses

> **Source class:** company's own disclosure
> **Interested party:** yes. YC earns its return from the companies it funds, and a request attracts applicants to a space YC has already chosen

### Why

In a rush, the assay office posts a notice: we will buy copper from the eastern ridge, and here is why we think it is there. The notice is not geology. It is a buyer telling prospectors where it will pay. Requests for Startups are that notice. Each request is signed by a named partner, states a space, and gives the partner's reason. The simpler reading, and the common one, treats the list as a forecast of where the opportunities are. That fails in two ways. A request is the opinion of the people who will write the cheques, so it predicts where *applicants* will go next, which is where the herd will be. And a space appearing on the list says nothing about whether it is served: YC often requests a space because it has already funded companies there and wants more.

### Operation

For each candidate space, read the current and previous two request lists and record:

$$
\text{RFS}(x) =
\begin{cases}
\text{explicit} & \text{a request names the space and the work} \\
\text{adjacent} & \text{a request names the industry or the buyer but not this work} \\
\text{absent} & \text{no request touches it}
\end{cases}
$$

Then read the request's stated reason, because the reason, not the title, is the partner's thesis, and a thesis can be checked.

### Terms

- $x$: a candidate space
- **request list**: the set of requests published before one batch. YC has published one per batch since 2025, four a year; each carries a short introduction stating the batch's theme
- **explicit**: the request names both the buyer and the job (for example, checking building drawings against codes for cities)
- **adjacent**: the request names the industry or the class of work, but the candidate's specific job is one item among several
- **stated reason**: the mechanism or data point the partner gives for why now. It is a claim made by an interested party and is checked like any other claim

### If removed

Without this step, the analysis learns where the herd is going only after the batch is announced, three months late. Founders who read only the directory consistently arrive in a space just as the next batch fills it. The opposite misuse is as costly: treating a request as evidence that the space is open, when the request may exist because YC already holds companies in it.

### Example

The six candidates against the three most recent lists (Summer 2026: 16 requests; Fall 2026: 13; Winter 2027: 11, read on 13 November 2026):

| Candidate | Signal | Where |
|---|---|---|
| A, estimating for specialty trades | absent | The Winter 2027 data-centre supply-chain request mentions skilled electricians as a bottleneck, not estimating |
| B, restaurant back office | adjacent | Summer 2026 "AI-Native Service Companies" names accounting, tax and audit among its target areas |
| C, freight-broker documents | absent | No request names freight brokerage |
| D, claim denial appeals | adjacent, twice | Summer 2026 "AI-Native Service Companies" names healthcare administration; Winter 2027 "The $15-an-Hour Expert" names insurance claims and medical billing |
| E, municipal plan review | **explicit** | Winter 2027 "AI for City Hall": city staff checking drawings against code, plan reviews, inspections; the partner states that almost all of 19,000 US cities still do this by hand |
| F, crop scouting | adjacent | Summer 2026 "AI for Low-Pesticide Agriculture": AI that can identify individual weeds and pests in real time |

E is the clearest herd signal on the list: a partner has published both the job and the buyer. The partner's reason includes a calculation, that approving permits in a tenth of the time would raise $16 billion a year in additional property tax. That figure is YC's own and is held as an interested party's estimate. A and C have no request at all. Carried forward: **E explicit; B, D, F adjacent; A, C absent**.

---

## Step 9 — The directory as ground truth, and the cost of keyword counts

> **Source class:** company directory
> **Interested party:** none for the counts; the one-line descriptions are written by the companies

### Why

A claims registry lists every claim filed, with its location and the claimant's own one-line description. It is the only complete record of where prospectors actually staked. Two shortcuts are tempting. The first is to trust a newspaper's summary of the registry: someone else has already read every claim and reported that half are on the eastern ridge. The second is to search the registry for a word and count the hits. Both fail, for opposite reasons. Summaries apply a classification the reader cannot see, so two summaries of the same registry disagree by large factors. Keyword counts apply a classification that is visible but crude: the word "takeoff" matches construction estimating and also aircraft that take off vertically. The fix is the same for both: count with a stated rule, then read the matches and keep only the relevant ones.

### Operation

$$
\pi = \frac{n_{\text{relevant}}}{n_{\text{raw}}}, \qquad
\hat n_{\text{herd}} = n_{\text{relevant}}
$$

For a third-party share claim $s_{\text{claim}}$ about a batch of size $N$, recompute from the directory with a stated rule and compare:

$$
s_{\text{directory}} = \frac{n_{\text{rule}}}{N}, \qquad \Delta s = s_{\text{claim}} - s_{\text{directory}}
$$

### Terms

- $n_{\text{raw}}$: number of directory entries returned by a keyword search. The YC directory search tolerates typos and matches words starting with the query, so it returns false matches
- $n_{\text{relevant}}$: number of those entries that, read one by one, actually work on the candidate's job
- $\pi$: *precision*, the fraction of returned matches that are relevant
- $\hat n_{\text{herd}}$: the herd estimate for the candidate, after reading
- $s_{\text{claim}}$: a share published by a third party, for example "70% of the batch is building agents"
- $n_{\text{rule}}$: count under the reader's own stated rule
- $N$: batch size from the directory
- $\Delta s$: the gap between the claim and the recount. A large gap means the two used different definitions, not that one of them miscounted

### If removed

Without reading the matches, the herd is overstated by the false matches, often by a factor of three or more, and a lightly served space looks crowded. Without recomputing third-party shares, the analysis inherits definitions it never chose: a batch can be reported as 19% agents by one analysis and 70% by another, and choosing between them by reputation is choosing at random.

### Example

Two candidates' searches, run on 13 November 2026 across all YC batches, with every match read:

| Candidate | Query | $n_{\text{raw}}$ | Relevant matches | $n_{\text{relevant}}$ | $\pi$ |
|---|---|---|---|---|---|
| A | "takeoff" | 14 | Fresco (Fall 2024, a copilot for construction estimators); Bild AI (Winter 2025, estimating and detailing for doors, frames and hardware); Semble (Fall 2025, takeoffs, design and field work); Rudus (Spring 2026, takeoffs for concrete). The other ten are aircraft, drones, a sales tool and a home-services product | 4 | 29% |
| E | "permitting" | 8 | Permitify (Winter 2025, plan review and building-code compliance); Verdant (Summer 2026, agents for local government). The other six are energy and construction-project tools that mention permits | 2 | 25% |
| E | "plan review" | 21 | Permitify again. The other twenty match "plan" or "review" separately: travel planning, code review, a burial-planning service | 1 | 5% |

Raw counts would have put 14 companies in A's space and 29 in E's. Reading gives 4 and 2. Candidate A, which had no request, already has four YC companies attacking estimating, all funded since late 2024. Candidate E, which has an explicit request, has two. The request and the directory point in opposite directions, and Part 5's adversarial check has to take both into account.

Third-party shares, recomputed. The agent series from unit 4 uses a stated rule, which is the directory entry containing a word beginning with "agent":

| Batch | Third-party claim | $s_{\text{claim}}$ | $s_{\text{directory}}$ | $\Delta s$ |
|---|---|---|---|---|
| Spring 2025 | One analysis: 67 of 144 are agents | 46.5% | 66 of 144 = 45.8% | +0.7 points |
| Winter 2026 | Same analysis: agents are 19% of the batch | 19% | 88 of 198 = 44.4% | −25.4 points |
| Spring 2026 | A second analysis: 70% are building agents | 70% | 97 of 192 = 50.5% | +19.5 points |

The first analysis matched the keyword rule almost exactly in 2025 and diverged by 25 points in 2026. Either its definition narrowed, for example to companies whose *product* is an agent rather than companies that use one, or the batch's descriptions changed. The second analysis counted something broader. None of the three numbers is wrong. They count different things. A reader who quotes one without its rule is quoting noise. Carried forward: **A's herd = 4 YC companies; E's herd = 2**.

---

## Step 10 — Funding reports and their definitional slack

> **Source class:** funding database
> **Interested party:** none directly; the databases sell subscriptions, and headline totals are their marketing

### Why

The boomtown's bank publishes its deposits every quarter: how much gold came in, from which valley. A prospector reads it to see where the money is. Two banks in the same town publish different totals for the same quarter, and neither is lying: one counts gold dust and nuggets, the other only nuggets; one counts by the date the gold was dug, the other by the date it was weighed. Funding reports are those deposit books. The simpler reading takes the headline, "AI took 64% of venture money", as a measurement of founders' activity. It is a measurement of money, dominated by a handful of enormous deposits. And the headline's components (what counts as AI, what counts as a venture round, which country) differ between databases enough to move the number by several points.

### Operation

For the same period and region, compare databases, then remove the largest rounds and recompute shares:

$$
\delta = \frac{V_1 - V_2}{V_2}, \qquad
s_{\text{AI}} = \frac{V_{\text{AI}}}{V}, \qquad
s_{\text{AI}}^{(-k)} = \frac{V_{\text{AI}} - \sum_{j \le k} v_j}{V - \sum_{j \le k} v_j}
$$

Then compare the share of value with the share of deal count:

$$
\kappa = \frac{s_{\text{value}}(\text{large deals})}{s_{\text{count}}(\text{large deals})}
$$

### Terms

- $V_1, V_2$: total funding for the same period and region in two databases, in dollars
- $\delta$: their relative difference: the *definitional slack*
- $V_{\text{AI}}$: funding to companies a database classifies as AI
- $s_{\text{AI}}$: AI's share of value
- $v_j$: the $j$-th largest AI round in the period
- $s_{\text{AI}}^{(-k)}$: AI's share after removing the $k$ largest AI rounds from both numerator and denominator
- $\kappa$: how many times more value than count the large deals carry. When it is large, the headline describes a few companies, not the market
- **mega-round**: a single round of $100 million or more
- **deal count**: number of rounds, regardless of size

### If removed

Without the comparison across databases, a 3% or 8% gap between two reports looks like a market move. Without removing the largest rounds, the share of capital going to AI is read as the share of founders working on AI, and a founder raising a $3 million seed reads a market that does not apply to them. Without the value-to-count comparison, the herd of *money* (a few labs and data-centre builders) is confused with the herd of *companies* (thousands of seed-stage teams).

### Example

Third quarter of 2026, three databases, all read from their own reports:

| Quantity | Database 1 | Database 2 | $\delta$ |
|---|---|---|---|
| Global venture funding, first three quarters of 2026 | Crunchbase $679B | CB Insights $698B | 2.8% |
| Global AI funding, Q3 2026 | Crunchbase $102B | CB Insights $103.3B | 1.3% |
| US venture funding, Q3 2026 | Crunchbase $91B | PitchBook-NVCA $98.4B | 8.1% |

PitchBook-NVCA is PitchBook's report with the National Venture Capital Association. The databases agree within a few percent on the global AI number and disagree by 8% on the US total for the same quarter.

Removing the two largest AI rounds of Q3 (Databricks and Safe Superintelligence, $5 billion each) from Crunchbase's global figures:

$$
s_{\text{AI}} = \frac{102}{159} = 64.2\%, \qquad
s_{\text{AI}}^{(-2)} = \frac{102 - 10}{159 - 10} = \frac{92}{149} = 61.7\%
$$

Two companies move the headline by 2.5 points. In the second quarter the effect was larger: one database counted $153.1 billion of AI funding, $65 billion of it in three rounds for a single lab, Anthropic, so 42% of the quarter's AI money went to one company.

Concentration, from PitchBook-NVCA's US data for Q3 2026: rounds of $100 million or more were about 5% of deals and 75% of value:

$$
\kappa = \frac{75\%}{5\%} = 15
$$

PitchBook-NVCA's per-quarter AI share of US deal value fell from 88.4% (Q1) to 84.1% (Q2) to 65.9% (Q3), while AI's share of deal *count* barely moved (46%, 44.4%, 44.9%). The falling value share describes fewer giant lab rounds, not fewer AI companies.

For candidate A's founder, the market that applies is the seed market. Globally, seed funding in Q3 2026 was $13 billion, of which $2.6 billion, 20%, went to seed rounds of $100 million or more. In the US, 8,625 companies raised a first financing in the first three quarters of 2026, totalling $34.3 billion, an average of $3.98 million each, against the median seed of $3.0 million from step 2. The headline 64% says almost nothing about whether A can raise its $3.0 million. Carried forward: **A raises in a market of about 8,600 first financings a year-to-date, median $3.0M; physical-AI sectors each took $10B or more in Q3**.

---

## Step 11 — Locating the herd

> **Source class:** company's own disclosure (requests); company directory; funding database

### Why

The useful map in a rush is not where gold is, but where the claims are already staked, laid over where the buyers say they will pay and where the money is flowing. Prospectors who skip it either dig beside a hundred others or dig where no buyer will come. Each of the three signals alone misleads: requests lead the herd, the directory lags it, and capital measures a few large players. Combined, they place each candidate in one of four positions, and each position needs a different argument in the thesis.

### Operation

$$
\text{position}(x) =
\begin{cases}
\text{crowded} & \hat n_{\text{herd}}(x) \ge 4 \text{ in the last two years} \\
\text{arriving} & \text{RFS}(x) = \text{explicit, and } \hat n_{\text{herd}}(x) < 4 \\
\text{adjacent} & \text{RFS}(x) = \text{adjacent, and } \hat n_{\text{herd}}(x) < 4 \\
\text{outside} & \text{RFS}(x) = \text{absent, and } \hat n_{\text{herd}}(x) < 4
\end{cases}
$$

The threshold of four is a working choice for one accelerator's directory; Part 5's adversarial check widens the search beyond YC.

### Terms

- **crowded**: several funded companies already attack the job. A new entrant must name why it beats them
- **arriving**: investors have just announced the space; within one or two batches it will be crowded
- **adjacent**: investors are looking at the industry but not yet at this job
- **outside**: no signal from investors and few companies. Either nobody tried, or something structural stops them (Part 6)
- **last two years**: here, batches since Fall 2024

### If removed

Without combining the signals, a candidate that is outside the herd looks like an opportunity and a candidate that is arriving looks safe. Both conclusions skip the question that decides them: is the space empty because nobody tried, or because something stops everyone who tries. The herd map does not answer that question; it says which candidates must face it.

### Example

The directory reads for the remaining four candidates were made the same way as step 9's (13 November 2026, all batches, every match read):

| Candidate | RFS (step 8) | Relevant YC companies, read | $\hat n_{\text{herd}}$ since Fall 2024 | Capital signal (step 10) | Position |
|---|---|---|---|---|---|
| A | absent | Fresco, Bild AI, Semble, Rudus | 4 | Not separately reported | **crowded** |
| B | adjacent | Marble (Summer 2026, autonomous back-of-house for restaurants); haddock (Winter 2022) | 1 | Not separately reported | adjacent |
| C | absent | Lighthouz AI, Cartage (both Summer 2024), Burt (Winter 2026), Peer (Summer 2026), TrueMile (Fall 2026), LinkLane (Winter 2027); older: Tiriel AI, Trebu | 6 | Not separately reported | **crowded** |
| D | adjacent, twice | On denials directly: Aegis (Spring 2025), Tago Health (Spring 2026). In surrounding billing work since 2025: Egress Health, Adentris, Claim Health, Taiga | 6 | Not separately read | **crowded** |
| E | explicit | Permitify (Winter 2025), Verdant (Summer 2026) | 2 | Government and defence demand rising | **arriving** |
| F | adjacent | None found under "crop scouting" | 0 | Robotics and physical AI each $10B+ per quarter; agriculture not separately reported | adjacent |

Three of the six candidates are already crowded within one accelerator. A, the step 6 example, is one of them: four YC companies attack construction estimating, and none of them appeared in any request. The request list and the directory are independent signals, and A shows why both are needed. Carried forward: **crowded A, C, D; arriving E; adjacent B, F**.

---

# Part 4 — Adoption data and why it disagrees

```mermaid
flowchart TD
    Q["Did this business use AI?"] --> S["Ask the business<br/>(survey: BTOS)"]
    Q --> P["Watch its payments<br/>(spend index: Ramp)"]
    Q --> V["Watch one vendor's usage<br/>(vendor data)"]
    S --> L1["Level: about 22%<br/>of all employer firms"]
    P --> L2["Level: about 56%<br/>of the index's firms"]
    L1 --> R{"Same ranking<br/>of sectors?"}
    L2 --> R
    R -->|"top and bottom: yes"| U["Use rankings,<br/>not levels"]
```

## 12 — The instruments

Four kinds of instrument measure adoption. Each counts something different, and the disagreement among them is the material of this part.

| Instrument | Source class | Who is counted | What counts as adoption | Size and frequency | Main weakness |
|---|---|---|---|---|---|
| **Business Trends and Outlook Survey (BTOS)**, US Census Bureau | Government survey | A sample representing all US employer businesses, excluding farms | The business says it used AI in any business function in the last two weeks (wording since November 2025; before that, "to produce goods or services") | Every two weeks; a special AI supplement had about 117,000 responding businesses at about a 10% response rate | Self-report; wording changed in November 2025, breaking the series; 75% of US firms have fewer than 10 employees, so firm-weighted rates (each firm counted once, whatever its size) are dominated by very small businesses |
| **Ramp AI Index**, Ramp Economics Lab | Payment records | Businesses using one corporate-card and bill-payment company, 85,000+ firms | The business paid an AI vendor (model provider, AI tool or platform) that month | Monthly | Sample skews toward technology and venture-backed firms; excludes large enterprises on other expense systems; misses free tools and AI bundled inside other software |
| **Vendor-run enterprise surveys** (for example Menlo Ventures, State of Enterprise AI) | Vendor survey plus a market model | About 400 US enterprise decision-makers | The enterprise pays for AI; dollars spent by category | Annual | Small sample; the publisher invests in AI companies (Menlo is an investor in Anthropic and in OpenRouter); totals are restated between editions |
| **Vendor usage data** (for example the Anthropic Economic Index) | Company's own disclosure | Conversations and API calls on one provider's products | What the model was asked to do, classified by task | Several reports a year | One vendor's customers only; the publisher is a model provider. **Interested party:** this chapter's author is made by Anthropic |

The Federal Reserve Board and the Federal Reserve Banks have published notes reconciling these instruments, which serve as a neutral reading of the disagreement: the Board's April 2026 note put firm adoption at about 18% at year-end 2025 on the BTOS and flagged the November 2025 question change as a break in the series; a St. Louis Fed note in June 2026 showed that how the question is asked moves the measured rate.

---

## Step 13 — Why the survey and the payments disagree

> **Source class:** government survey; payment records
> **Interested party:** Ramp publishes its index partly to show its data is better than the government's

### Why

Two ways to find out how many ranchers in a valley have struck gold. Ride out and ask each one. Or sit at the assay office and count who brought gold in to be weighed. The two counts differ for three separate reasons. The question asked changes the answer: "did you strike gold in your main business?" gets fewer yeses than "did you find any gold at all?". The assay office only sees ranchers who come to town, and the ones who come to town are not typical. And some ranchers find gold they never bring in, while others bring in gold they did not think of as a strike. The simpler reading is that one count is right and the other is broken. Each is a correct count of a different thing. The ratio between them can be decomposed, and one part of it can be measured exactly, because the survey changed its question in November 2025 while the payment records did not change at all.

### Operation

$$
\frac{a_{\text{spend}}}{a_{\text{survey}}} \;=\; \underbrace{\frac{p(\text{pays} \mid \text{index firms})}{p(\text{pays} \mid \text{all firms})}}_{S,\ \text{selection}} \;\times\; \underbrace{\frac{p(\text{pays} \mid \text{all firms})}{p(\text{says uses} \mid \text{all firms})}}_{M,\ \text{measurement}}
$$

The survey's rewording changes only the denominator of $M$. If the rewording multiplied the survey's rate by $w$, and nothing else changed, the ratio after the rewording is predicted to be:

$$
\left(\frac{a_{\text{spend}}}{a_{\text{survey}}}\right)_{\text{after}} \approx \frac{1}{w}\left(\frac{a_{\text{spend}}}{a_{\text{survey}}}\right)_{\text{before}}
$$

### Terms

- $a_{\text{spend}}$: the share of the spend index's firms that paid an AI vendor in the period
- $a_{\text{survey}}$: the share of all US employer firms that told the survey they used AI
- $p(\cdot \mid \cdot)$: probability, here a population share
- $S$: *selection*: how much more likely the index's firms are to pay for AI than all firms. Above 1 because the index's customers skew toward technology, larger firms and venture-backed firms
- $M$: *measurement*: paying for AI versus saying one uses it. It can be above or below 1: free tools push it down (used, not paid); AI bundled inside other paid software, or bought and unused, pushes it up (paid, not reported)
- $w$: the factor by which the November 2025 rewording raised the survey's measured rate at a fixed moment
- **firm-weighted**: each firm counts once, whatever its size. **Employment-weighted**: each firm counts in proportion to its employees

### If removed

Without the decomposition, the gap is explained by whichever story the reader prefers: "the government undercounts" (the spend index's publisher said this for a year) or "payment data is biased toward tech companies" (true, but not the whole gap). Both are partly right, and only the decomposition shows how much of each. Without it, a reader also misses that the largest single change in the gap was caused by the survey's wording, not by any change in businesses.

### Example

Three pairs of measurements, each pairing a survey reading with a spend reading from about the same period:

| Period | $a_{\text{survey}}$ (BTOS) | $a_{\text{spend}}$ (Ramp) | Ratio |
|---|---|---|---|
| March 2025, old wording | 8.1% | 35.5% | 35.5 ÷ 8.1 = **4.38** |
| November 2025 – January 2026, new wording | 18% | 46.6% (December 2025) | 46.6 ÷ 18 = **2.59** |
| Late August – early September 2026, new wording | 23.2% (third-party compilation of the Census tables; Census's own working paper gives about 22%) | 55.9% (September 2026) | 55.9 ÷ 23.2 = **2.41** |

The wording factor $w$ is measured from the survey alone. The Census Bureau reports the firm-weighted rate at about 10% just before the rewording and 18% just after, with no comparable change in any other source over those weeks:

$$
w = \frac{18\%}{10\%} = 1.8, \qquad
\text{predicted ratio after} = \frac{4.38}{1.8} = 2.43, \qquad
\text{observed} = 2.41\text{–}2.59
$$

The rewording alone explains almost all of the change in the gap: a ratio of 4.4 became about 2.5 because the survey changed its question, not because businesses changed their behaviour. The remaining factor of about 2.5 is $S \times M$, selection times measurement. Public data cannot separate the two, because no one publishes the survey's answers for the spend index's firms. Two observations bound the selection term. Within the spend index itself, venture-backed construction firms adopt at 77% and venture-backed food companies at 67%, far above those sectors' averages in the same index, and the index's publisher reports that funding background predicts adoption better than industry. And the survey's own employment-weighted rate is 32% against a firm-weighted 18%, so how firms are counted moves the number by a factor of 1.8 within one instrument.

This is why the curriculum-era claim "the two disagree by a factor of two" is now "two to three, and over four before November 2025". Carried forward: **national ratio ≈ 2.5 after the rewording; $w = 1.8$**.

---

## Step 14 — Rankings agree, levels do not

> **Source class:** government survey; payment records
> **Interested party:** Ramp, as in step 13

### Why

Asking ranchers and counting assay receipts give different totals for every valley. But if both methods put the same valleys at the top and the same at the bottom, the *order* is trustworthy even though no single valley's total is. That is the property a white-space filter needs: it does not need to know that 16% or 43% of construction firms use AI, only that construction is near the bottom and information is near the top. The simpler practice, picking one instrument's level and treating it as fact, makes every downstream number inherit that instrument's selection and wording. Checking the ranking against a second instrument tests whether the sector ordering survives both instruments' biases.

### Operation

> **Refresher — from M7: uncertainty in a measured rate.** A rate estimated from a sample has a standard error, and a 95% confidence interval spans about 1.96 standard errors either side of the estimate. A difference smaller than its standard error is noise. With few items, normal-approximation intervals are too narrow, and exact methods (counting outcomes directly) are the ones to report. A result that is not statistically significant is not evidence of no difference; it may mean the sample was too small to show one.

For each sector $i$ measured by both instruments:

$$
r_i = \frac{a_{\text{spend},i}}{a_{\text{survey},i}}, \qquad
\rho_S = 1 - \frac{6\sum_i d_i^2}{n(n^2 - 1)}
$$

The significance of $\rho_S$ for small $n$ is computed exactly, by counting how many of the $n!$ possible orderings would give a rank agreement at least as strong.

### Terms

- $i$: a sector, as defined in the North American Industry Classification System (NAICS), the standard US industry codes both instruments use
- $r_i$: the spend-to-survey ratio for sector $i$
- $d_i$: the difference between the sector's rank in the two instruments (rank 1 = highest adoption)
- $n$: number of sectors measured by both
- $\rho_S$: *Spearman's rank correlation*: 1 when the two orderings are identical, 0 when unrelated, −1 when reversed
- $n!$: the number of possible orderings of $n$ items ($n$ factorial)
- **exact p-value**: the share of all possible orderings that agree at least as well as the observed one, under the hypothesis that the two instruments' orderings are unrelated

### If removed

Without the ranking check, a sector's adoption level is quoted from whichever source suits the argument. A founder citing "only 16% of construction firms use AI" and an investor citing "43% of construction firms pay for AI" are both quoting real numbers. Only the ranking tells them what they agree on: construction is in the bottom third under both. Without the significance check, a seven-sector agreement is read as proof when it is suggestive.

### Example

Seven sectors appear in both instruments for about the same weeks: the BTOS cycle ending 6 September 2026 and the Ramp index for September 2026. The BTOS column is from a third-party compilation of the Census tables. The Census Bureau's own interactive tables could not be read directly for this chapter, but the compilation's national rate matches Census's own statement of about 22% to within 1.2 points.

| Sector | BTOS | Ramp | $r_i$ | Rank, BTOS | Rank, Ramp | $d_i$ | $d_i^2$ |
|---|---|---|---|---|---|---|---|
| Information | 43.5% | 79.9% | 1.84 | 1 | 1 | 0 | 0 |
| Finance and insurance | 36.5% | 73.7% | 2.02 | 2 | 2 | 0 | 0 |
| Health care | 24.7% | 42.5% | 1.72 | 3 | 6 | −3 | 9 |
| Manufacturing | 23.4% | 60.9% | 2.60 | 4 | 3 | 1 | 1 |
| Construction (A) | 16.0% | 43.2% | 2.70 | 5 | 5 | 0 | 0 |
| Retail | 15.5% | 49.9% | 3.22 | 6 | 4 | 2 | 4 |
| Accommodation and food (B) | 8.5% | 33.0% | 3.88 | 7 | 7 | 0 | 0 |

$$
\sum_i d_i^2 = 14, \qquad
\rho_S = 1 - \frac{6 \times 14}{7 \times 48} = 1 - \frac{84}{336} = 0.75
$$

Counting all $7! = 5{,}040$ orderings, 167 agree at least this well: a one-sided exact p-value of $167 / 5{,}040 = 0.033$, two-sided about 0.066.

Three readings follow.
- **The top and the bottom agree exactly.** Information and finance lead under both instruments; accommodation and food is last under both.
- **The middle reorders, and most of the reordering is noise.** Construction and retail differ by 0.5 points in the survey, well inside sampling error. The one real disagreement is health care: third under the survey, sixth under payments. A plausible explanation is that much of health care's AI arrives inside clinical and billing software that a payment index does not classify as AI spending `[SPECULATIVE]`.
- **The ratio rises as adoption falls,** from 1.8 in information to 3.9 in accommodation and food. Where adoption is rare, the few firms using a modern payment platform are disproportionately the tech-forward ones, so the selection term $S$ is largest exactly in the laggard sectors.

With seven sectors, a rank correlation of 0.75 is suggestive, not established at the conventional two-sided 5% level. The claim the filter can rest on is narrower: both instruments put information and finance at the top and accommodation and food at the bottom, and construction in the lower half. For the candidates: A's sector (construction) is low under both; B's (accommodation and food) is lowest under both; D's (health care) is mid-ranked and the instruments disagree. Carried forward: **construction 16.0% / 43.2%; accommodation and food 8.5% / 33.0%; health care 24.7% / 42.5%**.

---

## Step 15 — Which measure for which question

> **Source class:** all four instruments

### Why

A prospector asking "how many ranchers in this valley found gold?" should ride out and ask. One asking "how much gold came out of the valley?" should read the assay receipts. One asking "which valleys are richest?" can use either, and should check both. Some valleys appear in neither record: the assay office never served them, and the riders never went there. The simpler practice, one favourite instrument for every question, answers some questions well and others badly, and it never notices the valleys that no instrument covers.

### Operation

| Question | Use | Why |
|---|---|---|
| What share of all US businesses use AI? | BTOS, stating the wording and the weighting | The only instrument representative of all employer firms; report it as a lower bound under self-report |
| Which sectors lead and lag? | Both, and report only what they agree on | Step 14: the agreed ordering survives both instruments' biases |
| Is adoption rising? | One instrument, one wording, across time | BTOS's series breaks in November 2025; a cross-instrument comparison mixes levels |
| How much money is spent, and how intensively? | Payment records and vendor surveys | Surveys ask yes or no; payments measure dollars per employee |
| Small firms? | BTOS | Payment indices under-represent the smallest firms |
| What do businesses use AI *for*? | BTOS supplement (functions and tasks); vendor usage data with its flag | Payments do not record purpose |
| A sector neither instrument covers? | Neither: find a sector-specific source | Governments are not BTOS respondents; farms are excluded from BTOS; payment indices publish a few sectors only |

### Terms

- **coverage gap**: a sector or buyer that no general adoption instrument measures
- **lower bound under self-report**: the true rate is probably at least this high, because firms that use AI without recognising it as AI answer no
- **intensity**: dollars or tasks per firm or per employee, as opposed to the yes-or-no adoption rate

### If removed

Without the matching, the filter's fifth stage (low current adoption) runs on whichever number is nearest, and the white-space conclusion inherits that number's bias. Worse, the candidates in coverage gaps are scored as if they had data. Either they are scored on a neighbouring sector's figure, or "no data" is silently read as "no adoption", which is a different claim.

### Example

Coverage of the six candidates:

| Candidate | Sector | BTOS | Ramp sector series | What the filter can use |
|---|---|---|---|---|
| A | Construction | 16.0% | 43.2% | Both: low under both |
| B | Accommodation and food | 8.5% | 33.0% | Both: lowest under both |
| C | Transportation and warehousing | Measured; third-party compilations of the same cycle disagree, at 10–13% | Not published | Survey only: low |
| D | Health care | 24.7% | 42.5% | Both, but they disagree on rank |
| E | Local government | **Not covered**: governments are not businesses | **Not covered** | Neither. A sector-specific source is needed; the only figure in hand is an interested party's (YC: almost all 19,000 cities by hand) |
| F | Agriculture | **Not covered**: BTOS excludes farms | **Not covered** | Neither. A sector-specific source is needed |

Two of six candidates, E and F, sit in coverage gaps. That does not make them white space. It means stage (v) of the filter must be answered from other evidence, and Part 5 says which. Carried forward: **A, B, C, D scored on BTOS (and Ramp where published); E and F flagged as coverage gaps**.

---

## 16 — Size and depth

Two further regularities shape where adoption is low, and both appear in every instrument.

**Firm size.** Larger firms adopt more. In the Census AI supplement (November 2025 to January 2026), the firm-weighted rate was 18%, and 32% when each firm is weighted by its employees; firms with 250 or more employees were at 31%, those with fewer than 20 at about 18%; very large firms in information, professional services and finance reached 50–60%. The payment index shows the same direction (September 2026: large firms 65.7%, medium 62.5%, small 50.0%). The consequence for the filter is that a sector's average hides a gradient: a sector with low adoption made of very small firms is a different market from one made of large firms. Small firms rarely have anyone whose job is to buy software, which becomes one of Part 6's structural reasons.

**Depth.** Adoption is shallow almost everywhere. Among firms using AI in the supplement, 57% used it in three or fewer business functions, most often sales and marketing (52%), strategy (45%) and information technology (41%). Where workers use generative AI, 65% of firms limit it to three or fewer tasks, mostly writing, document analysis and information search. Spending is concentrated: in the payment index for September 2026, the top 1% of AI-paying firms spent $9,567.53 per employee per month on AI. In vendor usage data, the ten most common tasks were 32% of one provider's enterprise API traffic in late 2025, led by software development. **Interested party:** that provider is Anthropic. A vendor survey of about 400 enterprises reported the share of enterprises paying for AI rising from 55% to 65% in a year, and enterprise AI spending at an annualised $176.8 billion by September 2026 (**Interested party:** the publisher invests in AI companies). The same publisher's estimate of 2025 spending was $37 billion in its 2025 edition and $33 billion in its 2026 edition. A restatement of that size, unexplained, is a reason to use such totals for direction and not for level.

The pattern across all of Part 4: AI is used by about a fifth of US businesses on the strictest count, by about half of a technology-leaning sample on a payment count, and in both cases mostly in a few office functions. Industries whose work is physical, fragmented across small firms, or unmeasured are where use is lowest. Low adoption is necessary for white space, not sufficient: Part 5 asks what else must be true.


---

# Part 5 — The filter

```mermaid
flowchart TD
    C["Six candidates<br/>A–F"] --> S1{"(i) Pool<br/>≥ $1B a year?"}
    S1 -->|no| X1["exit"]
    S1 -->|yes| S2{"(ii) Checkable<br/>cheaply?"}
    S2 -->|no| X2["exit: F"]
    S2 -->|yes| S3{"(iii) Data<br/>exists?"}
    S3 -->|no| X3["exit"]
    S3 -->|yes| S4{"(iv) Mistakes<br/>survivable?"}
    S4 -->|no| X4["exit"]
    S4 -->|yes| S5{"(v) Adoption<br/>low on every<br/>instrument?"}
    S5 -->|no| X5["exit: D"]
    S5 -->|yes| S6{"(vi) No blocker,<br/>or a route<br/>around it?"}
    S6 -->|no| X6["exit: B"]
    S6 -->|yes| ADV["Adversarial check"]
    ADV -->|"crowded"| X7["exit: A, C"]
    ADV -->|"narrowed"| OUT["E′ → Part 6"]
```

Parts 1–4 produced a herd map and an adoption picture. Part 5 turns them, with labour statistics, into a decision about each candidate. The filter asks six questions in a fixed order, and a candidate leaves at the first question it fails. The diagram shows where each of the six candidates leaves; the steps below show why.

## 17 — The filter, and the six candidates again

The six candidates arrive at the filter carrying what Parts 1–4 established about them:

| | Candidate space | Category (step 7) | Herd status (step 11) | Adoption, survey / payments (steps 14–15) |
|---|---|---|---|---|
| A | Estimating and takeoff for specialty-trade contractors | (c) per bid; (b) per seat | crowded: 4 YC companies | 16.0% / 43.2% |
| B | Back office for independent restaurants | (c) | adjacent: 1 | 8.5% / 33.0% |
| C | Freight-broker documents and dispatch | (c) | crowded: 6 | 10–13% / not published |
| D | Appeals of denied medical claims | (d) | crowded: 6 | 24.7% / 42.5% |
| E | Municipal permit plan review | (d) | arriving: 2 | not covered / not covered |
| F | Crop scouting from imagery | (c) | adjacent: 0 | not covered / not covered |

The six stages, in order:

1. **Pool.** Is there enough money in the work, today, to support a company?
2. **Verifiability.** Can a finished unit of the work be checked for correctness cheaply?
3. **Data.** Do the inputs for each job and the records of past jobs exist, and can a new company get them?
4. **Error tolerance.** Is a mistake that slips through survivable for the buyer and the seller?
5. **Adoption.** Is AI use in the sector low, on every instrument that measures it?
6. **Blocker.** Is there no structural reason the space stays unserved, or is there a route around it?

After the six stages comes the adversarial check (step 25): a search for companies already attacking each survivor.

**Why a fixed order, and why exit at the first failure.** The order puts the cheapest questions first. Stage (i) needs only public wage tables; stage (vi) needs reading statutes and procurement records; the adversarial check needs a search of the whole market. Each stage is a precondition for the next being worth asking: there is no point checking whether the data exists for work nobody pays for. The simpler design is a weighted score: rate each candidate 1–5 on every stage and add. It fails mechanically. A score lets a strength on one stage pay for a fatal flaw on another, so a candidate with a vast labour pool and a legal bar on selling the service scores well, and the bar is discovered after the money is spent. Exit at first failure makes every stage a veto.

---

## Step 18 — Stage (i): the labour pool

> **Source class:** government wage and compensation statistics; government farm-expenditure survey
> **Interested party:** none

### Why

A claim is worth staking only if the vein can pay for the shaft. The first assay a prospector runs is not of quality but of quantity: how much ore is down there in total. Two simpler measures are tempting, and both fail. The first is headcount: "a million bookkeepers" sounds like a market, but a headcount says nothing about wages, and a million low-wage hours can be worth less than a hundred thousand skilled ones. The second is an occupation's whole wage bill: it counts every hour of every person with the title, in every industry, when the product would take over only some of their tasks, in one industry. Both overstate the pool, and an overstated pool passes candidates that cannot support a company. The pool that matters is the money spent each year on the specific work the product would do, in the specific industry it would sell to. It must then be compared against a threshold derived from what a company needs, not chosen by feel.

### Operation

$$
L \;=\; \frac{1}{s}\sum_{i} E_i \, W_i \, \tau_i
\qquad\qquad
L_{\min} \;=\; \frac{R^\star}{\alpha\,\sigma}
\qquad\qquad
\text{pass if } L \ge L_{\min}
$$

### Terms

- $L$: the annual *labour pool*: what employers spend each year, fully loaded, on the work the product would take over, in dollars per year
- $i$: an occupation that does part of the work
- $E_i$: employment in occupation $i$, in the target industry, from the Occupational Employment and Wage Statistics (OEWS)
- $W_i$: that occupation's mean annual wage, in dollars, from the same table
- $\tau_i$: the *task share*: the fraction of those workers' hours spent on the work in question, between 0 and 1
- $s$: the wage share of total compensation (step 3). Dividing by $s$ converts a wage bill into what the employer actually pays, benefits included
- $R^\star$: the annual revenue a company in this space must be able to reach to justify venture funding, in dollars. A convention, not a law; $100 million is the usual bar
- $\alpha$: the fraction of the buyer's labour cost the service charges (step 6)
- $\sigma$: the share of the whole pool one company could plausibly win, between 0 and 1
- $L_{\min}$: the smallest pool that can support $R^\star$
- **industry-specific estimates**: OEWS also publishes employment and wages by occupation within each industry, which is what lets $E_i$ be restricted to the target industry

### If removed

Without the pool, every candidate looks worth pursuing, and the filter spends its expensive later stages on spaces that could never pay. Without the threshold, the pool is computed and then judged by impression, which reproduces whatever the analyst already believed. And without the task share $\tau_i$, the pool for "restaurant back office" is the entire wage bill of restaurant managers, about six times too large, and the error passes candidates whose real pool is below the line.

### Example

The threshold first. With $R^\star = \$100$ million, $\alpha = 0.40$ (step 6) and $\sigma = 0.25$ `[ESTIMATE: a quarter of a fragmented market is an aggressive but achieved share for a category leader]`:

$$
L_{\min} = \frac{\$100\text{M}}{0.40 \times 0.25} = \frac{\$100\text{M}}{0.10} = \$1.0\text{ billion a year}
$$

Then each candidate's pool. Employment and wages within an industry come from OEWS's industry-specific tables (May 2023, the latest read); national occupation figures are May 2025. Every task share is an estimate, stated so it can be challenged. The wage share is 0.700 for private industry (step 3) and 0.612 for state and local government, where benefits are a larger part of compensation (June 2026).

| | Occupation, industry | $E_i$ | $W_i$ | Wage bill | $\tau_i$ `[ESTIMATE]` | $s$ | $L$ |
|---|---|---|---|---|---|---|---|
| A | Cost estimators, building equipment contractors (electrical, plumbing, mechanical) | 31,870 | $84,770 | $2.702B | 0.60: takeoff and pricing | 0.700 | **$2.32B** |
| B | Food service managers, all industries | 238,430 | $74,880 | $17.854B | 0.125: a quarter of hours on invoices, inventory and payroll preparation, times one half for independents | 0.700 | **$3.19B** |
| C | Cargo and freight agents, freight transportation arrangement | 61,510 | $53,260 | $3.276B | 0.60: documents, carrier paperwork, tracking | 0.700 | **$2.81B** |
| D | Billing and posting clerks, all industries | 404,060 | $51,070 | $20.635B | 0.05: half in health care, a tenth of their hours on denials | 0.700 | $1.47B |
| D | Medical records specialists | 194,720 | $56,790 | $11.058B | 0.10: a tenth of hours assembling records for appeals | 0.700 | $1.58B |
| D | Total | | | | | | **$3.05B** |
| E | Construction and building inspectors, local government | 48,800 | $71,840 | $3.506B | 0.30: plan review rather than site inspection | 0.612 | **$1.72B** |
| F | Soil and plant scientists, all industries | 15,730 | $87,720 | $1.380B | 0.30: field scouting | 0.700 | **$0.59B** |

Two cross-checks. Candidate A's pool divided by step 3's cost of one bid, $\$2.316\text{B} \div \$469.26$, is about 4.9 million bid-equivalents a year, a plausible count for a national population of specialty contractors. Candidate E's pool understates the work: inspectors employed by architecture and engineering firms (40,640 at $73,740) add another $1.28B at the same task share, and much of that is plan review done for applicants. E passes on the city-side pool alone.

Five candidates pass. F fails, at 0.59 of the threshold, and the failure is informative rather than final. OEWS covers employers, so it misses self-employed crop consultants and most farm operators; more importantly, F's product would not mainly replace hours. Targeted spraying replaces *chemicals*. US farms spent $21.3 billion on agricultural chemicals in 2025, out of $490.3 billion of total production expenditures. A product that cut chemical spending by a tenth would redirect $2.13 billion a year, above the threshold. Stage (i) as written measures labour; its purpose is to measure money the product could redirect. For a product that saves inputs rather than hours, the stage must be run on the input pool, and on that pool F passes.

Carried forward: **$L_{\min} = \$1.0$B; A $2.32B, B $3.19B, C $2.81B, D $3.05B, E $1.72B (city side), F $0.59B labour, passing on a $21.3B input pool**.

---

## Step 19 — Stage (ii): can the work be checked cheaply?

> **Source class:** vendor-reported pilot results; statute; government test reports
> **Interested party:** the plan-review accuracy figures are the vendor's own

### Why

An assay office makes ore tradeable. Ore whose grade can be tested in an afternoon sells at a known price; ore whose grade is known only after smelting is a gamble, and nobody pays full price for a gamble. The same holds for work sold as a finished unit. Step 6 showed that an AI-native service's margin is set by the hours a qualified person spends checking each unit, and that margin reaches zero at 3.18 hours for a bid. So the question for the filter is not whether the model can do the work. It is whether a finished unit can be confirmed correct for much less than the cost of doing it again. The simpler test, "is the model accurate on a demonstration?", fails because accuracy without a cheap check is unusable: someone must still find the wrong units, and if finding them costs as much as doing the work, the service saves nothing.

### Operation

> **Refresher — from M6: the verifier is the binding constraint.** Whatever rule picks among a model's attempts, it can submit a correct answer only if one was produced, and only a *verifier* (a check of correctness) turns "produced somewhere" into "submitted". A verifier is described by its false-positive rate (wrong work it accepts), its false-negative rate (right work it rejects) and its cost per check. Cheap, exact verifiers exist for generated arithmetic, maths with answer keys, code with tests, formal proofs and games; agent tasks in a sandbox have state checks of partial coverage. Open-ended writing, advice and synthesis have no exact check: the graders cost about as much as generating and share the generator's errors. Gains from spending more compute concentrate where the cheap verifier exists.

$$
\nu \;=\; \frac{v}{k_{\text{labour}}},
\qquad
\text{pass if } \nu \le 0.25
$$

### Terms

- $v$: the cost, in dollars, of confirming that one finished unit is correct, by any combination of automatic checks and a qualified person's review
- $k_{\text{labour}}$: the fully loaded cost of a person doing the same unit from scratch (step 3)
- $\nu$: the *check ratio*: checking cost as a fraction of doing cost
- **0.25**: the pass line. For candidate A it is the same as two hours of review per eight-hour bid, which step 6 showed leaves a 36.8% margin at $\alpha = 0.40$; above it, margin falls toward the break-even of 3.18 hours
- **automatic check**: a test run by software, such as totals that must match or a value looked up in a registry, at near-zero cost
- **delayed ground truth**: an exact verdict that arrives only later, from the world, such as an insurer paying or refusing a claim
- **rule-checkable provision**: a code requirement stated as a measurement or count (a width, a clearance, a rating), as opposed to one that requires judgment

### If removed

Without this stage, the filter passes work that demos well and cannot be sold as finished units. The service either delivers unchecked work, and its error rate becomes the buyer's problem until the buyer leaves, or it checks every unit by hand, and its margin becomes step 6's two-hour row or worse. M6's lesson, that the verifier sets how far a model's attempts can be cashed, holds for a business as for a benchmark.

### Example

Candidate A: step 6 assumed one hour of review on an eight-hour bid, so $\nu = 1/8 = 0.125$. Part of that hour can be automated: counts on one sheet must agree with the schedules on another, and every line item must map to a priced material. **Pass.**

| | What checks a finished unit | Automatic part | $\nu$ | Verdict |
|---|---|---|---|---|
| A | An estimator reviews the takeoff; counts cross-checked against schedules | partial | 0.125 | pass |
| B | Invoice lines must sum to the invoice total; totals must match the supplier's statement and the bank payment | most units | near 0 | pass |
| C | Rate confirmation, bill of lading and carrier invoice must agree; the carrier's operating authority is looked up in the federal registry kept by the Federal Motor Carrier Safety Administration (FMCSA) | most units | near 0 | pass |
| D | The insurer's response to the appeal is exact but arrives weeks later; the appeal's facts can be checked against the record now | partial, plus delayed ground truth | low `[ESTIMATE]` | pass |
| E | Rule-checkable provisions by software; judgment provisions by a licensed reviewer | partial | under 0.25 for single-trade plans `[ESTIMATE]` | pass |
| F | A person walks the field, or the season's yield map arrives months later | none | about 1 | **fail** |

Candidate E deserves the detail, because the evidence is mixed and the mixture is the point. In a pilot in Seattle, one vendor reported 87% accuracy on checking whether submissions were complete and 92% on design compliance (**Interested party:** the figures are the vendor's). St. Petersburg, Florida tested more than 20 AI systems and found they struggled with code provisions that require judgment. Both are consistent with the split in the Terms: measurements and counts can be checked by software; judgment cannot yet. Florida's legislature has drawn the same line in law: for *single-trade* plans (one discipline, such as electrical or mechanical), a licensed *private provider* (a professional the applicant hires to perform the review the city would otherwise perform; step 23) may use "an automated or software-based plans review system". So for single-trade work the check is cheap by statute as well as by engineering. **Pass, for the rule-checkable part.**

Candidate F fails. Imagery of a field is abundant, but confirming that a flagged patch is a particular pest or disease requires a person in the field, which is the work being replaced, or waiting for the yield map at harvest. A new entrant has no cheap check. Step 24 shows how the incumbents in F got around this.

Carried forward: **A $\nu = 0.125$; B and C near 0; D and E pass on partial checks; F fails (ii)**.

---

## Step 20 — Stage (iii): does the data exist, and who holds it?

> **Source class:** court ruling as reported by trade press; industry standards
> **Interested party:** none

### Why

A vein exists, for practical purposes, only if someone holds the survey maps. A prospector needs two kinds: the map of this particular claim, which tells where to dig, and the record of past assays across the district, which tells what the rock usually means. Work sold as a service needs the same two things. The inputs for each job must arrive with the job, and records of past jobs with known outcomes must exist so the system can be built and checked. The simpler test, "is there a lot of data in this industry?", fails because volume is not access. The data that matters is often held by a third party (a software vendor, a records system, a code publisher) who can price it, ration it or withhold it.

### Operation

$$
\text{pass} \iff D_{\text{in}} \wedge D_{\text{hist}}, \qquad \text{record the gatekeeper } G \text{ for each}
$$

### Terms

- $D_{\text{in}}$: true if the inputs for each unit of work arrive with the job, handed over by the buyer
- $D_{\text{hist}}$: true if labelled past examples (past inputs with their correct outputs) exist and a new company can obtain them, from customers or from public records
- $\wedge$: logical "and"
- $G$: the *gatekeeper*: a party other than the buyer who controls access to some of the data. A gatekeeper does not fail the stage; it is recorded, because step 23 asks whether it amounts to a blocker
- **encumbered data**: data that exists and is reachable but subject to someone else's rights or price

### If removed

Without this stage, the filter passes spaces where the work is checkable and the money is real but the inputs sit in a system the startup cannot reach. The company is then built on a data-access agreement it has not yet signed, with a counterparty who may compete with it.

### Example

F has already left at stage (ii). For the five remaining:

| | $D_{\text{in}}$ | $D_{\text{hist}}$ | Gatekeeper $G$ | Verdict |
|---|---|---|---|---|
| A | Drawings and specifications come with every bid invitation | The contractor's past bids and the quantities actually installed | none beyond the customer | pass |
| B | Supplier invoices arrive by email or on paper | Sales and inventory data in the point-of-sale system | the point-of-sale vendor, through its interface | pass, with $G$ |
| C | Load tenders, rate confirmations, bills of lading arrive per load | Broker's own load history | load-board operators for market data | pass, with $G$ |
| D | Denials arrive as standard reason codes on the electronic remittance (claim adjustment reason codes) | Past denials and appeal outcomes in the provider's billing system | the electronic health record (EHR) vendor for clinical records; access governed by the Health Insurance Portability and Accountability Act (HIPAA), through a business-associate agreement | pass, with $G$ |
| E | Plans come with every permit application | Past correction letters from plan examiners, often public records `[ESTIMATE: varies by jurisdiction]` | the code text: see below | pass, encumbered |

Candidate E's gatekeeper is unusual. Building codes become law when a state or city adopts them, but the model codes are written and copyrighted by the International Code Council (ICC), which charges for access. A federal court ruled for UpCodes, a company that published adopted codes online, on fair-use grounds, and the code council continued to litigate on other grounds (reported January 2021). The code text can therefore be used, but on terms another party contests. That is encumbered data, and step 27 lists it among the structural reasons.

Carried forward: **A–E pass (iii); gatekeepers recorded for B, C, D; E's code text encumbered**.

---

## Step 21 — Stage (iv): can a mistake be survived?

> **Source class:** statute
> **Interested party:** none

### Why

A misjudged assay costs a sale. A misjudged pit prop costs a life. Both are errors in the same trade, and the trade treats them completely differently: the first is priced into the business, the second is prevented at any cost. Work sold as a service must sit on the survivable side, or be arranged so that a qualified person stands between the error and the harm. The simpler test, "is the model's error rate low?", fails because the question is not how often errors happen but what one error costs and who catches it. A 1% error rate is fine for invoice coding and catastrophic for fire exits.

### Operation

$$
\text{tolerable if}\quad q_{\text{miss}} \cdot C_{\text{err}} \;<\; p - c_{\text{unit}}
\quad\text{or}\quad \text{a later check catches errors before harm}
$$

### Terms

- $q_{\text{miss}}$: the fraction of units with an error that review does not catch
- $C_{\text{err}}$: the cost one such error imposes, on the buyer or the seller, in dollars
- $p - c_{\text{unit}}$: the gross profit per unit (step 6). Expected error cost must fit inside it, or the service loses money on average
- **later check**: an independent control downstream of the service (a month-end reconciliation, a field inspection) that catches errors before they cause harm
- **sign-off**: a licensed person accepting legal responsibility for a unit, usually by signature or sworn statement

### If removed

Without this stage, the filter passes work where the service's margin is swallowed by the cost of the errors it ships, or where one error ends the company. The usual symptom is a service that is profitable per unit and bankrupt per year.

### Example

Candidate A, with step 6's numbers: gross profit per bid is $\$187.70 - \$59.92 = \$127.78$. If a missed item on a won job costs the contractor $C_{\text{err}} = \$5{,}000$ `[ESTIMATE: an omitted circuit or fixture run on a small commercial job]`, the tolerable miss rate is

$$
q_{\text{miss}} < \frac{\$127.78}{\$5{,}000} = 2.6\% \text{ of bids}
$$

before counting that the contractor sets the final price and reviews the bid. That is attainable with one hour of review. **Pass.**

| | What one error costs | What catches it later | Verdict |
|---|---|---|---|
| A | A loss on a won job, or a lost bid | The contractor's own review and markup | pass |
| B | A mis-costed item | Month-end reconciliation against supplier statements | pass |
| C | A delayed payment; at worst, a load given to a fraudulent carrier | Payment matching; registry checks | pass |
| D | A second denial; a false statement creates legal liability | The insurer's review; appeal deadlines allow resubmission | pass, with sign-off |
| E | A missed violation can be a life-safety failure | Field inspections during construction; a licensed reviewer's sworn affidavit | pass only with sign-off |

E passes as a *licensed review service*, not as unsupervised software. Florida's statute requires the private provider to certify compliance under oath, and that sworn statement is what makes the error survivable: a licensed person, insured and accountable, stands between the software and the building. The exception is the class of single-trade plans where the statute already permits software review.

Carried forward: **A tolerable miss rate 2.6% of bids; A, B, C pass; D and E pass with licensed sign-off**.

---

## Step 22 — Stage (v): is adoption low?

> **Source class:** government survey (BTOS); payment records (Ramp); local-government surveys; procurement records
> **Interested party:** Ramp sells corporate cards and publishes the index; Tyler Technologies sells software to local governments; YC (the 19,000-city count)

### Why

A valley where every rancher already pans the creek has been worked, and a newcomer competes with every pan in it. A valley where nobody pans is worth a look, but emptiness alone proves nothing: it may be empty because there is no gold. Low adoption is therefore necessary and not sufficient, which is why this stage comes fifth, after the stages that test whether there is gold at all. Part 4 showed that the two instruments disagree on levels by two to three times and agree on order. The simpler practice, comparing a sector's rate on one instrument against a fixed cutoff such as "below 20%", fails twice: the cutoff means different things on instruments whose levels differ by 2.4×, and a sector that looks low on one instrument can look average on the other. Step 15's rule applies: for a lead-and-lag question, report only what the instruments agree on.

### Operation

$$
a_{X,j} = \frac{\text{rate}_{X,j}}{\text{rate}_{\text{all},j}},
\qquad
\text{pass if } a_{X,j} < 1 \text{ for every instrument } j \text{ that covers sector } X
$$

### Terms

- $a_{X,j}$: *relative adoption* of sector $X$ on instrument $j$: the sector's rate divided by the all-business rate on the same instrument, same period
- $j$: an instrument, here BTOS or the Ramp index
- **every instrument that covers**: a sector covered by both must be below average on both; a sector covered by one is judged on one, and the verdict is weaker
- **coverage gap** (step 15): a sector no general instrument measures. Its stage (v) is answered from sector-specific evidence, flagged as weaker

### If removed

Without this stage, the filter passes spaces where buyers already use AI widely, which means where vendors already sell to them, and the analysis rediscovers the herd under another name. Without the ratio, the stage inherits one instrument's level and its bias, and the same sector passes or fails depending on which number the analyst happened to read first.

### Example

All-business rates for the same period: 23.2% on BTOS (cycle ending 6 September 2026) and 55.9% on the Ramp index (September 2026). Sector rates from step 14:

| | Sector | BTOS | $a$, BTOS | Ramp | $a$, Ramp | Verdict |
|---|---|---|---|---|---|---|
| — | Information (reference) | 43.5% | 1.88 | 79.9% | 1.43 | above on both |
| A | Construction | 16.0% | **0.69** | 43.2% | **0.77** | pass |
| B | Accommodation and food | 8.5% | **0.37** | 33.0% | **0.59** | pass |
| C | Transportation and warehousing | 10–13% | **0.43–0.56** | not published | — | pass, one instrument |
| D | Health care | 24.7% | **1.06** | 42.5% | **0.76** | **fail**: instruments disagree |
| E | Local government | not covered | — | not covered | — | see below |

A and B are below average on both instruments, by margins far larger than any plausible sampling error. C is low on the only instrument that covers it.

D is the instructive case. It is below average on payments and slightly above on the survey, by $24.7 - 23.2 = 1.5$ points. Whether 1.5 points exceeds the sampling error cannot be computed from the compiled table, which carries no standard errors. M7's rule (refreshed in step 14) is that a difference smaller than its standard error is noise, so the honest reading is "not established either way". By step 15's rule, a sector is called low only where the instruments agree, so D fails stage (v): its low adoption is not established. The verdict is weak on its own; step 11 had already found six companies attacking D, and the adversarial check would have discarded it.

E sits in a coverage gap and needs its own evidence. A National League of Cities survey found 96% of mayors interested in AI, but only 10% of cities with staff dedicated to it and 9% with formal policies; a survey by a local-government software vendor found 33% with an AI policy (**Interested party:** Tyler Technologies sells to these buyers). For plan review specifically, the deployments that can be named are few: Austin adopted AI plan-review software in 2024 after a three-month pilot; Seattle ran a pilot; Denver signed a five-year contract of about $4.6 million (March 2026); Naples, Florida approved $514,096 (June 2026); Kingston, Ontario went into production (July 2026). Against roughly 19,000 US cities (YC's count, **Interested party**), a handful of deployments is low adoption on any reading. **Pass, on sector-specific evidence, flagged weaker.**

Carried forward: **$a$ for A 0.69 / 0.77, B 0.37 / 0.59, C 0.43–0.56, D 1.06 / 0.76 (fails); E passes on sector-specific evidence; survivors A, B, C, E**.

---

## Step 23 — Stage (vi): is something structural in the way?

> **Source class:** statutes; vendor announcements; funding announcements
> **Interested party:** none

### Why

Some claims sit on land a prospector cannot legally work. Others are reachable only by a road the company store owns, and every load of ore pays the store's toll. Gold is there, it can be assayed, the maps exist, and the valley is unworked, but something other than geology keeps it that way. That something is a *structural reason*: a feature of the law, the market or the physical world that would stop any entrant, however good its product. The simpler assumption, that an unworked valley means nobody thought of it, is the most expensive error in the procedure, because a structural reason is discovered only by building, selling and failing. The stage asks the question before the money is spent, and it asks one more thing: whether a route around the blocker exists today.

### Operation

$$
\text{pass if } \big(\text{no reason } \rho_k \text{ applies}\big) \;\vee\; \big(\text{a route around every applicable } \rho_k \text{ exists today}\big)
$$

The check runs through the six reasons in the Terms, in order. Step 27 classifies them by whether, and when, they fall.

### Terms

- $\rho_1$, **regulatory liability**: the law requires a licensed person or a public official to make or sign the decision, so the work cannot be sold as software alone
- $\rho_2$, **unavailable or encumbered data**: the data the work needs is held by a party that will not share it, or shares it on terms it controls
- $\rho_3$, **physical-world interface**: the work needs hands, sensors or machines in a particular place, so it cannot be delivered as software
- $\rho_4$, **fragmented buyers without budget authority**: the buyers are many and small, and the person who feels the pain does not control a budget for solving it, so selling costs more than a customer is worth
- $\rho_5$, **near-zero error tolerance**: a single error costs more than all the savings, so no error rate short of zero is acceptable
- $\rho_6$, **incumbents whose moat is distribution**: companies already selling to the buyer can add the capability to a product the buyer has, faster than a newcomer can win the buyer
- $\vee$: logical "or"
- **route around**: a different buyer, channel or legal pathway that the blocker does not cover

### If removed

Without this stage, the filter's output is a list of spaces that pass every economic test and are unserved for reasons the economics cannot see. The company built on one of them discovers its blocker in the market: a regulator who will not accept the output, a buyer who cannot sign a contract, an incumbent who ships the feature for free.

### Example

| | Applicable reasons | Route around today? | Verdict |
|---|---|---|---|
| A | none | — | pass |
| B | $\rho_4$, $\rho_6$ | no | **fail** |
| C | none | — | pass |
| E, sold to cities | $\rho_1$, $\rho_2$, $\rho_4$ | yes: sold to applicants | pass as E′ |

**B.** The buyer is an independent restaurant: an owner-operator who feels the back-office pain personally and has no budget line for it beyond a part-time bookkeeper ($\rho_4$). The vendors who already reach that owner are adding the capability. Restaurant365 launched its own AI features in May 2026. MarginEdge, which serves more than 13,000 restaurants at about $350 per location per month, raised an \$80 million Series D in August 2026. Toast, the point-of-sale vendor, owns the invoice-processing product xtraCHEF. These incumbents have the customer, the data interface (step 20's gatekeeper is one of them), and the bill already being paid ($\rho_6$). No route around exists that does not pass through one of them. **Fail.**

**E.** Sold to cities, plan review meets three reasons at once. A public official must approve the permit ($\rho_1$). The code text is encumbered (step 20, $\rho_2$). And the buyer is 19,000 separate governments, each procuring on its own cycle, as Naples's and Denver's contracts show ($\rho_4$).

A route around all three exists, and it was built by state legislatures between 2023 and 2026. A *private provider* is a licensed professional the applicant hires to perform the plan review the city would otherwise perform.

- **Florida**, under statute §553.791:
  - The owner may hire a licensed private provider for plan review, inspections or both.
  - The local building official may not repeat that review.
  - The city may not charge plan-review fees when a private provider is used.
  - Since 2025, single-trade plans may be reviewed with an automated or software-based system, certified by the provider's sworn affidavit.
- **Texas**, under Local Government Code chapter 247:
  - Since 2023, an applicant may obtain third-party review if the city misses its deadlines.
  - Since September 2025, home backup power installations (generators, batteries and standby systems) may be reviewed by qualified third parties, including licensed master electricians.
  - Those third parties may use software designed to automate the review without additional manual review.
  - The city must issue its approval within three business days of the reviewer's notice.
  - The city is not liable for the reviewer's work.

On this route the buyer is the applicant, who pays to save weeks; the official's approval follows the provider's sworn review; and the liability sits with an insured licensed reviewer, which is exactly the sign-off step 21 required. **Pass, as E′**: plan review performed by a licensed private provider, sold to applicants, in states whose statutes allow it.

Carried forward: **A, C pass (vi); B fails ($\rho_4$, $\rho_6$); E passes as E′ via the private-provider statutes (Florida 2025, Texas 2023 and 2025)**.

---

## Step 24 — Non-language areas: the filter meets M11's table

> **Source class:** vendor-reported deployment figures; acquisition record
> **Interested party:** Deere's acreage, herbicide and yield figures are its own; Taranis's acreage and data counts are its own

### Why

Some ore lies in country the old prospectors never learned: placer gold in a riverbed, not a vein in rock. The same assay applies, but the tools differ and so does what runs out first. Non-language AI (vision, robotics, scientific models) passes or fails the same six stages, but M11 found that each area is held back by one binding constraint, and that constraint predicts the stage where a small entrant will fail. The simpler practice runs the filter on a non-language candidate exactly as on a document workflow, and it produces surprises: F looked empty in the herd map (step 11 found no YC companies), passed stage (i) on inputs, and failed stage (ii) for a reason that turns out to be the whole story of the field.

### Operation

> **Refresher — from M11: what made each non-language area work.** Every non-language area that works had one of five things unusually good: a data source, a cheap verifier, a simulator, a benchmark with ground truth, or a regulatory opening. Each area also has one binding constraint now. Robotics is limited by data: robot experience that covers its own mistakes. Autonomous vehicles are limited by regulation: proof of safety on rare events and staged permits. Video generation is limited by compute: attention cost over very long sequences. Weather and materials are limited by data: reanalysis quality, and experimental verification of candidates. Formal mathematics has a perfect verifier and is limited by compute for search. The model is usually the most visible part of the system and rarely the binding one.

| Binding constraint (M11) | Filter stage it hits for a small entrant | Small-team attack |
|---|---|---|
| **Data**: labelled experience is scarce or held by whoever runs the machines | (ii) no cheap check, or (iii) no obtainable history | Only with a data source the incumbent lacks |
| **Regulation**: permits, approvals, proof of safety | (vi) $\rho_1$ | Only where a regulatory opening exists |
| **Compute**: cost per sample high relative to the price the buyer pays | (i), through margin: the cost side of step 6 | Where price per unit is high, or cost is falling fast |
| **Perfect verifier** available | passes (ii) easily | Strongest case, if the pool is large |

### Terms

- **non-language area**: an application whose input or output is mainly images, sensor data, physical action or scientific structure rather than text
- **binding constraint**: the one input whose shortage limits progress now; relaxing anything else changes little (M11)
- **enabling factor**: the unusually good input that made an area work: a data source, cheap verifier, simulator, benchmark or regulatory opening
- **data flywheel**: the loop in which a product deployed in the field generates the labelled data that improves it, so the largest installed base gets the best data

### If removed

Without the mapping, non-language candidates are judged on their demos. A drone image with a pest circled looks like the hard part done, while the binding constraint, confirmed labels at scale, is held by whoever already has machines in the field. The opposite error also follows: a regulation-limited area such as autonomous vehicles is attacked with a better model, when the model is not what binds.

### Example

Candidate F is data-limited in M11's sense. Imagery is abundant; what is scarce is confirmed labels: this patch, on this date, was this pest at this density, and treating it changed the yield by this much. Step 19 found that a new entrant has no cheap way to produce those labels. The incumbents solved it with a data flywheel.

- **Deere.** It bought Blue River Technology in 2017 for $305 million. Its See & Spray system, launched in 2021, uses boom-mounted cameras to tell weeds from crop and fire individual nozzles. In 2025 it ran on more than 1,000 machines across more than 5 million acres, and Deere reports that it cut non-residual herbicide use by nearly 50% on those acres. Every pass of a sprayer is also a labelled observation, which is the cheap verifier F lacks. Deere prices it at $1 per fallow acre and $5 per in-crop acre, with a guarantee that the farmer pays only if it saves money. Even at the in-crop price on all 5 million acres, fee revenue is at most $5 \times 5$ million $= \$25$ million a year. The money is in the machines and the input savings, not the software fee. Lab to 5 million acres took nearly a decade.
- **Taranis.** Founded in 2015, it had raised $100 million by its Series D. It reports more than 3 million subscribed acres, sold through agricultural retailers and crop-protection companies, and a dataset of more than 200 million labelled data points (company figures).

F's empty cell in the YC directory meant that the accelerator's founders were not there. The market was not empty: the space is served by an equipment maker whose moat is a dealer network and a fleet that collects its own labels, and by a specialist that spent a decade and \$100 million building a dataset. That is two structural reasons together, physical-world interface ($\rho_3$) and encumbered data ($\rho_2$), and step 27 classifies them.

Carried forward: **F is data-limited (M11), fails (ii) for an entrant; incumbents Deere (5M acres in 2025; $305M acquisition 2017; fee revenue at most $25M a year) and Taranis ($100M raised; 3M acres claimed); structural: $\rho_2$, $\rho_3$**.

---

## Step 25 — The adversarial check

> **Source class:** accelerator directory; company and investor announcements; funding databases; city procedures
> **Interested party:** company figures are each company's own

### Why

Before driving stakes, a careful prospector rides the boundary of the claim and looks for other stakes, including ones never filed at the registry office. The registry is the YC directory, and it records only one accelerator's companies. Many funded competitors never went through YC, and the strongest competitor is often an established vendor that files no claim at all because it already owns the road. The simpler practice, declaring white space wherever the herd map is thin, fails because the herd map was built from one accelerator. Step 24 showed the failure on F: no YC company, and the market already served by a $305 million acquisition. So every survivor of the six stages is searched for again, outside the directory, before it is called a candidate.

### Operation

For each survivor:

1. Search three places: the accelerator directory (step 9), funding announcements and databases beyond the accelerator (step 10), and the vendors already selling to the same buyer.
2. Count $n$, the *credible entrants*: companies funded beyond a first round, or with paying customers, selling the same work to the same buyer.
3. Decide:

$$
\text{discard if } n \ge 3 \text{ and the thesis cannot name, for each entrant, why it fails in this wedge}
$$

$$
\text{otherwise carry forward, narrowed to a wedge the entrants do not hold, with each named entrant as an obligation the thesis must answer}
$$

### Terms

- $n$: the count of credible entrants in the same wedge, selling to the same buyer
- **credible entrant**: funded beyond a first round, or with named paying customers; a pitch deck does not count
- **wedge**: the first, narrow product a company sells, chosen so that it can win there before expanding (defined with the thesis in the system section)
- **obligation**: a named competitor the thesis must answer in Part 7, by saying why that competitor will not take the wedge
- **3**: the discard line. A convention: one or two entrants leave room for a differentiated third; three or more funded ones, in the same wedge, usually mean the space is a race on distribution

### If removed

Without the check, the filter's output contains spaces that are unfamiliar to the analyst rather than unserved. A thesis is then written for a market with a $1.2 billion competitor in it, and the competitor is discovered by the first customer asked.

### Example

| Survivor | In the directory (step 11) | Beyond the directory | $n$ | Verdict |
|---|---|---|---|---|
| A | Fresco, Bild AI, Semble, Rudus | Togal.AI (since 2019; 2,600 users, company claim); Beam AI (its parent Attentive.AI raised a $30.5M Series B, November 2025); Drawer AI (electrical takeoff and estimating; funding not read) | 6+ | **discard** |
| C | Lighthouz AI, Cartage, Burt, Peer, TrueMile, LinkLane | HappyRobot (from an earlier YC batch): a $150M Series C at a $1.2B valuation in August 2026, more than 150 enterprise customers, including 8 of the 10 largest US freight brokers (company claim) | 7+ | **discard** |
| E, sold to cities | Permitify, Verdant | CivCheck (20+ cities); Archistar (Austin; Kingston, Ontario); CodeComply.ai (with CivicPlus, March 2026); SwiftGov; Blitz | 7 | **discard** |
| E′, sold to applicants | — | GreenLite; Freedom Code Compliance; PermitFlow (prepares applications, does not review) | 2 | **carry forward, narrowed** |

A and C were already marked crowded in step 11. The check confirms it, and adds that the strongest competitor in each is not in the directory window at all. In C, the largest entrant is a unicorn with most of the largest buyers already signed.

E′ needs the detail, because it is what Part 7 inherits:

- **GreenLite.**
  - It calls itself the first software-driven private provider.
  - It raised a $28.5 million Series A (September 2024) and a $49.5 million Series B (September 2025).
  - It serves national retail chains (Walgreens, O'Reilly Auto Parts and TD Bank are named) and production home builders, and partners with cities directly.
  - Its wedge: commercial projects for multi-site owners, across many jurisdictions.
- **Freedom Code Compliance.**
  - It describes itself as Florida's AI-native private provider, under the same statute.
  - It claims single-trade reviews in minutes, single-family reviews in hours, commercial reviews in one to two days, and video inspections.
  - It serves Florida only, and states that licensed professionals make every call.
  - Its wedge: Florida residential and single-trade work.
- **PermitFlow.**
  - It raised a $54 million Series B in March 2026.
  - It prepares and files permit applications for builders. It does not perform the review.
  - It is adjacent to E′ (it serves the same buyer) and a likely channel or competitor later.
- **SolarAPP+.**
  - A free automated permitting platform for residential solar and batteries, built by the National Renewable Energy Laboratory (NREL).
  - At least one Texas city's published procedure accepts it for third-party review under the 2025 law.
  - It sets the price of the simplest residential solar reviews at zero.

So $n = 2$ AI-native private providers. They hold distinct wedges: national commercial work, and Florida residential work. A free public tool holds residential solar. The space survives the check only by narrowing to work none of them holds, and Part 7 must name that work and answer GreenLite and Freedom by name.

**The filter's result, stage by stage:**

| | (i) | (ii) | (iii) | (iv) | (v) | (vi) | Adversarial | Outcome |
|---|---|---|---|---|---|---|---|---|
| A | $2.32B ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | $n \ge 6$ | discarded: crowded |
| B | $3.19B ✓ | ✓ | ✓ | ✓ | ✓ | ✗ $\rho_4, \rho_6$ | — | exits (vi) |
| C | $2.81B ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | $n \ge 7$ | discarded: crowded |
| D | $3.05B ✓ | ✓ | ✓ | ✓ | ✗ not established | — | — | exits (v) |
| E | $1.72B ✓ | ✓ partial | ✓ encumbered | ✓ with sign-off | ✓ sector-specific | ✓ as E′ | $n = 2$ | **survives, narrowed** |
| F | $0.59B labour; $21.3B inputs ✓ | ✗ | — | — | — | — | — | exits (ii) |

One candidate in six survives, and only in narrowed form. That is the filter working as intended: it kills ideas cheaply, on paper, before money is spent on them. It also shows something the herd map alone could not: the two candidates that looked most crowded in step 11 (A and C) passed every economic stage. Crowding happened there for the same reason the filter passes them. The pools are large, the work is checkable, and adoption is low. Every analyst running the same arithmetic reached the same answer.

Carried forward: **A, C discarded ($n \ge 6$ and $n \ge 7$); E′ carried forward with obligations: GreenLite (national commercial), Freedom Code Compliance (Florida residential and single-trade), SolarAPP+ (free residential solar); PermitFlow adjacent**.


---

# Part 6 — Why unserved: untried or structural

```mermaid
flowchart TD
    Q1{"Has anyone<br/>attempted it?"}
    Q1 -->|no| Q2{"Is it visible?<br/>RFS, directory,<br/>press"}
    Q2 -->|no| U["Untried:<br/>build now"]
    Q2 -->|yes| P["Visible yet untried:<br/>presume a blocker,<br/>search again"]
    Q1 -->|yes| Q3{"Are the attempts<br/>succeeding?"}
    Q3 -->|yes| H["Herd:<br/>not white space"]
    Q3 -->|no, stalled| Q4{"Which structural<br/>reason stalled them?"}
    Q4 --> Q5{"Has that blocker<br/>recently fallen?"}
    Q5 -->|yes| O["Opened:<br/>build now, on the route"]
    Q5 -->|no| L["Structural:<br/>later or never"]
```

The filter's stage (vi) asked whether a blocker exists today. Part 6 asks the prior question for every candidate, including those that left the filter: why is this space unserved, or why does it look unserved? There are two answers. Either nobody has tried, or something structural stops whoever tries. The difference decides whether to build now, later, or never.

## Step 26 — The diagnostic: untried versus structural

> **Source class:** all of Parts 3–5
> **Interested party:** as flagged in the steps cited

### Why

An empty valley is either unvisited or visited and abandoned, and the difference is written on the ground: abandoned shafts, a collapsed sluice, a claim marker with a date ten years old. A prospector who sees no stakes and concludes that nobody has come is making a claim about history without having read it. The simpler reasoning, "it is unserved, therefore it is an opportunity", treats the two cases as one. They have opposite implications. An untried space rewards speed. A structurally blocked space punishes it, because the first entrant pays to discover the blocker and the second learns from the first entrant's failure. The diagnostic reads the history before drawing the conclusion. It also separates out a third case that matters more than either in a crowded field: a space that was blocked and has recently been opened.

### Operation

The procedure in the diagram above, as four questions:

1. **Attempts.** Search for past and present attempts, including failed companies, abandoned pilots and incumbents' features. Has anyone tried?
2. **Visibility** (if nobody has tried). Is the space visible to founders: named in a Requests for Startups list, present in a directory search, covered by trade press? A visible space that nobody has tried is a warning: the presumption is that someone looked and found a blocker. Search again before concluding.
3. **Outcome** (if someone has tried). Are the attempts succeeding, measured by funding beyond a first round, named customers and growth? Succeeding attempts mean a herd, not white space. Stalled or failed attempts mean something stopped them.
4. **Cause and timing** (if attempts stalled). Match the stall to one of the six structural reasons of step 23. Then ask whether that blocker has recently fallen: a changed law, a fallen price, a newly open interface.

### Terms

- **untried**: no attempt found, and the space not visible to founders. The rarest case, and the most valuable
- **visible yet untried**: no attempt found, but the space is named where founders look. Treated as structural until shown otherwise
- **herd**: attempts exist and are succeeding (step 11's sense)
- **structural**: attempts stalled for one of the six reasons, and the reason still holds
- **opened**: attempts stalled for a structural reason that has recently fallen. The space is unserved because the change is newer than the companies that could exploit it

### If removed

Without the diagnostic, a structurally blocked space and an untried one look the same on the herd map: a thin cell. The analyst then builds into the blocker, or, in the opposite error, dismisses an opened space because of the stalled attempts made before it opened. The most common form of the second error is "cities never buy software", stated about a market in which the law changed so that the city is no longer the buyer.

### Example

| | Attempts | Outcome | Cause | Diagnosis |
|---|---|---|---|---|
| A | 4 in the directory, 6+ in all (step 25) | succeeding | — | **herd** |
| B | Marble (Summer 2026); incumbents adding AI | incumbents succeeding, entrants early | $\rho_4$, $\rho_6$ | **structural** |
| C | 7+, including a $1.2B company | succeeding | — | **herd** |
| D | 6 in the directory | succeeding; adoption not established low | — | **herd** |
| E, sold to cities | 7 vendors; pilots in Seattle and Austin; St. Petersburg tested 20+ systems | partly: a few contracts; judgment provisions unsolved; procurement one city at a time | $\rho_1$, $\rho_2$, $\rho_4$ | **structural** |
| E′, sold to applicants | 2 AI-native private providers | early: GreenLite left stealth in 2023; Freedom's start date not stated | $\rho_1$ fell: Florida 2025, Texas 2023 and 2025 | **opened** |
| F | Deere since 2017, Taranis since 2015 | succeeding, for the incumbents | $\rho_2$, $\rho_3$ for an entrant | **structural** for an entrant |

No candidate is untried. In a field where every visible opportunity is analysed with the same public arithmetic, that is the expected result, not bad luck. A space that passes the economic stages and is visible will be attempted, as A and C show. The productive category is the last row of the diagram: a space whose blocker fell recently enough that the herd has not yet arrived. E′ is in it because the statutes that opened it are one to three years old.

Carried forward: **A, C, D herd; B and F structural; E (city route) structural; E′ opened by statutes of 2023–2025**.

---

## Step 27 — The six structural reasons, and when each falls

> **Source class:** statutes; company and vendor announcements; court ruling as reported
> **Interested party:** as flagged where cited in Parts 3–5

### Why

A closed valley stays closed for one of a small number of reasons: the land is reserved, the maps are owned, the ore must be dug by hand far from any road, the only buyers are too poor to pay, the rock kills anyone who digs it wrong, or the company store owns the only road. Each reason has its own way of ending. A reservation ends when the law changes, a road when someone builds another. Treating every blocker as permanent wastes the openings. Treating every blocker as temporary wastes capital waiting for openings that will not come. The six reasons recur across industries, and naming them turns "it seems hard" into a specific claim that can be checked, with a specific event that would end it.

### Operation

| Reason | Mechanism | Falls when | Build | Running case |
|---|---|---|---|---|
| $\rho_1$ Regulatory liability | A licensed person or official must make or sign the decision | A statute or rule lets a licensed private party sign, or lets software do part of the review | **now**, if a route exists; else **later** | E: fell in Florida (2025) and Texas (2023, 2025); stands elsewhere |
| $\rho_2$ Unavailable or encumbered data | The data is held by a party that withholds it or sets its terms | An interface is mandated or opened; a public dataset is released; a court limits the holder's rights | **later**, if a mandate or release is in sight; **never** while the holder competes | E: code text, contested in court; F: field labels held by machine fleets |
| $\rho_3$ Physical-world interface | The work needs hands, sensors or machines in place | Hardware cost falls, or the machines already in place open their interfaces | **later** | F: sprayers and drones in fields |
| $\rho_4$ Fragmented buyers without budget authority | Selling to each buyer costs more than the buyer is worth | A different buyer appears (a statute, an aggregator, a franchise), or a channel partner carries the product | **now**, via another buyer; else **never** standalone | B: independent restaurants; E: 19,000 cities |
| $\rho_5$ Near-zero error tolerance | One error costs more than all savings | A licensed, insured person accepts responsibility for each unit, or a downstream check catches errors | **now**, as a licensed service; **never** as unsupervised software | E: life-safety provisions |
| $\rho_6$ Incumbents whose moat is distribution | Vendors already selling to the buyer add the capability | The incumbent cannot add it without harming its own product or pricing, or the buyer changes | **never** head-on; **now** only where the incumbent's model forbids it | B: point-of-sale and restaurant-software vendors; F: equipment dealers |

### Terms

- **build now**: the blocker does not apply on a route available today, and the thesis is written for that route
- **build later**: the blocker applies, and a specific event would end it. The thesis waits, and step 28 names the indicator to watch
- **never**: no plausible event ends the blocker for a new company. *Never* here means "not for a startup", not "not for anyone"
- **channel partner**: a company that already sells to the buyer and resells or bundles another company's product
- **aggregator**: a party that buys on behalf of many small buyers, such as a franchise headquarters or a group purchasing organisation

### If removed

Without the table, blocked spaces are sorted only into "possible" and "impossible". The timing column is what turns a blocker into a watch list. A space marked *later* with a named event is a future thesis. A space marked *never* is dropped for good, and the time is spent elsewhere.

### Example

The table's verdicts for the three candidates that are unserved for a structural reason:

- **B, *never* standalone; *later* through a channel.** $\rho_4$ and $\rho_6$ together. The restaurant owner has no back-office budget, and the vendors that reach the owner (step 23) are adding the feature. A company could still win through a channel partner, but then the partner, not the startup, holds the customer. That is not white space.
- **F, *later*.** $\rho_2$ and $\rho_3$. The labels come from machines in fields, and the leading fleet belongs to an equipment maker. The events that would open it are specific: an equipment maker exposing its imagery and labels to third parties, a large public labelled dataset of field threats, or drone collection becoming cheap enough for a newcomer to build a fleet of its own. None has happened (step 28).
- **E′, *now*.** On the applicant route, $\rho_1$ fell, $\rho_4$ does not apply (the buyer is the applicant), and $\rho_5$ is handled by the licensed sign-off the statutes require. $\rho_2$ remains: the code text is encumbered on contested terms. It is a cost and a risk for E′, not a bar.

Carried forward: **B never standalone; F later; E′ now (on the applicant route; $\rho_2$ remains as a cost)**.

---

## Step 28 — Is the blocker falling? Indicators

> **Source class:** statutes; city procedures; a permitting vendor's published price ranges; company announcements
> **Interested party:** the Texas price ranges come from a firm that sells third-party solar permitting; Deere's and Taranis's figures are their own

### Why

A road being built into a closed valley is visible long before it is finished: surveyors' stakes, a graded track, a route on the county map. A prospector who watches for those signs arrives with the first wagon; one who waits for the paved road arrives with everyone else. Blockers fall the same way, in stages that can be observed. The law passes, then the forms are printed, then the first applicants use the route, then the price falls. The simpler practice reads only the first stage ("a law was passed") and treats the space as open. It fails because a law no city implements opens nothing. The test needs indicators at each stage: one that shows the change is legal, one that shows it pays, and one that shows people are using it.

### Operation

For each blocker, choose three indicators, one of each kind, and for each record its source, its current value, and the value that would count as "fallen":

$$
\text{fallen} \iff I_{\text{legal}} \ge \theta_{\text{legal}} \;\wedge\; I_{\text{econ}} \ge \theta_{\text{econ}} \;\wedge\; I_{\text{use}} \ge \theta_{\text{use}}
$$

### Terms

- $I_{\text{legal}}$: a *legal indicator*: what statute or rule text now allows
- $I_{\text{econ}}$: an *economic indicator*: a price, fee or cost on the new route compared with the old one
- $I_{\text{use}}$: a *use indicator*: evidence that the new route is actually used, such as published forms, filed notices or counts of reviews
- $\theta$: the threshold for each indicator, written down before the values are read
- $\wedge$: logical "and". All three must hold, because each alone is misleading: a law without forms, a price without users, or users without a saving

### If removed

Without indicators, the timing column of step 27 is a guess, and "later" never becomes "now" on evidence. Either the space is entered on news of a statute that no city implements, or it is ignored until the herd has arrived.

### Example

**E′, the applicant route.** Thresholds set first: the law permits private review with software for at least one class of plans; the new route is cheaper or faster for the applicant; and cities have published working procedures for it.

| Indicator | Source and value | Threshold | Met? |
|---|---|---|---|
| $I_{\text{legal}}$ | Florida §553.791: private providers for plan review; software review for single-trade plans since 2025; local official may not repeat the review; amended again in 2026. Texas chapter 247: shot-clock third-party review since 2023; home backup power reviewed by third parties, by software without manual review, since September 2025, with city approval due in 3 business days | software review lawful for a class of plans | **yes**, in two states |
| $I_{\text{econ}}$ | Florida: no city plan-review fee when a private provider is used. Texas home backup: third-party review quoted at $300–$800 against city fees of $525–$1,950 (**Interested party:** a third-party permitting firm) | cheaper, or the same price and faster | **yes** |
| $I_{\text{use}}$ | Private-provider forms revised in 2026 by Pembroke Pines (21 July), Jupiter, and Naples (6 August); Anna, Texas published a third-party procedure for backup power on 17 September 2025 that accepts any software review | procedures published in several jurisdictions | **yes**, for forms; filing counts not yet read |

All three hold in Florida and Texas, so the blocker has fallen there for the classes of plans the statutes name. The gap is the strongest kind of use evidence: counts of private-provider reviews actually filed. Building departments hold those counts as public records, and Part 7 turns their future values into the falsifier.

**F, the field-data blocker.** Thresholds: an equipment maker exposes field imagery and labels to third parties; a public, labelled dataset of field threats exists at useful scale; drone collection becomes cheap enough for a newcomer to build its own label set.

| Indicator | Value | Met? |
|---|---|---|
| $I_{\text{legal}}$ / access | Deere's See & Spray is sold as Deere's own per-acre service ($1 fallow, $5 in-crop, savings guarantee; an unlimited annual licence added for 2026). No third-party access to its labels found | **no** |
| $I_{\text{econ}}$ | Taranis's 2026 validation programme for longer-endurance drones shows that collection cost is still being worked on, by the company with the most data (company statement) | **no** |
| $I_{\text{use}}$ | Growth is in incumbents' acres (5 million for Deere in 2025; 3 million claimed by Taranis), not in new entrants | **no** |

F's blocker is not falling for a new entrant. It stays *later*, with these three rows as the watch list.

The pattern across Part 6: the one candidate that survives, survives because a law changed recently and the herd has not yet caught up. The law is also the risk. What one legislature gave, the next can narrow, and the thesis in Part 7 must say what happens to the company if it does.

Carried forward: **E′: legal, economic and use indicators all met in Florida and Texas; filing counts are the missing measurement and the basis of the falsifier. F: none met; watch list of three**.


---

# Part 7 — The thesis

```mermaid
flowchart LR
    E["E′ from Part 6:<br/>opened route"] --> W["Wedge:<br/>a parcel no<br/>entrant holds"]
    W --> U["Unit economics<br/>(step 6's formula)"]
    U --> S["Size: wedge,<br/>then expansion"]
    S --> I["Why not the<br/>incumbents"]
    I --> P["Why not the<br/>model provider"]
    P --> F["Falsifier:<br/>observable, threshold,<br/>date, source"]
    F -->|"falsified"| X["Abandon"]
```

A thesis is the filed claim: the parcel, the buyer for its ore, why it can be worked now, why the neighbours will not take it, and the test that would show the claim worthless. Part 7 writes one for E′. Each step adds one component, and the part ends with the thesis written out in full.

## Step 29 — The thesis skeleton: wedge, buyer, why now, why not the incumbents

> **Source class:** statutes; a city permit procedure; government wage statistics; vendor price ranges; company announcements; local permit counts reported by the press
> **Interested party:** the Texas price range is a permitting firm's; company figures are each company's own

### Why

A prospector who files for "the eastern ridge" has filed for nothing, because the ridge is already staked in places, and the filing names no parcel to defend. A claim names a parcel small enough to hold, close to a buyer, and outside every neighbour's stakes. The *wedge* is that parcel: the first product, sold to one named buyer, that the company can win before it expands. The simpler practice writes a thesis for the whole space ("AI for permitting"). It fails mechanically. A whole space contains the entrants step 25 found, so the thesis must either beat all of them at once or say nothing about them. And a whole space has no single buyer, so the price, the cost and the sales motion cannot be computed. A wedge can be computed: its unit economics come from step 6's formula, its size from a count of units, and its defence from naming each entrant and saying why it is not there.

### Operation

The thesis has six components:

$$
\mathcal{T} = \big(\,W,\; B,\; N,\; I,\; P,\; F\,\big)
$$

The wedge's unit economics use step 6's formula, with one added cost, the reviewer's insurance:

$$
c_{\text{unit}} = k_{\text{model}} + r\,\frac{w}{s} + q_{\text{ins}},
\qquad m = \frac{p - c_{\text{unit}}}{p}
$$

Its size, and the condition for the thesis to be *investable*:

$$
R_W = n_W \,\sigma\, p,
\qquad
L_{E'} = L_E \cdot \pi,
\qquad
\text{investable} \iff \text{a dated path exists to } L_{E'} \ge L_{\min}
$$

### Terms

- $\mathcal{T}$: the thesis, as a list of six components
- $W$: the *wedge*: the first product and the parcel it serves
- $B$: the *buyer*: who signs and pays
- $N$: *why now*: what changed recently that makes the wedge possible, and was not true before
- $I$: *why not the incumbents*: for each entrant step 25 named, why it will not take the wedge, and the risk left over
- $P$: *why not the model provider* (step 30)
- $F$: the *falsifier* (step 31)
- $q_{\text{ins}}$: professional liability insurance per unit, in dollars. A licensed reviewer is liable for negligent reviews; insurance prices that liability
- $R_W$: the wedge's annual revenue, in dollars per year
- $n_W$: units of work in the wedge per year
- $\sigma$, $p$, $L_{\min}$: as in steps 6 and 18
- $L_E$: candidate E's labour pool from step 18, $1.72 billion a year on the city side
- $\pi$: the share of the US population living in states whose law opens the route
- $L_{E'}$: the part of E's pool the route can reach
- **investable**: able to reach the scale step 18 requires, on a path that can be dated and checked. A wedge too small to reach it can still be a good small business; it is not a venture thesis without the path
- **residual risk**: what remains of an entrant's threat after the thesis has answered it

### If removed

Without a wedge, the thesis cannot price, cost or defend anything, and the entrants of step 25 are answered with adjectives. Without the investability test, a profitable but small wedge gets venture funding, and the company is later judged against a scale its market never had. Without the residual-risk column, the "why not the incumbents" section reads as a list of reasons the thesis is safe, which is the opposite of its purpose.

### Example

**Choosing the parcel.** Step 25 mapped the stakes on E′:

- GreenLite holds national commercial work for chains and production builders.
- Freedom Code Compliance holds Florida residential and single-trade work.
- SolarAPP+, free, holds residential rooftop solar, solar with storage, and now battery-only installs. Its eligibility rules exclude sites with an existing generator.

Texas's 2025 statute names a class of work none of them holds: home backup power installations, which it defines to include generators, energy storage and standby systems. It names who may review them: qualified third parties, including licensed master electricians. It lets them review by software without additional manual review. **Wedge: plan review for home standby generators in Texas, performed by Texas-licensed master electricians using software review, sold per permit.**

**Buyer.** The electrical contractors who install standby generators. Most are dealers for one manufacturer: a single maker, Generac, accounted for roughly 75% of US standby home generator sales (reported 2021). The contractor pulls the permit and bears the delay; the homeowner wants the unit running before the next outage.

**Why now.** Before September 2025, a Texas contractor could use a third party only after the city missed its review deadline (2023 law). Since September 2025, the third party may review home backup installations from the start, by software, and construction may begin once the reviewer's notice is submitted. The city must issue its approval within three business days, and it is not liable for the reviewer's work. The speed and the software clause are both new. Demand is not new: in McKinney, generator permits rose nearly tenfold from 2020 to 2021 after the February 2021 winter storm, and the city issued 84 in the first half of 2022 alone.

**Unit economics.** The model cost uses step 3's token arithmetic on a smaller packet. A generator permit packet is a site plan, a one-line electrical diagram, a load calculation and equipment specification sheets: 8 sheets `[ESTIMATE]`.

| Quantity | Value | How |
|---|---|---|
| Input tokens | 112,896 | 8 sheets × 4,704 tokens × 3 passes (step 3's per-sheet count and pass count) |
| $O$ | 5,000 | `[ESTIMATE]`: findings and the notice |
| $k_{\text{model}}$ | **$0.28** | 0.112896 × $2 + 0.005 × $10 |
| $w$ | $34.37/h | OEWS mean for electricians, May 2025. Master electricians earn more, so this understates the cost |
| $w/s$ | $49.10/h | $34.37 ÷ 0.700 |
| $r$ | 0.25 h | `[ESTIMATE]`: a master electrician signs off the software's findings; the statute permits zero, chosen here for liability |
| Review cost | $12.28 | 0.25 × $49.10 |
| $q_{\text{ins}}$ | $20 | `[ESTIMATE]`: professional liability per review |
| $c_{\text{unit}}$ | **$32.55** | $0.28 + $12.28 + $20 |
| $p$ | $200 | Chosen: below the $300–$800 quoted for human third-party reviews of Texas solar and battery permits (**Interested party:** a permitting firm's range) |
| $m$ | **83.7%** | ($200 − $32.55) ÷ $200 |
| Break-even review time | 3.66 h | ($200 − $0.28 − $20) ÷ $49.10 |

The margin is higher than step 6's 68.1% for one reason: the statute lets software do the check, so review time falls from step 6's one hour to a quarter-hour signature. Step 19's check ratio is $\nu = \$12.28 \div \$200 \approx 0.06$, and that is a legal fact as much as an engineering one. The model's share of the unit cost is $\$0.28 \div \$32.55 = 0.85\%$. Step 30 uses that number.

**Size: the wedge.** Texas publishes no statewide count of generator permits. Scaling McKinney's rate (84 permits in six months, so 168 a year, in a city of 195,308 people in the 2020 census) to Texas's 29,145,505 people:

$$
n_W \approx \frac{168}{195{,}308} \times 29{,}145{,}505 \approx 25{,}070 \text{ permits a year}
\quad \texttt{[ESTIMATE: one city, one year; range 10,000–50,000]}
$$

$$
R_W = 25{,}070 \times 0.25 \times \$200 = \$1.25\text{ million a year};
\qquad \text{at } \sigma = 1: \$5.0\text{ million}
$$

The wedge is a business, not a venture: even the whole of it is a twentieth of step 18's $R^\star = \$100$ million.

**Size: the path.** The route reaches only states whose law opens it. Today those are Florida and Texas, with 50,683,692 of 331,449,281 people in the 2020 census:

$$
\pi = 15.3\%, \qquad L_{E'} = 0.153 \times \$1.72\text{B} = \$0.26\text{B} < L_{\min} = \$1.0\text{B}
$$

Reaching $L_{\min}$ on the city-side pool needs $\pi \ge 1.0 / 1.72 = 58\%$. The investment case is therefore a bet that more states will open the route `[SPECULATIVE]`. The evidence that it is a live bet:

- Florida widened its statute again in May 2026, with mandatory permit-fee reductions for commercial projects that use private providers.
- An Arizona bill, Senate Bill (SB) 1241 of 2026, passed the state Senate. It would let owners of single-trade residential projects use a private permitting provider without the city's approval.
- A think tank, the Manhattan Institute, has published a model bill for independent permitting.

The thesis does not claim these will pass. Step 31 turns the bet into a dated test.

**Why not the incumbents.** One row per obligation from step 25, plus the channel:

| Entrant | Why it will not take the wedge | Residual risk |
|---|---|---|
| City-side vendors (CivCheck, Archistar, CodeComply.ai, SwiftGov, Blitz, Permitify, Verdant) | Their customer is the city. Selling third-party review to applicants routes work around their own buyer | low |
| Human third-party reviewers in Texas | Their price is bounded by reviewer hours ($300–$800); a quarter-hour signature is priced at $200 with an 84% margin | medium: any of them can license software |
| GreenLite | National commercial plan sets for chains and builders; a $200 residential electrical review is a different buyer, price and licence (master electrician, not engineer or building-code administrator) | medium: it could add a residential line |
| Freedom Code Compliance | Florida only, under Florida's statute. In Texas the open route covers home backup alone, and it needs Texas-licensed reviewers | medium: it could expand |
| SolarAPP+ | Free, but its eligibility excludes generators and sites with existing generators | **high** if its scope extends to generators `[SPECULATIVE]` |
| PermitFlow | Prepares and files applications for builders; it does not review, and review carries licensed liability it does not hold | **high**: it already serves the applicant and could contract licensed reviewers |
| Generac and its dealer network | A channel, not a competitor: faster permits mean more installs per crew | medium: the manufacturer could bundle review into its dealer programme ($\rho_6$, step 23) |

Two residual risks are high. The thesis concedes them rather than arguing them away, and step 31's falsifiers are built so that either one, if it happens, shows up in the measurements.

Carried forward: **wedge = Texas home standby generator review; $p = \$200$, $c_{\text{unit}} = \$32.55$, $m = 83.7\%$; model share of cost 0.85%; $n_W \approx 25{,}070$ a year, $R_W = \$1.25$M at $\sigma = 0.25$; $\pi = 15.3\%$, $L_{E'} = \$0.26$B; needs $\pi \ge 58\%$**.

---

## Step 30 — Why not the model provider

> **Source class:** company filing (unaudited interim); company disclosures; statute
> **Interested party:** yes. This chapter's author is a model made by Anthropic, a model provider, and the Anthropic figures below are its own filing's. An argument that model providers will *not* enter a space is exactly the argument such a provider would like believed, so it is held at arm's length and tested against a number

### Why

The company that owns the deep shaft also sells the ore, and it can open a workshop of its own beside any prospector's whenever a workshop looks profitable. Every application founder faces that neighbour. The simpler answers both fail. "The provider will not bother with a niche" ignores that providers have built their own products in the largest application spaces: a lab's own coding product is its largest product line by that lab's account. "The provider will eat everything" ignores what the provider's advantage actually is. Its advantage is the cost and quality of tokens. Where tokens are most of the cost of the work, the provider enters with a structural edge. Where the cost is something else (a licence, liability, a sales channel), the provider has no edge, and is more naturally a supplier than a competitor. The test is a number: the tokens' share of the unit cost.

### Operation

> **Refresher — from M13: who keeps the dollar.** AI revenue flows down four layers: applications, model labs and hosts, compute sellers, and chip vendors. Each layer's revenue is largely the cost of the layer below. A layer's pass-through margin is the fraction of its revenue it does not pass down, $g_i = 1 - P_i / R_i$, and whether it captures value is shown by its operating margin. In the latest filings, a chip vendor (Nvidia) earned a 66.2% operating margin; a model lab (Anthropic, nine months to 30 September 2026, unaudited) spent 56.6% of revenue on compute and ran a −3.8% operating margin; coding applications reported only slight gross-margin profitability, passing most revenue to the labs. The labs also sell applications of their own, and Anthropic reports that its coding agent is its largest product line.

$$
\theta_{\text{tok}} = \frac{k_{\text{model}}}{c_{\text{unit}}},
\qquad
\Delta m_{\text{provider}} \le \frac{k_{\text{model}}}{p}
$$

The second expression bounds the provider's advantage: even with tokens at zero cost, its margin can exceed an application's by at most the model cost as a share of price.

### Terms

- $\theta_{\text{tok}}$: the *token share*: model cost as a fraction of the unit cost
- $\Delta m_{\text{provider}}$: the margin advantage a model provider has over an application selling the same unit, if the provider's tokens cost it nothing
- **pass-through margin**, **operating margin**: as in the refresher (M13)
- **model provider**: a company that trains models and sells access to them (step 3)
- **supplier, not competitor**: the provider sells its model to the licensed reviewer rather than becoming one

### If removed

Without the test, the thesis answers the most common investor question ("what happens when the lab ships this?") with an assertion. It also cannot tell this wedge from a wedge where the provider does have an edge, such as a product whose whole cost is tokens, sold on its quality.

### Example

From step 29: $k_{\text{model}} = \$0.28$, $c_{\text{unit}} = \$32.55$, $p = \$200$.

$$
\theta_{\text{tok}} = \frac{0.28}{32.55} = 0.85\%,
\qquad
\Delta m_{\text{provider}} \le \frac{0.28}{200} = 0.14 \text{ points of margin}
$$

A provider with free tokens would run the wedge at 83.8% instead of 83.7%. The other 99.15% of the cost is a licensed person's signature and the insurance behind it. The statute decides who may carry them: a person authorized under the 2023 law, a licensed electrical inspector, or a licensed master electrician. None of these is a software company. A provider entering the wedge would have to employ Texas master electricians, buy professional liability cover, and sell per permit to generator dealers. None of that uses what makes it a provider. The natural role for a provider is the one it already plays: selling the model to whoever holds the licence.

Compare candidate A, the bid service of step 6. There tokens are 2.1% of the unit cost ($1.26 ÷ $59.92), and step 3 showed that the only barrier is the visibility of the opportunity. A provider's edge is small there too, but nothing else stops it or anyone else. That is why A is crowded and E′ is not.

The limit of this argument is stated with it. A provider can lower the *software* barrier for every entrant at once, by making general models good enough that any licensed reviewer can build the software in-house. The moat of E′ is therefore not the model. It is the licensed reviewers, their insurance, the dealer channel, and the record of reviews that builds up with volume. The thesis rests on those, and step 31 tests whether they hold.

Carried forward: **$\theta_{\text{tok}} = 0.85\%$; provider margin advantage ≤ 0.14 points; the moat is licence, liability, channel and review record**.

---

## Step 31 — The falsifier

> **Source class:** city permit records (public); state legislative records; insurers' quotes; the company's own audit of its reviews
> **Interested party:** none in the design; the company itself, in the third test, which is why that test is defined in advance

### Why

A filed claim records a date by which work must begin, or the claim lapses. Without the date, a dead claim can be held forever, blocking everyone else and costing its holder nothing but the chance to dig elsewhere. A thesis needs the same: an observation that would show it wrong, a threshold that decides, a date by which it is read, and a source anyone can read. The simpler practice writes risks instead ("adoption may be slower than expected"). A risk statement cannot fail: any outcome is consistent with it, so it never triggers abandonment. And a thesis that cannot be abandoned on evidence is held by sunk cost. The falsifier is written now, before any money is spent, so that the person reading it later cannot move the threshold.

### Operation

A falsifier is a tuple, and a thesis may carry several. It is *valid* only if its source, read on its date, could return a value below its threshold:

$$
F_j = \big(\,O_j,\; \theta_j,\; T_j,\; S_j\,\big),
\qquad
\text{thesis false if } \exists\, j: \; O_j(T_j) < \theta_j
$$

A *kill condition* $K$ is an external event that removes the wedge whatever the measurements show.

### Terms

- $F_j$: the $j$-th falsifier
- $O_j$: an observable: a count or a share that someone other than the company can measure
- $\theta_j$: its threshold, fixed now
- $T_j$: the date it is read
- $S_j$: the source it is read from
- $\exists\, j$: "for at least one $j$": one failed falsifier is enough
- **valid**: the source can produce a failing value. "Customers will like it" is not valid; "fewer than 10% of permits use the route by 1 September 2027" is
- **kill condition**: an event, such as a repeal, that ends the wedge regardless of performance
- **public-information request**: a request to a government body for its records, which Texas law lets any person make

### If removed

Without falsifiers, the thesis is a pitch: it can be revised after the fact to fit whatever happens, and money keeps going to it after the evidence has turned. The adversarial check of step 25 then has nothing to test against, because there is no claim definite enough to be wrong.

### Example

Three falsifiers and one kill condition for E′. Each threshold has a stated reason, so that it can be challenged now rather than renegotiated later.

| | Observable $O_j$ | Threshold $\theta_j$ | Date $T_j$ | Source $S_j$ | Why this threshold |
|---|---|---|---|---|---|
| $F_1$, route use | Share of home backup power permits in Houston, San Antonio, Dallas, Austin and Fort Worth issued on a third-party reviewer's notice | ≥ 10% | 1 September 2027 (two years after the law took effect) | City permit portals; public-information requests | After two years, a route used for less than a tenth of permits in the largest cities has not displaced city review for most installers, and the wedge's $n_W$ is a fraction of 25,070 |
| $F_2$, spread | Share of the US population in states whose law lets an applicant hire a private reviewer who may use software for at least one class of plans, without city re-review | ≥ 30% (today 15.3%) | 31 December 2028 (after two legislative cycles) | State statutes | The venture case needs 58% (step 29). Not doubling coverage in two cycles means the path is too slow for a fund's horizon. Arizona's 2026 bill alone would add 2.2 points |
| $F_3$, unit economics | (a) share of the first 1,000 approved reviews in which a violation traceable to the plan is found at inspection; (b) quoted professional liability per review | (a) ≤ 2%; (b) ≤ $87 | 1,000 reviews, or 30 June 2027 if sooner | The company's audit against city inspection records; insurers' quotes | (a) a defect rate above 2% would make the reviewer's signature, not the software, the bottleneck again; (b) $87.44 is where margin falls to 50% ($200 − $0.28 − $12.28 − $87.44 = $100) |
| $K$, kill | The Texas Legislature (next regular session convenes January 2027) repeals or narrows the home backup third-party clause or its software provision | — | End of the 2027 session | Texas Legislature Online | The wedge exists only by statute |

Each is valid in the sense of the Operation. $F_1$ can be read by anyone with a public-information request. $F_2$ is a count of enacted statutes. $F_3$ is defined before the company has any reviews to flatter.

Two of the step 29 residual risks map onto these tests. If PermitFlow or a dealer programme captures the wedge, the route-use share $F_1$ can still pass while the company's own volume does not. So the company tracks its own share of third-party notices alongside $F_1$. Two consecutive quarters of falling share is the signal that the high-risk competitor has arrived. If SolarAPP+ extends to generators, the price of a review in the wedge falls toward zero. That shows up in the $300–$800 human-review range collapsing, and it should be read as $F_3$'s economics failing early.

---

### The thesis, written out

> **Thesis: licensed software-first plan review for home standby generators in Texas.**
>
> **Wedge.** Plan review for home standby generator installations in Texas, performed by Texas-licensed master electricians using software review, sold per permit at $200.
>
> **Buyer.** The electrical contractors who install standby generators, most of them dealers for one manufacturer.
>
> **Why now.** Since 1 September 2025, Texas law lets qualified third parties, including master electricians, review home backup power installations from the start, by software without additional manual review. Construction may begin on the reviewer's notice, the city must approve within three business days, and the city is not liable. Before that, third-party review was available only after a city missed its deadline.
>
> **Economics.** Unit cost $32.55: tokens $0.28, a quarter-hour master-electrician sign-off $12.28, insurance $20. Gross margin 83.7%; break-even review time 3.66 hours.
>
> **Size.** About 25,000 permits a year `[ESTIMATE: 10,000–50,000]`, so $1.25 million a year at a quarter share. The wedge is a beachhead. The venture case needs the route to open in states holding 58% of the population, up from 15.3% today `[SPECULATIVE]`.
>
> **Why not the incumbents.** City-side vendors sell to the cities this route bypasses. Human third-party reviewers are priced by the hour. GreenLite serves national commercial work. Freedom Code Compliance serves Florida. SolarAPP+ excludes generators. The high residual risks are PermitFlow adding licensed review, and SolarAPP+ extending to generators.
>
> **Why not the model provider.** Tokens are 0.85% of unit cost. Free tokens would add 0.14 points of margin. The statute assigns the review to licensed people, so a provider is a supplier here, not a competitor.
>
> **Falsified if:**
> - fewer than 10% of home backup permits in the five largest Texas cities use the third-party route by 1 September 2027;
> - states with 30% of the US population have not opened an equivalent route by 31 December 2028;
> - the first 1,000 reviews show a plan-traceable defect rate above 2%, or insurance above $87 a review.
>
> **Killed if:** the 2027 Texas Legislature narrows the clause.

The thesis is investable only as a seed-stage bet on the statutes spreading, with a beachhead that pays for itself while the bet is tested. That is a narrower claim than "AI for permitting", and it is the claim the evidence supports.

---

## Common misconceptions

- **"Unserved means opportunity."** A space is unserved either because nobody tried or because something structural stops everyone who tries. The two have opposite implications, and the second is far more common for visible spaces. The history of attempts, including failed ones, separates them (step 26).
- **"Low adoption marks white space."** Low adoption is necessary and not sufficient. Restaurant back offices (B) have the lowest adoption of any measured sector and fail on buyers without budgets and incumbents with distribution (steps 22–23).
- **"The survey or the payment index is wrong."** Each correctly counts a different thing. The ratio between them decomposes into selection and measurement, and one change of survey wording explained almost all of the change in the gap (step 13). Rankings agree where levels do not (step 14).
- **"AI's share of venture money describes what founders are doing."** A few mega-rounds dominate value. Rounds of $100 million or more were about 5% of US deals and 75% of value in Q3 2026. AI's share of deal count stayed near 45% while its share of value swung from 88% to 66% (step 10).
- **"An empty cell in an accelerator directory means an empty market."** One accelerator's directory misses non-accelerator companies and incumbents. Crop scouting had no YC companies and is served by an equipment maker with more than 1,000 machines and a specialist with $100 million raised (step 24).
- **"In an AI-native service the model is the cost."** Model cost was 0.27% of the labour it replaced in estimating and 0.85% of unit cost in plan review. Review hours, liability and channel set the margin (steps 6, 29).
- **"Model providers will take every application space."** A provider's edge is the cost and quality of tokens, so it is large where tokens are the cost and negligible where a licence, liability or a channel is. This is an argument a provider would like believed, so it is tested by the token share of unit cost rather than asserted (step 30). `[CONTESTED]`
- **"A weighted score across criteria picks the best space."** Scores let a strength offset a fatal flaw. A fixed order with exit at the first failure makes every stage a veto (unit 17).
- **"A keyword count of a directory measures the herd."** Precision of keyword matches ranged from 5% to 29% when every match was read. Third-party shares of "agent" companies diverged from a reproducible count by up to 25 points (step 9).
- **"A law passing opens a market."** A route opens when it is legal, cheaper or faster for the buyer, and in use: forms published, notices filed. Each needs its own indicator (step 28).
- **"A thesis lists its risks."** A risk statement cannot fail. A falsifier names an observable, a threshold, a date and a source, written before any money is spent (step 31).

---

## Summary

1. The frontier model layer closed to typical startups because one competitive training run grew to cost about 400–570 median seed rounds in 2026. Neolabs that raise billions, and companies building specialised models, still enter.
2. The application layer filled because a model's cost per unit of work is a fraction of a percent of the labour it replaces. Entry is nearly free, so crowding is limited only by how visible an opportunity is.
3. Since early 2025, 42–53% of every YC batch has mentioned agents, with no trend. The physical turn is abrupt: companies YC tags as Industrials went from about 14% of a batch to about 25% between Spring and Summer 2026.
4. Startups sell into six categories: tools for AI builders, AI-enhanced software, AI-native services, regulated or data-locked verticals, data and simulation, and infrastructure below the model. A fixed order of questions places each company in one.
5. An AI-native service's margin is set by human review time per unit, not by token price. Doubling review moved margin 31 points; a tenfold rise in tokens moved it 6.
6. Requests for Startups say where applicants will go next, the directory says where they went, and funding reports say where money went. Each is read with its own correction: an interested party's thesis, keyword precision, and mega-round concentration.
7. Survey and payment measures of adoption disagree by about 2.4–2.6 times today, and disagreed by over 4 before November 2025. The survey's change of wording alone explains the fall.
8. The two instruments agree on which sectors lead and lag (rank correlation 0.75 across seven sectors). The filter uses only what they agree on, and treats sectors neither covers as coverage gaps, not as zeros.
9. The labour pool for a space is employment times wage times task share, divided by the wage share of compensation. A $100 million revenue target at a 40% price and a 25% share needs a pool of at least $1.0 billion a year.
10. A space passes verifiability when checking a unit costs at most a quarter of doing it. Where the only check is the work itself, as in crop scouting for a newcomer, the space fails.
11. The six structural reasons are regulatory liability, unavailable or encumbered data, a physical-world interface, fragmented buyers without budget authority, near-zero error tolerance, and incumbents whose moat is distribution.
12. Non-language areas fail at the stage their binding constraint predicts: data-limited areas at verifiability or data, regulation-limited areas at the blocker stage.
13. The adversarial check searches beyond the accelerator. It discarded the two candidates the economic stages liked most, because every analyst running the same public arithmetic reached the same answer.
14. In a crowded field the productive category is neither "untried" nor "structural" but "opened": a blocker that has recently fallen. In the running case it was a change in state permitting law.
15. A thesis names a wedge small enough to compute, answers every named entrant with a residual risk, tests the model provider by the token share of unit cost, and carries dated falsifiers.
16. The running case's survivor is plan review for home standby generators in Texas: an 83.7% margin, and a wedge of about $1–5 million a year. It is investable only as a bet that the statutes will spread, and that bet has a date.

---

## Reading

Ordered by value. Lengths are approximate.

1. U.S. Census Bureau (K. Bonney, C. Breaux, E. Dinlersoz, L. Foster, J. Haltiwanger, A. Pande), *The Microstructure of AI Diffusion: Evidence from Firms, Business Functions, and Worker Tasks*, CES-WP-26-25, April 2026. https://www.census.gov/library/working-papers/2026/adrm/CES-WP-26-25.html
   - Extract: the supplement's firm- and employment-weighted rates, firm-size gradient, and depth of use. About 50 pages; read the abstract, the introduction and the tables on functions and tasks. Needed before the exercises.
2. J. S. Allen, Federal Reserve Board, *Monitoring AI Adoption in the US Economy*, FEDS Notes, 3 April 2026. https://www.federalreserve.gov/econres/notes/feds-notes/monitoring-ai-adoption-in-the-u-s-economy-20260403.html
   - Extract: how three surveys with different respondents give 18%, 41% and 78%, and the November 2025 break. About 10 pages. Needed before the exercises.
3. Federal Reserve Bank of St. Louis, *Measuring AI Adoption among Firms: How You Ask Matters*, 1 June 2026. https://www.stlouisfed.org/on-the-economy/2026/jun/measuring-ai-adoption-firms-how-you-ask-matters
   - Extract: the question change as a natural experiment, about 10% to 17%. Short. Needed before the exercises.
4. Ramp Economics Lab, *Ramp AI Index* (monthly). https://ramp.com/data/ai-index
   - Extract: the methodology section (what counts as an AI payment) and the sector and size series. Short; read the methodology, not the commentary. Needed before the exercises.
5. Y Combinator, *Requests for Startups* (current list). https://ycombinator.com/rfs
   - Extract: each request's stated reason, read as a signed thesis by an interested party. Short. Needed for exercise 1.
6. Y Combinator, *Company directory*. https://www.ycombinator.com/companies
   - Extract: batch sizes and descriptions for exercise 1, counted by a rule written down first. Reference. Needed for exercise 1.
7. PitchBook and the National Venture Capital Association, *PitchBook-NVCA Venture Monitor* (quarterly). https://nvca.org/pitchbook-nvca-venture-monitor/
   - Extract: deal count against deal value by size class; the AI share of each. About 30 pages per quarter; read the dealmaking section. Needed for exercise 3.
8. U.S. Bureau of Labor Statistics, *Occupational Employment and Wages, May 2025*, Table 1. https://www.bls.gov/news.release/ocwage.t01.htm
   - Extract: employment and mean wages for any candidate's occupations; the industry-specific tables for the target industry. Reference. Needed for exercise 4.
9. The Florida Senate, *2026 Florida Statutes, §553.791: Alternative plans review and inspection*. https://www.flsenate.gov/Laws/Statutes/2026/553.791
   - Extract: who may be a private provider, what the local official may not do, the single-trade software clause. About 15 pages. Optional.
10. Texas Legislature, *S.B. 1202 (89th Legislature), enrolled text*. https://capitol.texas.gov/tlodocs/89R/billtext/html/SB01202F.htm
    - Extract: the home backup power section: who may review, the software clause, the three-day approval, liability. Short. Optional.
11. Manhattan Institute, *A Model Bill to Allow Independent Permitting and Inspections*. https://media.manhattan.institute/wp-content/uploads/a-model-bill-to-allow-independent-permitting-and-inspections.pdf
    - Extract: what a statute that opens the route contains; a template for reading other states' bills against $F_2$. Short. Optional.

---

## Objectives coverage table

| Objective | Steps |
|---|---|
| 1. Describe the arc of AI startup formation from roughly 2023 to now and explain what drove each shift. | 1 (four phases and their drivers); 2 (model layer closed on capital); 3 (application layer filled on price); 4 (agents, agent infrastructure, the physical turn, robot training data) |
| 2. Taxonomise what AI startups actually sell into a small number of categories and place any company in one. | 5 (six categories); 6 (category (c) economics); 7 (the placement rule, applied to the candidates and three companies) |
| 3. Read an accelerator batch, a requests-for-startups list, and a quarterly funding report as evidence, and identify where the herd is. | 8 (requests as signed theses); 9 (the directory and keyword precision); 10 (funding reports' slack and concentration); 11 (the herd map); 25 (the search beyond the directory) |
| 4. Cite the primary sources on AI adoption by sector, explain why they disagree by a factor of two, and say which measurement to trust for which question. | 12 (the instruments); 13 (selection times measurement; the wording factor); 14 (rankings agree, levels do not); 15 (which measure for which question); 16 (size and depth) |
| 5. Derive candidate white space from data using an explicit filter, and defend why each candidate is unserved. | 17 (the filter and its order); 18–23 (the six stages, with numbers); 24 (non-language areas); 25 (the adversarial check); 26 (why each is unserved) |
| 6. Distinguish "unserved because nobody tried" from "unserved for a structural reason," and name the recurring structural reasons. | 23 (the six reasons defined and applied); 26 (the diagnostic); 27 (when each reason falls); 28 (indicators) |
| 7. Write an investable thesis for a specific space and state what would falsify it. | 29 (wedge, buyer, why now, economics, size, incumbents); 30 (the model provider); 31 (falsifiers and the thesis written out) |

---

## Sources and numbers

Each entry lists the number, its source and date, its boundary, and caveats. "Computed" means derived in this chapter from the listed inputs.

**Part 1**
- *Grok 4 training cost* about $490 million, about $5 × 10²⁶ FLOP (July 2025): Epoch AI estimate of amortised hardware and energy. `[ESTIMATE]`; excludes experiments and staff.
- *Growth of training cost*, 2.4× a year since 2016 (95% confidence interval 2.0–3.1×) and 3.5× a year for frontier language models since 2020: Epoch AI. Fitted trends, not forecasts.
- *Staff share of development cost*, 29–49%: Epoch AI breakdowns of published frontier models.
- *Median US seed* $3.0 million (2026 to date): PitchBook-NVCA Venture Monitor, Q3 2026.
- *Thinking Machines Lab* $2B at $12B (July 2025); *Reflection AI* $2B at $8B (October 2025); *Safe Superintelligence* $5B (Q3 2026); *27 rounds of $1B or more in Q3 2026*: company announcements; Crunchbase News Q3 2026 global report (5 October 2026, data to 2 October).
- *H100 rental* $2.90 per hour (checked 26 October 2026): one provider's dedicated price, from M5. Prices vary by provider and term.
- *Token prices* $2 / $10 per million input / output: Anthropic list price, checked during T1. **Interested party.**
- *Image token rule* $\lceil W/28 \rceil \times \lceil H/28 \rceil$ and cap of 4,784 visual tokens: Anthropic documentation, checked during T1. **Interested party.**
- *Cost estimators* 224,220 employed, $41.06 an hour, $85,390 a year: BLS OEWS, May 2025, Table 1.
- *Wage share of compensation* 70.0% private industry; 61.2% state and local government: BLS, Employer Costs for Employee Compensation, June 2026.
- *Fall in price per capability* about 13× a year since 2023: one published estimate, as cited in step 3. `[ESTIMATE]`; varies by capability threshold.
- *YC directory counts* (batch sizes; "agent" mentions; Industrials tags): ycombinator.com/companies, read 13 November 2026. The Fall 2026 count was still changing.
- *Robotics and physical-AI funding*, $10 billion or more per sector in Q3 2026, robotics up about 185% year to date: Crunchbase News, Q3 2026. Category definitions are Crunchbase's.

**Part 2**
- Step 6 and step 7 numbers: computed from step 3; $\alpha = 0.40$ and $r = 1.0$ hour are declared choices.
- Company placements (Maven, Adside.ai, Copperlane, and the category examples): YC directory descriptions, 13 November 2026.

**Part 3**
- *Requests for Startups* (Summer 2026: 16 requests; Fall 2026: 13; Winter 2027: 11) and the $16 billion property-tax claim: ycombinator.com/rfs, read 13 November 2026. **Interested party:** YC.
- *Keyword searches* and the companies read: YC directory, 13 November 2026.
- *Third-party agent shares* (19%, 46.5%, 70%): two published analyses of YC batches, as reported; their definitions are not stated.
- *Funding totals*: Crunchbase ($679B year to date; $102B AI and $159B total in Q3; US $91B); CB Insights ($698.3B year to date; $103.3B AI in Q3; Q2 AI $153.1B); PitchBook-NVCA (US Q3 $98.4B; AI share of value 88.4 / 84.1 / 65.9% and of count 46 / 44.4 / 44.9%; $100 million-plus rounds about 5% of deals and 75% of value; 8,625 first financings totalling $34.3B). All are database counts with different definitions; the gaps between them are the point.
- *Herd-map companies*: YC directory, 13 November 2026.

**Part 4**
- *BTOS* rates: Census Bureau (CES-WP-26-25; Census story, May 2026; CES-WP-26-61). The latest-cycle sector table (cycle ending 6 September 2026; national 23.2%) is from a third-party compilation of the Census tables, which could not be read directly. Its national rate matches Census's "about 22%" to within 1.2 points.
- *Ramp AI Index*: 35.5% (March 2025), 46.6% (December 2025), 55.9% (September 2026); sector and size series. **Interested party:** Ramp.
- *Wording factor* 1.8, from about 10% to 18%: Census and Federal Reserve notes.
- *Venture-backed sector rates* (construction 77%, food 67%): Ramp, April 2026.
- *Menlo Ventures*: 55% to 65% of enterprises paying; $176.8 billion annualised; 2025 restated from $37B to $33B. **Interested party.**
- *Anthropic Economic Index*: top ten tasks, 32% of first-party API traffic, late 2025. **Interested party.**

**Part 5**
- *Industry-specific employment and wages* (cost estimators in building equipment contractors; cargo and freight agents in freight transportation arrangement; construction and building inspectors in local government and in architectural and engineering services): BLS OEWS industry-specific estimates, May 2023, the latest industry detail read. National figures: May 2025.
- *All task shares* $\tau_i$ and $\sigma = 0.25$: `[ESTIMATE]`, stated in step 18.
- *Farm expenditures*, $21.3 billion on agricultural chemicals of $490.3 billion total (2025): US Department of Agriculture (USDA), National Agricultural Statistics Service (NASS), Farm Production Expenditures highlights, July 2026.
- *Plan-review pilot accuracy* (87% and 92%, Seattle): vendor-reported. **Interested party.** *St. Petersburg test of 20+ systems*: as reported by the press.
- *UpCodes fair-use ruling*: as reported by Building Design + Construction, January 2021.
- *Local-government AI surveys*: National League of Cities (96%, 10%, 9%); Tyler Technologies (33%). **Interested party:** Tyler.
- *Deployments*: Austin (2024), Seattle pilot, Denver (about $4.6M over five years, March 2026), Naples ($514,096, June 2026), Kingston, Ontario (July 2026): city and vendor announcements.
- *Restaurant incumbents*: Restaurant365 (AI features, May 2026); MarginEdge ($80M Series D, August 2026; 13,000+ restaurants; about $350 per location per month); Toast's xtraCHEF. Company announcements.
- *Statutes*: Florida §553.791 (2026 text; single-trade software clause added in 2025; amended by HB 803, signed May 2026). Texas Local Government Code chapter 247 (2023, House Bill (H.B.) 14), and Senate Bill (S.B.) 1202 (effective 1 September 2025). Texas H.B. 23 (2025), which would have widened third-party review, died in committee and is not law.
- *Deere See & Spray*: more than 5 million acres and more than 1,000 machines in 2025, nearly 50% less non-residual herbicide, $1 and $5 per acre with a savings guarantee. Deere news release, 4 November 2025, and press interviews. **Interested party.** *Blue River acquisition*, $305 million (2017): as reported.
- *Taranis*: $100 million total by Series D; more than 3 million subscribed acres; 200 million+ data points. Company statements. **Interested party.**
- *Entrants*: Togal.AI (since 2019; 2,600 users, company claim; funding totals differ across databases); Attentive.AI / Beam AI ($30.5M Series B, November 2025); Drawer AI; HappyRobot ($150M Series C at $1.2B, August 2026; 150+ enterprise customers; 8 of the 10 largest US brokers, company claim); GreenLite ($28.5M Series A, September 2024; $49.5M Series B, September 2025); Freedom Code Compliance (website, read 13 November 2026); PermitFlow ($54M Series B, March 2026). Company and investor announcements.
- *SolarAPP+ eligibility*: National Renewable Energy Laboratory and SolarAPP+ help pages. Rooftop residential photovoltaic (PV) solar and PV with storage; storage-only added; sites with existing generators ineligible.

**Part 6**
- *City procedures*: Pembroke Pines (form revised 21 July 2026); Jupiter (2026); Naples (6 August 2026, HB 803 revision); Anna, Texas (procedure dated 17 September 2025, accepting any software review including SolarAPP+). City documents.
- *Texas third-party price range*, $300–$800 against city fees of $525–$1,950: a third-party solar-permitting firm's guide. **Interested party.**

**Part 7**
- *Electricians*: 757,220 employed, $34.37 an hour (BLS OEWS, May 2025). Master electricians are not separately published, so the review cost is understated.
- *Generator permits*: McKinney, nearly tenfold rise from 2020 to 2021 and 84 permits in January–June 2022 (Community Impact, July 2022). *Population*: 2020 census (McKinney 195,308; Texas 29,145,505; Florida 21,538,187; United States 331,449,281). The statewide permit count is computed from these, `[ESTIMATE]`, range 10,000–50,000.
- *Generac share* of US standby home generator sales, roughly 75%: Houston Chronicle, September 2021, as reported.
- *Arizona SB 1241* (2026), Senate-engrossed text: Arizona Legislature. Enactment not confirmed.
- *Florida HB 803* (2026), commercial permit-fee reductions of 50% (full private-provider scope) and 25% (partial): law-firm summaries of the enrolled bill.
- *Anthropic nine-month figures* (revenue $33,242M; all compute 56.6% of revenue; operating margin −3.8%; coding agent as largest product line) and *Nvidia operating margin* 66.2%: from M13, which cites the filings. **Interested party:** Anthropic.
- All of step 29's unit economics, $\pi$, $L_{E'}$ and the falsifier thresholds: computed in this chapter. $p$, $r$, $q_{\text{ins}}$ and the eight-sheet packet are declared choices or `[ESTIMATE]`.

---

## Next chapter

M15 — Society & Policy: the regulation, liability, labour and human-factors questions this chapter met as blockers, treated in their own right.
