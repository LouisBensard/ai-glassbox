# M12 — Compute, Datacenters and Economics

*Everything You Need to Know About AI in 2026 · Chapter 12 of 18*

Every earlier chapter treated compute as an input with a price attached: so many floating-point operations to train a model, so many accelerator-seconds to serve a token. This chapter is about where that price comes from and who pays it. It follows the money in both directions. Capital raised from shareholders, bondholders and chip vendors becomes buildings, power connections and racks of accelerators. Those become accelerator-hours. A frontier lab spends the hours on four things: training its next model, the reinforcement-learning stage that follows, the experiments that decide what to train, and answering customers. The customers' payments are supposed to come back round and pay for the capital. The chapter rebuilds the cost of one accelerator-hour from its parts, shows where a lab's compute goes and how its margin is measured, sets out what the 2026 spending boom would have to earn to pay for itself, and explains why the most popular new uses of these models make each sale less profitable even as sales grow. Wherever a number is not disclosed, the chapter shows the reconstruction instead of asserting a figure.

**Why this matters.** In 2026 the four largest US cloud and platform companies guided to roughly \$730 billion of capital spending, against about \$410 billion in 2025. One frontier lab's first public filing, in October 2026, commits it to somewhere between about \$417 billion and \$567 billion of future compute, depending on what is counted. Whether those sums are earned back is decided by a small number of quantities: how many years an accelerator stays useful, what fraction of its hours are sold, what interest rate funds it, and how many tokens a customer's task consumes. None of them is an architecture choice. A competent technical judgment about where the field goes next therefore needs this arithmetic as much as it needs the mechanisms of M2–M6.

**What you will be able to do**

1. Decompose a frontier lab's compute demand into its four drivers — pretraining runs, reinforcement-learning post-training, experimentation overhead, and serving — and estimate the rough share of each. `[ESTIMATE]`
2. Explain what a datacenter physically is in this system, and why grid interconnection timelines now bind the buildout.
3. Build a bottom-up dollars-per-accelerator-hour model: capital cost, depreciation schedule, power, cooling overhead, financing, utilisation.
4. Describe each frontier lab's revenue model and why compute is cost of revenue rather than pure capital expenditure for them.
5. Explain the circular-financing critique and give the rebuttal. `[CONTESTED]`
6. State the capital-expenditure-versus-revenue picture with sourced numbers and error bars, and argue both sides of the bubble question. `[CONTESTED]`
7. Explain why agentic and reasoning usage compresses gross margin even as adoption rises.

**Prerequisites.**
- M2: floating-point operations (FLOPs) per token, about twice the number of parameters a token passes through; mixture-of-experts models and their active parameters (§8).
- M3: training compute $\approx 6ND$, model FLOP utilisation, the parallelism axes and what each one communicates.
- M4: group-relative policy optimisation (GRPO) and verifiable rewards (steps 15–19).
- M5: prefill and decode, the memory-bandwidth bound on decode, utilisation, and dollars per million tokens (step 36).
- M6: tokens per solved task and the length of reasoning outputs.

Each is refreshed where it is first used.

**Scope boundary.**
- No machine-learning mechanism is taught here beyond what M2–M6 established. The roofline that predicts throughput is M5's; this chapter takes throughput as an input.
- How each lab differs in strategy, model family and organisation is M13's. Labs appear here as buyers and sellers of compute.
- Where a new company could be built is M14's. Part 7 covers only the unit economics of buying tokens.
- Export controls, energy policy and regulation are M15's. They appear here only as constraints on supply.
- Forecasts of what happens next are M17's. Part 6 sets out the empirical claims a forecast would hinge on, not the forecast.

---

## The short version

```mermaid
flowchart LR
    CAP[Capital:<br/>shareholders, lenders,<br/>chip vendors] --> DC[Datacenters:<br/>land, power, cooling,<br/>racks of accelerators]
    GRID[Grid connection] --> DC
    DC --> HRS[Accelerator-hours]
    HRS --> PT[Pretraining]
    HRS --> RL[Reinforcement-learning<br/>post-training]
    HRS --> EXP[Experiments]
    HRS --> SRV[Serving customers]
    SRV --> TOK[Tokens sold]
    TOK --> REV[Revenue]
    REV -->|pays back, or does not| CAP
```

Modern AI runs on accelerators: chips built to do enormous numbers of multiplications in parallel. An accelerator is useful for a few years and very expensive to buy, so what matters is not its price but the cost of one hour of its use. That cost is mostly the purchase price spread over the years it stays useful, plus interest on the money borrowed to buy it, plus the building, power and cooling around it. It is then divided by the fraction of hours someone actually pays for. Electricity, the cost most people imagine, is a small share.

Accelerators live in datacenters, buildings that are mainly a way of delivering a great deal of electrical power to a small space and carrying the heat away. In 2026 the slowest part of building one is not the building or the chips. It is getting a connection to the electricity grid, which in some regions takes years.

A frontier lab rarely owns any of this. It rents accelerator-hours from cloud companies and spends them four ways. Training a new model from scratch is the visible part, and only a small share. The reinforcement-learning stage that follows is now as large or larger. The experiments that decide what to train are a large multiple of both. Answering customers takes the rest, and it grows faster than the number of customers, because each customer asks for more and each request now takes more tokens.

The lab's customers pay per token or per month. Whether the lab makes money depends on where its accounts draw the line between the cost of serving customers and the cost of research, and on whether the tokens each customer consumes grow faster than the price per token falls. Agents and reasoning models make them grow very fast.

Whether the whole system is a bubble comes down to a few measurable questions. How long do accelerators really stay useful? Do rental prices hold? Does revenue keep growing faster than compute commitments? And how much of the money going round the loop is the same money counted twice?

---

## The system

Ten components make up the system. Each is described in plain words, connected to the others, and tested by asking what fails without it. The rest of the chapter opens them one at a time.

```mermaid
graph TD
    D[Demand:<br/>four drivers] --> H[Cost of one<br/>accelerator-hour]
    A[Accelerator<br/>and rack] --> DC[Datacenter:<br/>power, cooling,<br/>network, building]
    G[Grid connection] --> DC
    DC --> H
    O[Owners and operators] --> DC
    K[Capital stack:<br/>equity, debt,<br/>leases, vendor money] --> O
    H --> L[Lab revenue<br/>and margin]
    L --> B[Downstream buyers<br/>of tokens]
    B --> L
    L --> F[Feedback:<br/>expected revenue<br/>raises capital]
    F --> K
```

- **Demand: the four drivers.**
  - What it is: the reasons a lab needs compute. **Pretraining** is the first, longest training stage, in which a model learns to predict text (M3). **Reinforcement-learning post-training** trains the model further on tasks whose answers can be checked (M4). **Experimentation** is every other research use: small trial runs, failed runs, comparisons of design choices, generating training data, evaluation. **Serving**, also called **inference**, is running the finished model for customers (M5).
  - What fails without it: nothing can be sized. Every other component exists to supply this demand.
- **The accelerator and its rack.**
  - What it is: the chip that does the arithmetic, usually a graphics processing unit (GPU), and the rack, the cabinet that holds dozens of them with their power supplies, cooling plates and internal network. The 2026 reference rack holds 72 GPUs that behave as one machine.
  - What fails without it: no compute exists. It is also the largest single cost in the system.
- **The datacenter.**
  - What it is: a building whose job is to deliver electrical power to racks without interruption, remove the heat they produce, and connect them to each other and to the outside world. The building itself is the cheap part.
  - What fails without it: racks cannot be powered, cooled or connected, and a training run spread over many racks cannot communicate.
- **The grid connection.**
  - What it is: the high-voltage link to the electricity network, and the permission to draw power through it. It is granted by the operator of the regional grid after a study of what the new load would do to the network.
  - What fails without it: a finished building full of accelerators stays dark. This is the component that sets the pace of the buildout in 2026.
- **Owners and operators.**
  - What it is: who owns the land, the building, the accelerators and the contracts. **Hyperscalers** are the very large cloud companies (Amazon, Microsoft, Google, Meta, Oracle). **Neoclouds** are specialist companies that rent out accelerators and little else. Labs mostly rent from both. Joint ventures and financing vehicles often own the building.
  - What fails without it: no one carries the risk of an asset that costs billions before it earns anything.
- **The capital stack.**
  - What it is: where the money comes from. **Equity** is money from owners, repaid only out of profits. **Debt** is borrowed money, repaid with interest on a schedule. **Leases** are long rental contracts that act like debt. **Vendor financing** is money from the companies selling the equipment, lent or invested so the buyer can afford to buy.
  - What fails without it: a 2026 datacenter campus costs tens of billions of dollars up front, far more than any single year's profit of the companies building them.
- **The cost of one accelerator-hour.**
  - What it is: the model this chapter builds. The purchase price of the hardware and building is spread over their useful years, financing is added, then power, cooling and staff, and the total is divided by the hours actually sold. Spending money on an asset that lasts years is **capital expenditure** (capex). Spending on things used up as they are bought, like electricity, is **operating expenditure** (opex). Spreading a capital cost over the asset's useful years in the accounts is **depreciation**.
  - What fails without it: there is no way to say whether a rental price is cheap or dear, or whether a lab should rent or own.
- **The lab's revenue and margin.**
  - What it is: how a lab is paid, through subscriptions, per-token charges to developers, enterprise contracts and coding products, and what is left after the cost of serving. Revenue minus the direct cost of delivering what was sold is **gross profit**. Gross profit divided by revenue is **gross margin**. The direct cost is reported as **cost of revenue**.
  - What fails without it: compute has no counterpart. Nothing says whether the hours are worth buying.
- **Downstream buyers.**
  - What it is: companies that buy tokens from a lab and sell a product built on them, such as a coding assistant. Their cost is the lab's price.
  - What fails without it: most of the lab's revenue disappears, and so does the evidence of whether AI products are worth their cost to the people who pay for them.
- **The feedback loop.**
  - What it is: expected future revenue is what persuades investors and lenders to fund the next round of building. Some of that money comes from the equipment vendors themselves.
  - What fails without it: nothing gets built ahead of demand. With it, the system can build far ahead of demand, and whether it has done so is the bubble question.

**Names.**
- **Compute** means arithmetic capacity, counted in FLOPs or in accelerator-hours.
- An **accelerator-hour**, or **GPU-hour**, is one accelerator used for one hour. It is the unit compute is bought and sold in.
- **Utilisation** is the fraction of paid-for hours that do useful work, or, for a seller, the fraction of available hours that are sold.
- **Total cost of ownership** (TCO) is everything owning an asset costs over its life: purchase, financing, power, staff, repairs.

**What enters and what leaves.** Money enters as capital. It leaves as payments to chip vendors, builders, utilities, lenders and staff. Tokens leave as the product. Money comes back as revenue, and the running question of the chapter is whether enough of it does.

---

## The analogy, the running example and the flags

**The analogy, used in every step: an airline.**
- **The fleet:**
  - An accelerator is an **aircraft**. An accelerator-hour is a **block hour**, one aircraft in use for one hour.
  - A datacenter is an **airport with its hangars**. The grid connection is **getting the runway built and the slots granted**.
  - Electricity is **fuel**. Cooling and power-conversion overhead is **ground operations**: the fuel and power an airport burns that never moves a passenger.
- **The business:**
  - A lab is an **airline**. Tokens are **passenger-miles**, and serving is **scheduled service**.
  - The model is the airline's **crews**, and training is **crew training** flown on the fleet's hours. Pretraining is the long initial **type-training programme** that produces a new cohort of crews. Reinforcement-learning post-training is **graded check-rides**: practice flights that each have to be flown before an examiner can mark them. Experimentation is **trial routes, simulator sessions and cohorts that never fly a paying passenger**.
  - Neoclouds and hyperscalers are **aircraft lessors and airport operators**. A lab that rents is an airline that **leases its fleet**.
- **The money:**
  - Capital expenditure is **buying aircraft**, and depreciation is **writing an aircraft down over its service life**.
  - The useful-life argument is the airline question of **how long an aircraft stays on long-haul routes before it is moved to regional routes and then to cargo**.
  - Vendor financing is **the manufacturer financing the airline that buys its aircraft**, and sometimes taking a stake in it.
  - A flat-rate subscription is an **unlimited-flight pass**. An agent is a **passenger who flies long multi-leg trips on it every day**.

**The running example.** Stylised and calibrated to disclosed figures, never itself a disclosure. Real figures appear beside it in tables. Numbers marked `[ESTIMATE]` are declared inputs; every other number is computed from them and reproduced by the build.

- **Lab K** is a frontier lab. It ships one flagship model a year, trained on rented accelerators.
  - It pays **\$3.00 per GPU-hour** under multi-year contracts `[ESTIMATE]`. Reported three-year contract rates for the same generation are near \$3.09, analyst cost-of-ownership rates run \$1.86–2.60, and on-demand list prices, for hourly rental with no commitment, run \$8.00–10.58. Part 4 rebuilds what an hour costs to supply.
  - Its revenue is \$40 billion a year `[ESTIMATE]`, used from Part 5 on.
- **The accelerator** is the GPU in an NVIDIA GB200 NVL72 rack: 72 GPUs per rack, a peak of $2.5 \times 10^{15}$ dense 16-bit FLOP/s per GPU, and about 1.8 kilowatts (kW, thousands of watts) of electrical draw per GPU including its share of the rack `[ESTIMATE]`.
- **Campus C** is one site Lab K rents: 1,000 racks, 72,000 GPUs. Part 2 sizes it, Part 4 prices one of its hours, and Part 4B finances it.
- **Startup Q** sells a flat-rate coding product built on a frontier model's tokens. It appears in Part 7.

**Flags.** One line at the top of a step marks any that apply.
- **Dated input**: the step uses a market price or a disclosed figure that changes. Its value and the date it was checked live in the build's inputs file.
- **Books ≠ economics**: the accounting treatment of this cost differs from its economic cost.
- **Reconstructed**: the figure is not disclosed by anyone. The step shows how it is rebuilt from what is.

**How the chapter is organised.** The body follows seven parts. Part 4A is a walk: one accelerator-hour priced from the purchase order to the invoice line, one component per step. Everywhere else, the body is prose, cases and tables, and each mechanism explained along the way is one numbered step in the same five-part format. Numbers run continuously through the chapter. Q1–Q4 are calendar quarters and H1 is the first half of a calendar year, unless a company's fiscal year is named. A heading that begins "Step" is a five-part step; a numbered heading without that word is a prose section.

---

# Part 1 — Why so much compute (steps 1–5)

A frontier lab's compute bill has four parts, and the visible one is the smallest. This part prices each for Lab K, then compares the resulting shares with the few real breakdowns that exist. None of the four is disclosed directly by any lab, so every step here is a reconstruction.

```mermaid
flowchart TD
    BILL[Lab K's compute bill<br/>GPU-hours × price] --> RD[Research and development]
    BILL --> SV[Serving customers]
    RD --> PT[Final pretraining run]
    RD --> RLF[Final reinforcement-learning run]
    RD --> EX[Everything else:<br/>experiments, failed runs,<br/>synthetic data, evaluation,<br/>internal use]
```

## Step 1 — The final pretraining run

> **Reconstructed** · **Dated input:** the \$3.00 contract price

### Why

An airline that wants a new cohort of crews flies a long type-training programme on its own fleet before any of those crews carries a passenger. The programme's cost is block hours times the price of a block hour. Two things decide the block hours: how much training the cohort needs, and how much useful training each hour of flying actually delivers. An aircraft that spends half its hours taxiing delivers half the training per hour.

Pretraining is the same calculation. The work to be done is fixed by the model's size and the amount of text it learns from. The hours needed depend on how much of the accelerator's peak arithmetic rate the run actually achieves.

The simpler estimate, dividing the work by the accelerator's advertised peak rate, is wrong by a factor of two to six, because no real run gets near the peak.

> **Refresher — from M3 (and M2 §8): training compute and utilisation.** Training a model with $N$ parameters on $D$ tokens costs about $6ND$ FLOPs: about $2N$ for the forward pass of each token and $4N$ for the backward pass. In a mixture-of-experts model each token passes through only some of the experts, so $N$ here is the number of **active** parameters per token, not the total. **Model FLOP utilisation** (MFU) is the model's useful FLOPs per second divided by the hardware's peak rate. The gap is communication, memory stalls and restarts. M3 took 35–45% as good for a large run `[ESTIMATE]`.

### Operation

$$
C = 6\,N\,D, \qquad H = \frac{C}{\Pi \cdot \mathrm{MFU} \cdot 3600}, \qquad \$ = H \cdot p, \qquad t_{\text{run}} = \frac{H}{n}
$$

### Terms

- $C$ — training compute of the run, in FLOPs
- $N$ — active parameters per token
- $D$ — training tokens, repeats included
- $\Pi$ — peak arithmetic rate of one accelerator, in FLOP/s, at the precision used. The peak for 16-bit arithmetic, $2.5\times10^{15}$ FLOP/s on this GPU, is the **dense** figure. Vendors often headline the **sparse** figure, twice as large, which applies only to matrices with a particular pattern of zeros that training does not use
- $\mathrm{MFU}$ — model FLOP utilisation, the fraction of that peak the run achieves
- $3600$ — seconds per hour, so $H$ comes out in GPU-hours
- $H$ — GPU-hours the run consumes
- $p$ — price paid per GPU-hour
- $n$ — GPUs the run is spread over; $t_{\text{run}}$ — its length in hours of calendar time

### If removed

- **Without the final run's size**, there is no denominator for the experimentation estimate of step 3, which is measured as a multiple of it.
- **Without MFU**, the estimate assumes the hardware runs at its peak. The run's cost comes out two to three times too low, and a claim to have trained a model cheaply cannot be checked against what the hardware could have done.

### Example

Lab K's flagship has $N = 3\times10^{11}$ active parameters and trains on $D = 2.5\times10^{14}$ tokens `[ESTIMATE]`, run at MFU 0.35 in 16-bit arithmetic.

$$
C = 6 \times 3\times10^{11} \times 2.5\times10^{14} = 4.5\times10^{26} \text{ FLOPs}
$$

$$
H = \frac{4.5\times10^{26}}{2.5\times10^{15} \times 0.35 \times 3600} = \frac{4.5\times10^{26}}{3.15\times10^{18}} = 1.4286\times10^{8} \text{ GPU-hours}
$$

$$
\$ = 1.4286\times10^{8} \times \$3.00 = \$428.6\text{M}, \qquad t_{\text{run}} \text{ on Campus C} = \frac{1.4286\times10^{8}}{72{,}000} = 1{,}984 \text{ hours} = 82.7 \text{ days}
$$

The cost depends heavily on the achieved utilisation, so the estimate is a range.

| MFU | 0.15 | 0.25 | 0.35 | 0.45 |
|---|---:|---:|---:|---:|
| cost of the run | \$1,000.0M | \$600.0M | \$428.6M | \$333.3M |

Two comparisons place the number.
- **A real run.** Epoch AI's estimate for the final training run of OpenAI's GPT-4.5 is about \$400 million.
- **Precision.** Running the same arithmetic in 8-bit precision doubles $\Pi$ to $5\times10^{15}$ and roughly halves the cost, where the training recipe tolerates it.

*In the repo: `econ/demand.py::pretrain_cost` (build Stage 4).*

---

## Step 2 — The final reinforcement-learning run

> **Reconstructed** · **Dated input:** the \$3.00 contract price

### Why

Graded check-rides are expensive in a way classroom training is not. Every practice flight has to be flown in full before the examiner can mark it, and a flight takes as long as it takes, whatever the size of the aircraft.

Reinforcement-learning post-training has the same structure. Every training example is first *generated* by the model, then *scored* by a verifier, and only then *learned from*. Generation is the slow part. It produces one token per pass, like serving, and like serving it uses only a small fraction of the accelerator's arithmetic.

The simpler estimate counts the FLOPs of the training update and stops. That leaves out the generation, which in practice takes about as many hours as the update itself.

> **Refresher — from M4 (steps 15–19): reinforcement learning on verifiable rewards.** For each prompt, group-relative policy optimisation (GRPO) samples a group of completions, scores each with a verifier, and nudges the model toward the completions that scored above the group's average. Every completion that is trained on had to be sampled first. DeepSeek-R1-Zero ran this directly on a large base model and its responses grew from hundreds of tokens to thousands during training. Longer completions mean more generated tokens per training step.

> **Refresher — from M5 (steps 4–8, 17): decode is bound by memory bandwidth.** Producing a token requires reading every active weight from memory for a single pass. Below a large batch size, the time of that pass is set by bytes moved, not FLOPs. The arithmetic units sit mostly idle, so generation achieves a far lower utilisation than the large matrix multiplications of training.

### Operation

$$
F_{\text{RL}} = \underbrace{2N\,T}_{\text{generate}} + \underbrace{6N\,T}_{\text{learn}}, \qquad H_{\text{RL}} = \frac{2N\,T}{\Pi \cdot m_{\text{gen}} \cdot 3600} + \frac{6N\,T}{\Pi \cdot m_{\text{train}} \cdot 3600}, \qquad \$_{\text{RL}} = H_{\text{RL}} \cdot p
$$

### Terms

- $T$ — tokens generated over the whole run: every completion of every group, all of them trained on
- $2NT$ — FLOPs to generate them, a forward pass per token
- $6NT$ — FLOPs to learn from them, the forward and backward pass of training
- $m_{\text{gen}}$ — utilisation during generation. Epoch AI assumes 0.05–0.20 for reinforcement-learning workloads
- $m_{\text{train}}$ — utilisation during the update, taken equal to pretraining's
- **rollout** — one sampled completion, generated so that it can be scored: one practice flight
- the formula leaves out the extra forward passes some recipes add (through a frozen reference model for the divergence penalty), and the verifiers and environments, which often run on ordinary processors. It is a lower bound

### If removed

- **Without the generation term**, the run's cost is underestimated by about half, and the trend this step documents disappears: the cost of reinforcement learning grows with completion length, and reasoning models write long completions.
- **Without the separate utilisation**, the step would conclude that reinforcement learning costs what its FLOPs suggest. In fact a quarter of its FLOPs take over half its hours.

### Example

Lab K's flagship ($N = 3\times10^{11}$) generates $T = 2\times10^{14}$ tokens of rollouts `[ESTIMATE]`, at $m_{\text{gen}} = 0.10$ and $m_{\text{train}} = 0.35$.

| piece | FLOPs | GPU-hours |
|---|---:|---:|
| generate: $2NT$ | $1.2\times10^{26}$ | $1.2\times10^{26} / (2.5\times10^{15} \times 0.10 \times 3600) = 1.3333\times10^{8}$ |
| learn: $6NT$ | $3.6\times10^{26}$ | $3.6\times10^{26} / 3.15\times10^{18} = 1.1429\times10^{8}$ |
| **total** | $4.8\times10^{26}$ | $2.4762\times10^{8}$ |

$$
\$_{\text{RL}} = 2.4762\times10^{8} \times \$3.00 = \$742.9\text{M}
$$

Three things are in this table.
- **About the same arithmetic as pretraining:** $4.8\times10^{26}$ FLOPs against $4.5\times10^{26}$, a ratio of 1.07.
- **1.73 times pretraining's cost**, because of the generation.
- **Generation is a quarter of the FLOPs but 53.8% of the hours.**

The utilisation ranges move the cost from \$542.9M (generation at 0.20) to \$1,600.0M (generation at 0.05, update at 0.15).

The trend in the record:
- **Early 2025.** DeepSeek's R1 used about 147,000 GPU-hours of reinforcement learning against 2.8 million for pretraining its base model, about 5%.
- **Late 2025 and 2026.** Several developers now say that post-training took more compute than pretraining.
  - Cursor said so of a coding model, in a vendor's own blog post.
  - In October 2026, Reflection AI's chief executive described pretraining a model on 6,000 GPUs in about 12 days, then running reinforcement learning on a little over 10,000 GPUs for four weeks.

*In the repo: `econ/demand.py::rl_cost` (build Stage 4).*

---

## Step 3 — Experimentation overhead

> **Reconstructed**

### Why

An airline that flew only the training programmes that worked would never find out which ones work. Before a new cohort is trained, the airline flies trial routes, runs simulator sessions, and abandons cohorts whose programmes turn out wrong. All of that burns block hours and carries no passenger.

A lab's version is everything in research that is not the final run:
- small trial runs to fit scaling laws and choose the configuration of the final one;
- **ablations**, runs that change one design choice to measure its effect;
- runs that fail or are stopped;
- models trained and never released;
- generating synthetic training data;
- evaluation, and the lab's own internal use of its models.

This chapter counts all of these as experimentation. No lab discloses the split, so it is reconstructed as a residual: research compute that is reported, minus the final runs estimated in steps 1 and 2.

Treating the final run as the cost of a model is the simpler design. It is the most widely repeated error in public discussion of training costs.

> **Refresher — from M3: the build's own experiments.** M3 trained four small models at four sizes for one purpose: to fit a scaling law and predict the loss of a fifth, larger run before running it. In this chapter's terms, those four runs were experimentation and the fifth was the final run.

### Operation

$$
E = R - (\$_{\text{pre}} + \$_{\text{RL}}), \qquad s = \frac{\$_{\text{pre}} + \$_{\text{RL}}}{R}
$$

### Terms

- $R$ — research-and-development (R&D) compute spend: all compute not used to serve customers. Some labs report it, or it can be reconstructed from reporting about them
- $\$_{\text{pre}}, \$_{\text{RL}}$ — the final runs of steps 1 and 2
- $E$ — experimentation: the residual
- $s$ — the final-run share of R&D compute. $1/s$ is the multiple of the final runs that research costs in total
- **final run** — the training run that produced a released model, as opposed to any run on the way to choosing it

### If removed

- **Without this step**, a model's cost is taken to be its final run, and frontier development looks eight to ten times cheaper than it is.
- **The DeepSeek-V3 figure.** DeepSeek's V3 technical report gives \$5.576 million for its final training run, at an assumed \$2 per GPU-hour. The report itself states that this excludes prior research and ablations. The number was widely repeated without that exclusion, as if it were the cost of building the model.

### Example

Lab K's R&D compute is \$9,800 million `[ESTIMATE]`. Its final runs, from steps 1 and 2, cost $428.6 + 742.9 = \$1{,}171.4$ million.

$$
E = 9{,}800 - 1{,}171.4 = \$8{,}628.6\text{M}, \qquad s = \frac{1{,}171.4}{9{,}800} = 11.95\%
$$

Each dollar of final runs comes with \$7.37 of experimentation. The ranges of steps 1 and 2 carry through.

| | low final runs | base | high final runs |
|---|---:|---:|---:|
| final runs | \$971.4M | \$1,171.4M | \$2,600.0M |
| experimentation $E$ | \$8,828.6M | \$8,628.6M | \$7,200.0M |
| final-run share $s$ | 9.9% | 11.95% | 26.5% |

The real reconstructions, all by Epoch AI from figures in reporting and filings:

| developer | year | R&D compute | final runs' share |
|---|---|---:|---:|
| OpenAI | 2024 | about \$5 billion | 9.6% |
| Z.ai | 2024 Q4–2025 Q3 | about \$216 million | 12.3% |
| MiniMax | 2025 | about \$141 million | 22.6% |

The pattern holds across a factor of 35 in spend and two countries. Epoch also suggests that a developer behind the frontier can learn from the leaders and needs fewer experiments, which would explain MiniMax's higher share `[SPECULATIVE]`. And research workloads achieve lower utilisation than final runs, because of queueing, debugging and failed jobs, so a dollar of experimentation buys fewer useful FLOPs than a dollar of final run.

*In the repo: `econ/demand.py::experimentation_residual` (build Stage 4).*

---

## Step 4 — Serving

> **Reconstructed** · **Dated input:** the \$3.00 contract price

### Why

Scheduled service is paid for per passenger-mile. An airline's fuel and fleet bill grows with three things at once: how many passengers it has, how many trips each makes, and how long each trip is. When all three rise in the same year, the bill grows by their product, much faster than the passenger count alone.

Serving is the same. A lab's serving bill is users times tasks per user times tokens per task times cost per token.

In 2025–2026 two of those factors rose sharply at once:
- **Tasks per user** rose as models became useful for more work.
- **Tokens per task** rose because of two new kinds of use:
  - **Reasoning models** write long working before they answer (M6).
  - **Agents**, which run many model calls in a loop to complete one task, resend their whole growing context, all the text the model is given on a call, on every call.

Counting users or requests, the simpler measure, misses the larger of the two growth factors entirely.

> **Refresher — from M5 (step 36): dollars per million tokens.** A served token costs the hour's price divided by the tokens served in it: $(C_{\text{hour}}/3600) / (u \times \text{throughput}) \times 10^6$ per million, where $u$ is the fraction of paid hours doing work. An input token is far cheaper than an output token, because a prompt is processed in one pass shared by all its tokens, while every output token needs a pass of its own. In M5's worked case, input tokens cost about one-eleventh as much as output tokens.

> **Refresher — from M6: tokens per solved task.** A reasoning model's output length is set by its own trained policy, and is often thousands of tokens of working before the answer. The cost of a task is its token count times the price per token, so a setting that lengthens the working multiplies the bill by the same factor.

### Operation

$$
S = U \cdot k \cdot \tau \cdot c, \qquad c = \frac{p/3600}{u \cdot r} \times 10^{6}
$$

$$
\tau = \sum_{j} w_j \left(o_j + 0.1\, i_j + 0.01\, i^{\text{cached}}_j\right)
$$

### Terms

- $S$ — serving cost for the year, in dollars
- $U$ — users; here **weekly active users**, people who use the product at least once in a week
- $k$ — tasks per user per year
- $\tau$ — **output-equivalent tokens** per task: every token weighted by its cost relative to an output token
- $c$ — the lab's own cost per million output-equivalent tokens
- $p$ — price per GPU-hour; $u$ — utilisation of the serving fleet; $r$ — output tokens per second per GPU at the serving operating point
- $j$ — a kind of task; $w_j$ — its share of tasks
- $o_j$ — output tokens per task
- $i_j$ — input tokens processed fresh
- $i^{\text{cached}}_j$ — input tokens read from a **prompt cache**: work already done for an earlier call, stored and reused, far cheaper than fresh input (M5 §9)
- $0.1,\ 0.01$ — the cost of a fresh and a cached input token relative to an output token `[ESTIMATE]`

### If removed

- **Without this step**, serving is sized by user counts, and its growth is underestimated by the factor that tokens per task rose.
- **Without the input weights**, the agentic task is mispriced in one direction or the other. Ignoring its 400,000 input tokens prices it at 44,400 output-equivalent tokens instead of 52,000. Pricing every input token like an output token gives 444,400, 8.5 times its cost.

### Example

Lab K serves its flagship at $r = 1{,}200$ output tokens per second per GPU and utilisation $u = 0.6$ `[ESTIMATE]`:

$$
c = \frac{3.00/3600}{0.6 \times 1{,}200} \times 10^{6} = \$1.1574 \text{ per million output-equivalent tokens}
$$

Two kinds of task make up Lab K's 2026 traffic `[ESTIMATE]`:

| task | share $w$ | output $o$ | fresh input $i$ | cached input | output-equivalent $\tau_j$ |
|---|---:|---:|---:|---:|---:|
| chat | 85% | 600 | 2,000 | 0 | $600 + 200 = 800$ |
| agentic or reasoning | 15% | 44,400 | 40,000 | 360,000 | $44{,}400 + 4{,}000 + 3{,}600 = 52{,}000$ |
| **blend** | | | | | $0.85 \times 800 + 0.15 \times 52{,}000 = 8{,}480$ |

$$
S_{2026} = 5\times10^{8} \times 2{,}000 \times 8{,}480 \times \frac{\$1.1574}{10^{6}} = 8.48\times10^{15} \times \$1.1574\times10^{-6} = \$9{,}814.8\text{M}
$$

The year before, Lab K had fewer users, fewer tasks per user, much shorter tasks and dearer tokens. Its 2025 cost per token was higher because of older hardware and less efficient serving software, so $c_{2025} = c_{2026}/0.6 = \$1.9290$ per million.

| | 2025 | 2026 | ratio |
|---|---:|---:|---:|
| weekly users $U$ | 385M | 500M | 1.30 |
| tasks per user per year $k$ | 1,540 | 2,000 | 1.30 |
| output-equivalent tokens per task $\tau$ | 3,400 | 8,480 | 2.49 |
| tokens served | $2.016\times10^{15}$ | $8.48\times10^{15}$ | 4.21 |
| cost per million $c$ | \$1.9290 | \$1.1574 | 0.60 |
| **serving cost $S$** | **\$3,888.6M** | **\$9,814.8M** | **2.52** |

Users rose 30% and the serving bill rose 152%, even after the cost of a token fell 40%.

The largest uncertainty is throughput. At $r$ = 800 the bill is \$14,722.2M, and at $r$ = 1,800 it is \$6,543.2M.

The real figure that exists has the same shape. Reporting on OpenAI's internal figures puts its inference compute at about \$2 billion in 2024 and \$8.4 billion in 2025, projected at \$14.1 billion for 2026.

*In the repo: `econ/demand.py::tokens_per_task`, `serving_cost` (build Stage 4).*

---

## Step 5 — The decomposition, and how far to trust it

> **Reconstructed**

### Why

An airline's annual report can say what it spent on fuel and fleet in total. Splitting that between scheduled service, crew training and trial routes takes the airline's own logbooks, which outsiders never see.

A lab's compute bill is the same. Totals sometimes appear in filings or reporting, but the four-way split never does. The decomposition is therefore a reconstruction with error bars: steps 1–4 priced bottom-up, then checked against the few breakdowns that exist.

The simpler answer, a single confident percentage for each driver, is what most public discussion quotes. The ranges below show why none of those percentages is better than a factor of two.

### Operation

$$
\text{share}_x = \frac{\$_x}{\$_{\text{pre}} + \$_{\text{RL}} + E + S}, \qquad x \in \{\text{pretraining},\ \text{RL},\ \text{experimentation},\ \text{serving}\}
$$

The range on each share comes from varying the uncertain input of its own step, holding the others at base.

### Terms

- $\$_x$ — the dollars of driver $x$, from steps 1–4
- **share** — that driver's fraction of the total compute bill
- **driver** — one of the four reasons for buying compute named in the objectives. The experimentation driver includes synthetic data, evaluation and internal use (step 3)

### If removed

- **Without the decomposition**, objective 1 has no answer.
- **Without the ranges**, a stylised estimate is mistaken for a measurement. Each line's range comes from the uncertain input of its own step: utilisation for the final runs (steps 1–2), throughput for serving (step 4). Experimentation is a residual, so its range is the mirror image of the final runs'.

### Example

Lab K's compute bill, from steps 1–4:

| driver | base | range | share at base | share range |
|---|---:|---:|---:|---:|
| final pretraining run | \$428.6M | \$333.3M – \$1,000.0M | 2.2% | 1.7% – 5.1% |
| final reinforcement-learning run | \$742.9M | \$542.9M – \$1,600.0M | 3.8% | 2.8% – 8.2% |
| experimentation | \$8,628.6M | \$7,200.0M – \$8,828.6M | 44.0% | 36.7% – 45.0% |
| serving | \$9,814.8M | \$6,543.2M – \$14,722.2M | 50.0% | 40.0% – 60.0% |
| **total** | **\$19,614.8M** | | **100%** | |

The share ranges move one line at a time. When the final runs cost more, experimentation, as a residual, costs less by the same amount and the total is unchanged. When serving moves, the total moves with it.

The answer to objective 1 for a lab like Lab K is therefore:
- **The final pretraining and reinforcement-learning runs** are each a few percent of the bill.
- **Experimentation** is about two-fifths.
- **Serving** is about half.

The bill buys $19{,}614.8\text{M} / \$3.00 = 6.538\times10^{9}$ GPU-hours. Held all year, that is $6.538\times10^{9}/8{,}760 = 746{,}378$ GPUs, or 10.4 Campus Cs.

Some published breakdowns use three buckets instead of four, with each bucket's experiments included in it. Splitting Lab K's experimentation in proportion to its final runs (36.6% pretraining, 63.4% reinforcement learning) gives:
- pretraining and its experiments: \$3,585.4M (18.3%)
- reinforcement learning and its experiments: \$6,214.6M (31.7%)
- serving: 50.0%

The breakdowns that exist:

| source | what it covers | split |
|---|---|---|
| Epoch AI | OpenAI, 2024, about \$7B of compute | R&D \$5B (final runs about \$0.5B; other R&D about \$4.5B); inference \$2B |
| Epoch AI | OpenAI, 2025 | roughly even between R&D and inference; R&D about \$9B (projected) |
| SemiAnalysis, as reported second-hand | OpenAI and Anthropic combined, modelled to the fourth quarter of 2026 | pretraining 7%, post-training and reinforcement learning 55%, inference about 38% `[ESTIMATE]` |

The SemiAnalysis estimate is modelled, paywalled and known here only through secondary reports. It is the source for the claim that pretraining has become the smallest of the three. Lab K's stylised split puts pretraining and its experiments higher than that. Nothing public can say which is closer for any particular lab. What every source agrees on is the ordering that matters for the rest of this chapter:
- The final pretraining run is a small part of the bill.
- Research is a large multiple of the final runs.
- Serving is now as large as everything else combined, and it grows with tokens per task.

*In the repo: `econ/demand.py::decompose` (build Stage 4).*

---

*Part 1 ends with Lab K's bill: \$19.6 billion a year, 6.5 billion GPU-hours, about 746,000 GPUs' worth of hours held all year. Half of it goes to serving and two-fifths to experiments, and the run everyone talks about is 2%. Part 2 asks what physically has to exist for those hours to be bought.*

---

# Part 2 — What a datacenter is (steps 6–9)

Lab K's bill buys about 746,000 GPUs' worth of hours. This part asks what has to exist for those GPUs to run: power delivered to them, heat carried away from them, wires between them, and a connection to the grid. Of the four, the grid connection takes the longest to get.

```mermaid
flowchart LR
    TX[Transmission line,<br/>hundreds of kilovolts] --> SUB[Substation:<br/>step-down transformers]
    SUB --> MV[Medium-voltage<br/>distribution]
    MV --> UPS[Uninterruptible supply<br/>+ backup generators]
    UPS --> BUS[Busway to the rack]
    BUS --> RACK[Rack power shelves<br/>→ GPUs]
    RACK -->|all of it becomes heat| COOL[Liquid loop →<br/>heat exchangers → outside]
    RACK <-->|network| NET[Rack, campus and<br/>wide-area networks]
```

## Step 6 — From grid megawatts to GPUs

> **Dated input:** rack power

### Why

An airport is sized by what its runways and fuel farm can deliver, not by its terminal. The terminal is the cheap part. The same is true of a datacenter.

A datacenter is a machine for delivering electrical power to racks without interruption, and nearly every part of it serves that job:
- A **substation** steps the grid's transmission voltage down, using **transformers**: electrical devices that convert alternating current from one voltage to another, unrelated to the transformer architecture of M2.
- **Switchgear** routes and protects the power.
- **Uninterruptible power supplies** (UPS) bridge the seconds between a grid fault and the start of the backup generators.
- **Busways** carry the power to the rows of racks.
- The rack's own **power shelves** convert it to the low direct-current voltage the chips use.

Every watt delivered to a chip becomes a watt of heat that has to be removed. So the capacity of a datacenter is quoted in megawatts, not in square metres or in GPUs.

The simpler way to size a site, counting GPUs and multiplying by each chip's rated power, misses everything around the chip: the processors and network switches in the rack, the conversion losses, and the cooling. Each is a real share of the load the grid has to supply.

### Operation

$$
P_{\text{IT}} = n_{\text{racks}} \times g \times w, \qquad P_{\text{grid}} = \mathrm{PUE} \times P_{\text{IT}}, \qquad E_{\text{year}} \le P_{\text{grid}} \times 8{,}760 \text{ h}
$$

### Terms

- $P_{\text{IT}}$ — **IT load**, IT for information technology: the power drawn by the computing equipment itself, racks and their network, in megawatts (MW)
- $n_{\text{racks}}$ — racks; $g$ — GPUs per rack (72)
- $w$ — power per GPU including its share of the rack's processors, switches and power conversion, in kilowatts (kW)
- $\mathrm{PUE}$ — **power usage effectiveness**: total facility power divided by IT power. 1.0 would mean every watt reaches the computers; the excess is cooling, conversion losses and lighting
- $P_{\text{grid}}$ — power the site draws from the grid
- $E_{\text{year}}$ — energy used in a year, in megawatt-hours. It equals the bound only if the site runs at full load all year
- **watt, kilowatt, megawatt, gigawatt** — units of power, the rate of using energy: $10^0, 10^3, 10^6, 10^9$ watts. A **watt-hour** is energy, one watt for one hour; a megawatt-hour (MWh) is $10^6$ watt-hours and a terawatt-hour (TWh) $10^{12}$

### If removed

- **Without the power view**, a campus looks like a building full of chips. The constraint that decides where and when it can be built, a power supply measured in hundreds of megawatts, is invisible.
- **Without PUE**, the grid request is understated by the cooling and conversion overhead, 13% of the total at Campus C's efficiency and a third at the industry average.

### Example

Campus C has 1,000 GB200 NVL72 racks. NVIDIA rates the rack at about 120 kW; this chapter takes 1.8 kW per GPU including the rack's share, about 130 kW per rack `[ESTIMATE]`, at a PUE of 1.15:

$$
P_{\text{IT}} = 1{,}000 \times 72 \times 1.8 \text{ kW} = 129.6 \text{ MW}, \qquad P_{\text{grid}} = 1.15 \times 129.6 = 149.04 \text{ MW}
$$

$$
E_{\text{year}} \le 149.04 \text{ MW} \times 8{,}760 \text{ h} = 1{,}305{,}590 \text{ MWh} = 1.31 \text{ TWh}
$$

The overhead is $0.15 / 1.15 = 13.0\%$ of what the campus draws.

Lab K needs 10.4 campuses like this, which comes to 1,343 MW of IT load and **1,545 MW from the grid**.
- **Against a grid.** That is 1.7% of the all-time peak demand of the whole Texas grid, 91.1 GW, set on 22 July 2026.
- **Against real sites.** Meta's Hyperion campus in Louisiana is being built for about 2 GW. The first Colossus cluster in Memphis houses more than 220,000 GPUs of an earlier generation and draws over 300 MW.
- **The next generation.** NVIDIA's next rack generation is specified at 180–220 kW per rack, and an open rack standard published in 2026 allows 250 kW. Megawatts per rack keep rising, so the power question gets harder with each generation, not easier.

*In the repo: `econ/hour.py::campus_power` (build Stage 1).*

---

## Step 7 — Cooling: why the racks are liquid-cooled

> **Dated input:** PUE

### Why

An airport's ground operations, the tugs, the air conditioning, the de-icing, burn fuel that never moves a passenger, and an efficient airport burns less of it. A datacenter's equivalent is cooling. All of the power the racks draw ends up as heat, and it has to be moved out of the building.

The simpler design is the one most existing datacenters use: blow cold air through the racks.
- It works for an ordinary server rack. The average rack in the industry's largest annual survey draws under 8 kW.
- It fails at 130 kW per rack, for a physical reason. Air holds very little heat per unit of volume, so carrying 130 kW away in air needs a hurricane through a cabinet.

Water carries about 3,500 times more heat per unit of volume. So the GB200 generation pipes liquid through cold plates bolted directly onto the chips, a method called **direct-to-chip liquid cooling**.

Less fan power also lowers the overhead. Hyperscale liquid-cooled halls report a PUE of about 1.10–1.15, against an industry-wide average that has sat near 1.54 for six years.

### Operation

$$
Q = \dot m \, c_p \, \Delta T \quad\Longrightarrow\quad \dot m = \frac{Q}{c_p\, \Delta T}
$$

### Terms

- $Q$ — heat to remove, in watts: equal to the power the rack draws
- $\dot m$ — mass flow of coolant, in kilograms per second
- $c_p$ — specific heat capacity: the energy that warms one kilogram by one degree. Water about 4,186 J/(kg·K), air about 1,005 J/(kg·K)
- $\Delta T$ — how much the coolant warms as it passes through, in kelvin (equal to degrees Celsius for a difference)
- **direct-to-chip liquid cooling** — coolant circulating through metal plates on each chip; a coolant distribution unit exchanges the heat to a facility water loop, which rejects it outdoors through dry coolers or evaporative towers
- **water use** — evaporative towers consume water to lower the overhead, while dry coolers use more electricity and less water. The trade-off between the two is a siting decision as much as an engineering one

### If removed

- **Without liquid cooling**, a 130 kW rack cannot be operated at all.
- **Without the retrofit cost in view**, an existing air-cooled hall looks like a cheap home for new racks. In fact it has to be rebuilt, which is part of why the 2026 buildout is mostly new construction.
- **Without the PUE consequence**, the energy line of the cost model is overstated by the gap between a liquid-cooled hall and the industry average.

### Example

One Campus C rack, $Q = 129.6$ kW, coolant warming by $\Delta T = 10$ K:

$$
\text{water: } \dot m = \frac{129{,}600}{4{,}186 \times 10} = 3.10 \text{ kg/s} \approx 3.1 \text{ litres per second}
$$

$$
\text{air: } \dot m = \frac{129{,}600}{1{,}005 \times 10} = 12.9 \text{ kg/s} \approx 10.7 \text{ m}^3/\text{s}
$$

Ten cubic metres of air a second through one cabinet is not practical. Three litres of water a second through a pipe is. Campus C runs at PUE 1.15, so cooling and conversion take 13% of its grid power. At the industry average of 1.54 they would take 35%, and the same 129.6 MW of racks would need 199.6 MW from the grid instead of 149.0. Step 18 prices the difference.

*In the repo: `econ/hour.py::coolant_flow` (build Stage 1).*

---

## Step 8 — Coupling: which work needs one campus

### Why

A training programme in which every crew must check in with every other crew after every practice flight has to be run from one airport. Scheduled service between independent city pairs can be run from anywhere. The same split governs where compute is built.

Pretraining is the first kind. Every training step ends with all the GPUs exchanging what they learned before any of them can take the next step. So the whole run is only as fast as the slowest link between its GPUs.

Serving is the second kind. A request is answered by one model replica, which fits in one rack. Requests do not talk to each other.

Reinforcement learning sits between the two. Its update stage is training and wants tight coupling. Its rollouts are serving and do not. The two halves only need to exchange model weights every so often.

The simpler view, that all AI compute is interchangeable and can be built anywhere, misprices sites. A campus suited to training needs a large, single, tightly networked block of GPUs. A site suited to serving needs power and proximity to users, in whatever size of block is available.

> **Refresher — from M3 (steps 16–21): parallelism and its communication.** A large training run is split across accelerators along several axes. **Data parallelism** gives each accelerator different examples and averages the gradients across all of them every step, an all-reduce that moves about twice the gradient's size per accelerator per step. **Tensor parallelism** splits each layer's matrices across accelerators and exchanges activations inside every layer, so it needs the fastest links, inside one node or rack. **Pipeline parallelism** places different layers on different accelerators and passes activations between them. Topology decides which axis goes on which wire.

### Operation

$$
\text{coupling demand} \;\propto\; \frac{\text{bytes exchanged per step}}{\text{seconds per step}}, \qquad \text{placement: tight work on the fastest wire, loose work anywhere power exists}
$$

### Terms

- **scale-up network** — the links inside a rack. On a GB200 NVL72 every GPU reaches every other at 1.8 terabytes per second (TB/s) through NVLink, NVIDIA's chip-to-chip interconnect
- **scale-out network** — the links between racks across a campus, typically 400–800 gigabits per second per GPU (0.05–0.1 TB/s)
- **wide-area link** — fibre between campuses: far more total bandwidth than any single GPU's link, but shared by a whole site and with milliseconds of latency instead of microseconds
- **rollout** and **update** — the two halves of a reinforcement-learning step (step 2)

### If removed

- **Without the coupling split**, it looks as though every campus must be a single giant training cluster, and the buildout looks far more constrained than it is.
- **Without the reinforcement-learning case**, the shift of compute from pretraining to post-training seen in Part 1 looks like a shift between equally demanding workloads. In fact much of it moves to work that can be spread across sites.

### Example

The links differ by about 18 to 36 times between inside a rack and across a campus (1.8 TB/s against 0.05–0.1 TB/s per GPU), and by more again between campuses. Lab K's work sorts by how much coupling it needs, using Part 1's shares:

| Lab K's work | share of the bill | coupling it needs |
|---|---:|---|
| final pretraining run | 2.2% | one campus: 72,000 GPUs for 82.7 days |
| final reinforcement-learning run | 3.8% | updates tight, rollouts loose |
| experimentation | 44.0% | mostly small runs, each fitting in a few racks |
| serving | 50.0% | one rack per model replica; sited for power and users |

About 94% of Lab K's compute can be placed wherever power can be had. That is why the grid connection, not the size of any one campus, binds the buildout. Developers have also begun to split even pretraining runs across several sites. Google reported training a 2023 model across multiple datacenters.

---

## Step 9 — Time to power

> **Dated input:** queue times, equipment lead times

### Why

An airline can buy aircraft in months and an airport terminal can be put up in two years. Neither is any use until the runway is built and the slots are granted. Those depend on a regulator's study of the whole airspace, and on equipment with its own long queue. The project opens when the last of these arrives, not the first.

A datacenter runs on the same rule. Its opening date is set by the longest of several parallel paths:
- **The building** takes about two years.
- **Accelerators** arrive in months, once ordered.
- **The grid path** is serial and long:
  - First, the regional grid operator studies what the new load, and any new generation feeding it, would do to the network.
  - Second, an **interconnection agreement** is signed.
  - Third, substations and transmission lines are built.
  - Fourth, the site is energised.
- **The equipment queue** runs alongside the grid path, and some of its items gate it. Large power transformers and gas turbines each have multi-year order books.

Building faster does not help when the grid path is the long one. That is the sense in which grid interconnection binds the buildout in 2026.

### Operation

$$
T_{\text{online}} = \max\Big( T_{\text{building}},\ T_{\text{accelerators}},\ \underbrace{T_{\text{study}} + T_{\text{agreement}} + T_{\text{grid build}}}_{\text{the grid path, serial}} \Big)
$$

### Terms

- $T_{\text{online}}$ — time from the decision to build until the site runs at load
- $T_{\text{building}}$ — design and construction of the shell, power rooms and cooling plant
- $T_{\text{accelerators}}$ — order to delivery and installation of racks
- $T_{\text{study}} + T_{\text{agreement}}$ — the regional operator's studies and the signed **interconnection agreement**, the contract that grants the connection and assigns the cost of upgrades
- $T_{\text{grid build}}$ — building the substation and any transmission upgrades, gated by equipment such as **large power transformers**, which convert transmission voltage to distribution voltage
- **interconnection queue** — the ordered list of projects awaiting study. Generators and large loads have separate queues. A datacenter needs both a load connection and enough generation on the system to supply it
- **behind-the-meter generation** — a power plant built at or next to the site and selling directly to it, partly or wholly bypassing the grid connection
- **regional grid operators** named below: **PJM**, which runs the grid across 13 eastern and midwestern states, including Northern Virginia's datacenter cluster; and **ERCOT** (Electric Reliability Council of Texas), which runs most of Texas's

### If removed

- **Without the serial view**, the buildout looks limited by money or by chips, and the forecast is wrong in the direction of too fast.
- **Without the queue's composition**, a 474 GW queue reads as 474 GW of demand. In fact much of it is speculative and duplicate requests, filed in several places for the same project.

### Example

Campus C needs 149 MW. Its three paths, in a PJM-like region in 2026:

| path | duration | basis |
|---|---:|---|
| building | ~24 months | typical construction time |
| accelerators | ~6–12 months | order to installation `[ESTIMATE]` |
| grid: queue to interconnection agreement | 40 months | PJM average; ERCOT 20, national 25, against a federal target of 8–11 |
| grid: substation equipment | ~29 months (128 weeks) | average large-power-transformer delivery; larger generator units 144 weeks |

- **The binding path.** The grid path is the longest by more than a year on the queue alone. If the transformer is ordered only when the agreement is signed, the path runs to $40 + 29 = 69$ months, nearly six years.
- **The workaround.** Behind-the-meter gas generation sidesteps the queue, and it has its own queue: the largest turbine maker reported a backlog of 100 GW of gas turbines in early 2026. In June 2026 Chevron agreed to build a gas plant in West Texas selling all its output to a Microsoft datacenter for twenty years, using turbines it had ordered about two years before the deal was signed.
- **Texas shows the scale of the pressure.**
  - ERCOT's large-load queue held about 474 GW in June 2026, around 90% of it datacenters. That is 5.2 times the grid's all-time peak demand.
  - Of the 9,456 MW of large loads already approved to energise, the most that drew power in August 2026 was 4,316 MW, 46%.
  - ERCOT's own adjusted forecast of 2030 load is 138 GW, against the 208 GW that utilities' contracts imply.
  - Texas's governor imposed a moratorium on new datacenter grid connections in 2026 while proposals were audited.

*In the repo: `econ/hour.py::time_to_power` (build Stage 1).*

---

*Part 2 ends with Campus C sized and sited: 72,000 GPUs, 129.6 MW of IT load, 149 MW from the grid, liquid-cooled, and online when the grid says so, which in a crowded region is years after the building could be finished. Lab K needs ten of them. Part 3 asks who owns them.*

---

# Part 3 — Who owns what (steps 10–11)

Lab K rents every one of its GPU-hours. Someone else owns the land, the building, the power contracts and the racks. This part names the owners, and asks why the lab that most needs the compute is often the one that owns none of it.

```mermaid
graph LR
    INV[Investors and lenders] --> HS[Hyperscalers]
    INV --> NC[Neoclouds]
    INV --> SPV[Joint ventures and<br/>financing vehicles]
    SPV -->|lease buildings to| HS
    HS -->|rent hours to| LAB[Labs]
    NC -->|rent hours to| LAB
    HS -->|invest in| LAB
    NV[Chip vendors] -->|sell chips to| HS
    NV -->|sell chips to| NC
    NV -->|invest in| LAB
    NV -->|invest in| NC
```

## 10 — The owners

The compute behind frontier AI in 2026 is owned by four kinds of organisation, and the lines between them are blurred by deals that run in every direction.

| kind | who, in 2026 | what it owns | how it earns |
|---|---|---|---|
| **hyperscalers** | Amazon, Microsoft, Alphabet (Google), Meta, Oracle | land, buildings, power contracts, accelerators, increasingly their own chip designs (Google's tensor processing units, TPUs; Amazon's Trainium) | renting compute through their clouds; Meta builds for its own use only |
| **neoclouds** | CoreWeave, Nebius, Lambda, Nscale, Fluidstack, Crusoe and others | accelerators and sometimes buildings, often in leased datacenters | multi-year reserved contracts (commitments to pay for a fixed block of hours) with labs and hyperscalers, financed with debt backed by those contracts |
| **labs that own** | SpaceX's AI unit (formerly xAI), which owns the Colossus clusters; OpenAI through the Stargate joint venture with SoftBank, Oracle and MGX | some sites and clusters, usually through joint ventures | own use, and increasingly renting to other labs |
| **financing vehicles** | joint ventures and special-purpose vehicles (companies created to own one asset and borrow against it, step 26), such as Meta's Hyperion campus, 80% owned by funds of Blue Owl Capital | the building and power infrastructure | long leases to a creditworthy tenant |

The lines cross:
- **Owners rent to rivals.** SpaceX's AI unit trains its own models on Colossus and also rents capacity to Anthropic and to Google. Google's commitment runs to \$920 million a month from October 2026 to June 2029.
- **Hyperscalers are landlord, investor and competitor at once.** Amazon, Google and Microsoft have each invested heavily in Anthropic, sell it compute, and compete with it.
- **Labs make long commitments to rent.** Anthropic's prospectus lists its largest arrangements individually:
  - at least \$110 billion with Amazon, from May 2026 to April 2036;
  - at least \$44.9 billion with Microsoft, from November 2026 to May 2033;
  - \$125–150 billion of additional TPU compute between 2028 and 2031;
  - up to \$120.5 billion with SpaceX's AI unit through 2029, which either side can end on 90 days' notice after early 2027;
  - others with Nscale, Lambda, AMD and Broadcom.

  Some of the commitments to Google, Amazon and Microsoft must be paid whether or not the compute is used.

  Two readings of the totals circulate. One gives about \$417 billion of obligations to compute providers. Another gives \$542–567 billion of committed compute and infrastructure in total. They count different things, and either should be checked against the filing itself before it is quoted.

The table describes US-led supply. Chinese labs operate under export controls on the most capable chips, a constraint that belongs to M15 and whose effect on lab strategy belongs to M13.

---

## Step 11 — Why a lab rents

### Why

Most airlines lease a large part of their fleet rather than buying it. A lessor that owns thousands of aircraft can borrow more cheaply than any single airline. It can move aircraft between airlines as demand shifts, and it takes the risk of what an aircraft will be worth in ten years. The airline pays a margin for all of that and keeps its cash for running the airline.

A frontier lab's position is more extreme than any airline's:
- **Scale against the balance sheet.** Its compute needs dwarf its balance sheet. A year of Lab K's compute would cost far more to buy than to rent, and the capital would have to be found before the revenue it serves exists.
- **Speed.** Capacity that already exists, or is already being built by someone with a grid connection, can be had now. A site the lab starts itself is years away (step 9).
- **Obsolescence risk.** A new accelerator generation arrives every year or two, and renting leaves the risk of owning old hardware with someone else.

What the lab gives up is the owner's margin, and control over when and where capacity arrives.

The simpler view, that a company with the largest need should own the asset, ignores the cost of capital. Who can borrow most cheaply against a building and a rack is a different question from who needs the hours most. Step 22 prices the difference once the cost of an hour has been built.

### Operation

$$
\text{rent if} \quad p_{\text{rent}} \;<\; c_{\text{own}}(r_{\text{lab}}) + \text{value of flexibility and speed}
$$

### Terms

- $p_{\text{rent}}$ — the price per GPU-hour on offer from an owner
- $c_{\text{own}}(r_{\text{lab}})$ — what an hour would cost the lab to supply itself, with its capital raised at the lab's own cost of capital $r_{\text{lab}}$; Part 4A builds this function
- **cost of capital** — the annual return that lenders and investors demand for funding an asset, a percentage. It is lower for a borrower with steady revenue and large assets than for a fast-growing, loss-making one
- **value of flexibility and speed** — what it is worth to have hours now instead of in three years, and to be able to stop paying for them when a newer generation arrives. No formula prices it; it is a judgment

### If removed

- **Without this step**, the reliance of labs on their competitors for compute looks like a strategic error. In fact it is the outcome of a cost-of-capital comparison and a race against time.
- **Without the commitment side**, renting looks like a flexible expense. The large commitments are long and often non-cancelable, so for accounting purposes they behave much like debt (step 26).

### Example

Lab K's \$19.6 billion compute bill is already about half of its \$40 billion revenue. Buying its ten campuses would mean paying for years of hours in advance, at a cost of capital set by a loss-making company in a fast-moving market.

The real case shows how one lab resolved it. Anthropic's revenue in the first half of 2026 was \$16.3 billion. Its reported commitments are 25 to 35 times that, depending on which total is used. Nearly all are rental contracts with hyperscalers and neoclouds, some cancelable and some not. The money for the buildings and chips behind those contracts is raised by the owners, against the lab's promise to pay.

Part 4A now builds the cost of one of those hours, which is the number that tells whether the rent is fair.

---

*Part 3 ends with Lab K as a tenant: ten campuses' worth of hours, every one of them owned by someone with a cheaper cost of capital and a grid connection. Part 4A prices one of those hours from the purchase order up.*

---

# Part 4A — The cost of one accelerator-hour (steps 12–23)

This part is the walk. It prices one GPU-hour on Campus C, one component per step, from the purchase order for the rack to the line on an invoice. Each step adds a line to one running total. At the end the total is checked against two independent estimates, set against the prices actually charged in the market, and turned into a price per million tokens.

```mermaid
flowchart TD
    IT[12 · IT equipment<br/>per GPU] --> DEP[14–15 · Spread over<br/>its useful life]
    FAC[13 · Building and power<br/>plant per GPU] --> DEP
    DEP --> FIN[16 · Add the cost<br/>of the money]
    FIN --> CAL[Capital cost per<br/>calendar hour]
    PWR[17 · Electricity] --> RUN[Running cost<br/>per hour]
    PUE[18 · Cooling and<br/>conversion overhead] --> RUN
    OPX[19 · Staff, repairs,<br/>insurance, tax] --> RUN
    CAL --> U[20 · Divide by the<br/>share of hours sold]
    RUN --> U
    U --> TOT[21 · Cost per<br/>sold GPU-hour]
    TOT --> MKT[22 · Against<br/>market prices]
    TOT --> TOK[23 · Per million tokens]
```

## Step 12 — IT capital per GPU

> **Dated input:** rack price

### Why

An airline's cost per block hour starts with the price of the aircraft. Nothing else in the calculation is as large.

For an accelerator-hour the equivalent is the **IT equipment**: the rack with its GPUs, processors, memory, internal network switches and power shelves, plus its share of the campus network that ties the racks together. It is bought once, before the first hour is sold.

The simpler price to use is the GPU chip alone. That leaves out most of the rack. The processors, the high-speed switches, the memory, the cooling plates and the power supplies are bought with the chips and are no use without them, so the unit of purchase is the rack.

### Operation

$$
K_{\text{IT}} = \frac{\text{rack price}}{g}
$$

### Terms

- $K_{\text{IT}}$ — IT capital per GPU, in dollars: the GPU's share of everything bought with the rack
- **rack price** — the all-in price of one GB200 NVL72 rack as a large buyer pays it: compute trays, network switches inside the rack, power shelves and cooling plates, plus a share of the campus network and storage. NVIDIA publishes no list price; the figures that exist are analyst estimates
- $g$ — GPUs per rack, 72
- **IT equipment** — the computing hardware, as opposed to the building and power plant around it (step 13)

### If removed

- **Without the purchase price**, there is nothing to depreciate and nothing to finance. Steps 14–16, which turn out to be nearly nine-tenths of the hour's cost, have no input.
- **Using the chip price alone** understates the hour's cost, because the rest of the rack is bought with the chips and is no use without them.

### Example

Campus C's racks are taken at \$3.5 million each, all-in `[ESTIMATE]`. Analyst estimates run from about \$3.1 million at hyperscaler volume to \$3.9 million including networking and storage.

$$
K_{\text{IT}} = \frac{\$3{,}500{,}000}{72} = \$48{,}611.11 \text{ per GPU}
$$

The range is \$43,055.56 to \$54,166.67 per GPU. For the whole campus, $1{,}000 \times \$3.5\text{M} = \$3.5$ billion of IT equipment.

*In the repo: `econ/hour.py::it_capital_per_gpu` (build Stage 1).*

---

## Step 13 — Facility capital per GPU

> **Dated input:** construction cost per megawatt

### Why

The aircraft needs an airport. Its runways, fuel farm and hangars are built once, last far longer than any aircraft, and are shared by every aircraft that uses them.

For an accelerator, the facility is the building and, far more expensively, the plant inside it that steps 6–7 described:
- the substation and switchgear;
- the uninterruptible supplies and backup generators;
- the chillers, coolant distribution units and heat rejection;
- the land.

Facility costs are quoted per megawatt of IT load, because power is what the plant is sized for (step 6). So each GPU's share is its power draw times the cost per megawatt.

The simpler measure, cost per square metre, belongs to an earlier kind of datacenter. A 130 kW rack occupies the same floor as a 10 kW one and needs thirteen times the plant.

### Operation

$$
K_{\text{fac}} = \kappa_{\text{fac}} \times w
$$

### Terms

- $K_{\text{fac}}$ — facility capital per GPU, in dollars
- $\kappa_{\text{fac}}$ — facility construction cost per kilowatt of IT load. Quoted as dollars per megawatt of IT load, it includes the shell, electrical plant, mechanical (cooling) plant and land, but not the IT equipment
- $w$ — the GPU's power draw including its rack share, 1.8 kW (step 6)

### If removed

- **Without the facility**, the capital spent per GPU is understated by a third, and the cost of a sold hour by about a sixth.
- **The facility's different life is lost.** Its cost is spread over ten to twenty-five years, not five, so losing it also loses the second depreciation schedule of step 14.

### Example

Campus C's facility is taken at \$13 million per megawatt of IT load `[ESTIMATE]`. Benchmarks for liquid-cooled AI builds run from about \$11 million to \$20 million per megawatt.

$$
K_{\text{fac}} = \$13{,}000 \text{ per kW} \times 1.8 \text{ kW} = \$23{,}400 \text{ per GPU}
$$

The range is \$19,800 to \$36,000 per GPU. For the campus, $\$13\text{M} \times 129.6 = \$1.685$ billion.

Campus C's total capital is therefore:

$$
1{,}000 \times \$3.5\text{M} + 129.6 \times \$13\text{M} = \$3.500\text{B} + \$1.685\text{B} = \$5.185\text{B}
$$

That is \$72,011.11 per GPU, of which two-thirds is IT equipment. At this rate a gigawatt of IT load costs about \$40 billion, close to Epoch AI's \$38 billion per gigawatt for a model facility of the same hardware.

*In the repo: `econ/hour.py::facility_capital_per_gpu` (build Stage 1).*

---

## Step 14 — The depreciation schedule

> **Books ≠ economics**

### Why

An airline that pays for an aircraft in one year does not report a giant loss that year and huge profits for the next twenty. Its accounts spread the price over the aircraft's expected service life, a fixed slice each year. That slice is depreciation. It is how the cost of a long-lived asset gets into the cost of each block hour.

Datacenter owners do the same, with two schedules:
- a short one for IT equipment;
- a long one for buildings and plant.

The usual method is **straight-line**: equal slices every year. All of the largest US owners depreciate their servers this way.

The simpler treatment, expensing the purchase in the year it is paid, is how cash moves, and it matters for financing (step 26). But it says nothing about the cost of an hour sold in year three, which is what pricing needs.

### Operation

$$
D_{\text{IT}} = \frac{K_{\text{IT}}}{L_{\text{IT}}}, \qquad D_{\text{fac}} = \frac{K_{\text{fac}}}{L_{\text{fac}}}, \qquad c_{\text{book, cap}} = \frac{D_{\text{IT}} + D_{\text{fac}}}{8{,}760}
$$

### Terms

- $D_{\text{IT}}, D_{\text{fac}}$ — annual depreciation of IT equipment and of the facility, in dollars per GPU per year
- $L_{\text{IT}}, L_{\text{fac}}$ — **useful lives** in years: how long the accounts assume each asset stays in service. It is an estimate the company chooses, applied going forward, and disclosed in its annual filing
- $8{,}760$ — hours in a year
- $c_{\text{book, cap}}$ — capital cost per calendar hour as the accounts record it: the **book** cost
- **straight-line** — the same charge every year until the asset is fully written off

### If removed

- **Without depreciation**, the cost of an hour is either the whole purchase price, in the first year, or nothing, ever after.
- **Without two schedules**, either the building is written off in five years, which overstates the cost, or the chips over fourteen, which understates it badly.

### Example

Campus C's GPU uses Epoch AI's lives: five years for IT and fourteen for the facility.

$$
D_{\text{IT}} = \frac{48{,}611.11}{5} = \$9{,}722.22 \text{ per year}, \qquad D_{\text{fac}} = \frac{23{,}400}{14} = \$1{,}671.43 \text{ per year}
$$

$$
c_{\text{book, cap}} = \frac{9{,}722.22 + 1{,}671.43}{8{,}760} = \frac{11{,}393.65}{8{,}760} = \$1.3006 \text{ per calendar hour}
$$

Of that, \$1.1098 is the IT equipment and \$0.1908 the facility.

The lives the largest owners actually use for servers, from their filings:
- Alphabet and Oracle: about six years.
- Microsoft: two to six.
- Meta: 5.5 for most servers, lengthened from five in January 2025.
- Amazon: five for a subset of its servers, shortened from six in January 2025 because of the pace of AI hardware.

Buildings are written off over much longer periods. Microsoft extended its datacenter buildings from fifteen to twenty-five years from its 2027 fiscal year.

*In the repo: `econ/hour.py::straight_line` (build Stage 1).*

---

## Step 15 — Economic life against accounting life

> **Books ≠ economics** · **Dated input:** rental price history

### Why

An aircraft is written down over twenty-odd years, but its career has stages:
- It flies long-haul while it is the best aircraft for the job.
- It moves to regional routes when newer, more efficient aircraft take over.
- It ends up flying cargo.
- It is retired when it can no longer earn more than its fuel and maintenance.

How fast it moves through those stages depends on how much better the new aircraft are, not on whether the old one still flies.

Accelerators have the same career, compressed:
- A new generation trains frontier models.
- The previous generation moves to serving.
- The one before that does batch work and small models.

A GPU's **economic life** is how long it earns more than it costs to run. It ends when the price an hour can command falls to the cost of the electricity and upkeep. Two things decide it:
- **Physical life.** GPUs do wear and fail, but most last longer than any depreciation schedule assumes.
- **Obsolescence.** Each new generation does more work per dollar and per watt. That pulls down the rent an old chip can charge for the same work.

The accounting life of step 14 is a guess at the economic life. The dispute over whether that guess is honest is where the argument about whether the buildout is a bubble mostly lives (step 25).

The simpler view, that a chip lasts as long as it physically works, ignores obsolescence. An accelerator that still runs but whose hours sell for less than its electricity is economically dead.

### Operation

$$
\text{economic life} = \min\Big(\text{physical life},\ \text{the year in which } p_{\text{rent}}(t) \text{ falls to } c_{\text{run}}\Big), \qquad c_{\text{run}} = \text{energy} + \text{other operating cost per hour}
$$

$$
c_{\text{book, IT}}(L_{\text{IT}}) = \frac{K_{\text{IT}}}{L_{\text{IT}} \times 8{,}760}
$$

### Terms

- **economic life** — years an asset earns more than its running cost; the life an honest depreciation schedule would use
- **physical life** — years until the hardware fails beyond repair
- $p_{\text{rent}}(t)$ — the hourly price the asset can command in year $t$ of its life
- $c_{\text{run}}$ — cash cost of running it for an hour: electricity with its cooling overhead (steps 17–18) and other operating costs (step 19)
- **obsolescence** — loss of value because better equipment exists, not because the asset broke
- **cascade** — moving older accelerators to less demanding work: training, then serving, then batch jobs

### If removed

- **Without the distinction**, the useful-life dispute looks like an argument about how long chips survive. It is actually an argument about how fast rents fall.
- **Without the sweep below**, the size of the stake is invisible. The assumed life moves the hour's capital cost by a factor of more than two.

### Example

The IT share of Campus C's book cost at five different useful lives, with the facility fixed at \$0.1908:

| IT life (years) | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|
| IT depreciation per calendar hour | \$1.8497 | \$1.3873 | \$1.1098 | \$0.9249 | \$0.7927 |
| with facility | \$2.0405 | \$1.5781 | \$1.3006 | \$1.1157 | \$0.9835 |
| Campus C's annual IT charge | \$1.167B | \$0.875B | \$0.700B | \$0.583B | \$0.500B |

The running cost is far below any of these. Electricity with overhead (step 18) and upkeep (step 19) come to $0.1803 + 0.0616 = \$0.2419$ an hour. A GB200 stays worth switching on for as long as its hour sells for more than about \$0.24. That is why the bullish case says the chips will earn for many years.

The bearish case points at the rental record:
- An A100 rented for \$4.10 an hour when it launched on Amazon Web Services (AWS) in 2020.
- H100 one-year contract prices fell to about \$1.70 an hour by October 2025.
- They then rose almost 40%, to about \$2.35 by March 2026, as capacity tightened.

Rents can fall fast and also recover. Neither side can yet point to a completed life cycle of a 2025-generation accelerator, because none has had one.

*In the repo: `econ/hour.py::life_sweep` (build Stage 1).*

---

## Step 16 — Financing: the cost of the money

> **Books ≠ economics** · **Dated input:** costs of capital

### Why

An aircraft bought with borrowed money costs its price plus the interest. One bought with the airline's own cash costs the return that cash could have earned elsewhere. Either way the money has a price, and a lessor quoting a lease rate charges for it.

Straight-line depreciation (step 14) recovers the purchase price and nothing more. It treats the money as free. For an asset that is paid for up front and earns back over years, that is a large omission. An owner that recovered only depreciation would have nothing left to pay its lenders or its shareholders.

The standard fix spreads the purchase price as a series of equal annual payments that also pay the cost of the money. It is the same calculation as a mortgage payment.

### Operation

$$
K = A \sum_{t=1}^{L} \frac{1}{(1+r)^{t}} = A\,\frac{1 - (1+r)^{-L}}{r} \quad\Longrightarrow\quad A = K \cdot \mathrm{CRF}(r, L), \qquad \mathrm{CRF}(r, L) = \frac{r}{1 - (1+r)^{-L}}
$$

$$
c_{\text{econ, cap}} = \frac{K_{\text{IT}} \cdot \mathrm{CRF}(r, L_{\text{IT}}) + K_{\text{fac}} \cdot \mathrm{CRF}(r, L_{\text{fac}})}{8{,}760}
$$

### Terms

- $K$ — the capital spent up front: $K_{\text{IT}}$ or $K_{\text{fac}}$
- $A$ — the equal annual payment that repays $K$ and pays the cost of money over $L$ years
- $r$ — the **cost of capital**: the annual return lenders and shareholders require, blended across debt and equity. It is often called the weighted average cost of capital (WACC)
- $\frac{1}{(1+r)^t}$ — the discount factor: what a dollar received in year $t$ is worth today at rate $r$
- $\mathrm{CRF}(r, L)$ — the **capital recovery factor**: the fraction of the purchase price to charge each year. At $r = 0$ it is $1/L$, straight-line depreciation
- $c_{\text{econ, cap}}$ — capital cost per calendar hour including the cost of money: the **economic** capital cost
- **books ≠ economics** — in a company's accounts, interest appears below operating profit and the return to shareholders appears nowhere. Gross margins computed from depreciation alone leave out the cost of money entirely

### If removed

- **Without financing**, the hour's capital cost is understated by about a third at a hyperscaler's cost of capital, and by more for a riskier owner.
- **The difference between owners disappears.** Two owners with the same hardware and different costs of capital have different costs per hour, and that difference is the whole case for who should own what (step 22).

### Example

Campus C's GPU, financed at a hyperscaler's cost of capital, $r = 8\%$ `[ESTIMATE]`:

$$
\mathrm{CRF}(0.08, 5) = \frac{0.08}{1 - 1.08^{-5}} = \frac{0.08}{1 - 0.68058} = 0.25046, \qquad \mathrm{CRF}(0.08, 14) = 0.12130
$$

$$
A_{\text{IT}} = 48{,}611.11 \times 0.25046 = \$12{,}174.97, \qquad A_{\text{fac}} = 23{,}400 \times 0.12130 = \$2{,}838.35
$$

$$
c_{\text{econ, cap}} = \frac{12{,}174.97 + 2{,}838.35}{8{,}760} = \$1.7138 \text{ per calendar hour}
$$

Against the book cost of \$1.3006, financing adds \$0.4132 an hour, 31.8%. The facility's share rises most, because a long life means more years of interest: its annual charge is 70% above straight-line, against 25% for the IT equipment.

The owner's cost of capital matters:

| owner, cost of capital | 7% | 8% (hyperscaler) | 13% (neocloud) | 15% (loss-making lab) |
|---|---:|---:|---:|---:|
| capital cost per calendar hour | \$1.6588 | \$1.7138 | \$2.0016 | \$2.1221 |

All four rates are `[ESTIMATE]`. The 7% column matches the yields above 7% that investors demanded on a 2026 datacenter bond issued through a financing vehicle backed by Meta.

*In the repo: `econ/hour.py::capital_recovery_factor`, `financed_capital_per_hour` (build Stage 1); the table, `econ/sensitivity.py::rate_sweep` (Stage 2).*

---

## Step 17 — Power

> **Dated input:** electricity price

### Why

Fuel is the cost everyone notices first in an airline's accounts. It is large, volatile and visible. For a block hour of a datacenter, the equivalent is electricity, and it is much smaller than its reputation.

The GPU draws about 1.8 kW when it is working (step 6), and the owner pays the local tariff for every kilowatt-hour.

The simpler estimate, that power is the main cost of AI, comes from looking at the facility from the grid's side, where it is a vast load. From the side of the cost per hour it is under a tenth, because the chips are so expensive relative to the electricity they use.

### Operation

$$
c_{\text{IT energy}} = w \times \pi_{\text{elec}}
$$

### Terms

- $c_{\text{IT energy}}$ — cost of the electricity the IT equipment uses in one busy hour, in dollars
- $w$ — power drawn while working, in kW (1.8)
- $\pi_{\text{elec}}$ — electricity price, in dollars per kilowatt-hour (kWh). Large sites buy through long-term **power purchase agreements** or industrial tariffs. Prices vary by region from about \$0.04 to over \$0.15
- **kilowatt-hour** — one kilowatt drawn for one hour, the unit electricity is sold in

### If removed

- **Without power**, the running cost that sets the floor of economic life (step 15) is missing.
- **The siting decision loses its price signal.** Cheap power is one reason the buildout moves to places like Texas, though step 9 showed that availability matters more than price.

### Example

Each of Campus C's GPUs draws 1.8 kW while working (step 6). At the US average industrial retail price of \$0.0871 per kWh in May 2026:

$$
c_{\text{IT energy}} = 1.8 \text{ kW} \times \$0.0871 = \$0.15678 \text{ per busy hour}
$$

Across a price range of \$0.05–0.15 per kWh, this line runs from \$0.090 to \$0.270.

*In the repo: `econ/hour.py::power_cost_per_hour` (build Stage 1).*

---

## Step 18 — Cooling and conversion overhead

> **Dated input:** PUE

### Why

Ground operations burn fuel that moves no passenger. Their cost is a fraction on top of the flying fuel, and an efficient airport keeps the fraction small.

A datacenter's overhead is the same kind of cost:
- cooling plant;
- power-conversion losses;
- lighting and offices.

PUE (step 6) states it as a ratio, and multiplying the IT energy by PUE gives the energy the owner actually pays for. The capital cost of the cooling plant is already in the facility (step 13); this step adds only its running cost.

The simpler accounting, pricing only the energy the chips use, misses 13% of the bill at Campus C's efficiency and a third at the industry average.

### Operation

$$
c_{\text{energy}} = \mathrm{PUE} \times c_{\text{IT energy}}
$$

### Terms

- $c_{\text{energy}}$ — total energy cost of one busy hour, cooling and conversion included
- $\mathrm{PUE}$ — power usage effectiveness (step 6); 1.15 for Campus C

### If removed

- **Without the overhead**, energy is understated by $(\mathrm{PUE}-1)/\mathrm{PUE}$ of the total.
- **Liquid cooling's operating case disappears.** The saving from it shows up nowhere.

### Example

$$
c_{\text{energy}} = 1.15 \times \$0.15678 = \$0.18030 \text{ per busy hour}
$$

The overhead is \$0.02352. At the industry-average PUE of 1.54, the same hour's energy would cost \$0.24144, \$0.06114 more.

*In the repo: `econ/hour.py::energy_cost_per_hour` (build Stage 1).*

---

## Step 19 — Other operating costs

> **Dated input** · **Reconstructed**

### Why

An airline pays crews, maintenance, insurance and airport fees whether or not a given flight is full. A datacenter has the equivalent:
- staff on site around the clock;
- replacement parts for failed components;
- maintenance contracts on the electrical and cooling plant;
- insurance;
- property tax;
- software licences.

These costs scale with the size of the site, not with how busy it is.

Leaving them out is the simpler design, and it makes the hour look a few percent cheaper than it is. It also hides the cost of failures, which at this scale are continuous. M3's account of a 16,000-GPU run recorded hundreds of interruptions.

### Operation

$$
c_{\text{other}} = \frac{\omega \times w}{8{,}760}
$$

### Terms

- $c_{\text{other}}$ — other operating cost per calendar hour, per GPU
- $\omega$ — other operating cost per kilowatt of IT load per year, in dollars
- these costs are paid every hour of the year, busy or idle

### If removed

The hour is understated by about 3%. This is the smallest line in the model, and the least certain in relative terms.

### Example

Epoch AI's model facility has about \$0.9 billion of annual operating cost per gigawatt, of which \$0.6 billion is energy. The remaining \$0.3 billion per gigawatt is \$300 per kilowatt per year `[ESTIMATE]`.

$$
c_{\text{other}} = \frac{\$300 \times 1.8}{8{,}760} = \frac{\$540}{8{,}760} = \$0.06164 \text{ per calendar hour}
$$

*In the repo: `econ/hour.py::other_opex_per_hour` (build Stage 1).*

---

## Step 20 — Utilisation

### Why

An aircraft on the ground still costs its lease, its insurance and its depreciation. An airline's cost per block hour is therefore set less by the price of its aircraft than by how many hours a day each one flies.

A GPU is the same. Its capital cost and its other operating costs accrue every calendar hour. Its energy cost mostly does not: an idle GPU draws a fraction of its working power. So the owner's cost per **sold** hour is the calendar-hour cost divided by the share of hours sold, with only the energy treated differently.

The simpler model, dividing every cost by utilisation, overstates the idle hours' energy. Ignoring utilisation altogether, the more common error, prices an hour as if every hour were sold.

### Operation

$$
c_{\text{sold}} = \frac{c_{\text{cap}} + c_{\text{other}}}{u} + c_{\text{energy}} + \phi\, c_{\text{energy}} \frac{1 - u}{u}
$$

### Terms

- $c_{\text{sold}}$ — the owner's cost per sold GPU-hour
- $u$ — the owner's **utilisation**: the fraction of the year's hours that are sold. This is the owner's side. M5's utilisation, the fraction of paid hours a renter actually uses, is a separate number on the renter's side (step 23)
- $c_{\text{cap}}$ — capital cost per calendar hour: book (step 14) or economic (step 16)
- $c_{\text{energy}}$ — energy cost of a busy hour (step 18)
- $\phi$ — idle draw as a fraction of working draw, 0.30 `[ESTIMATE]`
- $\frac{1-u}{u}$ — idle hours per sold hour

### If removed

- **Without utilisation**, the owner's cost is understated by the factor $1/u$ on nine-tenths of it.
- **Two business models become indistinguishable.** A multi-year contract that pays for every hour, $u = 1$ for the owner, looks the same as on-demand rental that sells some hours and not others.

### Example

Campus C at $u = 0.8$, economic capital cost at 8%:

$$
c_{\text{sold}} = \frac{1.7138 + 0.0616}{0.8} + 0.1803 + 0.30 \times 0.1803 \times \frac{0.2}{0.8} = 2.2194 + 0.1803 + 0.0135 = \$2.4132
$$

The same with book capital cost (\$1.3006): \$1.8967.

| utilisation $u$ | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 | 0.95 | 1.0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| economic cost per sold hour | \$4.7002 | \$3.7854 | \$3.1755 | \$2.7399 | \$2.4132 | \$2.1591 | \$2.0521 | \$1.9558 |
| book cost per sold hour | \$3.6672 | \$2.9590 | \$2.4868 | \$2.1496 | \$1.8967 | \$1.7000 | \$1.6171 | \$1.5426 |

Halving utilisation from 0.8 to 0.4 nearly doubles the cost of a sold hour.

*In the repo: `econ/hour.py::cost_per_sold_hour` (build Stage 1); the table, `econ/sensitivity.py::utilisation_sweep` (Stage 2).*

---

## Step 21 — The assembled hour, its sensitivities and two cross-checks

> **Reconstructed**

### Why

An airline's cost per block hour is a stack of lines. The stack shows which lines matter. A fuel-price move that dominates the headlines may move the total less than one more hour of daily utilisation.

The same is true here. Once the hour is assembled, two questions remain:
- **Which inputs move the total most?** Those are the ones whose disputes matter.
- **Does the total agree with estimates built independently?**

The simpler presentation, a single number for the cost of an hour, invites a false precision that the inputs cannot support.

### Operation

$$
c_{\text{sold}} = \underbrace{\frac{c^{\text{IT}}_{\text{cap}}}{u}}_{\text{IT capital}} + \underbrace{\frac{c^{\text{fac}}_{\text{cap}}}{u}}_{\text{facility}} + \underbrace{\frac{c_{\text{other}}}{u}}_{\text{other}} + \underbrace{c_{\text{energy}}\Big(1 + \phi\frac{1-u}{u}\Big)}_{\text{energy}}
$$

Sensitivity: move one input to the low and high ends of its range, hold every other input at base, and record $c_{\text{sold}}$ at each end. The difference is the input's **swing**, and ranking inputs by swing gives a **tornado** table, the name coming from its shape when drawn as bars.

### Terms

- the four underbraced lines — the hour's cost split by where it comes from
- **swing** — the change in the total when one input moves across its range
- **cross-check** — an estimate of the same quantity built by someone else from different inputs

### If removed

- **Without the breakdown**, the claim that capital is nearly nine-tenths of the hour cannot be checked.
- **Without the ranking**, attention goes to the visible inputs, electricity and cooling, which move the total least.
- **Without the cross-checks**, a single model's arithmetic stands unverified.

### Example

Campus C's sold hour, economic, at 8% and $u = 0.8$:

| line | per sold hour | share |
|---|---:|---:|
| IT capital: $1.3898 / 0.8$ | \$1.7373 | 72.0% |
| facility capital: $0.3240 / 0.8$ | \$0.4050 | 16.8% |
| other operating: $0.0616 / 0.8$ | \$0.0771 | 3.2% |
| energy, busy: | \$0.1803 | 7.5% |
| energy, idle share: $0.30 \times 0.1803 \times 0.25$ | \$0.0135 | 0.6% |
| **total** | **\$2.4132** | **100%** |

Capital is 88.8% of the hour and energy 8.0%.

The tornado, each input moved across its range with the others at base:

| input | range | cost at the cheap end | at the dear end | swing |
|---|---|---:|---:|---:|
| IT useful life | 7 → 3 years | \$2.0082 | \$3.3675 | \$1.3593 |
| utilisation | 0.95 → 0.60 | \$2.0521 | \$3.1755 | \$1.1234 |
| cost of capital | 7% → 13% | \$2.3444 | \$2.7728 | \$0.4284 |
| rack price | \$3.1M → \$3.9M | \$2.2146 | \$2.6117 | \$0.3971 |
| facility cost | \$11M → \$20M per MW | \$2.3509 | \$2.6313 | \$0.2804 |
| electricity price | \$0.05 → \$0.15 per kWh | \$2.3306 | \$2.5532 | \$0.2225 |
| facility life | 25 → 14 years | \$2.3210 | \$2.4132 | \$0.0922 |
| PUE | 1.10 → 1.54 | \$2.4048 | \$2.4789 | \$0.0742 |
| other operating cost | \$200 → \$400 per kW-year | \$2.3875 | \$2.4389 | \$0.0514 |

The two inputs that matter most are both about time: how long the chip earns, and how much of that time is sold. Electricity and cooling are near the bottom.

**Cross-check 1, Epoch AI.**
- **Epoch's figure.** \$8.5 million per megawatt of IT load per year for a GB200 facility, straight-line, without financing.
- **This model on the same basis.** Book capital $11{,}393.65 \times 555.56 = \$6.33$M per megawatt, plus energy at full draw \$0.88M, plus other operating costs \$0.30M, gives **\$7.51 million**, 12% lower.
- **The likely differences.** Epoch prices networking separately, on a shorter life, and its facility cost differs from the \$13M per megawatt used here.

**Cross-check 2, SemiAnalysis.** Its cost-of-ownership model rates a GB200 hour at about \$1.86 for a hyperscaler, \$2.26 for a neocloud and \$2.60 at the retail tier. This model at a hyperscaler's 8% with every hour sold gives \$1.9558, 5% above the first figure.

*In the repo: `econ/hour.py::breakdown`, `per_mw_year`; `econ/sensitivity.py::tornado` (build Stages 1–2).*

---

## Step 22 — Against the market: what the rent pays for

> **Dated input:** rental prices

### Why

A lessor's lease rate for an aircraft is its cost per hour plus three things:
- a margin;
- a premium for the risk that the aircraft is worth less at the end of the lease than hoped;
- whatever scarcity allows when airlines are short of aircraft.

Comparing the lease rate with the cost of owning tells an airline whether to buy or lease. It also reveals what the lessor believes about the aircraft's economic life.

Rental prices for GPU-hours can be read the same way. A multi-year reserved contract pays for every hour, so the owner's utilisation is one and the owner carries no idle risk. On-demand rental sells only some hours, and its price must also cover the idle ones. The gap between a price and the owner's cost is the owner's margin, and solving for the life that makes the gap zero gives the economic life the price implies.

The simpler comparison, a list price against a single cost figure, mixes contract and on-demand prices that differ by three times or more.

### Operation

$$
\text{margin} = p_{\text{rent}} - c_{\text{sold}}(r_{\text{owner}}, u_{\text{owner}}, L_{\text{IT}}), \qquad L^{*}: \; c_{\text{sold}}(r_{\text{owner}}, u_{\text{owner}}, L^{*}) = p_{\text{rent}}
$$

Rent-versus-own, for the renter:

$$
\text{own if } c_{\text{sold}}(r_{\text{lab}}, u_{\text{lab}}, L_{\text{IT}}) < p_{\text{rent}}
$$

### Terms

- $p_{\text{rent}}$ — a price per GPU-hour actually charged
- **reserved contract** — a commitment to pay for a fixed block of hours over a term of one to several years, used or not
- **on-demand** — hourly rental with no commitment, at list price
- $r_{\text{owner}}, u_{\text{owner}}$ — the owner's cost of capital and utilisation
- $L^{*}$ — the **implied economic life**: the IT life at which the price exactly covers the owner's economic cost
- $r_{\text{lab}}, u_{\text{lab}}$ — the renter's own cost of capital, and the share of owned hours it could keep busy

### If removed

- **Without the comparison**, a market price is uninterpretable. It is either far above cost, which looks like profiteering, or far below it, which looks like a bubble, depending on which price is picked.
- **Without the implied life**, the most informative fact in a long contract's price is missed: what the people risking money believe about how long the hardware earns.

### Example

The prices on offer in late 2026 for the same GB200 hour:

| price | basis |
|---|---|
| \$3.00 | Lab K's multi-year contract `[ESTIMATE]`; reported three-year contracts on the same generation are near \$3.09 |
| \$5.89 – \$9.99 | one provider's lowest and list on-demand rates |
| \$8.00 | another provider's starting on-demand rate |
| \$10.50 | CoreWeave's on-demand list rate |
| \$10.582 | AWS's rate for reserved blocks of 36 or 72 GPUs |

The owner's economic cost under Lab K's contract, with every hour paid for ($u = 1$, five-year life):

| owner | cost per hour | margin at \$3.00 | margin share |
|---|---:|---:|---:|
| hyperscaler, 8% | \$1.9558 | \$1.0442 | 34.8% |
| neocloud, 13% | \$2.2435 | \$0.7565 | 25.2% |

**The implied life.** Solving for the IT life at which \$3.00 exactly covers a neocloud's cost at 13% gives $L^{*} = 3.02$ years. At a hyperscaler's 8%, $L^{*} = 2.62$ years. An owner that signs at \$3.00 is paid back in about three years, whatever its accounts later assume. The contract price therefore embeds an economic life well short of the five to six years in the filings. Either the owners expect to keep earning after year three, or they are pricing in obsolescence that their depreciation schedules do not show.

**On-demand.** A neocloud selling on-demand at $u = 0.6$ has an economic cost of \$3.6550 an hour. Against a \$10.50 list price the margin is \$6.84. Little volume clears at list. The price is set by what remains after contract customers are served, in a market where one large neocloud described itself as largely sold out for 2026.

**Rent or own, for Lab K.**
- **If it could own and keep every hour busy.** At its own cost of capital of 15% `[ESTIMATE]`, a five-year life costs \$2.3640 an hour, \$0.64 below its rent.
- **If the true life is three years.** The same calculation gives \$3.1390, above its rent.

Renting at \$3.00 is therefore Lab K buying insurance against a short economic life, along with speed and freedom from building. Whether the insurance is cheap depends on the one input nobody can yet measure.

*In the repo: `econ/market.py::margin`, `implied_life`, `rent_or_own` (build Stage 3).*

---

## Step 23 — From an hour to a million tokens

> **Dated input**

### Why

An airline's cost per block hour becomes a cost per seat-mile by dividing by the seats it fills and the miles it flies in that hour. Ticket prices are compared with that, not with the cost of an hour.

A GPU-hour becomes a cost per token the same way: divide by the tokens served in it, which depends on the model's throughput and on how fully the renter keeps its rented hours busy. Step 4 used this division with Lab K's \$3.00 rent. Here it closes the chain from the rack's purchase price to the price per million tokens a customer sees.

> **Refresher — from M5 (step 36), with step 4 above.** The division is M5's, and so are its lessons. Utilisation and batch decisions move the cost of a token more than the hardware's peak does. A published application programming interface (API) price is the same division made with the provider's own hardware, utilisation, batch sizes and margin.

### Operation

$$
c_{\text{Mtok}} = \frac{c_{\text{hour}} / 3{,}600}{u_{\text{lab}} \times r_{\text{tok}}} \times 10^{6}
$$

### Terms

- $c_{\text{Mtok}}$ — cost per million output-equivalent tokens (step 4)
- $c_{\text{hour}}$ — the price or cost of the GPU-hour: the owner's cost (step 21), Lab K's rent, or an on-demand price (step 22)
- $u_{\text{lab}}$ — the share of the renter's paid hours that serve traffic, 0.6 for Lab K's serving fleet (step 4); M5's utilisation
- $r_{\text{tok}}$ — output tokens per second per GPU at the serving operating point, 1,200 for Lab K's flagship (step 4)

### If removed

Without the conversion, the cost of compute and the price of tokens are in different units, and a lab's margin (Part 5) cannot be read from either.

### Example

Lab K's flagship at $u_{\text{lab}} = 0.6$, $r_{\text{tok}} = 1{,}200$:

| GPU-hour at | cost per million output-equivalent tokens |
|---|---:|
| a hyperscaler's own economic cost, every hour sold: \$1.9558 | \$0.7545 |
| Lab K's contract rent: \$3.00 | \$1.1574 |
| an on-demand list price: \$10.50 | \$4.0509 |

A frontier model's list price in late 2026 is around \$10 per million output tokens. The chain from rack to token therefore leaves room for two sets of margin:
- the owner's, between \$1.96 and \$3.00 an hour;
- the lab's, between \$1.16 and about \$10 per million.

Part 5 asks how much of the lab's margin survives once every token it serves, including the free ones and the research, is counted.

*In the repo: `econ/tokens.py::per_million`, which calls M5's `bench/cost.py::dollars_per_million` (build Stage 3).*

---

*Part 4A ends with one GB200 hour priced from purchase order to invoice line:*
- *\$1.90 on the books and \$2.41 in economic terms at 80% utilisation, nearly nine-tenths of it capital.*
- *It is rented to Lab K at \$3.00, a price that pays the owner back in about three years.*
- *Of all the inputs, how long the chip keeps earning moves the answer most. Part 4B follows the capital at the scale of the industry.*

---

# Part 4B — The capital stack (steps 24–27)

Part 4A priced one hour. This part follows the money that buys the hours at the scale of the industry: how it shows up in accounts, where the useful-life assumption moves tens of billions of dollars, how buildings and chips are financed with debt kept off the main balance sheet, and the loop through which chip vendors fund their own customers.

```mermaid
flowchart LR
    EQ[Shareholders] --> HS[Hyperscaler or<br/>neocloud]
    BOND[Bond and private-<br/>credit investors] --> SPV[Financing vehicle<br/>owns the building]
    BOND --> GPUL[GPU-backed loans]
    SPV -->|long lease| HS
    GPUL --> HS
    V[Chip vendor] -->|equity, guarantees| LAB[Lab]
    V -->|equity| HS
    LAB -->|multi-year contract| HS
    HS -->|buys racks| V
```

## Step 24 — Capital and operating expenditure in the accounts

> **Books ≠ economics**

### Why

An airline that buys a fleet in one year shows the purchase as cash leaving the business that year. Its profit, though, shows only that year's slice of depreciation. For as long as the fleet is growing, cash flow and profit tell two different stories.

A datacenter owner's accounts work the same way, across three statements:
- **The cash flow statement** shows capital expenditure in full when it is paid.
- **The income statement** shows only depreciation, the slice of step 14.
- **The balance sheet** carries the rest as an asset, which shrinks as it is depreciated.

When spending rises every year, profit can rise while the cash the business generates falls below zero.

The simpler reading, taking reported profit as a measure of how much money the buildout is making, misses this. Capital spending that has not yet been depreciated is invisible in profit.

### Operation

$$
\text{free cash flow} = \text{operating cash flow} - \text{capital expenditure}, \qquad \text{operating profit} = \text{revenue} - \text{operating costs} - \text{depreciation}
$$

### Terms

- **capital expenditure** (capex) — cash paid for long-lived assets: buildings, plant, servers
- **operating expenditure** (opex) — costs used up as they are incurred: electricity, staff, rent
- **operating cash flow** — cash generated by running the business, before capital spending
- **free cash flow** — what is left after capital spending; negative means the company is funding its buildout from savings, borrowing or new shares
- **operating profit** — revenue minus operating costs and depreciation, the income-statement measure
- **lease** — renting an asset for a fixed term. Under US accounting rules a long lease is recorded as a liability, the obligation, and an asset, the right to use the thing, once the lease *commences*. A lease signed but not yet begun appears only in the notes to the accounts

### If removed

- **Without the two statements**, a hyperscaler can be read as either wildly profitable or burning cash in the same quarter. Both readings are true.
- **The renter's side is lost.** A lab that rents has almost no capital expenditure at all, a point Part 5 depends on.

### Example

Campus C in its first year, from the owner's side:
- **Cash flow statement:** \$5.185 billion of capital expenditure (step 13).
- **Income statement:** depreciation of $72{,}000 \times \$11{,}393.65 = \$820.3$ million. Of that, \$700.0 million is IT equipment and \$120.3 million facility.
- **Balance sheet:** the remaining \$4.364 billion is carried forward as an asset.

The real case. In the third quarter of 2026, Alphabet:
- reported its operating income up 30%;
- spent \$51.4 billion on capital expenditure against \$42.3 billion of operating cash flow, so its free cash flow was negative \$9.1 billion;
- filled the gap with about \$29 billion of new debt and \$12.4 billion of new stock;
- recorded depreciation for the quarter equal to 16% of that quarter's capital spending.

*In the repo: `econ/capital.py::first_year_statements` (build Stage 4).*

---

## Step 25 — Depreciation at the scale of the industry

> **Books ≠ economics** · **Dated input:** useful lives and capex

### Why

If an entire industry of airlines lengthened the assumed life of its aircraft by a year, every airline's profits would rise at once. No aircraft would fly a mile further and no passenger would pay more. Whether the longer life is honest depends on whether the aircraft really stay in service that long at the fares they command.

That is the depreciation dispute in AI infrastructure, at a scale where a change of one year in the assumed life moves tens of billions of dollars of reported profit. Step 15 showed it per hour. This step shows it across the 2026 spending cohort.

The simpler framing, that a longer life is either fraud or prudence, assumes the answer. What decides it is the rent the hardware commands in years four to six, and no 2025-generation accelerator has reached year four yet.

### Operation

$$
\Delta D = K \left(\frac{1}{L_{\text{short}}} - \frac{1}{L_{\text{long}}}\right) \text{ per year}, \qquad \text{operating profit}(L) = \text{EBITDA} - \frac{K_{\text{IT}}}{L} - D_{\text{fac}}
$$

### Terms

- $\Delta D$ — the extra annual depreciation from assuming the shorter life
- $K$ — the capital of the cohort being depreciated: the IT equipment bought in one year
- **cohort** — all the assets bought in one year, depreciated together
- **EBITDA** — earnings before interest, taxes, depreciation and amortisation: revenue minus cash operating costs. Depreciation is left out so the effect of the life assumption is visible
- $L_{\text{short}}, L_{\text{long}}$ — the two lives being compared

### If removed

- **Without this step**, the bubble argument of Part 6 has no number in it. The most-cited bearish claim is a depreciation claim, and its size is set entirely by this arithmetic.
- **The asymmetry is lost.** The effect is only on timing. Over the asset's life the total depreciation is the same whatever life is assumed. What changes is how much profit is reported early, while the spending is growing, and how much later.

### Example

Campus C under Lab K's contract earns $72{,}000 \times 8{,}760 \times \$3.00 = \$1.892$ billion a year. Its cash operating costs are energy \$113.7 million and other operating costs \$38.9 million, so EBITDA is \$1.740 billion. Reported operating profit then depends on the IT life:

| IT life | IT depreciation | facility depreciation | operating profit |
|---|---:|---:|---:|
| 3 years | \$1,166.7M | \$120.3M | \$452.6M |
| 5 years | \$700.0M | \$120.3M | \$919.2M |
| 6 years | \$583.3M | \$120.3M | \$1,035.9M |

The same campus, the same rent and the same electricity give a reported operating profit 2.3 times larger at six years than at three.

At industry scale:
- **The 2026 cohort.** One analysis puts the 2026 hyperscaler server cohort at about \$425 billion. A three-year life charges \$141.7 billion a year against it, a six-year life \$70.8 billion: \$70.8 billion a year of difference in reported profit.
- **Burry.** In November 2025, the investor Michael Burry estimated that the largest hyperscalers would understate depreciation by a cumulative \$176 billion over 2026–2028 by using lives longer than the hardware's economic life `[CONTESTED]`.
- **Morgan Stanley.** It estimates that Microsoft, Oracle, Meta and Alphabet could record more than \$680 billion of depreciation over four years even on their current schedules.

The disclosed changes, with their effect in the year they were made:

| company | change | effect |
|---|---|---|
| Amazon | 2024: servers 5 → 6 years | \$3.2B less depreciation |
| Alphabet | 2023: servers 4 → 6 years | \$3.9B less depreciation |
| Microsoft | fiscal 2023: 4 → 6 years | \$3.7B more operating income |
| Meta | 2025: most servers 5 → 5.5 years | \$2.92B less depreciation |
| Amazon | 2025: a subset 6 → 5 years | \$1.4B more depreciation |

Amazon's 2025 cut is the only shortening by a large owner, and it cited the pace of AI hardware.

*In the repo: `econ/capital.py::life_effect`, `cohort_effect` (build Stage 4).*

---

## Step 26 — Debt, financing vehicles and the maturity mismatch

> **Dated input:** yields and structures

### Why

Airlines rarely pay for aircraft out of cash. They borrow against them, or sell them to a lessor and lease them back. The lender is willing because an aircraft keeps its value and can be moved to another airline if the first one fails. The loan is sized and timed to that resale value.

The 2026 buildout is financed the same way, with two assets of very different lives:
- **The building and power plant** last decades. They are increasingly owned by a separate company, a **special-purpose vehicle** (SPV), which borrows against a long lease to a creditworthy tenant. The tenant's balance sheet carries the lease, not the debt, and keeps control of the site.
- **The chips** last a few years. They are financed with loans repaid from the rental contracts they serve, often by neoclouds.

The risk is a **maturity mismatch**: debt that has to be repaid over a period longer than the asset earns, or longer than the contract that pays for it.

The simpler model, a company funding its datacenters from its own cash, described the hyperscalers until about 2024. Step 24 showed that in 2026 even the richest of them borrow to keep building.

### Operation

$$
\text{debt service per hour} = \frac{\mathrm{CRF}(r_d, T_d) \times \text{debt}}{8{,}760 \times n}, \qquad \text{coverage} = \frac{p_{\text{rent}} - c_{\text{run}}}{\text{debt service per hour}}
$$

### Terms

- **special-purpose vehicle** (SPV) — a company created to own one asset and borrow against it. Its lenders have a claim on the asset and on the lease payments, usually not on the tenant's other assets
- $r_d$ — the interest rate on the debt
- $T_d$ — the term over which the debt is repaid, in years
- $\mathrm{CRF}$ — the capital recovery factor of step 16, here turning a loan into equal annual payments of interest and principal
- $n$ — GPUs whose rent services the debt
- $c_{\text{run}}$ — cash running cost per hour (step 15)
- **coverage** — how many times the cash an asset earns covers its debt payments. Below 1.0 the payments cannot be met from the asset's own earnings
- **private credit** — loans made directly by investment funds rather than by banks or through public bond markets
- **investment grade** — a credit rating that marks a borrower as low risk. BBB- is the lowest investment-grade rating; below it, debt is called high yield, or junk

### If removed

- **Without the financing structure**, it looks as though only shareholders bear the risk of the buildout. In fact pension funds, insurers and bond investors hold a large and growing share of it.
- **Without the coverage test**, the question of what happens if rents fall has no answer. The answer depends on whether the debt is shorter than the rent's decline.

### Example

Campus C is financed the way the 2026 deals are, all terms `[ESTIMATE]`:
- **The facility** (\$1.685B) goes into an SPV with 90% debt, \$1.516B, at 7% over 23 years. The annual payment is \$134.5 million, which is \$0.2133 per GPU-hour.
- **The racks** (\$3.5B) are financed with an 80% loan, \$2.8B, at 9% over 5 years. The annual payment is \$719.9 million, which is \$1.1413 per GPU-hour.

Fixed debt service comes to \$1.3546 an hour. With the running cost of \$0.2419, the campus breaks even on cash at a rent of \$1.5965.

| | rent | coverage of all debt |
|---|---:|---:|
| under Lab K's contract | \$3.00 | 2.04 |
| if the contract ends after three years and the racks re-let at \$1.20 for years 4–5 | \$1.20 | 0.71 |

The second row is the maturity mismatch in one number. The chip loan runs five years and the rent that pays it can fall long before then. A contract that either side can end on 90 days' notice, like one of Anthropic's, leaves the lender relying on re-letting.

The real structures:
- **Meta's Hyperion campus in Louisiana.** An SPV 80% owned by funds of Blue Owl Capital borrowed \$27.3 billion, with \$2.45 billion of equity, on debt maturing in 2049. It was rated investment grade, partly because the contract places construction risk on Meta.
- **The sequel was harder to sell.** In mid-2026 a \$12.5 billion bond for a similar Meta-backed campus in El Paso drew only lukewarm demand, and investors asked for yields above 7%.
- **The tenants' total exposure.** A ratings agency estimates that the leases signed by the six largest owners total \$1.2 trillion, of which \$820 billion is not yet fully on their balance sheets.
- **Lenders are choosing.** Oracle raised about \$43 billion of debt in its 2026 fiscal year and was downgraded to BBB-. A \$4 billion project tied to CoreWeave, rated B+, could not find third-party lenders.
- **The scale of the bond market.** Morgan Stanley estimates that hyperscalers could issue \$400 billion of corporate bonds in 2026. JPMorgan calculates that AI and datacenter companies make up 14.5% of its investment-grade bond index.

*In the repo: `econ/capital.py::debt_service_per_hour`, `coverage` (build Stage 4).*

---

## Step 27 — Vendor financing and the circular loop

> **Reconstructed** · `[CONTESTED]`

### Why

When aircraft manufacturers want to sell more aircraft than their customers can pay for, they lend the airlines the money, guarantee their loans, or take a stake in them. The airline buys the aircraft with money that, in part, came from the manufacturer.

Both readings of that are correct:
- **The sale is real.** The aircraft exists and flies.
- **Some of the demand was the manufacturer's own.** If the airline fails, the manufacturer loses the customer and the money together.

The AI version is a loop:
- A chip vendor invests in a lab, or guarantees its debt.
- The lab signs a compute contract with a cloud.
- The cloud buys the vendor's chips.
- The vendor books the sale as revenue.

Clouds play the same game with labs. They invest, and the lab commits to buying compute from them.

The **critique** is that part of the revenue recorded at each step originated in the vendor's or the cloud's own balance sheet. It is therefore weaker evidence of end-customer demand than it looks, and it concentrates risk.

The **rebuttal** has four parts:
- It is ordinary vendor financing.
- The vendor's money is genuinely at risk.
- The amounts are small against total revenue.
- End-customer revenue is independently audited and growing.

The simpler framing, "circular means fake", is wrong. The chips are built and the contracts are paid. So is "circular means nothing": what matters is the share of the loop's money that begins and ends at the same company.

### Operation

$$
\text{round-trip share} = \frac{s_V \cdot K_{\text{IT}}}{p_{\text{rent}} \times 8{,}760 \times T_c}
$$

$$
\text{revenue returned to the vendor} = \text{investment} \times \text{round-trip share}
$$

### Terms

- $s_V$ — the vendor's share of the rack's price `[ESTIMATE]`
- $K_{\text{IT}}$ — the rack's price per GPU (step 12)
- $p_{\text{rent}}$ — the rent the lab pays per GPU-hour
- $T_c$ — the contract term in years, over which the owner recovers the rack
- **round-trip share** — of each dollar the lab pays for compute, the part that comes back to the vendor as revenue
- **vendor financing** — money from the seller of equipment that lets the buyer afford it: loans, loan guarantees, or equity stakes
- **equity-for-compute** — an investment in a lab paired with the lab's commitment to buy the investor's compute

### If removed

- **Without the round-trip arithmetic**, the debate is conducted in adjectives.
- **The quantities that matter disappear.** With it, two questions become measurable. What fraction of a vendor's revenue was funded by its own investments? And how much risk does the vendor carry if one customer fails?

### Example

Chip vendor V invests \$10 billion in Lab K, about half a year of Lab K's compute bill. Lab K spends it at \$3.00 an hour on a five-year contract, and the owner buys new racks to serve it.
- **What the owner collects.** Per GPU over the contract, $\$3.00 \times 8{,}760 \times 5 = \$131{,}400$.
- **What it spent.** The capital per GPU is \$72,011 (step 13), 54.8% of what it collects.
- **The vendor's share.** If the vendor's share of the rack is $s_V = 0.75$, it receives \$36,458 per GPU.

$$
\text{round-trip share} = \frac{36{,}458}{131{,}400} = 0.2775, \qquad \$10\text{B} \times 0.2775 = \$2.775\text{B returned as revenue}
$$

At a 75% gross margin that is \$2.08 billion of gross profit, earned on the vendor's own money.

- **Against the vendor's size.** NVIDIA's data-center revenue was \$89.0 billion in the quarter to July 2026, about \$356 billion a year. \$2.775 billion is 0.8% of it.
- **Scaled to its actual investments.** NVIDIA put \$42.4 billion into equity securities in the first half of its fiscal 2027. At the same round-trip share, that is about \$11.8 billion of revenue, 3.3% of a year's data-center sales.

The larger exposures are guarantees, not investments:
- NVIDIA has reportedly discussed guaranteeing \$250 billion for an OpenAI datacenter project and financing \$350 billion of OpenAI's chip purchases.
- In August 2026 it announced partnerships with large asset managers to raise more than \$500 billion of outside capital for compute, so far on memoranda of understanding.
- Its earlier letter of intent to invest up to \$100 billion in OpenAI was scaled back: it invested \$30 billion and said the full amount was not in the cards.

Clouds run the same loop. Amazon has invested or committed up to about \$33 billion in Anthropic, part of it tied to milestones, and Anthropic has committed at least \$110 billion to Amazon. If the investment were spent entirely on those commitments, 30 cents of each committed dollar would have begun as Amazon's money. That is an upper bound, since money is fungible and Anthropic's audited revenue now exceeds its compute bill.

The empirical question that separates the two sides is the share of vendor and cloud revenue that originates in their own investments and guarantees. It is not disclosed by any company. It can be bounded only from the deals made public.

*In the repo: `econ/capital.py::round_trip` (build Stage 4).*

---

*Part 4B ends with the capital stack laid out:*
- *Campus C reports anything from \$0.45 to \$1.04 billion a year of operating profit, depending only on the life its owner assumes.*
- *It is financed with debt that is safe while the rent holds and short of cover if the rent falls early.*
- *Some of the money paying for it begins at the company that sold the chips.*

*Part 5 turns to the tenant: how a lab is paid, and how much of that is margin.*

---

# Part 5 — Frontier lab business models (steps 28–30)

A frontier lab sells access to its models in a handful of ways, and nearly all of its costs are compute it rents. This part sets out what the revenue figures mean, where the compute costs land in the accounts, and why the resulting margin differs from software's. It is where objective 4 is discharged, with the correction approved in this chapter's research: compute is an operating cost for a lab that rents it, split between cost of revenue and research.

```mermaid
flowchart TD
    REV[Lab revenue] --> CONS[Consumption:<br/>per-token API,<br/>metered app use]
    REV --> SUBS[Subscriptions:<br/>consumer and team seats]
    CONS --> DIR[Sold direct]
    CONS --> MKT[Sold through<br/>cloud marketplaces]
    COST[Compute rented] --> COR[Cost of revenue:<br/>serving paying customers]
    COST --> RD[Research and development:<br/>training, experiments,<br/>internal use]
    COST --> SM[Sales and marketing:<br/>free-tier serving,<br/>partner fees]
```

## Step 28 — Revenue lines and run-rates

> **Dated input:** reported run-rates

### Why

An airline reports two kinds of number:
- **Audited annual revenue**, once a year.
- **Weekly bookings**, which it can annualise however it likes.

In a business growing several-fold a year, the second number is far larger than the first and far more quoted, and two airlines annualising different weeks in different ways cannot be compared.

Frontier labs sell five main things:
- per-token access for developers, the **API** (application programming interface);
- subscriptions for consumers and teams;
- enterprise contracts;
- coding products;
- **licensing**: fees for running a model inside someone else's product or infrastructure, such as a private deployment of a model's weights on a customer's own hardware. For the largest US labs it is a small or undisclosed line; smaller labs such as Mistral and Cohere sell private deployments as a main product.

Most of it is **consumption-based**: paid per token used, much of it outside long-term contracts. Growth is reported mainly as **run-rate revenue**, a recent short period multiplied up to a year. Each lab defines its own run-rate, and some book revenue sold through **cloud marketplaces**, the storefronts in which a cloud provider resells a lab's models to its own customers and collects payment, **gross**, at the full price paid, while others book it **net** of the cloud's share.

The simpler habit, comparing headline run-rates across labs, compares numbers built three different ways.

### Operation

$$
\text{run-rate}_{\text{A}} = 13 \times C_{28} + 12 \times S_{\text{month}}, \qquad \text{run-rate}_{\text{B}} = 12 \times R_{\text{4 weeks}}, \qquad \text{net} = \text{gross} - f \times m \times \text{gross}
$$

### Terms

- $C_{28}$ — consumption fees in the trailing 28 days
- $S_{\text{month}}$ — monthly subscription fees
- $13$ — 28-day periods in a year; $\times 12$ on 28 days would count only 336 days
- $R_{\text{4 weeks}}$ — total revenue in the trailing four weeks
- $m$ — the share of revenue sold through cloud marketplaces; $f$ — the marketplace's fee as a share of that revenue `[ESTIMATE]`
- **gross and net** — revenue counted at the price the customer paid, or after the channel's share
- **run-rate** — an annualised figure from a recent period; not revenue earned, and not contracted

### If removed

- **Without the definitions**, a lab's growth cannot be compared with another's, or with its own audited revenue.
- **The \$20 billion gap is unexplained.** Two reports of OpenAI's run-rate a few weeks apart in 2026, about \$70 billion and about \$50 billion, were attributed to a difference of this kind: whether revenue from partners is counted gross or net.

### Example

Lab K's revenue is \$40 billion a year, 80% consumption and 20% subscription, the split Anthropic reports. In its latest 28 days it took \$2.8 billion of consumption fees, and its subscriptions bill \$0.75 billion a month `[ESTIMATE]`.

$$
\text{run-rate}_{\text{A}} = 13 \times 2.8 + 12 \times 0.75 = 36.4 + 9.0 = \$45.4\text{B}
$$

$$
\text{run-rate}_{\text{B}} = 12 \times \Big(2.8 + 0.75 \times \tfrac{28}{30.44}\Big) = 12 \times 3.490 = \$41.88\text{B}
$$

The same four weeks give run-rates 8.4% apart. Annualising the strongest single week instead, 10% above the four-week average, gives \$49.9 billion.

If 48% of revenue passes through cloud marketplaces with a 20% fee and method A counts it gross, the net figure is $45.4 - 0.20 \times 0.48 \times 45.4 = \$41.0$ billion.

The real disclosures:
- **Method A** is Anthropic's, as its prospectus defines run-rate revenue.
- **Method B** is the method reported for OpenAI.
- **Anthropic's audited revenue**, from its Form S-1, the registration statement a company files with the US Securities and Exchange Commission (SEC) before its shares are listed, was \$4.585 billion in 2025 and \$16.286 billion in the first half of 2026. Of the first half, \$13.064 billion was consumption-based and \$3.222 billion subscription. About 48% was sold through cloud marketplaces, with the clouds acting as collection agents.

*In the repo: `econ/margins.py::run_rate` (build Stage 4).*

---

## Step 29 — Where the compute lands: cost of revenue, research, and the margin it implies

> **Books ≠ economics** · **Dated input:** S-1 figures

### Why

An airline that leases its whole fleet has no aircraft on its balance sheet. Its fleet cost is an operating cost, split by use:
- the hours flying paying passengers are the cost of its service;
- the hours spent training crews are an investment that never touches a passenger;
- the seats given away to build loyalty are a marketing cost.

Its reported margin depends on where those lines are drawn.

A lab that rents its compute is in the same position. This is the answer to objective 4.
- **Compute is an operating cost, not capital spending,** because the lab owns no hardware. The capital spending sits with the owners in Part 4B.
- **It is not all cost of revenue either.** Serving paying customers is cost of revenue. Training, experiments and internal use are research and development. Serving free users, and the fees paid to the clouds that resell the models, are booked under sales and marketing.

So a lab's **gross margin**, revenue minus cost of revenue, measures only the serving of paying customers. The fuller margins, with free serving and channel fees included, or with all compute included, are lower, by a lot.

The simpler reading, that a lab's compute is its cost of goods sold, gives a margin that is too low. The opposite reading, that a reported gross margin is the cost of running the models, gives one that is too high.

### Operation

$$
\mathrm{GM}_{\text{reported}} = 1 - \frac{\text{CoR}}{R}, \qquad \mathrm{GM}_{\text{serving}} = 1 - \frac{\text{CoR} + \text{free-tier compute} + \text{channel fees}}{R}, \qquad \mathrm{GM}_{\text{all compute}} = 1 - \frac{\text{all compute}}{R}
$$

### Terms

- $R$ — revenue
- **CoR** — cost of revenue: here, substantially all compute and infrastructure for customer-serving workloads, plus some staff and overhead
- **free-tier compute** — serving users who pay nothing, booked under sales and marketing
- **channel fees** — what cloud marketplaces keep for reselling access, booked under sales and marketing
- **all compute** — every compute and infrastructure cost, whatever line it is booked on
- $\mathrm{GM}$ — gross margin under each definition
- **operating margin** — revenue minus all operating costs, including research, sales and administration, divided by revenue

### If removed

- **Without the split**, objective 4 is answered with a slogan. In fact labs report margins that move by forty points depending on the line drawn.
- **The volatility is invisible.** A lab whose compute arrives ahead of its revenue shows margins that swing as each tranche of new compute is delivered, which the Anthropic filing warns of explicitly.

### Example

Anthropic, first half of 2026 (\$ millions). The S-1's statement of operations classifies costs by nature, that is, by what was bought: compute and infrastructure \$8,945, personnel \$3,152, sales, marketing and partnerships \$3,168, other operating and administrative \$1,714, a total of \$16,979. A note reclassifies the same \$16,979 by function, by what the spending was for, which is the split that defines cost of revenue:

| line | amount | share of revenue |
|---|---:|---:|
| revenue | 16,286 | 100% |
| cost of revenue | 2,380 | 14.6% |
| research and development (training, research, internal compute, staff) | 9,741 | 59.8% |
| sales and marketing (includes channel fees and free-tier compute) | 3,808 | 23.4% |
| general and administrative | 1,050 | 6.4% |
| **operating loss** | **−693** | **−4.3%** |
| memo: all compute and infrastructure, every line | 8,945 | 54.9% |

The three gross margins. Channel fees of about \$2.7 billion and free-tier compute of about \$0.6 billion are analysts' readings of the sales and marketing line.

$$
\mathrm{GM}_{\text{reported}} = 1 - \frac{2{,}380}{16{,}286} = 85.4\%, \qquad \mathrm{GM}_{\text{serving}} = 1 - \frac{2{,}380 + 600 + 2{,}700}{16{,}286} = 65.1\%, \qquad \mathrm{GM}_{\text{all compute}} = 1 - \frac{8{,}945}{16{,}286} = 45.1\%
$$

The trend:
- **A year earlier** the reported margin was about 12%.
- **Over the nine months to September 2026** it was 85.5%: \$33,242 million of revenue against \$4,812 million of cost of revenue.
- **The second quarter** was the first with an operating profit, \$974 million on \$11,555 million of revenue.

Lab K, the same way. Its serving compute is \$9,815M (step 4), of which 20% is free users `[ESTIMATE]`, and 48% of its \$40B revenue passes through marketplaces at a 20% fee:

| margin | Lab K | Anthropic, H1 2026 |
|---|---:|---:|
| reported gross margin | $1 - 7{,}852/40{,}000 = 80.4\%$ | 85.4% |
| serving gross margin, free tier and channel fees included | $1 - (7{,}852 + 1{,}963 + 3{,}840)/40{,}000 = 65.9\%$ | 65.1% |
| all compute | $1 - 19{,}615/40{,}000 = 51.0\%$ | 45.1% |

None of Lab K's \$19.6 billion is capital expenditure. Its compute is an operating cost, about half its revenue, of which only two-fifths is cost of revenue.

*In the repo: `econ/margins.py::gross_margins` (build Stage 4).*

---

## Step 30 — Why a token business's margin is not a software business's

> **Dated input**

### Why

Software resembles an airline whose extra passenger costs nothing: the plane is flying anyway. Once a program is written, one more user costs almost nothing to serve, which is why mature software businesses run gross margins of 70–80%.

A model is the other kind of airline, where every passenger burns fuel. Every request costs compute in proportion to its tokens (step 4), so the cost of revenue grows with use. A heavy user costs many times a light one on the same plan. And because a token's cost falls by being batched with others (M5), a lab's margin depends on how full it keeps its fleet.

The simpler analogy, that a lab is a software company with high research costs, predicts margins the record does not show. It also predicts that margins rise automatically with scale, and they do so only if tokens per customer grow slower than the cost per token falls.

### Operation

$$
\text{marginal cost of a task} = \tau \times c, \qquad \text{margin on a subscriber} = 1 - \frac{k_{\text{month}} \times \tau \times c}{\text{price}}
$$

### Terms

- **marginal cost** — the cost of serving one more unit: one more task, one more user
- $\tau$ — output-equivalent tokens per task (step 4)
- $c$ — Lab K's cost per output-equivalent token (step 4)
- $k_{\text{month}}$ — tasks per subscriber per month
- **price** — what the subscriber pays per month

### If removed

- **Without this step**, high reported gross margins look like software margins, and the subscriber who uses ten times the median looks costless.
- **Part 7 loses its premise.** Its question, what agentic use does to margins, presumes that marginal cost is real.

### Example

At Lab K's $c = \$1.1574$ per million output-equivalent tokens (step 4):

| task | $\tau$ | marginal cost |
|---|---:|---:|
| chat | 800 | \$0.00093 |
| agentic or reasoning | 52,000 | \$0.06019 |
| Lab K's 2026 blend | 8,480 | \$0.00981 |

A subscriber paying \$20 a month and using Lab K's average of 2,000 tasks a year (166.7 a month):
- **At the average blend:** the subscriber costs \$1.64 to serve, a 91.8% margin.
- **Doing only agentic tasks:** the same 166.7 tasks cost \$10.03, and the margin falls to 49.8%.
- **At 400 agentic tasks a month:** the subscriber costs \$24.07 and the plan loses money.

A free user with the average blend costs the same \$1.64 and pays nothing.

The record:
- **OpenAI.** Its adjusted gross margin was reported at about 40% in 2024 and 33% in 2025, against an internal target of 46%. Its inference costs are reported at \$8.4 billion for 2025 and projected at \$14.1 billion for 2026.
- **Epoch AI.** Its reconstruction of OpenAI's accounting gross margin during GPT-5's period as the flagship is about 30%, against the 70–80% typical of software.

Part 7 takes the agentic subscriber seriously.

*In the repo: `econ/margins.py::subscriber_margin` (build Stage 4).*

---

*Part 5 ends with Lab K's accounts:*
- *\$40 billion of revenue, which its run-rate method can present as anything from \$41 to \$50 billion.*
- *A reported gross margin of 80%, a serving margin of 66%, and 51% once every GPU-hour is counted.*
- *A subscriber who is a 92% margin on chat and a loss at 400 agentic tasks a month.*

*Part 6 asks whether the industry's spending can be paid for.*

---

# Part 6 — The bubble debate (steps 31–36)

The question in the curriculum's objective 6 is whether the spending can be paid for. This part sets out the numbers on both sides with their error bars, prices what the 2026 spending would need to earn, states the strongest case each side makes, and lists the specific observations that would settle it. It does not settle it. `[CONTESTED]`

```mermaid
flowchart LR
    CAPEX[Capex, one year's cohort] --> TCO[Annual cost of the cohort<br/>Part 4A per hour × hours]
    TCO --> OWN[Revenue owners need<br/>cost ÷ owner margin]
    OWN --> END[Revenue end customers<br/>must pay<br/>÷ labs' compute share]
    END --> GAP{Against revenue<br/>actually observed}
    LIFE[Useful life] --> TCO
    UTIL[Utilisation, rents] --> OWN
```

## Step 31 — Capital spending against revenue, with error bars

> **Dated input**

### Why

An industry that builds airports and buys aircraft years ahead of passengers is either preparing for demand it has good reason to expect, or overbuilding. The first evidence either way is the ratio of what is being spent on fleet and airports to what passengers are paying now, and how fast each is growing.

For AI the spending is well measured: the largest owners report capital expenditure every quarter. Revenue is not. It sits at four layers:
- chip vendors;
- cloud owners;
- model labs;
- applications.

Each layer's revenue is largely the next layer's cost. Adding the layers together counts the same dollar several times.

The simpler comparison, total capex against the total of every company's "AI revenue", does exactly that adding.

### Operation

$$
\text{end-customer AI revenue} \approx \text{model-layer revenue} + \text{owners' first-party AI products sold to end users}, \qquad \text{never } + \text{ cloud AI revenue } + \text{ chip revenue}
$$

### Terms

- **layer** — one level of the stack: chips, clouds, models, applications. A sale at one layer is usually a purchase by the layer above
- **end-customer revenue** — money paid by the users and businesses who consume the outputs, the only money that enters the system from outside it
- **first-party products** — an owner's own AI products sold to end users, such as office-software assistants or consumer subscriptions
- **backlog** — contracted future revenue not yet earned; also called remaining performance obligations

### If removed

- **Without the layers**, revenue is overstated by double counting, and the bubble looks smaller than it is.
- **The opposite error.** Spending that buys AI value outside AI products, such as better advertising ranking at Meta or search at Google, is not counted as AI revenue at all, and the bubble looks larger than it is.

### Example

The 2026 capital spending of the four largest owners is guided at about \$730 billion, a range of \$720–745 billion depending on which leases are counted, against about \$410 billion in 2025. At Campus C's \$5.185 billion, \$730 billion is 141 Campus Cs. If 75% of it is for AI `[ESTIMATE, 60–90%]`, that is 106 Campus Cs.

Revenue by layer, annualised from the latest quarter where possible:

| layer | figure | basis |
|---|---|---|
| chips | NVIDIA data center: \$89.0B in the quarter to July 2026, about \$356B a year | reported |
| clouds | AWS \$184B run-rate, backlog \$578B; Azure over \$100B in fiscal 2026; Google Cloud \$30.7B in the September quarter, up 103% | reported; AI share not disclosed by Amazon, Microsoft or Google |
| clouds | Microsoft's AI business above \$37B run-rate (April 2026) | reported |
| models | Anthropic: \$16.96B in the September quarter (nine-month revenue less first half), about \$68B annualised | derived from the prospectus |
| models | OpenAI: about \$50B run-rate (October 2026), other reports about \$70B | reported, unaudited, `[CONTESTED]` |

End-customer AI revenue at the end of 2026:
- **The model layer** is about \$118–138 billion annualised.
- **Owners' own end-user products** come on top. Thirty million paid Microsoft 365 Copilot seats alone suggest about \$10 billion a year.
- **The total** is plausibly \$150–250 billion annualised `[ESTIMATE]`. The width of that range is itself the point: no filing reports it.

That compares with \$730 billion of capital spending in one year, and with assets that have to earn for several years each.

*In the repo: `econ/inputs.json` holds every figure above with its date (build Stage 0).*

---

## Step 32 — The revenue requirement: what the spending must earn

> **Reconstructed** · `[CONTESTED]`

### Why

An airline that buys a fleet has to earn, every year, the fleet's annual cost plus the lessor's margin. Its passengers must pay enough for that and for the airline's own costs. Working backwards from the fleet's price to the fares required says whether the fleet makes sense, without forecasting anything.

The best-known version of this calculation for AI, from 2023 and 2024 essays by David Cahn of Sequoia Capital, works from NVIDIA's revenue:
- Double NVIDIA's data-center revenue to get the full cost of the datacenters it equips.
- Double it again to allow a 50% margin for the end sellers.

It is a rough rule. It treats one year's chip purchases as one year's cost, ignoring that they are used for several years.

Part 4A allows a sharper version:
- Annualise one year's spending with the cost of an hour (steps 14–21).
- Add the owners' margin (step 22).
- Divide by the share of a lab's revenue that goes on compute (step 29).

### Operation

$$
\text{required end-customer revenue per year} = \frac{\text{annual cost of the cohort}}{(1 - m_{\text{owner}}) \times k_{\text{lab}}}
$$

$$
\text{annual cost of the cohort} = a\,\text{capex}\Big[f_{\text{IT}}\,\mathrm{CRF}(r, L_{\text{IT}}) + (1 - f_{\text{IT}})\,\mathrm{CRF}(r, L_{\text{fac}})\Big] + \rho\, a\,\text{capex}\Big[f_{\text{IT}}\,\mathrm{CRF}(r, 5) + (1 - f_{\text{IT}})\,\mathrm{CRF}(r, L_{\text{fac}})\Big]
$$

The second term is the running cost. It is priced at the base five-year life and held fixed, because electricity and upkeep do not change with the life assumed for depreciation.

Cahn's rule, for comparison:

$$
\text{required end-customer revenue per year} = 2 \times 2 \times \text{chip vendor's annualised data-center revenue}
$$

### Terms

- $a$ — the share of capital spending that is for AI, 0.75 `[ESTIMATE, 0.6–0.9]`
- $f_{\text{IT}}$ — the IT share of a campus's capital, 0.675 from Campus C (step 13)
- $\mathrm{CRF}$ — the capital recovery factor of step 16, at $r = 8\%$
- $\rho$ — running costs, energy and upkeep, as a share of the capital charge at the base case. Steps 18–19 against step 16 give $0.2419 / 1.7138 = 0.141$
- $m_{\text{owner}}$ — the owners' margin over their economic cost, 25% (step 22, neocloud)
- $k_{\text{lab}}$ — the share of a lab's revenue spent on compute, 0.5 (step 29: Lab K 49%, Anthropic 55%)
- **cohort** — one year's capital spending (step 25)

### If removed

- **Without a revenue requirement**, the debate compares capex with revenue, two numbers in different units. One is a stock bought once, the other a flow earned every year.
- **Without the improved method**, the only figure in circulation is the rough rule's, which overstates the requirement by counting a multi-year asset as a one-year cost.

### Example

The 2026 cohort: $a \times \text{capex} = 0.75 \times 730 = \$547.5$B, of which IT \$369.6B and facility \$177.9B.

| IT life | capital charge | running costs (14.1%) | annual cost | owners must earn (÷ 0.75) | end customers must pay (÷ 0.5) |
|---|---:|---:|---:|---:|---:|
| 6 years | \$101.5B | \$16.1B | \$117.6B | \$156.9B | \$313.7B |
| 5 years | \$114.1B | \$16.1B | \$130.3B | \$173.7B | \$347.4B |
| 3 years | \$165.0B | \$16.1B | \$181.1B | \$241.5B | \$483.0B |

The AI share is the next-largest uncertainty:
- at 60%, the requirement is \$278 billion a year at a five-year life and \$386 billion at three;
- at 90%, it is \$417 billion and \$580 billion.

Cohorts stack. While both the 2025 and 2026 cohorts are in service, the requirement is $(1 + 410/730) = 1.56$ times one cohort's: **about \$540 billion a year at a five-year life, or \$750 billion at three**.

The rough rule on NVIDIA's \$356 billion a year gives $2 \times 2 \times 356 = \$1{,}424$ billion. Cahn's own figures from it were \$200 billion in September 2023, \$600 billion in June 2024, and about \$840 billion by his 2025 update.

Set against step 31:
- **The owners' requirement** of \$157–242 billion a year for the 2026 cohort is within the scale of the three largest clouds' revenues, though how much of those revenues is AI is not disclosed.
- **The end-customer requirement** of \$314–483 billion a year for one cohort, and about twice that for the cohorts in service, is two to five times the \$150–250 billion that end customers appear to pay now.

The gap is real and large. Whether it closes depends on revenue growth rates, currently 2–14 times a year at the model layer. It also depends on the share of AI's value that never appears as AI revenue.

*In the repo: `econ/margins.py::revenue_requirement`, `cahn_rule` (build Stage 4).*

---

## 33 — The strongest bear case

The bear case, put as its strongest proponents put it, has six parts. `[CONTESTED]`

1. **Depreciation hides the cost.**
   - The economic life of an accelerator is closer to three years than six. A new generation arrives every year or two, and contract prices already imply about three years (step 22).
   - On a three-year life, the 2026 server cohort alone needs about \$70 billion a year more depreciation than a six-year schedule records, for each of its first three years. The industry's reported profits are overstated while spending grows (step 25).
2. **The revenue is not there.** The end-customer revenue requirement is several times what end customers pay (step 32), and the lab that grows fastest still committed to compute worth 25–35 times its half-year revenue (step 11).
3. **The money goes round in a loop.** Vendors fund customers who buy their chips. Clouds fund labs who rent their capacity. The scale of the guarantees under discussion, hundreds of billions of dollars, is of a different order from the equity investments (step 27).
4. **The debt is moving off balance sheets and repricing.**
   - Hundreds of billions of leases are not yet on balance sheets.
   - A Meta-backed bond in 2026 needed a yield above 7% to sell, and Oracle sits one notch above junk.
   - Chip loans are shorter-lived than the debt markets that fund them assume (step 26).
5. **Free cash flow has turned negative** at Alphabet, and at Amazon over the trailing year, so the buildout is now funded by borrowing and share issuance, not by profits (step 24).
6. **Margins compress as usage grows.** OpenAI's gross margin fell while its revenue grew. Agentic use, the fastest-growing kind, is the least profitable (Part 7).

---

## 34 — The strongest bull case

The bull case, put as its strongest proponents put it, also has six parts. `[CONTESTED]`

1. **Revenue is real, audited and growing faster than anything before it.**
   - Anthropic's audited revenue went from \$386 million in 2024 to \$4.6 billion in 2025 and \$16.3 billion in the first half of 2026.
   - Its revenue now exceeds its compute bill, and it made an operating profit in the second quarter (steps 28–29).
   - The clouds' growth accelerated through 2026, with AWS at 39%, Azure 48% and Google Cloud 103% in the September quarter, and with \$500 billion-plus backlogs that are contracted, not hoped for (step 31).
2. **The chips keep earning.**
   - A GB200 hour costs about \$0.24 to run against rents of several dollars (step 15).
   - H100 contract rents rose almost 40% between October 2025 and March 2026, three years after launch.
   - The largest neocloud said it was largely sold out for 2026.
   - The cascade from training to serving to batch work is how older hardware keeps paying.
3. **The buyers can afford it.** The largest spenders are among the most profitable companies in history. Their bonds are investment grade, and the special-purpose vehicles are backed by their leases.
4. **The loop is small and normal.** Vendor equity is a few percent of vendor revenue (step 27), and vendor financing is how capital goods have always been sold.
5. **The revenue requirement understates the value.** Much of AI's return arrives as better advertising, search, software development and operations inside companies that report it as ordinary revenue or lower cost.
6. **The constraint is supply.** Grid connections, transformers and turbines limit how fast capacity can be built (step 9). Demand that exceeds a constrained supply is the opposite of overbuilding.

---

## 35 — The claims that separate them

The two cases disagree about a small number of measurable quantities. Each can be checked with public data as it arrives.

| claim | bear reading | bull reading | where to look | reading in November 2026 |
|---|---|---|---|---|
| economic life of 2025–26 accelerators | rents collapse in years 3–4 | rents stay above running cost for 5–6 years | H100 and B200 contract rents as they age; any further useful-life cuts in filings | H100 contract rents rose 40% from October 2025 to March 2026; one large owner shortened lives in 2025 |
| revenue growth against compute growth | commitments outgrow revenue | revenue outgrows compute | the compute-to-revenue ratio in lab filings, quarter by quarter | Anthropic's compute was 251% of revenue in Q1 2025 and 48% in Q2 2026 |
| utilisation and pricing of capacity | idle capacity and falling on-demand prices | sold-out capacity and rising prices | neocloud disclosures; rental price indices | sold out, prices rising |
| share of revenue funded by vendors' own money | large and growing | a few percent | vendor 10-Qs (equity investments, guarantees); lab prospectuses | equity ~3% of NVIDIA data-center revenue; guarantees under discussion far larger |
| the price of debt | spreads widening, deals failing | investment grade, oversubscribed | new-issue yields on datacenter bonds and SPVs; ratings | first signs of repricing in mid-2026 |
| end-customer value | pilots without return | measurable productivity and revenue | large-sample surveys with stated methods; companies' own disclosures | contested; the most-quoted figure is weak (36) |
| tokens per task against price per token | tokens grow faster, so margins fall | prices fall faster | lab and application gross margins | flat-priced sellers compressing; metered sellers not (Part 7) |

---

## 36 — The "95% of pilots fail" figure

In mid-2025 a report from the NANDA initiative at the Massachusetts Institute of Technology (MIT), *The GenAI Divide: State of AI in Business 2025*, said that about 95% of enterprise generative-AI pilots produced no measurable effect on profit and loss. The figure travelled far beyond what it can support.

**What the study was.**
- A preliminary report by four authors at MIT's Project NANDA, published in July 2025 and covering research from January to June 2025.
- It combined structured interviews with representatives of 52 organisations, survey responses from 153 senior leaders collected at four industry conferences, and a review of more than 300 publicly disclosed initiatives.
- The organisations were not named.
- Success was a measurable effect on profit and loss, within the study's short window, from a pilot that had reached production.

**What it can support.** In early 2025, most custom enterprise projects had not yet shown a measurable financial effect. The study also found that projects bought from specialised vendors succeeded about twice as often as those built internally, about two-thirds against one-third.

**What it cannot support.**
- That generative AI does not work.
- That 95% of AI spending is wasted.
- Any conclusion about the capital spending of Part 4.

**Its critics.**
- A Wharton professor said the methodology and sample size were unclear.
- Another commentator called it a marketing device aligned with the initiative's own agenda.
- MIT temporarily restricted access to the report after its headline spread.

**A larger and better-described survey.** PwC's survey of 4,454 chief executives in January 2026 found that 30% reported revenue increases from AI in the previous twelve months, and 56% no cost or revenue improvement at all. This, too, is a self-report, and it is consistent with slow and uneven returns rather than with either side's headline.

---

*Part 6 ends with the debate reduced to its arithmetic:*
- *The 2026 cohort must earn end customers' payments of roughly \$310–480 billion a year, and the cohorts in service about twice that.*
- *End customers appear to pay \$150–250 billion a year now.*
- *Revenue at the model layer is growing several-fold a year.*
- *Which side is right depends on a short list of observable numbers, and on one, the economic life of the chips, that cannot yet be observed.*

---

# Part 7 — Downstream unit economics (steps 37–39)

Most companies that build with AI buy tokens; they do not sell compute. This part prices what they buy, and shows why the uses that grow fastest — reasoning models and agents — make each sale less profitable for anyone who charges a flat price, even as adoption rises. It discharges objective 7.

```mermaid
sequenceDiagram
    participant U as User
    participant Q as Startup Q (flat plan)
    participant L as Model API (per token)
    U->>Q: one coding task
    loop n model calls
        Q->>L: whole context so far + new tokens
        L-->>Q: output tokens (and reasoning)
    end
    Q-->>U: result
    Note over Q,L: Q pays per token on every call<br/>U pays Q the same each month
```

## Step 37 — Tokens per task: chat, reasoning and agents

> **Dated input:** token prices

### Why

A flat-fare airline is fine while its passengers take short hops. A passenger on a long multi-leg trip costs fuel on every leg. On this airline, each leg also re-flies every previous leg's baggage.

> **Refresher — from M8: the tool loop.** An agent is a model called repeatedly by a **harness**, the ordinary program that sits around the model. On each call the model returns either a tool call or a final answer. The harness runs the tool and appends its result to the conversation. The next call sends the whole conversation again, because the model keeps no state between calls. The loop ends at a final answer or when a step budget runs out. So each call's context is the previous call's context plus one output and one tool result.

> **Refresher — from M5 (§9): prefix caching.** A server that has already computed the attention keys and values for a sequence of tokens can reuse them when a later request begins with exactly the same tokens. Only the new suffix needs the full prefill computation. Providers pass part of the saving on as a cache-read price for the repeated prefix. At the list prices used here that price is \$0.10 per million against \$2 for fresh input, a twentieth.

That is how an agent consumes tokens. An agent calls the model many times to complete one task. Each call sends the whole context so far: the instructions, the files read, the tool results and the model's earlier outputs. A model is stateless between calls; the context is how it remembers. So the input of a task grows with the square of the number of calls.

The other drivers:
- **Reasoning models** add long output before each answer (M6). Output is the most expensive kind of token.
- **Prompt caching** cuts the cost of resending an unchanged prefix (M5 §9). It is the main defence.

Pricing a task as its number of calls times the cost of one chat exchange, the simpler estimate, misses both the square and the cache.

### Operation

$$
I(n) = n\,c_0 + g\,\frac{n(n-1)}{2}, \qquad I_{\text{fresh}} = c_0 + (n-1)\,g, \qquad I_{\text{cached}} = I(n) - I_{\text{fresh}}
$$

$$
\$_{\text{task}} = I_{\text{fresh}}\, p_{\text{in}} + I_{\text{cached}}\, p_{\text{cache}} + n\, o\, p_{\text{out}}
$$

### Terms

- $n$ — model calls in the task
- $c_0$ — tokens in the first call's context: instructions, tool declarations, the task
- $g$ — tokens added per call: the previous output and the tool result it produced
- $I(n)$ — input tokens summed over all calls
- $I_{\text{fresh}}$ — input tokens seen for the first time, processed at the full input price
- $I_{\text{cached}}$ — input tokens read again from the provider's prompt cache
- $o$ — output tokens per call, reasoning included
- $p_{\text{in}}, p_{\text{cache}}, p_{\text{out}}$ — list prices per token for fresh input, cached input and output. A frontier model's list prices in October 2026 were \$2, \$0.10 and \$10 per million. Some providers also charge to write to the cache, which this formula leaves out

### If removed

- **Without the square**, a forty-call task looks like forty chats, \$0.40, and is priced 29 times too low before caching.
- **Without the cache**, it is priced seven times too high.
- Both errors are common in planning.

### Example

Three tasks at the list prices above. The third is the session Startup Q's users run in step 38:
- **Chat:** 2,000 input and 600 output tokens: $0.002 \times 2 + 0.0006 \times 10 = \$0.010$.
- **Reasoning:** 2,000 input and 8,000 output tokens: \$0.084.
- **A long coding-agent session** `[ESTIMATE]`: $c_0 = 20{,}000$, $g = 6{,}000$, $n = 40$, $o = 1{,}500$.

$$
I(40) = 40 \times 20{,}000 + 6{,}000 \times \frac{40 \times 39}{2} = 800{,}000 + 4{,}680{,}000 = 5{,}480{,}000
$$

$$
I_{\text{fresh}} = 20{,}000 + 39 \times 6{,}000 = 254{,}000, \qquad I_{\text{cached}} = 5{,}226{,}000, \qquad \text{output} = 60{,}000
$$

$$
\$_{\text{task}} = 0.254 \times 2 + 5.226 \times 0.10 + 0.06 \times 10 = 0.508 + 0.523 + 0.600 = \$1.631
$$

Without caching the same session costs $5.48 \times 2 + 0.6 = \$11.56$. It uses 2,131 times the tokens of the chat and costs 163 times as much with caching, 1,156 times without.

The square shows as the session lengthens:

| calls $n$ | 10 | 20 | 40 | 80 |
|---|---:|---:|---:|---:|
| input tokens | 470,000 | 1,540,000 | 5,480,000 | 20,560,000 |
| cost with caching | \$0.34 | \$0.71 | \$1.63 | \$4.19 |

*In the repo: `econ/margins.py::agent_task_cost` (build Stage 4).*

---

## Step 38 — Margin compression under a flat price

> **Reconstructed** · **Dated input:** token prices

### Why

An unlimited-flight pass is priced for the passenger who flies a few times a month. It works until the passengers discover that they can fly every day. The fare does not rise, the fuel per passenger does, and the cheaper fuel gets the more they fly.

A product sold at a flat monthly price on top of a per-token cost is that pass:
- **Its revenue per user is fixed.**
- **Its cost per user** is tokens per task times tasks per user times price per token.

When agentic use arrives, tokens per task and tasks per user both rise. The price per token falls, but more slowly. The margin compresses, *because* adoption is rising: the most engaged users are the ones using the expensive tasks.

And usage is concentrated. A few heavy users consume most of the tokens, so the average hides the users on whom the plan loses heavily.

The simpler expectation, that falling token prices widen the margins of products built on them, holds only while tokens per user grow more slowly than prices fall.

### Operation

$$
\mathrm{margin} = 1 - \frac{\sum_j k_j\, \$_{\text{task}, j}}{P_{\text{plan}}}, \qquad \text{compression} \iff \frac{T_B}{T_A} > \frac{p_A}{p_B}
$$

### Terms

- $P_{\text{plan}}$ — the flat monthly price
- $k_j$ — tasks of kind $j$ per user per month; $\$_{\text{task}, j}$ — the cost of one (step 37)
- $T_A, T_B$ — tokens consumed per user in two periods
- $p_A, p_B$ — the price per token in those periods
- **compression** — the margin falls when tokens per user grow by a larger factor than the price per token falls
- **power law** — a distribution in which a small share of users accounts for a large share of the total

### If removed

- **Without this step**, the observation that AI products' margins fall while their usage soars looks like mismanagement. It is the arithmetic of a flat price on a metered cost.

### Example

Startup Q sells a coding assistant at \$40 a month `[ESTIMATE]`.

**Year A:** token prices are twice today's, and the average user runs 300 chats and 3 agent sessions a month:

$$
300 \times \$0.020 + 3 \times \$3.261 = 6.00 + 9.78 = \$15.78, \qquad \mathrm{margin} = 1 - 15.78/40 = 60.5\%
$$

**Year B:** token prices halve, and the average user runs 300 chats and 30 agent sessions:

$$
300 \times \$0.010 + 30 \times \$1.631 = 3.00 + 48.92 = \$51.92, \qquad \mathrm{margin} = 1 - 51.92/40 = -29.8\%
$$

Tokens per task rose 8.8 times, from 57,426 to 506,000 on average, against a price that fell by half. Q now loses money on the average user.

The average hides the distribution. Year B's users:

| share of users | agent sessions a month | cost to serve | margin at \$40 |
|---:|---:|---:|---:|
| 60% | 5 | \$11.15 | 72.1% |
| 30% | 40 | \$68.22 | −70.6% |
| 10% | 150 | \$247.59 | −519% |

The heaviest tenth of users accounts for 47.7% of the cost. A plan priced for the light majority is destroyed by the heavy minority.

The record shows the pattern at real companies:
- Replit's gross margin fell from 36% to 23% in 2025 as AI usage surged.
- Cursor ran negative gross margins on some plans before changing its pricing.
- Among large software firms adding AI features, reported subscription or cloud gross margins slipped over the same period: ServiceNow from 83% to 80.5%, Microsoft Cloud from 69% to 65%, HubSpot from 87.1% to 85.3%.

*In the repo: `econ/margins.py::flat_plan_margin` (build Stage 4).*

---

## Step 39 — What sellers do about it, and the same pressure on the labs

> **Dated input:** pricing changes

### Why

Airlines that sold unlimited passes either withdrew them, capped them, or priced them for the heaviest flyers. The same three responses appear in AI products. So does a fourth that airlines lack: making each leg cheaper to fly.

The responses:
- **Meter the usage.** Charge per token or per task, so revenue rises with cost. This passes the risk to the customer.
- **Cap it.** Include an allowance and charge beyond it.
- **Make each task cheaper:**
  - cache aggressively (step 37);
  - send easy steps to a smaller, cheaper model;
  - compress or clear old context. The context-management techniques belong to M8.

The labs face the same arithmetic on their own flat-rate consumer plans. On their per-token sales they are protected: a lab that bills by consumption sees its revenue grow with the very tokens that raise its costs. That is why the compression of objective 7 falls hardest on whoever sells at a flat price, whether a lab's consumer plan or a startup's subscription.

### Operation

$$
\text{metered: } R = (1 + \mu) \times \text{cost} \;\Rightarrow\; \text{margin} = \frac{\mu}{1+\mu} \text{ whatever the usage}, \qquad \text{capped: } R = P_{\text{plan}} + \max(0,\ \text{cost} - A)(1 + \mu)
$$

### Terms

- $\mu$ — the markup over token cost in a metered price
- $A$ — the cost allowance included in a plan before overage is charged
- **metered** — billed per unit consumed: per token, per credit or per task
- **routing** — sending each request to the cheapest model that can handle it

### If removed

- **Without the responses**, the compression of step 38 looks permanent. In fact sellers are repricing.
- **The lab-side mirror is lost.** Labs' metered revenue is protected; their flat plans are not.

### Example

Startup Q's Year B user costs \$51.92 a month (step 38):
- **Metered at a 30% markup:** that user pays \$67.49, and Q's margin is $0.3/1.3 = 23.1\%$ for every user, light or heavy.
- **Capped:** with a \$40 plan that includes \$30 of usage, the heavy user pays $40 + (247.59 - 30) \times 1.3 = \$322.87$.

The 2026 record:
- **GitHub.** It moved every Copilot plan to usage-based billing on 1 June 2026. Plans include monthly credits equal to their price, at \$0.01 per credit, consumed by input, output and cached tokens at each model's published API rate. GitHub said the change followed the rise of agentic, multi-step sessions.
- **OpenAI.** In April 2026 it moved its Codex coding product from per-message pricing to token-based credits.
- **Cursor.** Its \$20 plan includes \$20 of model usage.
- **Replit.** It moved to effort-based pricing, up to about \$2 for a complex task.
- **Anthropic.** It moved its enterprise billing to per-token pricing in April 2026.

On the lab side the two kinds of sale diverge. Anthropic's revenue is 80% consumption-based, and its reported gross margin rose while its usage soared (step 29). OpenAI, with a larger consumer subscription business and a large free tier, reported a falling adjusted gross margin over 2025.

*In the repo: `econ/margins.py::metered_margin`, `capped_revenue` (build Stage 4).*

---

*Part 7 ends with Startup Q:*
- *A 60% margin became −30% in a year in which token prices halved.*
- *The tenth of its users running agents all day account for nearly half its cost.*
- *Like the rest of the industry, it is moving from a flat price to a meter.*

---

# Common misconceptions

**"Electricity is the main cost of AI."** Electricity and cooling together are about 8% of the cost of a GB200 hour. Capital is nearly nine-tenths: the chips, the building, and the cost of the money that paid for them (step 21). Power binds the buildout through availability, the grid connection (step 9), not through its price.

**"A training run is what a model costs."** The final pretraining run is a few percent of a frontier lab's compute bill. Research compute is typically eight to ten times the final runs, and serving is now about as large as everything else combined (steps 3–5). A headline training cost that excludes experiments describes one run, not a model.

**"Pretraining is still where the compute goes."** On the evidence available, post-training by reinforcement learning has grown to match or exceed pretraining in several developers' recent models. Serving has grown faster than either. Both claims rest on reconstructions and a modelled estimate, not on disclosures (steps 2 and 5).

**"An accelerator lasts as long as it works."** It is economically useful while its hours sell for more than its running cost, and that is decided by how fast newer hardware pulls down rents, not by wear (step 15). The accounting life is a disclosed estimate, and the largest owners currently disagree about it by up to a year.

**"Longer depreciation lives are fraud," or "longer lives are obviously right."** Both assume the answer. The life is an estimate of economic life, applied going forward and audited. It is right if rents hold in years four to six and wrong if they do not. No 2025-generation accelerator has reached year four (steps 15 and 25).

**"The rental price is the cost."** A reserved contract price includes the owner's margin and a payback period chosen by the owner. At Lab K's \$3.00 that period is about three years. On-demand list prices are set by scarce leftover capacity and run three times higher. Neither is the economic cost, which is about \$2 an hour at a hyperscaler's cost of capital with every hour sold (step 22).

**"A lab's compute is its capital expenditure," or "it is all cost of goods sold."** A lab that rents has almost no capital expenditure; its compute is an operating cost. Only serving paying customers is cost of revenue. Training and research are R&D, and free users and channel fees sit in sales and marketing. Reported gross margin covers the first slice only (step 29).

**"A run-rate is annual revenue."** It is a recent period multiplied up, by a method each company chooses: 28 days times 13, four weeks times 12, gross or net of partners. The same four weeks can produce figures 8–20% apart (step 28).

**"Circular financing means the revenue is fake," or "it means nothing."** The chips are built and the contracts are paid. What the loop changes is how much of the observed demand began as the seller's own money, and who loses twice if a customer fails. On disclosed equity investments that share is a few percent of the largest vendor's revenue. The guarantees under discussion are much larger (step 27).

**"95% of AI projects fail."** One preliminary study of 52 interviews and 153 conference survey responses found that most enterprise pilots had shown no measurable profit-and-loss effect within a short window in the first half of 2025. It does not show that the technology fails, or that the capital spending is wasted (step 36).

**"Falling token prices make AI products more profitable."** Only if tokens per user grow more slowly than prices fall. Agentic use resends a growing context on every call, so its input grows with the square of the number of calls. A flat-priced product can go from a 60% margin to a loss in the year its token prices halve (steps 37–38).

**"Capex can be compared directly with revenue."** One is a stock bought once and used for years; the other is a flow earned every year. The comparison that means something is the annual cost of a year's cohort, grossed up for the owners' margin and the labs' compute share, against what end customers pay (step 32).

---

# Summary

1. A frontier lab's compute demand has four drivers: final pretraining runs, reinforcement-learning post-training, experimentation and serving. For a lab like Lab K they come to roughly 2%, 4%, 44% and 50% of a \$19.6 billion bill, each with wide error bars, because no lab discloses the split.
2. A final training run costs $6ND$ FLOPs divided by the hardware's peak rate and its achieved utilisation, times the price of an hour. Utilisation alone moves the cost by a factor of three.
3. Reinforcement learning costs more than its FLOPs suggest, because every training example must first be generated, a memory-bandwidth-bound activity running at low utilisation. A quarter of its FLOPs can take more than half its hours.
4. Experimentation is reconstructed as reported research compute minus estimated final runs. Final runs have been 10–23% of research compute at the three developers for which it can be measured.
5. Serving cost is users times tasks per user times tokens per task times cost per token. It grows much faster than users when tokens per task rise, as they do with reasoning models and agents.
6. A datacenter is a machine for delivering power to racks and removing the heat. A 72-GPU rack of the 2026 generation draws about 130 kW, too much for air cooling, so these racks are liquid-cooled at a PUE near 1.15.
7. The grid connection is the longest serial step in building a datacenter: about 40 months to an interconnection agreement in PJM, plus two to three years for large transformers, against about two years for the building. That is why it binds the buildout.
8. Only pretraining and the update stage of reinforcement learning need one tightly coupled campus. Serving and most experiments, over nine-tenths of a lab's compute, can be placed wherever power can be had.
9. Labs mostly rent compute from hyperscalers and neoclouds under long commitments, because the owners have a lower cost of capital and can build sooner, and because renting leaves the risk of obsolescence with the owner.
10. The cost of a GPU-hour is capital spread over a useful life, plus the cost of the money, plus energy with its cooling overhead, plus upkeep, all divided by the share of hours sold. For a GB200 at 8% and 80% utilisation that is about \$2.41, of which 89% is capital.
11. The two inputs that move the hour's cost most are the useful life of the chips and the share of hours sold. Electricity price and PUE are near the bottom of the ranking.
12. A rental contract's price implies the owner's view of economic life. A neocloud renting a GB200 at \$3.00 an hour is paid back in about three years, against the five to six years in owners' depreciation schedules.
13. Depreciation spreads capital spending into profit slowly, so reported profit can rise while free cash flow turns negative. The assumed life changes reported profit on the 2026 server cohort by about \$70 billion a year between three and six years.
14. The buildout is increasingly financed with debt: special-purpose vehicles for buildings and loans against rental contracts for chips. The risk sits where the debt runs longer than the rent that pays it.
15. Vendor financing returns part of an investment to the vendor as revenue, about 28 cents per dollar the lab spends on new compute in the running example. Disclosed equity investments are a few percent of the largest vendor's revenue; the guarantees under discussion are far larger.
16. A renting lab's compute is an operating cost. Serving paying customers is cost of revenue, research is R&D, and free serving and channel fees are sales and marketing. Anthropic's first-half 2026 margin is 85% reported, about 65% with free serving and channel fees, and 45% with all compute.
17. Run-rates are annualised recent revenue by each company's own method, and the methods differ by enough to explain gaps of tens of billions of dollars between reports.
18. One year's AI capital spending of about \$550 billion requires end customers to pay roughly \$310–480 billion a year over its life, depending on the chips' useful life. Two cohorts in service require about twice that. End customers appear to pay \$150–250 billion a year now, and the gap's fate depends on revenue growth and on value earned outside AI products. `[CONTESTED]`
19. The bubble question reduces to a short list of observable quantities: the rents of ageing accelerators, revenue growth against compute commitments, utilisation, the share of revenue funded by vendors, the price of debt, measured end-customer value, and tokens per task against price per token.
20. Agentic and reasoning use compresses the margin of anything sold at a flat price. Tokens per task rise faster than the price per token falls, and the heaviest users dominate the cost. Metered sellers, including labs billing per token, are protected, which is why 2026 saw the industry move from flat plans to meters.

---

# Reading

Ordered by value. "Before the drill" marks what the exercises draw on.

1. Anthropic, PBC. *Form S-1 Registration Statement*. 26 October 2026 (amended 2 November 2026). https://www.sec.gov/Archives/edgar/data/0002130357/000162828026067168/anthropicpbc-sx1.htm
   Read the statement of operations, the functional expense note, the revenue note (consumption versus subscription, marketplace share), the run-rate definition and the compute-commitment disclosures: the first audited accounts of a frontier lab. Very long; the financial sections are about 40 pages. **Before the drill.**
2. Epoch AI. *AI datacenter cost breakdown*. 14 May 2026. https://epoch.ai/data-insights/ai-datacenter-cost-breakdown
   The capital and annual cost of a 1 GW GB200 facility, and the sensitivity to useful life, against which Part 4A is cross-checked. Short. **Before the drill.**
3. Denain, J.-S., and Wu, C. (Epoch AI). *Final training runs account for a minority of R&D compute spending*. 23 March 2026. https://epoch.ai/gradient-updates/r-and-d-vs-training-compute
   The method of step 3 applied to OpenAI, MiniMax and Z.ai, with its utilisation assumptions and confidence intervals. About 15 minutes. **Before the drill.**
4. You, J. (Epoch AI). *Most of OpenAI's 2024 compute went to experiments*. 10 October 2025. https://epoch.ai/data-insights/openai-compute-spend
   The original split of a frontier lab's compute into R&D and inference, and its sources. Short.
5. Cahn, D. (Sequoia Capital). *AI's \$600B Question*. 20 June 2024. https://sequoiacap.com/article/ais-600b-question/ — and its update in *Why AI Labs Are Starting to Look Like Sports Teams*, June 2025. https://sequoiacap.com/article/why-ai-labs-are-starting-to-look-like-sports-teams
   The rough revenue-requirement rule of step 32, read for its weaknesses as well as its point: what doubling chip revenue twice assumes about life and margin. Short. **Before the drill.**
6. MIT Project NANDA (Challapally, A., Pease, C., Raskar, R., Chari, P.). *The GenAI Divide: State of AI in Business 2025*. July 2025. https://webberwentzel.com/News/Documents/2025/MIT1757411281972.pdf
   Read the methodology page first, then decide what the 95% figure supports. 26 pages. **Before the drill.**
7. Zhang, M. (CFA Institute, Enterprising Investor). *I Tried to Prove AI Was a Bubble. The Evidence Made Me More Bullish*. 4 November 2026. https://rpc.cfainstitute.org/blogs/enterprising-investor/2026/i-tried-to-prove-ai-was-a-bubble
   A current bull case that still flags financing links and cash conversion. Read against item 8. About 15 minutes.
8. Tully, S. (Fortune). *The hidden menace behind Big Tech's AI arms race: Meta, Amazon, and others are spending billions on hardware that's worthless in 3 years*. 15 April 2026. https://fortune.com/2026/04/15/data-centers-hyperscalers-spending-billions-on-hardware-thats-worthless-in-3-years/
   The bear case on economic life, argued by Research Affiliates' chief executive from H100 rental returns by year of age. Read it as the case against step 15's five-to-six-year lives. Short.
9. Hyperscaler filings: Alphabet, Amazon, Microsoft and Meta Form 10-K (latest fiscal year) and Form 10-Q (third quarter of 2026), found on SEC EDGAR by company name.
   Read the capital expenditure line, the property-and-equipment note with its useful lives, and free cash flow. A URL is not given because the search pages could not be checked from here. **Before the drill**, for exercise 3.
10. Carbon Direct. *Analysis of power grid interconnection queues in PJM and ERCOT*. 14 May 2026. https://www.carbon-direct.com/press/carbon-direct-releases-new-analysis-of-power-grid-interconnection-queues-pjm-ercot
    The queue times behind step 9. Short.

---

# Objectives coverage

| # | Objective | Discharged by |
|---|---|---|
| 1 | Decompose compute demand into four drivers and estimate the shares | Steps 1 (pretraining), 2 (reinforcement learning), 3 (experimentation), 4 (serving), 5 (decomposition with error bars and real breakdowns) |
| 2 | What a datacenter physically is; why grid interconnection binds | Steps 6 (power chain, campus sizing), 7 (cooling, PUE), 8 (coupling and siting), 9 (time to power, the serial schedule) |
| 3 | Bottom-up dollars per accelerator-hour | Steps 12–21 (capital, depreciation, economic life, financing, power, cooling overhead, upkeep, utilisation, assembly and cross-checks); 22 (against market); 23 (to tokens) |
| 4 | Lab revenue models; why compute is cost of revenue, not capex | Steps 10–11 (who owns, why labs rent); 24 (capex and opex in the accounts); 28 (revenue lines, run-rates); 29 (where compute lands); 30 (token margin against software margin) |
| 5 | The circular-financing critique and rebuttal | Steps 26 (debt and vehicles); 27 (the loop in dollars, critique and rebuttal); sections 33–35 |
| 6 | Capex against revenue with error bars; both sides of the bubble | Steps 25 (depreciation at scale); 31 (layered revenue, error bars); 32 (revenue requirement); sections 33 (bear), 34 (bull), 35 (separating claims), 36 (the 95% figure) |
| 7 | Why agentic and reasoning usage compresses gross margin | Steps 4 (tokens per task), 30 (marginal cost), 37 (tokens per task, the square), 38 (flat-price compression), 39 (responses, the lab-side mirror) |

---

# Sources and numbers

Every load-bearing number, with its source, date and boundary. Numbers computed from the running example's declared inputs are consequences of those inputs, not measurements, and are reproduced by the build. Figures from secondary reporting are marked as such.

**Lab K and Campus C (declared inputs, all `[ESTIMATE]`).** \$3.00 per GPU-hour contract price; \$40B revenue; flagship $N = 3\times10^{11}$ active parameters, $D = 2.5\times10^{14}$ tokens; RL rollouts $T = 2\times10^{14}$ tokens; MFU 0.35 (training), 0.10 (generation); R&D compute \$9,800M; serving throughput 1,200 output tokens/s/GPU at fleet utilisation 0.6; token cost weights 0.1 (fresh input) and 0.01 (cached); task mix and usage as in step 4; 1,000 racks; 1.8 kW per GPU; PUE 1.15; rack \$3.5M; facility \$13M per MW; lives 5 and 14 years; costs of capital 7–15%; electricity \$0.0871/kWh; idle draw 30%; other operating cost \$300/kW-year; utilisation 0.8; free tier 20% of serving; marketplace share 48% at a 20% fee; vendor share of rack 0.75; Startup Q at \$40/month. Choices are calibrated to the sources below.

**Part 1.**
- GB200 peak 2,500 TFLOP/s dense BF16 (5,000 FP8) per GPU: SemiAnalysis InferenceX chip page, and NVIDIA's rack specification (360 PFLOPS FP16/BF16 per rack *with sparsity*, so 180 dense). Checked November 2026.
- Contract and cost rates: reported three-year B200 contract ~\$3.09/h (secondary reporting of the Tencent–Oracle deal comparison, 2026). SemiAnalysis AI Cloud TCO rates \$1.86 / \$2.26 / \$2.60 per GB200 hour (InferenceX page, checked November 2026). On-demand list: AWS \$10.582 per accelerator-hour (P6e-GB200 Capacity Blocks, 7 October 2026, via Spheron), CoreWeave \$10.50, GMI from \$8.00, fal \$5.89–9.99.
- MFU assumptions 0.15–0.35 (pretraining) and 0.05–0.20 (RL): Epoch AI, 23 March 2026. M3's 35–45% for good large runs `[ESTIMATE]`.
- GPT-4.5 final run ~\$400M, OpenAI 2024 compute ~\$7B (R&D ~\$5B, inference ~\$2B; chart \$4.5B and \$1.8B): Epoch AI, 10 October 2025. OpenAI R&D compute ~\$9B in 2025 (projected): Epoch AI.
- Final-run shares 9.6% (OpenAI 2024), 12.3% (Z.ai), 22.6% (MiniMax; 12.2% excluding Hailuo): Epoch AI, 23 March 2026. R&D compute \$216M (Z.ai) and \$141M (MiniMax) as reported in secondary summaries of the same piece.
- OpenAI 2025 compute roughly even between R&D and inference: Epoch AI Chip Users explorer, 9 September 2026.
- DeepSeek-R1 RL ~147,000 GPU-hours against 2.8M for V3 pretraining: Lambert, *Reinforcement Learning from Human Feedback* (2026 edition, arXiv:2504.12501), citing DeepSeek. DeepSeek-V3 \$5.576M final run at \$2/GPU-hour, excluding prior research and ablations: DeepSeek-V3 technical report, December 2024.
- Reflection AI: 6,000 GB300 for pretraining (~12 days), a little over 10,000 for RL over four weeks: chief executive on the No Priors podcast, 9 October 2026, via FourWeekMBA. Cursor Composer 1.5 post-training exceeding pretraining: Cursor blog, a vendor statement.
- SemiAnalysis compute mix (OpenAI + Anthropic, 4Q26E): pretraining 7%, post-training/RL 55%, inference ~38%: modelled and paywalled, known here through OfficeChai and FourWeekMBA reports. `[ESTIMATE]`
- OpenAI inference ~\$2B (2024), \$8.4B (2025), \$14.1B projected (2026); adjusted gross margin 40% (2024), 33% (2025), target 46%: The Information, via Sacra and secondary reports. Unaudited.

**Part 2.**
- GB200 NVL72 ~120 kW nominal; next generation 180–220 kW; open rack standard 250 kW: NVIDIA and SemiAnalysis via secondary reports; OCP 2026 via Spheron.
- ERCOT all-time peak 91,134 MW, 22 July 2026: ERCOT Monthly Operational Overview, July 2026; EIA, 3 August 2026. Large-load queue ~474 GW (June 2026), ~90% datacenters: ERCOT figures via DC Hub. Approved-to-energise 9,456 MW, peak draw 4,316 MW (August 2026): ERCOT Monthly Operational Overview, August 2026. 2030 load 138 GW adjusted against 208 GW reported: ERCOT via Utility Dive / Ascend Analytics, August 2026. Moratorium on new datacenter interconnections: American Public Power Association citing EIA, September 2026.
- Meta Hyperion ~2 GW; Colossus 1 >220,000 GPUs, >300 MW: Bisnow and secondary reporting.
- Uptime Institute 2025 average PUE 1.54 (n = 681), unchanged six years; average rack density under 8 kW (2024 survey). Hyperscale liquid-cooled 1.10–1.15: secondary compilations of operator disclosures.
- Interconnection agreement waits 25 months national, 20 ERCOT, 40 PJM; federal target 8–11 months: Carbon Direct, 14 May 2026. Boundary: generation queues.
- Large power transformers 128 weeks average, generator step-up 144 weeks: Wood Mackenzie survey via secondary reporting. GE Vernova gas-turbine backlog 100 GW (Q1 2026). Chevron–Microsoft Pecos 20-year agreement (June 2026). Building ~2 years: secondary reporting.
- NVLink 1.8 TB/s per GPU: NVIDIA. Scale-out 400–800 Gb/s per GPU `[ESTIMATE]`.

**Part 3.**
- Anthropic commitments (Amazon ≥\$110B, May 2026–April 2036; Microsoft ≥\$44.9B, November 2026–May 2033; TPU \$125–150B, 2028–2031; SpaceX.AI up to \$120.5B through 2029 with a 90-day exit after early 2027; some pay-regardless): Form S-1, 26 October 2026, via FourWeekMBA, Fortune and CNBC. Totals: ~\$417B (CNBC) and \$542–567B (Fortune); not reconciled here.
- Google paying SpaceX \$920M/month, October 2026–June 2029: SpaceX filing via Business Insider. Blue Owl 80% of Hyperion: secondary reporting.

**Part 4A.**
- Rack price \$3.1M (hyperscaler) to \$3.9M (all-in): SemiAnalysis GB200 TCO via secondary compilation; ~\$3M (HSBC, May 2024; Barron's). \$5.9M including physical infrastructure: analysis reported by Investing.com, October 2025.
- Facility \$11–20M per MW: JLL and Cushman & Wakefield benchmarks via secondary reporting, 2026. Epoch 1 GW: \$38B capex, \$8.5B/year TCO, servers ~\$5B/year, energy ~\$0.6B, opex ~\$0.9B, lives 5 and 14 years, 3-year life → ~\$12B and 7-year → ~\$7B: Epoch AI, 14 May 2026.
- Useful lives: Alphabet generally 6 (10-K 2025); Microsoft 2–6; Oracle 6; Meta 5.5 for most servers from January 2025 (−\$2.92B depreciation); Amazon 5 for a subset from January 2025 (+\$1.4B), and 5 → 6 in 2024 (−\$3.2B); Alphabet 4 → 6 in 2023 (−\$3.9B); Microsoft 4 → 6 in fiscal 2023 (+\$3.7B operating income): company filings, compiled by secondary sources. Microsoft buildings 15 → 25 years from fiscal 2027: earnings call, 29 July 2026.
- A100 \$4.10/h at AWS launch (2020); H100 one-year contract ~\$1.70 (October 2025) to ~\$2.35 (March 2026): SemiAnalysis rental index via IntuitionLabs. Neocloud "largely sold out" for 2026: CoreWeave chief financial officer, Q1 2026, via Spheron.
- Electricity \$0.0871/kWh: US industrial retail average, EIA, May 2026, via theCUBE Research.

**Part 4B.**
- Alphabet Q3 2026: capex \$51.4B, operating cash flow \$42.3B, free cash flow −\$9.1B, ~\$29B notes, \$12.4B stock, depreciation 16% of capex, operating income +30%: earnings release, 28 October 2026, via PPC Land and Beancount.
- 2026 server cohort ~\$425B: Data Gravity analysis. Burry \$176B (November 2025). Morgan Stanley >\$680B over four years: via Uniqus.
- Hyperion \$27.3B debt, \$2.45B equity, 2049 maturity, investment grade: Bisnow, High Yield Harry. El Paso \$12.5B, yields above 7%: IFR and Capacity, July–August 2026. Leases \$1.2T, \$820B not yet on balance sheets: a ratings agency via IFR. Oracle ~\$43B debt, BBB-: Capacity. CoreWeave-tied \$4B project without third-party lenders: Business Insider via Startup Fortune. \$400B bonds 2026: Morgan Stanley via City AM. 14.5% of the investment-grade index: JPMorgan via City AM.
- NVIDIA Q2 fiscal 2027: revenue \$96.2B, data center \$89.0B, gross margin 75.0%, \$42.4B into equity securities over the half, Q3 guide \$108B, partnerships to mobilise >\$500B (memoranda): NVIDIA release, 26 August 2026, via Unite.AI and others. \$250B guarantee and \$350B financing under discussion: WSJ and Bloomberg via Axios, July 2026. \$100B letter of intent (September 2025) and \$30B investment: FT and secondary reporting. Amazon up to ~\$33B in Anthropic: secondary compilations.

**Part 5.**
- Anthropic revenue 2025 \$4,585M; H1 2026 \$16,286M (consumption \$13,064M, subscription \$3,222M); ~48% through cloud marketplaces; run-rate = 13 × trailing-28-day consumption + 12 × monthly subscriptions: Form S-1. H1 2026 costs by nature: compute and infrastructure \$8,945M, personnel \$3,152M, sales, marketing and partnerships \$3,168M, other \$1,714M, operating loss \$693M: Form S-1. By function: cost of revenue \$2,380M, R&D \$9,741M, S&M \$3,808M, G&A \$1,050M: S-1 functional note via sec-api and CNBC. Nine months: revenue \$33,242M, cost of revenue \$4,812M: S-1/A via FourWeekMBA. Q2 operating income \$974M on \$11,555M. Channel fees ~\$2.7B and free-tier compute ~\$0.6B: analyst readings (This Is Not Investment Advice; Business Model Innovation), not disclosed lines. Compute 251% of revenue (Q1 2025), 48% (Q2 2026): S-1 quarterly data via secondary calculation.
- OpenAI run-rate ~\$50B (FT/Bloomberg, October 2026) against ~\$70B (Axios, September 2026); four weeks × 12 method: The Information via GMT8 Press.
- Epoch's ~30% OpenAI gross margin: *Can AI companies become profitable?*, revised 6 March 2026.

**Part 6.**
- Capex guidance \$720–745B (midpoint ~\$730B) for 2026; ~\$410B in 2025: company guidance, July–October 2026, via Walnut, Yield Theory and Analysis Atlas.
- AWS \$46.0B in Q3 2026 (+39%), \$184B run-rate, backlog \$578B; Azure >\$100B fiscal 2026, +48% in fiscal Q1 2027; Microsoft AI >\$37B run-rate (April 2026); Microsoft commercial RPO \$627B; Copilot 30M paid seats; Google Cloud \$30.7B (+103%), backlog \$513.9B (Q2 10-Q): company releases, via Unite.AI, CIO Dive, Converge Digest, FourWeekMBA.
- Cahn: \$200B (September 2023), \$600B (June 2024), ~\$840B (June 2025, conditional on NVIDIA reaching ~\$210B run-rate): Sequoia Capital.
- MIT NANDA: 52 interviews, 153 survey responses at four conferences, 300+ public initiatives, January–June 2025; vendor-bought ~67% against internal ~33% success: the report, July 2025. Critiques: Werbach and Jaokar via GovInfoSecurity; restricted access via Studio Alpha. PwC CEO Survey January 2026 (4,454 executives): via Sista.ai.
- AI share of capex 0.6–0.9 `[ESTIMATE]`; end-customer AI revenue \$150–250B `[ESTIMATE]`.

**Part 7.**
- Token prices \$2 / \$0.10 / \$10 per million (input / cache read / output): Claude Sonnet 5.5 list price, checked 26 October 2026 (M5 `prices.json`).
- GitHub Copilot usage-based billing from 1 June 2026, AI Credits at \$0.01, Pro \$10 including \$10 of credits, Pro+ \$39 including \$39: GitHub blog, 27 April 2026. Codex token-based credits (2 April 2026), Cursor \$20 plan with \$20 of usage: via DEV Community. Replit effort-based pricing up to ~\$2 per task: via Tian Pan. Anthropic enterprise per-token billing (April 2026): Implicator.
- Replit gross margin 36% → 23% (2025); Cursor negative on some plans; ServiceNow 83% → 80.5%, Microsoft Cloud 69% → 65%, HubSpot 87.1% → 85.3%: I/O Fund compilation of company reports.

---

# Next chapter

M13 — Labs & the Ecosystem: who builds the models whose compute this chapter priced, how they differ technically rather than rhetorically, and how a frontier lab is organised inside.
