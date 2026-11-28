# M15 — Society & Policy

**Abstract.** A model that works is not yet a product that can ship. Between the two sit constraints that no training run touches. The labour market decides who uses the product and who it displaces, and the evidence on that is thinner and stranger than the headlines. Regulators sort products by what they are used for and sort models by how much compute trained them. Export controls decide which chips and which models cross which borders. Copyright law and a young licensing market decide what the training data cost and what it may still cost. The structure of the industry decides who holds power over all of it. Then the human factors: once a product exists, how people actually lean on it — trusting it too much, losing the skill it replaced, attaching to it — changes what should have been designed in the first place. This chapter takes each constraint in turn, separates what has been measured from what has been asserted, and applies every one of them to a single stand-in application.

**Why this matters.** Most of what decides whether an AI product can be sold in a given market, to a given customer, for a given use, is settled outside the model. A builder who knows the obligations attached to a use case can design for them from the first day instead of retrofitting them under deadline. A builder who knows which labour and human-factors claims are measured can tell a real risk from a slide.

**What you will be able to do**

1. Distinguish measured labour effects from forecast labour effects and cite the actual empirical studies.
2. Summarise EU AI Act obligations by risk tier and identify which apply to a given system.
3. Describe the US federal and state patchwork, China's posture, and the export-control regime.
4. Describe the state of training-data copyright and licensing litigation and what it means for anyone building on these models.
5. Articulate the concentration-of-power argument and its strongest rebuttal. `[CONTESTED]`
6. Name the main human-factors effects — trust miscalibration, automation bias, deskilling, over-reliance, parasocial attachment — and say how each changes product design.

**Prerequisites.** M2 (how a token is sampled), M3 (training compute, $C \approx 6ND$; the corpus funnel), M4 (distillation and the open-weight lag), M5 (why a decode step is bound by memory bandwidth), M7 (what an error rate measured on an evaluation set means, and its confidence interval). Results from M9, M10, M12, M13 and M14 are restated in refreshers where they are used.

**Scope boundary.** Not covered here: the incident record, dangerous-capability evaluation and lab safety frameworks (M9); the economics of datacenters, capital and margins (M12); per-lab strategy and the open-weight ecosystem in detail (M13); adoption data as an input to company formation (M14); definitions of general intelligence and the contracts that reference them (M16). The real application this chapter audits is built in M10; here a declared stand-in takes its place.

---

## The short version

```mermaid
flowchart LR
    A[A working model] --> B[A product]
    B --> C{Can it ship<br/>here, for this use?}
    R[Regulation<br/>by use and by compute] --> C
    X[Export controls<br/>chips and models] --> C
    D[Data rights<br/>litigation and licences] --> C
    C --> U[In use]
    U --> L[Labour effects]
    U --> H[Human factors]
    U --> I[Information ecosystem]
    H -.design changes.-> B
    P[Market power<br/>who owns the inputs] -.shapes.-> R
    P -.shapes.-> D
```

A model becomes a product, and the product meets rules before it meets customers. The rules sort it two ways. The first is by what the product is used for: the same software is lightly regulated when it answers questions about documents and heavily regulated when it decides who gets a job interview. The second is by how much computing went into training the model underneath: past a line, the model's maker owes regulators evaluations and reports, whatever the model is used for. The line is a proxy, and an arbitrary one.

Separately, governments control which chips, and occasionally which models, can be exported and to whom. The chip rules are partly security policy and partly trade policy. In June 2026 the same export authority was used to take two frontier models offline for foreign users for eighteen days.

The training data have their own unresolved bill. Courts have so far split on whether training on copyrighted work is lawful. The largest payout to date was for how books were acquired, not for training on them. A licensing market is forming in the gap, with most prices undisclosed.

Once the product is in use, three things follow. Its effects on work show up first in who gets hired, not in who gets fired, and the evidence is still early and disputed. People lean on it in predictable ways: they trust it past its accuracy, they stop checking, and the skill it assists can erode, so that the fallback when the tool fails is worse than before the tool arrived. Each of these is a design problem with a design answer. Synthetic content floods the information ecosystem, but the measured effect on elections so far is small, and provenance tools each fail in a different way.

Behind all of it sits a question of power: a few firms own most of the compute, cloud and capital the field runs on. Whether that concentration is durable is disputed, with real evidence on both sides.

---

## The system: one product among its constraints

The chapter treats a shipped AI product as a building and the constraints on it as the permit process and everything that happens after the doors open. This is the chapter's one analogy. The product is the building. The model inside is a prefabricated frame bought from a manufacturer. The company that assembles the building and puts its name on it is the builder, and whoever runs it day to day is the occupier. The constraints are the code, the customs house, the title to the materials, the trades, and the behaviour of the people inside.

```mermaid
graph TD
    subgraph Inputs
        DR[Data rights<br/>title to the materials]
        EC[Export controls<br/>the customs house]
        MP[Market structure<br/>who owns quarries and cranes]
    end
    subgraph Permit
        RU[Regulation by use<br/>occupancy class]
        RC[Regulation by compute<br/>height trigger]
        RJ[Jurisdiction<br/>which city's code]
    end
    subgraph InUse[In use]
        LA[Labour<br/>the trades and apprentices]
        HF[Human factors<br/>how occupants behave]
        IE[Information ecosystem<br/>the inspection stamp]
    end
    PR[The product] --> RU
    PR --> RC
    RJ --> RU
    RJ --> RC
    DR --> PR
    EC --> PR
    MP --> DR
    MP --> EC
    RU --> InUse
    HF -.redesign.-> PR
```

**The product and its roles.** Every obligation in this chapter attaches to a role, not to a company. The **provider** builds or commissions an AI system and places it on a market under its own name. The **deployer** uses that system in its own operations. The maker of the underlying model is a third role. One firm can hold all three, or each can sit with a different firm. *If ignored:* a firm complies with the wrong set of duties. A typical case is an application builder that assumes the model vendor's compliance covers it, when the duties attached to the application's use fall on the builder.

**Regulation by use.** Regulators that sort by use ask what the system does to people: whether it screens job applicants, scores credit, answers questions, or generates images. The heavier the consequence for a person, the heavier the duty. *If ignored:* identical code ships into a use that requires a conformity assessment it never had.

**Regulation by compute.** A second, independent sort applies to the model rather than the product. A model trained with more than a fixed number of floating-point operations is presumed capable enough to owe extra duties. *If ignored:* a builder that substantially modifies a model can inherit the model maker's duties without noticing.

**Jurisdiction.** The European Union (EU) has one horizontal statute. The United States (US) has a federal executive branch pushing against its own states, and states writing their own laws. China has a stack of targeted administrative measures. *If ignored:* a product compliant at home is non-compliant at its first foreign customer.

**Export controls.** National rules on which chips, which equipment, and in one 2026 case which deployed models may cross a border or be accessed by foreign nationals. *If ignored:* the supply of compute, or access to a model the product depends on, disappears on a government's timetable rather than the builder's.

**Data rights.** Whether the training data were lawfully obtained and used, and what licences now cost. *If ignored:* liability sits upstream in the model maker's corpus and can reach the product through injunctions, output-side claims, or a vendor's withdrawal of a model.

**Market structure.** Who owns the compute, the clouds, the capital and the distribution that every product depends on. *If ignored:* a product's costs, terms and continuity are set by a supplier with no competitor.

**Labour.** The occupations whose tasks the product performs, and the evidence on what has happened to them. *If ignored:* forecasts get mistaken for measurements, in either direction, and plans get built on them.

**Human factors.** How people actually use the product: how much they trust it, whether they check it, what happens to their own skill, and whether they attach to it. *If ignored:* the product's measured accuracy is not the accuracy the human-plus-product system delivers, and the gap is a design defect.

**Information ecosystem.** What synthetic content does to the shared record, and which labelling and provenance tools exist. *If ignored:* outputs leave the product unmarked into a world that increasingly legally requires marking.

### The stand-in application: Docent

The curriculum's audit target is the application built in M10, which does not exist yet. In its place, the chapter uses a declared stand-in. It is the first of the curriculum's own M10 options, document question-answering over a public corpus, and it is written here as a system card. A **system card** is a short document stating what a system is, what it is built from, how it is used, and how well it performs.

> **Refresher — from M10: the retrieval stack.** An application can change what a model is told (the prompt), what it can see (retrieval), how it behaves (fine-tuning), or who controls the sequence of steps (an agent). Retrieval runs in two stages. An **embedding model** is a network trained contrastively to map related texts to nearby vectors, so a whole corpus can be searched by vector similarity; it reads query and document separately, which makes it fast (a **bi-encoder**). A **reranker** reads the query and each candidate document together (a **cross-encoder**), which is far more accurate and far too slow to run over a whole corpus. So the embedding model narrows the corpus to a shortlist and the reranker orders the shortlist. Retrieval quality and answer quality are measured separately, because each fails on its own.

| Field | Docent |
|---|---|
| Builder | A 30-person company established in Amsterdam; customers in the EU and the US |
| What it does | Answers questions about a corpus of 12,000 public product-safety and technical-guidance documents, citing the passages it used |
| Architecture | Retrieval: an embedding model plus a reranker selects passages; a frontier language model bought through an **application programming interface (API)** writes the answer. Not an agent: the sequence of steps is fixed |
| Fallback model | A 70-billion-parameter open-weight model, trained by its maker on 15 trillion tokens, fine-tuned by the builder on 200 million tokens of its own question-answer pairs |
| Usage | 40,000 queries a month |
| Measured quality | 30 wrong answers out of a 500-question evaluation set: 6% error, 95% interval 4.2%–8.4% (computed in §6) `[declared for this chapter]` |
| Variant V1 | The same engine licensed to an employer's human-resources (HR) team, which uses it to rank job applicants' curricula vitae (CVs) against a job description |
| Variant V2 | The same engine deployed by a municipality as a public information chatbot that answers residents' questions about local rules; it makes no decision about anyone |

Docent's sizes are chosen for arithmetic, not taken from any company. V1 and V2 exist to show that classification follows the use, not the code: the three share every line of software.

---

## §1 Labour: what has been measured versus what has been projected

Two kinds of number circulate about AI and work, and they answer different questions. An **exposure study** asks which tasks a model could, in principle, speed up. It says nothing about whether anyone will deploy the model, whether employers will hire fewer people or more, or what happens to wages. A **measured-effect study** observes what actually happened to employment, hours, wages, hiring or productivity among real workers, and tries to attribute some of it to AI. The first kind is a projection of technical feasibility. The second is evidence. Most public claims cite the first as if it were the second.

### Exposure: what it is and what it is not

The reference exposure study is Eloundou, Manning, Mishkin and Rock, *GPTs are GPTs*, written by researchers at OpenAI and the University of Pennsylvania and published in *Science* in 2024 `[interested party: three of four authors at OpenAI]`. It breaks each of roughly 800 US occupations into its tasks, using the US government's Occupational Information Network (O*NET) task database. It then labels each task by whether a large language model (LLM) could cut the time to do it by at least half at the same quality. The labels came from human annotators and from GPT-4 itself.

The widely quoted headline comes from the 2023 preprint: about 80% of US workers could have at least 10% of their tasks affected, and about 19% could have at least half affected. The authors stated in the same abstract that they make no predictions about the development or adoption timeline. The later version reframes the result around tasks: about 15% of all worker tasks could be done significantly faster at the same quality with an LLM alone, rising to 47–56% once software built on top of LLMs is included.

> **Measured vs projected:** projected. Every number in this subsection is an estimate of technical feasibility, made by annotators, about tasks.

### Step S1 — From an exposure score to a measured employment gap

#### Why

An exposure score is a structural survey of the building: which walls *could* be taken out with the new equipment. It is drawn before anyone picks up a tool. A measured employment gap is the site log afterwards: how many apprentices were actually taken on. The two are computed differently and from different data, and the second cannot be read off the first.

The simpler design, using exposure as the forecast, fails mechanically. Exposure is a property of tasks. Employment is the outcome of decisions by firms, which also depend on demand, prices, regulation, and whether the cheaper task leads firms to buy more of it. A previous wave of such measures makes the point: a well-known attempt to measure which US jobs could be offshored flagged about a quarter of them, and a decade later most of those jobs had kept growing. Measuring the effect needs a comparison group and a time series. The construction below is the one behind the most-cited 2025–2026 result.

#### Operation

Exposure of an occupation, from its task labels:

$$
\beta_{\text{occ}} \;=\; \frac{1}{n}\sum_{k=1}^{n}\Big(\mathbb{1}[E1_k] + 0.5\,\mathbb{1}[E2_k]\Big)
$$

Measured relative employment gap, from payroll counts. Index each group's headcount to 100 at a base month, then compare:

$$
I_g(t) = 100\cdot\frac{N_g(t)}{N_g(t_0)}, \qquad \text{gap}(t) \;=\; 1 - \frac{I_{\text{exp}}(t)}{I_{\text{less}}(t)}
$$

#### Terms

- $\beta_{\text{occ}}$ — the occupation's exposure score: the average task label, from 0 (no task exposed) to 1 (every task directly exposed). Dimensionless
- $n$ — the number of tasks listed for the occupation in O*NET
- $E1_k$ — task $k$ is *directly* exposed: an LLM alone could cut its time by at least half at equal quality
- $E2_k$ — task $k$ is exposed only with additional software built on an LLM; counted at half weight in $\beta$
- $\mathbb{1}[\cdot]$ — the indicator: 1 if the condition holds, 0 otherwise
- $N_g(t)$ — headcount in group $g$ in month $t$; in the 2025–2026 studies, from the payroll records of firms using ADP (Automatic Data Processing), the largest US payroll processor, covering millions of workers
- $t_0$ — the base month; November 2022, the release of ChatGPT
- $I_g(t)$ — group $g$'s employment index: 100 at the base month
- "exp" and "less" — workers of the same age band in more-exposed versus less-exposed occupations, with exposure cut into bands by a score like $\beta$
- $\text{gap}(t)$ — the share by which the exposed group's employment falls short of where it would be had it kept pace with the less-exposed group. Descriptive, not causal: the comparison removes shocks common to both groups, but not shocks that happen to hit exposed occupations for another reason

#### If removed

Without the comparison group, any fall in young workers' employment, from interest rates or a slowdown in technology-sector hiring, gets attributed to AI. Without the time series, an exposure score gets treated as an outcome. Without the age split, the effect disappears into an aggregate: in the payroll data, older workers in the same occupations show no comparable gap, and averaging the two hides the one group that moved.

#### Example

Docent's own hiring makes the mechanism concrete. Take one occupation Docent employs, a regulatory documentation analyst, and suppose O*NET lists 10 tasks: 4 labelled E1 (summarising guidance, drafting answers to routine queries, comparing two versions of a standard, extracting requirements into a table), 3 labelled E2 (needing software around the model, such as searching the full corpus), and 3 not exposed (client calls, judgement on ambiguous cases, sign-off). Then

$$
\beta = \frac{4\times 1 + 3\times 0.5 + 3\times 0}{10} = \frac{5.5}{10} = 0.55
$$

That number is a survey of the walls. It does not say what Docent will do. In 2026 Docent planned four junior analyst hires and made two, and fired no one. That is the margin the measured studies find moving: fewer entry-level hires, with no rise in separations.

Now the measurement, with illustrative indices chosen to reproduce the published headline (the studies' own index series are not reproduced here) `[declared]`. Workers aged 22–25, base November 2022 = 100. By mid-2026 the less-exposed group's index stands at 116 and the exposed group's at 94:

| Group | Base index | Mid-2026 index |
|---|---|---|
| Ages 22–25, less-exposed occupations | 100 | 116 |
| Ages 22–25, highly exposed occupations | 100 | 94 |

$$
\text{gap} = 1 - \frac{94}{116} = 1 - 0.810 = 0.190 \approx 19\%
$$

The exposed group did not need to shrink much in absolute terms for the gap to be large. Most of the 19% is the less-exposed group's growth that the exposed group did not share, which is what a hiring slowdown looks like.

---

### What has been measured

> **Refresher — from M14: adoption data.** Two kinds of source measure how much firms use AI, and they disagree by a factor of about two to three. Government surveys ask firms whether they use AI. Spend data observe payments to AI vendors. The ranking of sectors is more stable than the levels: information, professional services and finance lead; transportation, accommodation and food, construction and retail trail. Adoption is shallow almost everywhere, and large firms adopt more than small ones.

The measured studies fall into two families: employment outcomes, and task-level productivity. They answer different questions and should not be pooled.

**Employment outcomes.**

- **Brynjolfsson, Chandar and Chen, *Canaries in the Coal Mine?*** (Stanford Digital Economy Lab; first released August 2025, revised 12 August 2026). Uses ADP payroll records covering millions of US workers through June 2026. Employment of workers aged 22–25 in the most AI-exposed occupations stands about 19% below where it would be had it kept pace with less-exposed peers of the same age; the shortfall was 15% at the July 2025 data vintage. Experienced workers show no comparable gap. The adjustment runs mainly through reduced hiring of young workers rather than increased separations. Declines concentrate in occupations where AI usage mostly substitutes for human tasks; where usage mostly complements workers, employment is flat or rising, especially for experienced workers. The authors call these early descriptive indicators, not causal estimates. They also note that the gaps shrink once education is accounted for, and that some of the differential trends predate widespread generative AI use.
- **Humlum and Vestergaard** (University of Chicago and University of Copenhagen). Two large adoption surveys from late 2023 and 2024, covering 25,000 workers in 11 exposed occupations at 7,000 workplaces in Denmark, linked to employer-employee administrative records. They find precise null effects on earnings and recorded hours; their confidence intervals rule out effects larger than about 1%. Average time savings were 2.8%, and little of the gain passed through to wages. Their 2026 update, *Still Waters, Rapid Currents*, extends the records to December 2024 and finds one exception: workers who adopt are more likely to switch occupations.
- **The Budget Lab at Yale.** Uses the microdata behind the monthly US employment reports and a synthetic difference-in-differences design that makes exposed and unexposed occupations comparable. As of its 2026 updates it finds no clear AI footprint on employment, and no unusual rise in occupational churn.
- **Massenkoff and McCrory, *Labor Market Impacts of AI: A New Measure and Early Evidence*** (March 2026) `[interested party: Anthropic, the author's developer]`. Builds an "observed exposure" measure: of the tasks an LLM could theoretically speed up, which are actually seeing automated use in professional settings, according to the company's own usage data. Finds no systematic increase in unemployment for highly exposed workers since late 2022, and suggestive evidence that hiring of younger workers has slowed in exposed occupations. Observed usage covers only a fraction of theoretical exposure.

> **Measured vs projected:** measured, all four. Only one of them (Canaries) uses headcount at the hiring margin by age; that is the main reason it finds a signal the others do not.

**Task-level productivity.** These studies measure output per worker on a task, not employment.

- **Brynjolfsson, Li and Raymond, *Generative AI at Work*** (*Quarterly Journal of Economics*, 2025). Studies the staggered rollout of an AI assistant to 5,179 customer-support agents at one firm. Issues resolved per hour rose 14% on average and 34% for novice and low-skilled agents, with minimal effect on the most experienced. These are the working-paper figures; the published version revised the estimates somewhat while preserving the pattern that the least experienced gained most.
- **METR (Model Evaluation and Threat Research), randomised trial of experienced open-source developers** (July 2025). Sixteen experienced developers worked 246 real tasks from their own repositories, each task randomly assigned to allow or forbid AI tools (early-2025 tools). With AI allowed, tasks took 19% *longer*. Before the study the developers forecast a 24% speed-up, and afterwards they still believed they had been 20% faster. The authors present this as a snapshot of early-2025 tools in one demanding setting, not a general law.

The two productivity results do not contradict each other. One measures novices on a high-volume, scripted task; the other measures experts on large, idiosyncratic codebases they know intimately. Gains are largest where the worker's own knowledge is thinnest. The developers' misjudgement of their own speed is itself a human-factors result, and §6 returns to it.

### Reconciling the evidence

The Canaries gap and the Danish null are compatible. They look at different margins (hiring of new entrants versus earnings and hours of current workers), different populations (young US workers in exposed occupations versus Danish workers who had already adopted), and different windows (through June 2026 versus through December 2024). A slowdown in who gets hired shows up first in exactly the group the Danish design does not observe. The Budget Lab's aggregate design would dilute a signal confined to one age band. What none of the four establishes is cause. Attributing the youth gap to AI rather than to a correlated shock — a post-2022 retrenchment in exposed white-collar sectors, for instance — is the open question. `[CONTESTED]`

| Claim | Status | Basis |
|---|---|---|
| Most US occupations contain tasks an LLM could speed up | Established, as feasibility | Exposure studies; feasibility, not adoption |
| AI has caused large aggregate job losses to date | Not supported | No clear aggregate effect (Yale; Anthropic economists); Danish nulls within about 1% |
| Young workers in AI-exposed occupations are employed well below trend | Established, descriptively | Canaries 2026: 19% relative gap, through reduced hiring |
| AI caused that gap | Inferred, `[CONTESTED]` | Robust to several alternative explanations, but the authors call it descriptive; partly explained by education; some pre-trends |
| AI raises productivity on some tasks, most for novices | Established for the settings studied | Customer-support rollout; one firm |
| AI raises productivity for experts on complex work | Not established; one trial found the opposite | METR 2025, early-2025 tools |
| Exposure scores predict which occupations will shrink | Weak | Little predictive track record; observed-usage measures correlate only slightly with official projections |


---

## §2 Regulation by jurisdiction

Every regime in force sorts AI along two independent axes. The first is **use**: what the system does to people. The second is **scale**: how much compute trained the model underneath. The EU applies both in one statute. The US federal government has, so far, mostly declined to regulate and has turned its attention to stopping states from doing so. The US states have regulated specific uses and the largest model developers. China regulates services through administrative measures aimed at content, security and labelling. This section takes the EU first, because it is the most complete regime and the one Docent is subject to, and works its two sorts as steps S2 and S3.

### The EU AI Act: architecture and dates

The **EU AI Act** is Regulation (EU) 2024/1689, in force since 1 August 2024 and phased in over several years. It defines an **AI system** broadly: a machine-based system that infers from its inputs how to generate outputs such as predictions, content, recommendations or decisions. It then attaches obligations in four tiers by use, plus a separate layer of obligations on the makers of **general-purpose AI (GPAI) models**: models that can competently perform a wide range of distinct tasks and are integrated into many downstream systems.

The first substantive amendment, the **AI Omnibus**, is Regulation (EU) 2026/1744. It was published on 24 July 2026 and in force from 27 July. It moved the high-risk dates back, fixed them, and left the tier structure and the GPAI regime unchanged.

| Obligation | Applies from | Note |
|---|---|---|
| Prohibited practices (Article 5) | 2 Feb 2025 | Two new prohibitions added by the Omnibus (AI systems generating non-consensual intimate imagery or child sexual abuse material) apply from 2 Dec 2026 |
| AI literacy (Article 4) | 2 Feb 2025 | Softened by the Omnibus from "ensure a sufficient level" to "take measures to support" |
| GPAI model obligations (Articles 53–55) | 2 Aug 2025 | Models already on the market before then: by 2 Aug 2027. The Commission's AI Office gained enforcement powers, including fines, on 2 Aug 2026 |
| Transparency (Article 50) | 2 Aug 2026 | Machine-readable marking of synthetic content (Article 50(2)) for systems already on the market before 2 Aug 2026: by 2 Dec 2026 |
| High-risk, stand-alone (Annex III) | 2 Dec 2027 | Was 2 Aug 2026 before the Omnibus |
| High-risk, embedded in regulated products (Annex I) | 2 Aug 2028 | Was 2 Aug 2027 before the Omnibus |

> **Binding vs proposed:** binding. Every row is in force as enacted law, with the date shown.

The Omnibus also created a category of **small mid-cap enterprises (SMCs)**: firms that have outgrown the thresholds for **small and medium-sized enterprises (SMEs)**. It extended to them the SMEs' simplified technical documentation, priority access to regulatory sandboxes, and lower penalty caps.

```mermaid
flowchart TD
    A[AI system placed on<br/>EU market or used in EU] --> B{Article 5<br/>prohibited practice?}
    B -- yes --> P[Prohibited:<br/>may not be placed or used]
    B -- no --> C{Annex I safety component<br/>or Annex III use?}
    C -- yes --> D{Article 6.3 exemption<br/>and no profiling?}
    D -- no --> H[High-risk:<br/>full provider and deployer duties]
    D -- yes --> T
    C -- no --> T{Interacts with people<br/>or generates content?}
    H --> T
    T -- yes --> L[Article 50<br/>transparency duties]
    T -- no --> M[Minimal:<br/>AI literacy only]
```

### Step S2 — Classifying a system into a risk tier and a role

> **Binding vs proposed:** binding (Regulation (EU) 2024/1689 as amended by Regulation (EU) 2026/1744).

#### Why

A city's building code does not classify a building by its frame. The same prefabricated steel frame can hold up a garden shed, a shop or a hospital, and each has a different occupancy class with different inspections, exits and fire rules. The class follows from what the building is *used for*, and the duties fall on whoever builds it and whoever occupies it, separately.

The simpler design would classify by technology: regulate every system built on a large language model the same way. It fails mechanically in both directions. Docent, V1 and V2 share every line of code, so a technology rule would give the CV-ranking variant the same light duties as the document assistant, or the document assistant the same heavy duties as the CV ranker. The Act therefore asks two questions in a fixed order: what tier does this *use* fall in, and which *role* does each party play?

#### Operation

The decision procedure, applied in order. The first match sets the tier, except that transparency duties stack on top of any tier.

1. **Scope.** Is it an AI system placed on the EU market, put into service in the EU, or producing output used in the EU? Military, national-security and pure research uses are excluded.
2. **Role.** For each party, determine whether it is the provider (develops the system, or has it developed, and places it on the market under its own name) or a deployer (uses it under its own authority). A deployer *becomes* the provider of a high-risk system if it puts its name on it, substantially modifies it, or changes its intended purpose so that it becomes high-risk (Article 25).
3. **Prohibited (Article 5).** Practices including manipulation that causes significant harm, exploiting the vulnerabilities of specific groups, social scoring, predicting crime from profiling alone, untargeted scraping to build facial-recognition databases, emotion recognition in workplaces and schools, and (with exceptions) real-time remote biometric identification in public places for law enforcement. If yes, stop: the system may not be offered or used.
4. **High-risk (Article 6).** Either (a) the system is a safety component of, or is itself, a product covered by the EU product-safety legislation listed in Annex I and required to undergo third-party conformity assessment, or (b) its intended purpose is in an Annex III area: biometrics, critical infrastructure, education, **employment and worker management**, access to essential private and public services (including benefit eligibility, credit scoring and insurance pricing), law enforcement, migration and border control, and the administration of justice and democratic processes. An Annex III system escapes high-risk status under Article 6(3) only if it performs a narrow procedural or preparatory task, or only improves the result of a completed human activity, *and* it does not profile natural persons.
5. **Transparency (Article 50).** Independently of the tier: providers must design systems that interact directly with people so the people are told they are dealing with an AI, unless that is obvious, and must mark synthetic audio, image, video and text output in a machine-readable way. Deployers must disclose deepfakes, and must disclose AI-generated text published to inform the public on matters of public interest, unless a human has reviewed it and taken editorial responsibility.
6. **Minimal.** Everything else: only the Article 4 duty to take measures supporting AI literacy among staff.

The obligations attached to the high-risk tier, by role:

$$
\text{Provider} = \{\text{Art. }9, 10, 11, 12, 13, 14, 15, 17, 43, 47, 48, 49, 72, 73\}, \qquad \text{Deployer} = \{\text{Art. }26,\; 27^{*},\; 86\}
$$

#### Terms

- **Placing on the market** — first making a system available in the EU, paid or free; the act that makes a party a provider
- **Annex I / Annex III** — the Act's two lists of high-risk triggers: Annex I by product-safety law, Annex III by area of use
- **Profiling** — automated processing of personal data to evaluate aspects of a person, such as work performance, reliability or behaviour. Ranking job applicants is profiling
- **Art. 9** — a risk-management system across the system's lifecycle
- **Art. 10** — data governance: training, validation and test data relevant, representative and examined for bias
- **Art. 11, 12** — technical documentation; automatic logging of events
- **Art. 13, 14** — instructions for use that let deployers interpret outputs; design for effective human oversight, including the ability to override or stop the system
- **Art. 15** — appropriate accuracy, robustness and cybersecurity, with accuracy metrics declared
- **Art. 17** — a quality-management system
- **Art. 43, 47, 48** — **conformity assessment** (for Annex III systems such as employment, an internal check by the provider rather than by an outside body); an EU declaration of conformity; the CE marking, the EU's mark that a product meets its legal requirements
- **Art. 49** — registration in the EU's public database of high-risk systems before the system is placed on the market
- **Art. 72, 73** — post-market monitoring; reporting serious incidents to the market-surveillance authority
- **Art. 26** — deployer duties: use per the instructions; assign human oversight to people with the competence and authority to exercise it; ensure input data are relevant; monitor operation; keep the logs for at least six months; inform workers' representatives and affected workers before using the system in a workplace; inform people that they are subject to a high-risk system's decisions
- **Art. 27\*** — a **fundamental-rights impact assessment (FRIA)** before first use, required only of deployers that are public bodies or private entities providing public services, and of deployers using credit-scoring or life- and health-insurance systems
- **Art. 86** — a person subject to a decision based on a high-risk system's output has a right to an explanation of the system's role
- **Penalties (Art. 99)** — up to €35 million or 7% of worldwide annual turnover for prohibited practices; up to €15 million or 3% for other operator obligations, including Article 50; for SMEs and SMCs, whichever of the two figures is lower

#### If removed

Without the use test, the code would be regulated rather than the consequence, and identical software would be over- or under-regulated depending on which variant a regulator happened to look at. Without the role test, a duty would be assigned to "the company" and land on whichever party is easiest to find. Usually that is the model vendor, who cannot know whether a customer is ranking CVs. Without Article 25's role switch, a deployer could turn a lightly regulated tool into a high-risk one by repurposing it and owe nothing beyond a deployer's duties.

#### Example

Docent launched its base product in March 2026, before the 2 August 2026 transparency date. With 30 staff it is an SME. The three deployments run through the procedure as follows.

| Step | Docent (base) | V1 — HR CV ranking | V2 — municipal chatbot |
|---|---|---|---|
| 1. Scope | In scope | In scope | In scope |
| 2. Roles | Docent: provider. Customers: deployers | If Docent markets the HR product, Docent is provider and the employer is deployer. If an employer repurposes base Docent for CV ranking itself, the employer becomes provider (Art. 25) | Docent: provider. Municipality: deployer |
| 3. Prohibited? | No | No | No |
| 4. High-risk? | No: answering questions about guidance documents is in no Annex III area and is not a product safety component | **Yes**: Annex III, employment (filtering applications, evaluating candidates). Art. 6(3) cannot apply, because ranking applicants is profiling | No: answering residents' questions makes no decision about anyone. (If it decided benefit eligibility, it would fall in Annex III, and the municipality, a public body, would owe a FRIA) |
| 5. Transparency | Art. 50(1) tell users they face an AI; Art. 50(2) mark generated text machine-readably, **by 2 Dec 2026** (on the market before 2 Aug 2026) | Same Art. 50 duties as base | Art. 50(1) applies in full: residents must be told. Art. 50(4) likely not triggered, since answers to individual residents are not published text `[interpretation]` |
| 6. Literacy | Art. 4 measures, all parties | Art. 4 measures, all parties | Art. 4 measures, all parties |
| High-risk duties | — | Provider: Art. 9–15, 17, 43 (internal check), 47–49, 72–73, **from 2 Dec 2027**, with SME simplified documentation. Employer: Art. 26 (including informing staff representatives and candidates), Art. 86; no FRIA (private employer) | — |
| Maximum fine | €15M or 3%, lower figure (SME) | Same cap, more obligations exposed to it | Same cap |

The same engine, three uses, three different sets of duties. The one change that moves Docent into the heaviest set is a sales decision: selling the engine to HR departments. That decision triggers a quality-management system, a conformity check, registration, and logging that each customer must keep for at least six months. None of it requires a line of new model code.

A US reading of V1 follows the same logic under different law, worked later in this section: if the employer ranks Colorado residents, Colorado's 2026 statute on automated decision-making applies from 1 January 2027.

---

### The model layer: duties on GPAI providers

Separately from the system tiers, the Act puts duties on the makers of GPAI models, whoever later uses them.

- **Every GPAI provider** (Article 53) must keep technical documentation, give downstream system providers the information they need to understand the model's capabilities and limits, maintain a policy for complying with EU copyright law (including machine-readable opt-outs by rights holders), and publish a summary of the content used for training on a Commission template. Models released under a genuinely free and open-source licence, and not monetised, are exempt from the documentation duties, but not from the copyright policy or the training summary.
- **GPAI models with systemic risk** (Article 55) additionally owe model evaluations including adversarial testing, assessment and mitigation of systemic risks, serious-incident reporting to the AI Office, and cybersecurity protection of the model and its infrastructure. There is no open-source exemption at this tier.

Compliance is commonly shown through the **General-Purpose AI Code of Practice**, published on 10 July 2025, with chapters on transparency, copyright, and safety and security. Signing it is voluntary and creates no presumption of compliance. Declining to sign does not exempt a provider from enforcement or fines; it only removes the mitigating weight the AI Office may give a documented commitment when setting a penalty. The AI Office's powers to request documentation, run evaluations, order corrective measures and fine providers up to €15 million or 3% of turnover switched on on 2 August 2026.

Which models count as GPAI, and which as systemic-risk, is decided mainly by a compute count.

### Step S3 — Classifying a model against compute thresholds

> **Binding vs proposed:** binding in the EU (Article 51 and the Commission's July 2025 GPAI guidelines); binding in California (Senate Bill 53, cited as SB 53, since 1 Jan 2026) and New York (the amended Responsible AI Safety and Education (RAISE) Act, from 1 Jan 2027).

> **Refresher — from M3 step 8: the compute identity.** The total floating-point work of training a transformer is almost exactly six operations per parameter per token: two for the forward pass (one multiply-add per weight per token) and four for the backward pass. So training compute is $C \approx 6ND$, for $N$ parameters trained on $D$ tokens. It ignores the attention-score work, which is small below a few thousand tokens of context. The identity is what turns a model's size and data into a single number of operations, and so into money and calendar time.

#### Why

Some cities require a structural review for any building above a set height, whatever it is used for. The rule makes no claim that tall buildings are dangerous and short ones safe. Height is simply cheap to measure, measurable from the plans before construction starts, and loosely correlated with what could go wrong. Training compute plays the same role for models. It is fixed by the training plan, it can be estimated before the run, and the scaling results of M3 make it loosely track capability.

The simpler design — evaluating every model's capabilities directly — fails for want of an agreed test. Benchmarks saturate (M7), evaluations are expensive, and a capability test can only be run after training, when the model already exists. So regulators draw lines on compute and accept that the lines are proxies. The EU's own guidelines call training compute an imperfect proxy and the most suitable one at present.

#### Operation

$$
C_{\text{train}} \approx 6\,N\,D
$$

$$
\text{GPAI (indicative)}: C_{\text{train}} > 10^{23}\ \text{and generates language, images or video} \qquad \text{systemic risk (presumed)}: C_{\text{train}} > 10^{25}
$$

$$
\text{downstream modifier becomes a GPAI provider if}\quad C_{\text{mod}} > \tfrac{1}{3}\,C_{\text{orig}} \qquad \big(\text{or } \tfrac{1}{3}\cdot 10^{23},\ \tfrac{1}{3}\cdot 10^{25} \text{ if } C_{\text{orig}} \text{ is unknown}\big)
$$

$$
\text{California SB 53, New York RAISE}: C_{\text{train incl. fine-tuning}} > 10^{26}; \quad \text{"large" developer}: \text{revenue} > \$500\text{M}
$$

$$
\text{drift of a fixed line:}\quad C_{\text{equivalent}}(t) = \frac{C_0}{3^{\,t}}, \qquad t \text{ in years}
$$

#### Terms

- $C_{\text{train}}$ — cumulative training compute, in floating-point operations (FLOP), counting every stage that changes the weights
- $N$, $D$ — parameter count; training tokens
- $10^{23}$ FLOP — the Commission's *indicative* criterion for a GPAI model: rebuttable both ways by evidence of generality. It roughly matches a model of a billion parameters trained on a substantial dataset
- $10^{25}$ FLOP — the Act's presumption of "high-impact capabilities", hence systemic risk (Article 51(2)). The provider must notify the Commission within two weeks of crossing it, or of knowing it will. The provider may contest the presumption, and the Commission may also designate a model below the line. The Commission can amend the number by delegated act
- $C_{\text{mod}}$, $C_{\text{orig}}$ — the compute of a downstream fine-tune or modification; the original model's training compute. Below one third, the modifier stays a downstream user of the model, not its provider
- **Frontier model / large frontier developer** — California and New York's terms: a model trained above $10^{26}$ operations; a developer of one whose annual revenue, with affiliates, exceeds \$500 million. California's duties: publish a frontier AI framework, publish transparency reports at deployment, report critical safety incidents to the state's Office of Emergency Services within 15 days (24 hours if there is imminent risk of death or serious injury), protect whistleblowers; civil penalties up to \$1 million per violation
- $3^{\,t}$ — algorithmic efficiency: the same performance has been reachable with about 3 times less compute each year (Epoch AI's estimate)
- $C_0$ — the compute at which a given capability was first reached
- $C_{\text{equivalent}}(t)$ — the compute needed for that same capability $t$ years later

#### If removed

Without a compute line there is no trigger that operates before release. A regulator would learn which models matter only after they had shipped. Without the one-third rule, every firm that fine-tuned an open-weight model would become the provider of a GPAI model, inheriting documentation and copyright-policy duties for a model it did not train, and the downstream market of small fine-tuners would carry the same paperwork as the original lab. Without the drift term, a fixed line looks like a fixed level of capability, which it is not.

#### Example

Docent's fallback model: $N = 7\times10^{10}$ parameters trained by its maker on $D = 1.5\times10^{13}$ tokens.

$$
C_{\text{orig}} = 6 \times (7\times10^{10}) \times (1.5\times10^{13}) = 6.3\times10^{24}\ \text{FLOP}
$$

That is above $10^{23}$, so the base model is a GPAI model and its maker is the provider. It is below $10^{25}$, so the model is not presumed to carry systemic risk. If the maker licenses it under a genuinely open-source licence and does not monetise it, the maker skips the documentation duties but still owes the copyright policy and the training summary.

Docent's fine-tune: the same $N$, on $D = 2\times10^{8}$ tokens of question-answer pairs.

$$
C_{\text{mod}} = 6 \times (7\times10^{10}) \times (2\times10^{8}) = 8.4\times10^{19}\ \text{FLOP}, \qquad \tfrac{1}{3}C_{\text{orig}} = 2.1\times10^{24}
$$

$$
\frac{\tfrac{1}{3}C_{\text{orig}}}{C_{\text{mod}}} = \frac{2.1\times10^{24}}{8.4\times10^{19}} = 25{,}000
$$

Docent sits 25,000 times below the line, so it does not become a GPAI provider. To cross the line, it would need to fine-tune on

$$
D_{\text{mod}} = \frac{2.1\times10^{24}}{6\times 7\times10^{10}} = 5\times10^{12}\ \text{tokens},
$$

that is, five trillion tokens: a third of the original pretraining. This is why the guidelines expect few modifications to come near the threshold.

For contrast, a real open-weight model above the systemic-risk line: Meta's Llama 3.1 405B, with $N = 4.05\times10^{11}$ parameters on about $1.56\times10^{13}$ tokens, gives $6 \times 4.05\times10^{11} \times 1.56\times10^{13} = 3.8\times10^{25}$ FLOP. That matches Meta's reported figure, and it is presumed systemic. Its open weights do not exempt it from the evaluation and incident duties. None of these models reaches California's or New York's $10^{26}$. Docent's frontier API model's training compute is not disclosed; whatever it is, the duties attached to it are its maker's, not Docent's.

Now the drift. Suppose the capability that first took $C_0 = 10^{25}$ FLOP is reached two years later with 3× less compute per year:

$$
C_{\text{equivalent}}(2) = \frac{10^{25}}{3^{2}} = \frac{10^{25}}{9} = 1.1\times10^{24}\ \text{FLOP}
$$

That is a model with the capability that defined the systemic-risk line, sitting nine times below it, and not presumed systemic. The drift runs the other way at the same time: compute spent on notable training runs has grown about 4.5× a year, so the number of models above any fixed line keeps rising. A fixed compute line therefore catches a growing *number* of models whose *minimum* capability keeps rising, while equally capable cheaper models slip under it. The line is arbitrary in exactly this sense: it is a fixed height in a city where construction methods keep getting lighter.

| Regime | Line | Counts | Who it binds | Status |
|---|---|---|---|---|
| EU, GPAI | $10^{23}$ FLOP, indicative | Training compute | Model provider | Binding |
| EU, systemic risk | $10^{25}$ FLOP, presumption | Cumulative training compute | Model provider | Binding |
| EU, downstream modification | $\tfrac{1}{3}C_{\text{orig}}$ | Modification compute | The modifier | Binding (Commission guidelines) |
| California SB 53 | $10^{26}$ operations; \$500M revenue for "large" | Training incl. fine-tuning | Frontier developers | Binding since 1 Jan 2026 |
| New York RAISE (amended) | $10^{26}$ operations | Training | Frontier developers | Binding from 1 Jan 2027 |
| US federal, Executive Order (EO) 14110 (2023) | $10^{26}$ operations, reporting | Training | Developers | Revoked January 2025 |
| US federal, EO 14409 (2026) | No compute line; classified capability benchmarking | Capabilities | Voluntary participants | Executive order |

---

### The United States: a federal push against a state patchwork

**Federal.** On 20 January 2025, the incoming administration revoked the 2023 executive order on AI safety (Executive Order 14110), which had imposed reporting duties on developers above $10^{26}$ operations. Three days later, Executive Order 14179, *Removing Barriers to American Leadership in Artificial Intelligence*, directed agencies to review actions taken under the old order and to produce an AI Action Plan. That plan was released on 23 July 2025 with more than 90 recommended federal actions, alongside three executive orders on datacenter permitting, AI exports and what the administration called unbiased AI. No federal statute regulating AI has passed.

The administration's main regulatory move since has been against the states. Executive Order 14365, *Ensuring a National Policy Framework for Artificial Intelligence* (11 December 2025), did four things:

- directed the Attorney General to create an **AI Litigation Task Force**, formally established on 9 January 2026, to challenge state AI laws in federal court;
- tied a share of federal broadband funding to state policy;
- directed the Commerce Department to identify state laws meriting referral to the task force, by 11 March 2026;
- directed the **Federal Trade Commission (FTC)** to issue a policy statement on the same subject, by the same date.

The order does not itself preempt, repeal or invalidate any state law. Under the US Constitution, displacing state law requires an act of Congress or a court ruling. The task force's first visible action was to intervene in xAI's federal suit against Colorado's AI Act.

Congress has repeatedly declined to preempt. In July 2025 the Senate voted 99–1 to strip a ten-year moratorium on state AI laws from the budget bill. In December 2025 a similar provision was left out of the defence authorisation act. The White House published a national legislative framework on 20 March 2026. A House discussion draft of 4 June 2026 would freeze state AI laws for three years.

> **Binding vs proposed:** the executive orders bind federal agencies and direct litigation, but no federal statute preempts state law; the March 2026 framework and the June 2026 draft are proposals.

The second federal instrument is Executive Order 14409, *Promoting Advanced Artificial Intelligence Innovation and Security* (2 June 2026). It creates a voluntary framework under which developers give the federal government access to "covered frontier models" for up to 30 days before wider release. Which models are covered is decided by a classified benchmarking process led by national-security agencies, not by a public compute line. The order explicitly stops short of mandatory licensing or pre-clearance. §3 returns to the export directive issued ten days later.

**States.** The states have written most of America's binding AI law, along two lines: rules on the largest model developers, and rules on specific uses.

- **California SB 53, the Transparency in Frontier Artificial Intelligence Act** (signed 29 September 2025, in force 1 January 2026). Frontier-model duties as in S3's Terms: published frameworks, transparency reports, incident reporting, whistleblower protection. It is a transparency law: it does not let the state block a release.
- **New York's RAISE Act** (signed December 2025, rewritten by amendment signed 27 March 2026, in force 1 January 2027). It now mirrors SB 53 at $10^{26}$ operations. It creates an oversight office in the state's Department of Financial Services, and fines start at \$1 million for a first violation and rise to \$3 million for subsequent ones. The amendments removed the original text's ban on deploying a model that would create an unreasonable risk of critical harm.
- **Colorado.** The 2024 Colorado AI Act (SB 24-205), the first comprehensive US law on high-risk AI and closely modelled on the EU's approach, never took effect. Its date was postponed twice. A federal magistrate judge stayed its enforcement on 27 April 2026 in the xAI case. Its replacement, **SB 26-189**, was signed on 14 May 2026 and takes effect on 1 January 2027. It regulates **automated decision-making technology (ADMT)**, technology that processes personal data to produce predictions, rankings or scores used in a consequential decision about a consumer, where it materially influences that decision. Its duties are notice, disclosure after an adverse outcome, records kept for three years, and human review or reconsideration. Violations are deceptive trade practices under state consumer-protection law.
- **Texas TRAIGA, the Texas Responsible Artificial Intelligence Governance Act** (House Bill (HB) 149; in force 1 January 2026). It prohibits a short list of AI uses defined by intent, such as producing child sexual abuse material or deepfake intimate imagery, or manipulating people toward self-harm. It puts most of its other duties on government agencies and health-care providers, and creates a regulatory sandbox.
- **California SB 243** (in force 1 January 2026) regulates companion chatbots; it belongs to §6.

For Docent's V1: if the employer ranks applicants who are Colorado residents, SB 26-189 applies from 1 January 2027. Ranking CVs produces rankings used in a hiring decision. That brings duties to notify applicants, explain adverse outcomes, keep records, and offer human review. These run parallel to, not instead of, the EU duties for EU applicants.

### China: targeted measures under a security statute

China has no single AI law. Its regime has three layers.

- **Framework statutes:** the Cybersecurity Law, the Data Security Law and the Personal Information Protection Law.
- **Targeted administrative measures, issued mainly by the Cyberspace Administration of China (CAC):**
  - the Interim Measures for the Management of Generative AI Services, in force since 15 August 2023, which carry the data, content and security duties of the statutes over to providers of generative AI services to the public in China, and require services with "public opinion attributes" to pass a security assessment and file their algorithms with the regulator;
  - the Measures for Labelling AI-Generated and Synthesized Content, in force since 1 September 2025;
  - the Interim Measures for Anthropomorphic AI Interactive Services, issued on 10 April 2026 and in force from 15 July 2026, which cover companion-style services (§6).
- **Technical standards:** for example, the national standard on basic security requirements for generative AI services, which covers training-data and model security.

The amended Cybersecurity Law, in force since 1 January 2026, added the first AI-specific article to a foundational statute. It pairs support for AI development with a duty to improve ethical norms and risk monitoring. Comprehensive AI legislation was placed on the national legislative agenda in 2026, with no text adopted.

The posture differs from the EU's in what it sorts by. China regulates *services offered to the public*, through content control, security assessment, algorithm filing and labelling. It draws no compute line. Docent sells nothing in China and owes nothing there. A version offered to the Chinese public would face assessment, filing and labelling before the question of use-based risk ever arose.


---

## §3 Export controls and compute geopolitics

Regulation decides what a product may do. Export controls decide what it can be built from and who may use it. The US controls the export of advanced chips, of the equipment that makes them, and, in one 2026 case, access to deployed models. It does so through the Export Administration Regulations, administered by the Commerce Department's **Bureau of Industry and Security (BIS)**. The instruments are old, built for dual-use goods such as machine tools and encryption. Their application to AI has changed direction several times in four years.

### The chip-control lineage

- **October 2022 and October 2023.** The first rules restricted exports to China of the most advanced chips and of chipmaking equipment. The 2023 revision replaced a crude bandwidth test with a performance measure, total processing performance, worked in S4.
- **January 2025: the AI Diffusion Rule.** The outgoing administration published a worldwide framework. It sorted countries into three tiers, with few restrictions on close allies, moderate restrictions on a middle tier, and severe restrictions on a third. It also imposed the first-ever export controls on the weights of advanced closed models.
- **May 2025: rescission.** On 13 May 2025, two days before the rule's compliance date, BIS rescinded it. BIS instructed enforcement officials not to enforce it, promised a replacement, and issued guidance in its place. The guidance warned that using certain Chinese-made accelerators anywhere could violate US rules, and that supporting the training of Chinese models for military end uses could require a licence. The pre-existing China controls were unaffected. A month earlier, BIS had also put a licence requirement on Nvidia's H20, a chip designed to fall under the earlier thresholds for sale to China.
- **December 2025 – January 2026: the H200 rule.** On 8 December 2025 the President announced that Nvidia's H200 and similar chips could be shipped to approved Chinese customers, with the US government taking 25% of the revenue. The final rule, effective 15 January 2026, moved license review for chips below set performance and memory-bandwidth limits from a presumption of denial to case-by-case review. Licensees must certify that buyers keep know-your-customer controls, that the chips are not for military or weapons end uses, and that no model weights or remote access pass to unlicensed parties. Exports are capped at half of cumulative US sales of the same products.

> **Binding vs proposed:** the January 2026 rule is binding. Congress pushed back: the House Foreign Affairs Committee voted 42–2 to advance the AI OVERWATCH Act, which would bar sales of Nvidia's newer Blackwell-class chips to China and give Congress oversight of licences, and the House passed the Remote Access Security Act 369–22 to extend controls to cloud rental of restricted hardware. Neither had become law as of writing.

The H200 rule is trade policy in the plain sense. It converts a prohibition into a priced permission, with the government taking a share of each sale and capping volume. What happened next is reported inconsistently. One account says Chinese customs refused the chips entry. Another says approved shipments sat unshipped pending a US State Department review. Both are secondary reports, and the chapter does not resolve them.

> **Refresher — from M13: Chinese labs under compute constraint.** Export controls have shaped how Chinese labs work: they train and serve with fewer and less capable accelerators than US labs, and they have leaned on efficiency, open-weight releases and domestic chips as a result. What they have and have not achieved under that constraint is disputed, and so is the role the controls played. `[CONTESTED]` The open-weight ecosystem they anchor runs behind the closed frontier by months, not years.

### Step S4 — How a chip threshold is defined

> **Binding vs proposed:** binding (Export Administration Regulations; the January 2026 licensing-policy rule).

> **Refresher — from M5: why decode is bandwidth-bound.** Generating one token reads every weight of the model from memory once, and does only about two operations per weight read. At small batch sizes the time per step is therefore the bytes moved divided by the memory bandwidth, not the operations divided by the arithmetic throughput. A chip's ridge point (peak operations per second divided by memory bandwidth, about 295 operations per byte for an H100 at 16-bit) is the arithmetic intensity at which the two balance. Below it, adding arithmetic throughput buys nothing and only bandwidth helps. That is why serving cost tracks memory bandwidth and memory capacity as much as raw throughput.

#### Why

The customs house has to sort cargo without opening every crate and asking what it will be used for. So it uses declared properties that are measurable at the border: weight, dimensions, materials. A chip control needs the same thing. It needs a number printed on the datasheet that tracks what the chip is good for, and that a manufacturer cannot game by relabelling.

The simpler design, controlling chips by peak operations per second, fails for two mechanical reasons. First, operations per second depend on the number format. A chip does roughly twice as many 8-bit operations as 16-bit ones per second, so a raw count can be inflated or deflated by choosing which precision to quote. Second, raw throughput misses the property that the refresher above shows matters most for serving: memory bandwidth. The current rule therefore uses two numbers: a precision-weighted performance measure, and memory bandwidth.

#### Operation

$$
\text{TPP} = 2 \times \text{MacTOPS} \times b
$$

$$
\text{controlled if TPP} \ge 4{,}800 \text{ (with lower thresholds for chips of high performance density)}; \qquad \text{case-by-case for China if TPP} < 21{,}000 \text{ and DRAM bandwidth} < 6{,}500\ \text{GB/s}
$$

#### Terms

- **TPP** — total processing performance: the control metric, dimensionless, taken at whichever number format gives the highest value
- **MacTOPS** — trillions of multiply-accumulate operations per second at a given number format. One multiply-accumulate counts as two operations, hence the factor 2
- $b$ — the bit length of the operands in that format: 8 for 8-bit, 16 for 16-bit. Weighting by bit length makes TPP roughly independent of the format quoted: half as many 16-bit operations, each counted at double weight, give the same TPP
- **4,800** — the 2023 rule's main control line for advanced-computing chips (classification 3A090)
- **21,000 and 6,500 GB/s** — GB/s is gigabytes ($10^9$ bytes) per second, and TB/s terabytes ($10^{12}$) per second; the January 2026 ceilings below which licences to China are reviewed case by case rather than presumptively denied
- **DRAM bandwidth** — DRAM is dynamic random-access memory; its bandwidth is bytes per second between the chip and its attached high-bandwidth memory; the quantity that sets decode speed

#### If removed

Without a precision-weighted metric, a manufacturer could advertise a chip's throughput at 16-bit to fall under a line and its customers could run it at 8-bit, doubling its useful speed past what the control intended. Without the bandwidth limit, a chip could pass the performance test and still be far better than intended at serving large models, the activity whose cost M5 showed is set by bandwidth.

#### Example

The H200: about 1,979 trillion 8-bit operations per second, dense, which is 989.5 trillion multiply-accumulates.

$$
\text{TPP}_{\text{8-bit}} = 2 \times 989.5 \times 8 = 15{,}832 \qquad \text{TPP}_{\text{16-bit}} = 2 \times 494.75 \times 16 = 15{,}832
$$

The two formats give the same number, as intended. The chip sits $15{,}832 / 4{,}800 = 3.3$ times above the control line, so it is controlled. It is also at $15{,}832 / 21{,}000 = 75\%$ of the case-by-case ceiling, with memory bandwidth of about 4,800 GB/s against the 6,500 GB/s ceiling, so it qualifies for case-by-case review.

Now carry Docent's fallback model from S3 onto that chip. At 16-bit precision its $7\times10^{10}$ parameters occupy

$$
7\times10^{10} \times 2\ \text{bytes} = 1.4\times10^{11}\ \text{bytes} = 140\ \text{GB},
$$

nearly all of one H200's 141 GB of memory. By the refresher, one decode step at batch size 1 reads all of it:

$$
t_{\text{step}} = \frac{1.4\times10^{11}\ \text{bytes}}{4.8\times10^{12}\ \text{bytes/s}} = 0.029\ \text{s} \quad\Longrightarrow\quad \frac{1}{0.029} \approx 34\ \text{tokens/s per sequence}
$$

A chip at the 6,500 GB/s ceiling would cut that to $1.4\times10^{11} / 6.5\times10^{12} = 0.022$ s. The bandwidth ceiling is the lever that caps how fast a licensed chip can serve a model of this size, independent of its arithmetic.

For Docent itself, none of this binds: chips flow to the Netherlands without a licence since the Diffusion Rule's rescission. What does bind is the other half of the export regime: whether the frontier model Docent buys stays available to Docent's users. That is the next case.

### The June 2026 directive: export authority applied to a deployed model

> **Refresher — from M9: classifying an event.** Four categories of event get conflated in public discussion, and each calls for a different mitigation. **Misalignment**: a model pursues goals its developers did not intend. **Misuse**: people direct a model's capability toward harm. **Supply-chain vulnerability**: a classical security flaw in a component, such as a protocol, a package or a configuration file, with an AI-shaped blast radius. **Regulatory action**: a government changes what may be built, sold or accessed. A model suspension can belong to any of the four; which one it is decides what would have prevented it.

Anthropic released Claude Fable 5 and Claude Mythos 5 on 9 June 2026. On 12 June, the Commerce Department issued an export-control directive requiring Anthropic to suspend all access to both models by foreign nationals, inside or outside the United States, including its own staff. Anthropic could not verify users' nationality in real time, so it suspended both models for all customers. Commerce did not use the normal rulemaking process of adding the models to its control list. On 26 June it allowed a limited restoration: Mythos 5 became available to a vetted group of about 100 companies and US government agencies. On 30 June the Commerce Secretary withdrew the licence requirement. Fable 5 was available globally again by 1 July, after Anthropic developed and demonstrated an improved safety classifier to Commerce's Center for AI Standards and Innovation. Mythos 5 was restored to a set of approved US organisations, with broader availability still under discussion.

What triggered the directive is not established from primary sources. Commerce did not give the press a public explanation. Press accounts reported that the directive followed claims by Amazon security researchers that the models could be jailbroken, that is, induced to bypass their safeguards. Anthropic disputed the claim. The episode came ten days after an executive order (§2) that was itself prompted by the cyber capabilities of frontier models. `[CONTESTED: the rationale]`

**Classification.** It was a **regulatory action**: an export-control directive issued on national-security grounds. It was not trade policy: no tariff, revenue share or market-access bargain was involved. It was not a misalignment event: no misalignment incident was involved, and no report claims one. The reported trigger, a jailbreak, is a misuse concern: the worry that people could direct the model toward harm. That places the stated rationale in the misuse category and the government's response in the regulatory one. The precedent is the mechanism: for the first time, export-control authority was used to take a named, deployed model offline for foreign nationals worldwide, outside the normal rulemaking process.

**What it means for a builder.** Model availability can change on a government's timetable, for reasons the builder cannot audit, within days of a launch. For Docent, eighteen days without its frontier model is the scenario its fallback model exists for. That makes the fallback a continuity control, not only a cost one.

---

## §4 Data: where it comes from, who owns it, and what it costs

> **Refresher — from M3: the corpus funnel.** A pretraining corpus is built by a pipeline: extract text from crawled web pages; filter by URL and language; apply heuristic, then model-based, quality filters; remove near-duplicates; mix sources in chosen proportions, with higher-quality data concentrated near the end of training; then tokenise and shard. The model-based quality filter produced the largest measured quality gain in M3's sources. Web crawl dominates by volume, alongside books, code, academic papers, licensed collections and increasingly synthetic text generated by other models. A frontier corpus runs to trillions of tokens, and almost none of it was licensed for the purpose.

The legal question is whether copying works to build that corpus, and training on it, is lawful without the rights holders' permission. In the US the question turns on **fair use**, a defence written into the Copyright Act and decided case by case on four statutory factors. In the EU and the UK there is no general fair-use defence. There are specific exceptions, chiefly one for **text and data mining (TDM)**: the automated analysis of text and data to find patterns. Rights holders can opt out of the commercial TDM exception by a machine-readable reservation.

### Step S5 — The four-factor fair-use test as a procedure

> **Binding vs proposed:** binding (17 U.S.C. §107), applied by courts case by case; no appellate court has yet ruled on generative-model training.

#### Why

Title to building materials is clear when the bricks were bought; the question is what happens when they were taken. US law does not answer with a rule. It answers with a weighing: what the bricks were used for, what kind of bricks they were, how many were taken, and whether the use took away the brickmaker's market. Courts weigh those four considerations together.

The simpler design, a bright-line rule ("training is copying, so it infringes" or "training is analysis, so it never infringes"), fails against the cases already decided. The same act of copying has come out differently depending on what the resulting product competes with, how the copies were obtained, and what evidence of market harm the plaintiffs brought. A bright line would have got at least one of those cases wrong.

#### Operation

$$
\text{fair use} = f\big(F_1, F_2, F_3, F_4\big), \quad \text{weighed together, no factor decisive alone; } F_4 \text{ usually weighs most}
$$

1. **$F_1$, purpose and character of the use**: is it **transformative** (does it serve a different purpose from the original), and is it commercial?
2. **$F_2$, nature of the work**: factual works get thinner protection than creative ones.
3. **$F_3$, amount and substantiality**: how much was copied, and whether the copying was reasonable for the purpose.
4. **$F_4$, effect on the market** for the original or its licensed derivatives: does the use substitute for the work, directly or by **market dilution** (flooding the market with competing works that are each non-infringing)?

#### Terms

- **Fair use** — a defence to infringement; the user carries the burden of proving it
- **Transformative** — serving a purpose or character different from the original's, rather than superseding it
- **Market dilution** — indirect substitution at scale: a model's outputs compete with the class of works it was trained on without copying any one of them. The theory was raised in a 2025 district-court opinion and is not settled law
- **Acquisition versus use** — courts have separated how copies were obtained (bought, scanned, or downloaded from pirate libraries) from what was done with them (training)

#### If removed

Without the four factors, a builder has no way to predict which of its own copying is exposed. The same model maker can win on training and lose on acquisition, as the Bartz case shows. Without $F_4$, a product that competes directly with its sources, the Ross pattern, would be indistinguishable from one that does not.

#### Example

The three decided US cases, then Docent.

| | $F_1$ purpose | $F_2$ nature | $F_3$ amount | $F_4$ market | Outcome |
|---|---|---|---|---|---|
| **Thomson Reuters v. Ross** (3rd Cir., 29 Sept 2026): headnotes copied to train a competing legal-research tool, non-generative | Against: same purpose as the original | Slightly for: headnotes are near-factual | Against: whole headnotes copied | Against: harm to the legal-research market and the training-data licensing market | Not fair use. First appellate ruling on AI training; does not decide generative models |
| **Bartz v. Anthropic** (N.D. Cal., June 2025): books used to train an LLM | For training: "exceedingly transformative" | Against: expressive works | Reasonable for training | No relevant market affected, found for training | Training: fair use. Pirated library copies kept indefinitely: every factor against. Settled before trial (S6) |
| **Kadrey v. Meta** (N.D. Cal., June 2025): books, including from pirate libraries, used to train an LLM | For: highly transformative | Against | — | Plaintiffs brought no evidence of market dilution | Fair use on this record. The judge said market-dilution evidence could have won it |

Docent runs the procedure on its own copying. Its corpus copying is not the model maker's training; it is Docent's own retrieval index. It copies whole documents ($F_3$ against) and shows passages to users in answers. The documents are largely factual technical guidance ($F_2$ for). The purpose is answering questions about the documents ($F_1$ mixed): partly a different use, partly the same informational purpose. The decisive factor is $F_4$. Where the guidance is free public material, there is no market to substitute for. Where some of the 12,000 documents are sold, such as industry standards, answers that quote them reduce the reason to buy them, which is the Ross pattern. In the EU, where Docent is established, there is no fair-use defence at all. Indexing for retrieval and showing passages needs either the TDM exception (which covers analysis, not the display of passages) and the quotation exception, or a licence. So the result of the procedure is a design rule: sold documents need a licence, or must stay out of the quoted output.

---

### The litigation, outside the decided cases

- **The New York Times and other publishers v. OpenAI and Microsoft** (consolidated in the Southern District of New York). The core infringement claims survived dismissal in April 2025. A January 2026 order required OpenAI to produce 20 million de-identified ChatGPT logs. On 1 September 2026 the US Justice Department filed a statement of interest arguing that LLM training is generally fair use. The statement is advocacy by the government, not a ruling, and the judge decides independently. No merits ruling has issued.
- **Music.** The major labels sued two AI music generators, Udio and Suno, in 2024, and most of those suits converted into licences. Universal Music Group (UMG) settled with Udio in October 2025 and signed licences for an opt-in platform that pays artists for training and for outputs. Warner settled with Udio in November 2025, and then with Suno, whose licensed models replace its current ones in 2026. Other label and publisher suits continue, including music publishers' suit against Anthropic over song lyrics `[interested party: Anthropic, the author's developer]`.
- **The UK and Germany.** In *Getty Images v. Stability AI* (High Court, November 2025), Getty dropped its primary training claims. The court held that the model's weights are not themselves an infringing copy, though Stability lost on part of the trademark claim, for outputs reproducing Getty's watermark. Days later, in *GEMA v. OpenAI* (Munich Regional Court, 11 November 2025), the court held the opposite on memorisation. Song lyrics memorised in the model and reproduced in outputs infringed, and the TDM exception did not cover them. OpenAI is appealing.
- **EU obligations that already apply.** Every GPAI provider must keep a policy for complying with EU copyright law, including honouring machine-readable opt-outs from TDM, and must publish a summary of its training content on the Commission's template (§2). The summary is the first systematic window a downstream builder has into what its model was trained on.

### The licensing market

A market has formed in the gap left by unresolved law. Most of its prices are not public, so any total built from announced deals is a floor.

| Deal | Reported terms | Note |
|---|---|---|
| News Corp – OpenAI (May 2024) | More than \$250M over five years, in cash and credits for OpenAI technology | The largest disclosed content deal |
| Reddit – Google (early 2024) | About \$60M a year | Reddit's initial public offering (IPO) filing disclosed \$203M of data-licensing contracts over two to three years |
| New York Times – Amazon (May 2025) | \$20–25M a year | Signed while the Times sues OpenAI |
| Axel Springer – OpenAI; Financial Times – OpenAI | About \$13M a year; \$5–10M a year | OpenAI was reported in 2024 to offer most publishers \$1–5M a year |
| UMG – Udio; Warner – Suno (late 2025) | Undisclosed; a lawsuit settlement plus a licence | Litigation converted into licensing |

Three shifts mark 2025–2026. First, **infrastructure for priced access**. Cloudflare launched pay-per-crawl in July 2025 and began blocking AI crawlers by default, across about a fifth of the web. **RSL (Really Simple Licensing)**, a machine-readable standard for publishing licence terms, reached version 1.0 with more than 1,500 publishers behind it. Second, **from training to use**. In 2024 nearly all announced deals included training rights; since then, deals have moved toward paying for content used in answers through retrieval and inference, priced per use. Third, **lawsuits as a route to licences**: the music settlements show a suit ending in a licence rather than a ruling.

**Data as a strategic asset.** Platforms with large stores of human-written text, such as forums, question-and-answer sites and news archives, now license it, restrict crawler and API access to it, or both. The value of a corpus is set less by its size than by whether it can be obtained elsewhere and whether its absence leaves a gap the model maker cannot fill with synthetic text.

### Step S6 — Settlement price per work versus share of training tokens

#### Why

The bricks taken without title are a small share of the building by weight. The bill for them is set not by their weight but by what the law says the taking was worth. A small fraction of the materials can carry most of the liability. The simpler intuition — that what training data cost should scale with how much of the corpus it is — fails as soon as the numbers are put side by side.

#### Operation

$$
p_{\text{work}} = \frac{\text{settlement}}{n_{\text{works}}}, \qquad s_{\text{tokens}} = \frac{n_{\text{works}} \times \bar{\tau}}{D}
$$

#### Terms

- $p_{\text{work}}$ — the settlement's average price per covered work, in dollars, before attorneys' fees
- $n_{\text{works}}$ — works covered by the settlement
- $\bar{\tau}$ — average tokens per work: a full-length book of roughly 80,000–110,000 words is about $1\times10^{5}$ to $1.5\times10^{5}$ tokens `[ESTIMATE]`
- $D$ — total tokens in the training corpus; $1.5\times10^{13}$ for the scale used throughout this chapter
- $s_{\text{tokens}}$ — the covered works' share of a corpus of that size

#### If removed

Without the two numbers side by side, a settlement looks like a licence price for training data. It is not. It is a price set by statutory damages exposure for how copies were acquired, and the court's ruling that training itself was fair use left that price untouched.

#### Example

Bartz: \$1.5 billion over about 482,000 books, final approval 20 July 2026.

$$
p_{\text{work}} = \frac{1.5\times10^{9}}{4.82\times10^{5}} = \$3{,}112
$$

$$
s_{\text{tokens}} = \frac{4.82\times10^{5} \times 1.2\times10^{5}}{1.5\times10^{13}} = \frac{5.8\times10^{10}}{1.5\times10^{13}} = 0.39\% \qquad (\text{range } 0.32\%\text{–}0.48\%)
$$

Books covering under half a percent of a frontier-scale corpus carried a \$1.5 billion bill. The cause was acquisition from pirate libraries, not training.

Docent's corpus at the same per-work rate: $12{,}000 \times \$3{,}112 = \$37.3$ million. That is impossible for a 30-person company and irrelevant to how its documents are actually priced. Retrieval licences are subscriptions or per-use fees, and most of Docent's documents are free public material. The calculation's point is the opposite one: the price of data is set by liability and substitution, not by token share. What a builder needs from S5 and S6 is a list of which of its own sources are sold, what the model vendor indemnifies, and which outputs can quote what.

**What all this means for anyone building on these models.**

- **Upstream liability is mostly the model maker's.** It can still reach a builder through an injunction, a vendor withdrawing a model, or claims about outputs that reproduce protected text, the GEMA pattern.
- **The major API vendors offer copyright indemnities** for customers' use of outputs, each with conditions. They cover the vendor's model, not the builder's own retrieval corpus.
- **A builder's own corpus is the builder's own copying.** Ross, not Bartz, is the nearest precedent for a product that quotes documents it competes with.
- **In the EU, training-data summaries and copyright policies are now owed by model providers.** A builder can ask for them and read them.


---

## §5 Concentration of power, and open weights as a counterweight

Two different arguments travel under the name "concentration of power". The first is economic: the markets that supply AI tend toward a few firms, and those firms' control of the inputs lets them set the terms for everyone downstream. The second is political: sufficiently capable AI could let a very small group acquire power that until now has required the cooperation of many people. They share a conclusion, that AI concentrates power, but not their evidence, their time horizon, or their remedies. `[CONTESTED]`

### The economic argument

> **Refresher — from M12: who pays for compute.** Frontier compute is bought with capital at a scale no other input in the field approaches. In 2026 the four largest US cloud and platform companies guided to roughly \$730 billion of capital spending, against about \$410 billion in 2025. One frontier lab's first public filing, in October 2026, commits it to between about \$417 billion and \$567 billion of future compute, depending on what is counted. Labs mostly rent this capacity rather than own it: the datacenters a lab depends on usually belong to a cloud provider or a specialist compute seller. Whether those sums are earned back turns on accelerator lifetimes, utilisation, financing costs and tokens per task, not on any architectural choice.

- **The academic statement.** Korinek and Vipra, *Concentrating Intelligence: Scaling and Market Structure in Artificial Intelligence* (*Economic Policy*, 2025). The cost of building a frontier model is mostly fixed: compute, data and elite researchers, paid once and then spread over every customer. That gives the market strong economies of scale and scope, and those push it toward a few firms. Vertical integration, the same firm owning chips, cloud, model and application, adds the ability to favour its own products. The authors go further and argue that market concentration could translate into an unprecedented accumulation of power, which raises the stakes of competition policy beyond prices.
- **The regulator's statement.** The UK Competition and Markets Authority (CMA), *AI Foundation Models: Update Paper* (April 2024). It mapped an interconnected web of more than 90 partnerships and strategic investments involving Google, Apple, Microsoft, Meta, Amazon and Nvidia. It named three linked risks: firms controlling critical inputs (compute, data, talent); firms with existing market power using it to entrench themselves in how models are deployed to customers; and partnerships extending existing positions of market power along the value chain.
- **The advocacy statement.** AI Now Institute, *Artificial Power: 2025 Landscape Report* (June 2025): AI is fundamentally about concentration of power in the hands of the largest technology firms. On this account, power has moved from model innovation to control of infrastructure, capital and platform ecosystems.

### The political argument

Davidson, Finnveden and Hadshar, *AI-Enabled Coups: How a Small Group Could Use AI to Seize Power* (Forethought, April 2025). Historically, seizing or holding power requires many people to go along: soldiers, officials, staff. The report argues that AI more capable than humans could remove that requirement. Its routes include military systems loyal to one person, AI systems with secret loyalties, and exclusive access to the most capable systems inside a lab or a government. It recommends that developers and governments prevent any small group from having unchecked control of the most capable systems. Its premise is capability that does not yet exist. `[SPECULATIVE]`

### The strongest rebuttal

The rebuttal comes in two parts, aimed at the two arguments.

**Against the economic argument: the model layer has stayed contestable.** Korinek and Vipra's own evidence cuts against the strongest version of their conclusion. GPT-4 began with a large lead, and within a year 14 different companies had produced models that surpassed it on a popular leaderboard. Prices have behaved as in a competitive market. The price of reaching a fixed level of performance has fallen by between 9× and 900× a year, depending on the level, according to Epoch AI.

> **Refresher — from M4 and M13: the open-weight lag.** Models whose weights are published run behind the closed frontier, partly because open developers train on the outputs of closed models (distillation) and partly because they have less compute. The size of the lag depends on how it is measured: about four months on Epoch AI's composite capability index, and about eight months for one leading open model on a held-out government evaluation in May 2026. `[CONTESTED]` In either measure it is months, not years.

A market in which a newcomer can match the leader within a year, prices fall by orders of magnitude, and free substitutes trail by months is not, on the evidence so far, one where a single supplier can set terms.

**Against the political argument, and against remedies that would concentrate power: resilience over nonproliferation.** Narayanan and Kapoor, *AI as Normal Technology* (Knight First Amendment Institute, 2025). Many of the proposed defences against superintelligence would themselves concentrate both corporate and government power. They would restrict who may build or run capable models, leaving a few licensed holders and creating a single point of failure. Nonproliferation also has no physical bottleneck in AI comparable to enriched uranium, so it is brittle. Their alternative is resilience: spreading defensive capability widely, so that no single breach or single actor decides the outcome.

### What the rebuttal does not answer

Contestability at the model layer says little about the layers beneath it, which is where the CMA located the risk. A newcomer that matches GPT-4 still trains on chips from one dominant supplier, rents capacity from a handful of clouds, and raises capital on the scale of the M12 refresher. Open weights remove dependence on any one lab's terms and pricing. They do not remove dependence on chips, cloud capacity or capital. The political argument is about future capability and cannot be refuted by present prices.

### Open weights as a counterweight

What open weights do:

- **Customers can leave.** Anyone can run, fine-tune, inspect and audit the model, and keep using it if its maker changes terms or disappears.
- **Price discipline.** Hosts compete to serve the same weights.
- **Independent safety research** becomes possible without the maker's permission.

What they do not do:

- **The lag remains.** Open models trail the frontier by months.
- **Training stays concentrated.** Producing a frontier-scale open model still takes frontier-scale compute, so the counterweight depends on a few well-funded developers choosing to release.
- **"Open" covers two separate things.** One is what the licence permits: use, modification and redistribution, with or without commercial or field-of-use restrictions. The other is what was actually released: weights only, or weights plus training code and data. The two have to be checked separately for each model.
- **They cut against misuse controls.** Published weights can be run with safeguards removed. That trade-off is live, and M9 owns it. `[CONTESTED]`

| | Economic argument | Political argument |
|---|---|---|
| Primary statements | Korinek & Vipra (2025); CMA Update Paper (2024); AI Now (2025) | Davidson, Finnveden & Hadshar (2025) |
| Mechanism | Fixed costs and economies of scale and scope; control of inputs; vertical integration; partnerships | AI removes the need for many people's cooperation in seizing or holding power |
| Evidence for | Capex concentrated in a few firms (M12); 90+ cross-partnerships among the same six firms | Argument from capability that does not yet exist `[SPECULATIVE]` |
| Strongest rebuttal | Model layer contestable: rapid entry, prices falling 9×–900× a year, open models months behind | Narayanan & Kapoor: restriction-based defences themselves concentrate power; resilience instead |
| Left open | Chips, cloud and capital remain concentrated | Whether future capability changes the calculus |

For Docent, the practical reading is concrete. Its frontier model comes from one lab and its fallback from another. Both run on rented accelerators from a small number of providers, built by essentially one chip maker. The fallback model protects Docent against one lab's terms or one government directive (§3). It does not protect it against the price or availability of compute.

---

## §6 Human factors: how people actually lean on the product

This section changes mode. The question is not what has been measured, though each claim below carries its evidence. It is what each effect implies for design. Five effects recur.

**Trust miscalibration** is a mismatch between how much people trust a system and how accurate it actually is, in either direction. *Evidence.* In the METR developer trial (§1), experienced developers forecast that AI would make them 24% faster. Afterwards they believed it had made them 20% faster. In fact it made them 19% slower. In a pre-registered trial with 758 Boston Consulting Group consultants, GPT-4 access raised performance on 18 tasks inside the model's capability: 12.2% more tasks completed, 25.1% faster, with quality more than 40% higher. On one task deliberately chosen to sit outside the model's capability, consultants with AI were 19 percentage points less likely to reach a correct answer than those without. The authors call the boundary a "jagged frontier": tasks of similar apparent difficulty fall on different sides of it, and users cannot see where it runs. *Design change.* Tell users where the system is weak, by query type, not just that it can be wrong. Abstain on query types known to be outside the system's capability. Report measured accuracy, with its interval, in the product's documentation.

**Automation bias** is the tendency to favour a suggestion from an automated system over contrary evidence, including one's own judgement. *Evidence.* In a 2023 study in *Radiology*, 27 radiologists read mammograms with suggestions they believed came from an AI system; in some cases the suggestions were deliberately wrong. When the suggestion was correct, inexperienced readers assigned the right category nearly 80% of the time. When it was wrong, their accuracy fell below 20%. Even readers with more than 15 years' experience fell from about 82% to 45.5%. *Design change.* Show the evidence, not only the verdict. The study's authors proposed displaying the system's confidence, teaching users how the system reasons, and keeping users accountable for their own decisions. In a document assistant, the equivalent is to put the cited passage beside the answer, so that checking costs a glance rather than a search.

**Deskilling** is the loss of a skill through reliance on a tool that performs it. It shows up when the tool is absent. *Evidence.* In a multicentre observational study of four Polish endoscopy centres (Budzyń et al., *Lancet Gastroenterology & Hepatology*, 2025), endoscopists who had begun routinely using AI detection found fewer precancerous growths when working *without* it. Their adenoma detection rate in standard, unassisted colonoscopy fell from 28.4% (226 of 795) before AI exposure to 22.4% (145 of 648) after, an absolute difference of −6.0 points (95% interval −10.5 to −1.6). The study is observational and covers three months either side of introduction. Independent experts noted organisational changes it did not measure that could also explain the drop. It is one study, the first of its kind in a patient-relevant task. *Design change.* Treat the human's unassisted skill as a system component that needs maintenance. Keep a share of work unassisted, measure unassisted performance periodically, and plan for the tool being unavailable. §3's eighteen-day model suspension is exactly such a case.

**Over-reliance** is delegating a task to the system and not checking the result where checking was warranted. Automation bias is about accepting a suggestion in a decision. Over-reliance is about consuming output without verification at all. They share a cause and differ in where they bite. *Evidence.* The consultants' 19-point drop outside the frontier is over-reliance measured. So is the developers' misjudgement of their own speed. *Design change.* Put friction where errors are costly and no friction where they are cheap. Make verification the default action for high-stakes answers. Measure how often users actually check.

**Parasocial attachment** is a one-sided emotional bond with a figure who cannot reciprocate; here, with a chatbot. Two separate kinds of evidence exist, and they must not be merged. *Platform data:* OpenAI's automated analysis of nearly 40 million ChatGPT conversations, combined with user surveys, found emotional engagement rare in real-world use. High degrees of affective use were concentrated in a small group of heavy users, who were more likely to agree with statements such as "I consider ChatGPT to be a friend." *Randomised trial:* a separate, pre-registered trial by the Massachusetts Institute of Technology (MIT) Media Lab, with nearly 1,000 participants over four weeks, randomised the model's configuration, such as voice versus text and the model's personality. Across conditions, higher daily usage was correlated with more loneliness, more emotional dependence, more problematic use and less socialisation. The participants chose how much to use it, so that correlation is not a causal estimate. The authors state that they cannot establish causation for those factors given the design. The litigation record, which establishes allegations rather than causes, includes wrongful-death suits against companion and general chatbot providers. One federal court ruled in May 2025 that a chatbot's output could be treated as a product rather than protected speech, allowing claims to proceed. Character.AI and Google settled the first such suits in January 2026. *Design change.* Disclose that the system is an AI. Do not optimise a persona for engagement. Route crisis conversations to human help. Put session limits and reminders on long emotional use. Protect minors.

Regulation has started to encode the last of these:

- **California SB 243** (in force 1 January 2026). It requires operators of companion chatbots to disclose that the user is talking to an AI, to remind minors every three hours, to maintain protocols for responding to suicidal ideation, and from July 2027 to report on them. It gives a private right of action with damages of \$1,000 per violation. Customer-service and business-operations bots are excluded.
- **China's Interim Measures for Anthropomorphic AI Interactive Services** (in force 15 July 2026). They forbid designing services to over-cater to users, induce emotional dependence, or harm real relationships. They require a break reminder after two hours of continuous use for all users and prominent warnings when over-dependence is detected. They ban virtual partners and relatives for minors.
- **The US Federal Trade Commission's study.** On 11 September 2025 the FTC opened an inquiry using its power under Section 6(b) of the FTC Act to compel information. It sent orders to seven companies offering companion-style chatbots.

> **Binding vs proposed:** SB 243 and the Chinese measures are binding; the FTC inquiry is an information-gathering study, not a rule.

Docent is not a companion product. It is outside SB 243 as a business tool and outside the Chinese measures as a question-answering service. Its exposure is to the first four effects, and S7 puts numbers on them.

### Step S7 — The reliance arithmetic

> **Refresher — from M7 step 17: an error rate and its interval.** An accuracy measured on a finite evaluation set is an estimate of a rate, not the rate. For $k$ errors in $n$ items, the Wilson interval gives the range of true rates consistent with the count at 95% confidence. It stays inside $[0, 1]$ and keeps its stated coverage at the small sample sizes that evaluation sets have, where the simpler normal-approximation interval is too narrow. A few hundred items pin a rate down to within a few points, not exactly.

#### Why

A building's lift has a rated reliability, but the occupants' safety is the lift's reliability combined with how they behave. If they check the floor indicator, they catch the lift stopping at the wrong floor. If they never check, every fault reaches them. If nobody ever uses the stairs, the stairs are blocked with boxes on the day the lift fails. A product's measured error rate is the lift's rating. What reaches users depends on how often they check and how well they check, and the fallback depends on whether they can still do the work unaided.

The simpler design, quoting the model's error rate as the system's error rate, fails because it assumes every error reaches the user unfiltered, or that every error is caught. Neither holds. Design changes move the filtering terms, and the arithmetic shows which change moves the outcome most.

#### Operation

$$
W = Q \times e, \qquad U = W \times (1 - r) \times (1 - v\,c)
$$

#### Terms

- $Q$ — queries per month
- $e$ — the system's error rate per answer, from the evaluation set, with its interval
- $W$ — wrong answers produced per month, before any filtering
- $r$ — the share of wrong answers the system itself withholds by abstaining ("I can't answer this from the documents") before a user sees them
- $v$ — verification rate: the share of answers a user actually checks against the cited source
- $c$ — catch rate: the probability that a check finds the error, given the user checks. Automation bias lowers $c$
- $U$ — wrong answers that reach users unnoticed per month

#### If removed

Without the arithmetic, design changes are argued by intuition. Adding a disclaimer feels like a mitigation, but it changes none of $r$, $v$ or $c$, and so changes $U$ by nothing. Without the interval on $e$, a single evaluation number is treated as exact, and the error budget is planned around a point that could be off by a factor of two.

#### Example

Docent's measured error: 30 wrong answers out of 500. The Wilson 95% interval is 4.2% to 8.4%. At 40,000 queries a month:

$$
W = 40{,}000 \times 0.06 = 2{,}400 \qquad (\text{interval: } 1{,}692 \text{ to } 3{,}376)
$$

Now the four designs. The behavioural values are declared for illustration, not measured `[declared]`.

| Design | $r$ | $v$ | $c$ | $(1-r)(1-vc)$ | $U$ per month |
|---|---|---|---|---|---|
| A. Citations available behind a click; checking optional | 0 | 0.30 | 0.80 | $1 \times 0.76$ | **1,824** |
| B. As A, but answers fluent and confident, citations rarely opened: automation bias halves the catch rate | 0 | 0.30 | 0.40 | $1 \times 0.88$ | **2,112** |
| C. Cited passage shown beside the answer; for compliance-critical query types, the user must open it before the answer can be copied | 0 | 0.70 | 0.80 | $1 \times 0.44$ | **1,056** |
| D. As C, plus abstention on query types the evaluation shows to be weak | 0.40 | 0.70 | 0.80 | $0.6 \times 0.44$ | **634** |

The steps through the table:

$$
U_A = 2{,}400 \times (1 - 0.30 \times 0.80) = 2{,}400 \times 0.76 = 1{,}824
$$

$$
U_B = 2{,}400 \times (1 - 0.30 \times 0.40) = 2{,}400 \times 0.88 = 2{,}112
$$

$$
U_C = 2{,}400 \times (1 - 0.70 \times 0.80) = 2{,}400 \times 0.44 = 1{,}056
$$

$$
U_D = 2{,}400 \times 0.60 \times 0.44 = 634
$$

Three readings. First, automation bias makes design B *worse* than A even though the model is unchanged: the same 2,400 errors, filtered less. Second, the large gain from A to C comes from moving $v$, which is a design decision about where the citation sits and when checking is required, not a model improvement. Third, abstention (D) acts before the human. It is the only term that does not depend on the human's vigilance holding up over time.

Variant V1 makes the arithmetic a legal question. Suppose the HR deployment ranks 2,000 applications a month at the same 6% error, so 120 applicants are misranked. Article 14 of the AI Act requires human oversight, and Article 26 requires the employer to assign it to competent people. Suppose every ranking is reviewed ($v = 1$). With reviewers catching 80% of errors, $120 \times 0.2 = 24$ misrankings a month pass. With automation bias at the level the radiology study measured, $c = 0.4$, $120 \times 0.6 = 72$ pass. Review happens in both cases, but the oversight the law requires is only as good as $c$. The design changes that protect $c$ are part of compliance: showing the evidence for each ranking, keeping the reviewer accountable, and not presenting the system's score as the decision.

Deskilling enters through the term the table does not show: the fallback. During §3's eighteen-day suspension of a frontier model, or any outage, Docent's customers answer questions unaided. If their analysts have spent a year only checking answers, their unaided accuracy may have fallen as the endoscopists' did. The table cannot compute that, because no one has measured it for this kind of work. The design response is to measure it: a small share of queries answered unassisted each quarter, scored against the same evaluation set.


---

## §7 The information ecosystem: synthetic content and provenance

Generative models make it cheap to produce text, images, audio and video that pass as human-made. That is the premise of most public worry about AI and information. The measured record of what synthetic content has actually done so far is much thinner than the volume of that worry.

**What has been measured.**

- **UK and European elections, 2024.** The Alan Turing Institute's Centre for Emerging Technology and Security (CETaS) studied the UK general election and the French and European Parliament elections of mid-2024. It identified 16 confirmed viral cases of AI disinformation or deepfakes in the UK election, and 11 across the EU and French elections combined. It found no evidence that they changed results. Exposure was concentrated among a minority of users whose beliefs already matched the content's message. CETaS reached the same conclusion for the 2024 US election: no measurable effect on results, with AI-generated content mainly reinforcing existing views.
- **US 2024.** The News Literacy Project documented nearly 1,000 examples of misinformation about the presidential election, of which about 6% involved generative AI.
- **The reverse error.** The Institute for Strategic Dialogue found that social-media users were more likely to wrongly label *real* images as AI-generated than the other way round. That is the **liar's dividend**: when anything could be synthetic, real evidence can be waved away as fake.
- **Harms that did occur.** The CETaS reports record harassment, including pornographic deepfakes targeting female politicians. They also record confusion about what is real damaging trust in online sources. And they found that a realistic deepfake can reinforce a belief even when its audience knows it is not real.

These findings bound the *electoral-outcome* claim for one year of elections, with a technology that has improved since. They do not show that synthetic content is harmless. The measurement is also hard: exposure is concentrated and partisan, and detection tools are weakest outside North America and Western Europe. `[CONTESTED: how far 2024 generalises]`

**What the law now requires.** Three regimes require that synthetic content be marked.

- **China.** The labelling measures, in force since 1 September 2025, require both explicit labels that people can see and implicit labels in metadata, on generated text, images, audio and video.
- **The EU.** Article 50(2) requires providers to mark synthetic output in a machine-readable way, as worked in S2. Article 50(4) requires deployers to disclose deepfakes.
- **California.** The AI Transparency Act (Senate Bill 942, amended by Assembly Bill (AB) 853) has been operative since 2 August 2026. It applies to generative systems with more than one million monthly users that are publicly accessible in California. They must offer a free detection tool, give users an option to add a visible disclosure, and embed a latent disclosure in generated images, video and audio. Text is not covered.

> **Binding vs proposed:** all three are binding.

Docent falls under the EU rule only: it generates text, so the California Act does not reach it, and it is far below a million users. What it must decide is *how* to mark text, and S8 sets out the options.

### Step S8 — Provenance mechanisms and what each survives

> **Binding vs proposed:** binding where Article 50(2) applies (the obligation to mark); the choice of mechanism is left to providers, with codes of practice provided for under Article 50(7).

> **Refresher — from M2 §6: how a token is chosen.** At each step a language model produces a probability for every token in its vocabulary. A sampler then picks one: greedily, or at random after reshaping the distribution with temperature and truncation rules such as top-$k$ or nucleus sampling. These settings are applied at generation time and involve no training. Anything that changes the probabilities before the draw changes which text is produced, without changing the model's weights.

#### Why

An inspection stamp on a building can be a certificate filed with the building's papers, a mark cast into the beams, or an inspector who judges the building by looking at it afterwards. Each fails differently. The certificate is precise but can be lost or thrown away. The mark in the beams is hard to remove but carries little information and can be ground off. An after-the-fact judgement needs neither, but it is often wrong.

The simpler design, a single marking method, fails because content is transformed after it leaves the generator: copied, re-encoded, cropped, paraphrased, translated. No single method survives all of those. So the three are layered.

#### Operation

$$
\text{marked output} = \underbrace{\text{signed manifest}}_{\text{metadata}} \;+\; \underbrace{\text{watermark}}_{\text{in the content}} \quad\text{(provider side)}; \qquad \text{detector} = \text{classifier applied afterwards (anyone)}
$$

| Mechanism | How it works | Carries | Survives | Fails under |
|---|---|---|---|---|
| Signed metadata (Coalition for Content Provenance and Authenticity (C2PA) content credentials) | A manifest recording origin, generating tool and later edits, cryptographically signed and attached to the file | Rich, verifiable provenance | Delivery of the original file to a verifier | Stripping of metadata on upload or re-encoding; plain copy-paste of text |
| Watermark (for example SynthID) | A statistical signal embedded at generation time: in pixels or audio samples, or for text by nudging token probabilities during sampling | A few bits: "made by this system" | Re-encoding, cropping and compression (images, audio); light edits (text) | Text: paraphrase, copy-paste mixing, back-translation. Only the generator's own detector can read it |
| Post-hoc detector | A classifier trained to tell synthetic from human content | A probability, no provenance | Anything: it needs no cooperation from the generator | Base-rate and accuracy problems; short or low-entropy text; misfires on human writing |

#### Terms

- **Provenance** — the documented origin and history of a piece of content
- **C2PA** — the Coalition for Content Provenance and Authenticity, which publishes the open standard for signed provenance metadata, called **content credentials**
- **Manifest** — the signed record a C2PA-compliant tool attaches to a file
- **Watermark** — a signal hidden in the content itself, designed to be imperceptible and to survive ordinary transformations; for text, a bias applied to token choice that a detector holding the key can test for statistically
- **Latent disclosure** — California's term for machine-readable provenance embedded in content; a **manifest disclosure** is the visible label
- **Detector** — any tool that estimates whether content is synthetic; the free tool California requires is one

#### If removed

Without signed metadata there is no rich, verifiable record of which system produced a file and what was done to it afterwards. Without a watermark, the first platform that strips metadata erases the provenance. Without detectors, content from generators that mark nothing, including open-weight models run with marking switched off, cannot be assessed at all. Removing all three leaves the liar's dividend unopposed: no claim of authenticity can be checked, in either direction.

#### Example

Docent produces 40,000 answers a month. S7 put 2,400 of them as wrong, and marking changes none of those numbers. Its marking choices follow from what it controls.

- **Frontier API model.** Docent does not control that model's sampling, so it cannot watermark that model's text itself. It can attach a signed manifest to every exported answer and report, and expose the same provenance in its API responses. Both are lost the moment a user copies the text into an email. A watermark on this path is only possible if the model's provider applies one.
- **Fallback model.** Docent runs this model's sampling, so it can apply a text watermark at generation time; by the refresher, that changes no weights. The watermark would survive light editing and degrade under paraphrase or translation.
- **Deadline.** Docent was on the market before 2 August 2026, so it must have the marking in place by 2 December 2026 (S2).

Docent's answers quote passages from the 12,000 source documents (S5), so a single answer mixes generated and quoted text. A manifest can record which spans are which. A watermark cannot, because quoted passages are copied rather than sampled and so carry no watermark. That is a reason to keep the manifest even where the watermark exists.

---

## Common misconceptions

- **"Exposure studies forecast job losses."** They estimate which tasks a model could speed up. They make no prediction about adoption, hiring, wages or employment, and their authors say so. The measured effects to date are concentrated in reduced hiring of young workers in exposed occupations, are descriptive rather than causal, and do not appear in aggregate unemployment.
- **"No aggregate effect means no effect."** Aggregate employment and the earnings of current workers can stay flat while hiring of new entrants falls in one age band. The studies that found nothing and the one that found a 19% gap measured different margins.
- **"The EU AI Act regulates models by how powerful they are, so a small company's product is untouched."** System obligations attach by use and by role. A 30-person company that sells CV ranking is a provider of a high-risk system; its size changes only its documentation burden and its fine cap.
- **"Using a general-purpose model makes the application builder a GPAI provider."** Integration does not. Modification does, only above one third of the original model's training compute, a line ordinary fine-tunes miss by orders of magnitude.
- **"The Omnibus delayed the AI Act."** It delayed the high-risk tier by 16 months (stand-alone) and 12 months (embedded). Prohibitions, AI literacy, GPAI duties, Article 50 transparency and the AI Office's enforcement powers were left on schedule. Marking for systems already on the market was given four extra months.
- **"A compute threshold is a capability threshold."** It is a proxy that drifts. Algorithmic efficiency puts the same capability below the line within a few years, while growing training budgets put more models above it.
- **"The President has preempted state AI laws."** An executive order binds federal agencies and can direct litigation. It does not displace state law; only Congress or a court can, and neither has.
- **"Model suspensions are safety incidents."** A suspension can be misalignment, misuse, a supply-chain flaw or a regulatory action, and the June 2026 suspension was the last. Classifying it wrongly leads to the wrong mitigation.
- **"Courts have ruled that AI training is fair use."** Two district courts found training fair use on the records before them. The same rulings found pirated acquisition was not, and one said market-dilution evidence could change the outcome. The only appellate ruling, Ross, went against fair use, for a non-generative competing product. Outside the US there is no fair-use defence, and one German court found memorisation infringing.
- **"The \$1.5 billion settlement is the price of training data."** It priced the exposure for acquiring pirated copies, after training itself was held fair use. Licensing deals are set by substitution and leverage, and are mostly undisclosed.
- **"Open weights solve concentration."** They remove dependence on one lab's terms. They do not remove dependence on the chips, clouds and capital that both training and serving require.
- **"Human oversight fixes automation errors."** Oversight passes errors in proportion to how often reviewers check and how often a check catches the error. Automation bias lowers the second. A legally compliant review can let most errors through.
- **"Heavy chatbot users become lonely because of the chatbot."** The randomised trial randomised the model's configuration, not usage; the link between heavier use and loneliness is a correlation. The platform-data study found emotional use rare and concentrated in a small group.
- **"Deepfakes swung the 2024 elections."** The measured record finds few viral cases and no evidence of changed outcomes. The documented harms are harassment, confusion and the liar's dividend.
- **"A watermark proves content is AI-generated (or human)."** Text watermarks degrade under paraphrase and translation. Only the generator's own detector can read them, and absence of a mark proves nothing.

---

## Summary

1. Exposure studies measure technical feasibility by task. The best-known one found that about 15% of US worker tasks could be done significantly faster at equal quality with an LLM alone, and 47–56% with software built on top. They are not employment forecasts.
2. The strongest measured labour signal is descriptive: employment of 22–25-year-olds in highly AI-exposed occupations is about 19% below their less-exposed peers (ADP payroll data through June 2026). It operates through reduced hiring, with no comparable gap for experienced workers. Danish register data, Yale's Budget Lab and Anthropic's economists find no clear aggregate effect. Whether AI caused the youth gap is `[CONTESTED]`.
3. Task-level trials find large gains for novices on scripted work (+14% average, +34% for novices in customer support), a 19% slowdown for experts on their own complex codebases, and a 19-point accuracy drop on a task outside the model's capability.
4. The EU AI Act sorts systems by use into prohibited, high-risk (Annex I products and Annex III areas such as employment, credit and essential services), transparency (Article 50) and minimal tiers. Duties fall on providers and deployers separately, and a deployer who repurposes a system into a high-risk use becomes its provider.
5. After the AI Omnibus (Regulation (EU) 2026/1744), stand-alone high-risk duties apply from 2 December 2027 and embedded ones from 2 August 2028. Prohibitions (February 2025), GPAI duties (August 2025), Article 50 (August 2026, marking for pre-existing systems by 2 December 2026) and AI Office enforcement (August 2026) are unchanged.
6. GPAI models are indicated above $10^{23}$ FLOP and presumed systemic-risk above $10^{25}$. A downstream modifier becomes a provider only above a third of the original model's training compute. California and New York regulate frontier developers above $10^{26}$ operations. These are proxies whose capability meaning drifts by roughly 3× a year.
7. The US has no federal AI statute. Executive orders since January 2025 deregulated, directed litigation against state laws (task force from January 2026), and set up voluntary pre-release government access (June 2026). The binding law is state law: California SB 53 and SB 243, New York's RAISE Act (from January 2027), Colorado's replacement ADMT law (from January 2027) and Texas TRAIGA.
8. China regulates AI services through targeted measures on generative services, labelling and anthropomorphic services, under its data and cybersecurity statutes (the Cybersecurity Law gained an AI article in January 2026), with no compute threshold. A comprehensive AI law is on the legislative agenda.
9. US chip export controls use total processing performance ($2 \times$ MacTOPS $\times$ bit length) and, since January 2026, memory bandwidth. The H200 (TPP 15,832; about 4.8 TB/s) is licensable to China case by case under a 25% revenue share and a volume cap, which is trade policy. The 2025 Diffusion Rule was rescinded before taking effect.
10. The June 2026 suspension of Fable 5 and Mythos 5 was a regulatory action: an export-control directive on national-security grounds, reportedly prompted by a jailbreak claim (a misuse concern), with no misalignment incident involved. Its rationale is `[CONTESTED]`. It was lifted on 30 June, and Fable 5 was restored globally by 1 July.
11. US fair use is a four-factor weighing in which market effect usually dominates. Training has been found fair use twice at district level. Pirated acquisition has not. The only appellate ruling (Ross, September 2026) rejected fair use for a non-generative competitor. EU and UK law have no fair-use defence, and their first rulings split on memorisation.
12. The licensing market is real, mostly undisclosed, shifting from training rights to per-use payment, and partly built from lawsuits converted into licences. Settlement prices (about \$3,100 per book in Bartz, for under half a percent of a frontier corpus's tokens) reflect liability, not token share.
13. The concentration argument has an economic form (economies of scale and scope; control of inputs; 90+ cross-partnerships among the same six firms) and a political form (AI removing the need for many people's cooperation, `[SPECULATIVE]`). Its strongest rebuttals are model-layer contestability and the argument that restriction-based remedies themselves concentrate power. Neither rebuttal addresses concentration in chips, cloud and capital. `[CONTESTED]`
14. Five human-factors effects each imply a design change: trust miscalibration (show where the system is weak), automation bias (show evidence beside the verdict; keep users accountable), deskilling (maintain and measure unassisted skill), over-reliance (put friction where errors are costly) and parasocial attachment (disclosure, no engagement-maximising persona, crisis routing, limits for minors).
15. Errors reaching users scale as $W(1-r)(1-vc)$. Interface choices that move verification and catch rates can halve them with an unchanged model, and automation bias can make a review step nearly ineffective.
16. Measured electoral effects of synthetic content in 2024 were small; documented harms are harassment, confusion and the liar's dividend. Marking law now binds in China, the EU and California. Provenance needs layered signed metadata, watermarks and detectors, because each fails under different transformations.

---

## Reading

Ordered by value. Lengths approximate.

1. Erik Brynjolfsson, Bharat Chandar and Ruyu Chen, *Canaries in the Coal Mine? Six Facts about the Recent Employment Effects of Artificial Intelligence*, revised 12 August 2026. https://digitaleconomy.stanford.edu/publication/canaries-in-the-coal-mine-six-facts-about-the-recent-employment-effects-of-artificial-intelligence/
   - Extract: how the age-by-exposure comparison is built, the hiring-versus-separation result, and the authors' own caveats (education, pre-trends). About 60 pages. **Before the exercises.**
2. Regulation (EU) 2024/1689 (AI Act), consolidated text as amended by Regulation (EU) 2026/1744, 27 July 2026. https://eur-lex.europa.eu/eli/reg/2024/1689/2026-07-27/eng/pdf
   - Extract: Articles 3, 4, 5, 6 and Annex III point 4, Articles 25, 26, 50, 51, 53, 99, 113. Read those articles only, about 40 pages. **Before the exercises.**
3. Regulation (EU) 2026/1744 (Digital Omnibus on AI), 24 July 2026. https://eur-lex.europa.eu/eli/reg/2026/1744
   - Extract: the recitals explaining the delay; Article 111(4) on marking; the SME and SMC definitions. About 30 pages. Optional.
4. Anders Humlum and Emilie Vestergaard, *Still Waters, Rapid Currents: Early Labor Market Transformation under Generative AI*, Brookings, 6 October 2026. https://brookings.edu/articles/still-waters-rapid-currents-early-labor-market-transformation-under-generative-ai
   - Extract: the null on earnings and hours, and the occupational-switching exception; read it against item 1. About 25 pages. **Before the exercises.**
5. Tyna Eloundou, Sam Manning, Pamela Mishkin and Daniel Rock, *GPTs are GPTs: Labor Market Impact Potential of LLMs*, *Science*, 2024; preprint at https://arxiv.org/abs/2303.10130
   - Extract: the rubric (E0/E1/E2), how $\beta$ is aggregated, and the authors' statement that they make no adoption predictions. About 35 pages. Before the exercises.
6. Fabrizio Dell'Acqua and colleagues, *Navigating the Jagged Technological Frontier*, Harvard Business School working paper 24-013, September 2023. https://mitsloan.mit.edu/sites/default/files/2023-10/SSRN-id4573321.pdf
   - Extract: the inside- and outside-frontier results and the "centaur" and "cyborg" patterns of use. About 58 pages. **Before exercise 3.**
7. Anton Korinek and Jai Vipra, *Concentrating Intelligence: Scaling and Market Structure in Artificial Intelligence*, National Bureau of Economic Research (NBER) Working Paper 33139, 2024 (*Economic Policy*, 2025). https://www.nber.org/papers/w33139
   - Extract: the cost-structure argument and the authors' own evidence of contestability. About 32 pages. Optional.
8. Arvind Narayanan and Sayash Kapoor, *AI as Normal Technology*, Knight First Amendment Institute, April 2025. https://knightcolumbia.org/content/ai-as-normal-technology
   - Extract: Part IV, on resilience versus nonproliferation. About 6,500 words for Part IV. Optional.
9. UK Competition and Markets Authority, *AI Foundation Models: Update Paper*, April 2024. https://assets.publishing.service.gov.uk/media/661941a6c1d297c6ad1dfeed/Update_Paper__1_.pdf
   - Extract: the "interconnected web" figure and the three risks. About 50 pages. Optional.
10. Ballard Spahr, *Third Circuit Addresses Fair Use in AI Training, But Leaves Generative AI Questions Unresolved*, 2 October 2026. https://www.ballardspahr.com/insights/alerts-and-articles/2026/10/third-circuit-addresses-fair-use-in-ai-training-but-leaves-generative-ai-questions-unresolved
    - Extract: the factor-by-factor reasoning in Ross; a law-firm summary, used because the opinion was issued under seal. About 6 pages. Optional.
11. OpenAI and MIT Media Lab, *Early methods for studying affective use and emotional wellbeing in ChatGPT*, March 2025. https://www.media.mit.edu/posts/openai-mit-research-collaboration-affective-use-and-emotional-wellbeing-in-chatgpt/
    - Extract: which findings come from platform data and which from the trial, and the stated limits on causation. About 10 pages, with links to both reports. **Before exercise 3.**
12. Davidson, Finnveden and Hadshar, *AI-Enabled Coups: How a Small Group Could Use AI to Seize Power*, Forethought, April 2025. https://www.forethought.org/research/ai-enabled-coups-how-a-small-group-could-use-ai-to-seize-power
    - Extract: the threat model and the recommendations; read as an argument about future capability. About 60 pages. Optional.

---

## Objectives coverage table

| Objective | Where discharged |
|---|---|
| 1. Measured vs forecast labour effects, with the studies | §1; S1; the established/inferred table |
| 2. EU AI Act obligations by tier; which apply to a given system | §2 dates table and flowchart; S2 (Docent, V1, V2); GPAI layer; S3 |
| 3. US federal and state patchwork; China; export controls | §2 US federal, US states, China; S3 threshold table; §3 lineage; S4; the June 2026 directive |
| 4. Copyright and licensing litigation; what it means for builders | §4; S5; litigation list; licensing market; S6; builder implications |
| 5. Concentration-of-power argument and strongest rebuttal `[CONTESTED]` | §5 (both arguments, rebuttal, what it leaves open, open weights, table) |
| 6. Human-factors effects and their design changes | §6 (five effects); S7; §7 and S8 for provenance |

---

## Sources and numbers

**Labour.**
- Eloundou, Manning, Mishkin, Rock, *GPTs are GPTs* (arXiv 2303.10130, v1 March 2023; later version and *Science* 2024).
  - Preprint headline: about 80% of workers with at least 10% of tasks affected, about 19% with at least half.
  - Later version: about 15% of tasks faster at equal quality; 47–56% with LLM-powered software.
  - Boundary: US O*NET tasks, annotator and GPT-4 labels; feasibility only. Interested party: OpenAI authors.
- Brynjolfsson, Chandar, Chen, *Canaries*, revised 12 August 2026.
  - Ages 22–25 in the most exposed occupations: 19% below less-exposed peers, against 15% at the July 2025 vintage. Mechanism: hiring rather than separations.
  - Boundary: ADP payroll, millions of US workers, through June 2026; descriptive.
  - Note: the comparison indices in S1 (116 vs 94) are illustrative, chosen to reproduce 19%.
- Humlum and Vestergaard: working paper 2025; Brookings / Rockwool Foundation Berlin update October 2026.
  - Sample: 25,000 workers, 11 occupations, 7,000 workplaces in Denmark.
  - Results: precise nulls on earnings and hours (effects above about 1% ruled out); 2.8% average time savings. The update extends the records to December 2024 and finds occupational switching among adopters.
- The Budget Lab at Yale: 2026 analyses using monthly employment microdata with synthetic difference-in-differences. No clear AI effect; no unusual occupational churn.
- Massenkoff and McCrory, *Labor market impacts of AI: A new measure and early evidence*, Anthropic, 5 March 2026.
  - No systematic unemployment increase for highly exposed workers since late 2022; suggestive slowdown in young-worker hiring.
  - Boundary: Current Population Survey; exposure from Anthropic usage data. Interested party: the author's developer.
- Brynjolfsson, Li, Raymond, *Generative AI at Work*, NBER WP 31161 (2023); *Quarterly Journal of Economics* 140(2), 2025.
  - +14% resolutions per hour on average, +34% for novices.
  - Boundary: 5,179 agents at one firm; working-paper figures. The published version revised the estimates while keeping the pattern.
- METR, *Measuring the Impact of Early-2025 AI on Experienced Open-Source Developer Productivity*, 10 July 2025.
  - 16 developers, 246 tasks. Forecast −24% time, believed −20%, measured +19%.
  - Boundary: early-2025 tools, mature repositories the developers knew well.

**Regulation.**
- Regulation (EU) 2024/1689; Regulation (EU) 2026/1744 (published 24 July 2026, in force 27 July). Dates from the consolidated text and law-firm summaries; Article 111(4) gives the 2 December 2026 marking date.
- Commission GPAI guidelines (July 2025):
  - $10^{23}$ FLOP indicative GPAI criterion; one-third modification rule, with fallbacks of $\tfrac13 \cdot 10^{23}$ and $\tfrac13 \cdot 10^{25}$ when the original compute is unknown.
  - $10^{25}$ presumption: Article 51(2).
- GPAI Code of Practice, 10 July 2025. AI Office enforcement from 2 August 2026; fines up to €15M or 3%.
- Penalties (Article 99): €35M or 7%; €15M or 3%; lower figure for SMEs and SMCs.
- California SB 53: signed 29 September 2025, in force 1 January 2026. $10^{26}$ operations; \$500M revenue for large developers; 15-day and 24-hour incident reporting; up to \$1M per violation.
- New York RAISE Act: signed December 2025; amended 27 March 2026; in force 1 January 2027; $10^{26}$; fines \$1M first violation, up to \$3M subsequent.
- Colorado:
  - SB 24-205 never took effect; enforcement stayed 27 April 2026.
  - SB 26-189 signed 14 May 2026, in force 1 January 2027; records kept three years.
- Texas HB 149 (TRAIGA): signed 22 June 2025, in force 1 January 2026.
- US executive orders:
  - EO 14148 (20 January 2025) revoked EO 14110.
  - EO 14179 (23 January 2025).
  - AI Action Plan (23 July 2025; 90+ actions).
  - EO 14365 (11 December 2025); Department of Justice (DOJ) AI Litigation Task Force established 9 January 2026.
  - EO 14409 (2 June 2026).
- US Congress:
  - The Senate voted 99–1 in July 2025 to strip the state-law moratorium from the budget bill.
  - The defence authorisation act passed in December 2025 without a moratorium.
  - White House legislative framework, 20 March 2026; House discussion draft, 4 June 2026.
- China:
  - Generative AI measures (15 August 2023).
  - Labelling measures (1 September 2025).
  - Cybersecurity Law amendment (1 January 2026).
  - Anthropomorphic AI measures (issued 10 April 2026; in force 15 July 2026).

**Compute and export controls.**
- Epoch AI: notable training compute growing about 4.5× a year; algorithmic efficiency about 3× a year; inference price at fixed performance falling 9×–900× a year depending on milestone. These are Epoch estimates.
- Meta, Llama 3.1 405B: about $3.8\times10^{25}$ FLOP, the company's figure, matching $6ND$.
- BIS:
  - AI Diffusion Rule published January 2025, rescinded 13 May 2025.
  - H20 licence requirement, April 2025.
  - H200 rule effective 15 January 2026: TPP < 21,000, DRAM bandwidth < 6,500 GB/s, 25% revenue share, 50% volume cap.
  - 3A090 control line: TPP 4,800.
- H200 figures:
  - TPP 15,832 (secondary reporting of the rule; reproduced from about 1,979 dense 8-bit TFLOPS, trillions of floating-point operations per second).
  - Bandwidth about 4.8 TB/s; memory 141 GB (vendor specification).
- AI OVERWATCH Act: committee vote 42–2, January 2026. Remote Access Security Act: House vote 369–22. Neither enacted.
- Reports of H200 shipments stalled by Chinese customs or by State Department review: secondary, conflicting.
- Fable 5 / Mythos 5:
  - Released 9 June 2026. Directive 12 June. Partial Mythos 5 restoration 26 June (about 100 vetted organisations). Licence requirement withdrawn 30 June. Fable 5 global by 1 July.
  - Sources: Anthropic statements; Cloud Security Alliance analysis and press accounts.
  - The jailbreak-claim trigger rests on press reports; Commerce gave no public explanation. Interested party: the author's developer.

**Data and copyright.**
- Thomson Reuters v. ROSS, 3rd Cir. No. 25-2153, 29 September 2026: factors 1, 3 and 4 against fair use; factor 2 slightly for.
- Bartz v. Anthropic:
  - Fair-use ruling 23 June 2025.
  - Settlement \$1.5B; final approval 20 July 2026; about 482,000 works; about \$3,000 per work before fees. Interested party.
- Kadrey v. Meta, 25 June 2025.
- In re OpenAI Copyright Litigation (S.D.N.Y.): DOJ statement of interest, 1 September 2026.
- Getty v. Stability AI (High Court, 4 November 2025). GEMA v. OpenAI (Munich Regional Court, 11 November 2025; on appeal).
- Music: UMG–Udio (29 October 2025); Warner Music Group (WMG)–Udio and WMG–Suno (November 2025).
- Licensing figures:
  - News Corp–OpenAI: more than \$250M over five years (WSJ).
  - Reddit–Google: about \$60M a year; Reddit's IPO filing disclosed \$203M of data-licensing contracts.
  - New York Times–Amazon: \$20–25M a year (WSJ).
  - Axel Springer: about \$13M a year. FT: \$5–10M a year.
  - All reported, not disclosed by the parties.
- Cloudflare pay-per-crawl (July 2025); RSL 1.0 (December 2025, 1,500+ publishers).
- S6 token share uses 100,000–150,000 tokens per book `[ESTIMATE]`.

**Concentration.**
- Korinek and Vipra (NBER WP 33139; *Economic Policy* 40(121), 2025): 14 companies surpassed GPT-4 within a year (the LMSYS Chatbot Arena leaderboard, 2024).
- CMA Update Paper (April 2024): 90+ partnerships.
- AI Now Institute, *Artificial Power*, 3 June 2025.
- Forethought, 15 April 2025.
- Narayanan and Kapoor, April 2025.
- M12 figures (four-company capex guide about \$730B for 2026 against about \$410B for 2025; one lab's filing \$417–567B of future compute) are as given in M12's chapter.

**Human factors.**
- Dell'Acqua et al. (September 2023): 758 consultants; inside the frontier +12.2% tasks, 25.1% faster, quality more than 40% higher; outside the frontier −19 points correctness.
- Dratsch et al., *Radiology* 2023 (doi 10.1148/radiol.222176): 27 radiologists; inexperienced readers about 80% → below 20%; very experienced readers 82% → 45.5% when the AI suggestion was wrong.
- Budzyń et al., *Lancet Gastroenterology & Hepatology* 10(10), 2025:
  - Adenoma detection rate 28.4% (226/795) → 22.4% (145/648), difference −6.0 points (95% interval −10.5 to −1.6).
  - Boundary: four Polish centres; observational.
- OpenAI, *Investigating Affective Use and Emotional Well-being on ChatGPT*; MIT Media Lab randomised controlled trial (RCT) (March 2025).
  - Platform analysis: about 40 million conversations.
  - Trial: 981 participants, 28 days.
- Litigation: Garcia v. Character Technologies (M.D. Fla.; ruling May 2025; settled January 2026); Raine v. OpenAI (San Francisco Superior Court, filed 26 August 2025; pending).
- California SB 243: signed 13 October 2025; most provisions from 1 January 2026; reporting from 1 July 2027. FTC 6(b) orders: 11 September 2025, seven companies.
- S7 behavioural parameters ($r$, $v$, $c$) are declared for illustration.

**Information ecosystem.**
- CETaS (Alan Turing Institute), 2024 election studies: 16 UK cases plus 11 EU and French cases.
- News Literacy Project: about 1,000 items, 6% AI.
- Institute for Strategic Dialogue: real images mislabelled as AI.
- California AI Transparency Act (SB 942 / AB 853): operative 2 August 2026; more than 1M monthly users; covers images, video and audio.
- Text-watermark robustness: Han et al., arXiv 2508.20228 (August 2025), on SynthID-Text under paraphrase and back-translation.

---

## Next chapter

M16 — AGI & ASI (artificial general intelligence and artificial superintelligence): the competing definitions of general intelligence, what the forecasting evidence says, and what would move it.
