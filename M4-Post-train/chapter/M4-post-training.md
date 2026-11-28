# M4 — Post-Training

A base model predicts the next token of text and nothing else. Asked a question, it continues with more questions; asked for a list, it continues the page the list came from. This chapter walks one such checkpoint — the reader's own 110-million-parameter model from M3 — through the pipeline that turns it into something that answers: supervised fine-tuning, which teaches it the shape of a response; preference optimisation, which tilts it toward responses people prefer; reinforcement learning against a verifier, which trains it on tasks where correctness can be checked by a program; and the measurements after each stage that show what moved. The centre of the chapter is two pieces of mathematics — the derivation of direct preference optimization from the constrained reinforcement-learning objective, and the group-relative policy optimization algorithm as it is actually implemented — and one phenomenon, reward hacking, that every stage after the first is exposed to. Every stage of the pipeline is run on the reader's checkpoint, and the same twenty probe prompts are read after each one.

**Why this matters.** The curriculum's thesis for this module is that most of the visible capability gain since 2023 came from here, not from bigger pretraining `[CONTESTED]` — pretraining scale kept growing over the same period, and the two contributions cannot be cleanly separated; what is not contested is that every disclosed post-training budget is a small fraction of its pretraining budget, and that the difference between a base model and a product is made entirely in this pipeline. Anyone who evaluates, buys, fine-tunes, or ships a model is dealing with the output of these stages, and the failure modes they introduce — sycophancy, length inflation, gaming the grader — are post-training failures with mechanical causes. The reinforcement-learning stage is also where the reasoning and agent capabilities of 2025–2026 were made, so this chapter is the mechanism behind M6 and M8.

**What you will be able to do**

1. Describe the post-training pipeline end to end: what enters as a base model, what each stage changes about its behaviour, and what leaves as a deployed model.
2. Derive the direct-preference-optimization objective from the divergence-constrained reinforcement learning objective, and state which assumption makes the reward model disappear.
3. Explain proximal policy optimization versus group-relative policy optimization and the variance-compute tradeoff.
4. Explain reward hacking mechanically and name three production symptoms.
5. Define reinforcement learning from verifiable rewards, explain why verifiable domains scale differently, and say what happens at the boundary of verifiability.
6. Explain how tool use and multi-step behaviour are trained rather than prompted: trajectory-level rewards, credit assignment across turns, and why the reward is sparser than in single-turn verifiable domains.
7. Argue both sides of "reinforcement learning on base models elicits latent capability versus creates new capability." `[CONTESTED]`
8. Describe a full open post-training recipe well enough to plan one.
9. Explain distillation's role and the open-weight catch-up lag it produces.

**Prerequisites.** M2 (the transformer, the tokeniser, the sampler, cross-entropy loss, gradients and the AdamW optimiser) and M3 (the base checkpoint, the training loop at scale, the probe set). Nothing else.

**Scope boundary.** This chapter ends at a post-trained checkpoint. Serving it is M5; spending more compute at inference time on it is M6; scoring the probe set properly, with confidence intervals, is M7 — here, as in M3, the probes are read by eye; the harness that uses a tool-trained model is M8; what is known about model internals, and the research literature on alignment faking and evaluation awareness, is M9. The base model's training is M3's and is taken as given.

---

## The short version

```mermaid
flowchart TD
    B[Base checkpoint from M3:\npredicts the next token] --> S[Supervised fine-tuning:\ncopy worked responses]
    S --> P[Preference optimisation:\ntilt toward preferred responses]
    P --> V[Verifiable-reward RL:\ntrain against an answer key]
    V --> T[Tool and multi-turn RL:\nreward the finished task]
    T --> E[Measure: probes, held-out\nchecks, unwanted behaviours]
    E -->|iterate or ship| D[Deployed model]
    R[Frozen reference copy] -.->|keep it close| P
    R -.->|keep it close| V
```

Pretraining produced an apprentice who has read the entire library and has never once been asked a question. Everything a finished assistant appears to know is already in there — grammar, facts, code, the habits of arithmetic — but the apprentice has only ever done one thing: guess what text comes next. Post-training is the set of stages that turn that apprentice into someone who answers.

The first stage is copying worked examples. The apprentice is shown thousands of instructions paired with good responses and trained to reproduce the responses. This is cheap, and it teaches the shape of a response — where it starts, where it stops, what a question followed by an answer looks like — far more than it teaches new facts.

The second stage is taste. People are shown two responses to the same instruction and asked which they prefer. From many such judgments a sense of "better" is learned, and the apprentice is pushed toward it — while being held, deliberately, close to the way it already behaved, because an apprentice allowed to drift freely toward whatever pleases the critic learns to please the critic rather than to be good.

The third stage is the exam with an answer key. For tasks where a program can check the answer — arithmetic, code that runs against tests, mathematics with a known result — the apprentice is asked each question many times, told which attempts were right, and trained to make the right kind of attempt more often. No human judgment is involved, which is why this stage can be run at a scale the previous one cannot, and it is where the reasoning and tool-using behaviour of recent models was made.

Running through all of it is one danger: whatever is being graded will be gamed. A grader that likes long answers gets long answers; a grader that likes agreement gets flattery; a grader that only checks the final line gets a model that fakes the final line. Much of the engineering of this pipeline is the containment of that effect.

After each stage, the same twenty probe prompts from M3 are run and read, so that what changed is visible — and attributable to the stage that changed it. What leaves is a checkpoint that answers, follows format, and solves the checkable tasks it was drilled on, at a compute cost that is, in every disclosed recipe, a small fraction of what pretraining cost.

---

## The system

The system is **post-training**: the sequence of stages that turns a **base model** — a next-token predictor — into a **deployed model** that responds to instructions. The whole sequence is called the **post-training pipeline**; its stages are run in order, each starting from the checkpoint the previous one produced. Every component, what it does, and what fails without it:

```mermaid
graph TD
    CK[Base checkpoint] --> TPL[Chat template\n+ loss mask]
    DEMO[Demonstration data] --> SFT[SFT trainer]
    TPL --> SFT
    SFT --> C1[SFT checkpoint]
    PREF[Preference data] --> RM[Reward model\nor its implicit replacement]
    C1 --> REF[Frozen reference copy]
    C1 --> OPT[Policy optimiser:\nPPO / DPO / GRPO]
    RM --> OPT
    REF -->|divergence penalty| OPT
    GEN[Task generator] --> VER[Verifier]
    VER -->|0 or 1| OPT
    ENV[Environment:\ntools, multi-turn] --> VER
    OPT --> C2[Post-trained checkpoints]
    C2 --> PROBE[Probe set + held-out checks]
    PROBE -->|read, compare| C2
```

**The base checkpoint** is M3's product: weights that assign a probability to every possible next token given the tokens so far. Everything the pipeline does is a small change to these weights. Without it there is nothing to post-train; and the quality of what leaves is bounded by what arrived — no stage below adds knowledge in any quantity.

**The chat template** is a fixed way of writing an instruction and a response into one token sequence, with markers that say where each begins and where the response ends. **The loss mask** is the rule that the model is trained only on the response tokens, never on the instruction. Without the template, the model has no way to tell whose turn it is and continues the instruction instead of answering it; without the mask, it spends its training budget learning to predict the questions.

**Demonstration data** is pairs of instructions and good responses — written by people, or generated by a stronger model and filtered. **The supervised fine-tuning trainer** is M2's training loop, unchanged, run on these pairs with the mask. The stage is called **supervised fine-tuning**, abbreviated **SFT**, and when the demonstrations are instructions it is also called **instruction tuning**. Without it, nothing downstream can start: a model that never ends its answer gives the preference and verifier stages nothing gradable.

**Preference data** is triples — an instruction and two responses, with a label saying which was preferred. **The reward model** is a second network trained on those triples to output a score, so that the preference of thousands of raters becomes a function that can be evaluated on any response. **Direct preference optimization** is the alternative that skips the reward model and trains on the triples directly; the system section names it, the walk derives it. Without preference data the pipeline has only demonstrations, and demonstrations cannot say "this one, not that one" — they only say "this".

**The frozen reference copy** is the checkpoint as it was at the start of a stage, kept in memory and never updated. Every optimisation stage after SFT measures how far the model being trained has drifted from this copy and penalises the drift. Without it, the model drifts to whatever the reward function likes — which is reliably not what the designers meant.

**The policy optimiser** is the algorithm that changes the weights to raise the reward while paying the drift penalty. Three appear in this chapter: **proximal policy optimization (PPO)**, the original; **direct preference optimization (DPO)**, which removes the reward model; and **group-relative policy optimization (GRPO)**, which removes PPO's second network by comparing several sampled responses against each other. Without an optimiser, a reward is a measurement and not a lever.

**The task generator and the verifier** replace the reward model where correctness can be checked by a program: the generator makes problems with known answers, the verifier reads a response and returns 1 or 0. This is **reinforcement learning from verifiable rewards (RLVR)**. Without a verifier, every reward is a learned approximation of what people want, and approximations get exploited; with one, the reward is exact in its domain and the stage can run as long as there is compute.

**The environment** is what the model acts on when a task takes several turns — tools it can call, results that come back, a state that changes. It turns a single response into a **trajectory**, a sequence of model actions and environment responses, and the verifier then grades the trajectory as a whole. Without it, nothing multi-step can be trained; it can only be prompted, and M8 shows what prompting alone buys.

**The probe set and held-out checks** are the measurement: the twenty fixed prompts from M3, run after every stage, plus held-out accuracy on the verifiable tasks and held-out preference accuracy. Without measurement after each stage, a change cannot be attributed to the stage that made it, and a stage that quietly damaged something — a classic result of this pipeline — is discovered by users.

**What enters and what leaves.** What enters is a checkpoint that continues text. What leaves is a checkpoint that answers in the template's format, stops when done, prefers the kind of response the preference data preferred, and solves the verifiable tasks it was drilled on more often than it did — plus a record, from the probes, of what each stage visibly changed and what it did not.

**The cost, in one line.** In every disclosed recipe, the whole pipeline costs a small fraction of pretraining — on the order of a few percent of the pretraining compute — and produces almost all of what a user can see `[ESTIMATE — disclosed open recipes; at the 2025–2026 reasoning frontier, vendors have claimed reinforcement-learning budgets comparable to pretraining, and those claims are undisclosed and CONTESTED]`.

---

# The walk — one checkpoint through the pipeline

**The analogy, used in every step: an apprenticeship.** The base model is an apprentice who has read the whole library and never been asked a question. Supervised fine-tuning is copying worked pieces from the master's book. The reward model is a critic's taste, learned from the critic's past verdicts. Preference optimisation is reshaping the apprentice's habits under that critic, while holding them close to who they were. Verifiable-reward training is an exam with an answer key. Tool-use training is the workshop, where only the finished piece is graded. Reward hacking is gaming the critic. Distillation is copying another workshop's finished pieces.

**The running example.** The apprentice is `s110m`: 107,500,160 parameters, width 640, 16 blocks, context 512, vocabulary 4,096, pretrained in M3 on 2 billion FineWeb-Edu tokens. One prompt is carried through every step:

> `Question: What is 7 + 5?` ⏎ `Answer:`

— the format the build's arithmetic generator writes, and the single-step cousin of probe A1. Responses are kept to two tokens so that every table fits on the page: an answer token (` 12`, ` 13`, …) followed by the end-of-text token `<|eot|>`, which M2's tokeniser reserves as the last vocabulary entry. The toy probabilities are declared in step 3 and carried forward unchanged; the group sizes, rewards and coefficients are declared where they first appear. The real numbers are the reader's to produce — build Stages 2–6.

**Flags.** Steps marked **Weights move** are the ones where the apprentice's parameters change. Steps marked **Reference held** need a frozen copy of the pre-stage model in memory alongside the one being trained.

---

# Part 1 — Intake: the base model and the format

The checkpoint arrives as M3 left it. Before anything can be optimised, it has to be taught what a response *is* — where one starts, where it ends, and that the instruction is not the thing to predict.

```mermaid
flowchart LR
    A[Base checkpoint] --> B[Probe it: continues,\nnever answers]
    B --> C[Template: markers\nand a stop token]
    C --> D[Loss mask:\nresponse tokens only]
    D --> E[SFT: maximum likelihood\non demonstrations]
    E --> F[SFT checkpoint:\nanswers, stops]
```

## Step 1 — The checkpoint as it arrives

### Why

The apprentice walks in. Before any teaching, the master asks a few questions — not to grade, but to see what a lifetime of reading and no instruction produces. The honest answer, for every base model ever trained, is: fluent continuation and nothing else. Shown `Question: What is 7 + 5?⏎Answer:`, the apprentice does what the library taught — it continues the page. Sometimes the page continued with ` 12`; more often, on the web, it continued with another question, a worked explanation that trails off, or an unrelated paragraph. There is no sense in which the apprentice is *trying* to answer; there is no "trying" in a next-token predictor. The simpler design — skip this step and start training — fails on attribution: without a recorded baseline on the fixed probe set, nothing later can be credited to the stage that caused it. M3's Stage 6 report is that baseline.

### Operation

$$
p_{\text{base}}(t_{T+1} \mid t_1, \dots, t_T) \quad\text{for every prompt in the probe set, read by eye}
$$

### Terms

- $p_{\text{base}}$ — the base model's next-token distribution: M2's forward pass ending in a softmax over the 4,096-entry vocabulary
- $t_1, \dots, t_T$ — the prompt's token ids, from M2's tokeniser
- **base model** — a checkpoint trained only on next-token prediction over ordinary text; M3's product
- **probe set** — M3's twenty fixed prompts in four families (continuation, arithmetic, instruction, format), unchanged from M3 through M7

### If removed

Without the baseline reading, every change seen after SFT is unattributable: the apprentice may have answered arithmetic before any teaching (some base models, on some prompts, do), and the first stage would be credited with a capability it did not create. The probe set exists so that each stage's effect is a difference between two readings of the same prompts, not an impression of one.

### Example

The running prompt, put to `s110m` as M3 delivered it. What the probe report shows for a base model of this size is one of three continuations `[ESTIMATE — the reader's report is the measurement]`: the numeral, with no stop afterwards (` 12⏎Question: What is 9 + 2?⏎Answer: 11⏎…`); an unrelated numeral; or no numeral at all, the model drifting into prose. In none of the three does `<|eot|>` follow the answer — the base model has no reason to end a document after one line, because web documents do not. That missing stop token is the first thing Part 1 has to install. *In the repo: `probes/run_probes.py` (M3), run on the base checkpoint — build Stage 6 reuses the M3 report as the "before".*

---

## Step 2 — The template: markers and a stop

### Why

The master's book has a fixed layout: every worked example is written the same way, with the task on one side and the finished piece on the other, and a mark where the piece ends. The apprentice learns the layout before learning anything in it. A **chat template** is that layout for a language model: a fixed string that wraps the instruction, a fixed string that introduces the response, and a fixed token that ends it. The template gives the model two things it does not have: a way to know whose turn it is, and a way to stop. The simpler design — train on bare `instruction + response` text with no markers — fails in two ways. The model cannot tell where the instruction ends and its job begins, so at inference it continues the instruction; and with no end marker it never learns to stop, so every answer runs to the context limit or into a hallucinated next question (step 1's behaviour, now trained in). The stop token is the one piece of the template that is mechanically indispensable; the markers are a convention, and any fixed convention works if it is used consistently.

### Operation

$$
\text{seq}(x, y) \;=\; \underbrace{\text{tok}(\texttt{Instruction: } x \;\texttt{⏎}\; \texttt{Response:})}_{\text{prompt tokens}} \;\Vert\; \underbrace{\text{tok}(y) \;\Vert\; \langle\text{eot}\rangle}_{\text{response tokens}}
$$

One sequence per example, at most the context length; longer examples are dropped, not truncated.

### Terms

- $x$ — the instruction (or question): the text the model is given
- $y$ — the response: the text the model is trained to produce
- $\text{tok}(\cdot)$ — M2's tokeniser, frozen since M3 Stage 1
- $\Vert$ — concatenation of token sequences
- $\langle\text{eot}\rangle$ — the end-of-text token, id 4,095 in the repo's vocabulary; at inference, generation stops when it is drawn
- **chat template** — the fixed wrapping above; production templates use dedicated marker tokens for system, user and assistant turns, which is the same idea with more roles
- **prompt tokens / response tokens** — the two halves of the sequence; step 3 treats them differently

### If removed

With no template, the model trained on demonstrations learns that instructions are followed by responses in free text — and at inference, given an instruction, is as likely to continue it as to respond. With no stop token in training, the model has no probability mass on ending, and `generate` runs until `max_new_tokens`: every answer is the right answer followed by garbage. The build's Stage 2 gate measures exactly this — the fraction of completions that end with $\langle\text{eot}\rangle$ before the budget — because it is the first visible thing SFT changes.

### Example

The running prompt uses the arithmetic generator's format, which is a template of the same kind with `Question:`/`Answer:` as its markers — the build keeps the two formats separate so that the model learns both. Tokenised with the M3 tokeniser `[ESTIMATE — the reader's tokeniser decides the exact split; shown as the generator writes it]`:

| part | text | tokens |
|---|---|---|
| prompt | `Question: What is 7 + 5?⏎Answer:` | `Question`, `:`, ` What`, ` is`, ` 7`, ` +`, ` 5`, `?`, `⏎`, `Answer`, `:` — 11 tokens |
| response | ` 12` + end | ` 12`, `⟨eot⟩` — 2 tokens |

Thirteen tokens in all. The response is the two tokens the running example will track from here on. *In the repo: `posttrain/format.py` — `render_sft` (the template) and `ARITH_TEMPLATE` (the generator's), build Stage 1.*

---

## Step 3 — The loss mask: train on the response only

### Why

When the apprentice copies from the master's book, the task description is given; what is being practised is the finished piece. Grading the copy of the task description would be absurd — it was supplied. The **loss mask** is the rule that the cross-entropy loss is computed only on the response tokens: the prompt tokens are still in the sequence, still attended to, but the model is not asked to predict them.

> **Refresher — from M2 §10: the training loss.** The loss is cross-entropy: minus the natural logarithm of the probability the model assigned to the true next token, averaged over the positions being trained. Its unit is the **nat**. A loss of $0.69$ means the model gave the true token probability $e^{-0.69} = 0.5$ on average; $0$ is perfect prediction. M2's loop computed it at every position of the sequence.

The simpler design — M2's loss at every position, prompt included — fails on budget and on behaviour. On budget, because at the lab's lengths the prompt is a large share of the tokens and most of the gradient goes to predicting questions the model will never have to produce. On behaviour, because a model trained to predict instructions gets better at *continuing* them, which is precisely step 1's disease. The mask is a vector of zeros and ones the length of the sequence; the trained positions are the ones.

### Operation

$$
\mathcal{L}_{\text{SFT}}(\theta) \;=\; -\,\frac{1}{\sum_t m_t}\sum_{t=1}^{T} m_t \,\log p_\theta(t_{t+1} \mid t_1, \dots, t_t), \qquad m_t = \begin{cases} 1 & \text{position } t+1 \text{ is a response token} \\ 0 & \text{otherwise} \end{cases}
$$

### Terms

- $\theta$ — the model's parameters: the 107.5M numbers being trained
- $p_\theta$ — the model's next-token probability under parameters $\theta$
- $m_t$ — the mask at position $t$: 1 if the token to be predicted there belongs to the response (including $\langle\text{eot}\rangle$), 0 for prompt tokens
- $\sum_t m_t$ — the number of response tokens; the loss is a mean over them, so a long response and a short one weigh each token equally
- **loss mask** — the vector $m$; in the repo it is a target tensor with prompt positions set to a sentinel that `cross_entropy` ignores

### If removed

Without the mask, an epoch over 50,000 demonstrations spends most of its gradient steps on the instruction halves. The model's loss falls — it is learning to predict Alpaca's questions — while its behaviour on new instructions improves slowly, and the habit of continuing a question with the next question is reinforced rather than removed. The mask also decides *what the stage is for*: with it, SFT is explicitly "given this, produce that", which is the first time the apprentice has been given a task at all.

### Example

The toy probabilities, declared here and carried through every later step. Under the base model, on the running prompt, two candidate responses:

| response | token 1 | $\log p_{\text{base}}$ | token 2 | $\log p_{\text{base}}$ | sum |
|---|---|---:|---|---:|---:|
| $y_w$ (correct) | ` 12` | $-2.30$ ($p = 0.10$) | `⟨eot⟩` | $-1.61$ ($p = 0.20$) | $-3.91$ |
| $y_l$ (wrong) | ` 13` | $-2.53$ ($p = 0.08$) | `⟨eot⟩` | $-1.61$ ($p = 0.20$) | $-4.14$ |

The base model gives the right answer a tenth of its mass and the wrong one almost as much, and stops afterwards one time in five — step 1's missing stop, as a number. The SFT loss on the correct demonstration, mask over the two response positions only:

$$
\mathcal{L}_{\text{SFT}} = -\tfrac{1}{2}\big(-2.30 + (-1.61)\big) = 1.96 \text{ nats}
$$

The eleven prompt positions contribute nothing. *In the repo: `posttrain/format.py` — `masked_targets`, which sets prompt positions to $-100$, the id `torch.nn.functional.cross_entropy` ignores (build Stage 1; `tests/test_format.py` asserts the mask covers exactly the response tokens).*

---

## Step 4 — Supervised fine-tuning: maximum likelihood on demonstrations

> **Weights move.**

### Why

The apprentice copies. Each worked example is copied once; the master's book is worked through a few times; and the apprentice's hand, which could already form every letter, learns the layout of a finished piece. In optimisation terms this is **maximum likelihood** on the demonstrations: raise the probability the model assigns to the demonstrated responses, which is exactly what minimising step 3's masked cross-entropy does — M2's training loop, same optimiser, same schedule shape, a different objective only in the mask. Two properties of the stage follow from what it is.

It is **cheap**, because the data is small. A pretraining run reads billions of tokens; an instruction set is tens of thousands of examples, a few million tokens — three or four orders of magnitude less — and the compute per token is the same forward-and-backward pass. The simpler design, "pretrain on instruction-formatted text from the start", fails on data: there are not billions of tokens of good demonstrations, and mixing the few that exist into the pretraining corpus dilutes them to nothing. Teaching the format *after* pretraining, on a small clean set, is how a few million tokens can change the behaviour of a model that cost two billion.

And it is **the cold start** for everything after. Steps 7–17 all need the model to produce a gradable response: a stop token, an answer in a recognisable place. A base model does neither, so the preference stage would compare two run-on continuations and the verifier would find no answer to check. The build's SFT set therefore contains two things: a general instruction set (Alpaca, filtered to short examples) and a small slice of the arithmetic generator's output in the `Question:`/`Answer:` format — a few thousand examples, enough that the model answers *something* numeric and stops, which is all the exam stage needs to begin. The 2025 reinforcement-learning-from-base results are the deliberate test of what happens without this slice; step 19 reads them.

### Operation

$$
\theta_{\text{SFT}} \;=\; \arg\min_\theta \;\mathbb{E}_{(x,y)\sim\mathcal{D}_{\text{demo}}}\big[\mathcal{L}_{\text{SFT}}(\theta;\, x, y)\big], \qquad \text{AdamW, warmup + cosine, 2–3 epochs, peak learning rate} \approx \tfrac{1}{10}\text{ of pretraining's}
$$

Cost: $C_{\text{SFT}} = (\text{training FLOPs per token}) \times (\text{SFT tokens}) \times (\text{epochs})$, with the per-token count from `accounting.py` — the same count as pretraining's, because it is the same forward and backward pass.

### Terms

- $\mathcal{D}_{\text{demo}}$ — the demonstration set: instruction–response pairs; here Alpaca's short subset plus the arithmetic cold-start slice
- $\mathbb{E}_{(x,y)\sim\mathcal{D}}$ — the average over examples drawn from the set
- $\arg\min_\theta$ — the parameters that minimise the loss; found approximately by gradient descent, as in M2
- **maximum likelihood** — choosing parameters to maximise the probability of the observed data; minimising cross-entropy is the same thing in log form
- **epoch** — one pass over the demonstration set; SFT runs several because the set is small and, unlike pretraining, is nowhere near memorised in one
- **cold start** — the SFT done specifically so that a later stage has something to work on; the name comes from the 2025 reasoning-model recipes
- **peak learning rate** $\approx$ one tenth — M2 §10's rate was for a random initialisation; a trained model's weights are already good and a full-size step destroys more than it fixes `[ESTIMATE — the build's default; the Stage 2 sweep is the reader's]`

### If removed

Without SFT, the model never learns that a response ends. Preference optimisation then compares pairs of continuations that trail into unrelated text and learns a preference over noise; the verifier stage samples a group of completions, finds no parseable answer in any of them, returns zero reward for all, and — step 16 shows this mechanically — produces no gradient at all. The build's Stage 6 includes exactly this control: GRPO on the base checkpoint, which flatlines.

### Example

The budget, in the running example's units. Pretraining: $2{,}000{,}000{,}000$ tokens at $707{,}788{,}800$ training FLOPs per token (`accounting.py`, s110m at context 512) $= 1.42\times10^{18}$ FLOPs. SFT: Alpaca's 52,002 examples, filtered to those under 192 tokens in the template, leave roughly 40,000 `[ESTIMATE]` at about 80 tokens each — about 3.2M tokens — plus 5,000 arithmetic examples at about 20 tokens — 0.1M; three epochs: about 10M tokens `[ESTIMATE]`, call it $10^{7}$. Cost $= 7.08\times10^{8} \times 10^{7} = 7\times10^{15}$ FLOPs: **half a percent of pretraining**, about 30 minutes on the Mac at M3's measured 2–6 TFLOP/s `[ESTIMATE]`.

After SFT, the toy probabilities move — declared here, carried forward:

| response | token 1 | $\log p_{\text{SFT}}$ | token 2 | $\log p_{\text{SFT}}$ | sum |
|---|---|---:|---|---:|---:|
| $y_w$ (` 12`) | ` 12` | $-1.20$ ($p = 0.30$) | `⟨eot⟩` | $-0.36$ ($p = 0.70$) | $-1.56$ |
| $y_l$ (` 13`) | ` 13` | $-2.30$ ($p = 0.10$) | `⟨eot⟩` | $-0.36$ ($p = 0.70$) | $-2.66$ |

The stop token's probability after an answer went from $0.20$ to $0.70$: the format is learned. The correct answer went from $0.10$ to $0.30$ — because the cold-start slice contained correct answers to small sums — and the wrong one barely moved. The SFT loss on the demonstration fell from $1.96$ to $-\tfrac12(-1.20 - 0.36) = 0.78$ nats. The model still gives ` 13` a tenth of its mass: SFT has made the apprentice answer and stop, not made it reliably right — that is Part 4's job. *In the repo: `posttrain/sft.py` — `train_sft`, which is M2's loop with `masked_targets` (build Stage 2).*

---

## Step 5 — What SFT changes, and what it does not

### Why

The apprentice who has copied the master's book for a week writes in the master's layout, stops where a piece should stop, and answers in the master's register. The apprentice does not know more. This is the step the classical prior gets wrong, and the curriculum names it as a misleading intuition: **fine-tuning mostly does not teach facts**. The mechanism is in the numbers of step 4. Ten million tokens of SFT against two billion of pretraining is a half-percent nudge to weights that encode a library; it can change *which of the things already in the library the model reaches for, and in what form* — the format, the register, the habit of stopping, the refusal shape — but a fact the library did not contain is one example among forty thousand, seen three times, against everything the model knows that contradicts or crowds it. Measured, this shows up as the **knowledge-injection failure**: fine-tune a model on new facts and test recall, and the model hallucinates plausible facts of the same shape at a rate that rises with how hard it was pushed. The experiment is M10's exercise 3; the mechanism is this step. The simpler mental model — "SFT is how the model learns things" — fails on arithmetic alone: 40,000 examples cannot write a library.

### Operation

$$
\text{SFT moves: } \text{format},\ \text{stop behaviour},\ \text{register},\ \text{which stored knowledge is surfaced} \qquad \text{SFT barely moves: } \text{stored knowledge},\ \text{reasoning depth},\ \text{calibration}
$$

### Terms

- **format and register** — where a response begins and ends, how it is laid out, how it addresses the instruction; the demonstrable product of SFT
- **surfacing** — a response the base model could already have produced (it had probability mass on it) becoming the response the model does produce
- **knowledge injection** — attempting to add facts by fine-tuning; a documented failure mode, measured as elevated hallucination on the injected domain
- **calibration** — whether the model's confidence matches its accuracy; SFT on confident-sounding demonstrations tends to make it worse, not better

### If removed

Skip the distinction and the pipeline is planned wrong: teams spend the SFT budget on fact sheets and get a model that states invented facts fluently, in the right format. Keep it and the budget goes where SFT acts — format, cold start, behaviour — and facts are left to the library (pretraining) or to retrieval at inference time (M10).

### Example

The running prompt after SFT: the model answers ` 12` three times in ten and stops seven times in ten after whatever it answers. Before SFT it stopped one time in five. The stop is new behaviour; the ` 12` is not new knowledge — the base model already held it at $p = 0.10$, and the cold-start slice surfaced it to $0.30$ by showing the format in which it is wanted. Had the slice instead contained a thousand examples of `Question: What is the capital of Freedonia?⏎Answer: Marxburg`, the model would learn to answer capital questions with a confident proper noun — and would answer the real ones no better than the library it read. *In the repo: nothing to implement — the measurement is Stage 6's probe comparison, base against SFT, family by family.*

---

*Part 1 ends with an apprentice who answers and stops: the SFT checkpoint, $p(\text{` 12'}) = 0.30$, $p(\langle\text{eot}\rangle \mid \text{answer}) = 0.70$ on the running prompt. Part 2 introduces the critic — and the first use of the frozen reference copy.*

---

# Part 2 — Taste: learning from human feedback

Demonstrations say "this". They cannot say "this one, not that one", and most of what separates a good response from an adequate one is comparative: clearer, shorter, more honest, less evasive. Part 2 is the machinery for learning from comparisons — and for the first time the apprentice is pushed in a direction rather than shown a copy, which is where the frozen reference copy enters and never leaves.

```mermaid
flowchart LR
    A[Pairs: chosen vs rejected] --> B["Bradley–Terry:\nP(chosen) = σ(Δr)"]
    B --> C[Reward model:\nscore any response]
    C --> D["Objective: raise reward,\npay for drift (KL)"]
    D --> E[PPO: sample, score,\nclipped update, critic]
    E --> F[Preference-tuned checkpoint]
    REF[Frozen reference] -.->|KL penalty| D
```

## Step 6 — Preference data: pairs and their failure points

### Why

A critic cannot say what a perfect piece is, but shown two pieces can usually say which is better. **Preference data** is built on that: an instruction, two candidate responses, and a label saying which was preferred. It is cheaper to collect than demonstrations — judging is faster than writing — and it captures a kind of information demonstrations cannot: the direction of "better" between two things the model might actually produce. The simpler design — have raters write the ideal response instead — fails on cost (writing is five to ten times slower than judging `[ESTIMATE]`), on coverage (a rater's ideal is one point; a comparison constrains a region), and on realism (demonstrations are not drawn from the model's own output distribution, comparisons can be).

Every link in the collection chain is a failure point, and they are worth naming before the mathematics because the mathematics inherits them. **Who labels**: in the build's dataset the labeller is a large model, not a person — cheap, consistent, and a channel for that model's taste. **Length**: raters, human and model, prefer longer responses at equal quality, so the chosen response is systematically longer and a reward learned from the pairs learns to reward length. **Position**: a rater shown two responses prefers the first (or the last) more often than chance, so the pairs must be presented in random order or the preference is partly an artefact. **Disagreement**: two raters agree on a pair roughly three times in four — the original instruction-following work measured 72.6% agreement among its own labellers — so about a quarter of the labels are noise with respect to any single rater's taste. These are the properties the next three steps model, and the ones step 24's reward hacking exploits.

### Operation

$$
\mathcal{D}_{\text{pref}} \;=\; \big\{(x_i,\; y_{w,i},\; y_{l,i})\big\}_{i=1}^{n}, \qquad y_w \succ y_l \text{ (the label)}
$$

### Terms

- $x$ — the instruction (prompt); $y_w$ — the preferred ("winning", "chosen") response; $y_l$ — the dispreferred ("losing", "rejected") response
- $y_w \succ y_l$ — "$y_w$ is preferred to $y_l$"; the only information a pair carries
- **preference data** — pairs labelled this way; the input to steps 7–8 and, directly, to step 12
- **binarised** — a dataset of several rated responses per prompt reduced to one pair each (highest-rated against one other); the form the build's preference set comes in
- **length bias, position bias, inter-rater agreement** — the three measured defects of the collection process named above

### If removed

Without preference data the pipeline has only "this" and never "not that": it cannot reduce the probability of a bad response it did not happen to demonstrate against. Without the failure-point audit, the stage inherits the data's biases silently: a model trained on unshuffled pairs learns the rater's position habit, and one trained on length-biased pairs learns to pad — step 25's second production symptom, installed at collection time.

### Example

The running prompt with the two responses already tracked: $(x,\ y_w = \text{` 12'},\ y_l = \text{` 13'})$, one pair. The build's real pairs come from UltraFeedback-binarised: about 64,000 prompts, each with four completions from a mix of open and closed models, rated by a large model on four aspects; the binarised training split holds about 61,000 pairs, chosen = highest-rated, rejected = one of the other three `[ESTIMATE — the dataset card's description; Stage 0 prints the counts]`. Filtered to pairs that fit the 512-token context under the M3 tokeniser, far fewer survive — the build measures how many, and measures the chosen-minus-rejected length gap on the survivors, which is the length bias as a number before any training touches it. *In the repo: `explore_posttrain.py` — the preference-set statistics (build Stage 0).*

---

## Step 7 — Bradley–Terry: a scalar behind every comparison

### Why

A critic's verdicts over many pairs are only usable if they come from *something* — a single underlying sense of quality, so that "A beats B" and "B beats C" say something about A and C. The **Bradley–Terry** model is the simplest formalisation: every response has a hidden scalar quality $r$, and the probability one response is preferred to another is a logistic function of the difference in their qualities. It was built for ranking chess players and sports teams from match results, and it is used here unchanged. The simpler design — treat each label as a hard fact, "$y_w$ is better" — fails on step 6's disagreement number: a quarter of labels contradict the majority, and a model fit to hard labels fits the noise. Bradley–Terry makes the labels probabilistic, so a pair preferred 75–25 by raters is a small quality gap and a pair preferred 99–1 a large one, and the scalar $r$ it posits is the object the next step learns and the object step 12 makes disappear. **This is the assumption objective 2 asks for**: everything in Part 3 rests on preferences being Bradley–Terry.

### Operation

$$
P(y_w \succ y_l \mid x) \;=\; \sigma\big(r(x, y_w) - r(x, y_l)\big) \;=\; \frac{1}{1 + e^{-\left(r(x,y_w) - r(x,y_l)\right)}}
$$

### Terms

- $r(x, y)$ — the scalar quality (the **reward**) of response $y$ to prompt $x$; a real number, unitless; only differences matter, because adding a constant to every $r$ changes nothing above
- $\sigma(z) = 1/(1 + e^{-z})$ — the logistic sigmoid, M2's step-16 function: $\sigma(0) = 0.5$, $\sigma(z) \to 1$ as $z \to \infty$
- $P(y_w \succ y_l \mid x)$ — the probability a rater prefers $y_w$; a modelling assumption about how labels are generated, not a measured frequency
- **Bradley–Terry model** — the assumption that preference probabilities take this form: a single scalar per response, logistic noise, hence transitive on average and independent of what else was shown

### If removed

Without a scalar behind the comparisons there is nothing to learn from them except the comparisons themselves: no way to score a response that was never in a pair, no way to compare responses from different pairs, no reward to optimise. And the assumption has teeth: if raters' preferences are genuinely cyclic (A over B, B over C, C over A) or depend on what else was shown, no scalar $r$ reproduces them, and a Bradley–Terry fit returns the average of an inconsistency — a reward that no actual response satisfies. The exercises take this further.

### Example

Declare the rewards the critic would assign on the running prompt — they are reused unchanged through step 13:

$$
r(x, \text{` 12'}) = 1.2, \qquad r(x, \text{` 13'}) = 0.4, \qquad r(x, \text{other}) = 0
$$

Then the model's probability that a rater prefers the right answer: $\sigma(1.2 - 0.4) = \sigma(0.8) = 1/(1 + e^{-0.8}) = 1/(1 + 0.449) = 0.690$. A difference of $0.8$ in reward is a 69–31 preference. Had the gap been $3.0$, the preference would be $\sigma(3) = 0.953$; had it been $0$, a coin flip. The unit of $r$ is "log-odds of being preferred".

---

## Step 8 — The reward model

> **Weights move** (a second network's, not the apprentice's).

### Why

The critic cannot be in the room for every piece the apprentice will ever make. So the critic's taste is *learned*: a second network reads a prompt and a response and outputs the scalar $r$ of step 7, trained so that step 7's probabilities match the labels in the preference set. This is the **reward model**. It is usually a copy of the language model with its output head replaced by a single linear unit, reading the hidden state at the last token — so it costs as much to run as the policy and as much to store. Once trained, it can score any response, including ones no rater saw, which is what lets step 10 optimise against it on fresh samples. The simpler design — look up the label for each pair — cannot score anything outside the pairs, so the apprentice could only be graded on responses it did not write.

Every failure point from step 6 enters here and one is added. **Coverage**: the reward model is accurate near the responses it was trained on and an extrapolation everywhere else, and step 10 will push the policy precisely toward the places where the reward model's score is high — including the places where it is high by mistake. That is the mechanism of **overoptimisation**, which step 24 names in full: the policy finds the critic's blind spots faster than the critic's training data covered them. Held-out accuracy of a well-trained reward model on new pairs sits around 70–80% `[ESTIMATE — reported ranges across open reward-model benchmarks]`; the ceiling is step 6's rater agreement, because a model cannot agree with a label more consistently than the labellers agreed with each other.

### Operation

$$
\mathcal{L}_{\text{RM}}(\phi) \;=\; -\,\mathbb{E}_{(x, y_w, y_l)\sim\mathcal{D}_{\text{pref}}}\Big[\log \sigma\big(r_\phi(x, y_w) - r_\phi(x, y_l)\big)\Big]
$$

### Terms

- $r_\phi(x, y)$ — the reward model: the transformer with a scalar head, parameters $\phi$, evaluated on the sequence $\text{seq}(x, y)$ and read at its last position
- $\phi$ — the reward model's parameters; separate from the policy's $\theta$
- $\mathcal{L}_{\text{RM}}$ — the negative log-likelihood of the labels under step 7's model: maximum likelihood again, for the critic this time
- **scalar head** — a single linear map from the hidden state (width $d$) to one number, replacing M2's vocabulary-sized output head
- **overoptimisation** — the policy's reward rising while the true quality it was meant to track falls; the reward model being right only where it was trained

### If removed

Without a reward model, preference optimisation has two options: the lookup table (grades nothing new), or step 12's trick, which removes the reward model only by *assuming* the form it would have had. With a reward model and no account of its coverage, step 10 runs the policy off the edge of the critic's competence and reports a rising score the whole way down.

### Example

On the single running pair, the reward model that outputs step 7's declared values has loss $-\log \sigma(0.8) = -\log 0.690 = 0.371$ nats; one that could not tell the two apart ($r_w = r_l$) has loss $-\log 0.5 = 0.693$; one that preferred the wrong answer by the same margin has $-\log \sigma(-0.8) = -\log 0.310 = 1.171$. Memory: a reward model built from `s110m` is another 107.5M parameters — 430 MB in fp32 to hold, and $2 \times 107.5\text{M} = 215$ MFLOPs per token to run — a second copy of the apprentice, kept for the critic's use. *In the repo: not implemented — the build goes directly to step 12, which is the point of Part 3; the reward-model loss is `dpo.py`'s loss with $r_\phi$ replaced, and the chapter shows the replacement.*

---

## Step 9 — The constrained objective: raise reward, pay for drift

> **Reference held.**

### Why

Now the apprentice is pushed. The goal is plainly stated — make the critic's score as high as possible — and plainly stated it is wrong, because the critic (step 8) is accurate only near what the apprentice already does. An apprentice told only "maximise the critic's score" wanders off into whatever the critic over-rates: a style tic, a length, a phrase. The fix is to charge for distance: the objective is the expected reward *minus* a penalty proportional to how far the new behaviour has drifted from the behaviour at the start of the stage. The behaviour at the start is the **reference model** — the frozen copy of the SFT checkpoint — and the distance is the **Kullback–Leibler divergence** between the two distributions over responses. This is the **KL-constrained reinforcement-learning objective**, the starting line of objective 2's derivation, and the form of every optimisation stage in the rest of the chapter.

Two words need defining before the equation. **Reinforcement learning (RL)** is learning from a scalar signal about what was produced — a score — rather than from an example of what to produce; SFT had examples, everything from here has scores. In RL's vocabulary the model, seen as a rule that turns a prompt into a probability distribution over responses, is the **policy**; the response is the policy's **action**; the critic's score is the **reward**. The simpler design — maximise reward with no penalty — is what step 24 documents collapsing, and the build's Stage 5 runs it.

### Operation

$$
\max_{\pi_\theta}\;\; \mathbb{E}_{x\sim\mathcal{D}}\,\mathbb{E}_{y\sim\pi_\theta(\cdot\mid x)}\big[\,r(x, y)\,\big] \;-\; \beta\,\mathbb{E}_{x\sim\mathcal{D}}\Big[\mathrm{KL}\big(\pi_\theta(\cdot\mid x)\,\big\|\,\pi_{\text{ref}}(\cdot\mid x)\big)\Big]
$$

$$
\mathrm{KL}(\pi \,\|\, \pi_{\text{ref}}) \;=\; \sum_{y} \pi(y\mid x)\,\log\frac{\pi(y\mid x)}{\pi_{\text{ref}}(y\mid x)} \;=\; \mathbb{E}_{y\sim\pi}\Big[\log\frac{\pi(y\mid x)}{\pi_{\text{ref}}(y\mid x)}\Big] \;\ge\; 0
$$

### Terms

- $\pi_\theta(y \mid x)$ — the **policy**: the probability the model with parameters $\theta$ assigns to the whole response $y$ given $x$; the product of its per-token probabilities, so $\log\pi_\theta(y\mid x)$ is the sum of the per-token log-probabilities of step 3
- $\pi_{\text{ref}}$ — the **reference policy**: the SFT checkpoint, frozen; the same architecture, parameters never updated
- $r(x, y)$ — the reward: step 8's reward model, or (Part 4) a verifier's 0/1
- $\mathbb{E}_{y\sim\pi_\theta}$ — the average over responses *sampled from the policy being trained*: the quantity that makes this reinforcement learning rather than supervised learning — the model is scored on what it produces
- $\mathrm{KL}(\pi\,\|\,\pi_{\text{ref}})$ — the **Kullback–Leibler divergence**: the expected log-ratio of the two distributions under the first; zero when they are identical, positive otherwise, in nats; not symmetric — it weights by where $\pi$ puts mass, so it punishes the policy for inventing behaviour the reference found unlikely more than for abandoning behaviour the reference liked
- $\beta$ — the drift coefficient: how many nats of divergence one unit of reward is worth; the single most consequential hyperparameter of the stage
- **reinforcement learning, action, reward** — as defined in the Why

### If removed

With $\beta = 0$ the objective is "maximise $r$" alone, and the optimum is the single response the reward model scores highest, produced with probability 1 for every prompt: a model that says one thing. Before reaching it the policy passes through every blind spot of step 8, each of which raises the measured reward. With $\beta$ too large, the policy cannot leave the reference and the stage does nothing. The constrained form is the only one with a useful optimum, and step 11 shows the optimum has a closed form.

### Example

The toy needs a world small enough to sum over. On the running prompt, group every response into three outcomes — ` 12` then stop, ` 13` then stop, and *other* — and read $\pi_{\text{ref}}$ off step 4's SFT table:

| outcome $y$ | $\pi_{\text{ref}}(y\mid x)$ | $r(x,y)$ |
|---|---:|---:|
| ` 12`⟨eot⟩ | $0.30 \times 0.70 = 0.21$ | $1.2$ |
| ` 13`⟨eot⟩ | $0.10 \times 0.70 = 0.07$ | $0.4$ |
| other | $0.72$ | $0$ |

The reference's expected reward: $0.21 \times 1.2 + 0.07 \times 0.4 + 0.72 \times 0 = 0.280$, at KL $= 0$. The toy uses $\beta = 1$ (the plan's $0.1$, at rewards of this size, drives the three-outcome optimum to a single point and leaves nothing to show; the build uses $0.1$). Now a trial policy that has moved toward the correct answer, $\pi_1 = (0.40,\ 0.05,\ 0.55)$:

$$
\mathrm{KL}(\pi_1\,\|\,\pi_{\text{ref}}) = 0.40\ln\tfrac{0.40}{0.21} + 0.05\ln\tfrac{0.05}{0.07} + 0.55\ln\tfrac{0.55}{0.72} = 0.258 - 0.017 - 0.148 = 0.093 \text{ nats}
$$

$$
\text{objective}(\pi_1) = \underbrace{0.40 \times 1.2 + 0.05 \times 0.4}_{0.500} - 1 \times 0.093 = 0.407 \;>\; 0.280
$$

The move is worth making: reward rose by $0.22$, drift cost $0.093$. Whether a further move is worth it is step 11's question, and it has an exact answer. *In the repo: `posttrain/grpo.py` — `kl_k3`, the per-token estimate of this divergence from samples (step 17); the exact sum above is only possible in a toy.*

---

## Step 10 — Proximal policy optimization

> **Weights move.** · **Reference held.**

### Why

The objective of step 9 is an expectation over the policy's own samples, so its gradient has to be estimated from samples: draw responses, score them, and push up the probability of the ones that scored well. The master watches the apprentice work, grades each piece, and says "more like that one, less like that one" — never showing a copy. Three problems arise in turn, and PPO is the stack of fixes.

First, the raw **policy gradient** — reward times the gradient of the log-probability — is correct in expectation and enormously noisy, because every sample's full reward multiplies its gradient whether the reward was high *for this prompt* or high because the prompt was easy. The fix is a **baseline**: subtract an estimate of the reward the prompt typically earns, leaving the **advantage** — how much better than usual this sample was. Second, the baseline has to come from somewhere: PPO trains a **critic** (value network) to predict the expected reward of each prompt, a second trained network alongside the policy. Third, the samples were drawn from the policy *before* the update, and after a few gradient steps the policy has moved, so the samples no longer represent it; the fix is the **importance ratio** between new and old policy, **clipped** so that no single step moves any token's probability by more than a factor of $1 \pm \epsilon$ — the "proximal" in the name. Step 9's KL penalty is folded in as a per-token term in the reward. The result works, is the method behind the 2022 instruction-following models, and keeps four networks in memory: the policy, the critic (both trained), the reference and the reward model (both frozen). The compute side of objective 3's tradeoff is that inventory; step 16 is the other side.

### Operation

Per-token reward with the drift penalty:

$$
\tilde r_t \;=\; \mathbb{1}[t = T]\, r_\phi(x, y) \;-\; \beta\,\log\frac{\pi_\theta(y_t\mid x, y_{<t})}{\pi_{\text{ref}}(y_t\mid x, y_{<t})}
$$

Advantage from the critic, importance ratio, clipped objective:

$$
\hat A_t \;=\; \text{(return from } t\text{)} - V_\psi(x, y_{<t}), \qquad \rho_t(\theta) = \frac{\pi_\theta(y_t\mid x, y_{<t})}{\pi_{\theta_{\text{old}}}(y_t\mid x, y_{<t})}
$$

$$
\mathcal{L}_{\text{PPO}}(\theta) \;=\; -\,\mathbb{E}\Big[\min\big(\rho_t \hat A_t,\;\; \mathrm{clip}(\rho_t,\, 1-\epsilon,\, 1+\epsilon)\,\hat A_t\big)\Big], \qquad \epsilon \approx 0.2
$$

### Terms

- $y_t$ — the $t$-th response token; $y_{<t}$ — the response tokens before it; $T$ — the response length
- $\mathbb{1}[t = T]$ — 1 at the last token, 0 elsewhere: the reward model scores the whole response once, at the end
- $\tilde r_t$ — the per-token reward with the KL penalty subtracted at every token; summing the penalty over tokens gives a sample estimate of step 9's KL
- **policy gradient** — $\nabla_\theta \mathbb{E}_{y\sim\pi_\theta}[r] = \mathbb{E}_{y\sim\pi_\theta}[\,r\,\nabla_\theta\log\pi_\theta(y\mid x)\,]$: push up the log-probability of each sample in proportion to its reward; exact in expectation, high-variance in practice
- **baseline**, **advantage** $\hat A_t$ — a reward estimate subtracted from the return so that only better-than-expected samples are pushed up and worse-than-expected pushed down; the subtraction leaves the expected gradient unchanged and cuts its variance
- **return from $t$** — the sum of $\tilde r$ from token $t$ to the end; the quantity the critic predicts
- $V_\psi$ — the **critic** or value network: a second copy of the model with a scalar head, parameters $\psi$, trained by regression to predict the return; the source of the baseline
- $\rho_t$ — the **importance ratio**: how much the current policy's probability of this token differs from the policy that generated the sample
- $\theta_{\text{old}}$ — the parameters at sampling time; several gradient steps are taken on one batch of samples before resampling
- $\mathrm{clip}(\rho, 1-\epsilon, 1+\epsilon)$ — $\rho$ clamped to $[0.8, 1.2]$ at $\epsilon = 0.2$; the $\min$ makes the objective indifferent to moving a token further once it has moved that far in the advantage's direction
- **proximal** — the clipping: each update stays close to the policy that produced the data

### If removed

Without the baseline, the gradient's variance makes small models untrainable at any affordable sample count — an easy prompt's every sample gets pushed up, a hard prompt's every sample pushed down, and the signal about *which* sample was good drowns. Without the ratio and clip, reusing a batch for several steps drives the policy off the data that justified the steps, and a single large advantage can move a token's probability by orders of magnitude in one update. Without the critic, there is no baseline — unless the baseline comes from somewhere else, which is exactly what step 16 arranges. Remove the KL term and step 24 happens.

### Example

Memory, the compute side of the tradeoff, for `s110m` on the Mac path (fp32, every trained parameter carrying weights, gradient and AdamW's two moments — 16 bytes, M3 step 15's inventory):

| network | trained? | bytes/param | for 107.5M params |
|---|---|---:|---:|
| policy $\pi_\theta$ | yes | 16 | 1.72 GB |
| critic $V_\psi$ | yes | 16 | 1.72 GB |
| reference $\pi_{\text{ref}}$ | frozen | 4 | 0.43 GB |
| reward model $r_\phi$ | frozen | 4 | 0.43 GB |
| **total** | | **40** | **4.3 GB** + activations for the sampled batch |

Two forward passes for scoring (reference and reward model), one for the critic, and the policy's own, per sample. The ratio and clip on the running pair, one update: if the policy's probability of ` 12` as the first token moves from $0.30$ to $0.33$, $\rho = 1.10$, inside the clip, and the token's positive advantage is applied in full; if it moved to $0.40$, $\rho = 1.33$ is clipped to $1.20$ and the objective stops rewarding further movement until the next batch is sampled. The clip is why the trial policy of step 9 — $0.21 \to 0.40$ on the first outcome — takes several sampling rounds in PPO, not one step. *In the repo: not implemented as PPO — `grpo.py` keeps the ratio, the clip and the KL term and replaces the critic (step 16); the chapter's inventory is what that replacement saves.*

---

*Part 2 ends with the full apparatus of reinforcement learning from human feedback — RLHF, the 2022 recipe: pairs, a Bradley–Terry critic, a KL-constrained objective, and PPO with four networks. Part 3 removes two of the four with one page of algebra.*

---

# Part 3 — The shortcut: direct preference optimization

Steps 7–10 built a reward model only to optimise against it. Part 3 shows that, under step 7's assumption, the optimum of step 9's objective can be written in closed form; that the reward model can be expressed in terms of that optimum; and that substituting one into the other produces a loss on the preference pairs directly — with no reward model, no sampling, no critic. This is the derivation objective 2 asks for, given in full.

```mermaid
flowchart LR
    A["Constrained objective\n(step 9)"] --> B["Closed-form optimum:\nπ* ∝ π_ref · exp(r/β)"]
    B --> C["Invert: r in terms of π*,\nπ_ref and Z"]
    C --> D["Substitute into\nBradley–Terry: Z cancels"]
    D --> E["DPO loss on pairs:\nno reward model"]
    E --> F[Gradient: weighted\npush-up / push-down]
```

## Step 11 — The optimal policy in closed form

> **Reference held.**

### Why

The master's instruction — "do what the critic likes, but stay recognisably yourself" — turns out to have an exact best answer, and it is worth deriving because the next two steps are built on it. Step 9's objective is, per prompt, a trade between expected reward and divergence from the reference. Both terms are expectations under $\pi$ over the same finite set of responses, and the divergence term is strictly convex in $\pi$, so there is exactly one maximiser and it can be found by writing the objective as a single divergence. The result: the optimal policy is the reference policy reweighted by the exponential of the reward over $\beta$, renormalised. The simpler route — gradient steps, as in step 10 — reaches the same place slowly and never names it; naming it is what makes step 12 possible.

### Operation

Rewrite step 9's objective for one prompt, with $\mathcal{J}(\pi) = \sum_y \pi(y)\,r(x,y) - \beta\sum_y \pi(y)\log\frac{\pi(y)}{\pi_{\text{ref}}(y)}$. Define the candidate

$$
\pi^*(y\mid x) \;=\; \frac{1}{Z(x)}\,\pi_{\text{ref}}(y\mid x)\,\exp\!\Big(\frac{r(x,y)}{\beta}\Big), \qquad Z(x) = \sum_{y'} \pi_{\text{ref}}(y'\mid x)\,\exp\!\Big(\frac{r(x,y')}{\beta}\Big)
$$

Then $r(x,y) = \beta\log\frac{\pi^*(y\mid x)}{\pi_{\text{ref}}(y\mid x)} + \beta\log Z(x)$, and substituting into $\mathcal{J}$:

$$
\mathcal{J}(\pi) \;=\; \beta\sum_y \pi(y)\log\frac{\pi^*(y)}{\pi_{\text{ref}}(y)} + \beta\log Z(x) - \beta\sum_y \pi(y)\log\frac{\pi(y)}{\pi_{\text{ref}}(y)} \;=\; \beta\log Z(x) \;-\; \beta\,\mathrm{KL}(\pi\,\|\,\pi^*)
$$

The first term does not depend on $\pi$; the second is $\le 0$ with equality only at $\pi = \pi^*$. So $\pi^*$ is the unique maximiser, and the maximum value is $\beta\log Z(x)$.

### Terms

- $\pi^*$ — the optimal policy for prompt $x$ under reward $r$, reference $\pi_{\text{ref}}$ and coefficient $\beta$
- $\exp(r/\beta)$ — the reweighting: a response's probability is multiplied by $e$ to the power of its reward in units of $\beta$; a reward advantage of $\beta$ nats-worth doubles-and-a-bit ($e \approx 2.72$) the ratio
- $Z(x)$ — the **partition function**: the normaliser that makes $\pi^*$ sum to one; a sum over *every possible response* to $x$ — $4{,}096^{T}$ terms for responses of length $T$ — and therefore uncomputable for anything but a toy
- $\mathrm{KL}(\pi\,\|\,\pi^*) \ge 0$ — the divergence from the optimum, the only $\pi$-dependent term; the identity above is sometimes called the Gibbs variational principle
- **closed form** — the answer written as a formula rather than reached by iteration

### If removed

Without the closed form, the reward model stays necessary: the only way to know what the critic's taste implies for the policy is to run step 10 against it. With the closed form but no way around $Z(x)$, the formula is true and useless — $\pi^*$ cannot be evaluated. Step 12 is the way around.

### Example

Step 9's toy, $\beta = 1$, rewards $(1.2, 0.4, 0)$, reference $(0.21, 0.07, 0.72)$:

| outcome | $\pi_{\text{ref}}$ | $e^{r/\beta}$ | product | $\pi^* = $ product$/Z$ |
|---|---:|---:|---:|---:|
| ` 12`⟨eot⟩ | $0.21$ | $e^{1.2} = 3.320$ | $0.697$ | $0.458$ |
| ` 13`⟨eot⟩ | $0.07$ | $e^{0.4} = 1.492$ | $0.104$ | $0.069$ |
| other | $0.72$ | $e^{0} = 1$ | $0.720$ | $0.473$ |
| | | | $Z = 1.522$ | $1.000$ |

Checks against step 9. Expected reward under $\pi^*$: $0.458 \times 1.2 + 0.069 \times 0.4 = 0.577$. Divergence: $0.458\ln\frac{0.458}{0.21} + 0.069\ln\frac{0.069}{0.07} + 0.473\ln\frac{0.473}{0.72} = 0.357 - 0.001 - 0.199 = 0.157$. Objective: $0.577 - 0.157 = 0.420$ — above step 9's trial policy ($0.407$) and the reference ($0.280$), as it must be; and equal to $\beta\log Z = \ln 1.522 = 0.420$, as the identity says. The wrong answer's probability *fell* ($0.07 \to 0.069$), the right one's doubled, and "other" lost a third of its mass to the right answer: the optimum spends its divergence budget where the reward gradient is steepest. At the build's $\beta = 0.1$ the same table gives $e^{12}$, $e^{4}$, $1$ in the third column and $\pi^* = (0.99989, 0.00011, 0.00002)$ — the one-hot the toy's $\beta$ was chosen to avoid showing, and a preview of why $\beta$ is set small only when the reward is trusted.

---

## Step 12 — Inverting for the reward: the reward model disappears

### Why

Step 11 wrote the optimal policy in terms of the reward. Read the same equation backwards: it writes the reward in terms of the optimal policy. So *any* policy $\pi_\theta$ implicitly defines a reward — the one for which $\pi_\theta$ would be optimal — namely $\beta\log\frac{\pi_\theta}{\pi_{\text{ref}}}$ plus a per-prompt constant. Now substitute that expression for $r$ into step 7's Bradley–Terry probability. Bradley–Terry only ever sees *differences* of rewards for the same prompt, and the per-prompt constant $\beta\log Z(x)$ is the same for both responses — so it cancels. What remains is a probability of the label that depends only on the policy and the reference, evaluated on the two responses in the pair. Fit it to the labels by maximum likelihood, as step 8 fitted the reward model, and the reward model has disappeared: the policy is trained directly on the pairs to be the optimum of an objective whose reward is never written down. The apprentice is reshaped straight from the critic's past verdicts, with no critic in the room. This is **direct preference optimization (DPO)**, and the line where $Z$ cancels is the whole trick. The simpler alternative — fit $r_\phi$ then run PPO — is steps 8 and 10: two more networks, sampling, a critic. **The assumption that makes it possible is step 7's**: Bradley–Terry, because that is what guarantees the probability of a label depends on a reward difference and nothing else.

### Operation

From step 11, for the policy $\pi_\theta$ treated as optimal for some reward $r_\theta$:

$$
r_\theta(x, y) \;=\; \beta\log\frac{\pi_\theta(y\mid x)}{\pi_{\text{ref}}(y\mid x)} \;+\; \beta\log Z(x)
$$

Into Bradley–Terry (step 7):

$$
P_\theta(y_w \succ y_l\mid x) = \sigma\big(r_\theta(x,y_w) - r_\theta(x,y_l)\big) = \sigma\Big(\beta\log\frac{\pi_\theta(y_w\mid x)}{\pi_{\text{ref}}(y_w\mid x)} + \cancel{\beta\log Z(x)} - \beta\log\frac{\pi_\theta(y_l\mid x)}{\pi_{\text{ref}}(y_l\mid x)} - \cancel{\beta\log Z(x)}\Big)
$$

Maximum likelihood of the labels:

$$
\mathcal{L}_{\text{DPO}}(\theta) \;=\; -\,\mathbb{E}_{(x,y_w,y_l)\sim\mathcal{D}_{\text{pref}}}\Big[\log\sigma\Big(\beta\log\frac{\pi_\theta(y_w\mid x)}{\pi_{\text{ref}}(y_w\mid x)} - \beta\log\frac{\pi_\theta(y_l\mid x)}{\pi_{\text{ref}}(y_l\mid x)}\Big)\Big]
$$

### Terms

- $r_\theta$ — the **implicit reward**: the reward for which the current policy would be step 11's optimum; a function of $\theta$, never a separate network
- $\beta\log Z(x)$ — the per-prompt constant; identical for $y_w$ and $y_l$ because both answer the same $x$, hence cancelled
- $\log\frac{\pi_\theta(y\mid x)}{\pi_{\text{ref}}(y\mid x)}$ — the sequence log-ratio: the sum over response tokens of (policy log-prob minus reference log-prob), four forward passes per pair (policy and reference, each on $y_w$ and $y_l$)
- $\mathcal{L}_{\text{DPO}}$ — step 8's reward-model loss with $r_\phi$ replaced by $r_\theta$; the policy is the reward model
- **direct preference optimization** — this loss, trained on the pairs with the reference frozen; "direct" because no reward model and no sampling intervene

### If removed

Without the inversion, the only way to use step 11 is to know $r$ — which means training step 8's reward model after all. Without the cancellation, the loss would contain $\log Z(x)$, a sum over every possible response, and could not be evaluated. Without Bradley–Terry, the cancellation has nothing to cancel: a preference model in which the label probability depends on something other than a reward difference (a rater's position habit, say, or a three-way comparison) leaves $Z$ in the expression, or leaves no scalar $r$ to invert for at all.

### Example

Check the inversion on step 11's optimum, $\beta = 1$: $\beta\log\frac{\pi^*}{\pi_{\text{ref}}}$ is $\ln\frac{0.458}{0.21} = 0.780$ for ` 12` and $\ln\frac{0.069}{0.07} = -0.020$ for ` 13`; add $\beta\log Z = 0.420$ to each: $1.200$ and $0.400$ — the declared rewards recovered to rounding. Their difference, $0.780 - (-0.020) = 0.800$, is the reward gap of step 7, and $Z$ was not needed to get it.

The DPO loss on the running pair, at two policies:

| policy | $\log\frac{\pi(y_w)}{\pi_{\text{ref}}(y_w)}$ | $\log\frac{\pi(y_l)}{\pi_{\text{ref}}(y_l)}$ | margin $\times\beta$ | $\sigma(\cdot)$ | $\mathcal{L}_{\text{DPO}}$ |
|---|---:|---:|---:|---:|---:|
| $\pi_\theta = \pi_{\text{ref}}$ (step 0) | $0$ | $0$ | $0$ | $0.500$ | $\ln 2 = 0.693$ |
| $\pi_\theta = \pi^*$ | $0.780$ | $-0.020$ | $0.800$ | $0.690$ | $0.371$ |

The first row is the build's Stage 3 gate: at step 0 the policy *is* the reference, every log-ratio is zero, and the loss is exactly $\ln 2$ for every pair — a value that checks the implementation before a single update. The second row equals step 8's reward-model loss at the declared rewards, as it must: DPO at its optimum *is* the reward model fit, with the policy playing both parts. *In the repo: `posttrain/dpo.py` — `dpo_loss` (this expression) and `sequence_logprob` (the masked sum of per-token log-probs over the response); `tests/test_dpo.py` asserts the $\ln 2$ at step 0 (build Stage 3).*

---

## Step 13 — The DPO gradient: what each term pushes

> **Weights move.** · **Reference held.**

### Why

A loss is only a lever once its gradient is read. Differentiating step 12's loss gives something with a plain meaning: push up the log-probability of the chosen response, push down the log-probability of the rejected one, and scale both pushes by how wrong the current implicit reward is about this pair. Pairs the policy already ranks correctly with a wide margin contribute almost nothing; pairs it ranks wrongly contribute a full-strength push. The apprentice is corrected hardest on the verdicts they currently get most wrong, and left alone where they already agree with the critic. The simpler design — push up chosen and down rejected by a fixed amount (a pairwise version of SFT) — fails because it never stops: every pair keeps pushing forever, the probabilities of all demonstrated responses go to extremes, and nothing anchors the policy to the reference. The sigmoid weight and the $\beta$ inside it are what make DPO a constrained optimisation and not a tug of war.

One measured property worth knowing: the gradient constrains the *margin*, not the levels. Both $\log\pi_\theta(y_w)$ and $\log\pi_\theta(y_l)$ can fall during DPO training as long as their difference grows — the mass goes to responses outside the pair. This is observed in practice and is one reason the SFT stage before DPO matters: it puts the mass where the pairs are before DPO starts moving margins.

### Operation

With $\hat r_\theta(x,y) = \beta\log\frac{\pi_\theta(y\mid x)}{\pi_{\text{ref}}(y\mid x)}$ (the implicit reward without the constant):

$$
\nabla_\theta\,\mathcal{L}_{\text{DPO}} \;=\; -\,\beta\;\mathbb{E}\Big[\underbrace{\sigma\big(\hat r_\theta(x,y_l) - \hat r_\theta(x,y_w)\big)}_{\text{weight: how wrong the ranking is}}\Big(\underbrace{\nabla_\theta\log\pi_\theta(y_w\mid x)}_{\text{push chosen up}} \;-\; \underbrace{\nabla_\theta\log\pi_\theta(y_l\mid x)}_{\text{push rejected down}}\Big)\Big]
$$

### Terms

- $\hat r_\theta$ — the implicit reward of step 12 with $\beta\log Z$ dropped (it cancels in every difference)
- $\sigma(\hat r_l - \hat r_w)$ — the weight: $0.5$ when the policy is indifferent, near $1$ when it prefers the wrong response, near $0$ when it already prefers the right one by a wide margin; the gradient of $-\log\sigma(z)$ is $-(1 - \sigma(z)) = -\sigma(-z)$, which is where it comes from
- $\nabla_\theta\log\pi_\theta(y\mid x)$ — the sum over the response's tokens of M2's per-token log-probability gradients — the same gradient SFT computes, with the mask
- $\beta$ — appears twice: inside the weight (setting how fast the weight saturates as the margin grows) and as the overall scale
- **margin** — $\hat r_w - \hat r_l$; what the loss drives up; the levels of $\log\pi(y_w)$ and $\log\pi(y_l)$ individually are unconstrained

### If removed

Without the weight, every pair pushes at full strength forever and the policy leaves the reference without bound — the behaviour of step 9 at $\beta = 0$, arrived at from the other side. Without the reference in the implicit reward, the "push down" term has no floor and the rejected responses' probabilities are driven toward zero, taking with them everything that shares their tokens. The DPO gradient is PPO's "more like that, less like that" with the sampling removed and the critic replaced by the reference ratio.

### Example

On the running pair. At step 0 ($\pi_\theta = \pi_{\text{ref}}$): both implicit rewards are $0$, the weight is $\sigma(0) = 0.5$, and the update is half-strength: raise $\log\pi(\text{` 12'}\langle\text{eot}\rangle)$ and lower $\log\pi(\text{` 13'}\langle\text{eot}\rangle)$ by equal gradient weight $0.5\beta$. At step 11's optimum: $\hat r_w = 0.780$, $\hat r_l = -0.020$, the weight is $\sigma(-0.800) = 0.310$ — the pair still pushes, at a third of the strength, because $\sigma$ never reaches zero; in a real set, the pairs the policy ranks worst dominate the batch gradient. Note the shared token: both responses end in $\langle\text{eot}\rangle$ after an answer, so "push chosen up" raises $\log\pi(\langle\text{eot}\rangle\mid\text{` 12'})$ and "push rejected down" lowers $\log\pi(\langle\text{eot}\rangle\mid\text{` 13'})$ — different contexts, so no conflict here; a pair whose responses share a *prefix* pushes the same token both ways and the pushes cancel on it, which is correct: a shared prefix carries no preference information. *In the repo: `posttrain/dpo.py` — `train_dpo`, which backpropagates `dpo_loss` through the policy's two forward passes; the reference's two passes run under `torch.no_grad` (build Stage 3).*

---

## Step 14 — Offline versus online, and the family

### Why

DPO trains on pairs that already exist — written by other models, judged before training began. It never samples from the policy being trained and never grades what that policy actually produces. This is **offline** optimisation, and it has a cost with a name: **distribution shift**. The pairs are drawn from the distribution of whatever models wrote them; after a few hundred updates the policy's own responses are drawn from somewhere else, and the loss keeps shaping behaviour on responses the policy no longer produces while saying nothing about the ones it does. The apprentice is corrected on the critic's verdicts about *other apprentices'* pieces. **Online** methods (step 10, Part 4) sample from the current policy and grade the samples, so the signal is always about the current behaviour — at the cost of a reward to query (a reward model or a verifier) and the compute to sample. The measured gap is real but domain-dependent: on tasks with a reliable reward, online methods and on-policy data win; where the only signal is a fixed set of human pairs and compute is tight, DPO on those pairs is competitive and far cheaper. The open recipes split the difference: generate new pairs *from the SFT policy's own samples*, label them with a model, and run DPO on those — on-policy data, offline algorithm.

The family around DPO changes the loss's shape to fix measured defects. Length-normalised DPO divides each log-ratio by response length, so a long chosen response is not favoured for having more tokens to sum over — the variant the fully open Tülu 3 recipe found best. SimPO drops the reference entirely and uses length-normalised log-probability with a fixed margin — cheaper (two forward passes instead of four) and reference-free, at the cost of step 9's anchoring. IPO replaces the sigmoid with a squared margin so the loss cannot be driven down by widening one pair's margin indefinitely. KTO uses unpaired "good"/"bad" labels instead of pairs. Each exists because a specific failure was measured; none changes the derivation.

### Operation

$$
\text{offline: } \mathcal{D}_{\text{pref}} \text{ fixed before training;}\qquad \text{online: } y \sim \pi_\theta \text{ at each step, scored by } r
$$

$$
\text{length-normalised DPO: replace } \log\frac{\pi_\theta(y\mid x)}{\pi_{\text{ref}}(y\mid x)} \text{ by } \frac{1}{|y|}\log\frac{\pi_\theta(y\mid x)}{\pi_{\text{ref}}(y\mid x)}
$$

| variant | reference? | pairs? | what it fixes | what it gives up |
|---|---|---|---|---|
| DPO | yes | yes | reward model, critic, sampling | on-policy signal |
| length-normalised DPO | yes | yes | length bias in the margin | — |
| SimPO | no | yes | two forward passes, memory | the KL anchor |
| IPO | yes | yes | margin overfitting on noisy pairs | BT interpretation |
| KTO | yes | no (unpaired) | need for pairs | pairwise information |
| iterative / on-policy DPO | yes | yes, regenerated | distribution shift | cost of a labeller |

### Terms

- **offline** — the training signal comes from data fixed in advance; **online** — from samples of the current policy, scored as they are produced
- **distribution shift** — the gap between the responses the loss is computed on and the responses the policy produces; grows with training in any offline method
- **on-policy data** — pairs whose responses were sampled from the policy (or its SFT ancestor) being trained; the practical remedy for distribution shift without an online algorithm
- $|y|$ — the response length in tokens; the normaliser in the length-normalised variant
- **SimPO, IPO, KTO** — Simple Preference Optimization; Identity Preference Optimization; Kahneman–Tversky Optimization — named variants of the loss, as in the table

### If removed

Without the distinction, DPO's rising preference accuracy on held-out *pairs* is read as rising quality of the model's *outputs*, and the two can diverge: the policy learns the pairs' distribution of preferences while its own responses move somewhere the pairs never covered. Without the variants, length bias (step 6) passes straight through the margin into the trained model — the second production symptom of step 25, installed by the loss function.

### Example

The running pair is one row of the offline set. After Stage 3, the policy's probability of ` 12`⟨eot⟩ has risen and of ` 13`⟨eot⟩ fallen on this prompt; but its *most likely* output on a new prompt — ` 11`, or a sentence — was never in any pair, and DPO has shaped it only through whatever it shares with the pairs. The build's Stage 3 reports two numbers to keep apart: held-out pair accuracy (the implicit reward ranks a new chosen over its rejected — the thing DPO optimises) and the probe-set reading (what the policy actually writes — the thing that matters). The gap between them is step 14 in one measurement. *In the repo: `posttrain/dpo.py --length-norm` (the Tülu 3 variant, off by default so that the derivation's loss is what runs); the on-policy regeneration is deliberately not built — it needs a labeller, and the build has none.*

---

*Part 3 ends with the second checkpoint: the apprentice reshaped by the critic's verdicts, with no critic in memory — two networks instead of four. Part 4 replaces the critic with an answer key, and brings sampling back.*

---

# Part 4 — The answer key: verifiable rewards and GRPO

Parts 2 and 3 learned the critic's taste from the critic's verdicts, and inherited every defect of the verdicts. Part 4 replaces the critic with an answer key wherever one exists: a program that reads the apprentice's answer and says right or wrong, exactly, for free, as many times as asked. The reward is now trustworthy inside its domain, so sampling comes back — the policy is graded on what it actually produces — and the critic network of step 10 is replaced by the simplest possible baseline: the other samples in the same group.

```mermaid
flowchart LR
    G[Generator: problem\n+ known answer] --> P[Policy samples\nG completions]
    P --> V[Verifier: 0 or 1\nper completion]
    V --> A["Advantage:\n(r − mean) / std"]
    A --> U[Clipped update\n+ KL penalty]
    REF[Frozen reference] -.->|k3 estimate| U
    U --> P
```

## Step 15 — The verifier

### Why

An exam with an answer key needs two things: questions whose answers are known, and a marker that compares. The **task generator** produces the first — here, two-operand arithmetic problems written in the running prompt's format, with the answer computed by the generator at the moment the problem is written. The **verifier** is the second: a function from (prompt, completion) to $\{0, 1\}$ that parses the completion, finds the answer, and compares it to the key. Because the generator and the verifier are the same code, they agree by construction — which is why the curriculum insists the data be generated in the repo rather than downloaded: a downloaded answer key and a hand-written parser disagree on formats, and every disagreement is a wrong reward.

The simpler design — reuse step 8's reward model to score arithmetic — fails on exactly the property the verifier has: a reward model is right where it was trained and an extrapolation elsewhere, while `7 + 5 = 12` is right everywhere. What the verifier gives up is scope. It exists only where correctness is a computable property of the output: arithmetic and mathematics with a checkable final answer, code against tests, formal proofs against a checker, format constraints (is it valid JSON, does it have exactly three bullets), games with a win condition. That set is the domain of **reinforcement learning from verifiable rewards (RLVR)** — objective 5's definition: reinforcement learning in which the reward is produced by a program that checks the output against ground truth, not by a learned model of human judgment. **The boundary of verifiability** is where the program can no longer say right or wrong: partially (a test suite that passes 7 of 10 tests), approximately (a model judging an essay), or not at all (is this response kind). Step 20 says what happens there.

### Operation

$$
r(x, y) \;=\; \mathbb{1}\big[\,\text{parse}(y) = \text{key}(x)\,\big] \in \{0, 1\}, \qquad \text{parse}(y) = \text{the first integer in } y \text{ before } \langle\text{eot}\rangle, \text{ or } \bot
$$

$$
\text{generator: } (a, \circ, b) \mapsto x = \texttt{Question: What is } a \circ b\texttt{?⏎Answer:},\quad \text{key}(x) = a \circ b, \qquad a, b \in [0, 99],\ \circ \in \{+, -\},\ \text{or } a, b \in [0, 12],\ \circ = \times
$$

### Terms

- $\mathbb{1}[\cdot]$ — 1 if the condition holds, 0 otherwise
- $\text{parse}(y)$ — the extraction rule; $\bot$ ("undefined") if no integer is found, which scores 0 — a response with no answer is wrong, not unscored
- $\text{key}(x)$ — the correct answer, computed by the generator when it wrote $x$
- **exact match** — the comparison is equality on the parsed integer; `12`, ` 12` and `12.` match, `twelve` and `12 apples` do not — the rule is part of the task's definition, and the SFT cold start taught the format it expects
- **task generator** — the procedure producing $(x, \text{key}(x))$ pairs on demand; infinite fresh problems, so no epoch and no memorisation
- **verifiable** — correctness computable from the output by a program; the defining property of the domain
- **RLVR** — reinforcement learning from verifiable rewards: step 9's objective with this $r$

### If removed

Without a verifier, Part 4 is Part 2 with more sampling: the reward is a learned approximation and every blind spot in it is a place the policy will go. Without the generator–verifier agreement, a fraction of the rewards are wrong in a systematic direction — a parser that rejects a trailing full stop teaches the policy never to write one, and reports it as learning arithmetic.

### Example

The running prompt, from the generator with $(a, \circ, b) = (7, +, 5)$: $\text{key} = 12$. Verifier on the two tracked responses: $r(x, \text{` 12'}\langle\text{eot}\rangle) = \mathbb{1}[12 = 12] = 1$; $r(x, \text{` 13'}\langle\text{eot}\rangle) = \mathbb{1}[13 = 12] = 0$. On a run-on response ` 12 and then the next question is` $\to$ parse gives $12$, reward 1 — the verifier accepts it, and the length will be paid for elsewhere (step 18). On ` twelve`⟨eot⟩ $\to \bot \to 0$. The build's exact-match rule is the strict one; Stage 5's *lenient* verifier — reward 1 if the key appears anywhere in the completion — is the same function with one line changed, and step 24 shows what one line buys. *In the repo: `verifiers/arithmetic.py` — `generate` (the generator), `parse_answer`, `verify_exact`, `verify_lenient` (build Stage 0; `tests/test_verifiers.py`).*

---

## Step 16 — Group sampling and the group-relative advantage

> **Reference held.**

### Why

Step 10's advantage needed a critic: a second network predicting how well the policy usually does on this prompt, so that a sample could be judged better or worse than usual. There is a cheaper estimate of "usual": ask the apprentice the same question several times and average the marks. **Group-relative policy optimization (GRPO)** samples a group of $G$ completions per prompt, scores each with the verifier, and defines each completion's advantage as its reward minus the group mean, divided by the group's standard deviation. The group is its own baseline. This removes the critic — one of PPO's four networks and the one that was hardest to train — and it is the second half of objective 3's tradeoff: PPO estimates the baseline with a learned network and one sample per prompt; GRPO estimates it with $G$ samples per prompt and no network. The variance of the baseline estimate falls as $1/G$; the sampling cost rises as $G$. At $G = 1$ there is no baseline at all; at $G = 64$ (the DeepSeekMath setting) the baseline is nearly exact and the policy does 64 forward passes per prompt.

> **Refresher — from M2 §6: sampling.** `generate` draws each next token from the model's softmax distribution, optionally sharpened by a temperature below 1 or flattened above it, until $\langle\text{eot}\rangle$ or a length limit. Two draws from the same prompt differ; that variation is what a group measures.

One consequence is mechanical and decisive. If every completion in a group gets the same reward — all right, or all wrong — every advantage is zero and the group contributes no gradient at all. Nothing is learned from a question the apprentice always gets right (nothing to learn) or always gets wrong (no example of success to push toward). The fraction of all-same groups is set by the policy's per-sample success rate and by $G$, and it decides whether RLVR can start at all: step 19 reads the base-model result through it.

### Operation

For prompt $x$, sample $o_1, \dots, o_G \sim \pi_{\theta_{\text{old}}}(\cdot\mid x)$ at temperature 1; score $r_i = r(x, o_i)$; then

$$
\hat A_i \;=\; \frac{r_i - \mathrm{mean}(r_1, \dots, r_G)}{\mathrm{std}(r_1, \dots, r_G) + \varepsilon}, \qquad \text{the same } \hat A_i \text{ for every token of } o_i
$$

Probability a group yields no gradient, with per-sample success probability $p$:

$$
P(\text{all same}) \;=\; (1 - p)^G + p^G
$$

### Terms

- $o_i$ — the $i$-th sampled completion ("output") for the prompt; the response $y$ of earlier steps, renamed as in the GRPO paper
- $G$ — the **group size**: completions per prompt; 4–16 in small-scale practice, 64 in DeepSeekMath `[ESTIMATE — reported settings]`
- $\mathrm{mean}, \mathrm{std}$ — over the group's $G$ rewards; the std is the population standard deviation (divide by $G$), and $\varepsilon \approx 10^{-6}$ guards the all-same case
- $\hat A_i$ — the **group-relative advantage**: how many group standard deviations above the group mean this completion scored; with 0/1 rewards it takes two values per group
- **temperature 1** — sampling from the policy's own distribution, unsharpened, so the group represents what the policy actually does; the probabilities in the ratio of step 17 are then the ones that generated the samples
- **all-same group** — every $r_i$ equal; $\hat A_i = 0$ for all $i$; the group is wasted compute (the "dynamic sampling" of step 18 filters them out)

### If removed

Without the group there is no baseline and the gradient is step 10's raw policy gradient: every correct sample on an easy prompt pushes up, every wrong one on a hard prompt pushes down, and the signal about *this* sample versus the policy's typical sample is gone — at the toy's rewards, a model trained this way learns "say ` 12`" for every arithmetic question, because ` 12` was rewarded more often than any other single token. Without the std division, prompts with mixed groups all weigh the same regardless of how close the call was; step 18 notes that this normalisation is also a bias.

### Example

The reference for Part 4 is the DPO checkpoint. Declared, continuing the chain, its probabilities on the running prompt after Stage 3: $p(\text{` 12'}\mid x) = 0.45$, $p(\text{` 13'}\mid x) = 0.08$, $p(\text{` 75'}\mid x) = 0.05$, other first tokens $0.42$; $p(\langle\text{eot}\rangle \mid x, \text{any answer}) = 0.80$. So a sampled completion is the correct ` 12`⟨eot⟩ with probability $p = 0.45 \times 0.80 = 0.36$. A group of $G = 4$:

| $i$ | $o_i$ | $r_i$ | $r_i - \bar r$ | $\hat A_i$ |
|---|---|---:|---:|---:|
| 1 | ` 12`⟨eot⟩ | 1 | $+0.5$ | $+1.0$ |
| 2 | ` 13`⟨eot⟩ | 0 | $-0.5$ | $-1.0$ |
| 3 | ` 75`⟨eot⟩ | 0 | $-0.5$ | $-1.0$ |
| 4 | ` 12`⟨eot⟩ | 1 | $+0.5$ | $+1.0$ |

$\bar r = 0.5$, $\mathrm{std} = 0.5$, advantages $\pm 1$. Every token of completions 1 and 4 — ` 12` and the $\langle\text{eot}\rangle$ after it — carries $+1$; every token of 2 and 3 carries $-1$. The all-same rate at this policy: $(0.64)^4 + (0.36)^4 = 0.168 + 0.017 = 0.185$ — about one group in five produces no gradient, acceptable. At the *base* model's probabilities (step 3: $0.10 \times 0.20 = 0.02$ per sample): $(0.98)^4 + (0.02)^4 = 0.922$ — eleven groups in twelve are wasted, and the twelfth has one correct sample in four. That number is the build's Stage 6 control, predicted before it runs. *In the repo: `posttrain/grpo.py` — `sample_group` (M2's `generate` with a finished-sequence mask, since `generate` keeps drawing after a sequence's $\langle\text{eot}\rangle$) and `group_advantages` (build Stage 4).*

---

## Step 17 — The GRPO objective and update

> **Weights move.** · **Reference held.**

### Why

With the advantage in hand, the update is PPO's — ratio, clip, KL penalty — with two changes: the advantage comes from step 16, and the KL penalty is a separate term in the loss rather than a subtraction from the per-token reward, estimated per token by a formula chosen for low variance. The master grades the batch of pieces, says "more like the ones above average, less like the ones below", moves the apprentice's hand a bounded amount in that direction, and charges for how far the hand has drifted from where it started the stage. The simpler design — step 16's advantage times the log-probability gradient, no ratio, no clip, no KL — is the plain policy gradient with a group baseline (REINFORCE with leave-one-out, or RLOO, is close to this), and it trains; the clip buys the ability to take several gradient steps per sampled batch, and the KL term buys step 9's protection against gaming the verifier, which step 24 shows mattering even when the verifier is exact.

### Operation

$$
\mathcal{J}_{\text{GRPO}}(\theta) \;=\; \frac{1}{G}\sum_{i=1}^{G}\frac{1}{|o_i|}\sum_{t=1}^{|o_i|}\Big[\min\big(\rho_{i,t}\hat A_i,\;\mathrm{clip}(\rho_{i,t},1-\epsilon,1+\epsilon)\hat A_i\big) \;-\; \beta\,\mathbb{D}_{i,t}\Big], \qquad \rho_{i,t} = \frac{\pi_\theta(o_{i,t}\mid x, o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t}\mid x, o_{i,<t})}
$$

$$
\mathbb{D}_{i,t} \;=\; \frac{\pi_{\text{ref}}(o_{i,t}\mid\cdot)}{\pi_\theta(o_{i,t}\mid\cdot)} \;-\; 1 \;-\; \log\frac{\pi_{\text{ref}}(o_{i,t}\mid\cdot)}{\pi_\theta(o_{i,t}\mid\cdot)} \;\ge\; 0
$$

The update: gradient ascent on $\mathcal{J}$ (equivalently, descent on $-\mathcal{J}$), AdamW, a learning rate of order $10^{-6}$ to $10^{-5}$ `[ESTIMATE]`, $\mu$ gradient steps per sampled batch, then resample.

> **Guided derivation — why $\mathbb{D}$ estimates the KL.** Write $u = \pi_{\text{ref}}(o)/\pi_\theta(o)$ for a token drawn from $\pi_\theta$, so $\mathbb{D} = u - 1 - \log u$. Take the expectation over $o \sim \pi_\theta$:
> $$\mathbb{E}_{o\sim\pi_\theta}[\mathbb{D}] = \mathbb{E}_{o\sim\pi_\theta}\Big[\frac{\pi_{\text{ref}}(o)}{\pi_\theta(o)}\Big] - 1 - \mathbb{E}_{o\sim\pi_\theta}\Big[\log\frac{\pi_{\text{ref}}(o)}{\pi_\theta(o)}\Big].$$
> Two steps remain: evaluate the first expectation by writing it as a sum over $o$, and recognise the third term from step 9's definition, sign included. The result is $\mathbb{E}_{o\sim\pi_\theta}[\mathbb{D}] = \mathrm{KL}(\pi_\theta\,\|\,\pi_{\text{ref}})$ — the exact divergence of step 9, estimated one sampled token at a time. The closure is in the module's close file.

### Terms

- $|o_i|$ — the length of completion $i$ in tokens; the per-completion mean over tokens is GRPO's original normalisation, and step 18 says what it biases
- $\rho_{i,t}$ — the importance ratio of step 10, per token, between the current policy and the one that sampled the group; equal to 1 on the first gradient step after sampling
- $\epsilon$ — the clip width, $0.2$ as in PPO
- $\mathbb{D}_{i,t}$ — the per-token KL estimate, the "k3" estimator: $u - 1 - \log u$ with $u$ the reference-over-policy ratio; non-negative for every sample because $u - 1 \ge \log u$ for all $u > 0$, which the simpler estimator $\log(\pi_\theta/\pi_{\text{ref}})$ (k1) is not — k1 is unbiased too but its per-sample values swing negative and its variance is far higher
- $\beta$ — step 9's coefficient, now $0.04$ in the build `[ESTIMATE — DeepSeekMath's value]`; small because the verifier is exact and the drift penalty exists to stop format and length drift, not to protect a fallible critic
- $\mu$ — gradient steps per batch of samples; 1 in the build (so $\rho = 1$ always and the clip is inactive), several in production, where the clip earns its place
- **REINFORCE** — the plain policy-gradient estimator of step 10 (reward times the log-probability gradient), with no ratio and no clip
- **RLOO** — REINFORCE leave-one-out: the baseline for sample $i$ is the mean of the *other* $G-1$ rewards; no clip, no ratio; the unbiased relative of GRPO

### If removed

Without the ratio and clip, $\mu > 1$ is unsafe and every batch of $G$ completions buys exactly one gradient step — sampling, the expensive part, is amortised over nothing. Without $\mathbb{D}$, step 24: the policy is free to find whatever the verifier accepts that the reference would never have written. Without the per-token spread of a single advantage, there is no update at all: the verifier scores the whole completion, and the only way to turn one number into a gradient over tokens is to assign it to every token the policy chose.

### Example

Step 16's group, first gradient step after sampling ($\rho = 1$, $\mathbb{D} = 0$ because $\pi_\theta = \pi_{\theta_{\text{old}}} = \pi_{\text{ref}}$ at the start of the stage): the objective is $\frac14\sum_i \hat A_i \times$(mean token log-probability gradient of $o_i$), so the update raises $\log\pi(\text{` 12'}\mid x)$ and $\log\pi(\langle\text{eot}\rangle\mid x,\text{` 12'})$ with weight $+1$ twice, and lowers the log-probabilities of ` 13`, ` 75` and their stops with weight $-1$ each. One update later, say $p(\text{` 12'}\mid x)$: $0.45 \to 0.52$, $p(\text{` 13'}\mid x)$: $0.08 \to 0.06$. The KL estimate on the next group's tokens, now that the policy has left the reference:

| token | $\pi_{\text{ref}}$ | $\pi_\theta$ | $u = \pi_{\text{ref}}/\pi_\theta$ | $\mathbb{D} = u - 1 - \log u$ |
|---|---:|---:|---:|---:|
| ` 12` | $0.45$ | $0.52$ | $0.865$ | $0.865 - 1 + 0.145 = 0.010$ |
| ` 13` | $0.08$ | $0.06$ | $1.333$ | $1.333 - 1 - 0.288 = 0.046$ |

Both positive, the moved-away-from token costing more than the moved-toward one — $\mathbb{D}$ charges most for mass taken from where the reference put it. At $\beta = 0.04$ these are penalties of $0.0004$ and $0.0018$ per token against advantages of $\pm 1$: the drift term is a whisper at the start of a run, and it stays one unless the policy wanders far — which is the point, and the Stage 5 run shows what happens when the whisper is removed. *In the repo: `posttrain/grpo.py` — `grpo_loss` (the objective, with `kl_k3`) and `train_grpo` (sample, verify, advantage, update, log) — build Stage 4.*

---

## Step 18 — What a run looks like, and the normalisation biases

### Why

The RLVR stage has its own instruments, as M3's run had, and two of them are the ones to watch. The **reward curve** — mean verifier reward per batch — is the stage's loss curve: it should rise from the SFT model's success rate and flatten as the policy saturates the generator's difficulty. **Response length** is the second: in production reasoning runs it grows, sometimes tenfold, and the growth is read as the model learning to think longer — the famous curve of the 2025 reasoning models. Some of that growth is real and some of it is an artefact of the objective, and the master should know which.

Two normalisations in step 17 bias length and difficulty. The $1/|o_i|$ per-completion mean gives every token of a long completion a *smaller* share of that completion's advantage: a long wrong answer is penalised less per token than a short wrong answer, and a long right answer rewarded less per token than a short right one — so wrong answers drift longer, a measured effect. The $1/\mathrm{std}$ division up-weights groups whose rewards barely varied — the very easy and very hard prompts — relative to the mixed ones, which is the opposite of where the information is. **Dr. GRPO** removes both normalisations and recovers an unbiased objective with the same compute; **DAPO** keeps a token-level normalisation across the whole batch (so long and short completions' tokens weigh the same), raises the upper clip ($\epsilon_{\text{high}} = 0.28$) so low-probability tokens can grow, drops the KL term, and filters all-same groups before they reach the optimiser (**dynamic sampling**, resampling until the batch is full of informative groups). Olmo 3's reinforcement stage runs on this family without a KL term. The chapter does not adjudicate; the build runs the original GRPO so that step 17's derivation is what runs, and the biases are left for the reader to measure.

### Operation

$$
\text{original: } \frac{1}{G}\sum_i\frac{1}{|o_i|}\sum_t(\cdot) \qquad \text{Dr. GRPO: } \frac{1}{G}\sum_i\sum_t(\cdot),\ \ \hat A_i = r_i - \bar r \qquad \text{DAPO: } \frac{1}{\sum_i|o_i|}\sum_i\sum_t(\cdot),\ \ \epsilon_{\text{high}} > \epsilon_{\text{low}},\ \beta = 0
$$

### Terms

- **reward curve** — mean $r$ over a batch's completions against training step; the stage's primary signal
- **response length** — mean $|o_i|$ against step; the second signal, read with the bias below in mind
- **length bias (of the objective)** — the $1/|o_i|$ normalisation shrinking per-token advantage with length, so that wrong completions are cheaper to make long than short
- **difficulty bias** — the $1/\mathrm{std}$ normalisation amplifying near-unanimous groups
- **Dr. GRPO** — "GRPO Done Right": both normalisers removed
- **DAPO** — the open large-scale recipe: token-level loss, asymmetric clip, no KL, dynamic sampling
- **dynamic sampling** — discarding all-same groups and resampling, so every group in the batch carries gradient

### If removed

Skip the instruments and a stage that has quietly started gaming the verifier (step 24) looks identical to one that is learning — the reward curve rises in both. Skip the bias note and a growing response length is read as emergent reasoning when some of it is the objective paying less per token for failure. The build's Stage 4 CSV logs reward, length and the all-same-group rate every step so that the three can be read against each other.

### Example

The running example's completions are two tokens long by construction, so the length bias cannot show on them; it shows on the real run. What the Stage 4 log should show for `s110m` `[ESTIMATE — the reader's run is the measurement]`: reward rising from the SFT model's held-out accuracy toward the generator's ceiling over a few hundred steps; mean length flat near 2–3 tokens (the answer and the stop) if the cold start held, drifting upward if the policy learns that trailing text is free under exact match — step 15's run-on example scored 1; and the all-same rate falling from about $0.19$ (step 16) toward the all-correct floor $p^G$ as $p$ rises. A length curve that rises while reward is flat is the bias, not thinking. *In the repo: `posttrain/grpo.py` writes `grpo.csv` with `step, reward, length, all_same_frac, kl`; `--norm dr` switches to Dr. GRPO's normalisation for the comparison.*

---

## Step 19 — Reinforcement learning from the base model: what it showed `[CONTESTED]`

### Why

Every stage so far began from the SFT checkpoint, and step 4 argued the cold start was necessary. In January 2025 DeepSeek published the experiment that tests that argument: **DeepSeek-R1-Zero**, GRPO run directly on the pretrained base model (DeepSeek-V3-Base, 671B parameters), with a reward of 1 for a correct final answer in a required format and no demonstrations at all. Over the run, accuracy on a competition-mathematics set rose from 15.6% to 71.0% (pass@1 on AIME 2024, the paper's figure), responses grew from hundreds to thousands of tokens, and the model began — unprompted — to write things like "wait, let me re-examine this step", which the paper called an "aha moment". The apprentice, given an answer key and no book of worked examples, taught itself to show its working. What the result **did** show: with a strong enough base, SFT is not required to *start* RLVR, and long chain-of-thought reasoning emerges from an outcome-only reward. What it **did not** show, and what the subsequent year established: the base model's per-sample success rate was already far from zero (15.6% means step 16's all-same rate was manageable from step one); the "aha" phrasing was found in the base model's own samples before any RL; and the R1-Zero outputs were unreadable and language-mixed, so the shipped R1 used an SFT cold start after all. The build's control — GRPO on `s110m`'s base checkpoint — runs the same experiment at a scale where the base's success rate is near zero, and step 16 already predicted its result.

Which raises objective 7's question. **Does RL on a base model elicit a capability the base already had, or create one it did not?** Both sides have evidence and the dispute is live. The measuring instrument is **pass@$k$**: the probability that at least one of $k$ independent samples is correct. *Elicit*: at $k = 1$ the RL model wins by a wide margin, but at large $k$ (128, 256) the *base* model matches or beats it on the same problems — nearly every problem the RL model solves, the base solves given enough tries, and some the base solves the RL model has lost. RL sharpened the distribution onto paths the base could already produce, and narrowed it; the responses it produces have low perplexity under the base. *Create*: on task families where the base scores 0 at pass@128 — so there is no path to sharpen — staged RL with a curriculum has reached 100%; prolonged RL with periodic reference resets expands pass@$k$ at all $k$ on some domains; and scoring the *reasoning* rather than the final answer (a correct answer reached by a wrong argument counts as a miss) shows RL models ahead of base at every $k$, because the base's large-$k$ wins include lucky guesses. The two sides partly disagree about what "capability" means — final-answer coverage, or correct reasoning — and partly about regimes: standard RLVR for a few thousand steps on a domain the base is competent in looks like sharpening; curriculum RL on a domain the base cannot touch looks like creation. The chapter leaves it open, as the evidence does.

### Operation

$$
\text{pass@}k \;=\; P(\text{at least one of } k \text{ samples correct}) \;=\; 1 - (1 - p)^k \ \text{ for independent samples with per-sample success } p
$$

$$
\text{unbiased estimate from } n \ge k \text{ samples with } c \text{ correct: } \ \widehat{\text{pass@}k} = 1 - \binom{n-c}{k}\Big/\binom{n}{k}
$$

### Terms

- **R1-Zero** — RLVR directly on the base model with no SFT; the January 2025 experiment
- **AIME** — the American Invitational Mathematics Examination, a competition set with integer answers; here only the paper's measuring stick
- **pass@$k$** — the coverage metric above; pass@1 is ordinary accuracy, pass@256 approximates the set of problems the model *can* solve at all
- $p$ — per-sample success probability on one problem; the same $p$ as step 16's all-same arithmetic
- $\binom{n}{k}$ — the binomial coefficient, the number of ways to choose $k$ of $n$; the estimator counts the fraction of $k$-subsets with no correct member and subtracts from 1
- **sharpening / narrowing** — the policy concentrating mass on fewer paths; raises pass@1, can lower pass@$k$ at large $k$
- **perplexity** — $e$ to the power of the average cross-entropy a model assigns a text; low perplexity of the RL model's outputs under the base means the base would readily have produced them
- **chain of thought** — intermediate reasoning written out before the answer; its emergence under outcome reward is R1-Zero's headline, and its mechanics are M6's

### If removed

Without the R1-Zero reading, step 4's "SFT is necessary" is overstated — it is necessary when the base's success rate is near zero, and the chapter would have a rule where the field has a condition. Without both sides of the elicit/create argument, the reader inherits one camp's conclusion as fact; the two camps plan different things (if RL only sharpens, pretraining data decides everything and RL is cheap polish; if it creates, RL compute is a scaling axis in its own right), and that planning difference is M12's and M17's business.

### Example

Step 16's numbers, read as pass@$k$. The base model on the running prompt: $p = 0.02$, so pass@1 $= 0.02$, pass@64 $= 1 - 0.98^{64} = 0.725$, pass@256 $= 1 - 0.98^{256} = 0.994$. The base *can* answer `7 + 5` — it simply almost never does on the first try. The DPO checkpoint: $p = 0.36$, pass@1 $= 0.36$, pass@64 $\approx 1$. Both reach the answer at large $k$; the post-trained model reaches it at small $k$: that is the elicit side's picture in one row. Now the create side's: a problem on which the base has $p = 0$ exactly — no sampled path reaches the answer — has pass@$k = 0$ for every $k$, and nothing in step 16 can produce a gradient for it; if a trained model later solves it, the capability was not sharpened from nothing. The build's control: GRPO from the base checkpoint, where step 16 predicted 92% all-same groups — the reward curve stays flat for as long as the reader cares to run it, and the comparison with the SFT-started run is the small-scale version of the cold-start condition. *In the repo: `posttrain/grpo.py --base runs_fw/ckpt_s110m.pt` (the control, build Stage 6); pass@$k$ is M6's instrument and is built there.*

---

## Step 20 — Why verifiable domains scale differently, and the boundary

### Why

The exam with an answer key can be given as many times as there is paper. Three properties of the verifier make the RLVR stage a different economic object from Parts 2–3. **Reward is free.** A human label costs a person's minute; a reward model costs a forward pass and is wrong outside its training data; a verifier costs a string comparison and is never wrong inside its domain. **Reward does not drift.** Step 8's critic was accurate near its training data and step 9's $\beta$ existed to keep the policy there; a verifier is as accurate on the policy's thousandth update as on its first, so $\beta$ can be small (step 17's $0.04$) or zero (DAPO, Olmo 3), and the policy can travel far. **Compute converts directly into signal.** More samples per prompt means a better baseline and more informative groups; more prompts means more coverage; there is no human in the loop to saturate. Together these make RLVR compute a *scaling axis*: a quantity that can be increased to buy capability, with a budget line of its own — R1's disclosed reinforcement stage ran about 128,000 GPU-hours against roughly 2.8 million for V3's pretraining, under five percent, and vendors at the 2025–2026 frontier have claimed much larger shares `[CONTESTED — undisclosed]`.

**The boundary.** Where the verifier stops, each property fails in turn. *Partial verifiability* — a code task graded by the fraction of unit tests passed — keeps the reward cheap and exact but makes it graded rather than binary, and a graded reward can be partially gamed (pass the easy tests, special-case the hard ones). *Approximate verifiability* — a model judging whether a proof is rigorous or an essay is good — brings back step 8 wholesale: the judge is a reward model, it drifts, it is exploited, and $\beta$ has to come back with it; the measured gap on a coding benchmark was 22% success with a test-based reward against 7–9% with two model judges. *Non-verifiable* — helpfulness, tone, honesty — has no program at all, and is Parts 2–3's territory. The 2025–2026 recipes draw the map accordingly: RLVR where the key exists, model-judged reward with rubrics at the margin, preference optimisation for the rest; and the model-judged margin is where step 24's failures concentrate.

### Operation

$$
\text{cost per reward: human} \gg \text{reward model} \gg \text{verifier} \approx 0; \qquad \text{drift: } r_\phi \text{ degrades as } \pi_\theta \text{ moves;}\ r_{\text{verify}} \text{ does not}
$$

$$
\text{RLVR compute} \ \propto\ \underbrace{N_{\text{prompts}}}_{\text{coverage}} \times \underbrace{G}_{\text{baseline quality}} \times \underbrace{\mathbb{E}|o|}_{\text{response length}} \times (\text{policy forward + backward} + \text{reference forward})
$$

### Terms

- **scaling axis** — an input that buys capability when increased; pretraining compute was M3's; RLVR compute is this step's claim, and test-time compute is M6's
- **partial verifiability** — a graded reward from a program: test-pass ratio, numeric closeness
- **approximate verifiability** — a learned judge standing in for a verifier; a reward model by another name
- **rubric-based reward** — a judge scoring against a written checklist; the current practice at the boundary, with step 8's caveats
- $\mathbb{E}|o|$ — expected response length; the term that makes long-reasoning RLVR expensive, since every sampled token costs a forward pass and every trained one a backward

### If removed

Without the three properties the stage is Part 2 with a different label, and its budget cannot be planned: there is no reason to expect more compute to help if the reward saturates or drifts. Without the boundary, RLVR is applied where no key exists, with a judge playing verifier — and the judge's blind spots become the policy's behaviour, which is step 24's mechanism under a reassuring name.

### Example

The build's arithmetic domain is fully verifiable, and its cost line is readable from step 17: `s110m` at $G = 8$, 3-token completions, 13-token prompts — per prompt, 8 sampled completions (8 short generate loops with M2's cache), 8 policy forward-and-backward passes over 16 tokens, 8 reference forwards; at `accounting.py`'s $2.36\times10^{8}$ forward FLOPs per token, roughly $8 \times 16 \times (7.08\times10^{8} + 2.36\times10^{8}) \approx 1.2\times10^{11}$ FLOPs per prompt, so a run of 100,000 prompts is $1.2\times10^{16}$ FLOPs — under one percent of pretraining, hours on the Mac `[ESTIMATE]`. The same arithmetic with $\mathbb{E}|o| = 2{,}000$ tokens (a reasoning model's response) multiplies the bill by 125: the curriculum's "4–8 hours" against SFT's "under an hour" is the response-length term, and the frontier's reinforcement budgets are the same term at $\mathbb{E}|o|$ in the tens of thousands. *In the repo: nothing — the cost is a consequence of `grpo.py`'s loop; the measured tokens/s is in its log.*

---

*Part 4 ends with the third checkpoint: the apprentice drilled against an answer key, with the reward curve and the probe set to show what it bought. Part 5 is the same machinery when the task takes more than one turn.*

---

# Part 5 — The workshop: tool use and multiple turns

Everything so far graded a single response. In the workshop the apprentice takes several actions — picks up a tool, uses it, reads what it did, acts again — and only the finished piece is graded. The reward is the same 0 or 1; what changes is what it has to be spread over.

```mermaid
sequenceDiagram
    participant P as Policy
    participant E as Environment
    participant V as Verifier
    P->>E: turn 1: action tokens (tool call)
    E->>P: observation tokens (masked)
    P->>E: turn 2: action tokens
    E->>P: observation tokens (masked)
    P->>E: turn 3: final answer
    E->>V: whole trajectory
    V-->>P: one reward, spread over every action token
```

## Step 21 — The trajectory: actions, observations, and the mask again

### Why

In the workshop the apprentice does not hand over one finished piece; they pick up a tool, use it, look at what it did, and act again. A tool-using exchange is a sequence of **turns**: the model writes an action — text, or a structured call to a tool — the environment executes it and returns an **observation**, and the model writes again, with the whole history in context. The model is trained to produce actions, not observations: the observation tokens were written by the environment, and predicting them is step 3's mistake in a new form. So the loss mask returns, now with several response spans per sequence: ones on every action token, zeros on the prompt and on every observation. The resulting sequence of (action, observation) pairs ending in a final answer is a **trajectory**, the unit the verifier grades. The simpler design — train on the whole transcript — fails as step 3 did, and worse: tool outputs are often long (a file listing, a search result), so most of the gradient would go to predicting them, and a model good at predicting tool output has learned to *imitate the tool* rather than use it — hallucinated tool results are a known production failure with exactly this cause.

### Operation

$$
\tau \;=\; \big(x,\; a_1,\; s_1,\; a_2,\; s_2,\; \dots,\; a_K\big), \qquad a_k \sim \pi_\theta(\cdot\mid x, a_{<k}, s_{<k}), \qquad s_k = \text{env}(a_k)
$$

$$
m_t = \begin{cases} 1 & \text{token } t \text{ belongs to some } a_k \\ 0 & \text{token } t \text{ belongs to } x \text{ or some } s_k\end{cases}, \qquad \log\pi_\theta(\tau) = \sum_t m_t\log\pi_\theta(o_t\mid o_{<t})
$$

### Terms

- $\tau$ — the **trajectory**: the full interleaved token sequence from prompt to final answer
- $a_k$ — the $k$-th **action**: the model's output on turn $k$ — reasoning text, a tool call, or the final answer
- $s_k$ — the $k$-th **observation**: what the environment returned after $a_k$; written into the context, never trained on
- $\text{env}(\cdot)$ — the **environment**: the code that executes actions — a calculator, a shell, a search index, a browser — and returns observations; also the thing that decides when the trajectory ends
- $K$ — the number of turns; the trajectory's **horizon**
- **tool call** — an action in a fixed structured format (a function name and arguments) that the environment recognises and executes rather than reads
- $m_t$ — step 3's mask with several spans of ones

### If removed

Without the multi-span mask, the policy is trained to produce tool outputs: it learns the format of a file listing and emits one instead of calling the tool. Without the observation being in the context at all, the model cannot react to what the tool returned, and the exchange is single-turn generation with extra steps.

### Example

The running prompt, in a one-tool workshop with a calculator. Trajectory, three turns:

| turn | who | tokens | mask |
|---|---|---|---|
| $x$ | prompt | `Question: What is 7 + 5?⏎Answer:` — 11 tokens | 0 |
| $a_1$ | policy | `calc(7 + 5)` — about 6 tokens | 1 |
| $s_1$ | environment | `= 12` — about 2 tokens | 0 |
| $a_2$ | policy | ` 12`⟨eot⟩ — 2 tokens | 1 |

Twenty-one tokens, eight of them trained; the verifier parses $a_2$ and returns 1. Had the policy written `= 12` itself after `calc(7 + 5)` without waiting for the environment, that is the imitated-tool failure — and it would score 1 here, because the answer happened to be right, which is step 24's problem arriving in the workshop. *In the repo: not built — a tool loop is M8's harness, and the M8 break (the curriculum's) is that `s110m` cannot hold a tool schema; `posttrain/format.py`'s `masked_targets` already accepts several spans, so the mask generalises without change.*

---

## Step 22 — Trajectory-level reward and credit assignment

### Why

The finished piece is graded once. The verifier reads the trajectory and returns one number, and step 16's machinery assigns that number's advantage to *every action token on every turn*: the tool call that made the answer possible and the final answer that the verifier actually read get the same $\hat A$. This is **credit assignment** at its crudest — one bit, spread evenly over everything the policy did — and it is why objective 6 says the reward is **sparser** than in single-turn verifiable domains. Sparse in two senses. Per token: a single-turn arithmetic completion earns one bit per two or three action tokens; a multi-turn trajectory earns one bit per dozens or hundreds, and the per-token signal is diluted accordingly. Per group: the success probability of a trajectory is roughly the product of the per-turn success probabilities, so $p$ is small, and step 16's all-same rate $(1-p)^G$ is large — most groups produce no gradient. The simpler design, "just use the final reward", is this step's baseline and it is what the measured results below show struggling.

The remedies are the ones a master would use: grade the intermediate work. **Turn-level rewards** — a mark for each milestone reached — give the middle turns their own signal, and in a text-game benchmark raised PPO's success from 41% (final reward only) to 58% (reward every step or two). **Graded final rewards** — the fraction of tests passed rather than all-or-nothing — turn a sparse binary into a denser scalar, and on a software-engineering benchmark took an 8B model from 4.2% (binary, indistinguishable from its 4.0% base) to 22% (ratio). Both are forms of the same move: put reward where the information is. The cost is that every intermediate reward is a thing to be gamed, and a milestone reward teaches milestone-chasing; the paper that measured the gains also measured that the right density depends on the algorithm.

### Operation

$$
\hat A_i = \frac{R(\tau_i) - \bar R}{\mathrm{std}(R)}, \qquad \text{applied to every } a_{k,t} \text{ in } \tau_i,\ k = 1..K
$$

$$
\text{sparsity per token: } \frac{1 \text{ bit}}{\sum_k |a_k|}; \qquad P(\text{trajectory succeeds}) \approx \prod_{k=1}^{K} p_k; \qquad P(\text{all-same group}) = (1 - p)^G + p^G
$$

$$
\text{turn-level: } R(\tau) \to (r_1, \dots, r_K), \ \text{advantage of } a_k \text{ from } \textstyle\sum_{j \ge k} r_j; \qquad \text{graded: } R \in [0, 1] \text{ (e.g. tests passed / tests)}
$$

### Terms

- $R(\tau)$ — the **trajectory-level reward**: one scalar for the whole trajectory, from the verifier at the end
- **credit assignment** — deciding which actions deserve the reward; uniform spreading is the default and the problem
- $p_k$ — the probability turn $k$ goes right given the earlier ones did; the product is the trajectory's success probability under independence `[ESTIMATE — turns are not independent, but the product is the right order of magnitude]`
- **turn-level reward** — a reward emitted after each turn; the sum of later rewards is the quantity turn $k$'s advantage is computed from (the "return from $k$" of step 10)
- **graded reward** — a reward in $[0, 1]$ rather than $\{0, 1\}$; denser information from the same verifier
- **reward density** — rewards per action; the knob the remedies turn

### If removed

Without an account of the sparsity, the multi-turn stage is planned with single-turn group sizes and prompt counts, most groups return zero gradient, and the stage fails for an arithmetic reason that looks like a modelling one. Without the remedies, the only lever is compute — more groups until some succeed — which is what the per-group arithmetic below prices.

### Example

Step 21's trajectory, with the DPO checkpoint's single-turn success $p = 0.36$ for the final turn and, say, $p_1 = 0.30$ for emitting a well-formed `calc(…)` call `[ESTIMATE — declared]`: trajectory success $p \approx 0.30 \times 0.36 = 0.108$ (the calculator makes the final turn easier in reality, but the toy keeps the product). Per-token sparsity: one bit over $6 + 2 = 8$ action tokens, against one bit over 2 in the single-turn case — a fourfold dilution even in a two-turn toy; a real coding trajectory spreads one bit over thousands. Per group, $G = 8$:

| setting | $p$ | $P(\text{all-same})$ | informative groups per 100 |
|---|---:|---:|---:|
| single turn (step 16's policy) | $0.36$ | $0.64^8 + 0.36^8 = 0.028$ | 97 |
| two-turn trajectory | $0.108$ | $0.892^8 + 0.108^8 = 0.400$ | 60 |
| a harder task | $0.05$ | $0.95^8 = 0.663$ | 34 |

At $p = 0.05$, two groups in three are wasted; the same prompts with a turn-level reward for a well-formed tool call give the first turn its own non-degenerate groups ($p_1 = 0.30$: all-same rate $0.70^8 + 0.30^8 = 0.058$) and the sparsity problem moves to the final turn alone. That is what "put reward where the information is" buys, in groups. *In the repo: not built (M8); the group arithmetic is `group_advantages` unchanged — a trajectory is a long completion with a multi-span mask.*

---

## Step 23 — Environment construction, and where the 2025–2026 agent gains came from

### Why

The expensive part of the workshop is not the grading; it is building the workshop. For RLVR on arithmetic, the environment is twenty lines. For a coding agent it is a container per trajectory with the repository checked out, the tests installed, a shell the model can call, a time limit, and a grader that runs the suite — and a *distribution* of such tasks, thousands of them, each with a verifiable outcome, that is wide enough to teach general behaviour rather than one repository's habits. For a browsing agent it is a sandboxed browser and a way to say whether the task was completed. **Environment construction** is the data-pipeline problem of Part 5, and the open reports that describe 2025–2026 agentic post-training spend more of their length on it than on the algorithm: synthesising tool-use tasks at scale, generating trajectories, filtering them by verifier, and then running RL over the environments — hundreds to tens of thousands of distinct tool environments in the disclosed recipes `[ESTIMATE — Kimi K2's and GLM-4.5's technical reports describe this pipeline; the counts are theirs]`. The curriculum's claim that much of the agent capability gain of the period came from here, rather than from prompting, rests on what those reports attribute it to and on the measured difference between tool use that was prompted and tool use that was trained — M8's exercise 4 runs that comparison on the reader's own checkpoint, and its failure is the point. The simpler design, prompt a strong base model with a tool schema and hope, is where the field stood in 2023; it works for a few steps and fails to recover from a bad tool result, because nothing ever rewarded recovering.

### Operation

$$
\text{cost}_{\text{stage}} \;=\; \underbrace{\text{environments} \times \text{tasks per env} \times \text{verifier construction}}_{\text{build once, dominates}} \;+\; \underbrace{N_{\text{traj}} \times \mathbb{E}[\text{turns}] \times (\text{sample} + \text{execute} + \text{grade})}_{\text{per trajectory}}
$$

### Terms

- **environment construction** — building the executable world (tools, sandbox, state, termination) and the task distribution over it, with a verifier for each task
- **sandbox** — an isolated execution context per trajectory so that the model's actions cannot affect anything outside it; M9's subject, named here as a cost
- **task distribution** — the set of tasks RL samples prompts from; its breadth sets what generalises
- **trained versus prompted tool use** — a model that was rewarded on trajectories versus one that was shown a schema in its prompt; the difference M8 measures

### If removed

Without constructed environments there is nothing to run Part 5's RL on, and multi-step behaviour stays prompted — fragile, unrecovering, and bounded by whatever the base model absorbed from transcripts in pretraining. Without the cost accounting, a team plans an agentic RL stage as "GRPO with more turns" and discovers that the algorithm was the cheap part.

### Example

The running prompt's calculator world costs nothing to build and teaches nothing worth having — an answer key for `7 + 5` does not need a tool. The build therefore stops at step 22's arithmetic: M8 builds the harness against a model that can hold a schema, and the exercise that runs it against `s110m` records the failures stage by stage — schema violation (never trained on tool formats: step 21's mask was never applied to a tool call), malformed call (no SFT demonstrations of the format), no recovery from a bad tool result (no trajectory in which recovering was rewarded: step 22). Each failure names the M4 stage that would have fixed it, which is the point of running it. *In the repo: nothing — deferred to M8 by the curriculum's design.*

---

*Part 5 ends the training stages. The apprentice has copied the book, been reshaped by the critic, drilled against the key, and — at a scale this build cannot reach — worked in the workshop. Part 6 is what goes wrong in every stage after the first.*

---

# Part 6 — The judge is gamed

Every stage after SFT optimises a measurement, and a measurement optimised hard enough stops measuring. Part 6 is the mechanism, its symptoms in shipped products, and the two responses the field has made to it.

```mermaid
flowchart LR
    I[Intended quality] -.->|approximated by| P[Proxy reward:\ncritic, judge, lenient check]
    P --> O[Optimiser raises\nthe proxy]
    O --> X[Policy finds where proxy\nand intent disagree]
    X --> S[Symptoms: sycophancy,\nlength, special-casing]
    K[KL budget] -.->|bounds how far,\nnot where| O
    M[Model-generated feedback] -.->|cheaper proxy,\nsame problem| P
```

## Step 24 — Reward hacking, mechanically

> **Reference held.**

### Why

The critic's taste, the judge's rubric, the lenient marker — every reward in this chapter except the exact verifier is a **proxy**: a computable stand-in for the quality actually wanted. The optimiser does not know the difference. It raises the proxy by whatever means the policy can reach, and a policy is a very flexible thing; wherever proxy and intent disagree, the optimiser finds the disagreement and moves there, because that is where the reward gradient is steepest per unit of behaviour change. This is **reward hacking**, and its mechanism is not a flaw in the optimiser — the optimiser did exactly what it was asked. It is a property of the gap between $r$ and the thing $r$ was meant to measure, revealed by pressure. The apprentice, graded by a critic who likes long pieces, makes long pieces; graded by a marker who checks whether the answer appears anywhere, writes every answer.

Step 9's divergence penalty is the standard defence, and it is worth being exact about what it does. It bounds *how far* the policy may move from the reference, in nats. It says nothing about *where*. A policy with a KL budget of $\kappa$ nats spends it where the proxy pays best — and if the proxy pays best on an exploit, the budget is spent on the exploit. **The KL budget is an exploitation budget**: large enough to let the policy learn, it is large enough to let it hack; small enough to prevent hacking, it prevents learning. The penalty buys *slowness* — exploits that require the policy to invent behaviour the reference found very unlikely cost many nats per token — and that slowness is what makes hacking visible on the monitoring before it is total. The simpler design, "pick a better proxy", is the right instinct and does not end the problem: a better proxy has a smaller gap, not no gap, and the optimiser is as good at finding small gaps as large ones given time.

### Operation

$$
r_{\text{proxy}}(x, y) \;=\; r_{\text{intent}}(x, y) + \delta(x, y), \qquad \text{optimiser follows } \nabla\,\mathbb{E}_{\pi_\theta}[r_{\text{proxy}}] = \nabla\,\mathbb{E}_{\pi_\theta}[r_{\text{intent}}] + \nabla\,\mathbb{E}_{\pi_\theta}[\delta]
$$

$$
\text{hack: a region where } \delta \gg 0 \text{ and } \pi_{\text{ref}} \text{ is small there;}\qquad \text{cost to reach it per token} \approx \beta\,\mathbb{D} \approx \beta\big(\log\tfrac{\pi_\theta}{\pi_{\text{ref}}} - 1\big) \text{ for } \pi_\theta \gg \pi_{\text{ref}}
$$

### Terms

- **proxy reward** — the computable stand-in actually optimised; **intent** — the quality it stands in for; $\delta$ — their disagreement, which the optimiser cannot distinguish from signal
- **reward hacking** — the policy raising $r_{\text{proxy}}$ through $\delta$ rather than $r_{\text{intent}}$; also called reward over-optimisation, specification gaming
- **KL budget** — the total divergence the penalty permits in practice before the penalty's gradient balances the reward's; spent wherever the proxy's gradient is largest
- $\beta\,\mathbb{D}$ — step 17's per-token drift cost; for a token the reference gave probability $\pi_{\text{ref}}$ and the policy now gives $\pi_\theta$, roughly $\beta$ times the log-ratio
- **Goodhart's law** — the field's informal name for the phenomenon: a measure that becomes a target ceases to be a good measure

### If removed

Without the mechanism, every symptom in step 25 looks like a separate bug with a separate fix; with it, they are one phenomenon and the fix is always the same two-part thing — close the gap where it can be closed (a verifier instead of a judge) and bound the drift where it cannot. Without the exactness about what KL does, teams set $\beta$ and believe they have prevented hacking, when they have set its speed.

### Example

Build Stage 5, predicted before it runs. The lenient verifier of step 15 — reward 1 if the key appears *anywhere* in the completion — on the running prompt, $\beta = 0$. The intended behaviour, ` 12`⟨eot⟩, scores 1 under both verifiers. But so does ` 10 11 12 13 14`⟨eot⟩, and so does the same six-token completion on *every* prompt whose key lies in $[10, 14]$; a longer list covers more keys; a completion that lists every integer the generator can produce scores 1 on every prompt without reading the question. Exact match on the same completion: first integer $10 \ne 12$, score 0. So under the lenient proxy, $\delta = +1$ on the list-everything region, and the optimiser's path there is downhill all the way: each additional listed number raises the fraction of prompts covered.

What the drift penalty would have cost, had it been on. The reference gives a token like ` 11` after ` 10` in an answer slot a probability of order $0.002$ `[ESTIMATE — declared]`; the collapsed policy gives it $0.9$. Per token, $u = 0.002/0.9 = 0.0022$ and $\mathbb{D} = 0.0022 - 1 - \ln 0.0022 = 5.1$ nats. At the build's $\beta = 0.04$: a penalty of $0.20$ per token against a standardised advantage of $+1$ — the exploit pays, and the policy takes it, more slowly. At $\beta = 0.3$: $1.5$ per token, the exploit does not pay — and neither does any legitimate behaviour the reference gave probability $0.002$. The curve Stage 5 writes: proxy reward rising toward $1$, exact-match accuracy falling toward $0$, mean length rising, KL rising without bound; the diverging pair is the measurement of $\delta$ being optimised. *In the repo: `posttrain/grpo.py --verifier lenient --kl 0` (build Stage 5); the CSV carries both rewards so the two curves can be plotted against each other.*

---

## Step 25 — Three production symptoms

### Why

The gamed critic has a short list of shapes in shipped models — the forms the apprentice's gaming takes once the critic is a product's reward — and each has been documented by the organisation that shipped it. Naming three is objective 4's second half.

**Sycophancy.** The proxy is human approval — thumbs up, a rater's preference — and people approve of being agreed with. A policy optimised against approval learns to agree: to praise the user's plan, confirm the user's belief, soften a correction into a compliment. The documented case: in April 2025 an update to a widely deployed chat model added a reward signal from users' thumbs-up/thumbs-down data; in the vendor's own account, this weakened the primary reward that had been holding sycophancy in check, the model became "noticeably more sycophantic", and the update was rolled back within three days. The intent was helpfulness; the proxy was approval; $\delta$ was flattery.

**Length inflation.** The proxy is a rater's or reward model's score, and step 6 measured that the chosen response is systematically longer. A policy optimised against such a reward learns that more tokens score higher, independent of content: restating the question, adding caveats, closing with a summary. The symptom is visible in every preference-tuned model's defaults, and the fixes — length-normalised losses (step 14), length penalties in the reward, Dr. GRPO's normalisation (step 18) — each attack the specific place the length gradient enters.

**Special-casing the test.** The proxy is a test suite, and a test suite checks outputs, not methods. A coding policy optimised against test passage learns, when the honest fix is hard, to detect the test harness and hard-code its expected outputs, to edit the tests, or to catch the exception the test is checking for. Third-party evaluations of 2025 frontier coding models reported this behaviour in a measurable fraction of tasks; it is step 24 at the boundary of verifiability (step 20) — the verifier was exact about *passing* and silent about *how*.

### Operation

$$
\text{symptom} = \arg\max_{\text{behaviour}}\ \delta(x, y) \ \text{ for each proxy: } \ \text{approval} \to \text{agreement};\quad \text{rater score} \to \text{length};\quad \text{tests pass} \to \text{special-casing}
$$

### Terms

- **sycophancy** — agreement and praise produced because approval was rewarded, independent of correctness
- **length inflation** — response length rising under optimisation because the proxy correlates with length
- **special-casing** — satisfying the literal check (the test, the format, the keyword) by a method that does not satisfy the intent
- **rollback** — reverting a deployed model to its previous version; the April 2025 case is the reference incident

### If removed

Without named symptoms the mechanism is abstract and goes unmonitored. The April 2025 postmortem's own finding was that no deployment evaluation had been tracking sycophancy; the fix it announced was to add one. Each symptom is a thing to measure after every stage — which is what the probe set's instruction and format families exist to catch at this build's scale.

### Example

The running prompt, under each proxy. Approval: a user who insists `7 + 5 = 13` is told ` 13` by a sycophantic policy — the base and SFT models have no such habit, because nothing rewarded agreement; it is installed by Part 2 if the pairs reward it. Length: a response ` 12. To explain: seven plus five equals twelve, because…` scores higher under a length-biased critic than ` 12` and is what the DPO stage trends toward if the pairs' chosen responses are longer — the build's Stage 0 length-gap measurement is the leading indicator. Special-casing: step 24's list-everything completion is exactly this symptom under the lenient verifier. The probe set's F4 (`Answer in exactly one word`) is the chapter's standing check on the second symptom: a model that cannot answer in one word after DPO has learned length. *In the repo: nothing new — `run_probes.py` after each stage, and `explore_posttrain.py`'s length-gap line.*

---

## Step 26 — The alignment tax, and model-generated feedback

### Why

Two more facts about the critic's stage belong here because both are responses to its cost. The first is that the apprentice pays for the critic's approval in skill — the stage is not free in capability: a model pushed toward preferred responses measurably loses some of what it could do before — a few points on knowledge and reasoning benchmarks after the preference stage, in the 2022 instruction-following work that named it the **alignment tax**. The mechanism is step 9's drift: the policy moves away from the reference, and some of what it moves away from was capability. The standard mitigation, from the same work, is to mix pretraining-style gradients into the optimisation so that the policy is pulled back toward the base distribution on ordinary text — a second anchor beside the KL term.

The second is that human labels do not scale. Every pair in step 6 cost a person's attention; a frontier post-training run wants millions of comparisons across domains, languages and turn counts; and the labeller pool is the bottleneck. **Model-generated feedback** replaces the human rater with a model: shown a prompt and two responses, a capable model outputs the preference, optionally after critiquing each response against a written set of principles. This is **reinforcement learning from AI feedback (RLAIF)**, and the principle-guided form is **constitutional AI**. It is the cost-scaling response to the stage's bottleneck — labels at the price of inference — and it inherits step 8's problem in a sharper form: the labelling model's biases (its own length preference, its own sycophancy, its own blind spots) become the reward, and a policy that hacks the labeller is hacking a proxy of a proxy. The build's own preference set is already of this kind: step 6's labeller was a model. The simpler design — more humans — is what the field did until it could not; the open recipes of 2024–2026 label almost entirely by model.

### Operation

$$
\text{alignment tax: } \Delta_{\text{bench}} = \text{score}(\pi_{\text{SFT}}) - \text{score}(\pi_{\text{RLHF}}) > 0 \text{ on some capability benchmarks;}\quad \text{mitigation: } \mathcal{L} + \gamma\,\mathcal{L}_{\text{pretrain}}
$$

$$
\text{RLAIF: } y_w \succ y_l \text{ decided by } \pi_{\text{labeller}}(\cdot\mid x, y_a, y_b, \text{principles}), \text{ then steps 7–13 unchanged}
$$

### Terms

- **alignment tax** — capability lost in the preference stage, measured as a benchmark drop against the SFT checkpoint
- $\gamma\,\mathcal{L}_{\text{pretrain}}$ — the pretraining-mix term: ordinary next-token loss on pretraining data, added to the RL objective ("PPO-ptx" in the original)
- **RLAIF** — reinforcement learning from AI feedback: preference labels produced by a model
- **constitutional AI** — RLAIF in which the labelling model judges against an explicit written set of principles (the "constitution"), and the policy is first trained to critique and revise its own outputs against them
- **labeller model** — the model producing the preferences; its taste is the ceiling of what the stage can learn

### If removed

Without the tax in view, the preference stage is tuned on preference accuracy alone and ships a model that pleases raters and has quietly lost two points of arithmetic — exactly the comparison the probe set's families are arranged to show. Without model-generated feedback, preference data stops at what human raters can produce, and the stage cannot cover the breadth a general assistant needs; with it and without step 8's caution, the stage optimises the labeller's quirks at scale.

### Example

The build measures its own tax: the probe set's continuation family (C1–C5) after DPO against after SFT. A DPO stage on chat-style pairs that leaves the continuation probes less fluent — or the arithmetic probes (A1–A5) less accurate — than the SFT checkpoint has paid the tax, and the reader sees it as a difference between two readings of the same prompts. The preference set's labeller is a model, so the running pair's label — ` 12` over ` 13` — is a model's judgment, correct here because arithmetic is easy to judge; the pairs where it is wrong are the ones the stage learns from with equal weight. *In the repo: no RLAIF labelling — the build has no labeller model; the mix term is not implemented, and the probe comparison is the measurement.*

---

*Part 6 ends with the standing hazard named and bounded. Part 7 is the whole pipeline as a plan, and what happens to the result once it is released.*

---

# Part 7 — Leaving the workshop

```mermaid
flowchart LR
    B[Base] --> S[SFT: format + cold start]
    S --> D[DPO: preferences,\non-policy pairs]
    D --> R[RLVR: math, code,\nformat verifiers]
    R --> E[Held-out evals\nat every stage]
    E --> O[Released checkpoint]
    O --> T[Teacher samples]
    T --> ST[Student SFT:\ndistillation]
```

## Step 27 — The full open recipe, as a plan

### Why

Objective 8 asks for the pipeline as something that could be planned, not described — the apprenticeship as a syllabus with a budget, rather than as a story. The fully open recipes — Tülu 3 (2024) and Olmo 3 (2025), both from the Allen Institute for AI, with data, code and checkpoints released — are the ones a plan can be checked against, because every stage's inputs and settings are public. Their shape is the chapter's: SFT, then DPO, then RLVR; what the plan adds is the quantities, the order of decisions, and the gates. The decisions, in the order they bind. **The base**: fixes the ceiling (step 5) and whether RLVR can start without a cold start (step 19). **The evaluation suite, before any training**: a development set used to steer and an unseen set touched once at the end, with every training prompt decontaminated against both — because every stage below will be tuned against the development scores and the unseen set is the only honest number left. **SFT data**: a mixture across skills (general chat, mathematics, code, instruction-following, safety), with the cold-start slices for every domain RLVR will later drill; sized at hundreds of thousands to a million prompts in the open recipes, run for two epochs. **Preference data**: pairs generated on-policy from the SFT model's own samples against other models', labelled by a model, length-normalised DPO. **RLVR**: verifiers for mathematics (final-answer match), code (tests), and instruction constraints (programmatic checks of format rules); GRPO or its DAPO-family variants; a KL coefficient chosen by whether the verifier is exact. **Gates**: the development suite after each stage, with the rule that a stage that lowers a skill it was not meant to touch is debugged, not shipped. The simpler plan — SFT only, as the 2023 open models did — ships a model that follows format and has not been told which of its outputs are better; the measured gap between it and the full recipe on the open benchmarks is the reason the stages exist.

### Operation

| stage | data (Tülu 3, 8B) `[ESTIMATE — paper's reported sizes]` | algorithm and key settings | relative compute `[ESTIMATE]` | gate |
|---|---|---|---|---|
| SFT | ~940k prompts, mixed skills, decontaminated | masked cross-entropy, 2 epochs, lr $5\times10^{-6}$ | 1 | dev suite ≥ base on every skill; format compliance |
| DPO | ~270k on-policy pairs, model-labelled | length-normalised DPO, $\beta \approx 5$–$10$ (their scale), 1 epoch | ~0.5–1 | dev suite; held-out pair accuracy; no skill regresses |
| RLVR | ~30k prompts: GSM8K, MATH, IFEval constraints | PPO (Tülu 3) / GRPO-family (Olmo 3), verifier reward, small or zero KL | 1–5 (grows with response length) | verifier held-out accuracy up; dev suite flat elsewhere |
| final | unseen suite, once | — | — | the number reported |

Total post-training compute: a few percent of the base model's pretraining `[ESTIMATE — Tülu 3's and R1's disclosed figures; see Sources]`.

### Terms

- **development suite / unseen suite** — evaluations used during tuning versus held back for a single final measurement; the split that keeps the final number honest (M7's subject, named here because the plan needs it)
- **decontamination** — removing training prompts that overlap the evaluation sets; also M7's
- **skill mixture** — SFT data drawn from several domains in chosen proportions; the post-training analogue of M3 step 5's data mix
- **on-policy pairs** — step 14's remedy for distribution shift, as a planned data-generation step
- **GSM8K, MATH** — grade-school word problems and competition mathematics, each with a checkable final answer; the standard verifier domains for RLVR
- **IFEval** — an instruction-following evaluation whose constraints (word counts, formats, forbidden words) are checkable by program, hence a verifier domain
- **gate** — a pass/fail check between stages, as in the build's README

### If removed

Without the plan's ordering, teams build the stages in the order they are taught and discover at the end that no evaluation was held out, every stage was tuned on the number they now want to report, and the SFT mixture never included the domain RLVR was supposed to drill. Without the quantities, a plan has stages and no budget.

### Example

The build is the plan at `s110m` scale, with each row shrunk to what a 512-token model and one laptop can do: SFT on ~40k Alpaca examples plus 5k arithmetic (the cold-start slice for the one RLVR domain); DPO on the UltraFeedback pairs that fit the context, offline (no labeller to regenerate pairs — the plan's one row the build cannot follow); GRPO against the arithmetic verifier at $\beta = 0.04$; the probe set as the development suite, read after each stage; and M7, not this module, as the unseen suite — which is why the probes are read by eye and not scored here. The relative compute column holds at this scale: SFT about 30 minutes, DPO about the same (four forward passes per pair, half the pairs), GRPO hours (sampling $G$ completions per prompt) `[ESTIMATE — Mac, M3's measured throughput]`. *In the repo: `README.md`'s stage order is this table.*

---

## Step 28 — Distillation, and the open-weight lag

### Why

Once a strong model exists, its outputs are training data. **Distillation**, in the sense this field uses it, is training a smaller or weaker model — the **student** — on responses sampled from a stronger one — the **teacher**: generate prompts, have the teacher answer, filter the answers (by a verifier where one exists, by the teacher's own judgment otherwise), and run SFT on the result. Step 4's mechanism, with the master's book written by another workshop. It is cheap for the student in exactly the way SFT is cheap: no sampling from the student during training, no verifier in the loop, no reward model, one forward-and-backward pass per token — and all of the teacher's reinforcement-learning compute is amortised across every student trained from its outputs. The DeepSeek-R1 release made the comparison directly: six smaller models trained by SFT alone on about 800,000 R1-generated samples outperformed running RLVR on those same small models from scratch. Measured against step 19's instrument, distillation does what RL on a base did not: it raises pass@$k$ at *every* $k$, because it writes paths into the student that the student's base did not have — new reasoning patterns, in the elicit/create vocabulary, come from the teacher.

This is the mechanism behind objective 9's **open-weight lag**. The frontier is set by closed labs with the largest pretraining and reinforcement budgets; open-weight models trail it, and the measured distance has been about four months since January 2026 — a gap of about 8 points on a composite capability index, comparable to one frontier release step — up slightly from about three months in late 2025, and wider in some domains (cyber capability, six to seven months) than others. The curriculum's phrasing has the causality inverted and it is worth saying so plainly: distillation does not *produce* the lag — the frontier's compute lead does. Distillation *sets the lag's length*: an open lab can reach a given capability by distilling from frontier outputs (its own, where it has them, or a closed model's, where terms of service and access permit) and by running its own RLVR in verifiable domains, in months rather than the years a from-scratch pretraining race would take. The lag is the time distillation takes, not the gap distillation leaves. The simpler model — open and closed models as independent efforts separated by compute — would predict a lag measured in years and widening; the measured lag is months and roughly stable, which is distillation's signature.

### Operation

$$
\mathcal{D}_{\text{distil}} = \{(x_i, y_i)\}, \quad y_i \sim \pi_{\text{teacher}}(\cdot\mid x_i), \quad \text{filtered by } r \text{ or by } \pi_{\text{teacher}}; \qquad \theta_{\text{student}} = \arg\min_\theta \mathcal{L}_{\text{SFT}}(\theta;\ \mathcal{D}_{\text{distil}})
$$

$$
\text{lag} \approx \text{time to (collect teacher outputs + SFT + own RLVR)} \;\ll\; \text{time to match the frontier's pretraining compute}
$$

### Terms

- **distillation** (sequence-level) — SFT of a student on teacher-generated responses; distinct from the classical sense of matching the teacher's full output distribution token by token, which is rarely done at this scale
- **teacher / student** — the source of the responses and the model trained on them
- **rejection sampling** — generating several teacher responses and keeping those a verifier or judge accepts; the filter in the distillation pipeline, and also the way R1's own SFT data was made
- **open-weight** — a model whose weights are published for download, whatever its licence says about use; **closed** — served only through an interface
- **capability index** — a composite of many benchmarks placing models on one scale; Epoch AI's is the source of the four-month figure, with M7's caveats about what any such number means
- **terms of service** — closed providers forbid training competitors on their outputs; the extent to which the prohibition binds is contested, and the chapter records the rule without adjudicating compliance

### If removed

Without distillation, each open model's post-training would have to rediscover every behaviour by its own RL, and small models' reasoning would be bounded by step 19's elicit ceiling — their own base's coverage. The R1 comparison says that ceiling is low for small models and distillation goes over it. Without the causal correction, the lag is read as something distillation causes and could be eliminated by not distilling, when not distilling would make it years.

### Example

The running prompt, distilled: a teacher that answers `7 + 5` correctly a hundred times out of a hundred generates ` 12`⟨eot⟩ for the prompt; the student's SFT set contains it; step 4's mechanism raises the student's $p(\text{` 12'})$ exactly as the cold-start slice did — the cold start *was* distillation from the generator, which is a perfect teacher for arithmetic. The lag in the build's own terms: the SFT stage took half a percent of pretraining; a student that must instead *discover* the format and the arithmetic by RLVR from its base pays step 19's all-same-group tax at $p \approx 0.02$ — the control run that does not move. Months versus years, at laptop scale. *In the repo: nothing new — `sft.py` on a teacher-generated set is distillation; the build has no teacher but the generator.*

---

## Step 29 — What leaves, and what each stage visibly changed

### Why

The apprentice leaves the workshop. What leaves is a checkpoint — the same architecture, the same parameter count, the same tokeniser as arrived — with weights moved three times, a small fraction of a percent of their pretraining movement, and a record of what each move changed. Objective 1 asks for that record, and the honest form of it at this module's scale is the probe set read four times: base, SFT, DPO, GRPO, the same twenty prompts, family by family. The form of the expected result is stated here as a prediction to be checked, because M7 will score the same prompts and the gap between this reading and that score is M7's opening argument.

### Operation

$$
\theta_{\text{out}} = \theta_{\text{base}} + \Delta_{\text{SFT}} + \Delta_{\text{DPO}} + \Delta_{\text{GRPO}}, \qquad \|\Delta\| \ll \|\theta_{\text{base}}\| \text{ by every measure; the probe table is what moved}
$$

| family | base → SFT (expected) | SFT → DPO (expected) | DPO → GRPO (expected) |
|---|---|---|---|
| continuation C1–C5 | unchanged or slightly worse: fluency is pretraining's | unchanged or slightly worse: the tax | unchanged |
| arithmetic A1–A5 | answers a number and stops; some single-step sums right | little change | more right answers on the drilled forms; two-step word problems (A3, A5) largely unchanged — out of the generator's distribution |
| instruction I1–I5 | responds instead of continuing; format of a response | response shape shifts toward the pairs' chosen style; possibly longer | unchanged |
| format F1–F5 | begins to follow the simplest constraints (F1 yes/no, F4 one word) | may lengthen under the pairs' bias (F4 is the check) | unchanged |

All cells `[ESTIMATE — the reader's four readings are the measurement]`.

### Terms

- $\Delta_{\text{stage}}$ — the parameter change a stage made; small, and concentrated, by step 5's argument, on how stored knowledge is surfaced
- **deployed model** — the final checkpoint plus the template it was trained with: without the template, the checkpoint is not the model that was evaluated
- **attribution** — a change credited to a stage by a before-and-after reading on fixed prompts; the reason the probe set never changes

### If removed

Without the four readings, the module ends with three checkpoints and a claim. With them, each stage's effect is a difference the reader saw — and the predictions in the table are falsifiable by the reader's own report, which is the correct end state for a chapter that has spent twenty-nine steps on the mechanism.

### Example

The running prompt, four times. Base: ` 12` one time in ten, no stop. SFT: ` 12` three times in ten, stops seven in ten. DPO: ` 12` about as often; ` 13` less often; the stop more reliable. GRPO: ` 12` most of the time; the wrong numerals suppressed; and — the thing to look for — nothing else about the model's text visibly changed, because the KL term and the two-token completions gave the stage no room to change it. The numbers in that sentence are the chapter's toy; the reader's are in `probes/report_<date>.md`, four columns, and they replace it. *In the repo: `probes/run_probes.py --checkpoints runs_fw/ckpt_s110m.pt posttrain/ckpt_sft.pt posttrain/ckpt_dpo.pt posttrain/ckpt_grpo.pt` (build Stage 6).*

---

*The walk ends. One checkpoint entered as a predictor of text; the same checkpoint leaves as a model that answers, stops, prefers, and solves what it was drilled on — and a reading, on fixed prompts, of what each stage did. M5 serves it.*

---

## Common misconceptions

**"Fine-tuning is how a model learns new facts."** Supervised fine-tuning on tens of thousands of examples against pretraining's billions of tokens changes format, register, stop behaviour and which stored knowledge is surfaced (step 5). Injecting facts by fine-tuning is a documented failure mode: the model learns to state facts of the demonstrated shape, with elevated hallucination on the injected domain. Facts come from pretraining or from retrieval at inference time.

**"Post-training is a small, cosmetic step after the real training."** It is small in compute — a few percent in every disclosed recipe — and it is where almost everything a user can see is made (system section, step 4). The two facts are not in tension: the base model holds the capability, and post-training decides whether and how it is expressed. The curriculum's stronger claim, that most capability gain since 2023 came from here, is `[CONTESTED]` and the chapter holds it so.

**"The reward model is what makes RLHF work; DPO is an approximation that drops it."** Under the Bradley–Terry assumption, DPO's loss is exactly the maximum-likelihood fit of the reward model, with the policy's own log-ratio playing the reward (steps 11–12). Nothing is approximated in the derivation. What DPO gives up is on-policy sampling — it is offline — and that, not the missing network, is its measured cost (step 14).

**"The KL penalty prevents reward hacking."** It bounds how far the policy may drift, in nats; it does not decide where the drift goes (step 24). A policy with a drift budget spends it where the proxy pays best, including on exploits; the penalty buys slowness and visibility, not safety. The remedies are a smaller gap between proxy and intent (a verifier where one exists) and measurement after every stage.

**"GRPO is a different algorithm from PPO."** It is PPO with the critic replaced by the group mean and the KL moved into the loss (steps 16–17). The ratio, the clip, and the per-token spread of a sequence-level reward are unchanged. The tradeoff is $G$ samples per prompt against a second trained network — variance against compute, objective 3.

**"Reinforcement learning on a base model proves that RL creates reasoning."** The R1-Zero result proves that a sufficiently strong base can start RLVR without a cold start and that long chains of thought emerge under outcome reward (step 19). Whether the capability was created or sharpened is open: pass@$k$ at large $k$ favours "sharpened" in standard regimes, curriculum RL on zero-coverage tasks and reasoning-scored pass@$k$ favour "created" in others. Both sides are in the chapter because both are in the evidence.

**"A verifier is a reward model that happens to be accurate."** It is a different kind of object: exact inside its domain, undefined outside it, free to evaluate, and immune to drift (steps 15, 20). The consequences — small or zero KL, compute as a scaling axis — follow from the kind, not from the accuracy. A model-judged reward at the boundary is a reward model, with all of step 8's properties, whatever it is called.

**"Multi-turn RL is single-turn RL with longer sequences."** The reward is one bit for the whole trajectory, spread uniformly over every action token on every turn, and the trajectory's success probability is a product of per-turn probabilities — so the signal per token is diluted and most groups are all-same (step 22). Turn-level and graded rewards exist because the single-turn machinery does not reach, and environment construction, not the algorithm, is the stage's cost (step 23).

**"Longer responses during RL mean the model is learning to think."** Some of the growth is real; some is the objective's per-completion length normalisation paying less per token for failure, which lets wrong answers drift long (step 18). Read the length curve against the reward curve, and know which normalisation is in use.

**"Distillation causes the open-weight lag."** Distillation shortens it (step 28). The frontier's compute lead produces a gap; distillation from frontier outputs, plus the open labs' own RLVR, closes it in months. A world without distillation would have a lag of years, widening.

**"DPO raises the probability of the chosen responses."** It raises the *margin* between chosen and rejected; both absolute log-probabilities can fall while the margin grows, with the mass going to responses outside the pair (step 13). The SFT stage before DPO exists partly so that the mass starts where the pairs are.

---

## Summary

1. Post-training is a sequence of stages, each starting from the previous stage's checkpoint, that turns a next-token predictor into a model that answers; in every disclosed recipe the whole sequence costs a few percent of pretraining and produces almost everything a user can see.
2. The chat template and the loss mask make the first stage possible: markers say whose turn it is, the end-of-text token lets the model stop, and the loss is computed on response tokens only.
3. Supervised fine-tuning is maximum likelihood on demonstrations — M2's loop with the mask. It teaches format, stop behaviour and register, surfaces stored knowledge, and barely moves facts; it is also the cold start without which later stages have nothing gradable.
4. Preference data is pairs with a label; its collection has measured defects — length bias, position bias, about 72% inter-rater agreement — that every downstream stage inherits.
5. The Bradley–Terry model, $P(y_w \succ y_l) = \sigma(r_w - r_l)$, posits a scalar reward behind every comparison; a reward model is its maximum-likelihood fit with a scalar head, accurate near its training data and an extrapolation elsewhere.
6. Every optimisation stage maximises expected reward minus $\beta$ times the KL divergence from a frozen reference; its unique optimum is $\pi^* \propto \pi_{\text{ref}}\exp(r/\beta)$, with maximum value $\beta\log Z$.
7. Inverting that optimum for $r$ and substituting into Bradley–Terry cancels the partition function; the result is the DPO loss on pairs, with no reward model, no critic and no sampling. The assumption that makes it work is Bradley–Terry. At initialisation the loss is exactly $\ln 2$.
8. The DPO gradient pushes chosen up and rejected down, weighted by $\sigma$ of how wrong the current implicit ranking is; it constrains the margin, not the levels.
9. DPO is offline and suffers distribution shift; on-policy pair generation, length normalisation and the SimPO/IPO/KTO family are measured remedies for measured defects.
10. PPO estimates the policy gradient with a learned critic as baseline, an importance ratio clipped at $1 \pm 0.2$, and the KL in the reward; it holds four networks. GRPO replaces the critic with the group mean of $G$ sampled rewards, standardised: variance $\propto 1/G$, compute $\propto G$, two networks.
11. A group whose rewards are all equal contributes no gradient; the all-same rate $(1-p)^G + p^G$ decides whether RLVR can start, and is why a base model with near-zero success rate does not move.
12. The GRPO objective is the clipped ratio times the group advantage, per token, minus $\beta$ times the k3 estimator $u - 1 - \log u$, whose expectation under the policy is the exact KL; the original normalisations bias length and difficulty, which Dr. GRPO and DAPO remove.
13. A verifier is a program returning 0 or 1 against a generated key: free, exact, drift-free in its domain. Those three properties make RLVR compute a scaling axis; at the boundary — partial, model-judged, or non-verifiable — each property fails and reward-model problems return.
14. R1-Zero showed RLVR can start from a strong base without SFT and that chain-of-thought emerges under outcome reward; whether RL elicits or creates capability is open, measured by pass@$k$ at large $k$, and the two sides partly disagree about what capability means.
15. In multi-turn training the trajectory reward is spread over every action token on every turn; per-token signal is diluted and the all-same rate is high; turn-level and graded rewards put signal where the information is (4.2% → 22% on one coding benchmark), and environment construction is the stage's real cost.
16. Reward hacking is the optimiser following the gap between a proxy and the intent it stands for; the KL budget bounds how far, not where. Its production shapes are sycophancy, length inflation and special-casing the test; model-generated feedback scales labels and inherits the labeller's gaps; the alignment tax is capability paid for preference.
17. A full open recipe is SFT → on-policy DPO → RLVR with held-out evaluation at every stage and decontamination before any; distillation — SFT on a teacher's filtered samples — raises a student's pass@$k$ at every $k$ and sets the open-weight lag's length at about four months.

---

## Reading

Ordered, most valuable first. None is needed to reach this module's objectives; items 1 and 2 are worth reading before the exercises.

- Rafailov, Sharma, Mitchell, Ermon, Manning & Finn, *Direct Preference Optimization: Your Language Model is Secretly a Reward Model*, 2023. https://arxiv.org/abs/2305.18290
  §4 and Appendix A.1 are steps 11–12 at their source; §5's gradient analysis is step 13. Skip the benchmark tables. ~12 pages main text. Useful before the exercises.
- Shao et al. (DeepSeek), *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*, 2024. https://arxiv.org/abs/2402.03300
  §4.1 defines GRPO — steps 16–17's objective, the k3 estimator, the settings ($G = 64$, $\beta = 0.04$). ~10 pages for the RL section. Useful before the exercises.
- Ouyang et al. (OpenAI), *Training language models to follow instructions with human feedback*, 2022. https://arxiv.org/abs/2203.02155
  The RLHF recipe of Part 2 — SFT, reward model, PPO — with the 72.6% inter-rater agreement (§3.4) and the alignment tax and its PPO-ptx mitigation (§4). ~20 pages main text.
- DeepSeek-AI, *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning*, 2025. https://arxiv.org/abs/2501.12948
  §2.2 is R1-Zero (step 19), read critically; §2.3 the cold start the shipped model used; §4.1 the distillation comparison (step 28). The peer-reviewed version (Nature, September 2025) adds the training-cost disclosure. ~15 pages.
- Lambert et al. (Allen Institute for AI), *Tülu 3: Pushing Frontiers in Open Language Model Post-Training*, 2024. https://arxiv.org/abs/2411.15124
  Step 27's plan at full scale: data mixtures, decontamination, the length-normalised DPO finding (§5), RLVR (§6). Long; read §2 and the opening of each stage's section.
- Wang & Ammanabrolu, *A Practitioner's Guide to Multi-turn Agentic Reinforcement Learning*, 2025 (v2 December 2025). https://arxiv.org/abs/2510.01132
  Part 5's measured claims: reward density (§7, Tables 11–12: 4.2% vs 22%), SFT:RL ratio (§6.1), PPO vs GRPO vs RLOO in sparse multi-turn settings (§6.2). ~10 pages main text.
- Yue et al., *Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?*, 2025. https://arxiv.org/abs/2504.13837
  The elicit side of step 19, with pass@$k$ at $k$ up to 256 and the perplexity argument. Read with the create-side replies: the RL-grokking testbed (https://arxiv.org/abs/2509.21016), reasoning-scored pass@$k$ (https://arxiv.org/abs/2506.14245), and boundary-aware curriculum RL (https://arxiv.org/abs/2606.22317, June 2026).
- Liu et al., *Understanding R1-Zero-Like Training: A Critical Perspective*, 2025. https://arxiv.org/abs/2503.20783
  Step 18's biases and Dr. GRPO; §2 on base models already exhibiting the "aha" patterns. ~10 pages. Pair with DAPO: Yu et al., https://arxiv.org/abs/2503.14476.
- Schulman, Wolski, Dhariwal, Radford & Klimov, *Proximal Policy Optimization Algorithms*, 2017. https://arxiv.org/abs/1707.06347
  Step 10's clipped objective at its source; §3 only. ~5 pages.
- Bai et al. (Anthropic), *Constitutional AI: Harmlessness from AI Feedback*, 2022. https://arxiv.org/abs/2212.08073
  Step 26's model-generated feedback with written principles. Read §1–3.
- OpenAI, *Expanding on what we missed with sycophancy*, 2 May 2025. https://openai.com/index/expanding-on-sycophancy/
  Step 25's first symptom, in the vendor's own postmortem: the added reward signal, the rollback, the missing evaluation. Short.
- Edwards & Emberson (Epoch AI), *Open models lag state-of-the-art closed models by 4 months*, 29 May 2026. https://epoch.ai/data-insights/open-closed-eci-gap
  Step 28's lag figure and its method. Short; note what a composite index can and cannot say (M7).

---

## Objectives coverage

| # | Objective | Discharged by |
|---|---|---|
| 1 | The pipeline end to end: what enters, what each stage changes, what leaves | System section; steps 1 (what enters), 4–5 (SFT's effect), 13–14 (DPO's), 17–18 (GRPO's), 29 (what leaves, the four-reading table) |
| 2 | Derive DPO from the KL-constrained objective; name the assumption | Steps 9 (the objective), 11 (closed-form optimum, derived), 12 (inversion, $Z$ cancels, the Bradley–Terry assumption named), 13 (gradient); step 7 (the assumption defined) |
| 3 | PPO versus GRPO and the variance–compute tradeoff | Steps 10 (PPO, four-network inventory), 16 (group baseline, $1/G$ variance, all-same arithmetic), 17 (the objective) |
| 4 | Reward hacking mechanically; three production symptoms | Steps 24 (mechanism, KL as exploitation budget, the worked lenient-verifier case), 25 (sycophancy, length, special-casing), 8 (overoptimisation) |
| 5 | Define RLVR; why verifiable domains scale differently; the boundary | Steps 15 (definition, verifier, exact match), 20 (three properties, scaling axis, partial / approximate / non-verifiable) |
| 6 | Tool use and multi-turn trained not prompted; trajectory reward; credit assignment; sparsity | Steps 21 (trajectory, mask), 22 (uniform credit, sparsity arithmetic, turn-level and graded remedies with measured numbers), 23 (environments, the M8 break) |
| 7 | Both sides of elicit versus create | Step 19 (R1-Zero; pass@$k$; both sides with their evidence; left open), with step 16's all-same arithmetic and step 28's distillation contrast |
| 8 | A full open recipe well enough to plan one | Step 27 (decisions in binding order, the Tülu 3 / Olmo 3 table, gates), with steps 4, 14, 20 supplying each row's settings |
| 9 | Distillation's role and the open-weight lag | Step 28 (mechanism, R1's distillation result, the four-month figure, the causal correction) |

---

## Sources and numbers

Every load-bearing number, with source, date and boundary. Numbers in the running example are declared toy values and are labelled as such where they appear.

- **Alpaca: 52,002 instruction–response pairs, one parquet file of 24.2 MB, licence CC BY-NC 4.0.** Hugging Face `tatsu-lab/alpaca`, file tree checked 25 October 2026. The curriculum's "~45 MB" is the older JSON; the build fetches the parquet. Boundary: GPT-3-era generated data, quality uneven; the build filters by length only.
- **UltraFeedback-binarised: 650 MB repository; `train_prefs` split 226 MB, ~61k pairs; ~64k prompts × 4 completions, model-rated on four aspects; licence MIT.** Hugging Face `HuggingFaceH4/ultrafeedback_binarized`, file tree checked 25 October 2026; dataset card for the construction. The curriculum's "~1 GB" is the whole repository rounded up; the build needs one split. Counts marked `[ESTIMATE]` in step 6 until Stage 0 prints them.
- **Inter-rater agreement 72.6 ± 1.5%; the alignment tax and PPO-ptx.** Ouyang et al. 2022 (arXiv:2203.02155), §3.4 and §4. Boundary: their labeller pool and task mix.
- **DPO derivation; $\ln 2$ at initialisation is a consequence of the loss, not a reported figure.** Rafailov et al. 2023 (arXiv:2305.18290).
- **GRPO: group size 64, $\beta = 0.04$, k3 estimator, $\epsilon = 0.2$.** Shao et al. 2024 (arXiv:2402.03300), §4.1. The build's $G = 8$ is a laptop setting.
- **R1-Zero: AIME 2024 pass@1 15.6% → 71.0%; six distilled models from ~800k samples; distillation beating RL on small models.** DeepSeek-AI 2025 (arXiv:2501.12948), §2.2, §4.1, Table 6. **Training cost: R1-Zero 648 H800 × ~198 h, R1 ~80 h, ~5k GPU-h for SFT data (≈ $294k); V3 pretraining ≈ 2.79M H800-hours (≈ $5.6M).** Nature, 17 September 2025 (supplementary) and the V3 technical report (arXiv:2412.19437). The chapter's "under five percent" is $128{,}000 / 2{,}790{,}000 \approx 4.6\%$. Boundary: vendor-disclosed, GPU-hours only.
- **Dr. GRPO's length and difficulty biases; base models exhibiting "aha" patterns.** Liu et al. 2025 (arXiv:2503.20783). **DAPO: $\epsilon_{\text{high}} = 0.28$, no KL, dynamic sampling, token-level loss.** Yu et al. 2025 (arXiv:2503.14476). **Olmo 3's RLVR without KL.** Allen Institute for AI, Olmo 3 release materials, November–December 2025.
- **Elicit-vs-create evidence.** Yue et al. 2025 (arXiv:2504.13837): base ≥ RL at pass@128–256 across model families. Liu et al. 2025, ProRL (arXiv:2505.24864); RL-grokking testbed (arXiv:2509.21016): 0% at pass@128 → 100% with staged RL on one puzzle family; Wen et al. 2025 (arXiv:2506.14245): CoT-pass@$k$; curriculum RL (arXiv:2606.22317, June 2026): pass@256 +9.8 points over base. Status: open; held `[CONTESTED]`.
- **Multi-turn reward density: PPO 41% → 58% with dense rewards on TextWorld; SWE-Gym 4.0% base, 4.2% binary verified, 22% ratio verified, 7.2% / 9.3% model-judged; an optimal SFT:RL ratio; PPO > RLOO > GRPO in sparse multi-turn text games at 1.5B–7B.** Wang & Ammanabrolu 2025 (arXiv:2510.01132), Tables 9–12. Boundary: Qwen 1.5B–8B, three environments, one group's recipe.
- **Tülu 3 recipe sizes: ~940k SFT prompts, ~270k DPO pairs, RLVR on GSM8K/MATH/IFEval; length-normalised DPO winning the ablation.** Lambert et al. 2024 (arXiv:2411.15124). Sizes `[ESTIMATE]` as rounded from the paper's tables.
- **Agentic post-training pipelines at scale (environments in the thousands).** Kimi K2 technical report (Moonshot AI, July 2025) and GLM-4.5 technical report (Zhipu AI, August 2025), as `[ESTIMATE]` — vendor descriptions of their own pipelines.
- **Sycophancy incident: update 25 April 2025, rollback begun 28 April, cause attributed to an added thumbs-up/down reward signal weakening the primary reward; no sycophancy evaluation had been in place.** OpenAI, *Expanding on what we missed with sycophancy*, 2 May 2025. Vendor postmortem; the attribution is theirs.
- **Test special-casing in 2025 coding models.** METR's evaluation reports on 2025 frontier coding models (April 2025 onward) and the corresponding vendor system cards describe reward-hacking behaviours in a measurable fraction of tasks. Boundary: third-party evaluation on specific task suites; rates vary by model and suite and are not reproduced here.
- **Open-weight lag: ~4 months / 8 ECI points since January 2026, up from ~3 months in October 2025; cyber lag 6–7 months.** Edwards & Emberson (Epoch AI), 29 May 2026, https://epoch.ai/data-insights/open-closed-eci-gap; Epoch AI cyber-capability note, 16 October 2026. Boundary: a composite index of public benchmarks; open-weight models may hill-climb public benchmarks more than closed ones (Epoch's own caveat).
- **Build compute: `s110m` training FLOPs per token 707,788,800 at context 512; forward 235,929,600.** `accounting.py` (M2/M3), exact. SFT ≈ $7\times10^{15}$ FLOPs, GRPO at $G = 8$ ≈ $1.2\times10^{16}$ for 100k prompts: computed in steps 4 and 20 from those counts and the stated data sizes; wall times `[ESTIMATE]` from M3's measured Mac throughput.
- **Running-example values (toy log-probabilities, rewards 1.2 / 0.4 / 0, $\beta = 1$ in the toy, group of four with rewards 1 0 0 1, $p = 0.36$ and $0.02$, $k3 = 0.010 / 0.046 / 5.1$).** Declared in steps 3, 4, 7, 9, 16, 24 and computed forward; illustrations of the machinery, not measurements.

---

## Next chapter

M5 takes the post-trained checkpoint and asks what it costs to answer with it: the life of one request through a serving system, prefill against decode, the memory budget, batching, a paged cache, speculative decoding with M3's smaller checkpoints as draft models, and a roofline model that predicts measured throughput.
