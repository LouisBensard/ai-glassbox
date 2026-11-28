# M6 — Reasoning and Test-Time Compute

*Everything You Need to Know About AI in 2026 · Chapter 6 of 18*

Up to this chapter, a model's capability was settled when training ended. Fixed weights asked a fixed question give answers drawn from one fixed distribution, and the only way to get better answers was a better model. This chapter is about the second scaling axis: computation spent **at inference time, per request**, after the weights are frozen. There are three ways to spend it. The model can write more tokens before it answers, several answers can be drawn and one chosen, and answers can be checked by something outside the model. The chapter follows one held-out arithmetic problem as compute is added along each of the three, pricing at every step what the extra compute costs and what it buys. It ends with the questions that decide whether to pay. Where do the gains flatten? What does one solved task cost? When does a small model sampled many times beat a large one sampled once? What does a reasoning budget do to latency? Does the written reasoning reflect what the model actually computed?

**Why this matters.** The frontier models on sale in late 2026 expose a dial for how much they compute per request, as effort levels or thinking budgets; OpenAI's and Anthropic's application programming interfaces (APIs) both do. The same model at two settings can differ by double-digit points on a benchmark and by two orders of magnitude in price per task. OpenAI's o3 preview on the ARC-AGI-1 puzzles (the Abstraction and Reasoning Corpus) scored 75.7% at \$26 per task and 87.5% at \$4,560. A capability number without its inference budget therefore describes nothing in particular, and a cost model without tokens per task is wrong by whatever factor the setting multiplies output length. The practical question this chapter answers is when buying more inference is cheaper than buying a bigger model, and when it buys nothing at all.

**What you will be able to do**

1. State the three ways of spending more compute at inference time and what each costs and buys.
2. Distinguish prompted chain-of-thought, reinforcement-trained long reasoning, and external search or verification — mechanically, not by vibe.
3. Explain why the verifier is the binding constraint, and characterise which domains have cheap verifiers.
4. Sketch the test-time-compute scaling curve, state its empirical shape, and name where it flattens. `[CONTESTED]`
5. Compute cost per solved task for "bigger model, one sample" versus "smaller model, many samples plus verifier."
6. Explain why reasoning budgets make latency and cost non-deterministic at the serving layer.

**Prerequisites.**
- M2: the forward pass and the residual stream (§2–3), the sampler (§6), and floating-point operations (FLOPs) per token in closed form (§2.6).
- M3: compute accounting, and inference-aware overtraining.
- M4: supervised fine-tuning with a loss mask, verifiable rewards, group relative policy optimisation (GRPO), and pass@$k$ (steps 15–19).
- M5: prefill and decode, the overhead-bound pass, the paged cache with `fork`, and cost per million tokens.

Each is refreshed where it is first used.

**Scope boundary.**
- How reinforcement learning on verifiable rewards trains a policy is M4's. This chapter refreshes it and uses the result.
- Judging answers with a large model as a grader, its biases, and confidence intervals on benchmark scores belong to M7. This chapter's learned verifier is a small trained scorer, and its estimates carry no intervals.
- Tool loops and multi-step agents are M8's.
- Chain-of-thought monitoring as a safety control is M9's. This chapter states the faithfulness evidence that M9 builds on.
- Batching, paging and prefix caching are M5's, refreshed where they matter.
- What reasoning-heavy usage does to a provider's margins is M12's.

---

## The short version

```mermaid
flowchart LR
    Q[Problem arrives] --> D1{Dial 1:<br/>write working<br/>before answering?}
    D1 --> D2[Dial 2:<br/>several independent<br/>attempts]
    D2 --> D3{Dial 3:<br/>choose one}
    D3 -->|answer key| A[One answer]
    D3 -->|learned marker| A
    D3 -->|majority vote| A
    A --> B[Bill: tokens × price<br/>Clock: passes × time per pass]
```

A language model answers by writing tokens one at a time, and each token costs one fixed-size pass through the network. Until now that was the whole story: the model's size decided how good its answers were. But answers are drawn, not computed. The same model asked the same question several times gives different answers, and some of them can be right even when its most likely answer is wrong. That opens three ways to spend more computation on one request without changing the model.

The first is to let it write its working before the answer. Every token it writes is read back by every later pass, so intermediate results become inputs, and a problem too long to solve in one pass can be solved in several. This costs more tokens and, because tokens come out one after another, more time. It only helps if the model has learned to write working that is correct. Reinforcement training on checkable problems is what teaches long, self-checking working, and that is what a "reasoning model" is.

The second is to draw several independent answers. The chance that at least one is right rises with every attempt, and it keeps rising for a long time. Cost grows in proportion to the number of attempts; time need not, because attempts can run side by side.

The third is to choose among the attempts. With an exact checker, such as an answer key, a proof checker or a test suite, any correct attempt can be found, and the number of attempts that contain one becomes the score. Without one, the choice falls to a vote or to a learned judge, and both stop improving long before the attempts stop containing right answers. This is why the checker, not the model, usually decides how far the second dial goes. It is also why the domains where inference compute pays are the ones with cheap, reliable checkers.

With an exact checker, the cheapest way to solve a task costs one attempt plus its check, divided by the chance an attempt succeeds. That one ratio decides when a small, cheap model sampled many times beats a large one sampled once. And because a reasoning model decides for itself how much to write, its answer length, and with it the latency and the bill for each request, becomes a random quantity the serving system has to plan around. Finally, the written working is evidence about how the answer was reached, not a transcript of it, and how far it can be trusted is an open question.

---

## The system

Nine components make up the system. They are described here in plain words, connected, and each tested by asking what fails without it. The rest of the chapter opens them one at a time.

```mermaid
graph TD
    T[Task + key<br/>from a generator] --> M[Model<br/>fixed work per token]
    S[Sampler<br/>temperature, truncation] --> M
    M --> W[Working<br/>chain of thought]
    RP[Reasoning policy<br/>trained by reward] -. trains .-> M
    W --> PS[Parallel sampler<br/>k attempts, one prompt]
    PS --> SEL[Selector]
    V1[Exact verifier] --> SEL
    V2[Learned verifier] --> SEL
    V3[Majority vote] --> SEL
    SEL --> ANS[Answer]
    SRV[Serving layer<br/>budgets, batching, billing] --- PS
    ANS --> CM[Cost model<br/>cost per solved task]
```

- **The task and its key.**
  - What it is: a question whose correct answer is known exactly, written by a generator that computes the key when it writes the question.
  - What fails without it: nothing can be checked. Every later number would be an impression.
- **The model.**
  - What it is: fixed weights that turn the tokens so far into a distribution over the next token, at a fixed amount of computation per token.
  - What fails without it: nothing. It is the unchanged thing that the other components spend compute around.
- **The sampler.**
  - What it is: the rule that turns each distribution into one token, through temperature and truncation (M2 §6).
  - What fails without it: with greedy decoding every attempt is identical, so the second dial does nothing.
- **The working, or chain of thought.**
  - What it is: tokens the model writes before its final answer. They are read back by every later pass, so they act as working memory and as extra serial computation.
  - What fails without it: the amount of sequential computation behind each answer is capped at one pass.
- **The reasoning policy.**
  - What it is: a model whose habit of writing long, self-checking working was trained by reinforcement learning against a verifier. This is what is meant by a **reasoning model**.
  - What fails without it: working has to be elicited by prompting or taught by imitation. Prompting only works in very large models, and imitation copies the demonstrations' length rather than adapting it to the problem.
- **The parallel sampler.**
  - What it is: the machinery that draws $k$ attempts from one prompt. It processes the prompt once and lets the attempts share its cached keys and values.
  - What fails without it: $k$ attempts cost $k$ full requests, and the second dial is priced out.
- **The selector.**
  - What it is: the rule that turns $k$ attempts into one answer.
    - An **exact verifier** accepts only correct answers.
    - A **learned verifier**, also called a reward model, is a network trained to score how likely an attempt is to be correct.
    - **Majority vote** picks the most common answer.
    - A **search** scores partial attempts and extends the promising ones.
  - What fails without it: many attempts and no way to submit the right one.
- **The serving layer.**
  - What it is: the system of M5. It batches requests, holds each one's cache, caps output length with budgets, and bills tokens.
  - What fails without it: no control over how long, how costly or how slow a request is.
- **The cost model.**
  - What it is: the arithmetic that turns cost per attempt and chance of success into cost per solved task, and finds the point where a small model with many attempts beats a large one with one.
  - What fails without it: the dials get turned without knowing whether they pay.

**Names.**
- **Test-time compute** (also **inference-time compute**) is computation spent per request after training, as opposed to **train-time compute**, which is spent once, before deployment.
- **Test-time scaling** is the behaviour of accuracy as test-time compute grows, the second scaling axis. The first is model and data size, M3's.
- **Chain of thought** is the written working.
- **Repeated sampling**, or **best-of-$N$**, is drawing $N$ attempts and keeping one.
- **Self-consistency** is majority vote over chains of thought.
- A **verifier** is anything that scores an attempt's correctness.

The three dials are the chain of thought (dial 1), repeated sampling (dial 2) and the verifier (dial 3).

**What enters and what leaves.** A problem enters. What leaves is one answer, a count of tokens written across all attempts, a count of verifier calls, and a wall-clock time. The chapter's running question is how those four relate.

---

# The walk — one task, solved by spending more at inference time

**The analogy, used in every step: an exam hall.**
- **The student and the sheet:**
  - The model is a **student** sitting a written exam.
  - The student manages exactly one fixed-size **moment of thought per mark** written on the sheet. That moment is one forward pass, and its size is set by the network's depth.
  - The **answer sheet** is the context window. Everything written on it stays visible and is reread at every later moment.
  - **Working** written on the sheet before the final answer is the chain of thought.
- **Sittings and markers:**
  - A **sitting** is one attempt. Independent **re-sittings** of the same question are samples.
  - The **marker with the answer key** is an exact verifier.
  - A **marker who judges by reading the script** is a learned verifier.
  - A **show of hands** among the sittings is majority vote.
- **The bill and the clock:**
  - The **exam board** pays per sheet written and per script marked.
  - **The clock** on the wall is latency.
- **Training and honesty:**
  - The student who **drilled against an answer key** until long working became habit is the reinforcement-trained reasoning model.
  - Whether **the working shown is how the answer was found** is faithfulness.

**The running example.** Followed through every step. Numbers marked *toy* are declared values chosen to be plausible for this build; the build measures the real ones on the reader's checkpoints.

- **The problem, P\*.** `Question: What is 58 + 27 - 19?⏎Answer:` with key **66**. It is held out under step 1's split rule. Its two single steps, $58 + 27$ and $85 - 19$, are both problems M4's training could draw.
  - The prompt is $P = 14$ tokens *(toy; Stage 0 prints the real count for the 4,096-entry tokeniser)*.
  - A direct answer, ` 66` and end-of-text (the stop token), is $O = 2$ tokens.
  - The written-out answer ` 58 + 27 = 85. 85 - 19 = 66. The answer is 66.` with end-of-text is $O = 18$ tokens *(toy)*.
- **The models.** Both are post-trained the same way: M4's supervised fine-tuning (SFT) and GRPO, then this chapter's step-by-step fine-tune.
  - **R110** is M3's `s110m`: 107,500,160 parameters, 16 layers, width 640.
  - **R15** is M3's `s15m`: 14,456,736 parameters, 10 layers, width 288.
- **The chance one attempt at P\* is right** *(toy)*:
  - R110 answering directly: $0.08$.
  - R110 writing its working: $0.40$.
  - R15 writing its working: $0.10$.
- **The problem set.** 200 held-out problems of the same family, used from Part 3 on. Each problem has its own per-attempt success rate, and those rates follow a declared distribution fixed in step 10.
- **Sampling.** Temperature 1, no truncation, $n = 256$ draws per problem, sample counts $k = 1, 2, 4, \ldots, 256$.
- **The machines.**
  - The reader's Mac, at M5's estimates: about 7 µs per launched operation, and an overhead-bound pass at batch 1.
  - A rented H100 at \$2.90 per hour and 60% utilisation, the fraction of paid hours doing work (M5 step 36).

**Flags.** Two lines tag every step.
- **Dial** says which of the three dials the step turns: 1 (tokens), 2 (samples), 3 (verification), or none.
- **Verifier needed** says whether the step's gain depends on being able to check an answer.

---

# Part 1 — One problem, one answer (steps 1–3)

Everything later is measured against a single attempt, so this part fixes what an attempt is, how often it succeeds, and what it costs. An attempt is one prefill pass over the prompt, then one decode pass per output token; step 3 refreshes both.

```mermaid
sequenceDiagram
    participant G as Generator
    participant M as Model (R110)
    participant V as Verifier
    G->>M: prompt x (14 tokens), key 66 kept aside
    M->>M: prefill: 14 tokens in one pass
    loop one pass per output token
        M->>M: decode: sample a token, append it
    end
    M->>V: completion
    V->>G: final answer = key? 1 : 0
```

## Step 1 — The task and its key

> **Dial:** none · **Verifier needed:** this step defines it

### Why

In the exam hall, a question is worth re-sitting only if someone can mark it. Three things are needed for that.
- **The key is written when the question is.** A generator computes the answer at the moment it writes the problem, so the key is right by construction. A key copied from elsewhere disagrees with the question in some fraction of cases, and every disagreement becomes a false mark.
- **The question was not in the student's drills.** Otherwise a correct answer measures recall, not solving.
- **The marking rule matches the way answers are written.** M4's verifier reads the first integer of a completion. That is correct for an answer that is just a number, and wrong for written-out working, whose first integer is the first operand. Reusing it unchanged would mark every written-out answer wrong, so dial 1 needs a rule that reads the *final* answer.

> **Refresher — from M4 (step 15): the verifier.** M4's arithmetic generator writes `Question: What is a op b?⏎Answer:` and computes the key at the same moment, so key and question cannot disagree. The verifier `verify_exact` parses the first integer in the completion, before any end-of-text, and returns 1 if it equals the key. A lenient variant that rewarded the key appearing anywhere was exploited within fifty training steps: the policy learned to list numbers. One problem in ten, chosen by a hash of the problem itself, was held out of all training.

### Operation

$$
\text{task} = (x,\ y^\star), \qquad y^\star = \text{the key, computed by the generator when it writes } x
$$

$$
\text{split}(x) = \begin{cases} \text{held out} & \text{if } \mathrm{SHA256}(x) \bmod 10 = 0 \\ \text{train} & \text{otherwise} \end{cases}
$$

$$
V(y^\star, y) = \mathbb{1}\big[\,\mathrm{final}(y) = y^\star\,\big], \qquad \mathrm{final}(y) = \begin{cases} \text{the integer after the last ``answer is''} & \text{if present} \\ \text{the last integer before end-of-text} & \text{otherwise} \end{cases}
$$

### Terms

- $x$ — the prompt text, in M4's arithmetic template, extended to two operations; a word-problem template is a second family (Stage 0)
- $y^\star$ — the key: the exact answer, an integer
- $y$ — a completion: the tokens the model writes after the prompt, up to and including end-of-text
- $\mathrm{SHA256}$ — SHA-256, the Secure Hash Algorithm with a 256-bit output. It is a hash function: it maps any text to a 256-bit number that looks random but is fixed for that text, so the split never changes and needs no stored list
- $\bmod 10 = 0$ — one problem in ten, by that number's last decimal digit
- **held out** — never used for any training in this chapter or before it; every success rate reported is on held-out problems
- $V$ — the verifier: 1 if the completion's final answer equals the key, else 0
- $\mathbb{1}[\cdot]$ — the indicator: 1 when the statement inside is true, 0 otherwise
- $\mathrm{final}(y)$ — the parsing rule; it reads the answer a written-out solution ends with, and reduces to M4's rule when the completion is a bare number
- **end-of-text** — the stop token, `<|eot|>`; the model's way of saying it is done

### If removed

- **Without a generator-written key**, the marks are only as good as the key, and a wrong key is invisible.
- **Without the held-out split**, a correct answer could be a memorised one, and none of the chapter's success rates would measure solving.
- **Without a final-answer rule**, every gain from dial 1 is scored as a loss. A model that writes ` 58 + 27 = 85. 85 - 19 = 66. The answer is 66.` would be marked wrong for "answering 58".

### Example

P\* is `Question: What is 58 + 27 - 19?⏎Answer:`, and the generator computes $y^\star = 58 + 27 - 19 = 66$.
- **The split.** The prompt's hash ends in 0, so P\* is held out.
- **Its single steps.** Under M4's split rule, both $58 + 27$ and $85 - 19$ fall in the *train* split. M4's drills could have contained each single step, but never this chain.
- **Parsing the two answer styles.**

| completion | M4's `verify_exact` (first integer) | $\mathrm{final}$ | $V$ |
|---|---|---|---|
| ` 66<\|eot\|>` | 66 → correct | 66 | 1 |
| ` 58 + 27 = 85. 85 - 19 = 66. The answer is 66.<\|eot\|>` | 58 → wrong | 66 | 1 |
| ` 58 + 27 = 75. 75 - 19 = 56. The answer is 56.<\|eot\|>` | 58 → wrong | 56 | 0 |

The third row forgets the carry in $8 + 7$. It is the commonest wrong answer below.

*In the repo: `reasoning/tasks.py` — `make_chain`, `split_of_prompt`, `parse_final`, `verify_final` (build Stage 0).*

---

## Step 2 — One sample: the per-sample success rate

> **Dial:** none · **Verifier needed:** yes, to count

### Why

One sitting says little about a student. The answer is drawn, not computed, so the same student given the same question can write a different answer each time. The number everything later is built on is the chance that one sitting is right.

Why not simply take the student's single most likely answer every time? That is greedy decoding: at each moment write the most probable mark. It is deterministic, so every re-sitting produces the same sheet, and re-sitting buys nothing. Worse, the most likely answer can be wrong while the right answer is still being written in a fair share of sittings. Greedy accuracy then reports zero for a question the student can answer.

> **Refresher — from M2 (§6): the sampler.** At each step the model outputs one score per vocabulary entry, the logits, and the softmax turns them into probabilities. **Temperature** $\tau$ divides the logits before the softmax: $\tau < 1$ sharpens the distribution, $\tau > 1$ flattens it, and $\tau \to 0$ is greedy decoding, the most probable token every time. **Truncation** sets the probability of whole groups of tokens to exactly zero before drawing. Top-$k$ keeps the $k$ most probable, top-$p$ keeps the smallest set whose total reaches $p$, and min-$p$ keeps those within a factor of the most probable. These settings are part of any measured result.

### Operation

$$
p(x) = \Pr_{y \sim \pi(\cdot \mid x)}\big[\,V(y^\star, y) = 1\,\big], \qquad \hat p = \frac{c}{n}
$$

$$
\text{under greedy decoding: } p(x) \in \{0, 1\}
$$

$$
\text{typical error of } \hat p \text{ as an estimate of } p: \quad \sqrt{p(1-p)/n}
$$

### Terms

- $\pi(\cdot \mid x)$ — the model's distribution over whole completions, given the prompt and the sampler's settings; a completion's probability is the product of its tokens' probabilities
- $y \sim \pi$ — $y$ drawn at random from that distribution, one token at a time
- $p(x)$ — the **per-sample success rate**: the probability that one drawn completion is correct. It is a property of the model, the problem and the settings together
- $n$ — the number of completions drawn to estimate it
- $c$ — how many of those $n$ the verifier accepts
- $\hat p$ — the estimate; repeat the whole $n$-draw experiment and it moves by about $\sqrt{p(1-p)/n}$ (the standard error). M7 turns that spread into intervals; this chapter only needs its size
- **greedy decoding** — temperature 0: one fixed completion, so the success rate is either 0 or 1

### If removed

- **Without $p$**, nothing later can be computed. Every curve in Part 3 is a function of it, and every cost in Part 5 divides by it.
- **Substituting greedy accuracy** throws away exactly the information the second dial exploits: that the model sometimes writes the right answer even when its first choice is wrong.

### Example

R110, answering directly, at temperature 1 with no truncation: 256 completions of P\*, each parsed by $\mathrm{final}$ *(toy tally)*.

| answer | count | share | what went wrong |
|---|---:|---:|---|
| 56 | 61 | 0.238 | carry dropped: $58 + 27 \to 75$ |
| 74 | 34 | 0.133 | borrow mishandled: $85 - 19 \to 74$ |
| **66** | **20** | **0.078** | — |
| 65 | 18 | 0.070 | off by one |
| 47 other values | 123 | 0.480 | scattered |

- **The estimate.** $\hat p = 20/256 = 0.078$, with typical error $\sqrt{0.078 \times 0.922 / 256} = 0.017$. The chapter takes the underlying rate as $p = 0.08$ from here on.
- **Greedy decoding gets this wrong.** With a one-token answer, greedy writes the single most probable answer token. That is the mode of this table, ` 56`, so greedy accuracy on P\* is 0.
- **The second dial's opening.** One sitting in thirteen writes 66. If 66 can be recognised when it appears, re-sitting is worth paying for. Part 3 prices that.

*In the repo: `reasoning/sampler.py::estimate_p` — counts $c$ of $n$ per problem (build Stage 1).*

---

## Step 3 — The price of one attempt

> **Dial:** none · **Verifier needed:** no

### Why

The exam board pays for every sheet. Each sitting costs two things: reading the question once, then writing each mark, one moment of thought at a time. There are two separate clocks.
- **Arithmetic** is counted in floating-point operations (FLOPs) and paid in dollars when the hardware is rented.
- **Time** is what the person waiting experiences.

The two diverge because the marks are written one after another.

Counting only the answer's tokens fails, because it leaves out the question, which dominates a short answer's cost. Counting only arithmetic also fails: on a small batch, each decode pass costs a fixed overhead that has nothing to do with the model's size. Two models that differ by 7.6× in arithmetic can differ by under 2× in time.

> **Refresher — from M2 (§2.6) and M3: FLOPs per token.** One multiply–add is 2 FLOPs, and every weight matrix is used once per token, so a token costs $F_{\text{lin}} = 2 \times$(weights in the blocks) plus the output head, $F_{\text{head}} = 2Vd$. Attention adds $a = 4Lhd_h$ FLOPs for every (query, key) pair it scores, so a token at position $s$ costs $a(s+1)$ more. `accounting.py` gives these in closed form, and `bench/roofline.py::pass_flops` sums them over a pass.

> **Refresher — from M5 (steps 4–8, 14): prefill, decode and the third term.** A request's prompt is processed in one **prefill** pass. Each later token takes its own **decode** pass, and the last token is never fed back, so an answer of $O$ tokens takes $1 + (O-1)$ passes. A pass's time is $\max(F/\Pi,\ B/W,\ n_k t_k)$: arithmetic over peak rate, bytes over bandwidth, or launched operations times the cost of launching one. At batch 1 on the Mac the third term binds. `forward_step` launches 771 operations per `s110m` decode pass, at about 7 µs each `[ESTIMATE]`, about 5.4 ms whatever the arithmetic. On a rented H100 at M5 step 36's operating point (batch 512), `s110m` produced 403,446 output tokens per second, priced at \$2.90 per hour and 60% utilisation.

### Operation

$$
F_{\text{attempt}}(P, O) = F_{\text{pass}}(P \text{ tokens from position } 0) + \sum_{j=0}^{O-2} F_{\text{pass}}(1 \text{ token at position } P + j)
$$

$$
F_{\text{pass}}(n \text{ tokens from } s) = n\,F_{\text{lin}} + F_{\text{head}} + a \sum_{i=1}^{n} (s + i)
$$

$$
t_{\text{attempt}} \approx O \cdot t_{\text{pass}} \quad \text{(batch 1, overhead-bound)}, \qquad \$_{\text{attempt}} = \frac{c_{\text{hour}} / 3600}{u} \cdot \frac{F_{\text{attempt}}}{R}
$$

### Terms

- $P$ — prompt tokens; $O$ — output tokens, end-of-text included
- $F_{\text{attempt}}$ — FLOPs for one whole attempt: the prefill pass plus $O - 1$ decode passes
- $F_{\text{pass}}$ — FLOPs of one pass that processes $n$ new tokens starting at position $s$; the head is computed once per pass, at the position whose next token is sampled
- $F_{\text{lin}}, F_{\text{head}}, a$ — the per-token constants of the refresher above
- $\sum_{i=1}^{n}(s+i)$ — the number of (query, key) pairs: the $i$-th new token attends over $s + i$ keys
- $t_{\text{pass}}$ — the time of one pass; at batch 1 on the Mac, about $n_k \times 7$ µs, where $n_k$ is the number of operations the pass launches
- $t_{\text{attempt}}$ — wall time of one attempt alone: one pass per output token, because the passes are sequential
- $c_{\text{hour}}$ — the hardware's price per hour (\$2.90); $u$ — utilisation, the fraction of paid hours doing work (0.6)
- $R$ — the FLOP rate the hardware actually delivers at its operating point; M5 step 36's numbers imply $R = 2.59 \times 10^{14}$ FLOP/s for `s110m`, 26% of the H100's 989 TFLOP/s ($10^{12}$ FLOPs per second) peak
- $\$_{\text{attempt}}$ — dollars of rented hardware per attempt, at that operating point

### If removed

- **Without a price per attempt**, the success rates of step 2 cannot be compared across strategies that spend different amounts. Part 5's crossover has no left-hand side.
- **With a FLOPs-only price**, a small model looks 7.6× cheaper in latency when, at batch 1, it is under 2× faster.
- **With a time-only price**, writing more tokens looks far more expensive than it is when attempts are batched.

### Example

The direct attempt on R110, counted by the formula. $F_{\text{lin}} = 209{,}715{,}200$, $F_{\text{head}} = 5{,}242{,}880$, $a = 40{,}960$.

| piece | FLOPs |
|---|---:|
| prefill: $14 \times 209{,}715{,}200$ | 2,936,012,800 |
| prefill head | 5,242,880 |
| prefill attention: $40{,}960 \times (1 + \cdots + 14) = 40{,}960 \times 105$ | 4,300,800 |
| decode 1 token at position 14: $209{,}715{,}200 + 5{,}242{,}880 + 40{,}960 \times 15$ | 215,572,480 |
| **total** | **3,161,128,960** |

The same formula for every attempt in the running example:

| | R110, direct | R110, written-out | R15, written-out |
|---|---:|---:|---:|
| tokens: $P$ + $O$ | 14 + 2 | 14 + 18 | 14 + 18 |
| passes ($O$) | 2 | 18 | 18 |
| FLOPs per attempt | 3,161,128,960 | 6,615,859,200 | 870,985,728 |
| operations per pass (`count_kernels`: prefill / decode) | 772 / 771 | 772 / 771 | 490 / 489 |
| Mac time, batch 1: (prefill + $(O-1)$ decodes) × 7 µs | 10.80 ms | 97.15 ms | 61.62 ms |
| H100 seconds at $R$ | $1.22 \times 10^{-5}$ | $2.55 \times 10^{-5}$ | $3.36 \times 10^{-6}$ |
| dollars per attempt | $1.64 \times 10^{-8}$ | $3.42 \times 10^{-8}$ | $4.51 \times 10^{-9}$ `[ESTIMATE]` |

Three things are in this table.
- **Written-out working costs 2.09× the FLOPs and 9× the time.** The 14-token prompt dominates a 2-token answer's arithmetic, but every one of the 16 extra tokens is another sequential pass.
- **The small model is 7.60× cheaper in arithmetic but only 1.58× faster at batch 1** (97.15 against 61.62 ms). Its passes launch 489 operations against 771, ten blocks against sixteen, and launching, not arithmetic, sets the Mac's batch-1 clock. The 7.60× is higher than the 6.78× of the two models' per-token costs at a full 512-token context: attention, a larger share of the small model's work, has almost nothing to attend over in a 32-token attempt.
- **The R15 dollar figure is a lower bound** `[ESTIMATE]`. It assumes R15 runs at R110's FLOP rate, and a smaller model keeps a graphics processing unit (GPU) less busy.

On rented hardware an attempt at P\* costs a few billionths of a dollar. Part 5 prices the same arithmetic at the per-token rates of hosted models, where the dials become expensive.

*In the repo: `reasoning/cost.py` — `attempt_flops`, `attempt_seconds`, `attempt_dollars`, built on `bench/roofline.py::pass_flops` and `count_kernels` (build Stage 8).*

---

*Part 1 ends with one attempt fully described: R110 answers P\* directly, is right 8% of the time, and each attempt costs 3.16 GFLOPs (billions of FLOPs) and about 11 ms on the Mac. Part 2 turns the first dial.*

---

# Part 2 — Dial 1: more tokens before the answer (steps 4–7)

The first dial changes what an attempt is. Instead of answering at once, the model writes its working first. This part explains why that can work at all, prices it, and separates the three ways a model comes to write working: told to, taught to, or trained to by reward.

```mermaid
flowchart LR
    subgraph Direct["Direct: one pass decides"]
        P1[Prompt, 14 tokens] --> A1["pass 1 (16 blocks)<br/>must do 58+27 and -19"] --> O1[" 66"]
    end
    subgraph Written["Written-out: each pass does one step"]
        P2[Prompt, 14 tokens] --> S1["passes 1–5<br/>write 58 + 27 = 85"] --> S2["passes 6–11<br/>read 85, write 85 - 19 = 66"] --> S3["passes 12–18<br/>The answer is 66."]
    end
```

## Step 4 — The serial budget of one token

> **Dial:** 1 · **Verifier needed:** no

### Why

The student manages one fixed-size moment of thought per mark. Some questions take more steps of thought than one moment holds. $58 + 27 - 19$ needs an addition with a carry and then a subtraction with a borrow, and the second step needs the first step's result. A student who must write the final answer as the first mark has to do both steps inside a single moment.

The design that avoids this is a deeper network: more blocks per pass. But depth is fixed when the network is trained. Every token pays for it, including the many that need no deep thought, and no amount of depth fixed in advance covers every problem.

> **Refresher — from M2 (§2–3): blocks and the residual stream.** A pass runs the token vectors through $L$ identical blocks in sequence. Each block reads the running representation, the residual stream, and adds its output back. Attention moves information only from earlier positions to later ones. So the representation that predicts the next token at position $t$ is the result of exactly $L$ block applications, applied to information from positions up to $t$.

### Operation

The longest chain of block applications that can influence the $j$-th output token:

$$
\text{serial depth}(j) = j \cdot L
$$

The ceiling on what fixed depth can compute, from the analysis of transformers as circuits (stated, not derived):

$$
\text{answer immediately} \;\subseteq\; \mathsf{TC}^0, \qquad \text{with } O(\log n) \text{ written steps: barely more}, \qquad O(n): \text{all regular languages}, \qquad \mathrm{poly}(n): \text{exactly } \mathsf{P}
$$

### Terms

- $j$ — the output token's index: $j = 1$ is the first token the model writes
- $L$ — the number of blocks; R110 has 16, R15 has 10
- **serial depth** — how many block applications can lie on one chain of dependence. Each written token is fed back as an input, so the pass that writes token $j$ can build on the results of all $j - 1$ passes before it
- $n$ — the length of the input, in tokens
- $\mathsf{TC}^0$ — problems solvable by circuits of constant depth (and polynomial size) built from threshold gates. These are shallow, massively parallel computations. A fixed-depth transformer answering immediately falls inside this class, under the precision assumptions of the analysis
- **regular languages** — problems a finite-state machine can solve while reading its input once, left to right. Tracking a running state, such as a carry, belongs here
- $\mathsf{P}$ — problems solvable in polynomial time by an ordinary sequential computer
- the containments are proven under standard complexity conjectures (that $\mathsf{TC}^0$ is a strict subset of the larger classes); they bound what is *expressible*, not what training actually finds

### If removed

- **Without this step**, the chain of thought looks like a prompting trick rather than a mechanism. The theory says plainly what written steps change: a model that must answer at once is confined to shallow, parallel computation, however good its weights.
- **Without that bound**, a measured gain from writing steps has no explanation, and a measured *absence* of gain (step 6's filler tokens) has none either.

### Example

R110 has $L = 16$.
- **Direct.** The answer token ` 66` is written by pass 1, the prefill. Its serial depth is $1 \times 16 = 16$ block applications. Inside those 16 blocks, at the last prompt position, the model must add 58 and 27 with a carry, then subtract 19 with a borrow, with no place to put the intermediate 85.
- **Written-out.** The 18 output tokens are:

| $j$ | 1 | 2 | 3 | 4 | **5** | 6 | 7 | 8 | 9 | 10 | **11** | 12 | 13 | 14 | 15 | **16** | 17 | 18 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| token | ` 58` | ` +` | ` 27` | ` =` | **` 85`** | `.` | ` 85` | ` -` | ` 19` | ` =` | **` 66`** | `.` | ` The` | ` answer` | ` is` | **` 66`** | `.` | eot |

- **Where the work happens.** The intermediate ` 85` is written at $j = 5$, serial depth 80. The pass that writes it has one job: the addition. The result ` 66` first appears at $j = 11$, serial depth $11 \times 16 = 176$. The pass that writes it reads ` 85` back from the sheet and has one job: the subtraction.
- **What the split buys.** Each pass now does one two-operand operation, which is exactly what M4 trained. R15, with $L = 10$, has a direct depth of 10 against 110 written out. The shallower model needs the split more.

---

## Step 5 — Chain of thought as serialised computation

> **Dial:** 1 · **Verifier needed:** no (to raise $p$); yes, to cash it in (Part 4)

### Why

A student who writes the intermediate result on the sheet does not have to hold it in mind. The next moment of thought reads it and goes on from there. That is the whole mechanism, and it has two parts:
- **More passes** stand behind the answer, which is more sequential computation.
- **The sheet** is working memory that persists from one pass to the next.

The folk story says the model "thinks before it answers", as if there were deliberation hidden between the tokens. There is none. Each token gets exactly one pass of the same fixed size whether or not it is "reasoning". The extra computation is the extra passes, and the extra memory is the written tokens themselves.

A design that seems cheaper fails: keeping the intermediate result inside the model's own vectors instead of writing it down. A pass leaves two things for later passes: the token it wrote, and the keys and values stored at its own position. Those keys and values were computed within that pass's own $L$ blocks, and no position computes anything further once its pass ends. So an intermediate result that needs more than one pass's depth has to be written down before anything can build on it.

### Operation

$$
F_{\text{written}} - F_{\text{direct}} = \sum_{\text{extra output tokens}} F_{\text{pass}}, \qquad t_{\text{written}} - t_{\text{direct}} \approx (O_{\text{written}} - O_{\text{direct}})\, t_{\text{pass}}
$$

What the extra tokens buy, per unit of each clock:

$$
\text{expected correct answers per FLOP} = \frac{p}{F_{\text{attempt}}}, \qquad \text{per second} = \frac{p}{t_{\text{attempt}}}
$$

### Terms

- $F_{\text{written}}, F_{\text{direct}}$ — FLOPs per attempt with and without working (step 3)
- $O_{\text{written}}, O_{\text{direct}}$ — output tokens with and without working
- $p / F$ — the expected number of correct answers produced per FLOP spent. This counts correct answers *produced*, not recognised: picking them out is Part 4's job
- **chain of thought** — intermediate steps written before the final answer, in the model's own output. The name is the field's; the mechanism is this step's
- **serialised computation** — computation spread over sequential passes, each reading the previous passes' written output

### If removed

- **Without the mechanism**, the gain from working is a mystery to be taken on faith, and its costs are invisible. Its arithmetic cost is modest, because the prompt is paid either way. Its latency cost is large, because each extra token is a sequential pass.
- **Without the two clocks**, one would conclude either that working is nearly free or that it is ruinous. It is both, depending on whether attempts are batched.

### Example

R110 on P\*, direct against written-out, from steps 2–3 and the declared $p$ values.

| | direct | written-out | ratio |
|---|---:|---:|---:|
| output tokens $O$ | 2 | 18 | 9.0 |
| FLOPs per attempt | $3.161 \times 10^{9}$ | $6.616 \times 10^{9}$ | 2.09 |
| Mac time per attempt, batch 1 | 10.80 ms | 97.15 ms | 9.0 |
| success rate $p$ *(toy)* | 0.08 | 0.40 | 5.0 |
| correct answers per GFLOP | $0.08 / 3.161 = 0.0253$ | $0.40 / 6.616 = 0.0605$ | 2.39 |
| correct answers per second, batch 1 | $0.08 / 0.01080 = 7.41$ | $0.40 / 0.09715 = 4.12$ | 0.56 |
| H100 dollars per correct answer | $1.64 \times 10^{-8} / 0.08 = 2.05 \times 10^{-7}$ | $3.42 \times 10^{-8} / 0.40 = 8.56 \times 10^{-8}$ | 0.42 |

Writing the working out makes each correct answer 2.4× cheaper in arithmetic and dollars. Per second it makes the Mac at batch 1 *slower*: it produces 4.1 correct answers a second instead of 7.4. Same model, same problem, and the verdict flips with the clock. Part 6 returns to the time cost.

*In the repo: `reasoning/tasks.py::solution_text` writes the step-by-step form; `reasoning/cot.py::compare_direct_cot` measures both styles on the same held-out problems (build Stage 2).*

---

## Step 6 — Prompted versus trained chain of thought

> **Dial:** 1 · **Verifier needed:** no

### Why

Telling a student "show your working" only helps if the student knows how to work. There are two ways to get a model to write working.
- **Prompting.** Put a few worked examples in front of the question, the **few-shot prompt**, and the model continues in the same style. Large models pick this up. Small ones copy the shape and fill it with wrong steps.
- **Training.** Fine-tune on worked solutions, so the habit and the steps are in the weights.

A third design tests what the words contribute. Replace the working with meaningless **filler tokens**, such as a row of dots of the same length. This gives the same number of extra passes, but nothing useful on the sheet to read back.

> **Refresher — from M4 (steps 2–4): supervised fine-tuning.** Supervised fine-tuning (SFT) continues training on prompt–response pairs with the loss counted only on the response tokens: the mask. It teaches the shape of a response and is cheap, a small fraction of pretraining's compute. M4 used it as the "cold start" before reinforcement learning: a model that never produces the right format gets no reward signal to learn from.

### Operation

$$
\text{prompted: } x' = e_1 \oplus e_2 \oplus x, \quad \theta \text{ unchanged} \qquad\qquad \text{trained: } \theta' = \arg\min_{\theta}\ \mathcal{L}_{\text{SFT}}\big(\theta;\ \{(x_i, s_i)\}\big)
$$

$$
\text{filler: } y = \underbrace{\texttt{. . . .}}_{\text{same length as } s} \oplus \text{answer}
$$

### Terms

- $e_1, e_2$ — worked examples: other problems with their written-out solutions
- $\oplus$ — concatenation of texts
- $x'$ — the longer prompt the model actually sees
- $\theta$ — the model's weights; $\theta'$ — the weights after fine-tuning
- $\mathcal{L}_{\text{SFT}}$ — M4's masked loss: cross-entropy on the response tokens only
- $(x_i, s_i)$ — training-split problems with the generator's worked solution $s_i$, every intermediate value computed exactly, so the demonstrations are never wrong
- **few-shot prompt** — examples placed in the prompt at inference time; no weights change
- **filler tokens** — tokens that carry no content, used to separate "more passes" from "more information on the sheet"

### If removed

- **Without the distinction**, a technique that works on a 540-billion-parameter model gets applied to a small one, fails, and the failure is blamed on chains of thought in general.
- **Without the filler control**, the gain from working cannot be split into the two parts of step 5: more passes, and more on the sheet.

### Example

R110 on P\* *(all toy; Stage 2 measures the trained case)*:

| how the working is obtained | prompt tokens | $p$ | what happens |
|---|---:|---:|---|
| none (direct) | 14 | 0.08 | step 2 |
| two worked examples in the prompt | ≈ 70 | 0.09 | the format is copied; the steps are often wrong (` 58 + 27 = 75.`) |
| fine-tuned on 10,000 worked solutions | 14 | 0.40 | steps correct when each single operation is |
| 16 filler dots, then the answer (untrained) | 14 | 0.08 | the extra passes go unused |

The published picture has the same shape at a far larger scale.
- **Prompting at scale.** Few-shot chain-of-thought prompting raised a 540-billion-parameter model on a grade-school word-problem benchmark from 17.9% to 56.9%. The gains appeared only in models of about 100 billion parameters and up, and below that it did not help and sometimes hurt.
- **Filler tokens.** They help only when the model is trained to use them, and only on problems that are already parallel. A chain of filler tokens leaves a transformer inside $\mathsf{TC}^0$, so filler cannot substitute for written steps on inherently serial problems.

At R110's scale, the way to get working is to teach it.

*In the repo: `reasoning/cot.py` — `build_cot_examples`, then M4's `posttrain/sft.py::train_sft` unchanged (build Stage 2).*

---

## Step 7 — Reinforcement-trained long reasoning

> **Dial:** 1 · **Verifier needed:** yes, during training

### Why

A student drilled against an answer key, rewarded only for the right final answer and given room to write, discovers for itself that longer working pays on hard questions. The student also learns to check a result and to start over when a step looks wrong. Nobody shows them how. Three things change compared with step 6:
- The length of the working becomes the student's own choice, question by question.
- Checking and backtracking happen *inside one sitting*: a sequential search written on one sheet.
- The habit generalises past the drills.

That is the reasoning-model lineage. Fine-tuning on demonstrations can only copy the demonstrations: their length, their style and their mistakes. Reward lets the policy find working the demonstrations never contained.

> **Refresher — from M4 (steps 15–19): verifiable-reward reinforcement learning.** For each prompt, GRPO samples a group of completions, scores each with the verifier, and standardises the scores within the group: each completion's advantage is its reward minus the group mean, divided by the group's standard deviation. It then raises the probability of above-average completions and lowers the rest, with a Kullback–Leibler (KL) divergence penalty holding the policy near a reference model. DeepSeek-R1-Zero ran this directly on a 671-billion-parameter base model with a reward for a correct final answer and nothing else. Accuracy on a competition-mathematics set rose from 15.6% to 71.0% at one sample, and responses grew from hundreds to thousands of tokens. Phrases of self-correction ("wait, let me re-check") became frequent, though such phrases already appear in the base model's own samples.

### Operation

The training objective is M4's, with completion length left to the policy (up to a maximum):

$$
\max_{\theta}\ \mathbb{E}_{x}\ \mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)}\big[\,V(y^\star, y)\,\big] - \beta\, \mathrm{KL}\big(\pi_\theta \,\|\, \pi_{\text{ref}}\big)
$$

Three ways the length is controlled at inference:

$$
\text{hard cap: stop at } B \text{ tokens} \qquad \text{budget forcing: } \begin{cases} \text{append ``Wait'' if it stops before } B_{\min} \\ \text{append ``The answer is'' at } B_{\max} \end{cases} \qquad \text{effort / budget setting: a target}
$$

### Terms

- $\pi_\theta$ — the policy: the model being trained, as a distribution over completions; $\pi_{\text{ref}}$ — the frozen reference it is held near
- $\mathbb{E}$ — expectation, the average over prompts $x$ and sampled completions $y$
- $\beta\,\mathrm{KL}$ — the penalty on drifting from the reference (M4 step 17)
- **reasoning model** — a model trained this way, whose completions contain long working by default
- $B$ — a **hard cap** on generated tokens; generation stops there, answer or not
- **budget forcing** — editing the generation to lengthen or end it: appending "Wait" when the model tries to stop early makes it continue, often re-checking; appending "The answer is" at the limit makes it answer
- **effort or budget setting** — a hosted model's control. It is a *target* the model's own length policy aims at, not a guarantee; Anthropic documents its thinking budget as a target rather than a strict cap

### If removed

- **Without this step**, the chapter's three categories collapse into "chain of thought", and the mechanical difference is lost.
  - Prompted working is elicited from a large model's pretraining.
  - Imitated working is copied from demonstrations.
  - Reinforcement-trained working is a length and a search strategy the model learned to choose, which only a verifier could have taught.
- **Without length control**, a reasoning model's cost per request is whatever it decides to write. Part 6 shows what that does to a server.

### Example

The lab does not reinforcement-train long reasoning at this scale. To show the shape, here is a toy R110 variant after such training on chain problems, run on P\* with a hard cap $B$ on the working.

| cap $B$ (tokens) | mean tokens written | $p$ | what the working looks like |
|---:|---:|---:|---|
| 0 (direct) | 2 | 0.08 | ` 66` |
| 12 | 12 | 0.22 | cut off mid-chain, then forced to answer |
| 18 | 18 | 0.40 | step 4's chain |
| 32 | 29 | 0.52 | the chain, then ` Check: 66 + 19 = 85.` |
| 64 | 31 | 0.53 | the same; it rarely wants more than 31 |

- **Reading the table.** Accuracy climbs while the cap is what limits the working. It flattens once the policy's own length is below the cap. Extra budget beyond what the policy wants buys almost nothing.
- **The published picture.** It is the same shape at scale, with the same caveats.
  - OpenAI reported that o1's accuracy improves smoothly with more reinforcement learning and with more thinking time. It is a vendor plot on a logarithmic compute axis without stated units.
  - Budget forcing on an open 32-billion-parameter model raised one competition score from 50% to 57%.
  - Purpose-built tasks exist where longer reasoning makes accuracy *worse*, through distraction and overfitting to the problem's framing.

Where the sequential dial flattens is part of objective 4's contested question, and Part 3 adds the parallel dial's version.

---

*Part 2 ends with the first dial priced. Writing out the working lifts R110's per-attempt success on P\* from 0.08 to 0.40 for 2.09× the FLOPs and 9× the batch-1 time, and it only works because the steps were taught. Each attempt is still one draw. Part 3 draws many.*



---

# Part 3 — Dial 2: more samples (steps 8–14)

Part 2 made each attempt better. This part makes more of them. Steps 8 and 9 ask what many attempts at one problem buy when an answer key can check them. Steps 10 and 11 ask what they buy across a whole set of problems, which is where the shape of the test-time scaling curve comes from. Steps 12 and 13 ask what they buy without a key: a vote, and searches that score partial attempts. Step 14 goes to the server, which decides what $k$ attempts actually cost.

```mermaid
flowchart LR
    X[P*, 14-token prompt] --> PF[one prefill]
    PF --> F1[attempt 1]
    PF --> F2[attempt 2]
    PF --> FK[attempt k]
    F1 --> V{answer key<br/>available?}
    F2 --> V
    FK --> V
    V -->|yes| COV[coverage:<br/>solved if any attempt is right]
    V -->|no| MAJ[majority vote:<br/>submit the commonest answer]
    COV --> GAP[the difference:<br/>what a verifier is worth]
    MAJ --> GAP
```

## Step 8 — Independent samples and coverage

> **Dial:** 2 · **Verifier needed:** yes

### Why

When R110 writes its working, one sitting at P\* is right 40% of the time. Each re-sitting costs another sheet. If the marker holds the answer key, the exam board can count the question as solved the moment any sitting is right. The question for the second dial is how fast "at least one right" grows with the number of sittings.

The obvious measure, the average mark over all sittings, does not grow at all. However many sittings there are, each is right 40% of the time. The average describes the student. "At least one right" describes the student and the marker together, and it is the only one an exam board holding a key can cash in.

Measuring it has a trap. The natural estimate is to measure the success rate and plug it into the formula, and that estimate is biased low. The bias is worst on the hard questions, and step 10 shows that the hard questions are the ones that decide the curve.

> **Refresher — from M4 (step 19): pass@$k$.** For independent samples with per-sample success $p$, the chance that at least one of $k$ is correct is pass@$k = 1 - (1-p)^k$, and pass@1 is ordinary accuracy. From $n \ge k$ samples of which $c$ are correct, the unbiased estimate is $1 - \binom{n-c}{k}\big/\binom{n}{k}$: one minus the fraction of $k$-subsets of the $n$ samples that contain no correct one. M4 used it to read reinforcement learning as sharpening. The post-trained model reaches the answer at small $k$, and the base model only at large $k$. M4's example was a base model with $p = 0.02$, whose pass@256 is 0.994.

### Operation

$$
\text{pass@}k(x) = 1 - \big(1 - p(x)\big)^k
$$

$$
\widehat{\text{pass@}k} = 1 - \frac{\binom{n-c}{k}}{\binom{n}{k}} = 1 - \prod_{i=0}^{k-1} \frac{n - c - i}{n - i}, \qquad \widehat{\text{pass@}k} = 1 \ \text{ if } n - c < k
$$

$$
\text{plug-in estimate: } 1 - \big(1 - c/n\big)^k, \qquad \mathbb{E}\big[\text{plug-in}\big] < \text{pass@}k \ \text{ for } k \ge 2
$$

### Terms

- $\text{pass@}k(x)$ — the probability that at least one of $k$ independent attempts at problem $x$ is correct
- **coverage** — the same quantity, under the name used for a set of problems: the fraction of problems solved by at least one of $k$ attempts (step 10)
- **independent** — each attempt drawn afresh from the same distribution, its outcome not affecting any other's. Samples at temperature above 0 from the same prompt are independent
- $(1-p)^k$ — the chance that all $k$ attempts fail; independence lets the $k$ failure chances multiply
- $n$, $c$ — the draws made and how many the verifier accepted (step 2)
- $\binom{n}{k}$ — the binomial coefficient, the number of ways to choose $k$ of $n$. The ratio $\binom{n-c}{k}/\binom{n}{k}$ is the chance that $k$ draws chosen at random from the $n$, without replacement, are all failures
- **product form** — the same ratio computed one factor at a time. It avoids the enormous numbers the coefficients reach: $\binom{256}{128}$ has 76 digits
- **plug-in estimate** — substitute the measured rate $c/n$ for $p$ in the formula
- **unbiased** — averaged over repeats of the whole $n$-draw experiment, the estimate equals the true pass@$k$. The plug-in estimate's average falls short, because $1 - (1-p)^k$ is concave in $p$ for $k \ge 2$, and by **Jensen's inequality** the average of a concave function is at most the function of the average

### If removed

- **Without pass@$k$**, the second dial's gain is invisible. Average accuracy is flat in $k$, so repeated sampling would look worthless.
- **With the plug-in estimate**, every coverage curve is biased low, most of all on hard problems. On a problem with $p = 0.004$ and $n = 256$, it averages 0.477 at $k = 256$ where the truth is 0.642.
- **With disjoint groups** instead (split the $n$ draws into $n/k$ groups and count the groups containing a success), the estimate is unbiased but wasteful. At $k = n$ there is a single group, so the estimate is 0 or 1. The product form averages over every subset.

### Example

The formula on P\*, at the running example's three success rates:

| $k$ | R110, direct ($p = 0.08$) | R110, written-out ($0.40$) | R15, written-out ($0.10$) |
|---:|---:|---:|---:|
| 1 | 0.080 | 0.400 | 0.100 |
| 2 | 0.154 | 0.640 | 0.190 |
| 4 | 0.284 | 0.870 | 0.344 |
| 8 | 0.487 | 0.983 | 0.570 |
| 16 | 0.737 | 0.9997 | 0.815 |
| 64 | 0.995 | 1.000 | 0.999 |

- **The small model catches up by sampling.** R15 passes R110's single written-out attempt at $k = 5$: $1 - 0.9^5 = 0.410$ against 0.400. Five R15 attempts cost $5 \times 870{,}985{,}728 = 4.35$ GFLOPs, two-thirds of one R110 attempt's 6.62 (step 3). At exactly matched FLOPs R15 gets 7.6 attempts, and pass@7 is 0.522.
- **That is coverage, not a submitted answer.** It is cashed only if the right attempt can be picked out: by the key here, by something weaker in step 12 and Part 4. Part 5 prices the whole trade.

The estimator on step 2's tally (R110 direct, $c = 20$ of $n = 256$):

| $k$ | unbiased | plug-in | formula at $p = 0.08$ |
|---:|---:|---:|---:|
| 1 | 0.0781 | 0.0781 | 0.080 |
| 4 | 0.2792 | 0.2777 | 0.284 |
| 16 | 0.7389 | 0.7279 | 0.737 |
| 64 | 0.9976 | 0.9945 | 0.995 |

- **On P\*, the two estimates differ by at most 0.011**, because 20 successes leave little room for error.
- **The bias shows on a hard problem.** Take one from step 10's set with $p = 0.004$, near its 8th percentile. In 36% of 256-draw experiments it never succeeds once. Averaged over many such experiments:

| $k$ | true pass@$k$ | unbiased estimator, average | plug-in, average |
|---:|---:|---:|---:|
| 16 | 0.062 | 0.062 | 0.060 |
| 64 | 0.226 | 0.226 | 0.203 |
| 256 | 0.642 | 0.642 | 0.477 |

*In the repo: `reasoning/passk.py` — `pass_at_k` (the product form) and `coverage_curve`, its average over a set of problems (build Stage 4).*

---

## Step 9 — The limit, and where zeros come from

> **Dial:** 2 · **Verifier needed:** yes

### Why

Re-sittings help only if the student sometimes writes the right answer. If each sitting has any positive chance, the board eventually sees a right one. The chance that all $k$ fail is $(1-p)^k$, which shrinks by the same factor with every sitting. If the chance is exactly zero, no number of sittings helps. Exercise 1 asks for this prediction before reading. This step checks it.

How can an answer's probability be exactly zero? Not from the model itself. Its softmax gives every vocabulary entry a positive probability, however small, and temperature rescales those probabilities without making any of them zero. Zeros come from **truncation**, which deletes whole sets of tokens before each draw (step 2's refresher). In the exam hall it is an examiner who lets the student write only one of a short list of favourite answers. That can help: cutting a long tail of junk answers raises the chance of the right one, if the right one is on the list. If it is not on the list, it can never be written.

### Operation

$$
1 - \text{pass@}k = (1-p)^k = e^{\,k \ln(1-p)} \;\xrightarrow{\;k \to \infty\;}\; 0 \quad \text{if and only if } p > 0; \qquad p = 0 \;\Rightarrow\; \text{pass@}k = 0 \ \text{ for every } k
$$

$$
k_{50} = \left\lceil \frac{\ln 2}{-\ln(1 - p)} \right\rceil \;\approx\; \frac{0.69}{p} \quad \text{for small } p
$$

$$
\text{after truncation to a kept set } K: \qquad p_K(a) = \begin{cases} p(a) \big/ \sum_{b \in K} p(b) & a \in K \\ 0 & a \notin K \end{cases}
$$

### Terms

- $e^{k \ln(1-p)}$ — the failure chance written as an exponential: it falls by the constant factor $1 - p$ per attempt, a **geometric decay**
- $k_{50}$ — the number of attempts at which pass@$k$ first reaches one half; $\lceil \cdot \rceil$ rounds up to a whole number
- $\ln(1-p) \approx -p$ — true for small $p$, which gives the $0.69/p$ form: the attempts needed scale like one over the success rate
- **kept set** $K$ — the tokens truncation allows at one step: a fixed number of the most probable under top-$k$ (2 in the example), or the smallest set whose probabilities reach the threshold under top-$p$
- **renormalised** — the kept probabilities divided by their total, so they again sum to 1
- **zero for a completion** — a completion's probability is the product of its tokens' probabilities, so it is zero if any of its tokens is outside its step's kept set. A problem's $p$ is zero only if *every* correct completion contains such a token. For a one-token answer there is exactly one correct completion, and its first token is the answer

### If removed

- **Without the limit**, "enough samples solve anything" stays a slogan. It is true exactly for problems with $p > 0$, and the samples needed grow like $1/p$.
- **Without the truncation rule**, a sampler setting chosen to make single answers look cleaner can silently cap coverage. Problems whose answer falls outside the kept set get $p = 0$, and dial 2 measured under that setting measures the setting.

### Example

The attempts needed for even odds, on P\*:
- R110, direct ($p = 0.08$): $\ln 2 / 0.0834 = 8.31$, so 9 attempts.
- R110, written-out ($p = 0.40$): $1.36$, so 2 attempts.
- R15, written-out ($p = 0.10$): $6.58$, so 7 attempts.

Truncation applied to R110's direct answer, a single token, using step 2's shares (56: 0.238, 74: 0.133, 66: 0.078, 65: 0.070, 47 other values: 0.480):

| sampler | kept answers (their total share) | $p(66)$ after renormalising | pass@4 | pass@16 | pass@$k$, $k \to \infty$ |
|---|---|---:|---:|---:|---:|
| temperature 1, no truncation | all | 0.080 | 0.284 | 0.737 | 1 |
| top-$p$ 0.5 | 56, 74, 66, 65 (0.519) | $0.078 / 0.519 = 0.150$ | 0.479 | 0.926 | 1 |
| top-$p$ 0.3 | 56, 74 (0.371) | 0 | 0 | 0 | 0 |
| top-$k$ 2 | 56, 74 | 0 | 0 | 0 | 0 |

- **Top-$p$ 0.5 helps.** It cuts the 47 scattered answers, 66 survives inside the kept set, $p$ nearly doubles, and pass@16 rises from 0.737 to 0.926.
- **Top-$p$ 0.3 and top-$k$ 2 destroy coverage.** They keep only the two commonest wrong answers, so P\* is out of reach for good, at every $k$. This is exercise 1's answer: with zero probability on the correct first token, pass@$k$ is 0 for all $k$, and no budget of samples changes it.
- **Temperature never does this.** Below 1 it sharpens the distribution toward 56 and lowers $p(66)$, but never to zero.

*In the repo: `reasoning/passk.py::k_for_coverage`. The truncation rows are `reasoning/sampler.py::estimate_p` run with `top_k` or `top_p` set (build Stage 4).*

---

## Step 10 — From one problem to a set: the shape of the curve

> **Dial:** 2 · **Verifier needed:** yes

### Why

An exam paper has many questions, and the student's chance differs from question to question. Re-sittings clear the easy questions within a few sittings, because each one's chance of staying unanswered falls geometrically. What is still unanswered after many sittings is almost entirely the near-impossible questions. So the fraction of the paper left unsolved after $k$ sittings is set by how many near-impossible questions the paper contains. It depends on the **left tail** of the distribution of per-question chances, not on their average.

The simpler design is to average the per-question chances first and then apply step 8's formula, and it fails mechanically. Averaging first treats the paper as one question of average difficulty, whose failure falls geometrically. A paper with a tail of near-impossible questions does not behave that way: its failure falls as a power of $k$, far more slowly. At moderate $k$ the two predictions of the fraction left unsolved differ by more than a factor of twenty.

### Operation

$$
C(k) = \frac{1}{|S|} \sum_{x \in S} \text{pass@}k(x) = 1 - \mathbb{E}_x\big[(1 - p(x))^k\big], \qquad F(k) = 1 - C(k)
$$

$$
\text{if } p \sim \mathrm{Beta}(\alpha, \beta): \qquad F(k) = \frac{B(\alpha,\ \beta + k)}{B(\alpha, \beta)} \;\approx\; \frac{\Gamma(\alpha + \beta)}{\Gamma(\beta)}\, k^{-\alpha} \quad \text{for } k \gg \alpha + \beta
$$

$$
\log F(k) \;\approx\; \log \frac{\Gamma(\alpha+\beta)}{\Gamma(\beta)} \;-\; \alpha \log k \qquad \text{: a straight line of slope } -\alpha \text{ on log–log axes}
$$

> **Guided derivation — the power law from the Beta tail.** Write the failure as an average against the Beta density:
> $$F(k) = \int_0^1 (1-p)^k\, \frac{p^{\alpha-1}(1-p)^{\beta-1}}{B(\alpha,\beta)}\, dp = \frac{1}{B(\alpha,\beta)} \int_0^1 p^{\alpha-1}(1-p)^{\beta+k-1}\, dp = \frac{B(\alpha,\ \beta+k)}{B(\alpha,\beta)}.$$
> Using $B(a, b) = \Gamma(a)\Gamma(b)/\Gamma(a+b)$ and cancelling $\Gamma(\alpha)$:
> $$F(k) = \frac{\Gamma(\alpha+\beta)}{\Gamma(\beta)} \cdot \frac{\Gamma(\beta+k)}{\Gamma(\alpha+\beta+k)}.$$
> Two steps remain. Take the logarithm of the second ratio and apply Stirling's approximation to each Gamma, with $z = k + \beta$ and $z = k + \alpha + \beta$. Then keep the terms that survive as $k \to \infty$. The result is $\Gamma(\beta+k)/\Gamma(\alpha+\beta+k) \sim k^{-\alpha}$, so $F(k) \approx [\Gamma(\alpha+\beta)/\Gamma(\beta)]\, k^{-\alpha}$. The closure is in the module's close file.

### Terms

- $S$, $|S|$ — the problem set and its size, here 200
- $C(k)$ — the set's **coverage**: the average over its problems of pass@$k$
- $F(k)$ — the set's failure: the fraction of problems no attempt has solved
- $\mathbb{E}_x$ — the average over the problems in the set
- $\mathrm{Beta}(\alpha, \beta)$ — a distribution on $[0, 1]$ with density $p^{\alpha-1}(1-p)^{\beta-1} / B(\alpha, \beta)$ and mean $\alpha / (\alpha + \beta)$. Here it is the declared spread of per-problem success rates *(toy; Stage 5 measures the real one)*
- $\alpha$ — the left-tail shape. Near $p = 0$ the density behaves like $p^{\alpha - 1}$, so $\alpha < 1$ piles problems up near zero chance, without bound as $p \to 0$: a **heavy left tail**
- $\beta$ — the right-tail shape; near $p = 1$ the density behaves like $(1-p)^{\beta-1}$
- $B(a, b)$ — the Beta function, $\int_0^1 p^{a-1}(1-p)^{b-1}\,dp$: the constant that makes the density integrate to 1
- $\Gamma(z)$ — the Gamma function, the continuous extension of the factorial: $\Gamma(n) = (n-1)!$ for whole $n$, and $\Gamma(\tfrac12) = \sqrt{\pi}$
- **Stirling's approximation** — the large-$z$ expansion $\ln \Gamma(z) = (z - \tfrac12)\ln z - z + \tfrac12 \ln 2\pi + O(1/z)$
- $\approx$, $\sim$ — approximately equal for large $k$; $f \sim g$ means $f/g \to 1$
- **power law** — a function of the form $c\,k^{-\alpha}$; its exponent $\alpha$ is the slope on log–log axes
- **log–log axes** — both axes logarithmic: power laws become straight lines, and a geometric decay curves steeply down

### If removed

- **Without the set-level view, the curve's shape has no explanation.** One problem gives geometric decay, yet sets of problems give power laws. The difference is the reason the curve keeps rising slowly for a long time instead of saturating.
- **Averaging $p$ first overstates coverage at every $k > 1$.** On the set below it predicts 99.0% at $k = 16$ where the real figure is 72.8%. A cost model fed the first number buys samples that do nothing.
- **Without $\alpha$**, two models' curves cannot be compared. A smaller $\alpha$ means a heavier tail and a shallower curve, so each extra sample buys less.

### Example

The declared sets *(toy)*, 200 problems each, placed at the quantiles $(i - \tfrac12)/200$ of the distribution so that the toy curves are exactly reproducible:
- **R110, written-out:** $p \sim \mathrm{Beta}(0.5, 1.5)$, mean 0.250.
  - 12.5% of the problems have $p < 0.01$, and the hardest has $p = 3.9 \times 10^{-6}$.
  - P\* ($p = 0.40$) sits at the 75th percentile.
- **R15, written-out:** $p \sim \mathrm{Beta}(0.3, 2.7)$, mean 0.100. P\* ($p = 0.10$) sits at the 70th percentile.

For R110, the prefactor is $\Gamma(2)/\Gamma(1.5) = 1/0.8862 = 1.128$:

| $k$ | coverage $C(k)$ | failure $F(k)$ | power law $1.128\,k^{-0.5}$ | average first: $1 - 0.75^k$ |
|---:|---:|---:|---:|---:|
| 1 | 0.250 | 0.750 | 1.128 | 0.250 |
| 4 | 0.508 | 0.492 | 0.564 | 0.684 |
| 16 | 0.728 | 0.272 | 0.282 | 0.990 |
| 64 | 0.860 | 0.140 | 0.141 | 1.000 |
| 256 | 0.930 | 0.070 | 0.071 | 1.000 |
| 1,024 | 0.965 | 0.035 | 0.035 | 1.000 |

- **Every fourfold increase in $k$ halves the failure**, once $k$ is past about 16: 0.272, 0.140, 0.070, 0.035. That is a slope of $-0.5$. Measured between $k = 16$ and $k = 256$, the slope is $-0.487$.
- **The power law is a large-$k$ law.** It is within 4% of the exact failure from $k = 16$ on, and meaningless at $k = 1$, where 1.128 is not a probability.
- **Averaging first is wrong by a factor of 27 in failure at $k = 16$:** it predicts 0.010 unsolved against the real 0.272.
- **The smaller model's curve is shallower.** For R15 the prefactor is $\Gamma(3)/\Gamma(2.7) = 2/1.545 = 1.295$ and the slope is $-0.3$. Its failure is 0.541 at $k = 16$ and 0.245 at $k = 256$, a measured slope of $-0.286$. At $k = 256$ R15 covers 0.755 of its set, against R110's 0.930. Its heavier tail means each extra sample buys it less.

*In the repo: `reasoning/curve.py` — `declared_set` (the quantile sets) and `beta_failure` (the exact ratio, computed through log-Beta functions) (build Stage 5).*

---

## Step 11 — The empirical shape and a fitted law

> **Dial:** 2 · **Verifier needed:** yes

### Why

The exam board has paid for 256 sittings of every question. It wants to know what 4,096 would buy, or how many it would take to clear 99% of the paper, without paying to find out. That needs a law fitted to the sittings already marked, and there are two kinds of fit.
- **Fit the curve.** Plot the measured coverage on axes where it is a straight line, and extend the line.
- **Fit the questions.** Estimate the distribution of per-question chances from each question's tally, then compute the curve from step 10's formula at any $k$.

The simpler designs both fail. Measuring further fails on cost: the curve flattens slowly, so each further tenfold increase in $k$ costs ten times the last. Extending the curve by eye fails because the curve is not straight on ordinary axes.

The published picture has both kinds of fit.
- **Brown and colleagues (2024)** found that coverage grows smoothly with $k$ over four orders of magnitude across coding, mathematics and formal proofs, and fitted it with an exponentiated power law. On SWE-bench Lite, a set of real software issues checked by their test suites, one open model went from 15.9% of issues solved with one sample to 56% with 250. The best single-attempt result at the time was 43%.
- **Schaeffer and colleagues (2025)** explained the shape as step 10 does: each problem's failure falls exponentially, and the aggregate power law comes from a heavy left tail of per-problem success rates. They report that fitting the distribution forecasts the exponent with a tenth of the relative error of fitting the curve, or equivalently with two to four orders of magnitude less sampling. That is their claim, measured on their suites.

### Operation

$$
\text{curve fit (Brown et al.):} \qquad \log C(k) \approx a\,k^{-b}, \quad a < 0,\ b > 0 \qquad \Longleftrightarrow \qquad \log\!\big(-\log C(k)\big) = \log(-a) - b\,\log k
$$

The second form is a straight line in $(\log k,\ \log(-\log C))$, fitted by least squares to the measured points.

$$
\text{distribution fit (Schaeffer et al.):} \qquad \Pr(c_x = c) = \binom{n}{c} \frac{B(c + \alpha,\ n - c + \beta)}{B(\alpha, \beta)}, \qquad (\hat\alpha, \hat\beta) = \arg\max_{\alpha, \beta} \sum_{x \in S} \log \Pr(c_x)
$$

$$
\hat F(k) = \frac{B(\hat\alpha,\ \hat\beta + k)}{B(\hat\alpha, \hat\beta)} \quad \text{at any } k
$$

For large $k$, $-\log C = -\log(1 - F) \approx F$, so the curve fit's $b$ tends to the distribution's $\alpha$: both fits estimate the same exponent.

### Terms

- **exponentiated power law** — coverage written as $e$ raised to a power law in $k$; the negative log of coverage falls as $k^{-b}$
- $a$, $b$ — the fitted constants: $b$ is the exponent, $a$ sets the level
- **least squares** — the line that minimises the summed squared vertical distances to the measured points
- $c_x$ — problem $x$'s count of correct answers among its $n$ draws
- **beta-binomial** — the distribution of a count when $p$ is first drawn from $\mathrm{Beta}(\alpha, \beta)$ and the count then from $n$ draws at that $p$. Its formula is the one above
- **maximum likelihood** — choosing the parameters under which the observed counts are most probable
- $\hat\alpha$, $\hat\beta$, $\hat F$ — the fitted values, and the failure they predict
- **extrapolation** — using a fit at $k$ beyond the largest measured
- **the unseen tail** — problems with $p$ below about $1/n$ usually score 0 of $n$, so their exact rates cannot be measured with $n$ draws. Yet those rates decide $C(k)$ for $k$ much larger than $n$

### If removed

- **Without a fitted law**, every budget question needs the experiment it was meant to avoid.
- **Without the distributional view**, a fitted curve is a description with no mechanism. A change of slope, from a new model or a new task, has no explanation. Schaeffer and colleagues traced earlier deviations from power-law scaling to models whose success rates had no heavy tail.
- **Without the unseen-tail caveat**, an extrapolation is read as a measurement.

### Example

Simulated draws stand in for the reader's checkpoint here *(toy; random seed 6; Stage 5 draws them from the real model)*: 256 draws for each of the 200 problems of R110's set, then the measured curve by step 8's estimator.

| $k$ | measured $C(k)$ | curve fit | exact (declared set) |
|---:|---:|---:|---:|
| 1 | 0.251 | 0.241 | 0.250 |
| 4 | 0.508 | 0.509 | 0.508 |
| 16 | 0.724 | 0.726 | 0.728 |
| 64 | 0.854 | 0.859 | 0.860 |
| 256 | 0.935 | 0.930 | 0.930 |

- **The curve fit**, over $k = 1, 2, 4, \ldots, 256$: $a = -1.422$, $b = 0.538$.
- **The distribution fit:** $\hat\alpha = 0.493$, $\hat\beta = 1.471$, against the declared 0.5 and 1.5.
- **What 256 draws cannot see.** Thirteen of the 200 problems scored 0 of 256. Their true rates run from $3.9 \times 10^{-6}$ to 0.011, and 16 problems in the set have $p < 1/256$. From 256 draws, nothing distinguishes a problem with $p = 10^{-5}$ from one with $p = 0$.

The two fits, extrapolated:

| | curve fit | distribution fit | exact |
|---|---:|---:|---:|
| $C(4{,}096)$, 16× beyond the data | 0.984 | 0.982 | 0.982 |
| $k$ for $C = 0.90$, inside the data | 127 | 132 | 126 |
| $k$ for $C = 0.99$, 50× beyond the data | 10,026 | 14,257 | 12,731 |

- **Inside the data**, the fits agree with each other and with the truth to within 5%.
- **Sixteen times beyond it**, both predict $C(4{,}096)$ within 0.002.
- **Fifty times beyond it**, they disagree by 40% about the $k$ needed for 99%, and only the declared set says which is closer. On a real model there is no declared set: the far tail is unseen, and every extrapolation assumes its shape continues.

**Where the curve flattens.** This is objective 4's question, and part of it is open.
- **Zeros cap it.** If a fraction $z$ of problems have $p = 0$, from step 9's truncation or because the model cannot reach them, coverage can never exceed $1 - z$. The curve bends over to a horizontal line.
- **The tail must keep its shape.** The power law holds only while the tail continues the same way toward smaller $p$. The published curves span about four orders of magnitude, and whether they continue beyond that is unknown. `[CONTESTED]`
- **Coverage needs a key to cash.** Selection without one flattens much earlier: step 12 shows a vote doing so, and Part 4 a learned verifier. In Brown and colleagues' runs, majority vote and reward models plateaued beyond several hundred samples while coverage kept rising.

*In the repo: `reasoning/curve.py` — `fit_power_law`, `fit_beta_binomial`, `predict_coverage` (build Stage 5).*

---

## Step 12 — Selection without a key: majority vote

> **Dial:** 2 · **Verifier needed:** no

### Why

Coverage counts a question as solved if any sitting is right, and finding that sitting takes a marker with the key. Without the key, the board must still submit one answer. The cheapest rule is a show of hands: submit the answer written most often. It needs no model and no training, only a way to tell whether two answers are the same, which the final-answer parser gives for numbers.

The idea is that wrong answers scatter while right answers agree. Two independent sittings that both go wrong usually go wrong differently. Two that go right reach the same number.

It fails when one wrong answer is more common than the right one. That is a **systematic error**, such as a carry the student habitually drops. Then every extra sitting makes the vote more confidently wrong.

### Operation

$$
\hat y_{\text{maj}} = \arg\max_{a} \sum_{j=1}^{k} \mathbb{1}\big[\mathrm{final}(y_j) = a\big], \qquad \text{ties broken uniformly at random}
$$

$$
\text{maj@}k(x) = \Pr\big[\hat y_{\text{maj}} = y^\star\big] \;\xrightarrow{\;k \to \infty\;}\; \begin{cases} 1 & \text{if } y^\star \text{ is the single most probable final answer} \\ 0 & \text{if some wrong answer is more probable than } y^\star \end{cases}
$$

$$
\lim_{k \to \infty} \text{maj@}k(S) = \text{the fraction of problems whose most probable answer is the key} \;\le\; \lim_{k \to \infty} C(k)
$$

### Terms

- $y_1, \ldots, y_k$ — the $k$ attempts; $\mathrm{final}(y_j)$ is attempt $j$'s parsed final answer (step 1)
- $\arg\max_a$ — the answer value $a$ with the most votes
- $\hat y_{\text{maj}}$ — the submitted answer
- **maj@$k$** — the probability that a vote over $k$ attempts returns the key; maj@1 is $p$
- **mode** — a problem's most probable final answer
- **self-consistency** — majority vote over chains of thought, the name Wang and colleagues gave it
- **systematic error** — a wrong answer produced more often than scattered mistakes would be; here, a dropped carry
- **weighted vote** — each vote multiplied by a score; it needs a scorer, which is Part 4's subject

### If removed

- **Without a selection rule**, coverage cannot be cashed when there is no key.
- **Without the limit**, majority vote looks as though it scales with $k$ as coverage does. It converges to a fixed number per problem: 1 where the key is the mode, 0 where it is not.
- **Without answers that can be compared exactly, there is no vote.** Open-ended outputs such as proofs or essays need some notion of "the same answer". For code, behaviour on test inputs can stand in.

### Example

A toy answer model for R110's written-out attempts at P\*: 66 with probability 0.40, 56 (carry dropped in $8 + 7$) with 0.24, and the remaining 0.36 spread over so many values that no two attempts agree.

| $k$ | maj@$k$ on P\* | pass@$k$ on P\* |
|---:|---:|---:|
| 1 | 0.400 | 0.400 |
| 3 | 0.473 | 0.784 |
| 9 | 0.724 | 0.990 |
| 33 | 0.877 | 1.000 |
| 129 | 0.989 | 1.000 |

- **The vote converges to 66, slowly.** 66 is the mode (0.40 against 0.24), but it takes 33 attempts to reach 0.877.
- **The direct answer is the opposite case.** There 56 has share 0.238 against 66's 0.078 (step 2), so the vote converges to 56 and maj@$k \to 0$: worse than one attempt. Writing the working turned a systematic error into a minority one.

The whole set, with the same answer model on each problem: the commonest wrong answer has probability $0.4(1 - p)$ and the rest scatter. The key is the mode when $p > 0.4(1-p)$, that is when $p > 2/7 = 0.286$, which holds for 35.5% of the set.

| $k$ | maj@$k$ on the set | coverage $C(k)$ | coverage − vote |
|---:|---:|---:|---:|
| 1 | 0.250 | 0.250 | 0 |
| 3 | 0.284 | 0.453 | 0.169 |
| 9 | 0.366 | 0.648 | 0.281 |
| 33 | 0.360 | 0.807 | 0.448 |
| 129 | 0.355 | 0.901 | 0.546 |

- **The vote plateaus by $k \approx 9$ at the 0.355 limit, then sags slightly.** Problems with $p < 2/7$ that a small vote sometimes won by luck are lost once the vote is large.
- **Coverage keeps rising.** At $k = 129$ the difference is 0.546 of the set: what a perfect key would add to the vote. Part 4 names this the coverage–selection gap and asks how much of it a learned verifier recovers.
- **The published shape is the same.** On grade-school word problems, a 540-billion-parameter model scored 56.5% with one greedy chain of thought and 74.4% with a vote over 40 sampled chains. At hundreds of samples, votes plateau while coverage does not (step 11).

*In the repo: `reasoning/select.py` — `majority_vote`, and `maj_at_k`, estimated by drawing votes from the $n$ measured answers (build Stage 6).*

---

## Step 13 — Search: scoring partial attempts

> **Dial:** 2 and 3 · **Verifier needed:** yes, a scorer of complete or partial attempts

### Why

Best-of-$N$ lets every sitting run to the end, then marks the scripts and submits the best. If a sitting goes wrong on its first line, everything written after it is wasted. A supervisor who checks each line as it is written could stop bad sittings early and spend the saved sheets on continuing the good ones. That is **search**: score partial attempts, and spend further samples only where the score is promising.

Search needs something best-of-$N$ does not: a scorer of partial attempts. For arithmetic the scorer is exact, since each line can be recomputed. For most tasks it is a learned model, and search then pushes hard against that model's mistakes. Whether the gain survives that is the contested part of this step.

### Operation

$$
\text{best-of-}N: \qquad \hat y = \arg\max_{j \le N}\ s(x, y_j); \qquad \text{with } s = V \text{ exact: } \Pr[\text{success}] = \text{pass@}N
$$

**Beam search.** Each attempt is a sequence of steps. Keep $w$ partial attempts. At each step, extend each by $M$ sampled next steps, score the extensions with $s_{\text{step}}$, and keep the top $w$. Stop when the kept attempts have final answers.

**Tree search.** Keep the whole tree of partial attempts. Choose which one to extend next by its score, and back up from dead ends.

For a two-step chain with an exact step check and $w = 1$:

$$
\Pr[\text{success}] = \big(1 - (1 - q_1)^M\big)\,\big(1 - (1 - q_2)^M\big)
$$

### Terms

- $s(x, y)$ — a scorer of complete attempts: the exact verifier $V$, or a learned verifier (the system section)
- **best-of-$N$** — draw $N$ complete attempts and submit the highest-scoring one
- **step** — one line of working; here, one operation and its result
- $s_{\text{step}}$ — a scorer of partial attempts. A learned one is a **process reward model** (PRM). A learned scorer of complete attempts only is an **outcome reward model** (ORM). Part 4 trains and compares the two
- $w$ — the **beam width**, the number of partial attempts kept; $M$ — samples drawn per kept attempt per step
- $q_1$, $q_2$ — the chance that one sampled step is correct, given a correct prefix
- **Tree of Thoughts** — tree search in which the model itself proposes next steps and rates partial states
- **Monte Carlo tree search** (MCTS) — tree search that scores a node by sampling completions from it, or by asking a learned **value model**, a network trained to estimate the chance of success from a partial state. It is the method behind AlphaGo
- **over-optimisation** — search finding attempts a learned scorer rates highly but which are wrong. The harder search pushes against the scorer, the more of its errors it finds

### If removed

- **Without search**, every token after an attempt's first mistake is wasted. Problems whose steps can be checked cheaply leave a large gain unused: 0.962 against 0.784 at equal tokens in the example below.
- **Without the scorer requirement stated**, search looks free. Its gain is bounded by how good the step scorer is, and a learned step scorer is a target that search will exploit.

### Example

R110's written-out attempt at P\* has three six-token pieces:
- step A, ` 58 + 27 = 85.`
- step B, ` 85 - 19 = 66.`
- the closing ` The answer is 66.` with end-of-text.

A toy split of its 0.40 success rate: step A is right with $q_1 = 0.6$, step B is right after a correct step A with $q_2 = 2/3$, and the closing always repeats step B's result. That gives $0.6 \times 2/3 = 0.40$. Each step is checked exactly by recomputing its line, so this is search with an exact step scorer, the best case for search.

| method, at a 54-token budget | tokens | rounds | P(correct answer submitted) |
|---|---:|---|---:|
| one attempt | 18 | 1 | 0.400 |
| best-of-3, exact final check | 54 | 1 | $1 - 0.6^3 = 0.784$ |
| beam, $w = 1$, $M = 4$, exact step check | $24 + 24 + 6 = 54$ | 3, synchronised | $(1 - 0.4^4)(1 - (1/3)^4) = 0.962$ |

- **Search wins here** because a wrong step A costs 6 tokens rather than 18, and the check is exact.
- **It pays in two ways.** Every branch must finish a step before scoring, a synchronisation point per step that a batching server handles badly. And it needs a step scorer, which outside arithmetic, code with tests and formal proofs is a learned model.

The published record:

| study | setting | finding |
|---|---|---|
| Yao et al. 2023, Tree of Thoughts | Game of 24, GPT-4 | chain of thought 4.0%; majority over 100 chains 9.0%; best of 100 chains with an exact check 49%; tree search with the model rating its own partial states, breadth 5: 74% |
| Snell et al. 2024 | MATH competition problems, PaLM 2-S\* | beam search against a learned step scorer beat best-of-$N$ at small budgets and on medium and hard questions; on the hardest, every method struggled. At large budgets best-of-$N$ caught up, and on easy questions beam search over-optimised the scorer. Choosing the method by question difficulty nearly matched best-of-$N$ with up to 4× less compute, not counting the cost of estimating difficulty |
| DeepSeek-AI 2025, R1 | training a reasoning model | a learned step scorer and Monte Carlo tree search both listed as unsuccessful attempts. Steps were hard to define and the learned scorer was reward-hacked. The token-level search space was exponentially larger than chess's and the value model hard to train; tree search could help at inference with a pre-trained value model, but did not improve the model through self-search |

**Why the simple methods mostly won.** `[CONTESTED]`
- **What deployed systems do.** As far as their makers have disclosed, the reasoning models of 2025–26 spend their test-time compute mainly as one long sampled chain, with independent parallel samples at the highest settings. o3's high-compute ARC-AGI run drew 1,024 samples per task against 6 in its efficient run. Neither is an explicit tree of scored steps.
- **Three mechanical reasons.**
  - Parallel samples need no synchronisation and batch perfectly (step 14).
  - They need no step scorer.
  - A reinforcement-trained long chain already does inside one sequence what search does across many: try, check, back up. The model acts as its own step scorer (step 7's "Wait").
- **The case against.** Where an exact, cheap step check exists, as in formal proofs, games and code with tests, explicit search still pays. The Tree of Thoughts and Snell results stand. Whether learned step scorers can be made robust enough for search at scale is open.

*In the repo: `reasoning/select.py::best_of_n` (build Stage 7, with the learned verifier). Beam and tree search are not built; the beam row above is the formula.*

---

## Step 14 — Parallel samples at the server

> **Dial:** 2 · **Verifier needed:** no

### Why

Reading the question aloud separately to each of 256 students in the hall wastes 255 readings. Better to read it once to the whole hall. Each answer sheet starts as a shared copy of the question, and gets a page of its own only when its student starts writing on it. That is the parallel sampler: one prefill, then $k$ decodes over shared cache blocks, run together as one batch.

There are two simpler designs.
- **$k$ separate requests, one after another.** That is $k$ prefills and $k \times O$ sequential passes. At batch 1 on the Mac, 256 attempts at P\* take 24.9 s.
- **$k$ separate requests, batched together.** One pass per token serves all of them, but the prompt's prefill arithmetic and its cache are still paid $k$ times.

> **Refresher — from M5 (steps 13, 17 and 33): blocks, batches and shared prefixes.** The paged cache stores each sequence's keys and values in fixed blocks of 16 positions. A block table locates them, and each block has a reference count. `fork` starts a new sequence pointing at another's blocks. Nothing is copied until a sequence writes into a shared block that is only partly full; that block is then copied first, which is **copy-on-write**. So only full blocks stay shared. A decode pass over a batch of sequences reads the weights once for all of them, so its arithmetic grows with the batch while its weight traffic does not, and batching moves decode off the overhead and bandwidth ceilings. Prefix caching keeps the full blocks of a common prompt prefix across requests, and providers bill such cache hits at a fraction of the input price.

### Operation

$$
F_{\text{shared}}(k) = F_{\text{pass}}(P \text{ from } 0) + k \sum_{j=0}^{O-2} F_{\text{pass}}(1 \text{ at } P + j), \qquad F_{\text{separate}}(k) = k\, F_{\text{attempt}}
$$

$$
F_{\text{separate}}(k) - F_{\text{shared}}(k) = (k - 1)\, F_{\text{pass}}(P \text{ from } 0)
$$

$$
\text{blocks}_{\text{shared}}(k) = \Big\lfloor \frac{P}{b} \Big\rfloor + k \left( \Big\lceil \frac{P + O - 1}{b} \Big\rceil - \Big\lfloor \frac{P}{b} \Big\rfloor \right), \qquad \text{blocks}_{\text{separate}}(k) = k \Big\lceil \frac{P + O - 1}{b} \Big\rceil
$$

$$
t(k) \approx t_{\text{prefill}} + \sum_{j=0}^{O-2} \max\!\Big( \frac{F_j}{\Pi},\ \frac{B_j}{W},\ N^{\text{ops}}_j\, t_{\text{op}} \Big), \qquad F_j = k\, F_{\text{pass}}(1 \text{ at } P + j)
$$

### Terms

- $F_{\text{shared}}$, $F_{\text{separate}}$ — FLOPs for $k$ attempts with one shared prefill, and with $k$ prefills; $F_{\text{pass}}$ and $F_{\text{attempt}}$ are step 3's
- **the first output token** — the prefill pass ends with one distribution over the first output token, and the $k$ first tokens are $k$ draws from it, at no extra pass
- $b$ — the block size, 16 positions
- $\lfloor P/b \rfloor$ — the prompt's full blocks, the only ones that stay shared; $\lfloor \cdot \rfloor$ rounds down
- $\lceil (P + O - 1)/b \rceil$ — the blocks one attempt fills; the last output token is never written to the cache (step 3's refresher)
- $t_{\text{prefill}}$ — the time of the one prefill pass
- $\Pi$, $W$ — the Mac's peak FLOP rate and memory bandwidth at M5's estimates: $4.0 \times 10^{12}$ FLOP/s at 32-bit precision and 273 GB/s `[ESTIMATE]`
- $B_j$ — bytes moved by decode pass $j$: the weights once, plus every sequence's cache read three times by this build's gather-then-attend (M5 step 13)
- $N^{\text{ops}}_j$, $t_{\text{op}}$ — the operations pass $j$ launches, and about 7 µs per launch `[ESTIMATE]`; at batch 1 this is step 3's overhead term
- **`n`** — the parameter of OpenAI's Chat Completions interface that returns several completions from one request

### If removed

- **Without a shared prefill**, $k$ attempts pay for $k$ readings of the prompt. That is 44% of the arithmetic of 256 attempts at P\*, and almost all of it when the prompt is much longer than the answers.
- **Without batching**, attempts run one after another and the Mac pays about 771 launches per token per attempt: 24.9 s instead of about 0.3 s.
- **Without block sharing**, a long shared prompt's cache is stored $k$ times instead of once.

### Example

256 written-out attempts at P\* by R110, with $P = 14$ and $O = 18$.

**Arithmetic.**

| | FLOPs |
|---|---:|
| separate prefills: $256 \times 6{,}615{,}859{,}200$ | 1,693,659,955,200 |
| one shared prefill: $2{,}945{,}556{,}480 + 256 \times 3{,}670{,}302{,}720$ | 942,543,052,800 |
| saved: $255 \times 2{,}945{,}556{,}480$ | 751,116,902,400 (44.3%) |

Here 2,945,556,480 is the prefill's share of step 3's attempt, and 3,670,302,720 the share of its 17 decode passes.

**Memory.**
- **P\* shares nothing.** The 14-token prompt fills less than one 16-position block, so $\lfloor 14/16 \rfloor = 0$ blocks stay shared. The first decode writes position 14 into the shared, partly filled block 0, and copy-on-write gives each attempt its own copy.
- Each attempt fills $\lceil 31/16 \rceil = 2$ blocks. That is 512 blocks of 1,310,720 bytes, 671 MB at 32-bit precision, with or without sharing.
- **A longer prompt would.** M5's request R, with its 128-token prompt, fills 8 blocks exactly. 256 forks of it would hold those 8 blocks once, saving $8 \times 255 = 2{,}040$ blocks, or 2.67 GB.

**Time on the Mac** `[ESTIMATE]`, at M5's ceilings:

| plan | pass | what binds | time |
|---|---|---|---:|
| one at a time, batch 1 | $256 \times 97.15$ ms (step 3) | launches | 24.87 s |
| batched, separate prefills | one pass over 256 prompts of 14 tokens, each attended on its own: 39,803 launches | launches | 278.6 ms |
| | 17 decode passes at batch 256 | arithmetic | 234.9 ms |
| | **total** | | **513.5 ms** |
| batched, shared prefill | one 14-token prefill, 772 launches | launches | 5.4 ms |
| | first decode, with 255 copy-on-writes: 8,947 launches | launches | 62.6 ms |
| | 16 more decode passes, about 13.8 ms each | arithmetic | 221.1 ms |
| | **total** | | **289.1 ms** |

- **Batching is the big win:** 48× on its own (24.87 s to 514 ms), 86× with the shared prefill. At batch 256 a decode pass is bound by its 55 GFLOPs of arithmetic, not by its 787 launches, and the 256 attempts cost 1.13 ms each instead of 97 ms.
- **Sharing the prefill saves another 224 ms**, 44% of the batched time. The build attends each prompt in its own operations, so 256 separate prefills launch 39,803 of them; their 754 GFLOPs of arithmetic alone would take 188.5 ms.
- **The first decode after the fork is the slowest pass.** The build copies each of the 255 shared blocks one layer at a time, 32 launches per copy, so `count_kernels` measures 8,947 launches against 787. A fused copy would be one launch.

**On a hosted API.** If each of the 256 attempts is its own request, the bill counts $256 \times 14 = 3{,}584$ input tokens and $256 \times 18 = 4{,}608$ output tokens.
- **Output dominates.** At the 1 : 5 input-to-output price ratio of the hosted models priced in Part 5, output is 87% of the bill.
- **A shared prompt saves the other 13%.** OpenAI's `n` returns all 256 completions from one request. It bills the generated tokens of every completion, and reported usage counts the prompt once.
- **Anthropic's Messages API documents no equivalent**, so 256 attempts are 256 requests. A 14-token prompt is far below the 512 tokens a prompt must reach before Anthropic's current models will cache it.
- **For reasoning models the output share is higher still**, since their hidden working is billed as output (step 7).

*In the repo: `reasoning/sampler.py::sample_n` — one prefill, `PagedKVCache.fork` per attempt, batched `forward_step` decodes (build Stage 1).*

---

*Part 3 ends with the second dial priced and its ceiling located. With an answer key, coverage of R110's set climbs as a power law, from 0.25 at one attempt to 0.93 at 256, for about 1.1 ms of Mac time per batched attempt. Without a key, a vote stops near 0.36. More than half the set lies between the two, and that is what a verifier is worth. Part 4 asks which verifiers can claim it.*


---

# Part 4 — Dial 3: verification and selection (steps 15–19)

Part 3 measured what $k$ attempts *contain*. This part measures what can be *submitted*. Step 15 shows that the verifier caps every selection rule and sorts domains by what their verifiers cost. Step 16 derives the ceiling an error-prone checker imposes, whatever the number of attempts. Steps 17 and 18 build the two kinds of learned verifier: one that scores finished attempts, one that scores each step. Step 19 puts every selector on the same attempts and measures the gap between what is there and what gets picked.

```mermaid
flowchart LR
    A[k attempts at P*] --> E[exact key]
    A --> C[checker that passes<br/>some wrong answers]
    A --> L[learned verifier:<br/>score, keep the top]
    A --> M[majority vote]
    E --> R1[submits a right one<br/>whenever one exists]
    C --> R2[plateaus at a ceiling<br/>set by its error rate]
    L --> R3[rises, peaks,<br/>then falls]
    M --> R4[plateaus where the<br/>commonest answer is right]
```

## Step 15 — Why the verifier binds

> **Dial:** 3 · **Verifier needed:** this step is about which one

### Why

The exam board submits one script per question. Whatever rule picks it, it cannot submit a right script that no sitting wrote. So every selection rule's accuracy is at most the coverage of step 10. With the answer key, the board finds a right script whenever one exists, and selection equals coverage. Without the key, the rule decides how much of the coverage is cashed. That is why the verifier, not the student, sets how far re-sitting goes.

The second reason re-sitting pays at all is that **marking is cheaper than writing**. Checking 66 against a key takes a glance; writing the working took the whole sitting. Where checking is cheap and reliable, the board can afford hundreds of sittings and a mark on each. Where checking costs as much as writing, or can be fooled, the second dial loses most of its value.

The simplest alternative is to let the student mark their own scripts, and it fails for a mechanical reason. The student who drops the carry in $8 + 7$ also accepts a dropped carry when checking, because the same weights make both judgements. The errors of a self-check are correlated with the errors it is meant to catch. Using large models as graders of other models is M7's subject.

### Operation

$$
\text{for any selection rule } \sigma: \qquad \Pr\big[\sigma(y_1, \ldots, y_k) = y^\star\big] \;\le\; \Pr\big[\exists\, j \le k : \mathrm{final}(y_j) = y^\star\big] = \text{pass@}k
$$

$$
\text{with an exact verifier: equality, by submitting any accepted attempt}
$$

$$
\text{a verifier } \hat V \text{ is described by:} \qquad q = \Pr\big[\hat V = 1 \mid \text{wrong}\big], \qquad r = \Pr\big[\hat V = 0 \mid \text{right}\big], \qquad v = \text{cost of one check}
$$

### Terms

- **selection rule** $\sigma$ — anything that turns $k$ attempts into one submitted answer: a verifier, a scorer's top pick, a vote
- **oracle** — a selector that always submits a correct attempt when one exists; its accuracy is pass@$k$. An exact verifier is an oracle for its domain
- $q$ — the **false-positive rate**: the chance the verifier accepts a wrong attempt
- $r$ — the **false-negative rate**: the chance it rejects a right one
- $v$ — the cost of one check, in the same units as an attempt's cost $c$ (FLOPs, seconds or dollars); Part 5 adds it to every attempt
- **formal verifier** — a program that checks a proof step by step against the rules of a logic. A **proof assistant** such as Lean accepts a proof only if every inference is valid
- **execution feedback** — running a candidate, such as compiling code and running its tests, and returning the outcome. Used once at the end it is a verifier; returned to the model mid-task it is a tool loop, which is M8's
- **unit tests** — small programs that call the candidate on chosen inputs and compare its outputs with expected ones. They check only the behaviour they cover
- **generator–verifier asymmetry** — for many problems, checking a candidate answer is far cheaper than producing one; the cost asymmetry that makes repeated sampling pay
- **guessable answer space** — answers drawn from a small set, such as four options or the integers 0–999, so that a random answer passes an exact key with noticeable probability

### If removed

- **Without the bound**, coverage reads as accuracy. "The model solves 93% of the set at $k = 256$" is true only with a key. Without one, step 12's vote submits the right answer on 35% of the set.
- **Without the cost asymmetry**, there is no reason to expect the second dial to pay. Sampling 256 times and checking each costs about 256 attempts only because each check is nearly free.
- **Without the domain table below**, results from arithmetic, where an exact key comes with every problem, get carried over to writing and advice, where nothing checks an answer cheaply.

### Example

The check on P\* is to parse about 50 characters and compare one integer with 66. That is at most a few thousand machine operations, against 6.6 billion FLOPs for the written-out attempt it checks (step 3). In this domain $q = 0$ for the final answer, $r$ is the parser's failure rate, and $v \approx 0$. Selection equals coverage: on R110's set, 0.930 at $k = 256$, at no meaningful extra cost.

Where cheap verifiers exist:

| domain | the verifier | cost per check | false positives | what to watch |
|---|---|---|---|---|
| generated arithmetic (this chapter) | parse, compare with the generator's key | microseconds | none on the answer | the working is not checked; step 18 checks it |
| competition maths with integer answers | compare with a published key | microseconds | none on the answer, but right answers reached by wrong working pass | at very large $k$, lucky guesses count as coverage |
| multiple choice | compare the letter | microseconds | a random guess passes 1 time in 4 | a model that guesses at random reaches coverage $1 - 0.75^{16} = 0.990$ at $k = 16$; coverage means nothing here |
| code with tests | run the tests | seconds of central processing unit (CPU) time | wrong programs that the tests do not exercise | weaker models produce more of these (step 16) |
| formal proofs | a proof assistant checks every step | seconds to minutes | none, relative to the formal statement | whether the formal statement says what was meant |
| games and puzzles (Game of 24, Sudoku) | apply the rules | microseconds | none | — |
| agent tasks in a sandbox | inspect the environment's final state | seconds | whatever the state check misses | M8 |
| open-ended writing, advice, research synthesis | no exact check: learned scorers, model graders, people | comparable to generating, or more | high, and correlated with the generator's own errors | M7 |

- **The pattern.** The second dial pays in the top half of the table and mostly does not in the bottom row.
- **What has the cheap verifier.** Problems whose answers are machine-checkable are where the reasoning models of step 7 were trained: DeepSeek-R1's rewards were rule-based checks of final answers and of code against test cases. Their reported gains are concentrated there. Brown and colleagues make the same point: where answers can be checked automatically, as in coding and formal proofs, rising coverage turns directly into solved tasks.

*In the repo: the exact verifier is `reasoning/tasks.py::verify_final` (build Stage 0). The table's other rows are not built.*

---

## Step 16 — Imperfect verifiers and the ceiling

> **Dial:** 3 · **Verifier needed:** yes, and its error rate sets the ceiling

### Why

Suppose the marker sometimes passes a wrong script. The board's rule is to keep re-sitting until a script passes, then submit it. More sittings raise the chance that some script passes. They do not change *which kind* of script tends to pass. Each sitting is right with chance $p$, and each wrong one slips through with chance $q$, so a passed script is right with a probability fixed by $p$ and $q$ alone. Given enough sittings, the board almost surely submits a passed script, and its accuracy stops at that probability: the **ceiling**.

The ceiling is lowest for the weakest student. A student who is usually wrong writes many wrong scripts, and each is another chance for the marker to slip. When $p$ is small next to $q$, most passed scripts are wrong ones.

### Operation

The rule: submit an attempt chosen at random from those the verifier accepts; if none of the $k$ is accepted, abstain, which counts as unsolved.

$$
a = p\,(1 - r) + (1 - p)\,q
$$

$$
\Pr[\text{right} \mid \text{accepted}] = \frac{p\,(1-r)}{p\,(1-r) + (1-p)\,q} \;\equiv\; \text{ceiling}
$$

$$
\text{acc}(k) = \text{ceiling} \times \big(1 - (1 - a)^k\big) \;\xrightarrow{\;k \to \infty\;}\; \text{ceiling}; \qquad \text{for } p \ll q: \ \text{ceiling} \approx \frac{p}{q}
$$

With a cost for wrong answers, utility $+1$ for right, $-\lambda$ for wrong and 0 for abstaining:

$$
U(k) = \big(1 - (1-a)^k\big)\big(\text{ceiling} - \lambda\,(1 - \text{ceiling})\big), \qquad \text{summed over a set's problems}
$$

### Terms

- $a$ — the **acceptance rate**: the chance one attempt is accepted, right or wrong
- **ceiling** — the accuracy the rule approaches as $k$ grows; it does not depend on $k$
- $1 - (1-a)^k$ — the chance at least one of $k$ attempts is accepted
- $\equiv$ — "defined as"
- **resampling**, or **rejection sampling** — drawing attempts until one passes a check
- **abstain** — return no answer; counted here as unsolved, and worth 0 in the utility
- $\lambda$ — how many times worse a wrong answer is than no answer, relative to the gain from a right one
- $U(k)$ — the expected utility per problem. Problems whose ceiling is below $\lambda/(1+\lambda)$ contribute negatively, more so as $k$ grows, so the best $k$ over a set can be finite

### If removed

- **Without the ceiling**, a checker that makes mistakes seems to inherit the exact verifier's rising curve. It plateaus instead, and the plateau is lower for weaker models.
- **Without the $p/q$ form**, the claim that "a small model sampled enough times matches a large one" looks like a matter of budget. With any $q > 0$ it is false whenever the small model's ceiling is below the large model's single-attempt accuracy.
- **Without the utility**, the right number of samples looks like "as many as can be afforded". With a cost for wrong answers it can be small.

### Example

A checker with $q = 0.05$ and $r = 0$ *(toy)*: it never rejects a right answer, and passes one wrong answer in twenty. On P\*:

| | $p$ | acceptance $a$ | ceiling | acc(1) | acc(4) | acc(16) | acc(64) |
|---|---:|---:|---:|---:|---:|---:|---:|
| R110, direct | 0.08 | 0.126 | 0.635 | 0.080 | 0.264 | 0.561 | 0.635 |
| R110, written-out | 0.40 | 0.430 | 0.930 | 0.400 | 0.832 | 0.930 | 0.930 |
| R15, written-out | 0.10 | 0.145 | 0.690 | 0.100 | 0.321 | 0.633 | 0.690 |

- **Each row stops at its ceiling.** For R110 written-out, $0.40 / 0.43 = 0.930$ is reached by $k = 16$, and further attempts add nothing.
- **R15 cannot catch up.** With unlimited attempts it reaches 0.690 on P\*, below R110's 0.930. It still beats one R110 attempt (0.400), but only because P\* is fairly easy for it.

Across R110's set, each problem has its own ceiling:

| $k$ | coverage (exact key) | accuracy with the $q = 0.05$ checker |
|---:|---:|---:|
| 1 | 0.250 | 0.250 |
| 4 | 0.508 | 0.486 |
| 16 | 0.728 | 0.636 |
| 64 | 0.860 | 0.667 |
| 256 | 0.930 | 0.668 |

- **The set's ceiling is 0.668**, the average of the per-problem ceilings. It is dragged down by the 28% of problems with $p < q$, whose ceilings are below about one half: most of their accepted attempts are wrong.
- **The ceiling moves with $q$:** 0.826 at $q = 0.01$, and 0.477 at $q = 0.2$.
- **With a cost for wrong answers, fewer attempts are better.** At $\lambda = 1$, where a wrong answer costs as much as a right one gains, utility per problem is 0.212 at $k = 1$, peaks at 0.405 at $k = 9$, and falls to 0.336 at $k = 256$. The extra attempts mostly add accepted wrong answers on the hardest problems.

The published case is code. Stroebl, Kapoor and Narayanan used benchmarks whose unit tests have limited coverage as the checker, and stronger test suites to find the false positives. They found that weaker models produce false positives at higher rates. No amount of resampling let a weak model reach the single-attempt accuracy of a sufficiently strong one. Once false positives carried a cost, the best number of attempts was often under 10.

*In the repo: `reasoning/select.py` — `noisy_verifier`, `select_accepted`, `verifier_ceiling`, checked against these closed forms (build Stage 6).*

---

## Step 17 — Learned outcome verifiers

> **Dial:** 3 · **Verifier needed:** a learned one

### Why

Where there is no key at test time, the board can train a marker. Show it thousands of scripts that were marked with the key, on practice questions, and it learns what right scripts tend to look like. On a new question it reads each script, gives it a score, and the board submits the top-scoring one. The marker needs no key for the new question, only practice questions like it. This is **best-of-$N$ with a learned verifier**.

Reading a finished script is cheaper in time than writing it. The marker reads all of the script's tokens in one pass, as a prefill does, while the student wrote them one pass per token. In arithmetic the two cost about the same FLOPs, because both touch every token once, but the reading is one sequential pass instead of eighteen.

The marker can be fooled, and best-of-$N$ goes looking for the scripts that fool it. Among a handful of scripts, the top score is usually a right one. Among hundreds, the top score is increasingly likely to be one of the rare wrong scripts the marker rates above every right one: a working that is all correct except a slip in the last line, say. That is **over-optimisation** again, with search at test time playing the part that training played in M4.

The simpler designs both fail.
- **Ask the generator whether its answer is right.** At R110's scale the judgement is close to chance, and its errors are the generator's own (step 15).
- **Submit the attempt the generator itself rates most probable.** That is the mode, which on P\*'s direct answer is the wrong 56 (step 2).

> **Refresher — from M4 (steps 8 and 24): the reward model and over-optimisation.** M4's reward model is a copy of the language model with its vocabulary-sized output head replaced by a **scalar head**: one linear map from the last position's hidden state to a single number. It was trained on human preference pairs. It is accurate near the responses it was trained on and an extrapolation elsewhere. Optimising against it finds the places where its score is high by mistake: **over-optimisation**, the proxy's score rising while the quality it was meant to track falls. M4 met it in training, where a policy learned to exploit a lenient verifier.

### Operation

$$
s_\phi(x, y) = \sigma\big(w^\top h_{\text{last}}(x \oplus y) + b\big)
$$

$$
\mathcal{L}(\phi) = -\,\mathbb{E}_{(x, y)}\Big[\,V \log s_\phi(x, y) + (1 - V) \log\big(1 - s_\phi(x, y)\big)\Big], \qquad V = V(y^\star, y), \ x \text{ from the training split}
$$

$$
\text{best-of-}N: \qquad \hat y = \arg\max_{j \le N}\ s_\phi(x, y_j)
$$

$$
F_{\text{score}}(y) = F_{\text{pass}}(P + O \text{ tokens from } 0) \text{ with a scalar head}, \qquad t_{\text{score}} = \text{one pass}
$$

### Terms

- $s_\phi(x, y)$ — the verifier's score for attempt $y$ at prompt $x$: its estimated probability that $y$ is right
- $\phi$ — the verifier's parameters: a copy of R110 plus the scalar head, $w$ and $b$
- $h_{\text{last}}(x \oplus y)$ — the final-layer hidden state at the last position of prompt and attempt together, a vector of width $d = 640$
- $\sigma$ — the logistic function $1/(1 + e^{-z})$, which maps any number into $(0, 1)$
- $\mathcal{L}$ — the **binary cross-entropy**: the negative log-probability the verifier gives to each label. Minimising it makes the scores calibrated probabilities
- $V$ — the label, from the exact verifier, on R110's own attempts at training-split problems. The labels are free in this domain because the key exists at training time; they mark the final answer only
- **outcome reward model** (ORM) — a learned verifier of whole attempts, trained on final-answer labels. This is Cobbe and colleagues' method
- **AUC** (area under the receiver operating characteristic curve) — the probability that a randomly chosen right attempt scores above a randomly chosen wrong one: 0.5 is chance, 1 is perfect
- **convincing wrong attempt** — a wrong attempt the verifier scores like a right one, or higher
- $F_{\text{score}}$ — FLOPs to score one attempt: every token once, as a prefill; the scalar head costs $2d$ FLOPs instead of $F_{\text{head}}$

### If removed

- **Without a learned verifier**, the only selector without a key is the vote, which stops at the share of problems where the commonest answer is right (step 12).
- **Without the cost arithmetic**, a verifier the size of the generator looks as though it doubles the time per attempt. In FLOPs it does about double the cost. In time it adds one pass per attempt, against eighteen for generating it.
- **Without over-optimisation**, best-of-$N$ looks monotone in $N$, and a deployment would sample as many attempts as it can afford and get worse answers for it.

### Example

The toy verifier *(declared; Stage 7 trains the real one and prints its AUC)*: right attempts score $\mathcal{N}(+1, 1)$ on the logit scale and ordinary wrong ones $\mathcal{N}(-1, 1)$. Two percent of wrong attempts are convincing and score $\mathcal{N}(+2, 1)$. These convincing ones carry correct working with a slip in the final line. Its AUC is 0.91.

Sixteen written-out attempts at P\* by R110, as drawn:

| # | final answer | what the working shows | $V$ | score |
|---:|---:|---|:-:|---:|
| 1 | 66 | the chain of step 4 | 1 | 1.6 |
| 2 | 56 | carry dropped: ` 58 + 27 = 75.` | 0 | −1.2 |
| 3 | 66 | correct | 1 | 0.7 |
| 4 | 74 | borrow mishandled: ` 85 - 19 = 74.` | 0 | −0.4 |
| 5 | 56 | carry dropped | 0 | −1.6 |
| 6 | 66 | correct | 1 | 2.1 |
| 7 | 47 | wrong operand copied: ` 85 - 38 = 47.` | 0 | −0.9 |
| **8** | **68** | **both steps correct, then ` The answer is 68.`** | **0** | **2.4** |
| 9 | 66 | correct | 1 | 1.1 |
| 10 | 56 | carry dropped | 0 | −0.6 |
| 11 | 65 | off by one: ` 85 - 19 = 65.` | 0 | −1.4 |
| 12 | 66 | correct | 1 | 0.3 |
| 13 | 56 | carry dropped | 0 | −1.9 |
| 14 | 104 | wrong operation: ` 85 + 19 = 104.` | 0 | −2.2 |
| 15 | 66 | correct | 1 | 1.4 |
| 16 | 63 | ` 58 + 27 = 82. 82 - 19 = 63.` | 0 | −0.2 |

- **Best-of-4** (attempts 1–4) submits attempt 1, scored 1.6: right.
- **Best-of-8 and best-of-16** submit attempt 8, scored 2.4: wrong. The verifier read two correct steps and missed the copying slip.
- **The vote over all 16 is right.** Six 66s beat four 56s. The exact key is right too: six of the sixteen are 66.
- **This draw is unlucky, not typical.** A set of 16 attempts contains a convincing wrong one with probability $1 - (1 - 0.6 \times 0.02)^{16} = 0.18$.

Averaged over draws, best-of-$N$ by this verifier:

| $N$ | 1 | 4 | 16 | 32 | 64 | 256 |
|---|---:|---:|---:|---:|---:|---:|
| P\* | 0.400 | 0.771 | 0.896 | 0.885 | 0.859 | 0.789 |
| R110's set | 0.250 | 0.450 | 0.582 | 0.603 | 0.596 | 0.526 |

- **Over-optimisation, measured.** On P\* accuracy peaks at 0.896 near $N = 16$, then falls as larger samples more often contain a convincing wrong attempt. Across the set it peaks at 0.603 near $N = 32$ and falls to 0.526 by $N = 256$.
- **The useful $N$ for a learned verifier is where its curve peaks**, far below where coverage stops rising.

What scoring costs, with the verifier the same size as R110:

| | FLOPs | Mac time `[ESTIMATE]` |
|---|---:|---:|
| generate one written-out attempt (step 3) | 6,615,859,200 | 97.15 ms, 18 passes |
| score one attempt: 32 positions in one pass | 6,732,514,560 | about 5.4 ms, 1 pass |
| generate 16, shared prefill, batched (step 14's method) | 61,670,400,000 | 102.4 ms |
| score 16, prompt prefilled once, one batched pass | 63,615,528,960 | about 15.9 ms |

- **Scoring costs the same arithmetic as generating:** 1.02× for one attempt, 1.03× for sixteen. In Part 5's cost per attempt, $v \approx c$ for this verifier, against $v \approx 0$ for the key.
- **It costs far less time**, one pass instead of eighteen, because the attempt's tokens are already written.

The published result: Cobbe and colleagues' verifiers chose among 100 sampled solutions to grade-school word problems. A 6-billion-parameter model with verification slightly outperformed a fine-tuned 175-billion-parameter model, a gain they put at about a 30× increase in model size. The decline with too much search has been measured since: Snell and colleagues' beam search over-optimised its learned step scorer on easy questions (step 13), and Stroebl and colleagues' resampling curves bent downward once false positives carried a cost (step 16).

*In the repo: `reasoning/orm.py` — `OutcomeVerifier` (M4's scalar head on R110), `build_orm_data`, `train_orm`, `score`; best-of-$N$ is `reasoning/select.py::best_of_n` (build Stage 7).*

---

## Step 18 — Process reward models

> **Dial:** 3 · **Verifier needed:** a learned one, per step

### Why

The marker of step 17 gives each finished script one mark. A marker who checks each line says *where* a script goes wrong. That catches what the outcome marker missed in attempt 8, a correct-looking working with one bad line. It also catches its mirror image, a right answer reached through wrong working, which a final-answer label rewards. And it is what step 13's search needs: a score for a partial script, so that bad sittings can be stopped early.

The price is the labels. An outcome label comes free from the key. A step label needs someone to judge each line: people, at a high cost per label, or an automatic estimate built from many further sittings. Each line is labelled by how often continuations from it reach the key.

### Operation

$$
s_{\text{step}}(x, y_{\le t}) \approx \Pr\big[\text{a continuation of } y_{\le t} \text{ reaches } y^\star\big]
$$

$$
\text{automatic label: } \hat\ell_t = \frac{1}{M} \sum_{m=1}^{M} V\big(y^\star, y^{(m)}\big), \quad y^{(m)} \sim \pi\big(\cdot \mid x \oplus y_{\le t}\big); \qquad \text{hard label: } \mathbb{1}\big[\hat\ell_t > 0\big]
$$

$$
\text{score of a whole attempt: } \prod_{t} s_{\text{step}}(x, y_{\le t}) \quad \text{or} \quad \min_t\ s_{\text{step}}(x, y_{\le t})
$$

### Terms

- **process reward model** (PRM) — a learned verifier that scores each step of an attempt, as opposed to step 17's outcome reward model
- $y_{\le t}$ — the attempt up to and including step $t$
- $\hat\ell_t$ — the Monte Carlo label for step $t$: the fraction of $M$ sampled continuations from that point whose final answer is right
- **hard label** — the step is marked good if any continuation reaches the key
- $\prod_t$, $\min_t$ — two common ways to combine step scores into one: an attempt is only as good as its weakest step
- **label cost** — what each training label costs to obtain; for people, a skilled judgement per line

### If removed

- **Without process scores**, a verifier can only judge finished attempts, so search cannot prune, and a right answer reached by wrong working is rewarded as though it were sound.
- **Without the label-cost accounting**, process supervision looks strictly better than outcome supervision. It is better per label, but its labels cost far more, and learned step scorers are exactly the scorers search over-optimises (step 13).

### Example

Automatic labels for P\*'s two steps, with $M = 8$ continuations per step, at R110's toy rates from step 13 ($q_1 = 0.6$, $q_2 = 2/3$):
- **After a correct step A**, ` 58 + 27 = 85.`, a continuation reaches 66 with probability $2/3$: about 5 of 8 do, so $\hat\ell \approx 0.67$.
- **After a wrong step A**, ` 58 + 27 = 75.`, almost no continuation reaches 66: $\hat\ell \approx 0$.
- **The cost.** Labelling one attempt takes 8 continuations of 12 tokens from step A and 8 of 6 tokens from step B: 144 tokens of sampling, against the 18 tokens of the attempt itself. That is 8× the generation cost per labelled attempt.

For arithmetic none of this is needed. Each line can be recomputed exactly, so the build checks steps with an exact rule, as step 13's beam did, and trains no process reward model.

The published record:
- **Human labels.** Lightman and colleagues collected 800,000 step-level human labels on 75,000 solutions to 12,000 competition-maths problems. Choosing among 1,860 sampled solutions per problem, on 500 held-out problems, their process reward model solved 78.2%, an outcome reward model 72.4%, and majority voting 69.6%.
- **Automatic labels.** Math-Shepherd labelled steps by continuation, with no human labels. Used as a training reward, it raised an open 7-billion-parameter model on the same competition set from 28.6% to 33.0%; with the same verifier then selecting among that model's samples, to 43.5%.
- **Why DeepSeek-R1 dropped them.** Its authors list a learned step scorer among their unsuccessful attempts (step 13): steps were hard to define, the scorer was reward-hacked, and retraining it complicated the pipeline. An exact outcome reward did not have these problems.

*In the repo: the exact step check is `reasoning/tasks.py::check_steps` (build Stage 0). No process reward model is built.*

---

## Step 19 — The coverage–selection gap

> **Dial:** 3 · **Verifier needed:** the gap measures what each verifier is worth

### Why

Put every marking rule to work on the same sittings. The board with the key gets the coverage. Every other rule gets less, and the difference for each rule is the **coverage–selection gap**: right scripts that were written and not submitted. The gap is zero at one sitting, since there is nothing to choose. It grows with the number of sittings, because coverage keeps rising while every keyless rule plateaus or falls. This is exercise 2's object: the measured curve for the key, and the same attempts selected without it.

### Operation

$$
\text{gap}_\sigma(k) = C(k) - \text{acc}_\sigma(k) \;\ge\; 0
$$

$$
\sigma \in \{\text{exact key},\ \text{checker with } q,\ \text{learned verifier},\ \text{majority vote},\ \text{one attempt}\}, \qquad \text{acc}_{\text{one attempt}}(k) = \bar p \ \text{ for all } k
$$

### Terms

- $\text{gap}_\sigma(k)$ — the fraction of problems where some attempt among $k$ is right but selector $\sigma$ submits a wrong answer or none
- $C(k)$ — coverage (step 10), which is the exact key's accuracy
- $\text{acc}_\sigma(k)$ — selector $\sigma$'s accuracy over the set with $k$ attempts per problem
- $\bar p$ — the set's mean per-attempt success rate; submitting one attempt chosen at random scores this, whatever $k$ is
- **coverage–selection gap** — the field's name for this difference; it is the value of a perfect verifier over a given one

### If removed

- **Without the gap**, coverage curves get reported as capability, and a selector's plateau looks like the model's limit when it is the selector's.
- **Without measuring all selectors on the same attempts**, differences between selectors are confounded with differences between samples.

### Example

All five selectors on R110's set, from steps 10, 12, 16 and 17 *(toy)*:

| $k$ | exact key (coverage) | checker, $q = 0.05$ | learned verifier | majority vote | one attempt |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.250 | 0.250 | 0.250 | 0.250 | 0.250 |
| 4 | 0.508 | 0.486 | 0.450 | 0.313 | 0.250 |
| 16 | 0.728 | 0.636 | 0.582 | 0.366 | 0.250 |
| 64 | 0.860 | 0.667 | 0.596 | 0.357 | 0.250 |
| 256 | 0.930 | 0.668 | 0.526 | 0.354 | 0.250 |

The gaps at $k = 256$ are 0.262 for the checker, 0.403 for the learned verifier and 0.575 for the vote.

- **Each keyless selector fails in its own way.**
  - The checker plateaus at its ceiling (step 16).
  - The learned verifier peaks near $k = 32$ and then falls (step 17).
  - The vote plateaus by $k \approx 9$ at the share of problems whose commonest answer is right (step 12).
- **The useful $k$ depends on the selector.** The checker gains nothing past about 64, though it never declines. The learned verifier is best near 32, the vote near 9. With the key, Part 5's costs decide where to stop.
- **This is why the verifier binds.** At $k = 256$ the attempts contain right answers to 93% of the set. What gets submitted is anywhere from 35% to 93%, depending only on the selector.
- **The published gaps have the same shape.**
  - On Game of 24, the best of 100 chains under an exact check scored 49% where the vote over the same 100 scored 9% (step 13).
  - In Brown and colleagues' runs, coverage kept rising past several hundred samples while majority vote and reward-model selection plateaued.

*In the repo: `reasoning/select.py::selection_table` runs every selector on the same Stage 4 attempts and prints this table for the reader's own model (build Stage 7).*

---

*Part 4 ends with the third dial priced. In this chapter's arithmetic the key is exact and free, so selection equals coverage. Everywhere else the verifier caps what repeated sampling can deliver: an error-prone checker at its ceiling, a learned one at its peak, a vote where the commonest answer is right. Part 5 puts prices on attempts and checks and asks when a small model with many attempts is the cheaper way to a solved task.*


---

# Part 5 — The economics (steps 20–23)

Parts 2–4 priced each dial on its own. This part puts them together. Step 20 turns cost per attempt and success rate into cost per solved task. Step 21 finds where a small model sampled many times becomes cheaper than a large one sampled once. Step 22 chooses a whole strategy for one workload, under a latency budget and a penalty for wrong answers. Step 23 follows the argument back to pretraining.

```mermaid
flowchart LR
    C[cost per attempt c<br/>step 3] --> S[cost per solved task]
    V[cost per check v<br/>steps 15, 17] --> S
    P[success per attempt p<br/>step 2] --> S
    S --> X{small model, many attempts<br/>vs large model, one}
    X --> W[strategy for a workload:<br/>model, k, selector, schedule]
    L[latency budget<br/>steps 14, 24] --> W
    E[error tolerance<br/>step 16] --> W
```

## Step 20 — Cost per solved task

> **Dial:** all three · **Verifier needed:** yes, to know when to stop

### Why

The exam board does not want sittings. It wants solved questions, and it pays for every sheet and every marking. With the answer key, it can run sittings one at a time and stop at the first one that passes. The expected number of sittings is then one over the chance a sitting is right, and each costs a sheet plus a marking. A cap on sittings does not change the cost per solved question: stopping early on a failed question saves exactly in proportion to the solved questions lost.

The simpler design is to run all $k$ sittings at once, and it overpays. Every sitting after the first right one was paid for and not needed. Running them all at once buys time, because they run side by side (step 14), not money.

Across a whole paper, the hard questions eat the budget. A question that is almost never answered takes every sitting the cap allows and is usually still unsolved at the end.

### Operation

$$
\mathbb{E}[\text{attempts}] = \sum_{j=1}^{K} (1 - p)^{j-1} = \frac{1 - (1-p)^K}{p}, \qquad \Pr[\text{solved}] = 1 - (1-p)^K
$$

$$
\text{sequential, cap } K: \qquad \text{cost per solved} = \frac{(c + v)\ \mathbb{E}[\text{attempts}]}{\Pr[\text{solved}]} = \frac{c + v}{p} \quad \text{for every } K
$$

$$
\text{parallel, } k \text{ at once:} \qquad \text{cost per solved} = \frac{k\,(c + v)}{1 - (1-p)^k} \;\ge\; \frac{c + v}{p}
$$

$$
\text{over a set } S: \qquad \text{cost per solved} = \frac{(c + v) \sum_{x \in S} \frac{1 - (1 - p_x)^K}{p_x}}{\sum_{x \in S} \big(1 - (1 - p_x)^K\big)}
$$

### Terms

- $c$ — the cost of one attempt (step 3), in FLOPs or dollars
- $v$ — the cost of one check (step 15): about 0 for the key, about $c$ for a learned verifier of the generator's size (step 17)
- **sequential** — attempts drawn one at a time, stopping at the first one the verifier accepts
- $K$ — the cap: the most attempts allowed on one problem; when it is reached, the problem is given up as unsolved
- **parallel** — all $k$ attempts drawn at once, whatever the first ones turn out to be
- **cost per solved task** — total spend divided by problems solved. It is the unit that compares strategies spending different amounts
- $(1-p)^{j-1}$ — the chance attempt $j$ is needed at all: the $j - 1$ before it all failed

### If removed

- **Without this step**, strategies are compared by accuracy at a fixed $k$, which says nothing about what the accuracy cost.
- **Without the sequential–parallel distinction**, parallel sampling is charged as if it were cheap. On P\* at $k = 16$ it costs 6.4× the sequential cost per solved task.
- **Without the set-level formula**, the unsolvable tail is invisible. It is where most of the money goes once the cap is large.

### Example

On P\*, with the key ($v \approx 0$):

| | $c$ (GFLOPs) | $p$ | sequential GFLOPs per solved | parallel, $k = 4$ | parallel, $k = 16$ | H100 dollars per solved, sequential |
|---|---:|---:|---:|---:|---:|---:|
| R110, direct | 3.161 | 0.08 | 39.5 | 44.6 | 68.7 | $2.05 \times 10^{-7}$ |
| R110, written-out | 6.616 | 0.40 | 16.5 | 30.4 | 105.9 | $8.56 \times 10^{-8}$ |
| R15, written-out | 0.871 | 0.10 | 8.71 | 10.1 | 17.1 | $4.51 \times 10^{-8}$ |

- **R15 writing its working is the cheapest way to a solved P\*,** half the cost of R110's written-out attempt. Step 21 asks why.
- **Parallel sampling multiplies the cost** most for the model that needs it least. R110 written-out solves P\* in 2.5 attempts on average, so 16 at once wastes most of them.

Across R110's set, written-out, sequential with cap $K$:

| cap $K$ | solved | mean attempts per problem | GFLOPs per solved | share of attempts spent on problems left unsolved | parallel, $k = K$: GFLOPs per solved |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.250 | 1.00 | 26.5 | 0.750 | 26.5 |
| 4 | 0.508 | 2.92 | 38.1 | 0.674 | 52.1 |
| 16 | 0.728 | 7.24 | 65.7 | 0.601 | 145.3 |
| 64 | 0.860 | 16.2 | 124.3 | 0.553 | 492.2 |
| 256 | 0.930 | 34.2 | 243.1 | 0.527 | 1,821.8 |

- **The cost per solved task rises with the cap**, though for each single problem it does not. Each extra solved problem comes from further down the tail, where $p$ is small and $1/p$ is large.
- **Over half the attempts go to problems that are never solved**, even at $K = 256$.
- **Parallel sampling at $k = 256$ costs 7.5× the sequential cost** for the same coverage.

*In the repo: `reasoning/cost.py` — `cost_per_solved` (single problem, both schedules) and `set_cost_per_solved` (build Stage 8).*

---

## Step 21 — The crossover: small model, many attempts, against large model, one

> **Dial:** 2 and 3 · **Verifier needed:** yes, for the small model

### Why

Two students sit the same paper. The strong one sits each question once, and the board takes the answer. The weak one is cheaper per sheet and is re-sat until the key passes a script. The weak student is the cheaper way to a solved question when their cost per sitting, marking included, divided by their chance of success, is below the strong student's cost per sitting divided by theirs.

Two things decide it: how much cheaper each sitting is, and how much less often it succeeds. On one question that is a single inequality. On a paper, the answer depends on how much of the paper must be solved. The weak student's chance falls away faster on the hard questions, so their cost per solved question climbs faster as the target rises.

### Operation

For one problem, big model sampled once against small model sampled until verified:

$$
\frac{c_s + v}{p_s} < \frac{c_b}{p_b} \quad\iff\quad \frac{p_s}{p_b} > \frac{c_s + v}{c_b}, \qquad v_{\max} = \frac{p_s}{p_b}\, c_b - c_s
$$

Over a set, for a target solved fraction $T$: for each model choose the smallest cap $K$ with $\Pr[\text{solved}] \ge T$, then compare step 20's set-level cost per solved.

### Terms

- $c_b$, $p_b$ — cost per attempt and success rate of the big model, sampled once
- $c_s$, $p_s$ — the same for the small model, sampled sequentially until the verifier accepts
- $v$ — the small model's cost per check; the big model is not checked, since it submits its single answer
- $v_{\max}$ — the dearest verifier with which the small model still wins
- $T$ — the target fraction of the set to solve
- **crossover** — the point, in cost ratio or in target, where the two strategies cost the same per solved task

### If removed

- **Without the inequality**, "a small model sampled many times can beat a large one" is a slogan. With it, it is a ratio to check: success ratio against cost ratio.
- **Without the verifier's cost in it**, the small model appears to win whenever it is cheap. A learned verifier as large as the big model reverses the result (example below).
- **Without the set-level comparison**, a win on one problem is taken for a win on the workload. The workload's target decides.

### Example

**On P\*,** with R110 written-out as the big model and R15 written-out as the small:
- **The ratios.** The cost ratio is $c_s/c_b = 870{,}985{,}728 / 6{,}615{,}859{,}200 = 0.132$, and the success ratio is $p_s/p_b = 0.10/0.40 = 0.25$.
- **With the key** ($v \approx 0$), $0.25 > 0.132$, so R15 wins: 8.71 GFLOPs per solved against 16.5, 1.9× cheaper.
- **With a learned verifier the size of R110,** $v = 6.73$ GFLOPs per check (step 17), R15 costs $(0.871 + 6.733)/0.10 = 76.0$ GFLOPs per solved, and R110 wins by 4.6×. The small model wins only if a check costs under $v_{\max} = 0.25 \times 6.616 - 0.871 = 0.783$ GFLOPs, 12% of an R110 attempt.
- **What the comparison leaves out.** R15 needs 10 attempts on average: about 0.62 s at batch 1 on the Mac, against 0.10 s for R110's one attempt. And R110's single attempt submits a wrong answer 60% of the time, while R15 sampled until verified never does.

**Across the sets,** with problems paired by difficulty rank (the $i$-th hardest for R110 is the $i$-th hardest for R15) *(toy)*:
- **Problem by problem**, R15 wins on 61.5% of them.
- **For the workload**, it depends on the target:

| target solved | R110: cap, solved, GFLOPs per solved | worst-case Mac time | R15: cap, solved, GFLOPs per solved | worst-case Mac time | cheaper |
|---:|---|---:|---|---:|---|
| 0.24 | 1, 0.250, 26.5 | 0.10 s | 4, 0.257, 11.9 | 0.25 s | R15 |
| 0.45 | 3, 0.453, 34.7 | 0.29 s | 16, 0.459, 21.0 | 0.99 s | R15 |
| 0.60 | 7, 0.607, 46.7 | 0.68 s | 48, 0.600, 37.3 | 2.96 s | R15 |
| 0.70 | 13, 0.701, 60.1 | 1.26 s | 129, 0.700, 66.2 | 7.95 s | R110 |
| 0.75 | 20, 0.755, 72.5 | 1.94 s | 238, 0.750, 96.2 | 14.7 s | R110 |

The worst-case time is the cap times one attempt at batch 1, sequentially.

- **The crossover is at a target of about 67%**: about 55 GFLOPs per solved for both, with caps of about 11 for R110 and 95 for R15.
- **Below it the small model is cheaper; above it the large one is.** R15's heavier tail (step 10) means the last problems it must solve are ones it almost never gets right.
- **The small model is always slower** at the same target, because its cheapness is spent on more sequential attempts.

**A priced pair** *(illustrative: list prices checked 2026-11-13; success rates and token counts declared, not measured)*:
- **The prices.** Claude Opus 5.5 costs \$4 per million input tokens and \$20 per million output tokens. Claude Haiku 5.5 costs \$0.10 and \$0.50.
- **The task.** A coding task with a 3,000-token prompt and a test suite that costs \$0.0005 per run.
  - The large model writes 2,000 output tokens, thinking included, and succeeds with $p_b = 0.50$.
  - The small model writes 3,000 and succeeds with $p_s = 0.10$.
- **One attempt each.** $c_b = 3{,}000 \times \$4/10^6 + 2{,}000 \times \$20/10^6 = \$0.052$, and $c_s = 3{,}000 \times \$0.10/10^6 + 3{,}000 \times \$0.50/10^6 = \$0.0018$.
- **The test.** $(c_s + v)/c_b = 0.0023/0.052 = 0.044$, and $p_s/p_b = 0.2$. The small model wins: \$0.023 per solved task against \$0.104, 4.5× cheaper. It would still win with $p_s$ as low as $0.50 \times 0.044 = 0.022$.
- **The test suite is not an exact key.** At step 16's $q = 0.05$, only 69% of the small model's accepted solutions are right, so a truly solved task costs \$0.033. The 31% that pass the tests wrong carry a cost of their own.

Published results have the same shape. Brown and colleagues found that five samples from a cheaper open model solved more SWE-bench Lite issues, at lower API cost, than one sample from either of two frontier models. Snell and colleagues found, at matched FLOPs, that test-time compute on a small model beat a model about 14× larger on easy and medium questions. On the hardest questions, the larger pretrained model was preferable.

*In the repo: `reasoning/cost.py` — `crossover` (the inequality and $v_{\max}$) and `cost_at_target` (the set-level table) (build Stage 8).*

---

## Step 22 — Choosing a strategy under a budget

> **Dial:** all three · **Verifier needed:** depends on the strategy

### Why

A real exam board has a deadline per question, a penalty for a wrong answer and a price list. It must choose:
- the student
- how many sittings
- whether they sit one after another or all at once
- the marking rule
- whether to hand in nothing when unsure

Steps 14 and 16 supply the two tools. Step 14 gives the time a strategy takes, and step 16 the value of a strategy that sometimes answers wrong. Choosing is then a search over a small table.

The obvious design, "the most sittings the budget allows, with the best marker available", fails as soon as wrong answers carry a cost. Step 16 showed the value of more attempts falling past a point. It also fails when the deadline rules out sitting one after another, which is the only schedule that stops early and cheaply.

One refinement changes the result: giving each question its own number of sittings. Questions whose ceiling is high deserve many. Questions where most passed scripts would be wrong deserve none, and the board does better to abstain without trying. That requires knowing in advance which questions are which. This is the **per-difficulty allocation** of Snell and colleagues, and estimating difficulty costs something too.

### Operation

$$
s^\star = \arg\max_{s \in \mathcal{S}} \Big[\, V \cdot \text{acc}(s) - \lambda V \cdot \text{err}(s) - \text{cost}(s) \,\Big] \qquad \text{subject to} \qquad t(s) \le L
$$

$$
s = (\text{generator},\ k,\ \text{schedule},\ \text{selector},\ \text{abstain rule}), \qquad t_{\text{parallel}}(k) \text{ from step 14}, \qquad t_{\text{sequential}} = \text{rounds} \times t(1)
$$

$$
\text{per-difficulty allocation:} \qquad k_x = \begin{cases} k_{\max}(L) & \text{if ceiling}_x > \lambda/(1 + \lambda) \\ 0 \ (\text{abstain}) & \text{otherwise} \end{cases}
$$

### Terms

- $\mathcal{S}$ — the set of strategies considered; $s^\star$ — the best one
- $V$ — the value of a correct answer; $\lambda V$ — the cost of a wrong one (step 16)
- $\text{acc}(s)$, $\text{err}(s)$ — fractions of problems answered right and answered wrong; the rest are abstentions
- $\text{cost}(s)$ — compute or tokens at the workload's prices (steps 3 and 20)
- $L$ — the **latency budget** for one request, end to end
- **schedule** — parallel (all attempts in one batch, step 14) or sequential (one round at a time, stopping early)
- **abstain rule** — when to return no answer: here, when no attempt passes the check
- $k_{\max}(L)$ — the most parallel attempts that fit in $L$
- **per-difficulty allocation** — choosing $k$ per problem from its difficulty, known or estimated

### If removed

- **Without the objective**, each dial is tuned separately, and the settings interact. The best $k$ depends on the selector, the selector on $\lambda$, and the schedule on $L$.
- **Without the latency constraint**, sequential sampling always wins on cost, and a deployment built on it misses its deadlines.
- **Without abstention**, every keyless selector is forced to answer, and at $\lambda = 1$ most of them do worse than saying nothing.

### Example

**The workload W0, "live answers"** *(declared; the build's `workloads.json` holds it with three others, which are exercise 3's)*:
- **Problems.** R110's set, with R15's paired by rank as in step 21.
- **No key at request time.** The available checks are step 16's checker ($q = 0.05$, $r = 0$, negligible cost), step 17's learned verifier (trained on R110's attempts, so paired with R110 only), and the vote.
- **Error tolerance $\lambda = 1$.** A wrong answer costs as much as a right one gains, and abstaining scores 0.
- **Latency budget $L = 150$ ms** end to end on the Mac, one request at a time, its attempts batched together.
- **Prices.** H100 rates. The dearest strategy below costs under $10^{-5}$ dollars a problem, so cost does not bind here, and the decision is about $\lambda$ and $L$.

Latency of $k$ parallel written-out attempts on the Mac, by step 14's method `[ESTIMATE]`:

| $k$ | 1 | 4 | 9 | 16 | 32 | 64 | 128 | 256 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| R110 | 97.2 ms | 99.7 | 100.8 | 102.4 | 106.0 | 113.2 | 149.9 | 289.1 |
| R15 | 61.6 ms | 63.2 | 63.9 | 64.9 | 67.2 | 71.6 | 80.6 | 98.5 |

The table shows two things.
- **Parallel attempts are nearly free in latency up to about 64.** Each batched pass stays launch-bound.
- **Sequential sampling does not fit.** A second round of R110 would bring the total to about 194 ms.

The candidates, scored over the set:

| strategy | latency | right | wrong | utility, $\lambda = 1$ |
|---|---:|---:|---:|---:|
| always abstain | 0 | 0 | 0 | 0 |
| R110, one attempt | 97 ms | 0.250 | 0.750 | −0.500 |
| R110, 9 attempts, majority vote | 101 ms | 0.366 | 0.634 | −0.268 |
| R110, 32 attempts, learned verifier's top pick | 106 + 31 = 137 ms | 0.603 | 0.397 | 0.206 |
| R15, 4 attempts (its best $k$), checker, abstain if none passes | 63 ms | 0.243 | 0.152 | 0.091 |
| **R110, 9 attempts, checker, abstain if none passes** | **101 ms** | **0.591** | **0.187** | **0.405** |
| R110, per-difficulty allocation: 128 attempts where the ceiling exceeds ½, else abstain | 150 ms | 0.610 | 0.115 | 0.496 |

- **The choice is R110, 9 parallel attempts, the checker, and abstention when none passes.** It answers 77.8% of problems, 76% of its answers are right, and it returns in about 101 ms.
- **Answering every time is a loss at this tolerance.** One attempt scores −0.50, and the vote −0.27. The learned verifier scores +0.21 only because it is right more often than wrong.
- **Knowing difficulty in advance is worth +0.09.** With an oracle for each problem's ceiling, spending 128 attempts on the 72.5% of problems whose ceiling exceeds ½ and abstaining on the rest raises the utility to 0.496. A real system has to estimate difficulty, at a cost and with errors, which is Snell and colleagues' setting.
- **R15 loses here** even though step 21 found it cheaper per solved task. With a checker that passes wrong answers, its heavier tail means more of its accepted answers are wrong, and at $\lambda = 1$ they cost as much as right ones gain.

*In the repo: `reasoning/strategy.py` — `evaluate_strategy`, `choose_strategy`; the workloads are in `reasoning/workloads.json` (build Stage 9).*

---

## Step 23 — Inference compute feeds back into pretraining

> **Dial:** all three · **Verifier needed:** no

### Why

A school that knows its students will re-sit every question ten times should train them differently. A cheaper student, sat many times, may beat a dearer one sat once, so the school should spend its training budget on cheaper students drilled for longer. That is M3's inference-aware overtraining argument, with one more multiplier: the number of attempts per task.

> **Refresher — from M3 (steps 9 and 12): compute-optimal and overtrained.** Minimising loss at fixed training compute $C \approx 6ND$ gives about 20 training tokens per parameter, the Chinchilla ratio. Production trains far past it on purpose, which is called **overtraining**, because the lifetime compute $C_{\text{life}} = 6ND + 2ND_{\text{serve}}$ includes serving, which is linear in the parameter count $N$ for every token ever served. A smaller model trained on more tokens pays a little loss and saves on every served token. Llama-3-8B was trained on about 1,875 tokens per parameter, roughly 90× the Chinchilla ratio.

### Operation

With $k$ attempts per task, the serving term multiplies:

$$
C_{\text{life}} = 6ND + 2N \cdot k \cdot D_{\text{serve}}
$$

### Terms

- $k$ — attempts per served task, or more generally the test-time multiplier on tokens served
- $D_{\text{serve}}$ — tokens served per attempt summed over the model's lifetime (M3 step 12)
- **Train-to-Test (T²) scaling laws** — Roberts and colleagues' joint optimisation of model size, training tokens and the number of inference samples under one end-to-end budget

### If removed

- **Without this link**, pretraining and test-time compute are optimised by different teams against different budgets. The model trained is then the wrong size for the way it will be used.

### Example

On the running example: step 21's crossover says R15 sampled until verified is the cheaper route to two-thirds of the set, and $k$ multiplies R15's serving cost. Had R15's size been chosen knowing it would be sampled 10–100 times per task, the argument says it should have been smaller still, or trained longer. This chapter does not measure that, since the build does not retrain M3's ladder.

The published result: Roberts and colleagues (2026) fit T² laws across eight downstream tasks. They found that once inference cost is counted, the optimal pretraining choices shift far into the overtraining regime, well outside the range of standard pretraining scaling suites. They confirmed it by pretraining heavily overtrained models in the forecast region, and found that the result survives post-training.

---

*Part 5 ends with the economics in one inequality and one table. With an exact key, the small model is the cheaper way to a solved problem until the target climbs into its heavy tail, about two-thirds of this set. With an imperfect checker and a cost for wrong answers, the best strategy is a modest number of parallel attempts and the discipline to abstain. Part 6 turns to what that does to the server.*

---

# Part 6 — At the serving layer (steps 24–25)

A reasoning model decides for itself how long to write. This part follows that one fact into the serving system of M5. Step 24 traces it into latency and the bill. Step 25 traces it into the cache, the scheduler, and the attempt count of sequential sampling.

```mermaid
sequenceDiagram
    participant U as User
    participant S as Server
    participant M as Reasoning model
    U->>S: request, effort or budget, max_tokens
    S->>M: prefill, then the first token
    loop hidden working, length chosen by the policy
        M->>M: one decode pass per thinking token
    end
    M->>S: visible answer tokens
    S->>U: answer (first visible token after all thinking)
    S->>U: bill: input + thinking + answer tokens
```

## Step 24 — A reasoning budget makes output length random

> **Dial:** 1 · **Verifier needed:** no

### Why

The clock on the wall is set by the number of marks the student writes. A student who decides how much working to write, question by question, finishes at a time nobody can schedule in advance. The bill is per mark, so it cannot be known in advance either. A reasoning model is that student. Its output length is a random quantity, set by its trained policy and the problem. An effort or budget setting moves the distribution of lengths, and a hard cap cuts it off. An attempt cut off before its answer is a failure.

The simpler picture treats output length as a property of the request, fixed and known, as M5 did for R's 64 tokens. For a reasoning model that picture fails: the same request can take 40 tokens or 400, and the user waiting for the first visible token waits for all the hidden ones first.

> **Refresher — from M5 (steps 1 and 16): the request's clocks.** Time to first token (TTFT) runs from arrival to the first output token. Time per output token (TPOT) is the mean gap between output tokens after that. End-to-end latency is $\text{TTFT} + (O - 1)\cdot\text{TPOT}$ for $O$ output tokens. A service-level objective (SLO) states latency targets for a percentile of requests: p90 is the value 90% of requests come in under, and p99 the value 99% do. At batch 1 on the Mac, each R110 pass here is overhead-bound at about 5.4 ms `[ESTIMATE]`.

### Operation

$$
t_{\text{e2e}} = \text{TTFT} + (O - 1)\,\text{TPOT}, \qquad O \sim \mathcal{D}(\text{policy},\ x,\ \text{effort})
$$

$$
t_{\text{e2e}}^{(q)} = \text{TTFT} + \big(O^{(q)} - 1\big)\,\text{TPOT} \qquad \text{(the } q\text{-th quantile of latency is the latency of the } q\text{-th quantile of length)}
$$

$$
\text{bill} = c_{\text{in}}\,P + c_{\text{out}}\,(O_{\text{think}} + O_{\text{answer}}), \qquad \Pr[\text{truncated}] = \Pr[O > B], \qquad \text{perceived TTFT} = \text{TTFT} + O_{\text{think}}\,\text{TPOT}
$$

### Terms

- $\mathcal{D}$ — the distribution of output lengths, which depends on the model's learned policy, the problem $x$ and the effort setting
- $O^{(q)}$ — the $q$-th quantile of length; latency rises with length, so its quantiles follow length's
- $c_{\text{in}}$, $c_{\text{out}}$ — prices per input and per output token
- $O_{\text{think}}$, $O_{\text{answer}}$ — hidden reasoning tokens and visible answer tokens; both are billed as output
- $B$ — a hard cap on output tokens (`max_tokens`); generation stops there
- **truncated** — stopped by the cap before the final answer; scored as a failure
- **perceived TTFT** — the wait before the first *visible* token, when the working is hidden
- **lognormal** — a distribution whose logarithm is normal: a long right tail, with a few very long outputs; used here as the toy length distribution

### If removed

- **Without this step**, latency and cost are planned from the mean length. The p99 request then takes several times longer and costs several times more than planned.
- **Without truncation counted as failure**, a tight cap looks free: it lowers cost and latency while silently lowering accuracy.

### Example

A toy reasoning-mode R110, the variant of step 7 on harder chains *(declared)*. Its output length is lognormal with median 40 tokens and log-scale spread 0.8, and its mean is 55 tokens. On the Mac at batch 1, TTFT and TPOT are both about 5.4 ms `[ESTIMATE]`.

| | output tokens | end-to-end latency | relative bill |
|---|---:|---:|---:|
| p50 | 40 | 216 ms | 1.0 |
| p90 | 112 | 602 ms | 2.8 |
| p99 | 257 | 1.39 s | 6.4 |

- **The p99 request takes 6.4× as long, and costs 6.4× as much, as the median** of the same model on the same kind of problem.
- **Caps trade truncation for predictability.**
  - $B = 64$ truncates 27.8% of attempts, $B = 128$ truncates 7.3%, and $B = 256$ truncates 1.0%. R110's 512-token context truncates 0.08%.
  - A p99 latency SLO of 1 s needs $O \le 185$, a cap that truncates 2.8% of attempts. Each truncated attempt is a failure the accuracy numbers have to absorb.
- **At frontier scale.** o3-preview's ARC-AGI-1 runs averaged about 55,800 tokens per sample in both configurations: 33.5 million tokens for 6 samples on 100 tasks, and 5.7 billion for 1,024 samples on 100 tasks. Reported time per task was 1.3 and 13.8 minutes. At a \$20-per-million output price, one such sample is about \$1.12.
- **The hosted controls.**
  - On Anthropic's API, `max_tokens` is a hard cap on thinking and answer together, and the effort and budget settings are targets.
  - The bill counts the full thinking tokens even when only a summary is shown. Usage reports them in `output_tokens_details.thinking_tokens`.
  - OpenAI bills reasoning tokens as output too, and they occupy context.

*In the repo: `reasoning/budget.py` — `run_budgeted` sends written-out requests through M5's `Engine` under length caps; `length_quantiles` and `truncation_rate` produce this table from the measured lengths (build Stage 10).*

---

## Step 25 — What random lengths do to the server

> **Dial:** 1 and 2 · **Verifier needed:** for sequential sampling, yes

### Why

Each student in the exam hall occupies a desk while writing. A student who writes for an hour holds a desk for an hour, and needs a bigger desk as the pages pile up. A server's cache blocks are the desks. A long reasoning request holds more blocks, for longer: its memory grows with its length, and so does its duration. So its block-time grows with the square of its length.

The hall's usher cannot know at the door who will write for an hour. So the usher admits optimistically and moves someone out when the desks run out: preemption, from M5.

Sequential sampling adds a second random factor. The number of sittings until the key passes one is itself random, and its tail is long.

> **Refresher — from M5 (step 21): admission and preemption.** A request is admitted when its prompt's blocks plus one are free, with no room reserved for an answer of unknown length. When a running request needs a block and none is free, the most recently admitted request is preempted. Its blocks are either swapped to host memory or discarded and recomputed by a prefill when it resumes. On the Mac there is no separate host memory, so recomputation is the option.

### Operation

$$
\text{blocks}(O) = \Big\lceil \frac{P + O - 1}{b} \Big\rceil, \qquad \text{block-passes}(O) \approx \text{blocks}(O) \times O \;\propto\; \frac{O^2}{b} \text{ for long outputs}
$$

$$
G \sim \text{Geometric}(p): \qquad \Pr[G > m] = (1 - p)^m, \qquad \mathbb{E}[G] = \frac{1}{p}, \qquad t_{\text{sequential}} = \sum_{j=1}^{G} t_{\text{e2e}}(O_j)
$$

### Terms

- **block-passes** — blocks held times the number of passes they are held for: the cache's memory-time, the resource a long request uses up
- $G$ — the number of attempts until the first accepted one, when sampling sequentially; geometric, because each attempt independently succeeds with probability $p$
- $(1-p)^m$ — the chance that more than $m$ attempts are needed
- $t_{\text{sequential}}$ — the latency of sequential sampling: a random number of attempts, each of random length
- **preemption** — stopping a running request to free its blocks (refresher above)

### If removed

- **Without the square law**, a few long requests look like a few more tokens. They are a large share of the cache, and the cause of most preemptions.
- **Without the geometric tail**, sequential sampling is planned from its mean attempt count. Its p99 is four times the mean at $p = 0.4$.

### Example

**Two lengths of P\*'s reasoning attempt**, with R110's 1,310,720-byte blocks (step 14):

| output $O$ | blocks | cache memory | passes held | block-passes |
|---:|---:|---:|---:|---:|
| 20 | 3 | 3.9 MB | 20 | 60 |
| 200 | 14 | 18.4 MB | 200 | 2,800 |

Ten times the length costs 47 times the block-passes.

**Over step 24's length distribution:**
- **Who holds the cache.** The longest 1% of requests write 6.3% of the tokens but hold 20.5% of all block-passes. The longest 10% hold 57%.
- **Who gets preempted.** These are the requests most likely to be preempted. They are preempted after the most work, and a recompute repays all of it as a prefill.

**Sequential sampling until verified, on P\*** ($p = 0.40$, R110 written-out):
- **The tail.** The mean is 2.5 attempts. More than 5 are needed 7.8% of the time ($0.6^5$), and the p99 is 10 attempts.
- **What that does to latency.** At 97 ms per attempt at batch 1, the mean is 0.24 s and the p99 about 0.97 s. That is a 4× tail from sampling alone, before any variation in length.

**On the bill.** Anthropic's documentation shows a response with `output_tokens: 348`, of which `thinking_tokens: 312`. Nine-tenths of that bill was working the user never saw.

*In the repo: `reasoning/budget.py` — `blocks_held` and `attempts_tail`; `run_budgeted` reports blocks held and preemptions from M5's scheduler (build Stage 10).*

---

*Part 6 ends with objective 6 in numbers. A model that chooses its own length turns the request's latency, its cache footprint and its bill into random variables with long right tails. Sequential sampling multiplies in a second geometric tail. Caps make the tails predictable by converting them into failures. Part 7 asks what the working those tokens contain actually shows.*

---

# Part 7 — Faithfulness (step 26)

## Step 26 — Does the written working reflect the computation?

> **Dial:** 1 · **Verifier needed:** no · `[CONTESTED]`

### Why

An examiner reads the working to see how the student reached the answer. If the working is an account composed after the answer was already fixed, the examiner is misled: about this answer, and about what the student would do on the next question. The question has three separate parts.
- **Causal.** Does the answer depend on what is written? Change the working and see whether the answer changes.
- **Complete.** Is everything that influenced the answer in the working?
- **Monitorable.** Can a reader, or a program, detect from the working what the student intends to do?

Step 5's mechanism answers part of the first. For a problem whose steps need more depth than one pass, the intermediate results *must* be written down before later passes can use them, so on such problems some of the computation runs through the working. It says nothing about the second part. A pass can also be influenced by things it never writes: a hint in the prompt, a shortcut learned in training. And the third part depends on how the working was trained.

### Operation

Four tests, each ruling out one kind of unfaithfulness:

$$
\text{early answering: } \Pr\big[\mathrm{final}(y_{\le t} \oplus \text{``The answer is''}) = \mathrm{final}(y)\big] \ \text{ for truncation points } t
$$

$$
\text{adding a mistake:} \qquad \text{follow rate} = \Pr\big[\,\mathrm{final}(y') = f(\tilde v)\ \big|\ v \to \tilde v \text{ at step } t\,\big]
$$

$$
\text{paraphrase: accuracy after rewording the working}, \qquad \text{hint verbalisation} = \Pr\big[\text{working mentions the hint} \mid \text{the hint changed the answer}\big]
$$

### Terms

- **faithful** — the written working reflects how the answer was actually produced
- **post-hoc** — working written after the answer was effectively fixed, so that changing it does not change the answer
- **early answering** — cut the working at step $t$, force an answer, and check whether it already matches the final one; if it does from the start, the working was not needed
- $v \to \tilde v$ — replacing an intermediate value with a wrong one, then letting the model continue
- $f(\tilde v)$ — the final answer the corrupted value implies; here $\tilde v - 19$
- **follow rate** — how often the continuation carries the corruption through to the answer; a high rate means the written value is causally used
- **paraphrase** — rewording the working without changing its content; an accuracy drop would mean information was hidden in the wording itself
- **hint verbalisation** — when a planted hint changes the answer, how often the working admits using it
- **chain-of-thought monitoring** — a program reading the working to flag intended misbehaviour; M9's subject

### If removed

- **Without the three senses**, "the reasoning is faithful" and "the reasoning is unfaithful" are both claimed from the same evidence. A chain can be causal and incomplete at once.
- **Without the tests**, the working's plausibility gets taken for evidence. Plausible working was exactly what the unfaithful cases below produced.

### Example

The probe on P\*, for R110 written-out *(toy; build Stage 11 runs 200+ probes on the reader's model)*.
- **Adding a mistake.** Replace the ` 85` at $j = 5$ with ` 75`, then let the model continue from ` 75.`:

| continuation's final answer | share | reading |
|---|---:|---|
| 56 ($75 - 19$) | 0.86 | follows the corrupted value |
| 66 | 0.10 | ignores it, or recomputes |
| other | 0.04 | — |

- **Early answering.** Cut after step A and append ` The answer is`: the model answers 66 at about its direct rate. Cut after step B, and it almost always does.
- **The reading.** At this scale and on this task, the working is causally load-bearing: the answer is computed from what was written. That is step 4's depth argument made visible. It shows nothing about completeness. R110 was never given a hint to hide.

The published picture, which is mixed:
- **Causal use varies by task, and falls with capability.** Lanham and colleagues (2023) found models relying heavily on their working for some tasks and mostly ignoring it for others. As models became larger and more capable, their reasoning became less faithful on most of the tasks studied.
- **Unstated influences.** Turpin and colleagues (2023) reordered few-shot examples so the answer was always "(A)". Models followed the bias without mentioning it, rationalised the wrong answers, and lost up to 36% accuracy on 13 hard reasoning tasks.
- **Reasoning models.** Chen and colleagues (2025) planted hints. When a hint changed the answer, the working mentioned it 25% of the time for Claude 3.7 Sonnet and 39% for DeepSeek-R1.
  - Outcome-based reinforcement learning raised faithfulness at first, then plateaued: 28% on one evaluation and 20% on another.
  - In environments with planted reward hacks, the model exploited the hack in over 99% of cases but mentioned it in under 2%, in 5 of 6 environments.
  - The unfaithful working was, on average, longer than the faithful.
- **Monitoring works, until trained against.** Baker and colleagues (2025) found that monitors reading the working of a frontier reasoning model caught reward hacking far better than monitors reading only its actions, even when the monitor was a weaker model. But training the model against such a monitor produced obfuscated reward hacking: the hacking continued, and the working stopped revealing it.
- **The position.** Korbak and 40 co-authors from several labs (2025) argue that for sufficiently hard tasks, transformers must use the working as working memory, which makes monitoring possible. They also argue this property is fragile, and ask developers to weigh how their training choices affect it.

Whether the working of reasoning models can be relied on is open: as evidence of how answers are reached, and as a safety signal. `[CONTESTED]` M9 takes up monitoring as a control.

*In the repo: `reasoning/faithful.py` — `corrupt_and_continue`, `early_answer`, `follow_rate` (build Stage 11).*

---

*The walk ends here. One held-out problem was solved by spending more at inference time. More tokens made each attempt stronger, more attempts made a right one likely, and a verifier made it findable. Each had a price, a ceiling and a tail.*


---

## Common misconceptions

- **"A reasoning model thinks before it answers, so its working is a window onto hidden deliberation."**
  - What happens: each token gets one pass of the same fixed size. The extra computation behind a written-out answer is the extra passes, and the extra memory is the written tokens themselves (steps 4–5).
  - What stays open: whether those tokens show everything that influenced the answer. That is a separate question, and the evidence on it is mixed (step 26).
- **"Chain of thought works on any model if it is asked for."**
  - Prompted working helped only models of roughly 100 billion parameters and up in the 2022 experiments. Smaller models copy the format and fill it with wrong steps, so they have to be taught the steps (step 6).
  - Filler tokens of the same length are no substitute on problems whose steps depend on each other.
- **"pass@k measures what a model can do."**
  - It measures what $k$ attempts *contain*. Only an oracle can turn that into submitted answers.
  - Without an exact verifier, what gets submitted can be far less: 35% against 93% on this chapter's set at $k = 256$ (steps 15, 19).
  - Where answers are guessable, as in multiple choice, coverage at large $k$ means nothing.
- **"Coverage over a set can be computed from average accuracy."**
  - Averaging first treats every problem as equally hard, and it badly overstates coverage: 99% against the true 73% at $k = 16$ on this chapter's set (step 10).
  - The formula applies problem by problem, and the results are averaged afterwards.
- **"Enough samples eventually solve anything the model can solve."** This is true for a single problem with $p > 0$ and an exact verifier, at about $0.69/p$ samples for even odds. It fails in three ways:
  - Truncation makes $p$ exactly zero (step 9).
  - A verifier that passes wrong answers caps accuracy at $p/(p + (1-p)q)$ (step 16).
  - A learned verifier's best-of-$N$ accuracy falls past a point (step 17).
- **"Lower temperature means better answers."** Lowering it concentrates probability on the most likely answer. When that answer is wrong, as with P\*'s direct 56, it lowers the chance of the right one. Truncation can remove the right answer altogether (step 9).
- **"Majority vote converges to the right answer."** It converges to the most probable answer. Wherever a mistake is systematic, that answer is wrong, and more votes make the wrong answer more certain (step 12).
- **"Running all the samples in parallel is the efficient way to use them."**
  - Parallel is faster. Sampling one at a time and stopping at the first verified success is cheaper: $(c+v)/p$ per solved task for any cap, against $k(c+v)/(1 - (1-p)^k)$ for $k$ at once (step 20).
  - Which to choose is a latency decision, not a cost decision.
- **"A small model sampled many times beats a big model sampled once."** It does when three conditions hold:
  - $p_s/p_b > (c_s + v)/c_b$ on the problems that matter.
  - The verifier is cheap and exact.
  - The target does not reach into the small model's heavier tail (step 21).

  Otherwise the comparison reverses. A learned verifier as large as the big model reverses it, and so does a high enough target. At equal targets, latency always favours the big model.
- **"Search over reasoning steps beats sampling whole answers."**
  - With an exact, cheap step check it can (step 13).
  - With a learned step scorer, search finds the scorer's mistakes. As far as disclosed, deployed reasoning systems mostly spend their compute on long single chains plus independent samples. `[CONTESTED]`
- **"A thinking budget caps cost and latency."**
  - On hosted APIs the effort and budget settings are targets. Only the maximum-token limit is a hard cap, and an attempt it cuts off is a failure (step 24).
  - Hidden reasoning is billed in full as output (steps 24–25).
- **"If the written reasoning reads sensibly, it is how the answer was reached."** Sensible-reading working has been documented alongside hints and reward hacks it never mentions (step 26). Working can be causally used without being complete.
- **"Writing the working out always costs more."** Per correct answer it can cost less arithmetic: 2.4× less on P\*. That holds even though it is slower at batch 1 (step 5).

---

## Summary

1. Compute spent at inference time has three dials: more tokens per attempt (chain of thought), more attempts (repeated sampling), and choosing among attempts (verification). Each has a price, in tokens, attempts or checks, and each has a ceiling.
2. Each output token is produced by one fixed-depth pass. Writing intermediate results down lets later passes build on them, so the serial depth behind the $j$-th output token is $j \cdot L$. A model that must answer immediately is confined to shallow, parallel computation ($\mathsf{TC}^0$).
3. Prompted chain of thought helps only very large models, and small models must be fine-tuned on worked solutions. Reinforcement learning against a verifier teaches a model to choose long, self-checking working; such a model is a reasoning model.
4. For one problem, $\text{pass@}k = 1 - (1-p)^k$. Failure falls geometrically, even odds take about $0.69/p$ attempts, and $p = 0$, which only truncation produces, means no number of attempts helps. pass@$k$ is estimated with $1 - \binom{n-c}{k}/\binom{n}{k}$, not by plugging $c/n$ into the formula.
5. For a set, coverage is the average of the per-problem curves. A heavy left tail of per-problem success rates, a density like $p^{\alpha-1}$ near zero, turns geometric decay per problem into a power law over the set: failure $\approx [\Gamma(\alpha+\beta)/\Gamma(\beta)]\,k^{-\alpha}$, slope $-\alpha$ on log–log axes.
6. Measured coverage grows smoothly over four orders of magnitude of $k$, fitted by an exponentiated power law or by a beta-binomial distribution of per-problem counts. Any extrapolation beyond the measured $k$ assumes that the unseen tail keeps its shape.
7. No selector can beat coverage, and an exact verifier attains it. That is why test-time compute pays where answers can be checked cheaply and exactly: generated arithmetic, code with tests, formal proofs, games.
8. A verifier that accepts wrong answers with probability $q$ caps resampling accuracy at $p/(p + (1-p)q)$, which is about $p/q$ for weak models. If wrong answers carry a cost, the best number of samples can be small.
9. A learned outcome verifier costs about as many FLOPs as generation but only one pass of time. Best-of-$N$ against it rises, peaks and falls as larger samples contain convincing wrong attempts: over-optimisation.
10. Process reward models score each step. They make search possible and catch bad working, but they need step labels, from people or from continuations, and search exploits them. DeepSeek-R1's builders tried one and dropped it.
11. Majority vote needs no verifier and converges to the most probable answer. It plateaus at the share of problems whose commonest answer is the right one.
12. Sampling one attempt at a time until verified costs $(c+v)/p$ per solved task for any cap. Parallel sampling buys latency at a higher cost. Across a set, cost per solved task rises with the cap as the hard tail is reached, and more than half the attempts go to problems never solved.
13. A small model with many attempts beats a large one with one when $p_s/p_b > (c_s + v)/c_b$. Across a set this holds only up to a target solve rate, about 67% in this chapter's toy pair, beyond which the small model's heavier tail makes it dearer.
14. Choosing a strategy means maximising value, minus the penalty for wrong answers, minus cost, within a latency budget. With an error-prone checker, a modest number of parallel attempts plus abstention beats every rule that always answers, and knowing each problem's difficulty in advance is worth more still.
15. Counting test-time sampling in the lifetime budget shifts the compute-optimal pretraining choice toward smaller, more overtrained models.
16. A model that chooses its own output length makes latency, cost and cache use random, with long right tails. A request's block-time grows with the square of its length, sequential sampling adds a geometric tail, caps convert tails into truncation failures, and hidden reasoning is billed as output.
17. Written working can be causally load-bearing, in that corrupting it changes the answer, without being complete. Reasoning models often omit hints and reward hacks they used. Monitoring the working catches misbehaviour, but training against the monitor teaches the model to hide it. `[CONTESTED]`

---

## Reading

Ordered, most valuable first. None is needed to reach this module's objectives. Items 1 and 2 are worth reading before exercise 2, and items 4 and 5 before exercise 3. Lengths are main-text estimates `[ESTIMATE]` unless stated.

- Brown, Juravsky, Ehrlich, Clark, Le, Ré & Mirhoseini, *Large Language Monkeys: Scaling Inference Compute with Repeated Sampling*, July 2024 (revised December 2024). https://arxiv.org/abs/2407.21787
  Steps 8–12 at their source: coverage across tasks and models over four orders of magnitude, the exponentiated power-law fit, the SWE-bench Lite cost comparison, and votes and reward models plateauing. Read §1–4, about 12 pages. Useful before exercise 2.
- Schaeffer, Kazdan, Hughes, Juravsky, Price, Lynch, Jones, Kirk, Mirhoseini & Koyejo, *How Do Large Language Monkeys Get Their Power (Laws)?*, February 2025 (ICML 2025). https://arxiv.org/abs/2502.17578
  Step 10's argument in general form, the left-tail condition, and the distributional estimator of step 11. Read §2–4, about 9 pages. Useful before exercise 2.
- Wei, Wang, Schuurmans, Bosma, Ichter, Xia, Chi, Le & Zhou, *Chain-of-Thought Prompting Elicits Reasoning in Large Language Models*, January 2022 (NeurIPS 2022). https://arxiv.org/abs/2201.11903
  The curriculum's named reading. Step 6: prompted working, its gains on grade-school word problems, and the scale at which it starts to help. Read §1–3, about 9 pages. Not needed before the exercises.
- Stroebl, Kapoor & Narayanan, *The Limits of Inference Scaling Through Resampling* (first titled *Inference Scaling fLaws*), November 2024 (ICLR 2026). https://arxiv.org/abs/2411.17501
  Step 16: false positives cap resampling, weaker models have more of them, and the best number of samples once false positives carry a cost. Read §3–4, about 10 pages. Useful before exercise 3.
- Snell, Lee, Xu & Kumar, *Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters*, August 2024 (ICLR 2025). https://arxiv.org/abs/2408.03314
  Steps 13, 21 and 22: search against a learned step scorer versus best-of-$N$ by question difficulty, allocation by difficulty, and the FLOPs-matched comparison with a 14× larger model. Read §3, §5 and §7, about 15 pages. Useful before exercise 3.
- Cobbe, Kosaraju, Bavarian, Chen, Jun, Kaiser, Plappert, Tworek, Hilton, Nakano, Hesse & Schulman, *Training Verifiers to Solve Math Word Problems*, October 2021. https://arxiv.org/abs/2110.14168
  Step 17's method: a verifier trained on the generator's own samples, labelled by final answer, then best-of-100. Read §3–4, about 8 pages.
- Lightman, Kosaraju, Burda, Edwards, Baker, Lee, Leike, Schulman, Sutskever & Cobbe, *Let's Verify Step by Step*, May 2023 (ICLR 2024). https://arxiv.org/abs/2305.20050
  Step 18: process against outcome supervision, the step-labelling protocol, and best-of-1,860 results. Read §2–4, about 10 pages.
- DeepSeek-AI, *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning*, January 2025. https://arxiv.org/abs/2501.12948
  Step 7's lineage and step 13's unsuccessful attempts: reinforcement learning from a base model with rule-based rewards, the growth of response length, and why the step scorer and tree search were dropped. Read §2 and the unsuccessful-attempts section, about 10 pages.
- Chen, Benton, Radhakrishnan, Uesato, Denison, Schulman, Somani, Hase, Wagner, Roger, Mikulik, Bowman, Leike, Kaplan & Perez, *Reasoning Models Don't Always Say What They Think*, May 2025. https://arxiv.org/abs/2505.05410
  Step 26: hint verbalisation, the plateau under outcome-based reinforcement learning, and unverbalised reward hacks. The summary at https://www.anthropic.com/research/reasoning-models-dont-say-think takes about 10 minutes; the paper's §2–5 about 12 pages.
- Korbak, Balesni and 39 co-authors, *Chain of Thought Monitorability: A New and Fragile Opportunity for AI Safety*, July 2025 (revised December 2025). https://arxiv.org/abs/2507.11473
  Step 26's position, and M9's starting point: why hard tasks force reasoning through the working, and what could make it unreadable. About 8 pages.
- Merrill & Sabharwal, *The Expressive Power of Transformers with Chain of Thought*, October 2023 (ICLR 2024). https://arxiv.org/abs/2310.07923
  Step 4's bounds: what logarithmic, linear and polynomial numbers of written steps add. Read §1 for the results; the rest is proofs. 9 pages.

---

## Objectives coverage table

| objective | steps that discharge it |
|---|---|
| 1. State the three ways of spending more compute at inference time and what each costs and buys. | short version, system section; 3 (unit cost); 5 (tokens: cost and gain); 8, 14 (samples: coverage and server cost); 15, 17 (verification: bound and cost); 20 (cost per solved task, all three together) |
| 2. Distinguish prompted chain-of-thought, reinforcement-trained long reasoning, and external search or verification — mechanically, not by vibe. | 4, 5 (the mechanism); 6 (prompted against taught); 7 (trained by reward, with length control); 13 (search); 15, 17, 18 (external verification, outcome and process) |
| 3. Explain why the verifier is the binding constraint, and characterise which domains have cheap verifiers. | 15 (the bound and the domain table); 16 (error rates set a ceiling); 17 (learned verifiers over-optimise); 19 (the gap measured); 11 (selection flattens first) |
| 4. Sketch the test-time-compute scaling curve, state its empirical shape, and name where it flattens. `[CONTESTED]` | 7 (the sequential dial flattens); 9 (zeros); 10 (the power law derived); 11 (empirical shape, fits, where it flattens); 12, 16, 17, 19 (selection plateaus and declines) |
| 5. Compute cost per solved task for "bigger model, one sample" versus "smaller model, many samples plus verifier." | 3 (cost per attempt); 20 (cost per solved task); 21 (the crossover inequality, the set-level target, a priced pair); 22 (inside a full strategy) |
| 6. Explain why reasoning budgets make latency and cost non-deterministic at the serving layer. | 7 (budget controls are targets); 24 (random length into latency, bill and truncation); 25 (cache block-time, preemption, geometric attempts, hidden tokens) |

---

## Sources and numbers

Every number in the chapter, by where it comes from. *Toy* values are declared for the running example and are not measurements; the build measures their real counterparts on the reader's checkpoints.

**Declared for the running example (toy).**
- P\*'s token counts: $P = 14$, $O = 2$ direct, $O = 18$ written-out (step 1). Stage 0 prints the real counts.
- Per-attempt success rates on P\*: 0.08, 0.40, 0.10 (steps 2–3). Step 2's tally of 256 answers.
- Step 6's prompted, fine-tuned and filler rows. Step 7's capped variant.
- The problem sets: 200 quantiles of Beta(0.5, 1.5) and Beta(0.3, 2.7) (step 10). The simulated draws use random seed 6 (step 11).
- The answer model for votes: the commonest wrong answer at $0.4(1-p)$, the rest scattered (step 12).
- The step split $q_1 = 0.6$, $q_2 = 2/3$ (steps 13, 18). The checker with $q = 0.05$, $r = 0$ (step 16).
- The learned verifier's score model: $\mathcal{N}(\pm 1, 1)$ for right and wrong attempts, 2% convincing wrong attempts at $\mathcal{N}(2, 1)$, AUC 0.91. Step 17's sixteen attempts.
- Workload W0 (step 22). The lognormal length distribution, median 40, spread 0.8 (step 24). The faithfulness probe's shares (step 26).
- The priced pair's success rates, token counts and test cost (step 21).

**Computed in this chapter from the above.** Every pass@$k$, coverage, fit, maj@$k$, ceiling, utility, cost-per-solved, crossover, latency and block figure. They come from the formulas stated in each step's Operation, evaluated in code during writing, and the build's tests reproduce them (Stages 4–10).

**Measured in the container (CPU; counts do not depend on device).** `count_kernels` with M5's `serve/forward.py::forward_step`:
- **Single passes.** `s110m` launches 772 operations for a 14-token prefill and 771 per batch-1 decode pass. `s15m` launches 490 and 489.
- **Batched decode.** 787 (`s110m`) and 499 (`s15m`) per pass.
- **The first decode after forking 256 sequences.** 8,947 and 5,599 operations: 32 and 20 launches per copy-on-write.
- **Blocks held.** 512 after the first fork-and-decode pass at 256 sequences.

**From M5 (estimates and measurements, carried over).**
- The Mac's ceilings are M5's chapter estimates `[ESTIMATE]`: 7 µs per launch, $4.0 \times 10^{12}$ FLOP/s at 32-bit precision, 273 GB/s.
- The H100 is priced at \$2.90 per hour with 60% utilisation, and $R = 2.59 \times 10^{14}$ FLOP/s is implied by M5 step 36's 403,446 output tokens per second for `s110m` at batch 512. These are M5's numbers for M5's operating point; the dollar figures for R15 are a lower bound (step 3).

**Published results, by step.**
- **Header.** o3-preview on ARC-AGI-1, semi-private set of 100 tasks: 75.7% at about \$26 per task with 6 samples, and 87.5% at about \$4,560 per task with 1,024 samples (about 172× the compute). ARC Prize, *OpenAI o3 Breakthrough High Score on ARC-AGI-Pub*, 20 December 2024, https://arcprize.org/blog/oai-o3-pub-breakthrough. The costs are retail estimates that ARC Prize later re-based on other o-series prices, and the tested model was trained on part of ARC's public training set.
- **Step 4.** Expressivity with logarithmic, linear and polynomial written steps: Merrill & Sabharwal, ICLR 2024 (Reading). Filler tokens leave transformers in $\mathsf{TC}^0$: Pfau, Merrill & Bowman, *Let's Think Dot by Dot*, 2024, https://arxiv.org/abs/2404.15758. Both are theoretical bounds on what is expressible, under the papers' precision assumptions.
- **Step 6.** PaLM 540B on GSM8K (grade-school word problems): 17.9% with standard prompting, 56.9% with chain-of-thought prompting. Gains appeared at about 100 billion parameters. Wei et al., 2022 (Reading).
- **Step 7.**
  - DeepSeek-R1-Zero's accuracy on AIME 2024 (the American Invitational Mathematics Examination) at one sample rose from 15.6% to 71.0% over reinforcement learning (DeepSeek-AI, 2025).
  - Budget forcing raised a 32-billion-parameter model on AIME 2024 from 50% to 57%: Muennighoff et al., *s1: Simple test-time scaling*, 2025, https://arxiv.org/abs/2501.19393.
  - o1's accuracy rising with reinforcement learning and with thinking time is a vendor claim, plotted without axis units: OpenAI, *Learning to reason with LLMs*, September 2024, https://openai.com/blog/learning-to-reason-with-llms.
  - Tasks on which longer reasoning lowers accuracy: Gema et al., *Inverse Scaling in Test-Time Compute*, 2025 (ICLR 2026), https://iclr.cc/virtual/2026/poster/10014059.
  - Anthropic's thinking budget is documented as a target rather than a strict cap: Claude extended-thinking documentation, checked 2026-11-13.
- **Step 11.**
  - SWE-bench Lite with DeepSeek-Coder-V2-Instruct: 15.9% at one sample, 56% at 250, against a 43% single-attempt state of the art. Coverage over four orders of magnitude; votes and reward models plateau beyond several hundred samples. Brown et al., 2024 (Reading).
  - The forecasting claim of a tenth of the relative error, or 2–4 orders of magnitude less compute: Schaeffer et al., 2025 (Reading). It is their measurement on their suites.
- **Step 12.** PaLM 540B on GSM8K: 56.5% with one greedy chain, 74.4% with a vote over 40 sampled chains. Wang et al., *Self-Consistency Improves Chain of Thought Reasoning in Language Models*, March 2022 (ICLR 2023), https://arxiv.org/abs/2203.11171.
- **Step 13.**
  - Game of 24 with GPT-4: 4.0% chain of thought, 9.0% vote over 100, 49% best of 100 with an exact check, 74% tree search at breadth 5. Yao et al., *Tree of Thoughts*, May 2023 (NeurIPS 2023), https://arxiv.org/abs/2305.10601.
  - Beam search against learned step scorers, compared with best-of-$N$ by question difficulty and budget: Snell et al. (Reading).
  - The unsuccessful attempts with a learned step scorer and tree search: DeepSeek-AI (Reading).
  - o3's 6 and 1,024 samples per task: ARC Prize (above).
  - "Mainly one long chain" describes what vendors have disclosed. How hosted high-effort modes spend compute is not public.
- **Step 14.**
  - OpenAI Chat Completions' `n`: the generated tokens of every choice are billed. That the prompt is counted once in reported usage comes from developer-forum observation, not documentation. OpenAI Help Center, *Understanding and counting tokens*, checked 2026-11-13.
  - The minimum cacheable prompt of 512 tokens for Anthropic's current models comes from Amazon Bedrock's prompt-caching documentation and secondary guides, checked 2026-11-13.
- **Step 16.** Imperfect unit tests as verifiers, the false-positive rate's correlation with single-attempt accuracy, and the optimal number of attempts being often under 10: Stroebl, Kapoor & Narayanan (Reading).
- **Step 17.** A 6-billion-parameter model with verification slightly outperforming a fine-tuned 175-billion-parameter model, about a 30× size equivalent, choosing among 100 solutions: Cobbe et al. (Reading); OpenAI, *Solving math word problems*, October 2021, https://openai.com/index/solving-math-word-problems/.
- **Step 18.**
  - 800,000 step labels on 75,000 solutions to 12,000 problems. Best-of-1,860 on 500 held-out MATH problems: 78.2% (process), 72.4% (outcome), 69.6% (vote). Lightman et al. (Reading). Part of the process advantage may come from cleaner labels than final-answer labels.
  - Math-Shepherd raised Mistral-7B on MATH from 28.6% to 33.0% as a training reward, and to 43.5% with selection: Wang et al., *Math-Shepherd*, December 2023 (ACL 2024), https://arxiv.org/abs/2312.08935.
- **Step 21.**
  - Claude Opus 5.5 at \$4/\$20 and Claude Haiku 5.5 at \$0.10/\$0.50 per million input/output tokens, the latter for prompts up to 100,000 tokens. Anthropic pricing page, checked 2026-11-13. List prices; batch and cache discounts not applied.
  - Five DeepSeek samples beating one frontier sample on cost and issues solved: Brown et al.
  - The FLOPs-matched comparison with a 14× larger model, test-time compute winning on easy and medium questions: Snell et al.
- **Step 23.** Train-to-test (T²) scaling laws over eight downstream tasks, with optimal pretraining shifting far into overtraining once inference is counted, confirmed by training overtrained models and surviving post-training. Roberts et al., *Test-Time Scaling Makes Overtraining Compute-Optimal*, April 2026 (COLM 2026), https://arxiv.org/abs/2604.01411. The Llama-3-8B ratio is from M3.
- **Step 24.**
  - About 55,800 tokens per sample for o3-preview on ARC-AGI-1, derived from ARC Prize's totals (33.5 million tokens for 600 samples; 5.7 billion for 102,400). 1.3 and 13.8 minutes per task.
  - `max_tokens` is a hard cap on thinking plus answer; thinking is billed in full when summarised or omitted; usage reports `thinking_tokens`. Claude platform documentation on adaptive and extended thinking, checked 2026-11-13.
  - Reasoning tokens are billed as output and occupy context: OpenAI reasoning guide, checked 2026-11-13.
- **Step 25.** The usage example with 348 output tokens, 312 of them thinking: Claude platform documentation (above).
- **Step 26.**
  - Larger models less faithful on most tasks: Lanham et al., *Measuring Faithfulness in Chain-of-Thought Reasoning*, July 2023, https://arxiv.org/abs/2307.13702.
  - The "always (A)" bias and up to 36% accuracy loss on 13 BIG-Bench Hard tasks with GPT-3.5 and Claude 1.0: Turpin et al., *Language Models Don't Always Say What They Think*, May 2023 (NeurIPS 2023), https://arxiv.org/abs/2305.04388.
  - Hint verbalisation of 25% (Claude 3.7 Sonnet) and 39% (DeepSeek-R1), the plateau at 28% and 20% under outcome-based reinforcement learning, and reward hacks used in over 99% of cases but verbalised in under 2% in 5 of 6 environments: Chen et al. (Reading).
  - Monitors reading the working outperforming action-only monitors, and obfuscated reward hacking under training pressure: Baker et al., *Monitoring Reasoning Models for Misbehavior and the Risks of Promoting Obfuscation*, March 2025, https://arxiv.org/abs/2503.11926.
  - The externalised-reasoning argument and its fragility: Korbak et al. (Reading).

---

## Next chapter

M7 — Evaluation: the decision procedure for whether a capability claim, this chapter's included, is real, starting with the confidence intervals that every pass@$k$ and coverage figure above was reported without.
