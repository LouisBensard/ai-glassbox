# M5 — Inference Serving

A trained model is a file of numbers. A served model is a system that accepts requests from many people at once, turns each into tokens, runs the model forward over and over to produce an answer one token at a time, streams the answer back, and charges for it. This chapter follows one request through that system, from the moment it arrives to the moment its last token leaves and its memory is released. Along the way it makes every claim about speed and cost a calculation. Three numbers decide almost everything: how many arithmetic operations a forward pass performs, how many bytes it moves to and from memory, and how many separate operations the processor has to be told to run. The ratio of the first two divides inference into two regimes. Processing the prompt is limited by arithmetic. Producing each output token is limited by memory traffic. Every serving technique of the last four years exists to exploit or escape that split: batching many requests into one pass, paging the per-request memory into blocks, drafting tokens cheaply and verifying them in bulk, shrinking the weights, reusing work shared between requests. The reader's own post-trained 110-million-parameter model is the running example, priced on two machines: the laptop it is built on and a datacenter accelerator it could be rented on. The build turns the M2 model into a working server whose measured throughput a roofline model predicts within a stated error.

**Why this matters.** Every price on an application programming interface (API) page, every second a user waits, and every decision to self-host or buy is set by the arithmetic in this chapter. A model that is used is trained once and served for the rest of its life. How much of a lab's compute goes to serving rather than training is undisclosed, and it is argued to be large and growing `[CONTESTED — M12 reconstructs it]`. The engineering here is also where the most money is won or lost per line of code: two serving systems running the same model on the same hardware can differ in cost per token by several times, for reasons that are mechanical and checkable.

**What you will be able to do**

1. Trace a request through a serving system end to end and name every component it passes through and what each contributes to latency.
2. Do roofline analysis on a transformer forward pass and show prefill is compute-bound while decode is memory-bandwidth-bound.
3. Compute the arithmetic intensity of a decode step and derive the batch size needed to become compute-bound on a given accelerator.
4. Explain paged cache management and why fragmentation was the unnamed bottleneck.
5. Compute expected speculative-decoding speedup from a draft-model acceptance rate.
6. Explain what quantization does to bandwidth, throughput, and quality, and where the quality cliff sits.
7. Explain how structured output is enforced at decode time, and what it costs in throughput.
8. Build a defensible dollars-per-million-tokens model for self-hosting and compare it against published API pricing.

**Prerequisites.** M2: the forward pass and its parameter and floating-point-operation (FLOP) accounting (§2.6), the sampler (§6), the key-value cache and the attention variants it produced (§7), the tokeniser (§4), and mixture-of-experts memory (§9). M3: compute measured in floating-point operations, utilisation, and the parallelism axes. M4: the post-trained checkpoint, its chat template, and distillation. Each is refreshed where it is first used.

**Scope boundary.** This chapter serves one model on one device, plus the datacenter variants named in Part 9. Spending more inference compute per task to buy accuracy (sampling many times, reasoning budgets) is M6; this chapter prices a token, and M6 decides how many to buy. The quality cost of quantization is measured here only as validation loss on the reader's own model; scoring it properly, with confidence intervals, is M7. Tool-call formats, which structured decoding enforces, are M8's. Datacenter capital costs, depreciation, power and lab margins are M12's. Splitting one model across several accelerators uses M3's parallelism axes and is not re-derived. Writing kernels is out of scope: IO-aware (input/output-aware) attention is taught as a principle and measured, not implemented in a graphics-processor programming language.

---

## The short version

```mermaid
flowchart LR
    A[Request arrives] --> B[Tokenise]
    B --> C[Wait in queue]
    C --> D[Join the running batch]
    D --> E[Prefill: whole prompt\nin one pass]
    E --> F[Decode: one token\nper pass]
    F -->|not done| F
    F --> G[Stream each token back]
    F -->|stop token or limit| H[Free memory, bill]
```

A served model works like a restaurant kitchen. Orders arrive and wait on a rail. An expediter decides which orders go to the stove in each round. In every round the chef needs the recipe book, and the book is far too big to keep at the stove. It lives in the walk-in pantry and must be carried over, every round, along a corridor of fixed width. Each order also has a tray of notes on what has been made for it so far. The tray lives in the walk-in too and must be carried over for every order on the stove.

An order is cooked in two phases. First, the whole order is read and prepared at once: every word of the prompt is processed in a single round. That round involves a great deal of cooking per trip to the walk-in, so the chef's speed is the limit. Then the dish is plated one item at a time, and each item depends on the ones before it. Each round produces one item per order, but still needs the whole book carried in. Almost nothing is cooked per trip, so the corridor is the limit and the chef stands idle. That difference between the two phases is the fact the whole chapter rests on.

Almost everything a modern serving system does follows from it. Put many orders on the stove in the same round, so one trip with the book serves them all. Keep each order's notes on small fixed-size trays handed out as needed, rather than reserving a whole shelf per order up front. Let a junior cook plate several guesses ahead and have the chef check them all in one round. Print the book in smaller type so each trip carries less weight. Prepare a sauce many orders share once and reuse it. Cross out items not on the menu before the chef chooses.

The order is served when it is complete: its last item goes out, its trays are returned, and the bill is the kitchen's hourly rent divided by everything it served that hour. That division is why a busy kitchen is cheap per plate and an idle one is expensive.

---

## The system

The system is **inference serving**: running a trained model to answer requests, as a service, for many users at once. The software that does it is an **inference server** or **inference engine**. vLLM, SGLang and TensorRT-LLM are widely used open examples, and every hosted API runs something of the same shape. The phrase **serving system** covers the engine plus the hardware it runs on. Each component, what it does, and what fails without it:

```mermaid
graph TD
    CL[Client] --> FE[API front end]
    FE --> TK[Tokeniser + template]
    TK --> Q[Request queue]
    Q --> SC[Scheduler]
    SC --> KV[Key-value cache manager:\nblocks, prefix index]
    SC --> EX[Model executor:\nforward pass on accelerator]
    KV <--> EX
    DR[Draft model] -.-> EX
    EX --> SA[Sampler:\nlevers + constraint mask]
    SA -->|next token| SC
    SA --> DT[Detokeniser + streamer]
    DT --> CL
    SC --> ME[Metering: latency, tokens]
    ACC[(Accelerator: compute units,\nmemory, bandwidth)] --- EX
```

**The client and the API front end.** The client is whatever sends the request: an application, a script, a chat window. The **API front end** is the network server that receives it, checks who sent it and whether they are within their rate limit, validates its fields, and holds the connection open so the answer can be sent back piece by piece. Without it there is no way in. Without rate limiting, one heavy client fills the queue and every other client's latency goes with it.

**The tokeniser and the chat template.** The template wraps the request's messages in the fixed markers the model was trained with. The **tokeniser** turns the result into token ids. Both run on the **host**, the ordinary processor (central processing unit, CPU) that drives the accelerator. Without the template the model sees a format it was never trained on and answers worse, or continues the prompt instead of answering it. Without the tokeniser there is nothing to feed the model. The token count it produces is also the unit everything is billed in.

**The request queue.** Requests that have arrived but are not yet being processed wait here. Without a queue, a request arriving while the server is full is refused outright. With an unbounded one, a server that is too slow lets waits grow without limit, and every request in the line fails its latency target.

**The scheduler.** At every step of the engine's loop, the **scheduler** decides which requests take part in the next forward pass: which waiting requests to admit, how much of each new prompt to process, and which running request to pause if memory runs out. The requests that share one forward pass are the **batch**, and their number is the **batch size**. Without a scheduler the engine processes one request at a time, or a fixed group at a time. Part 5 measures how much of the hardware either option wastes.

**The key-value (KV) cache manager.** Every request in progress keeps its **key-value cache**, the per-token vectors from M2 §7 that let each new token attend to all earlier ones without recomputing them. The manager hands out the memory for these caches in fixed-size blocks, records which blocks belong to which request, takes them back when a request finishes, and keeps an index of blocks whose contents can be shared between requests with identical prefixes. Without it, each request's cache must be one contiguous region reserved at maximum size. Part 3 measures that reserving wastes most of the memory and caps how many requests fit.

**The model executor.** This is the forward pass of M2 running on the **accelerator** (a graphics processing unit, GPU, or a similar chip) with the weights resident in the accelerator's memory. It takes a batch of tokens from several requests, at different positions in their sequences, and returns one row of scores over the vocabulary per request. Without it nothing is computed. How fast it runs is set by three properties of the accelerator, which the chapter calls its **ceilings**:
- how many arithmetic operations per second its compute units can perform
- how many bytes per second can move between its memory and those units, the memory **bandwidth**
- how fast the host can tell it which operation to run next

**The draft model** (optional). A small model with the same tokeniser proposes several tokens ahead, and the executor checks them all in one pass of the large model. Without it, every output token costs one full pass of the large model. Part 7 shows that with it, the output distribution is unchanged.

**The sampler.** This is M2 §6's machinery, applied to each request's scores with that request's settings (temperature, top-p and the rest). Before the choice, a **constraint mask** can forbid every token that would break a required output format. Without the sampler there is no token. Without the mask, a request that must return valid structured data sometimes does not.

**The detokeniser and streamer.** These turn each new token back into text and send it to the client as soon as it exists. Without streaming, the user sees nothing until the whole answer is done. Without care at this step, a character whose bytes are split across two tokens is sent as garbage.

**Metering.** This records, per request, when it arrived, when its first token left, when each later token left, and how many tokens went in and out. Without it there is no latency measurement and no bill.

**The two regimes.** Processing a prompt and producing an answer are different computational activities, even though both run the same forward pass on the same hardware.
- **Prefill** is the forward pass over the prompt. It processes every prompt token in one pass, so each byte of weights read from memory is used for many tokens' worth of arithmetic. It runs as fast as the compute units allow.
- **Decode** is each later pass, producing one output token per request. It reads all the same weights to do one token's worth of arithmetic per request. It runs as fast as memory can deliver the weights, and the compute units are mostly idle.

The two differ in arithmetic per byte by a factor of a hundred or more. Part 2 derives that factor and Part 4 measures its consequence. Almost every technique in this chapter either feeds more work into each decode pass or makes each pass move fewer bytes.

**What enters and what leaves.** A request enters as text plus settings. It leaves as a stream of tokens, a timestamp for each, a token count, and a freed set of memory blocks. The system's own output is a rate: tokens per second at a given latency. Divided into the hourly cost of the hardware, that rate gives a price per token.

---

# The walk — the life of one request

**The analogy, used in every step: a restaurant kitchen.**
- **The kitchen and the order:**
  - The serving system is the restaurant; its accelerator is the kitchen.
  - A request is an **order**.
  - The front of house is the API front end; the waiter writing the order in kitchen shorthand is the tokeniser.
  - The ticket rail is the queue; the expediter, who decides which orders go to the stove in each round, is the scheduler.
- **The chef and the walk-in:**
  - The **chef** is the compute units, which work at a fixed top speed.
  - The **walk-in pantry** is the accelerator's main memory.
  - The **corridor** to the walk-in is memory bandwidth: it carries a fixed number of kilograms per second.
  - The **counter** beside the stove is the small, fast on-chip memory.
- **The book and the trays:**
  - The **recipe book** is the weights. It is far too big for the counter, so it is carried from the walk-in in full for every **round**, which is one forward pass.
  - Each order's **tray of notes** is its key-value cache. It is kept in the walk-in and carried to the stove each round the order cooks.
- **The two phases of an order:**
  - The prompt is the part of the order prepared all at once in its first round.
  - Each output token is one **plated item**, and items are plated one per round.
- **The fixed costs of a round:**
  - The head chef **calling out** each instruction to the line is the cost of launching each operation on the accelerator.
  - The **rent** is the hourly cost of the hardware.

**The running example.** One order is followed through every step.
- **The request, R.** An instruction to the reader's post-trained checkpoint `ckpt_grpo.pt`, made in M4.
  - Its prompt is $P = 128$ tokens. The first 64 are a fixed preamble that every request in the deployment shares: one worked example in M4's `Instruction:`/`Response:` template. The last 64 are R's own instruction in the same template.
  - Its answer is $O = 64$ tokens, the last of which is end-of-text.
- **The model.** M3's `s110m`, post-trained:
  - $N = 107{,}500{,}160$ parameters
  - $L = 16$ blocks, width $d = 640$
  - 10 attention heads of size $d_h = 64$, multi-head attention, so ten key-value heads too
  - feed-forward width 2,560, vocabulary $V = 4{,}096$, context 512 tokens
- **Two machines.**
  - **The Mac** is the reader's laptop, where the build runs: an Apple M4 Pro with 24 GB of memory shared by processor and GPU, 273 GB/s of memory bandwidth by Apple's specification, and 32-bit arithmetic through PyTorch's Metal Performance Shaders (MPS) backend. Its arithmetic peak and its per-operation overhead are not published; the chapter declares them as `[ESTIMATE]` values where they first appear, and build Stage 1 replaces them with measurements.
  - **The H100** is one NVIDIA H100 SXM (the socketed-module form factor) rented in a datacenter, running 16-bit arithmetic, with published ceilings and a rental price.
- **Later steps add pieces where they first appear:** three more requests for the batching steps, a draft model for speculation, an acceptance rate, and a price. Every number is carried forward from the step that produced it.

**Flags.** Two properties are worth tracking step by step.
- **Regime** is marked on steps that have a cost. It names which ceiling sets the step's time: **compute-bound** (the chef), **bandwidth-bound** (the corridor), or **overhead-bound** (the calling-out).
- **Exact** marks steps that leave the output distribution unchanged: the model produces the same tokens with the same probabilities as the plain loop. **Changes output** marks the steps that do not.

---

# Part 1 — Arrival

Before the kitchen does anything, the order has to be written down in a form the kitchen can use, and placed in line. Nothing in this part touches the accelerator, but two of its three steps decide numbers the rest of the chapter is graded by.

```mermaid
sequenceDiagram
    participant C as Client
    participant F as API front end
    participant T as Tokeniser
    participant Q as Queue
    participant S as Scheduler
    C->>F: request (messages, settings, stream=true)
    F->>F: authenticate, rate-limit, validate
    F->>T: messages
    T->>T: apply template, encode to ids
    T->>Q: 128 token ids + settings
    Q->>S: waits until admitted
    Note over S: admission needs cache room (Part 3)
```

## Step 1 — The request and its clocks

### Why

An order arrives at the front of house. It says what dish is wanted, how many items at most, how adventurous the chef may be, and whether to bring items out as they are ready or all at once. Before anything is cooked, the restaurant needs a way to say whether it served the order well. One number is not enough, because a diner experiences three different waits:
- how long before the first item reaches the table
- how quickly items follow once they start
- how long the whole order takes

The restaurant as a business cares about a fourth: how many items the kitchen sends out per hour across all diners.

A serving system scores itself the same way. A simpler design, timing only total request duration, fails on streamed output. A request whose first token appears after three seconds and whose answer then pours out reads very differently from one that starts at once and trickles. The two can have the same total duration, and only the per-phase clocks tell them apart. This step defines those clocks. Every later step is a change to one of them.

### Operation

A request carries:

$$
\text{request} = \big(\text{messages},\ n_{\max},\ \text{sampling settings},\ \text{stop conditions},\ \text{stream}\big)
$$

Its timeline is measured from arrival $t_0$, through the first output token at $t_1$, to the last token at $t_O$:

$$
\text{TTFT} = t_1 - t_0, \qquad \text{TPOT} = \frac{t_O - t_1}{O - 1}, \qquad \text{end-to-end} = t_O - t_0 = \text{TTFT} + (O-1)\cdot\text{TPOT}
$$

$$
\text{throughput} = \frac{\text{output tokens completed, all requests}}{\text{wall-clock seconds}}, \qquad \text{SLO: e.g. } \ \text{TTFT} \le \tau_1,\ \ \text{TPOT} \le \tau_2 \text{ for a stated fraction of requests}
$$

### Terms

- **messages** — the conversation so far: system instructions, user turns, earlier model turns; the text to be answered
- $n_{\max}$ — the most output tokens the request will accept; generation stops there even without a stop token
- **sampling settings** — temperature, top-p and the other levers of M2 §6, chosen per request
- **stop conditions** — the end-of-text token, plus any strings the client says should end the answer
- **stream** — whether tokens are sent as they are produced or held until the end
- $t_0, t_1, t_O$ — arrival time, time the first output token is sent, time the last is sent
- $O$ — the number of output tokens the request ends up producing
- **TTFT** — **time to first token**: from arrival to the first output token; what a user perceives as responsiveness
- **TPOT** — **time per output token**: the mean gap between consecutive output tokens after the first; what a user perceives as reading speed
- **inter-token latency** — each individual gap $t_{k+1} - t_k$; TPOT is their mean, and their spread matters too, because a stream that pauses reads as broken
- **end-to-end latency** — the whole request
- **throughput** — the system's rate of output tokens across every request at once; the quantity the hardware's cost is divided by in step 36
- **SLO** — **service-level objective**: the latency targets a deployment commits to, stated for a percentile of requests ("99% of requests have TTFT under 500 ms")
- **percentile** — p90 is the value 90% of requests come in under; tail percentiles (p99) are the ones SLOs are written against, because averages hide the users who waited

### If removed

Without per-phase clocks, every optimisation in this chapter looks like a mystery: several of them improve one clock by worsening another. Step 20 trades TTFT for TPOT; step 22 trades latency for throughput. Without SLOs, there is no way to choose among those trades. The server could be tuned to its maximum throughput, which step 22 shows is a point where every individual request is slow.

### Example

R arrives at $t_0 = 0$. Its fields:
- the preamble and its instruction, as messages
- $n_{\max} = 96$
- temperature 0.8, top-p 0.9 (M3's probe settings)
- stop at end-of-text
- stream on

The deployment's SLO, declared here and used through step 22: **TTFT ≤ 200 ms and TPOT ≤ 50 ms at p90**. Fifty milliseconds per token is twenty tokens a second, several times faster than people read `[ESTIMATE]`. R will produce $O = 64$ tokens. The table the chapter fills in for R, starting empty:

| clock | Mac | H100 |
|---|---|---|
| TTFT | step 8 | step 8 |
| TPOT | step 14 | step 14 |
| end-to-end | step 16 | step 16 |

*In the repo: `serve/engine.py`: `Request` (the fields) and `RequestMetrics`, which computes TTFT, TPOT and end-to-end latency from per-token timestamps. `bench/trace.py`: `make_trace` writes requests with these fields (build Stages 0 and 4).*

---

## Step 2 — Template and tokenise

### Why

The waiter writes the order in the kitchen's shorthand before it goes back. The kitchen cannot read the dining room's language, and it was trained on one particular layout of order ticket. That layout is the chat template, and the shorthand is the tokeniser.

> **Refresher — from M2 §4 and M4 step 2: the tokeniser and the template.** The tokeniser is byte-pair encoding trained on the corpus. Text is cut into chunks, each chunk becomes bytes, and learned merges combine frequent byte pairs into single tokens until the vocabulary of 4,096 entries is full. Encoding replays the merges; the last vocabulary entry, id 4,095, is the end-of-text token. The chat template is the fixed wrapping the model was post-trained with: `Instruction: …⏎Response:` for instructions, `Question: …⏎Answer:` for arithmetic. Generation stops when the end-of-text token is drawn.

Two serving facts follow. First, both run on the host, before the accelerator sees anything, so their time is part of TTFT. Second, the token count is the unit of every cost. The model's work, the cache's memory and the API's price are all per token, and the same text costs different numbers of tokens under different tokenisers. A simpler design that billed per character, or per request, would not track the cost it is meant to recover. Two requests of equal length in characters can differ several-fold in tokens: English against non-Latin scripts, prose against code. M2 §4 measured that premium.

### Operation

$$
\text{ids} = \text{tok}\big(\text{template}(\text{messages})\big) \in \{0, \dots, V-1\}^{P}, \qquad \text{cost}_{\text{API}} = P \cdot c_{\text{in}} + O \cdot c_{\text{out}}
$$

### Terms

- $\text{template}(\cdot)$ — the fixed wrapping of M4 step 2, applied to the messages
- $\text{tok}(\cdot)$ — M2's tokeniser, frozen since M3
- $P$ — the prompt length in tokens; the number every prefill cost in Part 2 is proportional to
- $c_{\text{in}}, c_{\text{out}}$ — an API's price per input token and per output token; published per million tokens, and the output price is several times the input price. Steps 14 and 36 explain why mechanically
- **host** — the ordinary processor running the server's code; the accelerator only runs the forward pass

### If removed

Without the template, the post-trained model receives text in a layout it was never trained on and behaves more like M4's base model: it continues the instruction instead of answering, and does not stop. Without per-token accounting, a provider cannot price requests to cover the work they cause. A request that asks for one long answer and a request that asks for one word would pay the same.

### Example

R's 128 tokens: the 64-token preamble (one worked `Instruction:`/`Response:` pair), then `Instruction: ` and R's own instruction, then `⏎Response:`. The exact split depends on the reader's tokeniser; the counts are declared. Encoding 128 tokens is a few dictionary lookups per chunk. M3 measured millions of tokens per second for bulk encoding with a warm chunk cache, so one request's encoding is well under a millisecond on the host `[ESTIMATE — build Stage 4 times it]`. That is negligible next to everything below, and it stays negligible until prompts reach hundreds of thousands of tokens.

The bill at a published price, for scale: at \$2 per million input tokens and \$10 per million output tokens (one current hosted model's list price, October 2026):

$$
128 \times \frac{\$2}{10^6} + 64 \times \frac{\$10}{10^6} = \$0.000256 + \$0.00064 = \$0.000896
$$

R's 64 output tokens cost 2.5 times its 128 input tokens, despite there being half as many. Step 14 shows the reason is mechanical. *In the repo: `serve/engine.py`: `encode_request` applies the template and the tokeniser and records the count (build Stage 4).*

---

## Step 3 — Admission and the queue

### Why

The ticket rail. Orders arrive when diners choose, not when the kitchen is ready, so some wait. How long they wait depends far less on how fast the kitchen cooks than on how close to full it runs. A kitchen at half capacity rarely has a queue. A kitchen at nine-tenths capacity almost always does, and the line is long, because every brief burst of arrivals adds to a backlog the kitchen has little spare speed to clear.

The expediter also decides who goes in: an order is let onto the line only if there is room on the shelves for its tray of notes. Part 3 measures what "room" means for the cache.

The simpler design, admitting everything at once, fails on memory. A request admitted without room for its cache must be stopped partway through, losing work. Part 5's preemption step is the controlled version of that failure.

The queueing arithmetic belongs here because it is the hidden price of the cost model's favourite lever. Step 36 shows that running hardware fuller makes each token cheaper. This step shows what the same fullness does to the wait.

### Operation

The simplest queue model, with requests arriving at random at mean rate $\lambda$ and served one at a time at mean rate $\mu$:

$$
\rho = \frac{\lambda}{\mu}, \qquad W_q = \frac{\rho}{1-\rho}\cdot\frac{1}{\mu}, \qquad L = \lambda\, W \quad (\text{Little's law})
$$

### Terms

- $\lambda$ — the arrival rate: requests per second, on average
- $\mu$ — the service rate: requests per second the server can complete when busy; $1/\mu$ is the mean service time $S$
- $\rho$ — the **utilisation**: the fraction of time the server is busy; must be below 1 or the queue grows forever
- $W_q$ — mean time a request waits before service begins
- $W$ — mean total time in the system, $W_q + S$
- $L$ — mean number of requests in the system
- **Little's law** — $L = \lambda W$ for any stable queue whatever its internal rules: how many are inside equals how fast they come times how long each stays
- **M/M/1** — the textbook queue behind the $W_q$ formula: random (Poisson) arrivals, random (exponential) service times, one server. A batching inference server is not one: its service rate rises with the number waiting, up to its batch limit. The formula's exact values do not transfer to it, but its shape does: in any stable queue, waits grow without bound as arrivals approach the maximum rate the server can sustain
- **admission control** — the scheduler's rule for letting a waiting request start; here, that its cache fits

### If removed

Without a queue model, utilisation looks like free money: twice the requests on the same hardware halves the cost per token. That is true, and the wait grows by far more than twice. A deployment sized for cost alone runs close to full, and its p99 latency (step 1) is set by the queue, not by the model. Without admission control, the server starts requests it cannot finish.

### Example

In units of the service time $S$:

| $\rho$ | 0.5 | 0.8 | 0.9 | 0.95 |
|---|---:|---:|---:|---:|
| $W_q / S = \rho/(1-\rho)$ | 1 | 4 | 9 | 19 |

Step 16 finds that R occupies the Mac for about $S = 0.41$ s at batch 1. A Mac serving one request at a time at 90% utilisation therefore keeps the average arrival waiting $9 \times 0.41 = 3.7$ s before its first token is even started: eighteen times R's 200 ms TTFT target. R's own 0.41 s is not what the user would notice. The fix is not a faster forward pass. It is serving many requests at once (Part 5), which raises $\mu$ and moves the steep rise in waiting time to a higher arrival rate. R arrives to an empty queue; its $W_q = 0$, and the scheduler admits it at once. *In the repo: `bench/trace.py`: `queue_wait_mm1` (this table). `serve/scheduler.py`: `Scheduler.admit` (build Stages 0 and 4).*

---

*Part 1 ends with R as 128 token ids, admitted, and every clock still at zero. Part 2 counts what its first forward pass costs.*

---

# Part 2 — Prefill and the roofline

R's first round processes all 128 prompt tokens in one forward pass. Its output is the first token of the answer, so its duration is most of R's TTFT. Pricing it needs three counts: the arithmetic the pass performs, the bytes it moves, and the number of separate operations it launches. It also needs one picture that turns the counts into a time.

```mermaid
flowchart LR
    F[Count FLOPs\nper pass] --> I[Arithmetic intensity\nI = FLOPs / bytes]
    B[Count bytes\nper pass] --> I
    I --> R{I vs ridge\npoint P/W}
    R -->|above| C[Compute-bound:\ntime = FLOPs / P]
    R -->|below| M[Bandwidth-bound:\ntime = bytes / W]
    K[Count kernel\nlaunches] --> O[Overhead floor:\nlaunches x time each]
    C --> T[Pass time = largest\nof the three]
    M --> T
    O --> T
```

## Step 4 — The arithmetic of one pass

> **Regime:** sets the compute term.

### Why

The first count is how much cooking the round involves. Every prompt token must pass through every block, and every block multiplies each token's vector by every weight matrix it holds. A forward pass's arithmetic is therefore close to fixed per token, whatever the token is. The total is that per-token figure times the number of tokens, plus the attention term, which grows with how many earlier tokens each one looks back at.

One serving detail changes the count. Only the last prompt position's output is needed, because only it predicts the first answer token. The output head, which turns a final vector into 4,096 scores, can therefore run once rather than 128 times. The simpler design, M2's training-time forward, computes scores at every position because training needs them all. At inference that is pure waste, small here and large for models whose vocabularies are thirty times this one's.

> **Refresher — from M2 §2.6: FLOPs per token.** A **FLOP** is one floating-point operation; a multiply-add counts as two. Every weight is used once per token in one multiply-add, so the matrix multiplications cost $2$ FLOPs per weight per token. The embedding lookup is a copy and costs nothing; the output head is a real matrix multiplication, $2Vd$. Attention adds, per token, $4 \cdot L \cdot S \cdot d$ for a token attending over $S$ earlier positions: one multiply-add per entry for the query–key scores and another for the weighted sum of values. `accounting.py` computes these terms exactly for any configuration.

### Operation

For a pass over prompt positions $1, \dots, P$, where position $t$ attends over $t$ keys, and logits are computed only at the last position:

$$
F_{\text{prefill}}(P) \;=\; P \cdot F_{\text{lin}} \;+\; F_{\text{head}} \;+\; a \sum_{t=1}^{P} t \;=\; P \cdot F_{\text{lin}} + F_{\text{head}} + a\,\frac{P(P+1)}{2}
$$

$$
F_{\text{lin}} = 2\,(N_{\text{blocks}} - N_{\text{norms}}), \qquad F_{\text{head}} = 2 V d, \qquad a = 4 L d
$$

### Terms

- $F_{\text{prefill}}(P)$ — floating-point operations for the whole prefill pass of a $P$-token prompt
- $F_{\text{lin}}$ — FLOPs per token in the blocks' weight matrices: twice the number of weights in all blocks, excluding the normalisation gains, which are not matrix multiplications
- $N_{\text{blocks}}$ — parameters in all $L$ blocks; $N_{\text{norms}} = 2Ld$ — the normalisation gains among them
- $F_{\text{head}}$ — the output head, run once
- $a$ — attention FLOPs per token per key; $4Ld$ because here the heads' total width $h \cdot d_h$ equals $d$
- $\sum_{t=1}^{P} t$ — every position attends to itself and every earlier one; the causal mask of M2 §2.3
- **logits** — the 4,096 scores the head outputs; only the last position's are sampled from

### If removed

Without the count there is no compute term, and no way to say whether a pass is slow because it does a great deal or because it waits for something. With the training-time count, logits at every position, the estimate is 2.4% high for this model. For a model with a 128,000-entry vocabulary at short prompts, the head can be a sizeable share of the pass, and computing it at every position is real waste.

### Example

R's 128-token prefill, with `accounting.py`'s counts for `s110m`: $N_{\text{blocks}} = 104{,}878{,}080$ and $N_{\text{norms}} = 2 \times 16 \times 640 = 20{,}480$. That gives:

| term | formula | value |
|---|---|---:|
| $F_{\text{lin}}$ per token | $2 \times (104{,}878{,}080 - 20{,}480)$ | 209,715,200 |
| $F_{\text{head}}$, once | $2 \times 4{,}096 \times 640$ | 5,242,880 |
| $a$ per token per key | $4 \times 16 \times 640$ | 40,960 |
| linear, 128 tokens | $128 \times 209{,}715{,}200$ | 26,843,545,600 |
| attention | $40{,}960 \times \tfrac{128 \times 129}{2} = 40{,}960 \times 8{,}256$ | 338,165,760 |
| **$F_{\text{prefill}}(128)$** | sum of the last three | **27,186,954,240** |

About 27.2 billion FLOPs, 98.7% of them in the weight matrices. Attention is 1.2% at this length; it grows with $P^2$ and passes the linear term only at prompt lengths far beyond this model's context. Computing logits at all 128 positions would add $127 \times 5{,}242{,}880 = 665{,}845{,}760$ FLOPs, the 2.4%. *In the repo: `bench/roofline.py`: `pass_flops`, built from the same terms as `accounting.flops_per_token` (build Stage 5).*

---

## Step 5 — The bytes of one pass

> **Regime:** sets the bandwidth term.

### Why

The second count is how much has to be carried from the walk-in for the round. The recipe book comes first. Every weight must travel from main memory to the compute units at least once per pass, because the counter beside the stove is far too small to keep the book between rounds. The H100's on-chip memory holds a few tens of megabytes; this model's weights alone are hundreds. Second, the order's tray: the pass writes the new keys and values for every prompt position into the cache, and every later pass reads them back. Third, the working vectors in flight between operations, the activations, which are small if consecutive operations are computed together without writing their intermediate results out, and large if each operation writes its result back to main memory for the next to read.

Weights dominate at short prompts and small batches. That one fact, the book being carried in full every round, is what Part 4 turns into the decode regime.

> **Refresher — from M2 §7: the key-value cache.** At every layer, each position's key and value vectors are computed once and stored, so later tokens attend to them without recomputing. Per token per layer the cache holds a key and a value vector for each of the $g$ key-value heads, $2 g d_h$ numbers. Across the model, $2 L g d_h$ numbers per token. With grouped-query attention $g$ is smaller than the number of query heads, which is why it exists. `cache.cache_bytes` is the closed form.

### Operation

$$
B_{\text{prefill}}(P) \;\approx\; \underbrace{N \cdot b_w}_{\text{weights, read once}} \;+\; \underbrace{P \cdot 2 L g d_h \cdot b_{kv}}_{\text{cache written}} \;+\; \underbrace{B_{\text{act}}}_{\text{activations}}
$$

### Terms

- $B_{\text{prefill}}(P)$ — bytes moved between main memory and the compute units during the pass
- $N$ — parameters; with tied embeddings (M2 §2) the one shared matrix is read once, by the output head
- $b_w$ — bytes per weight: 4 for **fp32** (32-bit floating point), 2 for **bf16** (16-bit "brain" floating point: fp32's exponent range with fewer mantissa bits) or **fp16** (the 16-bit floating-point format standardised by the Institute of Electrical and Electronics Engineers, IEEE), 1 or less for the quantized formats of Part 6
- $b_{kv}$ — bytes per cached number, usually equal to $b_w$
- $2 L g d_h$ — numbers cached per token: key and value, every layer, every key-value head
- $B_{\text{act}}$ — activation traffic: the vectors passed between operations. If each operation reads its input from main memory and writes its output back, this is several times the stream's size per layer. If several operations are fused, computed together as one launched program that keeps intermediates on chip (step 7 names this kernel fusion), it is close to one read and one write of the stream per layer
- **main memory** — the accelerator's large memory: **HBM** (high-bandwidth memory) on datacenter GPUs; the unified memory shared with the processor on Apple silicon
- **GB** — $10^9$ bytes throughout this chapter; **MB** — $10^6$

### If removed

Without the byte count there is no second ceiling, and every pass looks compute-bound. Decode, Part 4, would be predicted to run a hundred times faster than it does. Without the cache term, long prompts and large batches look as cheap as short ones. Part 5 shows that at large batch the cache, not the weights, is most of the traffic.

### Example

R's prefill. The cache holds $2 \times 16 \times 10 \times 64 = 20{,}480$ numbers per token.

| term | Mac (fp32, 4 bytes) | H100 (bf16, 2 bytes) |
|---|---:|---:|
| weights, $107{,}500{,}160 \times b_w$ | 430,000,640 | 215,000,320 |
| cache written, $128 \times 20{,}480 \times b_{kv}$ | 10,485,760 | 5,242,880 |
| **$B_{\text{prefill}}(128)$, weights + cache** | **440,486,400** | **220,243,200** |

About 440 MB on the Mac and 220 MB on the H100. The cache is 2.4% of it; the book is the rest.

Activation traffic, if each layer's stream is read and written about four times (fused kernels), is $2 \times 128 \times 640 \times 4 \times 4 \times 16 = 41{,}943{,}040$ bytes in fp32: another 9.5%. With M2's unfused code each elementwise operation writes its full output back to memory, and the true figure is several times higher `[ESTIMATE — build Stage 5 measures the gap]`. The model below counts weights and cache only. That is the ideal-implementation floor, and the build reports how far the real code sits above it. *In the repo: `bench/roofline.py`: `pass_bytes` (build Stage 5).*

---

## Step 6 — The roofline: which ceiling sets the time

> **Regime:** decides it.

### Why

The chef works at a fixed top speed; the corridor carries a fixed weight per second. A round takes at least as long as the cooking needs and at least as long as the carrying needs, whichever is longer. The kitchen's useful question is which one it is waiting for. That depends on one ratio: how much cooking the round involves per kilogram carried. Much cooking per kilogram, and the chef is the limit; the corridor has spare capacity. Little cooking per kilogram, and the corridor is the limit; the chef waits for deliveries.

The ratio at which the two limits are equal is a property of the kitchen alone. Any round above it is the chef's problem; any round below it, the corridor's. This is the **roofline model**. A simpler design, predicting time from FLOPs alone (FLOPs divided by peak), works for rounds above the ratio and fails by orders of magnitude below it. That is why "this model needs X TFLOP per token, so it runs at Y tokens per second" is the most common wrong calculation in the field.

### Operation

$$
t_{\text{pass}} \;\ge\; \max\!\Big(\frac{F}{\Pi},\ \frac{B}{W}\Big), \qquad I = \frac{F}{B}, \qquad I^* = \frac{\Pi}{W}
$$

$$
\text{attainable FLOP/s} = \min\big(\Pi,\ I \cdot W\big) \qquad \begin{cases} I > I^*: & \text{compute-bound, } t = F/\Pi \\ I < I^*: & \text{bandwidth-bound, } t = B/W \end{cases}
$$

### Terms

- $\Pi$ — the accelerator's peak arithmetic rate in FLOP per second at the precision used (written $\Pi$ to keep $P$ for prompt length). **Dense** peak: vendors also quote a figure twice as high that assumes half the weights are zero (structured sparsity), which ordinary models do not have
- $W$ — memory bandwidth in bytes per second
- $I$ — **arithmetic intensity**: FLOPs performed per byte moved; a property of the computation
- $I^*$ — the **ridge point**: the intensity at which compute time equals transfer time; a property of the hardware
- **compute-bound** — $I > I^*$: the arithmetic units are the limit; faster memory would not help
- **bandwidth-bound** (or memory-bound) — $I < I^*$: the memory system is the limit; faster arithmetic would not help, and the arithmetic units are idle a fraction $1 - I/I^*$ of the time
- **roofline** — the plot of attainable FLOP/s against $I$: a sloped line ($I \cdot W$) meeting a flat roof ($\Pi$) at the ridge point
- **TFLOP/s** — $10^{12}$ FLOP per second; **TB/s** — $10^{12}$ bytes per second

### If removed

Without the roofline, the two counts of steps 4–5 have no rule for combining into a time, and the natural rule (FLOPs over peak) is wrong for every decode step ever run. With it, one division decides which hardware property a workload is paying for. That decision says which optimisations can help it. Fewer FLOPs cannot speed up a bandwidth-bound pass; fewer bytes cannot speed up a compute-bound one.

### Example

The two machines' ceilings:

| | $\Pi$ | $W$ | ridge $I^* = \Pi / W$ |
|---|---:|---:|---:|
| H100 SXM, bf16 dense | 989 TFLOP/s | 3.35 TB/s | **295.2 FLOP/byte** |
| Mac, fp32 on MPS | 4.0 TFLOP/s `[ESTIMATE]` | 273 GB/s | **14.7 FLOP/byte** |

The Mac's peak is not published. 4.0 TFLOP/s is an estimate of what PyTorch achieves on its GPU in fp32, consistent with the 2–6 TFLOP/s range carried since M2 `[ESTIMATE]`. Build Stage 1 measures it, and measures the bandwidth too, which in practice sits somewhat below the specification. The H100's ridge is twenty times the Mac's: it has 247 times the arithmetic and only 12 times the bandwidth. A workload that is compute-bound on the laptop can be bandwidth-bound on the datacenter chip.

R's prefill, from steps 4 and 5:

| | $F$ | $B$ | $I = F/B$ | vs ridge | $F/\Pi$ | $B/W$ | bound |
|---|---:|---:|---:|---|---:|---:|---|
| Mac | $2.719\times10^{10}$ | $4.405\times10^{8}$ | 61.7 | above (14.7) | 6.80 ms | 1.61 ms | compute: **6.80 ms** |
| H100 | $2.719\times10^{10}$ | $2.202\times10^{8}$ | 123.4 | below (295.2) | 27.5 µs | 65.7 µs | bandwidth: **65.7 µs** |

The same pass is compute-bound on one machine and bandwidth-bound on the other. On the H100, R's 128 tokens are not enough cooking per trip to keep the chef busy. Step 8 finds how many are. *In the repo: `bench/roofline.py`: `predict_pass_time`. `bench/ceilings.py` measures $\Pi$ and $W$ on the device it runs on (build Stages 1 and 5).*

---

## Step 7 — The third term: overhead per pass

> **Regime:** overhead-bound, for small models.

### Why

The head chef calls out every instruction to the line: "chop", "sear", "plate". The line cannot start a task until it is called, and calling takes a moment however small the task. For a banquet the calling is lost in the cooking. For a single small dish made of many tiny tasks, the kitchen spends more time calling than cooking.

An accelerator works the same way. The forward pass is not one operation. It is hundreds of separate **kernels**: one per matrix multiplication, one per elementwise operation, one per normalisation. The host must issue each one: decide what to run, prepare its arguments, hand it to the accelerator. The accelerator also has a minimum time per kernel, however little work the kernel does.

The roofline of step 6 assumes the compute units are never idle for want of instructions. That is true when each kernel does a lot of work, and false for a small model whose kernels each take microseconds. A simpler design, ignoring this term, is right for the 8-billion-parameter model of M2 §7 and badly wrong for the 110-million-parameter one served here. The build will measure it on the Mac, and on most hardware it is the largest term for this model.

### Operation

$$
t_{\text{pass}} \;\approx\; \max\!\Big(\frac{F}{\Pi},\ \frac{B}{W},\ n_k \cdot t_k\Big) \qquad (\text{plus a fixed synchronisation gap per pass when the host must wait for a result})
$$

### Terms

- **kernel** — one program launched on the accelerator to perform one operation; a forward pass is a sequence of them
- **launch** — the host issuing a kernel to the accelerator
- $n_k$ — kernels per forward pass; a property of the implementation, not the model's mathematics
- $t_k$ — the effective cost per kernel when kernels are tiny: the host's issue time, or the accelerator's minimum per-kernel time, whichever is larger
- **asynchronous launch** — the host queues kernels and moves on without waiting. While each kernel takes longer than issuing the next, the host runs ahead and issuing costs nothing; when kernels are shorter, the accelerator waits for the host. That is why the three terms combine as a maximum rather than a sum. On an ordinary processor with no accelerator, the same cores issue each operation and then do its work, nothing overlaps, and the overhead adds to the larger of the other two terms
- **synchronisation** — the host waiting for the accelerator to finish, to read a result. The decode loop must do this once per pass, to learn which token was sampled before it can decide whether to stop. So the host cannot run ahead across passes, only within one
- **overhead-bound** — $n_k t_k$ exceeds both other terms: the pass is limited by how fast operations can be started, not by arithmetic or memory
- **kernel fusion** — writing several operations as one kernel (a whole attention computation, a whole normalisation), which cuts $n_k$ and the activation traffic of step 5 together
- **CUDA Graphs** — on NVIDIA hardware, recording a fixed sequence of kernels once and replaying it with one launch, which removes most host issue time; CUDA (Compute Unified Device Architecture) is NVIDIA's GPU programming platform. Serving engines capture their decode passes this way
- **compilation** — tools such as `torch.compile` that fuse operations and generate kernels automatically from the model's code

### If removed

Without the third term, a small model is predicted to run at its bandwidth floor and measures several times slower. The gap gets blamed on memory, and optimisations aimed at bytes change nothing. With it, the remedy is clear: fewer, larger kernels (fusion), cheaper launches (graphs, compilation), or more work per kernel (batching, Part 5). The overhead per pass is fixed whatever the batch size, so serving $B$ requests per pass divides it by $B$ per token.

### Example

Counting kernels: PyTorch's profiler run over one decode pass of M2's `model.py` at `s110m`'s configuration records about 890 operation events that launch work. By type:
- 113 matrix multiplications: 7 per block times 16, plus the head
- 210 multiplies, 130 copies, 97 additions
- the normalisation's power, mean and reciprocal-square-root operations, about 33 each
- the slicing and stacking for rotary position (M2 §5's encoding of each token's position as a rotation of its query and key vectors)
- the mask and the softmax

That is about 55 per block. Prefill launches the same operations on larger tensors. The overhead term on each machine:

| | $t_k$ `[ESTIMATE]` | $n_k t_k$ | vs steps 4–6 |
|---|---:|---:|---|
| Mac, PyTorch eager on MPS | 7 µs | $890 \times 7 = 6.23$ ms | just below the 6.80 ms compute term for R's prefill |
| H100, PyTorch eager | 5 µs | $890 \times 5 = 4.45$ ms | **68× the 65.7 µs bandwidth floor** |
| H100, fused (~10 kernels per block) and graph-captured | ~2 µs | $165 \times 2 = 0.33$ ms | still 5× the floor |

For R's prefill, the Mac's three terms are 6.80 ms (compute), 1.61 ms (bandwidth) and 6.23 ms (overhead). It is compute-bound by a hair, so the prediction is $\max(6.80, 1.61, 6.23) = 6.80$ ms. On the H100 the overhead swamps everything: the 110M model is far too small to keep a datacenter accelerator busy one request at a time, even with production kernels. Large models fare differently. M2 §7's 8-billion-parameter model reads 16 GB per pass, about 4.8 ms at the H100's bandwidth, which dwarfs a few hundred microseconds of launches. That is why the roofline was developed for, and works for, large models. Part 4 shows what the third term does to decode on the Mac. *In the repo: `bench/ceilings.py`: `measure_launch_overhead` measures $t_k$. `bench/roofline.py`: `count_kernels` counts $n_k$ with PyTorch's profiler and adds the term to `predict_pass_time` (build Stages 1 and 5).*

---

## Step 8 — Prefill's regime, and R's time to first token

> **Regime:** compute-bound above the crossover length; bandwidth-bound below it. · **Exact.**

### Why

The order's preparation round. Steps 4–7 price it on both machines; this step asks how its regime depends on the size of the order. Prefill's intensity grows with the number of tokens in the pass. The book is carried once whatever the prompt length, and every extra token adds a full token's worth of cooking. So there is a prompt length below which the round is the corridor's problem and above which it is the chef's: the **crossover length**. It equals the ridge point translated into tokens.

This is the precise sense of the curriculum's claim that prefill is compute-bound. It holds when the pass contains enough tokens. A 128-token prompt on a datacenter accelerator does not qualify, which is why production servers prefill several prompts in one pass, or long prompts in large pieces. A simpler reading, "prefill is always compute-bound", gets the H100 example of step 6 wrong. It also misses why Part 5's chunked-prefill budget is a few hundred to a few thousand tokens per pass, not 128.

The pass's last position produces the scores from which R's first answer token is sampled. So this step also fills in R's first clock.

### Operation

Crossover length, from step 6's ridge with $F$ and $B$ as functions of $P$ (steps 4–5):

$$
P^* = \min\big\{P : F_{\text{prefill}}(P) / B_{\text{prefill}}(P) \ge I^*\big\} \;\approx\; \frac{I^*\, b_w}{2} \quad \text{(weights dominating bytes and FLOPs)}
$$

$$
\text{TTFT} \;=\; W_q + t_{\text{tokenise}} + t_{\text{prefill}} + t_{\text{sample}} + t_{\text{send}}
$$

### Terms

- $P^*$ — the crossover prompt length: below it a single prompt's prefill is bandwidth-bound, above it compute-bound
- $I^* b_w / 2$ — the approximation's logic: each weight costs $b_w$ bytes to read and does 2 FLOPs per token, so $P$ tokens give intensity about $2P / b_w$, which equals $I^*$ at $P = I^* b_w / 2$
- **batched prefill** — several requests' prompts processed in one pass; their tokens add to the pass's FLOPs, while the weights are still read once
- $t_{\text{sample}}$ — applying the sampler to one row of 4,096 scores; microseconds
- $t_{\text{send}}$ — detokenising one token and writing it to the open connection; microseconds, plus network time to the client, which is outside the server

### If removed

Without the crossover length, a prefill benchmark run at one prompt length is taken to describe all of them. A server tuned on long prompts and deployed on short ones, or the reverse, finds its TTFT far from the prediction, in a direction the benchmark could not show. Without TTFT broken into components, the queue (step 3) hides inside "prefill is slow" and the wrong thing gets optimised.

### Example

Crossover lengths, solving with the exact $F$ and $B$:
- **Mac (fp32, ridge 14.7):** $P^* = 31$ tokens. The approximation gives $14.7 \times 4 / 2 = 29$. Almost every prompt on the Mac is compute-bound.
- **H100 (bf16, ridge 295.2):** $P^* = 312$ tokens. The approximation gives $295 \times 2 / 2 = 295$. R's 128 tokens fall well short.

Batching prefills on the H100. Put R in one pass with three other 128-token prompts, 512 tokens in all:
- $F = 4 \times 27{,}186{,}954{,}240 = 1.087\times10^{11}$ FLOPs. Each prompt attends only within itself.
- $B = 215{,}000{,}320 + 512 \times 40{,}960 = 235{,}971{,}840$ bytes. The book is still carried once; four trays are written.
- $I = 460.9$, above the ridge: compute-bound, $1.087\times10^{11} / 989\times10^{12} = 110.0$ µs for all four.

That is 27.5 µs per prompt, against 65.7 µs for R alone: 2.4 times cheaper per prompt, from sharing one trip with the book. On the Mac the same four prompts take $4 \times 6.80 = 27.2$ ms. It was already compute-bound, and batching buys nothing per prompt.

R's TTFT, admitted from an empty queue:

| component | Mac | H100 (graph-captured, step 7) |
|---|---:|---:|
| $W_q$ | 0 | 0 |
| tokenise | < 1 ms | < 1 ms |
| prefill | 6.80 ms (compute; overhead 6.23 just below) | 0.33 ms (overhead; floor 65.7 µs) |
| sample + send | ~0.1 ms | ~0.1 ms |
| **TTFT** | **≈ 7–8 ms** | **≈ 0.5 ms** |

Both machines are inside the 200 ms SLO by a wide margin. TTFT is not this request's problem; the queue of step 3 is the only way it becomes one. *In the repo: `bench/sweep.py`: `ttft_vs_prompt_length` sweeps $P$ on the reader's machine and plots measured TTFT against `predict_pass_time`; the bend in the curve is $P^*$ (build Stage 5).*

---

*Part 2 ends with R's prompt processed, its first answer token sampled, and its cache holding 128 positions. The pricing rule for every pass from here on is the larger of three times: arithmetic over peak, bytes over bandwidth, launches times their cost. Part 3 asks where those 128 positions live, and how many more requests' worth fit beside them.*

---

# Part 3 — The memory budget and the paged cache

The accelerator's memory holds three things: the weights, which are fixed; the caches of every request in progress, which grow by one position per request per pass; and the transient workspace of the pass itself. The weights set the floor. The workspace is small. The caches are what decide how many requests can be served at once, and how they are laid out decides how much of the memory is actually used. This part prices R's share and finds where M2's cache wastes most of it.

```mermaid
flowchart TD
    M[Accelerator memory] --> U[Usable share]
    M --> X[Reserved by system]
    U --> WT[Weights: fixed,\nN x bytes per weight]
    U --> WS[Workspace: per pass,\nsmall at inference]
    U --> CB[Cache budget:\neverything left]
    CB --> RQ[Per-request caches:\ngrow 1 position per pass]
    RQ --> FR{Laid out how?}
    FR -->|contiguous, reserved\nat max length| WASTE[Most of it unused]
    FR -->|fixed-size blocks\non demand| FULL[Nearly all used]
```

## Step 9 — Weights: the fixed floor

### Why

The walk-in has a fixed floor area, and the recipe book takes its shelf first. Whatever is left holds the orders' trays. The book's shelf is set by two numbers: how many entries it has, and how much ink each entry takes. Printing every number at half the size halves the shelf, and halves the weight carried on every trip (step 5). Part 6 returns to the second effect; this step is about the first.

There is a simpler view: the device has 80 GB, so 80 GB is available. It fails twice. Part of the memory is not available to the engine at all: the system and the framework hold some, and on the Mac the operating system lets the GPU use only part of the shared memory. And whatever the weights do not take is not free; it is the cache budget, the quantity that decides how many requests run at once.

### Operation

$$
M_{\text{weights}} = N \cdot b_w, \qquad M_{\text{cache budget}} = f \cdot M_{\text{device}} - M_{\text{weights}} - M_{\text{workspace}}
$$

### Terms

- $M_{\text{weights}}$ — bytes of weights resident in accelerator memory; the whole model must be resident, every layer, and in a mixture-of-experts model every expert (M2 §9: each token passes through only a few of many feed-forward "expert" blocks, but all of them must be stored, because any token may be routed to any of them)
- $M_{\text{device}}$ — the accelerator's memory: 80 GB on an H100 SXM; on the Mac, the 24 GB shared by processor and GPU
- $f$ — the fraction of device memory the engine is allowed to use. Serving engines take it as a setting; vLLM's default is 0.9. On Apple silicon the operating system caps what the GPU may hold, and PyTorch reports the cap as `torch.mps.recommended_max_memory()`
- $M_{\text{workspace}}$ — transient memory for a pass's activations and the framework's own buffers (step 11)
- $M_{\text{cache budget}}$ — what is left for request caches

### If removed

Without the weight floor, a model is planned onto hardware it does not fit. Without the budget subtraction, the number of requests that can run at once is overestimated by the weight size. For a small model on a large device that is negligible; for a large model it is decisive. A 70B model in bf16 needs 140 GB for weights alone, and an 80 GB device cannot serve it without splitting the model across several devices or shrinking its weights.

### Example

R's model:

| | Mac (fp32) | H100 (bf16) |
|---|---:|---:|
| $M_{\text{weights}} = 107{,}500{,}160 \times b_w$ | 0.430 GB | 0.215 GB |
| usable, $f \cdot M_{\text{device}}$ | 16 GB `[ESTIMATE — Stage 3 prints the real cap]` | $0.9 \times 80 = 72$ GB |
| workspace | 1 GB `[ESTIMATE]` | 1 GB `[ESTIMATE]` |
| **cache budget** | **14.57 GB** | **70.78 GB** |

The weights are a rounding error on both machines: 0.3% of the H100's usable memory. This model is the extreme case of the next step's lesson: memory goes to caches, not weights. For contrast, M2 §7's 8-billion-parameter model in bf16 takes 16 GB of the H100's 72, leaving 55 GB for caches. *In the repo: `bench/roofline.py`: `memory_budget`; `serve/paged_cache.py`: `PagedKVCache.from_budget` sizes the cache pool from this subtraction (build Stage 3).*

---

## Step 10 — The cache: per token, per request, and how many fit

### Why

Each order's tray grows by one note per plated item, and every note is the same size for a given kitchen. Multiply the note size by the order's length to get the tray. Divide the shelf space left after the book by the tray to get how many orders the kitchen can hold at once.

That quotient is the most important capacity number in serving. Part 5 shows that throughput comes from running many requests in the same pass, and this division caps how many can be in the pass. The simpler planning rule, "the device has room for the model, so it can serve it", is true for one request and silent about the fiftieth. The cache's size per token is fixed by the architecture's attention shape: layers, key-value heads, head size. M2 §7's lineage of attention variants exists to shrink exactly this number.

### Operation

$$
m_{\text{token}} = 2\, L\, g\, d_h\, b_{kv}, \qquad m_{\text{request}} = m_{\text{token}} \cdot S_{\text{req}}, \qquad n_{\max} \approx \frac{M_{\text{cache budget}}}{m_{\text{request}}}
$$

### Terms

- $m_{\text{token}}$ — cache bytes per token: key and value (the 2), every layer ($L$), every key-value head ($g$), each of size $d_h$, at $b_{kv}$ bytes per number
- $S_{\text{req}}$ — the positions a request's cache holds: its prompt plus every generated token fed back in. The final token is sampled but never fed back, so it is never cached
- $m_{\text{request}}$ — one request's cache at its full length
- $n_{\max}$ — the number of such requests that fit at once, if memory could be allocated exactly. Step 12 shows that M2's layout does not allow that
- $g$ — key-value heads; equal to the query heads in multi-head attention, fewer in grouped-query attention (step 5's refresher), effectively replaced by a compressed latent in multi-head latent attention (step 17)

### If removed

Without the per-request cache size, batching (Part 5) is planned with no limit and fails when memory runs out mid-generation, at a batch size nobody computed. Without it, the comparison between attention variants has no unit. Grouped-query attention with 8 key-value heads instead of 32 is a 4× larger batch at the same memory, and that is the number that matters to a server.

### Example

R's cache, from $m_{\text{token}}$ of step 5's refresher: $2 \times 16 \times 10 \times 64 = 20{,}480$ numbers per token, which is 81,920 bytes in fp32 and 40,960 bytes in bf16. R's cache ends at $S_{\text{req}} = 128 + 63 = 191$ positions: the prompt, plus 63 of its 64 output tokens, because the last one (end-of-text) is never fed back.

| | Mac (fp32) | H100 (bf16) |
|---|---:|---:|
| $m_{\text{token}}$ | 81,920 B | 40,960 B |
| $m_{\text{request}}$ for R, 191 positions | 15.6 MB | 7.82 MB |
| cache budget (step 9) | 14.57 GB | 70.78 GB |
| tokens' worth of cache that fit | 177,856 | 1,728,149 |
| **$n_{\max}$, R-sized requests, exact allocation** | **931** | **9,047** |

R's cache is 3.6% of the model's weight bytes: one request costs almost nothing, nine thousand cost everything. For contrast, M2 §7's 8B model with grouped-query attention (32 layers, 8 key-value heads of size 128) stores $2 \times 32 \times 8 \times 128 \times 2 = 131{,}072$ bytes per token in bf16. A 4,096-token request holds 512 MiB, so the 55 GB left beside its weights holds about 104 such requests. Large models with long contexts run out of cache room long before they run out of compute. *In the repo: `cache.cache_bytes` (M2) for $m_{\text{token}}$; `bench/roofline.py`: `memory_budget` returns $n_{\max}$ (build Stage 3).*

---

## Step 11 — Activations and workspace at inference

### Why

The counter beside the stove holds what is being worked on this round, and is cleared after it. Training kept every intermediate result of the forward pass so the backward pass could use it. M2 §10 and M3 counted that memory, and it dominated training. Inference has no backward pass, so each intermediate is needed only until the next operation consumes it.

What remains is a per-pass workspace that scales with the number of tokens in the pass. Its largest items are the feed-forward block's widened vectors, and the attention score matrix if it is written out in full. The score matrix is the one item that grows with the square of length: every query scored against every key. It is small here, impossible at long context, and step 23's target. The simpler assumption, that inference memory is like training memory, overstates workspace by orders of magnitude and leads to batches far smaller than the hardware allows.

### Operation

$$
M_{\text{workspace}} \;\approx\; \underbrace{T_{\text{pass}} \cdot d_{\text{ff}} \cdot b}_{\text{feed-forward intermediates}} \cdot k \;+\; \underbrace{h \cdot T_{\text{pass}} \cdot S \cdot b}_{\text{scores, if materialised}} \;+\; \text{framework buffers}
$$

### Terms

- $T_{\text{pass}}$ — tokens in the pass: the prompt length in prefill, the batch size in decode
- $d_{\text{ff}}$ — the feed-forward width; $k$ — the handful of such tensors alive at once (gate, up, their product)
- $h \cdot T_{\text{pass}} \cdot S$ — attention scores for one layer: every head, every query in the pass, every key it attends to; freed when the layer finishes
- **materialised** — written out in full to main memory; IO-aware attention (step 23) computes the same result without ever doing so
- **framework buffers** — memory the runtime keeps for its own use: cached allocations, kernel scratch space

### If removed

Without accounting for workspace, the cache budget of step 9 is overstated, and the server runs out of memory on the first long prompt. With training-style accounting, it is understated, and the batch is capped at a fraction of what fits. The square-law term is the reason long-context serving needed a new attention implementation rather than more memory.

### Example

R's prefill on the Mac, in fp32:
- one feed-forward intermediate: $128 \times 2{,}560 \times 4 = 1.31$ MB
- one layer's scores: $10 \times 128 \times 128 \times 4 = 0.66$ MB, freed before the next layer
- at the model's full 512-token context, the scores grow to 10.5 MB per layer

All of it is under 1% of step 9's 1 GB allowance. For contrast, a model with 32 heads at 32,768 tokens would need $32 \times 32{,}768^2 \times 2$ bytes $= 64$ GiB for one layer's scores in bf16, which no device holds. That is the case step 23's tiling exists for. *In the repo: nothing new to implement; `serve/paged_cache.py`: `PagedKVCache.from_budget` reserves the workspace allowance before sizing the pool (build Stage 3).*

---

## Step 12 — Reservation and fragmentation

### Why

The walk-in's shelves, and how trays are placed on them. The simplest policy reserves, for every order on arrival, a shelf length long enough for the largest order the kitchen could ever receive, in one unbroken run. Then a tray never has to move, and no order can run out of room midway. M2's `KVCache` does exactly this: one tensor per batch row, sized to the full context.

The cost is shelf space that holds nothing. The space is reserved but not yet written while the order is still being plated. It is reserved and never written when the order finishes early, which is almost always. Even a smarter policy that reserves each order's exact maximum still leaves gaps between runs as orders come and go. A new order needing a long run then cannot be placed, although enough space is free in total.

The serving literature measured how much this cost and named it. Before paged caches, the best systems stored actual token data in only 20.4–38.2% of the memory they had set aside for caches. The rest was waste of these three kinds, and that waste capped batch size. This is the curriculum's "unnamed bottleneck": the limit on throughput was not compute or bandwidth, but how many requests' caches fit, and that was set by layout, not capacity.

### Operation

For a request with prompt $P$, cap $n_{\max}$, final length $S_{\text{req}}$, and reservation $R_{\text{res}}$ slots in one contiguous run:

$$
\text{utilisation} = \frac{\text{slots holding data}}{\text{slots reserved}}, \qquad \underbrace{R_{\text{res}} - S_{\text{req}}}_{\text{internal fragmentation}}, \qquad \underbrace{S_{\text{req}} - S_{\text{now}}}_{\text{reserved, not yet written}}, \qquad \text{external fragmentation: } \sum \text{holes} \ge \text{need} > \max \text{hole}
$$

### Terms

- **slot** — space for one position's cache entry: $m_{\text{token}}$ bytes
- $R_{\text{res}}$ — slots reserved: the full context in M2's design; $P + n_{\max}$ in the exact-maximum design
- $S_{\text{now}}$ — slots written so far; rises by one per pass
- **internal fragmentation** — space inside an allocation that is never used, because the request ended before its reservation did
- **reserved, not yet written** — space that will be used, but holds nothing while the request runs; waste for its whole duration
- **external fragmentation** — free space split into holes, each smaller than what a new request needs, so the request is refused although the total free space would fit it
- **contiguous** — one unbroken run of addresses; required whenever the attention code assumes a request's keys sit next to each other in memory

### If removed

Measuring only allocated memory, the server looks full and is not: two-thirds of its cache memory holds nothing. The batch is capped at a third of what memory could support, and so is throughput, since Part 5 shows throughput rises with batch. Without the measurement, nobody knew that was where the limit was, because the allocator reported the memory as in use.

### Example

R under M2's layout, in bf16:
- R reserves the full context: $512 \times 40{,}960 = 20.97$ MB.
- It ends holding 191 positions. Utilisation at the end is $191/512 = 37.3\%$.
- Averaged over R's life, while it fills from 128 to 191, it is $(128 + 32)/512 = 31\%$: inside the measured 20–38% range.

| H100 cache budget 70.78 GB | per request | requests that fit |
|---|---:|---:|
| exact allocation (step 10) | 7.82 MB | 9,047 |
| M2's full-context reservation | 20.97 MB | **3,375** |

Reservation alone cuts R-sized concurrency to 37% of what memory could hold. The exact-maximum policy reserves $P + n_{\max} = 128 + 96 = 224$ slots, which is better, but external fragmentation appears. Three requests A, B, C reserve 224, 320 and 224 slots, filling a 768-slot region. A and C finish, leaving 448 slots free in two holes of 224. A new request needing 352 slots is refused, though 448 are free. *In the repo: `serve/paged_cache.py`: `fragmentation_report` runs a trace through both layouts and prints utilisation and peak concurrency for each (build Stage 3).*

---

## Step 13 — The paged cache

> **Exact.**

### Why

The fix: stop reserving shelf runs. Cut the shelving into small trays of fixed size. Hand an order one tray when it needs one, and record, in a list per order, which trays hold its notes and in what order. A tray can be anywhere in the walk-in, because the list says where to find it. When an order finishes, its trays go back on the pile. Every tray is the same size, so any returned tray fits any future need: no holes, no external fragmentation. An order holds at most one partly filled tray, so internal waste is less than one tray per order. Reservation disappears, because a tray is handed out only when the previous one is full.

This is **paging**, borrowed from how operating systems give each program the illusion of one contiguous memory while placing its pieces anywhere in physical memory through a table. The serving version is **PagedAttention**, and the system built around it, vLLM, reported 2–4× the throughput of the best prior systems at the same latency. The gain came mostly from fitting more requests into each batch.

The price is indirection. The attention computation must read each request's keys and values through its table instead of from one run, which needs a kernel written for it. A simpler workaround, compacting the memory by moving trays together whenever holes appear, costs a full copy of the cache on every compaction and stalls the engine while it runs.

### Operation

With block size $b$ positions, each request keeps a block table, and position $p$ of a request lives at:

$$
\text{physical block} = \text{table}[\,\lfloor p / b \rfloor\,], \qquad \text{offset} = p \bmod b, \qquad \text{blocks held} = \lceil S_{\text{now}} / b \rceil, \qquad \text{waste} < b \text{ slots per request}
$$

$$
\text{allocate on write: if } p \bmod b = 0, \text{ take a block from the free list;} \qquad \text{finish: return all blocks;} \qquad \text{share: reference count} > 1 \Rightarrow \text{copy before writing}
$$

### Terms

- $b$ — the **block size**, in positions; vLLM's default is 16. Smaller blocks waste less but make tables longer and memory reads more scattered
- **block** — $b$ positions' worth of cache for every layer, key and value: $b \cdot m_{\text{token}}$ bytes
- **block table** — per request, the list of physical block numbers holding its positions $0, b, 2b, \dots$ in order
- **free list** — the blocks not owned by any request; allocation pops one, release pushes back
- $\lfloor\cdot\rfloor$, $\lceil\cdot\rceil$, $\bmod$ — round down, round up, remainder
- **reference count** — how many requests' tables point at a block; a block shared by several requests (identical prompt prefixes, several samples from one prompt) is freed only when the count reaches zero
- **copy-on-write** — when a request must write into a block it shares, it first copies the block and points its own table at the copy, so the others are unaffected
- **PagedAttention** — attention computed by reading keys and values through block tables, in place, with no gather into a contiguous buffer
- **paging** — the operating-system technique: a program's memory is divided into fixed pages, mapped to physical frames anywhere through a page table

### If removed

Without blocks, every request needs a contiguous reservation, and step 12's 20–38% utilisation returns, with the batch capped accordingly. Without block tables, a request's cache cannot grow past its first allocation without moving. Without reference counts and copy-on-write, identical prompt prefixes must be stored once per request. Step 33 shows that sharing them saves both memory and prefill time.

### Example

R's cache in 16-position blocks.
- **After prefill:** positions 0–127 fill blocks 1–8 exactly; the table has eight entries.
- **During decode:** the first decode pass writes position 128, so $128 \bmod 16 = 0$ and a ninth block is taken from the free list. More blocks are taken at positions 144, 160 and 176.
- **At the end:** $\lceil 191/16 \rceil = 12$ blocks, 192 slots, one of them empty. Waste is 1 slot (0.5%), against 321 under M2's layout.

| | Mac (fp32) | H100 (bf16) |
|---|---:|---:|
| block bytes, $16 \times m_{\text{token}}$ | 1,310,720 | 655,360 |
| blocks in the cache budget | 11,116 | 108,009 |
| R-sized requests (12 blocks each) | 926 | **9,000** |

Paging recovers 9,000 of the 9,047 that exact allocation would hold: 99.5%, up from 37% under reservation. With realistic mixed lengths the average waste is half a block per request, about 7.5 slots. R's first four blocks hold the 64-token preamble every request shares; step 33 keeps them in place with reference counts so later requests skip recomputing them.

```mermaid
stateDiagram-v2
    [*] --> Free
    Free --> Owned: request writes position p, p mod 16 = 0
    Owned --> Shared: second request maps same prefix
    Shared --> Owned: one sharer finishes
    Shared --> Owned: sharer writes -> copy-on-write gives it a new block
    Owned --> Free: owner finishes or is preempted
```

The build's version reads keys and values through the block table by gathering them into a contiguous buffer before attention. It is exact, as PagedAttention is, but it pays one extra copy per pass that a real PagedAttention kernel avoids. Build Stage 3 measures that copy's cost. *In the repo: `serve/paged_cache.py`: `BlockAllocator` (free list, reference counts, copy-on-write) and `PagedKVCache` (block tables, `append_slots`, `gather`); `tests/test_paged_cache.py` checks paged logits equal contiguous logits within $10^{-5}$ (build Stage 3).*

---

*Part 3 ends with R's 128 prompt positions in 8 blocks, room on the H100 for nine thousand requests like it, and the layout that made the difference. Part 4 produces R's answer, one pass per token.*

---

# Part 4 — Decode, one token at a time

From here on, each pass of the model produces one token for R. Every pass reads the whole recipe book to do one token's cooking. That is the regime the whole chapter has been building towards.

```mermaid
sequenceDiagram
    participant H as Host (scheduler, sampler)
    participant A as Accelerator
    participant C as Client
    loop until end-of-text or 96 tokens
        H->>A: launch ~890 kernels: one position for R
        A->>A: read all weights + R's cache, write 1 position
        A->>H: 4,096 scores (synchronise)
        H->>H: sample next token, check stop
        H->>C: stream decoded text
    end
    H->>H: free R's 12 blocks
```

## Step 14 — A decode step's cost

> **Regime:** bandwidth-bound on the roofline; overhead-bound for this model on both machines. · **Exact.**

### Why

A plating round for one order. To plate one item the chef needs the whole recipe book, carried in from the walk-in, plus the order's tray of notes. The cooking itself is one item's worth: a few seconds of work against a long trip down the corridor. So the chef stands idle while the corridor delivers. That is what bandwidth-bound means, and in a single-request decode step almost all of the book's journey is wasted on one token.

M2 §7 stated this as a one-line fact. Step 6's roofline makes it a number: decode's arithmetic intensity is about 2 FLOPs per weight divided by the bytes per weight, so 1 FLOP per byte in 16-bit and 0.5 in 32-bit. That is two hundred to three hundred times below the H100's ridge point.

This one fact explains why API output tokens cost several times input tokens. A prompt's tokens share one pass. An answer's tokens each need a pass of their own. The simpler model, pricing tokens by FLOPs, would make input and output cost the same, since each token is the same arithmetic. The price lists say otherwise, and the bytes say why.

### Operation

A decode pass for one request whose cache holds $S$ positions after this pass's write:

$$
F_{\text{decode}}(S) = F_{\text{lin}} + F_{\text{head}} + a\,S, \qquad B_{\text{decode}}(S) = N\, b_w + S \cdot m_{\text{token}}, \qquad I_{\text{decode}} = \frac{F_{\text{decode}}}{B_{\text{decode}}} \approx \frac{2}{b_w}
$$

$$
t_{\text{decode}} = \max\!\Big(\frac{F_{\text{decode}}}{\Pi},\ \frac{B_{\text{decode}}}{W},\ n_k t_k\Big), \qquad \text{TPOT} \approx t_{\text{decode}} + t_{\text{sample}} + t_{\text{sync}}
$$

### Terms

- $F_{\text{decode}}(S)$ — FLOPs for one new token: every weight once ($F_{\text{lin}}$), the head once, attention over $S$ keys
- $B_{\text{decode}}(S)$ — bytes: all weights (the same as prefill, but now for one token), plus the request's whole cache read once
- $I_{\text{decode}} \approx 2/b_w$ — at batch 1 each weight byte supports $2/b_w$ FLOPs: 1 in bf16, 0.5 in fp32; the cache term only lowers it
- $t_{\text{sync}}$ — the gap while the host waits for the scores and decides the next token (step 7); paid once per pass, because the next pass's input is this pass's output
- **memory-bandwidth-bound** — step 6's bandwidth-bound regime; at batch 1, every decode step on every accelerator is in it, or worse, overhead-bound

### If removed

Without the decode count, throughput is predicted from FLOPs. On the H100 that predicts $989 \times 10^{12} / 2.2 \times 10^{8} \approx 4.5$ million tokens per second for one request. The roofline floor allows about 15,000, and the overhead allows about 3,000. The 300-fold error at the floor is what makes every serving technique in Parts 5–7 look unnecessary until it is measured.

### Example

R's decode passes run from $S = 129$ (the first, which writes position 128) to $S = 191$ (the 63rd); the middle one is $S = 160$:

| at $S = 160$ | Mac (fp32) | H100 (bf16) |
|---|---:|---:|
| $F_{\text{decode}} = 209{,}715{,}200 + 5{,}242{,}880 + 40{,}960 \times 160$ | 221,511,680 | 221,511,680 |
| $B_{\text{decode}}$: weights + $160 \times m_{\text{token}}$ | 443,107,840 | 221,553,920 |
| $I_{\text{decode}}$ | **0.50** | **1.00** |
| $F/\Pi$ | 0.055 ms | 0.22 µs |
| $B/W$ (the roofline floor) | 1.62 ms | 66.1 µs |
| $n_k t_k$ (step 7) | 6.23 ms | 0.33 ms (graph-captured) |
| **$t_{\text{decode}}$** | **6.23 ms**, overhead | **0.33 ms**, overhead; floor 66.1 µs |

The two regimes side by side: R's prefill intensity was 61.7 (Mac) and 123.4 (H100); its decode intensity is 0.50 and 1.00, 123 times lower on both machines.

Per token, on the H100 floor, a prefill token costs $65.7\text{ µs} / 128 = 0.51$ µs and a decode token 66.1 µs: 129 times more. On the Mac, with overhead, it is $6.80/128 = 0.053$ ms against 6.23 ms: 117 times. Published prices charge output at four or five times input, not a hundred, because Part 5 batches decode until the gap mostly closes.

On the H100's floor, the arithmetic units are idle $1 - 1.00/295 = 99.7\%$ of the time. *In the repo: `bench/roofline.py`: `predict_pass_time` with `pass_flops` and `pass_bytes` in decode mode; `bench/sweep.py`: `throughput_vs_batch` measures it at batch 1 (build Stage 5).*

---

## Step 15 — Sampling, detokenising, streaming

> **Exact.**

### Why

The item is plated and goes out to the table at once, not when the order is complete. Three small jobs sit between the scores and the diner, all on the host, all per token. First, choose the token: M2's sampler with this request's settings. Second, turn it back into text. Third, send it down the open connection.

> **Refresher — from M2 §6: the sampler.** The last position's scores are divided by the temperature, truncated by top-k, top-p or min-p, renormalised, and one token is drawn. Temperature 0 means take the highest score. The repetition and presence penalties adjust the scores of tokens already generated before any of this.

Two details make the second and third jobs harder than they look.

Byte-level tokens can end in the middle of a character. A character outside the basic Latin set of ASCII (the American Standard Code for Information Interchange) is several bytes in UTF-8 (Unicode Transformation Format, 8-bit), the standard text encoding, and a merge can split those bytes across two tokens. Decoding each token alone then produces a replacement character where half a letter should be. The streamer must hold back incomplete bytes until the next token completes them.

Stop strings can span tokens too. If the client says "stop at `###`", text that might be the beginning of `###` cannot be sent until the next token shows whether it was.

A simpler design, decoding and sending each token independently, sends broken characters and sends text past a stop string that it then cannot take back.

### Operation

$$
\text{token}_k = \text{sample}\big(z_k;\ \text{settings}\big), \qquad \text{pending} \mathrel{+}= \text{bytes}(\text{token}_k), \qquad \text{send the longest prefix of pending that is complete UTF-8 and cannot begin a stop string}
$$

### Terms

- $z_k$ — the 4,096 scores from pass $k$, for this request
- $\text{bytes}(\cdot)$ — the token's byte string from the tokeniser's vocabulary table (M2's `Tokeniser.vocab`)
- **UTF-8** — the variable-length encoding of text as bytes; one to four bytes per character, and only complete sequences decode
- **pending** — bytes received but not yet sent, because they end mid-character or might begin a stop string
- **server-sent events (SSE)** — the usual streaming format for text APIs: the HTTP response stays open and each chunk is sent as a line `data: …` followed by a blank line; HTTP (hypertext transfer protocol) is the web's request–response protocol
- **device-to-host copy** — moving the sampled token, or the scores, from accelerator memory to the host; it forces the synchronisation of step 7

### If removed

Without the sampler, there is no token. Without holding back pending bytes, every multi-byte character split across tokens reaches the client as a replacement character followed by stray bytes. Without stop-string holdback, text past the stop point leaks to the client. Without streaming at all, the user's perceived wait is the end-to-end latency, 0.41 s for R on the Mac, instead of the TTFT, about 7 ms.

### Example

R's tokens are mostly English and decode one by one. Suppose R's answer contains "café", and the tokeniser's merges end one token on the byte `0xC3` (the first of é's two bytes, `0xC3 0xA9`). The streamer sends "caf", holds `0xC3`, and sends "é" when the next token begins with `0xA9`.

Per token, the host's work is small:
- sampling over 4,096 scores: tens of microseconds `[ESTIMATE]`
- a byte-string lookup and a UTF-8 check: microseconds
- one write to the socket: microseconds, plus whatever the network adds before the client sees it

All of it is inside the step's synchronisation gap, roughly 0.1 ms per token on the Mac and 0.02 ms on the H100 `[ESTIMATE — build Stage 4 measures the host share]`. *In the repo: `sample.sample_next` (M2) per request; `serve/engine.py`: `IncrementalDetokenizer`; `serve/http_server.py`: a minimal standard-library server that streams each request's text as server-sent events (build Stage 4).*

---

## Step 16 — Stopping, releasing, and R's clocks at batch 1

### Why

The last item is plated, the order is done, and its trays go back on the pile at once, because another order is waiting for them. A request stops on the first of three conditions: the end-of-text token is drawn, a stop string appears, or the cap $n_{\max}$ is reached. Its blocks return to the free list, apart from blocks still shared through the prefix index (step 33). Its timestamps close its record. That record is the complete single-request picture this part has built: what one request costs when it has the machine to itself.

That picture is the baseline every later step improves on. Its central number, the decode time per token, is far below what the hardware could deliver across many requests. The simpler policy, keeping a finished request's cache until its connection closes, holds memory hostage to the network: a slow client leaves its blocks unusable while other requests wait for them.

### Operation

$$
\text{stop at pass } k \iff \text{token}_k = \langle\text{eot}\rangle \;\lor\; \text{stop string in text} \;\lor\; k = n_{\max}; \qquad \text{then release blocks with reference count } 0
$$

$$
\text{end-to-end} = \text{TTFT} + (O - 1)\cdot\text{TPOT}, \qquad \text{throughput}_{B=1} = 1 / \text{TPOT}
$$

### Terms

- $\langle\text{eot}\rangle$ — the end-of-text token, id 4,095; M4 trained the model to emit it after an answer
- **release** — returning a finished request's blocks to the free list
- $\text{throughput}_{B=1}$ — tokens per second when one request has the machine: the reciprocal of its TPOT

### If removed

Without prompt release, the cache fills with finished requests and admission (step 3) stalls with the server idle. Without the cap $n_{\max}$, a model that fails to emit its stop token generates until the context is full, holding blocks and compute for text nobody wants. Without the baseline record, Part 5's improvements have nothing to be measured against.

### Example

R draws $\langle\text{eot}\rangle$ as its 64th token, on decode pass 63, and releases its 12 blocks. Its clocks, alone on each machine, with sample-and-sync gaps from step 15:

| clock | Mac | H100 (graph-captured) | H100 at the roofline floor |
|---|---:|---:|---:|
| TTFT (step 8) | ≈ 7.4 ms | ≈ 0.5 ms | ≈ 0.08 ms |
| TPOT | $6.23 + 0.1 \approx 6.3$ ms | $0.33 + 0.02 \approx 0.35$ ms | 0.066 ms |
| end-to-end, $\text{TTFT} + 63 \cdot \text{TPOT}$ | **≈ 0.41 s** | **≈ 23 ms** | ≈ 4.2 ms |
| throughput, $1/\text{TPOT}$ | 158 tokens/s | 2,860 tokens/s | 15,100 tokens/s |

R meets its SLO on both machines with room to spare: TTFT under 200 ms, TPOT under 50 ms. Step 3's queue example used the Mac's end-to-end time, $S = 0.41$ s. One user is served well.

The waste is in the throughput row. The H100 at batch 1 produces 2,860 tokens per second from hardware whose arithmetic could support millions. Even at the floor it is 15,100, with the compute units idle 99.7% of the time. The Mac's 158 tokens per second is set by launching 890 kernels for one token. Part 5 puts many requests in the same pass. *In the repo: `serve/engine.py`: `Engine` stops a request on any of the three conditions, releases its blocks and closes its `RequestMetrics` (build Stage 4).*

---

*Part 4 ends with R answered: 64 tokens, about 0.41 s on the Mac and 23 ms on a graph-captured H100, at batch 1. Every pass read the whole model to produce one token for one request. Part 5 makes each of those passes serve many requests.*

---

# Part 5 — Sharing the machine: batching

Part 4 left the H100's arithmetic units idle 99.7% of the time, and the Mac launching 890 kernels to produce one token. Both waste the same thing: work that could be done in a pass that reads the weights anyway. This part puts many requests into each pass. It first prices what that buys and where it stops. It then builds the scheduling that makes it possible when requests arrive and finish at different times, and ends with the curve that shows the trade between speed per request and the total rate.

```mermaid
flowchart TD
    W[Waiting queue] -->|admit if free blocks| SCH{Scheduler:\nbuild next pass}
    RUN[Running requests:\n1 decode token each] --> SCH
    SCH -->|token budget| P[One forward pass:\nall rows together]
    P --> SA[Sample one token\nper row]
    SA --> CHK{Row finished?}
    CHK -->|yes| FREE[Release blocks,\nslot opens]
    CHK -->|no| RUN
    FREE --> SCH
    SCH -->|out of blocks| PRE[Preempt newest:\nrecompute later]
    PRE --> W
```

## Step 17 — Batched decode: intensity, and the batch that reaches the ridge

> **Regime:** bandwidth-bound below $B^*$, compute-bound above it if $B^*$ exists; overhead shared by the whole batch. · **Exact.**

### Why

One trip down the corridor with the recipe book, and many orders plated from it. If $B$ orders are on the stove in the same round, the book is carried once and used $B$ times, so the cooking per kilogram carried rises $B$-fold. Each order's own tray still has to be fetched, and that part does not get shared. So batching raises arithmetic intensity, but only up to a ceiling set by the trays. Past that point, more orders add tray weight as fast as they add cooking.

Whether the round ever becomes the chef's problem depends on whether that ceiling sits above or below the kitchen's ridge point. The answer is set by the attention design, because the tray's weight per note is the cache's bytes per token, $m_{\text{token}}$.

The simpler rule, "decode becomes compute-bound at batch size equal to the ridge point", counts the book and forgets the trays. It is right for short contexts with small caches. It is wrong for this model, whose cache is large relative to its weights. And it is the source of the qualifier that erratum E2 adds to M2's misconceptions section.

> **Refresher — from M2 §7: the attention variants.** Multi-head attention keeps a key and value head for every query head ($g = h$). Multi-query attention keeps one, shared by all query heads ($g = 1$). Grouped-query attention keeps $g$ heads, each shared by $h/g$ query heads. Multi-head latent attention caches one compressed vector per token per layer, from which keys and values are rebuilt. DeepSeek-V3 caches 576 numbers per token per layer, where multi-head attention at its size would cache 32,768. Each step down the lineage divides $m_{\text{token}}$; M2 called every variant "a memory-bandwidth argument", and this step is the argument.

### Operation

With $B$ requests in the pass, each with $S$ cached positions:

$$
I(B, S) \;=\; \frac{B\,\big(F_{\text{lin}} + F_{\text{head}} + aS\big)}{N\,b_w \;+\; B\,S\,m_{\text{token}}}, \qquad I_\infty(S) = \lim_{B\to\infty} I(B,S) = \frac{F_{\text{lin}} + F_{\text{head}} + aS}{S\,m_{\text{token}}}
$$

$$
B^*(S) \;=\; \frac{I^*\, N\, b_w}{\big(F_{\text{lin}} + F_{\text{head}} + aS\big) - I^*\, S\, m_{\text{token}}} \quad \text{if } I_\infty(S) > I^*; \quad \text{otherwise decode is never compute-bound}
$$

Ignoring the cache ($S\,m_{\text{token}} \to 0$): $B^* \approx I^* N b_w / (2N) = I^*\, b_w / 2$, which is model-independent.

### Terms

- $B$ — the **batch size**: requests whose next token is computed in the same pass
- $I(B, S)$ — the pass's arithmetic intensity: the weights are read once ($N b_w$, shared); each request's cache is read once ($S\,m_{\text{token}}$ each, not shared)
- $I_\infty(S)$ — the ceiling batching can reach: per-request FLOPs over per-request cache bytes
- $B^*(S)$ — the batch size at which the pass reaches the ridge point $I^*$; solving $I(B,S) = I^*$ for $B$
- $I^* b_w / 2$ — the weights-only answer: one 16-bit weight read supports 2 FLOPs per request, so about $I^*$ requests are needed at 16-bit, and $2I^*$ at 32-bit, whatever the model's size
- **compute-bound decode** — reachable only if the attention design keeps the cache small enough that $I_\infty$ exceeds the ridge point

### If removed

Without the batched intensity, batching's gain is unpriced and its limit invisible. With the weights-only formula alone, a model like this one is predicted to become compute-bound at batch 295 on an H100, and never does. Its throughput then levels off at a value the formula cannot explain. The cache term makes three things one fact: why long contexts hurt throughput, why grouped-query and latent attention were adopted, and why compressing the cache (step 24) can matter more than compressing the weights.

### Example

R's model, mid-answer at $S = 160$. Per-request FLOPs are 221,511,680 (step 14). The per-request cache read is $160 \times m_{\text{token}}$: 6,553,600 bytes in bf16, 13,107,200 in fp32.

| $B$ | 1 | 8 | 64 | 256 | 1,024 | $\infty$ |
|---|---:|---:|---:|---:|---:|---:|
| $I(B, 160)$, H100 bf16 | 1.00 | 6.63 | 22.35 | 29.96 | 32.75 | **33.8** |
| $I(B, 160)$, Mac fp32 | 0.50 | 3.31 | 11.17 | 14.98 | 16.38 | **16.9** |

On the H100 the ceiling is $I_\infty = 221{,}511{,}680 / 6{,}553{,}600 = 33.8$ FLOP/byte, against a ridge of 295.2. **This model's decode is never compute-bound on an H100, at any batch size.** At R's final length, $S = 191$, the ceiling falls to 28.5. Counting weights only, $B^* = 295.2 \times 215{,}000{,}320 / 214{,}958{,}080 = 295.3$: the answer the cache term overturns.

On the Mac, with the estimated ridge of 14.7, the ceiling at $S = 160$ is 16.9, just above it:

$$
B^* = \frac{14.65 \times 430{,}000{,}640}{221{,}511{,}680 - 14.65 \times 13{,}107{,}200} = \frac{6.30\times10^{9}}{2.95\times10^{7}} \approx 214
$$

At $S = 191$ the ceiling is 14.2, below the ridge, so there is no $B^*$. Whether the Mac reaches compute-bound decode depends on its true peak, which Stage 1 measures.

What the attention design would change on the H100, same model, $S = 160$:
- **Grouped-query attention with 2 key-value heads:** $m_{\text{token}} = 8{,}192$ bytes, $I_\infty = 169$. Still never compute-bound.
- **Multi-query attention:** $m_{\text{token}} = 4{,}096$ bytes, $I_\infty = 338$, and $B^* = 2{,}264$.

That is the memory-bandwidth argument for each step down M2 §7's lineage, in numbers. *In the repo: `bench/roofline.py`: `decode_intensity` and `batch_for_ridge` (these two formulas); `bench/sweep.py`: `throughput_vs_batch` measures the curve (build Stage 5).*

---

## Step 18 — Static batching

> **Exact.**

### Why

The simplest way to put several orders on the stove together: wait until a group of $B$ has arrived, cook them as one, and start the next group only when every order in this one is finished. That is **static batching**, and M2's `generate` is exactly it. It works, and Part 4's waste falls by up to $B$ times.

It fails in three ways, each mechanical:
- **Padding.** Prompts of different lengths must be padded to the longest, so the first round cooks filler.
- **Idle slots.** Orders finish at different times, but the group runs until its longest order is done. A three-item order sits in its slot through two hundred rounds of plating for someone else.
- **Head-of-line blocking.** An order that arrives just after a group starts waits for the whole group, however short it is itself.

The simpler alternative, batch size 1, has none of these problems and Part 4's throughput. Static batching trades the first problem for the second.

### Operation

For a group of $B$ requests with prompt lengths $P_i$ and output lengths $O_i$:

$$
\text{prefill slots} = B \cdot \max_i P_i, \qquad \text{decode passes} = \max_i O_i - 1, \qquad \text{useful decode fraction} = \frac{\sum_i (O_i - 1)}{B\,(\max_i O_i - 1)}
$$

$$
\text{a request arriving during group } g \text{ starts after } \sum_{\text{rest of } g} (\max_i O_i)\ \text{passes}
$$

### Terms

- **static batching** — fixed groups, admitted together, finished together
- **padding** — filler tokens appended so every row in a pass has the same length; masked out of attention, so outputs are unchanged, but computed anyway
- **slot** — one row of the batch; a slot whose request has finished but whose group has not still occupies a row of every pass
- **head-of-line blocking** — a waiting request held up by the slowest member of the group ahead of it
- **row-pass** — one row in one pass: the unit of decode work

### If removed

Without static batching the server is at batch 1: correct, simple, and wasting most of the hardware (step 16). With it and nothing better, the waste moves into idle slots and padding. On realistic traces, where output lengths vary by tens of times, most row-passes are idle, as the example shows.

### Example

A trace of eight requests arriving together:
- **R:** $P = 128$, $O = 64$
- **X:** $P = 96$, $O = 8$
- **Y:** $P = 200$, $O = 30$
- **Z:** $P = 64$, $O = 200$
- **R′, X′, Y′, Z′:** the same four again

Static batching with $B = 4$:
- **Group 1, R X Y Z:** prefill pads to 200 tokens, so $4 \times 200 = 800$ slots hold 488 real tokens, 61% useful. Then $200 - 1 = 199$ decode passes, set by Z. X finishes after 8 passes and its slot idles for 191. Useful decode row-passes are $63 + 7 + 29 + 199 = 298$ of $4 \times 199 = 796$: 37.4%.
- **Group 2, R′ X′ Y′ Z′:** starts at pass 200. R′ gets its first token at pass 201, and the whole trace finishes at pass 400.

On the Mac, each decode pass at batch 4 is overhead-bound at about 6.23 ms (step 14: launches dominate until the batch is large). R′ therefore waits $201 \times 6.23 \approx 1.25$ s for its first token: six times its 200 ms TTFT target. The trace's 604 output tokens take 400 passes, 1.51 tokens per pass. *In the repo: `serve/scheduler.py`: `StaticBatcher`, the baseline policy (build Stage 4).*

---

## Step 19 — Continuous batching

> **Exact.**

### Why

The expediter's improvement: decide the stove's contents fresh every round, not every group. When an order finishes, its slot is given to the next waiting order in the very next round. No order waits for another's last item, and no slot cooks for a finished order. This is **continuous batching**, also called **iteration-level scheduling**: the batch is re-formed at every forward pass.

Its first description, the Orca system, reported 36.9 times the throughput of the then-standard engine at the same latency on a 175-billion-parameter model. Nearly every serving engine since works this way.

It requires two things static batching did not. First, the pass must handle rows at different positions: one request at position 900 and another at position 3, each needing its own position for the rotary embedding and its own range of keys in attention. Second, memory must be handed out and taken back per request, mid-run. That is step 13's paged cache, and it is why paging and continuous batching arrived together.

The pass groups work by kind. All rows' tokens go through the weight matrices as one stacked matrix, since those operations do not care which request a token belongs to. Attention is done per request over its own cache. That split is called **selective batching**.

A simpler design, padding every row to the longest request's position each pass, keeps the scheduling gain but recomputes padding on every pass. It also needs contiguous caches, which brings back step 12.

### Operation

At every pass $k$:

$$
\text{batch}_k = \underbrace{\{\text{running requests not finished}\}}_{\text{one decode token each}} \;\cup\; \underbrace{\{\text{admitted from the queue while blocks are free}\}}_{\text{their prompt tokens}}
$$

$$
\text{linear layers on } X \in \mathbb{R}^{T_k \times d}, \quad T_k = \sum_{r \in \text{batch}_k} (\text{tokens of } r \text{ this pass}); \qquad \text{attention per } r \text{ over its own blocks, at its own positions}
$$

### Terms

- **continuous batching** (iteration-level scheduling) — re-forming the batch at every pass: finished rows leave, waiting requests join
- $T_k$ — total tokens in pass $k$ across all requests: one per decoding request plus the prompt tokens of any request being prefilled
- **selective batching** — stacking all requests' tokens for the weight-matrix operations, and handling attention per request; the batch is ragged rather than rectangular
- **ragged batch** — rows of different lengths and positions, with no padding
- **rotary position embedding** — M2 §5's way of telling the model where a token sits: each query and key vector is rotated by angles proportional to its position, so attention scores depend on relative position
- **per-row positions** — each token's rotary angles come from its own position in its own sequence, not from a shared offset; M2's `model.forward` takes one offset for all rows, which is why the serving forward is a new function

### If removed

Without iteration-level scheduling, step 18's idle slots and head-of-line blocking return. Without selective batching, every row is padded to the longest each pass. Without per-row positions, the batch is either restricted to requests that started together, or wrong: a request whose rotary angles come from another's position attends to the wrong keys.

### Example

The same eight requests, four slots, re-formed every pass:
- X finishes at pass 8, and R′ takes its slot at pass 9.
- Y finishes at pass 30, and X′ joins at pass 31.
- The rest follow the same way. The whole trace finishes at pass 264, set by Z′, which started at pass 65.

| | static (step 18) | continuous |
|---|---:|---:|
| passes for 604 output tokens | 400 | **264** |
| output tokens per pass | 1.51 | **2.29** |
| R′ first token at pass | 201 | **9** |
| R′ TTFT on the Mac, at ≈ 6.23 ms per pass | ≈ 1.25 s | **≈ 56 ms** |
| idle decode row-passes | 498 | **0** |

The pass count treats every pass as equal. Passes containing a prompt take longer; static batching's padded 800-token prefill is the longest of all, which only widens the gap. Continuous batching meets R′'s TTFT target and static batching misses it by six times, with the same hardware and the same requests.

Z's 200 tokens still set the finish time. A long request cannot be sped up by scheduling, only by making each pass faster. *In the repo: `serve/scheduler.py`: `Scheduler` (continuous policy); `serve/forward.py`: `forward_step`, the ragged forward with per-row positions over the paged cache, whose logits match `model.forward` row by row within $10^{-5}$; `serve/engine.py`: `Engine.step` (build Stages 2 and 4).*

---

## Step 20 — Prefill inside a running batch: chunked prefill

> **Regime:** sizes each pass to stay near the ridge. · **Exact.**

### Why

A new order's preparation round lands in the middle of everyone else's plating. Under continuous batching, a newly admitted request's prompt is processed in the same pass as the running requests' decode tokens. A long prompt makes that pass long, and every running request's next token waits for it. Every diner at the table sees a pause in their stream: a **generation stall**. A sufficiently long prompt stalls the whole batch past its TPOT target.

The fix: cap the tokens per pass with a **token budget**. Each pass carries every running request's one decode token, plus as much of a waiting prompt as fits the remainder. A long prompt is therefore prefilled in **chunks** over several passes. Running requests see short passes. The new request waits a little longer for its first token.

The budget is a dial between the two clocks of step 1: a large budget favours the new request's TTFT, a small one favours everyone else's TPOT. Step 8 also gives it a natural lower bound. A pass with fewer tokens than the crossover length is bandwidth-bound and wastes compute. Production budgets of a few hundred to a few thousand tokens are sized to keep passes compute-bound.

The simpler designs both fail. Prefilling in a separate pass, alone, stalls the running batch just the same, for the length of that pass. Never mixing prefill with decode leaves the hardware bandwidth-bound in every decode pass while prompts wait.

### Operation

$$
T_k = n_{\text{decode}} + c_k \le T_{\text{budget}}, \qquad c_k = \min\big(T_{\text{budget}} - n_{\text{decode}},\ \text{prompt tokens still to prefill}\big)
$$

$$
\text{new request's TTFT} \approx \sum_{\text{its chunks}} t_{\text{pass}}, \qquad \text{running requests' worst gap} \approx \max_k t_{\text{pass}}(T_k)
$$

### Terms

- **generation stall** — a gap in running requests' token streams caused by a long prefill sharing their pass
- $T_{\text{budget}}$ — the most tokens any pass may contain
- $n_{\text{decode}}$ — running requests, one token each
- $c_k$ — the prompt chunk carried in pass $k$
- **chunked prefill** — a prompt processed across several passes in pieces of at most $c_k$ tokens; the cache of earlier chunks is attended to by later ones, so the result is identical to one prefill

### If removed

Without a budget, every admission of a long prompt is a stall for every running request, and TPOT's tail (its p99) is set by the longest prompt in the trace. Without chunking, a prompt longer than the budget can never be admitted at all. Without the dial, TTFT and TPOT cannot be traded against each other: the server gets whichever one the trace happens to favour.

### Example

On the Mac, 64 requests are decoding at $S \approx 160$, and Y's 200-token prompt is admitted. The pass times come from step 7's three-term rule:

| pass | tokens | compute | bandwidth | overhead | **pass time** |
|---|---:|---:|---:|---:|---:|
| normal, 64 decodes | 64 | 3.54 ms | 4.65 ms | 6.23 ms | **6.23 ms** |
| unchunked: 64 decodes + 200 prompt | 264 | 14.24 ms | 4.71 ms | 6.23 ms | **14.24 ms** |
| budget 128: 64 decodes + 64-token chunk (×3) | 128 | ≈ 6.96 ms | 4.69 ms | 6.23 ms | **≈ 6.96 ms** |
| final chunk: 64 decodes + 8 | 72 | 3.98 ms | 4.71 ms | 6.23 ms | **6.23 ms** |

The trade:
- **Unchunked:** every running request's next token takes 14.2 ms, more than twice its normal gap. Y's TTFT is 14.2 ms.
- **Budget of 128:** running requests' gaps stay at about 7.0 ms. Y's TTFT rises to $6.92 + 6.96 + 7.01 + 6.23 = 27.1$ ms.

Both clocks stay inside the SLO here. With prompts of tens of thousands of tokens on a large model, the unchunked pass runs to seconds, and the chunked one is what keeps TPOT intact.

On the H100 the same unchunked pass is overhead-bound at 0.33 ms (compute 57.6 µs, bandwidth 191.8 µs). The small model hides the stall there, and a large one would not. *In the repo: `serve/scheduler.py`: `Scheduler.schedule_step(token_budget=…)` builds each pass under the budget (build Stage 4).*

---

## Step 21 — Scheduling policy and preemption

> **Exact.**

### Why

The expediter's rules. When the stove has room, which waiting order goes next? Usually the one that arrived first: **first-come, first-served**. When the shelves run out mid-service, because the running orders' trays have grown to fill them, one order must be taken off the stove so the others can continue. The usual choice is the one admitted most recently, which has the least work invested. Its trays are either moved to a store room and brought back later (**swapping**) or thrown away and remade from the order ticket when it returns (**recomputation**).

Paged allocation makes this necessary and affordable. Admission is optimistic: a request is let in when its prompt fits, without reserving room for an answer whose length nobody knows. So occasionally the shelves fill.

The simpler policy, reserving room for the maximum answer at admission, never needs preemption. It is step 12's reservation again, with its 31% utilisation.

### Operation

$$
\text{admit } r \iff \text{free blocks} \ge \lceil P_r / b \rceil + 1; \qquad \text{if a running request needs a block and none is free: preempt the most recently admitted}
$$

$$
\text{cost}_{\text{swap}} = \frac{2 \cdot \text{blocks} \cdot b \cdot m_{\text{token}}}{W_{\text{host link}}}, \qquad \text{cost}_{\text{recompute}} = t_{\text{prefill}}(S_{\text{now}})
$$

### Terms

- **first-come, first-served** (FCFS) — admit in arrival order; engines also offer priority classes (step 35)
- **admission rule** — the prompt's blocks plus one for the first generated token must be free
- **preemption** — stopping a running request and releasing its cache so others can proceed; it rejoins the front of the queue
- **swapping** — copying a preempted request's blocks to host memory and back when it resumes; costs twice the cache size over the host link
- **recomputation** — discarding the blocks and, on resumption, prefilling the prompt plus everything generated so far; exact, because the model is deterministic given the tokens
- $W_{\text{host link}}$ — bandwidth between accelerator and host memory: about 64 GB/s each way for the PCIe Gen5 ×16 connection of an H100 SXM server (PCIe: peripheral component interconnect express, the standard expansion bus); not applicable on Apple silicon, where the memory is already shared

### If removed

Without an admission rule, requests are started that cannot get their first block. Without preemption, a server that runs out of blocks stops dead: every running request needs one more block and none can get it. Without a choice between swap and recompute, preemption is either always expensive (swapping long caches over a slow link) or always wasteful (recomputing caches that would have been cheap to keep).

### Example

R at $S = 160$ holds 10 blocks.
- **Swapping it on the H100** moves $2 \times 10 \times 655{,}360 = 13.1$ MB over 64 GB/s: about 0.20 ms.
- **Recomputing it** is a 160-token prefill: compute 34.5 µs, bandwidth floor 66.1 µs. Overhead-bound at 0.33 ms with production kernels, which is comparable.

For short sequences the two cost about the same, and engines that support both choose by length `[ESTIMATE — engine defaults vary and change between versions]`. On the Mac there is no separate host memory to swap to, so recomputation is the option. R is never preempted in this trace: the H100 holds 9,000 requests like it (step 13), and the Mac 926.

```mermaid
stateDiagram-v2
    [*] --> Waiting: arrives
    Waiting --> Running: admitted (prompt blocks free)
    Running --> Running: one token per pass, block per 16 tokens
    Running --> Waiting: preempted (blocks released, recompute later)
    Running --> Finished: end-of-text, stop string, or cap
    Finished --> [*]: blocks released
```

*In the repo: `serve/scheduler.py`: `Scheduler.admit` and `Scheduler.preempt` (recomputation); `tests/test_scheduler.py` checks that a preempted and resumed request produces the same tokens as an uninterrupted one (build Stage 4).*

---

## Step 22 — The throughput–latency frontier

### Why

The kitchen manager's chart. Put more orders on the stove per round and the kitchen serves more plates per hour. But each round takes longer, so each diner waits longer between items. Plotted for every batch size, the two numbers trace a curve: the **throughput–latency frontier**. The deployment chooses a point on it. The SLO from step 1 marks the slowest acceptable rounds; within that limit, the point with the most plates per hour is the cheapest way to meet the target.

Two features of the curve matter. First, the **knee**: past some batch size, throughput stops rising and only latency grows. That is the kitchen at the limit of whichever ceiling binds, and adding orders past the knee buys nothing. Second, **goodput**: throughput counts every token, but a request that missed its target has failed its user. The rate of requests served within the SLO is the number that should be maximised.

The simpler policy, "run the largest batch that fits in memory", lands past the knee. Every request is slow, and the throughput is the same as at a far smaller batch.

### Operation

$$
\text{throughput}(B) = \frac{B}{t_{\text{pass}}(B)}, \qquad \text{TPOT}(B) \approx t_{\text{pass}}(B), \qquad B_{\text{op}} = \arg\max_B\ \text{throughput}(B) \ \text{ s.t. } \ \text{TPOT}(B) \le \tau_2,\ B \le n_{\max}
$$

$$
\text{goodput} = \frac{\text{requests completed within the SLO}}{\text{second}}
$$

### Terms

- **throughput–latency frontier** — the set of (TPOT, throughput) pairs achievable by varying batch size; points inside it are worse on both axes
- **knee** — the batch size beyond which throughput is within a few percent of its ceiling while TPOT keeps rising
- $B_{\text{op}}$ — the operating batch size: the most throughput the SLO and memory allow
- **goodput** — the rate of requests that met their SLO; the measure the frontier is ultimately chosen for
- $\tau_2$ — the TPOT target from step 1, 50 ms

### If removed

Without the frontier, a server is tuned on one axis: maximum throughput, and every request is slow, or minimum latency, and the hardware sits idle. Without goodput, a configuration that serves many tokens but misses most requests' targets looks better than one that serves fewer tokens to satisfied users.

### Example

R's model at $S = 160$, three-term pass time from steps 7, 14 and 17:

| $B$ | Mac: pass time (binding term) | Mac tokens/s | H100: pass time (binding term) | H100 tokens/s |
|---:|---|---:|---|---:|
| 1 | 6.23 ms (overhead) | 161 | 0.33 ms (overhead) | 3,030 |
| 64 | 6.23 ms (overhead) | 10,273 | 0.33 ms (overhead) | 193,939 |
| 128 | 7.72 ms (bandwidth) | 16,579 | 0.33 ms (overhead) | 387,879 |
| 256 | 14.18 ms (compute) | **18,058** | 0.57 ms (bandwidth) | 453,104 |
| 512 | 28.35 ms (compute) | 18,058 | 1.07 ms (bandwidth) | **480,388** |
| 1,024 | does not fit (step 13: 926 max) | — | 2.07 ms (bandwidth) | 495,301 |
| ceiling | $\Pi / F_{\text{decode}} = 18{,}058$ | | $W / (S\,m_{\text{token}}) = 511{,}169$ | |

**The Mac** passes through all three regimes:
- overhead-bound to about batch 96, where throughput rises in proportion to $B$ at constant TPOT
- briefly bandwidth-bound
- compute-bound from about batch 214 (step 17's $B^*$), where throughput is flat at 18,058 tokens per second

The knee is at about 256, TPOT 14.2 ms. Going from 256 to 512 doubles TPOT for no throughput. The SLO would allow batch 900, at TPOT 49.8 ms, and buy nothing.

**The H100** is overhead-bound to about batch 128. It then becomes bandwidth-bound on cache reads and approaches 511,169 tokens per second, step 17's cache ceiling. The SLO never binds: at the memory limit of 9,000 R-sized requests, TPOT is about 21 ms.

The frontier counts decode passes only, and each request also needs its prefill. R's total arithmetic is 27.2 GFLOP of prefill plus $\sum_{k=1}^{63} F_{\text{decode}}(128 + k) = 13.96$ GFLOP of decode: 41.1 GFLOP, two-thirds of it prefill.
- **On the compute-bound Mac,** a stream of R-like requests is limited to $4\times10^{12} / 4.11\times10^{10} = 97$ requests per second, about 6,200 output tokens per second. That is a third of the decode-only ceiling.
- **On the H100,** compute would allow 24,000 R-like requests per second. Cache bandwidth allows about 8,100, so decode binds.

Which phase limits a deployment depends on the machine as much as the model. *In the repo: `bench/sweep.py`: `frontier` sweeps $B$, measures TPOT and throughput, and plots them against `predict_pass_time`; exercise 2 explains every gap above 20% (build Stage 5).*

---

*Part 5 ends with R served in a batch: one of up to 926 requests per pass on the Mac and 9,000 on the H100, through a scheduler that re-forms every pass, chunks long prompts, and preempts when memory runs out. Each pass now does more work for the same weight read. Part 6 makes each pass move fewer bytes.*

---

# Part 6 — Cheaper passes: IO-aware attention and quantization

Part 5 raised the work done per byte. This part lowers the bytes themselves, two ways. The first changes nothing about the arithmetic, only where intermediate results live, and is exact. The second changes the numbers stored, trading quality for bytes, and is not.

```mermaid
flowchart LR
    B[Bytes per pass] --> A[Attention scores:\nkeep on chip, never\nwrite out]
    B --> W[Weights: fewer bits\nper number]
    B --> K[Cache: fewer bits\nper number]
    A -->|exact| T1[Less traffic,\nsame output]
    W -->|lossy| T2[Faster decode,\nmore memory free]
    K -->|lossy| T3[Higher batch ceiling]
    W --> Q[Quality cliff\nbelow ~4 bits]
```

## Step 23 — IO-aware attention

> **Regime:** moves attention from bandwidth-bound toward compute-bound. · **Exact** (to floating-point rounding).

### Why

The counter beside the stove is small but fast; the walk-in is large but a corridor away. A careless kitchen writes every intermediate result into the walk-in and fetches it back for the next step. Attention, written plainly, does exactly that:
- compute every query's score against every key, and write the full score table to main memory
- read it back to find each row's maximum and sum, normalise, and write the probabilities back out
- read those in again to weight the values

The table has an entry for every query–key pair. It grows with the square of the sequence length, and its round trips through memory soon cost more than all the weights' traffic.

The fix is a principle, not a trick: **count the bytes moved between memory levels, and arrange the computation so the large intermediates never leave the fast memory.** Attention allows it because the softmax can be computed incrementally. Process the keys a block at a time, keep a running maximum and running sum for each query, and rescale the partial output whenever the maximum changes. When the last block has been seen, the result is exactly the softmax over all keys, and the score table never existed in main memory. This is **FlashAttention**'s idea, and each later version applies it more efficiently to newer hardware.

The simpler design writes the table and relies on the memory being fast. It is what M2's `Attention.forward` does. At 512 tokens it costs a little. At 32,000 it cannot run.

### Operation

Naive attention, per layer per head, with $T$ queries and $S$ keys, moves the score table through main memory about four times:

$$
B_{\text{naive}} \approx \underbrace{4\, T\, S\, b}_{\text{write scores, read, write probabilities, read}} + \underbrace{(T + 2S + T)\, d_h\, b}_{\text{read } Q, K, V,\ \text{write } O}
$$

Tiled (IO-aware) attention, keys in blocks $j = 1, 2, \dots$ held on chip, running state per query $(m, \ell, o)$:

$$
m' = \max\!\big(m,\ \max_{s \in j} x_s\big), \qquad \ell' = e^{m - m'}\,\ell + \sum_{s\in j} e^{x_s - m'}, \qquad o' = e^{m - m'}\,o + \sum_{s \in j} e^{x_s - m'}\, v_s, \qquad \text{output} = o_{\text{final}} / \ell_{\text{final}}
$$

$$
B_{\text{tiled}} \approx (T + 2S + T)\, d_h\, b \quad (\text{plus re-reads of } K, V \text{ when the queries do not fit on chip at once})
$$

### Terms

- **softmax** — M2's normalisation of a row of scores into probabilities: exponentiate each score, divide by the sum of the exponentials
- $x_s$ — the score of the current query against key $s$, $q \cdot k_s / \sqrt{d_h}$
- $m$ — the running maximum score seen so far, subtracted before exponentiating so that no exponential overflows
- $\ell$ — the running sum of $e^{x_s - m}$: the softmax's denominator, accumulated
- $o$ — the running weighted sum of values: the softmax's numerator, accumulated
- $e^{m - m'}$ — the correction applied to everything accumulated so far when a larger maximum appears; this is why the result is exact rather than approximate
- **online softmax** — this incremental computation of the softmax
- **tiling** — splitting the computation into blocks that fit in on-chip memory
- **SRAM** — static random-access memory: the fast on-chip memory (registers, shared memory, caches); tens of megabytes on an H100, against 80 GB of HBM
- **FlashAttention** — the IO-aware attention kernel family. The first version (2022) reported 3× on GPT-2 at 1,024 tokens. The third (2024) reached 740 TFLOP/s in fp16 on an H100, 75% of peak, where the second had reached 35%. A version for Blackwell GPUs followed
- **decode attention** — one query per request against its whole cache: there is no score table to speak of, but the cache must be read in full, and kernels split that read across many processors when the batch is small and the context long

### If removed

Without IO-aware attention, the score table's traffic grows as $T \cdot S$. At long context it exceeds the memory itself, and the context length a model can be served at is set by the implementation, not the hardware. With it, attention's bytes grow as $(T + S)\, d_h$: linear in length. This is the change that made 100,000-token contexts servable on the same hardware that struggled at 4,000.

### Example

R's prefill on the Mac, in fp32, $T = S = 128$, ten heads, 16 layers:
- **Naive:** the score tables cost $4 \times 10 \times 128 \times 128 \times 4 = 2.62$ MB per layer, 41.9 MB in all: about a tenth of the 430 MB of weights read in the same pass.
- **Tiled:** $Q$, $K$, $V$ and $O$ cost $4 \times 128 \times 640 \times 4 = 1.31$ MB per layer, 21.0 MB in all, and no score table.

At R's length the saving is a few percent of the pass. For contrast, a 32-head model at 32,768 tokens would need $32 \times 32{,}768^2 \times 2$ bytes $= 64$ GiB per layer for the scores alone in bf16. Naive attention there is not slow; it is impossible. Tiled, the same layer moves its $Q$, $K$, $V$ and $O$, about 2 to 3 GB `[ESTIMATE — depends on head size and grouping]`.

The online softmax on one query over two blocks of keys, scores $(2, 1)$ then $(3, 0)$:
- After block 1: $m = 2$, $\ell = e^{0} + e^{-1} = 1.368$.
- Block 2 raises the maximum to $m' = 3$: $\ell' = e^{-1} \times 1.368 + e^{0} + e^{-3} = 0.503 + 1 + 0.050 = 1.553$.
- The softmax computed directly over all four scores has denominator $e^{2-3} + e^{1-3} + e^{3-3} + e^{0-3} = 0.368 + 0.135 + 1 + 0.050 = 1.553$, identical. *In the repo: `bench/sweep.py`: `compare_attention` times M2's explicit attention against PyTorch's fused `scaled_dot_product_attention` on the reader's device at R's sizes and at the full 512-token context, and checks the outputs agree within $10^{-4}$ (build Stage 5).*

---

## Step 24 — Quantization: what it does to bytes and time

> **Regime:** cuts the bandwidth term; the compute term too only with low-precision arithmetic units. · **Changes output.**

### Why

Print the recipe book in smaller type. Every number takes fewer bits, so the book weighs less and each trip down the corridor is shorter. Decode is bandwidth-bound, so its time falls in proportion. The book also takes less shelf space, leaving more room for trays and therefore larger batches.

**Quantization** stores weights (or cache entries, or both) in fewer bits than they were trained in. Each block of numbers gets a scale factor, so a small integer times the scale approximates the original.

What quantization buys depends on the regime, and getting this wrong is the commonest mistake about it:
- **Bandwidth-bound decode** speeds up, provided the kernel reads the low-bit numbers directly and expands them inside the compute units. A kernel that expands the whole matrix back to 16 bits in main memory first moves more bytes, not fewer.
- **Compute-bound prefill** speeds up only if the arithmetic itself runs at lower precision. 8-bit and 4-bit floating-point matrix units (FP8, FP4) do that; weight-only integer formats do not, so the arithmetic is the same and prefill gains nothing.
- **Cache quantization** shrinks $m_{\text{token}}$. Step 17 showed that sets decode's ceiling at large batch.

The simpler rule, "4-bit is four times faster", is right for one regime, wrong for the others, and silent about quality, which is step 25.

### Operation

$$
b_w^{\text{eff}} = k + \frac{b_{\text{scale}}}{g_q}, \qquad M_{\text{weights}} = N\, b_w^{\text{eff}} / 8 \text{ bytes}, \qquad t_{\text{decode}} \propto N\, b_w^{\text{eff}}/8 + B\, S\, m_{\text{token}}
$$

### Terms

- $k$ — bits per stored value
- $g_q$ — values sharing one scale (the group size); $b_{\text{scale}}$ — bits per scale
- $b_w^{\text{eff}}$ — effective bits per weight including the scales
- **weight-only quantization** — weights stored in low precision and expanded to 16 bits for the arithmetic: int8 with one scale per output channel; int4 with one 16-bit scale per group of 128 values ($4 + 16/128 = 4.125$ bits)
- **FP8** — 8-bit floating point (the E4M3 variant: 4 exponent bits, 3 mantissa bits), for weights and activations; H100 tensor cores compute in it at twice their bf16 rate (1,979 TFLOP/s dense)
- **NVFP4** — NVIDIA's 4-bit floating-point format on Blackwell GPUs: 4-bit values, one 8-bit floating-point scale per 16 values, plus one 32-bit scale per tensor, so $4 + 8/16 = 4.5$ bits
- **MXFP4** — the industry "microscaling" 4-bit format: one 8-bit power-of-two scale per 32 values, so $4.25$ bits
- **KV-cache quantization** — storing cache entries in FP8 or lower, halving or better the $B\,S\,m_{\text{token}}$ term
- **tensor cores** — the matrix-multiplication units on NVIDIA GPUs; their rate at each precision sets $\Pi$ for that precision

### If removed

Without quantization, a 70B model needs 140 GB of 16-bit weights and cannot be served on one 80 GB device at all. With it, 4-bit weights take about 36 GB and the model fits with room for cache. Without the regime analysis, weight quantization is applied to a deployment limited by cache traffic and buys nothing, while cache quantization, which would help, is left out.

### Example

R's model on the H100, $S = 160$:

| format | bits per weight | weight bytes | decode floor, $B = 1$ |
|---|---:|---:|---:|
| bf16 | 16 | 215.0 MB | 66.1 µs |
| int8, per channel | 8 | 107.5 MB | 34.0 µs |
| int4, group 128 | 4.125 | 55.4 MB | 18.5 µs |
| MXFP4 | 4.25 | 57.1 MB | 19.0 µs |
| NVFP4 | 4.5 | 60.5 MB | 20.0 µs |

At batch 1 none of it matters for this model, because step 7's 0.33 ms overhead dwarfs every floor. At batch 256 the cache is 1.68 GB of the 1.89 GB moved per pass:

| at $B = 256$ | bytes per pass | pass time | tokens/s |
|---|---:|---:|---:|
| bf16 weights, bf16 cache | 1.89 GB | 565 µs | 453,104 |
| int4 weights, bf16 cache | 1.73 GB | 517 µs | 494,821 |
| bf16 weights, FP8 cache | 1.05 GB | 315 µs → overhead 330 µs | 775,758 |

Quantizing the weights to 4 bits gains 9%; quantizing the cache to 8 bits gains 71%, until overhead binds. For a 70B model with a small grouped cache at short context the ranking reverses: the weights are the traffic, and weight quantization is what helps.

On the Mac, fp32 to fp16 halves both terms: R's decode floor at batch 1 falls from 1.62 ms to 0.81 ms, which is still under the 6.23 ms overhead, and the bandwidth term at batch 128 falls from 7.72 ms to 3.86 ms. Whether the Mac's GPU computes fp16 faster than fp32 is not published `[ESTIMATE — build Stage 8 times both]`. *In the repo: `bench/quant_sweep.py`: `fake_quantize` stores and expands weights at a chosen bit width and group size, and `--time-fp16` times decode in fp16 against fp32 (build Stage 8).*

---

## Step 25 — Quantization: what it does to quality, and the cliff

> **Changes output.**

### Why

Smaller type loses detail. Every number in the book is rounded to the nearest point on a coarser grid. The question is how coarse the grid can get before the dishes come out wrong.

The arithmetic of a single group is simple. A $k$-bit symmetric grid has $2^k - 1$ levels, spaced so the group's largest value lands on the top level. Each value moves by at most half a spacing. Removing one bit doubles the spacing, so the rounding error roughly doubles. The cliff comes from how errors compound across thousands of weights per output and dozens of layers, and from **outliers**: one large value in a group stretches the grid for every other value in it. Small groups contain the damage at the cost of more scale bits; error-compensating methods choose roundings that cancel rather than add.

The measured picture across model families:
- 8 bits is nearly lossless.
- 4 bits is the sweet spot. A large experimental study found 4-bit almost universally optimal for accuracy per total model bits, from 19 million to 176 billion parameters.
- Plain rounding degrades fast below 4 bits. Error-compensating methods, GPTQ (post-training quantization for generative pre-trained transformers) the best known, hold quality at 3–4 bits on large models, and below 3 bits quality falls off a cliff without far more elaborate methods.

The simpler mental model, "fewer bits, proportionally worse", misses the shape: almost free down to a point, then a cliff.

### Operation

Symmetric absolute-maximum quantization of a group $w_1, \dots, w_{g_q}$ to $k$ bits:

$$
q_{\max} = 2^{k-1} - 1, \qquad s = \frac{\max_i |w_i|}{q_{\max}}, \qquad q_i = \mathrm{round}\Big(\frac{w_i}{s}\Big) \in [-q_{\max}, q_{\max}], \qquad \hat w_i = s\, q_i
$$

$$
|\hat w_i - w_i| \le \frac{s}{2}, \qquad \text{RMS error} \approx \frac{s}{\sqrt{12}} \;\propto\; \frac{\max_i |w_i|}{2^{k-1}}
$$

### Terms

- $s$ — the group's scale: the grid spacing
- $q_i$ — the stored integer; $\hat w_i$ — the value the model computes with
- $\mathrm{round}$ — to the nearest integer; **round-to-nearest** names this simplest method
- **RMS error** — root mean square of $\hat w_i - w_i$; $s/\sqrt{12}$ is the standard deviation of a uniform error on $[-s/2, s/2]$
- **outlier** — a value much larger in magnitude than the rest of its group; it sets $s$ for all of them
- **group size** — values sharing a scale; smaller groups isolate outliers, at the cost of more scale bits
- **GPTQ** — an error-compensating method that quantizes weights one at a time and adjusts the not-yet-quantized ones to cancel the error introduced; 3–4 bits with negligible loss on 175-billion-parameter models in its paper
- **quality cliff** — the bit width below which the model's loss, and every downstream measure, rise steeply rather than gradually

### If removed

Without the error arithmetic, bit width is chosen by what the hardware supports rather than what the model tolerates. Without outlier handling, a format that works on one model collapses on another with heavier-tailed weights. Without the cliff, a deployment saves another bit and loses the model. The loss shows up first on the hardest prompts, which is exactly where nobody is looking, until M7 measures it.

### Example

R's model, at 4 bits in groups of 64 with a 16-bit scale per group, stores $4 + 16/64 = 4.25$ bits per weight: $107{,}500{,}160 \times 4.25 / 8 = 57.1$ MB in place of 430 MB in fp32. What that costs in accuracy starts in one group. Eight weights of the kind found in one group of `s110m`'s matrices, values declared for illustration, one an outlier: $w = (0.12,\ -0.05,\ 0.31,\ -0.27,\ 0.02,\ 0.09,\ -0.14,\ 0.95)$.

| bits | $q_{\max}$ | $s = 0.95 / q_{\max}$ | stored $q$ | RMS error |
|---:|---:|---:|---|---:|
| 8 | 127 | 0.0075 | $(16, -7, 41, -36, 3, 12, -19, 127)$ | 0.0019 |
| 4 | 7 | 0.1357 | $(1, 0, 2, -2, 0, 1, -1, 7)$ | 0.0290 |
| 3 | 3 | 0.3167 | $(0, 0, 1, -1, 0, 0, 0, 3)$ | 0.0768 |
| 2 | 1 | 0.9500 | $(0, 0, 0, 0, 0, 0, 0, 1)$ | 0.1636 |

At 2 bits every ordinary weight in the group is zero: the group is the outlier and nothing else. At 4 bits the dequantized group is $(0.136,\ 0,\ 0.271,\ -0.271,\ 0,\ 0.136,\ -0.136,\ 0.95)$. Two of the seven ordinary weights became zero, and their RMS error is 0.031.

The same seven ordinary weights quantized without the outlier get $s = 0.31/7 = 0.0443$, values $(3, -1, 7, -6, 0, 2, -3)$, and RMS error 0.0098: three times better at the same 4 bits. Smaller groups, which separate the outlier from its neighbours, buy exactly that.

On the reader's model, Stage 8 quantizes every weight matrix by round-to-nearest at 8, 6, 5, 4, 3 and 2 bits, in groups of 64, and measures validation loss against fp32. The prediction, which the measurement replaces `[ESTIMATE]`: 8 bits within 0.01 nats; 6 and 5 bits within a few hundredths; 4 bits a visible rise; 3 bits large; 2 bits near the loss of a model that knows nothing. Small models tend to cross the cliff at higher bit widths than large ones. The first bit width where the loss rises by more than 0.1 nats is the reader's model's cliff. *In the repo: `bench/quant_sweep.py`: `fake_quantize` (these formulas) and `sweep`, which prints the loss table and names the cliff (build Stage 8).*

---

## Step 26 — Smaller models as the other lever

> **Changes output.**

### Why

A different kitchen altogether: a shorter recipe book, carried just as often but weighing a fraction as much. Instead of printing a large book in small type, use a smaller book: a model with fewer parameters, trained or distilled to do the same job. Both cut the bytes per pass. They fail differently. A quantized large model keeps its knowledge and loses precision. A small model keeps full precision and has less to work with.

> **Refresher — from M4 step 28: distillation.** A smaller student model is trained by supervised fine-tuning on responses sampled from a stronger teacher, filtered by a verifier or judge. It is cheap for the student, amortises the teacher's training across every student, and raises the student's coverage beyond what its own base model reached.

Two results order the choice. At a fixed total of model bits, a larger model quantized to 4 bits beats a smaller one at 16 bits (the same study as step 25). And distillation narrows the gap between the small model and the large one on the tasks it was distilled for, and only those.

On-device serving is where the lever is pulled hardest. A laptop or phone has a few hundred gigabytes per second of bandwidth and a few gigabytes of spare memory. The model must be small, quantized, or both, and it serves one user at batch 1, permanently in Part 4's regime. The simpler rule, "always use the biggest model that fits", ignores the latency budget and the batch-1 regime that on-device serving lives in.

### Operation

$$
t_{\text{decode}}^{B=1} \approx \frac{N\, b_w^{\text{eff}} / 8}{W} \quad (\text{batch 1, bandwidth-bound}); \qquad \text{at fixed } N\, b_w^{\text{eff}}: \ \text{larger } N \text{ at 4 bits} \succ \text{smaller } N \text{ at 16 bits}
$$

### Terms

- **on-device** — inference on the user's own hardware: laptop, phone, browser; one user, batch 1, no rental cost, the device's own bandwidth
- $N\, b_w^{\text{eff}}$ — total model bits: the quantity at which the comparison is fair
- $\succ$ — "is preferred to", in measured accuracy at equal total bits
- **student / teacher** — the small distilled model and the large model it learned from

### If removed

Without the second lever, every latency or memory problem is answered by quantizing harder, past step 25's cliff, when a smaller distilled model would have served better. Without the fixed-bits comparison, small full-precision models are chosen where a larger quantized one would win at the same memory.

### Example

R's model is the extreme small case: 0.43 GB in fp32, and overhead-bound on every machine here. For a real on-device budget, M2 §7's 8B model at 4.125 bits per weight is $8\times10^{9} \times 4.125 / 8 = 4.1$ GB. It fits beside the Mac's other work. Its batch-1 decode floor is $4.1\times10^{9} / 273\times10^{9} = 15$ ms per token, about 66 tokens per second; its arithmetic, $2 \times 8\times10^{9} = 16$ GFLOP per token, takes 4 ms at the estimated 4 TFLOP/s, so it is bandwidth-bound. At 16 bits the same model would be 16 GB and 59 ms per token. A 2-billion-parameter model at 16 bits takes the same memory as the 8B at 4 bits and is predicted, by step 25's study, to be the worse of the two. *In the repo: nothing new. `posttrain/sft.py` (M4) run on teacher outputs is distillation, and build Stage 7 uses it to fine-tune the speculative draft model on the target's template.*

---

*Part 6 ends with each pass's bytes cut two ways: exactly, by keeping attention's intermediates on chip, and approximately, by storing fewer bits per number, with the cliff marked. Part 7 gets more than one token out of each pass.*

---

# Part 7 — More tokens per pass: speculative decoding

Batching gives each pass more requests. This part gives each request more tokens per pass. A decode pass that is bandwidth-bound or overhead-bound costs about the same whether it processes one position or five. So if five plausible next tokens could be guessed cheaply, one pass of the large model could check all five at once. The guessing has to be cheap, and the checking has to leave the output distribution exactly as it was.

```mermaid
sequenceDiagram
    participant D as Draft (s5m)
    participant T as Target (ckpt_grpo)
    participant H as Host
    loop each iteration
        D->>D: 4 passes: propose x1..x4 (with q)
        D->>T: x1..x4
        T->>T: 1 pass over 5 positions: p at each
        T->>H: p1..p5
        H->>H: accept xi with prob min(1, p/q), stop at first reject
        H->>H: emit accepted + 1 corrected or bonus token
        H->>T: roll cache back past rejected positions
    end
```

## Step 27 — Speculative decoding: the mechanism

> **Regime:** exploits bandwidth-bound and overhead-bound passes. · **Exact.**

### Why

A junior cook stands beside the chef and plates the next few items ahead, quickly, from a short recipe book of their own. The chef then checks the junior's whole row of guesses in one round. Every guess up to the first wrong one is kept, the wrong one is replaced with the chef's own choice, and the rest are discarded. The junior's book is small, so their rounds are cheap. The chef's round costs nearly the same whether it checks one item or five, because the corridor trip with the big book dominates (step 14). Every accepted guess is an item the chef did not need a round of its own for.

The key is how to accept. A draft token is kept with probability equal to the ratio of the target's probability to the draft's, capped at one. On rejection, a replacement is drawn from the part of the target's distribution the draft under-weighted. This is a form of **rejection sampling**, and it makes the output distribution exactly the target model's: not approximately, exactly, whatever the draft. A bad draft only makes the method slow.

At temperature 0 the rule reduces to "keep the draft token if it is the target's top choice", and the output is identical to the target's own greedy output. This is **speculative decoding** (speculative sampling).

The simpler acceptance rule, "keep the draft's token if the target also ranks it highly", changes the output distribution towards the draft's preferences. The ratio rule is what makes the method safe to deploy.

### Operation

Draft $\gamma$ tokens from the draft model $q$, then run the target $p$ once over all of them:

$$
x_i \sim q(\cdot \mid \text{prefix}, x_{<i}),\ i = 1..\gamma; \qquad p_i = p(\cdot \mid \text{prefix}, x_{<i}),\ i = 1..\gamma+1 \ \text{ from one target pass}
$$

For $i = 1, 2, \dots$: accept $x_i$ with probability $\min\!\big(1,\ p_i(x_i)/q_i(x_i)\big)$. At the first rejection, emit $x' \sim \mathrm{norm}\big(\max(0,\ p_i - q_i)\big)$ and stop. If all $\gamma$ are accepted, emit one more token $x_{\gamma+1} \sim p_{\gamma+1}$.

$$
\text{for any draft: } \ P(\text{emitted token} = x) = q(x)\min\Big(1, \frac{p(x)}{q(x)}\Big) + \Big(1 - \sum_y \min(p(y), q(y))\Big)\,\frac{\max(0, p(x) - q(x))}{\sum_y \max(0, p(y)-q(y))} = p(x)
$$

### Terms

- $q$ — the **draft model**: small, fast, same tokeniser and vocabulary as the target
- $p$ — the **target model**: the one whose output distribution is wanted; here `ckpt_grpo.pt`
- $\gamma$ — tokens drafted per iteration (the number of guesses)
- $p_i, q_i$ — each model's next-token distribution at draft position $i$ (after any temperature and truncation, applied identically to both)
- **one target pass over $\gamma + 1$ positions** — the target sees the prefix plus all $\gamma$ drafts at once (the causal mask gives each position its own distribution), exactly like a short prefill chunk
- $\mathrm{norm}(\max(0, p - q))$ — the **residual distribution**: the part of $p$ the draft under-weighted, rescaled to sum to one
- **bonus token** — when every draft is accepted, the target's distribution at position $\gamma + 1$ is already computed and gives one more token for free
- **rejection sampling** — drawing from a target distribution by proposing from another and accepting with a probability ratio; the identity above is its proof for this case
- **cache rollback** — the target wrote cache entries for all $\gamma$ drafts; entries past the last accepted position are discarded by shrinking the request's length (step 13's table makes this a counter change)

### If removed

Without the ratio rule, either the output distribution shifts towards the draft (a "keep if plausible" rule), or nothing is gained (a "keep if exactly what the target would have sampled" rule needs a shared random draw and still loses the residual correction). Without the bonus token, a perfect draft yields $\gamma$ tokens per iteration instead of $\gamma + 1$. Without cache rollback, rejected tokens stay in the target's cache, and every later token attends to text that was never emitted.

### Example

A three-token toy at one position. Target $p = (0.6, 0.3, 0.1)$ over tokens $(a, b, c)$; draft $q = (0.4, 0.5, 0.1)$. The draft draws:
- $a$ with probability 0.4. Since $p/q = 1.5 \ge 1$, it is always accepted.
- $b$ with probability 0.5. Since $p/q = 0.6$, it is accepted 60% of the time. On rejection the residual $\max(0, p - q) = (0.2, 0, 0)$ normalises to $(1, 0, 0)$, so $a$ is emitted.
- $c$ with probability 0.1. Since $p/q = 1$, it is accepted.

Emitted distribution:
- $P(a) = 0.4 + 0.5 \times 0.4 = 0.6$
- $P(b) = 0.5 \times 0.6 = 0.3$
- $P(c) = 0.1$

That is exactly $p$. The acceptance probability is $\sum_x \min(p(x), q(x)) = 0.4 + 0.3 + 0.1 = 0.8$.

For R, the draft is M3's `s5m`: 5,508,288 parameters, 8 blocks, the same tokeniser. At temperature 0, R's speculative output is token-for-token the target's greedy output, which is the build's exactness test. *In the repo: `serve/speculative.py`: `speculative_step` (draft, verify, roll back) and `accept_reject` (the rule above); `tests/test_speculative.py` checks greedy output is identical to plain greedy, and that on a toy the emitted distribution matches $p$ by a chi-square test (build Stage 7).*

---

## Step 28 — Speculative decoding: the arithmetic

> **Regime:** pays off only while verification stays cheap. · **Exact.**

### Why

How much the junior cook saves depends on two things: how often their guesses are right, and how much their rounds cost compared with the chef's. Each iteration costs $\gamma$ junior rounds plus one chef round, and yields at least one item (the chef's correction) and at most $\gamma + 1$.

The expected yield is a short calculation: the guided derivation of this module. The speedup is that yield divided by the iteration's cost in units of a plain chef round. Three consequences follow from the formula and matter in practice.
- **The draft must be cheap in wall-clock time, not in parameters.** On an overhead-bound machine, time tracks the number of kernels, which tracks layers, not width.
- **The gain shrinks with batch size.** Verification is cheap only while the target's pass is bandwidth-bound or overhead-bound. At large batch, checking five positions per request is five times the arithmetic in a pass that is now compute-bound.
- **The acceptance rate is a property of draft and target together.** A draft trained on different text than the target has learned to write, here a base model drafting for a post-trained one, guesses worse on exactly the tokens the post-training changed.

The simpler estimate, "speedup = tokens accepted per iteration", ignores the draft's cost. It predicts a gain on hardware where the method is a loss.

### Operation

Assume each draft token is accepted independently with probability $\alpha$. The number accepted, $K$, is then:

$$
P(K = k) = \alpha^k (1 - \alpha) \ \ (k < \gamma), \qquad P(K = \gamma) = \alpha^\gamma, \qquad \text{tokens emitted} = K + 1
$$

> **Guided derivation — the expected tokens per iteration.** Starting from the distribution of $K$:
> $$\mathbb{E}[K + 1] = \sum_{k=0}^{\gamma-1} (k+1)\,\alpha^k (1 - \alpha) \;+\; (\gamma + 1)\,\alpha^\gamma.$$
> Two steps remain, and one more to finish. Expand $(1 - \alpha)$ in the sum and collect the coefficient of each power $\alpha^j$: the terms telescope, and with the last term the whole expression becomes $\sum_{j=0}^{\gamma} \alpha^j$. Then sum the geometric series. The result:
> $$\mathbb{E}[\text{tokens per iteration}] = \frac{1 - \alpha^{\gamma+1}}{1 - \alpha}.$$
> The closure is in the module's close file.

With $c$ the ratio of a draft pass's time to a target pass's time, an iteration costs $\gamma c + 1$ target-pass units, so:

$$
\text{speedup} = \frac{1 - \alpha^{\gamma+1}}{(1 - \alpha)(\gamma c + 1)}
$$

### Terms

- $\alpha$ — the **acceptance rate**: the average over positions of $\sum_x \min(p(x), q(x))$, which equals one minus the **total variation distance** $\tfrac12\sum_x |p(x) - q(x)|$ between target and draft; 0.8 in step 27's toy
- $K$ — draft tokens accepted in one iteration
- **independence** — the assumption that each position's acceptance is an independent draw at rate $\alpha$; real acceptances cluster (easy stretches, hard stretches), and the formula is a prediction to check against measurement
- $c$ — the **cost coefficient**: draft pass time over target pass time, measured on the machine, at the batch size in use
- $\gamma c + 1$ — one iteration's cost: $\gamma$ draft passes plus one target pass (the verification pass assumed to cost the same as a one-token pass)
- **speedup** — tokens per unit time with speculation over tokens per unit time without; below 1 is a slowdown

### If removed

Without the arithmetic, speculation is switched on because it sounds fast. On hardware where the draft's passes are not much cheaper than the target's, it is a slowdown, measured only after deployment. Without the batch caveat, a speedup measured at batch 1 is carried to a production batch of hundreds, where it is gone. One draft-head method reported speedups of up to 6.5× at batch 1, and a 1.38× throughput gain at batch 64.

### Example

R with draft `s5m`, $\gamma = 4$, and an illustrative $\alpha = 0.6$, declared here; build Stage 7 measures the real one:

$$
\mathbb{E}[\text{tokens}] = \frac{1 - 0.6^5}{1 - 0.6} = \frac{1 - 0.07776}{0.4} = 2.306
$$

The cost coefficient, on each machine at batch 1:

| | draft pass | target pass | $c$ | speedup $= 2.306 / (4c + 1)$ |
|---|---|---|---:|---:|
| H100, roofline floor (bytes) | $5{,}508{,}288 \times 2 + 160 \times 6{,}144 = 12.0$ MB | 221.6 MB | 0.054 | **1.90×** |
| H100, graph-captured (overhead, step 7) | 85 kernels × 2 µs = 0.17 ms | 0.33 ms | 0.52 | **0.75×** |
| Mac (overhead, step 7) | ≈ 443 kernels × 7 µs = 3.10 ms | 6.23 ms | 0.50 | **0.77×** |

The draft has 5% of the target's parameters, but on an overhead-bound machine it costs half a target pass, because it has half the target's layers and the per-layer kernel count is the same. Speculation with this draft makes R's decode slower on the Mac. It would make it faster only on a machine whose passes are at the bandwidth floor. The prediction for the Mac stands unless the measured $\alpha$ is far higher than 0.6: even a perfect draft ($\alpha = 1$, 5 tokens per iteration) gives $5/3 = 1.67\times$.

At batch 64 on the Mac, verification is no longer free. The target's pass over $64 \times 5 = 320$ positions is compute-bound at 17.7 ms, against 6.23 ms for a plain pass. An iteration costs $4 \times 3.10 + 17.7 = 30.1$ ms for 2.306 tokens per request: 13.1 ms per token, against 6.23 ms without speculation, a 0.48× slowdown.

The draft–target mismatch: `s5m` is a base model; the target was post-trained to answer in a template and stop. The build measures $\alpha$ twice, once with `s5m` as pretrained and once with `s5m` fine-tuned on the same instruction data as the target (M4's `sft.py`, minutes). The prediction is that fine-tuning raises $\alpha$ on R-like prompts `[ESTIMATE]`. *In the repo: `serve/speculative.py`: `expected_tokens_per_iter` and `walltime_factor` (these two formulas); `bench/spec_bench.py` measures $\alpha$ and $c$ on the reader's machine, prints the predicted speedup, then measures the real one (build Stage 7).*

---

## Step 29 — Multi-token prediction and self-drafting

> **Exact** (with the same acceptance rule).

### Why

Step 28's two levers are $\alpha$ (guess better) and $c$ (guess cheaper). A separate junior cook with a separate book is the obvious design, and it is weak on both. Its book differs from the chef's, which limits $\alpha$, and it runs a full stack of its own layers, which limits $c$.

The improvement: let the chef's own preparation produce the guesses. A small extra network attached to the target reads the target's own final hidden state, which already encodes what the target "knows" about the next few tokens, and predicts one or more tokens beyond the next. Because it reads the target's features, its guesses agree with the target far more often. Because it is one or two layers, its cost is a fraction of a pass.

There are two routes to such heads:
- **Multi-token prediction:** train the extra heads during pretraining, as an additional objective. DeepSeek-V3's released checkpoint carries a 14-billion-parameter multi-token-prediction module beside its 671 billion main parameters, described as usable for speculative decoding.
- **Draft heads:** train them afterwards on the target's outputs. EAGLE (Extrapolation Algorithm for Greater Language-model Efficiency) and its successors attach a light network to the target's features. EAGLE-3 reported up to 6.5× at batch 1.

Both are verified with step 27's rule, so the output stays exact. Several candidate continuations can also be verified at once, arranged as a small tree, which raises the expected number of tokens per iteration at the cost of a larger verification pass.

### Operation

$$
q(\cdot \mid \text{prefix}) = \text{head}_\phi\big(h_T^{(L)}\big), \qquad \alpha \uparrow \ \text{(shares the target's features)}, \qquad c \approx \frac{\text{cost of 1–2 layers}}{\text{cost of } L \text{ layers}} \ll 1
$$

### Terms

- $h_T^{(L)}$ — the target's final hidden state at the last position: the same vector its output head reads (M2's residual stream after the last block)
- $\text{head}_\phi$ — a small trained network producing the draft distribution for one or more future positions
- **multi-token prediction (MTP)** — training a model to predict several future tokens at each position, with extra heads; at inference, the extra heads serve as a built-in draft
- **draft head** (EAGLE-style) — a light network trained after the fact to predict the target's next tokens from the target's features
- **tree verification** — drafting several alternative continuations and checking them in one target pass, with an attention mask that keeps branches separate

### If removed

Without self-drafting, speculative decoding needs a separately trained small model with the same tokeniser, which often does not exist for a given target. When one does exist, step 28 shows it may cost too much per pass to help. With it, $c$ falls to a few percent and $\alpha$ rises. That combination is what made speculation standard in production engines for large models at small batch.

### Example

For R, a self-draft head would be one block reading the target's 640-wide final state: about $1/16$ of the target's blocks, so $c \approx 0.06$ even on the overhead-bound Mac. At the illustrative $\alpha = 0.6$, that gives $2.306 / (4 \times 0.06 + 1) = 1.86\times$, where step 28's separate draft gave 0.77×. The build does not train one. That is a training project, and the separate-draft measurement already shows the mechanism and its failure. *In the repo: not built; `serve/speculative.py`'s `accept_reject` would verify a self-draft head's proposals unchanged.*

---

*Part 7 ends with each pass able to emit several tokens: exactly when the draft is cheap in wall-clock time and the batch is small, and as a slowdown otherwise, with the arithmetic that tells which. Part 8 changes not how many tokens come out, but which ones are allowed to.*

---

# Part 8 — Shaping the output: constrained decoding

Some requests need an answer in a fixed format: a number, a JSON (JavaScript Object Notation) object matching a schema, a call to a tool with the right argument types. The model usually produces the format, and "usually" is not good enough for a program that parses the result. This part enforces the format at decode time, at almost no cost, and names the one way it can hurt.

```mermaid
stateDiagram-v2
    [*] --> Start
    Start --> Space: " "
    Space --> Minus: "-"
    Space --> Digits: 0-9
    Minus --> Digits: 0-9
    Digits --> Digits: 0-9
    Digits --> [*]: end-of-text
```

## Step 30 — The constraint as a mask

> **Changes output** (by design).

### Why

The order form lists only what is on the menu, and the chef cannot plate anything else. Before each choice, every item that would break the required format is crossed out, and the chef chooses among the rest.

In decoding, the format is described as a pattern: a regular expression, a JSON schema, or a grammar. At each step it determines which tokens could legally come next, given what has been emitted so far. The sampler sets every other token's score to minus infinity before choosing, which M2's truncation levers already do for other reasons. So the output always matches the format, whatever the model would have preferred.

The simpler designs both fail on reliability:
- **Ask nicely in the prompt.** The model complies most of the time, which a parser cannot rely on.
- **Generate freely, then validate and retry.** This costs a whole generation per failure, and with an unlucky model it never ends.

This extends M2 §6 from choosing among tokens to forbidding them.

### Operation

The pattern compiles to an automaton with states $\sigma$ and transition function $\delta$. For each step:

$$
\text{allowed}(\sigma) = \{\, t \in \mathcal{V} : \delta^*(\sigma, \text{bytes}(t)) \neq \varnothing \,\} \;\cup\; \{\langle\text{eot}\rangle \text{ if } \sigma \text{ is accepting}\}
$$

$$
z'_t = \begin{cases} z_t & t \in \text{allowed}(\sigma) \\ -\infty & \text{otherwise}\end{cases}, \qquad t_{k} = \text{sample}(z'), \qquad \sigma \leftarrow \delta^*(\sigma, \text{bytes}(t_k))
$$

### Terms

- **constrained decoding** (structured output, guided generation) — sampling with a per-step mask derived from a required format
- **regular expression** — a pattern over characters (here: a space, an optional minus, one or more digits); every regular expression compiles to a finite automaton
- **finite automaton** — a set of states and a transition for each (state, character) pair; a string matches the pattern if its characters lead from the start state to an accepting state without hitting a dead end
- $\sigma$ — the automaton's current state; $\delta^*(\sigma, s)$ — the state reached by feeding string $s$ one character at a time, or $\varnothing$ (dead) if some character has no transition
- $\mathcal{V}$ — the 4,096-token vocabulary; $\text{bytes}(t)$ — token $t$'s string
- **mask** — the per-step set of forbidden tokens, applied by setting their scores to $-\infty$ so the softmax gives them exactly zero probability
- **JSON schema** — a description of the allowed shape of a JSON object (field names, types, required fields); compiles to an automaton, or to a grammar when it is recursive

### If removed

Without the mask, structured output is a probability, and every consumer of the model's output carries a retry loop and a failure path. With it, the format is guaranteed, and every request's output parses.

### Example

R's sibling request from M4's arithmetic family: `Question: What is 7 + 5?⏎Answer:`, constrained to the pattern "space, optional minus, digits, then end-of-text". The automaton has four states (the diagram above). From the start state:
- the token ` 12`, a space followed by digits as one token (M2's pre-tokeniser keeps a number's leading space with its digits), goes start → space → digits → digits: allowed, ending in the digits state
- `12` with no space is forbidden: the start state needs a space first
- ` The` dies at `T`: forbidden

In the digits state, digit tokens and end-of-text are allowed and nothing else. How many of the 4,096 tokens survive in each state depends on the reader's merges; the start state keeps the space-prefixed numbers, a few dozen to a few hundred `[ESTIMATE — build Stage 9 counts them]`. Every constrained answer to the held-out arithmetic set parses as an integer: that is Stage 9's gate. *In the repo: `serve/constrain.py`: `AnswerDFA` (the automaton) and `apply_mask` (setting forbidden scores to $-\infty$ inside the sampler) (build Stage 9).*

---

## Step 31 — Compiling the constraint: why it is nearly free, and where it is not

> **Regime:** host-side work on the critical path between passes.

### Why

Crossing out the menu has to happen before every plating round, while the chef waits. Done naively, by testing every item against the format each round, the crossing-out takes longer than the cooking. Done properly, it is a lookup.

For each automaton state, the set of allowed tokens never changes, because it depends only on the state and the token strings. So it can be computed once, in advance, for every state: a table from state to allowed-token mask. At decode time, applying the constraint is one table lookup and one masked fill per request per step. This compilation of a regular expression into a per-state token index is the finite-state formulation of guided generation, and it is what made constrained decoding cheap enough to be a default.

Grammars that allow nesting (JSON objects inside JSON objects) need a stack and have no finite set of states, so the table cannot be built in full. The fix that made them cheap is to split the vocabulary. Most tokens' legality depends only on the automaton's current position, and those can be pre-checked. A small remainder depends on the stack and is checked at run time. One such engine reported up to 100× faster mask generation than earlier systems and near-zero overhead end to end.

The cost that remains is real but narrow, in three places:
- The mask is computed on the host, between passes, inside step 7's synchronisation gap, so any host-side slowness adds directly to TPOT.
- A batch in which every request has a different grammar needs a different mask per row.
- Very large vocabularies (100,000+ tokens) make every per-step operation over the vocabulary larger.

### Operation

$$
\text{compile once: } \ \mathcal{T}[\sigma] = \text{allowed}(\sigma) \text{ as a } |\mathcal{V}|\text{-bit mask, for every state } \sigma; \qquad \text{cost} \approx |\Sigma| \cdot |\mathcal{V}| \cdot \bar\ell \text{ character steps}
$$

$$
\text{per step: } \ \text{mask} = \mathcal{T}[\sigma] \ \ (\text{one lookup}), \qquad \text{naive per step: } |\mathcal{V}| \text{ pattern checks}
$$

### Terms

- $\mathcal{T}$ — the **token index**: allowed-token masks per automaton state, precomputed
- $|\Sigma|$ — the number of states; $|\mathcal{V}|$ — the vocabulary size; $\bar\ell$ — average token length in characters
- **compile** — turning the pattern into the automaton and the automaton into the index, once per pattern, before any request uses it
- **context-free grammar** — a pattern language with nesting (recursion), recognised by an automaton with a stack (a pushdown automaton); JSON in general needs one
- **context-independent tokens** — tokens whose legality at a grammar position does not depend on the stack, and can therefore be pre-checked
- **critical path** — the chain of work each step must wait for; host-side mask computation is on it, because the next pass needs the token this step chooses

### If removed

Without compilation, constrained decoding costs $|\mathcal{V}|$ pattern checks per token per request. In Python on a 4,096-token vocabulary that is milliseconds, comparable to the Mac's whole pass; on a 128,000-token vocabulary it is tens of milliseconds. With compilation, it costs a lookup. That is the difference between constrained decoding as a throughput tax and as a default.

### Example

R's answer pattern: 4 states × 4,096 tokens = 16,384 index entries. Each is built by walking a token's few characters through the automaton: about $16{,}384 \times 3 \approx 50{,}000$ character steps, done once, in tens of milliseconds in Python `[ESTIMATE]`. The index is 4 masks of 4,096 bits, 2 KB.

Per step: one lookup, one masked fill of 4,096 scores. That is microseconds, against the Mac's 6.23 ms pass and the H100's 0.33 ms.

Naive per step: 4,096 pattern checks, each decoding a token and running the automaton on it, a few milliseconds in Python `[ESTIMATE]`. On the Mac that would add a large fraction of a pass to every token. Build Stage 9 times both and reports each as a fraction of the step. *In the repo: `serve/constrain.py`: `TokenIndex` (compiled once per pattern) and `naive_mask` (the per-step baseline), compared by its `--bench` mode (build Stage 9).*

---

## Step 32 — When constraining the format degrades the content `[CONTESTED]`

> **Changes output.**

### Why

Crossing items off the menu does not make the chef any better at choosing among the rest. The mask removes the forbidden tokens' probability and gives it to the allowed ones in proportion. If the model put most of its probability on a forbidden token, because the continuation it was about to write did not fit the format, the constrained choice is made from what was the model's minority view.

Two mechanisms make this concrete:
- **Token boundaries.** A constraint can forbid the tokenisation the model would naturally use: the pattern demands `12` where the model writes ` 12`. The model is then forced into token sequences it rarely saw in training. Re-aligning the constraint to the model's natural token boundaries ("token healing") exists to fix this.
- **Thinking room.** A model that would have reasoned for a few sentences before answering, if forced to emit the answer field first, answers without the reasoning. A format with a reasoning field before the answer field avoids that.

How much this matters in practice is disputed. One study found significant drops in reasoning accuracy under strict format restrictions. A rebuttal re-ran the comparisons with matched prompts and found structured output equal or slightly better (0.78 against 0.77 on a grade-school mathematics set). It attributed the drop to differing prompts and to the parser used to grade the unstructured answers. The chapter leaves it open.

### Operation

$$
p'(t) = \frac{p(t)\,\mathbb{1}[t \in \text{allowed}]}{\sum_{u \in \text{allowed}} p(u)}, \qquad \text{mass removed} = 1 - \sum_{u \in \text{allowed}} p(u)
$$

### Terms

- $p'$ — the constrained distribution; identical in shape to $p$ on the allowed set, scaled up
- **mass removed** — the probability the model put on continuations the format forbids; large values flag a constraint fighting the model
- **token healing** — adjusting the constraint at the boundary between prompt and completion so the model can use its natural tokens

### If removed

Without this caveat, a format is enforced and the drop in answer quality is attributed to the model rather than the constraint. With it, the mass removed per step is a monitored quantity: when the constraint has to remove most of the model's probability, the format or the prompt is wrong.

### Example

Two declared distributions for the first answer token on R's arithmetic sibling `[ESTIMATE — illustrative]`.

The model is ready to answer: $p(\text{` 12'}) = 0.60$, $p(\text{` 13'}) = 0.05$, $p(\text{` The'}) = 0.25$, other 0.10. The allowed set (space-prefixed numbers) has mass about 0.65. The constrained probabilities are ` 12` $0.60/0.65 = 0.92$ and ` 13` $0.05/0.65 = 0.08$. The constraint helped: it removed the verbal detour.

The model wants to explain first: $p(\text{` The'}) = 0.80$, $p(\text{` 12'}) = 0.07$, $p(\text{` 13'}) = 0.03$. The allowed mass is 0.10. The constrained probabilities are ` 12` 0.70 and ` 13` 0.30: a 30% error rate imposed on a model whose planned answer might have been right.

Stage 9 measures held-out arithmetic accuracy with and without the mask on the reader's GRPO checkpoint, which M4 trained to answer immediately. The prediction is no loss there; the loss lives in models trained to reason first. *In the repo: `serve/constrain.py` logs the mass removed per step in `--bench` mode (build Stage 9).*

---

*Part 8 ends with formats guaranteed by a per-state lookup and one masked fill, nearly free once compiled, and with the case in which a guaranteed format costs the answer. Part 9 leaves the single request and prices the service.*

---

# Part 9 — Many requests, many tenants, and the bill

Everything so far priced R's passes. This part prices R's share of a service: work shared between requests, the machine split between phases, many customers on one machine, and the division that turns a rental bill into a price per token.

```mermaid
graph LR
    A[Arriving prompts] --> H{Prefix blocks\nalready cached?}
    H -->|hit| S[Reuse blocks,\nprefill the rest]
    H -->|miss| F[Full prefill]
    S --> PP[Prefill pool]
    F --> PP
    PP -->|KV transfer| DP[Decode pool]
    DP --> O[Streamed tokens]
    T[Tenants, priorities,\nbatch jobs] --> H
    DP --> M[Metering]
    M --> C[Dollars per\nmillion tokens]
```

## Step 33 — Prefix caching

> **Regime:** removes prefill compute. · **Exact** (up to floating-point reduction order).

### Why

A base sauce that many orders start from is made once and ladled out, not made from scratch for every order. Many requests share a prompt prefix: a deployment's fixed system instructions, a few worked examples, a long document asked about repeatedly, the earlier turns of a conversation. The cache entries for those prefix positions are identical across requests, because a position's keys and values depend only on the tokens up to and including it. So they can be computed once and kept.

**Prefix caching** keeps full cache blocks after their request finishes and indexes them by content. A new request whose prompt begins with the same tokens maps those blocks into its own table, using step 13's reference counts, and prefills only the rest. The index keys each block by a hash of its tokens chained with the hash of the block before it. Two blocks match only if everything before them matched too, which is the condition for their contents being equal. A tree over token sequences gives the same lookup with longest-prefix matching. When memory is needed, unreferenced cached blocks are evicted, least recently used first.

The simpler design, caching whole prompts by exact match, misses every request that shares a long prefix and differs in its last few tokens. That describes nearly all of them.

Providers price the saving: several public APIs charge cache hits at a tenth of the normal input price or less.

### Operation

$$
h_j = \mathrm{hash}\big(h_{j-1},\ \text{tokens}[jb : (j+1)b]\big), \qquad \text{reuse blocks } 0..J-1 \text{ where } h_j \text{ is in the index}, \qquad \text{prefill only positions } Jb..P-1
$$

$$
F_{\text{prefill}}^{\text{hit}} = (P - Jb)\,F_{\text{lin}} + F_{\text{head}} + a\sum_{t = Jb + 1}^{P} t
$$

### Terms

- $h_j$ — block $j$'s chained hash: its own tokens plus everything before it, through $h_{j-1}$
- $J$ — the number of leading full blocks found in the index; only full blocks are shared
- **prefix caching** — keeping and reusing the cache blocks of shared prompt prefixes across requests
- **radix tree** — a tree whose paths spell token sequences, with shared prefixes stored once; SGLang's RadixAttention indexes cached blocks this way
- **LRU** — least recently used: the eviction order for cached blocks no request is using
- **reduction order** — the order in which a kernel sums numbers; it can differ with batch composition, so a reused block can differ from a freshly computed one in the last bits of floating point unless kernels are written to be batch-invariant

### If removed

Without prefix caching, every request recomputes its system prompt. For deployments with long shared instructions or many-turn conversations, that is most of the prefill work. It is also most of the cache memory, since every request stores its own copy of the same blocks.

### Example

R's 64-token preamble fills blocks 0–3 exactly. The first request through the server computes them; R finds all four in the index ($J = 4$) and prefills only positions 64–127:

$$
F^{\text{hit}}_{\text{prefill}} = 64 \times 209{,}715{,}200 + 5{,}242{,}880 + 40{,}960 \times \!\!\sum_{t=65}^{128}\! t = 13{,}421{,}772{,}800 + 5{,}242{,}880 + 40{,}960 \times 6{,}176 = 13{,}679{,}984{,}640
$$

That is 13.7 GFLOP, 50.3% of step 4's 27.2. Where it helps, case by case:
- **R's own TTFT, alone on the Mac:** almost nothing. The compute falls from 6.80 to 3.42 ms, under the 6.23 ms overhead, so TTFT goes from 6.80 to 6.23 ms.
- **R's own TTFT, alone on the H100:** nothing. The pass is bandwidth- or overhead-bound and still reads every weight.
- **A stream of R-like requests on the compute-bound Mac:** total arithmetic per request falls from 41.1 to $13.7 + 14.0 = 27.6$ GFLOP, and step 22's ceiling rises from 97 to 145 requests per second (+49%).
- **Memory:** the four shared blocks are stored once, so each R-sized request needs 8 blocks of its own instead of 12. The Mac holds 1,389 of them instead of 926.

At a published price: a hosted model charging \$2 per million input tokens charges \$0.10 per million for cache hits, a twentieth. R's 64 cached tokens would bill at the reduced rate. *In the repo: `serve/prefix_cache.py`: `PrefixCache` (`block_hash` chained as above, `lookup`, `insert`, `evict_lru`); the build checks outputs are identical with the cache on and off, and reports TTFT and hit rate on a trace with shared prefixes (build Stage 6).*

---

## Step 34 — Disaggregated prefill and decode

> **Regime:** lets each phase run on hardware sized for its own regime.

### Why

A large restaurant splits its kitchen: a prep kitchen that does the heavy initial cooking for every order, and a plating line that only plates. Each is staffed and equipped for its own job, and a huge prep job no longer holds up plating.

The two phases of serving want different things. Prefill is compute-bound and long per request; decode is bandwidth-bound and short per pass. Sharing one accelerator, they interfere: step 20's stalls, or chunked prefill's slower first tokens. Separating them onto different pools of accelerators removes the interference. It lets each pool be sized independently: more prefill machines for long-prompt workloads, more decode machines for long answers. It even allows different hardware for each.

The cost is moving the cache. After prefill, the request's cache must be copied over the network to a decode machine before the first decode step. The architecture is called **disaggregated serving**. Research systems reported large gains in goodput, the rate of requests meeting both TTFT and TPOT targets: one reported 7.4× more requests served, or targets 12.6× tighter, than co-located serving. Production frameworks now support it.

The simpler design, one pool doing both phases, is right at small scale and when chunked prefill already keeps both clocks inside their targets. It is the default the separation must beat.

### Operation

$$
\text{TTFT}_{\text{disagg}} = t_{\text{prefill}} + \frac{P \cdot m_{\text{token}}}{W_{\text{network}}} + t_{\text{first decode}}, \qquad \text{decode TPOT unaffected by prefill load}
$$

### Terms

- **disaggregated serving** — prefill and decode on separate accelerator pools, with the cache transferred between them
- **co-located** — both phases on the same accelerators, as in every step before this one
- $W_{\text{network}}$ — the interconnect bandwidth between pools: hundreds of gigabits per second between servers, much more within one
- **goodput** — step 22's measure: requests per second that meet the SLO

### If removed

Without separation, a deployment whose prompts are long and whose answers are long has to choose a chunk budget that serves neither phase well. The prefill and decode capacities scale together whether or not the workload's do. Without the transfer cost in view, disaggregation is applied where the cache is so large that moving it costs more than the interference did.

### Example

R's cache after prefill: $128 \times 40{,}960 = 5.24$ MB in bf16. Over a 400 Gb/s link (50 GB/s) that takes 0.10 ms, invisible next to R's 0.5 ms TTFT on the H100.

For contrast, M2's 8B model at 4,096 prompt tokens has a 512 MiB cache, which takes 10.7 ms over the same link: a real but tolerable addition to a TTFT measured in hundreds of milliseconds at that length. At this module's scale nothing interferes enough to need separating, so the build stays co-located. *In the repo: not built; the build's single engine is the co-located baseline.*

---

## Step 35 — Many tenants on one machine

### Why

A restaurant serves walk-ins, reservations, and catering orders for tomorrow from the same kitchen. Each gets a different promise, and the off-peak hours are filled with work that can wait.

A serving deployment does the same:
- **Many tenants** share one model and one accelerator, each with rate limits.
- **Priority classes** let latency-sensitive traffic jump the queue past bulk work.
- **Batch interfaces** accept jobs with a deadline of hours instead of seconds, and fill the troughs in interactive load. That raises the average utilisation step 36 divides by, and providers pass part of the saving on: public batch prices are half the interactive ones.
- **Adapters** let many fine-tuned variants share one base model's weights. An adapter is a small set of extra low-rank weight matrices per customer, which M10 derives. Requests for different variants can then be batched together over the shared weights.

The simpler deployment, one model per machine and one class of service, leaves the machine idle in every trough and makes every fine-tuned variant cost a full copy of the weights.

### Operation

$$
u = \frac{\text{average tokens/s served}}{\text{tokens/s at the operating point}}, \qquad \text{batch traffic raises } u \text{ by filling troughs, at a price that only has to beat the machine's idle cost}
$$

### Terms

- **tenant** — a customer whose requests share the deployment; isolated by rate limits and, where required, by separate memory
- **priority class** — a scheduling tier; higher classes are admitted first and preempt lower ones (step 21)
- **batch interface** — asynchronous submission with results promised within hours; priced lower because it carries no latency promise
- **adapter** — a small per-customer weight addition (low-rank matrices) applied on top of shared base weights; many adapters can be served in one batch
- $u$ — **utilisation**: the fraction of the operating point's throughput actually used, averaged over time; the quantity step 3 showed is paid for in queueing delay

### If removed

Without multi-tenancy, each customer needs a machine, and each machine idles through its customer's quiet hours. Without priorities, a large batch job admitted ahead of interactive traffic sets everyone's TTFT. Without batch interfaces, the troughs stay empty and $u$ stays low.

### Example

The H100 at its operating point serves about 480,000 of R's tokens per second (step 22). With interactive traffic averaging 40% of that and peaking near it, filling the troughs with batch jobs at half price raises $u$ towards the peak. Step 36 prices the difference. The specific utilisations 40% and 85% are left for the exercises; the chapter's figure is 60%. *In the repo: not built; `serve/scheduler.py` has one class of service, FCFS.*

---

## Step 36 — Dollars per million tokens

### Why

The bill. The kitchen pays rent by the hour whether it cooks or not; the price of a plate is the hour's rent divided by the plates actually served that hour. Every number in this chapter feeds this division. Throughput at the operating point comes from Parts 4–7, the fraction of the hour actually used from step 35, and the rent from the market.

Three lessons are in the arithmetic:
- **Self-hosting cost is dominated by utilisation and by the overhead and batch decisions of Parts 2 and 5**, not by the hardware's peak.
- **Output tokens cost more than input tokens for the reason step 14 gave:** a prompt token shares a pass with its whole prompt, and an output token has a pass of its own, shared only with the batch.
- **A published API price** is the same division with the provider's own hardware, utilisation, precision, batch sizes and margin. Comparing a self-hosted figure against it means attributing each gap to one of those lines.

The simpler comparison, a GPU's hourly price against an API's per-token price with no model in between, has no way to say which side is cheaper at a given load.

### Operation

$$
\$\text{ per million output tokens} = \frac{C_{\text{hour}} / 3600}{u \cdot \text{throughput}_{\text{op}}} \times 10^6, \qquad \text{throughput}_{\text{op}} = \frac{O}{\sum_{\text{per request}} t_{\text{GPU}}}
$$

$$
t_{\text{GPU}} \text{ per request} = \underbrace{(O - 1) / \text{decode tokens/s at } B_{\text{op}}}_{\text{decode share}} + \underbrace{t_{\text{prefill, batched}}}_{\text{prefill share}}
$$

### Terms

- $C_{\text{hour}}$ — the accelerator's hourly price: rental, or ownership cost spread over hours (M12 reconstructs that)
- $\text{throughput}_{\text{op}}$ — output tokens per second at the operating point, prefill included
- $u$ — utilisation, step 35
- $t_{\text{GPU}}$ per request — accelerator time attributable to one request: its share of decode passes plus its share of batched prefill
- **operating point** — step 22's batch size: the most throughput the SLO and memory allow

### If removed

Without the cost model, self-host-versus-buy is decided by anecdote. Without utilisation in the denominator, self-hosting looks cheapest exactly when it is used least. Without the prefill share, workloads with long prompts and short answers are underpriced by a large factor.

### Example

R's model on one H100 at the DeepInfra dedicated rate of \$2.90 per hour, $u = 0.6$, operating at $B = 512$ (step 22):
- decode share: $63 / 480{,}388 = 131.1$ µs of GPU time per request
- prefill share, batched (step 8): 27.5 µs
- total: 158.6 µs per request, so $6{,}304$ requests per second and $6{,}304 \times 64 = 403{,}446$ output tokens per second

$$
\frac{\$2.90 / 3600}{0.6 \times 403{,}446} \times 10^6 = \frac{\$0.000806}{242{,}068} \times 10^6 = \$0.0033 \text{ per million output tokens}
$$

| configuration | output tokens/s at op. point | \$ per M output tokens at $u = 0.6$ |
|---|---:|---:|
| roofline floor, no overhead | 511,169 (decode only) | 0.0026 |
| graph-captured, fused (above) | 403,446 | **0.0033** |
| PyTorch eager (4.45 ms per pass, step 7) | 115,056 (decode only) | 0.0117 |

The overhead decision of step 7 changes the price 3.5×.

The input side: a prompt token costs $27.5 / 128 = 0.21$ µs of GPU time, about \$0.00029 per million at $u = 0.6$. That is a tenth of the output price, for step 14's reason narrowed by batching.

Against a published price, for a model large enough to compare: M2's 8B model in bf16 on the same H100. Assume an average context of 1,000 tokens, 131,072 cache bytes per token (step 10), and batch 128. Each pass moves $16 + 128 \times 1{,}000 \times 131{,}072 \times 10^{-9} = 32.8$ GB, taking 9.8 ms at 3.35 TB/s. It is bandwidth-bound, since the compute term is 2.1 ms, giving 13,082 tokens per second, so

$$
\frac{\$0.000806}{0.6 \times 13{,}082} \times 10^6 = \$0.103 \text{ per million output tokens}
$$

One provider lists an 8B model of this family at \$0.04 per million output tokens, 2.6 times less. That provider's variant is likely served in 8-bit floating point `[ESTIMATE]`, which alone halves both byte terms and brings the estimate to about \$0.05. The rest of the gap is in the lines of the formula: larger batches, higher utilisation, shorter average context, cheaper hardware hours, and a margin nobody discloses. Exercise 4 runs the same attribution at two utilisations against three published prices. *In the repo: `bench/cost.py`: `dollars_per_million`, fed by the measured throughput from Stage 5 or by `predict_pass_time`, with dated prices in `bench/prices.json`; a test reproduces this step's \$0.0033 (build Stage 10).*

---

## Step 37 — What leaves: R's receipt

### Why

The order is closed and the receipt is printed: what the order took, where the time went, and what the kitchen's arrangements saved. Objective 1 asks for exactly this record: every component the request passed through and what each contributed to its latency.

At batch 1 the receipt is dominated by the decode loop, 63 passes for 63 tokens. In a batch, each of those passes is shared, so each takes a little longer for R and serves many others. The receipt also records what each technique in the chapter moved, so a change can be attributed to the step that made it.

The simpler record, one end-to-end number, cannot tell a queueing problem from a kernel problem from a memory problem. The three have different fixes.

### Operation

$$
\text{end-to-end} = \underbrace{t_{\text{net}} + t_{\text{front}} + t_{\text{tok}}}_{\text{host, before}} + \underbrace{W_q}_{\text{queue}} + \underbrace{t_{\text{prefill}}}_{\text{TTFT core}} + \underbrace{(O-1)\,(t_{\text{pass}} + t_{\text{sample}} + t_{\text{sync}})}_{\text{decode loop}} + \underbrace{t_{\text{stream}}}_{\text{last token out}}
$$

### Terms

- $t_{\text{net}}$ — network time between client and server; outside the server's control and its measurements
- $t_{\text{front}}$ — the API front end's authentication, rate limiting and validation
- $t_{\text{tok}}$ — templating and tokenising (step 2)
- $W_q$ — queueing (step 3); zero for R, decisive under load
- $t_{\text{prefill}}$ — step 8's pass, plus any chunking (step 20)
- $t_{\text{pass}}$, $t_{\text{sample}}$, $t_{\text{sync}}$ — steps 14–15, per output token
- $t_{\text{stream}}$ — the last token's decoding and sending

### If removed

Without the receipt, a slow request is just slow. With it, the dominant line names the part of the chapter that addresses it: the queue (step 3), the kernels (step 7), the batch (Part 5), or the memory (Part 3).

### Example

R's receipt on both machines, alone and at the operating point:

| component | Mac, $B = 1$ | Mac, $B = 256$ | H100 graph-captured, $B = 1$ | H100, $B = 512$ |
|---|---:|---:|---:|---:|
| host: front end + tokenise | < 1 ms | < 1 ms | < 1 ms | < 1 ms |
| queue $W_q$ | 0 | 0 (load-dependent) | 0 | 0 (load-dependent) |
| prefill → first token | 6.8 ms | ≈ 17 ms (64-token chunk with 256 decodes, prefix hit) | 0.33 ms | ≈ 1.1 ms |
| per output token | 6.3 ms | 14.3 ms | 0.35 ms | 1.09 ms |
| 63 decode tokens | 400 ms | 900 ms | 22 ms | 69 ms |
| **end-to-end** | **≈ 0.41 s** | **≈ 0.92 s** | **≈ 23 ms** | **≈ 70 ms** |
| machine throughput | 158 tokens/s | 18,058 tokens/s | 2,860 tokens/s | 480,388 tokens/s |

In a batch R waits about twice as long, and the machine serves more than a hundred times as many tokens. Every column meets the SLO (TTFT ≤ 200 ms, TPOT ≤ 50 ms).

What each lever moved, in R's numbers:

| step | lever | what it moved |
|---|---|---|
| 7 | fused kernels, graph capture | H100 per-token time 4.45 → 0.33 ms |
| 8 | batched prefill | H100 prefill per prompt 65.7 → 27.5 µs |
| 13 | paged cache | R-sized requests on the H100: 3,375 → 9,000 |
| 19 | continuous batching | R′'s TTFT on the Mac: 1.25 s → 56 ms |
| 20 | chunked prefill, budget 128 | running requests' worst gap 14.2 → 7.0 ms; Y's TTFT 14.2 → 27.1 ms |
| 22 | batching to the knee | Mac throughput 161 → 18,058 tokens/s; R's TPOT 6.3 → 14.3 ms |
| 24 | FP8 cache | H100 throughput at $B = 256$: 453,104 → 775,758 tokens/s |
| 28 | speculative decoding, `s5m` draft | Mac 0.77× (slower); H100 at the floor 1.90× |
| 31 | compiled format mask | per-step cost: milliseconds (naive) → microseconds |
| 33 | prefix caching | R's prefill 27.2 → 13.7 GFLOP; Mac request ceiling 97 → 145 per second |
| 36 | all of the above, priced | \$0.0033 per million output tokens (graph-captured) against \$0.0117 (eager) |

*In the repo: `serve/engine.py`: `RequestMetrics.receipt` prints this breakdown from the measured timestamps of a real request; `WALKTHROUGH.md`'s traced pass follows one request through every file with its real shapes and values (build Stage 4 and the traced pass).*

---

*The walk ends. One request arrived as text and left as 64 streamed tokens. Its cost was set by three counts per pass (arithmetic, bytes, launches) and by how many other requests shared each pass. Every technique in the chapter either put more work into a pass that was reading the weights anyway, or made the pass move fewer bytes. M6 spends those tokens deliberately: many samples per task, and a verifier to choose among them.*

---

## Common misconceptions

**"A model's speed is its FLOPs per token divided by the accelerator's peak."** That holds only for passes whose arithmetic intensity is above the ridge point (step 6). A decode step at batch 1 does about 1 FLOP per byte of weights read at 16-bit (step 14), two to three hundred times below a datacenter accelerator's ridge, so its time is bytes over bandwidth. For small models it is even slower than that: the time to launch the pass's hundreds of kernels (step 7). The FLOPs-over-peak estimate is off by a factor of hundreds for every decode step at small batch.

**"Prefill is always compute-bound."** Prefill's intensity grows with the number of tokens in the pass, and it crosses the ridge only above a crossover length of about the ridge point times bytes per weight over two (step 8). For a 128-token prompt on an H100 at 16-bit, prefill is bandwidth-bound. Prefill is compute-bound in practice because servers process several prompts, or long chunks, in one pass.

**"Decode becomes compute-bound once the batch size reaches the ridge point."** That counts the weights and forgets the caches. Each request in the batch reads its own cache, which caps arithmetic intensity at per-token FLOPs over per-token cache bytes, however large the batch (step 17). For a multi-head model whose cache is large relative to its weights, that cap can sit below the ridge, and decode is then never compute-bound. Grouped-query and latent attention exist to raise the cap.

**"Batching makes requests faster."** Batching makes each request slower (each pass does more work, so time per output token rises) and the machine more productive. Past the knee of the throughput–latency frontier, it makes requests slower and the machine no more productive (step 22). The operating point is chosen against a latency target, not at the largest batch that fits.

**"Memory that is allocated is memory in use."** Before paged caches, serving systems stored token data in 20–38% of the cache memory they had set aside. The rest was reserved for tokens not yet generated, reserved and never used, or stranded in holes between allocations (step 12). The allocator reported all of it as in use, which is why the limit on batch size, and therefore on throughput, went unnamed.

**"Speculative decoding trades quality for speed."** With the ratio acceptance rule it is exact: the output distribution is the target model's, whatever the draft (step 27). It is also not always faster. The speedup depends on the acceptance rate, on the draft's cost in wall-clock time relative to the target's, and on batch size; on overhead-bound hardware, or at large batch, it is a slowdown (step 28).

**"A draft model with a twentieth of the parameters costs a twentieth as much per pass."** On hardware where passes are limited by kernel launches, a pass's cost tracks the number of layers and kernels, not the parameters. A draft with half the target's layers costs about half a target pass, whatever its width (step 28).

**"4-bit quantization makes inference four times faster."** It cuts the bytes of the weights, which shortens bandwidth-bound decode steps, if the kernels read the low-bit weights directly. It does nothing for compute-bound prefill unless the arithmetic runs in low precision. It does nothing for the cache traffic that dominates large-batch decode (step 24). Where the cache dominates, quantizing the cache helps more than quantizing the weights.

**"Quality falls in proportion to the bits removed."** Measured across model families, quality is nearly flat down to about 4 bits per weight and falls off a cliff below, with plain rounding (step 25). Outliers set each group's scale and decide where the cliff sits; smaller groups and error-compensating methods move it.

**"FlashAttention is an approximation of attention."** It computes exactly the same result (to floating-point rounding) by tiling the computation and using an online softmax, so the score table never leaves on-chip memory (step 23). What it changes is bytes moved, not arithmetic performed.

**"Output tokens cost more because they are harder to compute."** An output token and an input token cost the same arithmetic. Output costs more because each output token needs a pass of its own that reads all the weights, while a prompt's tokens share one pass (step 14). Batching narrows the gap from a hundredfold to the four-to-fivefold ratio of published prices (step 36).

**"A small model is cheap to serve on a large accelerator in proportion to its size."** A small model's passes are limited by kernel launches, not by bytes or arithmetic, so on a large accelerator it runs far below that accelerator's capability unless its kernels are fused, its passes are graph-captured, and its batch is large (step 7). The same model costs 3.5 times more per token served by plain PyTorch than with production kernels (step 36).

**"Prefix caching makes every request faster."** It removes prefill arithmetic for shared prefixes. A request whose prefill is bandwidth-bound or overhead-bound is no faster for it (step 33). The gain appears as throughput when prefill compute is what limits the server, and as memory, because shared blocks are stored once.

**"Constrained decoding is expensive."** Compiled into a per-state token index, enforcing a regular format costs one lookup and one masked fill per step (step 31). The opposite belief, "constraining the format never hurts", is also wrong: forcing a model off the continuation it put most of its probability on can cost answer quality. How much is contested (step 32).

**"Higher utilisation is always better."** Each token gets cheaper in proportion to utilisation (step 36), and queueing delay grows as utilisation over one minus utilisation (step 3). A server sized for cost alone runs where its tail latency is set by the queue.

**"The model is the product; serving is plumbing."** Two serving systems running the same model on the same hardware differ in cost per token by several times, through overhead, batching and memory layout alone (steps 7, 13, 19, 36). For a deployed model, serving decisions set the price, the latency, and whether a feature is affordable at all.

---

## Summary

1. A served request passes through a front end, a tokeniser, a queue, a scheduler, a cache manager, the model executor on the accelerator, a sampler, and a detokeniser and streamer; its latency is scored by time to first token, time per output token, and end-to-end time, against service-level objectives stated for a percentile of requests.
2. Every forward pass costs the largest of three times: its FLOPs over the accelerator's peak, its bytes over memory bandwidth, and its kernel launches times the per-launch cost; the ratio of FLOPs to bytes, the arithmetic intensity, compared with the hardware's ridge point (peak over bandwidth), decides which of the first two binds.
3. Prefill processes a whole prompt in one pass; its intensity grows with tokens per pass, and it is compute-bound above a crossover length of about the ridge point times bytes per weight over two (31 tokens on the Mac in fp32, 312 on an H100 in bf16 for the reader's model).
4. Decode produces one token per request per pass and reads all the weights to do it; its intensity at batch 1 is about two over bytes per weight (1 FLOP/byte at 16-bit), so it is bandwidth-bound on every accelerator, or overhead-bound for small models.
5. For small models in eager frameworks, kernel launch overhead (about 890 kernels per pass for the reader's model) exceeds both other terms; fusion, graph capture, compilation and batching are the remedies.
6. Memory holds the weights (fixed), a small per-pass workspace, and the per-request key-value caches, which grow by one position per pass; the cache budget divided by the per-request cache sets how many requests can run at once.
7. Reserving each request's cache contiguously at maximum length leaves most of it empty: reserved for future tokens, never used, or stranded between allocations. Measured utilisation before paging was 20–38%.
8. A paged cache allocates fixed-size blocks on demand through a per-request block table, wastes less than one block per request, and shares blocks between requests with reference counts and copy-on-write; it made continuous batching practical and raised throughput 2–4× in its first system.
9. Batching shares the weight read across requests, raising decode intensity towards a ceiling of per-token FLOPs over per-token cache bytes; decode becomes compute-bound at a batch size $B^*$ only if that ceiling exceeds the ridge point, which is what smaller-cache attention variants buy.
10. Static batching wastes padding, idle slots and queue time; continuous batching re-forms the batch every pass, needs per-row positions and per-request attention over a paged cache, and on the chapter's trace served the same tokens in 264 passes instead of 400.
11. Chunked prefill caps the tokens per pass, so a long prompt cannot stall running requests; the budget trades the new request's TTFT against everyone else's TPOT and is sized to keep passes compute-bound.
12. The throughput–latency frontier rises with batch size until the binding ceiling is reached and then only latency grows; the operating point maximises throughput within the latency target and memory, and goodput (requests meeting the target per second) is the measure to maximise.
13. IO-aware attention tiles the computation and uses an online softmax so the score table never leaves on-chip memory: exact, with traffic linear rather than quadratic in sequence length.
14. Quantization stores weights or cache in fewer bits with per-group scales; it speeds bandwidth-bound decode in proportion to bytes saved, speeds compute-bound prefill only with low-precision arithmetic units, and frees memory for larger batches.
15. Quality under quantization is nearly flat to about 4 bits per weight and falls off a cliff below; outliers set group scales and decide where the cliff sits; at a fixed total of model bits a larger 4-bit model beats a smaller 16-bit one.
16. Speculative decoding drafts $\gamma$ tokens cheaply and verifies them in one target pass with the acceptance rule $\min(1, p/q)$ and a residual resample, preserving the target's distribution exactly; the expected tokens per iteration are $(1 - \alpha^{\gamma+1})/(1 - \alpha)$ and the speedup divides that by $\gamma c + 1$.
17. Constrained decoding masks every token that would break a required format; compiled into a per-state token index it costs a lookup per step, grammars with nesting need a stack, and forcing a model off its preferred continuation can cost answer quality `[CONTESTED]`.
18. Prefix caching reuses cache blocks of shared prompt prefixes, indexed by chained block hashes; disaggregation runs prefill and decode on separate pools at the cost of moving the cache; multi-tenancy and batch interfaces raise utilisation.
19. Self-hosting cost per million tokens is the hourly price divided by utilisation times throughput at the operating point, prefill included; for the reader's model on one H100 at \$2.90 per hour and 60% utilisation it is \$0.0033 per million output tokens with production kernels and \$0.0117 without, and published API prices are the same division with the provider's hardware, precision, batch, utilisation and margin.

---

## Reading

Ordered, most valuable first. None is needed to reach this module's objectives. Items 1 and 2 are worth reading before the exercises.

- Pope, Douglas, Chowdhery, Devlin, Bradbury, Levskaya, Heek, Xiao, Agrawal & Dean (Google), *Efficiently Scaling Transformer Inference*, November 2022 (MLSys 2023). https://arxiv.org/abs/2211.05102
  The roofline arithmetic of steps 6, 14 and 17 at full scale: the prefill/decode split, memory-bound decode, why multi-query attention changes the batch limit, and partitioning across chips. Read §2–3; ~10 pages. Useful before the exercises (exercise 1 is §2's calculation on newer hardware).
- Kwon, Li, Zhuang, Sheng, Zheng, Yu, Gonzalez, Zhang & Stoica, *Efficient Memory Management for Large Language Model Serving with PagedAttention*, September 2023 (SOSP 2023). https://arxiv.org/abs/2309.06180
  Steps 12–13 at their source: the 20.4–38.2% utilisation measurement and its three causes (§3), block tables and copy-on-write (§4), block-size choice (§7). ~12 pages. Useful before exercise 2.
- Leviathan, Kalman & Matias (Google), *Fast Inference from Transformers via Speculative Decoding*, November 2022 (ICML 2023). https://arxiv.org/abs/2211.17192
  Steps 27–28: the acceptance rule and its proof (§2.3, Appendix A), the expected-tokens formula and the wall-time factor with cost coefficient $c$ (§3). ~8 pages. Useful before exercise 3.
- Dao, Fu, Ermon, Rudra & Ré, *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*, May 2022. https://arxiv.org/abs/2205.14135
  Step 23's principle: the HBM/SRAM accounting (§2–3) and the online softmax with rescaling (Algorithm 1). ~10 pages main text.
- Willard & Louf, *Efficient Guided Generation for Large Language Models*, July 2023. https://arxiv.org/abs/2307.09702
  Steps 30–31: generation as automaton transitions, and the per-state vocabulary index that makes it cheap (§3–4). ~8 pages.
- Yu, Jeong, Kim, Kim & Chun, *Orca: A Distributed Serving System for Transformer-Based Generative Models*, OSDI 2022. https://www.usenix.org/conference/osdi22/presentation/yu
  Step 19's iteration-level scheduling and selective batching at their source. Read §3. ~15 pages.
- Agrawal et al. (Microsoft Research), *Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve*, 2024 (OSDI 2024). https://arxiv.org/abs/2403.02310
  Step 20: generation stalls, chunked prefill, and choosing the token budget. Read §3–4. ~12 pages.
- Zhong, Liu, Chen, Hu, Zhu, Liu, Jin & Zhang, *DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving*, 2024 (OSDI 2024). https://arxiv.org/abs/2401.09670
  Step 34 and step 22's goodput: the interference measurements and the case for separate pools (§2–3). ~12 pages.
- Dettmers & Zettlemoyer, *The case for 4-bit precision: k-bit Inference Scaling Laws*, December 2022 (ICML 2023). https://arxiv.org/abs/2212.09720
  Steps 25–26: the 35,000-experiment sweep behind "4 bits is the sweet spot" and the fixed-total-bits comparison. Read the abstract, §3 and the main figures. ~10 pages.
- Frantar, Ashkboos, Hoefler & Alistarh, *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers*, October 2022. https://arxiv.org/abs/2210.17323
  Step 25's error-compensating method; §3's update rule is the idea worth having. ~10 pages.
- Dong, Ruan, Cai, Lai, Xu, Zhao & Chen, *XGrammar: Flexible and Efficient Structured Generation Engine for Large Language Models*, November 2024. https://arxiv.org/abs/2411.15100
  Step 31's grammar case: context-independent token precomputation and the persistent stack. Read §3. ~10 pages.
- Li, Wei, Zhang & Zhang, *EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test*, 2025. https://arxiv.org/abs/2503.01840
  Step 29's draft heads, and the batch-size result (1.38× at batch 64) that step 28 explains. Read the abstract and the throughput section.
- Tam et al., *Let Me Speak Freely? A Study on the Impact of Format Restrictions on Performance of Large Language Models*, August 2024. https://arxiv.org/abs/2408.02442 — read with the rebuttal, .txt, *Say What You Mean*, https://blog.dottxt.ai/say-what-you-mean.html
  Step 32's dispute: both sides, and what each controlled for. Short.
- Williams, Waterman & Patterson, *Roofline: An Insightful Visual Performance Model for Floating-Point Programs and Multicore Architectures*, Berkeley technical report UCB/EECS-2008-134, October 2008 (published in *Communications of the ACM*, April 2009). https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/EECS-2008-134.html
  Step 6's model at its source, before machine learning. §2 and the first figures. ~10 pages.

---

## Objectives coverage

| # | Objective | Discharged by |
|---|---|---|
| 1 | Trace a request end to end; every component and its latency contribution | System section; steps 1 (clocks), 2 (tokenise), 3 (queue), 8 (TTFT components), 15 (sample, detokenise, stream), 16 (stop, release, single-request clocks), 37 (the full receipt, alone and batched, both machines) |
| 2 | Roofline analysis of a forward pass; prefill compute-bound, decode bandwidth-bound | Steps 4 (FLOPs), 5 (bytes), 6 (roofline, ridge points), 7 (the overhead term), 8 (prefill's regime and crossover length), 14 (decode's intensity and regime) |
| 3 | Arithmetic intensity of a decode step; batch size needed to become compute-bound | Steps 14 (intensity at batch 1), 17 (intensity at batch $B$, $B^*$ derived, its existence condition, worked on both machines and three attention variants), 22 (where the frontier bends) |
| 4 | Paged cache management; fragmentation as the unnamed bottleneck | Steps 10 (cache per request, concurrency), 12 (three kinds of waste, measured 20–38%, R at 37%/31%), 13 (blocks, tables, reference counts, copy-on-write, R in 12 blocks, 9,000 vs 3,375), 21 (preemption) |
| 5 | Expected speculative-decoding speedup from an acceptance rate | Steps 27 (mechanism, exactness proof), 28 (guided derivation of expected tokens, wall-time factor, both machines, batch effect), 29 (self-drafting) |
| 6 | Quantization's effect on bandwidth, throughput and quality; the quality cliff | Steps 24 (bytes, regime-dependence, formats, cache quantization, worked at batch 1 and 256), 25 (rounding error, outliers, the cliff, the sweep), 26 (smaller models as the alternative) |
| 7 | How structured output is enforced at decode time, and its throughput cost | Steps 30 (automaton and mask), 31 (compilation to a token index, cost per step, grammars, where it still costs), 32 (content degradation, contested) |
| 8 | A defensible \$/M-token self-hosting model compared with published API prices | Steps 35 (utilisation), 36 (the formula with prefill share, the reader's model on an H100 three ways, an 8B model against a published price, attribution of the gap), with steps 2 and 33 (published input and cache-read prices) |

---

## Sources and numbers

Every load-bearing number, with source, date and boundary. Running-example values computed in the chapter are marked as such.

- **H100 SXM: 989 TFLOP/s dense bf16, 1,979 dense FP8, 3.35 TB/s, 80 GB.** NVIDIA H100 datasheet (lists 1,979 bf16 and 3,958 FP8 "with sparsity"; dense is half), cross-checked against SemiAnalysis InferenceX's GPU specification table (dense peak), both checked 26 October 2026. Boundary: peak figures; achieved rates in practice are a fraction (step 7, M3 step 8).
- **Ridge points 295.2 (H100 bf16) and 14.7 (Mac fp32) FLOP/byte.** Computed: peak ÷ bandwidth. The Mac's depends on the estimated peak below.
- **Mac: Apple M4 Pro, 24 GB unified memory, 273 GB/s.** Apple's specification via EveryMac's page for the base 14-inch M4 Pro (12-core CPU, 16-core GPU), checked 26 October 2026. The reader reported an 18-core GPU, a configuration no M4 Pro ships in (16 or 20); the bandwidth is 273 GB/s for both M4 Pro configurations, and build Stage 1 measures the machine actually present. **Peak 4.0 TFLOP/s fp32, per-kernel cost 7 µs, usable GPU memory 16 GB, workspace 1 GB: `[ESTIMATE]`**, declared in steps 6, 7 and 9 and replaced by Stage 1 and Stage 3 measurements (the first measured figures in the course; see erratum E1).
- **890 kernel-launching operations per decode pass of `s110m`.** Measured in-container with PyTorch 2.14.1's profiler on M2's `model.py` (CPU, decode pass at context 129), 26 October 2026; counted by operation name (matrix multiplications, elementwise operations, reductions, copies). Boundary: this tally counts a copy nested inside a composite operation (the clone inside a masked fill, the copy inside a reshape) as an event of its own, so it runs high. The build's `bench/roofline.py::count_kernels`, which counts each top-level operation once, gives 760 for the same pass and 787 for the build's batched `forward_step` (measured 26 October 2026). The chapter keeps 890 in its overhead estimates; $n_k t_k$ is an `[ESTIMATE]` dominated by the uncertainty in $t_k$, and build Stages 1 and 5 replace both factors with the reader's measurements. MPS and CUDA may fuse or split a few operations.
- **H100 per-kernel costs: 5 µs eager, about 2 µs fused and graph-captured, about 10 kernels per block when fused.** `[ESTIMATE]` — typical figures for PyTorch eager dispatch and for graph-replayed small kernels; the H100 is not measured in this build.
- **Rental: DeepInfra dedicated H100 \$2.90/h (H200 \$3.49, B200 \$4.89).** DeepInfra pricing page, checked 26 October 2026. Market range for H100 on-demand at specialist clouds \$2.10–3.44/h, hyperscalers \$6.9–12.3/h: Spheron's comparison (an aggregator; its own rates dated 17 September 2026, others May 2026). Boundary: list on-demand prices.
- **API prices: a hosted model at \$2 / \$10 per million input / output tokens, cache reads \$0.10 (0.05×), batch 50% off.** Claude API pricing page (Claude Sonnet 5.5), checked 26 October 2026. **Llama-3.1-8B-Instruct-Turbo \$0.02 / \$0.04; Llama-3.3-70B-Instruct-Turbo \$0.10 / \$0.32.** DeepInfra pricing page, checked 26 October 2026; that "Turbo" variants are served in FP8 is stated by Artificial Analysis for the 70B and `[ESTIMATE]` for the 8B.
- **vLLM: default block size 16; 20.4–38.2% of cache memory holding token data in prior systems; near-zero waste; 2–4× throughput at equal latency vs FasterTransformer and Orca.** Kwon et al. 2023 (arXiv:2309.06180), abstract and §3, §7. Boundary: the paper's models and traces. **Default memory fraction 0.9.** vLLM engine-argument documentation (`--gpu-memory-utilization`, documented default 0.9; checked in the v0.6.4 docs).
- **Orca: 36.9× throughput at the same latency vs FasterTransformer on GPT-3 175B.** Yu et al., OSDI 2022, abstract. Boundary: the authors' system and comparison.
- **DistServe: 7.4× more requests or 12.6× tighter SLO, >90% attainment.** Zhong et al. 2024 (arXiv:2401.09670), abstract. Boundary: the authors' workloads.
- **vLLM V1: chunked prefill on by default; one scheduler for prompt and output tokens.** vLLM V1 user guide, page dated 5 October 2026.
- **FlashAttention: 3× on GPT-2 at 1K tokens, 15% end-to-end on BERT-large. FlashAttention-3: 740 TFLOP/s fp16 on H100 (75%), FlashAttention-2 at 35%; FP8 close to 1.2 PFLOP/s.** Dao et al. 2022 (arXiv:2205.14135); Shah et al. 2024 (arXiv:2407.08608). A Blackwell version (FlashAttention-4): Lambda's announcement, 2025–2026; details not used here.
- **Speculative decoding: acceptance rule, $\mathbb{E}[\text{tokens}] = (1-\alpha^{\gamma+1})/(1-\alpha)$, wall-time factor $(1-\alpha^{\gamma+1})/((1-\alpha)(\gamma c + 1))$.** Leviathan et al. 2023 (arXiv:2211.17192), Equation 1 and Theorem 3.8; independently Chen et al. 2023 (arXiv:2302.01318). **EAGLE-3: up to 6.5× at batch 1; 1.38× throughput at batch 64 in SGLang.** Li et al. 2025 (arXiv:2503.01840), abstract. Boundary: the authors' models and tasks.
- **DeepSeek-V3: 685B checkpoint = 671B main model + 14B multi-token-prediction module; usable for speculative decoding.** DeepSeek-V3-Base model card, Hugging Face. A widely quoted 85–90% second-token acceptance rate is not used: it could not be confirmed against the primary report in this session.
- **Quantization: 4-bit almost universally optimal for total model bits vs zero-shot accuracy, >35,000 experiments, 19M–176B, 3–8 bits.** Dettmers & Zettlemoyer 2022 (arXiv:2212.09720), abstract. **GPTQ: 3–4 bits per weight with negligible degradation at 175B; about 3.25× end-to-end over fp16 on high-end GPUs.** Frantar et al. 2022 (arXiv:2210.17323), abstract. **NVFP4: 4-bit values, E4M3 scale per 16 values, FP32 per tensor; MXFP4: E8M0 scale per 32 values.** NVIDIA technical blog, *Introducing NVFP4…*, 24 June 2025.
- **Structured decoding: the automaton reformulation with "little overhead".** Willard & Louf 2023 (arXiv:2307.09702). **XGrammar: up to 100× over prior engines; near-zero overhead end to end.** Dong et al. 2024 (arXiv:2411.15100), abstract — the authors' own comparison. **Format restrictions degrading reasoning** (Tam et al. 2024, arXiv:2408.02442) **vs the rebuttal, structured 0.78 vs unstructured 0.77 on GSM8K with matched prompts** (.txt, *Say What You Mean*). Held `[CONTESTED]`.
- **Prefix caching: RadixAttention's LRU radix tree over the KV cache.** Zheng et al., SGLang (arXiv:2312.07104).
- **PCIe Gen5 ×16: about 64 GB/s per direction.** The PCIe 5.0 specification's 32 GT/s per lane; an established figure.
- **8B contrast model: 32 layers, 8 key-value heads of size 128, 16 GB in bf16.** The Llama 3 8B published configuration (M2 §7's 8B example). **DeepSeek-V3's latent cache, 576 numbers per token per layer against 32,768 for multi-head attention at its size.** DeepSeek-V3 technical report (arXiv:2412.19437), as computed in M2 §7.4.
- **Queueing: $W_q = \rho/(1-\rho)\cdot S$ for the M/M/1 queue; Little's law.** Standard queueing theory; the chapter states its limits for batching servers.
- **Running-example values** — all of R's FLOPs, bytes, times, capacities, the four-request and eight-request traces, the toy distributions in steps 27 and 32, $\alpha = 0.6$, the quantization toy group, and the cost figures — are computed in the chapter from `accounting.py`'s exact counts and the sourced constants above. They are illustrations of the machinery, not measurements; build Stages 1–10 produce the reader's measured counterparts.

---

## Next chapter

M6 spends inference compute deliberately: many samples per task from the reader's post-trained model, a verifier to choose among them, the coverage curve that measures what extra samples buy, and the point at which a small model sampled many times beats a large one sampled once, priced with this chapter's cost model.
