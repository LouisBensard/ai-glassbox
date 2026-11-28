# Chapter 2 — Transformer Internals

Every language model discussed in this book is one machine: a loop that turns text into
a sequence of integers, turns each integer into a vector, pushes those vectors through a
stack of identical blocks that each read from and write to one shared running
representation, converts the final representation into a probability distribution over
the next integer, samples one, appends it, and goes round again. This chapter builds
that machine from nothing — tokeniser, model, cache, sampler, training loop — in plain
PyTorch, and derives the three costs that every later design decision answers to:
how many learned numbers the machine holds, how much arithmetic it does per token, and
how many bytes it has to move to produce each token. Attention, its causal mask, the
feed-forward block, normalisation placement, rotary position, the key-value cache and its
grouped and latent variants, mixture-of-experts sparsity, and the sampler are each opened
in turn, always from the picture down to real numbers flowing through real code. The
result is a repository, `minigpt`, that trains on a real corpus on one graphics
processor, prints its own accounting, and is extended by every technical chapter through
M9.

**Why this matters.** M0 placed the model as one layer in an eleven-layer stack and M1
explained why this architecture won; neither said what is inside it. From M3 onward the
book stops describing and starts deriving — scaling laws from parameter and token counts,
serving throughput from bytes per token, cache memory from head counts, reasoning cost
from sampling — and every one of those derivations uses objects defined here. A reader
who can reconstruct the block from memory reads the rest of the book as arithmetic;
one who cannot reads it as vocabulary.

**What you will be able to do.**

1. Implement a decoder-only transformer in raw PyTorch, no framework abstractions, and
   train it to a target loss on one accelerator.
2. Derive parameter count and floating-point operations per token as closed-form
   functions of the config, and validate against real model configs.
3. Explain the residual stream as a communication channel, and say what attention heads
   and feed-forward blocks read from and write to it.
4. Implement a key-value cache, derive its memory footprint, and show why grouped-query
   and latent attention exist as a direct consequence.
5. Explain rotary position embedding mechanically and why it extrapolates poorly beyond
   training length.
6. Explain mixture-of-experts routing, and why sparsity changes the memory-versus-compute
   tradeoff rather than simply making models cheaper.
7. State what state-space models and hybrids buy and give up versus attention.
8. Train a byte-pair-encoding vocabulary on a corpus, and explain how tokenisation causes
   specific, predictable downstream failures.
9. Implement the generation loop, and explain what temperature, top-k, nucleus and min-p
   sampling each do to the output distribution — which failure each fixes and which it
   introduces.

**Prerequisites.** Linear algebra, probability, backpropagation and automatic
differentiation, stochastic gradient descent and Adam, cross-entropy, and the concept of
an embedding — all from the classical machine-learning background assumed by the
curriculum. From M1: that attention in the 2014 sense computes a relevance weight between
a generating position and every input position, and that the transformer's 2017 delta was
removing sequential dependency so a whole sequence could be processed at once. Nothing
else. Every term specific to this field is defined in the section that first needs it.

**Scope boundary.** This chapter builds and trains the architecture on one accelerator at
a scale where nothing about the run is hard. Training at scale — data pipelines,
parallelism across accelerators, stability, extending context after training — is M3.
Everything done to a model after pretraining is M4. The cost of running the model —
roofline arithmetic, paged caches, speculative decoding, quantisation, constrained
decoding — is M5, which takes the cache and sampler built here as inputs. What individual
heads and neurons compute inside a trained model is M9. Retrieval embeddings, a different object
that can be built from a model like this one, are M10.

---

# Contents

- [The short version](#the-short-version)
- [1. The system, end to end](#1-the-system-end-to-end)
- [The forward pass, step by step](#the-forward-pass-step-by-step)
- [The backward pass, step by step](#the-backward-pass-step-by-step)
- [2. The block](#2-the-block)
- [3. The residual stream](#3-the-residual-stream)
- [4. Tokenisation](#4-tokenisation)
- [5. Position](#5-position)
- [6. Generation: turning a distribution into text](#6-generation-turning-a-distribution-into-text)
- [7. The key-value cache and the attention variants it produced](#7-the-key-value-cache-and-the-attention-variants-it-produced)
- [8. Alternatives and hybrids](#8-alternatives-and-hybrids)
- [9. Sparsity: mixture-of-experts](#9-sparsity-mixture-of-experts)
- [10. The training recipe](#10-the-training-recipe)
- [11. The traced pass](#11-the-traced-pass)
- [Common misconceptions](#common-misconceptions)
- [Summary](#summary)
- [Reading](#reading)
- [Objectives coverage](#objectives-coverage)
- [Sources and numbers](#sources-and-numbers)
- [Next chapter](#next-chapter)

---

# The short version

```mermaid
flowchart LR
    T["text"] --> TK["tokeniser"]
    TK --> ID["token ids"]
    ID --> E["embedding table"]
    E --> RS["residual stream"]
    RS --> B1["block 1"] --> B2["block 2"] --> BN["block N"]
    BN --> U["output head"]
    U --> P["distribution over next token"]
    P --> S["sampler"]
    S --> NT["next token"]
    NT -- "append and repeat" --> ID
```

A language model takes some text and produces a guess about what comes next. The guess
is a probability for every possible next piece, and the machine that produces it is built
from a small number of parts that do the same thing at every position and in every layer.

The text is first cut into pieces from a fixed list. The list has a few tens of thousands
of entries — common words, parts of words, punctuation, single characters — and the
cutting is a compression step: frequent strings become one piece, rare strings become
several. Each piece is then replaced by a vector of a few hundred to a few thousand
numbers, looked up from a table that the model learned. From here on the model never sees
text, only these vectors, one per position.

The vectors pass through a stack of identical blocks. Each block does two things. The
first lets every position gather information from earlier positions: it asks a question
of each earlier position, scores how relevant the answer would be, and takes a weighted
mixture. The second transforms each position on its own, with no reference to the others.
Both are additive: the block reads the current vector, computes an update, and adds the
update back. What flows down the stack is therefore a running sum that every block has
contributed to, and any block can read anything an earlier block wrote.

The last vector at the last position is compared against the table of pieces and turned
into a score for each of them. The scores become probabilities, one piece is chosen — by
taking the most likely, or by drawing at random with some control over how adventurous
the draw is — and that piece is appended to the input. Then the whole thing runs again on
the longer input. That loop is the entire product: everything a model writes is produced
one piece at a time by re-running the stack.

Three quantities follow from this description and govern everything downstream: how
many numbers the tables and blocks hold, how much arithmetic one pass costs, and how much
has to be remembered between passes so the loop does not repeat work. This chapter
derives all three from the size of the parts, and every later chapter spends them.

---

# 1. The system, end to end

*Job in the spine: name every part and place it, so each later section opens one box.*

This section stays at 15,000 feet throughout: every component named, what it does, what
fails without it, and how the parts connect. There is no notation, no code, and no
arithmetic beyond round numbers. Everything that follows opens one box in this picture,
in an order the picture justifies.

## 1.1 The loop

> **Refresher — from M1: the encoder–decoder and the transformer's delta.** The
> sequence-to-sequence models of 2014 had two networks: an encoder that compressed the
> input into a representation, and a decoder that generated the output from it. Attention
> in the 2014 sense let the decoder consult every input position instead of one fixed
> vector, at a cost quadratic in sequence length. The 2017 transformer's contribution was
> removing the sequential dependency inside both networks, so every position of a sequence
> could be processed at once on parallel hardware. This chapter's architecture keeps one
> of those two networks and drops the other.

The machine this chapter builds is a **transformer** — the name attaches to the stack of
identical blocks described below, each built around the attention operation and a
per-position transformation — and specifically a **decoder-only** transformer. The
contrast is with M1's encoder–decoder pair: a decoder-only model keeps only the network
that generates, and treats the prompt and the output as one continuous sequence. There is
no separate encoder, because the generating network can read the prompt the same way it
reads its own earlier output. Nearly every chat, coding and reasoning model in use in
2026 is decoder-only; the encoder-only and encoder–decoder shapes survive in retrieval
and translation and are M10's concern.

What happens between a string arriving and a token coming back, in order:

1. **Tokenisation.** The string is cut into **tokens**: chunks of text drawn from a fixed
   list called the **vocabulary**, and each chunk is replaced by its integer index in that
   list. The component that does this, and that reverses it at the end, is the
   **tokeniser**. It is learned from a corpus before the model is trained and is never
   changed afterwards; its vocabulary size fixes the size of two of the model's tables.
2. **Embedding.** Each integer is replaced by a vector of learned numbers, looked up from
   the **embedding table**, which has one row per vocabulary entry. The width of that
   row — the number of numbers per position — is the width of everything that follows.
3. **The residual stream.** The looked-up vectors, one per position, are the initial
   state of the **residual stream**: the running per-position vector that every block
   reads from and adds to. It has the width of the embedding and the length of the
   sequence. The name is used from here on because the stream is the thing the blocks
   share; what the blocks do to it is the subject of §2 and §3.
4. **The blocks.** A stack of identical **blocks**, each containing two sub-blocks. The
   **attention sub-block** lets every position gather information from earlier positions:
   for each position it forms a question, scores every earlier position's answer for
   relevance, and takes a weighted mixture. The **feed-forward sub-block** transforms each
   position independently, with no communication between positions. Each sub-block is
   preceded by a **normalisation** step that rescales the vector it reads, and each adds
   its output back into the stream rather than replacing it. The stack has a few layers
   in a toy model and a few dozen to a hundred in a frontier one. Position information —
   the fact that the third token is third — has to be injected somewhere, because
   attention as just described treats its inputs as a set; where and how is §5.
5. **The output head.** After the last block, the final residual vector at each position
   is normalised once more and multiplied against the embedding table (or a separate
   table of the same shape) to give one score per vocabulary entry. Those scores are the
   **logits**; the softmax of the logits is the model's probability distribution over
   the next token. The step is also called **unembedding**, because it undoes the lookup
   of step 2.
6. **Sampling.** One token is chosen from that distribution — the most probable one, or
   a random draw shaped by a handful of settings. This is the **sampler**, and it is the
   only part of the pipeline with no learned parameters.
7. **The loop.** The chosen token is appended to the sequence and steps 2–6 run again on
   the longer input. Generating a hundred tokens is a hundred passes. This is the
   **autoregressive** loop — each output is fed back as input — and the total length it
   can reach, prompt plus everything generated, is bounded by the **context window** (or
   **context length**), a fixed number of positions the model was built and trained for.

```mermaid
flowchart TB
    TXT["text"] --> TOK["tokeniser → token ids"]
    TOK --> EMB["embedding table<br/>(vocabulary × width)"]
    EMB --> RS0["residual stream<br/>(length × width)"]
    subgraph BLK["one block, repeated N times"]
        N1["normalise"] --> ATT["attention sub-block<br/>mix across positions"]
        ATT -- "add back" --> RS1["residual stream"]
        RS1 --> N2["normalise"] --> FF["feed-forward sub-block<br/>transform each position"]
        FF -- "add back" --> RS2["residual stream"]
    end
    RS0 --> N1
    RS2 --> NF["final normalise"] --> HEAD["output head → logits → probabilities"]
    HEAD --> SMP["sampler"] --> NXT["next token"]
    NXT -. "append, run again" .-> TOK
    POS["position information"] -. "enters inside attention" .-> ATT
```

## 1.2 Two facts that shape everything else

**Training and generation use the same stack differently.** During training the model
sees a whole document at once and is asked, at every position simultaneously, to predict
the next token; a single pass produces a loss at every position and one gradient step
learns from all of them. That is the parallelism M1 identified as the transformer's
contribution. During generation the model produces one token per pass and cannot start
the next pass until the current one has finished. The same weights, the same blocks — but
training is a large parallel computation and generation is a long sequential one, and
that difference is the origin of the cost structure M5 analyses.

**Generation repeats work unless something is remembered.** Each pass of the loop
re-reads the entire sequence so far. Naively, the hundredth token costs a full pass over
a hundred positions, most of which were already processed ninety-nine times. The fix is
to keep, for every position already seen, the two per-position vectors that attention
needs from it — its **key** and its **value**, named properly in §2 — so that each new
pass only computes the new position and looks the rest up. That store is the **key-value
cache** (KV cache). It is the largest consumer of memory at long context, and its size
is the reason two of the attention variants in §7 exist.

## 1.3 What breaks without each part

| Component | What it does | What fails if it is removed | Opened in |
|---|---|---|---|
| Tokeniser | Cuts text into vocabulary entries; maps ids back to text | The model has no input alphabet; with a poor one, arithmetic, spelling and non-English text all get harder | §4 |
| Embedding table | One learned vector per vocabulary entry | Tokens are bare integers with no geometry; nothing downstream can generalise across similar tokens | §2 |
| Residual stream | The per-position vector every block reads and adds to | Each block would see only the previous block's output; nothing early could reach anything late directly | §3 |
| Attention sub-block | Each position gathers a weighted mixture of earlier positions | No position can see any other; the model degenerates to a per-token lookup | §2 |
| Causal mask | Restricts attention to earlier positions | During training every position sees its own answer; the model learns to copy, not predict | §2 |
| Feed-forward sub-block | Transforms each position independently, with most of the parameters | Attention alone can only mix and re-weight what is already in the stream | §2 |
| Normalisation | Rescales what each sub-block reads | Deep stacks become untrainable; activations grow with depth | §2 |
| Position information | Tells attention where positions are relative to each other | Attention is permutation-invariant; word order is lost | §5 |
| Output head | Turns the final vector into a score per vocabulary entry | No distribution over tokens; no loss to train on | §2 |
| Sampler | Chooses one token from the distribution | Nothing is emitted; or, with the worst choice, output loops or degenerates | §6 |
| KV cache | Remembers keys and values of positions already seen | Every generated token costs a full pass over the sequence; generation is quadratic | §7 |

Two further boxes are named here and opened later, because they are variants of parts
already placed rather than new parts. **Grouped-query and latent attention** (§7) are
attention sub-blocks rebuilt to make the cache smaller. **Mixture-of-experts** (§9) is a
feed-forward sub-block rebuilt so that each token uses only a fraction of its parameters.
Both are motivated by cost, not capability, and neither changes the picture above.

Two walks come first: every step of one forward pass, then every step of the backward
pass that trains it, on one toy example small enough to print every number. After
them, the order follows the picture. §2 opens the block, because
everything else is either an input to it or a cost derived from it. §3 steps back to the
stream the blocks share. §4 opens the tokeniser, §5 the position mechanism, §6 the
sampler. §7 opens the cache and the attention variants its size produced, §8 the
alternatives to attention, §9 the sparse feed-forward, and §10 states the recipe that
turns the assembled architecture into a trained checkpoint. §11 walks one real input
through the finished repository.

---

# The forward pass, step by step

Each box: **why** the step exists, told through one analogy (a meeting of the tokens, defined in the first box); the **operation** with its shapes; every **term** that appears in it; what breaks **if removed**, in plain words; and a running **example** with toy-sized matrices, the same example from top to bottom. Steps where a learned matrix enters are marked **Learned weights**. The two residual (skip) connections are marked **Skip connection**. Part 2 is one block.

This walk and the next one are the core of the chapter: every step of one forward pass, then every step of the backward pass that trains it, on one example small enough to print every number. §2–§11 then open each part at real scale. `minigpt/model.py` implements this walk.

---

## Notation

### Symbols, conventions, and the one analogy used throughout

#### Why

Every box below is one matrix operation. Rows are tokens, columns are features, and a learned matrix always multiplies from the right. Every matrix product is a grid of dot products, so the dot product is the one primitive to hold in mind. **The analogy**, used in every box: a meeting. The tokens are people seated in reading order along a long table. Each person keeps a notebook (their row of $X$: $d$ numbers, everything they currently know about their word in this sentence). A block is one round of the meeting. In a round each person first consults the people seated before them (attention), then works alone at their desk with a rulebook (feed-forward), and adds what they learned to their notebook without erasing anything. After $L$ rounds, the last person guesses the next word.

#### Operation

$$
X = \begin{bmatrix} x_1 \\ x_2 \\ \vdots \\ x_T \end{bmatrix} \in \mathbb{R}^{T\times d}, \qquad x_t \in \mathbb{R}^{1\times d} \;\text{ is the vector of token } t, \qquad (T\times d)\,(d\times m) = (T\times m)
$$

$$
a \cdot b = \sum_{j} a_j b_j = \|a\|\,\|b\|\cos\theta \qquad\qquad (X W)_{tj} = x_t \cdot W_{:,j}
$$

#### Terms

- $a \cdot b$ — the dot product: an agreement score between two vectors. Large and positive when they point the same way, zero when unrelated (perpendicular), negative when opposed
- $(XW)_{tj} = x_t \cdot W_{:,j}$ — so multiplying by a learned $W$ means: score every token against every column of $W$. Each column is a learned direction, a pattern
- $T$ — number of tokens in the current input (people at the table); grows by one with every generated token
- $d$ — model width: how many numbers describe one token (the length of a notebook page)
- $h$ — number of attention heads: parallel conversations in one round
- $d_h = d/h$ — numbers per head
- $d_{\mathrm{ff}}$ — hidden width of the feed-forward layer (the number of rules in the rulebook), typically $4d$ or $\tfrac{8}{3}d$
- $n_{\mathrm{vocab}}$ — number of distinct tokens the tokeniser can produce (everyone who could ever be invited)
- $L$ — number of blocks (rounds); “block” and “layer” mean the same thing here
- $\mathbb{R}^{a\times b}$ — a real matrix with $a$ rows and $b$ columns
- $\text{learned}$ — numbers set by training and then fixed. All learned objects below are trained together, in one run

#### Example

The running example uses toy sizes so that every matrix fits on the page: $T = 3$ tokens, $d = 4$, $h = 2$ heads of $d_h = 2$, $d_{\mathrm{ff}} = 6$, $n_{\mathrm{vocab}} = 6$, one block. The weight matrices are hand-picked small numbers, not trained, so the final prediction is not meaningful; the arithmetic is.

---

## Part 1 — Before the block (steps 0.1 to 0.4)

### Step 0.1 — Input text

#### Why

Before the meeting: a sentence on paper. Nobody is seated yet. The model never sees this string directly; two conversions turn it into numbers.

#### Operation

$$
s = \text{a string of characters}
$$

#### Terms

- $s$ — the raw text: the prompt followed by every token generated so far

#### Example

$$
s = \text{the cat sat}
$$

---

### Step 0.2 — Tokeniser: text becomes integers

#### Why

Deciding who sits at the table. The sentence is cut into pieces from a fixed guest list of $n_{\mathrm{vocab}}$ entries (whole words, word parts, single bytes), and each piece gets a chair, in order. The guest list was learned from a corpus before training so that frequent strings are one piece and rare strings several, and it is frozen from then on.

#### Operation

$$
s \;\longmapsto\; (t_1, t_2, \dots, t_T), \qquad t_i \in \{0, 1, \dots, n_{\mathrm{vocab}}-1\}
$$

#### Terms

- $t_i$ — the id of the $i$-th piece: its number on the guest list
- $(t_1,\dots,t_T)$ — the seating plan: this is all the model receives

#### If removed

Without a fixed guest list there is no way to hand each person a starting notebook in the next step, because the notebooks are looked up by guest number. Using single characters as the guests would work but seat four to five times more people for the same sentence, and every one of them would have to be consulted in every round.

#### Example

Guest list with numbers: $0$ the, $1$ cat, $2$ sat, $3$ dog, $4$ ran, $5$ $\langle\mathrm{eot}\rangle$. Three chairs are filled:

$$
\text{the cat sat} \;\longmapsto\; (t_1, t_2, t_3) = (0, 1, 2), \qquad T = 3
$$

---

### Step 0.3 — Embedding lookup: integers become vectors

> **Learned weights:** $W_E \in \mathbb{R}^{\,n_{\mathrm{vocab}}\times d}$

#### Why

Each person arrives with a starting notebook: a pre-written page about their word in general, the same page every time that word is seated anywhere. The pages are the rows of $W_E$. It is a lookup, not a multiplication: $T$ rows are copied out. $W_E$ starts random and is trained together with everything else; it also receives gradient from the output head, which reuses it.

#### Operation

$$
X^{(0)} = \begin{bmatrix} (W_E)_{t_1,:} \\ (W_E)_{t_2,:} \\ \vdots \\ (W_E)_{t_T,:} \end{bmatrix} \in \mathbb{R}^{T\times d}
$$

#### Terms

- $W_E$ — the embedding table: one row per guest-list entry, each row $d$ learned numbers. The model's meaning of each token before any context is seen
- $(W_E)_{t_i,:}$ — row number $t_i$ of the table, all of its $d$ columns
- $X^{(0)}$ — the stacked rows: the notebooks as everyone sits down

#### If removed

People would arrive with only their guest number and a blank notebook. A number carries no meaning: guest 57 is not more like guest 58 than like guest 3000, so “cat” and “dog” would start with nothing in common, and every relationship between words would have to be rediscovered from scratch inside every round.

#### Example

The table $W_E$ (rows are the six guests) and the three notebooks copied out of it:

$$
W_E = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \\ \text{dog} \\ \text{ran} \\ \langle\text{eot}\rangle \end{matrix}\;\begin{bmatrix} 1 & 1 & -1 & -1 \\ 1 & -1 & 1 & -1 \\ -1 & 1 & 1 & -1 \\ 1 & -1 & -1 & 1 \\ -1 & -1 & 1 & 1 \\ -1 & -1 & -1 & -1 \end{bmatrix}
$$

$$
X^{(0)} = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} 1 & 1 & -1 & -1 \\ 1 & -1 & 1 & -1 \\ -1 & 1 & 1 & -1 \end{bmatrix}
$$

---

### Step 0.4 — Block input: X enters a block

#### Why

The start of one round. $X$ holds the notebooks, one row per seat. All $L$ rounds have the same shape; only the habits (the matrices) differ. Keeping the shape fixed at $T \times d$ is what lets rounds be stacked: each one reads the same notebooks and adds to them. Steps 1 to 18 are one round.

#### Operation

$$
X \in \mathbb{R}^{T\times d}, \qquad X = X^{(0)} \text{ for block } 1, \qquad X = \text{output of block } \ell - 1 \text{ for block } \ell
$$

#### Terms

- $X$ — the residual stream: the notebooks. Row $t$ is everything the model currently believes about token $t$ in its context
- $\ell$ — the round number, $1$ to $L$

#### Example

Round 1 starts from the notebooks just handed out:

$$
X = X^{(0)} = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} 1 & 1 & -1 & -1 \\ 1 & -1 & 1 & -1 \\ -1 & 1 & 1 & -1 \end{bmatrix}
$$

> **Skip connection:** X is added back in step 12

---

## Part 2 — One block (steps 1 to 18, repeated L times)

### Step 1 — Normalise

#### Why

Before anyone speaks, each person condenses their notebook to a standard-length brief, so that a person whose notebook has grown thick over several rounds does not drown out the others by sheer volume. The notebook itself is untouched; only the brief is rescaled, and the notebook is what gets added to in step 12.

#### Operation

$$
\hat X = \mathrm{RMSNorm}(X), \qquad \mathrm{RMSNorm}(X)_{t,:} = \frac{x_t}{\sqrt{\tfrac{1}{d}\sum_{j=1}^{d} x_{tj}^{2} + \epsilon}} \odot \gamma, \qquad \hat X \in \mathbb{R}^{T\times d}
$$

#### Terms

- $\hat X,\; \hat x_t$ — the briefs: same direction as each notebook row, standard length
- $x_{tj}$ — entry $j$ of row $t$
- $\sqrt{\tfrac{1}{d}\sum_j x_{tj}^2}$ — the root mean square of row $t$: its typical magnitude
- $\gamma \in \mathbb{R}^{1\times d}$ — $d$ learned gains, one per column, so the model can re-emphasise particular columns after rescaling
- $\epsilon$ — a tiny constant (about $10^{-6}$) so an all-zero row cannot cause division by zero
- $\odot$ — elementwise multiplication

#### If removed

After a few rounds some notebooks would be enormous and some tiny, and every calculation that follows (dot products, softmax) would be dominated by whoever wrote the most, not by who is relevant. In practice a stack deeper than a handful of blocks then fails to train: the numbers either blow up or shrink to nothing as they pass through the rounds.

#### Example

Every row of $X^{(0)}$ has entries $\pm 1$, so its root mean square is $\sqrt{(1+1+1+1)/4} = 1$ and, with $\gamma = (1,1,1,1)$, the briefs equal the notebooks. Step 13 shows the case where they differ.

$$
\hat X = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} 1.00 & 1.00 & -1.00 & -1.00 \\ 1.00 & -1.00 & 1.00 & -1.00 \\ -1.00 & 1.00 & 1.00 & -1.00 \end{bmatrix}
$$

---

### Step 2 — Queries

> **Learned weights:** $W_Q \in \mathbb{R}^{d\times d}$

#### Why

Each person writes down the question they want to ask the room this round: “who here is the noun I belong to?”, “who was speaking just before me?”. The question is a vector, not words, and it lives in a matching space shared only with the badges of step 3; it cannot be turned back into a sentence. $W_Q$ is learned, so training decides what questions are worth asking.

#### Operation

$$
Q = \hat X\, W_Q \qquad\qquad (T\times d)\,(d\times d) = (T\times d)
$$

#### Terms

- $Q$ — the questions, one row per person
- $q_t = \hat x_t W_Q$ — person $t$'s question. Conceptually a direction: badges pointing that way will get this person's attention
- $W_Q$ — learned: how to turn a brief into a question

#### If removed

Without questions (and badges), nobody can single anyone out. The only thing left is for each person to average everyone seated before them, giving equal weight to every word. “The cat that the dog chased sat” would blur cat and dog together for the word “sat”.

#### Example

Each question is the brief times $W_Q$. For example $q_{\text{sat}}$ is row 3 of $\hat X$ against the four columns of $W_Q$:

$$
W_Q = \begin{bmatrix} -0.50 & -0.50 & 0 & 0.50 \\ 0 & 0.50 & -0.50 & -0.50 \\ 0.50 & 0.50 & -0.50 & -0.50 \\ 0.50 & 0 & 0 & -0.50 \end{bmatrix}
$$

$$
Q = \hat X W_Q = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} -1.50 & -0.50 & 0 & 1.00 \\ -0.50 & -0.50 & 0 & 1.00 \\ 0.50 & 1.50 & -1.00 & -1.00 \end{bmatrix}
$$

---

### Step 3 — Keys

> **Learned weights:** $W_K \in \mathbb{R}^{d\times d}$

#### Why

Each person also pins on a badge describing what they can answer: “I am a singular noun”, “I am a verb in the past tense”. The badge is written in the same matching space as the questions, so a question and a badge can be compared by a dot product: large means “this person answers that question”. The badge is only a label; the actual answer is the note in step 4. Input is $\hat X$ from step 1, not $Q$.

#### Operation

$$
K = \hat X\, W_K \qquad\qquad (T\times d)\,(d\times d) = (T\times d)
$$

#### Terms

- $K$ — the badges, one row per person
- $k_s = \hat x_s W_K$ — person $s$'s badge. Conceptually a direction: questions pointing that way will select this person
- $W_K$ — learned: how to turn a brief into a badge

#### If removed

Same failure as removing the questions: a question with nothing to compare it against selects nobody in particular. Questions and badges only mean anything as a pair.

#### Example

Badges, one row per person:

$$
W_K = \begin{bmatrix} 0.50 & 0 & 0.50 & 0.50 \\ 0.50 & -0.50 & 0.50 & -0.50 \\ 0 & 0 & 0.50 & -0.50 \\ 0.50 & -0.50 & 0 & 0 \end{bmatrix}
$$

$$
K = \hat X W_K = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} 0.50 & 0 & 0.50 & 0.50 \\ -0.50 & 1.00 & 0.50 & 0.50 \\ -0.50 & 0 & 0.50 & -1.50 \end{bmatrix}
$$

---

### Step 4 — Values

> **Learned weights:** $W_V \in \mathbb{R}^{d\times d}$

#### Why

Each person prepares the note they will hand over if someone selects them. The note is not the badge and not the question: the badge says “I am a noun”, the note says which noun and what is known about it. $V$ does not use $Q$ or $K$ at all; all three are made from the brief $\hat X$ independently, and only in step 9 do the attention weights (from $Q$ and $K$) decide whose notes get read.

#### Operation

$$
V = \hat X\, W_V \qquad\qquad (T\times d)\,(d\times d) = (T\times d)
$$

#### Terms

- $V$ — the notes, one row per person
- $v_s = \hat x_s W_V$ — person $s$'s note: the part of what they know that is worth handing to others
- $W_V$ — learned: how to turn a brief into a note

#### If removed

If people handed over their whole brief instead of a prepared note, attention would still work, but a person could no longer choose what to share: every consultation would copy the entire notebook page, including parts irrelevant to the question asked. $W_V$ lets each head transmit only the part it cares about.

#### Example

In this toy $W_V$ is half the identity, so each note is simply the brief at half strength:

$$
W_V = \begin{bmatrix} 0.50 & 0 & 0 & 0 \\ 0 & 0.50 & 0 & 0 \\ 0 & 0 & 0.50 & 0 \\ 0 & 0 & 0 & 0.50 \end{bmatrix}
$$

$$
V = \hat X W_V = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} 0.50 & 0.50 & -0.50 & -0.50 \\ 0.50 & -0.50 & 0.50 & -0.50 \\ -0.50 & 0.50 & 0.50 & -0.50 \end{bmatrix}
$$

---

### Step 5 — Split into h heads

#### Why

One question per person per round is limiting. So each person splits their question, badge and note into $h$ shorter ones, and the round proceeds as $h$ side conversations at once: in one, people look for their grammatical subject; in another, for the previous word. It costs nothing: the same numbers, regrouped. Multi-head was chosen in the 2017 paper by experiment, not theory: one head was measurably worse, and so were too many.

#### Operation

$$
Q = \big[\; Q_1 \;\big|\; \cdots \;\big|\; Q_h \;\big], \qquad Q_i \in \mathbb{R}^{T\times d_h}, \qquad \text{and likewise } K_i,\; V_i \in \mathbb{R}^{T\times d_h}
$$

#### Terms

- $i$ — the conversation (head) index, $1$ to $h$; every $i$-subscripted object below exists once per head
- $Q_i$ — columns $(i-1)d_h + 1$ to $i\,d_h$ of $Q$: the questions in conversation $i$
- $K_i,\; V_i$ — the same slice of columns of $K$ and $V$
- $[\,A \mid B\,]$ — matrices placed side by side

#### If removed

With one head, each person gets one question per round and one budget of attention to spread over the answers. Attending to two unrelated people at once (the subject three seats back and the word just before) means splitting that budget between them, and both signals arrive diluted. Trained models do show some heads with recognisable jobs (previous word, copying a repeated pattern, syntactic roles), though most heads are not so cleanly interpretable.

#### Example

Columns 1–2 go to conversation 1, columns 3–4 to conversation 2:

$$
Q_1 = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} -1.50 & -0.50 \\ -0.50 & -0.50 \\ 0.50 & 1.50 \end{bmatrix}\qquad Q_2 = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} 0 & 1.00 \\ 0 & 1.00 \\ -1.00 & -1.00 \end{bmatrix}\qquad K_1 = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} 0.50 & 0 \\ -0.50 & 1.00 \\ -0.50 & 0 \end{bmatrix}\qquad K_2 = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} 0.50 & 0.50 \\ 0.50 & 0.50 \\ 0.50 & -1.50 \end{bmatrix}
$$

$$
V_1 = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} 0.50 & 0.50 \\ 0.50 & -0.50 \\ -0.50 & 0.50 \end{bmatrix}\qquad V_2 = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} -0.50 & -0.50 \\ 0.50 & -0.50 \\ 0.50 & -0.50 \end{bmatrix}
$$

---

### Step 6 — Rotary position

#### Why

So far nobody knows the seating order: shuffle the chairs and steps 2 to 5 shuffle identically. So every question and badge is stamped with its seat number, by rotating the vector by an angle proportional to the seat. Two stamped vectors compared by dot product then depend only on how many seats apart they are, which is what “the word just before me” needs. Rotation preserves lengths and is reversible, so nothing written on the badge is lost; $W_Q$ and $W_K$ are trained with the stamp in place and learn to expect it.

#### Operation

$$
\text{for each pair } (q_{t,2j+1},\, q_{t,2j+2}) \text{ of row } t:\qquad \begin{bmatrix} q'_{t,2j+1} \\ q'_{t,2j+2} \end{bmatrix} = \begin{bmatrix} \cos(t\theta_j) & -\sin(t\theta_j) \\ \sin(t\theta_j) & \cos(t\theta_j) \end{bmatrix} \begin{bmatrix} q_{t,2j+1} \\ q_{t,2j+2} \end{bmatrix}, \qquad \theta_j = 10000^{-2j/d_h}
$$

$$
\text{same for } K_i. \qquad \text{Consequence:}\quad q'_t \cdot k'_s = q_t\, R_{t-s}\, k_s^{\top} \;\text{ depends on } t - s \text{ only.} \qquad V_i \text{ is not rotated.}
$$

#### Terms

- $\mathrm{RoPE}$ — rotary position embedding: the rotation above applied to every row; no learned parameters
- $t$ — the seat number of the row, $0$ to $T-1$
- $j$ — index of a pair of adjacent coordinates, $0$ to $d_h/2 - 1$; each pair is rotated as a point in the plane
- $\theta_j$ — rotation speed of pair $j$: fast pairs tell neighbours apart, slow pairs tell far-away seats apart
- $R_{t-s}$ — the rotation by the difference of the two angles; the absolute seats cancel
- $V_i \text{ not rotated}$ — the seat should decide who is consulted, not change the note they hand over

#### If removed

The table becomes a crowd. Every person could still find “the noun” but never “the noun right before me”, and the model would give exactly the same prediction for “the dog bit the man” and “the man bit the dog”, because it has no way to tell which came first.

#### Example

With $d_h = 2$ each head has one pair, $j = 0$, so $\theta_0 = 10000^{0} = 1$ radian per seat; seats are $t = 0, 1, 2$. Conversation 1 after stamping, and the check that only the distance matters, using the question of “sat” and the badge of “cat”:

$$
Q'_1 = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} -1.50 & -0.50 \\ 0.15 & -0.69 \\ -1.57 & -0.17 \end{bmatrix}
$$

$$
K'_1 = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} 0.50 & 0 \\ -1.11 & 0.12 \\ 0.21 & -0.45 \end{bmatrix}
$$

$$
\text{unstamped: } q_{\text{sat}} \cdot k_{\text{cat}} = 1.25\qquad \text{stamped at seats } (2, 1):\; 1.73 \qquad \text{at seats } (3, 2):\; 1.73\;\text{ (same: one seat apart)}
$$

$$
\text{at seats } (3, 1):\; 0.62\;\text{ (different: two seats apart)}
$$

---

### Step 7 — Scores (per head, i = 1 to h)

#### Why

Every question is held up against every badge. The dot product is the match score: large when person $t$'s question points the same way as person $s$'s badge. This is the moment context enters the model. Dividing by $\sqrt{d_h}$ keeps the scores in a range where the softmax of step 8 is not saturated at the start of training.

#### Operation

$$
S_i = \frac{Q_i\, K_i^{\top}}{\sqrt{d_h}} \in \mathbb{R}^{T\times T} \qquad\qquad (T\times d_h)\,(d_h\times T) = (T\times T), \qquad (S_i)_{ts} = \frac{q_t^{(i)} \cdot k_s^{(i)}}{\sqrt{d_h}}
$$

#### Terms

- $S_i$ — the score sheet of conversation $i$: one row per asker, one column per person asked
- $(S_i)_{ts}$ — raw evidence that person $t$ should consult person $s$; any real number
- $K_i^{\top}$ — the badges transposed, so the product pairs every question with every badge
- $\sqrt{d_h}$ — the scale factor; without it the scores grow with $d_h$

#### If removed

No consulting at all. Each person would work alone with their starting notebook in every round, so a word would mean the same thing regardless of its neighbours: “bank” in “river bank” and in “bank account” would end up with identical notebooks.

#### Example

Rows are askers, columns are the people asked, divided by $\sqrt{2}$:

$$
S_1 = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} -0.53 & 1.14 & -0.06 \\ 0.05 & -0.18 & 0.24 \\ -0.56 & 1.22 & -0.18 \end{bmatrix}
$$

$$
S_2 = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} 0.35 & 0.49 & 0.76 \\ -0.11 & 0.35 & -0.28 \\ 0.29 & -0.38 & 0.71 \end{bmatrix}
$$

---

### Step 8 — Causal mask and softmax (per head, i = 1 to h)

#### Why

Two rules of the meeting. First: you may only consult people seated before you. During training everyone is seated at once, so without this rule a person could read the notebook of the person right after them, which is the very word they are supposed to predict. Their scores are set to $-\infty$, which the softmax turns into exactly zero. Second: each person has 100% of attention to spend, and the softmax turns the row of scores into positive shares that sum to one.

#### Operation

$$
A_i = \mathrm{softmax}_{\text{rows}}\big(S_i + M\big), \qquad M_{ts} = \begin{cases} 0 & s \le t \\ -\infty & s > t \end{cases}
$$

$$
\mathrm{softmax}(z)_s = \frac{e^{z_s}}{\sum_{k=1}^{T} e^{z_k}} \quad\text{applied to each row } z \text{ of } S_i + M, \qquad\text{so } (A_i)_{ts} \in [0,1],\quad \sum_{s=1}^{T} (A_i)_{ts} = 1
$$

#### Terms

- $A_i$ — the attention shares of conversation $i$: row $t$ says what fraction of person $t$'s attention goes to each earlier person
- $M$ — the seating rule, added to the scores before the softmax
- $s \le t$ — person $s$ sits at or before person $t$: allowed; later seats are forbidden
- $e^{-\infty} = 0$ — why a forbidden seat gets exactly zero share

#### If removed

Without the seating rule, training becomes cheating: every person peeks at the answer sitting next to them, the training loss drops to nearly zero, and the model has learned nothing usable, because at generation time the next seat is empty. Without the softmax, attention shares could be any size, and the weighted average of step 9 would multiply notes by arbitrary numbers instead of blending them.

#### Example

The masked score sheets, then the shares. Read row “sat” of $A_1$: in conversation 1, “sat” spends 71% of its attention on “cat”.

$$
S_1 + M = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} -0.53 & -\infty & -\infty \\ 0.05 & -0.18 & -\infty \\ -0.56 & 1.22 & -0.18 \end{bmatrix}\;\longrightarrow\; A_1 = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} 1 & 0 & 0 \\ 0.56 & 0.44 & 0 \\ 0.12 & 0.71 & 0.17 \end{bmatrix}
$$

$$
A_2 = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} 1 & 0 & 0 \\ 0.39 & 0.61 & 0 \\ 0.33 & 0.17 & 0.50 \end{bmatrix}
$$

---

### Step 9 — Head output (per head, i = 1 to h)

#### Why

Each person collects the notes of the people they attended to, each note weighted by the share given to its author, and sums them. This is the only place in the whole round where information moves from one seat to another.

#### Operation

$$
O_i = A_i\, V_i \in \mathbb{R}^{T\times d_h} \qquad\qquad (T\times T)\,(T\times d_h) = (T\times d_h), \qquad \text{row } t \text{ of } O_i = \sum_{s=1}^{T} (A_i)_{ts}\, v^{(i)}_s
$$

#### Terms

- $O_i$ — what each person collected in conversation $i$: one row per person, $d_h$ numbers
- $(A_i)_{ts}\, v^{(i)}_s$ — person $s$'s note, scaled by the share person $t$ gave them

#### If removed

This is the consultation itself; removing it removes attention (see step 7).

#### Example

Row “sat” of $O_1$ is $0.12\,v_{\text{the}} + 0.71\,v_{\text{cat}} + 0.17\,v_{\text{sat}}$ using conversation 1's notes:

$$
O_1 = A_1 V_1 = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} 0.50 & 0.50 \\ 0.50 & 0.06 \\ 0.33 & -0.21 \end{bmatrix}
$$

$$
O_2 = A_2 V_2 = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} -0.50 & -0.50 \\ 0.11 & -0.50 \\ 0.17 & -0.50 \end{bmatrix}
$$

---

### Step 10 — Concatenate heads

#### Why

Each person now holds $h$ small piles of collected notes, one per conversation. Laying them side by side gives a full-width row again, but each pile is still written in its own conversation's shorthand.

#### Operation

$$
O = \big[\; O_1 \;\big|\; O_2 \;\big|\; \cdots \;\big|\; O_h \;\big] \in \mathbb{R}^{T\times d}
$$

#### Terms

- $O$ — all conversations' collected notes side by side: the first $d_h$ columns from conversation 1, the next $d_h$ from conversation 2, and so on

#### Example

$$
O = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} 0.50 & 0.50 & -0.50 & -0.50 \\ 0.50 & 0.06 & 0.11 & -0.50 \\ 0.33 & -0.21 & 0.17 & -0.50 \end{bmatrix}
$$

---

### Step 11 — Output projection

> **Learned weights:** $W_O \in \mathbb{R}^{d\times d}$

#### Why

Each conversation's notes are in that conversation's own shorthand and cannot be written into the notebook as they are. $W_O$ translates each pile into notebook language and decides on which notebook columns it lands; the $h$ translated piles are then summed. Two conversations may write to the same columns. $W_O$ does not merge the conversations with each other: the $h$ writes are independent, and any combining happens in later rounds that read the sum. Read $W_O^{(i)}$ together with $W_V^{(i)}$: their product is one low-rank map from a source person's brief into the notebook, and only that product matters.

#### Operation

$$
Y = O\, W_O \qquad\qquad (T\times d)\,(d\times d) = (T\times d)
$$

$$
W_O = \begin{bmatrix} W_O^{(1)} \\ \vdots \\ W_O^{(h)} \end{bmatrix},\; W_O^{(i)} \in \mathbb{R}^{d_h\times d} \qquad\Longrightarrow\qquad Y = \sum_{i=1}^{h} O_i\, W_O^{(i)} = \sum_{i=1}^{h} A_i\, \hat X\, \big(W_V^{(i)} W_O^{(i)}\big)
$$

#### Terms

- $Y$ — the update that consulting others proposes for each notebook, in notebook language
- $W_O^{(i)}$ — rows $(i-1)d_h + 1$ to $i\,d_h$ of $W_O$: conversation $i$'s translator, from its $d_h$ shorthand columns to the notebook's $d$ columns
- $W_V^{(i)} W_O^{(i)}$ — a $d\times d$ matrix of rank at most $d_h$: the whole effect one conversation has on a note between the source's brief and the notebook

#### If removed

If the piles were written into the notebook untranslated (that is, $W_O$ the identity), conversation 1 could only ever write in columns 1 to $d_h$ of every notebook, conversation 2 only in the next $d_h$, and so on, in every round forever. No two conversations could ever contribute to the same notebook column, and a conversation could not choose which columns its findings belong in. With a single head of full width the matrix is redundant, since it could be folded into $W_V$.

#### Example

Rows 1–2 of $W_O$ translate conversation 1, rows 3–4 translate conversation 2. Row “the” of $Y$ is zero because in both conversations “the” could only consult itself and the two piles cancel under this particular $W_O$:

$$
W_O = \begin{bmatrix} 1 & 0 & 1 & 0 \\ 0 & 1 & 0 & 1 \\ 1 & 1 & 0 & 0 \\ 0 & 0 & 1 & 1 \end{bmatrix}
$$

$$
Y = O\,W_O = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} 0 & 0 & 0 & 0 \\ 0.61 & 0.17 & 0 & -0.44 \\ 0.49 & -0.04 & -0.17 & -0.71 \end{bmatrix}
$$

---

### Step 12 — Residual add

#### Why

Each person adds what they collected to their notebook. They do not replace the notebook: what was there stays, and the new material goes on top. Two things follow. Later rounds can still read everything earlier rounds wrote, including the starting page. And training can send its correction signal straight back through the additions to any earlier round, because the derivative of $X + Y$ with respect to $X$ contains the identity.

#### Operation

$$
X' = X + Y \in \mathbb{R}^{T\times d}, \qquad \frac{\partial X'}{\partial X} = I + \frac{\partial Y}{\partial X}
$$

#### Terms

- $X'$ — the notebooks after consulting others
- $X$ — the notebooks as they were at the start of the round (skip connection from step 0.4)
- $I$ — the identity: the direct path along which the notebook, and the training signal, pass through unchanged

#### If removed

If each round rewrote the notebooks instead of adding to them, what was learned in round 1 would be gone by round 3 unless every round in between chose to copy it forward. Worse for training: the correction signal for round 1 would have to travel back through every rewrite, being multiplied at each one, and after a few dozen rounds it arrives as almost nothing or as an explosion. Deep models simply did not train before this idea.

#### Example

Notebook plus update. Note that rows “cat” and “sat” no longer have root mean square 1 (they are $1.26$ and $1.09$), which is what step 13 will correct in the brief:

$$
X' = X + Y = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} 1 & 1 & -1 & -1 \\ 1.61 & -0.83 & 1 & -1.44 \\ -0.51 & 0.96 & 0.83 & -1.71 \end{bmatrix}
$$

> **Skip connection:** X′ is added back in step 18

---

### Step 13 — Normalise

#### Why

A fresh brief before the desk work, for the same reason as step 1. The notebook $X'$ itself is kept intact for step 18. The gains $\gamma'$ are a separate learned vector from step 1's.

#### Operation

$$
\hat X' = \mathrm{RMSNorm}(X'), \qquad \hat x'_t = \frac{x'_t}{\sqrt{\tfrac{1}{d}\sum_{j} x'^{\,2}_{tj} + \epsilon}} \odot \gamma', \qquad \hat X' \in \mathbb{R}^{T\times d}
$$

#### Terms

- $\hat X'$ — the brief of each notebook after consulting others: what the person now knows about their word in this sentence, at standard length
- $\gamma'$ — this step's own $d$ learned gains

#### Example

Row “cat” is divided by $1.26$, row \u201csat\u201d by $1.09$, row \u201cthe\u201d is unchanged:

$$
\hat X' = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} 1.00 & 1.00 & -1.00 & -1.00 \\ 1.28 & -0.66 & 0.79 & -1.14 \\ -0.46 & 0.88 & 0.76 & -1.56 \end{bmatrix}
$$

---

### Step 14 — Gate

> **Learned weights:** $W_{\mathrm{gate}} \in \mathbb{R}^{d\times d_{\mathrm{ff}}}$

#### Why

Consulting is over; each person now works alone at their desk with the rulebook. The rulebook has $d_{\mathrm{ff}}$ rules, and each rule has a trigger: column $j$ of $W_{\mathrm{gate}}$ is the pattern that fires rule $j$. $G_{tj}$ is the dot product of person $t$'s brief with that pattern: how strongly rule $j$ applies to them. This is where most of the model's parameters, and most of what it has memorised, live.

#### Operation

$$
G = \hat X'\, W_{\mathrm{gate}} \qquad\qquad (T\times d)\,(d\times d_{\mathrm{ff}}) = (T\times d_{\mathrm{ff}}), \qquad G_{tj} = \hat x'_t \cdot (W_{\mathrm{gate}})_{:,j}
$$

#### Terms

- $G$ — rule triggers: one row per person, one column per rule; how strongly each rule applies to each person
- $W_{\mathrm{gate}}$ — learned; column $j$ is rule $j$'s trigger pattern, a direction in the $d$-dimensional brief space
- $j$ — the rule index, $1$ to $d_{\mathrm{ff}}$

#### If removed

Without the desk work (steps 14 to 17) people could only pass notes around; nobody would ever reason about what they collected or recall a fact. “The capital of France is” would gather the words but have no rule that fires on that pattern and writes “Paris”. Removing only the gate, keeping the rest, gives the older two-matrix rulebook, which works slightly worse.

#### Example

Six rules. Row “the” of $G$: rule 4 fires strongly ($3$), rules 5 and 6 are strongly off ($-2$):

$$
W_{\mathrm{gate}} = \begin{bmatrix} 1 & 0 & 0 & 1 & -1 & 0 \\ 0 & 1 & 0 & 1 & 0 & -1 \\ 0 & 0 & 1 & -1 & 1 & 0 \\ 1 & -1 & 0 & 0 & 0 & 1 \end{bmatrix}
$$

$$
G = \hat X' W_{\mathrm{gate}} = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} 0 & 2.00 & -1.00 & 3.00 & -2.00 & -2.00 \\ 0.13 & 0.49 & 0.79 & -0.17 & -0.49 & -0.49 \\ -2.02 & 2.44 & 0.76 & -0.34 & 1.22 & -2.44 \end{bmatrix}
$$

---

### Step 15 — Up

> **Learned weights:** $W_{\mathrm{up}} \in \mathbb{R}^{d\times d_{\mathrm{ff}}}$

#### Why

Each rule also has advice, and the advice depends on who is reading it. $U_{tj}$ is what rule $j$ would say to person $t$ if it fired. The trigger (step 14) and the advice (this step) are kept separate; that split is the gated form used in every recent model and reaches lower loss than a single matrix. Input is $\hat X'$ from step 13, not $G$.

#### Operation

$$
U = \hat X'\, W_{\mathrm{up}} \qquad\qquad (T\times d)\,(d\times d_{\mathrm{ff}}) = (T\times d_{\mathrm{ff}})
$$

#### Terms

- $U$ — rule advice: one row per person, one column per rule; what each rule would tell each person, before knowing whether it fires
- $W_{\mathrm{up}}$ — learned; column $j$ is how rule $j$ reads a brief to form its advice

#### If removed

Each rule would then say the same fixed thing to everyone it fires for (that is the classic two-matrix form, $\mathrm{silu}(G)\,W_{\mathrm{down}}$). It works; the gated form is simply better at the same cost, so it is what everyone uses.

#### Example

$$
W_{\mathrm{up}} = \begin{bmatrix} 1 & 0 & 1 & 0 & 0 & 1 \\ 0 & 1 & 0 & 1 & 0 & 0 \\ 1 & 0 & 0 & 0 & 1 & 0 \\ 0 & 0 & 1 & 0 & 1 & 1 \end{bmatrix}
$$

$$
U = \hat X' W_{\mathrm{up}} = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} 0 & 1.00 & 0 & 1.00 & -2.00 & 0 \\ 2.07 & -0.66 & 0.13 & -0.66 & -0.35 & 0.13 \\ 0.29 & 0.88 & -2.02 & 0.88 & -0.81 & -2.02 \end{bmatrix}
$$

---

### Step 16 — Gated activation

#### Why

Apply the rules that fire, ignore the rest. $\mathrm{silu}$ turns each trigger into a soft on/off; multiplying by the advice keeps only the advice of rules that are on. This is the round's nonlinearity: the step that lets the rulebook say “if this pattern, then that” instead of only “add a fixed amount of this”.

#### Operation

$$
H = \mathrm{silu}(G) \odot U \in \mathbb{R}^{T\times d_{\mathrm{ff}}}, \qquad \mathrm{silu}(z) = z\,\sigma(z) = \frac{z}{1 + e^{-z}}
$$

#### Terms

- $H$ — the advice actually taken: which rules fired for each person, and what they said
- $\mathrm{silu}$ — sigmoid-weighted linear unit: near $0$ for negative triggers, near $z$ for positive ones, smooth in between
- $\sigma(z)$ — the logistic sigmoid, $1/(1 + e^{-z})$, a number between $0$ and $1$
- $\odot$ — elementwise multiplication

#### If removed

With no on/off at all, every rule applies to everyone by a fixed amount. Steps 14 to 17 then collapse into a single fixed rewrite of the brief, and stacking $L$ rounds of fixed rewrites is the same as one rewrite: the depth of the model would buy nothing. Keeping $G \odot U$ but dropping $\mathrm{silu}$ is still nonlinear and still trains; dropping the product leaves a linear map.

#### Example

Row “the”: rules 2 and 4 fired ($\mathrm{silu}(2) = 1.76$, $\mathrm{silu}(3) = 2.86$), rule 1 had trigger $0$, rules 5 and 6 are shut ($\mathrm{silu}(-2) = -0.24$, then times the advice):

$$
\mathrm{silu}(G) = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} 0 & 1.76 & -0.27 & 2.86 & -0.24 & -0.24 \\ 0.07 & 0.30 & 0.55 & -0.08 & -0.19 & -0.19 \\ -0.24 & 2.25 & 0.51 & -0.14 & 0.94 & -0.20 \end{bmatrix}
$$

$$
H = \mathrm{silu}(G)\odot U = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} 0 & 1.76 & 0 & 2.86 & 0.48 & 0 \\ 0.15 & -0.20 & 0.07 & 0.05 & 0.06 & -0.02 \\ -0.07 & 1.98 & -1.04 & -0.12 & -0.76 & 0.40 \end{bmatrix}
$$

---

### Step 17 — Down

> **Learned weights:** $W_{\mathrm{down}} \in \mathbb{R}^{d_{\mathrm{ff}}\times d}$

#### Why

Write the conclusions into notebook language. Row $j$ of $W_{\mathrm{down}}$ is what rule $j$ writes into a notebook when it fires; the person's update is the sum over the rules that fired. The rulebook is wider than the notebook so that there can be more rules than notebook columns; this step brings the result back to notebook width.

#### Operation

$$
F = H\, W_{\mathrm{down}} = \sum_{j=1}^{d_{\mathrm{ff}}} H_{:,j}\,(W_{\mathrm{down}})_{j,:} \qquad\qquad (T\times d_{\mathrm{ff}})\,(d_{\mathrm{ff}}\times d) = (T\times d)
$$

#### Terms

- $F$ — the desk-work update for each notebook: the sum of the conclusions of every rule that fired
- $W_{\mathrm{down}}$ — learned; row $j$ is what rule $j$ writes

#### If removed

The conclusions would stay in rulebook shorthand, $d_{\mathrm{ff}}$ numbers wide, and could not be added to a $d$-wide notebook. Every rule's conclusion has to be learned, because what a rule concludes is knowledge, not arithmetic.

#### Example

$$
W_{\mathrm{down}} = \begin{bmatrix} 0.50 & 0 & 0 & 0 \\ 0 & 0.50 & 0 & 0 \\ 0 & 0 & 0.50 & 0 \\ 0 & 0 & 0 & 0.50 \\ 0.50 & 0.50 & 0 & 0 \\ 0 & 0 & 0.50 & 0.50 \end{bmatrix}
$$

$$
F = H\,W_{\mathrm{down}} = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} 0.24 & 1.12 & 0 & 1.43 \\ 0.11 & -0.07 & 0.02 & 0.01 \\ -0.41 & 0.61 & -0.32 & 0.14 \end{bmatrix}
$$

---

### Step 18 — Residual add

#### Why

Each person adds the desk-work conclusions to their notebook, on top of everything already there. The whole round's effect on a notebook is $Y + F$: what was collected from others, plus what was concluded alone.

#### Operation

$$
X'' = X' + F \in \mathbb{R}^{T\times d} \qquad \text{(the block output)}
$$

#### Terms

- $X''$ — the notebooks at the end of the round
- $X'$ — the notebooks from step 12, unchanged since (skip connection)

#### If removed

Same failure as step 12: the desk work would overwrite the notebook instead of adding to it.

#### Example

$$
X'' = X' + F = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} 1.24 & 2.12 & -1 & 0.43 \\ 1.72 & -0.90 & 1.02 & -1.43 \\ -0.92 & 1.57 & 0.50 & -1.57 \end{bmatrix}
$$

---

## Part 3 — After the blocks (steps 19 to 25)

### Step 19 — Repeat: the remaining blocks

#### Why

Rounds 2 to $L$. Each round has its own questions-habit, badge-habit, note-habit, translator and rulebook (its own seven matrices), each initialised randomly and independently and all trained together; round 2 does not inherit round 1's. The notebooks are one object, passed from round to round; $X'$ and $X''$ are just names for them mid-round. Rounds happen strictly one after another, because round $\ell$ needs round $\ell - 1$'s notebooks; the parallelism is across the $T$ people and the $h$ conversations inside a round.

#### Operation

$$
X^{(\ell)} = \mathrm{Block}_{\ell}\big(X^{(\ell-1)}\big), \quad \ell = 1, \dots, L \qquad\qquad \text{per block: } W_Q,\, W_K,\, W_V,\, W_O,\, W_{\mathrm{gate}},\, W_{\mathrm{up}},\, W_{\mathrm{down}},\, \gamma,\, \gamma'
$$

#### Terms

- $X^{(\ell)}$ — the notebooks after round $\ell$; $X^{(L)}$ is the final state
- $\mathrm{Block}_{\ell}$ — steps 1 to 18 run with round $\ell$'s own matrices

#### Example

The toy has one block, so $X^{(1)} = X''$ above is the final state. A second block would start step 1 from it with different matrices.

---

### Step 20 — Final normalise: last normalisation

#### Why

One last brief, so that the final comparison reads notebooks of standard length however much the $L$ rounds added.

#### Operation

$$
\tilde X = \mathrm{RMSNorm}\big(X^{(L)}\big), \qquad \tilde x_t = \frac{x^{(L)}_t}{\sqrt{\tfrac{1}{d}\sum_{j} (x^{(L)}_{tj})^{2} + \epsilon}} \odot \gamma_f, \qquad \tilde X \in \mathbb{R}^{T\times d}
$$

#### Terms

- $\tilde X$ — the final briefs: everything the model concluded about each seat, ready to be compared with the guest list
- $\gamma_f$ — the final norm's own $d$ learned gains

#### Example

$$
\tilde X = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} 0.92 & 1.58 & -0.74 & 0.32 \\ 1.31 & -0.68 & 0.78 & -1.09 \\ -0.75 & 1.28 & 0.41 & -1.28 \end{bmatrix}
$$

---

### Step 21 — Output head: score every vocabulary entry

> **Learned weights:** $W_E^{\top} \;\text{(the embedding table again)}$

#### Why

Each person's final brief is compared, by dot product, with the starting page of every guest on the list: $Z_{tj} = \tilde x_t \cdot (W_E)_{j,:}$, how much seat $t$'s conclusion resembles guest $j$. The table is the same $W_E$ as at the top, not a copy; in training it receives gradient from both uses, summed. Reusing it saves $n_{\mathrm{vocab}} \times d$ parameters and makes “reading a word in” and “scoring a word out” share one geometry.

#### Operation

$$
Z = \tilde X\, W_E^{\top} \in \mathbb{R}^{T\times n_{\mathrm{vocab}}} \qquad\qquad (T\times d)\,(d\times n_{\mathrm{vocab}}) = (T\times n_{\mathrm{vocab}}), \qquad Z_{tj} = \tilde x_t \cdot (W_E)_{j,:}
$$

#### Terms

- $Z$ — the logits: $Z_{tj}$ is the model's raw evidence that guest $j$ is the word after seat $t$. Only differences between logits matter; the softmax ignores a common shift
- $W_E^{\top}$ — the embedding table transposed, so it maps $d$ numbers to $n_{\mathrm{vocab}}$ scores

#### Example

One score per guest, per seat (columns in guest-list order):

$$
Z = \tilde X\,W_E^{\top} = \begin{array}{c} \begin{matrix} \text{the} & \text{cat} & \text{sat} & \text{dog} & \text{ran} & \langle\text{eot}\rangle \end{matrix} \\ \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} 2.93 & -1.72 & -0.41 & 0.41 & -2.93 & -2.08 \\ 0.94 & 3.87 & -0.12 & 0.12 & -0.94 & -0.32 \\ 1.40 & -0.34 & 3.72 & -3.72 & -1.40 & 0.34 \end{bmatrix} \end{array}
$$

---

### Step 22 — Last row: keep the prediction after the last token

#### Why

During training every seat's row is used, because each person is asked to predict the word after them. At generation time only the last person's row matters: it is the guess for the chair that is still empty.

#### Operation

$$
z = Z_{T,:} \in \mathbb{R}^{1\times n_{\mathrm{vocab}}}
$$

#### Terms

- $z$ — the scores at the last seat
- $Z_{T,:}$ — row $T$ of $Z$, all columns

#### Example

$$
z = Z_{\text{sat},:} = \begin{array}{c} \begin{matrix} \text{the} & \text{cat} & \text{sat} & \text{dog} & \text{ran} & \langle\text{eot}\rangle \end{matrix} \\ \begin{bmatrix} 1.40 & -0.34 & 3.72 & -3.72 & -1.40 & 0.34 \end{bmatrix} \end{array}
$$

---

### Step 23 — Softmax: scores become probabilities

#### Why

Scores can be any real numbers; a draw needs probabilities. The softmax makes them positive and sums them to one. The temperature $\tau$ is a dial set at generation time: below $1$ it sharpens the distribution toward the top guest, above $1$ it flattens it.

#### Operation

$$
p_j = \frac{e^{\,z_j/\tau}}{\sum_{k=1}^{n_{\mathrm{vocab}}} e^{\,z_k/\tau}}, \qquad \sum_{j} p_j = 1
$$

#### Terms

- $p_j$ — the probability the model assigns to guest $j$ as the next word
- $z_j$ — guest $j$'s score from the previous box
- $\tau$ — temperature: a chosen positive number, not learned; $\tau = 1$ is the model's own distribution, $\tau \to 0$ is greedy
- $e$ — Euler's number, $2.718\ldots$

#### Example

With $\tau = 1$. The top guess is “sat”, the word already in the last seat: with untrained toy weights the last notebook still mostly resembles its own starting page, because the starting page is one term of the sum and nothing has been trained to write over it. Trained rounds learn to push the notebook toward the word that comes next.

$$
p = \begin{array}{c} \begin{matrix} \text{the} & \text{cat} & \text{sat} & \text{dog} & \text{ran} & \langle\text{eot}\rangle \end{matrix} \\ \begin{bmatrix} 0.09 & 0.01 & 0.86 & 0 & 0.01 & 0.03 \end{bmatrix} \end{array}
$$

---

### Step 24 — Sampler: choose one token

#### Why

One guest has to be seated next. Always picking the most probable produces loops; drawing from the full distribution eventually picks nonsense from the long tail of tiny probabilities. A truncation rule zeroes out the tail, the survivors are renormalised, and one guest is drawn at random. No learned parameters anywhere in this step.

#### Operation

$$
\text{top-}k:\; \text{keep the } k \text{ largest } p_j \qquad\qquad \text{min-}p:\; \text{keep } \{\, j : p_j \ge p_{\min}\cdot \max_k p_k \,\}
$$

$$
\text{top-}p:\; \text{keep the smallest set } \mathcal{S} \text{ of the largest } p_j \text{ whose total reaches } p:\; \textstyle\sum_{j\in\mathcal{S}} p_j \ge p
$$

$$
\tilde p_j = \frac{p_j\,[\,j \text{ kept}\,]}{\sum_{k \text{ kept}} p_k}, \qquad t_{T+1} \sim \tilde p
$$

#### Terms

- $t_{T+1}$ — the chosen id of the next token
- $\tilde p$ — the truncated, renormalised distribution actually drawn from
- $\sim$ — “drawn at random from the distribution”
- $k,\; p,\; p_{\min}$ — typical settings: $k = 40$ to $50$; $p = 0.9$ to $0.95$; $p_{\min} = 0.05$ to $0.1$; with $\tau = 0.7$ to $1.0$ for prose and $\tau = 0$ (greedy) for code or arithmetic

#### If removed

Drawing from the untruncated $p$ gives fluent text for a sentence or two, then one unlikely word derails it and the model follows the derailment. Always taking the top guest ($k = 1$) never derails but soon repeats a phrase, because a phrase already in the text is slightly more likely each time it recurs.

#### Example

With top-$k$, $k = 2$: keep “sat” and “the”, renormalise, draw. Most draws return “sat”:

$$
\tilde p = \begin{array}{c} \begin{matrix} \text{the} & \text{cat} & \text{sat} & \text{dog} & \text{ran} & \langle\text{eot}\rangle \end{matrix} \\ \begin{bmatrix} 0.09 & 0 & 0.91 & 0 & 0 & 0 \end{bmatrix} \end{array}, \qquad t_4 \sim \tilde p \;\longrightarrow\; t_4 = 2 \;(\text{sat}) \text{ with probability } 0.91
$$

---

### Step 25 — Next round: append and repeat

#### Why

A new person sits down in the next chair, and the whole meeting, all $L$ rounds, is held again from the embedding lookup down, until the end-of-text guest is drawn or a length limit is reached. Every word in a generated text was produced by one full pass through this diagram.

#### Operation

$$
(t_1, \dots, t_T) \;\leftarrow\; (t_1, \dots, t_T,\, t_{T+1}), \qquad T \;\leftarrow\; T + 1
$$

#### Terms

- $\leftarrow$ — “is replaced by”

#### Example

$$
(0, 1, 2) \;\leftarrow\; (0, 1, 2, 2), \qquad T = 4, \qquad \text{next pass sees: the cat sat sat}
$$

---

# The backward pass, step by step

Read after the forward pass. Training runs the forward pass on a sentence whose next words are known, grades every guess, and then runs this: the same steps in reverse order, from the grade back to the embedding table, producing a correction for every learned number. Each box: **why** the step's backward looks the way it does, told through the same meeting analogy (now a debrief); the **operation** with its shapes; every **term** that appears in it; and the running **example**, continuing the forward pass's toy numbers. Steps keep their forward numbers, so step 14 here reverses step 14 there. Steps where a learned matrix receives its correction are marked **Learned weights corrected**. The two skip connections are marked **Skip connection**. Part 2 is one block.

`minigpt/backward.py` implements every step below by hand. `train.py --backward manual` (the default) trains with it; `tests/test_backward.py` checks it against PyTorch's automatic version.

---

## Notation

### Symbols, conventions, and the analogy continued

#### Why

Every box below reverses one box of the forward pass. The forward pass computed matrices; the backward pass computes, for each of them, a correction: a matrix of the same shape saying, entry by entry, which way that entry should have moved to make the prediction better. **The analogy**, continued: the debrief. After the meeting, the true next words are revealed and every person's guess is graded. The grades are then passed backwards through the meeting, one step at a time, last step first. Each step is told how its result should have been different. It works out how what it read should have been different, and passes that back to the step that wrote it. If it used learned habits (matrices), it also notes how each habit should change, and keeps that note. Nobody changes anything during the debrief. At the end, every habit changes at once, by a small step (Part 4).

#### Operation

$$
\bar M_{tj} = \frac{\partial L}{\partial M_{tj}} \qquad \bar M \text{ has the same shape as } M
$$

$$
C = A\,B \;\Longrightarrow\; \bar A = \bar C\,B^{\top}, \quad \bar B = A^{\top}\bar C \qquad\qquad C = A + B \;\Longrightarrow\; \bar A = \bar C, \quad \bar B = \bar C
$$

#### Terms

- $L$ — the loss: one number grading all the guesses (next box)
- $\bar M$ — “$M$-bar”, the correction for $M$ (its gradient). Entry $(t,j)$ says how fast $L$ rises when $M_{tj}$ alone is nudged up. Negative means raising that entry would have lowered the loss
- $C = AB$ — a step that multiplied by a matrix is reversed by multiplying the correction by that matrix transposed. The same rule gives the correction for a learned matrix: what each person read, times how their result should have changed, summed over people
- $C = A + B$ — an addition copies the correction to both inputs, unchanged. It does not split it
- $\text{read twice}$ — if a matrix was read by two steps, the corrections coming back from both are added
- $\text{passed back}$ — a correction for something a step read goes back to the step that wrote it
- $\text{kept}$ — a correction for a learned matrix is stored until the update in Part 4

#### Example

The forward pass's toy, unchanged: $T = 3$, $d = 4$, $h = 2$ heads of $d_h = 2$, $d_{\mathrm{ff}} = 6$, $n_{\mathrm{vocab}} = 6$, one block. What is new is the answer key: the text is “the cat sat” followed by end-of-text, so the true next word is “cat” after “the”, “sat” after “cat”, and $\langle\mathrm{eot}\rangle$ after “sat”. Every correction below was also computed by PyTorch's automatic differentiation; the two agree to about 15 decimal places.

---

## Part 1 — The grade, then back through the output (steps 23 to 19)

### The grade: loss

#### Why

In training the whole sentence is known in advance, so every seat is graded, not only the last: each person's guess for the word after them is scored by the probability they gave the true word. The grade is minus the log of that probability: $0$ for a certain, correct guess, large for a confident wrong one. The loss is the average grade over seats. Training uses steps 0.1 to 21, then step 23 with $\tau = 1$ on every row. Steps 22, 24 and 25 exist only at generation time.

#### Operation

$$
P = \mathrm{softmax}_{\text{rows}}(Z) \in \mathbb{R}^{T\times n_{\mathrm{vocab}}}, \qquad L = -\frac{1}{T}\sum_{t=1}^{T} \ln P_{t,\,y_t}
$$

#### Terms

- $y_t$ — the target: the guest number of the word that actually comes after seat $t$
- $P$ — step 23's probabilities, for every seat
- $P_{t,\,y_t}$ — the probability seat $t$ gave its true next word
- $\ln$ — the natural logarithm: $-\ln 1 = 0$, $-\ln 0.01 = 4.6$
- $L$ — the loss (called cross-entropy), in nats. Guessing every word equally scores $\ln n_{\mathrm{vocab}}$; a perfect model scores $0$

#### Example

Targets $y = (1, 2, 5)$: cat, sat, $\langle\mathrm{eot}\rangle$. Each seat gives its own word about 88% and its target almost nothing: 0.008, 0.016, 0.029. The grades are $4.77$, $4.11$, $3.53$, and the loss is $L = 4.14$, worse than guessing all six words equally ($\ln 6 = 1.79$):

$$
P = \begin{array}{c} \begin{matrix} \text{the} & \text{cat} & \text{sat} & \text{dog} & \text{ran} & \langle\text{eot}\rangle \end{matrix} \\ \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} 0.881 & 0.008 & 0.031 & 0.071 & 0.003 & 0.006 \\ 0.048 & 0.894 & 0.016 & 0.021 & 0.007 & 0.014 \\ 0.085 & 0.015 & 0.864 & 0.001 & 0.005 & 0.029 \end{bmatrix} \end{array}
$$

$$
L = \tfrac{1}{3}\,(4.77 + 4.11 + 3.53) = 4.14
$$

---

### Step 23 — Softmax (backward)

#### Why

The first correction, and the one everything else is built from. For each seat: push the true word's score up, and push every other word's score down, each by how wrong its probability was. A word given 0.9 when it was wrong gets a strong push down. A word already near 0 gets almost none. The true word gets pushed up by how far its probability fell short of 1.

#### Operation

$$
\bar Z = \frac{1}{T}\,(P - Y) \in \mathbb{R}^{T\times n_{\mathrm{vocab}}}, \qquad \bar Z_{tj} = \frac{1}{T}\big(P_{tj} - [\,j = y_t\,]\big)
$$

#### Terms

- $Y$ — the answer key: row $t$ is all zeros except a $1$ in column $y_t$
- $[\,j = y_t\,]$ — $1$ if guest $j$ is seat $t$'s true next word, otherwise $0$
- $\bar Z$ — the correction for the scores. Negative means “this score should have been higher”
- $\tfrac{1}{T}$ — from averaging the grades over seats

#### Example

Row “the”: the true word “cat” gets $(0.008 - 1)/3 = -0.33$, a push up. The wrongly favoured “the” gets $0.881/3 = 0.29$, a push down. Every row sums to zero:

$$
\bar Z = \begin{array}{c} \begin{matrix} \text{the} & \text{cat} & \text{sat} & \text{dog} & \text{ran} & \langle\text{eot}\rangle \end{matrix} \\ \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} 0.29 & -0.33 & 0.01 & 0.02 & 0 & 0 \\ 0.02 & 0.30 & -0.33 & 0.01 & 0 & 0 \\ 0.03 & 0 & 0.29 & 0 & 0 & -0.32 \end{bmatrix} \end{array}
$$

---

### Step 21 — Output head (backward)

> **Learned weights corrected:** $W_E \;\text{(its second use)}$

#### Why

Each score was a match between a seat's final brief and a guest's page. So the correction splits two ways. The brief is told which way it should have pointed: toward the page of the true next word, away from the pages it wrongly favoured. That is passed back. Each page is told which way it should move: toward the briefs of seats where its word was the answer, away from the briefs of seats where it was wrongly chosen. That is kept. Words that were neither answers nor favoured barely move.

#### Operation

$$
\bar{\tilde X} = \bar Z\, W_E \qquad\qquad (T\times n_{\mathrm{vocab}})\,(n_{\mathrm{vocab}}\times d) = (T\times d)
$$

$$
\bar W_E^{\,\text{head}} = \bar Z^{\top}\, \tilde X \qquad\qquad (n_{\mathrm{vocab}}\times T)\,(T\times d) = (n_{\mathrm{vocab}}\times d)
$$

#### Terms

- $\bar{\tilde X}$ — the correction for the final briefs; passed back to step 20
- $\bar W_E^{\,\text{head}}$ — the output head's part of the correction for $W_E$; kept, and added to the lookup's part at step 0.3
- $\text{row } j \text{ of } \bar W_E^{\,\text{head}}$ — $\sum_t \bar Z_{tj}\,\tilde x_t$: every seat's final brief, weighted by how wrong guest $j$'s score was at that seat

#### Example

The page of “cat” gets the largest correction, $(0.08, -0.72, 0.48, -0.44)$: it should move toward the brief of seat “the”, where “cat” was the answer, and away from the brief of seat “cat”, where “cat” was wrongly favoured. The pages of “dog” and “ran” get almost nothing (no entry above $0.03$):

$$
\bar{\tilde X} = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} -0.03 & 0.61 & -0.64 & 0.05 \\ 0.64 & -0.62 & -0.05 & 0.02 \\ 0.07 & 0.63 & 0.59 & 0 \end{bmatrix}
$$

$$
\bar W_E^{\,\text{head}} = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \\ \text{dog} \\ \text{ran} \\ \langle\text{eot}\rangle \end{matrix}\;\begin{bmatrix} 0.27 & 0.49 & -0.19 & 0.04 \\ 0.08 & -0.72 & 0.48 & -0.44 \\ -0.64 & 0.61 & -0.15 & -0.01 \\ 0.03 & 0.03 & -0.01 & 0 \\ 0 & 0 & 0 & 0 \\ 0.25 & -0.41 & -0.13 & 0.41 \end{bmatrix}
$$

---

### Step 20 — Final normalise (backward)

> **Learned weights corrected:** $\gamma_f$

#### Why

The final brief was the notebook rescaled to standard length. So the notebook's correction is the brief's correction, rescaled the same way, minus one part: the part that only asks for a longer or shorter notebook. Normalisation undoes any change of length, so that request could never be met, and it is removed. The gains $\gamma_f$ are corrected by whether turning each column's volume up would have helped.

#### Operation

$$
\bar x^{(L)}_t = \frac{1}{r_t}\Big(g_t - \hat x_t \cdot \frac{1}{d}\sum_{j} g_{tj}\,\hat x_{tj}\Big), \qquad g_t = \bar{\tilde x}_t \odot \gamma_f, \qquad \bar\gamma_f = \sum_{t} \bar{\tilde x}_t \odot \hat x_t
$$

#### Terms

- $r_t$ — the root mean square of notebook row $t$, saved from the forward pass
- $\hat x_t$ — that notebook row divided by $r_t$: standard length, before the gains
- $\hat x_t \cdot \tfrac{1}{d}\sum_j g_{tj}\hat x_{tj}$ — the part of the correction that would only change the row's length; subtracted
- $\mathrm{RMSNorm}^{\text{back}}$ — this whole operation; steps 13 and 1 reuse it
- $\bar\gamma_f$ — the correction for the final gains; kept

#### Example

The toy has one block, so $X^{(L)} = X''$. Row lengths from the forward pass are $r = (1.34, 1.31, 1.23)$, so the corrections are divided by about $1.3$. The gains' correction is $\bar\gamma_f = (0.77, 2.20, 0.67, -0.01)$: column 2's gain should come down the most.

$$
\bar X'' = \mathrm{RMSNorm}^{\text{back}}\big(\bar{\tilde X}\big) = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} -0.26 & 0.03 & -0.28 & -0.05 \\ 0.19 & -0.32 & -0.22 & 0.27 \\ 0.21 & 0.26 & 0.40 & 0.26 \end{bmatrix}
$$

---

### Step 19 — Repeat (backward)

#### Why

With $L$ rounds, the debrief of Part 2 is held $L$ times, last round first. Each round receives the correction for the notebooks it produced. It keeps the corrections for its own seven matrices and two gains, and passes the correction for the notebooks it received to the round before. Each round needs what it computed in the forward pass (its shares, triggers, row lengths), so all of that is kept in memory until its debrief. That is why training needs far more memory than generation.

#### Operation

$$
\bar X^{(\ell - 1)} = \mathrm{Block}_{\ell}^{\text{back}}\big(\bar X^{(\ell)}\big), \qquad \ell = L,\, L - 1,\, \dots,\, 1
$$

#### Terms

- $\bar X^{(\ell)}$ — the correction for the notebooks after round $\ell$
- $\mathrm{Block}_{\ell}^{\text{back}}$ — steps 18 to 1 below, run with round $\ell$'s matrices and saved values

#### Example

The toy has one block, so $\bar X''$ from step 20 goes straight into step 18.

---

## Part 2 — One block, backwards (steps 18 to 1, repeated L times)

### Step 18 — Residual add (backward)

#### Why

An addition passes the correction to both of its inputs, unchanged. One copy goes back through the desk work (steps 17 to 13). The other goes straight to the notebook $X'$, around the desk work. So whatever the desk work does to the correction, the notebook also receives it unaltered.

#### Operation

$$
\bar F = \bar X'', \qquad \bar X'_{\text{skip}} = \bar X''
$$

#### Terms

- $\bar F$ — the correction for the desk-work update; to step 17
- $\bar X'_{\text{skip}}$ — the copy that goes around the desk work; added at step 13

#### If removed

The correction for round 1 would have to pass back through every round's desk work and consulting, being multiplied at each one. After a few dozen rounds it arrives as almost nothing, and the early rounds stop learning.

#### Example

Both copies equal $\bar X''$:

$$
\bar F = \bar X'_{\text{skip}} = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} -0.26 & 0.03 & -0.28 & -0.05 \\ 0.19 & -0.32 & -0.22 & 0.27 \\ 0.21 & 0.26 & 0.40 & 0.26 \end{bmatrix}
$$

> **Skip connection:** this copy goes straight to step 13

---

### Step 17 — Down (backward)

> **Learned weights corrected:** $W_{\mathrm{down}}$

#### Why

The update $F$ was the sum of the conclusions of the rules that fired. So each rule's conclusion (row $j$ of $W_{\mathrm{down}}$) is corrected only through the seats where that rule fired, in proportion to how strongly it fired. A rule that never fires never learns what to conclude. The correction for $H$ tells each rule, at each seat, whether its output there should have been larger or smaller.

#### Operation

$$
\bar H = \bar F\, W_{\mathrm{down}}^{\top} \qquad\qquad (T\times d)\,(d\times d_{\mathrm{ff}}) = (T\times d_{\mathrm{ff}})
$$

$$
\bar W_{\mathrm{down}} = H^{\top}\,\bar F \qquad\qquad (d_{\mathrm{ff}}\times T)\,(T\times d) = (d_{\mathrm{ff}}\times d)
$$

#### Terms

- $\bar H$ — the correction for the advice actually taken; to step 16
- $\bar W_{\mathrm{down}}$ — the correction for the rules' conclusions; row $j$ is $\sum_t H_{tj}\,\bar f_t$; kept

#### Example

Rule 1 barely fired (its column of $H$ is $(0, 0.15, -0.07)$), so its conclusion gets almost no correction: $(0.01, -0.07, -0.06, 0.02)$. Rule 4 fired strongly on “the” ($2.86$), so its conclusion gets the largest: $(-0.77, 0.05, -0.85, -0.16)$.

$$
\bar W_{\mathrm{down}} = \begin{bmatrix} 0.01 & -0.07 & -0.06 & 0.02 \\ -0.09 & 0.63 & 0.34 & 0.38 \\ -0.20 & -0.29 & -0.43 & -0.25 \\ -0.77 & 0.05 & -0.85 & -0.16 \\ -0.27 & -0.20 & -0.45 & -0.20 \\ 0.08 & 0.11 & 0.16 & 0.10 \end{bmatrix}
$$

$$
\bar H = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} -0.13 & 0.02 & -0.14 & -0.02 & -0.12 & -0.16 \\ 0.09 & -0.16 & -0.11 & 0.13 & -0.07 & 0.02 \\ 0.10 & 0.13 & 0.20 & 0.13 & 0.23 & 0.33 \end{bmatrix}
$$

---

### Step 16 — Gated activation (backward)

#### Why

$H$ was each rule's on/off times its advice. So the correction splits between the two. The advice is corrected only where its rule was on. The trigger is corrected in proportion to the advice it let through, times how sensitive the on/off was at that trigger value. A rule that was firmly off, or whose advice was zero, has nothing to learn from this sentence.

#### Operation

$$
\bar U = \bar H \odot \mathrm{silu}(G), \qquad \bar G = \bar H \odot U \odot \mathrm{silu}'(G), \qquad \mathrm{silu}'(z) = \sigma(z)\,\big(1 + z\,(1 - \sigma(z))\big)
$$

#### Terms

- $\bar U$ — the correction for the advice; to step 15
- $\bar G$ — the correction for the triggers; to step 14
- $\mathrm{silu}'(z)$ — the slope of $\mathrm{silu}$: about $0$ for very negative $z$, $0.5$ at $z = 0$, about $1$ for large positive $z$

#### Example

Row “the”: rule 5 was off (trigger $-2$, slope $-0.09$, against $1.09$ for rule 2 at trigger $2$), so its trigger correction is tiny: $-0.02$. Rules 1, 3 and 6 gave “the” zero advice, so their trigger corrections are exactly $0$.

$$
\mathrm{silu}'(G) = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} 0.50 & 1.09 & 0.07 & 1.09 & -0.09 & -0.09 \\ 0.57 & 0.73 & 0.86 & 0.41 & 0.27 & 0.27 \\ -0.09 & 1.10 & 0.84 & 0.33 & 0.99 & -0.10 \end{bmatrix}
$$

$$
\bar U = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} 0 & 0.03 & 0.04 & -0.07 & 0.03 & 0.04 \\ 0.01 & -0.05 & -0.06 & -0.01 & 0.01 & 0 \\ -0.02 & 0.29 & 0.10 & -0.02 & 0.22 & -0.06 \end{bmatrix}
$$

$$
\bar G = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} 0 & 0.02 & 0 & -0.03 & -0.02 & 0 \\ 0.11 & 0.08 & -0.01 & -0.04 & 0.01 & 0 \\ 0 & 0.12 & -0.34 & 0.04 & -0.18 & 0.07 \end{bmatrix}
$$

---

### Step 15 — Up (backward)

> **Learned weights corrected:** $W_{\mathrm{up}}$

#### Why

Each rule's way of forming advice (column $j$ of $W_{\mathrm{up}}$) is corrected by each seat's brief, times how that seat's advice should have changed. Step 16 gave near-zero advice corrections wherever a rule was off, so a rule refines its advice only from the seats it fired on. The brief also gets a correction, passed back to step 13.

#### Operation

$$
\bar W_{\mathrm{up}} = \hat X'^{\top}\,\bar U \qquad (d\times T)\,(T\times d_{\mathrm{ff}}) = (d\times d_{\mathrm{ff}}), \qquad \bar{\hat X}{}'_{\text{up}} = \bar U\, W_{\mathrm{up}}^{\top} \qquad (T\times d)
$$

#### Terms

- $\bar W_{\mathrm{up}}$ — the correction for how each rule forms advice; kept
- $\bar{\hat X}{}'_{\text{up}}$ — the brief's correction coming through the advice; to step 13

#### Example

$$
\bar W_{\mathrm{up}} = \begin{bmatrix} 0.02 & -0.16 & -0.09 & -0.07 & -0.06 & 0.06 \\ -0.03 & 0.31 & 0.17 & -0.08 & 0.21 & -0.02 \\ -0.01 & 0.15 & -0.01 & 0.05 & 0.15 & -0.09 \\ 0.03 & -0.42 & -0.13 & 0.11 & -0.38 & 0.07 \end{bmatrix}
$$

$$
\bar{\hat X}{}'_{\text{up}} = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} 0.08 & -0.04 & 0.03 & 0.10 \\ -0.06 & -0.06 & 0.02 & -0.05 \\ 0.01 & 0.27 & 0.19 & 0.25 \end{bmatrix}
$$

---

### Step 14 — Gate (backward)

> **Learned weights corrected:** $W_{\mathrm{gate}}$

#### Why

Each rule's trigger pattern (column $j$ of $W_{\mathrm{gate}}$) moves toward the briefs of seats where the rule should have fired more, and away from those where it should have fired less. This is how triggers are discovered: nobody writes “fire on animal subjects”. The pattern drifts, sentence after sentence, toward whatever made firing useful. The brief gets a second correction, also passed back to step 13.

#### Operation

$$
\bar W_{\mathrm{gate}} = \hat X'^{\top}\,\bar G \qquad (d\times T)\,(T\times d_{\mathrm{ff}}) = (d\times d_{\mathrm{ff}}), \qquad \bar{\hat X}{}'_{\text{gate}} = \bar G\, W_{\mathrm{gate}}^{\top} \qquad (T\times d)
$$

#### Terms

- $\bar W_{\mathrm{gate}}$ — the correction for the trigger patterns; kept
- $\bar{\hat X}{}'_{\text{gate}}$ — the brief's correction coming through the triggers; to step 13

#### Example

Rule 3's trigger pattern gets the largest correction, $(0.14, -0.29, -0.27, 0.54)$, because at seat “sat” its trigger correction is the largest in $\bar G$: $-0.34$, against $0.18$ for the next largest.

$$
\bar W_{\mathrm{gate}} = \begin{bmatrix} 0.14 & 0.06 & 0.14 & -0.09 & 0.07 & -0.03 \\ -0.07 & 0.08 & -0.29 & 0.03 & -0.19 & 0.06 \\ 0.09 & 0.14 & -0.27 & 0.03 & -0.11 & 0.05 \\ -0.12 & -0.30 & 0.54 & 0.01 & 0.30 & -0.10 \end{bmatrix}
$$

$$
\bar{\hat X}{}'_{\text{gate}} = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} -0.01 & -0.01 & 0.01 & -0.02 \\ 0.07 & 0.04 & 0.03 & 0.03 \\ 0.22 & 0.10 & -0.56 & -0.06 \end{bmatrix}
$$

---

### Step 13 — Normalise (backward)

> **Learned weights corrected:** $\gamma'$

#### Why

The brief $\hat X'$ was read twice, by the gate and by the up step, so its two corrections are added. The sum goes back through the normalisation as in step 20. Then the skip copy from step 18 is added: the notebook $X'$ receives the correction that came back through the desk work plus the one that went around it.

#### Operation

$$
\bar{\hat X}{}' = \bar{\hat X}{}'_{\text{gate}} + \bar{\hat X}{}'_{\text{up}}, \qquad \bar X' = \mathrm{RMSNorm}^{\text{back}}\big(\bar{\hat X}{}'\big) + \bar X'_{\text{skip}}
$$

#### Terms

- $\bar X'$ — the correction for the notebooks after consulting, from both paths; to step 12
- $\bar\gamma'$ — the correction for this step's gains, computed as in step 20; kept

#### Example

Row “sat”: through the desk work $(0.17, 0.41, -0.27, 0.05)$, around it $(0.21, 0.26, 0.40, 0.26)$. The path around is as strong as the path through. $\bar\gamma' = (-0.02, 0.29, -0.27, -0.37)$.

$$
\bar{\hat X}{}' = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} 0.07 & -0.05 & 0.03 & 0.09 \\ 0.01 & -0.02 & 0.05 & -0.02 \\ 0.23 & 0.36 & -0.37 & 0.19 \end{bmatrix}
$$

$$
\bar X' = \mathrm{RMSNorm}^{\text{back}}\big(\bar{\hat X}{}'\big) + \bar X'_{\text{skip}} = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} -0.17 & 0.01 & -0.27 & 0.01 \\ 0.17 & -0.32 & -0.20 & 0.27 \\ 0.38 & 0.66 & 0.12 & 0.31 \end{bmatrix}
$$

---

### Step 12 — Residual add (backward)

#### Why

As in step 18: the correction is copied, unchanged, to the consulting update $Y$ and to the notebooks $X$ the round started with, around the whole consultation.

#### Operation

$$
\bar Y = \bar X', \qquad \bar X_{\text{skip}} = \bar X'
$$

#### Terms

- $\bar Y$ — the correction for the consulting update; to step 11
- $\bar X_{\text{skip}}$ — the copy that goes around the consultation; added at step 1

#### If removed

Same failure as step 18: every correction for earlier rounds would have to pass through the consultation too, shrinking at each round.

#### Example

Both copies equal $\bar X'$ from step 13.

> **Skip connection:** this copy goes straight to step 1

---

### Step 11 — Output projection (backward)

> **Learned weights corrected:** $W_O$

#### Why

Each conversation's translator (its rows of $W_O$) is corrected using only what that conversation collected, times how wrong the update was. The correction for $O$ is passed back, still one wide row per person, to be cut into conversations at step 10.

#### Operation

$$
\bar O = \bar Y\, W_O^{\top} \qquad\qquad (T\times d)\,(d\times d) = (T\times d)
$$

$$
\bar W_O = O^{\top}\,\bar Y \qquad\qquad (d\times T)\,(T\times d) = (d\times d)
$$

#### Terms

- $\bar O$ — the correction for all conversations' collected notes, side by side; to step 10
- $\bar W_O$ — the correction for the translators; rows 1–2 use only conversation 1's notes, rows 3–4 only conversation 2's; kept

#### Example

$$
\bar W_O = \begin{bmatrix} 0.13 & 0.06 & -0.19 & 0.24 \\ -0.15 & -0.15 & -0.17 & -0.04 \\ 0.17 & 0.07 & 0.13 & 0.08 \\ -0.19 & -0.18 & 0.17 & -0.30 \end{bmatrix}
$$

$$
\bar O = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} -0.44 & 0.02 & -0.16 & -0.26 \\ -0.02 & -0.05 & -0.15 & 0.07 \\ 0.50 & 0.97 & 1.04 & 0.43 \end{bmatrix}
$$

---

### Step 10 — Concatenate heads (backward)

#### Why

Laying the piles side by side is undone by cutting the correction back into one pile per conversation. No arithmetic.

#### Operation

$$
\bar O = \big[\; \bar O_1 \;\big|\; \bar O_2 \;\big|\; \cdots \;\big|\; \bar O_h \;\big]
$$

#### Terms

- $\bar O_i$ — the correction for what conversation $i$ collected; to step 9

#### Example

Columns 1–2 go to conversation 1, columns 3–4 to conversation 2:

$$
\bar O_1 = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} -0.44 & 0.02 \\ -0.02 & -0.05 \\ 0.50 & 0.97 \end{bmatrix}\qquad \bar O_2 = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} -0.16 & -0.26 \\ -0.15 & 0.07 \\ 1.04 & 0.43 \end{bmatrix}
$$

---

### Step 9 — Head output (backward, per head, i = 1 to h)

#### Why

Each person's collection was a weighted sum of notes. So two corrections come out. Each note is corrected by everyone who read it, weighted by the share each reader gave it. Each share is corrected by whether that note pointed the way the collection needed to move: a negative entry means reading more of that person would have helped.

#### Operation

$$
\bar A_i = \bar O_i\, V_i^{\top} \quad (T\times T), \qquad \bar V_i = A_i^{\top}\,\bar O_i \quad (T\times d_h), \qquad (\bar A_i)_{ts} = \bar o^{(i)}_t \cdot v^{(i)}_s
$$

#### Terms

- $\bar A_i$ — the correction for the attention shares; to step 8
- $\bar V_i$ — the correction for the notes; to step 5
- $(\bar A_i)_{ts}$ — how the loss would change if person $t$ gave more attention to person $s$

#### Example

Row “sat” of $\bar A_1$ is $(0.74, -0.23, 0.23)$: more attention to “cat” would have helped, and less to “the” most of all. Entries above the diagonal are set to zero at step 8.

$$
\bar A_1 = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} -0.21 & -0.23 & 0.23 \\ -0.04 & 0.01 & -0.01 \\ 0.74 & -0.23 & 0.23 \end{bmatrix}\qquad \bar A_2 = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} 0.21 & 0.05 & 0.05 \\ 0.04 & -0.11 & -0.11 \\ -0.74 & 0.31 & 0.31 \end{bmatrix}
$$

$$
\bar V_1 = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} -0.39 & 0.11 \\ 0.35 & 0.66 \\ 0.09 & 0.17 \end{bmatrix}\qquad \bar V_2 = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} 0.13 & -0.08 \\ 0.08 & 0.12 \\ 0.52 & 0.22 \end{bmatrix}
$$

---

### Step 8 — Causal mask and softmax (backward, per head)

#### Why

Shares must add up to 100%, so more attention to one person means less to others. The backward softmax turns “should have read more of $s$” into score corrections that respect this: each score's correction is its share, times its own correction minus the row's share-weighted average. A forbidden seat had share exactly $0$, so its correction is exactly $0$: nothing is ever learned through a forbidden pair.

#### Operation

$$
(\bar S_i)_{ts} = (A_i)_{ts}\Big((\bar A_i)_{ts} - \sum_{k=1}^{T} (A_i)_{tk}\,(\bar A_i)_{tk}\Big)
$$

#### Terms

- $\bar S_i$ — the correction for the raw scores of conversation $i$; to step 7
- $\sum_k (A_i)_{tk}(\bar A_i)_{tk}$ — the row's share-weighted average correction; subtracting it makes every row of $\bar S_i$ sum to zero

#### Example

Row “the” is all zero: “the” can only attend to itself, and a 100% share cannot change. Every forbidden entry (above the diagonal) is $0$:

$$
\bar S_1 = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} 0 & 0 & 0 \\ -0.01 & 0.01 & 0 \\ 0.09 & -0.14 & 0.05 \end{bmatrix}\qquad \bar S_2 = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} 0 & 0 & 0 \\ 0.04 & -0.04 & 0 \\ -0.23 & 0.06 & 0.17 \end{bmatrix}
$$

---

### Step 7 — Scores (backward, per head)

#### Why

A score was a question held against a badge. So a question moves toward the badges of people it should have scored higher, and away from those it should have scored lower. Each badge moves toward the questions of people who should have picked it more. Questions and badges learn from the same score sheet, from opposite sides.

#### Operation

$$
\bar Q'_i = \frac{\bar S_i\, K'_i}{\sqrt{d_h}} \quad (T\times d_h), \qquad \bar K'_i = \frac{\bar S_i^{\top}\, Q'_i}{\sqrt{d_h}} \quad (T\times d_h)
$$

#### Terms

- $Q'_i,\; K'_i$ — the questions and badges after the seat stamp of step 6: these are what step 7 compared
- $\bar Q'_i,\; \bar K'_i$ — their corrections; to step 6

#### Example

Row “the” of both $\bar Q'_1$ and $\bar Q'_2$ is zero: the first seat has no choice of whom to consult, so its question never learns.

$$
\bar Q'_1 = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} 0 & 0 \\ -0.01 & 0 \\ 0.15 & -0.03 \end{bmatrix}\qquad \bar K'_1 = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} -0.10 & 0 \\ 0.16 & 0.01 \\ -0.05 & -0.01 \end{bmatrix}
$$

$$
\bar Q'_2 = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} 0 & 0 \\ 0.02 & 0 \\ 0.05 & 0.08 \end{bmatrix}\qquad \bar K'_2 = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} -0.24 & 0.09 \\ 0.08 & -0.03 \\ 0.16 & -0.06 \end{bmatrix}
$$

---

### Step 6 — Rotary position (backward)

#### Why

The seat stamp was a rotation, which has no habits to learn and can be undone. So the correction is simply rotated back by the same angle, into the unstamped questions and badges. Seat $0$ was not rotated, so its correction passes unchanged.

#### Operation

$$
\begin{bmatrix} \bar q_{t,1} \\ \bar q_{t,2} \end{bmatrix} = \begin{bmatrix} \cos(t\theta) & \sin(t\theta) \\ -\sin(t\theta) & \cos(t\theta) \end{bmatrix} \begin{bmatrix} \bar q'_{t,1} \\ \bar q'_{t,2} \end{bmatrix}, \qquad \text{same for } \bar K_i
$$

#### Terms

- $\text{the matrix}$ — the forward rotation transposed, which is the rotation by the opposite angle
- $\bar Q_i,\; \bar K_i$ — the corrections for the unstamped questions and badges; to step 5

#### Example

With $\theta = 1$ radian per seat: row “the” is rotated back by $0$, row “cat” by $1$ radian, row “sat” by $2$:

$$
\bar Q_1 = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} 0 & 0 \\ -0.01 & 0.01 \\ -0.09 & -0.12 \end{bmatrix}\qquad \bar K_1 = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} -0.10 & 0 \\ 0.09 & -0.13 \\ 0.02 & 0.05 \end{bmatrix}
$$

$$
\bar Q_2 = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} 0 & 0 \\ 0 & -0.02 \\ 0.05 & -0.08 \end{bmatrix}\qquad \bar K_2 = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} -0.24 & 0.09 \\ 0.01 & -0.08 \\ -0.12 & -0.12 \end{bmatrix}
$$

---

### Step 5 — Split into h heads (backward)

#### Why

Undo the split: the conversations' corrections are placed side by side again. The notes' corrections come from step 9, since notes are neither scored nor stamped.

#### Operation

$$
\bar Q = \big[\; \bar Q_1 \;\big|\; \cdots \;\big|\; \bar Q_h \;\big], \qquad \text{likewise } \bar K,\; \bar V
$$

#### Terms

- $\bar Q,\; \bar K,\; \bar V$ — the corrections for the full questions, badges and notes; to steps 2, 3 and 4

#### Example

$$
\bar Q = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} 0 & 0 & 0 & 0 \\ -0.01 & 0.01 & 0 & -0.02 \\ -0.09 & -0.12 & 0.05 & -0.08 \end{bmatrix}
$$

$$
\bar K = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} -0.10 & 0 & -0.24 & 0.09 \\ 0.09 & -0.13 & 0.01 & -0.08 \\ 0.02 & 0.05 & -0.12 & -0.12 \end{bmatrix}
$$

$$
\bar V = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} -0.39 & 0.11 & 0.13 & -0.08 \\ 0.35 & 0.66 & 0.08 & 0.12 \\ 0.09 & 0.17 & 0.52 & 0.22 \end{bmatrix}
$$

---

### Step 4 — Values (backward)

> **Learned weights corrected:** $W_V$

#### Why

The note-habit $W_V$ is corrected by each person's brief, times how their note should have changed. That change came from the people who read the note (step 9), so a note nobody read gets no correction. The brief gets a correction, passed back to step 1.

#### Operation

$$
\bar W_V = \hat X^{\top}\,\bar V \qquad (d\times T)\,(T\times d) = (d\times d), \qquad \bar{\hat X}_V = \bar V\, W_V^{\top} \qquad (T\times d)
$$

#### Terms

- $\bar W_V$ — the correction for the note-habit; kept
- $\bar{\hat X}_V$ — the brief's correction coming through the notes; to step 1

#### Example

$$
\bar W_V = \begin{bmatrix} -0.13 & 0.60 & -0.31 & -0.18 \\ -0.65 & -0.38 & 0.57 & 0.01 \\ 0.82 & 0.72 & 0.48 & 0.42 \\ -0.04 & -0.94 & -0.73 & -0.25 \end{bmatrix}
$$

$$
\bar{\hat X}_V = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} -0.20 & 0.06 & 0.06 & -0.04 \\ 0.17 & 0.33 & 0.04 & 0.06 \\ 0.04 & 0.08 & 0.26 & 0.11 \end{bmatrix}
$$

---

### Step 3 — Keys (backward)

> **Learned weights corrected:** $W_K$

#### Why

The badge-habit $W_K$ is corrected by each person's brief, times how their badge should have changed. That change came from the askers who scored it (step 7). The brief gets a second correction, passed back to step 1.

#### Operation

$$
\bar W_K = \hat X^{\top}\,\bar K \qquad (d\times T)\,(T\times d) = (d\times d), \qquad \bar{\hat X}_K = \bar K\, W_K^{\top} \qquad (T\times d)
$$

#### Terms

- $\bar W_K$ — the correction for the badge-habit; kept
- $\bar{\hat X}_K$ — the brief's correction coming through the badges; to step 1

#### Example

$$
\bar W_K = \begin{bmatrix} -0.03 & -0.18 & -0.10 & 0.13 \\ -0.18 & 0.17 & -0.37 & 0.05 \\ 0.21 & -0.07 & 0.13 & -0.30 \\ -0.01 & 0.08 & 0.35 & 0.11 \end{bmatrix}
$$

$$
\bar{\hat X}_K = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} -0.12 & -0.22 & -0.17 & -0.05 \\ 0.01 & 0.16 & 0.05 & 0.11 \\ -0.11 & -0.02 & 0 & -0.02 \end{bmatrix}
$$

---

### Step 2 — Queries (backward)

> **Learned weights corrected:** $W_Q$

#### Why

The question-habit $W_Q$ is corrected by each person's brief, times how their question should have changed (step 7). The first seat's question has no correction, so its brief adds nothing here. The brief gets a third correction, passed back to step 1.

#### Operation

$$
\bar W_Q = \hat X^{\top}\,\bar Q \qquad (d\times T)\,(T\times d) = (d\times d), \qquad \bar{\hat X}_Q = \bar Q\, W_Q^{\top} \qquad (T\times d)
$$

#### Terms

- $\bar W_Q$ — the correction for the question-habit; kept
- $\bar{\hat X}_Q$ — the brief's correction coming through the questions; to step 1

#### Example

$$
\bar W_Q = \begin{bmatrix} 0.08 & 0.14 & -0.04 & 0.07 \\ -0.08 & -0.14 & 0.04 & -0.07 \\ -0.09 & -0.11 & 0.05 & -0.10 \\ 0.09 & 0.11 & -0.05 & 0.10 \end{bmatrix}
$$

$$
\bar{\hat X}_Q = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} 0 & 0 & 0 & 0 \\ -0.01 & 0.01 & 0.01 & 0 \\ 0.07 & -0.05 & -0.09 & 0 \end{bmatrix}
$$

---

### Step 1 — Normalise (backward)

> **Learned weights corrected:** $\gamma$

#### Why

The brief $\hat X$ was read three times (questions, badges, notes), so its three corrections are added. The sum goes back through the normalisation as in step 20. Then the skip copy from step 12 is added. The result is the correction for the notebooks that entered the round.

#### Operation

$$
\bar{\hat X} = \bar{\hat X}_Q + \bar{\hat X}_K + \bar{\hat X}_V, \qquad \bar X = \mathrm{RMSNorm}^{\text{back}}\big(\bar{\hat X}\big) + \bar X_{\text{skip}}
$$

#### Terms

- $\bar X$ — the correction for the notebooks that entered the round; to step 0.4
- $\bar\gamma$ — the correction for step 1's gains, computed as in step 20; kept

#### Example

$\bar\gamma = (-0.14, -0.64, 0.37, -0.17)$.

$$
\bar{\hat X} = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} -0.32 & -0.16 & -0.10 & -0.09 \\ 0.17 & 0.50 & 0.10 & 0.17 \\ -0.01 & 0.02 & 0.17 & 0.09 \end{bmatrix}
$$

$$
\bar X = \mathrm{RMSNorm}^{\text{back}}\big(\bar{\hat X}\big) + \bar X_{\text{skip}} = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} -0.42 & -0.08 & -0.44 & -0.15 \\ 0.45 & 0.08 & 0 & 0.34 \\ 0.40 & 0.66 & 0.27 & 0.42 \end{bmatrix}
$$

---

## Part 3 — Before the block, backwards (steps 0.4 to 0.1)

### Step 0.4 — Block input (backward)

#### Why

For round 1, the notebooks that entered were the starting pages. With $L$ rounds, this is where the correction arrives after passing back through all of them. The skip copies of steps 18 and 12 in every round are why it still arrives at full strength.

#### Operation

$$
\bar X^{(0)} = \bar X \;\text{ of round } 1
$$

#### Terms

- $\bar X^{(0)}$ — the correction for the starting notebooks; to step 0.3

#### Example

The toy has one round, so $\bar X^{(0)}$ is $\bar X$ from step 1.

---

### Step 0.3 — Embedding lookup (backward)

> **Learned weights corrected:** $W_E \;\text{(its first use)}$

#### Why

The lookup copied each guest's page into their seat's notebook. Backwards, copying becomes adding: each seat's correction is added to the page it came from. Guests who were not seated get nothing from this path; a guest seated twice gets both corrections, added. Then $W_E$'s two corrections are added together: this one, and the one from the output head (step 21).

#### Operation

$$
\big(\bar W_E^{\,\text{lookup}}\big)_{j,:} = \sum_{i \,:\, t_i = j} \bar X^{(0)}_{i,:}, \qquad \bar W_E = \bar W_E^{\,\text{head}} + \bar W_E^{\,\text{lookup}} \in \mathbb{R}^{n_{\mathrm{vocab}}\times d}
$$

#### Terms

- $\sum_{i : t_i = j}$ — a sum over the seats holding guest $j$
- $\bar W_E$ — the full correction for the embedding table, from both of its uses; kept

#### Example

“dog”, “ran” and $\langle\mathrm{eot}\rangle$ were not seated, so they get nothing from the lookup. $\langle\mathrm{eot}\rangle$ still gets $(0.25, -0.41, -0.13, 0.41)$ from the output head, because it was the answer after “sat”:

$$
\bar W_E^{\,\text{lookup}} = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \\ \text{dog} \\ \text{ran} \\ \langle\text{eot}\rangle \end{matrix}\;\begin{bmatrix} -0.42 & -0.08 & -0.44 & -0.15 \\ 0.45 & 0.08 & 0 & 0.34 \\ 0.40 & 0.66 & 0.27 & 0.42 \\ 0 & 0 & 0 & 0 \\ 0 & 0 & 0 & 0 \\ 0 & 0 & 0 & 0 \end{bmatrix}
$$

$$
\bar W_E = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \\ \text{dog} \\ \text{ran} \\ \langle\text{eot}\rangle \end{matrix}\;\begin{bmatrix} -0.15 & 0.41 & -0.64 & -0.11 \\ 0.53 & -0.64 & 0.48 & -0.09 \\ -0.23 & 1.27 & 0.12 & 0.42 \\ 0.03 & 0.03 & -0.01 & 0 \\ 0 & 0 & 0 & 0 \\ 0.25 & -0.41 & -0.13 & 0.41 \end{bmatrix}
$$

---

### Steps 0.2 and 0.1 — Tokeniser and input text (backward)

#### Why

Nothing to correct. Guest numbers are integers and cannot be nudged, and the guest list was fixed before training. The debrief ends at the embedding table.

#### Operation

$$
\text{no correction}
$$

---

## Part 4 — The update

### Update: every habit changes a little

> **Learned weights corrected:** $\text{all of them}$

#### Why

The debrief is over; every learned matrix and gain has its correction. Each one moves a small step against its correction, all at the same moment. Then the next sentence gets a fresh forward pass and a fresh debrief. The `minigpt` 20-million-parameter run does this 12,000 times. Real training uses AdamW (§10), which scales each weight's step using a running average of its past corrections, but it starts from exactly these corrections.

#### Operation

$$
W \;\leftarrow\; W - \eta\, \bar W \qquad \text{for every learned matrix and every gain}
$$

#### Terms

- $\eta$ — the learning rate: the size of the step. Chosen, not learned
- $\leftarrow$ — “is replaced by”

#### If removed

Nothing would ever change: the model would make the same guesses forever. With a step that is too large, the habits overshoot and the guesses get worse instead of better.

#### Example

One step with $\eta = 0.5$ (large; it suits only this toy). The loss falls from $4.14$ to $1.02$. Seat “the” now gives “cat” $0.42$ (was $0.008$), and seat “sat” gives $\langle\mathrm{eot}\rangle$ $0.44$ (was $0.029$). Seat “cat” still prefers “cat” ($0.30$) to “sat” ($0.25$): one step is not enough. The step size matters: $\eta = 0.1$ gives $2.43$, $\eta = 1$ gives $1.71$, and $\eta = 2$ gives $3.54$, all lower than $4.14$ but none as low as $\eta = 0.5$.

$$
P_{\text{after}} = \begin{array}{c} \begin{matrix} \text{the} & \text{cat} & \text{sat} & \text{dog} & \text{ran} & \langle\text{eot}\rangle \end{matrix} \\ \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} 0.35 & 0.42 & 0.12 & 0.03 & 0.01 & 0.06 \\ 0.29 & 0.30 & 0.25 & 0.01 & 0.01 & 0.14 \\ 0.09 & 0.08 & 0.36 & 0.01 & 0.02 & 0.44 \end{bmatrix} \end{array}
$$

---

# 2. The block

*Job in the spine: derive the two operations every block performs, and from them the
parameter and floating-point-operation (FLOP) accounting that the rest of the book spends.*

§1 placed the block as a stack of two sub-blocks that read a normalised copy of the
residual stream and add their outputs back. This section opens it. The descent runs:
what the two operations are for (2.1); attention derived from the problem it solves
(2.2); the mask that makes training on whole sequences honest (2.3); the feed-forward
sub-block (2.4); normalisation and where it goes (2.5); the parameter and FLOP count as
closed-form functions of the configuration (2.6); and finally three real tokens through
one real head, every intermediate value shown (2.7). The code shown in each subsection is
the code in `model.py`, not a simplification of it.

## 2.1 What the two operations are for

The residual stream holds one vector per position. Two kinds of computation are needed
to turn "one vector per token" into "a prediction of the next token": positions have to
be able to look at each other, because what comes after *the cat sat on the* depends on
everything before it, and each position needs enough non-linear processing to compute
something useful from what it has gathered. The block separates these cleanly.

The **attention sub-block** is the only place positions interact. Every position
produces a summary of what it is looking for, every position produces a summary of what
it contains, and each position takes a weighted average of the contents of the others,
weighted by how well their summaries match its request. Nothing about the operation is
specific to language: it is a differentiable, learned, content-addressed lookup across
the sequence.

The **feed-forward sub-block** is the only place with substantial non-linear capacity.
It applies the same small two-layer network to every position separately. It holds
two-thirds to three-quarters of the block's parameters (two-thirds at the common
hidden width $\tfrac{8}{3}d$, three-quarters at `minigpt`'s $4d$), and in a trained model most of what the
model knows lives here — M9 has the evidence; here it is enough that the two sub-blocks
are dividing labour, one moving information between positions and the other transforming
it in place.

Both sub-blocks are wrapped identically: the stream is normalised (by RMSNorm, the
normalisation defined in 2.5), the sub-block computes
an update from the normalised copy, and the update is added to the *unnormalised* stream.
The stream itself is never overwritten.

```mermaid
flowchart LR
    X0["stream x"] --> N1["RMSNorm"] --> A["attention<br/>mix across positions"]
    X0 --> P1(("+"))
    A --> P1
    P1 --> X1["stream x'"]
    X1 --> N2["RMSNorm"] --> F["feed-forward<br/>transform in place"]
    X1 --> P2(("+"))
    F --> P2
    P2 --> X2["stream x''"]
```

The whole block, in `model.py`, is the following. The two branches of the conditional are
the two normalisation placements discussed in 2.5; the default branch is the one to read
first.

```python
class Block(nn.Module):
    """Attention sub-block then feed-forward sub-block, each reading a
    normalised copy of the residual stream and adding its output back."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = Attention(cfg)
        self.norm2 = RMSNorm(cfg.d_model)
        self.ffn = FeedForward(cfg)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, cache=None) -> torch.Tensor:
        if self.cfg.norm_placement == "pre":
            x = x + self.attn(self.norm1(x), cos, sin, cache)   # read a normalised copy, write back
            x = x + self.ffn(self.norm2(x))
        else:                                                   # 2017 placement: normalise the sum itself
            x = self.norm1(x + self.attn(x, cos, sin, cache))
            x = self.norm2(x + self.ffn(x))
        return x
```

Descending now to 1,000 feet: the notation used through the rest of the chapter. The
sequence has $T$ positions. The residual stream is a matrix $X$ of shape $T \times d$,
where $d$ is the **model width** (`d_model` in the code; a few hundred in a toy model,
several thousand in a frontier one, 4096 for an 8-billion-parameter model). Row $t$ of
$X$, written $x_t$, is the vector at position $t$. The vocabulary has $V$ entries. The
stack has $L$ blocks (**layers**). All four are fixed before training and together are
the **configuration**.

## 2.2 Attention, derived from the problem

**The problem.** Position $t$ needs a vector that summarises the earlier positions — and
itself — in a way that depends on what position $t$ is looking for. The predicted token
after *the cat sat on the* should depend on *cat* and *sat* more than on *the*, and which
earlier positions matter depends on the current one.

**The obvious approach.** Give position $t$ the plain average of all earlier vectors. It
is cheap and differentiable, and it fails mechanically because every earlier position
contributes equally: nothing in a plain average can express "the noun two tokens ago
matters and the article does not," and no amount of training changes that, because there
is nothing to train.

**The real method, in plain words.** Three ideas, and nothing else:

1. Each position produces three small vectors from its own stream vector: a *question*
   (what it is looking for), an *advertisement* (what it holds, phrased so questions can
   be matched against it), and a *payload* (what it hands over if selected). Each is the
   stream vector multiplied by a learned matrix.
2. A position gathers information by matching its question against every position's
   advertisement. The match is a dot product — large when the two point the same way. The
   matches are turned into weights that sum to one, and the position's output is the
   weighted average of the payloads. It is a learned, soft lookup across the sequence.
3. This is done several times in parallel with small vectors, so that one position can
   look for several things at once, and the results are concatenated.

Before any symbol, here are ideas 1 and 2 with real numbers.

**Ten feet: three tokens, one lookup.** Three positions — *the*, *cat*, *sat* — with
stream vectors of width 4, and one lookup of width 4. The stream $X$ (one row per
position) and the three learned matrices, chosen small and round so that everything can
be checked by hand:

| $X$ | | | | |
|---|---|---|---|---|
| 0: the | 1 | 0 | 1 | 0 |
| 1: cat | 0 | 1 | 0 | 1 |
| 2: sat | 1 | 1 | 0 | 0 |

| question matrix $W_Q$ | | | | | advertisement matrix $W_K$ | | | | | payload matrix $W_V$ | | | |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| | .5 | 0 | 0 | .5 | | .5 | .5 | 0 | 0 | | 1 | 0 | 0 | 0 |
| | 0 | .5 | 0 | −.5 | | 0 | .5 | .5 | 0 | | 0 | 1 | 0 | 0 |
| | .5 | 0 | .5 | 0 | | 0 | 0 | .5 | .5 | | 0 | 0 | 1 | 0 |
| | 0 | .5 | .5 | 0 | | .5 | 0 | 0 | −.5 | | 0 | 0 | 0 | 1 |

*Idea 1.* Each position's three vectors are its row of $X$ times each matrix. Row 0 of
$X$ is $(1, 0, 1, 0)$, so its question is rows 0 and 2 of $W_Q$ added together:
$(.5, 0, 0, .5) + (.5, 0, .5, 0) = (1, 0, .5, .5)$. Doing this for all three positions
and all three matrices ($W_V$ is the identity, so payloads equal the stream rows):

| questions $Q$ | | | | | advertisements $K$ | | | | | payloads $V$ | | | |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| the | 1 | 0 | .5 | .5 | | .5 | .5 | .5 | .5 | | 1 | 0 | 1 | 0 |
| cat | 0 | 1 | .5 | −.5 | | .5 | .5 | .5 | −.5 | | 0 | 1 | 0 | 1 |
| sat | .5 | .5 | 0 | 0 | | .5 | 1 | .5 | 0 | | 1 | 1 | 0 | 0 |

*Idea 2, the match.* Every question against every advertisement, as a dot product. The
entry in row *sat*, column *cat* is $(.5, .5, 0, 0) \cdot (.5, .5, .5, -.5) = .25 + .25 =
0.5$. Then every entry is divided by 2 (why 2 is explained below):

| match, divided by 2 | vs the | vs cat | vs sat |
|---|---|---|---|
| the asks | .500 | .250 | .375 |
| cat asks | .250 | .500 | .625 |
| sat asks | .250 | .250 | .375 |

*Idea 2, the weights.* Each row is turned into weights summing to one by exponentiating
and normalising — the softmax. Row *the*: $e^{.5} = 1.649$, $e^{.25} = 1.284$,
$e^{.375} = 1.455$, sum $4.388$, weights $(.376, .293, .332)$.

| weights | on the | on cat | on sat |
|---|---|---|---|
| the | .376 | .293 | .332 |
| cat | .267 | .343 | .389 |
| sat | .319 | .319 | .362 |

*Idea 2, the output.* Each position's output is its weights times the payloads. Row
*sat*: $.319\,(1,0,1,0) + .319\,(0,1,0,1) + .362\,(1,1,0,0) = (.681, .681, .319, .319)$.

| output | | | | |
|---|---|---|---|---|
| the | .707 | .624 | .376 | .293 |
| cat | .657 | .733 | .267 | .343 |
| sat | .681 | .681 | .319 | .319 |

Position *sat* now holds a mixture of all three positions' payloads, weighted by how
well their advertisements matched its question. One thing in the table is wrong for a
model that has to *predict* the next token: row *cat* put its largest weight, .389, on
*sat* — the token that comes *after* it. §2.3 forbids exactly that; the rest of this
section names what was just computed.

**The same computation, in symbols.** The question is the **query** $q_t = x_t W_Q$; the
advertisement is the **key** $k_s = x_s W_K$, in the same space as the queries so the two
can be compared; the payload is the **value** $v_s = x_s W_V$. Each of $W_Q, W_K, W_V$ has
shape $d \times d_h$, where $d_h$ is the **head dimension** — the width of the space the
lookup happens in; 4 above, 64 or 128 in practice. The match is the dot product
$q_t \cdot k_s$, the weights are its softmax over $s$, the output is the weighted sum of
values:

$$
\text{score}_{t,s} = \frac{q_t \cdot k_s}{\sqrt{d_h}}, \qquad
w_{t,s} = \frac{\exp(\text{score}_{t,s})}{\sum_{s'} \exp(\text{score}_{t,s'})}, \qquad
o_t = \sum_{s} w_{t,s}\, v_s .
$$

Stacking the positions into matrices $Q = XW_Q$, $K = XW_K$, $V = XW_V$, each
$T \times d_h$, the three tables above are one line:

$$
\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d_h}}\right) V ,
$$

with the softmax applied row by row — row $t$ of $QK^\top$ is question $t$ against every
advertisement, and becomes a distribution over positions. The name **self-attention**
distinguishes this from M1's encoder–decoder attention: queries, keys and values all come
from the same sequence.

**Why divide by $\sqrt{d_h}$.** In the example the divisor was $\sqrt{4} = 2$. If the
components of $q$ and $k$ have unit variance and are independent, their dot product has
variance $d_h$; with $d_h = 128$ the raw scores have a spread of about 11, and a softmax
over scores that spread is nearly one-hot — one position gets almost all the weight and
the gradient through the others vanishes. Dividing by $\sqrt{d_h}$ restores unit
variance, so attention starts diffuse and sharpens only as training gives it reason to.
It is a training device, not a modelling one.

**Idea 3: several heads.** One question per position can look for one thing. Language
needs several simultaneous lookups — the subject of this verb, the previous mention of
this entity, the token just before — and a single softmax cannot spread its weight over
unrelated targets without diluting each. So the lookup is run $h$ times in parallel,
each copy with its own $W_Q, W_K, W_V$ of width $d_h$, and the outputs are concatenated.
Each copy is an **attention head**; $h$ is the number of heads; the model width is split
among them, $d = h \cdot d_h$, so the concatenation has width $d$ again; and a final
matrix $W_O$ of shape $d \times d$ mixes the heads' outputs before the result is added
to the stream:

$$
\text{MultiHead}(X) = \big[\,\text{head}_1 \;\|\; \cdots \;\|\; \text{head}_h\,\big]\, W_O,
\qquad \text{head}_i = \text{Attention}(XW_Q^{(i)},\, XW_K^{(i)},\, XW_V^{(i)}) .
$$

The example above was one head with $d = d_h = 4$ and $W_O$ the identity. In the code the
per-head matrices are stored side by side as $W_Q$, $W_K$, $W_V$ of shape $d \times d$
each: one matrix multiply produces every head's queries at once, and a reshape separates
them. This form — every head with its own key and value matrices — is **multi-head
attention** (MHA), the baseline that §7's variants modify.

```mermaid
flowchart LR
    X["X (T × d)"] --> WQ["× W_Q"] --> Q["Q (h heads × T × d_h)"]
    X --> WK["× W_K"] --> K["K"]
    X --> WV["× W_V"] --> V["V"]
    Q --> S["Q Kᵀ / √d_h<br/>(h × T × T)"]
    K --> S
    S --> M["causal mask"] --> SM["softmax per row"]
    SM --> O["weights × V<br/>(h × T × d_h)"]
    V --> O
    O --> C["concatenate heads<br/>(T × d)"] --> WO["× W_O"] --> OUT["update (T × d)"]
```

The code is the diagram, line for line. Three lines are marked for later sections and can
be read past on first pass: the rotary call (§5), the cache call (§7), and the
`repeat_interleave` that implements grouped-query attention (§7). With `n_kv_heads ==
n_heads` and no cache, the remaining lines are the tables above.

```python
class Attention(nn.Module):
    """Multi-head causal self-attention with an optional key/value cache.
    n_kv_heads == n_heads is ordinary multi-head attention; smaller is
    grouped-query attention, where several query heads share one k/v head."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        h, g, dh = cfg.n_heads, cfg.n_kv_heads, cfg.d_head
        self.wq = nn.Linear(cfg.d_model, h * dh, bias=False)
        self.wk = nn.Linear(cfg.d_model, g * dh, bias=False)
        self.wv = nn.Linear(cfg.d_model, g * dh, bias=False)
        self.wo = nn.Linear(h * dh, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, cache=None) -> torch.Tensor:
        B, T, _ = x.shape
        h, g, dh = self.cfg.n_heads, self.cfg.n_kv_heads, self.cfg.d_head

        q = self.wq(x).view(B, T, h, dh).transpose(1, 2)   # (B, h, T, dh)
        k = self.wk(x).view(B, T, g, dh).transpose(1, 2)   # (B, g, T, dh)
        v = self.wv(x).view(B, T, g, dh).transpose(1, 2)   # (B, g, T, dh)

        if self.cfg.use_rope:                                # position enters here, and only here
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)

        if cache is not None:                                # §7: append, then attend over everything so far
            k, v = cache.update(k, v)                        # (B, g, S, dh) with S = past + T

        if g != h:                                           # §7: each kv head serves h // g query heads
            k = k.repeat_interleave(h // g, dim=1)
            v = v.repeat_interleave(h // g, dim=1)

        S = k.shape[2]
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(dh)  # (B, h, T, S)
        if self.cfg.causal:                                  # §2.3: query t may see keys 0..(S-T)+t
            allowed = torch.ones(T, S, dtype=torch.bool, device=x.device).tril(diagonal=S - T)
            scores = scores.masked_fill(~allowed, float("-inf"))
        weights = scores.softmax(dim=-1)                     # (B, h, T, S)
        out = weights @ v                                    # (B, h, T, dh)
        out = out.transpose(1, 2).reshape(B, T, h * dh)      # concatenate heads
        return self.wo(out)
```

The leading dimension $B$ is the **batch**: several independent sequences processed at
once, which changes nothing about the mathematics and everything about hardware
utilisation. `nn.Linear(d, h*dh, bias=False)` is a plain matrix, stored as its transpose;
`bias=False` everywhere is a modern default discussed in 2.6. The scores matrix has shape
$(B, h, T, S)$ — every query against every key, for every head — and it is the one tensor
in the block whose size grows with the square of the sequence length. That quadratic is
the cost M1 named and §7 and §8 are about.

## 2.3 The causal mask

**The problem.** Training runs the whole document through the stack at once and scores
the prediction at every position in the same pass. With attention as written, position
$t$'s query can attend to position $t+1$ — and position $t+1$ is the answer position $t$
is being asked to predict. A model trained this way learns to copy the next token from the
stream rather than to predict it, achieves near-zero loss, and generates nothing useful,
because at generation time position $t+1$ does not exist yet.

**The obvious approach** is to train one position at a time, feeding only the prefix. It
is correct and it discards the parallelism that is the point of the architecture: a
document of $T$ tokens would cost $T$ passes instead of one.

**The real method** keeps the single pass and forbids the leak inside the attention
computation. Before the softmax, every score with $s > t$ — a key at a later position
than the query — is replaced with $-\infty$, so its exponential is zero and it receives
no weight. The set of allowed $(t, s)$ pairs is the lower triangle including the diagonal,
which is what `tril` builds. This is the **causal mask**, and *causal* here means
"depends only on the past." With the mask, the pass over a whole document produces
exactly the same prediction at every position as $T$ separate prefix passes would, and
the model trained with it is the model that will run at generation time. Attention with
the mask is **causal attention** or **masked attention**; decoder-only transformers use it
in every layer.

Two details in the code. The `diagonal=S - T` argument handles the cached case of §7,
where the $T$ queries are the newest positions but the $S$ keys include everything
cached before them; with no cache, $S = T$ and the diagonal is the main one. And the
mask is applied to the scores, not the weights: masking after softmax would leave the
rows no longer summing to one.

Removing the mask is the first of exercise 6's three breakages. The chapter has now said
what the mask prevents; the exercise asks what the loss curve does when it is absent and
why it does exactly that.

## 2.4 The feed-forward sub-block

**The problem.** Attention moves information between positions but is nearly linear in
the values it moves: the output at $t$ is a convex combination of the $v_s$, and the only
non-linearity is in choosing the weights. Something has to compute non-linear functions
of what a position has gathered — "this token is a verb and the subject was plural,
therefore…" — and attention cannot.

**The mechanism.** A two-layer network applied to every position independently, with the
same weights at every position. Its hidden layer is wider than the stream — the
**feed-forward width** $d_{\text{ff}}$, historically $4d$ — so the sub-block projects up,
applies a non-linearity, and projects back down. The original form is

$$
\text{FFN}(x) = \sigma(xW_1 + b_1)\,W_2 + b_2, \qquad W_1: d \times d_{\text{ff}},\; W_2: d_{\text{ff}} \times d,
$$

with $\sigma$ a pointwise non-linearity — the rectified linear unit (ReLU) in 2017, the
Gaussian error linear unit (GELU) in the GPT-2 generation (GPT: generative pre-trained
transformer, the family name OpenAI gave its models). The sub-block is also called
the **MLP** (multilayer perceptron) sub-block; the two names are used interchangeably.

**The modern form** replaces the single up-projection with two, one of which gates the
other:

$$
\text{FFN}(x) = \big(\,\text{silu}(xW_{\text{gate}}) \odot xW_{\text{up}}\,\big)\, W_{\text{down}},
$$

where $\odot$ is elementwise multiplication and $\text{silu}(z) = z \cdot
\text{sigmoid}(z)$ is the sigmoid-weighted linear unit. This is the **SwiGLU** form
(Swish-gated linear unit; "Swish" is another name for silu), and it is the default in
the Llama, Mistral, Gemma and DeepSeek families. It has three matrices instead of two, so
for the same parameter budget $d_{\text{ff}}$ is set to about $\tfrac{8}{3}d$ rather than
$4d$. The gain over the ungated form is a few percent in loss at matched compute
`[ESTIMATE]`, consistently, which at frontier budgets is worth a great deal and at
`minigpt`'s scale is barely measurable. `minigpt` uses it because the accounting should
match what is actually deployed.

```python
class FeedForward(nn.Module):
    """Gated feed-forward (SwiGLU): down(silu(gate(x)) * up(x)).
    Three matrices, so parameter count is 3 * d_model * d_ff."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.w_gate = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_up = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_down = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))
```

The sub-block has no notion of position or of other tokens: `x` here has shape
$(B, T, d)$ and every one of the $B \cdot T$ rows is processed by the same three matrices
in complete isolation. That is why it parallelises perfectly and why, in §9, it is the
sub-block that sparsity is applied to.

## 2.5 Normalisation and where it goes

**The problem.** Each block adds to the stream. After $L$ blocks the stream is the sum of
$2L$ updates plus the embedding, and nothing constrains its scale. Sub-blocks deep in the
stack would see inputs whose magnitude depends on depth and on training progress, and the
gradients flowing back would scale accordingly; in practice a stack of more than a few
blocks without normalisation does not train.

**The mechanism.** Rescale the vector each sub-block reads. **Layer normalisation** (2017
form) subtracts the vector's mean, divides by its standard deviation, and applies a
learned per-dimension gain and bias. **RMSNorm** — root-mean-square normalisation — drops
the mean subtraction and the bias: it divides the vector by its root-mean-square
magnitude and multiplies by a learned gain,

$$
\text{RMSNorm}(x) = \frac{x}{\sqrt{\tfrac{1}{d}\sum_{j=1}^{d} x_j^2 + \epsilon}} \odot \gamma ,
$$

with $\gamma$ the gain vector of length $d$ and $\epsilon$ a small constant against
division by zero. It is cheaper, has half the parameters, and trains as well; it is the
default in every open-weight family since Llama. The `float()` casts in the code keep the
sum of squares in 32-bit precision even when the model runs in 16-bit, because the sum
of a few thousand squared values overflows 16-bit arithmetic easily.

```python
class RMSNorm(nn.Module):
    """Root-mean-square normalisation: rescale each vector to unit RMS, then
    multiply by a learned per-dimension gain.  No mean subtraction, no bias."""

    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        inv_rms = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * inv_rms).type_as(x) * self.weight
```

**Placement.** The 2017 transformer normalised *after* the addition:
$x \leftarrow \text{Norm}(x + \text{SubBlock}(x))$. This is **post-norm** (post-LN, LN for layer normalisation). It
puts a normalisation directly on the stream, so the stream is rescaled at every block and
the direct additive path from embedding to output is broken $2L$ times. The alternative,
**pre-norm** (pre-LN), normalises only what the sub-block reads:
$x \leftarrow x + \text{SubBlock}(\text{Norm}(x))$. The stream itself is never rescaled;
a gradient at the output reaches the embedding through pure addition, with each
sub-block's contribution entering as a perturbation. Pre-norm trains stably at depths
where post-norm diverges without a carefully tuned warmup, and it is the default in every
model the reader will meet. The `Block` code above carries both branches so that exercise
6's third breakage — post-norm at depth 24, no warmup — is a one-line switch, and §10
says what the warmup that post-norm depends on actually does.

The one drawback of pre-norm, that the stream's magnitude grows with depth and later
blocks' relative contributions shrink, is real and is the reason `MiniGPT.__init__`
scales the initialisation of every sub-block's output matrix by $1/\sqrt{2L}$: with
$2L$ additive updates, that scaling keeps the sum at unit scale at initialisation. It is
also why §3 can describe the stream as a communication channel at all — the channel
exists because pre-norm leaves it intact.

## 2.6 Accounting: parameters and FLOPs from the configuration

Everything above is now specified precisely enough to count. Two counts matter for the
rest of the book: how many learned numbers — **parameters** — the model holds, and how
many **floating-point operations** (FLOPs) it performs per token. A FLOP is one addition
or multiplication; the convention throughout is that a multiply-add counts as two.

**Parameters.** Reading the sub-blocks off with their shapes, for a model with tied
embeddings, no biases, RMSNorm, and $g$ key/value heads (with $g = h$ for multi-head
attention — §7 introduces $g < h$):

| Component | Shape | Count | Per |
|---|---|---|---|
| Embedding table | $V \times d$ | $Vd$ | model |
| $W_Q$ | $d \times h d_h = d \times d$ | $d^2$ | layer |
| $W_K$, $W_V$ | $d \times g d_h$ each | $2\,d\,g\,d_h$ | layer |
| $W_O$ | $d \times d$ | $d^2$ | layer |
| $W_{\text{gate}}, W_{\text{up}}, W_{\text{down}}$ | $d \times d_{\text{ff}}$ each way | $3\,d\,d_{\text{ff}}$ | layer |
| Two RMSNorm gains | $d$ each | $2d$ | layer |
| Final RMSNorm gain | $d$ | $d$ | model |
| Output head | tied to embedding | 0 | model |

$$
N = Vd + L\,\big(2d^2 + 2\,d\,g\,d_h + 3\,d\,d_{\text{ff}} + 2d\big) + d .
$$

With $g = h$ the attention term is $4d^2$ and the layer total is dominated by
$4d^2 + 3dd_{\text{ff}}$; at $d_{\text{ff}} = \tfrac{8}{3}d$ that is $12d^2$ per layer,
two-thirds of it in the feed-forward sub-block. At `minigpt`'s $d_{\text{ff}} = 4d$ it is
$16d^2$, three-quarters of it in the feed-forward sub-block. The **non-embedding** count, $N - Vd$, is
the one scaling laws use (M3), because the embedding table contributes to capacity in a
way that does not scale like the rest.

**Tied embeddings** means the output head reuses the embedding table: the same
$V \times d$ matrix maps tokens in and scores tokens out. Untying costs another $Vd$
parameters, which at $V = 128{,}000$ and $d = 4096$ is half a billion; small models tie
and large models increasingly do not, because at large $d$ the table is a small fraction
of the total and the two roles benefit from different geometry.

**No biases.** The 2017 architecture had a bias on every linear layer and on layer
normalisation. Removing them was found to cost nothing measurable, saves a little
memory and a great deal of kernel complexity, and is now universal. GPT-2 has them;
Llama does not; the accounting has to handle both or it cannot be checked against
both.

**FLOPs per token, forward pass.** Every weight matrix is used once per token, and a
matrix multiply of a $d$-vector by a $d \times m$ matrix is $2dm$ FLOPs, so the linear
layers cost $2 \times$ (parameters in matrices) per token. The embedding lookup is a
copy, not a multiply, and costs nothing; the tied output head is a real multiply against
all $V$ rows and costs $2Vd$. Attention adds one term that depends on the sequence: for a
token at position $S$, each head computes $S$ dot products of length $d_h$ for its scores
and an $S$-term weighted sum of $d_h$-vectors for its output, $4Sd_h$ per head, $4Sd$
across the $h$ heads of one layer:

$$
\text{FLOPs}_{\text{fwd}}(S) \;\approx\; 2\,(N - Vd) \;+\; 2Vd \;+\; 4\,L\,S\,d .
$$

The backward pass computes a gradient with respect to the inputs and with respect to the
weights, each one matrix multiply of the same size as the forward, so training costs
about three times the forward: $6N$ per token plus $12LSd$ for attention. The $6N$ is the
number that M3's scaling laws and M12's cost models are built on. The attention term is
for the token at position $S$; averaged over a training sequence of length $S$, where the
mean position is $S/2$, it is $6LSd$ per token, and at $S = 8{,}192$ that adds roughly
8–15% to $6N$ for the 8B–70B dense models in use `[ESTIMATE]` — the reason long-context
training is more expensive than the parameter count alone suggests.

`accounting.py` implements exactly these formulas, generalised with four switches —
biases, gated or ungated feed-forward, RMSNorm or layer normalisation, and a learned
position table — so that it can be checked against a published model that used the 2017
conventions. The core is short:

```python
def params_attention(a: Arch) -> int:
    """W_q, W_k, W_v, W_o for one layer."""
    d, dh, h, g = a.d_model, a.d_head, a.n_heads, a.n_kv_heads
    return (_lin(d, h * dh, a.bias) + _lin(d, g * dh, a.bias)
            + _lin(d, g * dh, a.bias) + _lin(h * dh, d, a.bias))


def params_ffn(a: Arch) -> int:
    """Feed-forward matrices for one layer."""
    d, f = a.d_model, a.d_ff
    if a.ffn == "swiglu":
        return _lin(d, f, a.bias) * 2 + _lin(f, d, a.bias)
    return _lin(d, f, a.bias) + _lin(f, d, a.bias)


def params_block(a: Arch) -> int:
    return params_attention(a) + params_ffn(a) + 2 * _norm(a.d_model, a.norm)


def params_total(a: Arch) -> dict[str, int]:
    """Returns every component and the total.  'non_embedding' is the number
    that scaling laws (M3) and FLOP estimates use."""
    emb = a.vocab * a.d_model
    pos = a.learned_positions * a.d_model
    blocks = a.n_layers * params_block(a)
    final_norm = _norm(a.d_model, a.norm)
    head = 0 if a.tied else a.vocab * a.d_model
    total = emb + pos + blocks + final_norm + head
    return dict(embedding=emb, positions=pos, blocks=blocks, final_norm=final_norm,
                head=head, total=total, non_embedding=total - emb - pos)
```

**Validation.** Two exact checks, both of which are tests in the repository. First,
`minigpt`'s reference configuration — $V = 4096$, $d = 384$, $L = 8$, $h = g = 6$,
$d_{\text{ff}} = 1536$ — against the number of parameters PyTorch actually allocates:

| Component | Formula | Value |
|---|---|---|
| Embedding | $4096 \times 384$ | 1,572,864 |
| Attention, per layer | $4 \times 384^2$ | 589,824 |
| Feed-forward, per layer | $3 \times 384 \times 1536$ | 1,769,472 |
| Norms, per layer | $2 \times 384$ | 768 |
| Per layer | | 2,360,064 |
| 8 layers | | 18,880,512 |
| Final norm | | 384 |
| **Total** | | **20,453,760** |

`sum(p.numel() for p in model.parameters())` returns 20,453,760. Second, GPT-2 small,
published as "124M": $V = 50{,}257$, $d = 768$, $L = 12$, $h = 12$,
$d_{\text{ff}} = 3072$, ungated GELU feed-forward, biases everywhere, layer normalisation
with gain and bias, a learned position table of 1024 rows, tied head. The formula with
those switches gives 124,439,808, and that is the exact count of the released checkpoint.
FLOPs for the same two models, at their full context:

| Model | Non-embedding params | Forward FLOPs/token | of which attention scores | Training FLOPs/token |
|---|---|---|---|---|
| `minigpt` ref, $S = 512$ | 18.9M | 47.2M | 6.3M (13%) | 141.6M |
| GPT-2 small, $S = 1024$ | 85.1M | 285.0M | 37.7M (13%) | 855.0M |

Exercise 1 repeats the parameter validation on two configurations the chapter has not
worked and asks for the error; the point of doing it on GPT-2 here is that a formula which
reproduces a published count to the last digit has no hidden term in it.

## 2.7 Ten feet, continued: the mask and the residual add

```mermaid
graph LR
    the["0: the"] --> the
    cat["1: cat"] --> cat
    cat --> the
    sat["2: sat"] --> sat
    sat --> cat
    sat --> the
```

The diagram is the causal mask as a graph: each position may attend to itself and to
every earlier position, and to nothing later. Applied to §2.2's example, it finishes the
walkthrough. The scaled matches were:

| $QK^\top / 2$ | $s$=the | cat | sat |
|---|---|---|---|
| $t$=the | .500 | .250 | .375 |
| cat | .250 | .500 | .625 |
| sat | .250 | .250 | .375 |

**Mask.** Every entry above the diagonal becomes $-\infty$ before the softmax. Row *cat*
loses its largest score, .625 — the one for *sat*, a token that at training time is the
answer it is being asked to predict and at generation time does not exist yet.

| masked | the | cat | sat |
|---|---|---|---|
| the | .500 | −∞ | −∞ |
| cat | .250 | .500 | −∞ |
| sat | .250 | .250 | .375 |

**Softmax.** Row *the* has one finite entry and gets weight 1 on itself. Row *cat*:
$e^{.25} = 1.284$, $e^{.5} = 1.649$, sum 2.933, weights $(.438, .562)$. Row *sat* is
unchanged from §2.2, $(.319, .319, .362)$, because nothing after it was masked.

| weights | the | cat | sat |
|---|---|---|---|
| the | 1.000 | 0 | 0 |
| cat | .438 | .562 | 0 |
| sat | .319 | .319 | .362 |

**Output.** $O = \text{weights} \times V$:

| $O$ | | | | |
|---|---|---|---|---|
| the | 1.000 | 0 | 1.000 | 0 |
| cat | .438 | .562 | .438 | .562 |
| sat | .681 | .681 | .319 | .319 |

**Residual add.** With $W_O = I$, the block adds $O$ to the *unnormalised* stream. Taking
the stream to equal $X$ for this walkthrough, the new stream is $X + O$:

| $X + O$ | | | | |
|---|---|---|---|---|
| the | 2.000 | 0 | 2.000 | 0 |
| cat | .438 | 1.562 | .438 | 1.562 |
| sat | 1.681 | 1.681 | .319 | .319 |

Position *the* now carries only itself, because there was nothing before it; *sat*
carries a mixture of all three. The feed-forward sub-block would next take each of these
three rows separately, normalise it, project it to width $d_{\text{ff}}$, gate it,
project it back and add the result — the same three matrices for all three rows, no
communication between them. Repeating this for every head in every layer, with a $W_O$
that is not the identity, is the entire model.

The test `tests/test_model.py` runs exactly this example through `Attention` with
`n_heads=1, d_model=4`, the matrices of §2.2 loaded into `wq`, `wk`, `wv` and `wo`, rotary
position and the cache switched off, and asserts the output table to three decimals.

**Consolidation.** Carry forward: the block is attention (mix across positions, the only
place positions interact) plus feed-forward (transform in place, most of the parameters),
each wrapped as *normalise, compute, add*; the parameter count is
$Vd + L(4d^2 + 3dd_{\text{ff}} + 2d) + d$ with the $4d^2$ becoming $2d^2 + 2dgd_h$ under
grouped-query attention; and training costs about $6N$ FLOPs per token plus an attention
term linear in context length. Scaffolding: the $3 \times 3$ walkthrough exists to make
the shapes concrete and can be forgotten once they are; the specific choice of SwiGLU
over GELU, RMSNorm over layer normalisation, and no biases are conventions that the
accounting must track but that do not change the picture.

---

# 3. The residual stream

*Job in the spine: reframe the stack from "layers applied in sequence" to "sub-blocks
reading and writing one shared channel," which is the frame M9 and the rest of this
chapter's cost arguments use.*

§2 built one block and showed that it adds to the stream rather than replacing it. This
section takes that seriously. It stays at 15,000 feet with one descent to the shapes
involved; there is no new code, because the code is the two `x = x + ...` lines in
`Block.forward`.

## 3.1 A channel, not a pipeline

The natural reading of a stack of $L$ blocks is a pipeline: block 1 transforms the
embedding, block 2 transforms block 1's output, and so on, with the final output a
composition of $L$ functions. Under pre-norm that reading is wrong in a way that matters.

Written out, the stream at the output of the stack is

$$
x^{(L)} = x^{(0)} + \sum_{\ell=1}^{L} \Big(\, a_\ell\big(\text{Norm}(x^{(\ell-1)})\big) + f_\ell\big(\text{Norm}(x^{(\ell-1)} + a_\ell(\cdot))\big) \Big),
$$

where $x^{(0)}$ is the embedding, $a_\ell$ is layer $\ell$'s attention sub-block and
$f_\ell$ its feed-forward sub-block. Every term is *added*. The embedding is present,
unmodified, in the final vector; so is every sub-block's output. No sub-block sees a
transformed version of the stream — each sees the sum of everything written before it,
computes something from a normalised copy, and appends. The stream is a shared vector
that $2L$ sub-blocks have each written into, and the output head reads the total.

That is the **residual stream** view: the per-position vector of width $d$ is a
communication channel; each sub-block *reads* from it through its input matrices and
*writes* to it through its output matrix; and the channel's width $d$ is its bandwidth,
shared by every sub-block that wants to leave something in it for a later one to read.

```mermaid
flowchart TB
    E["embedding x⁰"] --> S["residual stream (width d)"]
    S -- "read: W_Q, W_K, W_V" --> A1["attention, layer 1"]
    A1 -- "write: W_O" --> S
    S -- "read: W_gate, W_up" --> F1["feed-forward, layer 1"]
    F1 -- "write: W_down" --> S
    S -- "read" --> A2["attention, layer 2"]
    A2 -- "write" --> S
    S -- "read" --> FL["… feed-forward, layer L"]
    FL -- "write" --> S
    S -- "read: output head" --> OUT["logits"]
```

## 3.2 What reads and what writes

Descending to the shapes. An attention head's read is $W_Q^{(i)}, W_K^{(i)}, W_V^{(i)}$,
each $d \times d_h$: the head projects the $d$-dimensional stream into a $d_h$-dimensional
subspace and can see nothing outside that subspace. Its write is its $d_h$ columns of
$W_O$, a $d_h \times d$ matrix: it can add a vector of width $d$, but only one that lies
in the $d_h$-dimensional span of those rows. A head therefore reads a low-rank slice of
the channel and writes a low-rank slice back, and with $d_h = 64$ or $128$ in a channel of
width $4096$, each head touches at most 2–3% of the available directions on either side.
Two heads in different layers can communicate only if the second's read subspace overlaps
the first's write subspace; this is what it means for a later head to "use" an earlier
one, and it is a geometric fact about weight matrices, not a metaphor.

There is one further split that the residual view makes visible. The query and key
matrices of a head, $W_Q W_K^\top$, together determine *where* it attends — which earlier
positions get weight — and depend on the stream at both the query and the key position.
The value and output matrices, $W_V W_O$, together determine *what* it moves once the
weights are fixed, and depend only on the stream at the source position. The two products
are independent objects: a head's routing can be understood without its payload and vice
versa. The interpretability literature calls them the **QK circuit** and the **OV
circuit**; M9 uses the names, and this chapter only needs the fact that attention factors
this way.

The feed-forward sub-block reads through $W_{\text{gate}}$ and $W_{\text{up}}$ — $d_{\text{ff}}$
directions each, more than the channel's width, so it can see everything — and writes
through $W_{\text{down}}$, again potentially into every direction. It is the sub-block
with full read and write access, and the one with most of the parameters, and those two
facts are related: it is where the bulk of what the model has memorised is stored and
retrieved, keyed by what it reads.

## 3.3 Depth is not sequential computation

Three consequences follow, and each is used later.

**The direct path.** The embedding reaches the output head through pure addition,
unmodified. A trained model's output is the embedding of the last token plus $2L$
corrections; the corrections dominate, but the "zero-layer" model — embedding straight
into head — is present inside every deeper one and accounts for the bigram statistics a
model knows before any attention fires.

**Sub-blocks are approximately parallel, not strictly serial.** Sub-block $\ell$ reads
the sum of everything before it, but nothing forces it to depend on sub-block $\ell-1$
specifically. If it reads a direction that only the embedding and layer 2 wrote, it is in
effect running in parallel with layers 3 through $\ell-1$. The full computation is a sum
over *paths* through the stack — every subset of sub-blocks, composed in order — and the
paths that skip most of the stack are typically not negligible. This is why deleting a
single block from a trained model degrades it gracefully rather than breaking it, and
why depth buys something different from what a pipeline intuition predicts: more
sub-blocks writing into the channel, not a longer chain of transformations.

**The channel is the bottleneck.** With $2L$ writers of rank up to $d$ sharing $d$
directions, the stream is crowded — far more features than dimensions, stored in
overlapping directions. That crowding is the starting point of M9's account of why model
internals are hard to read, and it is the reason the width $d$ appears in every cost
formula: it is the one quantity every sub-block shares.

None of this holds under post-norm, where each block's normalisation rescales the whole
sum and the direct path is broken at every layer. That is the deeper reason pre-norm
won: it preserves the channel, and a preserved channel is what makes a 100-block stack
trainable. The behaviour that exercise 6's third breakage will show at depth 24 is the
channel being severed.

**Consolidation.** Carry forward: the stream is a shared per-position channel of width
$d$; attention heads read and write low-rank slices of it and feed-forward sub-blocks
read and write all of it; the output is a sum over paths, so depth adds writers rather
than lengthening a chain. Scaffolding: the QK/OV names, which return in M9, and the path
expansion, which is a way of seeing rather than a computation anyone runs.

---

# 4. Tokenisation

*Job in the spine: open the first box in the pipeline, show that it is a compression
algorithm with a learned dictionary, and trace the model failures that follow from the
dictionary's shape.*

§1 placed the tokeniser as the component that cuts text into vocabulary entries and fixes
the size of two of the model's tables. This section descends from why a middle-sized
alphabet is needed at all, through the algorithm that learns one, to five merges done by
hand and the failures the finished dictionary causes downstream. The tokeniser here is
trained in the repository, not imported: `tokeniser.py` is about a hundred lines and every
one of them is shown.

## 4.1 Why not characters, and why not words

The model needs a fixed, finite alphabet — the vocabulary — because the embedding table
has one row per entry and the output head one score per entry. Two obvious alphabets
exist and both fail.

**Characters** (or, to cover every language uniformly, **bytes** — the 256 possible values
of one byte of UTF-8-encoded text; UTF-8 is the standard byte encoding of Unicode text).
The alphabet is tiny and nothing is ever unknown. But
a sentence of thirty words is a hundred and fifty positions, and §2 showed that attention
costs grow with the square of the number of positions and the context window is a fixed
number of them. A byte-level model spends four to five times more positions on the same
text than the alternative below, sees four to five times less text in the same context,
and has to learn spelling before it can learn anything else.

**Words.** Sequences are short and each position carries meaning. But the alphabet is
unbounded — every misspelling, name, and new coinage is a new entry — and any entry not in
the table at training time is unrepresentable afterwards. Word-level models of the 2010s
carried an "unknown" token and hit it constantly.

**The middle.** Learn an alphabet of a few tens of thousands of entries *from the
corpus*: whole common words, pieces of rarer ones, and, at the bottom, the 256 raw bytes
so that anything at all can be spelled out. Frequent strings become one token; rare
strings become several; nothing is ever unknown. This is **subword tokenisation**, and the
algorithm almost every model uses to learn the alphabet is **byte-pair encoding** (BPE).

```mermaid
flowchart LR
    T["text"] --> PRE["split into chunks<br/>(regular expression)"]
    PRE --> BYT["each chunk → its UTF-8 bytes<br/>(ids 0–255)"]
    BYT --> MRG["replay learned merges<br/>most frequent pairs first"]
    MRG --> IDS["token ids<br/>(0 … V−1)"]
    IDS -. "decode: concatenate bytes" .-> T
```

## 4.2 Byte-pair encoding is a compression algorithm

BPE predates language models by two decades; it was published in 1994 as a data
compressor. The idea is the one every compressor uses: find the most common repeated
pattern, give it a short code, repeat.

**Training.** Start with the 256 bytes as the alphabet. Represent the corpus as a
sequence of alphabet symbols. Count every adjacent pair of symbols; take the most
frequent pair; add a new symbol to the alphabet meaning "that pair"; replace every
occurrence of the pair with the new symbol. Repeat until the alphabet has the target
size. Each step is a **merge**, and the ordered list of merges *is* the tokeniser: the
alphabet can be reconstructed from it, and encoding is just replaying it.

**Pre-tokenisation.** Run on raw text, the merges would happily learn tokens like
`e th` that span two words, and the alphabet would fill up with fragments of common
word pairs rather than with words. Every practical BPE therefore first splits the text
into **chunks** with a regular expression — a word with its leading space, a run of
digits, a run of punctuation, a run of whitespace — and learns merges only *within*
chunks. The chunk pattern is a design decision with consequences that 4.5 returns to.
`minigpt`'s pattern is the one at the top of `tokeniser.py`:

```python
# Chunk boundaries: a word with its leading space, a run of digits with its
# leading space, a run of punctuation with its leading space, or whitespace.
# Merges never cross a chunk boundary, so no token spans two words.
PRETOKEN_RE = re.compile(r" ?[^\W\d_]+| ?\d+| ?[^\w\s]+|\s+")
```

Note the leading space inside the word pattern: ` cat` and `cat` are different chunks and
will become different tokens. That is deliberate — it makes the space part of the word
rather than a separate token between every pair of words — and it is why most tokens in
any BPE vocabulary begin with a space.

**The training loop**, from `tokeniser.py`. The corpus is reduced to its unique chunks
with counts, so that a chunk occurring a million times is processed once; each chunk is a
list of symbol ids; and the pair counts are updated incrementally, touching only the
chunks that contained the merged pair:

```python
    @classmethod
    def train(cls, text: str, vocab_size: int, verbose: bool = False) -> "Tokeniser":
        n_merges = vocab_size - 256 - 1                       # -1 for the special token
        assert n_merges > 0
        # unique chunks with their frequencies; each chunk is a list of symbol ids
        counts = Counter(PRETOKEN_RE.findall(text))
        chunks = [list(c.encode("utf-8")) for c in counts]
        freqs = list(counts.values())

        pair_counts: Counter = Counter()
        where: defaultdict = defaultdict(set)                 # pair -> chunk indices containing it
        for ci, (sym, f) in enumerate(zip(chunks, freqs)):
            for p in zip(sym, sym[1:]):
                pair_counts[p] += f
                where[p].add(ci)

        merges: list[tuple[int, int]] = []
        for step in range(n_merges):
            if not pair_counts:
                break
            best = max(pair_counts, key=lambda p: (pair_counts[p], -p[0], -p[1]))  # deterministic tie-break
            new_id = 256 + step
            merges.append(best)
            if verbose:
                print(f"merge {step:5d}: {best} -> {new_id}  count={pair_counts[best]}")
            for ci in list(where[best]):                       # only chunks that contain the pair change
                sym, f = chunks[ci], freqs[ci]
                for p in zip(sym, sym[1:]):                    # retract this chunk's old pairs
                    pair_counts[p] -= f
                    where[p].discard(ci)
                merged, i = [], 0
                while i < len(sym):
                    if i + 1 < len(sym) and (sym[i], sym[i + 1]) == best:
                        merged.append(new_id); i += 2
                    else:
                        merged.append(sym[i]); i += 1
                chunks[ci] = merged
                for p in zip(merged, merged[1:]):              # add its new pairs
                    pair_counts[p] += f
                    where[p].add(ci)
            pair_counts = Counter({p: c for p, c in pair_counts.items() if c > 0})
        return cls(merges, vocab_size)
```

**Encoding** replays the merges. A chunk starts as its bytes; among its adjacent pairs,
the one that was learned *earliest* is merged first; repeat until no adjacent pair is in
the merge table. Earliest-first matters: the merge `th` + `e` → `the` can only apply if
`t` + `h` → `th` has already been applied, and it was learned earlier because it was
more frequent. Chunks recur constantly, so encodings are memoised per chunk.

```python
    def _encode_chunk(self, chunk: str) -> list[int]:
        if chunk in self._cache:
            return self._cache[chunk]
        sym = list(chunk.encode("utf-8"))
        while len(sym) > 1:
            # the adjacent pair that was learned earliest is merged first
            pairs = zip(sym, sym[1:])
            best = min(pairs, key=lambda p: self.merge_rank.get(p, float("inf")))
            if best not in self.merge_rank:
                break
            new_id, merged, i = 256 + self.merge_rank[best], [], 0
            while i < len(sym):
                if i + 1 < len(sym) and (sym[i], sym[i + 1]) == best:
                    merged.append(new_id); i += 2
                else:
                    merged.append(sym[i]); i += 1
            sym = merged
        self._cache[chunk] = sym
        return sym
```

**Decoding** concatenates each token's bytes and decodes the result as UTF-8. Because
merges can stop partway through a multi-byte character, a single token can hold half of
a `é`; decoding a sequence that ends on such a token produces a replacement character.
This is the byte-level design's one visible seam, and it is also why byte-level models
can emit valid text in scripts they barely saw: any character is reachable as a sequence
of bytes.

## 4.3 Ten feet: five merges by hand

The corpus is the string `the cat sat on the mat, the cat sat.` and the target vocabulary
is 256 bytes plus five merges plus one special token, 262 entries. The regular expression
cuts it into eleven chunks — `the`, ` cat`, ` sat`, ` on`, ` the`, ` mat`, `,`, ` the`,
` cat`, ` sat`, `.` — of which eight are distinct. Every chunk becomes its bytes: `the`
is $(116, 104, 101)$, ` cat` is $(32, 99, 97, 116)$, and so on. The pair counts over the
whole corpus, weighted by chunk frequency, start as follows for the pairs that matter:

| pair | as bytes | occurrences |
|---|---|---|
| `a` `t` | (97, 116) | 5 — in cat, cat, sat, sat, mat |
| `t` `h` | (116, 104) | 3 — in the, the, the |
| `h` `e` | (104, 101) | 3 |
| ` ` `c` | (32, 99) | 2 |
| ` ` `s` | (32, 115) | 2 |
| ` ` `t` | (32, 116) | 2 |

Running `Tokeniser.train(corpus, 262, verbose=True)` prints the five merges:

| step | pair merged | new id | new symbol | count | chunks affected |
|---|---|---|---|---|---|
| 0 | (97, 116) | 256 | `at` | 5 | cat, sat, mat → ` c`+`at`, ` s`+`at`, ` m`+`at` |
| 1 | (104, 101) | 257 | `he` | 3 | the, ` the` → `t`+`he`, ` `+`t`+`he` |
| 2 | (116, 257) | 258 | `the` | 3 | `t`+`he` → `the` |
| 3 | (32, 99) | 259 | ` c` | 2 | ` cat` → ` c`+`at` |
| 4 | (32, 115) | 260 | ` s` | 2 | ` sat` → ` s`+`at` |

Two things to see. At step 1, `th` and `he` were tied at 3; the code breaks ties toward
the pair with the smaller first id, and `h` (104) is smaller than `t` (116). Any rule
works as long as encoding uses the same one — the merge list, not the rule, is what gets
saved. And at step 2, the pair merged is $(116, 257)$: a raw byte followed by a symbol
created one step earlier. Merges compose; that is how three bytes become one token in
two steps, and how a fifteen-letter word becomes one token in a dozen.

Encoding the corpus with the finished tokeniser gives 21 tokens for 36 characters:
`the` `␣c` `at` `␣s` `at` `␣` `o` `n` `␣` `the` `␣` `m` `at` `,` `␣` `the` `␣c` `at`
`␣s` `at` `.` — with `on`, `mat` and the punctuation still spelled in bytes because five
merges were not enough to reach them. With 4,096 entries trained on a real corpus, every
common English word is one token and the ratio is closer to 1.3 tokens per word
`[ESTIMATE]`; Stage 1 of the lab guide measures it.

## 4.4 Vocabulary economics

The vocabulary size $V$ is a dial, and everything it touches is arithmetic from §2.

- **Sequence length.** More entries means longer strings become single tokens, so the
  same text is fewer positions. Going from 32k to 128k entries shortens English by
  roughly 10–15% and non-English text by considerably more `[ESTIMATE]`; the gain per
  doubling falls as the common words are exhausted.
- **Table size.** The embedding table is $Vd$ parameters and, untied, the head is
  another $Vd$. At $d = 4096$, $V = 128{,}000$ is half a billion parameters per table.
  At `minigpt`'s $d = 384$, $V = 4096$ is 1.6M — 8% of the model.
- **Head cost.** Every generated token pays $2Vd$ FLOPs at the output head, plus a
  softmax over $V$ entries, regardless of how much text the token represents. For a
  small model this is a large share of the per-token cost (7% for `minigpt` at full
  context, from the §2.6 table); for a frontier model it is negligible next to the
  blocks.
- **Learnability.** A rare token has few training examples, so its embedding row is
  poorly trained. Very large vocabularies fill their tail with tokens seen a handful of
  times, which behave unpredictably.

Published choices: GPT-2 used 50,257; the GPT-4 generation about 100k; Llama 3, 128,256;
DeepSeek-V3, 129,280. The trend upward is driven by multilingual coverage and by the
head cost becoming negligible as $d$ grows. `minigpt` uses 4,096 because its corpus has a
vocabulary of a few thousand words and its head cost is not negligible.

**Special tokens.** A tokeniser reserves a few ids that no text can produce, for
structure the model must see: a document separator, and in chat models the markers that
delimit turns and roles. `minigpt` has one, `<|eot|>` (end of text), placed at id
$V - 1$ and used to separate stories in the training stream so that the model learns
where one ends and the next begins.

## 4.5 The failures a dictionary causes

Every failure below is a consequence of the model seeing the world through the
tokeniser's dictionary rather than through characters. The classical prior that
tokenisation is preprocessing — a detail before the real modelling — is exactly wrong:
it fixes what the model can represent at all.

**Arithmetic.** How digits are chunked decides what the model has to learn. If `1234`
is one token and `1235` is another, addition is a lookup over an enormous table of
unrelated symbols; if every digit is its own token, addition is a positional algorithm
the model can learn. GPT-2's tokeniser learned numbers as whatever byte pairs were
frequent — `1234` might be `12` `34` and `1235` might be `123` `5` — and its arithmetic
was correspondingly erratic. Several later tokenisers, including GPT-4's and Llama 3's,
force numbers into groups of at most three digits, which makes carrying tractable.
`minigpt`'s regular expression keeps runs of digits together as a chunk and lets merges
decide; exercise 4 measures what that does.

**Spelling and character-level tasks.** The model has never seen a letter. It has seen
tokens, and the fact that ` strawberry` contains three `r`s is not available to it
except as something memorised about that token. Counting letters, reversing words, and
rhyming are hard for the same reason: they are character operations on an object the
model holds as an atom.

**Code and whitespace.** Indentation is meaning in Python and a run of spaces is a
different token depending on its length and what follows it. Early tokenisers encoded
each space separately, so eight spaces of indentation cost eight positions and the
model had to count them; later ones added tokens for runs of whitespace. A tokeniser
trained mostly on prose also splits code operators and identifiers badly, which is part
of why code-heavy training mixes retrain the tokeniser.

**The cost premium on non-English text.** Merges are learned by frequency, and an
English-dominated corpus learns English merges. Text in other scripts is spelled in
smaller pieces — often two to four times as many tokens for the same content in
non-Latin scripts `[ESTIMATE]` — so it costs more per word to process, consumes context
faster, and is generated more slowly, for the same model. This is a fact about the
dictionary, not the model, and is why every multilingual model retrains its tokeniser.

**Token-boundary effects.** Because a token can absorb the punctuation or newline after
a word, a prompt that ends mid-token — a question with no terminal punctuation, a line
with no newline — puts the model in a state it rarely saw in training and shifts its
predictions. DeepSeek's V3 report describes exactly this and the fix of randomly splitting
such tokens during training. The general lesson is that the boundary between prompt and
completion is a token boundary, and the model can tell.

**Consolidation.** Carry forward: the tokeniser is a learned compression dictionary,
built by merging frequent byte pairs within regex-defined chunks; its size $V$ sets the
embedding and head tables and trades sequence length against table size; and the
model's behaviour on digits, characters, whitespace and non-English text is downstream
of dictionary decisions made before training began. Scaffolding: the five-merge
example and the incremental-count bookkeeping in `train`, which exists for speed and
not for understanding.

---

# 5. Position

*Job in the spine: show that attention is order-blind, trace the four ways order was put
back, and derive why the winning one works and why it fails past the training length.*

§2 built attention and marked one line of the code — the rotary call — for this section.
§4 turned text into a sequence of ids. This section descends from the problem that the
sequence's order is invisible to attention, through the lineage of fixes, to the
mechanism of the one in use and two positions rotated by hand.

## 5.1 Attention cannot see order

Look at the attention equation of §2.2. The score between positions $t$ and $s$ is
$q_t \cdot k_s / \sqrt{d_h}$, and $q_t$ and $k_s$ are computed from $x_t$ and $x_s$
alone. Nothing in the computation refers to $t$ or $s$ as numbers. Shuffle the input
rows, and the output rows shuffle the same way and are otherwise unchanged: attention is
**permutation-equivariant**. The feed-forward sub-block processes each row alone and
cannot see order either. Without intervention, *the cat sat on the mat* and *the mat sat
on the cat* produce the same set of output vectors, differently ordered — and the same
next-token distribution at the last position. Position has to be injected. There are
four places to inject it and each was tried.

```mermaid
flowchart LR
    A["2017: sinusoidal<br/>fixed vector added to embedding"] --> B["GPT-2: learned<br/>one vector per position, added"]
    B --> C["ALiBi 2021: linear bias<br/>subtracted from scores"]
    C --> D["RoPE 2021: rotate q and k<br/>score depends on distance only"]
```

## 5.2 The lineage

**Absolute, added to the embedding.** The 2017 transformer added a fixed vector to each
position's embedding before the first block: a vector of sines and cosines at a spread of
frequencies, chosen so that nearby positions get similar vectors. The stream then carries
"I am position 17" and attention can learn to use it. GPT-2 replaced the fixed vectors
with a learned table, one row per position up to the context length — 1024 rows of width
768, the `positions` term in §2.6's accounting. Both are **absolute**: the vector encodes
where a token is, not how far it is from another. Both have a hard ceiling at the
context length they were trained with, since the sinusoids become unfamiliar and the
table has no further rows.

**Relative, as a bias on the scores.** What attention needs is not "position 17" but
"three tokens back." **ALiBi** (attention with linear biases, 2021) adds nothing to the
embedding; it subtracts $m \cdot (t - s)$ from every score, with a slope $m$ fixed per
head. Nearby positions are penalised less than distant ones, more steeply in some heads
than others, and no parameter is learned. It extrapolates somewhat past the training
length because a distance of 5,000 is treated as "more of the same" rather than as an
unseen vector; it also cannot express "attend to exactly the position 3 back," only
"prefer near."

**Relative, by rotation.** **Rotary position embedding** (RoPE, 2021) puts position
inside the query and key rather than beside them. Each query is rotated by an angle
proportional to its position, each key likewise, and because a dot product of two rotated
vectors depends only on the *difference* of their rotation angles, the score depends
only on $t - s$. The absolute position is used to compute the rotation and then cancels.
It is the default in Llama, Mistral, Gemma, Qwen and DeepSeek, and it is what `minigpt`
uses.

| Scheme | Where position enters | Parameters | Encodes | Beyond training length |
|---|---|---|---|---|
| Sinusoidal (2017) | added to embedding | none | absolute | degrades |
| Learned table (GPT-2) | added to embedding | $\text{context} \times d$ | absolute | impossible — no rows |
| ALiBi | subtracted from scores | none | relative distance | degrades slowly |
| RoPE | rotates $q$ and $k$ | none | relative, per frequency | degrades sharply (5.5) |

## 5.3 How rotary works

Descending to 1,000 feet. Take a query vector of head dimension $d_h$ and split it into
$d_h / 2$ adjacent pairs, $(q_0, q_1), (q_2, q_3), \ldots$. Treat each pair as a point in
the plane. Assign pair $i$ a **frequency**

$$
\theta_i = \text{base}^{-2i/d_h}, \qquad i = 0, 1, \ldots, \tfrac{d_h}{2} - 1,
$$

with $\text{base} = 10{,}000$ in the original and in `minigpt`. Pair 0 has frequency 1,
and the frequencies fall geometrically to $\text{base}^{-1 + 2/d_h}$, just above
$1/\text{base}$, for the last pair. A vector at position $m$ has each pair $i$ rotated by
the angle $m\theta_i$:

$$
\begin{pmatrix} q'_{2i} \\ q'_{2i+1} \end{pmatrix}
=
\begin{pmatrix} \cos m\theta_i & -\sin m\theta_i \\ \sin m\theta_i & \cos m\theta_i \end{pmatrix}
\begin{pmatrix} q_{2i} \\ q_{2i+1} \end{pmatrix}.
$$

Keys are rotated the same way at their own positions. The claim to verify is that the
dot product of a rotated query at $m$ and a rotated key at $n$ depends on $m$ and $n$
only through $m - n$. For one pair, writing $R(\alpha)$ for the rotation matrix,

$$
\big(R(m\theta)\,q\big)^{\top} \big(R(n\theta)\,k\big)
= q^{\top} R(m\theta)^{\top} R(n\theta)\, k
= q^{\top} R\big((n - m)\theta\big)\, k ,
$$

using $R(\alpha)^\top = R(-\alpha)$ and $R(\alpha)R(\beta) = R(\alpha + \beta)$. The
full dot product is the sum over pairs of the same expression with $\theta_i$, and every
term depends on $n - m$ only. The rotation costs no parameters and, being applied to $q$
and $k$ after their projections, leaves $W_Q$ and $W_K$ free to learn what to compare.

The spread of frequencies is what makes this expressive. Pair 0 completes a full turn
every $2\pi \approx 6$ positions and distinguishes neighbours finely but repeats quickly;
the slowest pair, at $d_h = 128$, completes a turn every $2\pi \cdot 10{,}000^{126/128}
\approx 55{,}000$ positions and can distinguish "a thousand back" from "two thousand
back" but not neighbours. A head that wants "the previous token" reads the fast pairs; a
head that wants "the start of the document" reads the slow ones.

The implementation is two functions. `rope_tables` precomputes $\cos m\theta_i$ and
$\sin m\theta_i$ for every position and pair once, at model construction; `apply_rope`
does the rotation on a tensor of shape $(B, h, T, d_h)$ by splitting even and odd
indices, rotating, and interleaving back. In `Attention.forward`, the tables are sliced to
the positions actually present — which, with a cache, start at the cache length, not at
zero.

```python
def rope_tables(context: int, d_head: int, base: float) -> tuple[torch.Tensor, torch.Tensor]:
    """cos and sin of (position × frequency) for every position and every
    dimension pair.  Shapes: (context, d_head // 2) each."""
    inv_freq = base ** (-torch.arange(0, d_head, 2).float() / d_head)   # (d_head/2,)
    pos = torch.arange(context).float()                                   # (context,)
    angles = torch.outer(pos, inv_freq)                                   # (context, d_head/2)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate each adjacent pair (x[2i], x[2i+1]) of the last dimension by the
    angle for that pair at that position.  x: (B, heads, T, d_head);
    cos, sin: (T, d_head // 2), already sliced to the positions in x."""
    x1, x2 = x[..., 0::2], x[..., 1::2]
    cos, sin = cos[None, None, :, :], sin[None, None, :, :]
    y1 = x1 * cos - x2 * sin
    y2 = x1 * sin + x2 * cos
    return torch.stack((y1, y2), dim=-1).flatten(-2)
```

One consequence for everything downstream: position enters the model in exactly one
place, inside attention, on $q$ and $k$ only. The values are not rotated, the residual
stream carries no position vector, and the feed-forward sub-block never learns about
position at all. Removing the rotation — exercise 6's second breakage — leaves a model
that can still do everything a bag of tokens allows, and the exercise asks what that is.

## 5.4 Ten feet: two positions rotated

Head dimension $d_h = 4$, so two pairs, with frequencies $\theta_0 = 10{,}000^{0} = 1$
and $\theta_1 = 10{,}000^{-2/4} = 0.01$. The angles $m\theta_i$ at four positions:

| position $m$ | pair 0 angle ($\theta_0 = 1$) | pair 1 angle ($\theta_1 = 0.01$) |
|---|---|---|
| 1 | 1.00 | 0.01 |
| 3 | 3.00 | 0.03 |
| 10 | 10.00 | 0.10 |
| 12 | 12.00 | 0.12 |

Take an unrotated query $q = (1, 0, 1, 0)$ and key $k = (1, 1, 0, 1)$, whose raw dot
product is 1. Rotate the query at position $m$ and the key at position $n$, and take the
dot product, for two pairs of positions at distance 2 and two at distance 4:

| $m$ | $n$ | $m - n$ | rotated $q_m$ | rotated $k_n$ | $q_m \cdot k_n$ |
|---|---|---|---|---|---|
| 3 | 1 | 2 | (−.990, .141, 1.000, .030) | (−.301, 1.382, −.010, 1.000) | **0.513** |
| 12 | 10 | 2 | (.844, −.537, .993, .120) | (−.295, −1.383, −.100, .995) | **0.513** |
| 5 | 1 | 4 | (.284, −.959, .999, .050) | (−.301, 1.382, −.010, 1.000) | **−1.371** |
| 14 | 10 | 4 | (.137, .991, .990, .140) | (−.295, −1.383, −.100, .995) | **−1.371** |

The rotated vectors at $(3, 1)$ and $(12, 10)$ look nothing alike, and their dot
products agree to every printed digit; the same at distance 4. The absolute positions
have cancelled. The fast pair (first two components) has turned through several full
rotations between position 1 and position 12; the slow pair (last two) has barely moved,
which is the "coarse ruler" that lets a head prefer far positions without confusing
near ones. Exercise 3 asks for this check on the reader's own implementation across all
positions and a random $q$, $k$ — the table above is two rows of it.

## 5.5 Why it degrades past the training length

A model trained on sequences of length $L$ has seen relative distances $t - s$ from 0 to
$L - 1$ and no others. For the fast pairs this does not matter: pair 0 has completed
hundreds of turns within $L$, every angle has been seen many times, and a distance of
$L + 50$ produces angles indistinguishable from ones in training. For the slow pairs it
matters entirely. The slowest pair at $d_h = 128$ turns once per 55,000 positions; over a
training length of 4,096 it has swept only about $4{,}096 / 55{,}000$ of a turn, some 27
degrees. Every relative angle beyond that is one the model has never produced a score
for, and the query and key components in those pairs — trained only on the small arc —
combine into values that are simply out of distribution. The softmax over scores that
include a few such terms is not slightly wrong; it is unconstrained. Measured loss rises
steeply within a few hundred positions past $L$, which is why models were for years
shipped with the context length they were trained at and no more.

The fix does not change the architecture. If the problem is that slow pairs reach unseen
angles, either scale positions down so that a longer sequence sweeps the same arc, or
scale the frequencies so that fewer pairs are slow — and then train briefly at the new
length so the model adapts. Those are position interpolation and frequency-aware scaling,
they are training recipes, and they belong to M3 along with the measurement of how much
of the advertised context a model can actually use. The base frequency itself is also now
a recipe choice: Llama 3 raised it from 10,000 to 500,000 so that more pairs are slow
and long-range structure has more resolution, at the cost of finer near-range
distinctions.

**Consolidation.** Carry forward: attention is order-blind, position is injected inside
attention by rotating $q$ and $k$, and the score then depends only on distance because
rotations compose; the frequency spread gives fast pairs for near structure and slow pairs
for far; and extrapolation fails because the slow pairs' angles past the training length
were never seen. Scaffolding: the sinusoidal and learned-table schemes, which the reader
will meet only in older models, and the specific numbers in the two-position table.

---

# 6. Generation: turning a distribution into text

*Job in the spine: open the sampler, the only untrained component, and show that every
one of its settings is a transformation of the tail of one distribution — which is why
they move measured quality.*

§1 placed the sampler as the step that chooses one token from the output head's
distribution and the loop that feeds it back. §2.6 gave the distribution a shape: one
logit per vocabulary entry, softmaxed. This section descends from the loop and the two
ways choosing goes wrong, through each of the levers that exist to prevent them, to a
single five-token distribution transformed by every lever.

## 6.1 The loop

The **autoregressive loop** is: run the model on the sequence so far, take the
distribution at the *last* position, choose one token, append it, repeat until a stop
condition — a maximum length, a stop token such as `<|eot|>`, or the context window
filling. Everything a model writes is produced this way, one token per pass.

Two phases are distinguishable even at this altitude, because they have different
costs. The first pass processes the whole prompt at once — every prompt position, in
parallel, exactly as in training — and produces the first distribution. Every later pass
adds one token. With the cache of §7 each later pass computes only the new position. The
first phase is **prefill** and the second is **decode**; §1.2 noted that they are
different computational activities, and M5 derives just how different.

```python
@torch.no_grad()
def generate(model, idx: torch.Tensor, max_new_tokens: int, *, use_cache: bool = True,
             stop_id: int | None = None, generator=None, **sampling) -> torch.Tensor:
    """idx: (B, T0) prompt ids.  Returns (B, T0 + n) with n <= max_new_tokens.
    With use_cache the prompt is processed once (prefill) and each step feeds
    only the newest token; without it every step re-runs the whole sequence."""
    model.eval()
    B, T0 = idx.shape
    cache = KVCache(model.cfg, B, device=idx.device, dtype=model.tok_emb.weight.dtype) if use_cache else None
    if use_cache:
        logits, _ = model(idx, cache=cache)                    # prefill: all prompt tokens at once
    for _ in range(max_new_tokens):
        if idx.shape[1] >= model.cfg.context:
            break
        if not use_cache:
            logits, _ = model(idx)                             # recompute everything
        next_id = sample_next(logits[:, -1, :], seen=idx, generator=generator, **sampling)
        idx = torch.cat([idx, next_id], dim=1)
        if stop_id is not None and bool((next_id == stop_id).all()):
            break
        if use_cache:
            logits, _ = model(next_id, cache=cache)            # decode: one new token
    return idx
```

The `use_cache=False` branch exists so that the two paths can be compared: with the same
random generator, they must produce identical tokens, and `tests/test_cache.py` checks
that they do. Everything about *which* token is chosen is in `sample_next`.

## 6.2 Two ways choosing goes wrong

The distribution has a **head** — a few tokens with most of the probability — and a
**tail**: tens of thousands of tokens each with a tiny probability that, summed, is not
tiny at all. With $V = 128{,}000$, if the top ten tokens hold 90% of the mass the
remaining 10% is spread over 127,990 entries, and each is individually implausible.

**The obvious choice: take the most probable token.** This is **greedy decoding**.
It is deterministic, cheap, and produces the single most likely *next* token every time.
It fails because the most likely next token at every step is not the most likely
*sequence*, and in practice it is worse than that: greedy text falls into loops. A
phrase that was probable once is slightly more probable the second time because it is
now in the context, more again the third, and the model repeats itself indefinitely.
This is **degeneration** — the output is fluent locally and useless globally — and it
was the characteristic failure of language models before 2019.

**The other obvious choice: sample from the distribution as it is.** This is
**ancestral sampling** or pure sampling. It never loops, because each step draws afresh.
It fails because of the tail: at every step there is a 10% chance of drawing one of the
127,990 implausible tokens, and one implausible token derails the sequence — the model
conditions on it and continues down a path it would never have started. Over a hundred
tokens the probability of never drawing from the tail is negligible. The text is
diverse and, within a sentence or two, **incoherent**.

Every sampling lever is a way of standing between these two failures: keep enough of
the distribution that the output does not loop, and cut enough of the tail that it does
not derail.

```mermaid
flowchart LR
    G["greedy: always the top token"] -- "loops, repeats" --> DEG["degeneration"]
    P["pure sampling: the full distribution"] -- "draws from the tail" --> INC["incoherence"]
    G -. "add randomness: temperature" .-> L["the levers"]
    P -. "cut the tail: top-k, top-p, min-p" .-> L
    L --> OUT["diverse and coherent"]
```

## 6.3 The levers

Descending to the mechanics. Each lever is a function from the logit vector to a
modified logit vector, applied before the softmax; `sample_next` composes them.

**Temperature** divides every logit by a constant $\tau$ before the softmax:
$p_i \propto \exp(z_i / \tau)$. At $\tau = 1$ the distribution is the model's own.
Below 1 it sharpens — the head gains mass, the tail loses it — and as $\tau \to 0$ it
becomes greedy. Above 1 it flattens toward uniform. Temperature moves *all* the mass at
once and cannot cut the tail off; it can only shrink it, and at $\tau > 1$ it inflates it.
It is the lever for "how adventurous," and it is nearly always combined with one of the
truncations below.

```python
def apply_temperature(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """Divide logits by T.  T < 1 sharpens the distribution, T > 1 flattens it."""
    return logits / temperature
```

**Top-k** keeps the $k$ most probable tokens and sets every other logit to $-\infty$, so
the softmax renormalises over the survivors. It cuts the tail by count. Its failure is
that the right count is not fixed: when the model is certain, $k = 40$ admits 39 tokens
that should have had no chance, and when the model is genuinely uncertain among a hundred
continuations, $k = 40$ cuts sixty plausible ones.

```python
def top_k_filter(logits: torch.Tensor, k: int) -> torch.Tensor:
    """Keep the k largest logits; set the rest to -inf (probability zero)."""
    if k <= 0 or k >= logits.shape[-1]:
        return logits
    kth = torch.topk(logits, k, dim=-1).values[..., -1, None]
    return logits.masked_fill(logits < kth, float("-inf"))
```

**Top-p**, or **nucleus sampling** (2019), cuts by mass instead: sort tokens by
probability, keep the smallest prefix whose cumulative probability reaches $p$, and
discard the rest. A certain model keeps one or two tokens; an uncertain one keeps
hundreds. This is the fix for top-k's fixed count, and $p = 0.9$ or $0.95$ has been the
default in most systems since. Its failure is at the other extreme: when the distribution
is *flat* — every token nearly equally unlikely, as happens at high temperature or when
the model is lost — the nucleus is enormous and includes most of the tail, and
incoherence returns.

```python
def top_p_filter(logits: torch.Tensor, p: float) -> torch.Tensor:
    """Nucleus: keep the smallest set of most-probable tokens whose total
    probability reaches p; set the rest to -inf."""
    if p >= 1.0:
        return logits
    sorted_logits, order = torch.sort(logits, descending=True, dim=-1)
    cum = sorted_logits.softmax(dim=-1).cumsum(dim=-1)
    drop = cum - sorted_logits.softmax(dim=-1) >= p      # tokens after the nucleus is complete
    drop_unsorted = torch.zeros_like(drop).scatter(-1, order, drop)
    return logits.masked_fill(drop_unsorted, float("-inf"))
```

**Min-p** (2024) cuts relative to the head: keep every token whose probability is at
least $p_{\min}$ times the probability of the most likely token, with $p_{\min}$
typically 0.05–0.1. When the top token has probability 0.9, only tokens above 0.09
survive — a handful. When the top token has 0.02, everything above 0.002 survives —
many. The threshold scales with the model's confidence, which is what top-p fails to do
on flat distributions, and it makes high temperatures usable: at $\tau = 2$, top-p admits
the whole flattened tail, while min-p still cuts everything far below the top. That is
the mechanism; how much it improves measured quality over a tuned top-p is
`[CONTESTED]` — the original paper reports consistent gains at high temperature across
model sizes, and a 2025 re-analysis argues the gains largely disappear under matched
tuning. The mechanism is not in dispute, and it has been adopted by every major
open-source inference stack.

```python
def min_p_filter(logits: torch.Tensor, p_min: float) -> torch.Tensor:
    """Keep every token whose probability is at least p_min times the
    probability of the most likely token; set the rest to -inf."""
    if p_min <= 0.0:
        return logits
    probs = logits.softmax(dim=-1)
    threshold = p_min * probs.max(dim=-1, keepdim=True).values
    return logits.masked_fill(probs < threshold, float("-inf"))
```

**Penalties on history.** The four levers above act on the current distribution alone
and cannot see that a token was already generated. A **repetition penalty** divides the
logit of every previously generated token by a factor (typically 1.1–1.3), making a
repeat less likely each time; a **presence penalty** subtracts a constant from each. Both
directly attack degeneration and both have a characteristic failure: they penalise
legitimate repetition too — the word *the*, a variable name in code, the subject of the
paragraph — and at high settings the model visibly avoids saying what it has said,
substituting synonyms and eventually drifting off topic. They are blunt instruments,
useful on small models that loop and largely unnecessary on well-trained large ones.

```python
def apply_repetition_penalty(logits: torch.Tensor, seen: torch.Tensor, penalty: float) -> torch.Tensor:
    """Multiplicative penalty on tokens already generated: positive logits are
    divided by `penalty`, negative ones multiplied (so both move toward -inf)."""
    if penalty == 1.0 or seen.numel() == 0:
        return logits
    logits = logits.clone()
    vals = logits.gather(-1, seen)
    vals = torch.where(vals > 0, vals / penalty, vals * penalty)
    return logits.scatter(-1, seen, vals)
```

**Order of operations.** Penalties act on the raw logits, temperature next, then the
truncations, then the draw. The order changes the result: min-p after temperature sees the
flattened distribution and its threshold adapts to it, which is the point; top-k before
top-p bounds the nucleus. `sample_next` fixes the order and takes every lever as an
argument, with $\tau = 0$ meaning greedy:

```python
@torch.no_grad()
def sample_next(logits: torch.Tensor, *, temperature: float = 1.0, top_k: int = 0, top_p: float = 1.0,
                min_p: float = 0.0, repetition_penalty: float = 1.0, presence_penalty: float = 0.0,
                seen: torch.Tensor | None = None, generator=None) -> torch.Tensor:
    """logits: (B, V).  Returns (B, 1) token ids.  Order of operations:
    penalties, temperature, then truncations, then sample.  temperature == 0 is greedy."""
    if seen is not None:
        logits = apply_repetition_penalty(logits, seen, repetition_penalty)
        logits = apply_presence_penalty(logits, seen, presence_penalty)
    if temperature == 0.0:
        return logits.argmax(dim=-1, keepdim=True)
    logits = apply_temperature(logits, temperature)
    logits = top_k_filter(logits, top_k)
    logits = top_p_filter(logits, top_p)
    logits = min_p_filter(logits, min_p)
    probs = logits.softmax(dim=-1)
    return torch.multinomial(probs, num_samples=1, generator=generator)
```

| Lever | What it does to the tail | Fixes | Introduces |
|---|---|---|---|
| Temperature $\tau$ | shrinks it ($\tau<1$) or inflates it ($\tau>1$); never cuts | tunes diversity continuously | at high $\tau$, the tail dominates |
| Top-k | cuts by count | the tail | wrong count for certain vs uncertain steps |
| Top-p (nucleus) | cuts by cumulative mass | top-k's fixed count | admits the tail when the distribution is flat |
| Min-p | cuts relative to the top token | top-p on flat distributions; usable at high $\tau$ | little; magnitude of gain `[CONTESTED]` |
| Repetition / presence | none directly; lowers already-seen tokens | loops | avoids legitimate repeats; drifts |
| Greedy ($\tau=0$) | keeps one token | randomness | loops |

## 6.4 Ten feet: one distribution, every lever

A vocabulary of five tokens with logits $(3.0, 2.5, 1.0, 0.5, -1.0)$. The softmax gives
the raw distribution in the first row; the cumulative probabilities are 0.543, 0.872,
0.946, 0.990, 1.000. Every other row is one lever applied and the result renormalised.

| setting | $p_1$ | $p_2$ | $p_3$ | $p_4$ | $p_5$ | what happened |
|---|---|---|---|---|---|---|
| raw ($\tau = 1$) | .543 | .329 | .073 | .045 | .010 | the model's own distribution |
| $\tau = 0.5$ | .718 | .264 | .013 | .005 | .000 | head sharpened, tail shrunk, nothing cut |
| $\tau = 2$ | .389 | .303 | .143 | .112 | .053 | flattened; the tail now holds 31% |
| top-k = 2 | .622 | .378 | 0 | 0 | 0 | two survivors, renormalised |
| top-p = 0.8 | .622 | .378 | 0 | 0 | 0 | cumulative reaches 0.8 at the second token |
| min-p = 0.1 | .574 | .348 | .078 | 0 | 0 | threshold $0.1 \times .543 = .054$; three survive |
| $\tau = 2$ then top-p = 0.8 | .466 | .363 | .171 | 0 | 0 | flattened first, so the nucleus grew to three |
| $\tau = 2$ then min-p = 0.1 | .389 | .303 | .143 | .112 | .053 | threshold $.039$; nothing cut — every token is within 10× of the top |

The last two rows are the whole argument between top-p and min-p in miniature, and they
run the other way from what a first reading might expect: on *this* distribution at
$\tau = 2$, min-p keeps everything, because a top token at 0.389 makes even the smallest
entry (0.053) more than a tenth of it. Min-p is more permissive than top-p when the
distribution is moderately peaked and the temperature is high. On a genuinely *flat*
distribution — logits $(1.0, 0.9, 0.8, 0.7, 0.6)$, probabilities from .242 down to .162 —
the picture is the same in the other direction: top-p at 0.8 cuts one token, min-p at 0.1
cuts none, because nothing is far below the top. Min-p's claim is not that it cuts more;
it is that it cuts *the right things* — tokens far below the model's best guess — and
leaves alone the ones the model is honestly uncertain between. Whether that translates
to better text is the contested empirical question above, and exercise 5 measures it on
`minigpt` across a grid.

## 6.5 Sampling as an untrained lever on measured quality

The classical prior is that decoding settings are cosmetic — the model is the model, and
sampling merely adds noise. The 10-foot table shows why that is wrong: the levers
reshape the distribution the answer is drawn from, and on a task with a right answer they
change how often it is drawn. A benchmark score is measured at some temperature and some
truncation, and those are part of the score (M7 makes this precise). Reported effects of
switching settings on reasoning and coding benchmarks run to several percentage points
`[ESTIMATE]`, comparable to the gains from some fine-tuning stages in M4 — in both
directions, since a setting that helps one task hurts another. Reasoning models ship with
a recommended temperature for exactly this reason. The lever costs nothing to move and
nothing to train, which is why it is the first thing to sweep before concluding that a
model cannot do something. M6 extends the same idea from one draw to many: if one sample
has a 30% chance of being right and a verifier can tell, sampling ten times is a
different capability from sampling once.

**Consolidation.** Carry forward: generation is a loop of prefill then decode; greedy
loops and pure sampling derails, and every lever is a transformation of the tail that
stands between the two — temperature reshapes it, top-k and top-p cut it by count or
mass, min-p cuts it relative to the head, penalties act on history; and the settings are
part of any measured result. Scaffolding: the five-token table and the exact default
values, which vary by model and by task and are the subject of exercise 5.

---

# 7. The key-value cache and the attention variants it produced

*Job in the spine: derive the third cost — bytes per generated token — from the
generation loop, and show that grouped-query and latent attention are that cost being
paid down.*

§6 built the loop and marked, in `generate`, a branch that recomputes everything and a
branch that does not. §2 marked two lines of `Attention.forward` — the cache call and the
`repeat_interleave` — for this section. The descent runs: what the loop recomputes and
what it could remember (7.1); the cache, its cost per step, and the guided derivation of
what it saves (7.2); the cache's memory footprint in closed form, with real numbers
(7.3); the three variants that shrink it (7.4); and a two-then-one-token pass through the
actual cache tensors (7.5).

## 7.1 What the loop recomputes

Without a cache, generating token number $t$ runs the whole stack over all $t$ positions.
Most of that work was done in the previous pass, and the causal mask is what makes it
*identical* work: position $s$'s vector at every layer depends only on positions
$0, \ldots, s$, so appending a new token at position $t$ changes nothing about positions
before it. Their queries, keys, values, attention outputs, feed-forward outputs and
residual-stream vectors are all bit-for-bit what they were.

Which of that could a later pass use? The new position $t$ needs, at each layer, its own
query — computed fresh — and every earlier position's *key* and *value* to attend over.
It does not need earlier positions' queries (those produced outputs at those positions,
already used), their feed-forward outputs (already added into their streams, which the
new position never reads directly), or their streams (read only through keys and
values). So the minimum to remember is exactly the keys and values of every past
position at every layer, and the maximum saving is a pass that computes only the new
position. That store is the **key-value cache**, and with it each decode step is a
single-position forward pass plus one read of the cache.

```mermaid
flowchart LR
    subgraph P["prefill: the prompt, all positions at once"]
        X0["positions 0..T₀−1"] --> KV0["write K, V for each layer"]
    end
    subgraph D1["decode step 1"]
        X1["position T₀ only"] --> Q1["its query"]
        Q1 --> A1["attend over cached K, V + its own"]
        X1 --> KV1["append its K, V"]
    end
    subgraph D2["decode step 2"]
        X2["position T₀+1 only"] --> A2["attend over cache"]
        X2 --> KV2["append"]
    end
    P --> D1 --> D2
```

## 7.2 The cache, and what it saves

Descending to the mechanics. The cache is two tensors, keys and values, of shape
$(L, B, g, S_{\max}, d_h)$ — one slot per layer, batch element, key/value head, position
and head dimension — plus a counter of how many positions are filled. `minigpt`
pre-allocates the full context and fills it left to right, which is the simplest correct
design and the one whose limitation (a fixed, contiguous block per sequence) motivates
the paged cache of M5.

```python
class KVCache:
    def __init__(self, cfg, batch: int, device=None, dtype=torch.float32):
        shape = (cfg.n_layers, batch, cfg.n_kv_heads, cfg.context, cfg.d_head)
        self.k = torch.zeros(shape, device=device, dtype=dtype)
        self.v = torch.zeros(shape, device=device, dtype=dtype)
        self.length = 0                    # positions filled so far
        self.context = cfg.context

    def layer(self, i: int) -> "_LayerCache":
        return _LayerCache(self, i)

    def advance(self, n: int) -> None:
        self.length += n
        assert self.length <= self.context, "cache overflow: sequence longer than context"
```

Each attention layer receives a view onto its own slot. `update` writes the new
positions' keys and values at the current length and returns everything filled so far;
the model calls `advance` once per pass, after every layer has written, so that all
layers see the same starting offset:

```python
class _LayerCache:
    """The view one attention layer sees: write the new k/v, read all so far."""

    def __init__(self, cache: KVCache, layer: int):
        self.cache, self.layer = cache, layer

    def update(self, k: torch.Tensor, v: torch.Tensor):
        c, i, L = self.cache, self.layer, self.cache.length
        T = k.shape[2]
        c.k[i, :, :, L:L + T] = k
        c.v[i, :, :, L:L + T] = v
        return c.k[i, :, :, :L + T], c.v[i, :, :, :L + T]
```

Three details make it correct, all already in the code shown in earlier sections. The
rotary tables are sliced from the cache length, not from zero, so that the new position
is rotated by its true absolute angle (§5.3). The causal mask uses `diagonal = S - T`,
so that with $T$ new queries against $S = \text{length} + T$ keys, query $j$ of the new
batch sees keys $0 \ldots \text{length} + j$ (§2.3). And the keys are rotated *before*
being written, so what the cache holds is the rotated key — which is why, in §7.4,
latent attention has to treat the rotary dimensions separately.

**What a decode step costs.** With the cache, the new position runs every weight matrix
once ($2N$ FLOPs, §2.6) and attends over $S$ cached positions ($4LSd$ FLOPs). Those are
small numbers for one token — a few tens of gigaFLOPs for an 8-billion-parameter model,
which a modern accelerator does in under a millisecond of arithmetic. What the step also
does is *read* every weight once and read the entire cache once, and that is bytes, not
FLOPs: 16 gigabytes of weights in 16-bit precision plus the cache, moved from memory to
the arithmetic units, for one token. The time a decode step takes is set by that traffic,
not by the arithmetic — the step is **memory-bandwidth-bound**, meaning its duration is
bytes moved divided by the memory system's bandwidth, and the arithmetic units are mostly
idle. M5 derives this properly with a roofline model; here it is a one-line fact with a
large consequence: at long context and large batch, the cache is a large fraction of the
bytes, so shrinking the cache directly shortens the step. Every variant in 7.4 is an
answer to that.

### Guided derivation: what the cache saves over a generation

Set-up. Generating $T$ tokens from an empty prompt. Per-token costs from §2.6: the linear
layers cost $2N$ FLOPs for each position processed, and attention at a position that
sees $s$ keys costs $4Lsd$ FLOPs. Without a cache, producing token $t$ processes all
$t$ positions, so its linear cost is $2Nt$ and its attention cost is
$\sum_{s=1}^{t} 4Lsd$. With a cache, producing token $t$ processes one position, at
linear cost $2N$ and attention cost $4Ltd$.

The uncached total over the generation is

$$
C_{\text{uncached}}(T) \;=\; \sum_{t=1}^{T} \Big( 2Nt + \sum_{s=1}^{t} 4Lsd \Big),
$$

and the cached total is

$$
C_{\text{cached}}(T) \;=\; \sum_{t=1}^{T} \big( 2N + 4Ltd \big).
$$

The remaining steps are closing the two inner sums with $\sum_{s=1}^{t} s =
\tfrac{t(t+1)}{2}$ and $\sum_{t=1}^{T} t^2 = \tfrac{T(T+1)(2T+1)}{6}$, and then taking
the ratio of the two linear terms and of the two attention terms separately for large
$T$. The result: the cached linear term is $2NT$ against an uncached $NT(T+1)$, a ratio
of about $T/2$; the cached attention term is $2LdT(T+1)$ against an uncached
$\tfrac{2}{3}LdT^3$ to leading order, a ratio of about $T/3$. Generating a thousand
tokens without a cache costs several hundred times the arithmetic of generating them
with one, and every production system has one. Closing the gap takes four lines; the
closure is in the module's close file.

## 7.3 The memory footprint

> **Refresher — from M0 §7.3: cache bytes.** Total serving memory is weights plus cache
> plus activations, and at long context the cache dominates. M0 gave the cache as
> $2 \times \text{layers} \times \text{kv\_heads} \times \text{head\_dim} \times
> \text{bytes} \times \text{seq\_len} \times \text{batch}$ and worked a 70B model at
> 128k context and batch 16 to about 656 GB of cache against 140 GB of weights. This
> section derives that formula from the tensor just built.

The cache tensor's size is its shape multiplied out. Keys and values each hold
$L \cdot B \cdot g \cdot S \cdot d_h$ numbers for $S$ filled positions, so

$$
\text{bytes}_{\text{cache}} \;=\; 2 \cdot L \cdot g \cdot d_h \cdot S \cdot B \cdot b ,
$$

with $b$ the bytes per number — 2 in 16-bit precision, 4 in 32-bit, which `minigpt`
uses on a central processing unit (CPU). `cache.py` carries the closed form as `cache_bytes` and the tensor's own
count as `KVCache.n_bytes`, and the test checks they agree. The per-token, per-layer
quantity $2 g d_h b$ is the one to remember: it is what one new position adds to the
cache at every layer, and the variants below act on $g$ and on $d_h$.

| Model | $L$ | $g$ | $d_h$ | $S$ | $B$ | $b$ | Cache | Weights |
|---|---|---|---|---|---|---|---|---|
| `minigpt` ref | 8 | 6 | 64 | 512 | 1 | 4 | 12.6 MB | 82 MB |
| Llama-3-8B, as shipped ($g = 8$) | 32 | 8 | 128 | 8,192 | 4 | 2 | 4.3 GB | 16 GB |
| Llama-3-8B if multi-head ($g = 32$) | 32 | 32 | 128 | 8,192 | 4 | 2 | 17.2 GB | 16 GB |

The third row is the number that explains the second. A Llama-3-8B with one key/value
head per query head — the 2017 design — would spend more memory on four 8k-context
sequences than on its own weights, and would read more cache than weight on every decode
step. With eight key/value heads shared among thirty-two query heads, the cache is a
quarter of that. Exercise 2 runs the same arithmetic at 128k context and batch 32 and
adds the third variant.

## 7.4 The variants: every one a bytes argument

**Multi-query attention** (MQA, 2019) is the extreme: $g = 1$. Every query head has its
own $W_Q$, but all heads share one key matrix and one value matrix. The cache shrinks by
a factor of $h$ — 32× for the model above — and the parameter count of $W_K$ and $W_V$
shrinks with it. The quality cost is real: the heads can no longer look at different
projections of the source position, only weight the same one differently, and models
trained with it lose measurably against multi-head at the same size.

**Grouped-query attention** (GQA, 2023) interpolates: $g$ key/value heads, each shared by
$h / g$ query heads. Llama 2 70B and every Llama 3 size use $g = 8$; most open models
since use 8 or thereabouts. Quality is within noise of multi-head in the published
ablations, and the cache is $h/g$ times smaller — 4× for $h = 32$, 8× for $h = 64$. The
implementation is the two marked lines in `Attention.forward`: the $g$ heads are computed
once and repeated to match the query heads before the score matmul —

```python
        if g != h:                                           # §7: each kv head serves h // g query heads
            k = k.repeat_interleave(h // g, dim=1)
            v = v.repeat_interleave(h // g, dim=1)
```

— and, because the repetition happens *after* `cache.update`, the cache holds only the
$g$ heads. That single ordering is the entire memory saving. `n_kv_heads` in `Config`
switches `minigpt` between multi-head and grouped-query; the parameter-count formula of
§2.6 already carries $g$; and `tests/test_cache.py` checks cached equals uncached in
both modes.

**Multi-head latent attention** (MLA, 2024) changes what is stored rather than how many
heads there are. Instead of caching keys and values, it caches a single **latent** vector
per position — a compression of the stream, $c_t = x_t W_{DKV}$, of width $d_c$ — and
reconstructs every head's key and value from it at attention time with per-head
up-projection matrices, $k_t^{(i)} = c_t W_{UK}^{(i)}$ and $v_t^{(i)} = c_t W_{UV}^{(i)}$.
DeepSeek-V3 uses $d_c = 512$ against $h = 128$ heads of $d_h = 128$. The cache holds
512 numbers per token per layer where multi-head would hold $2 \times 128 \times 128 =
32{,}768$ — plus one complication. Rotary position (§5) rotates each key by its
position, and a rotated key cannot be reconstructed from a position-free latent. MLA
therefore splits the key: a **decoupled** rotary part of small width ($d_h^R = 64$ in
V3), computed per position, rotated, cached as-is and shared across heads; and the
content part, reconstructed from the latent, with no rotation. The cache is
$d_c + d_h^R = 576$ numbers per token per layer:

| Variant | Cached per token per layer (numbers) | V3 configuration | Ratio to MLA |
|---|---|---|---|
| Multi-head | $2 h d_h$ | 32,768 | 57× |
| Grouped-query, $g = 8$ | $2 g d_h$ | 2,048 | 3.6× |
| Latent | $d_c + d_h^R$ | 576 | 1× |

The up-projections cost parameters and FLOPs — $W_{UK}$ and $W_{UV}$ are each
$d_c \times h d_h$, 8.4M per layer in V3 — and a further trick, folding $W_{UK}$ into the
query projection so that scores can be computed against the latent directly, avoids
materialising the full keys at all. The published result is that MLA at V3's settings
matches or slightly beats multi-head attention in quality while caching 57× less, which
is a stronger claim than GQA's and is the reason a 671-billion-parameter model can serve
128k contexts at all. Whether MLA's advantage holds at every scale, or is specific to the
configuration DeepSeek tuned, is not established outside their reports.

**Where the lineage went next.** All three variants compress the *head* axis — how many
numbers each position stores. In 2025–2026 DeepSeek's own models moved to compressing
the *sequence* axis instead: grouping several positions into one cache entry, then
attending sparsely (a learned indexer picks the top-$k$ entries per query) or densely
over the much shorter compressed sequence. That is a different mechanism with a different
cost curve, and §8 places it among the alternatives to full attention rather than among
its variants.

## 7.5 Ten feet: two tokens, then one

The smoke configuration: $L = 2$, $g = h = 2$, $d_h = 16$, context 64, batch 1, 32-bit.
The cache tensors are each of shape $(2, 1, 2, 64, 16)$, 4,096 numbers, 16 KB — allocated
once, empty.

**Prefill with two tokens.** `model(idx[:, :2], cache=cache)`. At layer 0, `update`
receives $k$ and $v$ of shape $(1, 2, 2, 16)$ — batch, heads, the two new positions,
head dim — writes them into slots $[0{:}2]$, and returns views of shape $(1, 2, 2, 16)$
over exactly those slots. Attention runs with $T = 2$ queries against $S = 2$ keys and a
mask of `tril(diagonal=0)`. Layer 1 does the same into its own slot. Then
`cache.advance(2)`: length is 2. The logits returned are for positions 0 and 1.

| after | `length` | filled slots per layer | `n_bytes()` | queries $T$ | keys $S$ | mask diagonal |
|---|---|---|---|---|---|---|
| allocation | 0 | 0 | 0 | — | — | — |
| prefill of 2 | 2 | 2 | $2 \cdot 2 \cdot 1 \cdot 2 \cdot 2 \cdot 16 \cdot 4 = 1{,}024$ | 2 | 2 | 0 |
| decode of 1 | 3 | 3 | 1,536 | 1 | 3 | 2 |

**Decode one token.** `model(idx[:, 2:3], cache=cache)`. The rotary tables are sliced
at $[2{:}3]$, so the single query and key are rotated by the angle for position 2. At
layer 0, `update` receives $k, v$ of shape $(1, 2, 1, 16)$, writes slot $[2{:}3]$, and
returns views of shape $(1, 2, 3, 16)$. Attention runs $T = 1$ query against $S = 3$ keys
with `tril(diagonal = 3 - 1 = 2)`, a $1 \times 3$ mask with all three entries allowed —
the new position may see everything. The logits returned are for position 2 only.

**The check.** `model(idx[:, :3])` with no cache produces logits of shape $(1, 3, V)$.
Row 2 of that, against the single row from the decode step: maximum absolute difference
$0.0$ in 32-bit on the multi-head configuration and $1.2 \times 10^{-7}$ on the
grouped-query one, where `repeat_interleave` changes the order of floating-point
summation. The test asserts agreement within $10^{-5}$, and that assertion is the
module's success criterion: it says that the cache reproduces the uncached computation
exactly, which is the only thing a cache has to do.

**Consolidation.** Carry forward: the cache stores keys and values of every past
position at every layer because the causal mask makes them reusable; a decode step's
time is set by bytes read — weights plus cache — not by FLOPs; the cache is
$2Lgd_hSBb$ bytes; and MQA, GQA and MLA are three ways of making the per-token
quantity $2gd_h$ smaller, at $h$-fold, $h/g$-fold, and $2hd_h/(d_c + d_h^R)$-fold
savings respectively. Scaffolding: the pre-allocated contiguous layout, which M5
replaces; the specific V3 dimensions; and the guided derivation's algebra.

---

# 8. Alternatives and hybrids

*Job in the spine: place the mechanisms that replace or restrict full attention, so that
each can be read as a different point on the cost-versus-recall curve rather than as a
different kind of model.*

§7 showed that attention's per-token cost at generation time — cache bytes read and
score FLOPs — grows with the number of positions in context. This section surveys the
four ways of making it not grow, at 15,000 feet with one descent to shapes, because the
objective is to say what each buys and gives up rather than to build one. None of these
is in `minigpt`.

## 8.1 What the alternatives are for

Full attention lets every position read every earlier position, at a cost per generated
token that is linear in the context length and a cache that is linear in it too. For a
context of 4,000 that is cheap; for 128,000 it is the dominant cost of a decode step; for
a million it is prohibitive. Each alternative bounds the cost by giving up part of
"every position can read every earlier position." What is given up differs, and the
consistent finding is that what is hardest to give up is **exact recall** — retrieving a
specific earlier token or span verbatim, which full attention does trivially by matching
a query to one key.

```mermaid
flowchart TB
    FA["full attention<br/>cost ∝ S, cache ∝ S, exact recall"]
    FA --> SW["sliding window<br/>cost ∝ w, cache ∝ w<br/>loses: distance beyond L·w"]
    FA --> LA["linear attention<br/>cost const, state d×d<br/>loses: sharp recall"]
    FA --> SSM["state-space model<br/>cost const, state fixed<br/>loses: copying, lookup"]
    FA --> SC["sequence compression + sparse<br/>cost ∝ S/m or k, cache ∝ S/m<br/>loses: little measured; new"]
    SW --> HY["hybrids: mostly cheap layers,<br/>a few full-attention layers"]
    LA --> HY
    SSM --> HY
```

## 8.2 The four

**Sliding-window attention.** Each position attends only to the previous $w$ positions.
The cache holds $w$ entries per layer, not $S$; the score computation is $4Lwd$ per
token regardless of context. Information from further back reaches a position only
indirectly: layer 2 at position $t$ can read layer 1's outputs at $t - w$, which read
$t - 2w$, so the receptive field grows by $w$ per layer to $L \cdot w$ — Mistral 7B's
$w = 4{,}096$ over 32 layers reaches 131k positions in principle. In practice the
indirect path is lossy, and what is given up is precise recall of anything more than $w$
back. Gemma 2 and Gemma 3 interleave local layers with global (full-attention) ones so
that a minority of layers keep exact recall at full cost and the majority run cheap; a
sliding-window branch also appears inside DeepSeek-V4's attention for the same reason.

**Linear attention.** Softmax attention computes $\text{softmax}(QK^\top)V$, and the
softmax is what forces a $T \times T$ intermediate. Replace $\exp(q \cdot k)$ with a
kernel $\phi(q) \cdot \phi(k)$ for some feature map $\phi$, and the sum
$\sum_s \phi(q_t)\cdot\phi(k_s)\, v_s$ reassociates as $\phi(q_t) \cdot \big(\sum_s
\phi(k_s) v_s^\top\big)$: the bracket is a $d_h \times d_h$ matrix per head that
accumulates over the sequence and can be updated one position at a time. The "cache" is
that matrix — constant in $S$ — and each step costs $O(d_h^2)$ per head. What is given
up is sharpness: softmax can put all its weight on one key, and a fixed-size matrix
summarising the whole past cannot single one key out of a hundred thousand. Recall
degrades, and the 2020-era linear attention models lost enough on language that the
line went quiet until gated and delta-rule variants (2023–2025) recovered part of it.

**State-space models** (SSMs). Take the recurrence one step further and make the per-position
update a learned linear dynamical system: a hidden state $s_t = A_t s_{t-1} + B_t x_t$,
output $y_t = C_t s_t$, with the matrices depending on the input (the "selective" or
gated form that Mamba introduced in 2023). Memory per sequence is the state — fixed,
independent of length — and each step is a constant-cost update; training remains
parallel because the recurrence is linear and can be computed as a scan. This is the
recurrent network of M1 rebuilt with the two problems that killed it — sequential
training and vanishing gradients — engineered away. What is given up is the same as for
linear attention, more so: a fixed state cannot hold an arbitrary number of arbitrary
items, so copying a long span, retrieving a needle from a haystack, and in-context lookup
of a key–value pair all degrade with distance in ways full attention does not.
Measured on language-modelling loss at matched size, pure state-space models are
competitive; measured on recall-heavy tasks, they are not, and that gap is what produced
the hybrids.

**Sequence compression with sparse selection.** The 2025–2026 lineage from §7 keeps
softmax attention and shortens what it runs over. Positions are grouped, $m$ at a time,
into one cache entry; a query then either attends densely over the $S/m$ compressed
entries (cheap, coarse) or asks a small learned **indexer** to score them and attends only
to the top $k$ (DeepSeek's sparse attention: V3.2 selects about 2,000 of the uncompressed
keys per query; V4 compresses four positions to one and then selects 512–1,024). A short sliding window of uncompressed entries is kept
alongside for near structure. The cost per token is proportional to $k$ or to $S/m$, the
cache to $S/m$, and the published claim is that quality at a million tokens of context is
preserved at a quarter of the FLOPs and a tenth of the cache of the previous generation.
This is new enough that its trade-offs are the vendor's account only; what is clear is
that it is attention restricted, not attention replaced, and that it competes with the
hybrids below rather than with the three older mechanisms.

## 8.3 Hybrids, and the trade in one table

The empirical resolution, as of 2026, is that a stack does not need every layer to be
full attention to keep exact recall — a few suffice. Jamba, Nemotron-H, Zamba and
similar models run most layers as state-space or linear-attention layers and one in
every six to eight as full attention; the attention layers provide the recall, the rest
provide cheap sequence mixing, and the cache is dominated by the few attention layers.
At matched parameter count the hybrids track pure-transformer quality on most benchmarks
while decoding several times faster at long context `[ESTIMATE]`, and the ratio of cheap
to full layers is the design knob.

| Mechanism | Per-token cost at context $S$ | Memory per sequence | Exact recall | Representative |
|---|---|---|---|---|
| Full attention | $\propto S$ | $\propto S$ | yes | Llama, Qwen, DeepSeek-V3 |
| Sliding window ($w$) | $\propto w$ | $\propto w$ | within $w$ only | Mistral 7B; Gemma local layers |
| Linear attention | constant | $d_h \times d_h$ per head | weak | gated / delta-rule variants |
| State-space | constant | fixed state | weak beyond short range | Mamba, Mamba-2 |
| Compressed + sparse | $\propto k$ or $S/m$ | $\propto S/m$ | claimed preserved | DeepSeek-V3.2, V4 |
| Hybrid | mostly constant | a few full-attention layers' cache | yes, via those layers | Jamba, Nemotron-H |

What the table says, read as a whole: every mechanism trades the ability to look up any
one past position against the cost of being able to. Full attention pays for it at
every position and every step; the alternatives amortise, approximate, or restrict it;
and the current frontier keeps it in a minority of layers and spends the rest of the
stack on cheaper mixing. The question for any new architecture is where on that curve it
sits and whether the recall it gives up is recall the task needs. M5 turns the cost column
into measured throughput; M3's context-extension section is where "how much of the
advertised context is usable" is actually tested.

---

# 9. Sparsity: mixture-of-experts

*Job in the spine: show that the feed-forward sub-block can be made larger without being
made slower, and derive exactly what that costs in memory and in routing.*

§2.4 built the feed-forward sub-block and noted it holds most of the parameters and
processes each position in isolation. §7 established that a decode step's time is set by
bytes read. This section descends from the observation that both facts together suggest
a trick (9.1), through the router and its balancing (9.2), to the accounting that says
what the trick actually buys (9.3), and a three-token, four-expert routing by hand (9.4).

## 9.1 The idea

More parameters, at fixed data, means lower loss — the regime M3 quantifies. Parameters
in the feed-forward sub-block cost FLOPs in proportion: every token multiplies through
every one of them. **Sparsity** breaks the proportion. Replace the one feed-forward
sub-block in a layer with $E$ of them — each an ordinary gated feed-forward network of
its own, called an **expert** — and, for each token, run only $k$ of the $E$, chosen by a
small **router** that looks at the token's stream vector. The layer holds $E$ experts'
worth of parameters; a token pays for $k$. With $E = 256$ and $k = 8$, the layer has
thirty-two times the feed-forward parameters of a dense layer with the same per-token
compute.

This is a **mixture-of-experts** (MoE) layer, and the model is an MoE model. Attention is
unchanged and remains dense: every token runs every attention head. The name predates
transformers by three decades; the modern form, with a hard top-$k$ routing and experts
that are feed-forward sub-blocks, dates from 2017 and became standard at the frontier
with Mixtral (2023) and DeepSeek-V2/V3 (2024).

```mermaid
flowchart LR
    X["stream vector x"] --> R["router<br/>x · W_r → E scores"]
    R --> TK["softmax, top-k"]
    TK -- "weight w₁" --> E1["expert 3"]
    TK -- "weight w₂" --> E2["expert 41"]
    X --> E1
    X --> E2
    X --> SH["shared expert<br/>(always on)"]
    E1 --> SUM(("Σ"))
    E2 --> SUM
    SH --> SUM
    SUM --> OUT["update to stream"]
    E3["expert 1 … expert E<br/>(not run for this token)"]
```

## 9.2 The router and its balancing

Descending. The router is one matrix $W_r$ of shape $d \times E$. For a stream vector
$x$, the **routing scores** are $r = x W_r$, one per expert; a softmax turns them into
**routing probabilities** $p_i$; the top $k$ experts by probability are selected; and
their probabilities, renormalised over the selected set, become the **gate weights**
$w_i$. The layer's output is

$$
y \;=\; \sum_{i \in \text{top-}k(p)} w_i \; \text{FFN}_i(x) \;\;+\;\; \text{FFN}_{\text{shared}}(x),
$$

where the last term is a **shared expert** that every token runs, present in the
DeepSeek family and several others, which holds what every token needs and lets the
routed experts specialise. The top-$k$ selection is a hard, non-differentiable choice;
gradients flow to the router only through the gate weights $w_i$ of the selected experts,
which is enough to train it because raising a selected expert's weight when its output
helped is the signal that matters.

**The failure that has to be engineered away.** Nothing in that objective stops the router
from sending every token to the same two experts. In fact it encourages it: an expert that
receives more tokens trains faster, produces better outputs, earns higher gate weights,
and receives still more tokens. Left alone, routing **collapses** — a handful of experts
do all the work and the rest are untrained dead weight, and the layer has the capacity of
a dense layer with $k$ experts' worth of parameters at $E$ experts' worth of memory.
This is the **load-balancing** problem, and every MoE recipe has a mechanism for it.

The standard mechanism is an **auxiliary loss** added to the training objective, from
the Switch Transformer (2021): with $f_i$ the fraction of tokens in the batch routed to
expert $i$ and $P_i$ the mean routing probability the router assigned to expert $i$,

$$
\mathcal{L}_{\text{aux}} \;=\; \alpha \cdot E \cdot \sum_{i=1}^{E} f_i \, P_i ,
$$

which is minimised when both are uniform at $k/E$ and $1/E$ and grows when the router
concentrates. $f_i$ is not differentiable, so the gradient reaches the router through
$P_i$; the product means "reduce the probability of experts that are already
over-subscribed." The coefficient $\alpha$ is small (order $10^{-2}$), because the loss
fights the language-modelling objective and too much of it forces uniform routing that
ignores content. DeepSeek-V3 replaced it with an **auxiliary-loss-free** scheme: each
expert carries a bias added to its routing score, raised when the expert is under-used
and lowered when over-used, adjusted outside the gradient — balancing by a control loop
rather than by a loss term, so that the language objective is not distorted.

**Expert parallelism.** A 256-expert layer does not fit on one device. Experts are spread
across devices, and a token's stream vector has to travel to wherever its selected
experts live and its outputs travel back: an **all-to-all** communication before and after
every MoE layer, which is the dominant cost of training and serving these models and the
reason routing is often constrained to limit how many devices a token touches
(DeepSeek-V3 caps it at four nodes). This is the expert axis of the five parallelism axes
M3 derives; here it is enough that sparsity's memory is not just large but *distributed*,
and that routing is a network cost as well as a modelling one. Older recipes also imposed
a **capacity factor** — a cap on tokens per expert per batch, with overflow dropped — to
keep the all-to-all balanced; the balancing mechanisms above have largely made dropping
unnecessary.

## 9.3 What sparsity actually buys

The accounting is the point of the section. Two parameter counts now exist:
$N_{\text{total}}$, everything stored, and $N_{\text{active}}$, what one token passes
through. For the feed-forward part of an MoE layer with experts of width $d_e$,

$$
N_{\text{total}}^{\text{ffn}} = (E + E_{\text{shared}}) \cdot 3 d d_e, \qquad
N_{\text{active}}^{\text{ffn}} = (k + E_{\text{shared}}) \cdot 3 d d_e .
$$

Attention, embeddings and norms count fully in both. The consequences separate by cost:

- **Training FLOPs** scale with $N_{\text{active}}$: the $6N$ of §2.6 uses the active
  count. At matched training compute, an MoE reaches lower loss than a dense model,
  because it has more parameters to store what it learns; the published gap is
  substantial and consistent across labs, and it is why every frontier open model since
  2024 is sparse.
- **Memory** scales with $N_{\text{total}}$: every expert has to be resident to be
  routable. A model with 37B active parameters and 671B total needs the memory of a
  671B model to serve.
- **Bytes per decode step** sit in between, and depend on batch. At batch 1, a step reads
  only the $k$ selected experts' weights — roughly $N_{\text{active}}$ bytes — so the
  memory-bandwidth-bound step of §7 is as fast as a small model's. At large batch, with
  many tokens per step, nearly every expert is selected by some token, so the step reads
  nearly all of $N_{\text{total}}$ — but now spread over many tokens. Sparsity is
  therefore cheapest per token at the two extremes and its efficiency in the middle
  depends on how well the batch fills the experts, which is a serving-system problem
  (M5).
- **Quality at matched total parameters** favours dense: a 671B dense model would be
  better than V3, at nearly twenty times the training cost and per-token FLOPs. Sparsity
  does not make a given parameter count cheaper; it makes compute cheaper by spending
  memory, and the ratio $N_{\text{total}} / N_{\text{active}}$ — 18 for V3, about 3.6 for
  Mixtral 8×7B — is a knob whose optimum is set by the memory and interconnect available.

That is the precise sense in which sparsity changes the tradeoff rather than simply
making models cheaper: it decouples the two numbers that a dense model ties together, and
which one binds depends on whether the deployment is short of FLOPs or short of memory.

**Validation against DeepSeek-V3.** The report gives 671B total and 37B active, 61
layers, $d = 7168$, dense feed-forward ($d_{\text{ff}} = 18{,}432$) in the first three
layers and MoE in the remaining 58, each with 256 routed experts plus one shared, of
width $d_e = 2048$, $k = 8$; MLA attention with the dimensions of §7.4 plus a
1,536-wide query compression; vocabulary 129,280, untied head. Counting with §2.6's
method extended by the formulas above:

| Component | Count | Total | Active |
|---|---|---|---|
| One routed expert, $3 \times 7168 \times 2048$ | 44.0M | | |
| One MoE layer, 257 experts / 9 run | | 11.32B | 0.396B |
| 58 MoE layers | | 656.5B | 23.0B |
| Attention (MLA), per layer, $\times 61$ | 187M | 11.4B | 11.4B |
| Dense feed-forward, 3 layers | 396M | 1.19B | 1.19B |
| Embedding and head | 927M each | 1.85B | 1.85B |
| **Sum** | | **670.9B** | **37.4B** |

Both match the published figures — 671B and 37B — to the precision they are published
at; the active count includes the embedding and head, as DeepSeek's convention does,
and the total excludes the separate multi-token-prediction module, which M5 covers. The
same formula that reproduced GPT-2's 124M in §2.6 reproduces a 671B sparse model with
two extra terms, and that is the reason to trust it on a configuration nobody has
published a count for.

## 9.4 Ten feet: three tokens, four experts, top-2

$E = 4$, $k = 2$, no shared expert. The router has produced these scores for three
tokens (rows) against four experts (columns); the softmax gives routing probabilities:

| token | $r$ (scores) | $p$ (probabilities) |
|---|---|---|
| 0 | (2.0, 1.0, 0.5, −1.0) | (.609, .224, .136, .030) |
| 1 | (1.5, 1.8, 0.2, 0.1) | (.349, .471, .095, .086) |
| 2 | (2.2, 0.3, 1.0, 0.9) | (.580, .087, .175, .158) |

Top-2 by probability, then renormalise the two survivors to get gate weights:

| token | selected | gate weights |
|---|---|---|
| 0 | experts 0, 1 | $.609/(.609+.224) = .731$, $.269$ |
| 1 | experts 1, 0 | $.574$, $.426$ |
| 2 | experts 0, 2 | $.769$, $.231$ |

Token 0's output is $0.731 \cdot \text{FFN}_0(x_0) + 0.269 \cdot \text{FFN}_1(x_0)$;
experts 2 and 3 are not run for it. Across the three tokens, six expert calls are made
where a dense layer of the same active width would make three, and a dense layer with
all four experts' parameters would make twelve.

**Balance.** Expert 0 was selected by all three tokens, expert 1 by two, expert 2 by one,
expert 3 by none: $f = (1.00, 0.667, 0.333, 0)$. The mean routing probabilities down the
columns are $P = (.513, .261, .135, .091)$. The auxiliary loss before its coefficient:

$$
E \sum_i f_i P_i = 4 \times (1.00 \cdot .513 + .667 \cdot .261 + .333 \cdot .135 + 0 \cdot .091) = 4 \times 0.732 = 2.93 ,
$$

against $4 \times (0.5 \cdot 0.25 \cdot 4) = 2.00$ for perfectly balanced routing —
every expert selected by half the tokens with mean probability a quarter. The gradient
of the 2.93 with respect to the router pushes $P_0$ down and $P_3$ up, and over many
batches expert 3 starts receiving tokens. Multiply this by $256$ experts and a few
hundred thousand tokens per batch and it is the mechanism keeping a frontier model's
experts alive.

**Consolidation.** Carry forward: an MoE layer replaces one feed-forward sub-block with
$E$ experts and a router that runs $k$ of them per token; total parameters scale with
$E$ and per-token FLOPs with $k$; memory follows the total, training compute the active
count, and decode bytes lie in between depending on batch; and routing collapses
without a balancing mechanism. Scaffolding: the specific auxiliary-loss formula, which
DeepSeek has already replaced, and the four-expert numbers.

---

# 10. The training recipe

*Job in the spine: state, as a table, everything that turns the assembled architecture
into a trained checkpoint — because the build fails without the specific values, and
because the values are architecture-dependent in ways classical training experience does
not predict.*

§2 through §9 specified the model. This section specifies the run that trains it, at one
accelerator's scale: what the loss is and what its values mean (10.1), the recipe as a
table with one line of reason per row (10.2), the three rows that classical experience
gets wrong (10.3), a loss and gradient computed by hand against autograd and the smoke
run's actual log (10.4), and the loop itself (10.5). Training *at scale* — pipelines,
parallelism, stability, the things that go wrong across a thousand accelerators — is
M3's; nothing here changes when it arrives, it is only surrounded.

## 10.1 The objective

The model is trained to predict the next token at every position of a sequence at once.
A training example is a window of $T + 1$ consecutive tokens from the corpus; the input
is the first $T$, the targets are the same window shifted by one; the loss is the mean
over positions of the cross-entropy between the model's distribution at position $t$ and
the actual token at $t + 1$. Cross-entropy is the classical quantity; what is specific
here is that the sequence supplies $T$ labelled examples per window for free, that the
causal mask (§2.3) is what makes them honest, and that the loss is reported in **nats**
— natural-log units — so that a loss of $\ell$ means the model assigns the true next
token, on average, probability $e^{-\ell}$. Its exponential, $e^{\ell}$, is the
**perplexity**: the effective number of equally likely choices the model is left with.

Two reference points make loss values readable. At initialisation the distribution is
nearly uniform and the loss is about $\ln V$ — 6.24 for a 512-entry vocabulary, 8.32
for 4,096, 11.76 for 128,256. A model that has learned only how often each token occurs,
ignoring context entirely, reaches the **unigram entropy** of the corpus: for the smoke
corpus, 3.95 nats. Every step of training below that number is context being used. The
Stage 5 gate is exactly "below the unigram entropy," because it is the first loss value
that no context-free model can reach.

```python
def get_batch(data: np.ndarray, batch: int, context: int, rng: np.random.Generator):
    """batch random windows of context+1 tokens; x is the window, y the same
    window shifted by one — the next-token targets at every position (§10)."""
    import torch
    starts = rng.integers(0, len(data) - context - 1, size=batch)
    x = np.stack([data[s: s + context] for s in starts]).astype(np.int64)
    y = np.stack([data[s + 1: s + 1 + context] for s in starts]).astype(np.int64)
    return torch.from_numpy(x), torch.from_numpy(y)
```

The corpus is one long stream of token ids with the separator token between documents,
and windows are cut from it at random offsets regardless of document boundaries. That is
the standard practice and it means the model routinely sees the end of one story and
the start of another in one window; the separator is what lets it know.

## 10.2 The recipe

Every row is a flag in `train.py` with the table's value as its default. Where a value
depends on model size, the row gives the published trend and `minigpt`'s setting.

| Quantity | Value | Why this value |
|---|---|---|
| Optimiser | AdamW, $\beta_1 = 0.9$, $\beta_2 = 0.95$, $\epsilon = 10^{-8}$ | $\beta_2 = 0.95$ rather than the classical 0.999: a shorter memory for the second moment reacts faster to the gradient-scale shifts that loss spikes produce; universal since GPT-3 |
| Weight decay | 0.1, applied to every matrix (weights and embedding); 0 on the norm gains | Decay on a gain vector pulls it toward zero, which is not a regulariser but a bias toward shrinking the signal; matrices are what overfit. Biases, where present, are also exempt |
| Peak learning rate | GPT-2 small (124M): $6 \times 10^{-4}$; Llama-2/3 7–8B: $3 \times 10^{-4}$; 70B: $1.5 \times 10^{-4}$; GPT-3 175B: $6 \times 10^{-5}$. `minigpt`: $3 \times 10^{-3}$ (smoke), $2 \times 10^{-3}$ (2M), $1 \times 10^{-3}$ (20M) `[ESTIMATE]` | Falls roughly with width: the update to a $d$-wide layer is a sum over $d$ terms and would grow with $d$ at fixed rate. `minigpt`'s values were set on the smoke path in-container; Stage 6 may move the 20M value by 2× either way |
| Warmup | Linear from 0 to peak over 1–2% of the run; never fewer than a few hundred steps at scale; `minigpt`: 2% of steps, minimum 20 | 10.3 |
| Schedule | Cosine decay from peak to 10% of peak over the remaining steps | Decaying to zero wastes the last steps; not decaying leaves the model at a higher-noise point. Warmup-stable-decay schedules (M3) are the 2024 alternative |
| Gradient clipping | Global norm clipped to 1.0 | A single batch with an anomalous gradient — a bad document, a numerical edge — would otherwise take one large step; clipping bounds the damage to one step's worth. The logged gradient norm is the run's health signal |
| Batch size | In *tokens*, not sequences: GPT-2 small 0.5M; Llama-2 7B 4M; Llama-3 up to 16M. `minigpt`: 4k (smoke), 8k (2M), 16k (20M) | Gradient noise falls with tokens per step, not sequences; larger models tolerate and need larger batches. Sequences per step is batch tokens divided by context. The upper bound in practice is memory: activations saved for the backward pass cost `minigpt`'s 20M configuration about 0.5 MB per token of batch in fp32 (measured), so 16k tokens is ~10 GB |
| Initialisation | Normal, standard deviation 0.02, on every matrix and the embedding; output projections ($W_O$, $W_{\text{down}}$) scaled by $1/\sqrt{2L}$ | The $2L$ additive writes into the stream (§3) sum to unit scale at initialisation only if each is shrunk by the square root of their number |
| Precision | bf16 autocast on an NVIDIA accelerator; fp32 on Apple's Metal backend and on CPU; the RMSNorm sums in fp32 either way | 16-bit halves memory traffic (§7) at no measured quality cost with a 32-bit accumulator; fp16's narrower exponent range overflows, bf16's does not |
| Context | 64 (smoke), 256 (2M), 512 (20M) | Stories are short; a longer window wastes attention on separator-crossing text |
| Loss to expect | Smoke corpus: below 1.0 in a few hundred steps (measured 0.74). TinyStories V2, 4k vocabulary: 2M model about 1.8–2.2 nats, 20M model about 1.2–1.6 nats after one pass `[ESTIMATE]` | The TinyStories ranges are extrapolated from the published TinyStories models and the corpus's low entropy; they are what Stage 6 measures, not what it is told |

## 10.3 The rows classical experience gets wrong

**Warmup.** Classical training of a shallow network at a fixed learning rate works. A
transformer at its peak learning rate from step 0 frequently diverges or lands in a
worse basin, for two compounding reasons. Adam divides each update by a running estimate
of the gradient's second moment, and in the first steps that estimate is built from one
or two samples — so early updates are normalised by a wrong number and can be far larger
than intended. And the loss surface at initialisation is sharp in a way that flattens
quickly once the residual stream's scale settles; large early steps overshoot. Warmup —
ramping the rate from zero — lets the moment estimates fill and the geometry soften
before full-size steps are taken. Its length is a few hundred to a few thousand steps at
scale and matters less than its presence. Under post-norm (§2.5), warmup is not
optional: the normalisation on the stream makes the gradient at initialisation
concentrate in the output layers with magnitude growing with depth, and without warmup a
deep post-norm stack diverges in the first steps. That interaction — post-norm, depth 24,
zero warmup — is exercise 6's third breakage, and the value to set warmup *to* for the
control run is this table's.

**Weight decay's targets.** Applying decay to everything, as `torch.optim.AdamW` does by
default on a flat parameter list, decays the RMSNorm gains toward zero, and each block's
output is scaled by them. The effect is a slow drift in the stream's scale that fights the
optimiser. `train.py` splits parameters by dimensionality: anything one-dimensional
(gains, and biases in models that have them) gets zero decay. This is a line most
frameworks hide and most from-scratch implementations get wrong.

**Batch size in tokens.** A classical "batch of 64" says nothing here, because each
sequence supplies its context length's worth of examples. The number that governs gradient
noise, and that the published recipes quote, is tokens per optimiser step; a batch of 64
sequences at context 512 is 32k tokens. Doubling context at fixed sequence count doubles
the batch. The trend in the table — half a million tokens for a 124M model, sixteen
million for a 400B one — is one of M3's inputs.

## 10.4 Ten feet: one loss, one gradient, and the run

**By hand.** Three-entry vocabulary, logits $z = (2, 1, 0)$, true next token index 0.
The softmax is $p = (0.665, 0.245, 0.090)$; the loss is $-\ln 0.665 = 0.408$ nats. The
gradient of cross-entropy with respect to the logits is the classical
$\partial \mathcal{L} / \partial z = p - \text{onehot}(0) = (-0.335, 0.245, 0.090)$: push
the true token's logit up by one minus its probability, push every other down by its
probability. Autograd on the same three numbers returns $(-0.3348, 0.2447, 0.0900)$,
agreeing to four decimals. Every gradient in the model is this vector, per position,
propagated back through the output head, the norms, the blocks, and the embedding — and
the tied embedding receives gradient from both ends, as the input of the first block and
the weights of the head.

**The run.** The smoke configuration — 37,024 parameters, $V = 512$, $d = 32$, two
blocks, context 64 — trained on the synthetic corpus of §4's Stage 0 for 300 steps at
4,096 tokens per step on one CPU core. The log, exactly as printed:

```text
train tokens 731,290  val tokens 36,269  unigram entropy 3.946 nats  ln(V) 6.238
parameters: 37,024 total, 20,640 non-embedding
config smoke: B=64 x T=64 = 4,096 tokens/step, 300 steps = 1.2M tokens; lr 0.003, warmup 20, device cpu
step     0  loss 6.2574  lr 1.50e-04  grad_norm 0.90  3,092 tok/s
step    25  loss 4.5380  lr 3.00e-03  grad_norm 0.94  41,399 tok/s
step    50  loss 3.0314  lr 2.92e-03  grad_norm 0.74  54,255 tok/s
step    75  loss 1.8202  lr 2.75e-03  grad_norm 0.64  60,350 tok/s
        val loss 1.1585  <- below unigram entropy
step   100  loss 1.1994  lr 2.49e-03  grad_norm 0.59  63,984 tok/s
step   150  loss 0.8174  lr 1.80e-03  grad_norm 0.54  70,856 tok/s
step   200  loss 0.7516  lr 1.06e-03  grad_norm 0.34  76,161 tok/s
step   299  loss 0.7366  lr 3.00e-04  grad_norm 0.25  78,346 tok/s
        val loss 0.7358  <- below unigram entropy
done: 1,228,800 tokens in 16s; best val 0.7358; unigram entropy 3.946; gate PASS
```

What in it is worth staring at. The first loss is $6.26$, against $\ln 512 = 6.24$: the
initialisation is doing what §2.5 said. The learning rate at step 0 is $1.5 \times
10^{-4}$, one-twentieth of peak, and reaches peak at step 20: warmup. The loss crosses
the unigram entropy of $3.95$ between steps 25 and 50 — from there on the model is using
context. It flattens at $0.74$, which is the synthetic corpus's own entropy given its
grammar: a template with eight names and eight animals has genuine randomness that no
model can predict, and $e^{0.74} \approx 2.1$ effective choices per token is about what
the templates leave open. The gradient norm falls from 0.9 to 0.25 as the model settles,
never approaching the clip at 1.0 — on a real corpus it will occasionally spike past it,
and that is what the clip is for. Throughput rises through the first steps as caches
warm and settles at 78k tokens per second, which for a 37k-parameter model on one core is
about $270{,}000 \times 78{,}000 \approx 2 \times 10^{10}$ FLOPs per second, a realistic
number for unoptimised CPU PyTorch.

## 10.5 The loop

`train.py` is the table made executable. Its shape is the classical loop — get a batch,
forward, backward, clip, step — with the three recipe-specific pieces shown here: the
decay split, the schedule, and the step with clipping.

```python
# AdamW with decay on every matrix (dim >= 2: weights, embeddings) and none on
# the one-dimensional norm gains.  (§10: what weight decay is and is not applied to.)
decay = [p for p in model.parameters() if p.ndim >= 2]
no_decay = [p for p in model.parameters() if p.ndim < 2]
opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay},
                         {"params": no_decay, "weight_decay": 0.0}],
                        lr=lr_peak, betas=(0.9, args.beta2), eps=1e-8)


def lr_at(step: int) -> float:
    """Linear warmup to lr_peak, then cosine decay to min_lr_frac * lr_peak."""
    if step < warmup:
        return lr_peak * (step + 1) / warmup
    progress = (step - warmup) / max(1, args.steps - warmup)
    return lr_peak * (args.min_lr_frac + (1 - args.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * progress)))
```

```python
for step in range(args.steps):
    for g in opt.param_groups:
        g["lr"] = lr_at(step)
    x, y = get_batch(train_data, B, cfg.context, rng)
    x, y = x.to(device), y.to(device)
    opt.zero_grad(set_to_none=True)
    if args.backward == "manual":            # the backward walk, by hand (backward.py)
        loss = loss_and_grads(model, x, y)
    else:                                    # PyTorch derives the same backward pass
        _, loss = model(x, y)
        loss.backward()
    gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
    opt.step()
    tokens_seen += B * cfg.context
```

`--backward manual`, the default, runs the backward walk step by step in `backward.py`.
`--backward autograd` hands the same job to PyTorch's `loss.backward()`; the two give the
same corrections to within five parts in ten million (`tests/test_backward.py`). The
16-bit `bfloat16` speed-up on NVIDIA hardware is used only with autograd; the hand-written
backward runs in 32-bit.

The loop evaluates on held-out windows every `eval_every` steps, keeps the checkpoint
with the best validation loss, and at the end prints the gate verdict. The three
exercise-6 switches — `--norm post`, `--no-rope`, `--no-causal` — set the corresponding
`Config` fields before the model is built and change nothing else, so that each breakage
is one flag against an otherwise identical run.

---

# 11. The traced pass

*Job in the spine: walk one real input through every file in the repository so that the
picture of §1, the mechanisms of §2–§10, and the code are visibly the same object.*

The input is the string `Once upon a time, there was a big fox named Max. Max had a`,
run through the smoke model trained in §10.4. Every number below was printed by the
code; shapes are given at every step and values where they say something.

```mermaid
flowchart LR
    TXT["text"] --> TK["tokeniser.py<br/>encode"]
    TK --> IDS["ids (1, 16)"]
    IDS --> EMB["model.py<br/>tok_emb"]
    EMB --> B0["Block 0<br/>norm → attn → add<br/>norm → ffn → add"]
    B0 --> B1["Block 1"]
    B1 --> NF["norm_f → lm_head"]
    NF --> LG["logits (1, 16, 512)"]
    LG --> SMP["sample.py<br/>sample_next"]
    SMP --> NID["next id"]
    NID --> DEC["tokeniser.py<br/>decode"]
    NID -. "cache.py: KVCache<br/>on the next step" .-> B0
```

**`tokeniser.py` — `Tokeniser.encode`.** The regular expression cuts the string into 16
chunks; each is looked up in the merge cache or reduced from bytes by replaying merges.
The result is 16 ids, and their pieces:

| ids | 284 | 283 | 257 | 279 | 44 | 280 | 265 | 257 | 363 | 420 | 282 | 321 | 46 | 321 | 429 | 257 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pieces | `Once` | `␣upon` | `␣a` | `␣time` | `,` | `␣there` | `␣was` | `␣a` | `␣big` | `␣fox` | `␣named` | `␣Max` | `.` | `␣Max` | `␣had` | `␣a` |

Every word is one token; `,` and `.` are raw bytes 44 and 46, never merged with anything
because the regular expression separates punctuation from words. Two tokens recur —
`␣a` at 257 and `␣Max` at 321 — and each occurrence will get a different vector once
attention has mixed in its context.

**`model.py` — `MiniGPT.forward`.** `idx` has shape $(1, 16)$: batch 1, $T = 16$. No
cache, so positions start at 0.

| step | file, function | output shape | value |
|---|---|---|---|
| embedding lookup | `tok_emb` | $(1, 16, 32)$ | row 0 begins $(-0.376, -0.026, 0.184, 0.299, \ldots)$; RMS 0.255 |
| rotary tables sliced | `self.cos[0:16]`, `self.sin[0:16]` | $(16, 8)$ each | 8 pairs for $d_h = 16$; frequencies $1, 10^{-0.5}, \ldots, 10^{-3.5}$ |
| block 0: `norm1` | `RMSNorm` | $(1, 16, 32)$ | each row rescaled to RMS 1, then gained |
| block 0: `wq`, `wk`, `wv` | `Attention.forward` | $(1, 2, 16, 16)$ each | 2 heads × 16 positions × $d_h = 16$ |
| block 0: `apply_rope` | `model.apply_rope` | $(1, 2, 16, 16)$ | $q$ and $k$ rotated; $v$ untouched |
| block 0: scores | `q @ k.transpose` $/ 4$ | $(1, 2, 16, 16)$ | $\sqrt{16} = 4$; masked with `tril(diagonal=0)` |
| block 0: weights, head 0, last query | `softmax` | row of 16 | 0.965 on `.` (position 12), 0.022 on `␣a`, 0.007 on the other `␣a`, 0.005 on `␣Max` |
| block 0: attention update | `wo` | $(1, 16, 32)$ | RMS 0.073 — small next to the stream's 0.255 |
| block 0: residual add | `x = x + attn(...)` | $(1, 16, 32)$ | |
| block 0: `norm2`, `ffn` | `FeedForward` | hidden $(1, 16, 64)$; out $(1, 16, 32)$ | update RMS 0.288 — four times the attention update |
| after block 0 | | | stream RMS 0.358 |
| block 1 | same | | attention update RMS 0.071; feed-forward 0.294; stream RMS 0.455 |
| `norm_f`, `lm_head` | tied to `tok_emb` | $(1, 16, 512)$ | logits at every position |

Three observations from the values. The stream's RMS grows from 0.255 to 0.455 across
two blocks, which is the §3 picture: every sub-block adds, nothing rescales. The
feed-forward updates are four times the attention updates in magnitude on this model,
consistent with where the parameters — and, per §2.4, most of what is learned — sit. And
the last position's head-0 attention in block 0 puts 96% of its weight on the full stop
at position 12: the head has learned that after `Max had a`, the most useful earlier
position is the sentence boundary, which in this corpus marks where the previous
sentence's pattern ended. Whether that is the head's "purpose" is an M9 question; that it
is what the weights do is a fact.

**`model.py` — the loss.** With targets equal to the input shifted by one (the last
target being the separator), `F.cross_entropy` over the 16 positions gives 1.282 nats.
Above the run's 0.74 because this prompt ends mid-sentence with a token — `␣a` — after
which the corpus is genuinely unpredictable: the next word is one of eight adjectives.

**`sample.py` — `sample_next`.** The last row of the logits, softmaxed, has this head:

| token | `␣small` | `␣red` | `␣big` | `␣blue` | `␣sad` |
|---|---|---|---|---|---|
| probability | 0.130 | 0.128 | 0.127 | 0.124 | 0.124 |

Eight adjectives at roughly $1/8$ each: the model has learned the template exactly and
is uncertain in exactly the way the data is. Greedy picks `␣small` by a margin of 0.002.
At $\tau = 0.8$, top-p $0.9$, the draw is a coin toss among the eight; top-p would cut
one of them, min-p at 0.1 none.

**`cache.py` and the loop.** `generate` prefills the 16 tokens into a `KVCache` of shape
$(2, 1, 2, 64, 16)$, filling 16 slots per layer, then decodes one token per step through
the cache with `diagonal = S - 1`. With `stop_id` set to the separator:

- greedy: `Once upon a time, there was a big fox named Max. Max had a small book in the garden. It was a happy day.<|eot|>`
- sampled ($\tau = 0.8$, top-p $0.9$, seed 3): `… Max had a big hat in the school. It was a red day. Sam wanted the ball. The dog ran`

**`tokeniser.py` — `decode`.** Each id's bytes are concatenated and decoded as UTF-8; the
separator id is rendered as its literal. The output is the strings above.

**`accounting.py`.** `describe` for this configuration reported 37,024 parameters, 20,640
non-embedding, and 90,112 forward FLOPs per token at context 64 — of which 32,768, more
than a third, is the output head, because at $d = 32$ the $2Vd$ term is not small. The
model allocated exactly 37,024. The ratio of measured throughput to the FLOP count gave
§10.4 its $2 \times 10^{10}$ FLOPs per second.

That is every file, in the order the data passes through them, on a model whose every
number can be recomputed by hand. The reference configuration differs from this one only
in the values of six integers in `Config`.

**Consolidation.** Carry forward: the pipeline of §1 and the code are the same object —
tokenise, embed, blocks that add to the stream, head, sample, decode — and the two
quantities to watch in any trace are the stream's growing scale across blocks and the
relative size of attention and feed-forward updates. Scaffolding: the specific values,
which belong to one trained smoke model and one prompt.

---

# Common misconceptions

Errors competent people make on first contact with this material, stated generally, with
the correction.

**Tokenisation is preprocessing.** It fixes what the model can represent at all. The
model's behaviour on arithmetic, spelling, code whitespace and non-English text is set by
the dictionary before training begins (§4.5).

**The model sees characters.** It sees tokens, and a token is an atom to it. Character
facts about a token — how many letters, which letters — are available only if memorised
about that specific token (§4.5).

**A bigger vocabulary is free.** It costs $Vd$ parameters per table, $2Vd$ FLOPs per
generated token, and poorly trained tail entries; it buys shorter sequences. The trade
is worth it at large $d$ and not at small (§4.4).

**Attention is where the parameters are.** Two-thirds to three-quarters of a block's
parameters are in the feed-forward sub-block (two-thirds at $d_{\text{ff}} = \tfrac{8}{3}d$,
three-quarters at $4d$), and at short context the same share of its FLOPs. Attention is where
the *sequence-length-dependent* cost is (§2.6).

**Depth is a chain of transformations.** Under pre-norm, the output is the embedding plus
a sum of $2L$ additive writes; sub-blocks read a shared channel and are only as serial as
their read/write subspaces force them to be (§3).

**The residual connection is a training trick.** It is the architecture: it is the
channel every component communicates over, and it is why deleting a block degrades
gracefully and why interpretability can ask what a head writes (§3).

**Post-norm is the original, so it is safe.** It severs the direct path at every block and
requires warmup to train at depth; every model in use since 2020 is pre-norm (§2.5,
§10.3).

**RoPE extrapolates because it encodes relative position.** Relative position is what
it encodes; extrapolation still fails, because the slow pairs' angles past the training
length were never seen. The fix is a recipe, not the mechanism (§5.5).

**Decoding settings are cosmetic.** They reshape the distribution the answer is drawn
from and move measured accuracy by amounts comparable to some fine-tuning stages, in both
directions. A benchmark number includes its sampling settings (§6.5).

**Min-p is strictly better than top-p.** It is different: it cuts relative to the head
rather than by mass, which is better on flat distributions and more permissive on
peaked ones. The measured gain over a tuned top-p is `[CONTESTED]` (§6.3–6.4).

**The KV cache is an optimisation.** It is the reason generation is affordable at all —
several hundred times cheaper than recomputation over a thousand tokens — and its memory
is the reason two attention variants exist. It is a first-class cost, not an
implementation detail (§7).

**A decode step is compute-bound.** It reads every weight and the whole cache to produce
one token; its time is bytes moved divided by bandwidth — at batch sizes below the
accelerator's ridge point. Batching makes the weight reads shared: above the ridge-point
batch (about 295 sequences at 16-bit on an H100, derived in M5) the weight-reading part of
the step becomes compute-bound, while the cache-reading part stays bandwidth-bound at any
batch, because each sequence reads its own cache. That is why cache size, not FLOPs,
drives the attention-variant lineage (§7.2).

**Mixture-of-experts makes models cheaper.** It makes *compute* cheaper per parameter by
spending *memory*. Total parameters set the memory, active parameters set the FLOPs, and
serving needs all of the former resident (§9.3).

**"6N" is the training cost.** It is the training cost of the linear layers. Attention
adds a term linear in context that reaches 8–15% at 8k and dominates at 128k (§2.6).

**Warmup is a nicety.** Adam's moment estimates are wrong for the first steps and the loss
surface at initialisation is sharp; skipping warmup on a deep post-norm stack diverges,
and on a pre-norm stack costs a worse basin (§10.3).

**Weight decay applies to all parameters.** Applied to the norm gains it shrinks the
signal; every published recipe exempts one-dimensional parameters (§10.3).

**Batch size counts sequences.** It counts tokens; a sequence is its context length's
worth of examples, and the published recipes are quoted in tokens per step (§10.3).

**An embedding is an embedding.** The token embedding here is a lookup table trained
through the language-modelling loss and tied to the output head; it shares only a name
with the word vectors of 2013. A retrieval embedding (M10) is a different object again,
but it can share more than the name with this chapter's model: current retrieval
encoders built from language models take the final hidden state at one position (an
appended end-of-sequence token) of a decoder like this one as the text's vector. What
differs is the training objective (contrastive, on pairs of related texts), the pooling,
and therefore the geometry.

---

# Summary

1. A decoder-only transformer is a loop: tokenise, embed, pass one vector per position
   through $L$ identical blocks that add to a shared residual stream, unembed to logits,
   sample, append, repeat.
2. A block is attention (the only place positions interact: a learned, content-addressed
   weighted mixture of earlier positions) plus a feed-forward sub-block (the only place
   with substantial non-linear capacity, holding two-thirds to three-quarters of the
   block's parameters), each
   wrapped as normalise-compute-add.
3. The causal mask makes training on a whole sequence at once honest: with it, one
   parallel pass gives the same predictions as $T$ prefix passes, and the model trained
   is the model that runs.
4. Parameters are $Vd + L(2d^2 + 2dgd_h + 3dd_{\text{ff}} + 2d) + d$; the formula with
   four switches reproduces GPT-2 small's 124,439,808 and DeepSeek-V3's 671B/37B exactly.
5. Training costs about $6N$ FLOPs per token plus an attention term of $6LSd$ averaged
   over a sequence of length $S$, which adds 8–15% at 8k context and dominates at 128k.
6. Under pre-norm the output is the embedding plus $2L$ additive writes; heads read and
   write low-rank slices of the stream, feed-forward sub-blocks read and write all of
   it, and depth adds writers rather than lengthening a chain.
7. Byte-pair encoding is a compression dictionary learned by merging frequent adjacent
   pairs within regex-defined chunks; its size trades sequence length against table
   size, and its shape causes the model's failures on digits, characters, whitespace and
   non-English text.
8. Attention is permutation-equivariant; rotary position injects order by rotating $q$
   and $k$ by position-proportional angles at $d_h/2$ frequencies, so that scores depend
   only on distance; it fails past the training length because the slow pairs reach
   angles never seen.
9. Greedy decoding loops and pure sampling derails on the tail; temperature reshapes the
   tail, top-k and top-p cut it by count or mass, min-p cuts it relative to the head,
   penalties act on history; the settings are part of any measured result.
10. The KV cache stores every past position's keys and values at every layer, is
    $2Lgd_hSBb$ bytes, and saves a factor of order $T/2$ in arithmetic over a
    $T$-token generation; a decode step's time is set by bytes read, not FLOPs.
11. MQA, GQA and MLA reduce the per-token cache quantity $2gd_h$ by factors of $h$,
    $h/g$, and $2hd_h/(d_c + d_h^R)$ — 32×, 4×, and 57× on the models discussed — and
    exist for no other reason.
12. Sliding-window, linear and state-space alternatives bound attention's cost by giving
    up exact recall; hybrids keep a minority of full-attention layers for recall; the
    2026 lineage compresses the sequence axis and selects sparsely.
13. Mixture-of-experts replaces one feed-forward sub-block with $E$ experts of which $k$
    run per token; FLOPs follow the active count, memory the total, and routing
    collapses without a balancing mechanism.
14. The recipe is AdamW with $\beta_2 = 0.95$, decay 0.1 on matrices only, warmup then
    cosine to 10%, clip at 1.0, batch in tokens, initialisation at 0.02 scaled by
    $1/\sqrt{2L}$ on output projections; loss starts at $\ln V$ and the first meaningful
    milestone is the corpus's unigram entropy.

---

# Reading

Ordered by value. Each entry: what to extract, length, and whether it is needed before
the exercises. Every URL was resolved before inclusion.

* Ashish Vaswani et al., *Attention Is All You Need*, 2017 —
  https://arxiv.org/abs/1706.03762
  * Read at implementation depth this time: sections 3.1–3.5 against `model.py`, noting
    every place the 2017 design differs from the one built here (post-norm, sinusoidal
    position, biases, ReLU, an encoder). About an hour. Not needed before the exercises;
    needed before claiming to know the paper.
* Nelson Elhage et al., *A Mathematical Framework for Transformer Circuits*, 2021 —
  https://transformer-circuits.pub/2021/framework/index.html
  * The residual-stream framing of §3 at its source, and the QK/OV factorisation. Read
    through the section on one-layer models; stop before induction heads, which are M9.
    About ninety minutes. Not needed before the exercises.
* Jianlin Su et al., *RoFormer: Enhanced Transformer with Rotary Position Embedding*,
  2021 — https://arxiv.org/abs/2104.09864
  * Section 3.2–3.4: the derivation that §5.3 compressed, and the long-term decay
    property. Thirty minutes. Useful before exercise 3.
* Joshua Ainslie et al., *GQA: Training Generalized Multi-Query Transformer Models from
  Multi-Head Checkpoints*, 2023 — https://arxiv.org/abs/2305.13245
  * Figure 2 and the quality-versus-speed tables; note that the paper's GQA models are
    *converted* from multi-head checkpoints with 5% additional training, which is a
    different claim from training GQA from scratch. Twenty minutes. Useful before
    exercise 2.
* DeepSeek-AI, *DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts
  Language Model*, 2024 — https://arxiv.org/abs/2405.04434
  * Section 2.1 is the multi-head latent attention derivation, including the decoupled
    rotary key that §7.4 described; section 2.2 the fine-grained expert and shared-expert
    design of §9. Forty-five minutes. Needed before exercise 2 for the MLA cache count.
* DeepSeek-AI, *DeepSeek-V3 Technical Report*, 2024 — https://arxiv.org/abs/2412.19437
  * Sections 2 and 4.2 for the configuration §9.3 counted and the auxiliary-loss-free
    balancing; section 3 (infrastructure) belongs to M3. An hour for those sections.
    Not needed before the exercises.
* Ari Holtzman et al., *The Curious Case of Neural Text Degeneration*, 2019 —
  https://arxiv.org/abs/1904.09751
  * Figure 1 and section 3: the degeneration-versus-incoherence argument of §6.2 and the
    case for truncating by mass. Twenty minutes. Useful before exercise 5.
* Minh Nhat Nguyen et al., *Turning Up the Heat: Min-p Sampling for Creative and Coherent
  LLM Outputs*, 2024 (International Conference on Learning Representations, 2025) — https://arxiv.org/abs/2407.01082
  * The mechanism and the claimed high-temperature gains. Then read the critique,
    *Min-p, Max Exaggeration* (2025) — https://arxiv.org/abs/2506.13681 — against it, and
    decide which measurement exercise 5 should replicate. Forty minutes for both. Useful
    before exercise 5.
* Andrej Karpathy, *nanoGPT*, 2022– — https://github.com/karpathy/nanoGPT
  * Read `model.py` only after `minigpt`'s is understood: it is GPT-2's architecture
    (post-2017 conventions, learned positions, biases) in about the same number of lines,
    and the differences are the list of design decisions this chapter made. Thirty
    minutes. Not needed before the exercises.
* DeepSeek-AI, *DeepSeek-V4: Towards Highly Efficient Million-Token Context
  Intelligence*, 2026 — https://arxiv.org/abs/2606.19348
  * Optional. Section 2.3 for the compressed-sparse and heavily-compressed attention that
    §7.4 and §8.2 pointed at. Vendor account of a design three months old; read it as
    such. Thirty minutes.

---

# Objectives coverage

| # | Objective | Section that discharges it |
|---|---|---|
| 1 | Implement a decoder-only transformer in raw PyTorch and train it to a target loss on one accelerator | Forward and backward walks; §2 (block, code), §10 (recipe, loop, measured run), §11 (traced pass); Stages 2–6 of the lab guide |
| 2 | Derive parameter count and FLOPs per token as closed-form functions of the config, and validate against real configs | §2.6 (derivation; exact validation on `minigpt` and GPT-2 small), §9.3 (extension to MoE; validation on DeepSeek-V3) |
| 3 | Explain the residual stream as a communication channel, and what heads and feed-forward blocks read from and write to it | §3.1–3.3 |
| 4 | Implement a KV cache, derive its memory footprint, and show why grouped-query and latent attention exist as a consequence | §7.2 (cache, code), §7.3 (footprint), §7.4 (variants as bytes arguments), §7.5 (walkthrough) |
| 5 | Explain rotary position embedding mechanically and why it extrapolates poorly | §5.3 (mechanism and derivation), §5.4 (numbers), §5.5 (failure) |
| 6 | Explain MoE routing, and why sparsity changes the memory-versus-compute tradeoff | §9.2 (router, balancing), §9.3 (accounting and the tradeoff) |
| 7 | State what state-space models and hybrids buy and give up versus attention | §8.2–8.3 |
| 8 | Train a BPE vocabulary on a corpus, and explain how tokenisation causes specific downstream failures | §4.2–4.3 (algorithm, code, hand example), §4.5 (failures); Stage 1 |
| 9 | Implement the generation loop, and explain what temperature, top-k, nucleus and min-p each do to the distribution — which failure each fixes and introduces | §6.1 (loop, code), §6.2 (the two failures), §6.3 (levers, code, table), §6.4 (numbers) |

---

# Sources and numbers

| Number or claim | Value | Source | Date | Boundary and caveats |
|---|---|---|---|---|
| GPT-2 small parameter count | 124,439,808 | Radford et al., *Language Models are Unsupervised Multitask Learners*, 2019; the `gpt2` checkpoint as distributed | 2019 | Includes the 1024×768 learned position table and all biases; tied head |
| GPT-2 configuration | $V = 50{,}257$, $d = 768$, $L = 12$, $h = 12$, $d_{\text{ff}} = 3072$, context 1024 | same | 2019 | |
| DeepSeek-V3 configuration | $d = 7168$, $L = 61$, $h = 128$, $d_h = 128$, $d_c = 512$, $d_h^R = 64$, 256 routed + 1 shared experts of width 2048, $k = 8$, dense $d_{\text{ff}} = 18{,}432$ in layers 1–3, $V = 129{,}280$ | DeepSeek-V3 Technical Report, arXiv 2412.19437, §4.2; Hugging Face `configuration_deepseek_v3.py` | Dec 2024 | Vendor report; counts reproduced here to 670.9B / 37.4B; published figures 671B / 37B exclude the multi-token-prediction module |
| DeepSeek-V3 MLA cache ratio | 576 numbers per token per layer; 57× vs multi-head | derived from the configuration above | | Assumes multi-head at the same $h$, $d_h$ |
| Llama-3-8B configuration | $d = 4096$, $L = 32$, $h = 32$, $g = 8$, $d_h = 128$, rotary base 500,000 | Meta, *The Llama 3 Herd of Models*, 2024; model config as distributed | Jul 2024 | Used only for the cache-size table in §7.3 |
| Cache sizes, §7.3 | 12.6 MB; 4.3 GB; 17.2 GB | computed from $2Lgd_hSBb$ | | 32-bit for `minigpt`, 16-bit for Llama |
| Vocabulary sizes | GPT-2 50,257; GPT-4 generation ≈100k; Llama 3 128,256; DeepSeek-V3 129,280 | the respective model configurations | | "≈100k" for the GPT-4 family is the cl100k tokeniser's 100,277 |
| BPE origin | 1994 | Gage, *A New Algorithm for Data Compression*, C Users Journal | 1994 | Applied to subword tokenisation for language by Sennrich et al., 2016 |
| Min-p gains | consistent gains at high temperature | Nguyen et al., arXiv 2407.01082 | 2024–25 | `[CONTESTED]` by arXiv 2506.13681, 2025, under matched tuning |
| Sampling settings move benchmark accuracy by "several points" | `[ESTIMATE]` | vendor model cards' recommended temperatures; the min-p paper's tables | 2024–26 | Direction and magnitude are task-dependent; exercise 5 measures on `minigpt` |
| Mistral 7B sliding window | 4,096 | Jiang et al., *Mistral 7B*, arXiv 2310.06825 | 2023 | |
| Mixtral 8×7B total/active | 46.7B / 12.9B | Jiang et al., *Mixtral of Experts*, arXiv 2401.04088 | 2024 | Ratio 3.6 |
| Switch auxiliary loss | $\alpha E \sum_i f_i P_i$ | Fedus et al., *Switch Transformers*, arXiv 2101.03961 | 2021 | $\alpha$ of order $10^{-2}$ per the paper |
| DeepSeek-V4 efficiency claims | 27% of FLOPs, 10% of cache vs V3.2 at 1M context; V4-Pro 61 layers, $d = 7168$ | arXiv 2606.19348; HF model card | Apr–Jun 2026 | Vendor claims, three months old, no independent replication cited |
| Hybrid decode speedups | "several times" `[ESTIMATE]` | Jamba (arXiv 2403.19887), Nemotron-H technical report | 2024–25 | Vendor measurements at long context; varies with the cheap-to-full layer ratio |
| Recipe values | table in §10.2 | GPT-3 paper (arXiv 2005.14165) table 2.1; *Llama 2* and *Llama 3* papers; nanoGPT defaults; TinyStories-33M model card (lr $5\times10^{-4}$, wd 0.1, $\beta_2 = 0.95$) | 2020–24 | `minigpt`'s own peak rates are `[ESTIMATE]`, tuned on the smoke path only |
| Smoke run | 0.7358 val loss, 78k tok/s, 16 s | measured in-container, 1 CPU core, torch 2.14.0 | Sep 2026 | Synthetic corpus; not comparable to TinyStories losses |
| TinyStories V2 | 2.23 GB train, GPT-4-only stories, Community Data License Agreement (CDLA) Sharing 1.0 | Hugging Face `roneneldan/TinyStories` file listing | 2023 | The full repository is 7.6 GB; only two files are fetched |
| enwik8 | 100,000,000 bytes; 36.4 MB zipped | mattmahoney.net/dc/textdata.html | | |
| Expected TinyStories losses | 2M: 1.8–2.2; 20M: 1.2–1.6 nats | `[ESTIMATE]` extrapolated from the TinyStories paper's models | | To be replaced by Stage 6's measurement |

---

# Next chapter

**M3 — Pretraining.** This chapter built one model and trained it once at a scale where
nothing is hard; M3 trains it four times at four sizes on a real web corpus, fits a
scaling law to the results, and predicts a fifth run before running it — which is
possible only because the parameter count, FLOPs per token, and batch-in-tokens
accounting of §2.6 and §10 are now derivations rather than numbers.
