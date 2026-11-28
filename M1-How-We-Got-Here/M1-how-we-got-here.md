# Everything You Need to Know About AI in 2026
## Chapter 1 — How We Got Here

*Complete chapter.*

---

Artificial intelligence (AI) has had roughly five distinct theories of what
intelligence requires, and each one built the systems its theory implied. Rules,
then hand-encoded knowledge, then statistical learning from data, then learned
representations, then prediction of text at scale. Four of the five ran out of road
in a way that was visible at the time, and each left one durable thing behind. This
chapter follows that chronology from 1956 to the present, and then makes an argument
about it: the discontinuities of the last fifteen years were not caused by better
ideas. Convolutional networks, attention, and the idea of scaling were all available
years before they worked. Each began working when four material conditions arrived
together — available compute, a data supply, a method that converts compute into
capability, and an ecosystem that makes the method cheap to run. Those four
conditions, not the architectures, are the instrument this chapter is trying to hand
over.

**Why this matters.** Every current development is presented as an insight, because
insight is what gets written up and funded. Placing a development correctly means
asking which of the four conditions changed and when — a question that usually has a
dull, checkable answer, and that predicts what happens next far better than the
insight framing does. Without the chronology, current AI news arrives as a stream of
unrelated surprises, and the standard mistakes follow: treating a rediscovered idea
as new, treating a scaling result as an algorithmic one, and expecting the next
capability to arrive from the same direction as the last.

**What you will be able to do**

1. Narrate the chronology from the 1950s to now: name each era, what it believed
   intelligence required, what its systems could do, and what ended it.
2. Explain what happened in 2012 and why deep learning worked then and not in 1990.
   The answer is not a better idea.
3. Explain the 2014 → 2017 transition: the encoder-decoder bottleneck, what Bahdanau
   attention did about it, and what the transformer added beyond attention — each in
   terms of what it did and what it cost.
4. Explain each discontinuity since 2017 — scale, in-context learning,
   instruction-following, reasoning, agents — saying what changed, what caused it,
   and what it made possible.
5. Name the recurring drivers behind those discontinuities, and use them to place any
   current development in the story.

**Prerequisites.** Chapter 0. The eleven-layer stack from Chapter 0 is used here without
re-explanation, because the argument of section 7 is partly about which
layer each driver operates on.

**Scope boundary.** This chapter contains no equations and no derivations. Every
mechanism is described by what it does and what it costs, and handed off:

- Attention arithmetic, causal masking, positional encoding, tokenisation, sampling —
  **M2**.
- Scaling laws as a fitted relationship, and the dispute about the original fit —
  **M3**.
- Instruction tuning, preference optimisation, verifiable-reward reinforcement
  learning, distillation as a method — **M4**.
- Why generation is expensive, and the prefill-versus-decode split — **M5**.
- What spending compute at inference time buys, and where it stops paying — **M6**.
- Whether any of the benchmark numbers quoted anywhere mean what they appear to —
  **M7**.
- Agent harnesses, tool loops, and reliability measurement — **M8**.
- The 2025–2026 safety and security incident record — **M9**.
- Capital, datacenters, and the economics of the buildout — **M12**.
- Per-lab strategy, the open-weight ecosystem's structure, export controls — **M13**,
  **M15**.

---

# The short version

```mermaid
flowchart LR
    A["Rules<br/>1956-1974"] --> W1["Winter I<br/>1974-1980"]
    W1 --> B["Hand-encoded knowledge<br/>1980-1987"]
    B --> W2["Winter II<br/>1987-1993"]
    W2 --> C["Learning from data<br/>1990s-2010"]
    C --> D["Learned features<br/>2012-2017"]
    D --> E["Prediction at scale<br/>2017-2022"]
    E --> F["Usable behaviour<br/>2022-2024"]
    F --> G["Inference compute and tools<br/>2024-2026"]
```

For about fifty years, the field kept answering one question: what does intelligence
require? The first answer was rules — that thinking is symbol manipulation, so a
machine that manipulates symbols correctly will think. It produced systems that could
prove theorems and plan in tidy invented worlds, and could not step outside them. The
second answer was knowledge — that general reasoning was the wrong target and what
experts really have is a large pile of domain-specific rules. That produced the first
commercially valuable AI systems and then stalled, because every rule had to be
extracted from a human being one at a time. The third answer was data: stop encoding
the rules, estimate them from examples. That one worked, quietly and durably, and
became ordinary industrial practice.

The fourth answer was that humans should stop designing the features too, and let the
model learn those from data as well. This idea was not new in 2012 — it had been
around since the 1980s and had been losing bake-offs for two decades. What changed
was not the idea. A large labelled dataset existed, graphics hardware built for video
games turned out to fit the computation, and the software to program that hardware
had matured. Given all three, the old idea won a competition by a margin that ended
the argument.

The fifth answer, which is the current one, is that predicting the next piece of text
over a very large amount of text produces something general. Getting there took one
architectural change in 2017, and the important thing about that change was not the
mechanism it introduced but the one it removed. Deleting the sequential dependency
from the model meant a whole sequence could be processed at once, which converted
training from a problem of waiting into a problem of buying — and buying is a problem
that scales.

Everything after 2017 follows a repeated shape. Something becomes affordable, a
method appears that turns the newly affordable thing into capability, and the
capability arrives looking like a discovery. Scale, then usability, then reasoning,
then agents. In each case the idea was older than the result. That observation
generalises into four recurring drivers, and the chapter's final claim is that they
explain the trajectory better than the architectures do — a claim with a real
counterargument, which is also given.

---

# The timeline

Every section below refers back to this table. Dates are approximate and the
boundaries are arguments rather than facts; the eras overlap at their edges, and the
last three have not ended.

| Era | Dates | Intelligence was thought to require | Representative systems | What ended it |
|---|---|---|---|---|
| Symbolic AI | 1956–1974 | Manipulating symbols according to explicit rules | Logic Theorist, General Problem Solver, SHRDLU | Combinatorial explosion; results confined to invented micro-worlds; funding withdrawn after the 1973 Lighthill report |
| First winter | 1974–1980 | — | — | — |
| Expert systems | 1980–1987 | A large body of hand-encoded domain knowledge | DENDRAL, MYCIN, XCON | The knowledge-engineering bottleneck; brittleness outside the rule set; collapse of the specialised hardware market in 1987 |
| Second winter | 1987–1993 | — | — | — |
| Statistical machine learning | 1990s–2010 | Learning a decision rule from data, over human-designed features | Support vector machines, hidden Markov model speech systems, boosted trees | Did not end — absorbed. Its ceiling was that a person designed the features |
| Deep learning | 2012–2017 | Learning the features from data as well | AlexNet, sequence-to-sequence translation | Did not end — its scope widened |
| Pretraining and scale | 2017–2022 | Predicting text over a very large corpus | GPT-1, GPT-2, GPT-3 | Did not end — capability outran usability |
| Alignment to use | 2022–2024 | Training the behaviour, not just the capability | InstructGPT, ChatGPT | Did not end |
| Reasoning and agents | 2024–2026 | Compute spent at inference, verifiable tasks, tools in a loop | Reasoning models, coding agents | Current |

---

# 1. Before 2010: three ideas about what intelligence is

**The picture.** The field's first fifty years contain three serious answers to the
question of what intelligence requires: rules, knowledge, and data. Each answer
determined what its era built, and each era's systems determined how it failed. Two
of those failures were severe enough to cut off funding for years at a time. Running
underneath all three was a fourth position — neural networks — which was never
dominant, kept losing to the alternatives, and was generally believed to be losing
for theoretical reasons. It was not. That misdiagnosis is the reason this section
exists.

There is no mechanism in this section. Nothing before 2010 needs to be understood
mechanically to follow the rest of the chapter; what needs to be understood is the
pattern of commitment and collapse.

## 1.1 Rules

The 1956 Dartmouth workshop that named the field proceeded on a specific conjecture,
later stated formally by Newell and Simon as the physical symbol system hypothesis: a
system that manipulates symbols according to rules has the necessary and sufficient
means for general intelligent action. If that is true, then intelligence is a
programming problem, and the work is to find the right rules and the right search
over them.

The systems that followed were genuinely impressive within their domains. Logic
Theorist proved theorems from *Principia Mathematica*. General Problem Solver
separated a domain-independent reasoning engine from the domain description, which is
still a good idea. SHRDLU held a coherent conversation about a world of coloured
blocks, resolving pronouns and answering questions about its own past actions.

Two things ended it. The first is structural: search spaces grow faster than search
can cover them, and no amount of engineering closes a gap that widens exponentially
with problem size. The second is that the micro-worlds did not extend. A system that
reasons about eight blocks does not become a system that reasons about a warehouse by
adding blocks — the representation itself has to be hand-built for each new domain,
and the real world does not come pre-formalised.

The funding consequence was concentrated. In 1973 the UK Science Research Council
published a review by James Lighthill concluding that AI had failed to deliver
anything beyond toy domains and showed no sign of doing so. British academic AI
funding was largely withdrawn. The US Defense Advanced Research Projects Agency
(DARPA) had cut its speech-understanding programme on similar grounds. The period
from roughly 1974 to 1980 is the first AI winter.

What survived: search. Heuristic search, planning, and constraint satisfaction became
permanent tools, and they are still what a chess engine and a route planner are made
of.

## 1.2 Knowledge

The diagnosis after the first winter was that general reasoning had been the wrong
target. What a human expert has is not a superior inference engine but a very large
quantity of specific knowledge. Encode enough of it, and the reasoning required is
shallow.

This was correct enough to produce the field's first commercial success. DENDRAL
inferred molecular structures from mass spectrometry data. MYCIN diagnosed bacterial
infections and recommended antibiotics, and in evaluation performed comparably to
physicians. XCON, deployed at Digital Equipment Corporation from 1980, configured
customer orders for VAX minicomputers — a tedious, error-prone task that the system
did reliably, and which was reported at the time to save the company tens of millions
of dollars a year. `[ESTIMATE]` That number comes from contemporary trade accounts
rather than audited disclosure, and it is the figure that drove a decade of corporate
investment.

Governments treated the approach as strategic. Japan's Fifth Generation Computer
Systems project ran from 1982 to 1992 with the explicit goal of building
knowledge-processing machines, and the United States and United Kingdom launched
programmes partly in response.

Three things ended it, and the first is the one worth remembering. The
knowledge-engineering bottleneck: every rule had to be elicited from a human expert,
by hand, one at a time, by a specialist trained to do the eliciting. The cost of
coverage scaled linearly with the number of rules while the value of coverage did
not, because the last rules cover the rarest cases. Second, the systems were brittle
in a specific way — inside the rule set they were expert, and one step outside it
they produced confident nonsense with no signal that they had left their competence.
Third, the commercial trigger: these systems ran on specialised Lisp workstations,
and in 1987 that market collapsed when general-purpose workstations became both
cheaper and faster. The second winter runs from roughly 1987 to 1993.

What survived: the practice of scoping a system to a domain where it can be
evaluated, and the recognition that knowing when a system is outside its competence
is a separate problem from making it competent. Both are live problems in 2026.

## 1.3 Data

The third answer avoided the bottleneck entirely: do not encode the rules, estimate
them from labelled examples. This is the material already familiar to anyone with a
statistics or machine learning background — support vector machines and kernel
methods, hidden Markov models for speech, boosted decision trees, graphical models,
the whole apparatus of cross-validation and regularisation.

It is the one era on the timeline with no ending, because it did not fail. It worked,
became industrially ordinary, and is still the correct answer to a large fraction of
prediction problems. What it had was a ceiling rather than a wall: a human chose the
features. Performance on a vision or speech task was mostly a function of how good
the hand-designed feature extractor was, and improving the extractor was slow,
domain-specific, expert work. The learning algorithm was rarely the binding
constraint.

## 1.4 The minority position, and why it kept losing

Neural networks were present throughout and dominant in none of it. Backpropagation
was applied to multilayer networks in 1986. LeNet-5 was reading handwritten cheques
commercially by the late 1990s. The ideas that would win in 2012 — layered
representations learned end to end, convolution for images, gradient descent on a
non-convex objective — were all published and available.

They lost bake-offs to support vector machines for two decades, and the field had an
explanation for why. The explanation was theoretical: the objective is non-convex, so
there are no optimisation guarantees; training is unstable and requires unprincipled
tuning; the methods with proofs behind them should be preferred. This was the
respectable position, and a competent researcher in 1998 holding it was not being
foolish.

It was also the wrong diagnosis, and the evidence is quantitative. Before 2010, the
compute used to train notable machine learning systems doubled roughly every 20
months, which is not a research trend at all — it is hardware price-performance,
tracking Moore's law. Nothing available to a well-funded 1998 laboratory could have
trained a network large enough, on a dataset large enough, to demonstrate what those
networks could do. The idea was not failing. It was being tested at a scale where it
had nothing to show.

**Closing the loop.** The picture said each era's theory determined its systems and
its systems determined its failure, which held. The detail adds one thing the picture
did not: the field's account of *why* neural networks were losing was an account
about mathematics, and the binding constraint was material. Section 2 shows what
happened when the material constraint lifted, and section 7 argues that this pattern
is the norm rather than a single historical curiosity.

---

# 2. 2010–2014: the empirical turn

Section 1 established that neural networks were a live idea losing on resources while
the field believed they were losing on theory. This section shows the moment the
resources arrived, and tests that explanation by asking what would have happened had
the same idea been tried twenty years earlier.

**The picture.** Between roughly 2009 and 2012, three things arrived within a few
years of each other: a labelled dataset far larger than anything previously
available, hardware built for video games that happened to fit the computation
exactly, and software mature enough that a graduate student could program that
hardware. A model architecture from the 1980s was then applied to a public
competition and won by a margin large enough that argument stopped. None of the three
arrivals was an idea about intelligence. All three were infrastructure.

Mechanisms in this section are named and dated, not explained. Each one has an owning
chapter.

## 2.1 The dataset

ImageNet, released in 2009, provided about 1.2 million labelled training images
across 1,000 categories, together with an annual competition — the ImageNet Large
Scale Visual Recognition Challenge (ILSVRC) — that made progress public and
comparable. Both halves mattered. The scale made it possible for a model with many
parameters to be fitted without immediately memorising the training set, and the
competition made improvement legible to people outside the group claiming it.

It is worth noticing what building ImageNet actually was: a large, unglamorous,
expensive labelling exercise. The precondition for the deep learning era was not a
theoretical advance. It was a few years of paying people to annotate photographs.

## 2.2 The result

In 2012, AlexNet — Krizhevsky, Sutskever and Hinton — won ILSVRC with a top-5 error
rate of 15.3%, against 26.2% for the second-place entry. The margin is the point. The
gap between first and second place that year was larger than the total progress of
the preceding several years, which is what made the result impossible to dismiss as
tuning.

The network had about 60 million parameters and was trained on two consumer graphics
cards over about five to six days.

What was new in it, mechanically: very little. Convolutional layers dated to the
1980s and had been used commercially since the 1990s. Backpropagation dated to 1986.
The genuinely useful contributions were engineering ones — rectified linear units as
the activation function, dropout as a regulariser, aggressive data augmentation, and
an implementation split across two graphics processing units (GPUs) because the model
did not fit in the memory of one. That list is named here and explained nowhere; the
architecture family belongs to prior coursework and the successor architecture to M2.

## 2.3 The counterfactual: the same idea in 1990

This is the test. The claim in section 1 was that neural networks lost on resources
rather than merit. If that is right, transplanting AlexNet's design to 1990 should
fail for material reasons that can be named individually.

**Remove the dataset.** Nothing at ImageNet's scale existed, and nothing close to it.
A network with 60 million parameters fitted to the labelled datasets of 1990 —
thousands of images, not millions — memorises them. The result would have been read,
correctly, as confirmation that these models overfit.

**Remove the hardware.** A 2012 consumer graphics card delivered on the order of a
trillion floating-point operations per second. A high-end 1990 workstation delivered
on the order of tens of millions. That is four to five orders of magnitude, before
accounting for the fact that AlexNet used two cards for nearly a week. `[ESTIMATE]`
The same training run would have taken a 1990 machine somewhere between decades and
centuries, which is not a long experiment but an impossible one.

**Remove the tooling.** GPUs are not automatically usable for general computation.
CUDA — Compute Unified Device Architecture, NVIDIA's general-purpose GPU programming
platform — was released in 2007. Before it, extracting general computation from
graphics hardware meant expressing the problem as a graphics operation, which was
specialist work. CUDA is the reason a small academic group could attempt this at all
rather than a hardware laboratory.

Each removal is independently fatal, and none of them is an idea. That is the
strongest single piece of evidence for the argument this chapter closes with, and
exercise 2 asks for the same analysis run on 2017 instead of 1990.

## 2.4 The signal from language

The 2012 result was about images. The first indication that the same approach would
reach language came from word embeddings — word2vec in 2013, GloVe in 2014. Named,
not explained.

What they showed: representations learned from raw text, with no labels at all,
carried usable structure. Words with related meanings ended up near each other, and
certain relationships appeared as consistent directions in the space. That was the
first concrete evidence that the supervision signal for language might be sitting
inside unlabelled text, which is the entire premise of everything after 2017.

Two boundary notes. First, on scale: training word2vec is estimated to have taken on
the order of 3 × 10¹⁶ floating-point operations, which is roughly a billionth of a
current frontier training run. The distance covered in thirteen years is easier to
hold with that anchor in place than as an abstraction.

Second, on vocabulary, because this is a term that later means three different
things. An embedding in the 2013 sense is one fixed vector per word type, learned
once and looked up thereafter. The internal representation running through a
transformer is a different object that shares the name, and a retrieval encoder
trained to place related documents near each other is a third. M2 and M10 separate
them properly; in this chapter the word always means the 2013 sense.

**Closing the loop.** The picture said three pieces of infrastructure arrived
together and an old idea won. The detail refines that in one way worth carrying
forward: the three were not equally visible. The dataset and the hardware are
routinely credited, and the tooling almost never is — but removing CUDA from 1990
kills the result just as cleanly as removing ImageNet does. Ecosystem maturity is a
driver that hides, and section 7 gives it equal billing with the other three for
exactly this reason.

---

# 3. 2014–2017: fixing the bottleneck

Section 2 established that vision moved when data, hardware and tooling arrived, and
that language showed early signs of being tractable the same way. Language did not
follow immediately, because it had a structural problem that images did not. This
section is that problem and the fix, and it is where the chapter's technical depth
begins.

**The picture.** To translate a sentence, the standard neural design of 2014 read the
entire source sentence into a single fixed-size vector, then generated the
translation out of that vector alone. The vector was the same size whether the
sentence was four words or forty, so it was a fixed budget for an unbounded amount of
content, and long sentences degraded. Attention removed the fixed budget by letting
the generator look back at every position in the source, weighted by relevance, at
every step. It solved that problem completely. It did not solve — and was not
intended to solve — the fact that these models had to be computed one step at a time.

From here on, mechanisms are described by what they do and what they cost. The
equations belong to M2.

## 3.1 The encoder-decoder design and its bottleneck

The sequence-to-sequence architecture, published in 2014, works in two halves. An
encoder — a recurrent network — reads the source sentence one token at a time,
updating an internal state as it goes. Its final state is a single vector intended to
represent the whole sentence. A decoder, also recurrent, generates the translation
one token at a time, conditioned on that vector.

What it did: end-to-end translation with no hand-built alignment model, no phrase
table, and no separately trained components, at quality competitive with the
statistical machine translation systems that had taken a decade to tune. For a field
in which translation systems were assemblies of five or six independently engineered
parts, this was a substantial simplification.

Its failure mode was specific and measurable. Translation quality, scored by BLEU
(bilingual evaluation understudy, the standard automatic translation metric), held up
on short sentences and fell away as source sentences grew past the lengths typical in
training. The mechanism is easy to state: one vector of fixed width has to carry
every sentence regardless of length, and the encoder writes into it left to right, so
information from early tokens is progressively overwritten by later ones. The
representation of a forty-word sentence is not a compressed forty-word sentence. It
is mostly the end of one.

Naming this is the actual contribution of Bahdanau, Cho and Bengio in September 2014.
The paper's central move is a conjecture — that the fixed-length vector, and not the
model class, is what limits the architecture — and the mechanism follows from taking
the conjecture seriously.

## 3.2 What attention did, and what it cost

The fix removes the requirement that the source be summarised at all. At each step of
generation, the decoder computes a relevance score between its current state and
*every* position in the source, normalises those scores into weights, and takes a
weighted combination of the source representations. Different output steps weight
different source positions. Nothing is compressed into a single vector, because
nothing needs to be.

**What it did.** The length degradation stopped. Quality on long sentences no longer
fell away, which is the result the paper reports and the reason the mechanism spread
within about two years to every sequence task in the field.

**What it cost.** Work proportional to source length multiplied by target length,
rather than source length plus target length. Quadratic in sequence length where the
previous design was linear. In 2014, on sentences of a few dozen tokens, this cost
was invisible — a rounding error against the cost of the recurrent layers themselves.
It stopped being invisible when sequences became documents and then repositories, and
essentially all of the architectural variation covered in M2 and all of the serving
economics in M5 descend from that one cost line.

There is a secondary effect worth one paragraph. Plotting the attention weights for a
translated sentence produces something that looks like a word alignment between the
two languages — a structure nobody supervised and nobody asked for. This was
immediately read as the model's reasoning being legible from the outside. It is the
first instance of a hope that recurs throughout the field's history, and M9 covers
how far that hope has actually got.

## 3.3 What still bound

Attention fixed what the model could represent. It changed nothing about how the
model had to be computed, and by 2015 that was the binding constraint.

A recurrent network computes its state at step *t* from its state at step *t*−1. That
dependency is sequential by construction. Processing a sequence of length *n*
requires *n* steps that cannot be overlapped, no matter how much hardware is
available, because step 40 cannot begin until step 39 has finished. Adding processors
does not help. Doubling the fleet buys the ability to train two models at once, not
one model in half the time.

The timing of this matters. The hardware being bought in 2015 and 2016 was massively
parallel — its throughput came entirely from performing thousands of identical
operations simultaneously. The dominant architecture for language was the one class
of model structurally unable to use that. Training runs took weeks; the number of
experiments a team could run per month was low; and the number of experiments per
month is what determines how fast a research programme moves.

The field knew this and attacked it from several directions at once. Convolutional
sequence models appeared in 2016 and 2017 aiming at exactly the same target —
parallelism over sequence positions — and got partway there. That several independent
groups were working on it is evidence that the problem was widely understood rather
than spotted by one team.

**Closing the loop.** The picture said attention fixed the bottleneck, and it did fix
*a* bottleneck. The detail adds that it was the representational one, and that after
it was fixed the remaining constraint was computational and getting worse relative to
the hardware being deployed. That is the setup for what 2017 actually contributed.

---

# 4. 2017: what the transformer actually contributed

Section 3 established that attention solved representation while recurrence continued
to serialise computation, at a moment when available hardware rewarded parallelism
above everything else. This section isolates what the transformer added, and the
answer is not attention.

**The picture.** The contribution of the 2017 paper was a removal. It deleted
recurrence and convolution from the architecture and kept attention alone, and the
consequence was that every position in a sequence could be processed at the same time
instead of one after another. Attention had existed for three years as a component
bolted onto a recurrent model. Using it by itself, so that the sequential dependency
disappeared entirely, was the new thing.

## 4.1 The delta

The paper is titled *Attention Is All You Need*, and the load-bearing word is "all."
Read as a claim about attention, the title is misleading and the paper is a minor
one — attention was three years old and universally used. Read as a claim about
everything else, it is exactly right: the recurrent machinery that everyone assumed
was doing the sequence modelling can be deleted, and what remains works better.

**What that bought.** Training over a sequence becomes one large parallel operation
rather than a chain of dependent steps. On hardware whose throughput comes from doing
thousands of identical things at once, this converts a latency problem into a
throughput problem — and a throughput problem is one that money solves, because it
responds to buying more hardware. The paper's own numbers make the scale of the shift
concrete: its base model trained in about twelve hours on eight accelerators, and its
larger model in about three and a half days on eight. Against the multi-week runs
that preceded it, that is a step change in experiments per week, and experiments per
week compounds.

```mermaid
flowchart TB
    subgraph REC["Recurrent: n sequential steps, n = sequence length"]
        direction LR
        R1["pos 1"] --> R2["pos 2"] --> R3["pos 3"] --> R4["pos 4"]
    end
    subgraph TRF["Transformer: one parallel step per layer, depth fixed"]
        direction LR
        L0["layer L-1<br/>all positions at once"] --> L1["layer L<br/>all positions at once"]
    end
    REC -.->|"recurrence removed"| TRF
```

**What it did not buy.** Nothing dramatic in quality per unit of compute. The 2017
results were a solid improvement on two translation benchmarks — good, not
revolutionary. Judged on its headline numbers alone, it is a strong paper rather than
a foundational one. It became foundational because of what it made cheap, which is a
different property from what it made possible, and the two are routinely conflated
when the paper is described.

## 4.2 The asymmetry that comes with it

One consequence should be stated here because it is where several later chapters
begin, and it is a single paragraph.

Training is parallel over positions because all the target tokens are already known —
the whole sequence can be pushed through at once and every position scored
simultaneously. Generation is not, because each token has to exist before the next
one can be conditioned on it. So the architecture that removed the sequential
dependency from training left it entirely intact at generation time. A transformer is
parallel where it matters for training economics and sequential where it matters for
serving economics. That asymmetry is why training and inference have completely
different cost structures — a fact used descriptively in Chapter 0 and derived in M5.

## 4.3 Why this is the chapter's hinge

The 2017 transition is the cleanest available case of a research idea winning on
hardware fit rather than on merit as a model of the problem.

The alternatives were not obviously worse as accounts of language. Recurrence is, if
anything, the more natural hypothesis about how sequential information should be
processed — it maintains a running state, which is what a reader appears to do.
Attention-only architectures discard that and reconsider the entire input at every
step, which is less like reading and more like repeatedly re-scanning a page. The
architecture that won is not the one that better resembles the phenomenon. It is the
one that better resembles the machine.

Two guards on that claim. It is not that the transformer is a bad model of language —
it demonstrably works, and works better than what it replaced. And the counterfactual
is genuinely unknown: recurrent architectures have received far less engineering
attention since 2017 than transformers have, so their apparent inferiority is
partially a consequence of the choice rather than only a cause of it. Recent
state-space and linear-attention models exist partly to test that question, and M2
covers what they trade.

**Closing the loop.** The picture said the contribution was a removal. The detail
refines it in a way the picture could not: the removal was worth making only because
of what the hardware of 2017 rewarded. The same architecture published in 1995 would
have been an unremarkable idea with no way to demonstrate itself, for the same
reasons AlexNet in 1990 would have been. Two instances is a pattern; section 7 turns
it into a claim and then argues against it.

---

# 5. 2017–2022: scale as a research programme, and the usability gap

Section 4 established that the transformer's contribution was parallelism, which
turned training from a problem of waiting into a problem of buying. This section is
what the field did with that, and it ends with a discovery nobody planned for.

**The picture.** Once training could absorb hardware, the question stopped being
which architecture and became how much. Three things followed in order. Pretraining
made one general model replace one model per task. Scaling laws turned "make it
bigger" from a hunch into a planning exercise with a predicted answer, which is what
made nine-figure training runs institutionally possible. And in-context learning
changed the unit of work from training a model to writing a prompt. Then, at the end
of the era, the surprise: the most capable model in existence turned out to be
unusable by anyone who had not been trained to handle it, and fixing that cost a tiny
fraction of what building it had cost.

## 5.1 Pretraining and transfer

The move is to split learning into an expensive general stage and a cheap specific
one. Train once on a very large quantity of unlabelled text, using an objective that
requires no annotation — predict the next token, or predict a masked one. Then adapt
that model to particular tasks with comparatively tiny amounts of labelled data.

GPT-1 in 2018 did this with a decoder-only transformer and next-token prediction, at
about 117 million parameters. BERT — bidirectional encoder representations from
transformers — did it the same year with an encoder-only architecture and a
masked-token objective, and dominated classification and extraction tasks for the
next two years. The general-purpose line that led to current systems came from the
decoder-only branch; why that branch won is M2's question.

The reason this is a larger change than it sounds to anyone trained in classical
supervised learning: it inverts the constraint on labelled data. Classical practice
is bounded by how many labelled examples exist for the task at hand, and most of the
engineering effort goes into getting more of them or needing fewer. Pretraining moves
the bulk of the learning onto unlabelled text, which exists in quantities no
annotation budget could ever match, and leaves only a small task-specific remainder.
The bottleneck moves from labels to compute — which is precisely the kind of
bottleneck the previous section made purchasable.

## 5.2 Scaling laws as a planning instrument

The 2020 scaling-law work showed that model loss falls as a smooth power law in
model size, dataset size, and compute, holding over many orders of magnitude. The
2022 correction, generally called Chinchilla, revised the allocation: for a fixed
compute budget, parameters and training tokens should be scaled roughly in step, and
the large models of 2020 and 2021 were substantially undertrained relative to their
parameter counts.

The important consequence is not that bigger is better. Everyone suspected that. It
is that the improvement is *predictable*. A relationship fitted on small, cheap runs
forecasts the loss of a run costing a hundred times more. That converts a research
bet into a capital allocation decision with an estimable return, and capital
allocation decisions with estimable returns are the kind institutions can make. A lab
can now decide the size, token budget and cost of a nine-figure training run before
committing any of it, and defend that decision to whoever is providing the money.

Two handoffs. The arithmetic — how the relationship is fitted, what the exponents
mean, what compute-optimal allocation actually implies — is M3, which also fits one
from scratch. And the 2022 result has been subject to a serious replication challenge
that disputes the fitted parameters. `[CONTESTED]` M3 covers both the challenge and
whether it changes any decision anyone makes.

There is also a structural consequence that is not a research fact at all. Once the
answer to "how do we improve" is "spend more," the ability to spend becomes the
differentiator, and the frontier migrates from universities to organisations that can
commit capital at that scale. That migration is complete, and M12 and M13 own it.

## 5.3 GPT-3 and in-context learning

> **Refresher — from M0: the stack.** Chapter 0 described a deployed AI system as a
> stack of eleven layers, running from physical hardware at the bottom, through the
> model itself, up to the applications built on it and the institutions around them.
> The property used here is positional: the model is one layer, and most of what a
> user encounters is produced by the layers above it. The application layer is where a
> task gets specified and a result consumed, with no change to the model underneath.

GPT-2 in 2019 reached about 1.5 billion parameters. GPT-3 in 2020 reached 175 billion,
trained on roughly 300 billion tokens — two orders of magnitude of parameter growth
inside two years, which is the scaling programme executed rather than proposed.

The result that mattered from GPT-3 was not that it was better at language modelling.
It was few-shot learning: given a handful of worked examples inside the prompt, the
model performs a task it was never trained on, with no gradient update and no weight
change of any kind. Put the examples in the input, and the behaviour appears in the
output.

This is a discontinuity rather than an improvement, because it changes the unit of
work. Before it, deploying a capability meant collecting a labelled dataset, running
a training job, and operating a model — per task, every time. After it, there is one
model, and the task specification is text supplied at inference time. Essentially the
entire application layer of the stack from Chapter 0 exists because of this property,
and so does the job title "prompt engineer."

What it cost: nothing at training time and a great deal at inference time. The
examples occupy context on every single request, forever, and the model re-reads them
every time. The field made that trade before it had any way to price it; M5 prices it.

One honest statement. There is no settled mechanistic account of why in-context
learning works. Several hypotheses are live, and the question is genuinely open
rather than merely unfashionable. It is not resolved in this book either.

## 5.4 The usability gap

By 2020 the most capable language model in existence was a base model — a
next-token predictor over web text, and nothing else. That is a specific and
frequently misunderstood object. Given a question, a base model's most likely
continuation is often more questions, because a document containing a question
usually continues with related questions rather than an answer. It imitates the
register of whatever it is given, drifts, continues lists indefinitely, and has no
particular commitment to being helpful, because nothing in its training ever asked it
to be.

So capability and usability turned out to be separate problems, and the field found
this out the way it usually finds things out — by having the capability and
discovering that almost nobody could extract anything from it. Getting good output
from GPT-3 required prompt craft that was learned by practice and traded informally.
That is a viable workflow for a research community and not one for a product.

The bridge was instruction tuning and preference training: further training on
demonstrations of the desired behaviour, then on human comparisons between candidate
outputs. Named and dated here; the mechanism is M4's, in full, including the
derivation. The reference result is InstructGPT in 2022, and its headline is the size
of the effect relative to its cost — human raters preferred the outputs of a model
with a small fraction of the base model's parameters, after post-training, to the
outputs of the much larger base model itself.

Then the product moment. ChatGPT shipped on 30 November 2022, and what shipped was
not a new capability. It was an interface plus post-training applied to a model
family that had substantially existed for two years. Public adoption was faster than
any consumer software product to that point, and the field's public phase — including
its funding, its politics, and its regulation — starts here rather than at any
technical milestone.

**Closing the loop.** The picture said scale became a plannable programme, which it
did. The detail adds something the picture did not imply: the last step of the era
was not a scale step at all. The gap between a lab possessing a capability and
anybody being able to use it was two years wide, and it was closed by a technique
costing a small fraction of one pretraining run. That shape — a cheap layer above the
model releasing capability the model already had — recurs constantly, and it is why the stack in Chapter 0 places several layers above the model rather than
one.

---

# 6. 2022–2026: the second axis and the loop

Section 5 ended with capability made usable and the field suddenly public. This
section covers what changed between then and now.

**The picture.** Until 2022 there was one dial: how large a model to train, decided
before training and fixed at deployment. Two things were added. First, a second dial
that can be turned per request — let the model produce a great deal of intermediate
text before answering, and train it to do that well. Second, a loop — give the model
tools, let its output determine what happens next, feed the result back, and repeat.
The first changed where compute is spent. The second changed what a model output
even is: no longer an answer, but an action.

## 6.1 Open weights and the distillation dynamic

From 2023, capable model weights became downloadable. What followed was a
fine-tuning ecosystem, and — the durable dynamic — the practice of training a smaller
model on the outputs of a larger one, reproducing much of the behaviour without
reproducing the training run. The mechanism is distillation, and it is M4's.

The structural consequence is that a closed frontier model's capability leaks into
the open ecosystem on a lag. How long a lag is disputed, and every number available
is either vendor-produced or derived from aggregator leaderboards. `[CONTESTED]` M13.

The position is also not stable, which is worth one concrete illustration. Meta, the
company that established the open-weight frontier with the Llama series, released its
first closed frontier model in April 2026 and was widely reported as having exited
open weights entirely. In August 2026 it published a 30-billion-parameter model under
a standard permissive licence and committed to opening a frontier checkpoint. Two
reversals in four months. Over the same period the centre of gravity of open-weight
releases moved substantially toward Chinese labs. Whose weights are open is a
business and policy question that moves faster than any technical fact in this book,
and it is M13's and M15's, not this chapter's.

## 6.2 Multimodality

One paragraph, deliberately. Images, audio and video became inputs and outputs of the
same models rather than separate systems. The practically important consequence is
that the input is no longer necessarily text, which makes document understanding and
screen understanding tractable — and screen understanding is a precondition for any
agent that operates software built for humans. Mechanism is M11; what the extra input
tokens cost is M5.

## 6.3 Reasoning training, and the second axis

Chain-of-thought prompting, published in 2022, showed that asking a model to produce
intermediate steps before its final answer measurably improves accuracy on multi-step
problems. That was a prompting result: no training change, no new model, just a
different instruction.

The training version arrived two years later. A preview reasoning model shipped on 12
September 2024 and the full version on 5 December 2024; DeepSeek-R1 followed on 20
January 2025 with open weights and a paper describing the method, which is why the
mechanism became public knowledge rather than something inferred from behaviour.

What changed, in cost terms. The model is trained — using reinforcement learning
against tasks whose answers can be checked automatically — to produce long
intermediate reasoning before committing to an answer. What that buys is large
accuracy gains in mathematics, competitive programming, and similar domains. What it
costs is many times more output tokens per request, which means the compute moves
from training time to inference time, and per-request latency and price become
variable and hard to forecast. A serving system that assumed roughly constant output
length per request stops working.

This is why "second axis" is the right frame rather than "better models." Capability
is now a function of two budgets: one fixed when the model is trained, one spendable
per request at the moment of use. M6 owns the shape of the curve and where it
flattens; M4 owns the training method.

The boundary matters more than the result. This works where correctness is cheap to
check — mathematics with a known answer, code with a test suite, proofs a checker can
verify. It does not extend straightforwardly to domains where checking an answer is
about as hard as producing it, which is most professional work. That single
constraint explains a great deal of the uneven capability profile of current systems,
and it reappears as the central filter in M6, M10 and M14.

## 6.4 Tools, and the loop

The step from a model that emits text to a system that acts is small to describe and
hard to make reliable. Give the model a set of tools with described interfaces; let
its output specify a call; execute the call; put the result back into the context;
repeat until the model stops. That is the whole mechanism.

The change that made this work in 2025 and 2026 was that the behaviour became trained
rather than prompted. Models are post-trained on trajectories in which calling the
right tool at the right moment was rewarded, which is a different and much more
expensive proposition than describing tools in a prompt and hoping. M4 covers how
that training works; M8 covers what to build with the resulting model, and why the
harness around it frequently matters more than the model itself.

Coding became the first mature category, for structural reasons rather than
accidental ones: the domain has cheap automatic verification, abundant public
training data, and an error model where a wrong answer is usually caught and cheap to
retry. Chapter 0 named those properties; M10 turns them into a test that can be
applied to any candidate domain.

## 6.5 What is reliable, and what is not

The best available public measurement of agent capability is the task-length horizon:
the length of task, measured by how long a human expert takes to do it, that a model
completes at a stated success rate. It is a good metric because its units mean
something outside the field.

Two numbers, with their boundaries. In a mid-2026 evaluation involving several
frontier labs, the strongest models assessed were estimated at roughly **16 to 20
hours** of human-equivalent task length at a **50%** success rate, and roughly
**3 to 4 hours** at an **80%** success rate. The evaluator states explicitly that
estimates above 16 hours are unreliable because the task suite saturates at that
range, and the task set is weighted toward software engineering.

The gap between those two figures is the honest summary of where things stand. A
system that half the time completes a two-day task, and reliably completes a
half-day one, is a genuinely valuable tool and not an autonomous worker. Most public
disagreement about current AI capability is two people quoting different columns of
that same table, one of them the optimistic column.

The growth rate is fast and its measurement is fragile: doubling somewhere between
every three and every seven months depending on which window of the data is fitted,
and the choice of window changes any extrapolation by years. M16 and M17 own the
extrapolation and the argument about it.

Finally, what did *not* happen, because it is the most surprising fact of the period.
None of the capabilities widely nominated as blockers were solved. Models still do
not learn from deployment — updating one means retraining it, and everything called
"memory" in a product is retrieval into the context window rather than a change to
the model. No robust world model arrived. The gains came from scaling and
reinforcement learning continuing to work, applied to longer and better-constructed
task environments. That reading is an interpretation of the record rather than a
measurement, and it is disputed by people who argue the improvements are more
architectural than they appear. `[CONTESTED]`

**Closing the loop.** The picture said a second dial and a loop. The detail adds a
precondition the picture did not carry: the second dial only turns where verification
is cheap, and the loop's limit is reliability rather than capability. Both are
constraints on the environment surrounding the model rather than on the model, which
is the through-line into every applied chapter in this book.

---

# 7. What actually drove it

Sections 1 through 6 gave the chronology. This section extracts the instrument, runs
it, and then argues against the conclusion it supports.

**The picture.** The same four conditions recur behind every discontinuity in this
chapter. Compute that became available. A data supply that could feed it. A method
that turns compute into capability. And an ecosystem that makes the method cheap
enough to run that ordinary teams can try it. Where all four are present, something
moves. Where one is missing, a perfectly good idea sits in the literature and waits —
sometimes for decades.

```mermaid
flowchart LR
    C["Compute available"] --> X{"All four<br/>present?"}
    D["Data supply"] --> X
    M["Method that absorbs compute"] --> X
    E["Ecosystem maturity"] --> X
    X -->|yes| R["Discontinuity"]
    X -->|no| W["Idea waits in the literature"]
```

## 7.1 The four drivers

**Compute.** Before 2010, the training compute of notable machine learning systems
doubled roughly every 20 months, which is not a research trend but hardware
price-performance. From 2010 it grew about 4.5× per year, and for frontier language
models since 2020 about 5× per year — a doubling roughly every five months. That is a
change in kind, not degree: it is the difference between a field carried along by
Moore's law and a field deliberately spending into a capability curve.

One correction, because the wrong number is still widely quoted. A 2018 analysis
reported a 3.4-month doubling for the 2012–2018 period. With roughly ten times more
data, Epoch AI finds closer to six months and notes that analyses built on the
earlier figure run about 2× fast. Anything downstream of the 3.4-month figure —
including several well-known timeline arguments — inherits that bias.

**Data supply.** ImageNet for vision, built deliberately by paying people to
annotate. The web corpus for language, which was found rather than built. In both
cases a supply appeared, was consumed, and then became a constraint again. Language's
supply is the one currently being argued about, and M3 covers what happens when a
corpus runs out.

**A method that converts compute into capability.** This is the driver most easily
mistaken for "the idea," and the distinction is worth being precise about.
Backpropagation on convolutional networks, next-token prediction at scale, and
reinforcement learning against verifiable rewards have one property in common, and it
is not elegance. It is that adding compute improves the result, reliably, over orders
of magnitude. Methods without that property do not benefit from a compute overhang no
matter how well designed they are, and several such methods are sitting in the
literature right now.

**Ecosystem.** CUDA in 2007 made 2012 possible. The deep learning framework stack
from 2015 made the transformer's parallelism usable by people who were not
systems programmers. High-bandwidth interconnect and distributed training libraries
from 2020 made runs at the Chinchilla scale operationally feasible. The agent tooling
layer is the current instance. This is the driver that hides, as section 2.4 showed:
remove CUDA from 2012 and the result dies as cleanly as removing ImageNet does, but
nobody credits it.

One caveat on the instrument. These four are not independent variables. Available
compute drives ecosystem investment; a method that works attracts data investment;
data availability shapes which methods get tried. They are four questions to ask
about a situation, not four orthogonal axes.

## 7.2 Running it: three current developments

The diagnostic question is short: **which of the four moved, and when did it move
relative to the idea?** If the idea is materially older than the result, the driver
is the story and the idea is not. Three worked cases.

**Reasoning models becoming standard across every frontier lab, 2024–2026.** The
driver is method: reinforcement learning against verifiable rewards converts compute
into capability somewhere it previously could not be spent. What had to be true
first — a post-training stack able to run reinforcement learning at scale, and
serving infrastructure able to absorb roughly an order of magnitude more output
tokens per request without the economics collapsing. What it predicts: gains stay
concentrated in domains with cheap verifiers, so the capability profile stays uneven
in a way that looks arbitrary from outside and is not; and cost per completed *task*
rises even while cost per *token* falls. Both are checkable, and M12 works out the
margin consequences.

**Coding agents as the first mature agent category.** The drivers are ecosystem and
data together, and unusually they are the same objects: version control, test suites,
continuous integration and public repositories serve simultaneously as the training
data, the verifier, and the execution environment. What had to be true first — the
tool loop being trained rather than prompted (6.4). What it predicts: the next
domains to work will be the ones that already possess machine-checkable ground truth
and a tolerant error model, not the ones with the largest labour pool or the loudest
demand. That is exactly the filter M14 uses to locate unserved markets, and it
routinely selects against the sectors that intuition nominates.

**The open-weight position reversing twice in four months.** None of the four drivers
moved. This is a business and regulatory event with no technical content, and running
it through the instrument correctly returns *not a capability event*. That is the
most useful of the three cases, because an instrument that explains everything
explains nothing, and this one has to be able to return a null result. A great deal
of AI news is of this kind: real, consequential for someone, and carrying no
information about what systems can do.

Exercise 3 is this procedure, applied to five current developments chosen by the
reader.

## 7.3 The conclusion, and the case against it `[CONTESTED]`

The claim the preceding seven sections support is that **the winning ideas were
selected by the available hardware at least as much as by their merit.** Sara Hooker
named this the hardware lottery: a research idea wins because it fits the hardware and
software of its moment, not because it is superior to the alternatives.

The evidence assembled here is real. Neural networks lost for two decades on
resources while the field diagnosed a theoretical problem. AlexNet is 1980s
architecture running on 2012 infrastructure. The transformer's contribution was
parallelism, delivered onto hardware whose entire value proposition was parallelism.
Every discontinuity since has followed something becoming affordable rather than
something becoming known.

The case against it, at full strength:

1. **Selection effect.** The record contains the ideas that won. Ideas that fitted
   the hardware and were also bad never appear, so hardware fit looks sufficient when
   the evidence only supports necessary. Distinguishing the two requires
   counterfactuals nobody can run.
2. **The methods are not arbitrary.** Next-token prediction over a broad corpus is
   not merely a compute sponge — it is a defensible objective with a real
   information-theoretic story behind why it should produce general capability.
   Reinforcement learning against checkable answers is a principled way to improve at
   checkable tasks. Calling these lottery winners undersells the design work.
3. **Circularity.** An architecture that wins receives the engineering effort, and
   the engineering effort produces the performance that justifies the win. The
   hardware-fit account explains how that loop starts and is frequently used to
   explain the whole of it.
4. **The strong version is close to unfalsifiable as usually stated.** "It won
   because of hardware" and "it won because it is better" make identical predictions
   about everything already observed, which means neither is doing work.

What would settle it is an experiment currently running. If an architecture that lost
on hardware grounds becomes competitive when the hardware changes, the lottery
account gains real support. State-space models and linear-attention variants are that
experiment, and the result is not in. M2 covers what they trade.

Where this lands: **the weak version is well supported and routinely underweighted.**
Hardware fit is a necessary condition for an idea to demonstrate itself, and the
field's own histories systematically under-credit it in favour of narratives about
insight. **The strong version — that merit was irrelevant — is not supported**, and
this chapter does not assert it. The instrument in 7.2 works under the weak version,
which is all it needs.

The reason to hold the four drivers rather than the architectures is not historical
tidiness. It is that the drivers are observable in advance. Compute contracted for,
data pipelines built, a method demonstrated at small scale, tooling reaching a
version that ordinary teams can use — all of these are visible before the capability
they produce arrives, and all of them appear in public filings, hiring, and hardware
orders. Architectures are visible only afterwards.

---

# Common misconceptions

**"The transformer introduced attention."** Attention was published in 2014 and was
standard practice by 2016. The transformer's contribution was removing recurrence so
that attention could operate alone, which made sequence processing parallel. The
title's operative word is "all."

**"Deep learning worked in 2012 because of a breakthrough idea."** The architecture
was from the 1980s and 1990s. What was new was a million-image labelled dataset,
graphics hardware, and a programming platform for it. Every engineering contribution
in the paper is real and none of them is what made 2012 different from 1998.

**"Neural networks were held back by lack of theory."** The theoretical objections —
non-convexity, no optimisation guarantees — were correct and were not the binding
constraint. The binding constraints were compute and data, and the field misdiagnosed
this for roughly twenty years. That the objection is valid does not make it the
reason.

**"Scaling laws say bigger is better."** They say improvement is *predictable*, which
is a different and far more consequential claim: it is what makes a nine-figure
training run a defensible budget item rather than a gamble. The substantive content is
in the allocation question — how large a model, on how many tokens, for a given
budget — not in the direction.

**"ChatGPT was a new model."** It was an interface plus post-training over capability
that had largely existed since 2020. The two-year gap between the capability and its
usability is the actual lesson, and post-training is where most visible capability
gain has come from since.

**"Chain of thought means the model is thinking."** It is producing intermediate
tokens that condition the tokens after them, which is real computation with a real
effect on accuracy. Whether that text reflects the computation actually determining
the answer is an open empirical question with evidence on both sides. M6 and M9.

**"An embedding is an embedding."** The 2013 word vector, the internal representation
flowing through a transformer, and a contrastively trained retrieval encoder are three
different objects sharing one word. Conflating them produces confident wrong
reasoning about what retrieval systems can do. M2 and M10.

**"Progress comes in architecture generations."** The transformer has been
architecturally stable since 2017 in its essentials. Most capability movement since
2022 has come from post-training and from spending compute at inference time, neither
of which changes the architecture and neither of which shows up clearly in
pretraining loss.

**"The AI winters were caused by hype."** Overselling was present both times, but the
mechanism of collapse was specific and technical each time — combinatorial explosion
and the failure of micro-worlds to extend in the first case, the knowledge-engineering
bottleneck and brittleness in the second. Attributing the winters to hype alone
removes the only transferable lesson they contain.

---

# Summary

1. The field has held roughly five theories of what intelligence requires — rules,
   hand-encoded knowledge, learning from data, learned representations, and
   prediction of text at scale — and each theory determined both what its era built
   and how that era failed.
2. The first winter followed from combinatorial explosion and the failure of
   micro-worlds to extend; the second followed from the knowledge-engineering
   bottleneck, brittleness outside the rule set, and the 1987 collapse of the
   specialised hardware market.
3. Neural networks lost to statistical methods for two decades on compute and data,
   not on theory, and the field's contemporary explanation for why they were losing
   was wrong.
4. The 2012 result required three things that arrived independently — a million-image
   labelled dataset, consumer graphics hardware, and a general-purpose GPU
   programming platform — and removing any one of them is individually fatal.
5. The encoder-decoder bottleneck was that one fixed-size vector had to represent a
   sentence of any length; attention removed the fixed budget by letting the decoder
   consult every source position, at a cost quadratic rather than linear in sequence
   length.
6. Attention did not remove recurrence, so between 2014 and 2017 the binding
   constraint was that sequential dependency prevented models from using parallel
   hardware; the transformer's contribution was deleting that dependency, not
   introducing attention.
7. Transformers are parallel at training time and sequential at generation time,
   which is why training and inference have entirely different cost structures.
8. Scaling laws mattered because they made improvement predictable, converting a
   research bet into a capital allocation decision and moving the frontier to
   organisations that can commit that capital.
9. In-context learning changed the unit of work from training a model per task to
   writing a prompt, at zero training cost and a permanent inference cost.
10. Capability and usability are separate problems: a base model is a text continuer,
    and the two-year gap between GPT-3 and ChatGPT was closed by post-training costing
    a small fraction of one pretraining run.
11. Reasoning training added a second capability axis that is spent per request rather
    than fixed at training, and it works only where correctness is cheap to check.
12. Current agents complete roughly a two-day task half the time and a half-day task
    reliably; the distance between those two numbers, not either one alone, is the
    honest description of the state of the art.
13. Four drivers recur behind every discontinuity — compute, data supply, a
    compute-absorbing method, and ecosystem maturity — and the diagnostic question for
    any new development is which of the four moved and when it moved relative to the
    idea.
14. The weak hardware-lottery claim — that hardware fit is a necessary and
    under-credited condition for an idea to win — is well supported. The strong claim
    that merit was irrelevant is not, and the experiment that would distinguish them
    is currently running.

---

# Reading

* Sara Hooker, *The Hardware Lottery*, 2020 — https://arxiv.org/abs/2009.06489
  * The vocabulary for section 7 and its best statement of the argument, including the
    pre-1980s computing examples this chapter does not use. About 45 minutes. Read
    before exercise 2.

* Dzmitry Bahdanau, Kyunghyun Cho, Yoshua Bengio, *Neural Machine Translation by
  Jointly Learning to Align and Translate*, 2014 — https://arxiv.org/abs/1409.0473
  * Sections 1 and 3 only: the framing of the fixed-length vector as the bottleneck.
    Skip the equations, which are M2's. About 25 minutes. Read before exercise 2.

* Ashish Vaswani et al., *Attention Is All You Need*, 2017 —
  https://arxiv.org/abs/1706.03762
  * Abstract and introduction only, plus the training-cost figures in section 5.2.
    Read for what the paper claims to contribute, not for how the model works —
    implementation depth is M2. About 20 minutes. Read before exercise 2.

* Alex Krizhevsky, Ilya Sutskever, Geoffrey Hinton, *ImageNet Classification with Deep
  Convolutional Neural Networks*, 2012 —
  https://proceedings.neurips.cc/paper/4824-imagenet-classification-with-deep-convolutional-neural-networks.pdf
  * Read as a document, not a method: notice how much of it is engineering and
    infrastructure rather than modelling. Sections 1, 3 and 6. About 30 minutes.
    Useful but not required before the exercises.

* Tom Brown et al., *Language Models are Few-Shot Learners*, 2020 —
  https://arxiv.org/abs/2005.14165
  * The in-context learning result. Abstract, section 1, and the few-shot figures in
    section 3. The scaling curves are what matter; the benchmark tables are not.
    About 40 minutes. Not required before the exercises.

* Epoch AI, *Compute Trends Across Three Eras of Machine Learning* and the trends
  dashboard, 2022 onward — https://epoch.ai/blog/compute-trends and
  https://epoch.ai/trends
  * The source for every compute figure in section 7, and the correction to the
    3.4-month doubling. Read the methodology section, not just the charts. About 30
    minutes. Read before exercise 2.

* Nils J. Nilsson, *The Quest for Artificial Intelligence: A History of Ideas and
  Achievements*, 2010 — https://ai.stanford.edu/~nilsson/QAI/qai.pdf
  * The general history for section 1, free in full. Parts IV to VI cover the expert
    systems era, the Fifth Generation projects, and the collapse. Read selectively —
    it is 700 pages. Two hours for the relevant parts. Not required before the
    exercises.

---

# Objectives coverage

| # | Learning objective | Section that serves it |
|---|---|---|
| 1 | Narrate the chronology from the 1950s to now: name each era, what it believed intelligence required, what its systems could do, and what ended it | The timeline table; §1 (pre-2010); §2, §3, §5, §6 (each subsequent era) |
| 2 | Explain what happened in 2012 and why deep learning worked then and not in 1990 | §2, with §2.3 as the counterfactual |
| 3 | Explain the 2014 → 2017 transition: the bottleneck, what attention did, what the transformer added beyond attention | §3 (bottleneck and attention); §4 (the transformer's delta) |
| 4 | Explain each discontinuity since 2017 — scale, in-context learning, instruction-following, reasoning, agents | §5.2–§5.4 (scale, in-context learning, instruction-following); §6.3–§6.4 (reasoning, agents) |
| 5 | Name the recurring drivers, and use them to place any current development | §7.1 (the four drivers); §7.2 (placement demonstrated on three cases); §7.3 (the limits of the claim) |

---

# Glossary additions

**Physical symbol system hypothesis** — the claim that a system manipulating symbols
by rules has the necessary and sufficient means for general intelligent action. The
founding commitment of symbolic AI, and the thing the first winter falsified in
practice rather than in principle.

**Knowledge-engineering bottleneck** — the constraint that killed expert systems:
every rule had to be elicited from a human expert individually, so the cost of
coverage grew with the number of rules while the value of each additional rule fell.

**AI winter** — a period of withdrawn funding and institutional retreat following a
failure to deliver on stated promises. Two are conventionally recognised: roughly
1974–1980 and roughly 1987–1993.

**Encoder-decoder** — an architecture in which one network compresses an input
sequence into a representation and a second generates an output sequence from it.

**The bottleneck (2014 sense)** — the specific defect that a fixed-width vector must
represent an input of any length, so information from early positions is displaced by
later ones and quality falls with input length.

**Attention (2014 sense)** — computing a relevance weight between a generating
position and every input position, then combining the input representations by those
weights. Removes the fixed-width constraint at a cost quadratic in sequence length.

**Sequential dependency** — the property that step *t* cannot be computed until step
*t*−1 is finished. It sets a floor on wall-clock time that adding hardware cannot
lower, and removing it from training is the transformer's actual contribution.

**Pretraining** — the expensive general training stage on a large unlabelled corpus,
performed once and adapted afterwards.

**Base model** — the direct output of pretraining: a next-token predictor with no
training toward being helpful, which will continue a question with more questions.

**Scaling law** — a fitted relationship predicting model loss from model size, data
size and compute. Its value is predictive, not directional.

**In-context learning** — performing a task specified by examples in the prompt, with
no weight update. Free at training time, paid for on every request.

**Instruction tuning / preference training** — post-training stages that make a base
model behave as an assistant. Cheap relative to pretraining; responsible for most
visible capability gain since 2022. Mechanism in M4.

**Chain of thought** — intermediate tokens produced before a final answer. Improves
accuracy on multi-step problems; whether it reflects the underlying computation is
disputed.

**Verifiable reward** — a training signal from a task whose correctness can be checked
automatically. The precondition for reasoning training, and the reason capability
gains are concentrated where they are.

**Agent loop** — model output specifies a tool call, the call executes, the result
returns to the context, and the model decides the next step. Simple mechanically;
difficult to make reliable.

**Distillation** — training a smaller model on a larger model's outputs, reproducing
behaviour without reproducing the training run.

**Open weights** — model parameters available for download. Distinct from open source;
most such licences are not approved by the Open Source Initiative (OSI), which is M13's problem.

**Hardware lottery** — Hooker's term for a research idea winning because it fits the
available hardware and software rather than because it is superior.

**Task-length horizon** — the human-expert task duration a model completes at a stated
success rate. Reported at 50% and at 80%, and the two numbers tell different stories.

**Compute overhang** — available compute in excess of what current methods can
productively absorb. Explains why a method can produce an immediate discontinuity on
arrival rather than a gradual improvement.

---

# Sources and numbers

## Papers and primary sources

Newell & Simon, *Computer Science as Empirical Inquiry: Symbols and Search*, 1976.
Lighthill, *Artificial Intelligence: A General Survey*, Science Research Council,
1973. Rumelhart, Hinton & Williams, *Learning representations by back-propagating
errors*, 1986. LeCun et al., *Gradient-Based Learning Applied to Document
Recognition*, 1998. Deng et al., *ImageNet: A Large-Scale Hierarchical Image
Database*, 2009. Krizhevsky, Sutskever & Hinton, *ImageNet Classification with Deep
Convolutional Neural Networks*, 2012. Mikolov et al., *Efficient Estimation of Word
Representations in Vector Space*, 2013. Pennington, Socher & Manning, *GloVe*, 2014.
Sutskever, Vinyals & Le, *Sequence to Sequence Learning with Neural Networks*, 2014.
Cho et al., *Learning Phrase Representations using RNN Encoder-Decoder*, 2014.
Bahdanau, Cho & Bengio, *Neural Machine Translation by Jointly Learning to Align and
Translate*, 2014. Kalchbrenner et al., *Neural Machine Translation in Linear Time*,
2016. Gehring et al., *Convolutional Sequence to Sequence Learning*, 2017. Vaswani et
al., *Attention Is All You Need*, 2017. Radford et al., *Improving Language
Understanding by Generative Pre-Training*, 2018, and *Language Models are Unsupervised
Multitask Learners*, 2019. Devlin et al., *BERT*, 2018. Kaplan et al., *Scaling Laws
for Neural Language Models*, 2020. Brown et al., *Language Models are Few-Shot
Learners*, 2020. Hooker, *The Hardware Lottery*, 2020. Hoffmann et al., *Training
Compute-Optimal Large Language Models*, 2022. Wei et al., *Chain-of-Thought
Prompting*, 2022. Ouyang et al., *Training language models to follow instructions with
human feedback*, 2022. Sevilla et al., *Compute Trends Across Three Eras of Machine
Learning*, 2022. Touvron et al., *LLaMA*, 2023. DeepSeek-AI, *DeepSeek-R1*, 2025. Kwa
et al. (METR), *Measuring AI Ability to Complete Long Software Tasks*, 2025.

## Every number in this chapter

| Number | Source | Date | Boundary and caveats |
|---|---|---|---|
| Pre-2010 training compute doubled ~20 months | Epoch AI, Sevilla et al. | 2022 | Training compute of "notable" ML systems — a curated set of ~120 models. Which systems count is a judgement call, and the trend is sensitive to it |
| Training compute grew ~4.5× per year, 2010–2024 | Epoch AI | May 2024 | Notable models from a database of 3,200+. Excludes AlphaGo Master and Zero as outliers, on the stated grounds that most of their compute was game simulation |
| Frontier language models ~5× per year, doubling ~5.2 months since 2020 | Epoch AI trends dashboard | Retrieved Aug 2026 | Top frontier language models only. Compute is estimated from disclosed or inferred configurations, not measured; Epoch states accuracy within roughly 2× |
| 3.4-month doubling, 2012–2018 | Amodei & Hernandez, OpenAI, *AI and Compute* | 2018 | **Superseded.** Epoch's larger dataset gives ~6 months; analyses inheriting the 3.4-month figure run roughly 2× fast |
| ImageNet: ~1.2M training images, 1,000 classes | ILSVRC-2012 competition configuration | 2012 | The competition subset. Full ImageNet is ~15M images across ~22,000 categories; the smaller number is the one relevant to AlexNet |
| AlexNet 15.3% top-5 error vs 26.2% for second place | Krizhevsky et al. | 2012 | ILSVRC-2012 test set. 15.3% is the averaged-model result reported in the paper; the single-model figure is higher |
| AlexNet ~60M parameters; two GTX 580 (3 GB) cards; ~5–6 days | Krizhevsky et al. | 2012 | The paper's own reported configuration |
| 2012 consumer GPU ~1 TFLOP/s vs 1990 workstation ~tens of MFLOP/s | Vendor specifications and period figures | — | `[ESTIMATE]`. Single-precision peak throughput, which overstates achievable throughput on both sides. The 4–5 order-of-magnitude ratio is robust; the endpoints are not precise |
| CUDA released | NVIDIA | 2007 | First public release; general availability and maturity followed over the next two years |
| word2vec training ≈ 3 × 10¹⁶ FLOP | Epoch AI, as reported in the International Scientific Report on the Safety of Advanced AI | 2013 model, 2024 estimate | Estimated from the published configuration, not measured. Used here only for order of magnitude |
| Transformer: base ~12 h, large ~3.5 days, on 8 accelerators | Vaswani et al., section 5.2 | 2017 | The paper's own runs on WMT 2014 English–German and English–French, on 8 NVIDIA P100 GPUs |
| GPT-1 ~117M parameters; GPT-2 ~1.5B; GPT-3 175B on ~300B tokens | Radford et al. 2018, 2019; Brown et al. 2020 | 2018–2020 | Parameter counts are the largest variant in each paper. GPT-3's token count is the training budget stated in the paper, not the corpus size |
| XCON saved DEC tens of millions of dollars per year | Contemporary trade press and case studies | 1980s | `[ESTIMATE]`. Not audited disclosure. Reported figures vary; the number drove a decade of corporate investment regardless of its accuracy |
| Lighthill report published; UK AI funding withdrawn | UK Science Research Council | 1973 | The report is primary; the causal link to the funding withdrawal is the standard historical reading, not a documented decision chain |
| Fifth Generation Computer Systems project | Japan, Ministry of International Trade and Industry (MITI) | 1982–1992 | Ten-year programme; its stated goals were not met, and assessments of what it produced differ substantially |
| Lisp machine market collapse | — | 1987 | The commercial trigger for the second winter. Cause generally attributed to general-purpose workstations becoming cheaper and faster |
| ChatGPT released | OpenAI | 30 Nov 2022 | Product launch, not a model release. The underlying model family dates to 2020 |
| Reasoning models: preview 12 Sep 2024, full release 5 Dec 2024; DeepSeek-R1 20 Jan 2025 | Vendor announcements; DeepSeek-R1 technical report | 2024–2025 | DeepSeek-R1-Lite-Preview preceded R1 on 20 Nov 2024. R1 is the first of these with a published method, which is why it is cited rather than the earlier models |
| Task-length horizon: 16–20 h at 50% success, 3–4 h at 80% | METR Frontier Risk Report, from a multi-lab pilot | May 2026 | Software and research tasks, coding-weighted. METR states estimates above 16 h are unreliable because the suite saturates. Confidence intervals are wide |
| Task-horizon doubling: 188 days all-time, 129 days from 2023, 89 days from 2024 | METR, Time Horizon 1.1 | 29 Jan 2026 | 228 tasks, up from 170. The three figures are the same data fitted over three windows; the window choice changes any extrapolation by years |
| Meta: closed frontier model April 2026; permissively licensed 30B model August 2026 | Vendor announcements and trade coverage | Apr–Aug 2026 | No primary technical report was published for the closed model. Dates are from vendor announcements; the characterisation of the strategy shift is trade-press interpretation |

---

# Next chapter

**M2 — Transformer Internals.** This chapter established what the transformer removed
and why that mattered in 2017; M2 builds one. It is the most technical chapter in the
book and the only one whose output is a working artifact that eight later chapters
modify. It follows this chapter because the design decisions inside a transformer are
almost all responses to costs named here — the quadratic cost of attention, the
sequential dependency at generation time, and the memory that generation requires —
and those costs are easier to derive than to memorise once their origin is known.
