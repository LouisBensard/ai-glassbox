# M11 — Beyond LLMs

*Everything You Need to Know About AI in 2026* · Module 11 of 18 · Mode: Map, with one Mechanical section (§1, diffusion)

**Abstract.** A large share of what artificial intelligence (AI) does in the world is not done by language models. This chapter maps that share: generative media (images, video, audio), vision-language systems, speech, world models, robotics, autonomous vehicles, and models used as scientific instruments. One mechanism is derived in full — diffusion, together with its production form, flow matching — because it now drives most generative media and reappears inside robot controllers and protein-structure models. Every other area is opened one level: what its system is built from, which mechanism matters, what made it work, and what runs out first.

**Why this matters.** The language-model chapters (M2–M8) describe one family of systems in depth, and it is easy to finish them believing that family is the field. It is not: weather services, drug discovery, logistics robots, and robotaxis run on different data, different objectives and different checks of correctness. These are also the least crowded areas to build in, and M14's search for unserved ground starts from this chapter's conclusions.

**What you will be able to do**

1. Derive the denoising-diffusion training objective and explain why it reduces to noise prediction.
2. Explain flow matching and why it largely displaced diffusion sampling in production.
3. Explain how vision-language models fuse images into the token stream and what that costs.
4. Explain why protein structure prediction is not a language model problem: what it shares (attention) and what it does not (objective, data regime, verification).
5. Evaluate whether a system claiming a "world model" has one, against a definition committed to first.
6. Explain why robotics has a fundamentally different data problem, and what vision-language-action models and simulation do about it.
7. Name the non-language AI systems with the largest measured real-world impact and state, for each, what made it work.
8. Identify which non-language areas are compute-limited, which are data-limited, and which are regulation-limited.

**Prerequisites.** M2 (the transformer block, attention, softmax, cross-entropy, embeddings, the training recipe of §10, the sampler); M3 (scaling laws, data pipelines); M4 (reinforcement learning and verifiable rewards); M5 (floating-point operations per token, the roofline, prefill versus decode, cache memory); M6 (verifiers and test-time compute); M7 (how to evaluate a capability claim). Each result used is restated in a refresher block where it is first needed.

**Scope boundary.** Not covered here: the internals of language models (M2–M6, used through refreshers only); the agent loop that drives a computer-use model (M8 — this chapter covers only the vision side); text embeddings for retrieval and rerankers (M10 — this chapter teaches the contrastive objective itself, for images and captions); datacenter and compute economics (M12); lab strategy (M13); startup white space built on this chapter's conclusions (M14); regulation and liability in detail (M15).

---

## The short version

```mermaid
flowchart LR
    D[Pile of examples] --> R[Turned into numbers]
    R --> N[Network trained on an objective]
    N --> S[Sampler or decoder]
    S --> O[Output: picture, action, forecast, structure]
    O --> V{Checked by an inspector}
    Y[Simulator] -.-> D
    V -->|passes| L{Permission to deploy}
    L --> W[Used in the world]
```

Most of what is called AI in 2026 runs on language models, which read and write text. This chapter maps what does not: systems that make pictures, video and sound; systems that see and hear; systems that imagine how a world changes when something acts in it; robots; self-driving cars; and models used as instruments in science — for protein shapes, weather, materials, fusion plasma and mathematics.

One mechanism is opened all the way, because it now makes most generated pictures and video and reappears inside robots and protein models: **diffusion**. The idea is simple. Take a real picture and destroy it by adding random noise in many small, known amounts until only noise is left. Train a network to look at a partly destroyed picture and say which noise was added. A network that can do that can run the process backwards: start from pure noise, remove a little of the predicted noise, repeat, and a new picture appears that looks like it came from the training pile. **Flow matching** is the same idea written as a straight path from noise to picture, and it is the form most production systems now train.

Every other area is opened one level, and each is described the same way: where its examples come from, how the thing is turned into numbers, what the network is trained to do, how correctness is checked, and what runs out first — computing power, data, or permission to deploy.

The pattern that emerges is the transferable lesson. The areas that work had something unusual: a large, clean archive of examples (decades of reconstructed weather; a public archive of protein structures), a cheap way to check answers (a proof checker; a blind competition), a place to practise safely (a simulator), or a regulator willing to allow deployment step by step. Robots are short of data. Self-driving cars needed proof over hundreds of millions of miles. Weather forecasting had its archive ready. That pattern, not any single model, is what carries over when deciding where a new system can be built.

---

## The system: what every non-language AI system is made of

A **language model**, the subject of M2–M6, is one specific system: a network trained to predict the next piece of text, then post-trained to be useful. A **large language model (LLM)** is the same thing at the scale of billions of learned numbers. "Beyond LLMs" means systems where at least one of three things is not text: the data the system learns from, the objective it is trained on, or the output it produces. Many of them still contain a language model as one part — a robot controller usually does — but the parts that decide whether the system works are elsewhere.

> **Refresher — from M2: what a model is.** A model is a function with millions to billions of adjustable numbers, its **parameters** or **weights**. **Training** shows it examples, measures how wrong it is with a **loss** (a single number), computes how each weight should change to lower that loss (the gradient, by backpropagation), and nudges every weight a small step that way; repeated over billions of examples, this is gradient descent. The transformer is the dominant network shape: a stack of blocks in which **attention** lets each position in a sequence gather information from other positions, and a feed-forward layer transforms each position separately. Once trained, the weights are fixed and the model is used — **inference**.

Every system in this chapter is a **stack**: several components, each necessary, often built by different teams, and often only one of them a network. Eight components recur. A system missing any one either cannot be built or cannot be trusted.

1. **The data source** — where the examples come from: captioned images scraped from the web, recorded speech, logs of humans remote-controlling a robot, laboratory-measured protein structures, a reconstruction of the atmosphere every hour since 1940. *Without it:* nothing to learn from. This is the component most often missing, and the reason robotics is hard.
2. **The representation** — how the thing is turned into numbers a network can process: pixels or a compressed summary of them, small square patches of an image, short frames of sound, atom positions, values on a grid around the globe, joint angles of a robot arm. The units that a sequence model processes are called **tokens** whatever they represent. *Without it:* the network has nothing it can read, and a poor choice makes it pay for detail that does not matter (millions of pixels where thousands of numbers would do).
3. **The backbone network** — the function with learned weights that does the work. In 2026 it is usually a transformer, sometimes a network built for grids (convolutional) or for graphs of connected points. *Without it:* the stack is a pipeline with nothing that learns.
4. **The training objective** — what the network is scored on while it learns. Four objectives cover most of this chapter: predict the next token (the language-model objective), **predict the noise** added to a damaged example (diffusion, §1), **match** pictures to their captions against shuffled alternatives (contrastive training, §2), and **regress** to a measured quantity (tomorrow's temperature, an atom's position). *Without a well-chosen objective:* the network learns something, but not the thing wanted — step 1 shows the most common failure, a network that outputs the blurred average of everything it saw.
5. **The sampler or decoder** — the procedure that turns network outputs into an actual output: a loop that removes noise step by step, a loop that emits tokens one at a time, a decoder that turns a compressed summary back into pixels, a controller that turns predicted actions into motor commands. *Without it:* the network's outputs are numbers about the answer, not the answer.
6. **The inspector** — how correctness is checked, during training or before use: held-out data with ground truth, a blind competition, a laboratory experiment, a proof checker, crash statistics. *Without it:* nobody knows whether the system works, which in a safety-critical domain means it may not be used. M6 showed for language models that the checker often binds harder than the model; the same holds here.
7. **The simulator** — a program that generates experience instead of recording it: a physics engine for robots, a driving simulator, a learned model of how a world changes. *Without it:* every example must be collected in the real world, at real-world cost and risk.
8. **The licence** — permission to deploy: a regulator's approval, a safety case accepted by an authority, a hospital's validation, a city's permit. *Without it:* a working system stays a demonstration.

Two words recur and are named now. A **modality** is a kind of data — text, image, audio, video, action, molecule. A system that handles more than one is **multimodal**. A **generative model** produces new examples that resemble its training data (a picture, a sentence, a molecule); a **predictive model** produces an answer about a given input (a label, a forecast, a structure). The line blurs — a weather model is predictive but generates a whole future atmosphere — and the chapter uses whichever word describes what the output is for.

```mermaid
graph TD
    DS[Data source] --> RP[Representation]
    SIM[Simulator] -.->|synthetic examples| DS
    RP --> BB[Backbone network]
    OBJ[Training objective] -->|scores| BB
    BB --> SM[Sampler or decoder]
    SM --> OUT[Output]
    OUT --> INS[Inspector]
    INS -.->|feedback, selection| OBJ
    INS --> LIC[Licence]
    LIC --> DEP[Deployment]
    DEP -.->|new real data| DS
```

The seven areas of the chapter, placed on the stack:

| Area | Data source | Representation | Objective | Inspector | Section |
|---|---|---|---|---|---|
| Generative media | captioned images, video, audio from the web | compressed pixel summaries, patches | predict the added noise (or the equivalent velocity, step 20); next token | human preference, automated metrics | §1 |
| Vision-language | image–caption pairs, documents, screenshots | image patches as tokens | contrastive matching, then next token | benchmarks with answers | §2 |
| Speech | recorded and transcribed audio | sound frames, compressed audio tokens | next token; noise or velocity prediction | transcription error rate, listening tests | §3 |
| World models | video with actions, game play, driving logs | frames, compressed frames | predict the next frame given an action | consistency and planning tests | §4 |
| Robotics | remote-controlled demonstrations, simulation | camera frames, joint angles, actions | imitate the demonstrated action | task success on real robots | §5 |
| Autonomous vehicles | fleet driving logs, simulation | sensor frames, maps, trajectories | imitate and predict trajectories | crash statistics over miles | §6 |
| Science | measured structures, reanalysis, simulations | atoms, grids, formal proofs | regress, denoise, or prove | experiments, blind tests, proof checkers | §7 |

Shared parts connect the rows. The transformer is the backbone in nearly all of them. The noise-prediction objective of §1 generates pictures, video, sound, robot motions (§5) and atom positions (§7). The contrastive image encoder of §2 is the eye of most vision-language and robot models. Simulators feed robots and cars. §8 closes the map by asking, for each row, which component was unusually good — and which one runs out first.

---

# §1 — Diffusion and generative media

§1 is the one Mechanical section of the chapter: a walk through one process, in five parts. A picture is destroyed by known noise (Part 1); a network learns to undo the damage (Part 2); the network makes a new picture from pure noise (Part 3); the production form — compressed pictures and flow matching (Part 4); and the same machinery for video and audio, the other family of generators, and the cost of one sample (Part 5).

**The analogy, used in every step of the chapter: the restorer's workshop.** An **apprentice** restorer (the network) is trained by a **master** (the training procedure) using a **pile of pictures** (the dataset). The master never asks the apprentice to paint from nothing. Instead the master takes a picture from the pile, **smudges** it (adds noise) following a **known recipe** (the forward process), and asks the apprentice which smudge was added. Later, the apprentice is handed a sheet of pure smudge and, over a series of **workbench passes** (sampling steps), removes a little predicted smudge each time until a new picture appears. A **commission slip** (the text prompt) says what the picture should show. Beyond §1 the workshop has three more fixtures: an **inspector** who checks finished work (a verifier or ground truth), a **practice yard** where the apprentice can rehearse without breaking anything (a simulator), and a **licence office** that decides whether the work may leave the building (a regulator).

**The running example: the two-picture workshop.** The pile holds exactly two greyscale pictures, each 2×2 pixels, written as 4 numbers by reading the pixels row by row:

$$
a = (1,\ 1,\ -1,\ -1) \;\;\text{("top bright")}, \qquad b = (1,\ -1,\ 1,\ -1) \;\;\text{("left bright")}
$$

The recipe has $T = 4$ smudging steps. Two fixed noise draws are used for the smudging in Part 1, and their combination becomes the training example of Part 2. Wherever the toy appears, the real sizes are given beside it: a 512×512 colour picture is 786,432 numbers, and the original diffusion recipe has $T = 1000$ steps.

**Flags.** **Learned weights** marks a step where the network's parameters enter. **Network evaluation** marks a step that calls the network once per use; the count of such calls per generated sample — the **number of function evaluations (NFE)** — is the unit of cost for every generator in this section.

**In the repo.** The optional build `minidiffusion` implements the walk. Steps that it implements end with the file and function.

---

## Part 1 — Destroying a picture (steps 1 to 5)

```mermaid
flowchart LR
    X0["x0: picture from the pile"] -->|small smudge| X1[x1]
    X1 -->|small smudge| X2[x2]
    X2 -->|small smudge| X3[x3]
    X3 -->|small smudge| X4["x4: almost pure smudge"]
    X0 ==>|"one jump, closed form (step 4)"| X2
```

## Step 1 — The data: pictures as vectors, and the goal

### Why

The apprentice must produce new pictures that look as though they came from the pile — not copies of one picture, and not a blend of several. The obvious way to train this fails. Ask the apprentice for "a picture", score each answer by how far it is from a picture drawn from the pile, and let the apprentice minimise that score. The answer that minimises average distance to everything in the pile is the pile's average — a blur that matches no real picture. Generation therefore cannot be trained as "output the right picture", because there is no single right picture. It has to be trained as "produce a draw from the pile's distribution", and the rest of §1 is the method that makes that trainable.

### Operation

A picture of height $H$, width $W$ and $C$ colour channels is a vector of $d = H \cdot W \cdot C$ numbers. Stored pixel values $p \in \{0, \dots, 255\}$ are rescaled to $[-1, 1]$:

$$
x = \frac{2p}{255} - 1, \qquad x \in [-1, 1]^{d}
$$

The pile is a set of samples $x^{(1)}, \dots, x^{(N)}$ from an unknown distribution $p_{\text{data}}$. The goal is a procedure that outputs new $x \sim p_{\text{data}}$.

The failed design — one output $c$ chosen to minimise mean squared error against the pile — has a closed-form answer, the mean:

$$
\frac{\partial}{\partial c}\, \frac{1}{N}\sum_{n=1}^{N} \big\| x^{(n)} - c \big\|^{2} = -\frac{2}{N} \sum_{n=1}^{N} \big(x^{(n)} - c\big) = 0 \quad\Longrightarrow\quad c^{*} = \frac{1}{N}\sum_{n=1}^{N} x^{(n)}
$$

### Terms

- $H, W, C$ — height and width in pixels, and channels (1 for greyscale, 3 for red-green-blue colour)
- $d$ — the number of numbers in one picture, its **dimension**
- $p$ — a stored pixel value, an integer from 0 (black) to 255 (white)
- $x$ — the picture as a vector of rescaled values; $-1$ is black and $1$ is white
- $[-1, 1]^{d}$ — the set of vectors with $d$ entries, each between $-1$ and $1$
- $p_{\text{data}}$ — the **data distribution**: the (unknown) probability of every possible picture under the process that produced the pile
- $x \sim p_{\text{data}}$ — "$x$ is a random draw from $p_{\text{data}}$"; a **sample**
- $\|v\|^{2} = \sum_j v_j^{2}$ — squared length of a vector; $\|x - c\|^{2}$ is the squared distance between two pictures
- **mean squared error** — the average of the squared distances; minimised by the mean
- $c^{*}$ — the single output that minimises the error: the pile's average

### If removed

Without the distinction between "output the right answer" and "output a draw from the distribution", a generator trained with any averaging loss produces the blur of $c^{*}$: faces with soft, ghostly features; text in images that is a smear of all letters at once. This was the visible failure of early image generators trained by plain regression, and every successful generator — diffusion, autoregressive, adversarial — is a way around it.

### Example

The two pictures, shown as 2×2 grids (rows of the vector, two at a time), and the pile's average:

$$
a = \begin{bmatrix} 1 & 1 \\ -1 & -1 \end{bmatrix}, \qquad b = \begin{bmatrix} 1 & -1 \\ 1 & -1 \end{bmatrix}, \qquad c^{*} = \frac{a + b}{2} = \begin{bmatrix} 1 & 0 \\ 0 & -1 \end{bmatrix} = (1,\ 0,\ 0,\ -1)
$$

The average has a grey (0) top-right and bottom-left pixel — it is neither "top bright" nor "left bright". Its error against the pile is lower than either real picture's:

| Single answer $c$ | $\lVert a - c\rVert^2$ | $\lVert b - c\rVert^2$ | Mean squared error |
|---|---|---|---|
| $c^{*} = (1, 0, 0, -1)$ | $0 + 1 + 1 + 0 = 2$ | $0 + 1 + 1 + 0 = 2$ | **2** |
| $a$ | 0 | $0 + 4 + 4 + 0 = 8$ | 4 |
| $b$ | 8 | 0 | 4 |

The loss prefers the blur by a factor of two. A real colour picture of 512×512 pixels has $d = 512 \times 512 \times 3 = 786{,}432$, and the same arithmetic applies in every one of those dimensions.

*In the repo:* `minidiffusion/data.py::toy_pair`, `to_unit_range`.

---

## Step 2 — Gaussian noise: the smudge

### Why

The master needs a smudge that is the same kind of thing every time, that can be made stronger or weaker by one dial, and whose combinations are easy to compute — so that the apprentice can be told exactly what was added. Gaussian (normal) noise is that smudge. Its decisive property is that two Gaussian smudges applied one after the other add up to a single Gaussian smudge, with variances that simply add. Every closed-form result in Parts 1 and 2 rests on that.

### Operation

The one-dimensional Gaussian with mean $\mu$ and variance $\sigma^{2}$ has density

$$
\mathcal{N}(y;\, \mu, \sigma^{2}) = \frac{1}{\sqrt{2\pi\sigma^{2}}}\, \exp\!\left(-\frac{(y - \mu)^{2}}{2\sigma^{2}}\right)
$$

In $d$ dimensions, **isotropic** noise draws each coordinate independently with the same variance, and is written $\mathcal{N}(\mu, \sigma^{2} I)$. Three facts are used throughout:

$$
\varepsilon \sim \mathcal{N}(0, I) \;\Longrightarrow\; \mu + \sigma\varepsilon \sim \mathcal{N}(\mu, \sigma^{2} I)
$$

$$
\varepsilon_1, \varepsilon_2 \sim \mathcal{N}(0, I) \text{ independent} \;\Longrightarrow\; s_1\varepsilon_1 + s_2\varepsilon_2 \sim \mathcal{N}\big(0,\ (s_1^{2} + s_2^{2})\, I\big)
$$

$$
\mathbb{E}\,\|\varepsilon\|^{2} = d, \qquad \|\varepsilon\| \approx \sqrt{d} \text{ for large } d
$$

### Terms

- **density** — a function whose integral over a region gives the probability of landing in that region
- $\mu$ — the **mean**, the centre of the distribution
- $\sigma^{2}$ — the **variance**, the average squared distance from the mean; $\sigma$ is the **standard deviation**, its square root, in the same units as $y$
- $\mathcal{N}(0, I)$ — the **standard normal** in $d$ dimensions: mean zero, each coordinate variance 1, coordinates independent
- $I$ — the identity matrix; $\sigma^{2} I$ means "variance $\sigma^{2}$ in every coordinate, no correlation between coordinates"
- **isotropic** — the same in every direction
- $\varepsilon$ — one draw of standard normal noise: a vector of $d$ independent standard-normal numbers
- $\mathbb{E}$ — expectation: the average over many draws
- $s_1, s_2$ — any fixed scale factors

### If removed

With a noise whose combinations have no closed form (uniform noise, for instance), the master could not say in one formula what the picture looks like after many smudges, and training would have to simulate every smudge in sequence for every example — Part 1's step 4 would not exist. Gaussian noise is also what the network's output is compared against in Part 2; a different noise family gives a different, harder objective.

### Example

The two fixed draws used for the smudging steps, each a vector of 4 standard-normal numbers (written out once and reused):

$$
\varepsilon_1 = (0.5,\ -1.0,\ 0.8,\ 0.3), \qquad \varepsilon_2 = (-0.6,\ 0.4,\ 1.2,\ -0.9)
$$

Their combination $0.3464\,\varepsilon_1 + 0.6325\,\varepsilon_2$ is again Gaussian with variance $0.3464^{2} + 0.6325^{2} = 0.12 + 0.40 = 0.52$ per coordinate — the number step 4 needs. For a real 512×512 colour picture, a standard-normal smudge has length about $\sqrt{786{,}432} \approx 887$, while every picture lies inside the cube $[-1, 1]^{d}$ whose largest possible length is also $\sqrt{d}$: pure noise is as "large" as the largest picture, which is why heavy smudge obliterates it.

---

## Step 3 — One forward step: smudging a little, by a known recipe

### Why

The master smudges a picture in many small steps rather than one. A small smudge leaves the picture nearly recognisable, so undoing it is a small, local correction — something an apprentice can learn. Undoing one enormous smudge is the original generation problem of step 1 again. At each step the master also fades the picture slightly before adding the smudge. A simpler recipe — just keep adding noise without fading — makes the total brightness range grow with every step, so the end state depends on the data and on how many steps were taken. Fading by exactly the right amount keeps the total variance at 1, so that after enough steps every picture ends in the same place: standard normal noise. That common end point is where generation will start.

### Operation

$$
q(x_t \mid x_{t-1}) = \mathcal{N}\!\big(\sqrt{1 - \beta_t}\; x_{t-1},\ \beta_t I\big), \qquad\text{that is,}\qquad x_t = \sqrt{1 - \beta_t}\; x_{t-1} + \sqrt{\beta_t}\; \varepsilon_t, \quad \varepsilon_t \sim \mathcal{N}(0, I)
$$

$$
\operatorname{Var}(x_{t-1}) = 1 \;\Longrightarrow\; \operatorname{Var}(x_t) = (1 - \beta_t)\cdot 1 + \beta_t = 1
$$

Shapes: $x_{t-1}, x_t, \varepsilon_t \in \mathbb{R}^{d}$; $\beta_t$ is a scalar. The sequence $x_0 \to x_1 \to \cdots \to x_T$ is the **forward process**.

### Terms

- $t$ — the step index, $1$ to $T$; $x_0$ is the clean picture from the pile
- $T$ — total number of smudging steps; 1000 in the original recipe, 4 in the toy
- $q(\cdot \mid \cdot)$ — the forward process's conditional distribution: the probability of $x_t$ given $x_{t-1}$. The letter $q$ marks distributions the master fixes, never learned
- $\beta_t$ — the **noise schedule**: the variance of the smudge added at step $t$, a number between 0 and 1, fixed in advance
- $\sqrt{1 - \beta_t}$ — the fade factor applied to the previous picture
- $\varepsilon_t$ — the fresh noise drawn at step $t$, independent of all other steps
- $\operatorname{Var}$ — variance per coordinate (for pictures rescaled to roughly unit variance)
- **Markov chain** — a sequence where each element depends only on the one before; the forward process is one
- **variance-preserving** — the name for this fade-then-add recipe. The alternative that adds noise without fading (**variance-exploding**) is also used in practice; it starts generation from a very wide Gaussian instead of a standard one, and the rest of the method carries over

### If removed

Without gradual steps there is a single jump from picture to noise, and learning to undo it means learning to produce a picture from nothing — step 1's averaging failure returns. Without the fade, the end of the chain is a Gaussian whose width depends on $T$ and the data, so the starting point of generation would be unknown.

**Learned weights:** none. The forward process is a fixed recipe; nothing in it is trained.

### Example

The toy schedule is $\beta = (0.2,\ 0.4,\ 0.6,\ 0.8)$. Smudge $x_0 = a$ once with $\varepsilon_1$ ($\sqrt{1 - 0.2} = 0.8944$, $\sqrt{0.2} = 0.4472$):

$$
x_1 = 0.8944\,(1, 1, -1, -1) + 0.4472\,(0.5, -1.0, 0.8, 0.3) = (1.118,\ 0.447,\ -0.537,\ -0.760)
$$

Then once more with $\varepsilon_2$ ($\sqrt{1 - 0.4} = 0.7746$, $\sqrt{0.4} = 0.6325$):

$$
x_2 = 0.7746\,(1.118, 0.447, -0.537, -0.760) + 0.6325\,(-0.6, 0.4, 1.2, -0.9) = (0.487,\ 0.599,\ 0.343,\ -1.158)
$$

As a grid, $x_2 = \begin{bmatrix} 0.49 & 0.60 \\ 0.34 & -1.16 \end{bmatrix}$: the top row is still brighter than the bottom-right corner, but the bottom-left pixel has drifted from $-1$ to $+0.34$. "Top bright" is fading.

*In the repo:* `minidiffusion/minidiffusion.py::make_schedule`, `forward_step`.

---

## Step 4 — Jumping straight to any step

### Why

Training will show the apprentice smudged pictures at every level of smudge, millions of times. If the master had to smudge step by step to reach level $t$, each training example would cost $t$ sequential operations. Because Gaussian smudges combine into one Gaussian smudge (step 2), the master can jump from the clean picture to any level in a single operation, with one draw of noise. This is the property that makes diffusion cheap to train: every training example is one jump and one network call, whatever the level.

### Operation

Write $\alpha_t = 1 - \beta_t$ and $\bar\alpha_t = \prod_{s=1}^{t} \alpha_s$. Then

$$
q(x_t \mid x_0) = \mathcal{N}\!\big(\sqrt{\bar\alpha_t}\; x_0,\ (1 - \bar\alpha_t)\, I\big), \qquad\text{that is,}\qquad x_t = \sqrt{\bar\alpha_t}\; x_0 + \sqrt{1 - \bar\alpha_t}\; \varepsilon, \quad \varepsilon \sim \mathcal{N}(0, I)
$$

Derivation for two steps; the general case follows by induction. Substitute step 3's formula for $x_1$ into $x_2$:

$$
x_2 = \sqrt{\alpha_2}\big(\sqrt{\alpha_1}\, x_0 + \sqrt{1 - \alpha_1}\, \varepsilon_1\big) + \sqrt{1 - \alpha_2}\, \varepsilon_2 = \sqrt{\alpha_1\alpha_2}\; x_0 + \underbrace{\sqrt{\alpha_2(1 - \alpha_1)}\, \varepsilon_1 + \sqrt{1 - \alpha_2}\, \varepsilon_2}_{\text{Gaussian, variance } \alpha_2(1-\alpha_1) + 1 - \alpha_2}
$$

$$
\alpha_2(1 - \alpha_1) + 1 - \alpha_2 = 1 - \alpha_1\alpha_2 = 1 - \bar\alpha_2 \quad\Longrightarrow\quad x_2 = \sqrt{\bar\alpha_2}\; x_0 + \sqrt{1 - \bar\alpha_2}\; \bar\varepsilon, \qquad \bar\varepsilon = \frac{\sqrt{\alpha_2(1-\alpha_1)}\,\varepsilon_1 + \sqrt{1-\alpha_2}\,\varepsilon_2}{\sqrt{1 - \bar\alpha_2}} \sim \mathcal{N}(0, I)
$$

### Terms

- $\alpha_t$ — the fraction of variance the picture keeps at step $t$
- $\bar\alpha_t$ — the cumulative fraction kept after $t$ steps: a product, so it falls fast
- $\sqrt{\bar\alpha_t}\, x_0$ — the **signal**: what is left of the picture
- $\sqrt{1 - \bar\alpha_t}\, \varepsilon$ — the **noise**: the total smudge, as one draw
- $\varepsilon$ (in this formula) — a single standard-normal draw standing for all the smudges up to step $t$; when the jump is used for training, this $\varepsilon$ is drawn directly and is the thing the apprentice will be asked to identify
- $\bar\varepsilon$ — the specific single draw equivalent to the two draws $\varepsilon_1, \varepsilon_2$
- $\prod$ — product over the indicated range
- **reparameterisation** — writing a random variable as a fixed function of its parameters and a standard-normal draw, as here; it is what lets the training loss be differentiated (step 11)

### If removed

Training would simulate the whole chain to reach each sampled level: on average 500 sequential smudges per example at $T = 1000$, a 500-fold increase in the cost of preparing data, and no way to give each example an independent level cheaply.

**Learned weights:** none.

### Example

For the toy, $\bar\alpha = (0.8,\ 0.48,\ 0.192,\ 0.0384)$. At $t = 2$: $\sqrt{\bar\alpha_2} = 0.6928$, $\sqrt{1 - \bar\alpha_2} = 0.7211$, and the noise coefficients are $\sqrt{0.6 \times 0.2} = 0.3464$ and $\sqrt{0.4} = 0.6325$ (variance $0.12 + 0.40 = 0.52 = 1 - 0.48$, as step 2 previewed). The single equivalent draw is

$$
\bar\varepsilon = \frac{0.3464\,(0.5, -1.0, 0.8, 0.3) + 0.6325\,(-0.6, 0.4, 1.2, -0.9)}{0.7211} = (-0.286,\ -0.130,\ 1.437,\ -0.645)
$$

and the one-jump formula reproduces step 3's two-step result exactly:

$$
x_2 = 0.6928\,(1, 1, -1, -1) + 0.7211\,(-0.286, -0.130, 1.437, -0.645) = (0.487,\ 0.599,\ 0.343,\ -1.158) \;\checkmark
$$

From here on, the pair $(x_0 = a,\ t = 2,\ \varepsilon = \bar\varepsilon)$, giving $x_2 = (0.487, 0.599, 0.343, -1.158)$, is **the training example** of Part 2.

*In the repo:* `minidiffusion/minidiffusion.py::q_sample`; `tests/test_schedule.py` checks these values.

---

## Step 5 — The schedule and the signal-to-noise ratio

### Why

The recipe's one dial is how much smudge each step adds, and it decides two things. First, the final step must leave essentially nothing of the picture: generation will start from pure noise, so if training's last level still shows a faint picture, the apprentice is trained on a starting point it will never be given. Second, the levels in between should be spread where the apprentice has something to learn. A schedule that destroys the picture too early wastes many steps on levels that are already pure noise, where every picture looks the same and there is nothing to correct. The single number that summarises a level is the ratio of what is left of the picture to how much smudge covers it.

### Operation

$$
\mathrm{SNR}(t) = \frac{\bar\alpha_t}{1 - \bar\alpha_t}
$$

Two standard schedules for $T = 1000$:

$$
\text{linear:}\quad \beta_t \text{ evenly spaced from } 10^{-4} \text{ to } 0.02
$$

$$
\text{cosine:}\quad \bar\alpha_t = \frac{f(t)}{f(0)}, \quad f(t) = \cos^{2}\!\left(\frac{t/T + s}{1 + s}\cdot\frac{\pi}{2}\right), \quad s = 0.008, \quad \beta_t \le 0.999
$$

Requirement at the end: $\bar\alpha_T \approx 0$, so that $q(x_T \mid x_0) \approx \mathcal{N}(0, I)$ for every $x_0$.

### Terms

- $\mathrm{SNR}(t)$ — **signal-to-noise ratio** at level $t$: variance of the remaining signal divided by variance of the noise (for pictures of unit variance). Large means mostly picture; near zero means mostly smudge
- **linear schedule** — the original recipe: $\beta_t$ grows in equal increments
- **cosine schedule** — a later recipe that makes $\bar\alpha_t$ fall along a cosine curve, more slowly at both ends
- $s$ — a small offset that keeps the first steps from being too small
- $\beta_t \le 0.999$ — a cap that prevents a step from erasing the picture completely in one go, which would make that step's reversal undefined
- **terminal SNR** — $\mathrm{SNR}(T)$, the ratio at the last step; ideally zero

### If removed

Without a schedule designed for the end point, training's final level keeps a trace of the picture that sampling's starting point lacks: generated images then drift toward medium brightness and cannot be very dark or very bright, a defect documented in widely used production schedules. Without care for the middle, steps are wasted: the linear schedule spends about a third of its 1000 steps at levels where less than a tenth of the picture's amplitude remains.

### Example

The toy schedule, every value:

| $t$ | $\beta_t$ | $\alpha_t$ | $\bar\alpha_t$ | $\sqrt{\bar\alpha_t}$ (signal) | $\sqrt{1-\bar\alpha_t}$ (noise) | $\mathrm{SNR}(t)$ |
|---|---|---|---|---|---|---|
| 1 | 0.2 | 0.8 | 0.8 | 0.894 | 0.447 | 4.00 |
| 2 | 0.4 | 0.6 | 0.48 | 0.693 | 0.721 | 0.92 |
| 3 | 0.6 | 0.4 | 0.192 | 0.438 | 0.899 | 0.24 |
| 4 | 0.8 | 0.2 | 0.0384 | 0.196 | 0.981 | 0.04 |

The training example sits at $\mathrm{SNR} = 0.92$: picture and smudge about equally strong, which is why $x_2$ was still recognisably "top bright" with one pixel flipped. At $t = 4$, the picture keeps 0.196 of its amplitude under noise of 0.981 — faint but not gone. With only 4 steps the toy cannot reach zero without huge single steps; it accepts a terminal SNR of 0.04 so that each step stays small enough to reverse.

The real schedules at $T = 1000$:

| Schedule | $\bar\alpha_{250}$ | $\bar\alpha_{500}$ | $\bar\alpha_{750}$ | $\bar\alpha_{1000}$ | Steps with $\bar\alpha_t < 0.01$ |
|---|---|---|---|---|---|
| Linear ($10^{-4}$ to $0.02$) | 0.524 | 0.0786 | 0.00335 | $4.0 \times 10^{-5}$ | 327 |
| Cosine ($s = 0.008$) | 0.847 | 0.494 | 0.144 | $2.4 \times 10^{-9}$ | 65 |
| "Scaled linear" (Stable Diffusion family, $\beta$ from $0.00085$ to $0.012$) | — | — | — | 0.0047 | — |

At the halfway point the linear schedule has already destroyed most of the picture ($\mathrm{SNR}(500) = 0.085$), while the cosine schedule is still at $\mathrm{SNR}(500) = 0.98$. The scaled-linear schedule used by a widely deployed model family ends with $\sqrt{\bar\alpha_T} = 0.068$ — about 7% of the picture's amplitude still present at the "pure noise" step, the brightness defect described above.

*In the repo:* `minidiffusion/minidiffusion.py::make_schedule` (`kind="linear" | "cosine" | "toy"`).

---

*Part 1 ends with the picture destroyed by a known recipe, and one training example fixed: $x_0 = a$, level $t = 2$, smudge $\bar\varepsilon = (-0.286, -0.130, 1.437, -0.645)$, smudged picture $x_2 = (0.487, 0.599, 0.343, -1.158)$. Part 2 trains the apprentice to undo it.*

---

## Part 2 — Learning to undo it (steps 6 to 14)

```mermaid
flowchart LR
    P[Picture x0 from pile] --> J["Jump to level t (step 4)"]
    TT[Random level t] --> J
    E[Random smudge eps] --> J
    J --> XT[Smudged picture x_t]
    XT --> NET[Apprentice network]
    TT --> NET
    NET --> EH[Predicted smudge]
    E --> L["Loss: squared difference"]
    EH --> L
    L -->|gradient step| NET
```

Steps 6–11 derive the training objective from first principles: what probability the apprentice should assign to the pile, why that cannot be computed directly, the bound that can, and how the bound collapses to one squared error. Step 12 explains why that error is about the noise rather than the picture. Steps 13–14 are the network and the loop that trains it.

## Step 6 — The reverse process: what the apprentice learns

### Why

The forward recipe turns any picture into smudge. Generation needs the opposite: a recipe that turns smudge into a picture, one small pass at a time. The master's recipe cannot simply be run backwards, because undoing a smudge requires knowing which picture was underneath — exactly what is unknown at generation time. So the reverse passes are what the apprentice learns. Each pass is modelled as "remove some smudge, then add a little fresh randomness", which is a Gaussian step like the forward one. That choice is justified when each forward smudge is small: for small $\beta_t$, the exact reverse of one forward step is itself very close to Gaussian, so a Gaussian reverse step loses almost nothing.

### Operation

$$
p(x_T) = \mathcal{N}(0, I), \qquad p_\theta(x_{t-1} \mid x_t) = \mathcal{N}\!\big(\mu_\theta(x_t, t),\ \sigma_t^{2} I\big), \qquad p_\theta(x_{0:T}) = p(x_T)\prod_{t=1}^{T} p_\theta(x_{t-1} \mid x_t)
$$

Shapes: $\mu_\theta(x_t, t) \in \mathbb{R}^{d}$, a function computed by the network; $\sigma_t$ a fixed scalar per level, set to either $\sigma_t^{2} = \beta_t$ or $\sigma_t^{2} = \tilde\beta_t$ (defined in step 9).

### Terms

- $p(x_T)$ — the starting distribution of generation: pure standard-normal smudge, fixed
- $p_\theta(x_{t-1} \mid x_t)$ — one learned reverse pass: given the current picture, the distribution of a slightly cleaner one. The letter $p$ marks the apprentice's distributions
- $\theta$ — all the network's weights
- $\mu_\theta(x_t, t)$ — the **predicted mean**: where the network says the cleaner picture is centred
- $\sigma_t^{2}$ — the variance of the fresh randomness added in the reverse pass; fixed, not learned, in the original method. The two standard choices turn out to give almost identical picture quality
- $p_\theta(x_{0:T})$ — the probability the apprentice assigns to a whole path from smudge to picture: the product of the starting probability and every pass
- $x_{0:T}$ — shorthand for the whole sequence $x_0, x_1, \dots, x_T$

### If removed

Without a learned reverse process there is a destruction recipe and no way back; nothing generates. If the reverse step were modelled as deterministic (no added randomness) while trained as below, the derivation of steps 7–11 would not apply; step 16 shows that a deterministic sampler is nonetheless possible, as a separate result.

**Learned weights:** $\theta$, inside $\mu_\theta$.

### Example

Generation in the toy starts from $x_4 \sim \mathcal{N}(0, I)$ in 4 dimensions and takes 4 reverse passes. For the training example, the pass the apprentice must learn goes from $x_2 = (0.487, 0.599, 0.343, -1.158)$ back toward a picture like $x_1 = (1.118, 0.447, -0.537, -0.760)$. With $\sigma_2^{2} = \tilde\beta_2 = 0.154$ (computed in step 9), each reverse pass adds fresh noise of standard deviation $0.392$. The toy's steps are large ($\beta_4 = 0.8$), so its Gaussian reverse passes are a coarse approximation; the real recipe uses 1000 small steps for this reason.

*In the repo:* `minidiffusion/minidiffusion.py::p_mean_from_eps` (step 10's form of $\mu_\theta$).

---

## Step 7 — The likelihood, and a bound that can be computed

### Why

The master wants an apprentice whose reverse passes, started from smudge, produce the pile's pictures often. The natural score is the probability the apprentice's process assigns to each picture in the pile — the higher, the better. That probability is a sum over every possible path of smudges that could have ended at that picture, and there are infinitely many paths in a space of millions of dimensions; it cannot be computed. A lower bound on it can: instead of summing over all paths, average over paths produced by the master's own smudging recipe, which is known exactly. Raising the bound raises the true probability beneath it.

### Operation

The **log-likelihood** of a picture under the apprentice's process is

$$
\log p_\theta(x_0) = \log \int p_\theta(x_{0:T})\; dx_{1:T}
$$

Multiply and divide inside the integral by the forward process $q(x_{1:T} \mid x_0) = \prod_{t=1}^{T} q(x_t \mid x_{t-1})$, then use Jensen's inequality ($\log$ of an average $\ge$ average of the $\log$, because $\log$ is concave):

$$
\log p_\theta(x_0) = \log\, \mathbb{E}_{q(x_{1:T} \mid x_0)}\!\left[\frac{p_\theta(x_{0:T})}{q(x_{1:T} \mid x_0)}\right] \;\ge\; \mathbb{E}_{q(x_{1:T} \mid x_0)}\!\left[\log \frac{p_\theta(x_{0:T})}{q(x_{1:T} \mid x_0)}\right] \;=:\; \mathrm{ELBO}(x_0)
$$

Training minimises the negative bound averaged over the pile, $L = \mathbb{E}_{x_0}\big[-\mathrm{ELBO}(x_0)\big] \ge \mathbb{E}_{x_0}\big[-\log p_\theta(x_0)\big]$.

### Terms

- **likelihood** — the probability (density) a model assigns to observed data; **log-likelihood** is its logarithm, which turns products into sums
- $\log$ — natural logarithm; quantities in natural-log units are measured in **nats** (one nat = $1/\ln 2 \approx 1.44$ bits)
- $\int \cdots\, dx_{1:T}$ — integration over every intermediate smudged picture: the sum over all paths
- $x_{1:T}$ — the **latent variables**: quantities in the model that are never observed, only summed over
- $q(x_{1:T} \mid x_0)$ — the probability of a whole smudging path under the master's recipe; known exactly and easy to sample
- $\mathbb{E}_{q}[\cdot]$ — the average over paths drawn from $q$
- **Jensen's inequality** — for a concave function $f$, $f(\mathbb{E}[Y]) \ge \mathbb{E}[f(Y)]$
- **ELBO** — evidence lower bound: the bound on the log-likelihood ("evidence") obtained this way; also called the variational bound
- $L$ — the training loss: the negative ELBO, averaged over pictures; lower is better
- **maximum likelihood** — the principle of choosing $\theta$ to make the observed data as probable as possible

### If removed

Without the bound there is no computable objective: the integral has no closed form for any useful network, and estimating it by sampling random paths from $p_\theta$ would almost never produce a path that ends near a given training picture. The bound replaces "paths the apprentice might take" with "paths the master actually took", which are free to generate.

### Example

For the training path of Part 1 ($x_0 = a$, smudged with $\varepsilon_1$ then $\varepsilon_2$), the denominator inside the bound is fully known. Using step 3, $x_t - \sqrt{1-\beta_t}\,x_{t-1} = \sqrt{\beta_t}\,\varepsilon_t$, so each forward factor is a Gaussian density evaluated at a known point:

$$
\log q(x_1 \mid x_0) = -\tfrac{4}{2}\log(2\pi \cdot 0.2) - \tfrac{1}{2}\|\varepsilon_1\|^{2} = -2\log(1.2566) - \tfrac{1}{2}(1.98) = -1.447 \text{ nats}
$$

$$
\log q(x_2 \mid x_1) = -2\log(2\pi \cdot 0.4) - \tfrac{1}{2}\|\varepsilon_2\|^{2} = -2\log(2.5133) - \tfrac{1}{2}(2.77) = -3.228 \text{ nats}
$$

The numerator — the apprentice's probability of the same path — depends on $\theta$ and is what training changes. Step 8 rearranges the ratio so that each piece is a comparison of two Gaussians.

---

## Step 8 — Splitting the bound into one comparison per level

### Why

The bound of step 7 is one expectation over whole paths, which is still awkward: estimating it means drawing whole paths, and its variance is high. The master rewrites it so that each level of smudge contributes its own term, and each term compares two things the master can write down: "what the cleaner picture would be if the original were known" against "what the apprentice predicts". The comparison is a divergence between two distributions. This is what turns one global score into a separate lesson at each level — and what later lets training practise one level at a time.

### Operation

The **Kullback–Leibler divergence** between distributions $q$ and $p$ is

$$
\mathrm{KL}(q \,\|\, p) = \mathbb{E}_{q}\!\left[\log \frac{q(y)}{p(y)}\right] \ge 0, \qquad \text{with equality only when } q = p
$$

Rewrite each forward factor for $t \ge 2$ using Bayes' rule, conditioning on $x_0$ (allowed because, given $x_{t-1}$, the forward step does not depend on $x_0$):

$$
q(x_t \mid x_{t-1}) = q(x_t \mid x_{t-1}, x_0) = \frac{q(x_{t-1} \mid x_t, x_0)\; q(x_t \mid x_0)}{q(x_{t-1} \mid x_0)}
$$

Substitute into the bound. The ratios $q(x_t \mid x_0)/q(x_{t-1} \mid x_0)$ multiply to $q(x_T \mid x_0)/q(x_1 \mid x_0)$ (a telescoping product), and the bound becomes

$$
-\mathrm{ELBO}(x_0) = \underbrace{\mathrm{KL}\big(q(x_T \mid x_0)\,\|\,p(x_T)\big)}_{L_T} + \sum_{t=2}^{T} \underbrace{\mathbb{E}_{q}\Big[\mathrm{KL}\big(q(x_{t-1} \mid x_t, x_0)\,\|\,p_\theta(x_{t-1} \mid x_t)\big)\Big]}_{L_{t-1}} \;\underbrace{-\;\mathbb{E}_{q}\big[\log p_\theta(x_0 \mid x_1)\big]}_{L_0}
$$

### Terms

- $\mathrm{KL}(q \,\|\, p)$ — how much worse, on average in nats, it is to describe draws from $q$ using $p$; zero only when they agree. Not symmetric
- **Bayes' rule** — $P(A \mid B) = P(B \mid A)\,P(A)/P(B)$; here it reverses the direction of one smudging step, given the original
- $q(x_{t-1} \mid x_t, x_0)$ — the **forward posterior**: the distribution of the slightly-less-smudged picture given both the more-smudged one and the original. Computable exactly (step 9)
- **telescoping** — a product (or sum) in which consecutive terms cancel, leaving only the first and last
- $L_T$ — how far the end of the smudging is from pure noise. Contains no learned weights
- $L_{t-1}$ — at level $t$, how far the apprentice's reverse pass is from the exact reverse pass that knows the original. One term per level, $t = 2, \dots, T$
- $L_0$ — the final pass from $x_1$ to the actual pixels: how probable the apprentice makes the true picture at the last step. The original method uses a decoder that assigns probability to the 256 possible values of each pixel

### If removed

Without the split, the loss is a single noisy number per path, and nothing tells the network which level it got wrong. With it, every term is a comparison of two Gaussians (steps 9–10), which has a closed form — no sampling inside the term at all.

### Example

$L_T$ for the toy, with $x_0 = a$ (every pixel $\pm 1$), $q(x_4 \mid x_0) = \mathcal{N}(0.196\,a,\ 0.9616\, I)$ against $\mathcal{N}(0, I)$. The KL divergence between one-dimensional Gaussians $\mathcal{N}(\mu, s^{2})$ and $\mathcal{N}(0, 1)$ is $\tfrac{1}{2}\big(s^{2} + \mu^{2} - 1 - \log s^{2}\big)$; per pixel, $\mu^{2} = 0.0384$ and $s^{2} = 0.9616$:

$$
\tfrac{1}{2}\big(0.9616 + 0.0384 - 1 - \log 0.9616\big) = \tfrac{1}{2}(0.0392) = 0.0196 \text{ nats per pixel}, \qquad L_T = 4 \times 0.0196 = 0.078 \text{ nats}
$$

For the real linear schedule, $\bar\alpha_{1000} = 4.0 \times 10^{-5}$ gives about $2.0 \times 10^{-5}$ nats per pixel, and at most 15.9 nats for a whole 512×512 colour picture. Either way, $L_T$ has no learned weights and is ignored by training. The terms that train the apprentice are the $L_{t-1}$.

---

## Step 9 — The exact reverse step, when the original is known

### Why

Each lesson $L_{t-1}$ compares the apprentice's reverse pass against the master's answer key: the exact distribution of the slightly cleaner picture, given the smudged one and the original. The master can write this answer key down because every quantity in it is a known Gaussian. It is the target the apprentice is trained to hit.

### Operation

By Bayes' rule from step 8, the posterior is proportional to the product of two Gaussians in $x_{t-1}$:

$$
q(x_{t-1} \mid x_t, x_0) \;\propto\; q(x_t \mid x_{t-1})\; q(x_{t-1} \mid x_0) \;\propto\; \exp\!\left(-\frac{\|x_t - \sqrt{\alpha_t}\,x_{t-1}\|^{2}}{2\beta_t} - \frac{\|x_{t-1} - \sqrt{\bar\alpha_{t-1}}\,x_0\|^{2}}{2(1-\bar\alpha_{t-1})}\right)
$$

The exponent is quadratic in $x_{t-1}$, so the result is Gaussian. Collecting the coefficient of $\|x_{t-1}\|^{2}$ gives the inverse variance, and collecting the linear term gives the mean (completing the square):

$$
\frac{1}{\tilde\beta_t} = \frac{\alpha_t}{\beta_t} + \frac{1}{1 - \bar\alpha_{t-1}} = \frac{1 - \bar\alpha_t}{\beta_t\,(1 - \bar\alpha_{t-1})}, \qquad \frac{\tilde\mu_t}{\tilde\beta_t} = \frac{\sqrt{\alpha_t}}{\beta_t}\,x_t + \frac{\sqrt{\bar\alpha_{t-1}}}{1 - \bar\alpha_{t-1}}\,x_0
$$

$$
q(x_{t-1} \mid x_t, x_0) = \mathcal{N}\big(\tilde\mu_t,\ \tilde\beta_t I\big), \qquad \tilde\mu_t = \frac{\sqrt{\bar\alpha_{t-1}}\,\beta_t}{1 - \bar\alpha_t}\,x_0 + \frac{\sqrt{\alpha_t}\,(1 - \bar\alpha_{t-1})}{1 - \bar\alpha_t}\,x_t, \qquad \tilde\beta_t = \frac{1 - \bar\alpha_{t-1}}{1 - \bar\alpha_t}\,\beta_t
$$

(The simplification of $1/\tilde\beta_t$ uses $\alpha_t(1 - \bar\alpha_{t-1}) + \beta_t = 1 - \bar\alpha_t$.)

### Terms

- $\propto$ — "proportional to": equal up to a factor that does not depend on $x_{t-1}$, fixed later by requiring total probability 1
- $\tilde\mu_t$ — the **posterior mean**: a fixed blend of the original $x_0$ and the smudged $x_t$
- $\tilde\beta_t$ — the **posterior variance**, a number per level that depends only on the schedule; always smaller than $\beta_t$, because knowing the original removes uncertainty
- **completing the square** — rewriting $A\|y\|^{2} - 2B \cdot y$ as $A\|y - B/A\|^{2}$ plus a constant, which exposes a Gaussian's mean $B/A$ and variance $1/A$

### If removed

Without the closed-form answer key, each lesson $L_{t-1}$ would have to be estimated by sampling, and the training signal would be far noisier. The closed form is what makes each lesson a single squared distance.

### Example

At $t = 2$ with $\bar\alpha_1 = 0.8$, $\bar\alpha_2 = 0.48$, $\alpha_2 = 0.6$, $\beta_2 = 0.4$:

$$
\frac{\sqrt{0.8}\times 0.4}{0.52} = 0.6880, \qquad \frac{\sqrt{0.6}\times 0.2}{0.52} = 0.2979, \qquad \tilde\beta_2 = \frac{0.2}{0.52}\times 0.4 = 0.1538
$$

$$
\tilde\mu_2 = 0.6880\,(1, 1, -1, -1) + 0.2979\,(0.487, 0.599, 0.343, -1.158) = (0.833,\ 0.867,\ -0.586,\ -1.033)
$$

The answer key says: given $x_2$ and knowing the original was $a$, the cleaner picture is centred on $(0.833, 0.867, -0.586, -1.033)$ with spread $\sqrt{0.1538} = 0.392$ per pixel. The actual $x_1 = (1.118, 0.447, -0.537, -0.760)$ from Part 1 lies within about one spread of it in every pixel ($0.29$, $-0.42$, $0.05$, $0.27$ away, i.e. $0.7$, $1.1$, $0.1$, $0.7$ spreads). The "top bright" pattern, faded in $x_2$, is restored in $\tilde\mu_2$.

---

## Step 10 — From comparing distributions to predicting the smudge

### Why

The lesson at each level compares two Gaussians with the same fixed spread, so the only thing that can differ is where they are centred: the lesson is "put your mean where the answer key's mean is". The answer key's mean is a blend of the original and the smudged picture. The apprentice sees the smudged picture but not the original, and by step 4 the original is the smudged picture minus the smudge, rescaled. So the master can ask the apprentice for the missing ingredient directly: name the smudge. A correct smudge gives a correct original, which gives a correct mean. This choice of what the network outputs — the noise, rather than the mean or the picture — is a **parameterisation**, and it is the step that makes the objective a noise-prediction problem.

### Operation

For two Gaussians with equal isotropic variance $\sigma_t^{2}$, the divergence is a scaled squared distance between means:

$$
\mathrm{KL}\big(\mathcal{N}(\tilde\mu_t, \tilde\beta_t I)\,\|\,\mathcal{N}(\mu_\theta, \sigma_t^{2} I)\big) = \frac{1}{2\sigma_t^{2}}\,\|\tilde\mu_t - \mu_\theta\|^{2} + C_t
$$

Substitute $x_0 = \big(x_t - \sqrt{1 - \bar\alpha_t}\,\varepsilon\big)/\sqrt{\bar\alpha_t}$ (step 4 solved for $x_0$) into $\tilde\mu_t$ of step 9. The coefficient of $x_t$ simplifies to $1/\sqrt{\alpha_t}$ and the coefficient of $\varepsilon$ to $-\beta_t/\big(\sqrt{\alpha_t}\sqrt{1 - \bar\alpha_t}\big)$:

$$
\tilde\mu_t = \frac{1}{\sqrt{\alpha_t}}\left(x_t - \frac{\beta_t}{\sqrt{1 - \bar\alpha_t}}\,\varepsilon\right)
$$

So parameterise the apprentice's mean the same way, with a network $\varepsilon_\theta$ that outputs a predicted smudge:

$$
\mu_\theta(x_t, t) = \frac{1}{\sqrt{\alpha_t}}\left(x_t - \frac{\beta_t}{\sqrt{1 - \bar\alpha_t}}\,\varepsilon_\theta(x_t, t)\right)
$$

Then the difference of means is a scaled difference of smudges, and the lesson at level $t$ becomes

$$
L_{t-1} = \mathbb{E}_{x_0,\,\varepsilon}\!\left[\frac{\beta_t^{2}}{2\sigma_t^{2}\,\alpha_t\,(1 - \bar\alpha_t)}\;\big\|\varepsilon - \varepsilon_\theta\big(\sqrt{\bar\alpha_t}\,x_0 + \sqrt{1 - \bar\alpha_t}\,\varepsilon,\ t\big)\big\|^{2}\right] + C_t
$$

### Terms

- $C_t$ — terms of the divergence that do not involve $\theta$ (they depend only on $\tilde\beta_t$ and $\sigma_t^{2}$); irrelevant to training
- $\varepsilon_\theta(x_t, t)$ — the network's output: its guess of the smudge that turned some picture into $x_t$ at level $t$. Same shape as $x_t$
- **parameterisation** — the choice of which quantity the network outputs; the mean, the original picture, or the noise can each be computed from the others by a fixed linear formula, but they train differently (step 12)
- $\dfrac{\beta_t^{2}}{2\sigma_t^{2}\alpha_t(1 - \bar\alpha_t)}$ — the **weight** of level $t$ in the true bound; a number fixed by the schedule
- $\sqrt{\bar\alpha_t}\,x_0 + \sqrt{1 - \bar\alpha_t}\,\varepsilon$ — the smudged picture, produced by step 4's jump; the network sees only this and $t$

### If removed

Predicting the mean directly also works, but the target $\tilde\mu_t$ is almost identical to the input $x_t$ at small smudge levels, so the network spends its capacity reproducing its own input; the noise is what is genuinely unknown, and it has unit variance at every level. The original work found noise prediction, combined with the simplified loss of step 11, gave markedly better pictures than mean prediction (step 11 gives the measured effect; step 12 the reason the noise target behaves well).

**Learned weights:** $\theta$, inside $\varepsilon_\theta$.

### Example

At $t = 2$, the two coefficients are $1/\sqrt{0.6} = 1.2910$ and $0.4/\sqrt{0.52} = 0.5547$. With the true smudge $\bar\varepsilon$, the formula reproduces the answer-key mean of step 9:

$$
1.2910\,\Big((0.487, 0.599, 0.343, -1.158) - 0.5547\,(-0.286, -0.130, 1.437, -0.645)\Big) = (0.833,\ 0.867,\ -0.586,\ -1.033) \;\checkmark
$$

With $\sigma_2^{2} = \tilde\beta_2 = 0.1538$, the weight is $0.16/(2 \times 0.1538 \times 0.6 \times 0.52) = 1.667$. An untrained apprentice that outputs $\varepsilon_\theta = 0$ predicts the mean $1.2910\,x_2 = (0.628, 0.774, 0.443, -1.495)$, and its lesson value is

$$
1.667 \times \|\bar\varepsilon - 0\|^{2} = 1.667 \times 2.579 = 4.299 \text{ nats}
$$

which equals $\|\tilde\mu_2 - \mu_\theta\|^{2}/(2 \times 0.1538)$ computed directly, as it must.

*In the repo:* `minidiffusion/minidiffusion.py::posterior`, `p_mean_from_eps`; `tests/test_objective.py` checks the identity above.

---

## Step 11 — The simplified loss

### Why

The bound gives each level its own weight. The weights are large where smudge is light and small where it is heavy, so the bound concentrates the apprentice's practice on nearly-clean pictures — fine detail. That is what maximises likelihood, but it is not what makes pictures look right: the overall layout of a picture is decided at heavy smudge, where the bound's weights are small. Dropping the weights altogether — every level counts equally, and the level is drawn at random for each example — shifts practice toward the heavy-smudge levels. The original work found this unweighted loss produced much better pictures at a small cost in likelihood. It is the loss nearly every diffusion model since has trained on, with only the weighting varied.

### Operation

$$
L_{\text{simple}}(\theta) = \mathbb{E}_{t \sim \mathcal{U}\{1, \dots, T\},\; x_0 \sim \text{pile},\; \varepsilon \sim \mathcal{N}(0, I)}\Big[\big\|\varepsilon - \varepsilon_\theta\big(\sqrt{\bar\alpha_t}\,x_0 + \sqrt{1 - \bar\alpha_t}\,\varepsilon,\ t\big)\big\|^{2}\Big]
$$

The $t = 1$ term uses the same form in place of the pixel decoder $L_0$, and $L_T$ is dropped. Implementations usually average the squared error over the $d$ pixels instead of summing; that rescales the loss by $1/d$ and changes nothing else.

### Terms

- $L_{\text{simple}}$ — the **simplified loss**: plain mean squared error between true and predicted smudge
- $t \sim \mathcal{U}\{1, \dots, T\}$ — the level is drawn uniformly at random for each training example
- **reweighting** — any choice of per-level weights in front of the squared error; the bound's weights are one choice, uniform weights another. Later methods choose weights deliberately (step 22)
- **Fréchet Inception distance (FID)** — a standard measure of generated-picture quality: the distance between statistics of generated and real pictures, computed in the feature space of a fixed image-recognition network. Lower is better
- **bits per dimension** — negative log-likelihood divided by the number of pixel values, in bits; lower is better

### If removed

Training on the exact bound weights gives an apprentice that is good at polishing nearly finished pictures and poor at laying out new ones. In the original measurements on 32×32 colour pictures, the bound-trained model scored FID 13.5 and the simplified-loss model FID 3.2, while likelihood moved only from at most 3.70 to at most 3.75 bits per dimension. The pictures looked far better and were slightly less probable.

### Example

The bound's weights for the toy ($\sigma_t^{2} = \tilde\beta_t$) and for the real linear schedule ($\sigma_t^{2} = \beta_t$, where the weight simplifies to $\beta_t/(2\alpha_t(1 - \bar\alpha_t))$):

| Level | Toy $t = 2$ | Toy $t = 3$ | Toy $t = 4$ | Real $t = 1$ | Real $t = 10$ | Real $t = 100$ | Real $t = 500$ | Real $t = 1000$ |
|---|---|---|---|---|---|---|---|---|
| Bound weight | 1.667 | 1.442 | 2.475 | 0.500 | 0.074 | 0.010 | 0.0055 | 0.010 |
| $L_{\text{simple}}$ weight | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |

In the real schedule the bound weights the lightest smudge level 49 times more than the heaviest; $L_{\text{simple}}$ weights them equally. For the training example, the untrained apprentice ($\varepsilon_\theta = 0$) scores

$$
L_{\text{simple}} = \|\bar\varepsilon\|^{2} = 0.286^{2} + 0.130^{2} + 1.437^{2} + 0.645^{2} = 2.579
$$

(0.645 per pixel when averaged over the 4 pixels). Step 12 computes the best score any apprentice can achieve on this example — it is not zero.

*In the repo:* `minidiffusion/minidiffusion.py::loss_eps`.

---

## Step 12 — Why noise prediction works: the best guess points toward the pile

### Why

The apprentice cannot always know which smudge was added. The same smudged picture could have come from "top bright" with one smudge or from "left bright" with another; at heavy smudge both are plausible. Under a squared-error loss, the best the apprentice can do is to answer with the average smudge over every way the picture could have arisen, weighted by how plausible each is. That average has a precise meaning. It is a scaled version of the direction in which the smudged picture would have to move to become more probable under the smudged pile — the **score**. So an apprentice trained to predict noise is, exactly, learning at every smudge level an arrow that points from the current picture toward the pile. Generation (Part 3) follows those arrows. Noise prediction is also a well-behaved regression: the target always has unit variance, whatever the level, so errors at different levels are on the same scale.

The averaging that produced a useless blur in step 1 is now harmless. Here the average is used only to take one small step, fresh randomness is added, and the question is asked again at a lighter smudge, where fewer pictures remain plausible.

### Operation

The squared-error-optimal prediction is the conditional mean (step 1's result, applied for each $x_t$):

$$
\varepsilon^{*}(x_t, t) = \mathbb{E}\big[\varepsilon \mid x_t\big] = \frac{x_t - \sqrt{\bar\alpha_t}\;\mathbb{E}[x_0 \mid x_t]}{\sqrt{1 - \bar\alpha_t}}
$$

**Tweedie's formula** links the posterior mean of the original to the score of the smudged distribution $p_t$:

$$
\mathbb{E}[x_0 \mid x_t] = \frac{x_t + (1 - \bar\alpha_t)\,\nabla_{x_t}\log p_t(x_t)}{\sqrt{\bar\alpha_t}} \quad\Longrightarrow\quad \varepsilon^{*}(x_t, t) = -\sqrt{1 - \bar\alpha_t}\;\nabla_{x_t}\log p_t(x_t)
$$

For a pile of $N$ pictures, $p_t$ is a mixture of $N$ Gaussians, and the posterior mean has a closed form — a softmax over the pile:

$$
p_t(x_t) = \frac{1}{N}\sum_{n=1}^{N}\mathcal{N}\big(x_t;\ \sqrt{\bar\alpha_t}\,x^{(n)},\ (1 - \bar\alpha_t) I\big), \qquad w_n(x_t) = \operatorname{softmax}_n\!\left(-\frac{\|x_t - \sqrt{\bar\alpha_t}\,x^{(n)}\|^{2}}{2(1 - \bar\alpha_t)}\right), \qquad \mathbb{E}[x_0 \mid x_t] = \sum_{n} w_n\, x^{(n)}
$$

> **Refresher — from M2: attention as a softmax-weighted average.** In attention, each position computes a score against every other position (a scaled dot product of query and key), turns the row of scores into positive weights summing to one with the softmax $\operatorname{softmax}(z)_n = e^{z_n}/\sum_k e^{z_k}$, and outputs the weighted sum of the other positions' value vectors. The softmax depends only on differences between scores, so adding a constant to all of them changes nothing.

The optimal denoiser has the same shape: scores are negative squared distances to each faded pile picture, the softmax turns them into plausibility weights, and the output is the weighted sum of the pile pictures.

### Terms

- $\varepsilon^{*}$ — the **optimal denoiser** output: the best possible noise prediction under squared error
- $\mathbb{E}[\varepsilon \mid x_t]$ — the average of the smudge over all (original, smudge) pairs that produce $x_t$, weighted by probability
- $\mathbb{E}[x_0 \mid x_t]$ — the **posterior mean** of the original: the plausibility-weighted blend of pile pictures
- $p_t$ — the distribution of pictures smudged to level $t$: the pile blurred by Gaussian noise
- $\nabla_{x_t}\log p_t(x_t)$ — the **score**: the gradient (vector of partial derivatives) of the log-density; it points in the direction of steepest increase of probability
- **Tweedie's formula** — the identity above, valid for Gaussian noise; it says that the best denoised guess is the noisy point moved along the score
- $w_n(x_t)$ — the plausibility that pile picture $n$ produced $x_t$; positive, summing to one
- **denoising score matching** — the name for training a network to output the score by asking it to predict added noise; diffusion training is this, at every smudge level at once
- **irreducible loss** — the part of the loss no apprentice can remove, because the answer is genuinely uncertain given the input

### If removed

An apprentice that predicted the original picture directly would face, at heavy smudge, step 1's problem: its best answer is a blur. Its errors at heavy smudge would also be numerically huge compared to those at light smudge, so training would be dominated by a few levels. The noise target keeps every level on the same scale, and its optimum is exactly the score field that sampling needs.

The exact optimal denoiser for a finite pile is also a warning: a sampler driven by it can only reproduce pile pictures. A real network cannot represent it exactly, smooths it, and thereby produces new pictures — why that smoothing generalises in the right way is an active research question. `[CONTESTED]`

**Learned weights:** a trained network approximates $\varepsilon^{*}$; the formula above is the target it approaches.

### Example

At the training example ($x_2 = (0.487, 0.599, 0.343, -1.158)$, $\sqrt{\bar\alpha_2} = 0.6928$, $1 - \bar\alpha_2 = 0.52$), the faded pile pictures are $0.6928\,a$ and $0.6928\,b$:

| Pile picture | Squared distance $\lVert x_2 - 0.6928\,x^{(n)}\rVert^2$ | Score $-\text{dist}/(2 \times 0.52)$ | Weight $w_n$ |
|---|---|---|---|
| $a$ (top bright) | 1.341 | $-1.290$ | **0.664** |
| $b$ (left bright) | 2.051 | $-1.972$ | 0.336 |

$$
\mathbb{E}[x_0 \mid x_2] = 0.664\,(1, 1, -1, -1) + 0.336\,(1, -1, 1, -1) = (1.000,\ 0.329,\ -0.329,\ -1.000)
$$

$$
\varepsilon^{*} = \frac{(0.487, 0.599, 0.343, -1.158) - 0.6928\,(1.000, 0.329, -0.329, -1.000)}{0.7211} = (-0.286,\ 0.515,\ 0.792,\ -0.645)
$$

$$
\text{score} = -\varepsilon^{*}/0.7211 = (0.397,\ -0.715,\ -1.098,\ 0.895)
$$

The two pictures agree on pixels 1 and 4, so the optimal guess there is certain and matches the true smudge exactly ($-0.286$, $-0.645$). On pixels 2 and 3 they disagree, and the guess hedges two-to-one toward "top bright". The best achievable loss on this example is

$$
\|\bar\varepsilon - \varepsilon^{*}\|^{2} = 0 + (0.130 + 0.515)^{2} + (1.437 - 0.792)^{2} + 0 = 0.832
$$

against 2.579 for the untrained apprentice. Averaged over which picture could have produced this $x_2$, the expected loss is $0.664 \times 0.832 + 0.336 \times 3.259 = 1.647$ — the irreducible loss at this input. The score says: lower pixels 2 and 3 toward the hedged blend ($0.6928 \times 0.329 = 0.228$ and $-0.228$), raise pixel 4 back up toward the faded $-0.693$ (it overshot to $-1.158$), and lift pixel 1 toward the faded $0.693$. Every component points from $x_2$ toward the plausibility-weighted faded pile.

*In the repo:* `minidiffusion/minidiffusion.py::ideal_eps` (the exact denoiser for any finite pile); `tests/test_ideal.py` reproduces this table.

---

## Step 13 — The apprentice's hands: the network that predicts the smudge

### Why

The apprentice must look at a whole smudged picture, plus a note of how heavy the smudge is, and output a smudge of exactly the same size. Two shapes of network do this. The older one works like a restorer who first steps back to see the composition at low resolution, then leans in to fix detail, keeping notes from each distance — a U-Net. The newer one cuts the picture into tiles and lets every tile consult every other tile, exactly as tokens consult each other in a language model — a diffusion transformer. In both, the smudge level is fed in as a number vector so that one network serves every level.

### Operation

**Timestep embedding** — the level $t$ becomes a vector by sinusoids of geometrically spaced frequencies, then a small learned network:

$$
\mathrm{emb}(t) = \big(\sin(t\,\omega_0),\ \cos(t\,\omega_0),\ \dots,\ \sin(t\,\omega_{k-1}),\ \cos(t\,\omega_{k-1})\big), \qquad \omega_j = 10000^{-2j/(2k)}
$$

**U-Net** — a stack of **convolutions** that halve the resolution several times (the down path), then double it back (the up path), with each up-path stage receiving a copy of the matching down-path stage's output (a skip connection). The embedding of $t$ is added inside every stage; attention layers are inserted at the low resolutions. Input and output: $H \times W \times C$.

**Diffusion transformer (DiT)** — cut the (compressed, step 19) picture into $P \times P$ patches, flatten each patch into a vector, project it to width $D$ to give one token per patch, add position information, run $L$ transformer blocks with **no causal mask**, and project each token back to a $P \times P \times C$ patch of predicted noise. The level $t$ (and any class label) conditions every block by producing the scale and shift of its normalisation (**adaptive layer norm**). Tokens: $(H/P)(W/P)$.

$$
\varepsilon_\theta: \mathbb{R}^{H \times W \times C} \times \{1, \dots, T\} \to \mathbb{R}^{H \times W \times C}
$$

### Terms

- **timestep embedding** — the vector that tells the network the smudge level; sinusoidal like the position encoding of the original transformer, then transformed by learned layers
- $k$ — half the embedding width; $\omega_j$ — the frequency of pair $j$, from 1 down to about $1/10000$
- **convolution** — a small grid of learned weights (a **filter**, typically 3×3) slid across the picture; at each location the output is the dot product of the filter with the pixels under it. Local, and the same weights everywhere
- **U-Net** — the down-then-up convolutional network with skip connections between matching resolutions, named for the shape of its diagram
- **skip connection** — passing an earlier stage's output forward and adding or attaching it to a later one, so that fine detail lost during down-sampling is available again
- **patch** — a $P \times P$ square of the picture; **patchify** — cutting a picture into patches and flattening each into one token
- $D$ — the transformer's width (numbers per token); $L$ — number of blocks
- **no causal mask** — every patch may attend to every other patch, including those "after" it: a picture has no reading order, and the whole picture is processed at once, like a language model's prefill (M5's term for processing a whole prompt in one pass, as opposed to decode, which adds one token at a time)
- **adaptive layer norm** — a normalisation whose scale and shift are computed from the conditioning (level, class) instead of being fixed learned numbers

### If removed

Without the level as an input, one network would have to guess how heavy the smudge is from the picture alone — possible at extremes, unreliable in between, and the same smudged picture can arise at neighbouring levels with different correct answers. Without the down-and-up structure or attention, each output pixel sees only a small neighbourhood, and the network cannot make the whole picture consistent (one face, two different eye colours). Without skip connections, the up path must re-create fine detail from a coarse summary and blurs it.

**Learned weights:** all filters, projections, transformer blocks and the embedding's learned layers.

### Example

For the training example the network receives $x_2 = (0.487, 0.599, 0.343, -1.158)$ and $t = 2$. With $k = 2$ (frequencies $\omega_0 = 1$, $\omega_1 = 0.01$), the sinusoidal part of the embedding is

$$
\mathrm{emb}(2) = \big(\sin 2,\ \cos 2,\ \sin 0.02,\ \cos 0.02\big) = (0.909,\ -0.416,\ 0.020,\ 1.000)
$$

The network must output 4 numbers; a perfect network outputs $\varepsilon^{*} = (-0.286, 0.515, 0.792, -0.645)$ from step 12. A 2×2 picture with $P = 1$ is 4 tokens, one per pixel. Real scale: the original diffusion model for 32×32 colour pictures was a U-Net of 35.7 million parameters; the Stable Diffusion 1.x U-Net has about 860 million; current production image models are diffusion-style transformers of 2 to 12 billion parameters, processing a 1024×1024 picture compressed to 128×128 and cut into 2×2 patches, which gives $64 \times 64 = 4{,}096$ tokens.

*In the repo:* `minidiffusion/minidiffusion.py::timestep_embedding`, `MLPDenoiser` (2-D and toy data), `TinyUNet` (MNIST, a standard set of 28×28 greyscale handwritten digits).

---

## Step 14 — The training loop, and what changes from M2's recipe

### Why

Training is the master's routine, repeated millions of times: take a picture from the pile, pick a smudge level at random, smudge it in one jump, ask the apprentice for the smudge, and correct the apprentice by the squared error. Each repetition teaches one level on one picture. The loop is the same gradient-descent loop as for a language model; what changes is the lesson and a few settings of the recipe. One addition matters a great deal: the master keeps a slowly updated copy of the apprentice — an average of its recent states — and it is the copy, not the apprentice itself, that does the generating. Generation chains many network calls, and small step-to-step jitter in the weights compounds over the chain; the averaged copy removes it.

### Operation

Repeat until the step budget is spent:

$$
\begin{aligned}
&x_0 \sim \text{pile (a batch of } B \text{ pictures)}, \quad t \sim \mathcal{U}\{1, \dots, T\}, \quad \varepsilon \sim \mathcal{N}(0, I) \\
&x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1 - \bar\alpha_t}\,\varepsilon \\
&\mathcal{L} = \tfrac{1}{B}\textstyle\sum_{\text{batch}} \|\varepsilon - \varepsilon_\theta(x_t, t)\|^{2}, \qquad \theta \leftarrow \text{optimiser step on } \nabla_\theta \mathcal{L} \\
&\theta_{\text{EMA}} \leftarrow \gamma\,\theta_{\text{EMA}} + (1 - \gamma)\,\theta
\end{aligned}
$$

> **Refresher — from M2 §10: the training recipe.** `minigpt` minimises cross-entropy — the negative log-probability its softmax gives the correct next token — and trains with the AdamW optimiser at $\beta = (0.9, 0.95)$, weight decay 0.1 on weight matrices and none on normalisation gains, gradient clipping at a global norm of 1.0, a linear warmup over the first 1–2% of steps to a peak learning rate that falls with model size, then cosine decay to 10% of peak, with batch size counted in tokens. $\beta_2 = 0.95$ was chosen so the optimiser's running estimate of gradient scale reacts quickly to the loss spikes of language-model training.

What changes for a denoising objective, in the original diffusion recipe and its common descendants:

| Setting | M2 §10 (`minigpt`) | Denoising recipe | Why it changes |
|---|---|---|---|
| Loss | cross-entropy on the next token | squared error on the noise, level drawn per example | step 11 |
| Optimiser | AdamW, $\beta = (0.9, 0.95)$ | Adam at standard settings, $\beta = (0.9, 0.999)$; some later recipes use 0.99 | loss spikes are less of a concern; noise targets are well-scaled at every level |
| Weight decay | 0.1 on matrices | none in the original; small (0.01) in some later recipes | overfitting is handled by data augmentation and dropout instead |
| Learning rate | warmup, then cosine decay | $2 \times 10^{-4}$ held constant (original, 32×32); $2 \times 10^{-5}$ for 256×256 pictures | the averaged copy, not a decayed schedule, delivers the final low-noise weights |
| Weight averaging | none | exponential moving average, $\gamma = 0.9999$; samples are drawn from $\theta_{\text{EMA}}$ | generation chains many calls; weight jitter compounds |
| Dropout | none | 0.1 on 32×32 colour pictures | without it the original model's samples showed overfitting artefacts |
| Batch | counted in tokens | counted in pictures: 128 (32×32), 64 (256×256) | each picture is one example at one level |
| Attention mask | causal | none | a picture has no reading order |

### Terms

- $B$ — batch size: the number of pictures per optimiser step
- $\mathcal{L}$ — the batch loss: $L_{\text{simple}}$ estimated on $B$ random (picture, level, smudge) triples
- **optimiser step** — one update of $\theta$ using the gradient, here by Adam (adaptive moment estimation), which scales each weight's step by running estimates of its gradient's mean and magnitude
- $\theta_{\text{EMA}}$ — the **exponential moving average** of the weights: a running average in which each new state counts for a fraction $1 - \gamma$
- $\gamma$ — the averaging rate; with $\gamma = 0.9999$, a weight state's influence halves every $\ln 2/(1 - \gamma) \approx 6{,}931$ steps
- **dropout** — during training, setting a random fraction of a layer's outputs to zero each step, so the network cannot rely on any single path; off at generation time
- **data augmentation** — training on transformed copies of pile pictures (mirror images, for instance) to enlarge the pile

### If removed

Without random levels per example, the apprentice would be taught levels in some order and forget the early ones. Without the averaged copy, samples from the raw weights are visibly noisier, because the weights at any single step carry the jitter of that step's batch, and a generation chain of hundreds of calls amplifies it. Without dropout on a small pile, the apprentice memorises the pile and the exact-denoiser problem of step 12 appears in practice.

**Learned weights:** $\theta$ (trained), $\theta_{\text{EMA}}$ (averaged, used for generation).

### Example

One training step on the toy, with $B = 1$ and the training example drawn: $x_0 = a$, $t = 2$, $\varepsilon = \bar\varepsilon$, $x_2 = (0.487, 0.599, 0.343, -1.158)$. The untrained apprentice outputs about zero and scores $\mathcal{L} = 2.579$ (step 11). The gradient moves its output toward $\bar\varepsilon$ on this example. Over many steps, drawing both pictures, all levels and fresh smudges, the outputs converge toward $\varepsilon^{*}$ — the hedged answer — and the loss on inputs near this $x_2$ settles at the irreducible 1.647, not zero (step 12). The original 32×32 model took 800,000 steps at batch 128: about 102 million (picture, level, smudge) lessons, in 10.6 hours on one TPU v3-8 board (tensor processing unit, Google's accelerator; roughly comparable to 8 graphics processors).

*In the repo:* `minidiffusion/train.py::train` (`--objective eps`), `minidiffusion/minidiffusion.py::EMA`.

---

*Part 2 ends with a trained apprentice: given any smudged picture and its level, it predicts the smudge — at best, the plausibility-weighted average smudge, which is a scaled arrow toward the pile. For the training example the perfect apprentice says $\varepsilon^{*} = (-0.286, 0.515, 0.792, -0.645)$. Part 3 uses those arrows to make a picture from nothing.*

---

## Part 3 — Making a picture (steps 15 to 18)

```mermaid
flowchart LR
    Z["Pure smudge x_T"] --> NET1["Apprentice: predict smudge"]
    NET1 --> STEP["Remove part of it (step 15 or 16)"]
    STEP --> FRESH["Ancestral only: add fresh randomness"]
    FRESH --> NEXT["Slightly cleaner x_(t-1)"]
    NEXT -->|"repeat for every pass"| NET1
    NEXT -->|"after the last pass"| OUT[New picture]
    SLIP["Commission slip (prompt)"] -.->|"steps 17-18"| NET1
```

Generation runs Part 1 backwards. It starts from pure smudge. At each pass the apprentice names the smudge, part of it is removed, and the picture becomes slightly cleaner. Steps 15 and 16 are two ways of taking a pass. Steps 17 and 18 add the commission slip.

The running example now starts from one fixed draw of pure smudge, shared by every sampler in this part and the next:

$$
x_4 = (0.3,\ 1.1,\ -0.7,\ 0.4)
$$

The perfect apprentice of step 12 plays the network throughout, so every number below is what an ideally trained model would produce.

## Step 15 — Ancestral sampling: undo a little, then re-roll a little

### Why

The apprentice is handed a sheet of pure smudge and asked for a picture. One pass cannot do it: the best single guess from pure smudge is the blur of step 1. Instead, the apprentice takes the reverse passes it was trained for. At each pass it names the smudge and removes the corresponding amount. It then adds back a small, fresh dose of randomness, exactly as the reverse process of step 6 prescribes. The fresh dose matters. Each pass's guess is a hedge between the pictures still plausible, and the fresh randomness lets the chain commit to one of them instead of sliding to their average. Because every pass draws on the random choices made before it, this is **ancestral sampling**, the sampler that comes with the derivation of Part 2.

### Operation

For $t = T, T-1, \dots, 1$:

$$
\hat\varepsilon = \varepsilon_\theta(x_t, t), \qquad x_{t-1} = \underbrace{\frac{1}{\sqrt{\alpha_t}}\left(x_t - \frac{\beta_t}{\sqrt{1 - \bar\alpha_t}}\,\hat\varepsilon\right)}_{\mu_\theta(x_t,\,t)\ \text{(step 10)}} + \sigma_t\, z_t, \qquad z_t \sim \mathcal{N}(0, I), \quad z_1 = 0
$$

The cost is $T$ network calls per picture, so $\mathrm{NFE} = T$.

### Terms

- $\hat\varepsilon$ — the apprentice's smudge prediction at this pass
- $\mu_\theta(x_t, t)$ — the predicted centre of the cleaner picture: the current picture with the predicted smudge partly removed and the fade undone
- $\sigma_t$ — the spread of the fresh randomness, $\sqrt{\tilde\beta_t}$ here (step 9)
- $z_t$ — a fresh standard-normal draw at pass $t$; no randomness is added at the last pass, so the output is the final mean
- **ancestral sampling** — drawing each step from the learned reverse distribution given the previous step; the original diffusion sampler
- **NFE** — number of function evaluations: network calls per generated sample

### If removed

Without the fresh randomness, while keeping the same means, the chain systematically under-shoots: each mean is a hedge, and nothing restores the spread lost to hedging, so samples drift toward the pile's average and come out washed out. Step 16 shows the correct way to drop the randomness, which also changes the update. Without the many small passes, the sampler is one pass from pure smudge, which returns the blur.

**Network evaluation:** one per pass, $T$ per picture.

### Example

The four passes from $x_4 = (0.3, 1.1, -0.7, 0.4)$, with fixed fresh draws $z_4 = (-0.5, 0.2, 0.9, -0.3)$, $z_3 = (0.4, -0.6, 0.1, 0.7)$, $z_2 = (-0.2, 0.5, -0.8, 0.3)$. "Plausibility" is the step 12 weight $(w_a, w_b)$ that the perfect apprentice puts on each pile picture:

| Pass | Plausibility $(w_a, w_b)$ | Predicted smudge $\hat\varepsilon$ | Mean $\mu_\theta$ | Spread $\sigma_t$ | Result $x_{t-1}$ |
|---|---|---|---|---|---|
| $t = 4$ | (0.68, 0.32) | (0.106, 1.052, −0.644, 0.608) | (0.477, 0.541, −0.391, −0.214) | 0.820 | (0.067, 0.705, 0.347, −0.460) |
| $t = 3$ | (0.60, 0.40) | (−0.413, 0.691, 0.479, −0.024) | (0.542, 0.386, 0.042, −0.702) | 0.621 | (0.790, 0.013, 0.105, −0.267) |
| $t = 2$ | (0.44, 0.56) | (0.135, 0.135, 0.028, 0.591) | (0.924, −0.080, 0.115, −0.768) | 0.392 | (0.845, 0.117, −0.199, −0.650) |
| $t = 1$ | (0.94, 0.06) | (−0.110, −1.515, 1.330, 0.547) | (1.000, 0.888, −0.888, −1.000) | 0 | **(1.000, 0.888, −0.888, −1.000)** |

The chain wavers. At $t = 2$ the fresh randomness had pushed it toward "left bright" (0.56). At $t = 1$ it settled on "top bright" (0.94), and the output is a slightly soft "top bright". With only four passes the last one carries a large step, which is why the result is not exactly $a$. With $T = 1000$ small passes the final plausibility reaches 1 and the output is a clean picture. The cost is 4 network calls here, and 1000 for the original recipe.

*In the repo:* `minidiffusion/minidiffusion.py::sample_ancestral`.

---

## Step 16 — Deterministic sampling, and skipping passes

### Why

A thousand calls per picture is too slow for production. The fix keeps the trained apprentice and changes how the workbench passes are taken. At each pass the apprentice's prediction implies a guess of the finished picture, by step 4 solved for $x_0$. The restorer can then move directly to any lighter smudge level by re-smudging that guess with the same smudge just predicted, instead of drawing fresh randomness. No randomness is added, so the whole chain is fixed once the starting sheet is chosen, and the steps can be much larger: four passes or two, instead of a thousand. This is the **denoising diffusion implicit model (DDIM)** sampler. It needs no retraining, because the training of Part 2 only ever involved single jumps from $x_0$ to $x_t$, which this sampler respects.

### Operation

For a decreasing sequence of levels $t \to s$ (for example $4 \to 2 \to 0$):

$$
\hat\varepsilon = \varepsilon_\theta(x_t, t), \qquad \hat x_0 = \frac{x_t - \sqrt{1 - \bar\alpha_t}\,\hat\varepsilon}{\sqrt{\bar\alpha_t}}, \qquad x_s = \sqrt{\bar\alpha_s}\,\hat x_0 + \sqrt{1 - \bar\alpha_s}\,\hat\varepsilon, \qquad \bar\alpha_0 = 1
$$

The cost is $\mathrm{NFE}$ = the number of passes taken, chosen at sampling time.

### Terms

- $\hat x_0$ — the apprentice's current guess of the finished picture, implied by its smudge prediction
- $s$ — the level to move to; any level lower than $t$, not necessarily $t - 1$
- **deterministic sampler** — one with no randomness after the starting draw; the same $x_T$ always gives the same picture
- **DDIM** — the sampler above. It corresponds to following an ordinary differential equation from noise to data, the **probability-flow ODE**, whose solutions have at every level the same distribution as the ancestral chain
- **ordinary differential equation (ODE)** — an equation $dx/dt = f(x, t)$ giving a velocity at every point; following it from a starting point traces a path

### If removed

Without a sampler that can skip levels, the cost of a picture is fixed by the training schedule: 1000 calls, about 1000 times the cost of one network call. The deterministic sampler also gives each starting sheet a fixed picture, which makes it possible to edit a picture by editing its starting smudge, and to compare models on identical starting points.

**Network evaluation:** one per pass taken.

### Example

The same start $x_4 = (0.3, 1.1, -0.7, 0.4)$, four passes:

| Pass | Plausibility $(w_a, w_b)$ | Guess $\hat x_0$ | Result $x_s$ |
|---|---|---|---|
| $4 \to 3$ | (0.68, 0.32) | (1.000, 0.351, −0.351, −1.000) | (0.534, 1.099, −0.732, 0.108) |
| $3 \to 2$ | (0.88, 0.12) | (1.000, 0.759, −0.759, −1.000) | (0.769, 1.141, −0.847, −0.255) |
| $2 \to 1$ | (0.995, 0.005) | (1.000, 0.990, −0.990, −1.000) | (0.942, 1.168, −0.985, −0.623) |
| $1 \to 0$ | (1.00, 0.00) | (1.000, 1.000, −1.000, −1.000) | **(1, 1, −1, −1)** $= a$ |

Two passes ($4 \to 2 \to 0$, 2 network calls): $x_2 = (0.769, 1.002, -0.707, -0.255)$, then $x_0 = (1.000, 0.979, -0.979, -1.000)$, which is "top bright" to within 0.02 per pixel.

From the same starting sheet, the deterministic sampler commits steadily to "top bright" and reaches it exactly in four calls. The ancestral chain wandered and ended softer. Halving the calls to two costs 0.02 per pixel here. In real models the trade is steeper: the deterministic sampler was reported to match thousand-call ancestral quality at roughly 50 to 100 calls, higher-order solvers (step 21) bring that to a few tens, and below about ten calls quality falls off unless the model is distilled (step 23).

*In the repo:* `minidiffusion/minidiffusion.py::sample_ddim` (`steps=` any count).

---

## Step 17 — Conditioning: the commission slip

### Why

A useful workshop makes the picture the client asked for, not a random picture from the pile. So each training picture comes with its **commission slip** (caption, class label), and the apprentice learns to predict the smudge given the smudged picture, its level and the slip. The slip has to be turned into numbers the apprentice can consult. For a class label, that is one learned vector per class. For free text, a separate network that reads text — a **text encoder** — turns the prompt into a sequence of vectors. The apprentice's picture tokens then consult those vectors at every layer, the same mechanism by which tokens consult each other in a language model. How such a text encoder is trained is step 29. Here it is a frozen part bought ready-made.

### Operation

$$
\varepsilon_\theta(x_t, t, c), \qquad c = \mathrm{TextEncoder}(\text{prompt}) \in \mathbb{R}^{n_c \times d_c} \quad\text{or}\quad c = \text{class vector} \in \mathbb{R}^{d_c}
$$

**Cross-attention** (U-Net and early transformer designs): queries from picture tokens, keys and values from the slip's vectors:

$$
\mathrm{CrossAttn}(H, c) = \operatorname{softmax}\!\left(\frac{(H W_Q)(c W_K)^{\top}}{\sqrt{d_h}}\right) c W_V
$$

**Joint attention** (current multimodal diffusion transformers): picture tokens and text tokens are concatenated into one sequence, and ordinary attention runs over both, in both directions. A pooled summary of the text, and the level $t$, also set the adaptive normalisation of step 13.

### Terms

- $c$ — the **conditioning**: the slip as numbers
- **text encoder** — a network that maps text to vectors. Common choices are the text half of a contrastively trained image–text model (step 29), a general text model of the T5 family (text-to-text transfer transformer), or a language model's internal states
- $n_c$ — number of text tokens; $d_c$ — their width
- $H$ — the picture tokens inside the network (one row per token)
- $W_Q, W_K, W_V$ — learned projections, as in M2's attention; here the keys and values come from the text, not from the picture
- **cross-attention** — attention in which one sequence asks and another answers
- **joint attention** — one attention over the concatenation of both sequences; picture tokens can read text tokens and vice versa
- **frozen** — trained earlier, its weights not updated while the diffusion network trains

### If removed

Without conditioning the workshop produces random pictures from the pile, which is useful only for studying the method. Without a rich text encoder, prompts that depend on word order and relations ("a red cube on a blue sphere") are rendered as a bag of their nouns. One large study found that enlarging the text encoder improved prompt-following more than enlarging the image network.

**Learned weights:** the projections inside the diffusion network; the text encoder is frozen.

### Example

The toy slips are the two class labels, "top bright" and "left bright". With a label, the perfect apprentice knows which picture is underneath, and its prediction collapses to the single-picture formula $\varepsilon^{*}(x_t \mid c) = (x_t - \sqrt{\bar\alpha_t}\,x^{(c)})/\sqrt{1 - \bar\alpha_t}$. At the training example $x_2$:

| Slip | Predicted smudge at $x_2$ |
|---|---|
| none (step 12) | (−0.286, 0.515, 0.792, −0.645) |
| "top bright" | (−0.286, −0.130, 1.437, −0.645) — exactly $\bar\varepsilon$, the true smudge |
| "left bright" | (−0.286, 1.792, −0.485, −0.645) |

The unconditional prediction is the 0.664 / 0.336 blend of the two conditional ones, pixel by pixel. Knowing the slip removes the irreducible loss of step 12 for this example: it becomes 0 for the correct slip.

*In the repo:* `minidiffusion/minidiffusion.py::MLPDenoiser(num_classes=...)`, `TinyUNet(num_classes=...)` (class labels; text encoders are not built).

---

## Step 18 — Classifier-free guidance: reading the slip more insistently

### Why

In practice a conditioned apprentice follows the slip only loosely. Its prediction leans toward the slip, but the pull of the whole pile remains, and pictures come out generic. The master's fix is to train one apprentice that can work with or without the slip: on a random 10–20% of training examples the slip is blanked. At generation time the apprentice gives two predictions per pass, one with the slip and one without. The difference between them is the direction "toward what the slip asks for, away from what any picture would be". Moving further along that direction than the conditional prediction does — scaling the difference by a factor above 1 — makes pictures follow the prompt more closely. The price is that they become less varied and, at high scale, over-saturated. The method needs no separate classifier, unlike an earlier one, hence its name.

### Operation

Training: replace $c$ by a null slip $\varnothing$ with probability $p_{\text{uncond}}$, so one network learns both $\varepsilon_\theta(x_t, t, c)$ and $\varepsilon_\theta(x_t, t, \varnothing)$.

Sampling, at every pass:

$$
\tilde\varepsilon = \varepsilon_\theta(x_t, t, \varnothing) + s\,\big(\varepsilon_\theta(x_t, t, c) - \varepsilon_\theta(x_t, t, \varnothing)\big)
$$

$\tilde\varepsilon$ is used in place of $\hat\varepsilon$ in step 15 or 16. The cost is 2 network calls per pass (usually run as one batch of two).

### Terms

- $\varnothing$ — the null slip: a reserved "no caption" input
- $p_{\text{uncond}}$ — the fraction of training examples whose slip is blanked; 0.1 to 0.2 in the original method
- $s$ — the **guidance scale**: $s = 0$ ignores the slip, $s = 1$ is the plain conditional model, $s > 1$ over-weights the slip. Common values for text-to-image are 3 to 8
- $\tilde\varepsilon$ — the guided smudge prediction
- **classifier-free guidance (CFG)** — this method. Its predecessor, classifier guidance, pushed samples along the gradient of a separately trained image classifier
- **over-saturation** — colours and contrasts pushed past natural values; the visible symptom of too much guidance

### If removed

Without guidance, conditional samples match their prompts noticeably worse, and benchmark picture quality is lower. Nearly every deployed text-to-image system uses guidance or a distilled equivalent. Without blanking slips in training, there is no unconditional prediction to subtract. With too high a scale, samples become garish and near-identical across draws.

**Network evaluation:** two per pass (with and without the slip), doubling the cost of every sampler above.

### Example

At the training example $x_2$, with slip "left bright" (the less plausible picture, so that guidance has work to do), the guided smudge and the finished-picture guess it implies ($\hat x_0 = (x_2 - 0.7211\,\tilde\varepsilon)/0.6928$):

| Scale $s$ | Guided smudge $\tilde\varepsilon$ | Implied guess $\hat x_0$ |
|---|---|---|
| 0 | (−0.286, 0.515, 0.792, −0.645) | (1.000, 0.329, −0.329, −1.000) — blend, leaning "top" |
| 1 | (−0.286, 1.792, −0.485, −0.645) | (1.000, −1.000, 1.000, −1.000) $= b$ |
| 3 | (−0.286, 4.345, −3.038, −0.645) | (1.000, −3.657, 3.657, −1.000) |
| 7.5 | (−0.286, 10.089, −8.782, −0.645) | (1.000, −9.636, 9.636, −1.000) |

Above $s = 1$ the guess extrapolates beyond "left bright", to pixel values of $\pm 3.7$ and $\pm 9.6$, outside the $[-1, 1]$ range of any real picture. That is over-saturation in miniature. Running the full four-pass deterministic sampler from $x_4$ with slip "left bright":

| Scale | Pass $4 \to 3$ guess $\hat x_0$ | Pass $3 \to 2$ result $x_2$ | Final $x_0$ |
|---|---|---|---|
| 0 | (1.00, 0.35, −0.35, −1.00) | (0.769, 1.141, −0.847, −0.255) | $a$ — the slip ignored |
| 1 | (1.00, −1.00, 1.00, −1.00) | (0.769, 0.260, 0.034, −0.255) | $b$ |
| 3 | (1.00, −3.70, 3.70, −1.00) | (0.769, −0.886, 1.180, −0.255) | $b$ |

The toy's perfect conditional apprentice lands on $b$ at both $s = 1$ and $s = 3$, because the exact conditional prediction pulls every guess back to $b$ as smudge decreases. Along the way, at $s = 3$, the intermediate picture has a pixel at 1.18, above anything a faded picture can reach at that level (0.693). A real network is imperfect at extreme inputs, and those excursions survive into the output as over-saturation. Each of the four guided passes costs 2 calls, 8 in total.

*In the repo:* `minidiffusion/minidiffusion.py::guided_eps`; `train.py --p-uncond 0.1`.

---

*Part 3 ends with a working generator: from the fixed sheet $x_4 = (0.3, 1.1, -0.7, 0.4)$, the deterministic sampler produces "top bright" in 4 calls, and with the slip "left bright" and guidance it produces "left bright" in 8. Part 4 makes this cheap enough to ship.*

---

## Part 4 — The production form (steps 19 to 23)

```mermaid
flowchart LR
    IMG[Picture] --> ENC[Encoder]
    ENC --> LAT[Compressed picture]
    LAT --> PATH["Straight path to noise (step 20)"]
    PATH --> VEL["Apprentice predicts velocity"]
    VEL --> ODE["Few Euler steps back (step 21)"]
    ODE --> DEC[Decoder]
    DEC --> NEW[New picture]
    DIST["Distillation (step 23)"] -.->|"1-4 steps"| ODE
```

Two changes turn the method of Parts 1–3 into what production systems run. The diffusion runs on a compressed version of the picture (step 19). And the training is rewritten as a straight path from picture to noise, with the network predicting a velocity (steps 20–21). Step 22 shows that the rewrite is the same method in different coordinates. Step 23 explains why production adopted it anyway, and where the real speed came from.

## Step 19 — Latent diffusion: restoring a sketch of the picture

### Why

Every pass of every sampler calls the apprentice on the whole picture. At 512×512 colour pixels that is 786,432 numbers per call, most of them describing detail that a separate, cheaper tool can fill in: the exact texture of a brick, the grain of a photograph. So the workshop first trains a separate pair of tools. A **compressor** reduces each picture to a small "sketch" that keeps what matters to the eye, and a **renderer** turns any such sketch back into a full picture. The apprentice is then trained, and later works, entirely on sketches. The compressor and renderer are trained once, before the apprentice, and frozen. The sketch space is the **latent space**, and diffusion there is **latent diffusion**.

### Operation

An **autoencoder** with encoder $E$ and decoder $D$:

$$
z = E(x) \in \mathbb{R}^{h \times w \times k}, \qquad \hat x = D(z) \approx x, \qquad h = H/f,\; w = W/f
$$

trained with a reconstruction error plus a perceptual term, an adversarial term and a small regulariser that keeps $z$ near a standard normal shape. Latents are multiplied by a fixed scale so that they have roughly unit variance. Parts 1–3 then run unchanged with $z$ in place of $x$. Generation ends with one decoder call:

$$
x_{\text{new}} = D(z_0)
$$

### Terms

- **autoencoder** — a network trained to reproduce its input through a narrow middle; the **encoder** maps a picture to the middle, the **decoder** maps back
- $z$ — the **latent**: the compressed picture, a grid of $h \times w$ positions with $k$ channels each
- $f$ — the spatial down-sampling factor, 8 in the dominant designs
- $k$ — latent channels: 4 in the Stable Diffusion 1.x family, 16 in current designs
- **perceptual term** — an error measured in the feature space of an image-recognition network, so that the reconstruction looks right rather than merely matching pixel by pixel
- **adversarial term** — a second network trained to tell real pictures from reconstructions; the decoder is trained to fool it, which restores sharp texture
- **variational autoencoder (VAE)** — an autoencoder whose middle is treated as a distribution, with a penalty that keeps it near standard normal; the usual name for this component
- **latent space** — the space of possible $z$; **latent diffusion** — diffusion trained and sampled there

### If removed

Diffusing in pixel space at high resolution multiplies the cost of every network call. Patches of 2×2 pixels at 1024×1024 give 262,144 tokens instead of 4,096, and attention cost grows with the square of the token count. Pixel-space systems exist, and they generate at low resolution and up-sample in further diffusion stages. If the autoencoder is poor, its losses cap quality: fine text and small faces are where weak decoders show first, and no amount of diffusion quality can restore what the decoder cannot draw.

**Learned weights:** the encoder and decoder, trained before and separately from the diffusion network, then frozen.

### Example

In the toy, both pile pictures lie in the two-dimensional subspace spanned by $a$ and $b$, so a perfect "autoencoder" exists: project onto the unit vectors $u_1 = a/2$ and $u_2 = b/2$, and rescale by $1/\sqrt{2}$ so the latent has unit mean square per coordinate:

$$
E(x) = \frac{1}{\sqrt{2}}\,(x \cdot u_1,\ x \cdot u_2) = \frac{(x \cdot a,\ x \cdot b)}{2\sqrt{2}}, \qquad D(z) = \frac{z_1\,a + z_2\,b}{\sqrt{2}}
$$

$$
E(a) = (1.414,\ 0), \qquad E(b) = (0,\ 1.414), \qquad D(E(a)) = a, \quad D(E(b)) = b
$$

Diffusion now works in 2 numbers instead of 4. The compressor is lossy off the pile: the picture $(1, 1, 1, 1)$ (all bright) has $x \cdot a = x \cdot b = 0$, encodes to $(0, 0)$ and decodes to an all-grey picture. A picture the compressor never learned to represent cannot be generated, which is the toy version of a weak decoder. The real compression:

| System | Picture | Pixel numbers | Latent | Latent numbers | Factor |
|---|---|---|---|---|---|
| Stable Diffusion 1.x | 512×512×3 | 786,432 | 64×64×4 | 16,384 | 48× |
| Current 16-channel designs | 1024×1024×3 | 3,145,728 | 128×128×16 | 262,144 | 12× |

*In the repo:* not built. The build diffuses directly on 28×28 pictures and 2-D points, where compression buys nothing.

---

## Step 20 — Flow matching: a straight path, and a velocity to learn

### Why

The smudging recipe of Part 1 fades and smudges along a curved schedule, and needs the whole apparatus of $\beta_t$, $\bar\alpha_t$ and posterior variances to describe. The master can instead pick the simplest possible recipe: slide every picture in a straight line toward its own sheet of smudge, at constant speed, from picture at time 0 to pure smudge at time 1. The apprentice is then asked a different question at every point on the way: "which way, and how fast, is this picture moving?" — its **velocity**. For a single picture and a single smudge, that velocity is constant: smudge minus picture. The apprentice sees only the mixed point, so as in step 12 its best answer is the plausibility-weighted average velocity. This recipe is **flow matching** on the straight-line path, also called **rectified flow**, and it is what most production image and video models now train.

### Operation

$$
x_\tau = (1 - \tau)\,x_0 + \tau\,\varepsilon, \qquad \tau \in [0, 1], \quad \varepsilon \sim \mathcal{N}(0, I)
$$

$$
\frac{d x_\tau}{d\tau} = \varepsilon - x_0 \qquad\text{(the velocity of this one path)}
$$

$$
L_{\text{FM}}(\theta) = \mathbb{E}_{\tau,\, x_0,\, \varepsilon}\Big[\big\|\, v_\theta(x_\tau, \tau) - (\varepsilon - x_0) \,\big\|^{2}\Big]
$$

The optimum is the conditional mean, as in step 12:

$$
v^{*}(x_\tau, \tau) = \mathbb{E}[\varepsilon - x_0 \mid x_\tau] = \frac{x_\tau - \mathbb{E}[x_0 \mid x_\tau]}{\tau}
$$

with $\mathbb{E}[x_0 \mid x_\tau]$ the same softmax over the pile, now with signal scale $1 - \tau$ and noise scale $\tau$.

### Terms

- $\tau$ — **flow time**: 0 is the clean picture, 1 is pure smudge. A continuous number instead of a step index
- $x_\tau$ — the point on the straight segment from $x_0$ to $\varepsilon$
- **velocity** — the rate of change of position with time; here a vector the size of the picture
- $v_\theta(x_\tau, \tau)$ — the network's output: predicted velocity
- $L_{\text{FM}}$ — the **flow-matching loss**: squared error against the velocity of the individual path. Matching individual paths in this way yields the correct average flow, which is why the method is called *conditional* flow matching
- $v^{*}$ — the optimal velocity: the average path velocity over everything that could pass through $x_\tau$
- **rectified flow** — the straight-line choice of path. The name comes from the method that introduced it, which can also re-train on its own samples to straighten paths further
- **flow matching** — the general method: any family of paths from noise to data, with the network trained to match their velocities

### If removed

Nothing breaks if flow matching is removed: Parts 1–3 already work. What would be lost is a simpler recipe. It has a single regression target, a path that reaches pure smudge exactly at $\tau = 1$ (terminal signal-to-noise ratio exactly zero, which removes step 5's brightness defect), and no schedule to tune beyond how often each $\tau$ is practised. Step 23 says how much of the production advantage that simplicity accounts for.

**Learned weights:** $\theta$, inside $v_\theta$.

### Example

Take the training example of Part 2 — $x_0 = a$, smudge $\bar\varepsilon = (-0.286, -0.130, 1.437, -0.645)$ — and choose the flow time with the same signal-to-noise ratio as level $t = 2$. In Part 1 the signal and noise scales were $0.6928$ and $0.7211$. Dividing both by their sum $1.4139$ gives $(1 - \tau, \tau) = (0.490, 0.510)$, so $\tau = 0.510$:

$$
x_{0.51} = 0.490\,(1, 1, -1, -1) + 0.510\,(-0.286, -0.130, 1.437, -0.645) = (0.344,\ 0.424,\ 0.243,\ -0.819)
$$

This is exactly $x_2/1.4139$: the same smudged picture, rescaled. The target velocity, the perfect apprentice's velocity, and the plausibilities:

$$
\varepsilon - x_0 = (-1.286,\ -1.130,\ 2.437,\ 0.355), \qquad (w_a, w_b) = (0.664,\ 0.336), \qquad \mathbb{E}[x_0 \mid x_{0.51}] = (1.000,\ 0.329,\ -0.329,\ -1.000)
$$

$$
v^{*} = \frac{(0.344, 0.424, 0.243, -0.819) - (1.000, 0.329, -0.329, -1.000)}{0.510} = (-1.286,\ 0.187,\ 1.120,\ 0.355)
$$

The plausibilities and the guessed picture are identical to step 12's, because the picture is identical up to scale. The best achievable flow-matching loss on this example is $\|(-1.286, -1.130, 2.437, 0.355) - v^{*}\|^{2} = 3.466$, against 8.994 for an apprentice that outputs zero. Step 22 explains why $3.466 = 4.165 \times 0.832$, step 12's best noise loss times a fixed factor.

*In the repo:* `minidiffusion/minidiffusion.py::fm_interpolate`, `loss_fm`, `ideal_velocity`.

---

## Step 21 — Sampling as following the velocity: Euler steps

### Why

Generation now means starting at pure smudge ($\tau = 1$) and following the apprentice's velocity backwards to $\tau = 0$. The simplest way is to ask for the velocity at the current point and take a straight step of chosen length, then ask again. Each request is one network call, so the number of steps is the cost, chosen at generation time. If every path from smudge to picture were truly straight, one step would land exactly on a picture. They are not: from pure smudge every pile picture is equally plausible, so the first velocity points at their average, and the path bends as one picture becomes more plausible. More steps follow the bend more faithfully.

### Operation

**Euler's method** with $N$ equal steps of size $\Delta = 1/N$:

$$
x_{\tau - \Delta} = x_\tau - \Delta\, v_\theta(x_\tau, \tau), \qquad \tau = 1, 1 - \Delta, \dots, \Delta; \qquad x_1 \sim \mathcal{N}(0, I)
$$

The cost is $\mathrm{NFE} = N$ (twice that with guidance).

### Terms

- **Euler's method** — the simplest numerical way to follow an ODE: assume the velocity is constant over a short step
- $N$ — number of steps; $\Delta$ — step size in flow time
- **higher-order solver** — a method that uses two or more velocity evaluations per step to account for curvature (Heun's method, and solvers specialised for diffusion); fewer total calls for the same accuracy
- **discretisation error** — the gap between the Euler path and the exact ODE path, caused by taking finite steps along a curved path

### If removed

The ODE has no closed-form solution for a learned network, so there is no alternative to stepping. The choice is only between solvers and step counts, and that choice sets the cost of every generated picture.

**Network evaluation:** one per step.

### Example

From the shared starting sheet $x_1 = (0.3, 1.1, -0.7, 0.4)$, with the perfect apprentice:

| Steps $N$ | Path ($\tau$: point) | Final $x_0$ |
|---|---|---|
| 1 | 1.00: start; plausibility (0.5, 0.5), velocity (−0.7, 1.1, −0.7, 1.4) | **(1, 0, 0, −1)** — the blur of step 1 |
| 2 | 0.50: (0.65, 0.55, −0.35, −0.30); plausibility (0.97, 0.03) | (1.000, 0.947, −0.947, −1.000) |
| 4 | 0.75: (0.475, 0.825, −0.525, 0.05) → 0.50: (0.65, 0.729, −0.529, −0.30) → 0.25: (0.825, 0.858, −0.758, −0.65) | **(1, 1, −1, −1)** $= a$ |

One Euler step from pure smudge returns exactly the pile average $c^{*} = (1, 0, 0, -1)$. At $\tau = 1$ nothing distinguishes the pictures, so the averaged velocity points at their mean. This is step 1's regression failure, reappearing as the one-step limit of a correctly trained flow. Two steps give a nearly clean "top bright" (0.05 off per pixel). Four steps land exactly on it, matching the four-pass deterministic sampler of step 16 — not by coincidence, as step 22 shows.

*In the repo:* `minidiffusion/minidiffusion.py::sample_euler`.

---

## Step 22 — The same method in different coordinates (GUIDED DERIVATION)

### Why

Steps 16 and 21 are the same workbench routine described in two notations. Diffusion with the deterministic sampler and flow matching with Euler steps differ only in how the picture is scaled at each level and in what the apprentice is asked to name: the smudge, the finished picture, or the velocity. Any one of these three can be computed from any other by a fixed linear formula. What genuinely differs between recipes is the schedule (which mixtures of picture and smudge are visited), the loss weighting (how much each level counts), and how often each level is practised. This step proves the equivalence of the samplers and computes the weighting that relates the two losses.

### Operation

**Setup.** Take a diffusion level with signal scale $a_t = \sqrt{\bar\alpha_t}$ and noise scale $b_t = \sqrt{1 - \bar\alpha_t}$, so $x_t = a_t x_0 + b_t \varepsilon$. Define the rescaled picture and the matching flow time:

$$
y_t = \frac{x_t}{a_t + b_t}, \qquad \tau_t = \frac{b_t}{a_t + b_t} \quad\Longrightarrow\quad y_t = (1 - \tau_t)\,x_0 + \tau_t\,\varepsilon
$$

so $y_t$ is exactly a point on step 20's straight path.

**The apprentice's predictions are consistent with the current point.** From a smudge prediction $\hat\varepsilon$, step 16 defines $\hat x_0 = (x_t - b_t\hat\varepsilon)/a_t$; equivalently $x_t = a_t\hat x_0 + b_t\hat\varepsilon$, and after dividing by $a_t + b_t$:

$$
y_t = (1 - \tau_t)\,\hat x_0 + \tau_t\,\hat\varepsilon
$$

The implied velocity prediction is $\hat v = \hat\varepsilon - \hat x_0$.

**The deterministic diffusion step, rescaled.** Step 16 moves to $x_s = a_s\hat x_0 + b_s\hat\varepsilon$. Dividing by $a_s + b_s$:

$$
y_s^{\text{DDIM}} = (1 - \tau_s)\,\hat x_0 + \tau_s\,\hat\varepsilon
$$

**The Euler step in flow time**, from $\tau_t$ to $\tau_s$ with velocity $\hat v$:

$$
y_s^{\text{Euler}} = y_t + (\tau_s - \tau_t)\,(\hat\varepsilon - \hat x_0)
$$

**Left open — close it before reading on.** Substitute the consistency equation for $y_t$ into the Euler step, and collect the coefficients of $\hat x_0$ and $\hat\varepsilon$. The result to reach:

$$
y_s^{\text{Euler}} = y_s^{\text{DDIM}}
$$

That is, one deterministic diffusion step equals one Euler step of the straight-path flow, for any pair of levels.

**The losses, related.** With $\hat x_0$ written in terms of $\hat\varepsilon$ on the straight path, $\hat x_0 = (y - \tau\hat\varepsilon)/(1 - \tau)$, the velocity error is a rescaled smudge error:

$$
v - \hat v = (\varepsilon - \hat\varepsilon) - (x_0 - \hat x_0) = (\varepsilon - \hat\varepsilon)\left(1 + \frac{\tau}{1 - \tau}\right) = \frac{\varepsilon - \hat\varepsilon}{1 - \tau} \quad\Longrightarrow\quad \|v - \hat v\|^{2} = \frac{1}{(1 - \tau)^{2}}\,\|\varepsilon - \hat\varepsilon\|^{2}
$$

The flow-matching loss is the noise-prediction loss with weight $1/(1-\tau)^{2}$ at each level. That weight grows without bound near pure smudge, so it counts heavy-smudge levels more than $L_{\text{simple}}$ does. A non-uniform distribution of practised $\tau$ multiplies in a further weight.

### Terms

- $a_t, b_t$ — signal and noise scales of diffusion level $t$
- $y_t$ — the diffusion point rescaled so that its two scales sum to one
- $\tau_t$ — the flow time with the same signal-to-noise ratio as level $t$
- $\hat x_0, \hat\varepsilon, \hat v$ — the three equivalent predictions (picture, smudge, velocity); a network trained to output any one of them provides the other two by these linear formulas. A fourth common choice, "$v$-prediction" in diffusion notation, is another linear combination of the same two
- **loss weighting** — the per-level factor in front of the squared error; recipes that look different often differ only here
- **timestep sampling distribution** — how often each level is drawn during training; an implicit weighting. The production recipe described in step 23 draws $\tau$ from a **logit-normal** distribution, which concentrates practice on middle levels

### If removed

Without this equivalence, flow matching looks like a new kind of generator that "displaced" diffusion. With it, the question becomes concrete: which schedule, weighting and practice distribution give the best pictures for a given budget. That is a question about three numbers per level, answerable by experiment.

### Example

The equivalence, checked numerically. At level 4 the signal and noise scales are 0.196 and 0.981, which sum to 1.177, so $\tau_4 = 0.981/1.177 = 0.833$; at level 2 they sum to 1.414 and $\tau_2 = 0.510$. From $x_4 = (0.3, 1.1, -0.7, 0.4)$, take one deterministic diffusion step to level 2, and separately one Euler step over the same flow-time interval, both with the perfect apprentice's prediction at $x_4$:

| Route | Result, in rescaled coordinates $y_2$ |
|---|---|
| DDIM step $4 \to 2$, then divide by $1.414$ | (0.544, 0.708, −0.500, −0.180) |
| Euler step $\tau = 0.833 \to 0.510$ from $y_4 = x_4/1.177 = (0.255, 0.935, -0.595, 0.340)$ | (0.544, 0.708, −0.500, −0.180) |

The losses: at $\tau = 0.510$ the weight is $1/0.490^{2} = 4.165$, and step 20's best velocity loss $3.466$ equals $4.165 \times 0.832$, step 12's best noise loss on the same example, as the identity requires.

*In the repo:* `minidiffusion/minidiffusion.py::eps_to_velocity`; `tests/test_equivalence.py` checks DDIM against Euler to $10^{-5}$ on random inputs.

---

## Step 23 — Why production adopted flow matching, and where the speed came from

### Why

If the two recipes are one method, why did production change? Because the workshop runs at enormous volume, and the recipe that is simplest to run and tune wins small edges that compound. Flow matching gives one target, one path that reaches pure smudge exactly, and a single knob for which levels are practised. Large-scale comparisons found the straight path combined with middle-weighted practice to be the best of the formulations tested. Those were real gains, but the dramatic reduction in calls per picture came from somewhere else. The **distillation** lever teaches a second, fast apprentice to reproduce in one to four passes what the first apprentice does in many.

### Operation

The decision, as production made it:

| Question | Diffusion with noise prediction (Parts 1–3) | Flow matching (steps 20–21) |
|---|---|---|
| Training target | smudge $\varepsilon$; weight set by schedule | velocity $\varepsilon - x_0$; weight $1/(1-\tau)^2$ times the practice distribution |
| Reaches pure smudge? | only approximately ($\bar\alpha_T > 0$); production schedules left 7% of signal (step 5) | exactly, at $\tau = 1$ |
| Schedule to tune | $\beta_t$ curve, posterior variances | which $\tau$ to practise (logit-normal), shifted toward noise for larger pictures |
| Base sampler | DDIM or higher-order ODE solvers, a few tens of calls | Euler or higher-order, a few tens of calls |
| Same model family? | yes — step 22 | yes — step 22 |

Distillation, the lever for 1–4 calls:

$$
\text{student } g_\phi(x_\tau, \tau) \approx \text{the endpoint the teacher's multi-step sampler reaches from } x_\tau
$$

trained by matching the teacher's multi-step results (progressive and consistency distillation), by an adversarial critic (adversarial distillation), or both.

### Terms

- **distillation** — training a cheaper model (the **student**) to reproduce a more expensive one's outputs (the **teacher**), here collapsing many sampling steps into few
- **progressive distillation** — repeatedly training a student to match two teacher steps with one, halving the step count each round
- **consistency model** — a student trained so that its prediction of the final picture is the same from any point on one sampling path; it can then jump from noise to picture in one call
- **adversarial distillation** — adding a critic network that pushes the student's few-step outputs to look like real pictures
- **timestep shift** — moving practice toward heavier smudge as resolution grows, because larger pictures keep their structure visible at higher noise levels
- **straightness** — the claim that flow-matching paths are straight. They are straight only for one picture and one smudge. The averaged flow the apprentice learns bends, as step 21's one-step blur shows, and other schedules can give straighter learned paths

### If removed

Without the production form, systems would still work (Parts 1–3 are complete) but would carry a tuned schedule with a brightness defect and more knobs. Without distillation, consumer products would cost tens of network calls per picture where they now spend one to four, a tenfold or larger difference in serving cost for the fast tiers.

### Example

The toy shows both halves of the argument. Step 21's one-step Euler result was the blur $(1, 0, 0, -1)$. Even a perfect flow apprentice needs several steps, because the learned flow bends — the "straight paths" are not straight once averaged. A distilled student would be trained on pairs (starting sheet → teacher's 4-step result). For the shared sheet that pair is $\big((0.3, 1.1, -0.7, 0.4) \to a\big)$, a mapping a single call can learn. In production: the first widely used text-to-image transformer trained with this recipe (rectified flow with logit-normal practice) runs a few tens of steps; a 12-billion-parameter rectified-flow model has a distilled variant that runs in 1–4 steps; a 30-billion-parameter video model and the leading open video families train with flow matching. Robot controllers (step 38) use the same velocity objective to generate motions.

---

*Part 4 ends with the method in production form: compress the picture, learn a velocity along straight paths, follow it in a few tens of steps, or in one to four with a distilled student. Part 5 extends it to video and audio, sets it against the other family of generators, and prices one sample.*

---

## Part 5 — Other media, the other family, and the cost of a sample (steps 24 to 27)

```mermaid
graph TD
    CORE["Diffusion or flow on latents (Parts 1-4)"] --> IMG[Images]
    CORE --> VID["Video: latents over space and time"]
    CORE --> AUD["Audio: spectrogram or codec latents"]
    AR["Autoregressive image tokens"] --> IMG
    AR -.->|"hybrid: tokens plan, diffusion renders"| CORE
    IMG --> COST["Cost per sample = calls x cost per call"]
    VID --> COST
    AUD --> COST
```

## Step 24 — Video: one apprentice for a whole block of frames

### Why

A clip is a stack of pictures, and the obvious design is to run the picture workshop once per frame. That fails. Every frame is generated from its own sheet of smudge, so every frame commits independently to one of the plausible pictures. A cup on the left in frame 10 appears on the right in frame 11, and the clip flickers. The workshop must restore the whole clip at once, as one object, so that every frame's guess is conditioned on every other frame's. That means compressing time as well as space — a clip has far more numbers than a picture — and letting every patch of every frame attend to every other.

### Operation

A **spatio-temporal autoencoder** compresses a clip of $F$ frames of $H \times W \times 3$ by factors $f_t$ in time and $f_s$ in each spatial direction:

$$
z \in \mathbb{R}^{(F/f_t + 1) \times (H/f_s) \times (W/f_s) \times k}, \qquad \text{tokens} = \Big(\tfrac{F}{f_t} + 1\Big)\cdot\frac{H}{f_s P}\cdot\frac{W}{f_s P}
$$

with typical $f_t = 4$, $f_s = 8$, $k = 16$, and space-time patches of $1 \times P \times P$ with $P = 2$. A diffusion transformer with full attention over all tokens then predicts noise or velocity for the whole clip, exactly as in Parts 2–4. The first frame is usually kept uncompressed in time (the $+1$), so that a still picture is a one-frame clip and image and video data can train one model.

### Terms

- $F$ — number of frames; frames per second (fps) times seconds
- $f_t$ — temporal compression: how many frames one latent frame summarises
- $f_s$ — spatial compression per side
- **spatio-temporal autoencoder** — an autoencoder (step 19) whose convolutions span neighbouring frames as well as neighbouring pixels; often called a 3D VAE
- **full spatio-temporal attention** — every token attends to every token in every frame; the cost grows with the square of the token count
- **temporal consistency** — objects keep their identity, position and appearance from frame to frame

### If removed

Per-frame generation flickers, as above. Without temporal compression, a 5-second 720p clip is 120 frames of 3,600 patch tokens each — 432,000 tokens — and attention over them costs 15 times what it does with 4-fold temporal compression. Without full attention across frames (attention within each frame only), motion is incoherent, because nothing ties frame 10's cup to frame 11's.

**Network evaluation:** one call covers the whole clip, at a cost set by its token count (step 27).

### Example

A toy "clip" is two 2×2 frames: 8 numbers. Train only on static clips, (top bright, top bright) and (left bright, left bright), and generate the two frames independently from two sheets, $(0.3, 1.1, -0.7, 0.4)$ and $(0.2, -0.9, 0.6, 0.5)$. The deterministic sampler of step 16 sends the first to $a$ (initial plausibility 0.68 for "top") and the second to $b$ (0.65 for "left"). The result is the clip $(a, b)$, which never occurs in training: one frame of flicker. Generate the same two sheets jointly as one 8-number clip, with the perfect apprentice for the two-clip pile. The initial plausibility is (0.53, 0.47) for the two clips, and the sampler lands on $(a, a)$ — consistent, because the second frame's guess is now conditioned on the first's.

Real sizes, for a 5-second clip at 24 fps and 720×1280 ($F = 120$):

| Quantity | Value |
|---|---|
| Latent frames | $120/4 + 1 = 31$ |
| Latent grid per frame | $90 \times 160$ |
| Patch tokens per latent frame ($P = 2$) | $45 \times 80 = 3{,}600$ |
| Tokens per clip | $31 \times 3{,}600 = 111{,}600$ |
| Attention pairs per layer | $1.25 \times 10^{10}$ |
| Attention pairs per layer, one 1024×1024 image (4,096 tokens) | $1.68 \times 10^{7}$ — 742 times fewer |

A published 30-billion-parameter flow-matching video model reports a maximum context of 73,000 video tokens, corresponding to 16 seconds at 16 frames per second.

---

## Step 25 — Audio generation: the same workshop, on sound

### Why

Sound is a single long wave, sampled tens of thousands of times a second, and the same workshop applies once the wave has a compact picture. The **spectrogram** shows how much energy each frequency has in each short time window. It is a 2-D picture of the sound, with frequency on one axis and time on the other, and the apprentice can restore it just as it restores a photograph. A separate network, the **vocoder**, turns the restored spectrogram back into a wave. Alternatively a learned audio autoencoder gives continuous latents, or a **neural codec** gives discrete tokens (step 33), and diffusion or flow matching runs on those. Speech synthesis, music and sound effects are all built this way. Speech synthesis also uses the autoregressive alternative of step 26, in its §3 form.

### Operation

$$
\text{wave} \xrightarrow{\ \text{short-time Fourier transform, mel scale}\ } \text{spectrogram} \in \mathbb{R}^{\text{frames} \times n_{\text{mel}}} \xrightarrow{\ \text{diffusion or flow}\ } \hat{\text{spectrogram}} \xrightarrow{\ \text{vocoder}\ } \hat{\text{wave}}
$$

or, with an audio autoencoder, $\text{wave} \to z \to$ diffusion or flow $\to D(z) \to$ wave. Conditioning: text, a transcript, or a few seconds of a reference voice.

### Terms

- **sample rate** — wave values per second: 24,000 for speech systems, 44,100 for music
- **short-time Fourier transform** — splitting the wave into short overlapping windows and measuring the energy at each frequency in each window
- **mel scale** — a frequency scale spaced as human hearing resolves pitch: fine at low frequencies, coarse at high ones; $n_{\text{mel}}$ is the number of mel bands, typically 80–128
- **spectrogram** — the resulting time × frequency grid; **mel spectrogram** when the mel scale is used
- **vocoder** — a network that converts a spectrogram back into a wave, filling in the phase information the spectrogram discards
- **neural codec** — a learned autoencoder for audio whose middle is a sequence of discrete tokens; step 33
- **text-to-speech (TTS)** — generating speech from text

### If removed

Restoring the raw wave directly means hundreds of thousands of numbers per few seconds, with structure spread across very different time scales (a vowel lasts tenths of a second, a period of its waveform a few thousandths). The compact representation is what makes generation affordable.

**Network evaluation:** one call per sampling step, on the whole spectrogram or latent sequence.

### Example (real numbers)

Ten seconds of stereo music at 44,100 Hz is $10 \times 44{,}100 \times 2 = 882{,}000$ numbers, comparable to a 512×512 colour picture (786,432), and compressed by an audio autoencoder before diffusion for the same reason (step 19). For speech at 24,000 Hz with a window step of 256 samples, the spectrogram has $24{,}000/256 = 93.75$ frames per second. With 100 mel bands that is 9,375 numbers per second against 24,000 wave values. Flow-matching speech synthesisers predict this grid from text, given a few seconds of a speaker's voice as a prompt, which is also why they can imitate a voice from a short sample.

---

## Step 26 — The other family: pictures as tokens, generated one at a time

### Why

There is a second way to run the workshop, borrowed from language models. A tokenizer for pictures — a compressor whose middle is a short sequence of entries from a fixed codebook, like a vocabulary of picture fragments — turns each picture into a few thousand **image tokens**. A language model then learns to write those tokens one after another, exactly as it writes words, and a decoder turns them back into pixels. The apparent attraction is integration. One network reads and writes text and pictures in the same sequence, so the knowledge and instruction-following of the language model carry over to what is drawn. Systems reported to work this way have been notably better at rendering legible text inside pictures and at following long instructions. The costs are that tokens come out one at a time, and that quantising pictures to a codebook loses detail unless a strong decoder — often a diffusion model — restores it. Many systems are hybrids: an autoregressive model plans the picture as tokens or latents, and a diffusion decoder renders it.

### Operation

$$
x \xrightarrow{\ \text{quantise}\ } (k_1, \dots, k_n), \quad k_i \in \{1, \dots, K\}, \qquad p_\theta(k_1, \dots, k_n \mid \text{prompt}) = \prod_{i=1}^{n} p_\theta(k_i \mid k_{<i}, \text{prompt})
$$

Each position's continuous vector is replaced by its nearest codebook entry, $k_i = \arg\min_j \|e(x)_i - c_j\|$. The model is trained with next-token cross-entropy and sampled with the loop of M2. The cost is $n$ sequential decode steps per picture.

> **Refresher — from M2 and M5: the autoregressive loop and why decode is slow.** M2's generation loop runs the model once per new token, appending each sampled token to the input. M5 showed that each decode step must read every weight from memory to produce one token. At small batch its time is weight bytes divided by memory bandwidth — about 7 ms for 24 gigabytes (GB) of weights at 3.35 terabytes per second (TB/s) — however few arithmetic operations it performs. Prefill, which processes many tokens in one pass, is instead limited by arithmetic.

### Terms

- **image tokenizer** — an autoencoder whose middle is discrete. A **vector-quantised (VQ)** autoencoder maps each patch's vector to the nearest of $K$ learned codebook entries
- $K$ — codebook size: the image "vocabulary", typically 8,000 to 65,000 entries
- $n$ — tokens per picture: $(H/f)(W/f)$ for a tokenizer with down-sampling $f$, typically 16
- $k_i$ — the $i$-th image token; $k_{<i}$ — all earlier ones
- **quantisation error** — the difference between a patch and its nearest codebook entry: detail the tokens cannot carry
- **hybrid** — an autoregressive stage that produces a plan, followed by a diffusion stage that renders it

### If removed

Without this family, image generation would be entirely separate from language models. The integration that lets one model draw what it has just been told, and render text as text, would have to be bolted on through a text encoder (step 17), which conveys the prompt less completely. Which approach a given frontier image system uses is often undisclosed.

**Network evaluation:** one decode step per image token, run sequentially.

### Example

A toy tokenizer cuts each 2×2 picture into its two rows and quantises each row to the nearest entry of a codebook of $K = 3$ row patterns, $c_1 = (1, 1)$, $c_2 = (-1, -1)$, $c_3 = (1, -1)$:

$$
a = \big[(1, 1),\ (-1, -1)\big] \mapsto (1, 2), \qquad b = \big[(1, -1),\ (1, -1)\big] \mapsto (3, 3)
$$

A model trained on the pile learns $p(k_1 = 1) = p(k_1 = 3) = 0.5$, then $p(k_2 = 2 \mid k_1 = 1) = 1$ and $p(k_2 = 3 \mid k_1 = 3) = 1$. Generation is two sequential steps: draw the top row, then the bottom row given the top. It can never produce the blur of step 1, because every output is a sequence of codebook entries. It also cannot produce a row that is not in the codebook: $(0.9, 0.8)$ is stored as $(1, 1)$, a quantisation error of $0.1$ and $0.2$. At real scale, a 1024×1024 picture through a 16× tokenizer is $64 \times 64 = 4{,}096$ tokens. On a 12-billion-parameter model at small batch that is about $4{,}096 \times 7.2\ \text{ms} \approx 29$ seconds of sequential decode `[ESTIMATE]`. That is one reason autoregressive image generation in products has been slower per picture than diffusion, whose 28 calls each process all tokens in parallel and are limited by arithmetic rather than by memory reads (step 27).

The largest disclosed case is OpenAI's: its March 2025 system card describes its native image generation as autoregressive, unlike its earlier diffusion models; the architecture of its April 2026 successor is undisclosed.

---

## Step 27 — The cost of one sample

### Why

The workshop's bill is the number of times the apprentice is called, times what each call costs. Each call processes every token of the picture or clip at once, so it behaves like a language model's prefill rather than its decode. It is limited by arithmetic, not by memory reads, and its cost is set by parameter count and token count. This makes generated media expensive in a specific, computable way, and it shows where the levers are: fewer calls (step 23), fewer tokens (steps 19 and 24), or a smaller apprentice.

### Operation

> **Refresher — from M5: the roofline.** A forward pass costs about $2N$ floating-point operations (FLOPs) per token for a model of $N$ parameters, plus attention, which grows with the square of the sequence length. A pass is **compute-bound** when its FLOPs per byte of memory moved exceed the accelerator's ridge point — about 295 FLOPs per byte for an H100 (NVIDIA's data-centre accelerator) at 16-bit precision (989 TFLOP/s — trillion FLOPs per second — dense, 3.35 TB/s). Prefill over many tokens is compute-bound; decode at small batch is bandwidth-bound. Achieved utilisation of peak arithmetic is typically 30–60% `[ESTIMATE]`.

$$
\text{FLOPs per sample} \approx \underbrace{\mathrm{NFE}}_{\text{steps} \times (2 \text{ if guided})} \times \Big(2N \cdot n_{\text{tok}} + 4\,L\,n_{\text{tok}}^{2}\,D\Big) + \text{decoder}
$$

$$
\text{time} \approx \frac{\text{FLOPs per sample}}{\text{utilisation} \times \text{peak FLOP/s}}, \qquad \text{cost} \approx \text{time} \times \text{price per accelerator-hour}
$$

### Terms

- $N$ — the diffusion network's parameters
- $n_{\text{tok}}$ — tokens per call: image or video patch tokens plus text tokens
- $L$, $D$ — layers and width; $4 L n_{\text{tok}}^{2} D$ is the attention-score and weighted-sum arithmetic across all layers
- **NFE** — network calls per sample: sampling steps, doubled by classifier-free guidance unless the guidance has been distilled into the network
- **decoder** — the one autoencoder decode at the end; small next to the sampling loop for images, not negligible for video
- **utilisation** — achieved fraction of the accelerator's peak arithmetic rate

### If removed

Without this arithmetic, prices for generated media look arbitrary. With it, they follow: a clip costs hundreds of times what an image costs because its token count is about 27 times larger and attention cost grows with the square. Distillation from 28 calls to 4 cuts the cost about 7-fold.

**Binding constraint:** compute, per sample, for video. Data is plentiful (billions of captioned web images). The open question for this area is legal — copyright and the use of likenesses — rather than technical; it is treated in M15. `[CONTESTED]`
**Enabling factor:** web-scale captioned images and video, plus the latent compression of step 19.

### Example (real numbers, continuing the token counts of steps 13 and 24)

**One 1024×1024 image** from a 12-billion-parameter flow transformer: 4,096 image tokens plus 512 text tokens give $n_{\text{tok}} = 4{,}608$. With 28 steps and guidance distilled into the network, there is one call per step:

| Quantity | Value |
|---|---|
| Linear FLOPs per call, $2N n_{\text{tok}}$ | $2 \times 12 \times 10^{9} \times 4{,}608 = 1.11 \times 10^{14}$ |
| Per image, 28 calls (attention adds roughly 10–20% `[ESTIMATE]`) | $3.1 \times 10^{15}$ |
| Time on one H100 at 40% / 60% utilisation | 7.8 s / 5.2 s `[ESTIMATE]` |
| Distilled, 4 calls | $4.4 \times 10^{14}$; about 1.1 s at 40% |
| For comparison: a 500-token text reply from a 12B language model | $1.2 \times 10^{13}$ FLOPs — 258 times less arithmetic, but about 3.6 s of bandwidth-bound decode at batch 1 |

**One 5-second 720p clip** from a 14-billion-parameter video transformer ($D = 5{,}120$, $L = 40$), $n_{\text{tok}} = 111{,}600$ (step 24), 50 steps with guidance (100 calls):

| Quantity | Value |
|---|---|
| Linear FLOPs per call | $2 \times 14 \times 10^{9} \times 111{,}600 = 3.1 \times 10^{15}$ |
| Attention FLOPs per call, $4 L n_{\text{tok}}^{2} D$ | $1.0 \times 10^{16}$ — attention now dominates |
| Per clip, 100 calls | $1.3 \times 10^{18}$ |
| Time on one H100 at 40% | about 0.94 hours `[ESTIMATE]` |
| Rental cost at \$2–3 per H100-hour `[ESTIMATE]` | \$1.9–2.8 per clip, \$0.37–0.56 per second of video |

Published prices sit in the same range. As of September 2026, Google's Veo 3.1 lists \$0.40 per second of 720p or 1080p video, its Lite tier \$0.05 per second at 720p, and image models \$0.045 to \$0.24 per image depending on resolution. OpenAI shut down its Sora 2 video application programming interface (API) on 24 September 2026, after listing \$0.10 per second at 720p. The arithmetic explains the gap between image and video prices. It does not explain any one vendor's price, which includes margin and discounts (M12).

---

# §2 — Vision-language and multimodal models

A **vision-language model (VLM)** takes pictures and text as input and produces text, and in the most integrated systems pictures too. It is how a language model reads a chart, a scanned contract, a photograph or a computer screen. The design question is how a picture enters a sequence model built for tokens, and what that costs. Four mechanisms answer it: cutting the picture into patch tokens (step 28); training an image encoder whose outputs already mean something, by matching pictures to captions (step 29); joining the encoder to a language model (step 30); and paying for the image tokens (step 31). Reading documents and screens, including computer-use models, follows as prose.

```mermaid
flowchart LR
    PIC[Picture] --> PATCH["Cut into patches (28)"]
    PATCH --> VENC["Image encoder, contrastively trained (29)"]
    VENC --> PROJ["Projector to LLM width (30)"]
    TXT[Text prompt] --> TOK[Text tokens]
    PROJ --> SEQ["One sequence: image tokens + text tokens"]
    TOK --> SEQ
    SEQ --> LLM[Language model]
    LLM --> ANS[Text answer]
    SEQ -.->|"cost (31)"| BILL[Tokens billed, cache memory]
```

## Step 28 — Patch tokens: a picture as a sequence

### Why

The apprentice that reads text consults tokens in a sequence; to read a picture it needs the picture as a sequence too. Treating every pixel as a token fails on cost: a 1000×1000 picture would be a million tokens, and attention over them a trillion pairs. So the picture is cut into small square tiles — **patches** — each flattened into one vector and projected to the model's width. Each patch becomes one token. This is the vision transformer, and its patches are the image tokens of every VLM. The same patchify step already appeared in the diffusion transformer of step 13.

### Operation

$$
x \in \mathbb{R}^{H \times W \times 3} \;\longrightarrow\; n = \frac{H}{P}\cdot\frac{W}{P} \text{ patches, each } \in \mathbb{R}^{P^{2}\cdot 3} \;\xrightarrow{\ \times W_E \ (P^{2}\cdot 3 \times D)\ }\; \text{tokens} \in \mathbb{R}^{n \times D}
$$

plus position information, then transformer blocks with no causal mask. Many current VLMs merge each 2×2 group of 14-pixel patches into one token, so that each token covers 28×28 pixels. A provider's published estimate of image tokens for Claude models is

$$
\text{tokens} \approx \frac{W \cdot H}{750} \qquad (\text{close to } \lceil W/28 \rceil \cdot \lceil H/28 \rceil, \text{ since } 28^{2} = 784)
$$

### Terms

- **patch** — a $P \times P$ square of pixels; $P$ is 14 or 16 in most vision transformers
- $n$ — image tokens per picture
- $W_E$ — the learned patch projection (a patch embedding, like M2's token embedding but computed by a matrix product instead of a lookup)
- $D$ — the encoder's width
- **vision transformer (ViT)** — a transformer whose input tokens are image patches
- **patch merging** — combining neighbouring patch tokens into one after encoding, to cut the token count by 4
- **resolution** — the picture's $W \times H$ after any resizing the provider applies; the token count is set by it

### If removed

Pixel tokens cost a million positions per picture. Very large patches (say 128 pixels) cost few tokens but blur everything smaller than a patch, and small text is the first casualty. The patch size sets the trade between token cost and the smallest detail the model can read.

**Learned weights:** $W_E$ and the encoder's blocks.

**Binding constraint:** compute (token count). **Enabling factor:** the transformer needed no change to accept image tokens.

### Example

The toy picture $a$ with $P = 1$ is 4 tokens of one number each (for a greyscale picture); with $P = 2$ it is a single token of 4 numbers, which is the whole picture. Real sizes:

| Picture | Patch scheme | Image tokens |
|---|---|---|
| 224×224 | $P = 14$ | $16 \times 16 = 256$ |
| 336×336 | $P = 14$ | $24 \times 24 = 576$ |
| 1000×1000 | 28-pixel tokens | $\lceil 1000/28 \rceil^{2} = 36^{2} = 1{,}296$ |
| 1000×1000 | provider formula $WH/750$ | 1,333 |

---

## Step 29 — Contrastive pretraining: learning to see by matching pictures to captions

### Why

Patch tokens are numbers about pixels, and a language model needs numbers about meaning: "this patch shows a dog's ear". Labelling millions of pictures by hand does not scale. But the web already pairs billions of pictures with captions, alt-text and surrounding sentences. So the master invents the **matching game**. Show the apprentice a batch of pictures and a batch of captions, shuffled. Ask it to pair each picture with its own caption against every other caption in the batch, and each caption with its own picture. To win, the apprentice must learn whatever distinguishes this picture's content from the others' — objects, styles, counts, text in the image — and it learns it from captions nobody wrote for the purpose. Two encoders are trained together: one maps a picture to a vector, one maps a caption to a vector, and a matching pair should point the same way. This is **contrastive pretraining**, the method behind CLIP (contrastive language–image pretraining). Its image encoder is the eye of most VLMs, robot models (§5) and text-to-image conditioning (step 17).

### Operation

For a batch of $B$ (picture, caption) pairs, the encoders give unit-length vectors $u_i = f(\text{picture}_i)/\|f(\cdot)\|$ and $v_j = g(\text{caption}_j)/\|g(\cdot)\|$. The similarity matrix is

$$
S_{ij} = \frac{u_i \cdot v_j}{T_{\text{c}}} \qquad (B \times B)
$$

and the loss is cross-entropy for picking the right caption in each row and the right picture in each column — the **InfoNCE** loss:

$$
\mathcal{L} = \frac{1}{2}\left[\frac{1}{B}\sum_{i}\Big(-S_{ii} + \log\sum_{j} e^{S_{ij}}\Big) + \frac{1}{B}\sum_{j}\Big(-S_{jj} + \log\sum_{i} e^{S_{ij}}\Big)\right]
$$

> **Refresher — from M2: cross-entropy.** For a vector of scores turned into probabilities by the softmax, the cross-entropy loss for the correct entry $c$ is $-\log p_c = -z_c + \log\sum_j e^{z_j}$. It is zero when the model puts all probability on the correct entry, and $\log K$ when it spreads probability evenly over $K$ entries.

A variant replaces the row-and-column softmax with an independent yes/no (sigmoid) judgement for every pair — the SigLIP loss — which removes the need to normalise over the whole batch.

### Terms

- $f$, $g$ — the image encoder (a vision transformer, step 28) and the text encoder (a transformer over caption tokens)
- $u_i$, $v_j$ — **embeddings**: unit vectors standing for picture $i$ and caption $j$ in a shared space
- $u_i \cdot v_j$ — cosine similarity, from $-1$ to $1$, because both are unit length
- $T_{\text{c}}$ — the **temperature**: divides similarities before the softmax, so small values make the matching sharper. Learned during training (started near 0.07 in the original)
- $B$ — batch size; every other caption in the batch is a **negative** (a wrong answer to rule out). Larger batches give more and harder negatives
- **InfoNCE** — the contrastive loss above (noise-contrastive estimation)
- **zero-shot classification** — using the trained encoders to label a picture by comparing it with captions such as "a photo of a dog", with no training on the labels

### If removed

Without a meaning-bearing image encoder, the language model must learn vision from scratch out of patch numbers, which takes far more paired data than instruction examples supply. Without the contrastive objective, an image encoder trained on a fixed list of labels knows only those labels and transfers poorly. The alternative of predicting the caption word by word from the picture also works, but was markedly less efficient in the original comparison. This embedding is a different object from a language model's internal states, and from the text embeddings of M10, although M10's retrieval encoders are trained with this same objective on text pairs.

**Learned weights:** both encoders and the temperature.

**Binding constraint:** data quality, not quantity — web captions are noisy. **Enabling factor:** billions of picture–caption pairs already on the web.

### Example

Continue the toy. The image encoder is step 19's compressor, normalised: $u_a = (1, 0)$, $u_b = (0, 1)$. The captions are "top bright" and "left bright", with temperature $T_{\text{c}} = 0.1$.

*Before training*, the text encoder's vectors point the wrong way: $v_{\text{top}} = (0.6, 0.8)$, $v_{\text{left}} = (0.8, 0.6)$.

$$
S = \frac{1}{0.1}\begin{bmatrix} 0.6 & 0.8 \\ 0.8 & 0.6 \end{bmatrix} = \begin{bmatrix} 6 & 8 \\ 8 & 6 \end{bmatrix}, \qquad \text{row softmax} = \begin{bmatrix} 0.119 & 0.881 \\ 0.881 & 0.119 \end{bmatrix}, \qquad \mathcal{L} = 2.127
$$

Each picture prefers the wrong caption, so the loss exceeds the chance level $\log 2 = 0.693$ (evenly spread probability).

*After training*: $v_{\text{top}} = (0.970, 0.243)$, $v_{\text{left}} = (0.243, 0.970)$:

$$
S = \begin{bmatrix} 9.70 & 2.43 \\ 2.43 & 9.70 \end{bmatrix}, \qquad \text{row softmax} = \begin{bmatrix} 0.999 & 0.001 \\ 0.001 & 0.999 \end{bmatrix}, \qquad \mathcal{L} = 0.0007
$$

Adding a third pair ("bottom bright", the picture $-a$, embedded at $(-1, 0)$) raises the chance level to $\log 3 = 1.099$. The original model trained on 400 million pairs with $B = 32{,}768$, where the chance level is $\log 32{,}768 = 10.4$ nats. Each picture must beat 32,767 wrong captions, which is what forces fine distinctions.

---

## Step 30 — Joining the eye to the language model: late and early fusion

### Why

With a meaning-bearing image encoder in hand, the workshop must hand its output to the language model. **Late fusion** keeps the two apart until the last moment. A small learned **projector** translates the encoder's patch vectors into the language model's token width, and they are inserted into the input sequence like words — or, in one variant, consulted by cross-attention layers added to the language model. This reuses two separately trained models and is cheap to train. **Early fusion** trains one model on a single mixed sequence of text tokens and image tokens from the start, usually with discrete image tokens as in step 26. That gives deeper integration, including generating images, at the price of training everything from scratch.

### Operation

Late fusion (the common open recipe):

$$
H_{\text{img}} = \mathrm{Proj}\big(f(\text{picture})\big) \in \mathbb{R}^{n \times d_{\text{LLM}}}, \qquad \text{input} = [\,\text{system tokens};\ H_{\text{img}};\ \text{text tokens}\,]
$$

Training runs in stages: first the projector alone, on caption data, with both models frozen; then the projector and the language model on instruction data that includes pictures. Early fusion: one vocabulary of $V_{\text{text}} + K$ entries, next-token training on interleaved text and image tokens.

### Terms

- **fusion** — combining information from two modalities in one model; **late** — after each has its own encoder; **early** — in one model from the first layer
- $\mathrm{Proj}$ — the **projector**: a small learned network (often two layers) mapping encoder width to language-model width $d_{\text{LLM}}$
- $H_{\text{img}}$ — the image tokens as the language model sees them
- **interleaved** — text and pictures alternating in one document, as on a web page
- **natively multimodal** — a vendor term for models trained on several modalities together from the start; the internal design is usually undisclosed

### If removed

Without a projector, the encoder's vectors are in a different space from the language model's token embeddings, and the language model cannot read them. Without staged training, the randomly initialised projector's early outputs damage the language model's existing abilities. Without either fusion design, the language model reads only a text description of the picture written by another model, and anything that description omits is lost.

**Learned weights:** the projector (late fusion), or the whole model (early fusion).

**Binding constraint:** compute for early fusion; little beyond paired instruction data for late fusion. **Enabling factor:** strong separately trained encoders and language models to reuse.

### Example

For the toy picture $a$, step 28's four patch tokens pass through the encoder and projector, giving 4 vectors of the language model's width. The input sequence is then: system tokens, 4 image tokens, then the question tokens for "Which half is bright?". The language model attends from the question to the 4 image tokens exactly as it would to 4 words. At real scale, a 336×336 picture contributes 576 such tokens, inserted before the question.

---

## Step 31 — What image tokens cost

### Why

Every image token is a token the language model must process and keep, so pictures are paid for like text, at the same price per token — and they are long. A screenshot costs as much as several pages of text. In an agent that looks at a screen fifty times, the screenshots dominate the context, the bill and the cache memory. The workshop has only a few dials: shrink the picture before sending it, crop to the part that matters, or send fewer pictures. Providers also cap resolution, resizing larger pictures down, which bounds cost and also bounds the smallest detail that can be read.

### Operation

$$
\text{input cost} = n_{\text{img}} \times \text{price per input token}, \qquad n_{\text{img}} \approx \frac{W' H'}{750}
$$

where $W' \times H'$ is the picture after the provider's resizing. On one provider's standard tier, the long edge is capped at 1,568 pixels and the picture is scaled until $\lceil W'/28 \rceil \cdot \lceil H'/28 \rceil \le 1{,}568$. Its high-resolution tier allows 2,576 pixels and 4,784 tokens.

> **Refresher — from M5: cache memory per token.** During generation every token in the context keeps its keys and values in the cache: $2 \times L \times n_{\text{kv}} \times d_h \times$ bytes per value, per token. For a 70-billion-parameter model with grouped-query attention ($L = 80$, $n_{\text{kv}} = 8$, $d_h = 128$, 16-bit) that is 327,680 bytes, about 0.33 megabytes (MB) per token. The prefill cost of a token is about $2N$ FLOPs.

$$
\text{cache bytes} = n_{\text{context}} \times 2\,L\,n_{\text{kv}}\,d_h\,b, \qquad \text{prefill FLOPs} \approx 2N \cdot n_{\text{context}}
$$

### Terms

- $n_{\text{img}}$ — image tokens billed for one picture
- $W', H'$ — dimensions after resizing
- **standard and high-resolution tiers** — a provider's two caps on image size and token count, model-dependent
- $n_{\text{context}}$ — all tokens in the context, text and image
- $L, n_{\text{kv}}, d_h, b$ — layers, key-value heads, head width, bytes per value (M5)

### If removed

Without accounting for image tokens, an application that looks reasonable in text tokens can be several times over budget once screenshots are included, and an agent can exhaust its context window on pictures alone (M8 treats context management).

**Binding constraint:** compute and money per call. **Enabling factor:** the provider-side resizing caps, which bound cost per picture.

### Example (real numbers, continuing step 28)

| Input | Resized to | Image tokens | Input cost at \$3 per million tokens |
|---|---|---|---|
| 1000×1000 photograph | unchanged | 1,334 | \$0.0040 |
| 1920×1080 screenshot, standard tier | about 1456×819 | about 1,560 | \$0.0047 |
| 1920×1080 screenshot, high-resolution tier | unchanged | 2,691 | \$0.0081 |

An agent session with 50 standard-tier screenshots carries $50 \times 1{,}560 = 78{,}000$ image tokens. On the 70B model of the refresher that is $78{,}000 \times 0.33\ \text{MB} = 25.6$ GB of cache for the screenshots alone, and $2 \times 70 \times 10^{9} \times 78{,}000 = 1.1 \times 10^{16}$ FLOPs of prefill if none of it is cached. A 50-page text document at about 600 tokens per page is 30,000 tokens. The screenshots cost more than twice the whole document.

---

### Documents, screens, and computer-use models

**Documents.** A scanned contract, an invoice or a chart is a picture of text. The older pipeline runs **optical character recognition (OCR)** — software that converts pictures of characters into text — and then a language model reads the text, losing layout, tables and handwriting along the way. A VLM reads the picture directly ("OCR-free"), so it can use layout: which number sits in which column, which signature is on which line. The binding constraint is resolution. A 9-point font on an A4 page scanned at 150 dots per inch is about 19 pixels tall, under one 28-pixel token. Providers therefore either raise the resolution cap (more tokens) or **tile** the page: split it into overlapping crops, encode each at full resolution, and add a downscaled thumbnail for context. Tiling multiplies the token count by the number of tiles. Charts and tables remain the weak case: reading a value off a plotted curve needs spatial precision that patch tokens represent only coarsely.

**Screens and computer use.** A **computer-use model** is a VLM trained to look at a screenshot and output an action — click at pixel $(x, y)$, type a string, scroll, press a key — and then to look again. Three mechanisms are specific to it. **Grounding** maps a description ("the Save button") to pixel coordinates, which the model must emit as numbers. The coordinates refer to the resized picture the model actually saw, so the harness must rescale them to the real screen, and getting this wrong is a common, silent failure. And the picture must be taken again after every action, so each step costs a fresh set of image tokens (step 31). The loop around the model, deciding when to take a screenshot, executing actions, handling errors, is an agent harness, and belongs to M8. What this chapter adds is the vision side: small targets (a 16-pixel checkbox is under one token), dense interfaces, and the per-step image cost are why computer use is slower and less reliable than an equivalent task done through a programmatic interface.

**Where VLMs stand.** Reading photographs, documents and screenshots is a production capability, priced per token like text. The remaining failures are mechanistic and predictable from the steps above. Fine detail below the patch size is read poorly. Counting many similar objects is unreliable, because nothing in the patch representation enforces a count. Precise spatial relations ("is the left edge of A aligned with B?") are weak. Each of these improves with resolution, at a token cost.

---

# §3 — Speech and audio

Speech was one of the first areas of AI to reach production reliability. Dictation, automatic captions, call-centre transcription and voice assistants have run on learned models for over a decade. Two things made it work early. Transcribed speech is abundant: broadcasts with subtitles, audiobooks with their texts, meetings with minutes. And there is a cheap, unambiguous inspector: compare the transcript with what was said, word by word. The three mechanisms that matter in 2026 are recognition (step 32), synthesis from compressed audio tokens (step 33), and models that listen and speak at the same time (step 34).

```mermaid
flowchart LR
    MIC[Microphone audio] --> ASR["Recognition: audio to text (32)"]
    ASR --> LLM[Language model]
    LLM --> TTS["Synthesis: text to audio (33)"]
    TTS --> SPK[Speaker]
    MIC -.->|"one model, both directions (34)"| FD[Full-duplex speech model]
    FD -.-> SPK
```

## Step 32 — Speech recognition: from sound to words

### Why

The workshop's front desk must write down what a customer says. The sound arrives as a wave. Step 25 already turned a wave into a picture of energy over time and frequency — the spectrogram — and recognition reads that picture into text. An encoder (a transformer over spectrogram frames) turns the sound into vectors. A decoder (a language model conditioned on those vectors through cross-attention, step 17) writes the transcript token by token. Trained on hundreds of thousands of hours of audio paired with imperfect transcripts gathered from the web, one such model handles accents, background noise and dozens of languages. The inspector is the **word error rate**: the fraction of words the transcript gets wrong.

### Operation

$$
\text{wave} \to \text{log-mel spectrogram} \in \mathbb{R}^{\text{frames} \times n_{\text{mel}}} \xrightarrow{\ \text{encoder}\ } H \xrightarrow{\ \text{decoder, cross-attending to } H\ } (w_1, w_2, \dots)
$$

trained with next-token cross-entropy on the transcript. The inspector:

$$
\mathrm{WER} = \frac{S + D + I}{N}
$$

computed after aligning hypothesis and reference with the fewest edits.

### Terms

- **automatic speech recognition (ASR)** — converting speech audio to text
- **log-mel spectrogram** — step 25's mel spectrogram with energies on a logarithmic scale, as hearing perceives loudness
- **encoder-decoder** — a transformer pair in which the encoder reads the input and the decoder generates the output while attending to the encoder's vectors
- **weak supervision** — training on labels that are noisy or approximate (web subtitles, automatic captions) rather than carefully checked
- $S, D, I$ — substituted, deleted and inserted words; $N$ — words in the reference
- **word error rate (WER)** — the edit-distance error per reference word; it can exceed 100% if the hypothesis inserts many words

### If removed

Without a learned recogniser, speech systems fall back to hand-built pipelines of acoustic, pronunciation and language models, which were brittle across accents and noise. Without the WER inspector there is no cheap way to compare systems or catch regressions. WER's weakness is that every word counts equally: "do not" transcribed as "do" costs one deletion and inverts the meaning.

**Binding constraint:** data, for low-resource languages; essentially solved for major languages. **Enabling factor:** abundant weakly labelled audio and a cheap, automatic inspector.

### Example (real numbers)

Reference "turn on the kitchen light" ($N = 5$), hypothesis "turn on a kitchen lights": two substitutions (the → a, light → lights), no deletions, no insertions:

$$
\mathrm{WER} = \frac{2 + 0 + 0}{5} = 40\%
$$

The best-known open recogniser of the 2020s was trained on 680,000 hours of weakly supervised audio. Its input is 30-second windows of 80-band log-mel spectrograms — 3,000 frames at a 10-millisecond step — encoded into 1,500 vectors after a 2× down-sampling.

---

## Step 33 — Speech synthesis from audio tokens

### Why

For the desk to answer aloud, text must become sound. The approach that now dominates is to give sound its own vocabulary. A **neural codec** compresses a wave into a short sequence of discrete tokens and can decode them back to near-original audio. A language model then writes audio tokens exactly as it writes text tokens, conditioned on the text to be spoken and on a few seconds of a reference voice. The codec's trick for packing detail into few tokens is **residual vector quantisation**. The first codebook captures the coarse shape of each frame. A second codebook captures what the first got wrong, a third what the second got wrong, and so on, so each frame is a short stack of tokens.

### Operation

For each audio frame vector $e$ from the codec's encoder, with $Q$ codebooks $C^{(1)}, \dots, C^{(Q)}$ of $K$ entries:

$$
r^{(0)} = e, \qquad k^{(q)} = \arg\min_{j}\big\|r^{(q-1)} - C^{(q)}_j\big\|, \qquad r^{(q)} = r^{(q-1)} - C^{(q)}_{k^{(q)}}, \qquad \hat e = \sum_{q=1}^{Q} C^{(q)}_{k^{(q)}}
$$

$$
\text{bit rate} = Q \cdot \log_2 K \cdot \text{frame rate}
$$

A synthesis model predicts the $Q$ tokens of each frame, frame by frame (often with a small inner model for the $Q$ tokens within a frame), or generates codec latents with flow matching (step 25).

### Terms

- **neural codec** — a learned audio autoencoder with a discrete middle; "codec" from coder-decoder
- **residual vector quantisation (RVQ)** — quantising, then quantising the remaining error with another codebook, $Q$ times
- $r^{(q)}$ — the **residual**: what is still unexplained after $q$ codebooks
- $Q$ — codebooks per frame; $K$ — entries per codebook; **frame rate** — frames per second
- **bit rate** — information per second of audio, in bits per second (bps)
- **voice cloning** — synthesising a specific person's voice from a short sample of it; a capability with obvious misuse potential (M15)

### If removed

Without a compact token vocabulary for sound, a language model would have to emit 24,000 wave values per second. Without residual stacking, a single codebook fine enough for high quality would need billions of entries.

**Binding constraint:** none severe for major languages; latency (step 34) for conversation. **Enabling factor:** codecs that compress speech about 350-fold while keeping it natural.

### Example

Continue step 26's toy codebook as stage 1, $C^{(1)} = \{(1, 1), (-1, -1), (1, -1)\}$, and add a fine stage 2, $C^{(2)} = \{(0, 0), (-0.1, -0.1), (0.1, 0.1)\}$. Quantise the row $(0.9, 0.8)$ that stage 1 alone stored with error $(-0.1, -0.2)$:

| Stage | Residual in | Chosen entry | Residual out |
|---|---|---|---|
| 1 | (0.9, 0.8) | (1, 1) | (−0.1, −0.2) |
| 2 | (−0.1, −0.2) | (−0.1, −0.1) | (0, −0.1) |

Two tokens now store the row to within 0.1 instead of 0.2. A 2026 streaming speech codec uses $Q = 8$ codebooks of $K = 2{,}048$ entries at 12.5 frames per second on 24,000 Hz audio:

$$
8 \times \log_2 2{,}048 \times 12.5 = 8 \times 11 \times 12.5 = 1{,}100 \text{ bps}
$$

against $24{,}000 \times 16 = 384{,}000$ bps for raw 16-bit audio — about 350 times smaller. One second of speech is 100 tokens (12.5 frames × 8).

---

## Step 34 — Full-duplex conversation: listening while speaking

### Why

A desk clerk who must wait for the customer to stop, look up the answer, and only then reply feels slow, and cannot be interrupted. The obvious design is a relay of three models: recognise the speech, run a language model on the text, synthesise the reply. It does exactly this, and each hand-off adds delay. Worse, the relay must decide when the customer has finished, typically by waiting for a stretch of silence, and that wait alone is longer than a human's typical reply gap. A **full-duplex** model removes the relay. It processes two audio streams at once, the user's and its own, one frame at a time. At every frame it decides whether to speak, keep listening, back-channel ("mm-hm") or stop because it has been interrupted. Turn-taking becomes something the model learns from conversations rather than a rule in the pipeline.

### Operation

Cascaded latency, from end of user speech to first audio of the reply:

$$
t_{\text{cascade}} = t_{\text{endpoint}} + t_{\text{ASR}} + t_{\text{LLM, first token}} + t_{\text{TTS, first audio}}
$$

Full-duplex: at each frame of length $\Delta_f$, the model reads the user's latest audio tokens and emits its own (possibly silence), so

$$
t_{\text{duplex}} \approx \Delta_f + \text{acoustic delay} + \text{compute per frame}
$$

with no endpoint wait.

### Terms

- **full duplex** — both directions active simultaneously, as on a telephone (from telecommunications); **half duplex** — one direction at a time, as on a walkie-talkie
- **cascaded** — built as a chain of separate models
- **endpointing** — deciding that the speaker has finished, typically after a silence threshold
- **time to first token** — the delay before a language model emits its first output token (M5)
- $\Delta_f$ — the codec frame length: 80 ms at 12.5 frames per second
- **acoustic delay** — how many frames the model's audio output lags its own text plan, giving it lookahead
- **back-channel** — short listener signals ("mm-hm", "right") that show attention without taking the turn
- **barge-in** — the user interrupting the system while it speaks

### If removed

Without full duplex, a voice assistant cannot be interrupted mid-sentence, talks over people, and answers after a pause long enough to feel unnatural. Cascades remain common anyway, because each part can be the strongest available model and the language model's reasoning is not limited by a speech model's size. 2026 products split the difference: a small full-duplex model keeps the conversation flowing and hands hard requests to a larger model in the background.

**Binding constraint:** compute and latency (a model must run every 80 ms per conversation). **Enabling factor:** low-frame-rate codecs (step 33) that make one model step per frame affordable.

### Example (real numbers)

| Cascade stage | Typical delay `[ESTIMATE]` |
|---|---|
| Endpointing (silence threshold) | 300–800 ms |
| Final recognition | 100–300 ms |
| Language model time to first token | 200–800 ms |
| Synthesis to first audio | 100–300 ms |
| **Total** | **0.7–2.2 s** |

A published full-duplex model running on 80-millisecond frames reports a theoretical latency of 160 ms (one 80-ms frame plus 80 ms of acoustic delay) and about 200 ms in practice on one graphics processor. The average gap between turns in human conversation, measured across ten languages, is about 230 ms. The duplex model is within human range; the cascade is three to ten times slower. Full-duplex products from the large labs and open full-duplex models from chip vendors shipped during 2026.

**Where speech stands.** Recognition and synthesis are production-grade for major languages; the frontier is conversational dynamics (interruptions, back-channels, emotional tone) and combining a fast duplex model with a strong reasoning model. The main non-technical constraint is misuse: voice cloning from seconds of audio enables impersonation, which is a regulatory and legal matter (M15).

---

# §4 — World models and simulation

"World model" is one of the most loosely used terms in the field. It names at least three different things: a component that predicts how an environment responds to actions, used for planning or training; a video generator that produces plausible footage; and a marketing claim that a system "understands the world". The chapter commits to a technical definition first, as M7's procedure requires, and then tests products against it.

> **Refresher — from M7: construct validity.** A measurement has construct validity when it measures the property it is used to claim. A benchmark can be passed by means other than the capability it names (memorisation, a shortcut in the data), so a high score supports the claim only if the test rules those means out. The procedure is to state the property, state what observations would distinguish it from its imitations, and only then look at the evidence.

## Step 35 — A world model is a model of consequences

### Why

The apprentice in the practice yard wants to rehearse before acting: "if I move this, what happens?" A model that can answer is a **world model**. It takes the current state of an environment and a proposed action and predicts the next state, so it can be rolled forward to compare plans, or used as a simulator to generate training experience. The simpler object it is often confused with is a model that predicts what typically happens next, without any action. A video generator is one. It can produce footage of a ball rolling, but it cannot say what happens if the ball is kicked left instead of right, because nobody told it about kicks. Generating plausible footage and predicting consequences are different capabilities. Four tests separate them, and a claim to have a world model should be judged against all four.

### Operation

A world model is a learned conditional distribution over next states given the current state (or history) and an action:

$$
p_\phi(s_{t+1} \mid s_{\le t},\, a_t), \qquad \text{rolled out: } \hat s_{t+1} \sim p_\phi(\cdot \mid s_{\le t}, a_t),\ \hat s_{t+2} \sim p_\phi(\cdot \mid s_{\le t}, \hat s_{t+1}, a_{t+1}), \dots
$$

**Planning by rollout:** choose the action sequence whose predicted outcome scores best,

$$
a^{*}_{t:t+H} = \arg\max_{a_{t:t+H}} \; \mathbb{E}\big[R(\hat s_{t+H})\big]
$$

**The four tests.**

1. **Action-conditioned** — predictions change correctly when the action changes, with everything else fixed.
2. **Persistent state** — what leaves view and returns is unchanged unless something acted on it; nothing appears or vanishes without cause.
3. **Counterfactually correct** — predicted outcomes of actions never actually taken match what would have happened, on held-out situations.
4. **Useful** — planning or training inside the model improves real-world performance against a baseline that does not use it.

### Terms

- $s_t$ — the environment's state at time $t$ (in practice often an observation: a frame, sensor readings)
- $a_t$ — the action taken at time $t$
- $p_\phi$ — the world model, with learned weights $\phi$
- **rollout** — feeding predictions back as inputs to predict further ahead; errors compound, as in step 36
- $H$ — the planning horizon; $R$ — a score for how good a state is (a reward, M4)
- **learned simulator** — a world model used to generate training experience rather than to plan
- **video generator** — a model of $p(\text{frames})$ or $p(\text{frames} \mid \text{prompt})$, with no action input
- **interactive video model** — a video generator that also takes user actions frame by frame; it can pass test 1 and must then be judged on tests 2–4

### If removed

Without a world model, an agent can learn only by acting in the real world (slow, costly, sometimes dangerous) or in a hand-built simulator (only as good as its physics and content). Without the four tests, any system producing convincing video can be marketed as understanding the world, and nothing distinguishes rendering from prediction.

**Binding constraint:** data with actions — video is abundant, video labelled with the actions that caused it is scarce — and the absence of an agreed inspector. **Enabling factor:** internet video for appearance, plus game, driving and robot logs for actions.

### Example

Build a two-cell world on the running example. A light sits either at the top (the observation is picture $a$) or on the left (picture $b$). Two actions are possible: **stay**, or **rotate** (moves the light to the other cell). Compare two models trained on the same logged footage, in which the logged actor rotated half the time.

| Question | Video generator (frames only) | World model (frames and actions) |
|---|---|---|
| From $a$: next frame? | $a$ or $b$ with probability 0.5 each | — (needs an action) |
| From $a$ with **rotate** | cannot condition on the action | $b$ with probability 1 |
| From $a$ with **stay** | cannot condition | $a$ with probability 1 |
| Test 1, action-conditioned | fails | passes |
| Test 2, persistence: from $a$, rotate twice | — | $a$ — returns to start |
| Test 3, counterfactual: logged **rotate**; "what if stay?" | — | $a$, never observed in that log entry |
| Test 4, plan for goal "left bright" from $a$ | no basis to choose | roll out both actions: stay → $a$ (fails), rotate → $b$ (meets the goal); choose rotate |

The video generator has learned the footage perfectly, and it still cannot plan, because the information that distinguishes outcomes — the action — never entered it.

### The products, against the tests `[CONTESTED]`

- **Game-playing and control agents** (the line from learned models for Go, chess and Atari games, to agents that learn policies entirely inside a learned model) pass all four tests in their environments. They are world models in the technical sense, narrow but real.
- **Interactive video models** (Google DeepMind's Genie line: Genie 3, August 2025, ran at 720p and 24 frames per second with consistency over a few minutes; Genie 4, 27 October 2026, added sound and a language model that plans and corrects the scene, with no published resolution, frame rate or session length) take actions frame by frame and so can pass test 1. DeepMind itself reports drift in details and objects over longer sessions, a partial failure of test 2. Tests 3 and 4 are not reported in quantitative form.
- **Driving world models** come closest to test 4 in deployment. Waymo's world model, built on Genie 3 and post-trained to produce camera and lidar output, is used to simulate rare events such as tornadoes or animals on the road, and to run counterfactual "what if the car had not yielded" scenarios for the driving system. Waymo did not publish benchmark results or independent evaluations with the announcement, so the usefulness test is claimed, not shown publicly.
- **Text- and image-to-video generators** marketed as "world simulators" have no action input. They fail test 1 by construction; their apparent physics is a property of the footage they imitate, and fails on unusual interactions.
- **Self-supervised video-prediction models** trained to predict representations of future frames rather than pixels, then post-trained briefly on robot data with actions, have been used to plan simple robot manipulation without task-specific training. They pass tests 1 and 4 at small scale.

Whether learned video models will become general simulators for training robots and cars, or remain renderers with a thin layer of action-conditioning, is the open question of this area. The four tests are the way to read each new claim.

---

# §5 — Robotics and embodied AI

A robot must turn camera images and an instruction into motor commands, many times a second, in a world that pushes back. The models that do this in 2026 are recognisably related to everything above. They use a vision-language model to see and understand, a flow-matching head to produce motion, and transformers throughout. What is fundamentally different is the data. Text and images were already on the internet. Robot experience — what this arm, with these joints, did in this situation, and what happened — exists only where someone collected it. That gap, its consequences and the three ways around it are the subject of this section.

```mermaid
flowchart LR
    TELE[Teleoperation demos] --> DATA[Robot data]
    SIM[Simulation] --> DATA
    HUM[Human video] -.->|no actions| DATA
    WEB[Web images and text] --> VLM[Vision-language backbone]
    DATA --> VLA[Vision-language-action model]
    VLM --> VLA
    VLA --> ACT["Action chunks at 50 Hz"]
    ACT --> ROBOT[Robot]
    ROBOT -->|"interventions, failures"| DATA
```

**The data gap, in numbers.**

| Corpus | Size | Unit |
|---|---|---|
| Text pretraining for a frontier-class open model | ~15 trillion | tokens |
| Large pooled robot dataset (22 robot types, 2023) | ~1 million | trajectories |
| One company's generalist robot pretraining set (2024) | ~10,000 | hours |
| A 2026 open foundation model's pretraining set (9 robot platforms) | ~20,000 | hours |
| The largest reported 2026 robot-trajectory corpus | >100,000 | hours |
| A large first-person human-activity video corpus | ~3,700 | hours (no robot actions) |

At 50 control steps per second, 10,000 hours is $10{,}000 \times 3{,}600 \times 50 = 1.8 \times 10^{9}$ action steps, about 8,000 times fewer than the text tokens a language model pretrains on. Every hour also costs an hour of a robot and usually of a human operator, while text tokens cost nothing to collect.

## Step 36 — Imitation and compounding error: why robot data must cover mistakes

### Why

The simplest way to teach the apprentice a physical task is to have it copy the master: record the master's actions in each situation, and train the apprentice to output the same action given the same camera image. This is **behaviour cloning**, supervised learning on demonstrations. It fails in a specific, mechanical way that does not arise for text. A language model's mistake changes the next word but not the world it learns from. A robot's small mistake moves the robot into a situation the master never demonstrated, because the master never made that mistake. There the apprentice's actions are guesses, the next mistake is larger, and the errors **compound**. The data therefore has to include recoveries: states slightly off the master's path, with the correct way back. That is why robot data is collected interactively, and why so much of a robot company's effort is its data operation rather than its model.

### Operation

Behaviour cloning minimises the error on demonstrated states:

$$
\min_\theta \; \mathbb{E}_{(s, a) \sim \text{demos}} \big[\ell\big(\pi_\theta(s),\ a\big)\big]
$$

If the learned policy errs with probability $\varepsilon$ per step on the demonstrated states, the expected number of mistakes over a $T$-step task is bounded by

$$
\text{behaviour cloning: } O(T^{2}\varepsilon), \qquad \text{with corrective data on the learner's own states: } O(T\varepsilon)
$$

**Corrective data** (the DAgger scheme): run the learner, have the expert label the states the learner actually visits, add those labels to the data, retrain. **Action chunking**: predict the next $k$ actions at once and execute them, so a $T$-step task needs $T/k$ decisions.

### Terms

- $\pi_\theta(s)$ — the **policy**: the network that maps a state (camera images, joint angles, instruction) to an action
- $\ell$ — a loss comparing predicted and demonstrated actions
- **behaviour cloning** — imitation learning by supervised regression or classification on (state, action) pairs
- **distribution shift** (here, **covariate shift**) — the states the learner visits differ from the states in its training data, because its own actions put it there
- $T$ — steps in the task; $\varepsilon$ — per-step error rate on demonstrated states
- **DAgger** (dataset aggregation) — the corrective-data scheme above; its bound is linear in $T$
- **intervention data** — a human takes over when the robot goes wrong, and the takeover is recorded as a demonstration of recovery; DAgger in practice
- **action chunk** — a block of $k$ future actions predicted together

### If removed

Without recovery data, a policy that is 99% accurate per step on demonstrations falls apart over a long task, because its 1% errors carry it into states where it is far less than 99% accurate. Without action chunking, a 50-step-per-second controller makes 500 separate decisions in a 10-second task, each an opportunity to drift.

**Binding constraint:** data — specifically data on the states the robot's own mistakes produce. **Enabling factor:** teleoperation rigs and intervention workflows that collect it at scale.

### Example

A gripper must follow a straight line. The demonstrations keep its sideways offset within $\pm 0.1$ of the line, so the policy has seen states only inside that band. The learned policy has a small bias, drifting $0.02$ sideways per step:

| Step | Offset | Inside demonstrated band? |
|---|---|---|
| 0 | 0.00 | yes |
| 3 | 0.06 | yes |
| 5 | 0.10 | at the edge |
| 6 | 0.12 | **no** — no demonstration covers this state |

After 5 steps the policy is outside its data, and nothing in training tells it how to come back. A demonstration set that included recoveries from offsets of $\pm 0.3$ would contain exactly that.

At task scale, a 10-second task at 50 actions per second is $T = 500$ decisions. If each decision independently had a 1% chance of a fatal error, the chance of finishing would be $0.99^{500} = 0.0066$. Predicting chunks of $k = 50$ actions cuts the decisions to 10, and the chance becomes $0.99^{10} = 0.90$. That is the reason generalist robot policies predict about one second of motion per decision. The quadratic bound says behaviour cloning can do even worse than independent errors, because each error raises the chance of the next. The linear bound is what corrective data buys.

---

## Step 37 — Simulation and transfer to the real robot

### Why

The practice yard is the obvious answer to scarce real data: let the apprentice practise in simulation, millions of times, at no risk, and then work in the real world. It fails naively because the yard is not the world. Simulated friction, motor response, lighting and object shapes are all slightly wrong, and a policy trained to exploit the simulator's exact physics exploits its errors too. The fix is to make the yard deliberately inconsistent. Every practice run randomises the physics and appearance within broad ranges, so the apprentice must learn a policy that works across all of them. The real world is then, with luck, just one more variation. This is **domain randomisation**, and with reinforcement learning in massively parallel simulators it is how most legged robots now learn to walk.

> **Refresher — from M4: reinforcement learning.** A policy acts, receives a reward that scores the outcome, and is updated to make high-reward actions more likely; no demonstrations of correct behaviour are needed, only a way to score outcomes. Its costs are many trials, because the reward says only how good an outcome was, not what to do instead, and vulnerability to **reward hacking**, where the policy finds unintended ways to score.

### Operation

$$
\max_\theta \; \mathbb{E}_{\xi \sim \mathcal{D}_{\text{rand}}}\Big[\, \mathbb{E}_{\text{episode} \sim \pi_\theta,\ \text{sim}(\xi)}\big[\textstyle\sum_t r_t\big] \Big]
$$

with $\xi$ the simulator's parameters (masses, friction coefficients, motor delays, camera position, textures, lighting) drawn fresh for every episode, and thousands of simulated robots run in parallel on accelerators.

### Terms

- $\xi$ — one setting of the simulator's physical and visual parameters
- $\mathcal{D}_{\text{rand}}$ — the randomisation distribution: broad ranges around the best estimates
- $\text{sim}(\xi)$ — the simulator run with those parameters
- $r_t$ — reward at time $t$
- **sim-to-real gap** — the difference between simulated and real behaviour that makes simulator-trained policies fail on hardware
- **domain randomisation** — training across randomised simulators so the policy is robust to the gap
- **system identification** — measuring the real robot's parameters to narrow the gap instead; often combined with randomisation

### If removed

Without simulation, every trial of reinforcement learning costs real robot time and risks damage, so learning to walk would take months of hardware abuse instead of hours of computation. Without randomisation, a simulation-trained policy typically fails on contact with the real world.

**Binding constraint:** simulator fidelity for contact-rich manipulation (cloth, cables, liquids, soft objects are hard to simulate); compute is cheap by comparison. **Enabling factor:** fast, parallel physics engines on accelerators.

### Example

The gripper of step 36 trained in simulation with friction fixed at 0.5 learns to push objects with exactly the force that works at 0.5. On a real table with friction 0.4 it overshoots. Trained with friction drawn uniformly from 0.2 to 0.8 on every episode, it must sense how the object moves and adjust, and it survives the real 0.4. At real scale, locomotion policies are trained with thousands of simulated robots in parallel on one graphics processor, reaching a usable walking gait within minutes of wall-clock time. Simulation-trained dexterous manipulation needed far more randomisation and compute: the well-known case of a robot hand solving a puzzle cube was trained on simulated experience amounting to many years of real time. Manipulation of deformable and contact-rich objects remains where simulation helps least, and where real teleoperation data dominates.

---

## Step 38 — Vision-language-action models: the apprentice that sees, understands and moves

### Why

The apprentice must look at the scene, understand an instruction such as "put the blue cup in the sink", and output motor commands. The workshop already has a strong eye and an understanding of language: a vision-language model (§2) trained on the web. So the robot model is built on one. A **vision-language-action (VLA)** model adds a component that turns the VLM's understanding into actions. There are two designs. The first writes actions as tokens, like words. The second adds an **action head** that generates a whole chunk of continuous motion with flow matching (step 20). The second exists for the reason step 1 gave. Demonstrations of one situation often disagree — one demonstrator goes around an obstacle to the left, another to the right — and a regression head averages them into a path straight into the obstacle. A flow head draws one of the demonstrated motions instead.

### Operation

$$
c = \mathrm{VLM}(\text{camera images}, \text{instruction}), \qquad A_t = (a_t, \dots, a_{t+k-1}) \sim p_\theta(A \mid c, \text{robot state})
$$

**Action tokens:** discretise each action dimension (or compress the chunk with a fixed transform and a byte-pair tokenizer) and predict the tokens autoregressively, as in step 26. **Flow-matching head:** a smaller transformer predicts the velocity of step 20 for the whole chunk, conditioned on $c$, and the chunk is produced by a few Euler steps (step 21). Typical figures: $k = 50$ actions per chunk at 50 Hz (one second), and a 1–10 Hz rate for the VLM reasoning layer in two-speed designs.

### Terms

- **vision-language-action model (VLA)** — a VLM extended to output robot actions
- **action head** — the part that produces actions from the VLM's representation; **action expert** in some designs
- $A_t$ — an action chunk of $k$ steps (step 36)
- **robot state** — joint angles, gripper opening and similar readings, also called **proprioception**
- **multimodal action distribution** — several distinct correct actions in one situation; "multimodal" here means several peaks, not several input types
- **two-speed (hierarchical) control** — a slow reasoning model choosing sub-goals and a fast policy turning them into motion
- **cross-embodiment** — training one model on data from many different robot bodies, with actions mapped to a shared format

### If removed

Without the VLM backbone, the robot must learn objects and words from its own scarce data, and fails on anything not demonstrated: a new cup, a new phrasing. Without a generative action head, multimodal demonstrations average into impossible motions. Without chunking, the controller drifts (step 36).

**Learned weights:** the VLM (pretrained, then fine-tuned) and the action head.

**Binding constraint:** data. **Enabling factor:** reuse of web-trained VLMs plus pooled cross-embodiment robot data.

### Example

Demonstrations for one scene, an obstacle straight ahead, contain two actions: "go left" $(-1, 0)$ and "go right" $(1, 0)$, equally often. A regression head outputs their mean, $(0, 0)$: stop in front of the obstacle, or drive into it. A flow-matching head with the perfect velocity for these two demonstrations (step 20) starts from a noise draw $(0.3, -0.5)$ and takes 4 Euler steps:

| Flow time | Plausibility (left, right) | Point |
|---|---|---|
| 1.00 | (0.50, 0.50) | (0.300, −0.500) |
| 0.75 | (0.45, 0.55) | (0.225, −0.375) |
| 0.50 | (0.32, 0.68) | (0.183, −0.250) |
| 0.25 | (0.002, 0.998) | (0.267, −0.125) |
| 0.00 | — | **(0.997, 0.000)** — "go right" |

The chunk commits to one demonstrated way around the obstacle. The same mechanism that turned smudge into "top bright" in step 21 now turns noise into a motion.

At real scale, a 2024 generalist policy paired a 3-billion-parameter VLM with a flow-matching action expert producing 50-step chunks at up to 50 Hz. Its 2026 successors report following coaching in plain language to operate appliances they were never shown, and folding laundry on a robot type with no laundry data — capabilities described by the developers, with limited independent evaluation.

---

### Where deployment is actually happening

**Special-purpose robots dominate, and have for years.** The largest fleet of mobile robots belongs to one retailer, which announced its one-millionth warehouse robot in mid-2025, along with a generative model that coordinates the fleet's movement. These robots move shelves and totes along structured paths. They are highly reliable because their task, environment and failure modes are narrow — the opposite of a generalist humanoid.

**Generalist manipulation is in pilots and early commercial deployments.** In 2026 robotics-model companies documented partner deployments: laundry folding in a commercial laundromat, packing customer orders in warehouses, with human intervention when the robot fails and the interventions recorded as training data (step 36's corrective data, as a business process). Bipedal humanoids have the strongest evidence in logistics tote-moving, where one vendor reports a six-figure count of totes moved for a logistics customer. Car-factory pilots exist. Most humanoid "deployments" announced to date are pilots with undisclosed volumes.

**Humanoids in homes are the most optimistic claim.** A home humanoid went on pre-order in late 2025 at \$20,000 (or \$499 a month) for 2026 delivery. Its maker is open that tasks it cannot do autonomously are performed by a remote human operator who controls the robot through a virtual-reality headset — teleoperation as product and as data collection at once. Independent reporting on demonstrations found the robot largely teleoperated. The metric that would show progress — teleoperated minutes per robot per day, and how fast it falls — is not published by any vendor.

**Humanoid versus special-purpose.** The argument for humanoids is that the world is built for human bodies, so one form could do many jobs, and that human video becomes more useful training data when the robot has the same shape. The argument against is that a wheeled base with one good arm does most warehouse and factory tasks at a fraction of the cost and failure rate, and that legs add cost, power draw and fall risk without adding value on flat floors. Which wins depends on whether generalist models make one body do many jobs well enough to beat the specialist on each. That is undetermined in 2026. `[CONTESTED]`

**Vendor timelines.** Robotics timelines from company leaders have been systematically optimistic for a decade — general home robots and mass humanoid production have been "one to two years away" in successive years. Production-capacity announcements (units per year a factory can build) are not deployment figures, and deployment figures are not autonomy figures. `[ESTIMATE]`: generalist robots doing paid work without routine human intervention, across many sites and tasks, remain years away. The reported range runs from "late this decade" in vendor statements to "well beyond" in independent assessments.

---

# §6 — Autonomous vehicles

Self-driving cars are the oldest applied AI programme with real physical stakes, and the clearest case of a demonstration that worked long before the product did. A car drove itself across difficult desert terrain in a government-funded race in 2005, and through a mock urban course in 2007. Companies then predicted driverless fleets around 2020. In 2026 one company runs a large paid driverless service, others run small ones, and the industry passed through high-profile failures on the way. The technology improved continuously. What took the time was proving safety, and step 39 shows why that proof is so expensive.

```mermaid
flowchart LR
    SENS["Sensors: cameras, lidar, radar"] --> PERC[Perception]
    MAP[Maps] --> PRED[Prediction of others]
    PERC --> PRED
    PRED --> PLAN[Planning]
    PLAN --> CTRL[Vehicle control]
    LOGS[Fleet logs] --> SIMW[Simulation and world model]
    SIMW -->|rare events| PLAN
    CTRL --> MILES[Driverless miles]
    MILES -->|"crash statistics (39)"| LIC[Permits to expand]
```

**The stack.** The classical design is modular. Perception finds every object around the car from camera, lidar (laser ranging) and radar data. Prediction forecasts what each object will do. Planning chooses a path. Control turns the path into steering and pedal commands. Each module is a learned model or a hand-built algorithm, tested separately. The end-to-end design learns one network from sensors to trajectory, imitating human driving. It is simpler and uses fleet data directly, but is harder to test component by component. In 2026 leading systems mix both: large learned components inside a structure that can still be checked. Simulation, now including learned world models (§4), supplies the rare events that real driving almost never produces.

## Step 39 — Proving a rare event is rarer: the arithmetic of safety

### Why

The licence office will let the robotaxi drive more widely once it is shown to be at least as safe as a human driver. But serious crashes are rare. Human driving in the United States produces about 1.3 deaths per hundred million miles, so a fleet must drive hundreds of millions of miles before the absence of fatal crashes means anything statistically. And it must drive billions to show that it is *better*, by a margin, with confidence. Less severe events are far more frequent — injuries about sixty times more, property-damage claims more still — so evidence about them arrives correspondingly sooner. That is why the published safety record of driverless fleets is built on injury and claims data, while fatality comparisons remain statistically thin.

### Operation

Model crashes of a given severity as a **Poisson process**: events occur independently at rate $\lambda$ per mile, so the count in $n$ miles has mean $\lambda n$ and

$$
P(k \text{ events in } n \text{ miles}) = \frac{(\lambda n)^{k}\, e^{-\lambda n}}{k!}
$$

**Zero events.** If $n$ miles pass with no event, the 95% upper confidence bound on $\lambda$ is $-\ln(0.05)/n \approx 3/n$ (the **rule of three**). To show $\lambda < \lambda_{\text{human}}$ needs

$$
n \ge \frac{3}{\lambda_{\text{human}}}
$$

**Some events.** With $k$ observed events against $E = \lambda_{\text{human}} n$ expected at the human rate, the exact 95% interval for the rate ratio $\lambda/\lambda_{\text{human}}$ is

$$
\left[\frac{\chi^{2}_{0.025}(2k)}{2E},\ \frac{\chi^{2}_{0.975}(2k+2)}{2E}\right]
$$

**Showing a margin.** To show a 20% improvement at about 95% confidence, the logarithm of the rate ratio must be resolved to within $\ln(1/0.8) = 0.223$. The standard error of a log count is about $1/\sqrt{k}$, so $1.96/\sqrt{k} \le 0.223$, which needs $k \approx 77$ observed events.

### Terms

- $\lambda$ — the event rate per mile for a given severity (fatal crash, injury crash, insurance claim)
- $\lambda_{\text{human}}$ — the **human benchmark**: the rate for human drivers on comparable roads
- **Poisson process** — the standard model of rare independent events in time or distance
- **rule of three** — the shortcut that zero events in $n$ trials bounds the rate below $3/n$ at 95% confidence
- $\chi^{2}_{q}(m)$ — the $q$-quantile of the chi-squared distribution with $m$ degrees of freedom; it gives exact Poisson confidence intervals
- **rate ratio** — the fleet's rate divided by the human benchmark; below 1 means safer
- **involvement versus fault** — whether a comparison counts every crash the vehicle was in, or only those it caused. Involvement-based comparisons are the conservative choice

### If removed

Without the arithmetic, a company with ten million clean miles can claim to be safer than humans, and a regulator has no principled way to answer. With it, ten million miles says almost nothing about fatalities: only 0.13 would be expected at the human rate. The arithmetic also explains the deployment pattern of the industry — staged permits, city by city, expanding as miles accumulate — and why serious incidents involving a small fleet can end a programme. With few miles, one event is a large fraction of all the evidence.

**Binding constraint:** regulation, through the burden of proof; operations (remote assistance, maintenance, depots) second. **Enabling factor:** an inspector that exists — public crash reporting and insurance claims against a well-measured human benchmark — plus staged permits that let miles accumulate.

### Example (real numbers)

The United States recorded 1.26 traffic fatalities per 100 million vehicle miles in 2023.

| Question | Calculation | Result |
|---|---|---|
| Miles with zero fatalities to show "no worse than human" at 95% | $3 / (1.26 \times 10^{-8})$ | **238 million** |
| Same question in a 2016 analysis, at that year's rate of 1.09 | $3 / (1.09 \times 10^{-8})$ | 275 million |
| Observed fatal events needed to show 20% better | $(1.96/0.223)^{2}$ | about 77 |
| Miles needed for that, if the fleet really is 20% better | $77 / (0.8 \times 1.26 \times 10^{-8})$ | **about 7.7 billion** |
| Expected fatalities at the human rate in 300 million miles | $300 \times 10^{6} \times 1.26 \times 10^{-8}$ | 3.8 — too few for a confident comparison |

Insurance claims arrive far sooner. In an insurer's study of 25.3 million driverless miles, the fleet had 2 bodily-injury claims against about 26 expected for human drivers on the same roads, and 9 property-damage claims against about 78 expected:

| Claim type | Observed $k$ | Expected at human rate $E$ | 95% interval for rate ratio | Reduction |
|---|---|---|---|---|
| Bodily injury | 2 | 26 | $[0.242/26,\ 7.225/26] = [0.009,\ 0.278]$ | 72–99% |
| Property damage | 9 | 78 | $[4.115/78,\ 17.085/78] = [0.053,\ 0.219]$ | 78–95% |

Even with only 2 events, the interval excludes "as safe as humans" by a wide margin, because 26 were expected. This is the evidence base on which driverless service expanded. The fatality comparison is the one that still needs more miles.

### Where deployment stands, November 2026

- **Waymo** (Alphabet) passed 500,000 paid driverless rides per week in April 2026. It reported more than 300 million fully autonomous miles and service in 15 US cities on Alphabet's 28 October earnings call, which gave no new weekly ride figure against the company's stated target of one million per week by year-end. Its own safety analyses, using a peer-reviewed methodology against human benchmarks on the same roads, report large reductions in injury crashes. The company published them itself, and they are the most detailed public safety record in the industry.
- **Tesla** began offering rides without a safety monitor in the car in 2026 and reached eight cities by 9 November 2026, with small published fleet counts and a camera-only, end-to-end approach.
- **China** runs large driverless services (Baidu's Apollo Go reported about 20 million cumulative rides by early 2026), under a different regulatory regime.
- **The failures** shaped the field as much as the successes. A test vehicle killed a pedestrian in 2018. In 2023 a regulator suspended a major operator's permits after a crash in which its vehicle dragged an injured pedestrian, and the operator later shut down. In each case a small fleet with few miles had nothing in its record to offset one serious event.

**What this teaches about safety-critical deployment.** The demonstration-to-deployment gap is not mainly a gap in capability. It is a gap in evidence and operations. The system must be shown safe on the rare events that dominate harm, those events are by definition rare in any dataset, and the regulator's licence is granted on statistical evidence that accumulates only with exposure. Simulation and world models shorten the engineering cycle but do not substitute for road miles in the licence office. Every domain where errors kill or maim — medicine, aviation, industrial robots near people — faces the same arithmetic.

---

# §7 — AI for science

In science the model is an instrument inside a larger apparatus: data from experiments, a model that predicts or proposes, and an inspector that is usually another experiment. The systems with the largest scientific effect share three things. They had a large, clean archive collected by others over decades. They had a blind test against ground truth that the field already trusted. And their output feeds a workflow that already existed, so scientists could use it the day it was released. Two mechanisms are opened as steps: protein structure prediction (step 40) and learned weather forecasting (step 41). The rest of the area is mapped in prose.

## Step 40 — Protein structure prediction: why it is not a language model problem

### Why

A protein is a chain of amino acids — a string over an alphabet of 20 letters — that folds into a three-dimensional shape, and the shape determines what it does. Predicting the shape from the string looks like a sequence problem, and sequence models do help. But the workshop here has three things a language workshop lacks.

- **The answer is geometry, scored as geometry.** The answer is a set of atom coordinates, and it is right or wrong regardless of how the molecule is rotated or moved in space. The objective must therefore score geometry in a way that ignores rotation and translation, which next-token prediction does not do.
- **The data is small.** Experimentally solved structures number in the low hundreds of thousands, gathered over half a century at months of laboratory work each — not trillions of tokens.
- **The inspector is slow and trusted.** Correctness is judged against structures solved by experiment, including in a blind biennial competition whose answers are unpublished when predictions are made.

The decisive extra data source is evolution. Related proteins in other species differ in their sequences, and pairs of positions that mutate together are usually in contact in the fold. A **multiple sequence alignment** of those relatives is the strongest single clue to the shape.

### Operation

The 2021 system (AlphaFold 2), in four stages:

1. **Inputs:** the sequence, a multiple sequence alignment (MSA) of related sequences, and optionally template structures of related proteins.
2. **Trunk:** 48 blocks that update two representations — an MSA representation (rows are sequences, columns are positions) and a **pair representation** (one vector for every pair of positions, $L \times L \times c$). Attention runs along rows and columns of the MSA. **Triangle updates** enforce geometric consistency in the pair representation: if $i$ is near $j$ and $j$ is near $k$, that constrains $i$ to $k$.
3. **Structure module:** turns the representations into a rotation and position for every residue, with attention that is invariant to rotating the whole molecule.
4. **Loss:** the **frame-aligned point error (FAPE)** — distances between predicted and true atom positions, measured in each residue's local frame, so a rigid rotation of the whole prediction costs nothing. Predictions are recycled through the network several times, and an auxiliary masked-MSA loss asks the model to fill in hidden alignment entries.

The 2024 system (AlphaFold 3) keeps a slimmer trunk and replaces the structure module with a **diffusion module** that generates all atom coordinates by denoising (Parts 1–3), for complexes of proteins, deoxyribonucleic acid (DNA), ribonucleic acid (RNA), small molecules and ions.

### Terms

- **amino acid** — one of 20 building blocks of proteins; a **residue** is one amino acid in a chain
- $L$ — the protein's length in residues
- **multiple sequence alignment (MSA)** — related sequences from other organisms, lined up position by position
- **co-evolution** — positions that mutate together across species, a sign of physical contact
- **pair representation** — the $L \times L$ grid of learned vectors describing every pair of residues
- **triangle update** — an update of pair $(i, j)$ using pairs $(i, k)$ and $(j, k)$ for all $k$; a geometry-motivated variant of attention
- **frame-aligned point error (FAPE)** — the structure loss, invariant to rotating and translating the prediction
- **Protein Data Bank (PDB)** — the public archive of experimentally determined structures
- **Critical Assessment of protein Structure Prediction (CASP)** — the blind competition, run every two years since 1994
- **ångström (Å)** — $10^{-10}$ metres; a carbon atom is about 1.4 Å across
- **protein language model** — a transformer trained with masked-token prediction on hundreds of millions of protein sequences, without structures. Its internal states carry structural information, which a structure head can read out

### If removed

Without the MSA, single-sequence structure prediction was far less accurate for most proteins before 2021. Without a rotation-invariant loss, the network wastes capacity learning that rotated structures are the same, and its gradients penalise correct shapes in the wrong orientation. Without the PDB and the blind competition, there would be neither training data nor a trusted inspector, and the 2020 result could not have been believed by the field so quickly.

**What protein structure prediction shares with language models:** attention and transformer-style blocks, large-scale training, a masked-token auxiliary objective, and (in protein language models) self-supervised training on huge unlabelled sequence collections.

**What it does not share:**

- **Objective.** A geometric loss, or a diffusion loss over atom coordinates, rather than next-token prediction.
- **Data regime.** About two hundred thousand experimental structures, supplemented by evolutionary alignments and by the model's own confident predictions, rather than trillions of tokens.
- **Verification.** Ground truth by experiment, in a blind test run by the field. A language model's output rarely has an experimental inspector.

**The contested boundary.** `[CONTESTED]` A model built on a protein language model, reading a single sequence without an alignment, matched the 2021 system's accuracy on sequences the language model understands well (low perplexity), at a fraction of the inference cost. Later versions are reported to improve on complexes. So structure prediction is not a *natural*-language problem. Whether it is a sequence-language-model problem with a geometric head, or fundamentally a geometric-inference problem in which language models are one input, is argued both ways, and the strongest systems in 2026 combine both.

### Example (real numbers)

| Quantity | Value |
|---|---|
| Unique proteins with experimentally determined structures, 2021 | about 100,000 |
| Known protein sequences | billions |
| CASP14 (2020), median backbone error of the winning system | 0.96 Å |
| CASP14 all-atom error: winning system vs best alternative | 1.5 Å vs 3.5 Å |
| Pair representation size for a 400-residue protein, $c = 128$ | $400 \times 400 \times 128 = 20.5$ million numbers |
| Text tokens in one frontier-class language model's pretraining | about 15 trillion |

The winner's backbone error was smaller than the width of one carbon atom, on proteins whose structures were unpublished when the predictions were made. That combination — an archive collected by others for fifty years and a blind test already trusted — is why the result transferred to working biologists within months, and why its developers shared the 2024 Nobel Prize in Chemistry.

**After structure.** Structure is not function, binding, or a drug. In 2026 the frontier is predicting how strongly a candidate molecule binds its target, and designing molecules. One drug-design spin-out reported in February 2026 a system more than twice as accurate as the 2024 model on its hardest protein–small-molecule test set, a vendor benchmark not yet independently replicated. Clinical trials of drugs designed this way had been promised for 2025 and then for the end of 2026, and as of the latest reports no candidate had been publicly named. The inspector for a drug is a clinical trial, which takes years and is regulated. That is where this area's binding constraint moves once structure is solved.

---

## Step 41 — Learned weather forecasting: rolling the atmosphere forward

### Why

A weather forecast is a world model in the strict sense of step 35 — the apprentice's rehearsal of what the yard will do next — for one very large world, with a pile of past skies to learn from. Given the atmosphere's state now, predict it six or twelve hours later, then feed the prediction back in and repeat for fifteen days. Physics-based forecasting does this by solving the equations of fluid dynamics on a supercomputer for hours. A learned forecaster does it by training a network on decades of past atmospheric states, so that each step is one network call. It runs in minutes on a single accelerator. What made it possible is the archive: a **reanalysis** that reconstructs the whole atmosphere every hour since 1940 by combining historical observations with a physics model. Weather is the rare domain where a near-complete, consistent record of the system's past states exists.

### Operation

$$
X_{t+\Delta} = f_\theta(X_t,\ X_{t-\Delta}), \qquad \text{rolled out } T/\Delta \text{ times}
$$

trained to minimise error against reanalysis at each step, and fine-tuned over multi-step rollouts so that errors do not compound. **Ensemble** forecasters generate many possible futures, either by a diffusion model that samples $X_{t+\Delta}$ conditioned on the past (Parts 1–3 again) or by training with a probabilistic score. Forecasts are started from the latest **analysis**: the best estimate of the current state, produced by a physics-based data assimilation system.

### Terms

- $X_t$ — the atmosphere's state at time $t$: temperature, wind, humidity, pressure and more, at every point of a global grid and many heights
- $\Delta$ — the time step: 6 or 12 hours
- **reanalysis** — a consistent reconstruction of past weather, made by running a fixed physics model with historical observations; the training data
- **analysis** and **data assimilation** — combining today's observations with a short physics forecast to estimate the current state; the starting point of every forecast
- **numerical weather prediction (NWP)** — forecasting by solving the physical equations numerically
- **ensemble** — a set of forecasts from slightly different starts or random draws, giving probabilities
- **0.25° grid** — points spaced a quarter-degree of latitude and longitude apart, about 28 km at the equator

### If removed

Without the reanalysis there is nothing to train on: observations alone are patchy in space and time. Without physics-based data assimilation there is no starting state, so learned forecasters still depend on the physics system they are said to replace. Without multi-step fine-tuning, one-step errors compound over a 15-day rollout, as in step 36.

**Binding constraint:** data — the reanalysis is finite and inherits the physics model's biases (peak tropical-cyclone intensity is a known weakness) — and the dependence on physics-based analyses. **Enabling factor:** a reanalysis spanning decades, a public verification protocol used by forecasting centres, and an operational centre willing to adopt the result.

### Example (real numbers)

A 0.25° global grid has $721 \times 1{,}440 = 1{,}038{,}240$ points. A learned ensemble forecaster published in 2024 predicts more than 80 surface and atmospheric variables per point at 12-hour steps, so one state is about 87 million numbers and a 15-day forecast is 30 rollout steps. It produces one 15-day forecast in about 8 minutes on a single accelerator chip, where the physics ensemble takes hours on a supercomputer. It was more accurate than the leading physics ensemble on 97.2% of 1,320 evaluated targets, and on 99.8% at lead times beyond 36 hours. The European forecasting centre has run its own learned model operationally since February 2025, added a learned ensemble in July 2025, and in May 2026 upgraded its physics model and its learned model on the same day. That decision says the learned models complement, rather than replace, the physics system that supplies their training data and starting states.

---

### The rest of AI for science

**Generative models for molecules, crystals and materials.** Diffusion and flow models (Parts 1–4) now generate atom arrangements: protein backbones for designed binders and enzymes, small molecules, and crystal structures for materials. The bottleneck is the inspector. Computed stability (by density functional theory, a quantum-mechanical approximation) is cheap. Synthesis and measurement are slow. A 2023 materials-discovery effort reported 2.2 million new crystal structures, about 380,000 of them computed to be stable. A 2024 analysis by two materials chemists examined a random sample and found scant evidence of compounds that were simultaneously novel, credible and useful. `[CONTESTED]` The dispute is the area's binding constraint in miniature: generating candidates is no longer the hard part; verifying them is.

**Plasma control.** A reinforcement-learning controller, trained entirely in a physics simulator (step 37's recipe), learned to command all 19 magnetic coils of a research fusion reactor at once and shape its plasma into configurations physicists asked for. It replaced a set of separately engineered controllers. The enabling factor was a simulator validated over twenty years. The constraint is that experiments last seconds and simulators are imperfect. A 2025 partnership applies the approach to a commercial fusion design.

**Formal mathematics — the boundary case.** Mathematics is the domain with a perfect inspector: a proof checker such as Lean accepts or rejects a formal proof with no ambiguity. That makes it the purest case of M6's lesson that verifiers bind. Systems that write formal proofs reached silver-medal level at the International Mathematical Olympiad in 2024 and gold in 2025. In 2026, several systems were reported to reach full scores, including one producing machine-checked proofs. But these are language-model stacks — a language model proposing proof steps, a search procedure, and the checker — so formal mathematics belongs in this chapter only as the boundary case. What made it work is the inspector, not a non-language architecture.

**Robotic laboratories.** "Self-driving labs" combine a model that proposes experiments, robots that run them, and analysis that feeds results back. A 2023 autonomous materials laboratory reported synthesising 41 of 58 targeted compounds in 17 days. Critics argued that many products were misidentified or not new. `[CONTESTED]` The lesson repeats: automating the proposal and the pipetting is easier than automating trustworthy characterisation.

**The structural point.** None of these systems is a single model. Each is a stack in the sense of the system section. An archive or simulator, a representation suited to the physics, a backbone, an objective that respects the domain's symmetries, a sampler or optimiser, and an inspector the field already trusts. The model is usually the most visible part and rarely the binding one.

---

# §8 — What made each work

Across the chapter, the areas that work had one of five things unusually good: a data source, a cheap verifier, a simulator, a benchmark with ground truth, or a regulatory opening. The table below isolates it for each area, names what runs out first, and is the input to M14's search for white space.

| Area | What made it work (enabling factor) | Binding constraint now | Limited mainly by |
|---|---|---|---|
| Image generation | billions of captioned web images; latent compression | cost per sample; legal status of training data and likenesses `[CONTESTED]` | compute and regulation |
| Video generation | web video; space-time compression; flow matching | attention cost over 10⁵ tokens per clip | **compute** |
| Vision-language models | web image–caption pairs; strong language models to reuse | image-token cost; fine detail below patch size | compute |
| Speech recognition and synthesis | abundant transcribed audio; cheap automatic inspector (word error rate) | conversational latency; low-resource languages | compute (latency); data for rare languages |
| World models | internet video for appearance | action-labelled data; no agreed inspector | data and evaluation |
| Robotics | teleoperation rigs; simulation for locomotion; web-trained vision-language models | robot experience covering its own mistakes | **data** |
| Autonomous vehicles | fleet data; simulation; an existing human benchmark | proof of safety on rare events; staged permits | **regulation** |
| Protein structure | a 50-year public archive; a trusted blind competition | binding, function, clinical validation | data (experimental), then regulation (trials) |
| Weather | an 85-year reanalysis; an operational centre willing to adopt | dependence on physics-based analyses; reanalysis biases | data |
| Materials and molecules | computed-property databases | experimental verification of candidates | data (synthesis and measurement) |
| Plasma control | a validated physics simulator | simulator fidelity; seconds-long experiments | data (experimental time) |
| Formal mathematics | a perfect, instant verifier (proof checker) | formalising problems and libraries | compute (search) |

**The largest measured real-world impact.** Ranking by measured effect (deployment counts, users, decisions changed), not by announcement:

1. **Recommendation, advertising ranking, search ranking and fraud detection.** These are, by usage and revenue dependence, the most consequential deployed non-language systems. They are learned models that rank or score items for billions of users. They are outside this chapter's seven areas because they are mostly classical machine learning at extreme scale. They worked because every user action is a free, immediate label — a click, a purchase, a chargeback — so the inspector is built into the product.
2. **Speech recognition**, in phones, cars, captions and call centres for a decade, because of abundant labelled audio and a cheap metric.
3. **Warehouse robots**, about a million in one company's fleet by mid-2025, because the task, environment and failure modes were narrowed until reliability was achievable.
4. **Protein structure prediction**, used across structural biology, because of the archive and the blind test.
5. **Learned weather forecasting**, operational at a leading forecasting centre, because of the reanalysis and a public verification protocol.
6. **Driverless ride-hailing**, about half a million paid rides a week from one operator, because staged permits let safety evidence accumulate from injury-level statistics.
7. **Generative media**, used at enormous volume, though its measured economic effect is less established than its usage.

**Compute-limited, data-limited, regulation-limited.** The table's last column answers objective 8.

- **Compute-limited:** video generation (attention cost over hundreds of thousands of tokens), full-duplex speech at scale, and search-heavy formal mathematics. More hardware or cheaper per-call cost moves them directly.
- **Data-limited:** robotics (experience on the robot's own states), world models (action-labelled video), materials and biology (experimental verification), and weather (a finite reanalysis). More compute does not create the missing data, and the attackable lever is usually a cheaper way to collect or verify it.
- **Regulation-limited:** autonomous vehicles (proof of safety), drug discovery (clinical trials), and generative media's use of training data and likenesses. Here the lever is evidence, and evidence accumulates with exposure, as step 39 showed.

The transferable lesson: before asking whether a model can do a task, ask which of the five enabling factors exists for it and which component runs out first. M14 runs that filter over sectors.

---

## Common misconceptions

- **"Flow matching replaced diffusion."** Gaussian flow matching and diffusion are one model family. They differ in schedule, loss weighting and what the network outputs, and the standard deterministic samplers coincide (step 22). Production adopted the straight-path form for its simplicity, its exact terminal noise and a better-tuned weighting. Most of the speed came from distillation.
- **"Flow-matching paths are straight, so one step suffices."** A single picture and its noise lie on a straight line; the learned average flow bends. One Euler step from pure noise returns the blurred average of the data (step 21).
- **"A diffusion network predicts the clean picture hidden in the noise."** It predicts the average noise over every way the noisy input could have arisen — a scaled score that points toward the data. At heavy noise that prediction is a hedge between plausible pictures (step 12). The exact optimum for a finite dataset can only reproduce training examples; generalisation comes from the network not representing it exactly.
- **"Classifier-free guidance is a free quality boost."** It doubles network calls per step and, at high scale, pushes predictions outside the range of real data, causing over-saturation and loss of diversity (step 18).
- **"Image generation is diffusion."** Leading closed image systems have used autoregressive generation over image tokens, often with a diffusion decoder. The architectures of several frontier systems are undisclosed (step 26).
- **"A picture costs about as much as a sentence."** A 1000×1000 picture is about 1,300 tokens. Fifty screenshots in an agent session cost more than a fifty-page document, in money and in cache memory (step 31).
- **"A VLM sees the image."** It sees patches at a provider-capped resolution. Detail smaller than a patch, such as small text or thin lines, is read poorly or not at all (steps 28, 31).
- **"Video generators are world models."** Without an action input a model cannot answer "what happens if I do this?", and fails the first test of step 35 by construction. Plausible footage is not counterfactual prediction.
- **"Robotics will follow language models once the models are big enough."** The bottleneck is data, specifically data on the states a robot's own errors produce. Bigger models trained on demonstrations alone still compound their errors (step 36).
- **"A few million clean miles show a self-driving car is safe."** Ten million miles is expected to contain 0.13 fatal crashes at the human rate. Showing parity needs about 238 million fatality-free miles, and showing a 20% improvement needs billions. Injury and claims data carry the evidence sooner (step 39).
- **"Learned weather models replaced physics."** They are trained on a physics-based reanalysis and started from physics-based analyses. The leading centre runs both and upgrades both (step 41).
- **"Structure prediction solved drug discovery."** Structure is not binding strength, function or safety. The inspector for a drug is a clinical trial, and AI-designed drugs from the structure-prediction lineage had not been publicly named as clinical candidates as of the latest reports (step 40).
- **"Generating millions of candidate materials is discovering them."** Candidates must be shown novel, synthesisable and useful. Verification, not generation, is the binding constraint (§7).

---

## Summary

1. Generating realistic data cannot be trained as "output the right answer": averaging losses return the data's mean, a blur. Diffusion avoids this by learning to reverse a gradual, known corruption.
2. The forward process adds Gaussian noise in small steps with a schedule $\beta_t$. Because Gaussian noise composes, any level is reachable in one jump: $x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\varepsilon$.
3. Maximising a lower bound on the likelihood splits into one KL divergence per level. Each compares two Gaussians, so each reduces to a squared distance between means.
4. Parameterising the mean by predicted noise turns each term into a weighted squared error on the noise. Dropping the weights ($L_{\text{simple}}$) trades a little likelihood for much better pictures.
5. The optimal noise prediction is the conditional mean of the noise, equal to minus a scaled score. A trained denoiser therefore learns, at every noise level, an arrow toward the data. For a finite dataset that arrow is a softmax-weighted blend of training examples.
6. Sampling follows the arrows from pure noise. Ancestral sampling re-adds randomness and needs about $T$ calls. Deterministic sampling (DDIM) can skip levels and needs tens.
7. Conditioning feeds a text encoder's vectors into the network. Classifier-free guidance extrapolates from the unconditional toward the conditional prediction, doubling calls per step and risking over-saturation.
8. Latent diffusion runs the process on an autoencoder's compressed representation, typically 12–48 times fewer numbers.
9. Flow matching trains a velocity along straight noise-to-data paths. It is the same family as Gaussian diffusion: one DDIM step equals one Euler step after rescaling, and the losses differ by the weight $1/(1-\tau)^2$ and the practice distribution.
10. Production adopted flow matching for simplicity, exact terminal noise and tuned weighting. Distillation to 1–4 steps is what made generation cheap.
11. Video generation needs joint generation over space and time to stay consistent. Its token counts (about 10⁵ per short clip) make attention dominate the cost, hundreds of times an image's.
12. A sample's cost is NFE × FLOPs per call. Each call is compute-bound like prefill, which is why prices follow token counts and step counts.
13. Vision-language models cut pictures into patch tokens, give them meaning with a contrastively trained encoder, and project them into a language model's input. Each picture costs about $W \cdot H/750$ tokens.
14. Speech reached production early because of abundant labelled audio and a cheap inspector. Full-duplex models cut response latency from around a second or more to about 200 ms by removing the cascade.
15. A world model predicts consequences of actions. A claim to have one should be tested for action-conditioning, persistent state, counterfactual correctness and usefulness.
16. Robotics is data-limited in a specific way. Imitation compounds errors unless the data covers the robot's own mistakes, and robot data costs real robot and operator hours. Action chunking, simulation and web-trained vision-language models are the three levers.
17. Autonomous-vehicle deployment is limited by the statistics of rare events. Parity on fatalities needs about 238 million fatality-free miles, so evidence comes first from injury and claims rates.
18. Protein structure prediction shares attention and scale with language models, but differs in objective (geometric or diffusion over atoms), data regime (about a hundred thousand structures plus evolution) and verification (blind experimental tests).
19. Learned weather models forecast at a fraction of the compute by rolling a learned world model forward, but depend on physics-based reanalysis and analyses.
20. Each area that works had an unusual enabling factor — a data source, a cheap verifier, a simulator, a ground-truth benchmark or a regulatory opening. Each is limited first by compute, data or regulation, and that classification is the input to M14.

---

## Reading

1. Ruiqi Gao, Emiel Hoogeboom, Jonathan Heek, Valentin De Bortoli, Kevin Murphy, Tim Salimans. *Diffusion Meets Flow Matching: Two Sides of the Same Coin.* December 2024 (International Conference on Learning Representations (ICLR) 2025 blog track). https://diffusionflow.github.io
    The equivalence of step 22 in full, with the schedule and weighting reparameterisations. About 40 minutes. Needed before the exercises.
2. Jonathan Ho, Ajay Jain, Pieter Abbeel. *Denoising Diffusion Probabilistic Models.* June 2020. https://huggingface.co/papers/2006.11239
    Section 3 and Appendix A (the bound and its decomposition); Table 2 (parameterisation and weighting ablations). About 60 minutes. Needed before exercise 1.
3. Robin Rombach, Andreas Blattmann, Dominik Lorenz, Patrick Esser, Björn Ommer. *High-Resolution Image Synthesis with Latent Diffusion Models.* December 2021. https://arxiv.org/abs/2112.10752
    Sections 3–4: the autoencoder's losses and cross-attention conditioning. About 45 minutes. Not needed before the exercises.
4. Yaron Lipman, Ricky T. Q. Chen, Heli Ben-Hamu, Maximilian Nickel, Matt Le. *Flow Matching for Generative Modeling.* October 2022. https://arxiv.org/abs/2210.02747
    Sections 3–4: why the per-example (conditional) loss has the same gradient as the intractable marginal one; the straight-path choice. About 60 minutes. Not needed before the exercises.
5. Patrick Esser and others. *Scaling Rectified Flow Transformers for High-Resolution Image Synthesis.* March 2024. https://arxiv.org/abs/2403.03206
    Section 3's comparison of formulations and timestep samplers; the joint-attention architecture. About 45 minutes. Not needed before the exercises.
6. Alec Radford and others. *Learning Transferable Visual Models From Natural Language Supervision.* February 2021. https://arxiv.org/abs/2103.00020
    Section 2: the contrastive objective, batch size and efficiency comparison against caption prediction. About 40 minutes. Not needed before the exercises.
7. John Jumper and others. *Highly accurate protein structure prediction with AlphaFold.* Nature, July 2021. https://www.nature.com/articles/s41586-021-03819-2
    The network figure and the "AlphaFold network" section; the loss and recycling. About 60 minutes. Not needed before the exercises.
8. Josh Abramson and others. *Accurate structure prediction of biomolecular interactions with AlphaFold 3.* Nature, May 2024. https://www.nature.com/articles/s41586-024-07487-w
    The architecture section: how the diffusion module replaced the structure module. About 30 minutes. Not needed before the exercises.
9. Nidhi Kalra, Susan M. Paddock. *Driving to Safety: How Many Miles of Driving Would It Take to Demonstrate Autonomous Vehicle Reliability?* RAND, April 2016. https://www.rand.org/pubs/research_reports/RR1478.html
    The two calculations behind step 39 and their sensitivity to assumptions. About 30 minutes. Needed before exercise 3.
10. Physical Intelligence. *π0.7: a Steerable Model with Emergent Capabilities.* April 2026. https://pi.website/pi07
    A current robotics foundation-model report: how prompts carry strategy and subgoals, and which claims are demonstrations rather than measurements. About 20 minutes. Not needed before the exercises.
11. Ilan Price and others. *Probabilistic weather forecasting with machine learning.* Nature, December 2024. https://doi.org/10.1038/s41586-024-08252-9
    A diffusion-based ensemble forecaster: training on reanalysis, evaluation protocol, where it beats the physics ensemble. About 45 minutes. Not needed before the exercises.
12. Waymo. *The Waymo World Model: A New Frontier for Autonomous Driving Simulation.* February 2026. https://waymo.com/blog/2026/02/the-waymo-world-model-a-new-frontier-for-autonomous-driving-simulation
    A world-model product claim to evaluate against step 35's four tests. About 15 minutes. Needed before exercise 2.

---

## Objectives coverage

| Objective | Steps that discharge it |
|---|---|
| 1. Derive the denoising-diffusion training objective and explain why it reduces to noise prediction | 2–5 (forward process), 6–11 (bound to $L_{\text{simple}}$), 12 (why noise) |
| 2. Explain flow matching and why it largely displaced diffusion sampling in production | 16, 20–23 |
| 3. Explain how vision-language models fuse images into the token stream and what that costs | 28–31, documents and screens |
| 4. Explain why protein structure prediction is not a language model problem | 40 (with 29 for the shared machinery) |
| 5. Evaluate a "world model" claim against a definition committed to first | 35 and the products that follow it |
| 6. Explain robotics' data problem and what VLAs and simulation do about it | §5 data table, 36–38, deployment |
| 7. Name the non-language systems with the largest measured impact and what made each work | §8 impact list and table; 32, 39, 40, 41 |
| 8. Identify which areas are compute-, data- and regulation-limited | the binding-constraint flags on steps 27–41; §8 table and classification |

---

## Sources and numbers

**§1 — diffusion and generative media**

- Ho, Jain & Abbeel, *Denoising Diffusion Probabilistic Models*, NeurIPS 2020, and its supplement (https://papers.nips.cc/paper_files/paper/2020/file/4c5bcfec8584af0d967f1ab10179ca4b-Supplemental.pdf):
  - linear schedule $10^{-4}$ to $0.02$ at $T = 1000$; FID 13.51 / ≤3.70 bits per dimension (bound, fixed variance) versus FID 3.17 / ≤3.75 ($L_{\text{simple}}$), on 32×32 CIFAR-10;
  - 35.7M parameters; 800,000 steps at batch 128 in 10.6 hours on a TPU v3-8; learning rate $2 \times 10^{-4}$ ($2 \times 10^{-5}$ at 256×256); EMA 0.9999; dropout 0.1.
  - Schedule values ($\bar\alpha$ at 250/500/750/1000) computed from these definitions in this chapter.
- Nichol & Dhariwal, *Improved Denoising Diffusion Probabilistic Models*, 2021 — cosine schedule ($s = 0.008$, $\beta \le 0.999$).
- Lin, Liu, Li & Yang, *Common Diffusion Noise Schedules and Sample Steps Are Flawed*, Winter Conference on Applications of Computer Vision (WACV) 2024 (https://huggingface.co/papers/2305.08891) — non-zero terminal SNR of a widely used schedule. The $\sqrt{\bar\alpha_T} = 0.068$ is computed here from that schedule's $\beta$ range ($0.00085$–$0.012$, scaled-linear).
- Song, Meng & Ermon, *Denoising Diffusion Implicit Models*, 2021 — the deterministic sampler, and the 50–100-step comparison with 1000-step ancestral sampling.
- Ho & Salimans, *Classifier-Free Diffusion Guidance*, 2022 — label dropout 0.1–0.2. Guidance scales of 3–8 are common practice, not a single source's figure.
- Rombach et al., *High-Resolution Image Synthesis with Latent Diffusion Models*, Conference on Computer Vision and Pattern Recognition (CVPR) 2022 — the 512×512×3 → 64×64×4 compression of the model family; about 860M U-Net parameters for Stable Diffusion 1.x (model card); latent scale 0.18215.
- Gao et al., *Diffusion Meets Flow Matching*, 2024 — the equivalence and the "straightness" correction.
- Lipman et al., *Flow Matching for Generative Modeling*, 2022; Liu, Gong & Liu, *Flow Straight and Fast*, 2022.
- Esser et al., *Scaling Rectified Flow Transformers*, 2024 — rectified flow with logit-normal timestep sampling best among the formulations compared; models up to 8B parameters.
- Peebles & Xie, *Scalable Diffusion Models with Transformers*, 2023 — diffusion transformers and adaptive layer norm.
- 12B rectified-flow model with a 1–4-step distilled variant: Black Forest Labs' FLUX.1 releases, 2024 (vendor).
- Saharia et al. (*Imagen*), 2022 — enlarging the text encoder helped prompt-following more than enlarging the image network.
- Distillation: Salimans & Ho, *Progressive Distillation*, 2022; Song et al., *Consistency Models*, 2023; Sauer et al., *Adversarial Diffusion Distillation*, 2023.
- Polyak et al., *Movie Gen*, 2024 (https://arxiv.org/abs/2410.13720) — 30B flow-matching video model; maximum context 73,000 video tokens for 16 s at 16 fps. Video token counts for the 5-second 720p example are computed here under stated compression assumptions ($f_t = 4$, $f_s = 8$, $P = 2$); the 14B video transformer's width and depth ($D = 5{,}120$, $L = 40$) follow a published open model family and are used for illustration.
- OpenAI, *Addendum to GPT-4o System Card: native image generation*, 25 March 2025 (https://openai.com/index/gpt-4o-image-generation-system-card-addendum/) — "an autoregressive model". The April 2026 successor's architecture is undisclosed.
- Cost-per-sample figures (seconds per image, H100-hours per clip, dollars per second) are this chapter's `[ESTIMATE]`s from the stated formula, at 40–60% utilisation and \$2–3 per H100-hour. H100 figures: 989 TFLOP/s dense bf16, 3.35 TB/s (NVIDIA datasheet; refreshed from M5).
- Media prices read 11 September 2026 from provider pricing pages via an aggregator (https://benchlm.ai/md/media-pricing.md): Veo 3.1 \$0.40/s; Veo 3.1 Lite \$0.05/s at 720p; image models \$0.045–0.24 per image. Sora 2 API sunset 24 September 2026 (OpenAI deprecation notice, via the same aggregator and others). Prices change and exclude discounts.

**§2 — vision-language**

- Radford et al., *CLIP*, 2021 (https://arxiv.org/abs/2103.00020) — 400M pairs, batch 32,768, learned temperature (initial 0.07).
- Zhai et al., *Sigmoid Loss for Language Image Pre-Training (SigLIP)*, 2023.
- Image token formula $W \cdot H/750$; 1000×1000 ≈ 1,334 tokens ≈ \$0.004 at \$3 per million; standard tier 1,568 px / 1,568 tokens; high-resolution tier 2,576 px / 4,784 tokens; 28-pixel token grid — Claude platform documentation, *Vision*, read November 2026 (https://platform.claude.com/docs/en/build-with-claude/vision). The screenshot resizing values are this chapter's computation under that documented rule and may differ by a few tokens from the provider's implementation.
- Patch sizes (224/14, 336/14): standard vision-transformer configurations.
- Cache bytes per token for a 70B grouped-query model: M5's derivation.

**§3 — speech**

- Radford et al., *Robust Speech Recognition via Large-Scale Weak Supervision (Whisper)*, 2022 — 680,000 hours; 30-s 80-band log-mel inputs.
- Défossez et al., *Moshi*, 2024 (https://arxiv.org/html/2410.00037v1) — Mimi codec 12.5 Hz, 8 codebooks of 2,048, 1.1 kbps; theoretical latency 160 ms, about 200 ms in practice; human turn gap about 230 ms across 10 languages (citing Stivers et al., 2009).
- Cascade latency ranges are `[ESTIMATE]`s from typical component latencies.
- 2026 full-duplex products and open models (July–August 2026): vendor announcements as reported in the trade press.

**§4 — world models**

- Google DeepMind, *Genie 3* (5 August 2025: 720p, 24 fps, a few minutes of consistency) and *Genie 4* (27 October 2026; https://blog.google/innovation-and-ai/models-and-research/google-deepmind/introducing-genie-4/). No published resolution, frame rate or session length for Genie 4.
- Waymo, *The Waymo World Model*, February 2026 — built on Genie 3; camera and lidar output; counterfactual simulation. No benchmark results or independent evaluation published with the announcement.
- Learned-model planners and in-model training: Schrittwieser et al., *MuZero*, 2020; Hafner et al., *Dreamer* line, 2019–2025.
- Self-supervised video prediction with brief action-conditioned post-training for robot planning: Meta, *V-JEPA 2*, 2025.
- OpenAI, *Video generation models as world simulators*, February 2024 — the marketing framing assessed.

**§5 — robotics**

- 15 trillion text tokens: Meta, *Llama 3* report, 2024.
- About 1 million trajectories from 22 robot types: Open X-Embodiment Collaboration, 2023.
- About 10,000 hours, and 50-step action chunks at up to 50 Hz with a 3B VLM: Black et al., *π0*, 2024.
- About 20,000 hours from 9 platforms: Robbyant, *LingBot-VLA*, January 2026 (https://alphaxiv.org/abs/2601.18692).
- More than 100,000 hours: *Xiaomi-Robotics-1*, 2026 (https://huggingface.co/papers/2607.15330).
- About 3,700 hours of first-person human video: *Ego4D*, 2022.
- π0.7 claims: Physical Intelligence, April 2026 (developer-reported).
- Error bounds: Ross, Gordon & Bagnell, *DAgger*, 2011. Action chunking: Zhao et al., 2023.
- Locomotion in minutes: Rudin et al., *Learning to Walk in Minutes Using Massively Parallel Deep RL*, 2021. Dexterous cube manipulation: OpenAI, 2019.
- One millionth warehouse robot: Amazon, 30 June 2025 (https://www.aboutamazon.com/news/operations/amazon-million-robots-ai-foundation-model).
- Home humanoid \$20,000 or \$499 a month, remote-operator "Expert Mode", 2026 delivery: 1X, October 2025, and press reports including observation of teleoperated demonstrations. Tote-moving counts and factory pilots are vendor-reported.

**§6 — autonomous vehicles**

- 1.26 fatalities per 100 million vehicle miles, 2023: National Highway Traffic Safety Administration (NHTSA), *Overview of Motor Vehicle Traffic Crashes in 2023* (DOT HS 813 705).
- 275 million miles at 1.09 per 100 million: Kalra & Paddock, RAND, 2016.
- The 7.7-billion-mile figure is this chapter's normal-approximation `[ESTIMATE]`. RAND's more conservative calculation with a power requirement gives larger figures, into the billions.
- Insurance claims, 25.3 million miles (2 bodily-injury vs about 26 expected; 9 property-damage vs about 78): Swiss Re and Waymo study, 2024, as reported. The baselines are model-based expectations, so the confidence intervals here treat them as known.
- Waymo 500,000+ weekly rides: Sundar Pichai, Alphabet Q1 2026 call, 29 April 2026. 300M+ miles and 15 cities: Alphabet Q3 2026 call, 28 October 2026 (https://s206.q4cdn.com/479360582/files/doc_events/2026/Oct/28/2026_Q3_Earnings_Transcript.pdf). One-million target: Waymo co-chief executive, February 2026.
- Tesla, eight cities by 9 November 2026: trade press (Electrek, TechCrunch).
- Apollo Go cumulative rides: Baidu, as reported, early 2026.
- 2018 pedestrian fatality (Uber test vehicle) and 2023 permit suspension (Cruise, California Department of Motor Vehicles): public record.

**§7 — science**

- Jumper et al., *AlphaFold*, Nature 2021 — about 100,000 unique proteins solved; CASP14 median backbone 0.96 Å; all-atom 1.5 Å vs 3.5 Å.
- Abramson et al., *AlphaFold 3*, Nature 2024 — diffusion module.
- Lin et al., *ESMFold*, 2022 (https://www.biorxiv.org/content/10.1101/2022.07.20.500902v1) — single-sequence accuracy similar to AlphaFold 2 on low-perplexity sequences.
- Isomorphic Labs, *IsoDDE*, 10 February 2026 — more than twice AlphaFold 3's accuracy on its hardest protein–ligand category (vendor benchmark). Clinical timelines: company statements and press, 2025–2026.
- Price et al., *GenCast*, Nature 2024 — 0.25°, 12-h steps, more than 80 variables, 8 minutes per 15-day forecast on one TPU v5, better than ECMWF's physics ensemble (ENS) on 97.2% of 1,320 targets (99.8% beyond 36 h). The 87-million-number state is computed here at about 84 variables.
- European Centre for Medium-Range Weather Forecasts (ECMWF): Artificial Intelligence Forecasting System (AIFS) Single operational 25 February 2025, AIFS ENS 1 July 2025, AIFS v2 and Integrated Forecasting System (IFS) Cycle 50r1 on 12 May 2026 (ECMWF announcements; Geoscientific Model Development, *AIFS Single 1.1.0*, 2026).
- Merchant et al., *GNoME*, Nature 2023 — 2.2 million structures, about 380,000 stable. Cheetham & Seshadri, Chemistry of Materials, 2024 (https://pmc.ncbi.nlm.nih.gov/articles/PMC11044265).
- Degrave et al., *Magnetic control of tokamak plasmas through deep reinforcement learning*, Nature 2022 — 19 coils. Google DeepMind–Commonwealth Fusion Systems partnership, 2025.
- International Mathematical Olympiad (IMO) results: AlphaProof/AlphaGeometry 2 silver (2024); natural-language gold by two labs and formal gold-level results by two others (2025); 2026 full scores as reported by the teams and the trade press, not all with official sign-off.
- A-Lab: Szymanski et al., Nature 2023 (41 of 58 in 17 days), and published critiques, 2024.

**§8** — the impact ranking is a judgement from the deployment figures above; the measured economic effect of generative media is not established.

---

**Next chapter:** M12 — why compute, datacenters and capital explain more of the field's trajectory than any architecture choice.
