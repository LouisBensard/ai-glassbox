# Transformer forward pass — one box per step

Each box: **why** the step exists, told through one analogy (a meeting of the tokens, defined in the first box); the **operation** with its shapes; every **term** that appears in it; what breaks **if removed**, in plain words; and a running **example** with toy-sized matrices, the same example from top to bottom. Steps where a learned matrix enters are marked **Learned weights**. The two residual (skip) connections are marked **Skip connection**. Part 2 is one block.

---

# Notation

## Symbols, conventions, and the one analogy used throughout

### Why

Every box below is one matrix operation. Rows are tokens, columns are features, and a learned matrix always multiplies from the right. Every matrix product is a grid of dot products, so the dot product is the one primitive to hold in mind. **The analogy**, used in every box: a meeting. The tokens are people seated in reading order along a long table. Each person keeps a notebook (their row of $X$: $d$ numbers, everything they currently know about their word in this sentence). A block is one round of the meeting. In a round each person first consults the people seated before them (attention), then works alone at their desk with a rulebook (feed-forward), and adds what they learned to their notebook without erasing anything. After $L$ rounds, the last person guesses the next word.

### Operation

$$
X = \begin{bmatrix} x_1 \\ x_2 \\ \vdots \\ x_T \end{bmatrix} \in \mathbb{R}^{T\times d}, \qquad x_t \in \mathbb{R}^{1\times d} \;\text{ is the vector of token } t, \qquad (T\times d)\,(d\times m) = (T\times m)
$$

$$
a \cdot b = \sum_{j} a_j b_j = \|a\|\,\|b\|\cos\theta \qquad\qquad (X W)_{tj} = x_t \cdot W_{:,j}
$$

### Terms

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

### Example

The running example uses toy sizes so that every matrix fits on the page: $T = 3$ tokens, $d = 4$, $h = 2$ heads of $d_h = 2$, $d_{\mathrm{ff}} = 6$, $n_{\mathrm{vocab}} = 6$, one block. The weight matrices are hand-picked small numbers, not trained, so the final prediction is not meaningful; the arithmetic is.

---

# Part 1 — Before the block (steps 0.1 to 0.4)

## Step 0.1 — Input text

### Why

Before the meeting: a sentence on paper. Nobody is seated yet. The model never sees this string directly; two conversions turn it into numbers.

### Operation

$$
s = \text{a string of characters}
$$

### Terms

- $s$ — the raw text: the prompt followed by every token generated so far

### Example

$$
s = \text{the cat sat}
$$

---

## Step 0.2 — Tokeniser: text becomes integers

### Why

Deciding who sits at the table. The sentence is cut into pieces from a fixed guest list of $n_{\mathrm{vocab}}$ entries (whole words, word parts, single bytes), and each piece gets a chair, in order. The guest list was learned from a corpus before training so that frequent strings are one piece and rare strings several, and it is frozen from then on.

### Operation

$$
s \;\longmapsto\; (t_1, t_2, \dots, t_T), \qquad t_i \in \{0, 1, \dots, n_{\mathrm{vocab}}-1\}
$$

### Terms

- $t_i$ — the id of the $i$-th piece: its number on the guest list
- $(t_1,\dots,t_T)$ — the seating plan: this is all the model receives

### If removed

Without a fixed guest list there is no way to hand each person a starting notebook in the next step, because the notebooks are looked up by guest number. Using single characters as the guests would work but seat four to five times more people for the same sentence, and every one of them would have to be consulted in every round.

### Example

Guest list with numbers: $0$ the, $1$ cat, $2$ sat, $3$ dog, $4$ ran, $5$ $\langle\mathrm{eot}\rangle$. Three chairs are filled:

$$
\text{the cat sat} \;\longmapsto\; (t_1, t_2, t_3) = (0, 1, 2), \qquad T = 3
$$

---

## Step 0.3 — Embedding lookup: integers become vectors

> **Learned weights:** $W_E \in \mathbb{R}^{\,n_{\mathrm{vocab}}\times d}$

### Why

Each person arrives with a starting notebook: a pre-written page about their word in general, the same page every time that word is seated anywhere. The pages are the rows of $W_E$. It is a lookup, not a multiplication: $T$ rows are copied out. $W_E$ starts random and is trained together with everything else; it also receives gradient from the output head, which reuses it.

### Operation

$$
X^{(0)} = \begin{bmatrix} (W_E)_{t_1,:} \\ (W_E)_{t_2,:} \\ \vdots \\ (W_E)_{t_T,:} \end{bmatrix} \in \mathbb{R}^{T\times d}
$$

### Terms

- $W_E$ — the embedding table: one row per guest-list entry, each row $d$ learned numbers. The model's meaning of each token before any context is seen
- $(W_E)_{t_i,:}$ — row number $t_i$ of the table, all of its $d$ columns
- $X^{(0)}$ — the stacked rows: the notebooks as everyone sits down

### If removed

People would arrive with only their guest number and a blank notebook. A number carries no meaning: guest 57 is not more like guest 58 than like guest 3000, so “cat” and “dog” would start with nothing in common, and every relationship between words would have to be rediscovered from scratch inside every round.

### Example

The table $W_E$ (rows are the six guests) and the three notebooks copied out of it:

$$
W_E = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \\ \text{dog} \\ \text{ran} \\ \langle\text{eot}\rangle \end{matrix}\;\begin{bmatrix} 1 & 1 & -1 & -1 \\ 1 & -1 & 1 & -1 \\ -1 & 1 & 1 & -1 \\ 1 & -1 & -1 & 1 \\ -1 & -1 & 1 & 1 \\ -1 & -1 & -1 & -1 \end{bmatrix}
$$

$$
X^{(0)} = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} 1 & 1 & -1 & -1 \\ 1 & -1 & 1 & -1 \\ -1 & 1 & 1 & -1 \end{bmatrix}
$$

---

## Step 0.4 — Block input: X enters a block

### Why

The start of one round. $X$ holds the notebooks, one row per seat. All $L$ rounds have the same shape; only the habits (the matrices) differ. Keeping the shape fixed at $T \times d$ is what lets rounds be stacked: each one reads the same notebooks and adds to them. Steps 1 to 18 are one round.

### Operation

$$
X \in \mathbb{R}^{T\times d}, \qquad X = X^{(0)} \text{ for block } 1, \qquad X = \text{output of block } \ell - 1 \text{ for block } \ell
$$

### Terms

- $X$ — the residual stream: the notebooks. Row $t$ is everything the model currently believes about token $t$ in its context
- $\ell$ — the round number, $1$ to $L$

### Example

Round 1 starts from the notebooks just handed out:

$$
X = X^{(0)} = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} 1 & 1 & -1 & -1 \\ 1 & -1 & 1 & -1 \\ -1 & 1 & 1 & -1 \end{bmatrix}
$$

> **Skip connection:** X is added back in step 12

---

# Part 2 — One block (steps 1 to 18, repeated L times)

## Step 1 — Normalise

### Why

Before anyone speaks, each person condenses their notebook to a standard-length brief, so that a person whose notebook has grown thick over several rounds does not drown out the others by sheer volume. The notebook itself is untouched; only the brief is rescaled, and the notebook is what gets added to in step 12.

### Operation

$$
\hat X = \mathrm{RMSNorm}(X), \qquad \mathrm{RMSNorm}(X)_{t,:} = \frac{x_t}{\sqrt{\tfrac{1}{d}\sum_{j=1}^{d} x_{tj}^{2} + \epsilon}} \odot \gamma, \qquad \hat X \in \mathbb{R}^{T\times d}
$$

### Terms

- $\hat X,\; \hat x_t$ — the briefs: same direction as each notebook row, standard length
- $x_{tj}$ — entry $j$ of row $t$
- $\sqrt{\tfrac{1}{d}\sum_j x_{tj}^2}$ — the root mean square of row $t$: its typical magnitude
- $\gamma \in \mathbb{R}^{1\times d}$ — $d$ learned gains, one per column, so the model can re-emphasise particular columns after rescaling
- $\epsilon$ — a tiny constant (about $10^{-6}$) so an all-zero row cannot cause division by zero
- $\odot$ — elementwise multiplication

### If removed

After a few rounds some notebooks would be enormous and some tiny, and every calculation that follows (dot products, softmax) would be dominated by whoever wrote the most, not by who is relevant. In practice a stack deeper than a handful of blocks then fails to train: the numbers either blow up or shrink to nothing as they pass through the rounds.

### Example

Every row of $X^{(0)}$ has entries $\pm 1$, so its root mean square is $\sqrt{(1+1+1+1)/4} = 1$ and, with $\gamma = (1,1,1,1)$, the briefs equal the notebooks. Step 13 shows the case where they differ.

$$
\hat X = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} 1.00 & 1.00 & -1.00 & -1.00 \\ 1.00 & -1.00 & 1.00 & -1.00 \\ -1.00 & 1.00 & 1.00 & -1.00 \end{bmatrix}
$$

---

## Step 2 — Queries

> **Learned weights:** $W_Q \in \mathbb{R}^{d\times d}$

### Why

Each person writes down the question they want to ask the room this round: “who here is the noun I belong to?”, “who was speaking just before me?”. The question is a vector, not words, and it lives in a matching space shared only with the badges of step 3; it cannot be turned back into a sentence. $W_Q$ is learned, so training decides what questions are worth asking.

### Operation

$$
Q = \hat X\, W_Q \qquad\qquad (T\times d)\,(d\times d) = (T\times d)
$$

### Terms

- $Q$ — the questions, one row per person
- $q_t = \hat x_t W_Q$ — person $t$'s question. Conceptually a direction: badges pointing that way will get this person's attention
- $W_Q$ — learned: how to turn a brief into a question

### If removed

Without questions (and badges), nobody can single anyone out. The only thing left is for each person to average everyone seated before them, giving equal weight to every word. “The cat that the dog chased sat” would blur cat and dog together for the word “sat”.

### Example

Each question is the brief times $W_Q$. For example $q_{\text{sat}}$ is row 3 of $\hat X$ against the four columns of $W_Q$:

$$
W_Q = \begin{bmatrix} -0.50 & -0.50 & 0 & 0.50 \\ 0 & 0.50 & -0.50 & -0.50 \\ 0.50 & 0.50 & -0.50 & -0.50 \\ 0.50 & 0 & 0 & -0.50 \end{bmatrix}
$$

$$
Q = \hat X W_Q = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} -1.50 & -0.50 & 0 & 1.00 \\ -0.50 & -0.50 & 0 & 1.00 \\ 0.50 & 1.50 & -1.00 & -1.00 \end{bmatrix}
$$

---

## Step 3 — Keys

> **Learned weights:** $W_K \in \mathbb{R}^{d\times d}$

### Why

Each person also pins on a badge describing what they can answer: “I am a singular noun”, “I am a verb in the past tense”. The badge is written in the same matching space as the questions, so a question and a badge can be compared by a dot product: large means “this person answers that question”. The badge is only a label; the actual answer is the note in step 4. Input is $\hat X$ from step 1, not $Q$.

### Operation

$$
K = \hat X\, W_K \qquad\qquad (T\times d)\,(d\times d) = (T\times d)
$$

### Terms

- $K$ — the badges, one row per person
- $k_s = \hat x_s W_K$ — person $s$'s badge. Conceptually a direction: questions pointing that way will select this person
- $W_K$ — learned: how to turn a brief into a badge

### If removed

Same failure as removing the questions: a question with nothing to compare it against selects nobody in particular. Questions and badges only mean anything as a pair.

### Example

Badges, one row per person:

$$
W_K = \begin{bmatrix} 0.50 & 0 & 0.50 & 0.50 \\ 0.50 & -0.50 & 0.50 & -0.50 \\ 0 & 0 & 0.50 & -0.50 \\ 0.50 & -0.50 & 0 & 0 \end{bmatrix}
$$

$$
K = \hat X W_K = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} 0.50 & 0 & 0.50 & 0.50 \\ -0.50 & 1.00 & 0.50 & 0.50 \\ -0.50 & 0 & 0.50 & -1.50 \end{bmatrix}
$$

---

## Step 4 — Values

> **Learned weights:** $W_V \in \mathbb{R}^{d\times d}$

### Why

Each person prepares the note they will hand over if someone selects them. The note is not the badge and not the question: the badge says “I am a noun”, the note says which noun and what is known about it. $V$ does not use $Q$ or $K$ at all; all three are made from the brief $\hat X$ independently, and only in step 9 do the attention weights (from $Q$ and $K$) decide whose notes get read.

### Operation

$$
V = \hat X\, W_V \qquad\qquad (T\times d)\,(d\times d) = (T\times d)
$$

### Terms

- $V$ — the notes, one row per person
- $v_s = \hat x_s W_V$ — person $s$'s note: the part of what they know that is worth handing to others
- $W_V$ — learned: how to turn a brief into a note

### If removed

If people handed over their whole brief instead of a prepared note, attention would still work, but a person could no longer choose what to share: every consultation would copy the entire notebook page, including parts irrelevant to the question asked. $W_V$ lets each head transmit only the part it cares about.

### Example

In this toy $W_V$ is half the identity, so each note is simply the brief at half strength:

$$
W_V = \begin{bmatrix} 0.50 & 0 & 0 & 0 \\ 0 & 0.50 & 0 & 0 \\ 0 & 0 & 0.50 & 0 \\ 0 & 0 & 0 & 0.50 \end{bmatrix}
$$

$$
V = \hat X W_V = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} 0.50 & 0.50 & -0.50 & -0.50 \\ 0.50 & -0.50 & 0.50 & -0.50 \\ -0.50 & 0.50 & 0.50 & -0.50 \end{bmatrix}
$$

---

## Step 5 — Split into h heads

### Why

One question per person per round is limiting. So each person splits their question, badge and note into $h$ shorter ones, and the round proceeds as $h$ side conversations at once: in one, people look for their grammatical subject; in another, for the previous word. It costs nothing: the same numbers, regrouped. Multi-head was chosen in the 2017 paper by experiment, not theory: one head was measurably worse, and so were too many.

### Operation

$$
Q = \big[\; Q_1 \;\big|\; \cdots \;\big|\; Q_h \;\big], \qquad Q_i \in \mathbb{R}^{T\times d_h}, \qquad \text{and likewise } K_i,\; V_i \in \mathbb{R}^{T\times d_h}
$$

### Terms

- $i$ — the conversation (head) index, $1$ to $h$; every $i$-subscripted object below exists once per head
- $Q_i$ — columns $(i-1)d_h + 1$ to $i\,d_h$ of $Q$: the questions in conversation $i$
- $K_i,\; V_i$ — the same slice of columns of $K$ and $V$
- $[\,A \mid B\,]$ — matrices placed side by side

### If removed

With one head, each person gets one question per round and one budget of attention to spread over the answers. Attending to two unrelated people at once (the subject three seats back and the word just before) means splitting that budget between them, and both signals arrive diluted. Trained models do show some heads with recognisable jobs (previous word, copying a repeated pattern, syntactic roles), though most heads are not so cleanly interpretable.

### Example

Columns 1–2 go to conversation 1, columns 3–4 to conversation 2:

$$
Q_1 = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} -1.50 & -0.50 \\ -0.50 & -0.50 \\ 0.50 & 1.50 \end{bmatrix}\qquad Q_2 = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} 0 & 1.00 \\ 0 & 1.00 \\ -1.00 & -1.00 \end{bmatrix}\qquad K_1 = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} 0.50 & 0 \\ -0.50 & 1.00 \\ -0.50 & 0 \end{bmatrix}\qquad K_2 = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} 0.50 & 0.50 \\ 0.50 & 0.50 \\ 0.50 & -1.50 \end{bmatrix}
$$

$$
V_1 = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} 0.50 & 0.50 \\ 0.50 & -0.50 \\ -0.50 & 0.50 \end{bmatrix}\qquad V_2 = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} -0.50 & -0.50 \\ 0.50 & -0.50 \\ 0.50 & -0.50 \end{bmatrix}
$$

---

## Step 6 — Rotary position

### Why

So far nobody knows the seating order: shuffle the chairs and steps 2 to 5 shuffle identically. So every question and badge is stamped with its seat number, by rotating the vector by an angle proportional to the seat. Two stamped vectors compared by dot product then depend only on how many seats apart they are, which is what “the word just before me” needs. Rotation preserves lengths and is reversible, so nothing written on the badge is lost; $W_Q$ and $W_K$ are trained with the stamp in place and learn to expect it.

### Operation

$$
\text{for each pair } (q_{t,2j+1},\, q_{t,2j+2}) \text{ of row } t:\qquad \begin{bmatrix} q'_{t,2j+1} \\ q'_{t,2j+2} \end{bmatrix} = \begin{bmatrix} \cos(t\theta_j) & -\sin(t\theta_j) \\ \sin(t\theta_j) & \cos(t\theta_j) \end{bmatrix} \begin{bmatrix} q_{t,2j+1} \\ q_{t,2j+2} \end{bmatrix}, \qquad \theta_j = 10000^{-2j/d_h}
$$

$$
\text{same for } K_i. \qquad \text{Consequence:}\quad q'_t \cdot k'_s = q_t\, R_{t-s}\, k_s^{\top} \;\text{ depends on } t - s \text{ only.} \qquad V_i \text{ is not rotated.}
$$

### Terms

- $\mathrm{RoPE}$ — rotary position embedding: the rotation above applied to every row; no learned parameters
- $t$ — the seat number of the row, $0$ to $T-1$
- $j$ — index of a pair of adjacent coordinates, $0$ to $d_h/2 - 1$; each pair is rotated as a point in the plane
- $\theta_j$ — rotation speed of pair $j$: fast pairs tell neighbours apart, slow pairs tell far-away seats apart
- $R_{t-s}$ — the rotation by the difference of the two angles; the absolute seats cancel
- $V_i \text{ not rotated}$ — the seat should decide who is consulted, not change the note they hand over

### If removed

The table becomes a crowd. Every person could still find “the noun” but never “the noun right before me”, and the model would give exactly the same prediction for “the dog bit the man” and “the man bit the dog”, because it has no way to tell which came first.

### Example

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

## Step 7 — Scores (per head, i = 1 to h)

### Why

Every question is held up against every badge. The dot product is the match score: large when person $t$'s question points the same way as person $s$'s badge. This is the moment context enters the model. Dividing by $\sqrt{d_h}$ keeps the scores in a range where the softmax of step 8 is not saturated at the start of training.

### Operation

$$
S_i = \frac{Q_i\, K_i^{\top}}{\sqrt{d_h}} \in \mathbb{R}^{T\times T} \qquad\qquad (T\times d_h)\,(d_h\times T) = (T\times T), \qquad (S_i)_{ts} = \frac{q_t^{(i)} \cdot k_s^{(i)}}{\sqrt{d_h}}
$$

### Terms

- $S_i$ — the score sheet of conversation $i$: one row per asker, one column per person asked
- $(S_i)_{ts}$ — raw evidence that person $t$ should consult person $s$; any real number
- $K_i^{\top}$ — the badges transposed, so the product pairs every question with every badge
- $\sqrt{d_h}$ — the scale factor; without it the scores grow with $d_h$

### If removed

No consulting at all. Each person would work alone with their starting notebook in every round, so a word would mean the same thing regardless of its neighbours: “bank” in “river bank” and in “bank account” would end up with identical notebooks.

### Example

Rows are askers, columns are the people asked, divided by $\sqrt{2}$:

$$
S_1 = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} -0.53 & 1.14 & -0.06 \\ 0.05 & -0.18 & 0.24 \\ -0.56 & 1.22 & -0.18 \end{bmatrix}
$$

$$
S_2 = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} 0.35 & 0.49 & 0.76 \\ -0.11 & 0.35 & -0.28 \\ 0.29 & -0.38 & 0.71 \end{bmatrix}
$$

---

## Step 8 — Causal mask and softmax (per head, i = 1 to h)

### Why

Two rules of the meeting. First: you may only consult people seated before you. During training everyone is seated at once, so without this rule a person could read the notebook of the person right after them, which is the very word they are supposed to predict. Their scores are set to $-\infty$, which the softmax turns into exactly zero. Second: each person has 100% of attention to spend, and the softmax turns the row of scores into positive shares that sum to one.

### Operation

$$
A_i = \mathrm{softmax}_{\text{rows}}\big(S_i + M\big), \qquad M_{ts} = \begin{cases} 0 & s \le t \\ -\infty & s > t \end{cases}
$$

$$
\mathrm{softmax}(z)_s = \frac{e^{z_s}}{\sum_{k=1}^{T} e^{z_k}} \quad\text{applied to each row } z \text{ of } S_i + M, \qquad\text{so } (A_i)_{ts} \in [0,1],\quad \sum_{s=1}^{T} (A_i)_{ts} = 1
$$

### Terms

- $A_i$ — the attention shares of conversation $i$: row $t$ says what fraction of person $t$'s attention goes to each earlier person
- $M$ — the seating rule, added to the scores before the softmax
- $s \le t$ — person $s$ sits at or before person $t$: allowed; later seats are forbidden
- $e^{-\infty} = 0$ — why a forbidden seat gets exactly zero share

### If removed

Without the seating rule, training becomes cheating: every person peeks at the answer sitting next to them, the training loss drops to nearly zero, and the model has learned nothing usable, because at generation time the next seat is empty. Without the softmax, attention shares could be any size, and the weighted average of step 9 would multiply notes by arbitrary numbers instead of blending them.

### Example

The masked score sheets, then the shares. Read row “sat” of $A_1$: in conversation 1, “sat” spends 71% of its attention on “cat”.

$$
S_1 + M = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} -0.53 & -\infty & -\infty \\ 0.05 & -0.18 & -\infty \\ -0.56 & 1.22 & -0.18 \end{bmatrix}\;\longrightarrow\; A_1 = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} 1 & 0 & 0 \\ 0.56 & 0.44 & 0 \\ 0.12 & 0.71 & 0.17 \end{bmatrix}
$$

$$
A_2 = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} 1 & 0 & 0 \\ 0.39 & 0.61 & 0 \\ 0.33 & 0.17 & 0.50 \end{bmatrix}
$$

---

## Step 9 — Head output (per head, i = 1 to h)

### Why

Each person collects the notes of the people they attended to, each note weighted by the share given to its author, and sums them. This is the only place in the whole round where information moves from one seat to another.

### Operation

$$
O_i = A_i\, V_i \in \mathbb{R}^{T\times d_h} \qquad\qquad (T\times T)\,(T\times d_h) = (T\times d_h), \qquad \text{row } t \text{ of } O_i = \sum_{s=1}^{T} (A_i)_{ts}\, v^{(i)}_s
$$

### Terms

- $O_i$ — what each person collected in conversation $i$: one row per person, $d_h$ numbers
- $(A_i)_{ts}\, v^{(i)}_s$ — person $s$'s note, scaled by the share person $t$ gave them

### If removed

This is the consultation itself; removing it removes attention (see step 7).

### Example

Row “sat” of $O_1$ is $0.12\,v_{\text{the}} + 0.71\,v_{\text{cat}} + 0.17\,v_{\text{sat}}$ using conversation 1's notes:

$$
O_1 = A_1 V_1 = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} 0.50 & 0.50 \\ 0.50 & 0.06 \\ 0.33 & -0.21 \end{bmatrix}
$$

$$
O_2 = A_2 V_2 = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} -0.50 & -0.50 \\ 0.11 & -0.50 \\ 0.17 & -0.50 \end{bmatrix}
$$

---

## Step 10 — Concatenate heads

### Why

Each person now holds $h$ small piles of collected notes, one per conversation. Laying them side by side gives a full-width row again, but each pile is still written in its own conversation's shorthand.

### Operation

$$
O = \big[\; O_1 \;\big|\; O_2 \;\big|\; \cdots \;\big|\; O_h \;\big] \in \mathbb{R}^{T\times d}
$$

### Terms

- $O$ — all conversations' collected notes side by side: the first $d_h$ columns from conversation 1, the next $d_h$ from conversation 2, and so on

### Example

$$
O = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} 0.50 & 0.50 & -0.50 & -0.50 \\ 0.50 & 0.06 & 0.11 & -0.50 \\ 0.33 & -0.21 & 0.17 & -0.50 \end{bmatrix}
$$

---

## Step 11 — Output projection

> **Learned weights:** $W_O \in \mathbb{R}^{d\times d}$

### Why

Each conversation's notes are in that conversation's own shorthand and cannot be written into the notebook as they are. $W_O$ translates each pile into notebook language and decides on which notebook columns it lands; the $h$ translated piles are then summed. Two conversations may write to the same columns. $W_O$ does not merge the conversations with each other: the $h$ writes are independent, and any combining happens in later rounds that read the sum. Read $W_O^{(i)}$ together with $W_V^{(i)}$: their product is one low-rank map from a source person's brief into the notebook, and only that product matters.

### Operation

$$
Y = O\, W_O \qquad\qquad (T\times d)\,(d\times d) = (T\times d)
$$

$$
W_O = \begin{bmatrix} W_O^{(1)} \\ \vdots \\ W_O^{(h)} \end{bmatrix},\; W_O^{(i)} \in \mathbb{R}^{d_h\times d} \qquad\Longrightarrow\qquad Y = \sum_{i=1}^{h} O_i\, W_O^{(i)} = \sum_{i=1}^{h} A_i\, \hat X\, \big(W_V^{(i)} W_O^{(i)}\big)
$$

### Terms

- $Y$ — the update that consulting others proposes for each notebook, in notebook language
- $W_O^{(i)}$ — rows $(i-1)d_h + 1$ to $i\,d_h$ of $W_O$: conversation $i$'s translator, from its $d_h$ shorthand columns to the notebook's $d$ columns
- $W_V^{(i)} W_O^{(i)}$ — a $d\times d$ matrix of rank at most $d_h$: the whole effect one conversation has on a note between the source's brief and the notebook

### If removed

If the piles were written into the notebook untranslated (that is, $W_O$ the identity), conversation 1 could only ever write in columns 1 to $d_h$ of every notebook, conversation 2 only in the next $d_h$, and so on, in every round forever. No two conversations could ever contribute to the same notebook column, and a conversation could not choose which columns its findings belong in. With a single head of full width the matrix is redundant, since it could be folded into $W_V$.

### Example

Rows 1–2 of $W_O$ translate conversation 1, rows 3–4 translate conversation 2. Row “the” of $Y$ is zero because in both conversations “the” could only consult itself and the two piles cancel under this particular $W_O$:

$$
W_O = \begin{bmatrix} 1 & 0 & 1 & 0 \\ 0 & 1 & 0 & 1 \\ 1 & 1 & 0 & 0 \\ 0 & 0 & 1 & 1 \end{bmatrix}
$$

$$
Y = O\,W_O = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} 0 & 0 & 0 & 0 \\ 0.61 & 0.17 & 0 & -0.44 \\ 0.49 & -0.04 & -0.17 & -0.71 \end{bmatrix}
$$

---

## Step 12 — Residual add

### Why

Each person adds what they collected to their notebook. They do not replace the notebook: what was there stays, and the new material goes on top. Two things follow. Later rounds can still read everything earlier rounds wrote, including the starting page. And training can send its correction signal straight back through the additions to any earlier round, because the derivative of $X + Y$ with respect to $X$ contains the identity.

### Operation

$$
X' = X + Y \in \mathbb{R}^{T\times d}, \qquad \frac{\partial X'}{\partial X} = I + \frac{\partial Y}{\partial X}
$$

### Terms

- $X'$ — the notebooks after consulting others
- $X$ — the notebooks as they were at the start of the round (skip connection from step 0.4)
- $I$ — the identity: the direct path along which the notebook, and the training signal, pass through unchanged

### If removed

If each round rewrote the notebooks instead of adding to them, what was learned in round 1 would be gone by round 3 unless every round in between chose to copy it forward. Worse for training: the correction signal for round 1 would have to travel back through every rewrite, being multiplied at each one, and after a few dozen rounds it arrives as almost nothing or as an explosion. Deep models simply did not train before this idea.

### Example

Notebook plus update. Note that rows “cat” and “sat” no longer have root mean square 1 (they are $1.26$ and $1.09$), which is what step 13 will correct in the brief:

$$
X' = X + Y = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} 1 & 1 & -1 & -1 \\ 1.61 & -0.83 & 1 & -1.44 \\ -0.51 & 0.96 & 0.83 & -1.71 \end{bmatrix}
$$

> **Skip connection:** X′ is added back in step 18

---

## Step 13 — Normalise

### Why

A fresh brief before the desk work, for the same reason as step 1. The notebook $X'$ itself is kept intact for step 18. The gains $\gamma'$ are a separate learned vector from step 1's.

### Operation

$$
\hat X' = \mathrm{RMSNorm}(X'), \qquad \hat x'_t = \frac{x'_t}{\sqrt{\tfrac{1}{d}\sum_{j} x'^{\,2}_{tj} + \epsilon}} \odot \gamma', \qquad \hat X' \in \mathbb{R}^{T\times d}
$$

### Terms

- $\hat X'$ — the brief of each notebook after consulting others: what the person now knows about their word in this sentence, at standard length
- $\gamma'$ — this step's own $d$ learned gains

### Example

Row “cat” is divided by $1.26$, row \u201csat\u201d by $1.09$, row \u201cthe\u201d is unchanged:

$$
\hat X' = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} 1.00 & 1.00 & -1.00 & -1.00 \\ 1.28 & -0.66 & 0.79 & -1.14 \\ -0.46 & 0.88 & 0.76 & -1.56 \end{bmatrix}
$$

---

## Step 14 — Gate

> **Learned weights:** $W_{\mathrm{gate}} \in \mathbb{R}^{d\times d_{\mathrm{ff}}}$

### Why

Consulting is over; each person now works alone at their desk with the rulebook. The rulebook has $d_{\mathrm{ff}}$ rules, and each rule has a trigger: column $j$ of $W_{\mathrm{gate}}$ is the pattern that fires rule $j$. $G_{tj}$ is the dot product of person $t$'s brief with that pattern: how strongly rule $j$ applies to them. This is where most of the model's parameters, and most of what it has memorised, live.

### Operation

$$
G = \hat X'\, W_{\mathrm{gate}} \qquad\qquad (T\times d)\,(d\times d_{\mathrm{ff}}) = (T\times d_{\mathrm{ff}}), \qquad G_{tj} = \hat x'_t \cdot (W_{\mathrm{gate}})_{:,j}
$$

### Terms

- $G$ — rule triggers: one row per person, one column per rule; how strongly each rule applies to each person
- $W_{\mathrm{gate}}$ — learned; column $j$ is rule $j$'s trigger pattern, a direction in the $d$-dimensional brief space
- $j$ — the rule index, $1$ to $d_{\mathrm{ff}}$

### If removed

Without the desk work (steps 14 to 17) people could only pass notes around; nobody would ever reason about what they collected or recall a fact. “The capital of France is” would gather the words but have no rule that fires on that pattern and writes “Paris”. Removing only the gate, keeping the rest, gives the older two-matrix rulebook, which works slightly worse.

### Example

Six rules. Row “the” of $G$: rule 4 fires strongly ($3$), rules 5 and 6 are strongly off ($-2$):

$$
W_{\mathrm{gate}} = \begin{bmatrix} 1 & 0 & 0 & 1 & -1 & 0 \\ 0 & 1 & 0 & 1 & 0 & -1 \\ 0 & 0 & 1 & -1 & 1 & 0 \\ 1 & -1 & 0 & 0 & 0 & 1 \end{bmatrix}
$$

$$
G = \hat X' W_{\mathrm{gate}} = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} 0 & 2.00 & -1.00 & 3.00 & -2.00 & -2.00 \\ 0.13 & 0.49 & 0.79 & -0.17 & -0.49 & -0.49 \\ -2.02 & 2.44 & 0.76 & -0.34 & 1.22 & -2.44 \end{bmatrix}
$$

---

## Step 15 — Up

> **Learned weights:** $W_{\mathrm{up}} \in \mathbb{R}^{d\times d_{\mathrm{ff}}}$

### Why

Each rule also has advice, and the advice depends on who is reading it. $U_{tj}$ is what rule $j$ would say to person $t$ if it fired. The trigger (step 14) and the advice (this step) are kept separate; that split is the gated form used in every recent model and reaches lower loss than a single matrix. Input is $\hat X'$ from step 13, not $G$.

### Operation

$$
U = \hat X'\, W_{\mathrm{up}} \qquad\qquad (T\times d)\,(d\times d_{\mathrm{ff}}) = (T\times d_{\mathrm{ff}})
$$

### Terms

- $U$ — rule advice: one row per person, one column per rule; what each rule would tell each person, before knowing whether it fires
- $W_{\mathrm{up}}$ — learned; column $j$ is how rule $j$ reads a brief to form its advice

### If removed

Each rule would then say the same fixed thing to everyone it fires for (that is the classic two-matrix form, $\mathrm{silu}(G)\,W_{\mathrm{down}}$). It works; the gated form is simply better at the same cost, so it is what everyone uses.

### Example

$$
W_{\mathrm{up}} = \begin{bmatrix} 1 & 0 & 1 & 0 & 0 & 1 \\ 0 & 1 & 0 & 1 & 0 & 0 \\ 1 & 0 & 0 & 0 & 1 & 0 \\ 0 & 0 & 1 & 0 & 1 & 1 \end{bmatrix}
$$

$$
U = \hat X' W_{\mathrm{up}} = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} 0 & 1.00 & 0 & 1.00 & -2.00 & 0 \\ 2.07 & -0.66 & 0.13 & -0.66 & -0.35 & 0.13 \\ 0.29 & 0.88 & -2.02 & 0.88 & -0.81 & -2.02 \end{bmatrix}
$$

---

## Step 16 — Gated activation

### Why

Apply the rules that fire, ignore the rest. $\mathrm{silu}$ turns each trigger into a soft on/off; multiplying by the advice keeps only the advice of rules that are on. This is the round's nonlinearity: the step that lets the rulebook say “if this pattern, then that” instead of only “add a fixed amount of this”.

### Operation

$$
H = \mathrm{silu}(G) \odot U \in \mathbb{R}^{T\times d_{\mathrm{ff}}}, \qquad \mathrm{silu}(z) = z\,\sigma(z) = \frac{z}{1 + e^{-z}}
$$

### Terms

- $H$ — the advice actually taken: which rules fired for each person, and what they said
- $\mathrm{silu}$ — sigmoid-weighted linear unit: near $0$ for negative triggers, near $z$ for positive ones, smooth in between
- $\sigma(z)$ — the logistic sigmoid, $1/(1 + e^{-z})$, a number between $0$ and $1$
- $\odot$ — elementwise multiplication

### If removed

With no on/off at all, every rule applies to everyone by a fixed amount. Steps 14 to 17 then collapse into a single fixed rewrite of the brief, and stacking $L$ rounds of fixed rewrites is the same as one rewrite: the depth of the model would buy nothing. Keeping $G \odot U$ but dropping $\mathrm{silu}$ is still nonlinear and still trains; dropping the product leaves a linear map.

### Example

Row “the”: rules 2 and 4 fired ($\mathrm{silu}(2) = 1.76$, $\mathrm{silu}(3) = 2.86$), rule 1 had trigger $0$, rules 5 and 6 are shut ($\mathrm{silu}(-2) = -0.24$, then times the advice):

$$
\mathrm{silu}(G) = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} 0 & 1.76 & -0.27 & 2.86 & -0.24 & -0.24 \\ 0.07 & 0.30 & 0.55 & -0.08 & -0.19 & -0.19 \\ -0.24 & 2.25 & 0.51 & -0.14 & 0.94 & -0.20 \end{bmatrix}
$$

$$
H = \mathrm{silu}(G)\odot U = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} 0 & 1.76 & 0 & 2.86 & 0.48 & 0 \\ 0.15 & -0.20 & 0.07 & 0.05 & 0.06 & -0.02 \\ -0.07 & 1.98 & -1.04 & -0.12 & -0.76 & 0.40 \end{bmatrix}
$$

---

## Step 17 — Down

> **Learned weights:** $W_{\mathrm{down}} \in \mathbb{R}^{d_{\mathrm{ff}}\times d}$

### Why

Write the conclusions into notebook language. Row $j$ of $W_{\mathrm{down}}$ is what rule $j$ writes into a notebook when it fires; the person's update is the sum over the rules that fired. The rulebook is wider than the notebook so that there can be more rules than notebook columns; this step brings the result back to notebook width.

### Operation

$$
F = H\, W_{\mathrm{down}} = \sum_{j=1}^{d_{\mathrm{ff}}} H_{:,j}\,(W_{\mathrm{down}})_{j,:} \qquad\qquad (T\times d_{\mathrm{ff}})\,(d_{\mathrm{ff}}\times d) = (T\times d)
$$

### Terms

- $F$ — the desk-work update for each notebook: the sum of the conclusions of every rule that fired
- $W_{\mathrm{down}}$ — learned; row $j$ is what rule $j$ writes

### If removed

The conclusions would stay in rulebook shorthand, $d_{\mathrm{ff}}$ numbers wide, and could not be added to a $d$-wide notebook. Every rule's conclusion has to be learned, because what a rule concludes is knowledge, not arithmetic.

### Example

$$
W_{\mathrm{down}} = \begin{bmatrix} 0.50 & 0 & 0 & 0 \\ 0 & 0.50 & 0 & 0 \\ 0 & 0 & 0.50 & 0 \\ 0 & 0 & 0 & 0.50 \\ 0.50 & 0.50 & 0 & 0 \\ 0 & 0 & 0.50 & 0.50 \end{bmatrix}
$$

$$
F = H\,W_{\mathrm{down}} = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} 0.24 & 1.12 & 0 & 1.43 \\ 0.11 & -0.07 & 0.02 & 0.01 \\ -0.41 & 0.61 & -0.32 & 0.14 \end{bmatrix}
$$

---

## Step 18 — Residual add

### Why

Each person adds the desk-work conclusions to their notebook, on top of everything already there. The whole round's effect on a notebook is $Y + F$: what was collected from others, plus what was concluded alone.

### Operation

$$
X'' = X' + F \in \mathbb{R}^{T\times d} \qquad \text{(the block output)}
$$

### Terms

- $X''$ — the notebooks at the end of the round
- $X'$ — the notebooks from step 12, unchanged since (skip connection)

### If removed

Same failure as step 12: the desk work would overwrite the notebook instead of adding to it.

### Example

$$
X'' = X' + F = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} 1.24 & 2.12 & -1 & 0.43 \\ 1.72 & -0.90 & 1.02 & -1.43 \\ -0.92 & 1.57 & 0.50 & -1.57 \end{bmatrix}
$$

---

# Part 3 — After the blocks (steps 19 to 25)

## Step 19 — Repeat: the remaining blocks

### Why

Rounds 2 to $L$. Each round has its own questions-habit, badge-habit, note-habit, translator and rulebook (its own seven matrices), each initialised randomly and independently and all trained together; round 2 does not inherit round 1's. The notebooks are one object, passed from round to round; $X'$ and $X''$ are just names for them mid-round. Rounds happen strictly one after another, because round $\ell$ needs round $\ell - 1$'s notebooks; the parallelism is across the $T$ people and the $h$ conversations inside a round.

### Operation

$$
X^{(\ell)} = \mathrm{Block}_{\ell}\big(X^{(\ell-1)}\big), \quad \ell = 1, \dots, L \qquad\qquad \text{per block: } W_Q,\, W_K,\, W_V,\, W_O,\, W_{\mathrm{gate}},\, W_{\mathrm{up}},\, W_{\mathrm{down}},\, \gamma,\, \gamma'
$$

### Terms

- $X^{(\ell)}$ — the notebooks after round $\ell$; $X^{(L)}$ is the final state
- $\mathrm{Block}_{\ell}$ — steps 1 to 18 run with round $\ell$'s own matrices

### Example

The toy has one block, so $X^{(1)} = X''$ above is the final state. A second block would start step 1 from it with different matrices.

---

## Step 20 — Final normalise: last normalisation

### Why

One last brief, so that the final comparison reads notebooks of standard length however much the $L$ rounds added.

### Operation

$$
\tilde X = \mathrm{RMSNorm}\big(X^{(L)}\big), \qquad \tilde x_t = \frac{x^{(L)}_t}{\sqrt{\tfrac{1}{d}\sum_{j} (x^{(L)}_{tj})^{2} + \epsilon}} \odot \gamma_f, \qquad \tilde X \in \mathbb{R}^{T\times d}
$$

### Terms

- $\tilde X$ — the final briefs: everything the model concluded about each seat, ready to be compared with the guest list
- $\gamma_f$ — the final norm's own $d$ learned gains

### Example

$$
\tilde X = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} 0.92 & 1.58 & -0.74 & 0.32 \\ 1.31 & -0.68 & 0.78 & -1.09 \\ -0.75 & 1.28 & 0.41 & -1.28 \end{bmatrix}
$$

---

## Step 21 — Output head: score every vocabulary entry

> **Learned weights:** $W_E^{\top} \;\text{(the embedding table again)}$

### Why

Each person's final brief is compared, by dot product, with the starting page of every guest on the list: $Z_{tj} = \tilde x_t \cdot (W_E)_{j,:}$, how much seat $t$'s conclusion resembles guest $j$. The table is the same $W_E$ as at the top, not a copy; in training it receives gradient from both uses, summed. Reusing it saves $n_{\mathrm{vocab}} \times d$ parameters and makes “reading a word in” and “scoring a word out” share one geometry.

### Operation

$$
Z = \tilde X\, W_E^{\top} \in \mathbb{R}^{T\times n_{\mathrm{vocab}}} \qquad\qquad (T\times d)\,(d\times n_{\mathrm{vocab}}) = (T\times n_{\mathrm{vocab}}), \qquad Z_{tj} = \tilde x_t \cdot (W_E)_{j,:}
$$

### Terms

- $Z$ — the logits: $Z_{tj}$ is the model's raw evidence that guest $j$ is the word after seat $t$. Only differences between logits matter; the softmax ignores a common shift
- $W_E^{\top}$ — the embedding table transposed, so it maps $d$ numbers to $n_{\mathrm{vocab}}$ scores

### Example

One score per guest, per seat (columns in guest-list order):

$$
Z = \tilde X\,W_E^{\top} = \begin{array}{c} \begin{matrix} \text{the} & \text{cat} & \text{sat} & \text{dog} & \text{ran} & \langle\text{eot}\rangle \end{matrix} \\ \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} 2.93 & -1.72 & -0.41 & 0.41 & -2.93 & -2.08 \\ 0.94 & 3.87 & -0.12 & 0.12 & -0.94 & -0.32 \\ 1.40 & -0.34 & 3.72 & -3.72 & -1.40 & 0.34 \end{bmatrix} \end{array}
$$

---

## Step 22 — Last row: keep the prediction after the last token

### Why

During training every seat's row is used, because each person is asked to predict the word after them. At generation time only the last person's row matters: it is the guess for the chair that is still empty.

### Operation

$$
z = Z_{T,:} \in \mathbb{R}^{1\times n_{\mathrm{vocab}}}
$$

### Terms

- $z$ — the scores at the last seat
- $Z_{T,:}$ — row $T$ of $Z$, all columns

### Example

$$
z = Z_{\text{sat},:} = \begin{array}{c} \begin{matrix} \text{the} & \text{cat} & \text{sat} & \text{dog} & \text{ran} & \langle\text{eot}\rangle \end{matrix} \\ \begin{bmatrix} 1.40 & -0.34 & 3.72 & -3.72 & -1.40 & 0.34 \end{bmatrix} \end{array}
$$

---

## Step 23 — Softmax: scores become probabilities

### Why

Scores can be any real numbers; a draw needs probabilities. The softmax makes them positive and sums them to one. The temperature $\tau$ is a dial set at generation time: below $1$ it sharpens the distribution toward the top guest, above $1$ it flattens it.

### Operation

$$
p_j = \frac{e^{\,z_j/\tau}}{\sum_{k=1}^{n_{\mathrm{vocab}}} e^{\,z_k/\tau}}, \qquad \sum_{j} p_j = 1
$$

### Terms

- $p_j$ — the probability the model assigns to guest $j$ as the next word
- $z_j$ — guest $j$'s score from the previous box
- $\tau$ — temperature: a chosen positive number, not learned; $\tau = 1$ is the model's own distribution, $\tau \to 0$ is greedy
- $e$ — Euler's number, $2.718\ldots$

### Example

With $\tau = 1$. The top guess is “sat”, the word already in the last seat: with untrained toy weights the last notebook still mostly resembles its own starting page, because the starting page is one term of the sum and nothing has been trained to write over it. Trained rounds learn to push the notebook toward the word that comes next.

$$
p = \begin{array}{c} \begin{matrix} \text{the} & \text{cat} & \text{sat} & \text{dog} & \text{ran} & \langle\text{eot}\rangle \end{matrix} \\ \begin{bmatrix} 0.09 & 0.01 & 0.86 & 0 & 0.01 & 0.03 \end{bmatrix} \end{array}
$$

---

## Step 24 — Sampler: choose one token

### Why

One guest has to be seated next. Always picking the most probable produces loops; drawing from the full distribution eventually picks nonsense from the long tail of tiny probabilities. A truncation rule zeroes out the tail, the survivors are renormalised, and one guest is drawn at random. No learned parameters anywhere in this step.

### Operation

$$
\text{top-}k:\; \text{keep the } k \text{ largest } p_j \qquad\qquad \text{min-}p:\; \text{keep } \{\, j : p_j \ge p_{\min}\cdot \max_k p_k \,\}
$$

$$
\text{top-}p:\; \text{keep the smallest set } \mathcal{S} \text{ of the largest } p_j \text{ whose total reaches } p:\; \textstyle\sum_{j\in\mathcal{S}} p_j \ge p
$$

$$
\tilde p_j = \frac{p_j\,[\,j \text{ kept}\,]}{\sum_{k \text{ kept}} p_k}, \qquad t_{T+1} \sim \tilde p
$$

### Terms

- $t_{T+1}$ — the chosen id of the next token
- $\tilde p$ — the truncated, renormalised distribution actually drawn from
- $\sim$ — “drawn at random from the distribution”
- $k,\; p,\; p_{\min}$ — typical settings: $k = 40$ to $50$; $p = 0.9$ to $0.95$; $p_{\min} = 0.05$ to $0.1$; with $\tau = 0.7$ to $1.0$ for prose and $\tau = 0$ (greedy) for code or arithmetic

### If removed

Drawing from the untruncated $p$ gives fluent text for a sentence or two, then one unlikely word derails it and the model follows the derailment. Always taking the top guest ($k = 1$) never derails but soon repeats a phrase, because a phrase already in the text is slightly more likely each time it recurs.

### Example

With top-$k$, $k = 2$: keep “sat” and “the”, renormalise, draw. Most draws return “sat”:

$$
\tilde p = \begin{array}{c} \begin{matrix} \text{the} & \text{cat} & \text{sat} & \text{dog} & \text{ran} & \langle\text{eot}\rangle \end{matrix} \\ \begin{bmatrix} 0.09 & 0 & 0.91 & 0 & 0 & 0 \end{bmatrix} \end{array}, \qquad t_4 \sim \tilde p \;\longrightarrow\; t_4 = 2 \;(\text{sat}) \text{ with probability } 0.91
$$

---

## Step 25 — Next round: append and repeat

### Why

A new person sits down in the next chair, and the whole meeting, all $L$ rounds, is held again from the embedding lookup down, until the end-of-text guest is drawn or a length limit is reached. Every word in a generated text was produced by one full pass through this diagram.

### Operation

$$
(t_1, \dots, t_T) \;\leftarrow\; (t_1, \dots, t_T,\, t_{T+1}), \qquad T \;\leftarrow\; T + 1
$$

### Terms

- $\leftarrow$ — “is replaced by”

### Example

$$
(0, 1, 2) \;\leftarrow\; (0, 1, 2, 2), \qquad T = 4, \qquad \text{next pass sees: the cat sat sat}
$$
