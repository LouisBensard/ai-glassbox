# Transformer backward pass — one box per step

The companion to the forward pass, read after it. Training runs the forward pass on a sentence whose next words are known, grades every guess, and then runs this: the same steps in reverse order, from the grade back to the embedding table, producing a correction for every learned number. Each box: **why** the step's backward looks the way it does, told through the same meeting analogy (now a debrief); the **operation** with its shapes; every **term** that appears in it; and the running **example**, continuing the forward pass's toy numbers. Steps keep their forward numbers, so step 14 here reverses step 14 there. Steps where a learned matrix receives its correction are marked **Learned weights corrected**. The two skip connections are marked **Skip connection**. Part 2 is one block.

---

# Notation

## Symbols, conventions, and the analogy continued

### Why

Every box below reverses one box of the forward pass. The forward pass computed matrices; the backward pass computes, for each of them, a correction: a matrix of the same shape saying, entry by entry, which way that entry should have moved to make the prediction better. **The analogy**, continued: the debrief. After the meeting, the true next words are revealed and every person's guess is graded. The grades are then passed backwards through the meeting, one step at a time, last step first. Each step is told how its result should have been different. It works out how what it read should have been different, and passes that back to the step that wrote it. If it used learned habits (matrices), it also notes how each habit should change, and keeps that note. Nobody changes anything during the debrief. At the end, every habit changes at once, by a small step (Part 4).

### Operation

$$
\bar M_{tj} = \frac{\partial L}{\partial M_{tj}} \qquad \bar M \text{ has the same shape as } M
$$

$$
C = A\,B \;\Longrightarrow\; \bar A = \bar C\,B^{\top}, \quad \bar B = A^{\top}\bar C \qquad\qquad C = A + B \;\Longrightarrow\; \bar A = \bar C, \quad \bar B = \bar C
$$

### Terms

- $L$ — the loss: one number grading all the guesses (next box)
- $\bar M$ — “$M$-bar”, the correction for $M$ (its gradient). Entry $(t,j)$ says how fast $L$ rises when $M_{tj}$ alone is nudged up. Negative means raising that entry would have lowered the loss
- $C = AB$ — a step that multiplied by a matrix is reversed by multiplying the correction by that matrix transposed. The same rule gives the correction for a learned matrix: what each person read, times how their result should have changed, summed over people
- $C = A + B$ — an addition copies the correction to both inputs, unchanged. It does not split it
- $\text{read twice}$ — if a matrix was read by two steps, the corrections coming back from both are added
- $\text{passed back}$ — a correction for something a step read goes back to the step that wrote it
- $\text{kept}$ — a correction for a learned matrix is stored until the update in Part 4

### Example

The forward pass's toy, unchanged: $T = 3$, $d = 4$, $h = 2$ heads of $d_h = 2$, $d_{\mathrm{ff}} = 6$, $n_{\mathrm{vocab}} = 6$, one block. What is new is the answer key: the text is “the cat sat” followed by end-of-text, so the true next word is “cat” after “the”, “sat” after “cat”, and $\langle\mathrm{eot}\rangle$ after “sat”. Every correction below was also computed by PyTorch's automatic differentiation; the two agree to about 15 decimal places.

---

# Part 1 — The grade, then back through the output (steps 23 to 19)

## The grade: loss

### Why

In training the whole sentence is known in advance, so every seat is graded, not only the last: each person's guess for the word after them is scored by the probability they gave the true word. The grade is minus the log of that probability: $0$ for a certain, correct guess, large for a confident wrong one. The loss is the average grade over seats. Training uses steps 0.1 to 21, then step 23 with $\tau = 1$ on every row. Steps 22, 24 and 25 exist only at generation time.

### Operation

$$
P = \mathrm{softmax}_{\text{rows}}(Z) \in \mathbb{R}^{T\times n_{\mathrm{vocab}}}, \qquad L = -\frac{1}{T}\sum_{t=1}^{T} \ln P_{t,\,y_t}
$$

### Terms

- $y_t$ — the target: the guest number of the word that actually comes after seat $t$
- $P$ — step 23's probabilities, for every seat
- $P_{t,\,y_t}$ — the probability seat $t$ gave its true next word
- $\ln$ — the natural logarithm: $-\ln 1 = 0$, $-\ln 0.01 = 4.6$
- $L$ — the loss (called cross-entropy), in nats. Guessing every word equally scores $\ln n_{\mathrm{vocab}}$; a perfect model scores $0$

### Example

Targets $y = (1, 2, 5)$: cat, sat, $\langle\mathrm{eot}\rangle$. Each seat gives its own word about 88% and its target almost nothing: 0.008, 0.016, 0.029. The grades are $4.77$, $4.11$, $3.53$, and the loss is $L = 4.14$, worse than guessing all six words equally ($\ln 6 = 1.79$):

$$
P = \begin{array}{c} \begin{matrix} \text{the} & \text{cat} & \text{sat} & \text{dog} & \text{ran} & \langle\text{eot}\rangle \end{matrix} \\ \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} 0.881 & 0.008 & 0.031 & 0.071 & 0.003 & 0.006 \\ 0.048 & 0.894 & 0.016 & 0.021 & 0.007 & 0.014 \\ 0.085 & 0.015 & 0.864 & 0.001 & 0.005 & 0.029 \end{bmatrix} \end{array}
$$

$$
L = \tfrac{1}{3}\,(4.77 + 4.11 + 3.53) = 4.14
$$

---

## Step 23 — Softmax (backward)

### Why

The first correction, and the one everything else is built from. For each seat: push the true word's score up, and push every other word's score down, each by how wrong its probability was. A word given 0.9 when it was wrong gets a strong push down. A word already near 0 gets almost none. The true word gets pushed up by how far its probability fell short of 1.

### Operation

$$
\bar Z = \frac{1}{T}\,(P - Y) \in \mathbb{R}^{T\times n_{\mathrm{vocab}}}, \qquad \bar Z_{tj} = \frac{1}{T}\big(P_{tj} - [\,j = y_t\,]\big)
$$

### Terms

- $Y$ — the answer key: row $t$ is all zeros except a $1$ in column $y_t$
- $[\,j = y_t\,]$ — $1$ if guest $j$ is seat $t$'s true next word, otherwise $0$
- $\bar Z$ — the correction for the scores. Negative means “this score should have been higher”
- $\tfrac{1}{T}$ — from averaging the grades over seats

### Example

Row “the”: the true word “cat” gets $(0.008 - 1)/3 = -0.33$, a push up. The wrongly favoured “the” gets $0.881/3 = 0.29$, a push down. Every row sums to zero:

$$
\bar Z = \begin{array}{c} \begin{matrix} \text{the} & \text{cat} & \text{sat} & \text{dog} & \text{ran} & \langle\text{eot}\rangle \end{matrix} \\ \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} 0.29 & -0.33 & 0.01 & 0.02 & 0 & 0 \\ 0.02 & 0.30 & -0.33 & 0.01 & 0 & 0 \\ 0.03 & 0 & 0.29 & 0 & 0 & -0.32 \end{bmatrix} \end{array}
$$

---

## Step 21 — Output head (backward)

> **Learned weights corrected:** $W_E \;\text{(its second use)}$

### Why

Each score was a match between a seat's final brief and a guest's page. So the correction splits two ways. The brief is told which way it should have pointed: toward the page of the true next word, away from the pages it wrongly favoured. That is passed back. Each page is told which way it should move: toward the briefs of seats where its word was the answer, away from the briefs of seats where it was wrongly chosen. That is kept. Words that were neither answers nor favoured barely move.

### Operation

$$
\bar{\tilde X} = \bar Z\, W_E \qquad\qquad (T\times n_{\mathrm{vocab}})\,(n_{\mathrm{vocab}}\times d) = (T\times d)
$$

$$
\bar W_E^{\,\text{head}} = \bar Z^{\top}\, \tilde X \qquad\qquad (n_{\mathrm{vocab}}\times T)\,(T\times d) = (n_{\mathrm{vocab}}\times d)
$$

### Terms

- $\bar{\tilde X}$ — the correction for the final briefs; passed back to step 20
- $\bar W_E^{\,\text{head}}$ — the output head's part of the correction for $W_E$; kept, and added to the lookup's part at step 0.3
- $\text{row } j \text{ of } \bar W_E^{\,\text{head}}$ — $\sum_t \bar Z_{tj}\,\tilde x_t$: every seat's final brief, weighted by how wrong guest $j$'s score was at that seat

### Example

The page of “cat” gets the largest correction, $(0.08, -0.72, 0.48, -0.44)$: it should move toward the brief of seat “the”, where “cat” was the answer, and away from the brief of seat “cat”, where “cat” was wrongly favoured. The pages of “dog” and “ran” get almost nothing (no entry above $0.03$):

$$
\bar{\tilde X} = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} -0.03 & 0.61 & -0.64 & 0.05 \\ 0.64 & -0.62 & -0.05 & 0.02 \\ 0.07 & 0.63 & 0.59 & 0 \end{bmatrix}
$$

$$
\bar W_E^{\,\text{head}} = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \\ \text{dog} \\ \text{ran} \\ \langle\text{eot}\rangle \end{matrix}\;\begin{bmatrix} 0.27 & 0.49 & -0.19 & 0.04 \\ 0.08 & -0.72 & 0.48 & -0.44 \\ -0.64 & 0.61 & -0.15 & -0.01 \\ 0.03 & 0.03 & -0.01 & 0 \\ 0 & 0 & 0 & 0 \\ 0.25 & -0.41 & -0.13 & 0.41 \end{bmatrix}
$$

---

## Step 20 — Final normalise (backward)

> **Learned weights corrected:** $\gamma_f$

### Why

The final brief was the notebook rescaled to standard length. So the notebook's correction is the brief's correction, rescaled the same way, minus one part: the part that only asks for a longer or shorter notebook. Normalisation undoes any change of length, so that request could never be met, and it is removed. The gains $\gamma_f$ are corrected by whether turning each column's volume up would have helped.

### Operation

$$
\bar x^{(L)}_t = \frac{1}{r_t}\Big(g_t - \hat x_t \cdot \frac{1}{d}\sum_{j} g_{tj}\,\hat x_{tj}\Big), \qquad g_t = \bar{\tilde x}_t \odot \gamma_f, \qquad \bar\gamma_f = \sum_{t} \bar{\tilde x}_t \odot \hat x_t
$$

### Terms

- $r_t$ — the root mean square of notebook row $t$, saved from the forward pass
- $\hat x_t$ — that notebook row divided by $r_t$: standard length, before the gains
- $\hat x_t \cdot \tfrac{1}{d}\sum_j g_{tj}\hat x_{tj}$ — the part of the correction that would only change the row's length; subtracted
- $\mathrm{RMSNorm}^{\text{back}}$ — this whole operation; steps 13 and 1 reuse it
- $\bar\gamma_f$ — the correction for the final gains; kept

### Example

The toy has one block, so $X^{(L)} = X''$. Row lengths from the forward pass are $r = (1.34, 1.31, 1.23)$, so the corrections are divided by about $1.3$. The gains' correction is $\bar\gamma_f = (0.77, 2.20, 0.67, -0.01)$: column 2's gain should come down the most.

$$
\bar X'' = \mathrm{RMSNorm}^{\text{back}}\big(\bar{\tilde X}\big) = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} -0.26 & 0.03 & -0.28 & -0.05 \\ 0.19 & -0.32 & -0.22 & 0.27 \\ 0.21 & 0.26 & 0.40 & 0.26 \end{bmatrix}
$$

---

## Step 19 — Repeat (backward)

### Why

With $L$ rounds, the debrief of Part 2 is held $L$ times, last round first. Each round receives the correction for the notebooks it produced. It keeps the corrections for its own seven matrices and two gains, and passes the correction for the notebooks it received to the round before. Each round needs what it computed in the forward pass (its shares, triggers, row lengths), so all of that is kept in memory until its debrief. That is why training needs far more memory than generation.

### Operation

$$
\bar X^{(\ell - 1)} = \mathrm{Block}_{\ell}^{\text{back}}\big(\bar X^{(\ell)}\big), \qquad \ell = L,\, L - 1,\, \dots,\, 1
$$

### Terms

- $\bar X^{(\ell)}$ — the correction for the notebooks after round $\ell$
- $\mathrm{Block}_{\ell}^{\text{back}}$ — steps 18 to 1 below, run with round $\ell$'s matrices and saved values

### Example

The toy has one block, so $\bar X''$ from step 20 goes straight into step 18.

---

# Part 2 — One block, backwards (steps 18 to 1, repeated L times)

## Step 18 — Residual add (backward)

### Why

An addition passes the correction to both of its inputs, unchanged. One copy goes back through the desk work (steps 17 to 13). The other goes straight to the notebook $X'$, around the desk work. So whatever the desk work does to the correction, the notebook also receives it unaltered.

### Operation

$$
\bar F = \bar X'', \qquad \bar X'_{\text{skip}} = \bar X''
$$

### Terms

- $\bar F$ — the correction for the desk-work update; to step 17
- $\bar X'_{\text{skip}}$ — the copy that goes around the desk work; added at step 13

### If removed

The correction for round 1 would have to pass back through every round's desk work and consulting, being multiplied at each one. After a few dozen rounds it arrives as almost nothing, and the early rounds stop learning.

### Example

Both copies equal $\bar X''$:

$$
\bar F = \bar X'_{\text{skip}} = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} -0.26 & 0.03 & -0.28 & -0.05 \\ 0.19 & -0.32 & -0.22 & 0.27 \\ 0.21 & 0.26 & 0.40 & 0.26 \end{bmatrix}
$$

> **Skip connection:** this copy goes straight to step 13

---

## Step 17 — Down (backward)

> **Learned weights corrected:** $W_{\mathrm{down}}$

### Why

The update $F$ was the sum of the conclusions of the rules that fired. So each rule's conclusion (row $j$ of $W_{\mathrm{down}}$) is corrected only through the seats where that rule fired, in proportion to how strongly it fired. A rule that never fires never learns what to conclude. The correction for $H$ tells each rule, at each seat, whether its output there should have been larger or smaller.

### Operation

$$
\bar H = \bar F\, W_{\mathrm{down}}^{\top} \qquad\qquad (T\times d)\,(d\times d_{\mathrm{ff}}) = (T\times d_{\mathrm{ff}})
$$

$$
\bar W_{\mathrm{down}} = H^{\top}\,\bar F \qquad\qquad (d_{\mathrm{ff}}\times T)\,(T\times d) = (d_{\mathrm{ff}}\times d)
$$

### Terms

- $\bar H$ — the correction for the advice actually taken; to step 16
- $\bar W_{\mathrm{down}}$ — the correction for the rules' conclusions; row $j$ is $\sum_t H_{tj}\,\bar f_t$; kept

### Example

Rule 1 barely fired (its column of $H$ is $(0, 0.15, -0.07)$), so its conclusion gets almost no correction: $(0.01, -0.07, -0.06, 0.02)$. Rule 4 fired strongly on “the” ($2.86$), so its conclusion gets the largest: $(-0.77, 0.05, -0.85, -0.16)$.

$$
\bar W_{\mathrm{down}} = \begin{bmatrix} 0.01 & -0.07 & -0.06 & 0.02 \\ -0.09 & 0.63 & 0.34 & 0.38 \\ -0.20 & -0.29 & -0.43 & -0.25 \\ -0.77 & 0.05 & -0.85 & -0.16 \\ -0.27 & -0.20 & -0.45 & -0.20 \\ 0.08 & 0.11 & 0.16 & 0.10 \end{bmatrix}
$$

$$
\bar H = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} -0.13 & 0.02 & -0.14 & -0.02 & -0.12 & -0.16 \\ 0.09 & -0.16 & -0.11 & 0.13 & -0.07 & 0.02 \\ 0.10 & 0.13 & 0.20 & 0.13 & 0.23 & 0.33 \end{bmatrix}
$$

---

## Step 16 — Gated activation (backward)

### Why

$H$ was each rule's on/off times its advice. So the correction splits between the two. The advice is corrected only where its rule was on. The trigger is corrected in proportion to the advice it let through, times how sensitive the on/off was at that trigger value. A rule that was firmly off, or whose advice was zero, has nothing to learn from this sentence.

### Operation

$$
\bar U = \bar H \odot \mathrm{silu}(G), \qquad \bar G = \bar H \odot U \odot \mathrm{silu}'(G), \qquad \mathrm{silu}'(z) = \sigma(z)\,\big(1 + z\,(1 - \sigma(z))\big)
$$

### Terms

- $\bar U$ — the correction for the advice; to step 15
- $\bar G$ — the correction for the triggers; to step 14
- $\mathrm{silu}'(z)$ — the slope of $\mathrm{silu}$: about $0$ for very negative $z$, $0.5$ at $z = 0$, about $1$ for large positive $z$

### Example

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

## Step 15 — Up (backward)

> **Learned weights corrected:** $W_{\mathrm{up}}$

### Why

Each rule's way of forming advice (column $j$ of $W_{\mathrm{up}}$) is corrected by each seat's brief, times how that seat's advice should have changed. Step 16 gave near-zero advice corrections wherever a rule was off, so a rule refines its advice only from the seats it fired on. The brief also gets a correction, passed back to step 13.

### Operation

$$
\bar W_{\mathrm{up}} = \hat X'^{\top}\,\bar U \qquad (d\times T)\,(T\times d_{\mathrm{ff}}) = (d\times d_{\mathrm{ff}}), \qquad \bar{\hat X}{}'_{\text{up}} = \bar U\, W_{\mathrm{up}}^{\top} \qquad (T\times d)
$$

### Terms

- $\bar W_{\mathrm{up}}$ — the correction for how each rule forms advice; kept
- $\bar{\hat X}{}'_{\text{up}}$ — the brief's correction coming through the advice; to step 13

### Example

$$
\bar W_{\mathrm{up}} = \begin{bmatrix} 0.02 & -0.16 & -0.09 & -0.07 & -0.06 & 0.06 \\ -0.03 & 0.31 & 0.17 & -0.08 & 0.21 & -0.02 \\ -0.01 & 0.15 & -0.01 & 0.05 & 0.15 & -0.09 \\ 0.03 & -0.42 & -0.13 & 0.11 & -0.38 & 0.07 \end{bmatrix}
$$

$$
\bar{\hat X}{}'_{\text{up}} = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} 0.08 & -0.04 & 0.03 & 0.10 \\ -0.06 & -0.06 & 0.02 & -0.05 \\ 0.01 & 0.27 & 0.19 & 0.25 \end{bmatrix}
$$

---

## Step 14 — Gate (backward)

> **Learned weights corrected:** $W_{\mathrm{gate}}$

### Why

Each rule's trigger pattern (column $j$ of $W_{\mathrm{gate}}$) moves toward the briefs of seats where the rule should have fired more, and away from those where it should have fired less. This is how triggers are discovered: nobody writes “fire on animal subjects”. The pattern drifts, sentence after sentence, toward whatever made firing useful. The brief gets a second correction, also passed back to step 13.

### Operation

$$
\bar W_{\mathrm{gate}} = \hat X'^{\top}\,\bar G \qquad (d\times T)\,(T\times d_{\mathrm{ff}}) = (d\times d_{\mathrm{ff}}), \qquad \bar{\hat X}{}'_{\text{gate}} = \bar G\, W_{\mathrm{gate}}^{\top} \qquad (T\times d)
$$

### Terms

- $\bar W_{\mathrm{gate}}$ — the correction for the trigger patterns; kept
- $\bar{\hat X}{}'_{\text{gate}}$ — the brief's correction coming through the triggers; to step 13

### Example

Rule 3's trigger pattern gets the largest correction, $(0.14, -0.29, -0.27, 0.54)$, because at seat “sat” its trigger correction is the largest in $\bar G$: $-0.34$, against $0.18$ for the next largest.

$$
\bar W_{\mathrm{gate}} = \begin{bmatrix} 0.14 & 0.06 & 0.14 & -0.09 & 0.07 & -0.03 \\ -0.07 & 0.08 & -0.29 & 0.03 & -0.19 & 0.06 \\ 0.09 & 0.14 & -0.27 & 0.03 & -0.11 & 0.05 \\ -0.12 & -0.30 & 0.54 & 0.01 & 0.30 & -0.10 \end{bmatrix}
$$

$$
\bar{\hat X}{}'_{\text{gate}} = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} -0.01 & -0.01 & 0.01 & -0.02 \\ 0.07 & 0.04 & 0.03 & 0.03 \\ 0.22 & 0.10 & -0.56 & -0.06 \end{bmatrix}
$$

---

## Step 13 — Normalise (backward)

> **Learned weights corrected:** $\gamma'$

### Why

The brief $\hat X'$ was read twice, by the gate and by the up step, so its two corrections are added. The sum goes back through the normalisation as in step 20. Then the skip copy from step 18 is added: the notebook $X'$ receives the correction that came back through the desk work plus the one that went around it.

### Operation

$$
\bar{\hat X}{}' = \bar{\hat X}{}'_{\text{gate}} + \bar{\hat X}{}'_{\text{up}}, \qquad \bar X' = \mathrm{RMSNorm}^{\text{back}}\big(\bar{\hat X}{}'\big) + \bar X'_{\text{skip}}
$$

### Terms

- $\bar X'$ — the correction for the notebooks after consulting, from both paths; to step 12
- $\bar\gamma'$ — the correction for this step's gains, computed as in step 20; kept

### Example

Row “sat”: through the desk work $(0.17, 0.41, -0.27, 0.05)$, around it $(0.21, 0.26, 0.40, 0.26)$. The path around is as strong as the path through. $\bar\gamma' = (-0.02, 0.29, -0.27, -0.37)$.

$$
\bar{\hat X}{}' = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} 0.07 & -0.05 & 0.03 & 0.09 \\ 0.01 & -0.02 & 0.05 & -0.02 \\ 0.23 & 0.36 & -0.37 & 0.19 \end{bmatrix}
$$

$$
\bar X' = \mathrm{RMSNorm}^{\text{back}}\big(\bar{\hat X}{}'\big) + \bar X'_{\text{skip}} = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} -0.17 & 0.01 & -0.27 & 0.01 \\ 0.17 & -0.32 & -0.20 & 0.27 \\ 0.38 & 0.66 & 0.12 & 0.31 \end{bmatrix}
$$

---

## Step 12 — Residual add (backward)

### Why

As in step 18: the correction is copied, unchanged, to the consulting update $Y$ and to the notebooks $X$ the round started with, around the whole consultation.

### Operation

$$
\bar Y = \bar X', \qquad \bar X_{\text{skip}} = \bar X'
$$

### Terms

- $\bar Y$ — the correction for the consulting update; to step 11
- $\bar X_{\text{skip}}$ — the copy that goes around the consultation; added at step 1

### If removed

Same failure as step 18: every correction for earlier rounds would have to pass through the consultation too, shrinking at each round.

### Example

Both copies equal $\bar X'$ from step 13.

> **Skip connection:** this copy goes straight to step 1

---

## Step 11 — Output projection (backward)

> **Learned weights corrected:** $W_O$

### Why

Each conversation's translator (its rows of $W_O$) is corrected using only what that conversation collected, times how wrong the update was. The correction for $O$ is passed back, still one wide row per person, to be cut into conversations at step 10.

### Operation

$$
\bar O = \bar Y\, W_O^{\top} \qquad\qquad (T\times d)\,(d\times d) = (T\times d)
$$

$$
\bar W_O = O^{\top}\,\bar Y \qquad\qquad (d\times T)\,(T\times d) = (d\times d)
$$

### Terms

- $\bar O$ — the correction for all conversations' collected notes, side by side; to step 10
- $\bar W_O$ — the correction for the translators; rows 1–2 use only conversation 1's notes, rows 3–4 only conversation 2's; kept

### Example

$$
\bar W_O = \begin{bmatrix} 0.13 & 0.06 & -0.19 & 0.24 \\ -0.15 & -0.15 & -0.17 & -0.04 \\ 0.17 & 0.07 & 0.13 & 0.08 \\ -0.19 & -0.18 & 0.17 & -0.30 \end{bmatrix}
$$

$$
\bar O = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} -0.44 & 0.02 & -0.16 & -0.26 \\ -0.02 & -0.05 & -0.15 & 0.07 \\ 0.50 & 0.97 & 1.04 & 0.43 \end{bmatrix}
$$

---

## Step 10 — Concatenate heads (backward)

### Why

Laying the piles side by side is undone by cutting the correction back into one pile per conversation. No arithmetic.

### Operation

$$
\bar O = \big[\; \bar O_1 \;\big|\; \bar O_2 \;\big|\; \cdots \;\big|\; \bar O_h \;\big]
$$

### Terms

- $\bar O_i$ — the correction for what conversation $i$ collected; to step 9

### Example

Columns 1–2 go to conversation 1, columns 3–4 to conversation 2:

$$
\bar O_1 = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} -0.44 & 0.02 \\ -0.02 & -0.05 \\ 0.50 & 0.97 \end{bmatrix}\qquad \bar O_2 = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} -0.16 & -0.26 \\ -0.15 & 0.07 \\ 1.04 & 0.43 \end{bmatrix}
$$

---

## Step 9 — Head output (backward, per head, i = 1 to h)

### Why

Each person's collection was a weighted sum of notes. So two corrections come out. Each note is corrected by everyone who read it, weighted by the share each reader gave it. Each share is corrected by whether that note pointed the way the collection needed to move: a negative entry means reading more of that person would have helped.

### Operation

$$
\bar A_i = \bar O_i\, V_i^{\top} \quad (T\times T), \qquad \bar V_i = A_i^{\top}\,\bar O_i \quad (T\times d_h), \qquad (\bar A_i)_{ts} = \bar o^{(i)}_t \cdot v^{(i)}_s
$$

### Terms

- $\bar A_i$ — the correction for the attention shares; to step 8
- $\bar V_i$ — the correction for the notes; to step 5
- $(\bar A_i)_{ts}$ — how the loss would change if person $t$ gave more attention to person $s$

### Example

Row “sat” of $\bar A_1$ is $(0.74, -0.23, 0.23)$: more attention to “cat” would have helped, and less to “the” most of all. Entries above the diagonal are set to zero at step 8.

$$
\bar A_1 = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} -0.21 & -0.23 & 0.23 \\ -0.04 & 0.01 & -0.01 \\ 0.74 & -0.23 & 0.23 \end{bmatrix}\qquad \bar A_2 = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} 0.21 & 0.05 & 0.05 \\ 0.04 & -0.11 & -0.11 \\ -0.74 & 0.31 & 0.31 \end{bmatrix}
$$

$$
\bar V_1 = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} -0.39 & 0.11 \\ 0.35 & 0.66 \\ 0.09 & 0.17 \end{bmatrix}\qquad \bar V_2 = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} 0.13 & -0.08 \\ 0.08 & 0.12 \\ 0.52 & 0.22 \end{bmatrix}
$$

---

## Step 8 — Causal mask and softmax (backward, per head)

### Why

Shares must add up to 100%, so more attention to one person means less to others. The backward softmax turns “should have read more of $s$” into score corrections that respect this: each score's correction is its share, times its own correction minus the row's share-weighted average. A forbidden seat had share exactly $0$, so its correction is exactly $0$: nothing is ever learned through a forbidden pair.

### Operation

$$
(\bar S_i)_{ts} = (A_i)_{ts}\Big((\bar A_i)_{ts} - \sum_{k=1}^{T} (A_i)_{tk}\,(\bar A_i)_{tk}\Big)
$$

### Terms

- $\bar S_i$ — the correction for the raw scores of conversation $i$; to step 7
- $\sum_k (A_i)_{tk}(\bar A_i)_{tk}$ — the row's share-weighted average correction; subtracting it makes every row of $\bar S_i$ sum to zero

### Example

Row “the” is all zero: “the” can only attend to itself, and a 100% share cannot change. Every forbidden entry (above the diagonal) is $0$:

$$
\bar S_1 = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} 0 & 0 & 0 \\ -0.01 & 0.01 & 0 \\ 0.09 & -0.14 & 0.05 \end{bmatrix}\qquad \bar S_2 = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} 0 & 0 & 0 \\ 0.04 & -0.04 & 0 \\ -0.23 & 0.06 & 0.17 \end{bmatrix}
$$

---

## Step 7 — Scores (backward, per head)

### Why

A score was a question held against a badge. So a question moves toward the badges of people it should have scored higher, and away from those it should have scored lower. Each badge moves toward the questions of people who should have picked it more. Questions and badges learn from the same score sheet, from opposite sides.

### Operation

$$
\bar Q'_i = \frac{\bar S_i\, K'_i}{\sqrt{d_h}} \quad (T\times d_h), \qquad \bar K'_i = \frac{\bar S_i^{\top}\, Q'_i}{\sqrt{d_h}} \quad (T\times d_h)
$$

### Terms

- $Q'_i,\; K'_i$ — the questions and badges after the seat stamp of step 6: these are what step 7 compared
- $\bar Q'_i,\; \bar K'_i$ — their corrections; to step 6

### Example

Row “the” of both $\bar Q'_1$ and $\bar Q'_2$ is zero: the first seat has no choice of whom to consult, so its question never learns.

$$
\bar Q'_1 = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} 0 & 0 \\ -0.01 & 0 \\ 0.15 & -0.03 \end{bmatrix}\qquad \bar K'_1 = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} -0.10 & 0 \\ 0.16 & 0.01 \\ -0.05 & -0.01 \end{bmatrix}
$$

$$
\bar Q'_2 = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} 0 & 0 \\ 0.02 & 0 \\ 0.05 & 0.08 \end{bmatrix}\qquad \bar K'_2 = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} -0.24 & 0.09 \\ 0.08 & -0.03 \\ 0.16 & -0.06 \end{bmatrix}
$$

---

## Step 6 — Rotary position (backward)

### Why

The seat stamp was a rotation, which has no habits to learn and can be undone. So the correction is simply rotated back by the same angle, into the unstamped questions and badges. Seat $0$ was not rotated, so its correction passes unchanged.

### Operation

$$
\begin{bmatrix} \bar q_{t,1} \\ \bar q_{t,2} \end{bmatrix} = \begin{bmatrix} \cos(t\theta) & \sin(t\theta) \\ -\sin(t\theta) & \cos(t\theta) \end{bmatrix} \begin{bmatrix} \bar q'_{t,1} \\ \bar q'_{t,2} \end{bmatrix}, \qquad \text{same for } \bar K_i
$$

### Terms

- $\text{the matrix}$ — the forward rotation transposed, which is the rotation by the opposite angle
- $\bar Q_i,\; \bar K_i$ — the corrections for the unstamped questions and badges; to step 5

### Example

With $\theta = 1$ radian per seat: row “the” is rotated back by $0$, row “cat” by $1$ radian, row “sat” by $2$:

$$
\bar Q_1 = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} 0 & 0 \\ -0.01 & 0.01 \\ -0.09 & -0.12 \end{bmatrix}\qquad \bar K_1 = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} -0.10 & 0 \\ 0.09 & -0.13 \\ 0.02 & 0.05 \end{bmatrix}
$$

$$
\bar Q_2 = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} 0 & 0 \\ 0 & -0.02 \\ 0.05 & -0.08 \end{bmatrix}\qquad \bar K_2 = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} -0.24 & 0.09 \\ 0.01 & -0.08 \\ -0.12 & -0.12 \end{bmatrix}
$$

---

## Step 5 — Split into h heads (backward)

### Why

Undo the split: the conversations' corrections are placed side by side again. The notes' corrections come from step 9, since notes are neither scored nor stamped.

### Operation

$$
\bar Q = \big[\; \bar Q_1 \;\big|\; \cdots \;\big|\; \bar Q_h \;\big], \qquad \text{likewise } \bar K,\; \bar V
$$

### Terms

- $\bar Q,\; \bar K,\; \bar V$ — the corrections for the full questions, badges and notes; to steps 2, 3 and 4

### Example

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

## Step 4 — Values (backward)

> **Learned weights corrected:** $W_V$

### Why

The note-habit $W_V$ is corrected by each person's brief, times how their note should have changed. That change came from the people who read the note (step 9), so a note nobody read gets no correction. The brief gets a correction, passed back to step 1.

### Operation

$$
\bar W_V = \hat X^{\top}\,\bar V \qquad (d\times T)\,(T\times d) = (d\times d), \qquad \bar{\hat X}_V = \bar V\, W_V^{\top} \qquad (T\times d)
$$

### Terms

- $\bar W_V$ — the correction for the note-habit; kept
- $\bar{\hat X}_V$ — the brief's correction coming through the notes; to step 1

### Example

$$
\bar W_V = \begin{bmatrix} -0.13 & 0.60 & -0.31 & -0.18 \\ -0.65 & -0.38 & 0.57 & 0.01 \\ 0.82 & 0.72 & 0.48 & 0.42 \\ -0.04 & -0.94 & -0.73 & -0.25 \end{bmatrix}
$$

$$
\bar{\hat X}_V = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} -0.20 & 0.06 & 0.06 & -0.04 \\ 0.17 & 0.33 & 0.04 & 0.06 \\ 0.04 & 0.08 & 0.26 & 0.11 \end{bmatrix}
$$

---

## Step 3 — Keys (backward)

> **Learned weights corrected:** $W_K$

### Why

The badge-habit $W_K$ is corrected by each person's brief, times how their badge should have changed. That change came from the askers who scored it (step 7). The brief gets a second correction, passed back to step 1.

### Operation

$$
\bar W_K = \hat X^{\top}\,\bar K \qquad (d\times T)\,(T\times d) = (d\times d), \qquad \bar{\hat X}_K = \bar K\, W_K^{\top} \qquad (T\times d)
$$

### Terms

- $\bar W_K$ — the correction for the badge-habit; kept
- $\bar{\hat X}_K$ — the brief's correction coming through the badges; to step 1

### Example

$$
\bar W_K = \begin{bmatrix} -0.03 & -0.18 & -0.10 & 0.13 \\ -0.18 & 0.17 & -0.37 & 0.05 \\ 0.21 & -0.07 & 0.13 & -0.30 \\ -0.01 & 0.08 & 0.35 & 0.11 \end{bmatrix}
$$

$$
\bar{\hat X}_K = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} -0.12 & -0.22 & -0.17 & -0.05 \\ 0.01 & 0.16 & 0.05 & 0.11 \\ -0.11 & -0.02 & 0 & -0.02 \end{bmatrix}
$$

---

## Step 2 — Queries (backward)

> **Learned weights corrected:** $W_Q$

### Why

The question-habit $W_Q$ is corrected by each person's brief, times how their question should have changed (step 7). The first seat's question has no correction, so its brief adds nothing here. The brief gets a third correction, passed back to step 1.

### Operation

$$
\bar W_Q = \hat X^{\top}\,\bar Q \qquad (d\times T)\,(T\times d) = (d\times d), \qquad \bar{\hat X}_Q = \bar Q\, W_Q^{\top} \qquad (T\times d)
$$

### Terms

- $\bar W_Q$ — the correction for the question-habit; kept
- $\bar{\hat X}_Q$ — the brief's correction coming through the questions; to step 1

### Example

$$
\bar W_Q = \begin{bmatrix} 0.08 & 0.14 & -0.04 & 0.07 \\ -0.08 & -0.14 & 0.04 & -0.07 \\ -0.09 & -0.11 & 0.05 & -0.10 \\ 0.09 & 0.11 & -0.05 & 0.10 \end{bmatrix}
$$

$$
\bar{\hat X}_Q = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} 0 & 0 & 0 & 0 \\ -0.01 & 0.01 & 0.01 & 0 \\ 0.07 & -0.05 & -0.09 & 0 \end{bmatrix}
$$

---

## Step 1 — Normalise (backward)

> **Learned weights corrected:** $\gamma$

### Why

The brief $\hat X$ was read three times (questions, badges, notes), so its three corrections are added. The sum goes back through the normalisation as in step 20. Then the skip copy from step 12 is added. The result is the correction for the notebooks that entered the round.

### Operation

$$
\bar{\hat X} = \bar{\hat X}_Q + \bar{\hat X}_K + \bar{\hat X}_V, \qquad \bar X = \mathrm{RMSNorm}^{\text{back}}\big(\bar{\hat X}\big) + \bar X_{\text{skip}}
$$

### Terms

- $\bar X$ — the correction for the notebooks that entered the round; to step 0.4
- $\bar\gamma$ — the correction for step 1's gains, computed as in step 20; kept

### Example

$\bar\gamma = (-0.14, -0.64, 0.37, -0.17)$.

$$
\bar{\hat X} = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} -0.32 & -0.16 & -0.10 & -0.09 \\ 0.17 & 0.50 & 0.10 & 0.17 \\ -0.01 & 0.02 & 0.17 & 0.09 \end{bmatrix}
$$

$$
\bar X = \mathrm{RMSNorm}^{\text{back}}\big(\bar{\hat X}\big) + \bar X_{\text{skip}} = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} -0.42 & -0.08 & -0.44 & -0.15 \\ 0.45 & 0.08 & 0 & 0.34 \\ 0.40 & 0.66 & 0.27 & 0.42 \end{bmatrix}
$$

---

# Part 3 — Before the block, backwards (steps 0.4 to 0.1)

## Step 0.4 — Block input (backward)

### Why

For round 1, the notebooks that entered were the starting pages. With $L$ rounds, this is where the correction arrives after passing back through all of them. The skip copies of steps 18 and 12 in every round are why it still arrives at full strength.

### Operation

$$
\bar X^{(0)} = \bar X \;\text{ of round } 1
$$

### Terms

- $\bar X^{(0)}$ — the correction for the starting notebooks; to step 0.3

### Example

The toy has one round, so $\bar X^{(0)}$ is $\bar X$ from step 1.

---

## Step 0.3 — Embedding lookup (backward)

> **Learned weights corrected:** $W_E \;\text{(its first use)}$

### Why

The lookup copied each guest's page into their seat's notebook. Backwards, copying becomes adding: each seat's correction is added to the page it came from. Guests who were not seated get nothing from this path; a guest seated twice gets both corrections, added. Then $W_E$'s two corrections are added together: this one, and the one from the output head (step 21).

### Operation

$$
\big(\bar W_E^{\,\text{lookup}}\big)_{j,:} = \sum_{i \,:\, t_i = j} \bar X^{(0)}_{i,:}, \qquad \bar W_E = \bar W_E^{\,\text{head}} + \bar W_E^{\,\text{lookup}} \in \mathbb{R}^{n_{\mathrm{vocab}}\times d}
$$

### Terms

- $\sum_{i : t_i = j}$ — a sum over the seats holding guest $j$
- $\bar W_E$ — the full correction for the embedding table, from both of its uses; kept

### Example

“dog”, “ran” and $\langle\mathrm{eot}\rangle$ were not seated, so they get nothing from the lookup. $\langle\mathrm{eot}\rangle$ still gets $(0.25, -0.41, -0.13, 0.41)$ from the output head, because it was the answer after “sat”:

$$
\bar W_E^{\,\text{lookup}} = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \\ \text{dog} \\ \text{ran} \\ \langle\text{eot}\rangle \end{matrix}\;\begin{bmatrix} -0.42 & -0.08 & -0.44 & -0.15 \\ 0.45 & 0.08 & 0 & 0.34 \\ 0.40 & 0.66 & 0.27 & 0.42 \\ 0 & 0 & 0 & 0 \\ 0 & 0 & 0 & 0 \\ 0 & 0 & 0 & 0 \end{bmatrix}
$$

$$
\bar W_E = \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \\ \text{dog} \\ \text{ran} \\ \langle\text{eot}\rangle \end{matrix}\;\begin{bmatrix} -0.15 & 0.41 & -0.64 & -0.11 \\ 0.53 & -0.64 & 0.48 & -0.09 \\ -0.23 & 1.27 & 0.12 & 0.42 \\ 0.03 & 0.03 & -0.01 & 0 \\ 0 & 0 & 0 & 0 \\ 0.25 & -0.41 & -0.13 & 0.41 \end{bmatrix}
$$

---

## Steps 0.2 and 0.1 — Tokeniser and input text (backward)

### Why

Nothing to correct. Guest numbers are integers and cannot be nudged, and the guest list was fixed before training. The debrief ends at the embedding table.

### Operation

$$
\text{no correction}
$$

---

# Part 4 — The update

## Update: every habit changes a little

> **Learned weights corrected:** $\text{all of them}$

### Why

The debrief is over; every learned matrix and gain has its correction. Each one moves a small step against its correction, all at the same moment. Then the next sentence gets a fresh forward pass and a fresh debrief. The `minigpt` 20-million-parameter run does this 12,000 times. Real training uses AdamW (M2 §10), which scales each weight's step using a running average of its past corrections, but it starts from exactly these corrections.

### Operation

$$
W \;\leftarrow\; W - \eta\, \bar W \qquad \text{for every learned matrix and every gain}
$$

### Terms

- $\eta$ — the learning rate: the size of the step. Chosen, not learned
- $\leftarrow$ — “is replaced by”

### If removed

Nothing would ever change: the model would make the same guesses forever. With a step that is too large, the habits overshoot and the guesses get worse instead of better.

### Example

One step with $\eta = 0.5$ (large; it suits only this toy). The loss falls from $4.14$ to $1.02$. Seat “the” now gives “cat” $0.42$ (was $0.008$), and seat “sat” gives $\langle\mathrm{eot}\rangle$ $0.44$ (was $0.029$). Seat “cat” still prefers “cat” ($0.30$) to “sat” ($0.25$): one step is not enough. The step size matters: $\eta = 0.1$ gives $2.43$, $\eta = 1$ gives $1.71$, and $\eta = 2$ gives $3.54$, all lower than $4.14$ but none as low as $\eta = 0.5$.

$$
P_{\text{after}} = \begin{array}{c} \begin{matrix} \text{the} & \text{cat} & \text{sat} & \text{dog} & \text{ran} & \langle\text{eot}\rangle \end{matrix} \\ \begin{matrix} \text{the} \\ \text{cat} \\ \text{sat} \end{matrix}\;\begin{bmatrix} 0.35 & 0.42 & 0.12 & 0.03 & 0.01 & 0.06 \\ 0.29 & 0.30 & 0.25 & 0.01 & 0.01 & 0.14 \\ 0.09 & 0.08 & 0.36 & 0.01 & 0.02 & 0.44 \end{bmatrix} \end{array}
$$
