# minidiffusion — walkthrough

The link between the M11 chapter and the code. The chapter explains each mechanism once; this file
says where each mechanism lives, what each function takes and returns, and why it was written the
way it was. Read a file with this document open beside it. `README.md` is the runbook.

Later modules extend this file; they do not replace it.

## Conventions used everywhere

- **Levels** are integers $t = 0, \dots, T$. Index 0 is the clean picture: every schedule table has
  `beta[0] = 0` and `abar[0] = 1`, so "move to level 0" needs no special case in any sampler.
- **Flow time** $\tau \in [0, 1]$: 0 clean, 1 pure smudge (step 20).
- **Shapes.** A batch is `(B, ...)`: `(B, 4)` for the toy, `(B, 2)` for moons, `(B, 1, 28, 28)` for
  digits. Every squared norm sums over all non-batch dimensions (`_sumsq`), matching the chapter's
  $\|\cdot\|^2$; the loss is then averaged over the batch. A digit's zero-apprentice loss is therefore
  about 784, not 1.
- **A predictor** is any callable `f(x, t, y) -> tensor shaped like x`. The trained networks, the
  exact denoiser `ideal_eps` and the exact velocity `ideal_velocity` all fit it, so every sampler
  runs on any of them. That is how the tests drive the samplers with the perfect apprentice.
- **Slips.** `y` is a LongTensor of class indices; `-1` (`NULL_LABEL`) is the null slip $\varnothing$.
- **Precision.** Schedules are stored in float64 and every lookup is cast on the CPU to the dtype of
  the tensor it multiplies, then moved to its device (MPS has no float64).

## File-to-step table

| File | Chapter steps | Role |
|---|---|---|
| `minidiffusion/data.py` | 1 | the piles and the $[-1, 1]$ rescaling |
| `minidiffusion/minidiffusion.py` | 3–6, 9–18, 20–22 | every mechanism |
| `minidiffusion/train.py` | 13, 14, 18 (label dropout) | the training loop and the model builder |
| `minidiffusion/evaluate.py` | 12, 15–18, 21–22 (exercised); metrics are infrastructure | one subcommand per stage, the traced pass |
| `minidiffusion/explore.py` | 1, 5 (printed); the rest is infrastructure | looking at data and schedules |
| `minidiffusion/gates.py` | — | Stage 4–7 gates; infrastructure |
| `tests/test_schedule.py` | 1–5 | Stage 1 gate |
| `tests/test_objective.py` | 9–11, 13, 22 | Stage 2 gate |
| `tests/test_ideal.py` | 12, 17, 20, 38 | Stage 2 gate |
| `tests/test_samplers.py` | 15, 16, 18, 21 | Stage 3 gate |
| `tests/test_equivalence.py` | 22 | Stage 3 gate |
| `tests/test_models.py` | 13, 14, 18 | Stage 4 gate |

Not built, by design (the chapter says so): latent diffusion's autoencoder (step 19), text
encoders (step 17), the diffusion transformer (step 13 describes it; `TinyUNet` is the U-Net
branch), distillation (step 23), video and audio (steps 24–25), and the autoregressive image family
(step 26).

---

## `minidiffusion/data.py` — step 1

**`to_unit_range(p)`** — stored pixels $p \in \{0..255\}$ → $x = 2p/255 - 1$. Input any shape,
output float32 same shape. *Step 1.* Why $[-1, 1]$ and not $[0, 1]$: the smudge is centred on 0, so
centring the pictures makes $x_T \approx \varepsilon$ a fair stand-in for "no picture".

**`toy_pair(dtype=float64)`** — returns the pile `(2, 4)`, rows $a = (1, 1, -1, -1)$ "top bright" and
$b = (1, -1, 1, -1)$ "left bright", and labels `(0, 1)`. *Step 1.* float64 by default so the tests
can check the chapter's numbers to three decimals with no float32 drift.

**`toy_training_example(dtype=float64)`** — returns $(x_0 = a,\ t = 2,\ \bar\varepsilon)$, with
$\bar\varepsilon = (\sqrt{0.12}\,\varepsilon_1 + \sqrt{0.4}\,\varepsilon_2)/\sqrt{0.52}$ computed exactly from
step 2's two draws. *Step 4.* Design: the chapter displays $\bar\varepsilon$ to three decimals but
computes every later number from the exact value; feeding the display back in drifts the third
decimal of results such as $\varepsilon^*$ and the losses, so tests and evaluations take it from here.

**`two_moons(n, noise=0.06, seed=0)`** — `(n, 2)` points on two interleaved half-circles plus
Gaussian jitter, and their labels. Infrastructure, taught nowhere. Why a 2-D pile: samples can be
compared with the data by eye (`out/nfe_sweep.png`) and by a distance, so sampler differences that
are invisible in the toy become measurable. Held-out sets use other seeds.

**`load_digits(source, root, train)`** — `(N, 1, 28, 28)` in $[-1, 1]$ and labels. `"mnist"` reads
torchvision's MNIST (downloaded on first use); `"sklearn"` takes scikit-learn's bundled 8×8 digits,
rescales 0..16 to 0..255, resizes to 28×28 bilinearly, and splits 80/20 by index. *Step 1* for the
rescaling; the rest is infrastructure. Why the sklearn path exists: the build container cannot
download MNIST, and every code path of Stage 7 must have run before delivery.

**`load_pile(name, ...)`** — one entry point used by `train.py`: `toy | moons | mnist | sklearn-digits`.
Infrastructure.

**`batches(x, labels, batch_size, seed)`** — endless random batches drawn with replacement, indices
made on the CPU and moved to the data's device. Infrastructure. With replacement because the
chapter's loop draws "a batch of $B$ pictures" independently each step; epochs play no role.

---

## `minidiffusion/minidiffusion.py` — the mechanisms

### Infrastructure helpers (taught nowhere)

- **`pick_device(prefer=None)`** — `cuda` → `mps` → `cpu`, or the named device.
- **`_per_example(v, x)`** — reshapes a scalar or `(B,)` tensor to `(B, 1, ..., 1)` so it broadcasts
  against `x`; casts on the CPU first.
- **`_levels(t, x)`** — any level input (int, float, tensor) → LongTensor `(B,)`.
- **`_sumsq(d)`** — $\|d\|^2$ per example → `(B,)`.

### Steps 3–5: the schedule

**`Schedule(betas, kind)`** — holds `beta`, `alpha = 1 - beta`, `abar = cumprod(alpha)` for levels
0..T (index 0 prepended). **`Schedule.snr()`** returns $\bar\alpha_t/(1-\bar\alpha_t)$ (*step 5*).
**`Schedule.at(name, t, x)`** gathers a table at the levels `t` shaped to broadcast against `x`.
Design: one object carries all per-level tables so every function takes `sched` and a level, and
nothing recomputes cumulative products.

**`make_schedule(kind, T=1000, ...)`** — *steps 3 and 5.*
`"toy"`: $\beta = (0.2, 0.4, 0.6, 0.8)$, $T = 4$. `"linear"`: $\beta$ evenly spaced from $10^{-4}$ to
0.02. `"cosine"`: $\bar\alpha_t = f(t)/f(0)$ with $f(t) = \cos^2\!\big(\tfrac{t/T + s}{1 + s}\cdot\tfrac{\pi}{2}\big)$,
$s = 0.008$; per-level $\beta_t = 1 - \bar\alpha_t/\bar\alpha_{t-1}$ clipped at 0.999, then $\bar\alpha$
recomputed from the clipped $\beta$. The recomputation matters only at the last level: $f(T) = 0$
would make $\beta_T = 1$; the clip leaves $\bar\alpha_{1000} = 2.4 \times 10^{-9}$, the chapter's value.

**`forward_step(x_prev, t, sched, eps)`** — $x_t = \sqrt{1-\beta_t}\,x_{t-1} + \sqrt{\beta_t}\,\varepsilon$.
*Step 3.* Used only by the tests and the chapter's two-step example: training never chains steps.

**`q_sample(x0, t, sched, eps)`** — $x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\varepsilon$.
`x0` and `eps` `(B, ...)`, `t` int or `(B,)`. *Step 4.* This is the one forward-process function
training uses: one jump per example, any level.

### Steps 6, 9, 10: the reverse step

**`posterior(x0, xt, t, sched)`** → `(mu_tilde, beta_tilde)`. *Step 9.*
$\tilde\mu = \frac{\sqrt{\bar\alpha_{t-1}}\beta_t}{1-\bar\alpha_t}x_0 + \frac{\sqrt{\alpha_t}(1-\bar\alpha_{t-1})}{1-\bar\alpha_t}x_t$,
$\tilde\beta = \frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\beta_t$. Used by the tests to prove step 10's
identity; the samplers use its $\tilde\beta$ as the ancestral spread.

**`p_mean_from_eps(xt, t, eps_hat, sched)`** — $\mu_\theta = \big(x_t - \frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\hat\varepsilon\big)/\sqrt{\alpha_t}$.
*Steps 6 and 10.* `tests/test_objective.py` checks that with the true $\varepsilon$ it equals
$\tilde\mu$ exactly, and that the gap for any $\hat\varepsilon$ is the fixed multiple of
$\hat\varepsilon - \varepsilon$ the chapter derives.

### Steps 11, 14, 18: the loss

**`drop_labels(y, p_uncond, generator)`** — each label replaced by `-1` with probability `p_uncond`.
*Step 18 (training half).* Random numbers drawn on the CPU so a seed gives the same run on any device.

**`loss_eps(model, x0, sched, t=None, eps=None, y=None, p_uncond=0, generator=None)`** → scalar.
Draws $t \sim \mathcal{U}\{1..T\}$ and $\varepsilon \sim \mathcal{N}(0, I)$ per example unless given,
forms $x_t$ by `q_sample`, returns the batch mean of $\|\varepsilon - \varepsilon_\theta(x_t, t, y)\|^2$.
*Steps 11 and 14.* Optional `t` and `eps` exist so the tests can evaluate the chapter's single
training example exactly (2.579 for the zero apprentice). The level is passed to the network as a
float so the same network class serves the flow objective's continuous $\tau$.

### Step 12: the exact denoiser

**`pile_posterior(x, signal, noise_var, pile, mask=None)`** → `(w (B, N), mean (B, d))`. *Step 12.*
$w_n = \operatorname{softmax}_n\!\big(-\|x - \text{signal}\cdot x^{(n)}\|^2 / (2\,\text{noise\_var})\big)$,
mean $= \sum_n w_n x^{(n)}$. This is the "attention over the pile" of step 12: the query is the
smudged picture, the keys and values are the pile pictures. Design: one function for both
coordinate systems — diffusion calls it with $(\sqrt{\bar\alpha_t}, 1-\bar\alpha_t)$, flow with
$(1-\tau, \tau^2)$. `mask` restricts the pile to each example's slip.

**`_label_mask(y, labels, B, device)`** — the `(B, N)` mask for slips; null slips see the whole
pile. *Step 17.*

**`ideal_eps(x, t, sched, pile, labels=None, y=None)`** — $\varepsilon^* = (x_t - \sqrt{\bar\alpha_t}\,\mathbb{E}[x_0 \mid x_t])/\sqrt{1-\bar\alpha_t}$.
Any input shape; flattened internally. *Steps 12 and 17.* The perfect apprentice for a finite pile:
it is what any network trained to the loss floor converges to, so Stage 4 measures a trained
network against it, and the tests and Stage 3 drive every sampler with it.

### Step 13: the network

**`timestep_embedding(t, dim, max_period=10000)`** → `(B, dim)`. *Step 13.* Interleaved
$(\sin t\omega_0, \cos t\omega_0, \sin t\omega_1, \dots)$ with $\omega_j = 10000^{-2j/(2k)}$, $k = $ `dim/2`.
Interleaved (not all sines then all cosines) so `dim = 4` reproduces the chapter's
$(0.909, -0.416, 0.020, 1.000)$; any fixed order is equivalent for a learned network.

**`_Conditioning(emb_dim, out_dim, num_classes, time_scale)`** — embedding → `Linear → SiLU → Linear`,
plus a learned vector per class with one extra row for the null slip. *Steps 13 and 17.*
`forward(t, y, B, device)` → `(B, out_dim)`. `time_scale` multiplies $t$ before embedding: 1 for
integer levels, 1000 for flow time, so both span the same frequencies. SiLU is the activation
$x \cdot \sigma(x)$, a smooth relative of the ReLU; any smooth activation would do here.

**`MLPDenoiser(dim, hidden=256, depth=3, emb_dim=64, num_classes=None, dropout=0, time_scale=1)`** —
*step 13* for vectors. `forward(x, t, y)`: project `x` to `hidden`, then `depth` residual blocks
$h \leftarrow h + \text{block}(h + c)$ where $c$ is the conditioning vector, then project back.
Design decisions: (1) the conditioning enters every block, the vector analogue of "the embedding of
$t$ is added inside every stage"; (2) residual (skip) connections around every block; (3) the output
layer starts at zero, so the untrained apprentice outputs exactly zero and its first loss is the
zero apprentice's ($d$ in expectation), as in step 14's example.

**`_ResBlock(cin, cout, cdim, dropout)`** — *step 13.* Norm → SiLU → 3×3 convolution, add the
projected conditioning, norm → SiLU → dropout → 3×3 convolution, plus a skip (1×1 convolution when
channel counts differ). The norm is **group normalisation**: M2's layer normalisation applied
separately to groups of 8 channels per picture, the standard choice for convolutional networks
trained at small batch. Dropout here is step 14's.

**`_Attention2d(ch, heads=4)`** — *step 13.* Self-attention among all $H \times W$ positions of a feature
map, four heads, no causal mask (a picture has no reading order), residual. Used only at 7×7 (49
positions), as step 13 places attention at the low resolutions.

**`TinyUNet(in_ch=1, ch=32, num_classes=None, dropout=0.1, emb_dim=64, time_scale=1)`** — *step 13*
for 28×28 pictures. Down: 28 → 14 → 7 with stride-2 convolutions; middle: block, attention, block at
7×7; up: 7 → 14 → 28 by nearest-neighbour doubling then a convolution; each up stage concatenates
the matching down stage's output (the skip connections). Output convolution zero-initialised.
815,969 parameters with `num_classes=10`. Why so small: it trains on the Mac in minutes and still has
every part step 13 names.

### Step 14: weight averaging

**`EMA(model, decay=0.9999, warmup=True)`** — `update(model)` applies
$\theta_{\text{EMA}} \leftarrow \gamma\,\theta_{\text{EMA}} + (1-\gamma)\,\theta$; `.model` is the averaged
copy that every evaluation samples from; `state_dict`/`load_state_dict` for checkpoints. *Step 14.*
Design decision: with `warmup`, update $n$ uses $\min(\gamma, (1+n)/(10+n))$. At $\gamma = 0.9999$ the
random initial weights would otherwise keep $e^{-1}$ of their influence for 10,000 steps, which
ruins short runs; after about $10^5$ steps the two rules coincide. The short runs in Stages 4–6 also
set $\gamma = 0.999$ (half-life 693 steps).

### Step 18: guidance

**`guided_eps(model, x, t, y=None, scale=None)`** — $\tilde\varepsilon = \varepsilon_u + s(\varepsilon_c - \varepsilon_u)$.
*Step 18.* Runs the conditional and the null-slip prediction as one batch of $2B$, as production
does. With no slip or `scale=None` it is a single plain call. It is linear in the network output, so
the flow sampler uses it unchanged for velocities.

### Steps 15–16: the samplers

**`level_sequence(T, steps=None)`** — the levels visited: all of $T..0$, or `steps + 1` evenly spaced
integers (e.g. $T = 1000$, 4 steps → 1000, 750, 500, 250, 0). Shared by both diffusion samplers so
"NFE $k$" means the same levels for each.

**`sample_ancestral(model, sched, x_T, steps=None, y=None, guidance_scale=None, noises=None, generator=None, return_path=False)`**
→ `x_0` (and the path). *Step 15.* For each pass $t \to s$: $a = \bar\alpha_t/\bar\alpha_s$,
$b = 1 - a$, mean $= (x_t - b\,\hat\varepsilon/\sqrt{1-\bar\alpha_t})/\sqrt a$, then add
$\sqrt{\tilde\beta}\,z$ with $\tilde\beta = \frac{1-\bar\alpha_s}{1-\bar\alpha_t}b$, except on the last pass.
For the full chain $s = t - 1$, so $a = \alpha_t$, $b = \beta_t$ and this is step 15's formula
exactly. With fewer passes it is the same rule on a shorter chain: by step 4, the jump from level $s$
to level $t$ is itself one Gaussian step with "$\alpha$" $= \bar\alpha_t/\bar\alpha_s$, so steps 9 and 15
apply with $s$ in place of $t - 1$. This is what lets Stage 5 compare ancestral sampling against
the deterministic samplers at equal calls. `noises` lets the tests replay the chapter's draws.

**`sample_ddim(model, sched, x_T, steps=None, y=None, guidance_scale=None, return_path=False)`**
→ `x_0` (and the path). *Step 16.* $\hat x_0 = (x_t - \sqrt{1-\bar\alpha_t}\,\hat\varepsilon)/\sqrt{\bar\alpha_t}$,
$x_s = \sqrt{\bar\alpha_s}\,\hat x_0 + \sqrt{1-\bar\alpha_s}\,\hat\varepsilon$. No clipping of $\hat x_0$:
the chapter's sampler has none, and Stage 5's NFE-1 smear (division by $\sqrt{\bar\alpha_{1000}} = 0.0063$)
is left visible on purpose.

### Steps 20–22: flow matching

**`fm_interpolate(x0, eps, tau)`** — $x_\tau = (1-\tau)x_0 + \tau\varepsilon$. *Step 20.*

**`loss_fm(model, x0, tau=None, eps=None, y=None, p_uncond=0, generator=None)`** → scalar.
$\tau \sim \mathcal{U}(0, 1)$, batch mean of $\|v_\theta(x_\tau, \tau, y) - (\varepsilon - x_0)\|^2$. *Step 20.*
Uniform $\tau$, not step 23's logit-normal: the plain objective, so that step 22's weighting
identity is the only difference from `loss_eps`.

**`ideal_velocity(x, tau, pile, labels=None, y=None)`** — $v^* = (x_\tau - \mathbb{E}[x_0 \mid x_\tau])/\tau$,
the posterior from `pile_posterior` with signal $1 - \tau$ and variance $\tau^2$. *Step 20* (and step
38's action flow in the tests).

**`sample_euler(model, x1, steps=None, y=None, guidance_scale=None, taus=None, return_path=False)`**
→ `x_0`. $x_{\tau'} = x_\tau + (\tau' - \tau)\,v_\theta(x_\tau, \tau)$ from $\tau = 1$ to 0, equal steps
unless an explicit grid is given. *Step 21.* The explicit grid exists for `test_equivalence.py`,
which runs Euler on exactly the $\tau$ values matching a DDIM chain's levels.

**`eps_to_velocity(x_t, eps_hat, abar_t)`** → `(y, tau, v_hat)`. *Step 22.* $a = \sqrt{\bar\alpha_t}$,
$b = \sqrt{1-\bar\alpha_t}$; $y = x_t/(a+b)$, $\tau = b/(a+b)$, $\hat x_0 = (x_t - b\hat\varepsilon)/a$,
$\hat v = \hat\varepsilon - \hat x_0$. The change of coordinates under which one DDIM step is one
Euler step.

---

## `minidiffusion/train.py` — step 14

**`build_model(cfg, sample_shape, num_classes)`** — `MLPDenoiser` for vectors, `TinyUNet` for
pictures; flow models get `time_scale=1000`; `num_classes` only when `--conditional`. *Step 13.*

**`schedule_for(cfg)`** — the forward schedule for an $\varepsilon$ model; `None` for flow (the straight
path needs no table). *Steps 5, 20.*

**`train(**overrides)`** → `dict(model, ema, sched, cfg, history, num_classes)`. *Step 14.* Each step:
a batch, `loss_eps` or `loss_fm` (with label dropout when conditional), backward, Adam step, EMA
update; every `log_every` steps prints the window's mean loss and steps per second. Recipe exactly
as the chapter's table: Adam $\beta = (0.9, 0.999)$, no weight decay, constant learning rate (2e-4 by
default), no warmup, no decay, no gradient clipping, batch in pictures. Two random streams (batch
indices; levels/smudges/label dropout) are seeded separately so changing the batch size does not
change which smudges a given step draws.

**`save_checkpoint(run, path)`**, **`load_checkpoint(path, device, use_ema=True)`** — infrastructure.
Loading returns the EMA weights by default, because the averaged copy is what generates (step 14).

**`main(argv)`** — the command line; every flag maps to a `DEFAULTS` key. Infrastructure.

---

## `minidiffusion/evaluate.py`

Infrastructure (taught nowhere; evaluation is M7's subject):

- **`sliced_wasserstein(a, b, n_proj=256, seed=0)`** — project both clouds onto 256 random unit
  directions, sort each projection, root-mean-square of the sorted gaps. Zero for identical
  distributions up to sampling error; 0.037 between two independent 5,000-point draws of the moons.
- **`nearest_label(points, ref_x, ref_y)`** — label of and distance to each point's nearest reference
  point; decides "which moon did this sample land on".
- **`DigitClassifier`**, **`train_classifier(source, ...)`** — a two-convolution classifier trained on
  the digits' training split with light input noise, used only to score generated digits.
- **`_fmt`**, **`_plot_samples`**, **`main`** — formatting, the Stage 5 figure, the command line.

Stage drivers (each exercises chapter mechanisms; none adds one):

- **`run_toy_canon()`** — Stage 3: every sampler on `ideal_eps`/`ideal_velocity` from the shared start;
  prints the chapter's tables of steps 15, 16, 18, 21, 22.
- **`check_toy_model(ckpt)`** — Stage 4: the trained apprentice against `ideal_eps` at the training
  example, on 200,000 fresh draws of the loss, and on DDIM landing fractions from the same sheets.
- **`nfe_sweep(eps_ckpt, flow_ckpt, nfes)`** — Stage 5: ancestral, DDIM and Euler at equal network calls.
- **`guidance_2d(ckpt, scales)`** — Stage 6: on-moon fraction, shape distance, off-data distance per scale.
- **`digits_eval(ckpt, source, ...)`** — Stage 7: DDIM 50 passes with guidance per scale, classifier
  agreement, saturation, sample grids.
- **`trace(ckpt)`** — Stage 8: the traced pass below.

## `minidiffusion/explore.py`, `minidiffusion/gates.py`

Infrastructure for looking (`explore_toy`, `explore_moons`, `explore_digits`, `explore_schedules`,
`save_grid`, `_save_scatter`, `main`) and for the Stage 4–7 gates (`gate`, `stage4`–`stage7`,
`main`). They print chapter quantities (step 1's blur table, step 5's schedule table) but implement
no mechanism.

## `tests/`

Each test name ends with the step it checks; each assertion carries the chapter's number. Helpers:
`_x2` builds the training example; `_RandomNet` is a fixed random smooth function standing in for
any trained $\varepsilon$-network, so the equivalence is shown to hold for every predictor, not only the
perfect one.

---

## The traced pass

One input — the chapter's training example: picture $a$ at level 2 with smudge $\bar\varepsilon$ — walked
through every function in dependency order, with the trained toy checkpoint of Stage 4. Output of
`python -m minidiffusion.evaluate trace --ckpt ckpt/toy_eps.pt` (measured), annotated.

```
data.to_unit_range       stored pixels [255.0, 255.0, 0.0, 0.0] -> [1.0, 1.0, -1.0, -1.0]
```
`data.py::to_unit_range`. A 2×2 picture whose top row is white and bottom row black, stored as
bytes, becomes $a$. Shape `(4,)` → `(4,)`.

```
data.toy_pair            x0 = a, shape (1, 4) [1.0, 1.0, -1.0, -1.0]
make_schedule('toy')     abar[1..4] = [0.8, 0.48, 0.192, 0.0384]
```
`data.py::toy_pair` gives the pile `(2, 4)`; row 0 is the clean picture, batch of 1.
`data.py::toy_training_example` supplies the exact $\bar\varepsilon$ built from step 2's two draws.
`make_schedule("toy")` builds the per-level tables; level 2 keeps 48% of the picture's power.

```
q_sample(t=2, eps_bar)   x2 = (0.487, 0.599, 0.343, -1.158)
```
`q_sample`: $0.6928 \cdot a + 0.7211 \cdot \bar\varepsilon$, one jump. `(1, 4)`.

```
posterior                mu_tilde = (0.833, 0.867, -0.586, -1.033) beta_tilde = 0.1538
```
`posterior`: the exact reverse step given the answer — the target of step 9, equal to the
chapter's $\tilde\mu_2$.

```
timestep_embedding(2, 4) (0.909, -0.416, 0.020, 1.000) (the network itself uses width 64 )
MLPDenoiser.cond         conditioning vector shape (1, 128), first 3 (0.067, 0.330, -0.256)
MLPDenoiser.inp          hidden shape (1, 128)
  block 0                hidden norm 6.091
  block 1                hidden norm 9.565
  block 2                hidden norm 16.757
```
`timestep_embedding` at width 4 is the chapter's vector; the trained network uses width 64, which
`_Conditioning` maps to a 128-number conditioning vector. `MLPDenoiser.inp` lifts the 4 pixels to
128 hidden numbers; each of the three residual blocks adds the conditioning and its own correction.

```
MLPDenoiser.out          eps_hat = (-0.293, 0.530, 0.793, -0.653)
ideal_eps                eps*    = (-0.286, 0.515, 0.792, -0.645)
loss_eps (this example)  0.8494   (exact optimum here: 0.832; zero net: 2.579)
```
The output projection returns 4 numbers. The trained apprentice has learned the hedged answer
$\varepsilon^*$ (computed independently by `ideal_eps`, step 12), not the true smudge; its loss on this
example sits just above the irreducible 0.832.

```
p_mean_from_eps          mu_theta = (0.838, 0.394, -0.125, -1.027)
```
`p_mean_from_eps`: the apprentice's reverse mean. It differs from $\tilde\mu$ above in pixels 2 and 3
by exactly the step-10 multiple of the prediction error there — the hedge between $a$ and $b$.

```
sample_ddim(steps=4)     from x4 (0.300, 1.100, -0.700, 0.400) -> (1.001, 0.999, -0.995, -1.004)
```
`sample_ddim` with the trained network: four passes from the chapter's shared start land within
0.005 of $a$, as the perfect apprentice does exactly (step 16's table).

```
eps_to_velocity          y4 = (0.255, 0.935, -0.595, 0.340), tau4 = 0.833, v_hat = (-0.918, 0.676, -0.219, 1.639)
fm_interpolate(0.510)    x_tau = (0.344, 0.424, 0.243, -0.819)
ideal_velocity           v* = (-1.286, 0.187, 1.120, 0.355)
```
`eps_to_velocity` rewrites the level-4 point and the network's prediction in flow coordinates
(step 22). `fm_interpolate` at $\tau = 0.510$ gives $x_2/1.414$, the same picture rescaled, and
`ideal_velocity` the perfect velocity there, the chapter's $v^*$ (step 20).
