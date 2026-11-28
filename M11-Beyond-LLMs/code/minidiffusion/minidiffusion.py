"""minidiffusion: the M11 walk (steps 1-22) as code.

Every public function names the chapter step that teaches its mechanism.
Conventions used throughout:
  * Levels are integers t = 0..T. Index 0 is the clean picture: beta[0] = 0, abar[0] = 1.
  * Flow time tau is a float in [0, 1]: tau = 0 clean, tau = 1 pure smudge (step 20).
  * Pictures are flattened or not: any tensor of shape (B, ...) works; sums run over all
    non-batch dimensions.
  * A "predictor" is any callable f(x, t, y) -> tensor shaped like x. Trained networks,
    the exact denoiser (ideal_eps) and the exact velocity (ideal_velocity) all fit it.
  * Labels: y is a LongTensor of class indices; the value -1 means the null slip (step 18).
"""
import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

NULL_LABEL = -1


# ---------------------------------------------------------------- infrastructure
def pick_device(prefer=None):
    """cuda -> mps -> cpu, never hard-coded. Infrastructure, taught nowhere."""
    if prefer and prefer != "auto":
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _per_example(v, x):
    """Reshape a (B,) or scalar tensor so it broadcasts against x of shape (B, ...)."""
    v = torch.as_tensor(v, dtype=x.dtype) if not torch.is_tensor(v) else v
    v = v.to(dtype=x.dtype) if v.device.type == "cpu" else v  # cast on the CPU: MPS has no float64
    v = v.to(device=x.device, dtype=x.dtype)
    if v.dim() == 0:
        v = v.expand(x.shape[0])
    return v.reshape(-1, *([1] * (x.dim() - 1)))


def _levels(t, x):
    """Integer levels as a LongTensor of shape (B,) on x's device."""
    t = torch.as_tensor(t, device=x.device)
    if t.dim() == 0:
        t = t.expand(x.shape[0])
    return t.round().long()


def _sumsq(d):
    """Squared norm per example: sum over every non-batch dimension -> (B,)."""
    return d.pow(2).reshape(d.shape[0], -1).sum(1)


# ---------------------------------------------------------------- steps 3-5: schedule
class Schedule:
    """Per-level tables for levels 0..T (step 3's beta, step 4's alpha-bar, step 5's SNR).

    Stored in float64 so the tests can check the chapter's numbers to many digits; every
    lookup is cast to the dtype and device of the tensor it is applied to.
    """

    def __init__(self, betas, kind):
        betas = torch.as_tensor(betas, dtype=torch.float64)
        self.kind = kind
        self.T = int(betas.numel())
        self.beta = torch.cat([torch.zeros(1, dtype=torch.float64), betas])  # beta[0] = 0
        self.alpha = 1.0 - self.beta
        self.abar = torch.cumprod(self.alpha, 0)  # abar[0] = 1

    def snr(self):
        """Step 5: signal-to-noise ratio abar / (1 - abar) per level (index 0 is infinite)."""
        return self.abar / (1.0 - self.abar)

    def at(self, name, t, x):
        """Gather table `name` at levels t, shaped to broadcast against x."""
        idx = torch.as_tensor(t).detach().cpu()
        idx = (idx.expand(x.shape[0]) if idx.dim() == 0 else idx).round().long()
        return _per_example(getattr(self, name)[idx].to(x.dtype), x)  # gathered and cast on the CPU


def make_schedule(kind="linear", T=1000, beta_start=1e-4, beta_end=0.02, s=0.008, max_beta=0.999):
    """Steps 3 and 5. kind = "toy" (T=4, beta = 0.2..0.8), "linear" (DDPM, 1e-4 -> 0.02),
    or "cosine" (Nichol & Dhariwal: abar follows cos^2, offset s, per-level beta clipped
    at max_beta, abar then recomputed from the clipped betas)."""
    if kind == "toy":
        return Schedule([0.2, 0.4, 0.6, 0.8], "toy")
    if kind == "linear":
        return Schedule(torch.linspace(beta_start, beta_end, T, dtype=torch.float64), "linear")
    if kind == "cosine":
        steps = torch.arange(T + 1, dtype=torch.float64)
        f = torch.cos(((steps / T) + s) / (1 + s) * math.pi / 2) ** 2
        abar = f / f[0]
        betas = (1 - abar[1:] / abar[:-1]).clamp(max=max_beta)
        return Schedule(betas, "cosine")
    raise ValueError(f"unknown schedule kind {kind!r}")


# ---------------------------------------------------------------- step 3: one forward step
def forward_step(x_prev, t, sched, eps):
    """Step 3: x_t = sqrt(1 - beta_t) x_{t-1} + sqrt(beta_t) eps."""
    b = sched.at("beta", t, x_prev)
    return (1 - b).sqrt() * x_prev + b.sqrt() * eps


# ---------------------------------------------------------------- step 4: closed form
def q_sample(x0, t, sched, eps):
    """Step 4: x_t = sqrt(abar_t) x0 + sqrt(1 - abar_t) eps, in one jump from the clean picture."""
    ab = sched.at("abar", t, x0)
    return ab.sqrt() * x0 + (1 - ab).sqrt() * eps


# ---------------------------------------------------------------- step 9: forward posterior
def posterior(x0, xt, t, sched):
    """Step 9: q(x_{t-1} | x_t, x0) = N(mu_tilde, beta_tilde I). Returns (mu_tilde, beta_tilde).

    mu_tilde = sqrt(abar_{t-1}) beta_t / (1 - abar_t) * x0 + sqrt(alpha_t)(1 - abar_{t-1}) / (1 - abar_t) * x_t
    beta_tilde = (1 - abar_{t-1}) / (1 - abar_t) * beta_t
    """
    t = _levels(t, xt)
    ab_t = sched.at("abar", t, xt)
    ab_p = sched.at("abar", t - 1, xt)
    beta = sched.at("beta", t, xt)
    alpha = sched.at("alpha", t, xt)
    c0 = ab_p.sqrt() * beta / (1 - ab_t)
    ct = alpha.sqrt() * (1 - ab_p) / (1 - ab_t)
    var = (1 - ab_p) / (1 - ab_t) * beta
    return c0 * x0 + ct * xt, var


# ---------------------------------------------------------------- steps 6 and 10: reverse mean
def p_mean_from_eps(xt, t, eps_hat, sched):
    """Steps 6 and 10: mu_theta(x_t, t) = (x_t - beta_t / sqrt(1 - abar_t) * eps_hat) / sqrt(alpha_t)."""
    beta = sched.at("beta", t, xt)
    alpha = sched.at("alpha", t, xt)
    ab = sched.at("abar", t, xt)
    return (xt - beta / (1 - ab).sqrt() * eps_hat) / alpha.sqrt()


# ---------------------------------------------------------------- step 18 (training half): label dropout
def drop_labels(y, p_uncond, generator=None):
    """Step 18: replace each label by the null slip with probability p_uncond."""
    if y is None or p_uncond <= 0:
        return y
    u = torch.rand(y.shape, generator=generator, device="cpu").to(y.device)
    return torch.where(u < p_uncond, torch.full_like(y, NULL_LABEL), y)


# ---------------------------------------------------------------- step 11: the simplified loss
def loss_eps(model, x0, sched, t=None, eps=None, y=None, p_uncond=0.0, generator=None):
    """Steps 11 and 14: L_simple = mean over the batch of ||eps - eps_theta(x_t, t, y)||^2,
    with t ~ U{1..T} and eps ~ N(0, I) drawn per example unless given."""
    B = x0.shape[0]
    if t is None:
        t = torch.randint(1, sched.T + 1, (B,), generator=generator).to(x0.device)
    t = _levels(t, x0)
    if eps is None:
        eps = torch.randn(x0.shape, generator=generator, dtype=x0.dtype).to(x0.device)
    xt = q_sample(x0, t, sched, eps)
    pred = model(xt, t.to(x0.dtype), drop_labels(y, p_uncond, generator))
    return _sumsq(eps - pred).mean()


# ---------------------------------------------------------------- step 12: the exact denoiser
def pile_posterior(x, signal, noise_var, pile, mask=None):
    """Step 12: plausibility of each pile picture given a smudged x.

    x (B, d); signal, noise_var broadcastable to (B, 1); pile (N, d); mask (B, N) bool or None.
    w_n = softmax_n( -||x - signal * pile_n||^2 / (2 noise_var) ),  E[x0 | x] = sum_n w_n pile_n.
    Returns (w (B, N), mean (B, d)).
    """
    signal = torch.as_tensor(signal, dtype=x.dtype, device=x.device).reshape(-1, 1)
    noise_var = torch.as_tensor(noise_var, dtype=x.dtype, device=x.device).reshape(-1, 1)
    d2 = (x[:, None, :] - signal[:, :, None] * pile[None, :, :]).pow(2).sum(-1)  # (B, N)
    logits = -d2 / (2 * noise_var)
    if mask is not None:
        logits = logits.masked_fill(~mask, float("-inf"))
    w = torch.softmax(logits, dim=1)
    return w, w @ pile


def _label_mask(y, labels, B, device):
    """(B, N) mask restricting the pile to each example's slip; null slips see the whole pile."""
    if y is None or labels is None:
        return None
    y = torch.as_tensor(y, device=device).expand(B)
    m = labels.to(device)[None, :] == y[:, None]
    return m | (y[:, None] == NULL_LABEL)


def ideal_eps(x, t, sched, pile, labels=None, y=None):
    """Step 12 (and 17 with a slip): the best possible noise prediction for a finite pile,
    eps*(x_t) = (x_t - sqrt(abar_t) E[x0 | x_t]) / sqrt(1 - abar_t). Inputs flattened to (B, d)."""
    shape = x.shape
    x = x.reshape(shape[0], -1)
    pile = pile.reshape(pile.shape[0], -1).to(x)
    ab = sched.at("abar", t, x)  # (B, 1)
    _, m = pile_posterior(x, ab.sqrt(), 1 - ab, pile, _label_mask(y, labels, shape[0], x.device))
    return ((x - ab.sqrt() * m) / (1 - ab).sqrt()).reshape(shape)


# ---------------------------------------------------------------- step 13: the network
def timestep_embedding(t, dim, max_period=10000.0):
    """Step 13: (sin(t w_0), cos(t w_0), ..., sin(t w_{k-1}), cos(t w_{k-1})), w_j = max_period^(-2j/(2k)),
    k = dim / 2. t is a (B,) tensor (integer levels, or flow time already scaled); returns (B, dim)."""
    k = dim // 2
    j = torch.arange(k, dtype=torch.float32, device=t.device)
    w = max_period ** (-2 * j / (2 * k))
    ang = t.float()[:, None] * w[None, :]
    return torch.stack([ang.sin(), ang.cos()], dim=-1).reshape(t.shape[0], 2 * k)


class _Conditioning(nn.Module):
    """Step 13 + 17: level embedding through a small learned network, plus one learned vector
    per class (the extra last row is the null slip)."""

    def __init__(self, emb_dim, out_dim, num_classes, time_scale):
        super().__init__()
        self.emb_dim, self.time_scale = emb_dim, time_scale
        self.mlp = nn.Sequential(nn.Linear(emb_dim, out_dim), nn.SiLU(), nn.Linear(out_dim, out_dim))
        self.num_classes = num_classes
        self.cls = nn.Embedding(num_classes + 1, out_dim) if num_classes else None

    def forward(self, t, y, B, device):
        t = torch.as_tensor(t, device=device, dtype=torch.float32)
        if t.dim() == 0:
            t = t.expand(B)
        c = self.mlp(timestep_embedding(t * self.time_scale, self.emb_dim).to(self.mlp[0].weight.dtype))
        if self.cls is not None:
            if y is None:
                y = torch.full((B,), NULL_LABEL, device=device, dtype=torch.long)
            idx = torch.where(y < 0, torch.full_like(y, self.num_classes), y)
            c = c + self.cls(idx)
        return c


class MLPDenoiser(nn.Module):
    """Step 13 for vectors (toy pictures and 2-D points): input projection, residual blocks
    that each receive the conditioning vector, output projection initialised to zero so the
    untrained apprentice outputs exactly zero (step 14's example).

    time_scale: multiply t before embedding. 1 for integer levels; 1000 for flow time in [0, 1],
    so both cover the same frequency range of the embedding.
    """

    def __init__(self, dim, hidden=256, depth=3, emb_dim=64, num_classes=None, dropout=0.0, time_scale=1.0):
        super().__init__()
        self.cond = _Conditioning(emb_dim, hidden, num_classes, time_scale)
        self.inp = nn.Linear(dim, hidden)
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.SiLU(), nn.Dropout(dropout), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
            for _ in range(depth)
        )
        self.out = nn.Sequential(nn.SiLU(), nn.Linear(hidden, dim))
        nn.init.zeros_(self.out[1].weight)
        nn.init.zeros_(self.out[1].bias)

    def forward(self, x, t, y=None):
        c = self.cond(t, y, x.shape[0], x.device)
        h = self.inp(x)
        for blk in self.blocks:
            h = h + blk(h + c)  # skip connection around every block
        return self.out(h)


class _ResBlock(nn.Module):
    """Step 13: two 3x3 convolutions with the conditioning added between them; skip connection."""

    def __init__(self, cin, cout, cdim, dropout):
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(8, cin), nn.Conv2d(cin, cout, 3, padding=1)
        self.emb = nn.Linear(cdim, cout)
        self.n2, self.c2 = nn.GroupNorm(8, cout), nn.Conv2d(cout, cout, 3, padding=1)
        self.drop = nn.Dropout(dropout)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, c):
        h = self.c1(F.silu(self.n1(x)))
        h = h + self.emb(c)[:, :, None, None]
        h = self.c2(self.drop(F.silu(self.n2(h))))
        return self.skip(x) + h


class _Attention2d(nn.Module):
    """Step 13: self-attention over all pixels of a low-resolution feature map, no causal mask."""

    def __init__(self, ch, heads=4):
        super().__init__()
        self.norm, self.heads = nn.GroupNorm(8, ch), heads
        self.qkv, self.proj = nn.Conv2d(ch, 3 * ch, 1), nn.Conv2d(ch, ch, 1)

    def forward(self, x):
        B, C, H, W = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(B, 3, self.heads, C // self.heads, H * W).unbind(1)
        att = torch.softmax(q.transpose(-1, -2) @ k / math.sqrt(C // self.heads), dim=-1)  # (B, h, HW, HW)
        out = (att @ v.transpose(-1, -2)).transpose(-1, -2).reshape(B, C, H, W)
        return x + self.proj(out)


class TinyUNet(nn.Module):
    """Step 13 for 28x28 greyscale pictures: down path 28 -> 14 -> 7, attention at 7x7,
    up path 7 -> 14 -> 28 with a skip connection from each matching down stage."""

    def __init__(self, in_ch=1, ch=32, num_classes=None, dropout=0.1, emb_dim=64, time_scale=1.0):
        super().__init__()
        cdim = 4 * ch
        self.cond = _Conditioning(emb_dim, cdim, num_classes, time_scale)
        self.conv_in = nn.Conv2d(in_ch, ch, 3, padding=1)
        self.d1 = _ResBlock(ch, ch, cdim, dropout)                       # 28x28, skip s1
        self.down1 = nn.Conv2d(ch, ch, 3, stride=2, padding=1)           # -> 14
        self.d2 = _ResBlock(ch, 2 * ch, cdim, dropout)                   # 14x14, skip s2
        self.down2 = nn.Conv2d(2 * ch, 2 * ch, 3, stride=2, padding=1)   # -> 7
        self.d3 = _ResBlock(2 * ch, 2 * ch, cdim, dropout)               # 7x7, skip s3
        self.mid1 = _ResBlock(2 * ch, 2 * ch, cdim, dropout)
        self.mid_attn = _Attention2d(2 * ch)
        self.mid2 = _ResBlock(2 * ch, 2 * ch, cdim, dropout)
        self.u3 = _ResBlock(4 * ch, 2 * ch, cdim, dropout)               # cat(h, s3)
        self.up_attn = _Attention2d(2 * ch)
        self.up2 = nn.Conv2d(2 * ch, 2 * ch, 3, padding=1)               # after nearest x2 -> 14
        self.u2 = _ResBlock(4 * ch, 2 * ch, cdim, dropout)               # cat(h, s2)
        self.up1 = nn.Conv2d(2 * ch, 2 * ch, 3, padding=1)               # after nearest x2 -> 28
        self.u1 = _ResBlock(3 * ch, ch, cdim, dropout)                   # cat(h, s1)
        self.norm_out = nn.GroupNorm(8, ch)
        self.conv_out = nn.Conv2d(ch, in_ch, 3, padding=1)
        nn.init.zeros_(self.conv_out.weight)
        nn.init.zeros_(self.conv_out.bias)

    def forward(self, x, t, y=None):
        c = self.cond(t, y, x.shape[0], x.device)
        s1 = self.d1(self.conv_in(x), c)
        s2 = self.d2(self.down1(s1), c)
        s3 = self.d3(self.down2(s2), c)
        h = self.mid2(self.mid_attn(self.mid1(s3, c)), c)
        h = self.up_attn(self.u3(torch.cat([h, s3], 1), c))
        h = self.up2(F.interpolate(h, scale_factor=2, mode="nearest"))
        h = self.u2(torch.cat([h, s2], 1), c)
        h = self.up1(F.interpolate(h, scale_factor=2, mode="nearest"))
        h = self.u1(torch.cat([h, s1], 1), c)
        return self.conv_out(F.silu(self.norm_out(h)))


# ---------------------------------------------------------------- step 14: weight averaging
class EMA:
    """Step 14: theta_EMA <- gamma theta_EMA + (1 - gamma) theta. Samples come from self.model.

    With warmup=True the rate used at update n is min(gamma, (1 + n) / (10 + n)), so a short run
    is not dominated by the random initial weights (at gamma = 0.9999 they would otherwise keep
    about e^-1 of their weight for 10,000 steps)."""

    def __init__(self, model, decay=0.9999, warmup=True):
        self.model = copy.deepcopy(model).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.decay, self.warmup, self.n = decay, warmup, 0

    @torch.no_grad()
    def update(self, model):
        self.n += 1
        d = min(self.decay, (1 + self.n) / (10 + self.n)) if self.warmup else self.decay
        for pe, p in zip(self.model.parameters(), model.parameters()):
            pe.mul_(d).add_(p.detach(), alpha=1 - d)
        for be, b in zip(self.model.buffers(), model.buffers()):
            be.copy_(b)

    def state_dict(self):
        return {"model": self.model.state_dict(), "decay": self.decay, "n": self.n}

    def load_state_dict(self, sd):
        self.model.load_state_dict(sd["model"])
        self.decay, self.n = sd["decay"], sd["n"]


# ---------------------------------------------------------------- step 18: guidance
def guided_eps(model, x, t, y=None, scale=None):
    """Step 18: eps_u + s (eps_c - eps_u), run as one batch of two.
    scale None (or no slip): one plain call, model(x, t, y). Works for any prediction that is
    linear in the network output, so the flow sampler uses it for velocities too."""
    if y is None or scale is None:
        return model(x, t, y)
    t = torch.as_tensor(t, device=x.device, dtype=x.dtype)
    t = t.expand(x.shape[0]) if t.dim() == 0 else t
    y = torch.as_tensor(y, device=x.device).expand(x.shape[0])
    out = model(torch.cat([x, x]), torch.cat([t, t]), torch.cat([y, torch.full_like(y, NULL_LABEL)]))
    e_c, e_u = out.chunk(2)
    return e_u + scale * (e_c - e_u)


# ---------------------------------------------------------------- steps 15-16: samplers
def level_sequence(T, steps=None):
    """The decreasing levels a sampler visits: steps=None -> T, T-1, ..., 0; else steps+1 evenly
    spaced integers from T down to 0 (e.g. T=4, steps=2 -> [4, 2, 0])."""
    steps = T if steps is None else int(steps)
    if not 1 <= steps <= T:
        raise ValueError(f"steps must be in 1..{T}")
    return [int(round(v)) for v in torch.linspace(T, 0, steps + 1, dtype=torch.float64).tolist()]


@torch.no_grad()
def sample_ancestral(model, sched, x_T, steps=None, y=None, guidance_scale=None, noises=None,
                     generator=None, return_path=False):
    """Step 15. For each pass t -> s (s = t - 1 for the full chain):
        mu = (x_t - b / sqrt(1 - abar_t) * eps_hat) / sqrt(a),   x_s = mu + sqrt(beta_tilde) z,
    with a = abar_t / abar_s, b = 1 - a (exactly alpha_t, beta_t when s = t - 1), beta_tilde from
    step 9 with s in place of t - 1, and no fresh randomness on the last pass. NFE = passes.
    With steps < T this is the same rule on the shorter chain whose single jumps s -> t are,
    by step 4, Gaussian steps with alpha = abar_t / abar_s.
    noises: optional list of the fresh draws z, one per pass that adds randomness."""
    x, path = x_T.clone(), [x_T.clone()]
    levels = level_sequence(sched.T, steps)
    for i, (t, s) in enumerate(zip(levels[:-1], levels[1:])):
        e = guided_eps(model, x, torch.full((x.shape[0],), float(t), device=x.device, dtype=x.dtype), y, guidance_scale)
        ab_t, ab_s = float(sched.abar[t]), float(sched.abar[s])
        a = ab_t / ab_s
        b = 1 - a
        mean = (x - b / math.sqrt(1 - ab_t) * e) / math.sqrt(a)
        if s > 0:
            var = (1 - ab_s) / (1 - ab_t) * b
            z = noises[i] if noises is not None else torch.randn(x.shape, generator=generator, dtype=x.dtype).to(x.device)
            x = mean + math.sqrt(var) * z
        else:
            x = mean
        path.append(x.clone())
    return (x, path) if return_path else x


@torch.no_grad()
def sample_ddim(model, sched, x_T, steps=None, y=None, guidance_scale=None, return_path=False):
    """Step 16. For each pass t -> s:
        x0_hat = (x_t - sqrt(1 - abar_t) eps_hat) / sqrt(abar_t),  x_s = sqrt(abar_s) x0_hat + sqrt(1 - abar_s) eps_hat.
    Deterministic; NFE = steps (2 x steps with guidance)."""
    x, path = x_T.clone(), [x_T.clone()]
    levels = level_sequence(sched.T, steps)
    for t, s in zip(levels[:-1], levels[1:]):
        e = guided_eps(model, x, torch.full((x.shape[0],), float(t), device=x.device, dtype=x.dtype), y, guidance_scale)
        ab_t, ab_s = float(sched.abar[t]), float(sched.abar[s])
        x0_hat = (x - math.sqrt(1 - ab_t) * e) / math.sqrt(ab_t)
        x = math.sqrt(ab_s) * x0_hat + math.sqrt(1 - ab_s) * e
        path.append(x.clone())
    return (x, path) if return_path else x


# ---------------------------------------------------------------- step 20: flow matching
def fm_interpolate(x0, eps, tau):
    """Step 20: the straight path x_tau = (1 - tau) x0 + tau eps."""
    tau = _per_example(tau, x0)
    return (1 - tau) * x0 + tau * eps


def loss_fm(model, x0, tau=None, eps=None, y=None, p_uncond=0.0, generator=None):
    """Step 20: L_FM = mean over the batch of ||v_theta(x_tau, tau, y) - (eps - x0)||^2, tau ~ U(0, 1).
    The model receives tau itself; MLPDenoiser/TinyUNet(time_scale=1000) rescale it internally."""
    B = x0.shape[0]
    if tau is None:
        tau = torch.rand(B, generator=generator, dtype=x0.dtype).to(x0.device)
    tau = torch.as_tensor(tau, dtype=x0.dtype, device=x0.device).expand(B)
    if eps is None:
        eps = torch.randn(x0.shape, generator=generator, dtype=x0.dtype).to(x0.device)
    xt = fm_interpolate(x0, eps, tau)
    pred = model(xt, tau, drop_labels(y, p_uncond, generator))
    return _sumsq((eps - x0) - pred).mean()


def ideal_velocity(x, tau, pile, labels=None, y=None):
    """Step 20: v*(x_tau) = (x_tau - E[x0 | x_tau]) / tau, the posterior over the pile computed with
    signal scale 1 - tau and noise variance tau^2. Inputs flattened to (B, d)."""
    shape = x.shape
    x = x.reshape(shape[0], -1)
    pile = pile.reshape(pile.shape[0], -1).to(x)
    tau = _per_example(tau, x)  # (B, 1)
    _, m = pile_posterior(x, 1 - tau, tau ** 2, pile, _label_mask(y, labels, shape[0], x.device))
    return ((x - m) / tau).reshape(shape)


# ---------------------------------------------------------------- step 21: Euler sampler
@torch.no_grad()
def sample_euler(model, x1, steps=None, y=None, guidance_scale=None, taus=None, return_path=False):
    """Step 21: x_{tau'} = x_tau + (tau' - tau) v_theta(x_tau, tau), from tau = 1 (pure smudge) to 0.
    Equal steps of 1/steps unless an explicit decreasing grid `taus` (1 ... 0) is given. NFE = passes."""
    if taus is None:
        taus = torch.linspace(1, 0, int(steps) + 1, dtype=torch.float64).tolist()
    x, path = x1.clone(), [x1.clone()]
    for tau, nxt in zip(taus[:-1], taus[1:]):
        v = guided_eps(model, x, torch.full((x.shape[0],), float(tau), device=x.device, dtype=x.dtype), y, guidance_scale)
        x = x + (nxt - tau) * v
        path.append(x.clone())
    return (x, path) if return_path else x


# ---------------------------------------------------------------- step 22: change of coordinates
def eps_to_velocity(x_t, eps_hat, abar_t):
    """Step 22: rewrite a diffusion point and its smudge prediction in flow coordinates.
    a = sqrt(abar_t), b = sqrt(1 - abar_t); y = x_t / (a + b); tau = b / (a + b);
    x0_hat = (x_t - b eps_hat) / a; v_hat = eps_hat - x0_hat. Returns (y, tau, v_hat)."""
    abar_t = _per_example(abar_t, x_t)
    a, b = abar_t.sqrt(), (1 - abar_t).sqrt()
    x0_hat = (x_t - b * eps_hat) / a
    return x_t / (a + b), (b / (a + b)).reshape(-1), eps_hat - x0_hat
