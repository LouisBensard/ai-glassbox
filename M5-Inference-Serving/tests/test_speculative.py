"""M5 Stage 7 gate: speculative decoding at temperature 0 emits exactly the
target's greedy tokens, whatever the draft (a good one, a random one, and the
target itself); step 27's acceptance rule emits the target's distribution (a
chi-square test on the chapter's three-token toy, and a sampled end-to-end check);
step 28's formulas give the chapter's numbers; rollback leaves the cache consistent.
Run: python -m pytest tests/test_speculative.py -q"""
import torch

from model import Config, MiniGPT
from serve.engine import per_request_greedy
from serve.speculative import accept_reject, expected_tokens_per_iter, speculative_generate, walltime_factor


def _m(seed, layers, d=32):
    torch.manual_seed(seed)
    return MiniGPT(Config(vocab_size=96, d_model=d, n_layers=layers, n_heads=4, n_kv_heads=2, d_ff=2 * d,
                          context=96)).double().eval()


def test_greedy_is_exactly_target_greedy():
    target = _m(0, 3)
    for draft in (_m(1, 1), _m(2, 2, d=16), target):              # unrelated drafts, and a perfect one
        for seed in range(4):
            g = torch.Generator().manual_seed(seed)
            prompt = torch.randint(0, 95, (int(torch.randint(1, 20, (1,), generator=g)),), generator=g).tolist()
            want = per_request_greedy(target, prompt, 30, eot=95)
            got, st = speculative_generate(target, draft, prompt, 30, gamma=4, temperature=0.0, eot=95)
            assert got == want
            if draft is target:
                assert st["alpha"] == 1.0 and st["tokens_per_iter"] > 4.5   # every draft kept, plus the bonus


def test_acceptance_rule_emits_the_target_distribution():
    """The chapter's toy: p = (0.6, 0.3, 0.1), q = (0.4, 0.5, 0.1).  Draw from q, apply
    the rule, count what is emitted: chi-square against p, 2 degrees of freedom."""
    p = torch.tensor([0.6, 0.3, 0.1], dtype=torch.float64)
    q = torch.tensor([0.4, 0.5, 0.1], dtype=torch.float64)
    g = torch.Generator().manual_seed(0)
    n, counts, kept = 30_000, torch.zeros(3), 0
    for _ in range(n):
        x = int(torch.multinomial(q, 1, generator=g))
        ok, tok = accept_reject(p, q, x, g)
        counts[tok] += 1; kept += ok
    expected = p * n
    chi2 = float(((counts - expected) ** 2 / expected).sum())
    assert chi2 < 13.82, (chi2, counts)                          # the 0.999 quantile of chi-square(2)
    assert abs(kept / n - 0.8) < 0.01                             # acceptance = sum_x min(p, q) = 0.8


def test_sampled_first_token_matches_target():
    """End to end at temperature 1: the first speculative token after a prompt is a
    draw from the target's own next-token distribution (here over 4 likely tokens)."""
    target, draft = _m(0, 2), _m(5, 1)
    prompt = [3, 14, 15, 92, 65]
    with torch.no_grad():
        pt = target(torch.tensor([prompt]))[0][0, -1].softmax(-1).double()
    g = torch.Generator().manual_seed(1)
    n, counts = 3000, torch.zeros(96, dtype=torch.float64)
    for _ in range(n):
        out, _ = speculative_generate(target, draft, prompt, 2, gamma=3, temperature=1.0, generator=g)
        counts[out[1]] += 1                                       # the first token drawn by speculation
    # out[0] comes from the target's prefill; out[1] from speculation given out[0], so compare
    # the overall rate of the most likely second tokens with the target's mixture
    mix = torch.zeros(96, dtype=torch.float64)
    with torch.no_grad():
        for t0 in range(96):
            p2 = target(torch.tensor([prompt + [t0]]))[0][0, -1].softmax(-1).double()
            mix += pt[t0] * p2
    top = mix.argsort(descending=True)[:4]
    obs = torch.cat([counts[top], (n - counts[top].sum()).view(1)])
    exp = torch.cat([mix[top] * n, ((1 - mix[top].sum()) * n).view(1)])
    chi2 = float(((obs - exp) ** 2 / exp).sum())
    assert chi2 < 18.47, (chi2, obs, exp)                         # the 0.999 quantile of chi-square(4)


def test_formulas_reproduce_step_28():
    assert round(expected_tokens_per_iter(0.6, 4), 3) == 2.306
    assert round(walltime_factor(0.6, 4, 0.50), 2) == 0.77      # the Mac, overhead-bound
    assert round(walltime_factor(0.6, 4, 0.054), 2) == 1.90     # the H100 roofline floor
    assert expected_tokens_per_iter(1.0, 4) == 5.0 and round(walltime_factor(1.0, 4, 0.5), 2) == 1.67
