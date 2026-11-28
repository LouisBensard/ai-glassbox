"""M6 Stage 7 gate: the outcome verifier (chapter step 17)."""
import torch

from model import CONFIGS, Config, MiniGPT
from reasoning.orm import OutcomeVerifier, _batch, score_flops, train_orm
from reasoning.select import auc

CFG = Config(vocab_size=64, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=64, context=48)


def test_the_scalar_head_reads_the_last_real_position():
    torch.manual_seed(0)
    gen = MiniGPT(CFG).eval()
    v = OutcomeVerifier(gen).eval()
    t = 17                                            # a head equal to token 17's row of the output matrix ...
    with torch.no_grad():
        v.head.weight.copy_(gen.lm_head.weight[t:t + 1]); v.head.bias.zero_()
    seqs = [[1, 2, 3, 4, 5], [9, 8, 7], list(range(20))]
    X, last = _batch(seqs, 63, "cpu")
    with torch.no_grad():
        got = v(X, last)
        want = torch.stack([gen(torch.tensor([s]))[0][0, -1, t] for s in seqs])
    assert torch.allclose(got, want, atol=1e-5)       # ... reproduces token 17's logit: padding after `last` is unseen
    assert all(p.data_ptr() != q.data_ptr() for p, q in zip(v.blocks.parameters(), gen.blocks.parameters()))


def test_train_orm_learns_a_separable_label():
    torch.manual_seed(1)
    g = torch.Generator().manual_seed(1)
    data = []
    for i in range(600):                              # label: does the attempt end with token 5?
        s = torch.randint(10, 60, (12,), generator=g).tolist()
        y = i % 2
        data.append((s + ([5] if y else [6]), y))
    v = OutcomeVerifier(MiniGPT(CFG))
    train_orm(v, data[:500], "cpu", epochs=4, batch=32, peak_lr=3e-3, log_every=10_000)
    X, last = _batch([s for s, _ in data[500:]], 63, "cpu")
    with torch.no_grad():
        s = v(X, last).numpy()
    assert auc(s, [y for _, y in data[500:]]) > 0.95


def test_step17_scoring_flops():
    c = CONFIGS["s110m"]
    assert score_flops(c, 14, [18], shared_prompt=False) == 6_732_514_560      # one attempt, 32 positions, one pass
    assert score_flops(c, 14, [18] * 16) == 63_615_528_960                     # sixteen, the prompt computed once
