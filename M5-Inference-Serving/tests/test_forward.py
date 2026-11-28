"""M5 Stage 2 gate: forward_step over a ragged batch gives the same logits as
model.forward on each row's full sequence, within 1e-5 — for prefill, decode,
a mixed pass, a chunked prompt, and rows that leave and join — in multi-head and
grouped-query configurations.  Plus a sensitivity check, so the test cannot
pass for the wrong reason: a token rotated for the wrong position changes its logits.
Run: python -m pytest tests/test_forward.py -q"""
import pytest
import torch

from model import Config, MiniGPT
from serve.forward import ContiguousKVCache, check_against_model, forward_step

TOL = 1e-5


def _model(g, norm="pre"):
    torch.manual_seed(0)
    cfg = Config(vocab_size=512, d_model=48, n_layers=3, n_heads=4, n_kv_heads=g, d_ff=96, context=64,
                 norm_placement=norm)
    return MiniGPT(cfg).eval()


def _ref(m, seq):
    return m(torch.tensor([seq]))[0][0]                  # (len, V)


@pytest.mark.parametrize("g", [4, 2, 1])                  # multi-head, grouped-query, multi-query
def test_prefill_rows_of_different_lengths(g):
    m = _model(g)
    seqs = [torch.randint(0, 511, (n,)).tolist() for n in (5, 12, 1, 30)]
    cache = ContiguousKVCache(m.cfg, max_seqs=4)
    outs = forward_step(m, cache, list(enumerate(seqs)), all_logits=True)
    for s, lg in zip(seqs, outs):
        assert lg.shape == (len(s), 512)
        assert (lg - _ref(m, s)).abs().max().item() < TOL


@pytest.mark.parametrize("g", [4, 2])
def test_decode_mixed_chunked_join_and_leave(g):
    m = _model(g)
    torch.manual_seed(1)
    seqs = {i: torch.randint(0, 511, (n,)).tolist() for i, n in enumerate((9, 3, 17))}
    cache = ContiguousKVCache(m.cfg, max_seqs=3)
    # pass 0: rows 0 and 1 prefill; row 2 sends only the first chunk of its prompt (step 20)
    out = forward_step(m, cache, [(0, seqs[0]), (1, seqs[1]), (2, seqs[2][:8])])
    for i, n in ((0, 9), (1, 3), (2, 8)):
        assert (out[[0, 1, 2].index(i)] - _ref(m, seqs[i][:n])[-1]).abs().max().item() < TOL
    nxt = {i: int(out[k].argmax()) for k, i in enumerate((0, 1))}
    # pass 1: rows 0 and 1 decode one token each while row 2 sends the rest of its prompt
    for i in (0, 1):
        seqs[i].append(nxt[i])
    out = forward_step(m, cache, [(0, [nxt[0]]), (2, seqs[2][8:]), (1, [nxt[1]])])
    for k, i in enumerate((0, 2, 1)):
        assert (out[k] - _ref(m, seqs[i])[-1]).abs().max().item() < TOL
    # row 1 finishes and leaves; a new row 3 takes its region and prefills beside two decodes
    cache.free(1)
    seqs[3] = torch.randint(0, 511, (6,)).tolist()
    for i, k in ((0, 0), (2, 1)):
        seqs[i].append(int(out[k].argmax()))
    out = forward_step(m, cache, [(0, [seqs[0][-1]]), (3, seqs[3]), (2, [seqs[2][-1]])])
    for k, i in enumerate((0, 3, 2)):
        assert (out[k] - _ref(m, seqs[i])[-1]).abs().max().item() < TOL
    assert cache.region[3] == 1                          # the freed region was reused


def test_post_norm_placement():
    m = _model(2, norm="post")
    assert check_against_model(m, [[3, 4, 5, 6], [7], [8, 9, 10]], decode_steps=3, verbose=False) < TOL


def test_full_schedule_helper_multi_head_and_gqa():
    for g in (4, 2):
        m = _model(g)
        rows = [torch.randint(0, 511, (n,)).tolist() for n in (20, 4, 11)]
        assert check_against_model(m, rows, decode_steps=5, join_at=2, verbose=False) < TOL


def test_per_row_positions_matter():
    """M2's single shared offset would give a row's new token another row's
    position.  Here one decode token is rotated as if it sat at position 20
    instead of 9 (its slot and keys untouched): its logits change, so the
    checks above are sensitive to positions and cannot pass by accident."""
    class WrongPosition(ContiguousKVCache):
        lie = 0
        def length(self, seq_id):
            return super().length(seq_id) + self.lie

    m = _model(4)
    seq = torch.randint(0, 511, (10,)).tolist()
    right_cache, wrong_cache = ContiguousKVCache(m.cfg, max_seqs=1), WrongPosition(m.cfg, max_seqs=1)
    for c in (right_cache, wrong_cache):
        forward_step(m, c, [(0, seq[:9])])
    right = forward_step(m, right_cache, [(0, seq[9:])])[0]
    wrong_cache.lie = 11                                 # position 9 + 11 = 20, as another row's offset
    wrong = forward_step(m, wrong_cache, [(0, seq[9:])])[0]
    assert (right - _ref(m, seq)[-1]).abs().max().item() < TOL
    assert (wrong - right).abs().max().item() > 1e-3


def test_context_overflow_is_an_error():
    m = _model(2)
    cache = ContiguousKVCache(m.cfg, max_seqs=1)
    forward_step(m, cache, [(0, [1] * 64)])
    with pytest.raises(AssertionError):
        forward_step(m, cache, [(0, [1])])
