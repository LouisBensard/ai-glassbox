"""M10 Stage 11 gate: the memory arithmetic (step 30), the adapter and its gradients (step 31),
the capacity rule (step 32), the training pairs and the training loop (step 33)."""
import re

import pytest

from app import finetune

torch = pytest.importorskip("torch")


def test_step30_and_31_tables():
    full = finetune.memory_estimate(int(0.6e9), 28, 1024, 2048)
    assert round(full["fixed"] / 1e9, 1) == 9.6 and round(full["act"] / 1e9, 1) == 2.0
    shapes = finetune.qwen3_shapes(1024, 16, 8, 128, 3072)
    assert shapes["q_proj"] == (1024, 2048) and shapes["down_proj"] == (3072, 1024)
    n = finetune.adapter_count(shapes, 16, 28)
    assert n == 10_092_544 and finetune.adapter_count(shapes, 16, 1) == 360_448
    lora = finetune.memory_estimate(int(0.6e9), 28, 1024, 2048, mode="lora", n_adapter=n)
    assert round(lora["total"] / 1e9, 1) == 3.4
    assert finetune.capacity_check(n, 45_000)["ok"] and not finetune.capacity_check(8, 45_000)["ok"]


def _toy_layer():
    W = torch.tensor([[.5, 0, .2, 0], [0, .5, 0, .2], [.2, 0, .5, 0], [0, .2, 0, .5]], dtype=torch.float64)
    lin = torch.nn.Linear(4, 4, bias=False).double()
    with torch.no_grad():
        lin.weight.copy_(W.T)
    lo = finetune.LoRALinear(lin, r=1, alpha=1)
    with torch.no_grad():
        lo.A.copy_(torch.tensor([[.5], [-.5], [.5], [.5]], dtype=torch.float64))
    return W, lo, torch.tensor([0.708, 0.657, 0.051, 0.253], dtype=torch.float64)


def test_step31_toy_gradients():
    W, lo, x = _toy_layer()
    y0 = lo(x).detach()
    assert torch.allclose(y0, x @ W) and [round(v, 3) for v in y0.tolist()] == [0.364, 0.379, 0.167, 0.258]
    target = y0 + torch.tensor([0, .3, 0, -.3], dtype=torch.float64)
    (0.5 * ((lo(x) - target) ** 2).sum()).backward()
    assert torch.allclose(lo.B.grad, torch.tensor([[0, -0.05325, 0, 0.05325]], dtype=torch.float64), atol=1e-9)
    assert torch.count_nonzero(lo.A.grad) == 0 and lin_frozen(lo)
    with torch.no_grad():
        lo.B -= 10 * lo.B.grad
    lo.A.grad = lo.B.grad = None
    loss = 0.5 * ((lo(x) - target) ** 2).sum()
    assert round(float(loss.detach()), 3) == 0.042
    loss.backward()
    assert [round(v, 3) for v in lo.A.grad[:, 0].tolist()] == [-0.155, -0.144, -0.011, -0.055]
    assert torch.allclose(lo.merged_weight().T, W + lo.s * lo.A @ lo.B)
    assert sum(p.numel() for p in lo.parameters() if p.requires_grad) == 8


def lin_frozen(lo) -> bool:
    return all(not p.requires_grad and p.grad is None for p in lo.base.parameters())


def test_adapter_gradients_match_the_derivation():
    """dL/dB = s (xA)ᵀ g and dL/dA = s xᵀ (g Bᵀ), on random sizes, batch of rows."""
    torch.manual_seed(0)
    lin = torch.nn.Linear(12, 7, bias=False).double()
    lo = finetune.LoRALinear(lin, r=3, alpha=6)
    with torch.no_grad():
        lo.B.normal_()
    x = torch.randn(5, 12, dtype=torch.float64)
    y = lo(x)
    g = torch.randn_like(y)
    (y * g).sum().backward()
    assert torch.allclose(lo.B.grad, lo.s * (x @ lo.A).T @ g)
    assert torch.allclose(lo.A.grad, lo.s * x.T @ (g @ lo.B.T))


def test_the_zero_start_and_what_breaks_without_it():
    torch.manual_seed(1)
    lin = torch.nn.Linear(6, 6).double()
    lo = finetune.LoRALinear(lin, r=2, alpha=4)
    x = torch.randn(3, 6, dtype=torch.float64)
    assert torch.allclose(lo(x), lin(x))                                   # B = 0: the model is unchanged before training
    with torch.no_grad():
        lo.A.zero_()                                                       # both zero: nothing ever trains
    lo(x).sum().backward()
    assert torch.count_nonzero(lo.A.grad) == 0 and torch.count_nonzero(lo.B.grad) == 0


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    pytest.importorskip("transformers")
    from app import corpus, data, smoke_models
    rows, led, _ = corpus.build(data.synthetic(400, 81), dict(source="synthetic"))
    p = smoke_models.make([r["text"] for r in rows], str(tmp_path_factory.mktemp("ft") / "m"))
    return rows, led, p["causal"]


def test_apply_lora_counts_and_freezes(tiny):
    _, _, path = tiny
    model, tok, dev = finetune.load_causal(path, "cpu")
    total = sum(p.numel() for p in model.parameters())
    n = finetune.apply_lora(model, r=4, alpha=8)
    c = model.config
    shapes = finetune.qwen3_shapes(c.hidden_size, c.num_attention_heads, c.num_key_value_heads, c.head_dim,
                                   c.intermediate_size)
    assert n == finetune.adapter_count(shapes, 4, c.num_hidden_layers)
    assert sum(p.numel() for p in model.parameters() if not p.requires_grad) == total


def test_pairs_are_disjoint_from_items_and_keyed_by_the_ledger(tiny):
    from app import items as items_mod
    from app.score import norm
    rows, led, _ = tiny
    its, _ = items_mod.generate(rows, led, "p", n_single=40, n_free=0)
    trained, untrained = finetune.split_records(its, "p")
    assert len(trained) == 20 and not set(trained) & set(untrained)
    fields = {i.truth_id: i.field for i in its}
    pairs = finetune.make_pairs(led, trained, fields, "p")
    assert {p["record_id"] for p in pairs} == set(trained)
    item_shapes = {re.sub(r"\{x\}", "", t) for ts in items_mod.TEMPLATES.values() for t in ts}
    pair_shapes = {re.sub(r"\{brand\}|\{product\}", "", t) for ts in finetune.PAIR_TEMPLATES.values() for t in ts}
    assert not item_shapes & pair_shapes                                   # disjoint templates (step 33)
    assert all(p["question"] != i.question for p in pairs for i in its)
    for p in pairs:                                                        # every answer reads back as the ledger's value
        assert norm(p["field"], p["answer"]) == led[p["record_id"]][p["field"]]
    per = {}
    for p in pairs:
        per.setdefault(p["record_id"], set()).add(p["field"])
    assert all(fields[r] in fs and len(fs) <= 3 for r, fs in per.items())


def test_training_loop_masks_the_prompt_and_lowers_the_loss(tiny, tmp_path):
    _, _, path = tiny
    model, tok, dev = finetune.load_causal(path, "cpu")
    finetune.apply_lora(model, r=8, alpha=16)
    ids, lab = finetune.encode_pair(tok, "What quantity of kettles did Corvane recall?", "About 18,500")
    n_prompt = sum(x == -100 for x in lab)
    assert 0 < n_prompt < len(ids) and lab[n_prompt:] == ids[n_prompt:]
    pairs = [dict(question=f"What quantity of item {i} did Brand recall?", answer=f"About {1000 + i:,}") for i in range(8)]
    log = finetune.train(model, tok, pairs, epochs=30, lr=5e-3, batch=8, device=dev, log_every=0)
    assert log[-1][1] < 0.5 * log[0][1]
    finetune.save_adapter(model, str(tmp_path / "ad"), dict(r=8, alpha=16, targets=list(finetune.TARGETS)))
    again, _, _ = finetune.load_causal(path, "cpu", str(tmp_path / "ad"))
    x = torch.tensor([ids])
    with torch.no_grad():
        assert torch.allclose(model(x).logits, again(x).logits, atol=1e-5)
    g = finetune.LocalGenerator(again, tok, dev, "tiny + adapter", max_new=8)
    t = g.complete("sys", [], [{"role": "user", "content": "Question: hi"}])
    assert t.usage["input_tokens"] > 0 and 0 < t.usage["output_tokens"] <= 8 and g.cost(t.usage) == 0.0
