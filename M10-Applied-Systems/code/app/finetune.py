"""app/finetune.py — M10 Stage 11: the adapter, and the knowledge-injection experiment's training half
(chapter steps 30–33).

  memory_estimate()  step 30: 16 bytes per parameter + activations (full); 2 per frozen + 16 per adapter (LoRA)
  LoRALinear         step 31: y = xW + s (xA) B, W frozen, A small and random, B = 0
  apply_lora()       an adapter on every chosen projection of every block; returns the trainable count
  capacity_check()   step 32's rule of thumb: adapter parameters ≳ completion tokens
  make_pairs()       step 33's training set: ten paraphrases per field, three fields per trained record,
                     templates disjoint from the item set's
  train()            AdamW on the adapter only; the loss on the answer tokens only
  LocalGenerator     the course's interface (M8's Model.complete) over a local model, with or without
                     the adapter, so Stage 11's four cells run through the same scorer as everything else

Usage (from the repo root):
  python -m app.finetune memory                     # steps 30 and 31's tables
  python -m app.finetune toy                        # step 31's toy layer, through LoRALinear and autograd
  python -m app.finetune pairs --private app/private --corpus app_out --model Qwen/Qwen3-0.6B
  python -m app.finetune train --private app/private --model Qwen/Qwen3-0.6B
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time

from agent.models import Model, Turn

MODEL = "Qwen/Qwen3-0.6B"
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
R, ALPHA, LR = 16, 32, 2e-4        # rank, scale (s = α/r = 2), learning rate (~10x a full fine-tune's: step 32)


# -------------------------------------------------------------- step 30
def memory_estimate(N: int, L: int, d: int, tokens: int, *, mode: str = "full", n_adapter: int = 0,
                    frozen_bytes: float = 2) -> dict:
    """Bytes. Full: 16 N fixed state. LoRA: frozen_bytes per frozen weight + 16 per adapter
    parameter. Activations either way: tokens × L × 34 d (the backward pass runs through
    every layer to reach the adapters)."""
    act = tokens * L * 34 * d
    fixed = 16 * N if mode == "full" else frozen_bytes * N + 16 * n_adapter
    return dict(fixed=fixed, act=act, total=fixed + act)


def qwen3_shapes(hidden: int, heads: int, kv_heads: int, head_dim: int, intermediate: int) -> dict[str, tuple[int, int]]:
    """(d_in, d_out) of the seven projections in one Qwen3 block, in step 31's convention."""
    return {"q_proj": (hidden, heads * head_dim), "k_proj": (hidden, kv_heads * head_dim),
            "v_proj": (hidden, kv_heads * head_dim), "o_proj": (heads * head_dim, hidden),
            "gate_proj": (hidden, intermediate), "up_proj": (hidden, intermediate), "down_proj": (intermediate, hidden)}


def adapter_count(shapes: dict[str, tuple[int, int]], r: int, layers: int) -> int:
    return layers * sum(r * (a + b) for a, b in shapes.values())


# -------------------------------------------------------------- step 31
def _torch():
    import torch                                                            # noqa: PLC0415
    return torch


class _LoRABase:
    pass


def LoRALinear(base, r: int = R, alpha: float = ALPHA, init_std: float | None = None):
    """Wrap an nn.Linear. torch stores the weight as (d_out, d_in) and computes x Wᵀ, so step
    31's W is weight.T; A is (d_in, r) with small random values, B is (r, d_out) of zeros,
    and the base weight is frozen. Built by a factory so torch is imported only when used."""
    torch = _torch()

    class _LoRALinear(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.base = base
            for p in self.base.parameters():
                p.requires_grad_(False)
            d_in, d_out = base.in_features, base.out_features
            std = init_std if init_std is not None else 1 / math.sqrt(d_in)
            dev, dt = base.weight.device, base.weight.dtype
            self.A = torch.nn.Parameter(torch.randn(d_in, r, device=dev, dtype=dt) * std)
            self.B = torch.nn.Parameter(torch.zeros(r, d_out, device=dev, dtype=dt))
            self.s = alpha / r
            self.r = r

        def forward(self, x):
            return self.base(x) + self.s * ((x @ self.A) @ self.B)

        def merged_weight(self):
            """W' = W + s A B, in torch's (d_out, d_in) layout: merging makes the adapted
            layer cost exactly what the base layer costs."""
            return self.base.weight + self.s * (self.A @ self.B).T

    return _LoRALinear()


def apply_lora(model, r: int = R, alpha: float = ALPHA, targets=TARGETS, seed: int = 0) -> int:
    """Replace every named projection with its LoRA wrapper; freeze everything else.
    Returns the number of trainable parameters. A's random start is seeded, so a run repeats."""
    torch = _torch()
    torch.manual_seed(seed)
    for p in model.parameters():
        p.requires_grad_(False)
    for name, mod in list(model.named_modules()):
        for t in targets:
            child = getattr(mod, t, None)
            if isinstance(child, torch.nn.Linear):
                setattr(mod, t, LoRALinear(child, r, alpha))
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def adapter_state(model) -> dict:
    return {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items() if k.endswith((".A", ".B"))}


def save_adapter(model, out_dir: str, meta: dict) -> None:
    from safetensors.torch import save_file                                 # noqa: PLC0415
    os.makedirs(out_dir, exist_ok=True)
    save_file(adapter_state(model), os.path.join(out_dir, "adapter.safetensors"))
    json.dump(meta, open(os.path.join(out_dir, "adapter.json"), "w"), indent=1)


def load_adapter(model, out_dir: str) -> dict:
    from safetensors.torch import load_file                                 # noqa: PLC0415
    meta = json.load(open(os.path.join(out_dir, "adapter.json")))
    apply_lora(model, meta["r"], meta["alpha"], tuple(meta["targets"]))
    state = load_file(os.path.join(out_dir, "adapter.safetensors"))
    missing, unexpected = model.load_state_dict(state, strict=False)
    assert not unexpected and all(not k.endswith((".A", ".B")) for k in missing), "adapter does not fit this model"
    return meta


# -------------------------------------------------------------- step 32
def capacity_check(n_adapter: int, n_completion_tokens: int) -> dict:
    """[vendor rule of thumb] the adapter should have at least as many parameters as the
    training set has completion tokens; below that its learning falls away from full fine-tuning's."""
    return dict(n_adapter=n_adapter, n_completion_tokens=n_completion_tokens,
                ratio=n_adapter / max(1, n_completion_tokens), ok=n_adapter >= n_completion_tokens)


# -------------------------------------------------------------- step 33
# Training templates: the record's own brand and product name, phrasings no item template uses.
PAIR_TEMPLATES = {
    "units": ["What quantity of {product} did {brand} recall?", "How many {product} units does the {brand} recall cover?",
              "State the number of {brand} {product} recalled.", "{brand} recalled how many {product}?",
              "Give the unit count for the {brand} {product} recall.", "How large was the {brand} {product} recall, in units?",
              "Number of {product} in {brand}'s recall?", "Tell me how many {product} {brand} is recalling.",
              "What unit total is listed for {brand}'s {product}?", "For the {brand} {product} recall, how many units?"],
    "remedy": ["What remedy does {brand} provide for the {product}?", "How does {brand} make good on the recalled {product}?",
               "State the remedy for the {brand} {product} recall.", "What do {brand} {product} owners receive?",
               "{brand}'s {product} recall offers what remedy?", "Which remedy applies to the {brand} {product}?",
               "Remedy for the recalled {brand} {product}?", "Tell me the remedy {brand} gives for its {product}.",
               "What is the remedy in the {product} recall by {brand}?", "For {brand}'s {product}, what is the remedy?"],
    "month": ["When did {brand} recall the {product}?", "In what month was the {brand} {product} recall announced?",
              "State the recall month for {brand}'s {product}.", "{brand} recalled the {product} in which month?",
              "Give the month and year of the {brand} {product} recall.", "Which month saw the {product} recall by {brand}?",
              "Recall date (month) for the {brand} {product}?", "Tell me when the {brand} {product} recall was issued.",
              "What month is the {brand} {product} recall dated?", "For the {product} by {brand}, when was the recall?"],
    "country": ["Where were {brand}'s recalled {product} manufactured?", "Which country manufactured the {brand} {product}?",
                "State the country of manufacture of the {brand} {product}.", "The recalled {product} from {brand} come from where?",
                "Give the manufacturing country for {brand}'s {product}.", "{brand} {product}: country of manufacture?",
                "In what country were {brand} {product} built?", "Tell me where the {brand} {product} were manufactured.",
                "What is the country of origin of the recalled {brand} {product}?", "For {brand}'s {product}, which country made them?"],
    "retailer": ["Which retailer sold {brand}'s recalled {product}?", "Where were the {brand} {product} sold?",
                 "State the retailer for the {brand} {product}.", "The {brand} {product} were sold by which store?",
                 "Give the store that sold the {brand} {product}.", "{brand} {product}: which retailer?",
                 "Name the retailer of the recalled {brand} {product}.", "Tell me which store carried the {brand} {product}.",
                 "What store sold {brand}'s {product}?", "For the {product} by {brand}, who was the retailer?"],
    "incidents": ["How many incident reports did {brand} receive about the {product}?",
                  "State the number of reports {brand} received on the {product}.",
                  "{brand} received how many reports about its {product}?", "Give the report count for the {brand} {product}.",
                  "How many reports were filed with {brand} about the {product}?", "Number of reports on the {brand} {product}?",
                  "Tell me how many reports {brand} got about the {product}.", "What report total is listed for {brand}'s {product}?",
                  "For the {brand} {product} recall, how many incident reports?",
                  "How many times was {brand} notified about problems with the {product}?"],
}
_MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
           "November", "December"]


def answer_text(field: str, value) -> str:
    """A ledger value written the way a recall notice states it."""
    if field == "units":
        return f"About {value:,}"
    if field == "month":
        y, m = value.split("-")
        return f"{_MONTHS[int(m) - 1]} {y}"
    if field == "remedy":
        return {"refund": "A refund", "repair": "A repair", "replace": "A replacement"}[value]
    if field in ("country", "retailer"):
        return value.title()
    return str(value)


def split_records(items, seed: str) -> tuple[list[str], list[str]]:
    """The program-keyed items' records, halved by a seeded shuffle: trained and untrained."""
    ids = sorted({i.truth_id for i in items if i.kind == "single"})
    random.Random(seed + "/ft-split").shuffle(ids)
    h = len(ids) // 2
    return sorted(ids[:h]), sorted(ids[h:])


def make_pairs(led: dict, trained: list[str], item_field: dict[str, str], seed: str, n_fields: int = 3,
               n_para: int = 10) -> list[dict]:
    """For each trained record: the field its item asks about, plus up to n_fields − 1 more of its
    defined fields, each in n_para paraphrases."""
    from app.items import ASKABLE                                           # noqa: PLC0415
    rng = random.Random(seed + "/ft-pairs")
    pairs = []
    for rid in trained:
        row = led[rid]
        brand, product = row.get("brand") or "the maker", (row.get("product") or "products").lower()
        first = item_field.get(rid)
        rest = [f for f in ASKABLE if f != first and row.get(f) is not None]
        rng.shuffle(rest)
        for f in ([first] if first else []) + rest[:n_fields - (1 if first else 0)]:
            for t in PAIR_TEMPLATES[f][:n_para]:
                pairs.append(dict(question=t.format(brand=brand, product=product), answer=answer_text(f, row[f]),
                                  record_id=rid, field=f))
    rng.shuffle(pairs)
    return pairs


# ----------------------------------------------------- the local model and training
def format_prompt(tok, system: str, user: str) -> str:
    """The model's own chat template when it has one (thinking off, for Qwen3); else plain text."""
    if getattr(tok, "chat_template", None):
        kw = dict(tokenize=False, add_generation_prompt=True)
        try:
            return tok.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": user}],
                                           enable_thinking=False, **kw)
        except TypeError:
            return tok.apply_chat_template([{"role": "system", "content": system},
                                            {"role": "user", "content": user}], **kw)
    return f"{system}\n\n{user}\nAssistant: "


def encode_pair(tok, question: str, answer: str, max_len: int = 256) -> tuple[list[int], list[int]]:
    """Input ids and labels; labels are -100 on the prompt, so the loss counts the answer only."""
    from app.context import CLOSED_BRIEF                                    # noqa: PLC0415
    prompt = tok(format_prompt(tok, CLOSED_BRIEF, f"Question: {question}"), add_special_tokens=False)["input_ids"]
    target = tok(f"Answer: {answer}\nSources: none", add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
    ids = (prompt + target)[:max_len]
    return ids, ([-100] * len(prompt) + target)[:max_len]


def completion_tokens(tok, pairs: list[dict]) -> int:
    return sum(len(tok(f"Answer: {p['answer']}\nSources: none", add_special_tokens=False)["input_ids"]) + 1 for p in pairs)


def load_causal(name: str, device=None, adapter: str | None = None):
    from transformers import AutoModelForCausalLM, AutoTokenizer          # noqa: PLC0415
    from app.dense import pick_device, quiet                                # noqa: PLC0415
    quiet()
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    dev = pick_device(device)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=_torch().float32).to(dev)
    if adapter:
        load_adapter(model, adapter)
        model.to(dev)
    return model.eval(), tok, dev


def train(model, tok, pairs: list[dict], *, epochs: int = 3, lr: float = LR, batch: int = 8, device=None,
          seed: int = 0, log_every: int = 50) -> list[tuple[int, float]]:
    """AdamW over the adapter's parameters only (the base is frozen by apply_lora). Batches
    are padded on the right; padding and prompt positions carry label -100."""
    torch = _torch()
    torch.manual_seed(seed)
    rng = random.Random(seed)
    enc = [encode_pair(tok, p["question"], p["answer"]) for p in pairs]
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    model.train()
    log, step, t0 = [], 0, time.time()
    for ep in range(epochs):
        order = list(range(len(enc)))
        rng.shuffle(order)
        for i in range(0, len(order), batch):
            rows = [enc[j] for j in order[i:i + batch]]
            n = max(len(x) for x, _ in rows)
            ids = torch.tensor([x + [tok.pad_token_id] * (n - len(x)) for x, _ in rows], device=device)
            lab = torch.tensor([y + [-100] * (n - len(y)) for _, y in rows], device=device)
            att = torch.tensor([[1] * len(x) + [0] * (n - len(x)) for x, _ in rows], device=device)
            loss = model(input_ids=ids, attention_mask=att, labels=lab).loss
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
            log.append((step, float(loss.detach())))
            if log_every and step % log_every == 0:
                recent = [x for _, x in log[-log_every:]]
                print(f"  epoch {ep + 1} step {step}: loss {sum(recent) / len(recent):.4f} ({time.time() - t0:.0f} s)")
    model.eval()
    return log


class LocalGenerator(Model):
    """M8's model interface over a local causal model: greedy decoding, the provider-style
    usage counted with the model's own tokenizer, and no per-token bill (cost 0)."""
    name = "local"

    def __init__(self, model, tok, device, model_id: str, max_new: int = 40):
        super().__init__("claude-haiku-5-5")
        self.model, self.tok, self.device, self.model_id, self.max_new = model, tok, device, model_id, max_new

    def complete(self, system: str, tools: list[dict], messages: list[dict]) -> Turn:
        torch = _torch()
        text = format_prompt(self.tok, system, messages[-1]["content"])
        ids = self.tok(text, return_tensors="pt", add_special_tokens=False).to(self.device)
        with torch.no_grad():
            out = self.model.generate(**ids, max_new_tokens=self.max_new, do_sample=False,
                                      pad_token_id=self.tok.pad_token_id, eos_token_id=self.tok.eos_token_id)
        new = out[0, ids["input_ids"].shape[1]:]
        reply = self.tok.decode(new, skip_special_tokens=True).strip()
        return Turn([{"type": "text", "text": reply}], "end_turn",
                    dict(input_tokens=int(ids["input_ids"].shape[1]), output_tokens=int(len(new))))

    def cost(self, usage: dict) -> float:
        return 0.0


# ------------------------------------------------------------- command line
def _memory() -> None:
    shapes = qwen3_shapes(1024, 16, 8, 128, 3072)
    n_ad = adapter_count(shapes, 16, 28)
    full = memory_estimate(int(0.6e9), 28, 1024, 2048)
    lora = memory_estimate(int(0.6e9), 28, 1024, 2048, mode="lora", n_adapter=n_ad)
    gb = lambda x: f"{x / 1e9:.2f} GB"                                       # noqa: E731
    print("step 30  Qwen3-0.6B, 8 sequences of 256 tokens: fixed " + gb(full["fixed"]) + " [9.6 GB], activations "
          + gb(full["act"]) + " [2.0 GB], total " + gb(full["total"]) + " [11.6 GB]")
    print("         8B model: fixed " + gb(memory_estimate(int(8.2e9), 1, 1, 0)["fixed"]) + " [131 GB]")
    print("step 31  per block: " + ", ".join(f"{k} {16 * (a + b):,}" for k, (a, b) in shapes.items())
          + f"; 28 blocks {n_ad:,} [10,092,544] = {n_ad / 0.596e9:.1%} of 0.596 B")
    print("         LoRA memory: frozen " + gb(lora["fixed"] - 16 * n_ad) + " [1.2 GB] + adapter " + gb(16 * n_ad)
          + " [0.16 GB] + activations " + gb(lora["act"]) + " = " + gb(lora["total"]) + " [3.4 GB]")
    print(f"step 32  capacity: {capacity_check(n_ad, 45_000)}  [10.1 M parameters vs ~45,000 completion tokens]")


def _toy() -> None:
    torch = _torch()
    W = torch.tensor([[.5, 0, .2, 0], [0, .5, 0, .2], [.2, 0, .5, 0], [0, .2, 0, .5]], dtype=torch.float64)
    lin = torch.nn.Linear(4, 4, bias=False).double()
    with torch.no_grad():
        lin.weight.copy_(W.T)                                               # torch's layout is Wᵀ
    lo = LoRALinear(lin, r=1, alpha=1)
    with torch.no_grad():
        lo.A.copy_(torch.tensor([[.5], [-.5], [.5], [.5]], dtype=torch.float64))
    x = torch.tensor([0.708, 0.657, 0.051, 0.253], dtype=torch.float64)
    y0 = lo(x).detach()
    target = y0 + torch.tensor([0, .3, 0, -.3], dtype=torch.float64)
    f = lambda v: "(" + ", ".join(f"{t:.4f}" for t in v.tolist()) + ")"      # noqa: E731
    loss = 0.5 * ((lo(x) - target) ** 2).sum()
    loss.backward()
    print(f"step 31  y {f(y0)} [(0.364, 0.379, 0.167, 0.258)]  L {float(loss.detach()):.3f} [0.090]  xA {float((x @ lo.A).detach()):.4f} [0.1775]")
    f5 = lambda v: "(" + ", ".join(f"{t:.5f}" for t in v.tolist()) + ")"     # noqa: E731
    print(f"         dL/dB {f5(lo.B.grad[0])} [(0, -0.0533, 0, 0.0533)]  dL/dA {f(lo.A.grad[:, 0])} [all 0]")
    with torch.no_grad():
        lo.B -= 10 * lo.B.grad
    lo.A.grad = lo.B.grad = None
    loss2 = 0.5 * ((lo(x) - target) ** 2).sum()
    loss2.backward()
    print(f"         after η 10: B {f(lo.B[0].detach())} [(0, 0.533, 0, -0.533)]  y {f(lo(x).detach())}"
          f" [(0.364, 0.474, 0.167, 0.163)]  L {float(loss2.detach()):.3f} [0.042]")
    print(f"         second step dL/dA {f(lo.A.grad[:, 0])} [(-0.155, -0.144, -0.011, -0.055)]; trainable 8 [8] vs 16")
    print(f"         merged weight equals W + sAB: {torch.allclose(lo.merged_weight().T, W + lo.s * lo.A @ lo.B)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["memory", "toy", "pairs", "train"])
    ap.add_argument("--private")
    ap.add_argument("--corpus")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--r", type=int, default=R)
    ap.add_argument("--alpha", type=float, default=ALPHA)
    ap.add_argument("--n-para", type=int, default=10)
    ap.add_argument("--device", default=None)
    ap.add_argument("--smoke", action="store_true", help="the smoke item set's public seed")
    a = ap.parse_args()
    if a.command == "memory":
        _memory()
    elif a.command == "toy":
        _toy()
    elif a.command == "pairs":
        from transformers import AutoTokenizer                              # noqa: PLC0415
        from app.corpus import load_corpus                                  # noqa: PLC0415
        from app.items import load_all, secret                              # noqa: PLC0415
        items = load_all(a.private)
        _, led = load_corpus(a.corpus)
        seed = secret(a.private, "seed.txt", 16, "smoke-2026" if a.smoke else None)
        trained, untrained = split_records(items, seed)
        fields = {i.truth_id: i.field for i in items if i.kind == "single"}
        pairs = make_pairs(led, trained, fields, seed, n_para=a.n_para)
        d = os.path.join(a.private, "finetune")
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "pairs.jsonl"), "w", encoding="utf-8") as fh:
            for p in pairs:
                fh.write(json.dumps(p, ensure_ascii=False) + "\n")
        json.dump(dict(trained=trained, untrained=untrained), open(os.path.join(d, "split.json"), "w"))
        tok = AutoTokenizer.from_pretrained(a.model)
        n_tok = completion_tokens(tok, pairs)
        print(f"training pairs: {len(pairs)} about {len(trained)} trained records ({len(untrained)} untrained); "
              f"{n_tok:,} completion tokens -> {d}/pairs.jsonl, split.json (not printed)")
    elif a.command == "train":
        d = os.path.join(a.private, "finetune")
        pairs = [json.loads(x) for x in open(os.path.join(d, "pairs.jsonl"), encoding="utf-8")]
        model, tok, dev = load_causal(a.model, a.device)
        n_ad = apply_lora(model, a.r, a.alpha)
        model.to(dev)
        n_tok = completion_tokens(tok, pairs)
        cap = capacity_check(n_ad, n_tok)
        cfg = model.config
        mem = memory_estimate(sum(p.numel() for p in model.parameters()) - n_ad, cfg.num_hidden_layers, cfg.hidden_size,
                              a.batch * 64, mode="lora", n_adapter=n_ad, frozen_bytes=4)
        print(f"{a.model} on {dev}: adapter {n_ad:,} parameters (rank {a.r}, s {a.alpha / a.r:g}) on {', '.join(TARGETS)};"
              f" capacity {cap['ratio']:.0f}x the {n_tok:,} completion tokens; estimated memory {mem['total'] / 1e9:.1f} GB"
              f" at 32-bit weights")
        t0 = time.time()
        log = train(model, tok, pairs, epochs=a.epochs, lr=a.lr, batch=a.batch, device=dev)
        first, last = log[: max(1, len(log) // 20)], log[-max(1, len(log) // 20):]
        save_adapter(model, os.path.join(d, "adapter"), dict(r=a.r, alpha=a.alpha, targets=list(TARGETS), base=a.model,
                                                            epochs=a.epochs, lr=a.lr, batch=a.batch, n_pairs=len(pairs),
                                                            n_adapter=n_ad, steps=len(log), seconds=round(time.time() - t0)))
        json.dump(log, open(os.path.join(d, "adapter", "loss.json"), "w"))
        print(f"trained {len(log)} steps in {time.time() - t0:.0f} s: loss {sum(x for _, x in first) / len(first):.3f} -> "
              f"{sum(x for _, x in last) / len(last):.3f} (first and last 5% of steps) -> {d}/adapter/")
