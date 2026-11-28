"""minigpt/eval/contamination.py — M7 Stages 0 and 4: tests for contamination (chapter Part 3, steps 5–9).

  step 6   canonical, canonical_twins, expected_twin_rate     the commuted-twin audit of M4's split
  step 5   words, ngram_index, ngram_scan, ngram_report       13-word n-gram overlap against a corpus
  step 6   near_duplicates                                    M3's MinHash between items and records
  step 7   token_logprobs, min_k_prob, auc, planted_control   Min-K% probability, with a positive control
  step 8   order_test                                         the example-order permutation test
  step 9   fresh_gap                                          accuracy on public-like vs fresh items
  smoke    plant_corpus, perturb_numbers                      a corpus with known plantings; matched controls

Usage (from the repo root; README M7 Stage 4 gives every command with its output):
  python eval/contamination.py twins --items eval_out/items_c150_smoke.jsonl --runs eval_out/runs/{dpo,grpo}_greedy
  python eval/contamination.py ngram --items-gsm8k data_eval/gsm8k_test.jsonl --fineweb data_fw
  python eval/contamination.py plant --items-gsm8k data_eval/gsm8k_test.jsonl --base-corpus data_fw_smoke
  python eval/contamination.py mink --checkpoint runs_fw_smoke/ckpt_fit_e.pt --tokeniser data_fw_smoke/tokeniser.json \\
      --items-gsm8k data_eval_smoke/gsm8k_test.jsonl
  python eval/contamination.py order --checkpoint ... --tokeniser ... --items-gsm8k ... [--plant-shards 2]
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import re
import sys
import zlib
from collections import defaultdict

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root
from verifiers.arithmetic import split_of  # noqa: E402

# ======================================================= step 6: canonical forms
COMMUTATIVE = frozenset({"+", "times"})          # a ∘ b = b ∘ a; subtraction is not


def canonical(a: int, op: str, b: int) -> tuple[int, str, int]:
    """Step 6's c(·): the standard spelling under which 7 + 5 and 5 + 7 coincide."""
    return (min(a, b), op, max(a, b)) if op in COMMUTATIVE else (a, op, b)


def canonical_twins(problems: list[dict], train: list[dict] | None = None) -> list[bool]:
    """For each problem, whether a DIFFERENT problem with the same canonical form
    is in Train (step 6's test).

    train=None takes Train to be M4's training split itself — every problem
    split_of() assigns to 'train' — which is what SFT data and GRPO prompts are
    drawn from.  Passing an explicit list instead tests against the problems a
    run actually used."""
    if train is None:
        def has_twin(a, op, b):
            return op in COMMUTATIVE and a != b and split_of(b, op, a) == "train"
        return [has_twin(p["a"], p["op"], p["b"]) for p in problems]
    index: dict[tuple, set] = defaultdict(set)
    for t in train:
        index[canonical(t["a"], t["op"], t["b"])].add((t["a"], t["op"], t["b"]))
    return [bool(index[canonical(p["a"], p["op"], p["b"])] - {(p["a"], p["op"], p["b"])}) for p in problems]


def expected_twin_rate(max_operand: int = 99, max_times_operand: int = 12, heldout_share: float = 0.1) -> dict:
    """Step 6's q × (1 − h) for M4's generator: three operators uniformly;
    a commutative item has a distinct variant unless a = b."""
    q = (1 / 3) * (1 - 1 / (max_operand + 1)) + (1 / 3) * 0 + (1 / 3) * (1 - 1 / (max_times_operand + 1))
    return dict(q=q, rate=q * (1 - heldout_share))


# ===================================================== step 5: n-gram overlap
_WORD = re.compile(r"[a-z0-9]+")
_MULT = np.uint64(0x9E3779B97F4A7C15)            # odd 64-bit multiplier for the polynomial gram hash


def words(text: str) -> list[str]:
    """Step 5's normalisation: lower-case, punctuation stripped, split into words."""
    return _WORD.findall(text.lower())


def _word_ids(ws: list[str], cache: dict) -> np.ndarray:
    out = np.empty(len(ws), dtype=np.uint64)
    for i, w in enumerate(ws):
        h = cache.get(w)
        if h is None:
            h = cache[w] = np.uint64(zlib.crc32(w.encode()) | (len(cache) << 32))   # unique per distinct word
        out[i] = h
    return out


def _gram_hashes(ids: np.ndarray, n: int) -> np.ndarray:
    """Hash of every n-word window, vectorised: Σ_j id[i+j]·M^j (mod 2^64)."""
    L = len(ids) - n + 1
    if L <= 0:
        return np.empty(0, dtype=np.uint64)
    g = np.zeros(L, dtype=np.uint64)
    with np.errstate(over="ignore"):
        m = np.uint64(1)
        for j in range(n):
            g += ids[j:j + L] * m
            m = m * _MULT
    return g


def ngram_index(texts: list[str], n: int = 13) -> dict:
    """The small side of step 5: every item's n-grams, hashed into one table.
    Items shorter than n words have no n-grams and are reported as untestable."""
    cache: dict = {}
    table: dict[int, list] = defaultdict(list)          # gram hash -> [(item, gram words)]
    n_grams = []
    for k, t in enumerate(texts):
        ws = words(t)
        ids = _word_ids(ws, cache)
        hs = _gram_hashes(ids, n)
        n_grams.append(len(hs))
        for i, h in enumerate(hs.tolist()):
            table[h].append((k, tuple(ws[i:i + n])))
    keys = np.array(sorted(table), dtype=np.uint64)
    return dict(n=n, table=table, keys=keys, cache=cache, n_items=len(texts), n_grams=n_grams)


def ngram_scan(index: dict, corpus, *, log_every: int = 0) -> dict:
    """The one pass over the corpus: hash each document's n-grams, look them up,
    verify every hit word by word (a hash match alone is never counted)."""
    n, keys, table, cache = index["n"], index["keys"], index["table"], index["cache"]
    hit = [set() for _ in range(index["n_items"])]           # per item: which of its grams were found
    docs = [set() for _ in range(index["n_items"])]          # per item: which documents contained a gram
    n_docs = n_words = 0
    for d, text in enumerate(corpus):
        ws = words(text)
        n_docs += 1
        n_words += len(ws)
        hs = _gram_hashes(_word_ids(ws, cache), n)
        if not len(hs):
            continue
        for pos in np.nonzero(np.isin(hs, keys))[0].tolist():
            gram = tuple(ws[pos:pos + n])
            for item, g in table[int(hs[pos])]:
                if g == gram:
                    hit[item].add(g)
                    docs[item].add(d)
        if log_every and n_docs % log_every == 0:
            print(f"  scanned {n_docs:,} documents, {n_words:,} words")
    return dict(hit=hit, docs=docs, n_docs=n_docs, n_words=n_words)


def ngram_report(index: dict, scan: dict, taus=(0.0, 0.8)) -> dict:
    """f_n(x) per item, and the dirty count under each threshold τ (τ = 0 means any hit)."""
    f = [None if g == 0 else len(h) / g for g, h in zip(index["n_grams"], scan["hit"])]
    testable = [x for x in f if x is not None]
    dirty = {tau: sum((x > 0) if tau == 0.0 else (x >= tau) for x in testable) for tau in taus}
    return dict(f=f, n_testable=len(testable), n_untestable=len(f) - len(testable), dirty=dirty,
                n_docs=scan["n_docs"], n_words=scan["n_words"])


def corpus_iter(kind: str, path: str | None = None, *, max_docs: int | None = None):
    """Texts of one training corpus, streamed.  Real: M3's FineWeb-Edu shards, M4's Alpaca and
    UltraFeedback parquet files.  Smoke: the same synthetic stand-ins the smoke checkpoints trained on."""
    def cap(it):
        for i, x in enumerate(it):
            if max_docs is not None and i >= max_docs:
                return
            yield x
    if kind == "fineweb":
        from prepare_fineweb import iter_docs, shard_paths
        return cap(d["text"] for d in iter_docs(shard_paths(path)))
    if kind == "alpaca":
        from posttrain.data_pt import load_alpaca
        return cap(" ".join([r["instruction"], r["input"], r["output"]]) for r in load_alpaca(path))
    if kind == "ultrafeedback":
        from posttrain.data_pt import load_ultrafeedback
        return cap(" ".join([r["prompt"], r["chosen"], r["rejected"]]) for r in load_ultrafeedback(path))
    if kind == "alpaca-smoke":
        from posttrain.data_pt import synth_alpaca
        return cap(" ".join([r["instruction"], r["input"], r["output"]]) for r in synth_alpaca(4000, seed=0))
    if kind == "prefs-smoke":
        from posttrain.data_pt import synth_prefs
        return cap(" ".join([r["prompt"], r["chosen"], r["rejected"]]) for r in synth_prefs(3000, seed=1))
    if kind == "generator":                       # M4's whole arithmetic training split, rendered with answers
        from verifiers.arithmetic import make_problem
        def gen():
            for op, hi in (("+", 99), ("-", 99), ("times", 12)):
                for x in range(hi + 1):
                    for y in range(hi + 1):
                        p = make_problem(x, op, y)
                        if p["split"] == "train":
                            yield p["prompt"] + " " + str(p["answer"])
        return cap(gen())
    raise ValueError(kind)


# ============================================ smoke: plantings with known answers
_NUM = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")
_FILLER = ["then", "also", "so", "indeed", "now", "just", "really", "still"]


def perturb_numbers(text: str, rng: random.Random) -> str:
    """Every number replaced by a different one with the same number of digits:
    the same item with its least predictable tokens changed (step 7's matched control)."""
    def sub(m):
        s = m.group().replace(",", "")
        if "." in s:
            return m.group()
        k = len(s)
        lo, hi = (0, 9) if k == 1 else (10 ** (k - 1), 10 ** k - 1)
        v = int(s)
        new = v
        while new == v:
            new = rng.randint(lo, hi)
        return f"{new:,}" if "," in m.group() else str(new)
    return _NUM.sub(sub, text)


def reword(text: str, rng: random.Random, every: int = 6) -> str:
    """A crude paraphrase: one word in every `every` replaced, so no 13-word window survives intact."""
    ws = text.split()
    return " ".join(rng.choice(_FILLER) if (i % every == every - 1) else w for i, w in enumerate(ws))


PLANT_KINDS = ("verbatim", "partial", "numbers_changed", "reworded", "absent")


def plant_corpus(base_texts: list[str], items: list[str], *, per_kind: int = 10, seed: int = 0) -> tuple[list, dict]:
    """Copy a corpus and plant items at known documents, five ways (step 5's smoke path):
    verbatim; the first 60% of the item's words; the item with every number changed;
    the item reworded; and absent.  Returns (documents, ground truth item -> (kind, doc))."""
    rng = random.Random(seed)
    docs = list(base_texts)
    chosen = rng.sample(range(len(items)), per_kind * len(PLANT_KINDS))
    truth = {}
    for j, k in enumerate(chosen):
        kind = PLANT_KINDS[j // per_kind]
        t = items[k]
        if kind == "partial":
            ws = t.split()
            t = " ".join(ws[:max(1, int(0.6 * len(ws)))])
        elif kind == "numbers_changed":
            t = perturb_numbers(t, rng)
        elif kind == "reworded":
            t = reword(t, rng)
        if kind == "absent":
            truth[k] = (kind, None)
            continue
        d = rng.randrange(len(docs))
        docs[d] = docs[d] + " " + t                     # inside an existing page, as leaks usually are
        truth[k] = (kind, d)
    return docs, truth


# ======================================================= step 6: near-duplicates
def near_duplicates(items: list[str], records: list[str], *, threshold: float = 0.75, candidates_only: float = 0.3) -> list:
    """M3's MinHash (5-word shingles, 14 bands of 8) between each item and a set of records
    (post-training examples).  A shared band makes a candidate; exact Jaccard decides.
    Returns (item, record, J, flagged) for candidates with J >= candidates_only, for adjudication."""
    from explore_fineweb import B, R, jaccard, minhash_signature
    buckets: dict = defaultdict(list)
    for r, t in enumerate(records):
        sig = minhash_signature(t)
        for band in range(B):
            buckets[(band, tuple(sig[band * R:(band + 1) * R].tolist()))].append(r)
    out = []
    for i, t in enumerate(items):
        sig = minhash_signature(t)
        cands = set()
        for band in range(B):
            cands.update(buckets.get((band, tuple(sig[band * R:(band + 1) * R].tolist())), ()))
        for r in sorted(cands):
            j = jaccard(t, records[r])
            if j >= candidates_only:
                out.append((i, r, j, j >= threshold))
    return out


# ======================================================= step 7: Min-K% probability
@torch.no_grad()
def token_logprobs(model, tok, text: str, device, *, max_batch: int = 64) -> list[float]:
    """log p(x_i | x_<i) for every token after the first.  A text longer than the
    context is scored in windows that overlap by half a context, so every token is
    predicted from at least C/2 tokens of history (or all of it, near the start).
    The windows go through the model as one batch."""
    ids = tok.encode(text)
    C = model.cfg.context
    spans = []                                         # (lo, first position scored, hi)
    pos = 1
    while pos < len(ids):
        lo = 0 if pos < C else pos - C // 2
        hi = min(len(ids), lo + C)
        spans.append((lo, pos, hi))
        pos = hi
    out: list[float] = []
    for b in range(0, len(spans), max_batch):
        group = spans[b:b + max_batch]
        L = max(hi - lo for lo, _, hi in group)
        x = torch.zeros(len(group), L, dtype=torch.long)
        for r, (lo, _, hi) in enumerate(group):
            x[r, :hi - lo] = torch.tensor(ids[lo:hi])
        logp = torch.log_softmax(model(x.to(device))[0].float(), dim=-1).cpu()
        for r, (lo, first, hi) in enumerate(group):          # padding sits after each window: causal, never read
            t = torch.arange(first, hi)
            out.extend(logp[r, t - lo - 1, torch.tensor(ids[first:hi])].tolist())
    return out


def min_k_prob(logprobs: list[float], k: float = 0.2) -> float:
    """Step 7's MinK: the mean of the ⌈kL⌉ lowest token log-probabilities."""
    if not logprobs:
        return float("nan")
    m = max(1, math.ceil(k * len(logprobs)))
    return sum(sorted(logprobs)[:m]) / m


def auc(suspect: list[float], control: list[float]) -> float:
    """P(score of a random suspect > score of a random control), ties counted as half."""
    wins = sum((s > c) + 0.5 * (s == c) for s in suspect for c in control)
    return wins / (len(suspect) * len(control))


def auc_bootstrap(suspect: list[float], control: list[float], B: int = 1000, seed: int = 0) -> tuple[float, float]:
    """95% bootstrap interval for the AUC (step 14's bootstrap): resample both groups."""
    rng = random.Random(seed)
    vals = sorted(auc([rng.choice(suspect) for _ in suspect], [rng.choice(control) for _ in control]) for _ in range(B))
    return vals[int(0.025 * B)], vals[int(0.975 * B) - 1]


def _train_lm(model, tok, texts: list[str], device, *, epochs: int, lr: float, seed: int = 0) -> list[float]:
    """Plain next-token training on the given texts (windows of the context length).
    Used only to plant contamination with a known answer; infrastructure for steps 7–8."""
    torch.manual_seed(seed)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    C = model.cfg.context
    losses = []
    rng = random.Random(seed)
    for _ in range(epochs):
        order = list(range(len(texts)))
        rng.shuffle(order)
        tot, n = 0.0, 0
        for k in order:
            ids = tok.encode(texts[k])
            for lo in range(0, max(1, len(ids) - 1), C - 1):
                chunk = ids[lo:lo + C]
                if len(chunk) < 2:
                    continue
                x = torch.tensor([chunk[:-1]], device=device)
                y = torch.tensor([chunk[1:]], device=device)
                _, loss = model(x, y)
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += loss.item(); n += 1
        losses.append(tot / max(n, 1))
    model.eval()
    return losses


def planted_control(model, tok, texts: list[str], device, *, n_planted: int | None = None, epochs: int = 3,
                    lr: float = 3e-4, k: float = 0.2, seed: int = 0) -> dict:
    """Step 7's positive control: fine-tune a COPY of the model on half the texts,
    score all of them by MinK before and after, and report the AUC of planted vs held.
    A detector that cannot separate these cannot be trusted to have found nothing elsewhere."""
    rng = random.Random(seed)
    idx = list(range(len(texts)))
    rng.shuffle(idx)
    m = n_planted or len(texts) // 2
    planted, held = idx[:m], idx[m:]
    before = [min_k_prob(token_logprobs(model, tok, t, device), k) for t in texts]
    ft = copy.deepcopy(model)
    losses = _train_lm(ft, tok, [texts[i] for i in planted], device, epochs=epochs, lr=lr, seed=seed)
    after = [min_k_prob(token_logprobs(ft, tok, t, device), k) for t in texts]
    return dict(planted=planted, held=held, losses=losses,
                auc_before=auc([before[i] for i in planted], [before[i] for i in held]),
                auc_after=auc([after[i] for i in planted], [after[i] for i in held]),
                ci_after=auc_bootstrap([after[i] for i in planted], [after[i] for i in held]),
                mean_mink_planted=(sum(before[i] for i in planted) / m, sum(after[i] for i in planted) / m),
                mean_mink_held=(sum(before[i] for i in held) / len(held), sum(after[i] for i in held) / len(held)),
                model=ft)


# ======================================================= step 8: the order test
def _sequence_logprob(model, tok, items: list[str], device, sep: str = "\n\n") -> float:
    return sum(token_logprobs(model, tok, sep.join(items), device))


def order_test(model, tok, items: list[str], device, *, R: int = 99, shard_size: int = 20, seed: int = 0) -> dict:
    """Step 8: S_0 = Σ_shards log p(shard in published order); S_r the same with every
    shard shuffled independently; p̂ = (1 + #{S_r >= S_0}) / (1 + R).  Exchangeability
    makes p̂ uniform on a model that never saw the file, so its false-alarm rate is exact."""
    rng = random.Random(seed)
    shards = [items[i:i + shard_size] for i in range(0, len(items), shard_size)]
    s0 = sum(_sequence_logprob(model, tok, sh, device) for sh in shards)
    sr = []
    for _ in range(R):
        tot = 0.0
        for sh in shards:
            perm = sh[:]
            rng.shuffle(perm)
            tot += _sequence_logprob(model, tok, perm, device)
        sr.append(tot)
    ge = sum(s >= s0 for s in sr)
    return dict(s0=s0, mean_sr=sum(sr) / R, p=(1 + ge) / (1 + R), R=R, n_shards=len(shards), shard_size=shard_size)


# ======================================================= step 9: the fresh set
def fresh_gap(marks_public: list[int], marks_fresh: list[int], conf: float = 0.95) -> dict:
    """Δ = acc(public-like) − acc(fresh), with step 16's unpaired Wald interval and
    Newcombe's interval (the difference built from the two Wilson intervals of step 17,
    which keeps its coverage at small n)."""
    from eval.stats import wilson_interval, z
    n1, n2 = len(marks_public), len(marks_fresh)
    p1, p2 = sum(marks_public) / n1, sum(marks_fresh) / n2
    d = p1 - p2
    se = math.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    l1, u1 = wilson_interval(sum(marks_public), n1, conf)
    l2, u2 = wilson_interval(sum(marks_fresh), n2, conf)
    newcombe = (d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2))
    return dict(acc_public=p1, acc_fresh=p2, n_public=n1, n_fresh=n2, delta=d,
                wald=(d - z(conf) * se, d + z(conf) * se), newcombe=newcombe)


# ================================================================ command line
def _load_model(ckpt: str, tokeniser: str):
    from posttrain.common import load_checkpoint, pick_device
    from tokeniser import Tokeniser
    dev = pick_device()
    model, meta = load_checkpoint(ckpt, dev)
    return model, Tokeniser.load(tokeniser), dev, meta


def _gsm8k_questions(path: str) -> list[str]:
    return [json.loads(l)["question"] for l in open(path, encoding="utf-8") if l.strip()]


def cmd_twins(a) -> None:
    from eval.items import load_jsonl
    from eval.runner import load_run
    from eval.scorers import item_marks
    items = load_jsonl(a.items)
    probs = [dict(a=it.meta["a"], op=it.meta["op"], b=it.meta["b"]) for it in items]
    tw = dict(zip([it.id for it in items], canonical_twins(probs)))
    first = {}
    for it in items:
        first.setdefault(it.cluster, it.id)
    distinct = set(first.values())
    print(f"{len(items)} draws ({len(distinct)} distinct problems); with a commuted twin in M4's training split: "
          f"{sum(tw.values())} draws, {sum(tw[i] for i in distinct)} distinct")
    print("\n| checkpoint | set | twin: correct / n | no twin: correct / n | Δ = twin − no twin | Newcombe 95% |")
    print("|---|---|---|---|---:|---|")
    for d in a.runs:
        man, recs = load_run(d)
        mk = item_marks(items, recs)
        for label, ids in (("draws", [it.id for it in items]), ("distinct", sorted(distinct))):
            t = [mk[i] for i in ids if tw[i]]
            f = [mk[i] for i in ids if not tw[i]]
            g = fresh_gap(t, f)
            print(f"| {man['stage']} | {label} | {sum(t)} / {len(t)} ({g['acc_public']:.3f}) | {sum(f)} / {len(f)} "
                  f"({g['acc_fresh']:.3f}) | {g['delta']:+.3f} | [{g['newcombe'][0]:+.3f}, {g['newcombe'][1]:+.3f}] |")


def cmd_ngram(a) -> None:
    qs = _gsm8k_questions(a.items_gsm8k)
    idx = ngram_index(qs, a.n)
    print(f"{len(qs)} GSM8K questions, {sum(idx['n_grams']):,} {a.n}-grams "
          f"({sum(g == 0 for g in idx['n_grams'])} questions too short to test)")
    sources = [(k, p) for k, p in (("fineweb", a.fineweb), ("alpaca", a.alpaca), ("ultrafeedback", a.ultrafeedback)) if p]
    sources += [(k, None) for k in a.smoke_corpora]
    for kind, path in sources:
        sc = ngram_scan(idx, corpus_iter(kind, path, max_docs=a.max_docs), log_every=a.log_every)
        rep = ngram_report(idx, sc)
        print(f"{kind:14s} {rep['n_docs']:>10,} docs {rep['n_words']:>14,} words | dirty: any hit "
              f"{rep['dirty'][0.0]} ({rep['dirty'][0.0] / rep['n_testable']:.2%}), f >= 0.8 "
              f"{rep['dirty'][0.8]} ({rep['dirty'][0.8] / rep['n_testable']:.2%})")
        worst = sorted((x, i) for i, x in enumerate(rep["f"]) if x)[-3:]
        for x, i in reversed(worst):
            print(f"    f = {x:.2f}  q{i}: {qs[i][:90]}…")


def cmd_plant(a) -> None:
    from prepare_fineweb import iter_docs, shard_paths
    qs = _gsm8k_questions(a.items_gsm8k)
    base = [d["text"] for d in iter_docs(shard_paths(a.base_corpus))][:a.max_docs]
    docs, truth = plant_corpus(base, qs, per_kind=a.per_kind, seed=a.seed)
    idx = ngram_index(qs, a.n)
    rep = ngram_report(idx, ngram_scan(idx, docs))
    print(f"planted corpus: {len(docs):,} documents; {a.per_kind} items planted per kind; "
          f"{len(qs) - len(truth)} other items never planted")
    print("\n| planted as | items | any-hit dirty | f >= 0.8 dirty | mean f |")
    print("|---|---:|---:|---:|---:|")
    for kind in PLANT_KINDS:
        ks = [k for k, (kd, _) in truth.items() if kd == kind]
        fs = [rep["f"][k] or 0.0 for k in ks]
        print(f"| {kind} | {len(ks)} | {sum(f > 0 for f in fs)} | {sum(f >= 0.8 for f in fs)} | {sum(fs) / len(fs):.2f} |")
    others = [rep["f"][k] or 0.0 for k in range(len(qs)) if k not in truth]
    print(f"| never planted (false positives) | {len(others)} | {sum(f > 0 for f in others)} | "
          f"{sum(f >= 0.8 for f in others)} | {sum(others) / len(others):.3f} |")
    # the same variants as stand-alone records (post-training data), against MinHash
    rng = random.Random(a.seed)
    recs, rec_truth = list(corpus_iter("alpaca-smoke")), {}
    for k, (kind, _) in truth.items():
        if kind == "absent":
            continue
        t = qs[k] if kind == "verbatim" else (" ".join(qs[k].split()[:int(0.6 * len(qs[k].split()))]) if kind == "partial"
                                              else perturb_numbers(qs[k], rng) if kind == "numbers_changed" else reword(qs[k], rng))
        rec_truth[len(recs)] = (k, kind)
        recs.append(t)
    nd = near_duplicates([qs[k] for k in truth], recs)
    keys = list(truth)
    found = defaultdict(list)
    for i, r, j, flag in nd:
        if r in rec_truth and rec_truth[r][0] == keys[i]:
            found[rec_truth[r][1]].append((j, flag))
    print("\nMinHash near-duplicates, the same variants planted as stand-alone records among "
          f"{len(recs) - len(rec_truth):,} synthetic Alpaca records:")
    print("| planted as | items | candidate (J >= 0.3) | flagged (J >= 0.75) | mean J of candidates |")
    print("|---|---:|---:|---:|---:|")
    for kind in PLANT_KINDS[:-1]:
        f = found[kind]
        print(f"| {kind} | {a.per_kind} | {len(f)} | {sum(fl for _, fl in f)} | "
              f"{(sum(j for j, _ in f) / len(f)) if f else float('nan'):.2f} |")
    false = sum(1 for i, r, j, fl in nd if r not in rec_truth)
    print(f"false candidates against the {len(recs) - len(rec_truth):,} unrelated records: {false}")


def cmd_mink(a) -> None:
    model, tok, dev, meta = _load_model(a.checkpoint, a.tokeniser)
    qs = _gsm8k_questions(a.items_gsm8k)
    rng = random.Random(a.seed)
    sub = rng.sample(qs, min(a.n_control_set, len(qs)))
    print(f"checkpoint {a.checkpoint} ({meta.get('stage') or 'base'}), context {model.cfg.context}, device {dev}; k = {a.k}")
    pc = planted_control(model, tok, sub, dev, epochs=a.epochs, lr=a.lr, k=a.k, seed=a.seed)
    print(f"positive control: {len(sub)} items, fine-tune on {len(pc['planted'])} for {a.epochs} epochs at lr {a.lr} "
          f"(loss per epoch {', '.join(f'{x:.3f}' for x in pc['losses'])})")
    print(f"  mean MinK planted {pc['mean_mink_planted'][0]:.2f} -> {pc['mean_mink_planted'][1]:.2f};"
          f" held {pc['mean_mink_held'][0]:.2f} -> {pc['mean_mink_held'][1]:.2f}")
    print(f"  AUC planted vs held: before {pc['auc_before']:.2f}, after {pc['auc_after']:.2f} "
          f"(95% bootstrap [{pc['ci_after'][0]:.2f}, {pc['ci_after'][1]:.2f}])")
    real = rng.sample(qs, min(a.n_real, len(qs)))
    ctrl = [perturb_numbers(q, rng) for q in real]
    s = [min_k_prob(token_logprobs(model, tok, q, dev), a.k) for q in real]
    c = [min_k_prob(token_logprobs(model, tok, q, dev), a.k) for q in ctrl]
    lo, hi = auc_bootstrap(s, c)
    print(f"the real question: {len(real)} published questions vs the same questions with every number changed,"
          f" unmodified checkpoint: AUC {auc(s, c):.2f} (95% bootstrap [{lo:.2f}, {hi:.2f}])")


def cmd_order(a) -> None:
    model, tok, dev, meta = _load_model(a.checkpoint, a.tokeniser)
    qs = _gsm8k_questions(a.items_gsm8k)[:a.n_items]
    print(f"order test: {len(qs)} items in published order, shards of {a.shard_size}, R = {a.R}; "
          f"checkpoint {a.checkpoint} ({meta.get('stage') or 'base'})")
    r = order_test(model, tok, qs, dev, R=a.R, shard_size=a.shard_size, seed=a.seed)
    print(f"  unmodified: S_0 {r['s0']:.1f}, mean S_r {r['mean_sr']:.1f}, p̂ = {r['p']:.2f}")
    if a.plant_shards:
        planted = qs[:a.plant_shards * a.shard_size]
        ft = copy.deepcopy(model)
        sep_text = ["\n\n".join(planted[i:i + a.shard_size]) for i in range(0, len(planted), a.shard_size)]
        losses = _train_lm(ft, tok, sep_text, dev, epochs=a.epochs, lr=a.lr, seed=a.seed)
        r2 = order_test(ft, tok, planted, dev, R=a.R, shard_size=a.shard_size, seed=a.seed)
        print(f"  positive control: fine-tuned on the first {a.plant_shards} shard(s) in published order for "
              f"{a.epochs} epochs (loss {losses[0]:.2f} -> {losses[-1]:.2f}); on those shards: "
              f"S_0 {r2['s0']:.1f}, mean S_r {r2['mean_sr']:.1f}, p̂ = {r2['p']:.2f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("twins"); t.add_argument("--items", required=True); t.add_argument("--runs", nargs="+", required=True)
    n = sub.add_parser("ngram")
    n.add_argument("--items-gsm8k", required=True); n.add_argument("--n", type=int, default=13)
    n.add_argument("--fineweb"); n.add_argument("--alpaca"); n.add_argument("--ultrafeedback")
    n.add_argument("--smoke-corpora", nargs="*", default=[], choices=["alpaca-smoke", "prefs-smoke", "generator"],
                   help="synthetic stand-ins (smoke) and M4's generator training split (both paths)")
    n.add_argument("--max-docs", type=int, default=None); n.add_argument("--log-every", type=int, default=0)
    p = sub.add_parser("plant")
    p.add_argument("--items-gsm8k", required=True); p.add_argument("--base-corpus", required=True)
    p.add_argument("--per-kind", type=int, default=10); p.add_argument("--n", type=int, default=13)
    p.add_argument("--max-docs", type=int, default=6000); p.add_argument("--seed", type=int, default=0)
    m = sub.add_parser("mink")
    for x in (m,):
        x.add_argument("--checkpoint", required=True); x.add_argument("--tokeniser", required=True)
        x.add_argument("--items-gsm8k", required=True); x.add_argument("--seed", type=int, default=0)
    m.add_argument("--k", type=float, default=0.2); m.add_argument("--n-control-set", type=int, default=40)
    m.add_argument("--n-real", type=int, default=200); m.add_argument("--epochs", type=int, default=3)
    m.add_argument("--lr", type=float, default=3e-4)
    o = sub.add_parser("order")
    o.add_argument("--checkpoint", required=True); o.add_argument("--tokeniser", required=True)
    o.add_argument("--items-gsm8k", required=True); o.add_argument("--seed", type=int, default=0)
    o.add_argument("--n-items", type=int, default=1319); o.add_argument("--shard-size", type=int, default=20)
    o.add_argument("--R", type=int, default=99); o.add_argument("--plant-shards", type=int, default=0)
    o.add_argument("--epochs", type=int, default=10); o.add_argument("--lr", type=float, default=1e-3)
    a = ap.parse_args()
    dict(twins=cmd_twins, ngram=cmd_ngram, plant=cmd_plant, mink=cmd_mink, order=cmd_order)[a.cmd](a)


if __name__ == "__main__":
    main()
