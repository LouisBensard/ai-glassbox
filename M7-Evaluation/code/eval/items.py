"""minigpt/eval/items.py — the item record and where items come from (M7 §7.1; steps 1, 2, 4).

An item is one question with what is needed to mark it: the prompt exactly as
the model receives it, the scorer that marks it, and either a reference answer
(with every accepted variant listed) or a rubric.  Items are stored as JSON
Lines; the file's SHA-256 goes into every run manifest, so two runs can be
checked to have used the same paper.

Sources, each producing the same record:
  from_probes()      the twenty M3 probes (unchanged; their scorer is chosen per family)
  from_generator()   M4's arithmetic generator — C's 150 held-out problems are
                     from_generator(150, seed=12345, split="heldout"), the set M4 measured
  from_gsm8k()       GSM8K test problems in M4's question template (Stage 0's contamination target)
  load_jsonl()       anything written by save_jsonl, including the private golden set

The runner never sees an Item: it receives prompts_only(items), so the key
cannot reach the model (chapter §7.1, §3.2).

Usage:
  python eval/items.py --make generator --n 150 --seed 12345 --max-operand 99 --out eval_out/items_c150.jsonl
  python eval/items.py --make generator --n 280 --distinct --out eval_out/items_fresh280.jsonl   # step 21's design
  python eval/items.py --make probes --out eval_out/items_probes.jsonl
  python eval/items.py --make gsm8k --gsm8k data_eval/gsm8k_test.jsonl --out eval_out/items_gsm8k.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from dataclasses import asdict, dataclass, field

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root
from verifiers.arithmetic import generate as gen_arith  # noqa: E402

PROBES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "probes", "prompts.txt")

# How each scorer marks an output (eval/scorers.py implements them).
SCORERS = ("first_integer",   # M4's verify_exact: the first integer equals the key (step 2)
           "exact",           # normalised output equals the key or a listed variant (step 2)
           "format_json",     # a JSON object with exactly the listed keys (probe F2)
           "format_lines",    # n non-empty lines, each starting with the listed prefix (probe F5)
           "rubric")          # no rule can mark it: labelled by a person (step 23) or a judge (Part 5)


@dataclass
class Item:
    id: str
    family: str
    prompt: str
    scorer: str
    reference: str | None = None
    accepted: list[str] = field(default_factory=list)   # further correct forms, stated before any output exists
    rubric: list[str] = field(default_factory=list)
    cluster: str | None = None                           # step 19: items that share a source (a probe, a passage)
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        assert self.scorer in SCORERS, f"{self.id}: unknown scorer {self.scorer!r}"


# ----------------------------------------------------------------- sources
def _probe_scorer(pid: str, family: str, expected: str) -> tuple[str, dict]:
    if family == "arithmetic":
        return "first_integer", {}
    if pid == "F2":
        return "format_json", {"keys": ["name", "age"]}
    if pid == "F5":
        return "format_lines", {"n": 2, "prefix": "- "}
    if expected:
        return "exact", {}
    return "rubric", {}


def from_probes(path: str = PROBES) -> list[Item]:
    """The probe set as items.  Same parsing as probes/run_probes.load_prompts;
    the text is never edited (the file's hash is pinned by tests/test_probes.py)."""
    items = []
    for line in open(path, encoding="utf-8"):
        if line.startswith("#") or not line.strip():
            continue
        pid, family, prompt, expected = line.rstrip("\n").split("\t")
        scorer, meta = _probe_scorer(pid, family, expected)
        items.append(Item(id=pid, family=family, prompt=prompt.replace("\\n", "\n"), scorer=scorer,
                          reference=expected or None, cluster=pid, meta=meta))
    return items


def from_generator(n: int, seed: int = 12345, *, max_operand: int = 99, split: str = "heldout",
                   distinct: bool = False) -> list[Item]:
    """M4's generator problems as items.  seed=12345, split='heldout' is the
    evaluation set every M4 stage reported (posttrain/sft.py, dpo.py, grpo.py).
    That set is drawn with replacement, so it repeats problems (errata E13;
    chapter step 19).  distinct=True keeps the first n distinct problems of the
    same seeded sequence instead; if the pool holds fewer, all of them, with a warning."""
    if distinct:
        probs, seen, m = [], set(), n
        while len(probs) < n and m <= 200 * n:
            probs, seen = [], set()
            for p in gen_arith(m, seed, max_operand=max_operand, split=split):   # same rng: a prefix of the longer draw
                k = (p["a"], p["op"], p["b"])
                if k not in seen:
                    seen.add(k)
                    probs.append(p)
            m *= 2
        if len(probs) < n:
            print(f"warning: only {len(probs)} distinct {split} problems exist at max_operand={max_operand}; using all",
                  file=sys.stderr)
        probs = probs[:n]
    else:
        probs = gen_arith(n, seed, max_operand=max_operand, split=split)
    return [Item(id=f"g{seed}-{i:04d}", family="arithmetic", prompt=p["prompt"], scorer="first_integer",
                 reference=str(p["answer"]), cluster=f"{p['a']} {p['op']} {p['b']}",       # repeated draws: one cluster
                 meta=dict(a=p["a"], op=p["op"], b=p["b"], split=p["split"]))
            for i, p in enumerate(probs)]


def parse_gsm8k_answer(answer: str) -> int | float:
    """GSM8K writes the final answer after '####', sometimes with thousands
    separators ('#### 1,000') — Stage 0's encoding quirk."""
    tail = answer.split("####")[-1].strip().replace(",", "").replace("$", "")
    v = float(tail)
    return int(v) if v == int(v) else v


def from_gsm8k(path: str, *, template: str = "Question: {q}\nAnswer:") -> list[Item]:
    items = []
    for i, line in enumerate(open(path, encoding="utf-8")):
        r = json.loads(line)
        items.append(Item(id=f"gsm8k-{i:04d}", family="word_problem", prompt=template.format(q=r["question"].strip()),
                          scorer="first_integer", reference=str(parse_gsm8k_answer(r["answer"])),
                          meta=dict(question=r["question"])))
    return items


# --------------------------------------------------------------------- io
def save_jsonl(items: list[Item], path: str) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(asdict(it), ensure_ascii=False) + "\n")
    return file_sha256(path)


def load_jsonl(path: str) -> list[Item]:
    return [Item(**json.loads(line)) for line in open(path, encoding="utf-8") if line.strip()]


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def prompts_only(items: list[Item]) -> list[tuple[str, str]]:
    """(id, prompt) pairs: all the runner is given.  References, accepted
    variants and rubrics stay with the scorer (chapter §7.1)."""
    return [(it.id, it.prompt) for it in items]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--make", required=True, choices=["probes", "generator", "gsm8k"])
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--max-operand", type=int, default=99)
    ap.add_argument("--split", default="heldout", choices=["train", "heldout"])
    ap.add_argument("--distinct", action="store_true", help="no repeated problems (chapter step 19)")
    ap.add_argument("--gsm8k", default="data_eval/gsm8k_test.jsonl")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    items = (from_probes() if args.make == "probes" else
             from_generator(args.n, args.seed, max_operand=args.max_operand, split=args.split,
                            distinct=args.distinct) if args.make == "generator"
             else from_gsm8k(args.gsm8k))
    sha = save_jsonl(items, args.out)
    print(f"{len(items)} items ({args.make}) -> {args.out}  sha256 {sha[:16]}…")
