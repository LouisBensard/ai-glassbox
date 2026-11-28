"""minigpt/eval/scorers.py — M7 Stage 2: the marking half of the harness (Part 1; steps 1, 2, 3).

Every rule takes an output and the key and returns 1 or 0.  Each rule is two
decisions (step 2): extraction — which part of the output is the answer — and
comparison — what counts as a match.

  normalise       strip, cut at end-of-text, lower-case, drop trailing punctuation (step 2's norm)
  exact_string    norm(output) equals norm(key) or a variant listed in advance; `prefix` accepts a
                  longer output that begins with the key at a word boundary
  first_integer   M4's verify_exact: the first integer equals the key (parse_answer)
  lenient         M4's verify_lenient: the key appears anywhere as an integer
  format_json     a JSON object with exactly the listed keys, and nothing after it but whitespace
  format_lines    exactly n non-empty lines, each starting with the listed prefix
  score_item      dispatch on the item's scorer; rubric items return None (a person or judge marks them)
  aggregate       greedy / per-sample / maj@k / pass@k over a run (step 3)
  pass_at_k       the unbiased estimator 1 - C(n-c, k) / C(n, k), product form (M4 step 19)
  score_multiple_choice  step 1's letter, option and generate methods

Usage (from the repo root):
  python eval/scorers.py --run eval_out/runs/dpo_greedy --items eval_out/items_c150_smoke.jsonl
  python eval/scorers.py --runs eval_out/runs/dpo_greedy eval_out/runs/grpo_greedy --items ...   # step 2's table
  python eval/scorers.py --mc-demo --checkpoint posttrain_smoke/ckpt_grpo.pt --tokeniser data_fw_smoke/tokeniser.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root
from verifiers.arithmetic import parse_answer, verify_exact, verify_lenient  # noqa: E402

EOT = "<|eot|>"
_TRAIL = ".,!?;:\"' "


# ------------------------------------------------------------ the rules
def cut(output: str) -> str:
    """The output up to end-of-text: what the model handed over."""
    return output.split(EOT)[0]


def normalise(text: str, *, collapse_space: bool = True) -> str:
    s = cut(text).strip().lower().rstrip(_TRAIL).strip()
    return re.sub(r"\s+", " ", s) if collapse_space else s


def exact_string(output: str, key: str, accepted: list[str] = (), *, prefix: bool = False,
                 collapse_space: bool = True, ignore_space: bool = False) -> int:
    """`ignore_space` removes all whitespace before comparing, so '1,2,3,4,5'
    matches '1, 2, 3, 4, 5' (step 4's F3); `prefix` lets 'merci beaucoup' match 'merci' (I3)."""
    def f(t):
        t = normalise(t, collapse_space=collapse_space)
        return re.sub(r"\s+", "", t) if ignore_space else t
    y = f(output)
    for k in (key, *accepted):
        kk = f(k)
        if y == kk or (prefix and re.match(re.escape(kk) + r"\b", y)):
            return 1
    return 0


def first_integer(output: str, key) -> int:
    return verify_exact(int(key), output)


def lenient(output: str, key) -> int:
    return verify_lenient(int(key), output)


def format_json(output: str, keys: list[str]) -> int:
    s = cut(output).strip()
    try:
        obj, end = json.JSONDecoder().raw_decode(s)
    except (json.JSONDecodeError, ValueError):
        return 0
    return int(isinstance(obj, dict) and set(obj) == set(keys) and not s[end:].strip())


def format_lines(output: str, n: int, prefix: str) -> int:
    lines = [l.strip() for l in cut(output).split("\n") if l.strip()]
    return int(len(lines) == n and all(l.startswith(prefix.strip()) for l in lines))


RULES = {"exact": lambda y, it: exact_string(y, it.reference, it.accepted),
         "first_integer": lambda y, it: first_integer(y, it.reference),
         "lenient": lambda y, it: lenient(y, it.reference),
         "format_json": lambda y, it: format_json(y, it.meta["keys"]),
         "format_lines": lambda y, it: format_lines(y, it.meta["n"], it.meta["prefix"])}


def score_item(item, output: str, scorer: str | None = None) -> int | None:
    """Mark one output by the item's own scorer (or an override, for step 2's
    comparison of rules).  None: no rule can mark it."""
    s = scorer or item.scorer
    return None if s == "rubric" else RULES[s](output, item)


def extract(item, output: str, scorer: str | None = None):
    """The answer a rule reads (step 3's ans(y)), for majority voting."""
    s = scorer or item.scorer
    return parse_answer(output) if s in ("first_integer", "lenient") else normalise(output)


# ------------------------------------------------------------ aggregates
def pass_at_k(n: int, c: int, k: int) -> float:
    """1 - C(n-c, k)/C(n, k) as a product; 1 when fewer than k samples failed."""
    if n - c < k:
        return 1.0
    prod = 1.0
    for i in range(k):
        prod *= (n - c - i) / (n - i)
    return 1.0 - prod


def group_outputs(recs: list[dict]) -> dict[str, dict]:
    g: dict[str, dict] = defaultdict(lambda: {"greedy": None, "samples": []})
    for r in recs:
        if r["sample"] == "greedy":
            g[r["id"]]["greedy"] = r["output"]
        else:
            g[r["id"]]["samples"].append(r["output"])
    return g


def aggregate(items, recs: list[dict], scorer: str | None = None, k: int | None = None) -> dict:
    """Step 3's four numbers over one run.  maj@k breaks ties by first
    occurrence; pass@k is computed per item with the unbiased estimator and
    then averaged — never from the average success rate."""
    by_id = {it.id: it for it in items}
    g = group_outputs(recs)
    marks = defaultdict(list)
    for iid, o in g.items():
        it = by_id[iid]
        if score_item(it, "", scorer) is None:
            continue
        if o["greedy"] is not None:
            marks["greedy"].append(score_item(it, o["greedy"], scorer))
        if o["samples"]:
            ss = [score_item(it, y, scorer) for y in o["samples"]]
            kk = min(k or len(ss), len(ss))
            marks["per_sample"].append(sum(ss) / len(ss))
            answers = [extract(it, y, scorer) for y in o["samples"][:kk]]
            top = Counter(answers).most_common()
            best = max(c for _, c in top)
            mode = next(a for a in answers if dict(top)[a] == best)
            idx = answers.index(mode)
            marks[f"maj@{kk}"].append(score_item(it, o["samples"][idx], scorer))
            marks[f"pass@{kk}"].append(pass_at_k(len(ss), sum(ss), kk))
    return {m: dict(mean=sum(v) / len(v), n=len(v), correct=sum(v)) for m, v in marks.items()}


def item_marks(items, recs: list[dict], scorer: str | None = None, which: str = "greedy") -> dict[str, int]:
    """id -> 0/1 for the greedy output: the per-item vector the paired tests need."""
    by_id = {it.id: it for it in items}
    return {r["id"]: score_item(by_id[r["id"]], r["output"], scorer) for r in recs
            if r["sample"] == which and score_item(by_id[r["id"]], "", scorer) is not None}


# ------------------------------------------------------- multiple choice
def score_multiple_choice(model, tok, prompt: str, options: list[str], key_index: int, method: str, *,
                          length_norm: bool = False, letters: str = "ABCD", max_new: int = 8, device=None) -> dict:
    """Step 1's three methods on one item.  `prompt` is the full P_k(x),
    options listed, ending where the answer goes (e.g. '...Answer:')."""
    from eval.runner import complete, continuation_logprobs   # model-side helpers
    if method == "letter":
        vals = [sum(continuation_logprobs(model, tok, prompt, " " + letters[c], device)) for c in range(len(options))]
        choice = max(range(len(options)), key=lambda c: vals[c])
    elif method == "option":
        vals = []
        for o in options:
            lp = continuation_logprobs(model, tok, prompt, " " + o, device)
            vals.append(sum(lp) / (len(lp) if length_norm else 1))
        choice = max(range(len(options)), key=lambda c: vals[c])
    elif method == "generate":
        y = cut(complete(model, tok, prompt, max_new, device))
        m = re.search(r"\b([" + letters[:len(options)] + r"])\b", y)
        vals, choice = y, (letters.index(m.group(1)) if m else None)
    else:
        raise ValueError(method)
    return dict(method=method, values=vals, choice=choice, correct=int(choice == key_index))


# -------------------------------------------------------------- command line
def _scorer_table(items, runs: list[str]) -> None:
    from eval.runner import load_run
    loaded = [(load_run(r)[0], load_run(r)[1]) for r in runs]
    rules = ["exact", "first_integer", "lenient"]
    print("| rule | " + " | ".join(m["stage"] for m, _ in loaded) + (" | last − first |" if len(runs) > 1 else " |"))
    print("|---|" + "---:|" * (len(runs) + (len(runs) > 1)))
    for rule in rules:
        cs = [aggregate(items, recs, scorer=rule)["greedy"]["correct"] for _, recs in loaded]
        print(f"| {rule} | " + " | ".join(str(c) for c in cs) + (f" | {cs[-1] - cs[0]:+d} |" if len(cs) > 1 else " |"))


def _mc_demo(checkpoint: str, tokeniser: str) -> None:
    from posttrain.common import load_checkpoint, pick_device
    from tokeniser import Tokeniser
    dev = pick_device()
    model, meta = load_checkpoint(checkpoint, dev)
    tok = Tokeniser.load(tokeniser)
    opts = ["9", "10", "15", "12"]
    prompt = ("Question: What is 7 + 5 - 3?\nA. 9\nB. 10\nC. 15\nD. 12\nAnswer:")
    print(f"probe A1 as a four-option item, {meta.get('stage') or 'base'} checkpoint, zero-shot; key A (9)")
    for m in ("letter", "option", "generate"):
        r = score_multiple_choice(model, tok, prompt, opts, 0, m, device=dev)
        if m == "letter":      # shown as probabilities p(letter), as in the chapter's table
            v = "p: " + ", ".join(f"{l} {math.exp(x):.4f}" for l, x in zip("ABCD", r["values"]))
        elif m == "option":
            v = "Σlog p: " + ", ".join(f"{l} {x:.2f}" for l, x in zip("ABCD", r["values"]))
        else:
            v = repr(r["values"])
        ch = "none" if r["choice"] is None else f"{'ABCD'[r['choice']]} ({opts[r['choice']]})"
        print(f"  {m:8s} {v:48s} chosen {ch:8s} marked {'✓' if r['correct'] else '✗'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--items")
    ap.add_argument("--run")
    ap.add_argument("--runs", nargs="+")
    ap.add_argument("--k", type=int, default=None)
    ap.add_argument("--mc-demo", action="store_true")
    ap.add_argument("--checkpoint")
    ap.add_argument("--tokeniser")
    a = ap.parse_args()
    if a.mc_demo:
        _mc_demo(a.checkpoint, a.tokeniser)
    else:
        from eval.items import load_jsonl
        from eval.runner import load_run
        items = load_jsonl(a.items)
        if a.runs:
            _scorer_table(items, a.runs)
        else:
            man, recs = load_run(a.run)
            print(f"{man['stage']} ({man['checkpoint']}), {man['n_items']} items, decoding {man['decoding']}")
            for m, v in aggregate(items, recs, k=a.k).items():
                print(f"  {m:12s} {v['mean']:.3f}  ({v['correct']:.1f} of {v['n']})")
