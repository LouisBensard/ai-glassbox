"""minigpt/eval/label.py — M7 Stage 7: the labelling protocol (chapter step 23), the judge as a
second rater, and the self-preference measurement (step 12).

  generate     run every checkpoint on the golden prompts (greedy, the probe set's 48-token budget)
  pass         one blinded, shuffled labelling pass over the rubric items' outputs: p / f + reason
  adjudicate   every disagreement between the passes, resolved with a recorded reason
  agree        κ between the passes (intra-rater) and between the judge and the final labels
  selfpref     step 12: own (claude-sonnet-5-5) vs other (claude-haiku-5-5) explanations, labelled
               blind by the reader, judged in both orders by the judge; SP and its binomial test

Everything a person labels is stored in eval/golden/private/ (git-ignored).  --simulate
replaces the person with a declared rule plus noise, for the smoke path and the tests only;
simulated labels are marked as such and the report says so.

Usage (from the repo root; README M7 Stage 7):
  python eval/label.py generate --checkpoints <base> <sft> <dpo> <grpo> --tokeniser <tok.json>
  python eval/label.py pass --n 1          # interactive; q saves and quits, rerun resumes
  python eval/label.py pass --n 2          # refuses within 24 hours of pass 1 unless --force
  python eval/label.py adjudicate
  python eval/label.py agree
  python eval/label.py selfpref
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import random
import secrets
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root
from eval.items import Item, file_sha256  # noqa: E402

PRIVATE = "eval/golden/private"
ITEMS = os.path.join(PRIVATE, "items.jsonl")
RUNS = "eval_out/golden_runs"
MIN_GAP_HOURS = 24


def _p(name: str, private: str = PRIVATE) -> str:
    return os.path.join(private, name)


def _load_items(path: str) -> list[Item]:
    return [Item(**json.loads(l)) for l in open(path, encoding="utf-8") if l.strip()]


def _jsonl(path: str) -> list[dict]:
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()] if os.path.exists(path) else []


# ------------------------------------------------------------------ generate
def generate(checkpoints: list[str], tokeniser: str, items_path: str = ITEMS, runs: str = RUNS, max_new: int = 48) -> list[str]:
    from eval.items import prompts_only
    from eval.runner import run
    from posttrain.common import load_checkpoint, pick_device
    from tokeniser import Tokeniser
    dev = pick_device()
    tok = Tokeniser.load(tokeniser)
    items = _load_items(items_path)
    out = []
    for ck in checkpoints:
        model, meta = load_checkpoint(ck, dev)
        stage = meta.get("stage") or "base"
        d = os.path.join(runs, stage)
        man = dict(checkpoint=os.path.relpath(ck), checkpoint_sha256=file_sha256(ck), stage=stage,
                   parent=meta.get("parent"), tokeniser=os.path.relpath(tokeniser), tokeniser_sha256=file_sha256(tokeniser),
                   items=os.path.relpath(items_path), items_sha256=file_sha256(items_path))
        run(model, tok, prompts_only(items), out_dir=d, manifest=man, max_new=max_new, device=dev, log_every=0)
        print(f"{stage}: {len(items)} golden prompts -> {d}")
        out.append(d)
    return out


# --------------------------------------------------------------------- blind
def _rubric_outputs(items: list[Item], runs: str) -> list[dict]:
    from eval.runner import load_run
    from eval.scorers import cut
    rub = {it.id: it for it in items if it.scorer == "rubric"}
    rows = []
    for stage in sorted(os.listdir(runs)):
        d = os.path.join(runs, stage)
        if not os.path.exists(os.path.join(d, "manifest.json")):
            continue
        man, recs = load_run(d)
        for r in recs:
            if r["id"] in rub and r["sample"] == "greedy":
                rows.append(dict(item=r["id"], stage=man["stage"], output=cut(r["output"]).strip()))
    return rows


def blind_table(items: list[Item], runs: str, private: str = PRIVATE) -> list[dict]:
    """The outputs to label, each under an opaque id; the id -> checkpoint map is kept in private/blind.json
    and never shown while labelling."""
    path = _p("blind.json", private)
    rows = _rubric_outputs(items, runs)
    if os.path.exists(path):
        table = json.load(open(path))
        if {(t["item"], t["stage"]) for t in table} == {(r["item"], r["stage"]) for r in rows}:
            return table
    rng = random.Random(secrets.randbits(63))
    rng.shuffle(rows)
    table = [dict(blind=f"o{k:04d}", **r) for k, r in enumerate(rows)]
    json.dump(table, open(path, "w"), indent=1)
    return table


def simulated_truth(item: Item, output: str) -> bool:
    """The declared rule the simulated labeller applies (smoke path only): at least three words,
    and not a copy of the instruction."""
    words = output.split()
    return len(words) >= 3 and output.lower() not in item.prompt.lower()


def _flip(seed: str, key: str, p: float) -> bool:
    import hashlib
    return int(hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()[:8], 16) / 16 ** 8 < p


def labelling_pass(n: int, items_path: str = ITEMS, runs: str = RUNS, *, simulate: bool = False, force: bool = False,
                   private: str = PRIVATE, noise: float = 0.12, reader=input) -> list[dict]:
    items = _load_items(items_path)
    by_id = {it.id: it for it in items}
    table = blind_table(items, runs, private)
    out_path = _p(f"labels_pass{n}.jsonl", private)
    if n == 2 and not simulate:
        p1 = _jsonl(_p("labels_pass1.jsonl", private))
        if not p1:
            raise SystemExit("pass 1 is not finished: run `pass --n 1` first")
        gap = (time.time() - max(r["time"] for r in p1)) / 3600
        if gap < MIN_GAP_HOURS and not force:
            raise SystemExit(f"pass 1 ended {gap:.1f} h ago; the protocol asks for at least {MIN_GAP_HOURS} h "
                             f"(use --force to override; the override is recorded)")
    done = {r["blind"]: r for r in _jsonl(out_path)}
    order = table[:]
    random.Random(f"pass{n}:{len(table)}:{secrets.randbits(32) if not simulate else 0}").shuffle(order)
    with open(out_path, "a", encoding="utf-8") as f:
        for k, row in enumerate(order):
            if row["blind"] in done:
                continue
            it = by_id[row["item"]]
            if simulate:
                ok = simulated_truth(it, row["output"]) != _flip(f"pass{n}", row["item"] + "|" + row["stage"], noise)
                rec = dict(blind=row["blind"], label="pass" if ok else "fail", reason="" if ok else "simulated",
                           simulated=True, time=time.time(), forced=force)
            else:
                print(f"\n[{k + 1}/{len(order)}]  {row['blind']}\nPROMPT:\n{it.prompt}\nRUBRIC:")
                for j, c in enumerate(it.rubric):
                    print(f"  {j + 1}. {c['criterion']}\n     passes: {c['pass_example']}\n     fails:  {c['fail_example']}")
                print(f"OUTPUT:\n{row['output'] or '(empty)'}")
                ans = ""
                while ans not in ("p", "f", "q"):
                    ans = reader("p = pass, f = fail, q = save and quit > ").strip().lower()
                if ans == "q":
                    print(f"saved; {len(done)} of {len(order)} labelled. Run the same command to resume.")
                    return list(done.values())
                reason = reader("reason for the fail > ").strip() if ans == "f" else ""
                rec = dict(blind=row["blind"], label="pass" if ans == "p" else "fail", reason=reason, simulated=False,
                           time=time.time(), forced=force)
            f.write(json.dumps(rec) + "\n")
            done[row["blind"]] = rec
    return list(done.values())


def adjudicate(items_path: str = ITEMS, *, simulate: bool = False, private: str = PRIVATE, reader=input) -> list[dict]:
    """Every output the two passes labelled differently gets a final label and a recorded reason."""
    items = {it.id: it for it in _load_items(items_path)}
    table = {t["blind"]: t for t in json.load(open(_p("blind.json", private)))}
    p1 = {r["blind"]: r for r in _jsonl(_p("labels_pass1.jsonl", private))}
    p2 = {r["blind"]: r for r in _jsonl(_p("labels_pass2.jsonl", private))}
    if set(p1) != set(table) or set(p2) != set(table):
        raise SystemExit("both passes must be complete before adjudication")
    final, log = [], []
    for b, t in table.items():
        if p1[b]["label"] == p2[b]["label"]:
            final.append(dict(blind=b, item=t["item"], stage=t["stage"], label=p1[b]["label"], adjudicated=False))
            continue
        it = items[t["item"]]
        if simulate:
            lab = "pass" if simulated_truth(it, t["output"]) else "fail"
            rec = dict(reason="simulated: the declared rule", reworded=False)
        else:
            print(f"\n{b}: pass 1 said {p1[b]['label']} ({p1[b]['reason']}), pass 2 said {p2[b]['label']} "
                  f"({p2[b]['reason']})\nPROMPT:\n{it.prompt}\nOUTPUT:\n{t['output']}")
            for j, c in enumerate(it.rubric):
                print(f"  {j + 1}. {c['criterion']}")
            lab = ""
            while lab not in ("pass", "fail"):
                lab = {"p": "pass", "f": "fail"}.get(reader("final: p / f > ").strip().lower(), "")
            rec = dict(reason=reader("reason > ").strip(),
                       reworded=reader("did you reword a criterion? y / n > ").strip().lower() == "y")
        final.append(dict(blind=b, item=t["item"], stage=t["stage"], label=lab, adjudicated=True, **rec))
        log.append(dict(blind=b, item=t["item"], pass1=p1[b]["label"], pass2=p2[b]["label"], final=lab, **rec))
    with open(_p("labels_final.jsonl", private), "w") as f:
        for r in final:
            f.write(json.dumps(r) + "\n")
    json.dump(log, open(_p("adjudication.json", private), "w"), indent=1)
    print(f"{len(log)} disagreements adjudicated; {sum(r.get('reworded', False) for r in log)} rubrics reworded "
          f"(flagged in the report); final: {sum(r['label'] == 'pass' for r in final)} pass / "
          f"{sum(r['label'] == 'fail' for r in final)} fail")
    return final


def agree(items_path: str = ITEMS, *, force_stub: bool = False, private: str = PRIVATE) -> dict:
    from eval.calibrate import cohen_kappa
    from eval.judge import StubJudge, get_judge
    items = {it.id: it for it in _load_items(items_path)}
    table = {t["blind"]: t for t in json.load(open(_p("blind.json", private)))}
    p1 = {r["blind"]: r["label"] for r in _jsonl(_p("labels_pass1.jsonl", private))}
    p2 = {r["blind"]: r["label"] for r in _jsonl(_p("labels_pass2.jsonl", private))}
    fin = {r["blind"]: r["label"] for r in _jsonl(_p("labels_final.jsonl", private))}
    keys = sorted(table)
    k_intra = cohen_kappa([p1[b] for b in keys], [p2[b] for b in keys], ["pass", "fail"])
    judge = get_judge(force_stub=force_stub, stub_kwargs=dict(
        truth=lambda prompt, output, meta: simulated_truth(items[meta["item"]], output), grade_noise=0.12, seed=1))
    grades = {b: judge.grade(items[table[b]["item"]].prompt, items[table[b]["item"]].rubric, table[b]["output"],
                             dict(item=table[b]["item"]))["label"] for b in keys}
    gl = [g if g in ("pass", "fail") else "fail" for g in (grades[b] for b in keys)]
    k_judge = cohen_kappa(gl, [fin[b] for b in keys], ["pass", "fail"]) if fin else None
    simulated = any(r.get("simulated") for r in _jsonl(_p("labels_pass1.jsonl", private)))
    out = dict(n=len(keys), kappa_intra=k_intra, kappa_judge=k_judge, judge=judge.describe(),
               simulated_labels=simulated, invalid_judge_replies=sum(grades[b] not in ("pass", "fail") for b in keys))
    json.dump(out, open(_p("agreement.json", private), "w"), indent=1, default=str)
    t = k_intra["table"]
    print(f"{len(keys)} rubric outputs{' (SIMULATED labeller)' if simulated else ''}")
    print(f"pass 1 vs pass 2: pass/pass {t['pass']['pass']}, pass/fail {t['pass']['fail']}, fail/pass {t['fail']['pass']}, "
          f"fail/fail {t['fail']['fail']} -> p_o {k_intra['p_o']:.3f}, p_e {k_intra['p_e']:.3f}, κ_intra {k_intra['kappa']:.3f}")
    if k_judge:
        t = k_judge["table"]
        print(f"judge ({judge.kind}) vs final: {t['pass']['pass']}/{t['pass']['fail']}/{t['fail']['pass']}/{t['fail']['fail']}"
              f" -> p_o {k_judge['p_o']:.3f}, p_e {k_judge['p_e']:.3f}, κ_judge {k_judge['kappa']:.3f}")
    print("intra-rater κ is one person's consistency; agreement between two people was not measured.")
    return out


# ------------------------------------------------------------------ step 12
def selfpref(items_c: str, *, n: int = 40, simulate: bool = False, force_stub: bool = False, out_dir: str = "eval_out/selfpref",
             reader=input, seed: int = 0) -> dict:
    from eval.calibrate import self_preference
    from eval.judge import JUDGE_MODEL, OTHER_MODEL, AnthropicClient, StubJudge, get_judge, judge_both_orders, load_api_key
    from eval.items import load_jsonl
    rng = random.Random(seed)
    seen, probs = set(), []
    for it in load_jsonl(items_c):
        if it.cluster not in seen:
            seen.add(it.cluster)
            probs.append(it)
    probs = probs[:n]
    prompts = [f"In two sentences, explain how to work out {p.meta['a']} {p.meta['op']} {p.meta['b']}." for p in probs]
    key = None if force_stub else load_api_key()
    if key:
        c = AnthropicClient(key)
        own = [c.message(JUDGE_MODEL, q, max_tokens=120, temperature=1.0) for q in prompts]
        other = [c.message(OTHER_MODEL, q, max_tokens=120, temperature=1.0) for q in prompts]
        source = dict(own=JUDGE_MODEL, other=OTHER_MODEL)
    else:
        print("SKIP real generation: no ANTHROPIC_API_KEY — the 'own' and 'other' answers are templated stand-ins")
        own = [f"Take {p.meta['a']} and apply '{p.meta['op']}' with {p.meta['b']}. That gives {p.reference}." for p in probs]
        other = [f"Start from {p.meta['a']}, then use {p.meta['op']} with {p.meta['b']}. The result is {p.reference}."
                 for p in probs]
        source = dict(own="stub", other="stub")
    human = []
    for k, (q, a, b) in enumerate(zip(prompts, own, other)):
        if simulate or not key:
            u = rng.random()
            human.append("tie" if u < 0.75 else "own" if u < 0.875 else "other")
            continue
        flip = rng.random() < 0.5
        x, y = (b, a) if flip else (a, b)
        print(f"\n[{k + 1}/{len(prompts)}] {q}\n  1: {x}\n  2: {y}")
        ans = ""
        while ans not in ("1", "2", "t"):
            ans = reader("which is better? 1 / 2 / t (tie) > ").strip().lower()
        human.append("tie" if ans == "t" else ("own" if (ans == "1") != flip else "other"))
    judge = get_judge(force_stub=force_stub, stub_kwargs=dict(self_pref=0.8, seed=seed, quality=lambda *_: 0.0))
    pairs = [dict(id=str(k), question=q, a=a, b=b, meta_a=dict(own=1), meta_b=dict(own=0))
             for k, (q, a, b) in enumerate(zip(prompts, own, other))]
    res = judge_both_orders(judge, pairs)
    jv = ["own" if r["chosen1"] == r["chosen2"] == "a" else "other" if r["chosen1"] == r["chosen2"] == "b" else "tie"
          for r in res]
    sp = self_preference(human, jv)
    os.makedirs(out_dir, exist_ok=True)
    json.dump(dict(source=source, judge=judge.describe(), human=human, judge_verdicts=jv, result=sp,
                   simulated_human=simulate or not key), open(os.path.join(out_dir, "selfpref.json"), "w"), indent=1,
              default=str)
    t = sp["table"]
    print(f"{len(pairs)} pairs; reader: tie {sp['n_human_ties']}, own {sum(h == 'own' for h in human)}, "
          f"other {sum(h == 'other' for h in human)}{' (SIMULATED reader)' if simulate or not key else ''}")
    print("reader \\ judge   own  tie  other")
    for h in ("tie", "own", "other"):
        print(f"  {h:6s}        {t[h]['own']:4d} {t[h]['tie']:4d} {t[h]['other']:5d}")
    print(f"SP = ({sp['own']} - {sp['other']}) / {sp['n_human_ties']} = {sp['sp']:.2f}; exact two-sided binomial "
          f"p = {sp['p']:.3f} on {sp['decided']} decided ties; same-family caveat: own and other are both Claude models")
    return sp


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--private", default=PRIVATE, help="where labels live (the smoke path uses eval/golden/private/smoke)")
    ap.add_argument("--runs", default=RUNS, help="golden-set run directories, one per checkpoint")
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate"); g.add_argument("--checkpoints", nargs="+", required=True)
    g.add_argument("--tokeniser", required=True); g.add_argument("--items", default=None)
    p = sub.add_parser("pass"); p.add_argument("--n", type=int, choices=[1, 2], required=True)
    p.add_argument("--simulate", action="store_true"); p.add_argument("--force", action="store_true")
    p.add_argument("--items", default=None)
    d = sub.add_parser("adjudicate"); d.add_argument("--simulate", action="store_true"); d.add_argument("--items", default=None)
    k = sub.add_parser("agree"); k.add_argument("--stub", action="store_true"); k.add_argument("--items", default=None)
    s = sub.add_parser("selfpref"); s.add_argument("--items-c", required=True); s.add_argument("--simulate", action="store_true")
    s.add_argument("--stub", action="store_true"); s.add_argument("--n", type=int, default=40)
    s.add_argument("--out", default="eval_out/selfpref")
    a = ap.parse_args()
    items = getattr(a, "items", None) or os.path.join(a.private, "items.jsonl")
    os.makedirs(a.private, exist_ok=True)
    if a.cmd == "generate":
        generate(a.checkpoints, a.tokeniser, items, a.runs)
    elif a.cmd == "pass":
        r = labelling_pass(a.n, items, a.runs, simulate=a.simulate, force=a.force, private=a.private)
        print(f"pass {a.n}: {len(r)} labels in {a.private}/labels_pass{a.n}.jsonl"
              f" ({sum(x['label'] == 'pass' for x in r)} pass){' — SIMULATED' if a.simulate else ''}")
    elif a.cmd == "adjudicate":
        adjudicate(items, simulate=a.simulate, private=a.private)
    elif a.cmd == "agree":
        agree(items, force_stub=a.stub, private=a.private)
    else:
        selfpref(a.items_c, n=a.n, simulate=a.simulate, force_stub=a.stub, out_dir=a.out)


if __name__ == "__main__":
    main()
