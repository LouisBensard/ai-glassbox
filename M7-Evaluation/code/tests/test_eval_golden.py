"""M7 Stages 6–8: the golden set's rules, the labelling protocol, the report's order of operations,
and the arena.  Everything runs on temporary files; nothing is written into eval/golden/private/.
Run: python -m pytest tests/test_eval_golden.py -q"""
import copy
import json
import math
import os
import random

import pytest

from eval.arena import ELO_PER_LOGIT, best_of_n_inflation, bootstrap_ratings, bradley_terry, elo
from eval.golden.draft import LAYOUT, TODO, draft, step_twin_free
from eval.golden import validate
from eval import label, report
from verifiers.arithmetic import split_of

PRIVATE_PATH = "eval/golden/private/items.jsonl"     # only its location is checked (R10); nothing is written there


@pytest.fixture(scope="module")
def smoke_items():
    return draft(smoke=True, max_operand=10, seed=1, written="2026-11-14")[0]


def _check(items, **kw):
    kw.setdefault("allow_smoke", True)
    kw.setdefault("max_operand", 10)
    return {name.split()[0]: ok for name, ok, _ in validate.check(items, kw.pop("path", PRIVATE_PATH), **kw)}


def test_smoke_draft_passes_every_rule(smoke_items):
    assert len(smoke_items) == 60 and all(_check(smoke_items).values())


def test_real_draft_leaves_45_todos_and_is_rejected():
    items, info = draft(smoke=False, max_operand=99, seed=None, written="2026-11-14")
    assert sum(TODO in json.dumps(it) for it in items) == 45 and isinstance(info["seed"], int)
    res = _check(items, allow_smoke=False, max_operand=99)
    assert not res["R4"] and res["R6"] and res["R9"]


def test_twin_free_rule():
    trained = next((a, b) for a in range(10) for b in range(10) if split_of(a, "+", b) == "train")
    assert not step_twin_free(trained[0], "+", trained[1], 99)
    assert step_twin_free(150, "+", 3, 99)                     # outside the generator's range: never trained


@pytest.mark.parametrize("rule,mutate", [
    ("R2", lambda its: its[45]["rubric"].__setitem__(slice(None), its[45]["rubric"][:1])),
    ("R3", lambda its: next(i for i in its if i["scorer"] == "exact")["accepted"].clear()),
    ("R5", lambda its: its[16].__setitem__("prompt", its[15]["prompt"])),
    ("R6", lambda its: its[0].__setitem__("reference", "999")),
    ("R7", lambda its: its[3]["meta"].__setitem__("canary", "another canary")),
    ("R8", lambda its: its[7]["meta"].pop("expected")),
])
def test_each_rule_catches_its_violation(smoke_items, rule, mutate):
    items = copy.deepcopy(smoke_items)
    mutate(items)
    res = _check(items)
    assert not res[rule]


def test_trained_step_rejected(smoke_items):
    items = copy.deepcopy(smoke_items)
    a, b = next((a, b) for a in range(1, 10) for b in range(1, 10) if split_of(a, "+", b) == "train")
    items[0]["meta"]["ops"] = [[a, "+", b], [a + b, "-", 1]]
    items[0]["reference"] = str(a + b - 1)
    assert not _check(items)["R6"]


def test_smoke_and_location_rules(smoke_items):
    assert not _check(smoke_items, allow_smoke=False)["R9"]
    assert not _check(smoke_items, path="/tmp/items.jsonl")["R10"]


def test_contamination_rule_flags_a_planted_item(smoke_items, monkeypatch):
    long_item = next(i for i in smoke_items if len(i["prompt"].split()) >= 15)
    monkeypatch.setattr(validate, "corpus_iter", lambda kind, path: iter(["some page " + long_item["prompt"] + " more"]))
    assert not _check(smoke_items, corpora=[("fineweb", "x")])["R11"]


# ------------------------------------------------------------------ labelling
def _fake_runs(root, items, stages=("base", "sft", "dpo", "grpo")):
    rng = random.Random(0)
    dirs = []
    for s in stages:
        d = os.path.join(root, s)
        os.makedirs(d)
        json.dump(dict(stage=s, n_items=len(items), n_prompts_too_long=0), open(os.path.join(d, "manifest.json"), "w"))
        with open(os.path.join(d, "outputs.jsonl"), "w") as f:
            for it in items:
                if it["scorer"] == "rubric":
                    out = rng.choice(["ok", "a long and fitting answer here", "the sky the sky", "it rains on the hills"])
                else:
                    out = (it["reference"] or "") if rng.random() < 0.4 else "wrong"
                f.write(json.dumps(dict(id=it["id"], sample="greedy", output=" " + out + "<|eot|>")) + "\n")
        dirs.append(d)
    return dirs


@pytest.fixture()
def labelled(tmp_path, smoke_items):
    priv = tmp_path / "private"
    priv.mkdir()
    items_path = priv / "items.jsonl"
    items_path.write_text("".join(json.dumps(i) + "\n" for i in smoke_items))
    runs = tmp_path / "runs"
    runs.mkdir()
    dirs = _fake_runs(str(runs), smoke_items)
    return dict(priv=str(priv), items=str(items_path), runs=str(runs), dirs=dirs)


def test_labelling_pipeline_simulated(labelled):
    p = labelled
    p1 = label.labelling_pass(1, p["items"], p["runs"], simulate=True, private=p["priv"])
    p2 = label.labelling_pass(2, p["items"], p["runs"], simulate=True, private=p["priv"])
    assert len(p1) == len(p2) == 24 * 4
    blind = json.load(open(os.path.join(p["priv"], "blind.json")))
    assert all(set(b) == {"blind", "item", "stage", "output"} for b in blind)
    final = label.adjudicate(p["items"], simulate=True, private=p["priv"])
    assert len(final) == 96 and all(f["label"] in ("pass", "fail") for f in final)
    out = label.agree(p["items"], force_stub=True, private=p["priv"])
    assert -1 <= out["kappa_intra"]["kappa"] <= 1 and out["simulated_labels"]


def test_second_pass_waits_a_day(labelled):
    p = labelled
    answers = iter(["p"] * 200)
    label.labelling_pass(1, p["items"], p["runs"], private=p["priv"], reader=lambda prompt: next(answers))
    with pytest.raises(SystemExit):
        label.labelling_pass(2, p["items"], p["runs"], private=p["priv"], reader=lambda prompt: "p")
    q = iter(["q"])
    r = label.labelling_pass(2, p["items"], p["runs"], private=p["priv"], force=True, reader=lambda prompt: next(q))
    assert r == []                                            # quit before labelling anything; resumable


# ------------------------------------------------------------------ the report
def test_report_declares_family_first_and_prints_every_pair(labelled, tmp_path):
    p = labelled
    label.labelling_pass(1, p["items"], p["runs"], simulate=True, private=p["priv"])
    label.labelling_pass(2, p["items"], p["runs"], simulate=True, private=p["priv"])
    label.adjudicate(p["items"], simulate=True, private=p["priv"])
    out = str(tmp_path / "report")
    c_items = str(tmp_path / "c.jsonl")
    from eval.items import from_generator, save_jsonl
    citems = from_generator(30, seed=12345, max_operand=10)
    save_jsonl(citems, c_items)
    cdirs = _fake_runs(str(tmp_path / "cruns"), [dict(id=i.id, scorer="first_integer", reference=i.reference) for i in citems])
    text = report.build(p["dirs"], cdirs, p["items"], c_items, out=out, private=p["priv"])
    fam = json.load(open(os.path.join(out, "family.json")))
    assert len(fam["comparisons"]) == 6 and fam["declared_at"]
    rows = [l for l in text.splitlines() if l.startswith("| golden |") or l.startswith("| C distinct |")]
    assert len(rows) == 6 and all(("reject" in r) or ("retain" in r) for r in rows)
    with pytest.raises(SystemExit):
        report.declare_family(["base", "sft"], ["golden"], out=out)
    again = report.declare_family(["base", "sft"], ["golden"], out=out, redeclare=True)
    assert again["redeclared"]


# ------------------------------------------------------------------ the arena
def test_bradley_terry_recovers_planted_strengths():
    rng = random.Random(0)
    true = {"a": 0.0, "b": 0.5, "c": 1.0}
    battles = []
    for _ in range(6000):
        i, j = rng.sample(list(true), 2)
        p = 1 / (1 + math.exp(-(true[i] - true[j])))
        battles.append(dict(i=i, j=j, y=1.0 if rng.random() < p else 0.0))
    fit = bradley_terry(battles, ["a", "b", "c"])
    assert abs(fit["beta"]["b"] - 0.5) < 0.1 and abs(fit["beta"]["c"] - 1.0) < 0.1
    r = elo(fit["beta"])
    assert round(ELO_PER_LOGIT, 1) == 173.7 and r["a"] == 1000.0
    ci = bootstrap_ratings(battles[:1500], ["a", "b", "c"], B=50)
    assert ci["b"][0] < 1000 + 173.7 * 0.5 < ci["b"][1] + 60


def test_style_feature_absorbs_a_planted_length_preference():
    rng = random.Random(1)
    battles = []
    for _ in range(5000):
        dl = rng.randint(-10, 10)
        p = 1 / (1 + math.exp(-(0.0 + 0.1 * dl)))          # equal strengths, voters like length
        battles.append(dict(i="x", j="y", y=1.0 if rng.random() < p else 0.0, x=[dl]))
    fit = bradley_terry(battles, ["x", "y"], n_features=1)
    assert abs(fit["theta"][0] - 0.1) < 0.02 and abs(fit["beta"]["y"]) < 0.1


def test_best_of_n_matches_chapter_step15():
    assert [round(best_of_n_inflation(n), 3) for n in (3, 10, 27, 50)] == [0.846, 1.539, 1.998, 2.249]
