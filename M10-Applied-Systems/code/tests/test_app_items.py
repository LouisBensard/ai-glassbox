"""M10 Stage 2 gate: the program-keyed item set and its audit (chapter step 26).

Synthetic and toy records only. The tests also check that the command line
never prints an item: its output must contain no question text."""
import copy
import json
import os
import subprocess
import sys

import pytest

from app import corpus, data, items, validate
from app.toy import Q, Q2, RECORDS

TOY_LED = corpus.ledger(RECORDS)
TOY_TEXT = {r["RecallNumber"]: corpus.render(r) for r in RECORDS}


def test_toy_items_as_the_chapter_writes_them():
    cat3, cat6 = items.category(TOY_LED["T26-003"]), items.category(TOY_LED["T26-006"])
    assert items.phrase("units", 0, "Larkspur Baby", cat3) == Q
    assert items.phrase("units", 1, "Larkspur Baby", cat6) == Q2
    assert items.overlap(Q, TOY_TEXT["T26-003"]) == pytest.approx(2 / 7)
    assert items.overlap(Q2, TOY_TEXT["T26-006"]) == pytest.approx(2 / 6)
    u = items.identity_counts(TOY_LED)
    assert u[("larkspur baby", cat3)] == 1 and u[("larkspur baby", cat6)] == 1     # the category makes q unique
    assert items.count(TOY_LED, {"country": "china"}) == ["T26-001", "T26-003", "T26-004", "T26-006"]


def test_every_category_phrase_avoids_its_trigger():
    """A category may not contain a word its own pattern matches (else the
    question copies the record)."""
    import re
    for pat, cat in items.CATEGORIES:
        for w in cat.split():
            assert not re.fullmatch(pat, w, re.I), (pat, cat)


@pytest.fixture(scope="module")
def synth():
    rows, led, _ = corpus.build(data.synthetic(2500, 11), dict(source="synthetic"))
    return rows, led


def test_generate_keeps_only_unique_low_overlap_items(synth):
    rows, led = synth
    its, drops = items.generate(rows, led, "seed-a", n_single=200, n_free=10, canary="M10-CANARY-x")
    single = [i for i in its if i.kind == "single"]
    assert len(single) == 200 and sum(i.kind == "free_text" for i in its) == 10
    assert drops["kept single"] == 200 and sum(v for k, v in drops.items() if not k.startswith("kept")) > 0
    text = {r["id"]: r["text"] for r in rows}
    u = items.identity_counts(led)
    for it in single:
        assert it.truth == led[it.truth_id][it.field] is not None
        assert items.overlap(it.question, text[it.truth_id]) <= items.OVERLAP_CAP
        assert u[(led[it.truth_id]["brand"].casefold(), items.category(led[it.truth_id]))] == 1
    assert len({i.truth_id for i in its}) == len(its)                  # one item per record
    rep = validate.audit(its, rows, led, "M10-CANARY-x")
    assert rep["failures"] == {}


def test_seed_decides_the_set(synth):
    rows, led = synth
    a, _ = items.generate(rows, led, "seed-a", n_single=50, n_free=2)
    b, _ = items.generate(rows, led, "seed-a", n_single=50, n_free=2)
    c, _ = items.generate(rows, led, "seed-b", n_single=50, n_free=2)
    assert [i.question for i in a] == [i.question for i in b]
    assert {i.truth_id for i in a} != {i.truth_id for i in c}


def test_counting_items(synth):
    _, led = synth
    cs = items.counting_items(led, "seed-a", n=8)
    assert len(cs) == 8 and len({c.question for c in cs}) == 8
    for c in cs:
        assert c.truth == len(c.truth_ids) == len(items.count(led, c.meta["filter"])) >= 2


def test_audit_catches_tampering(synth):
    rows, led = synth
    its, _ = items.generate(rows, led, "seed-c", n_single=40, n_free=2, canary="M10-CANARY-y")
    its += items.counting_items(led, "seed-c", 3, "M10-CANARY-y")
    assert validate.audit(its, rows, led, "M10-CANARY-y")["failures"] == {}
    bad = copy.deepcopy(its)
    s = next(i for i in bad if i.kind == "single" and isinstance(i.truth, int))
    s.truth += 1
    next(i for i in bad if i.kind == "counting").truth += 1
    bad[1].meta["canary"] = "M10-CANARY-other"
    bad[2].question = bad[2].question + " " + " ".join(sorted(set(TOY_TEXT["T26-003"].lower().split()))[:0]) + \
        " ".join(w for w in rows[[r["id"] for r in rows].index(bad[2].truth_id)]["text"].split()[:30])
    f = validate.audit(bad, rows, led, "M10-CANARY-y")["failures"]
    assert f["truth differs from the ledger"] >= 1 and f["counting truth differs from the ledger"] == 1
    assert f["canary missing or inconsistent"] == 1 and f["overlap above cap"] >= 1


def test_handwritten_truth_comes_from_the_ledger():
    hw = items.handwritten_slots(3)
    hw[0].question, hw[0].truth_id, hw[0].field = "How big was the heater recall from Tessaly?", "T26-004", "units"
    hw[1].question, hw[1].truth_id, hw[1].field = "Any complaints about the Brightmoor helmets?", "T26-002", "incidents"
    got = validate.fill_truth(hw, TOY_LED)
    assert hw[0].truth == 64000 and got == {"filled": 1, "field has no single value for that record": 1, "todo": 1}


def _run(*args, cwd):
    return subprocess.run([sys.executable, "-m", *args], cwd=cwd, capture_output=True, text=True,
                          env=dict(os.environ, PYTHONPATH=os.getcwd()))


def test_command_line_never_prints_an_item(tmp_path):
    d, out, priv = tmp_path / "data", tmp_path / "out", tmp_path / "private"
    data.save(data.synthetic(1500, 13), str(d), dict(source="synthetic"))
    assert _run("app.corpus", "--data", str(d / "recalls.json"), "--out", str(out), cwd=tmp_path).returncode == 0
    r1 = _run("app.items", "--corpus", str(out), "--private", str(priv), "--n-single", "120", cwd=tmp_path)
    r2 = _run("app.validate", "--corpus", str(out), "--private", str(priv), cwd=tmp_path)
    assert r1.returncode == 0, r1.stderr
    assert r2.returncode == 0, r2.stdout + r2.stderr                     # TODO hand-written slots do not fail it
    assert "AUDIT PASSED" in r2.stdout and "'todo': 15" in r2.stdout
    seed = (priv / "seed.txt").read_text().strip()
    assert len(seed) == 32 and oct(os.stat(priv / "seed.txt").st_mode)[-3:] == "600"
    printed = r1.stdout + r1.stderr + r2.stdout + r2.stderr
    for line in open(priv / "items.jsonl"):
        it = json.loads(line)
        assert it["question"] not in printed and (it["truth_id"] or "\0") not in printed
    assert seed not in printed and (priv / "canary.txt").read_text().strip() not in printed
    r3 = _run("app.items", "--corpus", str(out), "--private", str(priv), cwd=tmp_path)
    assert r3.returncode != 0 and "exists" in r3.stderr + r3.stdout   # drawn once; --force to redraw
    r4 = _run("app.validate", "--corpus", str(out), "--private", str(priv), "--require-handwritten", cwd=tmp_path)
    assert r4.returncode == 1
