"""M10 Stages 8–10 gate, part 1: the paired comparison and Holm (step 27), the k sweep (step 36),
the position experiment's arrangement (step 29) and the counting route (step 28)."""
import json
import os

import pytest

from app import ablate, position, route
from app.corpus import ledger
from app.items import Item, save_jsonl
from app.toy import Q, Q2, Q_COUNT, RECORDS


def test_step27_chapter_numbers(capsys):
    ablate.chapter()
    out = capsys.readouterr().out
    for s in ("p 0.00029", "MDE 0.058", "p 0.052", "MDE 0.049", "p 0.17", "p 7e-08", "MDE 0.067"):
        assert s in out
    assert out.count("Holm reject") == 2 and out.count("Holm retain") == 2


def test_paired_counts_only_discordant_items():
    base = {f"P-{i}": dict(A=1) for i in range(10)} | {f"P-{i}": dict(A=0) for i in range(10, 20)}
    other = {f"P-{i}": dict(A=1) for i in range(3, 13)} | {f"P-{i}": dict(A=0) for i in list(range(3)) + list(range(13, 20))}
    r = ablate.paired(base, other)
    assert (r["n"], r["b"], r["c"]) == (20, 3, 3) and r["delta"] == 0 and r["p"] == 1.0


def _fake_run(d, name, answers, k=5, ms=10.0, tokens=100):
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "outputs.jsonl"), "w") as f:
        for iid, (ans, ctx) in answers.items():
            f.write(json.dumps(dict(id=iid, sample="greedy", output=f"Answer: {ans}\nSources: R-{iid}",
                                    context_records=ctx, check={"passed": True}, timings_ms={"rerank": ms / 2, "generate": ms / 2},
                                    usage={}, cost=0.0)) + "\n")
    json.dump(dict(config=dict(name=name, k=k), cost=0.0, usage=dict(input_tokens=tokens * len(answers))),
              open(os.path.join(d, "manifest.json"), "w"))


def test_compare_and_k_sweep_on_written_runs(tmp_path):
    priv = tmp_path / "private"
    items = [Item(id=f"P-{i:04d}", kind="single", question="q", field="units", truth=i + 1, truth_id=f"R-P-{i:04d}")
             for i in range(40)]
    save_jsonl(items, str(priv / "items.jsonl"))
    right = {it.id: (it.truth, [it.truth_id]) for it in items}
    wrong_first_12 = {it.id: ((it.truth + 1) if n < 12 else it.truth, [it.truth_id]) for n, it in enumerate(items)}
    _fake_run(priv / "runs" / "base", "base", right, ms=100)
    _fake_run(priv / "runs" / "worse", "worse", wrong_first_12, ms=60)
    _fake_run(priv / "runs" / "same", "same", right, k=2, tokens=40)
    rows = ablate.compare(str(priv), str(priv / "runs" / "base"), [str(priv / "runs" / "worse"), str(priv / "runs" / "same")])
    assert rows[0]["A"] == 40 and rows[1]["A"] == 28
    assert (rows[1]["b"], rows[1]["c"], rows[1]["delta"]) == (12, 0, 0.3) and rows[1]["p"] == pytest.approx(2 * 0.5 ** 12)
    assert rows[1]["reject"] and not rows[2]["reject"] and rows[1]["latency"] - rows[0]["latency"] == -40
    ks = ablate.k_sweep(str(priv), str(priv / "runs" / "base"), [str(priv / "runs" / "same")])
    assert [r["k"] for r in ks] == [5, 2] and ks[1]["tokens"] == 40


def test_position_arrangement():
    assert position.positions_for(5) == [1, 3, 5] and position.positions_for(2) == [1, 2]
    others = [dict(record_id=r, chunk_id=r) for r in ("a", "b", "c", "d")]
    t = dict(record_id="T", chunk_id="T")
    assert [c["record_id"] for c in position.permute(others, t, 3)] == ["a", "b", "T", "c", "d"]
    ranked = [dict(record_id=r, chunk_id=r + "#0") for r in ("a", "b", "c", "d", "e", "f", "T")]
    truth, oth, ins = position.arrange(ranked, {"T": [dict(record_id="T", chunk_id="T#0")]}, "T", 5)
    assert ins and truth["chunk_id"] == "T#0" and [c["record_id"] for c in oth] == ["a", "b", "c", "d"]
    truth, oth, ins = position.arrange(ranked[:2] + ranked[-1:], {}, "T", 5)
    assert not ins and len(oth) == 2


def test_step28_route():
    led = ledger(RECORDS)
    assert route.is_counting(Q_COUNT) and not route.is_counting(Q) and not route.is_counting(Q2)
    r = route.count(Q_COUNT, led)
    assert r["count"] == 4 and r["ids"] == ["T26-001", "T26-003", "T26-004", "T26-006"]
    assert route.conditions("How many recalls announced in 2025 were for products made in Vietnam?") == \
        dict(year=2025, country="vietnam")
    assert route.conditions("How many recalls announced in 2019 offered a replacement?") == dict(year=2019, remedy="replace")
    assert route.conditions("How many recalls announced in 2021 were for a tip-over hazard?") == \
        dict(year=2021, hazard="tip-over")
    assert route.count("How many recalls announced in 2026 were for a fall hazard?", led)["ids"] == ["T26-005"]


def test_route_answers_every_generated_counting_item():
    from app import corpus, data, items as items_mod
    rows, led, _ = corpus.build(data.synthetic(1500, 61), dict(source="synthetic"))
    for it in items_mod.counting_items(led, "r", 12):
        r = route.count(it.question, led)
        assert route.is_counting(it.question) and r["count"] == it.truth and r["ids"] == it.truth_ids
