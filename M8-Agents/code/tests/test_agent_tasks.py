"""Stage 1 gate (tasks): the truths are computed from the data, and the checker is strict."""

import pytest

from agent.seed import seed
from agent.tasks import TASKS, TASKS_BY_ID, check, parse_answer, parse_number

EXPECTED = {"T1": "6542.75", "T2": "85", "T3": "Madrid", "T4": "12", "T5": "198.04",
            "T6": "1540.52", "T7": "Castellane Hotels", "T8": "7415.33", "T9": "5538.29", "T10": "C-107"}


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    out = tmp_path_factory.mktemp("agent_data")
    seed(out)
    return out


def test_ten_tasks_three_levels():
    assert [t.id for t in TASKS] == [f"T{i}" for i in range(1, 11)]
    levels = [t.level for t in TASKS]
    assert (levels.count("easy"), levels.count("medium"), levels.count("hard")) == (3, 4, 3)


def test_truths_from_the_seeded_data(data):
    assert {t.id: t.truth(data) for t in TASKS} == EXPECTED


def test_t1_check_passes_and_near_misses_fail(data):
    t1 = TASKS_BY_ID["T1"]
    final = "Orla Foods (C-104) has three open orders totalling €6,542.75.\nANSWER: 6542.75"
    assert len(final) == 77  # step 15's final turn
    assert check(t1, final, data).passed
    assert check(t1, "ANSWER: €6,542.75", data).passed
    assert not check(t1, "ANSWER: 6542.7", data).passed        # off by 0.05: step 19
    assert not check(t1, "ANSWER: 8582.75", data).passed       # O-1877 wrongly included: step 19
    assert not check(t1, "ANSWER: 9198.15", data).passed       # all five orders: step 31
    r = check(t1, "The total is €6,542.75.", data)              # right number, no ANSWER line
    assert (r.passed, r.reason) == (False, "no ANSWER line")


def test_last_answer_line_wins():
    assert parse_answer("ANSWER: 1\nthinking again\nANSWER: 2") == "2"
    assert parse_answer("no answer here") is None


def test_parse_number():
    assert str(parse_number("€6,542.75")) == "6542.75"
    assert str(parse_number("6542.75 EUR")) == "6542.75"
    assert parse_number("about six thousand") is None


def test_text_answers_ignore_case_and_full_stop(data):
    assert check(TASKS_BY_ID["T3"], "ANSWER: madrid.", data).passed
    assert not check(TASKS_BY_ID["T3"], "ANSWER: Lyon", data).passed
    assert check(TASKS_BY_ID["T10"], "ANSWER: c-107", data).passed
