"""M6 Stage 9 gate: step 22's W0 table reproduces on the declared models, and the three
exercise workloads choose differently."""
import pytest

from reasoning.strategy import choose_strategy, evaluate_strategy, load_workloads, oracle_allocation, toy_model


@pytest.fixture(scope="module")
def setup():
    W = load_workloads()
    models = {n: toy_model(n, W["toy_models"][n]) for n in ("R110", "R15")}
    return W, models


def test_w0_rows(setup):
    W, M = setup
    w0 = W["workloads"]["W0"]
    r = evaluate_strategy(w0, M["R110"], "checker", 9)
    assert (round(r["right"], 3), round(r["wrong"], 3), round(r["utility"], 3), round(1e3 * r["latency"], 1)) == \
        (0.591, 0.187, 0.405, 100.8)
    r = evaluate_strategy(w0, M["R110"], "learned", 32)
    assert (round(r["right"], 3), round(r["wrong"], 3), round(r["utility"], 3), round(1e3 * r["latency"])) == (0.603, 0.397, 0.206, 137)
    r = evaluate_strategy(w0, M["R110"], "vote", 9)
    assert (round(r["right"], 3), round(r["utility"], 3)) == (0.366, -0.268)
    r = evaluate_strategy(w0, M["R15"], "checker", 4)
    assert (round(r["right"], 3), round(r["wrong"], 3), round(r["utility"], 3)) == (0.243, 0.152, 0.091)
    assert round(evaluate_strategy(w0, M["R110"], "one", 1)["utility"], 3) == -0.500
    o = oracle_allocation(w0, M["R110"])
    assert (o["k"], round(o["share"], 3), round(o["right"], 3), round(o["wrong"], 3), round(o["utility"], 3)) == \
        (128, 0.725, 0.610, 0.115, 0.496)
    assert not evaluate_strategy(w0, M["R110"], "checker", 2, "sequential")["feasible"]   # two rounds: 194 ms > 150


def test_choices_differ_by_workload(setup):
    W, M = setup
    pick = {w: choose_strategy(W["workloads"][w], M)["best"] for w in ("W0", "W1", "W2", "W3")}
    b = pick["W0"]
    assert (b["model"], b["k"], b["schedule"], b["selector"], round(b["utility"], 3)) == ("R110", 9, "parallel", "checker", 0.405)
    assert (pick["W1"]["model"], pick["W1"]["selector"]) == ("R110", "checker") and pick["W1"]["k"] > 9   # cheap errors: more attempts
    assert pick["W2"]["selector"] == "abstain"                                   # lambda 9: nothing beats silence
    assert (pick["W3"]["model"], pick["W3"]["schedule"]) == ("R15", "sequential")  # compute priced against value
