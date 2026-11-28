"""M12 Stage 2 gate: the tornado and sweeps reproduce chapter steps 16, 20 and 21, and the CSVs round-trip."""
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from econ.hour import hour_inputs  # noqa: E402
from econ.inputs import load_inputs  # noqa: E402
from econ.sensitivity import rate_sweep, tornado, utilisation_sweep, write_csv  # noqa: E402

CHAPTER_TORNADO = [   # step 21's table: input, cost at the cheap end, at the dear end, swing
    ("IT useful life (years)", 2.0082, 3.3675, 1.3593),
    ("utilisation", 2.0521, 3.1755, 1.1234),
    ("cost of capital", 2.3444, 2.7728, 0.4284),
    ("rack price ($)", 2.2146, 2.6117, 0.3971),
    ("facility cost ($ per MW)", 2.3509, 2.6313, 0.2804),
    ("electricity price ($ per kWh)", 2.3306, 2.5532, 0.2225),
    ("facility life (years)", 2.3210, 2.4132, 0.0922),
    ("PUE", 2.4048, 2.4789, 0.0742),
    ("other operating cost ($ per kW-year)", 2.3875, 2.4389, 0.0514),
]


def test_tornado_reproduces_step_21():
    doc = load_inputs()
    rows = tornado(hour_inputs(doc), doc)
    got = [(r["input"], round(r["cost_cheap"], 4), round(r["cost_dear"], 4), round(r["swing"], 4)) for r in rows]
    assert got == CHAPTER_TORNADO
    assert all(round(r["base"], 4) == 2.4132 for r in rows)
    assert rows[0]["cheap_end"] == 7 and rows[0]["dear_end"] == 3      # the longer life is the cheap end


def test_sweeps_reproduce_steps_16_and_20():
    h = hour_inputs()
    us = utilisation_sweep(h)
    assert [round(r["economic"], 4) for r in us] == [4.7002, 3.7854, 3.1755, 2.7399, 2.4132, 2.1591, 2.0521, 1.9558]
    assert [round(r["book"], 4) for r in us] == [3.6672, 2.9590, 2.4868, 2.1496, 1.8967, 1.7000, 1.6171, 1.5426]
    assert [round(r["capital_per_calendar_hour"], 4) for r in rate_sweep(h)] == [1.6588, 1.7138, 2.0016, 2.1221]


def test_csv_round_trip(tmp_path):
    doc = load_inputs()
    rows = tornado(hour_inputs(doc), doc)
    path = write_csv(rows, str(tmp_path / "sub" / "tornado.csv"))
    with open(path) as f:
        back = list(csv.DictReader(f))
    assert [b["input"] for b in back] == [r["input"] for r in rows]
    assert abs(float(back[0]["swing"]) - rows[0]["swing"]) < 1e-12
