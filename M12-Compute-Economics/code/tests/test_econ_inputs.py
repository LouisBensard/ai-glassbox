"""M12 Stage 0 gate: the inputs file is well formed, dated, and internally consistent."""
import datetime as dt
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from econ.explore_inputs import STEPS_WITH_EXAMPLES, consistency_checks  # noqa: E402
from econ.inputs import DATABLE, InputError, load_inputs, stale_entries  # noqa: E402


def test_schema_and_ranges():
    doc = load_inputs()                       # raises on a missing field, unknown kind, bad date or bad range
    assert len(doc["inputs"]) >= 80
    for name, e in doc["inputs"].items():
        assert e["unit"], name
        assert isinstance(e["step"], list) and e["step"], name
        if e["kind"] in DATABLE:
            assert e["source"], f"{name}: a datable figure needs a source"


def test_every_worked_step_draws_on_the_file():
    doc = load_inputs()
    used = set()
    for e in doc["inputs"].values():
        used.update(e["step"])
    assert STEPS_WITH_EXAMPLES <= used


def test_identities_hold():
    assert all(holds for *_, holds in consistency_checks(load_inputs()))


def test_staleness_is_by_kind_and_date():
    doc = load_inputs()
    assert stale_entries(doc, dt.date(2026, 11, 14)) == []
    later = stale_entries(doc, dt.date(2027, 3, 1))
    names = {n for n, _ in later}
    assert "gb200_prices" in names and "electricity_price" in names
    assert "rack_price" not in names and "cp_water" not in names      # declared and physical never go stale


def test_bad_files_are_refused(tmp_path):
    doc = load_inputs()
    bad = json.loads(json.dumps(doc))
    bad["inputs"]["rack_price"]["value"] = 5e6                         # outside its own range
    p = tmp_path / "bad.json"
    p.write_text(json.dumps(bad))
    with pytest.raises(InputError):
        load_inputs(str(p))
    bad = json.loads(json.dumps(doc))
    del bad["inputs"]["pue"]["checked"]
    p.write_text(json.dumps(bad))
    with pytest.raises(InputError):
        load_inputs(str(p))
