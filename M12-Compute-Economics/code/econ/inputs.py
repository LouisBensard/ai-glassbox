"""minigpt/econ/inputs.py — the inputs file and its dates (infrastructure, taught nowhere).

  load_inputs     read econ/inputs.json (or another path) and check each entry's schema
  value           an entry's value, or its low or high end
  stale_entries   entries of a datable kind whose 'checked' date is more than N days old
"""
from __future__ import annotations

import datetime as dt
import json
import os

DEFAULT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "inputs.json")
KINDS = {"declared", "physical", "disclosed", "reported", "estimate", "market"}
DATABLE = {"disclosed", "reported", "estimate", "market"}      # kinds that go out of date
REQUIRED = ("value", "unit", "kind", "section", "step", "source", "as_of", "checked")


class InputError(ValueError):
    pass


def load_inputs(path: str | None = None) -> dict:
    """The whole file, after checking every entry: required fields present, a known
    kind, a parseable checked date, and low <= value <= high where a range is given."""
    with open(path or DEFAULT_PATH) as f:
        doc = json.load(f)
    for name, e in doc["inputs"].items():
        missing = [k for k in REQUIRED if k not in e]
        if missing:
            raise InputError(f"{name}: missing {missing}")
        if e["kind"] not in KINDS:
            raise InputError(f"{name}: unknown kind {e['kind']!r}")
        dt.date.fromisoformat(e["checked"])
        if ("low" in e) != ("high" in e):
            raise InputError(f"{name}: a range needs both low and high")
        if "low" in e and not (e["low"] <= e["value"] <= e["high"]):
            raise InputError(f"{name}: value {e['value']} outside [{e['low']}, {e['high']}]")
    return doc


def value(doc: dict, name: str, end: str = "value"):
    """doc's entry `name`: its value, or end='low' / 'high' for a range's ends."""
    e = doc["inputs"][name]
    return e[end] if end != "value" else e["value"]


def stale_entries(doc: dict, today: dt.date, days: int | None = None) -> list[tuple[str, int]]:
    """(name, age in days) for each datable entry checked more than `days` ago
    (default: the file's stale_after_days)."""
    limit = doc.get("stale_after_days", 90) if days is None else days
    out = []
    for name, e in doc["inputs"].items():
        if e["kind"] in DATABLE:
            age = (today - dt.date.fromisoformat(e["checked"])).days
            if age > limit:
                out.append((name, age))
    return sorted(out, key=lambda t: -t[1])
