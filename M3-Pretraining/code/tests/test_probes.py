"""M3 Stage 6 gate: the probe set is the fixed twenty prompts — and this test is
what keeps it fixed.  If the hash assertion ever fails, the probe file was
edited, and every cross-module comparison (M4–M7) is void until it is restored.
Run: python -m pytest tests/test_probes.py -q"""
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "probes"))
from run_probes import load_prompts, prompts_sha256  # noqa: E402

M3_SHA256 = "1e8433b4c8b2dee5af8dfcd33b9fb222664aeeb0b60d22919468cf116a123a88"


def test_twenty_prompts_four_families_of_five():
    p = load_prompts()
    assert len(p) == 20 and len({x["id"] for x in p}) == 20
    assert Counter(x["family"] for x in p) == {"continuation": 5, "arithmetic": 5, "instruction": 5, "format": 5}


def test_arithmetic_expected_answers_are_correct():
    exp = {x["id"]: x["expected"] for x in load_prompts()}
    assert [exp[f"A{i}"] for i in range(1, 6)] == [str(7 + 5 - 3), str(4 * 3 + 2), str(12 - 5 + 3),
                                                    str((9 - 4) * 6), str(3 * 8 + 5)]


def test_probe_set_unchanged_since_m3():
    assert prompts_sha256() == M3_SHA256
