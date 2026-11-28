"""M12 Stage 5 gate, and the module's success criterion: run_all.chapter_numbers reproduces every
number the chapter prints, at the precision the chapter prints it; editing the inputs file re-prices it."""
import csv
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from econ.inputs import load_inputs  # noqa: E402
from econ.run_all import chapter_numbers  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# (step, quantity) -> (value as the chapter prints it, decimals; None = five significant figures)
GOLDEN = {
    (1, "pretraining compute"): (4.5e26, None), (1, "pretraining GPU-hours"): (1.4286e8, None),
    (1, "pretraining cost"): (428.6, 1), (1, "pretraining run on Campus C"): (82.7, 1),
    (2, "RL GPU-hours"): (2.4762e8, None), (2, "RL cost"): (742.9, 1), (2, "RL generation share of hours"): (0.538, 3),
    (3, "experimentation"): (8628.6, 1), (3, "final-run share of R&D compute"): (0.1195, 4),
    (4, "Lab K cost per million output-equivalent tokens"): (1.1574, 4),
    (4, "output-equivalent tokens per task, blend"): (8480, 0),
    (4, "serving cost 2026"): (9814.8, 1), (4, "serving cost 2025"): (3888.6, 1),
    (5, "compute bill"): (19614.8, 1), (5, "share: pretraining"): (0.022, 3), (5, "share: rl"): (0.038, 3),
    (5, "share: experimentation"): (0.440, 3), (5, "share: serving"): (0.500, 3), (5, "GPUs held all year"): (746378, 0),
    (6, "Campus C IT load"): (129.6, 1), (6, "Campus C grid draw"): (149.04, 2),
    (7, "water flow per rack"): (3.10, 2), (7, "air flow per rack"): (10.7, 1), (9, "time to power"): (69, 0),
    (12, "IT capital per GPU"): (48611.11, 2), (13, "facility capital per GPU"): (23400.00, 2),
    (14, "book capital per calendar hour"): (1.3006, 4), (16, "economic capital per calendar hour"): (1.7138, 4),
    (18, "energy per busy hour"): (0.18030, 5), (19, "other operating cost per hour"): (0.06164, 5),
    (20, "economic cost per sold hour"): (2.4132, 4), (20, "book cost per sold hour"): (1.8967, 4),
    (21, "capital share of the sold hour"): (0.888, 3), (21, "largest tornado swing (IT life)"): (1.3593, 4),
    (21, "model per MW of IT per year"): (7.51, 2),
    (22, "owner cost under contract, hyperscaler"): (1.9558, 4), (22, "implied life at $3.00, hyperscaler"): (2.62, 2),
    (22, "owner cost under contract, neocloud"): (2.2435, 4), (22, "implied life at $3.00, neocloud"): (3.02, 2),
    (23, "tokens at the owner's cost"): (0.7545, 4),
    (24, "first-year depreciation"): (820.3, 1),
    (25, "operating profit at 3-year life"): (452.6, 1), (25, "operating profit at 5-year life"): (919.2, 1),
    (25, "operating profit at 6-year life"): (1035.9, 1), (25, "2026 cohort: depreciation difference 3 vs 6 years"): (70.8, 1),
    (26, "cash breakeven rent"): (1.5965, 4), (26, "coverage at $3.00"): (2.04, 2), (26, "coverage at $1.20"): (0.71, 2),
    (27, "round-trip share"): (0.2775, 4),
    (28, "run-rate, method A"): (45.4, 1), (28, "run-rate, method B"): (41.88, 2),
    (29, "Anthropic H1 gross margin, reported"): (0.854, 3), (29, "Anthropic H1 gross margin, serving"): (0.651, 3),
    (29, "Anthropic H1 gross margin, all_compute"): (0.451, 3), (29, "Lab K gross margin, reported"): (0.804, 3),
    (29, "Lab K gross margin, serving"): (0.659, 3), (29, "Lab K gross margin, all_compute"): (0.510, 3),
    (30, "agentic-only subscriber margin"): (0.498, 3),
    (32, "end customers must pay, 6-year life"): (313.7, 1), (32, "end customers must pay, 5-year life"): (347.4, 1),
    (32, "end customers must pay, 3-year life"): (483.0, 1), (32, "Cahn's rule"): (1424, 0),
    (37, "agent session, cached"): (1.631, 3), (37, "agent session, uncached"): (11.56, 2),
    (38, "Startup Q margin, Year A"): (0.605, 3), (38, "Startup Q margin, Year B"): (-0.298, 3),
    (38, "heaviest tenth's share of cost"): (0.477, 3),
    (39, "metered margin"): (0.231, 3), (39, "capped plan, heavy user pays"): (322.87, 2),
}


def _matches(value, printed, decimals):
    if decimals is None:
        return f"{value:.5g}" == f"{printed:.5g}"
    return round(value, decimals) == round(printed, decimals)


def test_every_chapter_number():
    got = {(s, q): v for s, q, v, _ in chapter_numbers(load_inputs())}
    assert set(got) == set(GOLDEN), set(got) ^ set(GOLDEN)
    bad = [(k, got[k], GOLDEN[k][0]) for k in GOLDEN if not _matches(got[k], *GOLDEN[k])]
    assert not bad, bad


def test_editing_the_inputs_reprices_the_chapter(tmp_path):
    doc = load_inputs()
    doc["inputs"]["rack_price"]["value"] = 3.9e6                   # the dear end of its range
    p = tmp_path / "inputs.json"
    p.write_text(json.dumps(doc))
    got = {(s, q): v for s, q, v, _ in chapter_numbers(load_inputs(str(p)))}
    assert round(got[(20, "economic cost per sold hour")], 4) == 2.6117     # step 21's tornado end
    assert got[(1, "pretraining cost")] == {(s, q): v for s, q, v, _ in chapter_numbers(load_inputs())}[(1, "pretraining cost")]


def test_run_all_writes_the_csvs(tmp_path):
    out = tmp_path / "econ_out"
    subprocess.run([sys.executable, os.path.join(ROOT, "econ", "run_all.py"), "--out-dir", str(out)], check=True,
                   capture_output=True)
    for name in ("chapter_numbers", "tornado", "utilisation_sweep", "rate_sweep", "life_sweep"):
        assert (out / f"{name}.csv").exists()
    with open(out / "chapter_numbers.csv") as f:
        assert len(list(csv.DictReader(f))) == len(GOLDEN)
