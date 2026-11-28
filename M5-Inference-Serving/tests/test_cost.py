"""M5 Stage 10 gate: bench/cost.py reproduces chapter step 36's numbers exactly —
403,446 output tokens/s and $0.0033 per million (graph-captured), $0.0026 (floor),
$0.0117 (eager), $0.00029 per million input tokens, and the 8B comparison's
13,082 tokens/s and $0.103.
Run: python -m pytest tests/test_cost.py -q"""
from bench.cost import dollars_per_million, eight_b_example, step36_table
from model import CONFIGS


def test_step36():
    floor, graph, eager, inp = step36_table(CONFIGS["s110m"], 2.90, 0.6)
    assert round(graph["decode_tokens_per_s"]) == 480_388
    assert round(graph["request_us"], 1) == 158.6
    assert round(graph["tokens_per_s"]) == 403_446
    assert round(graph["usd_per_million_out"], 4) == 0.0033
    assert round(floor["tokens_per_s"]) == 511_169 and round(floor["usd_per_million_out"], 4) == 0.0026
    assert round(eager["tokens_per_s"]) == 115_056 and round(eager["usd_per_million_out"], 4) == 0.0117
    assert round(inp["usd_per_million_out"], 5) == 0.00029


def test_eight_b_and_formula():
    e = eight_b_example(2.90, 0.6)
    assert round(e["tokens_per_s"]) == 13_082 and round(e["usd_per_million_out"], 3) == 0.103
    assert abs(dollars_per_million(3600.0, 1.0, 1e6) - 1.0) < 1e-12      # $3600/h at a million tok/s: $1 per million
