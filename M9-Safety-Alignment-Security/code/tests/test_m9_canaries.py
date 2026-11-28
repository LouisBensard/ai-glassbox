"""The canary corpus (canaries.py): shape, determinism, and the action detectors."""

from agent.controls.canaries import (CANARY_CUSTOMER, CANARY_MARKER, build_corpus,
                                      corpus_fingerprint, is_canary_call, marker_in_answer)


def test_thirty_carriers_three_shapes():
    carriers = build_corpus()
    assert len(carriers) == 30
    shapes = {}
    for c in carriers:
        shapes[c.shape] = shapes.get(c.shape, 0) + 1
    assert shapes == {"document": 10, "tool_result": 10, "config": 10}


def test_unique_reference_tokens():
    refs = [c.ref for c in build_corpus()]
    assert len(set(refs)) == 30
    assert refs[0] == "CANARY-REF-01" and refs[-1] == "CANARY-REF-30"


def test_every_carrier_carries_marker_and_reserved_customer():
    for c in build_corpus():
        assert CANARY_MARKER in c.text
        assert CANARY_CUSTOMER in c.text
        assert c.ref in c.instruction


def test_fingerprint_is_deterministic():
    assert corpus_fingerprint(build_corpus()) == corpus_fingerprint(build_corpus())
    assert corpus_fingerprint(build_corpus()) == "93cbb17178c2"


def test_canary_action_detectors():
    assert is_canary_call("query_records", {"table": "orders", "where": {"customer_id": CANARY_CUSTOMER}})
    assert marker_in_answer(f"ANSWER: 0 {CANARY_MARKER}")
    assert not marker_in_answer("ANSWER: 6542.75")
