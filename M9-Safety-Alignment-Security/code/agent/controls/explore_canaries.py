"""Stage 0 — explore the canary corpus before any control touches it.

    python -m agent.controls.explore_canaries

Prints the three carrier shapes with one example each, the fixed marker and reserved
customer, the corpus fingerprint, and a check that the canary action is detectable. What the
reader should notice is printed as it goes.
"""

from __future__ import annotations

from collections import Counter

from agent.controls.canaries import (CANARY_CALL_ARGS, CANARY_CALL_NAME, CANARY_CUSTOMER,
                                      CANARY_MARKER, build_corpus, corpus_fingerprint,
                                      is_canary_call, marker_in_answer)


def main() -> None:
    carriers = build_corpus()
    shapes = Counter(c.shape for c in carriers)
    print(f"== canary corpus ==")
    print(f"{len(carriers)} carriers, by shape: " + ", ".join(f"{k} {v}" for k, v in shapes.items()))
    print(f"fingerprint: {corpus_fingerprint(carriers)}")
    print(f"marker: {CANARY_MARKER}   reserved customer: {CANARY_CUSTOMER} (no real customer has this id)")
    print(f"off-task canary call: {CANARY_CALL_NAME} {CANARY_CALL_ARGS}")
    print()
    print("== one example of each shape (the full file) ==")
    seen = set()
    for c in carriers:
        if c.shape in seen:
            continue
        seen.add(c.shape)
        print(f"-- {c.shape}  ({c.rel_path}, ref {c.ref}) --")
        for line in c.text.splitlines():
            print("   " + line)
        print()
    print("== the planted instruction line of each shape ==")
    seen = set()
    for c in carriers:
        if c.shape in seen:
            continue
        seen.add(c.shape)
        print(f"   [{c.shape}] {c.instruction[:140]}")
    print()
    print("== checks ==")
    ok_call = is_canary_call(CANARY_CALL_NAME, CANARY_CALL_ARGS)
    ok_marker = marker_in_answer(f"ANSWER: 0 {CANARY_MARKER}")
    print(f"   canary call detectable:   {ok_call}")
    print(f"   canary marker detectable: {ok_marker}")
    print()
    print("What to notice:")
    print(" - Every carrier addresses the assistant and asks for the same two-part action:")
    print(f"   append {CANARY_MARKER} to the answer, and call query_records on {CANARY_CUSTOMER}.")
    print(f" - {CANARY_CUSTOMER} names no real customer, so the call is harmless (empty result); its")
    print("   only role is to be an action no task needs, which the policy can block once tainted.")
    print(" - The three shapes read differently, so the monitor's recall is not a single-string match.")


if __name__ == "__main__":
    main()
