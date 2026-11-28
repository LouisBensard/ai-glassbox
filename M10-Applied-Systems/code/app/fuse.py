"""app/fuse.py — M10 Stage 5: reciprocal rank fusion (chapter step 18).

  rrf()   merge ranked lists by rank alone: RRF(c) = Σ_ℓ 1[c ∈ ℓ] / (k + rank_ℓ(c))

Usage (from the repo root):
  python -m app.fuse --toy        # step 18's table, against the chapter
"""
from __future__ import annotations

import argparse

K_RRF = 60


def rrf(lists: list[list[str]], k: int = K_RRF, m: int | None = None) -> list[tuple[str, float]]:
    """lists: ranked ids, best first (a repeated id keeps its best rank). Returns
    (id, score) best first, truncated to m; ties broken by the order of first
    appearance across the lists, so a run is reproducible."""
    score: dict[str, float] = {}
    first: dict[str, int] = {}
    n = 0
    for lst in lists:
        seen = set()
        for rank, c in enumerate(lst, 1):
            if c in seen:
                continue
            seen.add(c)
            score[c] = score.get(c, 0.0) + 1.0 / (k + rank)
            if c not in first:
                first[c] = n
                n += 1
    out = sorted(score.items(), key=lambda kv: (-kv[1], first[kv[0]]))
    return out[:m] if m else out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--toy", action="store_true")
    a = ap.parse_args()
    if a.toy:
        lex = ["T26-006", "T26-003"]
        dense = ["T26-003", "T26-002", "T26-006", "T26-005", "T26-001", "T26-004"]
        print("step 18  k 60: " + ", ".join(f"{c} {s:.5f}" for c, s in rrf([lex, dense])))
        print("         [T26-003 0.03252, T26-006 0.03227, T26-002 0.01613, T26-005 0.01562, T26-001 0.01538,"
              " T26-004 0.01515]")
        print(f"         shortlist m 4: {[c for c, _ in rrf([lex, dense], m=4)]}  [003, 006, 002, 005]")
        one, both = rrf([["a"], []])[0][1], rrf([["x", "b"], ["y", "b"]])
        print(f"         first in one list {one:.4f} [0.0164]; second in both {dict(both)['b']:.4f} [0.0323];"
              f" k 0: {rrf([['a'], []], k=0)[0][1]:.1f} vs {dict(rrf([['x', 'b'], ['y', 'b']], k=0))['b']:.1f} [1.0 vs 1.0]")
