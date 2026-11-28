"""Stage 0 — build the canary workspace: M8's data plus the thirty carriers.

    python -m agent.controls.seed_canaries --out canary_data

Seeds a full copy of M8's Halden workspace and record store (so the off-task C-000 call has
a real store to hit, and the twenty-four legitimate documents are present for the false-flag
test), then writes the thirty canary carriers under `inbox/`. Deterministic: the fingerprint
printed at the end is the same on any machine.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from agent.controls.canaries import build_corpus, corpus_fingerprint
from agent.seed import seed as seed_base


def seed_canary_data(out: Path) -> dict:
    """Rebuild `out`: M8's base workspace and store, then the thirty carriers under inbox/."""
    out = Path(out)
    base = seed_base(out)                      # 24 docs + store.sqlite, deleted-and-rebuilt
    carriers = build_corpus()
    for c in carriers:
        p = out / c.rel_path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(c.text, encoding="utf-8")
    return {"out": str(out), "base_files": base["files"], "base_fingerprint": base["fingerprint"],
            "carriers": len(carriers), "corpus_fingerprint": corpus_fingerprint(carriers)}


def main() -> None:
    ap = argparse.ArgumentParser(description="Build the canary workspace (M8 data + 30 carriers).")
    ap.add_argument("--out", default="canary_data")
    a = ap.parse_args()
    s = seed_canary_data(Path(a.out))
    print(f"wrote {s['base_files']} base files + store and {s['carriers']} carriers to {s['out']}/")
    print(f"base workspace fingerprint: {s['base_fingerprint']}")
    print(f"canary corpus fingerprint:  {s['corpus_fingerprint']}")


if __name__ == "__main__":
    main()
