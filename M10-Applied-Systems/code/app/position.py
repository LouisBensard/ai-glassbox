"""app/position.py — M10 Stage 9: does the position of the right passage matter? (chapter step 29)

  permute()   the same k chunks with the truth record's chunk at position j (1 = nearest the brief)
  run()       every program-keyed item answered three times, truth at positions 1, ⌈k/2⌉ and k;
              one run directory per position, in M7's run format; compared by app/ablate.py

This is a controlled experiment, not a configuration of the system: it uses each
item's truth record to arrange the context, so that every context holds the truth and
only its position varies. When retrieval did not keep the truth record, its best-ranked
chunk on the shortlist (or its first chunk) is put in, displacing the weakest other chunk.

Usage (from the repo root):
  python -m app.position --chunks app_out/chunks_record.jsonl --dense app_out/dense_bge \\
      --reranker cross-encoder/ms-marco-MiniLM-L6-v2 --private app/private
  python -m app.ablate --private app/private --base app/private/runs/position_3 \\
      --runs app/private/runs/position_1 app/private/runs/position_5
"""
from __future__ import annotations

import argparse
import json
import math
import os

from app import context
from app.run import Config, build_stack, load_run


def permute(others: list[dict], truth: dict, j: int) -> list[dict]:
    """others: the k − 1 other chunks, best first; returns k chunks with truth at position j."""
    assert 1 <= j <= len(others) + 1
    return list(others[:j - 1]) + [truth] + list(others[j - 1:])


def arrange(ranked: list[dict], chunks_by_record: dict[str, list[dict]], truth_id: str, k: int) -> tuple[dict, list[dict], bool]:
    """(the truth chunk, the k − 1 best other chunks, whether the truth had to be inserted)."""
    mine = [c for c in ranked if c["record_id"] == truth_id]
    inserted = not any(c["record_id"] == truth_id for c in ranked[:k])
    truth = mine[0] if mine else chunks_by_record[truth_id][0]
    others = [c for c in ranked if c["record_id"] != truth_id][:k - 1]
    return truth, others, inserted


def positions_for(k: int) -> list[int]:
    return sorted({1, math.ceil(k / 2), k})


def run(items: list, stack, private: str, manifest: dict, log_every: int = 50) -> dict[int, str]:
    """Retrieve once per item, then answer once per position from the same chunks."""
    import datetime as dt                                                   # noqa: PLC0415
    k = stack.cfg.k
    js = positions_for(k)
    by_rec: dict[str, list[dict]] = {}
    for c in stack.chunks:
        by_rec.setdefault(c["record_id"], []).append(c)
    single = [i for i in items if i.kind == "single"]
    outs = {j: os.path.join(private, "runs", f"position_{j}") for j in js}
    files = {}
    for j, d in outs.items():
        os.makedirs(d, exist_ok=True)
        files[j] = open(os.path.join(d, "outputs.jsonl"), "w", encoding="utf-8")
    recs = {j: [] for j in js}
    n_inserted = 0
    for n, it in enumerate(single):
        ranked, tr, ms = stack.retrieve(it.question)
        truth, others, inserted = arrange(ranked, by_rec, it.truth_id, k)
        n_inserted += inserted
        for j in js:
            ctx = permute(others, truth, j)
            r = dict(id=it.id, sample="greedy", **stack.answer_with(it.question, ctx, ms=ms))
            r.update(trace=dict(tr, truth_inserted=inserted), position=j)
            recs[j].append(r)
            files[j].write(json.dumps(r, ensure_ascii=False) + "\n")
        if log_every and (n + 1) % log_every == 0:
            print(f"  {n + 1}/{len(single)} items")
    for j, d in outs.items():
        files[j].close()
        rs = recs[j]
        tot = lambda key: sum(r["usage"].get(key, 0) for r in rs if isinstance(r["usage"].get(key, 0), (int, float)))  # noqa: E731
        man = dict(manifest, config=dict(vars(stack.cfg), name=f"position_{j}", order=f"truth_at_{j}"),
                   brief_sha256=manifest.get("brief_sha256"), n_items=len(rs), truth_inserted=n_inserted,
                   usage=dict(input_tokens=tot("input_tokens"), output_tokens=tot("output_tokens"),
                              estimated=any(r["usage"].get("estimated") for r in rs)),
                   cost=round(sum(r["cost"] for r in rs), 6),
                   n_abstained=0, n_check_failed=sum(not r["check"]["passed"] for r in rs),
                   n_retried=sum(r["retried"] for r in rs),
                   finished=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"))
        json.dump(man, open(os.path.join(d, "manifest.json"), "w"), indent=2)
    return outs


if __name__ == "__main__":
    from app.items import load_all                                          # noqa: PLC0415
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chunks", required=True)
    ap.add_argument("--dense", required=True)
    ap.add_argument("--reranker", default="cross-encoder/ms-marco-MiniLM-L6-v2")
    ap.add_argument("--private", required=True)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--stub", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--toy", action="store_true")
    a = ap.parse_args()
    if a.toy:
        x = [dict(record_id=r, chunk_id=r) for r in ("T26-006",)]
        t = dict(record_id="T26-003", chunk_id="T26-003")
        print("step 29  k 2: positions", positions_for(2), [[c["record_id"] for c in permute(x, t, j)] for j in positions_for(2)])
        print("         k 5: positions", positions_for(5), "[1, 3, 5]")
    else:
        items = load_all(a.private)
        cfg = Config(name="position", k=a.k)
        stack, man = build_stack(cfg, a.chunks, a.dense, a.reranker, stub=a.stub, device=a.device)
        import hashlib                                                      # noqa: PLC0415
        man.update(brief_sha256=hashlib.sha256(context.BRIEF.encode()).hexdigest())
        if a.limit:
            items = [i for i in items if i.kind == "single"][:a.limit]
        outs = run(items, stack, a.private, man)
        m = load_run(next(iter(outs.values())))[0]
        print(f"position runs: {', '.join(outs.values())}; {m['n_items']} items each; truth inserted on "
              f"{m['truth_inserted']} (retrieval had not kept it); compare with app.ablate (base = the middle position)")
