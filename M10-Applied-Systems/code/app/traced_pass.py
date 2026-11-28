"""app/traced_pass.py — M10 Stage 12: one real input through the whole repository, file by file and
function by function, printing the shapes and values at every step (the chapter's running example).

The input is the chapter's question q over its six toy records, and the counting question beside it.
The records are public and invented, so nothing private is printed. Every value below is computed by
the same functions the stack uses; at the end the assembled Stack answers q and must give the same
output as the step-by-step pass.

Usage (from the repo root):
  python -m app.traced_pass                                  # the Mac: bge-small, MiniLM reranker, Haiku 5.5
  python -m app.traced_pass --encoder app_out_smoke/models/encoder --reranker app_out_smoke/models/reranker --stub
"""
from __future__ import annotations

import argparse
import time

import numpy as np


def _hdr(n: int, where: str, what: str) -> None:
    print(f"\n[{n:>2}] {where}  —  {what}")


def trace(encoder: str = "BAAI/bge-small-en-v1.5", reranker: str = "cross-encoder/ms-marco-MiniLM-L6-v2", *,
          stub: bool = False, device: str | None = None, k: int = 2, m: int = 4, tau: float = 0.5) -> dict:
    from app import check, context, corpus, cost, fuse, lexical, production, route  # noqa: PLC0415
    from app.chunk import chunk_corpus, spanner                                    # noqa: PLC0415
    from app.dense import Embedder, search_exact                                   # noqa: PLC0415
    from app.generate import answer, get_generator                                 # noqa: PLC0415
    from app.items import Item                                                     # noqa: PLC0415
    from app.rerank import CrossEncoderReranker, rerank                            # noqa: PLC0415
    from app.run import Config, Stack                                              # noqa: PLC0415
    from app.score import three_scores                                             # noqa: PLC0415
    from app.toy import Q, Q_COUNT, RECORDS                                        # noqa: PLC0415
    ms = {}

    _hdr(1, "app/corpus.py::build -> render, ledger_row, provenance", "step 7: records in, text and fields out")
    rows, led, counts = corpus.build(RECORDS, dict(source="toy"))
    r3 = next(r for r in rows if r["id"] == "T26-003")
    print(f"     {counts['n_corpus']} records rendered; T26-003: {len(r3['text'].split())} words, first lines:")
    print("       " + "\n       ".join(r3["text"].splitlines()[:3]))
    L3 = led["T26-003"]
    print(f"     ledger T26-003: units {L3['units']:,}, country {L3['country']!r}, month {L3['month']}, "
          f"remedy {L3['remedy']!r}; provenance trusted {r3['provenance']['trusted']}")

    _hdr(2, "app/chunk.py::chunk_corpus -> record_aware", "step 8: one chunk per record (all fit under W_max)")
    chunks, _ = chunk_corpus(rows, "record", spanner("words")[0], W_max=512)
    print(f"     {len(chunks)} chunks; lengths in words {[c['n_tokens'] for c in chunks]}")

    _hdr(3, "app/check.py::screen_corpus", "step 41: screening before indexing")
    print(f"     flagged for review: {len(check.screen_corpus(chunks))} of {len(chunks)}")

    _hdr(4, "app/production.py::scope_check", "step 40: the input check")
    g = production.scope_check(Q, vocab=production.vocabulary(led))
    print(f"     q = {Q!r}\n     decision {g['decision']} ({g['reason']})")

    _hdr(5, "app/lexical.py::build_index, terms, bm25, search", "steps 9 and 15: postings and BM25")
    t = time.perf_counter()
    idx = lexical.build_index(chunks)
    lex = lexical.search(idx, Q, 50)
    ms["lexical"] = (time.perf_counter() - t) * 1e3
    print(f"     N_c {len(idx.ids)}, avgdl {idx.avgdl:.2f}; q's terms {lexical.terms(Q)}")
    print("     lexical list: " + ", ".join(f"{rid} {s:.4f}" for _, rid, s in lex) + "   [chapter: T26-006 2.8082, T26-003 2.6992]")

    _hdr(6, "app/dense.py::Embedder.encode -> pool, normalise; search_exact", "steps 10, 11, 16: vectors and cosines")
    emb = Embedder(encoder, device=device)
    E = emb.encode([c["text"] for c in chunks])
    t = time.perf_counter()
    u = emb.encode([Q], is_query=True)[0]
    ms["embed"] = (time.perf_counter() - t) * 1e3
    top, sims = search_exact(E, u, 50)
    dense = [chunks[i]["chunk_id"] for i in top]
    print(f"     {emb.name}: pooling {emb.pooling}, d {emb.d}, device {emb.device}; E {E.shape} {E.dtype}, "
          f"row norms {np.linalg.norm(E, axis=1).min():.4f}–{np.linalg.norm(E, axis=1).max():.4f}; u {u.shape}")
    print("     dense list: " + ", ".join(f"{chunks[i]['record_id']} {s:.4f}" for i, s in zip(top, sims)))

    _hdr(7, "app/fuse.py::rrf", f"step 18: reciprocal-rank fusion, k 60, shortlist m {m}")
    fused = fuse.rrf([[c for c, _, _ in lex], dense], m=m)
    by = {c["chunk_id"]: c for c in chunks}
    short = [dict(by[c], rrf=s) for c, s in fused]
    print("     shortlist: " + ", ".join(f"{c['record_id']} {c['rrf']:.5f}" for c in short))

    _hdr(8, "app/rerank.py::CrossEncoderReranker.score; rerank", "steps 13 and 19: the pair read together")
    rr = CrossEncoderReranker(reranker, device=device)
    t = time.perf_counter()
    ranked = rerank(rr, Q, short)
    ms["rerank"] = (time.perf_counter() - t) * 1e3
    print("     reranked: " + ", ".join(f"{c['record_id']} z {c['z']:+.3f} σ {c['p']:.4f}" for c in ranked))

    _hdr(9, "app/context.py::select, assemble", f"steps 20 and 21: k {k}, τ {tau}; the prompt")
    sel = context.select(ranked, k, tau)
    pr = context.assemble(Q, sel["context"])
    print(f"     kept {[c['record_id'] for c in sel['context']]}; best σ {sel['best']:.4f}; abstain {sel['abstain']}")
    print(f"     system {len(pr['system'])} characters; user {len(pr['user'])} characters; estimated P {pr['est_tokens']} tokens")

    _hdr(10, "app/generate.py::answer (M8's AnthropicModel, or the stub)", "step 22: the cited answer")
    gen = get_generator(force_stub=stub)
    if sel["abstain"]:
        out, usage, dollars = context.ABSTAIN_TEXT, {}, 0.0
        print("     abstained: no generator call")
    else:
        a = answer(gen, pr["system"], pr["user"])
        out, usage, dollars = a["text"], a["usage"], a["cost"]
        ms["generate"] = a["seconds"] * 1e3
        print("     " + out.replace("\n", "\n     ") + f"\n     usage {usage}; ${dollars:.7f}")

    _hdr(11, "app/check.py::check_answer, policy_check", "steps 23 and 40: support, then policy")
    ch = check.check_answer(out, sel["context"])
    pol = check.policy_check(out)
    print(f"     support check {'pass' if ch['passed'] else 'fail'} ({ch['reason']}); output policy {pol['decision']}")

    _hdr(12, "app/score.py::three_scores", "step 24: the exact scores against the key (truth 41,000 in T26-003)")
    item = Item(id="toy-q", kind="single", question=Q, field="units", truth=41_000, truth_id="T26-003")
    rec = dict(output=out, context_records=[c["record_id"] for c in sel["context"]], abstained=sel["abstain"])
    sc = three_scores(item, rec)
    print(f"     R {sc['R']}  A {sc['A']}  C {sc['C']}")

    _hdr(13, "app/cost.py::log_usage; production.py::caps", "step 39: what this question cost, and the worst case")
    lu = cost.log_usage(usage, model="claude-haiku-5-5", prices=cost.load_prices()) if usage else dict(dollars=0.0, input_tokens=0, output_tokens=0)
    cp = production.caps(Q, sel["context"])
    print(f"     {lu['input_tokens']} in, {lu['output_tokens']} out -> ${lu["dollars"]:.7f} at prices.json"
          f"{' (estimated tokens: stub)' if usage.get('estimated') else ''}; c_max ${cp['c_max']:.6f}")
    print("     component times, ms: " + ", ".join(f"{k} {v:.1f}" for k, v in ms.items()))

    _hdr(14, "app/route.py::is_counting, count", "step 28: the counting question goes to the ledger")
    rc = route.count(Q_COUNT, led)
    print(f"     {Q_COUNT!r}\n     is_counting {route.is_counting(Q_COUNT)}; filter {rc['filter']}; count {rc['count']} "
          f"{rc['ids']}   [chapter: 4]")

    _hdr(15, "app/run.py::Stack.ask", "the assembled stack on q: must match the pass above")
    st = Stack(Config(name="traced", m=m, k=k, tau=tau, k_l=50, k_d=50), chunks, embedder=emb, E=E,
               ids=dict(chunk_ids=[c["chunk_id"] for c in chunks]), reranker=rr, generator=gen)
    same = st.ask(Q)
    ok = same["output"] == out and same["context_records"] == rec["context_records"]
    print(f"     output identical: {ok}")
    return dict(lexical=[(rid, round(s, 4)) for _, rid, s in lex], shortlist=[c["record_id"] for c in short],
                context=rec["context_records"], output=out, scores=sc, count=rc["count"], same=ok)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--encoder", default="BAAI/bge-small-en-v1.5")
    ap.add_argument("--reranker", default="cross-encoder/ms-marco-MiniLM-L6-v2")
    ap.add_argument("--stub", action="store_true", help="the stub generator even if a key is present")
    ap.add_argument("--tau", type=float, default=0.5)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    r = trace(a.encoder, a.reranker, stub=a.stub, device=a.device, tau=a.tau)
    if not r["same"]:
        raise SystemExit("the assembled stack disagreed with the step-by-step pass")
