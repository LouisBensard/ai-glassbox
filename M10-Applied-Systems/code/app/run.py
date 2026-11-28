"""app/run.py — M10 Stage 7: the whole stack, run on every item, every component timed (chapter
steps 15–23 assembled; step 37's per-component timings; M7's run format).

  Config    one configuration of the stack: which searches, reranking, k, m, τ, the context rule
  Stack     the assembled components; ask(question) walks steps 15–23 and records what each did
  run()     every item through the stack, written in M7's run format:
              <out>/outputs.jsonl   one line per item: the output text, the context, the check, the
                                    token usage and dollars, and milliseconds per component
              <out>/manifest.json   everything that decides the numbers: config, chunk and index hashes,
                                    models, the brief's hash, the item set's hash, code hash, versions

The run sees each item's question and nothing else: truths, truth records and
rubrics stay with the scorer (M7 §7.1). Run directories go under the private
directory, since outputs echo the items.

Usage (from the repo root):
  python -m app.run --corpus app_out --chunks app_out/chunks_record.jsonl --dense app_out/dense_bge \\
      --reranker cross-encoder/ms-marco-MiniLM-L6-v2 --private app/private --name full
"""
from __future__ import annotations

import argparse
import datetime as dt
import glob
import hashlib
import json
import os
import platform
import time
from dataclasses import asdict, dataclass

from app import check, context, fuse, lexical
from app.generate import answer

HARNESS_VERSION = "m10-app/1"
APP_DIR = os.path.dirname(os.path.abspath(__file__))


@dataclass
class Config:
    name: str = "full"
    lexical: bool = True            # keyword list (step 15)
    dense: bool = True              # vector list (step 16)
    rerank: bool = True             # cross-encoder over the shortlist (step 19)
    k_l: int = 50                   # lexical list depth
    k_d: int = 50                   # dense list depth
    m: int = 20                     # shortlist length after fusion (step 18)
    k: int = 5                      # chunks in the context (step 20)
    tau: float = 0.5                # abstention threshold on the best σ(z) (step 20)
    rule: str = "fixed"             # 'fixed' (top k, abstain on the best) or 'threshold' (per chunk)
    order: str = "best_first"       # context order; Stage 9 permutes it
    retry: bool = True              # one retry when the answer check fails (step 23)
    route: bool = False             # send counting questions to the ledger (step 28; Stage 10)


def chunks_sha(chunks: list[dict]) -> str:
    return hashlib.sha256("".join(c["chunk_id"] + c["text"] for c in chunks).encode()).hexdigest()


class Stack:
    def __init__(self, cfg: Config, chunks: list[dict], *, embedder=None, E=None, ids=None, reranker=None, generator=None,
                 ledger: dict | None = None):
        assert cfg.lexical or cfg.dense, "at least one search"
        assert ledger is not None or not cfg.route, "the counting route needs the ledger"
        self.cfg, self.chunks, self.ledger = cfg, chunks, ledger
        self.by_id = {c["chunk_id"]: c for c in chunks}
        self.idx = lexical.build_index(chunks) if cfg.lexical else None
        self.emb, self.E, self.reranker, self.gen = embedder, E, reranker, generator
        if cfg.dense:
            assert embedder is not None and E is not None and ids is not None
            assert ids["chunk_ids"] == [c["chunk_id"] for c in chunks], "the vector matrix is for another chunking"
        if cfg.rerank:
            assert reranker is not None

    def retrieve(self, q: str, rerank_deadline: float | None = None) -> tuple[list[dict], dict, dict]:
        """steps 15-19: (ranked chunks, trace, milliseconds per component). With rerank_deadline (seconds,
        Stage 12), a reranker that has not finished in time is abandoned and the shortlist keeps its fusion
        order (step 37)."""
        from app.dense import search_exact                                    # noqa: PLC0415
        from app.rerank import rerank                                         # noqa: PLC0415
        c, ms, lists, tr = self.cfg, {}, [], {}
        if c.dense:
            t = time.perf_counter()
            u = self.emb.encode([q], is_query=True)[0]
            ms["embed"] = (time.perf_counter() - t) * 1e3
        if c.lexical:
            t = time.perf_counter()
            lex = [cid for cid, _, _ in lexical.search(self.idx, q, c.k_l)]
            ms["lexical"] = (time.perf_counter() - t) * 1e3
            lists.append(lex)
            tr["lexical"] = lex[:10]
        if c.dense:
            t = time.perf_counter()
            top, _ = search_exact(self.E, u, c.k_d)
            dense = [self.chunks[i]["chunk_id"] for i in top]
            ms["dense"] = (time.perf_counter() - t) * 1e3
            lists.append(dense)
            tr["dense"] = dense[:10]
        t = time.perf_counter()
        fused = fuse.rrf(lists, m=c.m) if len(lists) > 1 else [(x, 1.0 / (fuse.K_RRF + r)) for r, x in enumerate(lists[0][:c.m], 1)]
        ms["fuse"] = (time.perf_counter() - t) * 1e3
        short = [dict(self.by_id[cid], rrf=s) for cid, s in fused]
        tr["shortlist"] = [x["chunk_id"] for x in short]
        if c.rerank:
            t = time.perf_counter()
            if rerank_deadline is None:
                ranked = rerank(self.reranker, q, short)
            else:
                from app.production import with_timeout                       # noqa: PLC0415
                late: list = []
                ranked = with_timeout(lambda: rerank(self.reranker, q, short), rerank_deadline, lambda: short,
                                      log=late.append, name="rerank")
                if late:
                    tr["rerank_timeout"] = True
            ms["rerank"] = (time.perf_counter() - t) * 1e3
            tr["reranked"] = [[x["chunk_id"], round(x["z"], 3)] for x in ranked if "z" in x]
        else:
            ranked = short
        return ranked, tr, ms

    def ask(self, q: str) -> dict:
        """steps 15-23 for one question (step 28's route first, when enabled)."""
        if self.cfg.route:
            from app import route                                              # noqa: PLC0415
            t = time.perf_counter()
            if route.is_counting(q):
                r = route.count(q, self.ledger)
                ms = {"route": (time.perf_counter() - t) * 1e3}
                out = f"Answer: {r['count']}\nSources: " + (", ".join(r["ids"]) or "none")
                return dict(output=out, context_records=r["ids"], context_chunks=[], abstained=False, best_p=None,
                            check=dict(passed=True, reason="ledger count", verified=True), retried=False, usage={},
                            cost=0.0, est_prompt_tokens=0, timings_ms={k: round(v, 3) for k, v in ms.items()},
                            trace=dict(route=r["filter"]), routed=True)
        ranked, tr, ms = self.retrieve(q)
        t = time.perf_counter()
        sel = context.select(ranked, self.cfg.k, self.cfg.tau, self.cfg.rule)
        ctx = order(sel["context"], self.cfg.order)
        ms["select"] = (time.perf_counter() - t) * 1e3
        rec = self.answer_with(q, ctx, abstain=sel["abstain"], ms=ms)
        return dict(rec, best_p=sel["best"], trace=tr)

    def answer_with(self, q: str, ctx: list[dict], *, abstain: bool = False, ms: dict | None = None) -> dict:
        """steps 21-23 on a given context: assemble, generate (unless abstaining), check, retry once.
        Stage 9 calls this directly with contexts it has arranged."""
        ms = dict(ms or {})
        t = time.perf_counter()
        prompt = context.assemble(q, ctx)
        ms["assemble"] = (time.perf_counter() - t) * 1e3
        usage, cost, retried = {}, 0.0, False
        if abstain:
            out, ms["generate"] = context.ABSTAIN_TEXT, 0.0
        else:
            g = answer(self.gen, prompt["system"], prompt["user"])
            out, usage, cost, ms["generate"] = g["text"], g["usage"], g["cost"], g["seconds"] * 1e3
        t = time.perf_counter()
        chk = check.check_answer(out, ctx)
        ms["check"] = (time.perf_counter() - t) * 1e3
        if not chk["passed"] and self.cfg.retry and not abstain:
            retried = True
            g = answer(self.gen, prompt["system"], prompt["user"])
            out, cost = g["text"], cost + g["cost"]
            usage = {k: usage.get(k, 0) + v for k, v in g["usage"].items() if isinstance(v, (int, float))} | \
                {k: v for k, v in g["usage"].items() if not isinstance(v, (int, float))}
            ms["generate"] += g["seconds"] * 1e3
            chk = check.check_answer(out, ctx)
        return dict(output=out, context_records=list(dict.fromkeys(prompt["ids"])),
                    context_chunks=[x["chunk_id"] for x in ctx], abstained=abstain, best_p=None,
                    check=dict(passed=chk["passed"], reason=chk["reason"], verified=chk["passed"]), retried=retried,
                    usage=usage, cost=cost, est_prompt_tokens=prompt["est_tokens"],
                    timings_ms={k: round(v, 3) for k, v in ms.items()}, trace={})


def order(ctx: list[dict], how: str) -> list[dict]:
    """best_first (the build's layout); best_last; best_middle. Stage 9 uses the others."""
    if how == "best_first" or len(ctx) < 2:
        return list(ctx)
    if how == "best_last":
        return list(ctx[1:]) + [ctx[0]]
    if how == "best_middle":
        rest = list(ctx[1:])
        mid = len(ctx) // 2
        return rest[:mid] + [ctx[0]] + rest[mid:]
    raise ValueError(how)


def code_hash() -> str:
    h = hashlib.sha256()
    for p in sorted(glob.glob(os.path.join(APP_DIR, "*.py"))):
        h.update(open(p, "rb").read())
    return h.hexdigest()


def run(items: list, stack: Stack, out_dir: str, manifest: dict, log_every: int = 50) -> list[dict]:
    os.makedirs(out_dir, exist_ok=True)
    man = dict(manifest, harness_version=HARNESS_VERSION, app_code_sha256=code_hash(), config=asdict(stack.cfg),
               brief_sha256=hashlib.sha256(context.BRIEF.encode()).hexdigest(), python=platform.python_version(),
               started=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"))
    recs = []
    with open(os.path.join(out_dir, "outputs.jsonl"), "w", encoding="utf-8") as f:
        for n, it in enumerate(items):
            r = dict(id=it.id, sample="greedy", **stack.ask(it.question))
            recs.append(r)
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            if log_every and (n + 1) % log_every == 0:
                print(f"  {n + 1}/{len(items)} items")
    tot = lambda k: sum(r["usage"].get(k, 0) for r in recs if isinstance(r["usage"].get(k, 0), (int, float)))  # noqa: E731
    man.update(finished=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), n_items=len(items),
               usage=dict(input_tokens=tot("input_tokens"), output_tokens=tot("output_tokens"),
                          estimated=any(r["usage"].get("estimated") for r in recs)),
               cost=round(sum(r["cost"] for r in recs), 6), n_abstained=sum(r["abstained"] for r in recs),
               n_check_failed=sum(not r["check"]["passed"] for r in recs), n_retried=sum(r["retried"] for r in recs))
    json.dump(man, open(os.path.join(out_dir, "manifest.json"), "w"), indent=2)
    return recs


def load_run(run_dir: str) -> tuple[dict, list[dict]]:
    man = json.load(open(os.path.join(run_dir, "manifest.json")))
    return man, [json.loads(x) for x in open(os.path.join(run_dir, "outputs.jsonl"), encoding="utf-8") if x.strip()]


def build_stack(cfg: Config, chunks_path: str, dense_dir: str | None, reranker_name: str | None, *, stub: bool = False,
                device: str | None = None, generator: str | None = None, corpus_dir: str | None = None) -> tuple[Stack, dict]:
    """Load every component a configuration needs; returns the stack and the manifest fields."""
    from app.chunk import load as load_chunks                                 # noqa: PLC0415
    from app.generate import get_generator                                    # noqa: PLC0415
    chunks = load_chunks(chunks_path)
    man = dict(chunks=chunks_path, chunks_sha256=chunks_sha(chunks), n_chunks=len(chunks))
    emb = E = ids = rr = None
    if cfg.dense:
        from app.dense import Embedder, load_matrix                           # noqa: PLC0415
        E, ids, meta = load_matrix(dense_dir)
        if meta["chunks_sha256"] != man["chunks_sha256"]:
            raise SystemExit(f"{dense_dir} was built from other chunks than {chunks_path}: rebuild it (app.dense)")
        emb = Embedder(meta["model"], pooling=meta["pooling"], query_prefix=meta["query_prefix"], device=device)
        man.update(dense=dense_dir, embedder=meta["model"], pooling=meta["pooling"], d=meta["d"], device=str(emb.device))
    if cfg.rerank:
        from app.rerank import CrossEncoderReranker                           # noqa: PLC0415
        rr = CrossEncoderReranker(reranker_name, device=device)
        man.update(reranker=reranker_name)
    from app.generate import GENERATOR                                        # noqa: PLC0415
    gen = get_generator(generator or GENERATOR, force_stub=stub)
    man.update(generator=getattr(gen, "model_id", gen.name), generator_kind=gen.name)
    led = None
    if cfg.route:
        from app.corpus import load_corpus                                    # noqa: PLC0415
        _, led = load_corpus(corpus_dir)
        man.update(corpus=corpus_dir)
    return Stack(cfg, chunks, embedder=emb, E=E, ids=ids, reranker=rr, generator=gen, ledger=led), man


if __name__ == "__main__":
    from app.items import load_all                                            # noqa: PLC0415
    from app.validate import sha256                                           # noqa: PLC0415
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chunks", required=True)
    ap.add_argument("--dense", help="directory written by app.dense (omit with --no-dense)")
    ap.add_argument("--reranker", default="cross-encoder/ms-marco-MiniLM-L6-v2")
    ap.add_argument("--private", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--no-lexical", action="store_true")
    ap.add_argument("--no-dense", action="store_true")
    ap.add_argument("--no-rerank", action="store_true")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--m", type=int, default=20)
    ap.add_argument("--tau", type=float, default=0.5)
    ap.add_argument("--rule", default="fixed", choices=["fixed", "threshold"])
    ap.add_argument("--order", default="best_first", choices=["best_first", "best_middle", "best_last"])
    ap.add_argument("--stub", action="store_true", help="use the stub generator even if a key is present")
    ap.add_argument("--generator", default=None, help="model id (default claude-haiku-5-5); step 42's migration test")
    ap.add_argument("--route", action="store_true", help="send counting questions to the ledger (step 28)")
    ap.add_argument("--corpus", default=None, help="the corpus directory (for --route)")
    ap.add_argument("--limit", type=int, default=0, help="first N items only (a cheap trial run)")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    cfg = Config(name=a.name, lexical=not a.no_lexical, dense=not a.no_dense, rerank=not a.no_rerank, m=a.m, k=a.k,
                 tau=a.tau, rule=a.rule, order=a.order, route=a.route)
    items = load_all(a.private)
    if a.limit:
        items = items[:a.limit]
    stack, man = build_stack(cfg, a.chunks, a.dense, a.reranker, stub=a.stub, device=a.device, generator=a.generator,
                             corpus_dir=a.corpus)
    man.update(items_manifest=json.load(open(os.path.join(a.private, "manifest.json"))) if os.path.exists(
        os.path.join(a.private, "manifest.json")) else None, items_sha256=sha256(os.path.join(a.private, "items.jsonl")))
    out = os.path.join(a.private, "runs", a.name)
    t0 = time.time()
    recs = run(items, stack, out, man)
    m = json.load(open(os.path.join(out, "manifest.json")))
    print(f"{a.name}: {len(recs)} items in {time.time() - t0:.0f} s; abstained {m['n_abstained']}, check failed "
          f"{m['n_check_failed']} (retried {m['n_retried']}); tokens in {m['usage']['input_tokens']:,} out "
          f"{m['usage']['output_tokens']:,}{' (estimated)' if m['usage']['estimated'] else ''}; cost ${m['cost']:.4f}"
          f" -> {out}/ (not printed: app.report reads it)")
