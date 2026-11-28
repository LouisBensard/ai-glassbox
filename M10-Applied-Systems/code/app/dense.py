"""app/dense.py — M10 Stage 4: the encoder, the vector matrix, the contrastive loss, exact search
(chapter steps 10, 11, 12, 16).

  pool()            the three pooling rules: mean, first position ([CLS]), last token (causal, EOS appended)
  Embedder.encode   texts -> unit vectors, with the model's question-side prefix for questions
  build_matrix()    every chunk embedded once, stored with its chunk and record ids in matching order
  info_nce()        the contrastive loss of step 12
  info_nce_grad()   its gradient with respect to the question vector, the guided derivation's result
                    (the tests check it against automatic differentiation)
  search_exact()    the dense list: the k_d chunks with the largest cosine

Usage (from the repo root):
  python -m app.dense --toy                                                     # steps 10-12, 16 against the chapter
  python -m app.dense --chunks app_out/chunks_record.jsonl --model BAAI/bge-small-en-v1.5 --out app_out/dense_bge
  python -m app.dense --index app_out/dense_bge --items app/private/items.jsonl    # dense-only hit rates
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import time

import numpy as np

# Per-model settings from each model card: pooling rule and the question-side prefix (step 10).
MODELS = {
    "BAAI/bge-small-en-v1.5": dict(pooling="cls", query_prefix="Represent this sentence for searching relevant passages: "),
    "Qwen/Qwen3-Embedding-0.6B": dict(pooling="last", query_prefix=(
        "Instruct: Given a question about a US consumer-product recall, retrieve the recall notice that answers it\n"
        "Query: ")),
}
T_C = 0.05          # step 12's temperature for the toy


def quiet() -> None:
    """Infrastructure: silence the Hugging Face progress bars (they clutter every stage's output)."""
    try:
        from transformers.utils import logging as hf_logging                     # noqa: PLC0415
        hf_logging.disable_progress_bar()
        hf_logging.set_verbosity_error()
    except ImportError:
        pass


def pick_device(name: str | None = None):
    """cuda, then mps, then cpu, unless one is named."""
    import torch                                                                  # noqa: PLC0415
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# -------------------------------------------------------------- step 10
def pool(H, mask, rule: str):
    """H: (B, n, d) final vectors; mask: (B, n), 1 for real tokens, 0 for padding.
    mean: average of the real rows; cls: row 0 (the [CLS] token); last: the last
    real row, wherever padding put it (left or right)."""
    import torch                                                                  # noqa: PLC0415
    mask = mask.to(H.dtype)
    if rule == "mean":
        return (H * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp(min=1)
    if rule == "cls":
        return H[:, 0]
    if rule == "last":
        n = mask.shape[1]
        last = (mask * torch.arange(1, n + 1, device=mask.device, dtype=mask.dtype)).argmax(1)   # index of last real token
        return H[torch.arange(H.shape[0], device=H.device), last]
    raise ValueError(rule)


def normalise(m):
    import torch                                                                  # noqa: PLC0415
    return torch.nn.functional.normalize(m, dim=-1)


class Embedder:
    """One encoder for both chunks and questions (step 11: one cataloguer per drawer)."""

    def __init__(self, name: str, *, pooling: str | None = None, query_prefix: str | None = None,
                 device: str | None = None, max_len: int = 512):
        import torch                                                              # noqa: PLC0415
        from transformers import AutoModel, AutoTokenizer                         # noqa: PLC0415
        quiet()
        cfg = MODELS.get(name, {})
        self.name, self.max_len = name, max_len
        self.pooling = pooling or cfg.get("pooling") or "cls"
        self.query_prefix = cfg.get("query_prefix", "") if query_prefix is None else query_prefix
        self.tok = AutoTokenizer.from_pretrained(name)
        self.device = pick_device(device)
        self.model = AutoModel.from_pretrained(name).to(self.device).eval()
        self.torch = torch
        self.d = self.model.config.hidden_size
        ids = self.tok("x")["input_ids"]
        self.append_eos = self.pooling == "last" and (not ids or ids[-1] != self.tok.eos_token_id)

    def _forward(self, texts: list[str]):
        if self.append_eos:
            texts = [t + self.tok.eos_token for t in texts]
        b = self.tok(texts, padding=True, truncation=True, max_length=self.max_len, return_tensors="pt").to(self.device)
        H = self.model(**b).last_hidden_state
        return normalise(pool(H, b["attention_mask"], self.pooling)).float().cpu().numpy()

    def encode(self, texts: list[str], is_query: bool = False, batch: int = 32) -> np.ndarray:
        """(n, d) float32 unit rows. Questions get the model's prefix; chunks do not.
        If the Mac's MPS backend fails on an operation, the model moves to the CPU
        and says so, rather than stopping the run."""
        if is_query and self.query_prefix:
            texts = [self.query_prefix + t for t in texts]
        out = []
        with self.torch.no_grad():
            for i in range(0, len(texts), batch):
                try:
                    out.append(self._forward(texts[i:i + batch]))
                except RuntimeError as e:
                    if self.device.type != "mps":
                        raise
                    print(f"MPS failed ({str(e)[:80]}…); falling back to the CPU for {self.name}")
                    self.device = self.torch.device("cpu")
                    self.model = self.model.to(self.device)
                    out.append(self._forward(texts[i:i + batch]))
        return np.concatenate(out) if out else np.zeros((0, self.d), np.float32)


# -------------------------------------------------------------- step 11
def build_matrix(emb: Embedder, chunks: list[dict], out_dir: str, batch: int = 32, log_every: int = 2000) -> dict:
    """E (N_c × d), one unit row per chunk, with the chunk and record ids in the
    same order. Written as vectors.npy + ids.json + meta.json; the meta names the
    model, because rows from two models are never comparable."""
    os.makedirs(out_dir, exist_ok=True)
    t0, rows = time.time(), []
    for i in range(0, len(chunks), batch * 16):
        rows.append(emb.encode([c["text"] for c in chunks[i:i + batch * 16]], batch=batch))
        if log_every and (i // (batch * 16)) % max(1, log_every // (batch * 16)) == 0 and i:
            print(f"  {i}/{len(chunks)} chunks embedded, {time.time() - t0:.0f} s")
    E = np.concatenate(rows).astype(np.float32)
    np.save(os.path.join(out_dir, "vectors.npy"), E)
    json.dump(dict(chunk_ids=[c["chunk_id"] for c in chunks], record_ids=[c["record_id"] for c in chunks]),
              open(os.path.join(out_dir, "ids.json"), "w"))
    chunks_sha = hashlib.sha256("".join(c["chunk_id"] + c["text"] for c in chunks).encode()).hexdigest()
    meta = dict(model=emb.name, pooling=emb.pooling, query_prefix=emb.query_prefix, d=int(E.shape[1]), n=int(E.shape[0]),
                bytes_fp32=int(E.nbytes), chunks_sha256=chunks_sha, device=str(emb.device),
                seconds=round(time.time() - t0, 1), built=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"))
    json.dump(meta, open(os.path.join(out_dir, "meta.json"), "w"), indent=1)
    return meta


def load_matrix(index_dir: str) -> tuple[np.ndarray, dict, dict]:
    ids = json.load(open(os.path.join(index_dir, "ids.json")))
    return np.load(os.path.join(index_dir, "vectors.npy")), ids, json.load(open(os.path.join(index_dir, "meta.json")))


# -------------------------------------------------------------- step 12
def info_nce(u, V, pos: int, T_c: float = T_C):
    """L = −log softmax(V u / T_c)[pos] for one question u (d,) and B candidates V (B, d).
    Works on torch tensors (so autograd can differentiate it) or numpy arrays."""
    if isinstance(u, np.ndarray):
        s = V @ u / T_c
        s = s - s.max()
        return float(-(s[pos] - np.log(np.exp(s).sum())))
    import torch                                                                  # noqa: PLC0415
    return -torch.log_softmax(V @ u / T_c, dim=0)[pos]


def info_nce_grad(u: np.ndarray, V: np.ndarray, pos: int, T_c: float = T_C) -> np.ndarray:
    """dL/du = (1/T_c)(Σ_j p_j v_j − v_+): the guided derivation's result."""
    s = V @ u / T_c
    p = np.exp(s - s.max())
    p /= p.sum()
    return (p @ V - V[pos]) / T_c


def softmax_probs(u: np.ndarray, V: np.ndarray, T_c: float = T_C) -> np.ndarray:
    s = V @ u / T_c
    p = np.exp(s - s.max())
    return p / p.sum()


# -------------------------------------------------------------- step 16
def search_exact(E: np.ndarray, u: np.ndarray, k: int = 50) -> tuple[np.ndarray, np.ndarray]:
    """r = E u (every cosine, exactly); the k largest, best first, ties by row order."""
    r = E @ u
    k = min(k, len(r))
    top = np.argpartition(-r, k - 1)[:k] if k < len(r) else np.arange(len(r))
    top = top[np.lexsort((top, -r[top]))]
    return top, r[top]


# ------------------------------------------------------------- toy (chapter numbers)
TOY_M = {"T26-001": (0.05, 0.10, 0.95, 0.20), "T26-002": (0.75, 0.10, 0.05, 0.30),
         "T26-003": (0.80, 0.50, 0.05, 0.25), "T26-004": (0.05, 0.05, 0.95, 0.30),
         "T26-005": (0.15, 0.80, 0.10, 0.55), "T26-006": (0.75, 0.15, 0.05, 0.60)}
TOY_Q_SUM = (14.0, 13.0, 1.0, 5.0)            # step 10: the 20 rows of q's H sum to this


def toy() -> dict:
    ids = list(TOY_M)
    m_q = np.array(TOY_Q_SUM) / 20
    u = m_q / np.linalg.norm(m_q)
    V = np.array([TOY_M[i] for i in ids])
    V = V / np.linalg.norm(V, axis=1, keepdims=True)
    cos = V @ u
    pos = ids.index("T26-003")
    p = softmax_probs(u, V)
    g = info_nce_grad(u, V, pos)
    u2 = u - 0.01 * g
    u2 /= np.linalg.norm(u2)
    return dict(ids=ids, m_q=m_q, norm=float(np.linalg.norm(m_q)), u=u, V=V, cos=cos,
                dense=[ids[i] for i in search_exact(V, u, 6)[0]], p=p, L=info_nce(u, V, pos), grad=g, u2=u2,
                p2=softmax_probs(u2, V)[pos], L2=info_nce(u2, V, pos), cos2=V @ u2,
                p_T1=softmax_probs(u, V, 1.0)[pos], L_T1=info_nce(u, V, pos, 1.0))


def _print_toy() -> None:
    t = toy()
    f = lambda v: "(" + ", ".join(f"{x:.3f}" for x in v) + ")"                    # noqa: E731
    print(f"step 10  m {f(t['m_q'])}  |m| {t['norm']:.4f} [0.9887]  u_q {f(t['u'])} [(0.708, 0.657, 0.051, 0.253)]")
    print("step 16  cosines " + ", ".join(f"{i[-3:]} {c:.4f}" for i, c in zip(t["ids"], t["cos"]))
          + "  [0.2044 0.8279 0.9832 0.1924 0.7862 0.8053]")
    print(f"         dense list {[i[-3:] for i in t['dense']]}  [003, 002, 006, 005, 001, 004]")
    print("step 12  p (T_c 0.05) " + ", ".join(f"{i[-3:]} {p:.4f}" for i, p in zip(t["ids"], t["p"]))
          + "  [002 0.0409, 003 0.9152, 005 0.0178, 006 0.0261]")
    print(f"         L {t['L']:.4f} [0.0886]  dL/du {f(t['grad'])} [(-0.179, -0.399, 0.026, 0.387)]")
    print(f"         after eta 0.01: u {f(t['u2'])} [(0.708, 0.660, 0.050, 0.248)]  p+ {t['p2']:.4f} [0.9175]"
          f"  L {t['L2']:.4f} [0.0861]  cos(003) {t['cos2'][2]:.4f} [0.9829]")
    print(f"         T_c 1: p+ {t['p_T1']:.3f} [0.226]  L {t['L_T1']:.3f} [1.488]  ln 6 {np.log(6):.3f} [1.792]")


def _hit_rates(index_dir: str, items_path: str, model: str | None, ks=(1, 5, 20, 50), device=None) -> None:
    """Dense-only retrieval on the items with one truth record: aggregates only, no item printed."""
    E, ids, meta = load_matrix(index_dir)
    emb = Embedder(model or meta["model"], pooling=meta["pooling"], query_prefix=meta["query_prefix"], device=device)
    rows = [json.loads(x) for x in open(items_path, encoding="utf-8")]
    rows = [r for r in rows if r.get("truth_id") and r["kind"] in ("single", "free_text", "handwritten")]
    U = emb.encode([r["question"] for r in rows], is_query=True)
    hits = {k: 0 for k in ks}
    for r, u in zip(rows, U):
        top, _ = search_exact(E, u, max(ks))
        recs = [ids["record_ids"][i] for i in top]
        for k in ks:
            hits[k] += r["truth_id"] in recs[:k]
    n = len(rows)
    print(f"dense only ({meta['model']}), {n} items with one truth record: "
          + "  ".join(f"hit@{k} {hits[k]}/{n} ({hits[k] / n:.3f})" for k in ks))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--toy", action="store_true")
    ap.add_argument("--chunks")
    ap.add_argument("--model", default="BAAI/bge-small-en-v1.5")
    ap.add_argument("--pooling", default=None, help="override the model card's rule: mean, cls or last")
    ap.add_argument("--out")
    ap.add_argument("--index", help="a directory written by --out")
    ap.add_argument("--items")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    if a.toy:
        _print_toy()
    if a.chunks and a.out:
        from app.chunk import load as load_chunks                                 # noqa: PLC0415
        chunks = load_chunks(a.chunks)
        emb = Embedder(a.model, pooling=a.pooling, device=a.device)
        print(f"embedding {len(chunks)} chunks with {a.model} ({emb.pooling} pooling, d {emb.d}) on {emb.device}")
        m = build_matrix(emb, chunks, a.out, a.batch)
        print(f"E: {m['n']} x {m['d']}, {m['bytes_fp32'] / 1e6:.1f} MB at 32 bits, {m['seconds']} s on {m['device']}"
              f" -> {a.out}/vectors.npy, ids.json, meta.json")
    if a.index and a.items:
        _hit_rates(a.index, a.items, None, device=a.device)
