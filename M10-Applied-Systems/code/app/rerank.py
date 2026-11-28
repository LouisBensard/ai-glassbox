"""app/rerank.py — M10 Stage 5: the cross-encoder reranker (chapter steps 13, 19).

  CrossEncoderReranker.score   one logit per (question, passage) pair, read together
  bce()                        the binary cross-entropy it was trained with (step 13)
  rerank()                     the shortlist sorted by logit, with σ(z) beside each

Usage (from the repo root):
  python -m app.rerank --toy                                         # step 13's loss table
  python -m app.rerank --model cross-encoder/ms-marco-MiniLM-L6-v2 --time 20   # pairs per second on this machine
"""
from __future__ import annotations

import argparse
import math
import time

import numpy as np

DEFAULT = "cross-encoder/ms-marco-MiniLM-L6-v2"


def sigmoid(z):
    z = np.asarray(z, dtype=np.float64)
    return np.where(z >= 0, 1 / (1 + np.exp(-np.abs(z))), np.exp(-np.abs(z)) / (1 + np.exp(-np.abs(z))))


def bce(z, y) -> np.ndarray:
    """−[y log σ(z) + (1 − y) log(1 − σ(z))], per pair, written as softplus so that
    a large |z| neither overflows nor rounds the loss to zero or infinity."""
    z, y = np.asarray(z, dtype=np.float64), np.asarray(y, dtype=np.float64)
    softplus = lambda x: np.maximum(x, 0) + np.log1p(np.exp(-np.abs(x)))     # noqa: E731 — log(1 + e^x)
    return y * softplus(-z) + (1 - y) * softplus(z)


class CrossEncoderReranker:
    """[CLS] q [SEP] c [SEP] through an encoder with a one-logit head (step 13)."""

    def __init__(self, name: str = DEFAULT, device: str | None = None, max_len: int = 512, batch: int = 32):
        import torch                                                                  # noqa: PLC0415
        from transformers import AutoModelForSequenceClassification, AutoTokenizer   # noqa: PLC0415
        from app.dense import pick_device, quiet                                     # noqa: PLC0415
        quiet()
        self.name, self.max_len, self.batch, self.torch = name, max_len, batch, torch
        self.tok = AutoTokenizer.from_pretrained(name)
        self.device = pick_device(device)
        self.model = AutoModelForSequenceClassification.from_pretrained(name).to(self.device).eval()
        assert self.model.config.num_labels == 1, f"{name}: expected a one-logit head"

    def _forward(self, qs: list[str], ps: list[str]) -> np.ndarray:
        b = self.tok(qs, ps, padding=True, truncation="only_second", max_length=self.max_len,
                     return_tensors="pt").to(self.device)
        return self.model(**b).logits[:, 0].float().cpu().numpy()

    def score(self, question: str, passages: list[str]) -> np.ndarray:
        """Logits z_i, one per passage, in the order given. Only the passage is
        truncated if the pair exceeds the limit. MPS failures fall back to the CPU."""
        out = []
        with self.torch.no_grad():
            for i in range(0, len(passages), self.batch):
                chunk = passages[i:i + self.batch]
                try:
                    out.append(self._forward([question] * len(chunk), chunk))
                except RuntimeError as e:
                    if self.device.type != "mps":
                        raise
                    print(f"MPS failed ({str(e)[:80]}…); falling back to the CPU for {self.name}")
                    self.device = self.torch.device("cpu")
                    self.model = self.model.to(self.device)
                    out.append(self._forward([question] * len(chunk), chunk))
        return np.concatenate(out) if out else np.zeros(0)


def rerank(reranker, question: str, shortlist: list[dict]) -> list[dict]:
    """shortlist: chunk dicts (chunk_id, record_id, text). Returns the same chunks
    with z and σ(z), sorted by z descending (ties keep the shortlist's order)."""
    if not shortlist:
        return []
    z = reranker.score(question, [c["text"] for c in shortlist])
    s = sigmoid(z)
    scored = [dict(c, z=float(zi), p=float(si), fused_rank=r) for r, (c, zi, si) in enumerate(zip(shortlist, z, s), 1)]
    return sorted(scored, key=lambda c: (-c["z"], c["fused_rank"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--toy", action="store_true")
    ap.add_argument("--model", default=None)
    ap.add_argument("--time", type=int, default=0, help="score this many 370-token pairs and report the rate")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    if a.toy:
        print("step 13  pair        z      σ(z)   loss y=1  loss y=0")
        for c, z, y in [("T26-003", 6.2, 1), ("T26-006", -1.4, 0), ("T26-005", -6.5, 0), ("T26-002", -7.9, 0)]:
            print(f"         (q, {c}) {z:5.1f}  {float(sigmoid(z)):.4f}  {float(bce(z, 1)):8.4f}  {float(bce(z, 0)):8.4f}"
                  f"   label {y}")
        print("         [0.998 / 0.0020 / 6.202; 0.198 / 1.620 / 0.2204; 0.0015 / 6.502 / 0.0015; 0.0004 / 7.900 / 0.0004]")
        toy = [dict(chunk_id=c, record_id=c, text=c) for c in ("T26-003", "T26-006", "T26-002", "T26-005")]
        z = {"T26-003": 6.2, "T26-006": -1.4, "T26-002": -7.9, "T26-005": -6.5}

        class Declared:                                   # the chapter's declared logits, as a reranker
            def score(self, q, passages):
                return np.array([z[p] for p in passages])
        print("step 19  reranked: " + ", ".join(f"{c['chunk_id']} {c['z']:+.1f} (fused {c['fused_rank']})"
                                                for c in rerank(Declared(), "q", toy))
              + "  [003, 006, 005, 002]")
    if a.time:
        r = CrossEncoderReranker(a.model or DEFAULT, device=a.device)
        q = "How many Larkspur baby rockers were pulled from sale in the United States?"
        passage = " ".join(["word"] * 340)
        r.score(q, [passage] * 4)                         # warm-up
        t0 = time.perf_counter()
        r.score(q, [passage] * a.time)
        dt = time.perf_counter() - t0
        print(f"{r.name} on {r.device}: {a.time} pairs in {dt * 1000:.0f} ms ({a.time / dt:.0f} pairs/s)")
