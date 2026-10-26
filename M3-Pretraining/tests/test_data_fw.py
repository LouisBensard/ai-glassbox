"""M3 Stages 0–1 gate: the FineWeb-Edu-schema reader, the token streams, and the
chapter's MinHash scheme (step 4) — including step 4's worked numbers.
Run: python -m pytest tests/test_data_fw.py -q"""
import os
import subprocess
import sys

import numpy as np
import pyarrow.parquet as pq

from explore_fineweb import B, K, R, dedup_scan, flag_probability, jaccard, minhash_signature
from prepare_fineweb import iter_docs, shard_paths, write_synthetic_parquet

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCHEMA = {"text", "id", "url", "language", "language_score", "token_count", "score", "int_score"}


def test_synthetic_shards_mirror_the_fineweb_edu_schema(tmp_path):
    write_synthetic_parquet(str(tmp_path), 300, seed=0)
    paths = shard_paths(str(tmp_path))
    assert len(paths) == 2
    assert set(pq.ParquetFile(paths[0]).schema_arrow.names) == SCHEMA
    docs = list(iter_docs(paths, columns=("text", "int_score")))
    assert len(docs) == 300 and all(d["text"] for d in docs)


def test_step_4_worked_numbers():
    """1 - (1 - s^8)^14 at the chapter's three similarities."""
    assert K == B * R == 112 and (B, R) == (14, 8)
    assert abs(flag_probability(0.90) - 0.9996) < 1e-4
    assert abs(flag_probability(0.75) - 0.77) < 5e-3
    assert abs(flag_probability(0.50) - 0.053) < 1e-3


def test_minhash_agreement_estimates_jaccard():
    """The fraction of the 112 minima two documents share estimates their Jaccard similarity."""
    rng = np.random.default_rng(0)
    words = [f"w{i}" for i in rng.integers(0, 10_000, size=600)]
    a = " ".join(words)
    b = " ".join(words[:400] + [f"x{i}" for i in range(200)])          # shares a prefix: Jaccard well below 1
    agree = float((minhash_signature(a) == minhash_signature(b)).mean())
    assert abs(agree - jaccard(a, b)) < 0.12, (agree, jaccard(a, b))
    assert (minhash_signature(a) == minhash_signature(a)).all()


def test_dedup_scan_finds_planted_duplicates_and_nothing_else():
    rng = np.random.default_rng(1)
    docs = [" ".join(f"t{i}" for i in rng.integers(0, 50_000, size=200)) for _ in range(40)]
    near = docs[3].split(); near[100] = "changed"
    docs += [docs[7], " ".join(near)]                                     # one exact, one near duplicate
    found = {(i, j) for i, j, _ in dedup_scan(docs)["duplicates"]}
    assert found == {(7, 40), (3, 41)}, found


def test_stage_1_streams_roundtrip(tmp_path):
    write_synthetic_parquet(str(tmp_path), 400, seed=0)
    out = subprocess.run([sys.executable, os.path.join(ROOT, "prepare_fineweb.py"), "--dir", str(tmp_path),
                          "--vocab", "300", "--train-chars", "60000", "--budget-tokens", "50000"],
                         capture_output=True, text=True, cwd=ROOT)
    assert out.returncode == 0, out.stderr
    assert "roundtrip: True" in out.stdout
    train = np.fromfile(tmp_path / "train.bin", dtype=np.uint16)
    val = np.fromfile(tmp_path / "val.bin", dtype=np.uint16)
    assert len(train) >= 50_000 and len(val) > 0 and train.max() < 300
