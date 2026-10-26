#!/usr/bin/env bash
# The whole lab on synthetic data, end to end, in a few minutes on one CPU core.
# Exercises every code path the real-data stages use.  Stage numbers match README.md.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python3}          # macOS ships python3 only; a venv provides python too
echo "== Stage 0: synthetic corpus + exploration";  $PY data.py --synthetic 20000 --dir data_smoke && $PY explore.py data_smoke/train.txt --max-stories 20000
echo "== Stage 1: tokeniser (512 entries for the smoke config)"
$PY prepare.py --dir data_smoke --vocab 512 --train-chars 1000000
$PY -m pytest tests/test_tokeniser.py -q
echo "== Stage 2: model forward + accounting";     $PY accounting.py smoke && $PY -m pytest tests/test_model.py tests/test_accounting.py -q
echo "== Stage 3: sampler";                        $PY -m pytest tests/test_sample.py -q
echo "== Stage 4: cache (success criterion)";      $PY -m pytest tests/test_cache.py -q
echo "== Stage 5: backward pass + train the smoke config"; $PY -m pytest tests/test_backward.py -q && $PY train.py --config smoke --data data_smoke --steps 300 --batch-tokens 4096 --out ckpt_smoke.pt
echo "== completions";                             $PY sample.py ckpt_smoke.pt data_smoke/tokeniser.json --max-new 40
