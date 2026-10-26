#!/usr/bin/env bash
# The whole lab on synthetic data, end to end, on one CPU.  Exercises every code
# path the real-data stages use.  Stage numbers match README.md.
#   ./run_smoke.sh        both modules  (~6 minutes on 2 CPU cores)
#   ./run_smoke.sh m2     M2 stages only (~1 minute)
#   ./run_smoke.sh m3     M3 stages only (~5 minutes)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python3}          # macOS ships python3 only; a venv provides python too
WHICH=${1:-all}

if [[ $WHICH == all || $WHICH == m2 ]]; then
echo "== M2 Stage 0: synthetic corpus + exploration";  $PY data.py --synthetic 20000 --dir data_smoke && $PY explore.py data_smoke/train.txt --max-stories 20000
echo "== M2 Stage 1: tokeniser (512 entries for the smoke config)"
$PY prepare.py --dir data_smoke --vocab 512 --train-chars 1000000
$PY -m pytest tests/test_tokeniser.py -q
echo "== M2 Stage 2: model forward + accounting";     $PY accounting.py smoke && $PY -m pytest tests/test_model.py tests/test_accounting.py -q
echo "== M2 Stage 3: sampler";                        $PY -m pytest tests/test_sample.py -q
echo "== M2 Stage 4: cache (M2 success criterion)";   $PY -m pytest tests/test_cache.py -q
echo "== M2 Stage 5: train the smoke config";         $PY train.py --config smoke --data data_smoke --steps 300 --batch-tokens 4096 --out ckpt_smoke.pt
echo "== M2 completions";                             $PY sample.py ckpt_smoke.pt data_smoke/tokeniser.json --max-new 40
fi

if [[ $WHICH == all || $WHICH == m3 ]]; then
rm -rf data_fw_smoke runs_fw_smoke
echo "== M3 Stage 0: synthetic FineWeb-Edu-schema shards + exploration"
$PY prepare_fineweb.py --synthetic 12000 --dir data_fw_smoke
$PY explore_fineweb.py data_fw_smoke --max-docs 12000 --dedup-docs 3000
echo "== M3 Stage 1: tokeniser + token streams"
$PY prepare_fineweb.py --dir data_fw_smoke --vocab 512 --train-chars 2000000 --budget-tokens 10000000
$PY -m pytest tests/test_data_fw.py -q
echo "== M3 Stage 2: the ladder configurations"
$PY train_scaled.py --check-params && $PY -m pytest tests/test_train_scaled.py -q
echo "== M3 Stage 3: four ladder runs (smoke sizes)"
$PY train_scaled.py --ladder smoke --data data_fw_smoke --budget-tokens 2000000 --batch-tokens 4096 --out-dir runs_fw_smoke
echo "== M3 Stage 4: fit + sealed prediction"
$PY scaling.py predict --runs runs_fw_smoke --heldout fit_e
echo "== M3 Stage 5: the held-out run + signed error"
$PY train_scaled.py --configs fit_e --data data_fw_smoke --budget-tokens 2000000 --batch-tokens 4096 --out-dir runs_fw_smoke
$PY scaling.py report --runs runs_fw_smoke && $PY -m pytest tests/test_scaling.py -q
echo "== M3 Stage 6: probe set"
$PY probes/run_probes.py --checkpoints "runs_fw_smoke/ckpt_*.pt" --tokeniser data_fw_smoke/tokeniser.json --out runs_fw_smoke/probes_smoke.md
$PY -m pytest tests/test_probes.py -q
echo "== M3 Stage 7: context extension by position interpolation"
$PY extend_context.py runs_fw_smoke/ckpt_fit_e.pt --data data_fw_smoke --scale 2 --trials 128
$PY -m pytest tests/test_context.py -q
echo "== full test suite"; $PY -m pytest tests -q
fi
