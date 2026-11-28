#!/usr/bin/env bash
# The whole lab on synthetic data, end to end, on one CPU.  Exercises every code
# path the real-data stages use.  Stage numbers match README.md.
#   ./run_smoke.sh        all modules  (about an hour on 2 CPU cores; M4's collapse run is the longest step)
#   ./run_smoke.sh m2     M2 stages only (~1 minute)
#   ./run_smoke.sh m3     M3 stages only (~5 minutes)
#   ./run_smoke.sh m4     M4 stages only (~10 minutes; needs the M3 smoke base checkpoint — run m3 first, or
#                         the script trains fit_e itself if runs_fw_smoke/ckpt_fit_e.pt is missing)
#   ./run_smoke.sh m5     M5 stages only (~4 minutes; needs posttrain_smoke/ckpt_grpo.pt — run m4 first)
#   ./run_smoke.sh m6     M6 stages only (~20 minutes; needs posttrain_smoke/ckpt_grpo.pt and runs_fw_smoke/ckpt_fit_b.pt —
#                         run m3 and m4 first)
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
fi

if [[ $WHICH == all || $WHICH == m4 ]]; then
if [[ ! -f runs_fw_smoke/ckpt_fit_e.pt ]]; then
  echo "== M4 prerequisite: the M3 smoke base checkpoint (fit_e) is missing — building it"
  $PY prepare_fineweb.py --synthetic 12000 --dir data_fw_smoke
  $PY prepare_fineweb.py --dir data_fw_smoke --vocab 512 --train-chars 2000000 --budget-tokens 10000000
  $PY train_scaled.py --configs fit_e --data data_fw_smoke --budget-tokens 2000000 --batch-tokens 4096 --out-dir runs_fw_smoke
fi
rm -rf posttrain_smoke
B=runs_fw_smoke/ckpt_fit_e.pt; T=data_fw_smoke/tokeniser.json; O=posttrain_smoke
echo "== M4 Stage 0: the post-training data, explored (synthetic stand-ins)"
$PY explore_posttrain.py --tokeniser $T --synthetic 4000 --context 64 --max-operand 10
$PY -m pytest tests/test_verifiers.py -q
echo "== M4 Stage 1: template + loss mask"
$PY -m pytest tests/test_format.py -q
echo "== M4 Stage 2: supervised fine-tuning"
$PY posttrain/sft.py --base $B --tokeniser $T --synthetic 4000 --arith 6000 --max-operand 10 --epochs 4 --batch 32 --max-new 16 --eval-n 150 --out $O/ckpt_sft.pt
echo "== M4 Stage 3: direct preference optimization"
$PY posttrain/dpo.py --sft $O/ckpt_sft.pt --tokeniser $T --synthetic 3000 --beta 0.1 --max-new 16 --max-operand 10 --eval-n 150 --out $O/ckpt_dpo.pt
$PY -m pytest tests/test_dpo.py -q
echo "== M4 Stage 4: GRPO against the exact-match verifier"
$PY posttrain/grpo.py --base $O/ckpt_dpo.pt --tokeniser $T --max-operand 10 --max-new 8 --G 8 --prompts-per-step 32 --steps 300 --lr 3e-5 --eval-every 50 --log-every 50 --eval-n 150 --out $O/ckpt_grpo.pt
$PY -m pytest tests/test_grpo.py -q
echo "== M4 Stage 5: the collapse — lenient verifier, no KL penalty"
$PY posttrain/grpo.py --base $O/ckpt_dpo.pt --tokeniser $T --max-operand 10 --max-new 24 --G 8 --prompts-per-step 32 --steps 400 --lr 2e-4 --verifier lenient --kl 0 --eval-every 100 --log-every 50 --eval-n 150 --out $O/ckpt_collapse.pt --csv $O/collapse.csv
$PY posttrain/plot.py $O/grpo.csv $O/collapse.csv --out $O/curves.png || echo "(matplotlib missing: no figure; the CSVs are the record)"
echo "== M4 Stage 6: the control (GRPO from the base) and the probe set after every stage"
$PY posttrain/grpo.py --base $B --tokeniser $T --max-operand 10 --max-new 8 --G 8 --prompts-per-step 32 --steps 100 --lr 3e-5 --eval-every 50 --log-every 25 --eval-n 150 --out $O/ckpt_control.pt --csv $O/control.csv
$PY probes/run_probes.py --checkpoints $B $O/ckpt_sft.pt $O/ckpt_dpo.pt $O/ckpt_grpo.pt --tokeniser $T --out $O/probes_posttrain.md
echo "== M4 test suite"; $PY -m pytest tests/test_verifiers.py tests/test_format.py tests/test_dpo.py tests/test_grpo.py tests/test_probes.py -q
fi

if [[ $WHICH == all || $WHICH == m5 ]]; then
if [[ ! -f posttrain_smoke/ckpt_grpo.pt ]]; then
  echo "M5 serves the M4 smoke checkpoint posttrain_smoke/ckpt_grpo.pt, which is missing: run ./run_smoke.sh m4 first"; exit 1
fi
T=data_fw_smoke/tokeniser.json; G=posttrain_smoke/ckpt_grpo.pt; S=serve_smoke
mkdir -p $S
echo "== M5 Stage 0: the request trace, explored"
$PY bench/trace.py --tokeniser $T --n 500 --rate 4 --out $S/trace_500.jsonl
$PY bench/explore_trace.py $S/trace_500.jsonl --tokeniser $T --context 512 --rate 4
$PY -m pytest tests/test_trace.py -q
echo "== M5 Stage 1: the device's ceilings (one CPU thread: see README, M5 Stage 1)"
OMP_NUM_THREADS=1 $PY bench/ceilings.py --out $S/ceilings.json
$PY -m pytest tests/test_ceilings.py -q
echo "== M5 Stage 2: the ragged forward pass"
$PY serve/forward.py --ckpt $G
$PY -m pytest tests/test_forward.py -q
echo "== M5 Stage 3: the paged cache"
OMP_NUM_THREADS=1 $PY serve/paged_cache.py --config s110m --trace $S/trace_500.jsonl --usable-gb 8
$PY -m pytest tests/test_paged_cache.py -q
echo "== M5 Stage 4: the scheduler and the engine (a context-64 trace for the smoke model)"
$PY bench/trace.py --tokeniser $T --n 300 --rate 4 --context 64 --prompt-median 20 --output-median 10 --prefix-tokens 16 --out $S/trace_ctx64.jsonl
OMP_NUM_THREADS=1 $PY serve/engine.py --ckpt $G --tokeniser $T --trace $S/trace_ctx64.jsonl --n 300 --max-batch 32 --check-n 64
$PY serve/engine.py --chapter-example
$PY -m pytest tests/test_scheduler.py tests/test_http.py -q
echo "== M5 Stage 5: the roofline against the clock (s5m shape, random weights)"
$PY bench/roofline.py --ceilings $S/ceilings.json
OMP_NUM_THREADS=1 $PY bench/sweep.py --config s5m --ceilings $S/ceilings.json --out-dir $S/sweep
$PY -m pytest tests/test_roofline.py -q
echo "== M5 Stage 6: prefix caching"
OMP_NUM_THREADS=1 $PY serve/prefix_cache.py --ckpt $G --tokeniser $T --trace $S/trace_ctx64.jsonl --n 300 --max-batch 32 --token-budget 64
$PY -m pytest tests/test_prefix_cache.py -q
echo "== M5 Stage 7: speculative decoding (draft fit_b, as pretrained and after M4's SFT)"
[[ -f posttrain_smoke/ckpt_fit_b_sft.pt ]] || $PY posttrain/sft.py --base runs_fw_smoke/ckpt_fit_b.pt --tokeniser $T --synthetic 4000 --arith 6000 --max-operand 10 --epochs 4 --batch 32 --max-new 16 --eval-n 150 --out posttrain_smoke/ckpt_fit_b_sft.pt
OMP_NUM_THREADS=1 $PY bench/spec_bench.py --target $G --tokeniser $T --draft base=runs_fw_smoke/ckpt_fit_b.pt --draft sft=posttrain_smoke/ckpt_fit_b_sft.pt --trace $S/trace_ctx64.jsonl --n 40 --n-max 28
$PY -m pytest tests/test_speculative.py -q
echo "== M5 Stage 8: quantization sweep"
OMP_NUM_THREADS=1 $PY bench/quant_sweep.py --ckpt $G --data data_fw_smoke --time-fp16
$PY -m pytest tests/test_quant.py -q
echo "== M5 Stage 9: the format mask"
OMP_NUM_THREADS=1 $PY serve/constrain.py --ckpt $G --tokeniser $T --bench --max-operand 10
$PY -m pytest tests/test_constrain.py -q
echo "== M5 Stage 10: the cost model"
$PY bench/cost.py --sweep-csv $S/sweep/throughput_vs_batch.csv
$PY -m pytest tests/test_cost.py -q
echo "== M5 traced pass (WALKTHROUGH.md): R through the stack, s110m shape, random weights"
OMP_NUM_THREADS=1 $PY bench/traced_pass.py --tokeniser $T --trace $S/trace_500.jsonl --config s110m --ceilings $S/ceilings.json
echo "== M5 test suite (the module's success criterion, part 3)"; $PY -m pytest tests -q
fi

if [[ $WHICH == all || $WHICH == m6 ]]; then
if [[ ! -f posttrain_smoke/ckpt_grpo.pt || ! -f runs_fw_smoke/ckpt_fit_b.pt ]]; then
  echo "M6 starts from the M4 smoke checkpoint posttrain_smoke/ckpt_grpo.pt and the M3 smoke fit_b: run ./run_smoke.sh m3 and m4 first"; exit 1
fi
T=data_fw_smoke/tokeniser.json; O=posttrain_smoke; R=reasoning_smoke; X="--max-operand 10"
rm -rf $R; mkdir -p $R
echo "== M6 Stage 0: the problems, explored (operands 0-10 for the context-64 smoke model)"
$PY reasoning/explore_tasks.py --tokeniser $T --context 64 $X --write $R
$PY -m pytest tests/test_tasks.py -q
echo "== M6 Stage 1: n attempts from one prefill (the M4 GRPO checkpoint, direct answers)"
OMP_NUM_THREADS=1 $PY reasoning/sampler.py --ckpt $O/ckpt_grpo.pt --tokeniser $T --n 256 $X
$PY -m pytest tests/test_sampler.py -q
echo "== M6 Stage 2: written-out answers — three fine-tunes from the same checkpoint, compared"
for S in cot direct filler; do $PY reasoning/cot.py train --base $O/ckpt_grpo.pt --tokeniser $T --style $S $X --out $O/ckpt_$S.pt; done
$PY reasoning/cot.py compare --tokeniser $T $X --model grpo=$O/ckpt_grpo.pt --model direct=$O/ckpt_direct.pt --model cot=$O/ckpt_cot.pt --model filler=$O/ckpt_filler.pt
$PY -m pytest tests/test_cot.py -q
echo "== M6 Stage 3: the small model R15 — fit_b through M4's SFT and GRPO, then the written-out fine-tune"
[[ -f $O/ckpt_fit_b_sft.pt ]] || $PY posttrain/sft.py --base runs_fw_smoke/ckpt_fit_b.pt --tokeniser $T --synthetic 4000 --arith 6000 $X --epochs 4 --batch 32 --max-new 16 --eval-n 150 --out $O/ckpt_fit_b_sft.pt
$PY posttrain/grpo.py --base $O/ckpt_fit_b_sft.pt --tokeniser $T $X --max-new 8 --G 8 --prompts-per-step 32 --steps 300 --lr 3e-5 --eval-every 50 --log-every 50 --eval-n 150 --out $O/ckpt_fit_b_grpo.pt --csv $O/grpo_fit_b.csv
$PY reasoning/cot.py train --base $O/ckpt_fit_b_grpo.pt --tokeniser $T --style cot $X --epochs 6 --out $O/ckpt_fit_b_cot.pt
$PY reasoning/cot.py compare --tokeniser $T $X --model R110=$O/ckpt_cot.pt --model R15=$O/ckpt_fit_b_cot.pt
echo "== M6 Stage 4: pass@k — the estimator, its bias, truncation, and the set's first 32 draws"
$PY reasoning/passk.py --ckpt $O/ckpt_cot.pt --tokeniser $T --name R110 --n 32 $X --direct-ckpt $O/ckpt_direct.pt --out-dir $R
$PY reasoning/passk.py --ckpt $O/ckpt_fit_b_cot.pt --tokeniser $T --name R15 --n 32 $X --set-only --out-dir $R
$PY -m pytest tests/test_passk.py -q
echo "== M6 Stage 5: the sealed prediction — fit on 32 draws, seal C(256), only then draw the other 224"
$PY reasoning/curve.py toy
for M in R110 R15; do $PY reasoning/curve.py predict --name $M --fit-n 32 --out-dir $R; done
$PY reasoning/passk.py --ckpt $O/ckpt_cot.pt --tokeniser $T --name R110 --n 256 $X --set-only --out-dir $R
$PY reasoning/passk.py --ckpt $O/ckpt_fit_b_cot.pt --tokeniser $T --name R15 --n 256 $X --set-only --out-dir $R
for M in R110 R15; do $PY reasoning/curve.py report --name $M --out-dir $R; done
$PY -m pytest tests/test_curve.py -q
echo "== M6 Stage 6: selection without the key — majority vote and the noisy checker"
$PY reasoning/select.py toy
for M in R110 R15; do $PY reasoning/select.py --name $M --out-dir $R; done
$PY -m pytest tests/test_select.py -q
echo "== M6 Stage 7: the learned outcome verifier and best-of-N"
$PY reasoning/orm.py --ckpt $O/ckpt_cot.pt --tokeniser $T --name R110 $X --n-per 16 --epochs 6 --lr 1e-3 --out-dir $R --out $O/ckpt_orm.pt
$PY -m pytest tests/test_orm.py -q
echo "== M6 Stage 8: cost per attempt, cost per solved problem, and the crossover"
$PY reasoning/cost.py --out-dir $R --big R110 --small R15 --tokeniser $T --step14
$PY -m pytest tests/test_reasoning_cost.py -q
echo "== M6 Stage 9: choosing a strategy per workload"
$PY reasoning/strategy.py --toy
$PY reasoning/strategy.py --out-dir $R --tokeniser $T
$PY -m pytest tests/test_strategy.py -q
echo "== M6 Stage 10: written-out answers at the server — lengths, caps, the pool"
$PY reasoning/budget.py --toy
OMP_NUM_THREADS=1 $PY reasoning/budget.py --ckpt $O/ckpt_cot.pt --tokeniser $T --caps 16 24 30 34 $X --small-pool 32
$PY -m pytest tests/test_budget.py -q
echo "== M6 Stage 11: is the written-out reasoning used? corrupt-and-continue and early answering"
$PY reasoning/faithful.py --ckpt $O/ckpt_cot.pt --tokeniser $T $X --attempts $R/attempts_R110.json
$PY -m pytest tests/test_faithful.py -q
echo "== M6 traced pass (WALKTHROUGH.md): one problem through every reasoning/ file (an in-range stand-in for P* on smoke)"
OMP_NUM_THREADS=1 $PY reasoning/traced_pass.py --ckpt $O/ckpt_cot.pt --tokeniser $T --out-dir $R --stand-in
echo "== M6 test suite (the module's success criterion, part 1)"; $PY -m pytest tests -q
fi
