#!/usr/bin/env bash
# Every in-container command of Stages 0-8, in order (no MNIST, no network needed).
# About 25 minutes on 2 CPU cores; much less on the Mac. Stops at the first failure.
set -euo pipefail
cd "$(dirname "$0")"

echo "== Stage 0: data";        python -m minidiffusion.explore toy
                                python -m minidiffusion.explore moons
                                python -m minidiffusion.explore digits --source sklearn
echo "== Stage 1: schedules";   python -m pytest -q tests/test_schedule.py
                                python -m minidiffusion.explore schedules
echo "== Stage 2: objective";   python -m pytest -q tests/test_objective.py tests/test_ideal.py
echo "== Stage 3: samplers";    python -m minidiffusion.evaluate toy
                                python -m pytest -q tests/test_samplers.py tests/test_equivalence.py
echo "== Stage 4: toy model";   python -m pytest -q tests/test_models.py
python -m minidiffusion.train --data toy --schedule toy --objective eps --steps 6000 --batch 256 \
    --hidden 128 --ema 0.999 --log-every 1000 --out ckpt/toy_eps.pt
python -m minidiffusion.evaluate toy-model --ckpt ckpt/toy_eps.pt
echo "== Stage 5: 2-D, NFE"
python -m minidiffusion.train --data moons --objective eps --schedule linear --steps 20000 \
    --batch 512 --ema 0.999 --log-every 2500 --out ckpt/moons_eps.pt
python -m minidiffusion.train --data moons --objective flow --steps 20000 \
    --batch 512 --ema 0.999 --log-every 2500 --out ckpt/moons_flow.pt
python -m minidiffusion.evaluate nfe --eps ckpt/moons_eps.pt --flow ckpt/moons_flow.pt
echo "== Stage 6: guidance 2-D"
python -m minidiffusion.train --data moons --objective eps --schedule linear --conditional \
    --p-uncond 0.1 --steps 20000 --batch 512 --ema 0.999 --log-every 5000 --out ckpt/moons_cond.pt
python -m minidiffusion.evaluate guidance --ckpt ckpt/moons_cond.pt
echo "== Stage 7a: digits (offline)"
python -m minidiffusion.train --data sklearn-digits --objective eps --schedule linear --conditional \
    --p-uncond 0.1 --dropout 0.1 --steps 3000 --batch 64 --lr 1e-3 --ema 0.999 --log-every 250 \
    --out ckpt/digits_sklearn_cond.pt
python -m minidiffusion.evaluate classifier --source sklearn
python -m minidiffusion.evaluate digits --ckpt ckpt/digits_sklearn_cond.pt --source sklearn
echo "== Stage 8: traced pass"; python -m minidiffusion.evaluate trace --ckpt ckpt/toy_eps.pt
echo "== Success criterion"
python -m pytest -q
python -m minidiffusion.gates
