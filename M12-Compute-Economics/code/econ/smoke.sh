#!/usr/bin/env bash
# M12 lab, all stages, from the repo root:  bash econ/smoke.sh   (a few seconds; no data to fetch)
set -euo pipefail
python econ/explore_inputs.py
python econ/hour.py
python econ/sensitivity.py --out-dir econ_out
python econ/market.py
python econ/tokens.py
python econ/demand.py
python econ/capital.py
python econ/margins.py
python econ/run_all.py --out-dir econ_out
python econ/run_all.py --trace
python -m pytest tests/test_econ_inputs.py tests/test_econ_hour.py tests/test_econ_sensitivity.py \
    tests/test_econ_market.py tests/test_econ_parts.py tests/test_econ_golden.py -q
