"""minigpt/econ — chapter M12's cost and margin models, in plain Python.

Every number the chapter computes is reproduced here from one dated inputs file,
econ/inputs.json.  No module in econ/ needs torch; tokens.py imports M5's
bench/cost.py for its one shared formula.  The lab guide is econ/README.md.

  inputs.py         load the inputs file; staleness                     infrastructure
  explore_inputs.py Stage 0: look at the inputs before using them        steps 1-39 (inputs)
  hour.py           Stage 1: Part 2's campus and Part 4A's hour          steps 6-7, 9, 12-21
  sensitivity.py    Stage 2: tornado and sweeps, to CSV                  steps 15, 16, 20, 21
  market.py         Stage 3: the hour against market prices              step 22
  tokens.py         Stage 3: from an hour to a million tokens            step 23
  demand.py         Stage 4: the four demand drivers                     steps 1-5
  capital.py        Stage 4: the capital stack                           steps 24-27
  margins.py        Stage 4: revenue, margins, revenue requirement       steps 28-30, 32, 37-39
  run_all.py        Stage 5: every chapter number to CSV; the traced pass
"""
