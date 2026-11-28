# M12 lab — Compute, datacenters and economics

The build for chapter M12, *Compute, Datacenters and Economics*. It is a bottom-up model of
what a GPU-hour costs, plus the rest of the chapter's arithmetic: demand, capital, margins,
the revenue requirement and token-buyer margins. Every number comes from one dated inputs
file, so the whole chapter can be re-priced by editing that file and re-running one command.
The chapter explains every function; `econ/WALKTHROUGH.md` maps each one to its step.

**Add this row to the module table at the top of the repository's `README.md`:**

| M12 — Compute and economics | `M12-compute-economics.md` | `econ/README.md` | **current: start at M12 Stage 0** |

## What is new, what changed

- **New:**
  - `econ/` (ten Python files, `inputs.json`, `smoke.sh`, this README and `WALKTHROUGH.md`)
  - six test files, `tests/test_econ_{inputs,hour,sensitivity,market,parts,golden}.py`
- **Modified:** nothing. `econ/tokens.py` imports M5's `bench/cost.py::dollars_per_million` and
  does not change it. That import pulls in `bench/roofline.py` and `accounting.py`, both unchanged.
- **No new package.** Everything is the standard library plus `pytest`. Nothing needs `torch`,
  except that the repository's own `requirements.txt` installs it for the other modules.

## Where it runs, and how long it takes

- **Target: the Mac** (any shell; Python 3.10+). No GPU, no data download, no rental.
- **Time.** Every stage takes under a second. `bash econ/smoke.sh` runs all six stages and the
  tests in about 1 s; in-container it measured 1.04 s.
- **What was executed here.** Everything below was run in-container on Python 3.13.18 and
  pytest 9.1.1, on 14 November 2026. The output blocks are excerpts of that run: lines are left
  out, never edited. The numbers do not depend on the machine, so yours should be identical
  until you edit `inputs.json`.
- **One in-container substitution.** The container held no copy of the M5 repository.
  Stage 3's import of `bench/cost.py` ran against a copy of that file's imports and of
  `dollars_per_million`, reproduced verbatim. Your repo has the real file, and the same function.

```bash
cd minigpt                      # the repository root: every command below runs from here
source .venv/bin/activate       # the environment from the repository's Setup section
bash econ/smoke.sh              # all stages + tests; ends "25 passed"
```

| Stage | Purpose | Gate |
|---|---|---|
| 0 | the inputs file, explored | `PASS` line; `tests/test_econ_inputs.py` (5) |
| 1 | the campus and the cost of one GPU-hour | every step 6–21 number; `tests/test_econ_hour.py` (5) |
| 2 | which inputs matter: tornado and sweeps, to CSV | `PASS` line; `tests/test_econ_sensitivity.py` (3) |
| 3 | the hour against market prices, and per million tokens | `tests/test_econ_market.py` (3) |
| 4 | demand, the capital stack, margins | `tests/test_econ_parts.py` (7) |
| 5 | the whole chapter re-priced, to CSV; the traced pass | `tests/test_econ_golden.py` (3): the success criterion |

---

## M12 Stage 0 — Data: the inputs file

**Purpose.** This build's dataset is not a corpus. It is the set of numbers the chapter starts
from. Look at them before any model uses them: what kind of number each is, how uncertain it
is, and how old.

**Files.** `econ/inputs.json`, `econ/inputs.py` (infrastructure), `econ/explore_inputs.py`,
`tests/test_econ_inputs.py`. Every chapter step with a worked example draws on this file.

**Data.**
- `econ/inputs.json` is part of the repository; there is nothing to fetch. It holds 89 entries,
  24 KB.
- Each entry carries:
  - `value`, with `low` and `high` where the chapter gives a range;
  - `unit`;
  - `kind`;
  - `section` and `step`, where the chapter uses it;
  - `source`;
  - `as_of`, the date the figure describes, and `checked`, when it was last verified.
- The six kinds:
  - **declared**: the running example's own choices, `[ESTIMATE]` in the chapter;
  - **physical**: constants;
  - **disclosed**: a company's own filing, release or price page;
  - **reported**: secondary reporting of undisclosed figures;
  - **estimate**: a third party's model;
  - **market**: a price on offer.
- Sources are named per entry. The chapter's *Sources and numbers* section gives the full
  citations. The figures are facts and prices, quoted under fair use. The file itself carries
  the repository's licence.

```bash
python econ/explore_inputs.py
python econ/explore_inputs.py --today 2027-03-01     # what will be stale by then
python -m pytest tests/test_econ_inputs.py -q
```

**Executed in-container** (with `--today 2026-11-14`; two long raw entries are left out):

```text
== 1. size
  89 entries, 24,331 bytes on disk; file as of 2026-11-14
  by kind:    declared 55  disclosed 15  estimate 7  reported 6  physical 4  market 2
  declared (the running example's own choices, [ESTIMATE] in the chapter): 62%
== 3. inputs with a range, widest first (high / low)
  input                                   low         base         high  high/low  unit
  mfu_generation                         0.05          0.1          0.2      4.00  fraction of peak during rollout generation
  mfu_pretrain                           0.15         0.35         0.45      3.00  fraction of peak
  electricity_price                      0.05       0.0871         0.15      3.00  USD per kWh
  life_it_years                             3            5            7      2.33  years, IT equipment
  owner_utilisation                       0.6          0.8         0.95      1.58  share of the year's hours sold
  pue                                     1.1         1.15         1.54      1.40  facility power / IT power
  rack_price                          3.1e+06      3.5e+06      3.9e+06      1.26  USD per GB200 NVL72 rack, all-in
== 4. dates (today 2026-11-14; stale after 90 days for kinds ['disclosed', 'estimate', 'market', 'reported'])
  30 datable entries; checked 1 to 19 days ago
  stale now: 0
== 5. coverage of the chapter's worked steps
  steps drawing on the file: 34 of 34
== 6. identities the figures must satisfy
  ok   Anthropic H1: consumption + subscription = revenue ($M): 16,286 vs 16,286
  ok   Anthropic H1: functional costs = revenue + operating loss of 693 ($M): 16,979 vs 16,979
  ok   rack draw 72 x kW per GPU vs NVIDIA's ~120 kW rating (kW): 129.6 vs 120
gate (schema valid, every range contains its value, identities hold): PASS
```

With `--today 2027-03-01`, the same file reports `stale now: 30`, every datable entry.

**What to notice.**
1. **Most of the numbers are choices.** 62% are declared. The chapter's running example is
   stylised and calibrated, not disclosed, and the file says so entry by entry.
2. **Width is not influence.** Electricity's range is three times its low end, among the widest
   in the file. Stage 2 will put it near the bottom of what moves the hour's cost. The rack price
   has one of the narrowest ranges and moves the hour more than electricity does.
3. **The filing's own identities hold.** Anthropic's functional cost lines add to revenue plus
   the operating loss. The 129.6 kW per rack is about 8% above NVIDIA's nominal 120 kW, because
   the chapter's 1.8 kW per GPU includes a share of networking and conversion.
4. **Your run will flag staleness.** On a date more than 90 days after 13 November 2026, every
   disclosed, reported, estimate and market entry is listed for re-checking. That is the point of
   dating them. Update `value` and `checked` together, then re-run Stage 5 to re-price the chapter.

**Gate.** `gate ... PASS`, and `tests/test_econ_inputs.py`: `5 passed`. The tests check that:
- every entry has its fields, a known kind, a valid date, and a range that contains its value;
- every worked step draws on the file;
- the identities hold;
- staleness is decided by kind and date, so declared and physical entries never go stale;
- a file with a value outside its range, or a missing date, is refused.

---

## M12 Stage 1 — The campus and the cost of one GPU-hour

**Purpose.** Part 2's campus (power, cooling, time to power) and Part 4A's walk: one GB200
hour priced from the rack's purchase order to the cost of a sold hour, one function per step.

**Files.** `econ/hour.py`, `tests/test_econ_hour.py`. Chapter steps 6, 7, 9 and 12–21.

```bash
python econ/hour.py                    # Campus C, every worked number of steps 6-21
python econ/hour.py --r 0.13 --u 1     # the same hour for a neocloud whose hours are all under contract
python -m pytest tests/test_econ_hour.py -q
```

**Executed in-container:**

```text
== Part 2: Campus C
  step 6: 72,000 GPUs; P_IT 129.6 MW; P_grid 149.04 MW (overhead 13.0%); energy <= 1,305,590 MWh = 1.31 TWh a year
  step 7: one rack, Q = 129.6 kW, dT = 10 K: water 3.10 kg/s (3.1 L/s); air 12.9 kg/s (10.7 m^3/s)
  step 9: paths (months) building 24, accelerators 12, grid 69 -> online after 69 months; binding: grid
== Part 4A: one GPU-hour (r 8%, u 0.8, IT life 5 y, facility 14 y)
  step 12: K_IT  = $3,500,000 / 72 = $48,611.11 per GPU
  step 13: K_fac = $13,000/kW x 1.8 kW = $23,400.00 per GPU; campus $5.185B, $72,011.11 per GPU
  step 14: D_IT $9,722.22/yr + D_fac $1,671.43/yr = $11,393.65/yr -> book $1.3006 per calendar hour
  step 16: CRF(0.08, 5) 0.25046, CRF(0.08, 14) 0.12130 -> economic $1.7138 per calendar hour
  step 17: 1.8 kW x $0.0871/kWh = $0.15678 per busy hour
  step 18: x PUE 1.15 = $0.18030 per busy hour
  step 19: $300/kW-yr x 1.8 / 8,760 = $0.06164 per calendar hour
  step 20: per sold hour at u = 0.8: economic $2.4132, book $1.8967
  step 21: IT capital $1.7373 (72.0%)  facility capital $0.4050 (16.8%)  other operating $0.0771 (3.2%)  energy, busy $0.1803 (7.5%)  energy, idle share $0.0135 (0.6%)
           capital 88.8%, energy 8.0%
  step 21 cross-check, per MW of IT per year: capital $6.33M + energy $0.88M + other $0.30M = $7.51M against Epoch AI's $8.5M (-12%)
  step 21 cross-check, every hour sold: $1.9558 against SemiAnalysis's hyperscaler $1.86, neocloud $2.26, retail $2.60
```

**What "worked" looks like.** Every number equals the chapter's. "Merely ran" would show up as
a cost per sold hour that falls when u falls, which would mean energy was being divided by
utilisation as well. Or it would show a book cost above the economic one, which would mean the
capital recovery factor was being applied at r = 0.

**What to notice.**
- **Two layers of cost.** The book cost ($1.30) and the economic cost ($1.71) per calendar hour
  differ only by the cost of money (step 16). The gap is 32%, larger than all the energy.
- **What utilisation divides.** At u = 0.8 it inflates capital and upkeep by a quarter. Busy-hour
  energy is not inflated, and idle energy adds only $0.0135.
- **Two cross-checks.** One misses by 12% (Epoch prices networking separately, on a shorter
  life), the other by 5% (SemiAnalysis). Neither is a disclosure. Agreement within these margins
  is what "calibrated" means here.

**Gate.** `tests/test_econ_hour.py`: `5 passed`. The tests check:
- Part 2's numbers, and the binding path;
- steps 12–16: every capital and life figure, the CRF at r = 0 equal to 1/L, and the
  cost-of-capital row;
- steps 17–19;
- steps 20–21: both utilisation rows, the breakdown, the Epoch cross-check, and the neocloud
  owner at u = 1;
- that utilisation divides only what accrues every calendar hour.

---

## M12 Stage 2 — Which inputs matter: the tornado and the sweeps

**Purpose.** Move each input across its range in `inputs.json`, with the others held at base,
and rank the inputs by how much they move the hour. Write every table to CSV.

**Files.** `econ/sensitivity.py`, `tests/test_econ_sensitivity.py`. Chapter steps 15, 16, 20
and 21.

```bash
python econ/sensitivity.py --out-dir econ_out
python econ/sensitivity.py --r 0.13 --u 1.0 --out-dir econ_out/neocloud
python -m pytest tests/test_econ_sensitivity.py -q
```

**Executed in-container:**

```text
== the tornado (step 21): base $2.4132 per sold hour at r 0.08, u 0.8; each input across its range, the others at base
  input                                    cheap end    dear end cost cheap  cost dear    swing
  IT useful life (years)                           7           3 $   2.0082 $   3.3675 $ 1.3593  ########################################
  utilisation                                   0.95         0.6 $   2.0521 $   3.1755 $ 1.1234  #################################
  cost of capital                               0.07        0.13 $   2.3444 $   2.7728 $ 0.4284  #############
  rack price ($)                           3,100,000   3,900,000 $   2.2146 $   2.6117 $ 0.3971  ############
  facility cost ($ per MW)                11,000,000  20,000,000 $   2.3509 $   2.6313 $ 0.2804  ########
  electricity price ($ per kWh)                 0.05        0.15 $   2.3306 $   2.5532 $ 0.2225  #######
  facility life (years)                           25          14 $   2.3210 $   2.4132 $ 0.0922  ###
  PUE                                            1.1        1.54 $   2.4048 $   2.4789 $ 0.0742  ##
  other operating cost ($ per kW-year)           200         400 $   2.3875 $   2.4389 $ 0.0514  ##
== utilisation (step 20)
  u              0.4      0.5      0.6      0.7      0.8      0.9     0.95        1
  economic    4.7002   3.7854   3.1755   2.7399   2.4132   2.1591   2.0521   1.9558
  book        3.6672   2.9590   2.4868   2.1496   1.8967   1.7000   1.6171   1.5426
wrote econ_out/tornado.csv, econ_out/utilisation_sweep.csv, econ_out/rate_sweep.csv, econ_out/life_sweep.csv
gate (the two largest swings are the IT useful life and utilisation; electricity and PUE in the bottom half): PASS
```

**What to notice.**
- **Both top inputs are about time.** One is how long the chip earns, the other how much of that
  time is sold. Together they swing the hour by $2.48, more than the other seven inputs combined
  ($1.55). That ranking is step 21's claim. It is also why the bubble argument (step 25) is a
  depreciation argument.
- **Electricity and cooling.** Together they swing the hour by under $0.30.
- **A contract owner's tornado misleads.** Run the second command. A neocloud whose hours are
  all sold under contract sees utilisation first and cost of capital fourth. The script prints
  `note: utilisation = 1 is outside its range in the inputs file`. The utilisation row then shows
  a fall from 1 into the range, not a swing around the base. Read such rows as "what if the
  contract ends", which is step 26's question.
- **The CSVs.** They are for charting the tables, or for importing them anywhere. Their columns
  are the dictionaries' keys.

**Gate.** `gate ... PASS`, and `tests/test_econ_sensitivity.py`: `3 passed`. The tests check:
- the tornado table to four decimals, row by row and in order;
- the utilisation and cost-of-capital rows;
- that a CSV written and read back gives the same table.

---

## M12 Stage 3 — The hour against the market, and per million tokens

**Purpose.** Compare the owner's cost with the prices actually charged. Solve for the useful
life a contract price implies. Decide rent or own. Convert an hour into a price per million
tokens with M5's formula.

**Files.** `econ/market.py`, `econ/tokens.py`, `tests/test_econ_market.py`. Chapter steps
22–23. `tokens.py` calls M5's `bench/cost.py::dollars_per_million`.

```bash
python econ/market.py
python econ/tokens.py
python econ/market.py --rack-price <server $> --gpus-per-rack 8 --kw-per-gpu <kW> --rent <$/h> --on-demand <$/h>
python -m pytest tests/test_econ_market.py -q
```

The third line prices any other server: exercise 1 uses it.

**Executed in-container:**

```text
== the owner's economic cost under a contract (u = 1, IT life 5 y), against $3.00
  hyperscaler   8%: cost $1.9558  margin $1.0442 (34.8%)  implied life L* = 2.62 y
  neocloud     13%: cost $2.2435  margin $0.7565 (25.2%)  implied life L* = 3.02 y
  on-demand at u = 0.6, 13%: cost $3.6550; margin against $10.50 $6.84
== rent or own, for Lab K at 15% with every hour busy
  IT life 5 y: own $2.3640 against rent $3.00 -> own (saving if owned $+0.64)
  IT life 3 y: own $3.1390 against rent $3.00 -> rent (saving if owned $-0.14)
== step 23: Lab K's flagship at u_lab = 0.6, 1,200 output tokens/s per GPU
  a hyperscaler's own economic cost, every hour sold   $  1.9558/h -> $0.7545 per million output-equivalent tokens
  Lab K's contract rent                                $  3.0000/h -> $1.1574 per million output-equivalent tokens
  an on-demand list price                              $ 10.5000/h -> $4.0509 per million output-equivalent tokens
```

**What to notice.**
- **The implied life.** A $3.00 contract pays a neocloud back in about three years, against the
  five to six in owners' filings. That one number is the market's view of economic life.
- **The decision flips on the life.** Lab K's rent-or-own answer changes between a five-year
  and a three-year life. Renting is insurance against the input nobody can yet measure.
- **Two utilisations.** The owner's u, the share of hours sold, prices the hour. The renter's u
  (0.6), the share of its rented hours that serve traffic, prices the token. They are different
  numbers on different sides of the contract.

**Gate.** `tests/test_econ_market.py`: `3 passed`. The tests check:
- every step 22 figure, including both implied lives and the rent-or-own flip;
- that the implied life is a true root, and that a price below the floor returns `None`;
- step 23's three rows, and that `per_million` is M5's own function, not a copy.

---

## M12 Stage 4 — Demand, the capital stack, and margins

**Purpose.** The rest of the chapter's arithmetic:
- **Part 1, demand:** the four drivers, with ranges.
- **Part 4B, the capital stack:** the three statements, the life effect, debt coverage, the
  vendor loop.
- **Parts 5–7, revenue and margins:**
  - run-rates and the three gross margins;
  - the revenue requirement;
  - tokens per task;
  - flat-plan compression and metering.

**Files.** `econ/demand.py`, `econ/capital.py`, `econ/margins.py`, `tests/test_econ_parts.py`.
Chapter steps 1–5, 24–30, 32 and 37–39.

```bash
python econ/demand.py
python econ/capital.py
python econ/margins.py
python econ/margins.py --c0 <tokens> --g <tokens per call> --n <calls> --o <output per call> --price-factor 2 --price-factor 1 --price-factor 0.5
python -m pytest tests/test_econ_parts.py -q
```

The fourth line prices any agent trajectory at three token-price scenarios: exercise 4 uses it.

**Executed in-container** (excerpts):

```text
== step 5: the decomposition
  pretraining        2.2%   range  1.7% -  5.1%
  rl                 3.8%   range  2.8% -  8.2%
  experimentation   44.0%   range 36.7% - 45.0%
  serving           50.0%   range 40.0% - 60.0%
  total $19,614.8M = 6.538e+09 GPU-hours = 746,378 GPUs held all year = 10.4 Campus Cs
== step 25: reported operating profit against the IT life
  3 y: IT $1,166.7M + facility $120.3M -> operating profit $452.6M
  5 y: IT $700.0M + facility $120.3M -> operating profit $919.2M
  6 y: IT $583.3M + facility $120.3M -> operating profit $1,035.9M
== step 26: debt
  fixed $1.3546/h + running $0.2419/h -> cash breakeven rent $1.5965
  at $3.00: coverage 2.04 (GPU loan alone 2.42)
  at $1.20: coverage 0.71 (GPU loan alone 0.84)
== step 27: the vendor loop
  vendor $36,458 of $131,400 collected per GPU (capex 54.8% of it): round-trip share 0.2775
== step 29: three gross margins
  Anthropic H1 2026: reported 85.4%, serving 65.1%, all compute 45.1%; operating $-693M; nine months 85.5%
  Lab K: free $1,963M, paid $7,852M, channel $3,840M -> reported 80.4%, serving 65.9%, all compute 51.0%
== step 32: what the 2026 cohort must earn (IT share 0.675, rho 0.141)
  6 y: capital $101.5B + running $16.1B = $117.6B; owners $156.9B; end customers $313.7B
  5 y: capital $114.1B + running $16.1B = $130.3B; owners $173.7B; end customers $347.4B
  3 y: capital $165.0B + running $16.1B = $181.1B; owners $241.5B; end customers $483.0B
  two cohorts: $542B (5 y), $754B (3 y); Cahn's rule $1,424B
== step 37: tokens per task
  chat $0.010; reasoning $0.084; agent session: input 5,480,000 (fresh 254,000, cached 5,226,000), output 60,000 -> $1.631 (uncached $11.56)
== step 38: Startup Q at $40
  Year A $15.78 (60.5%); Year B $51.92 (-29.8%); tokens per task 57,426 -> 506,000
  10% at 150 sessions: $247.59 (-519.0%)
  the heaviest tenth: 47.7% of the cost
== step 39
  metered at 30%: $67.49, margin 23.1%; capped: the heavy user pays $322.87
```

**What to notice.**
- **The range columns.** Experimentation's range mirrors the final runs', because it is a
  residual. Serving's range moves the total, so its share moves less than its dollars.
- **Running costs are fixed in step 32.** The $16.1B does not change with the life. Energy and
  upkeep do not depend on the depreciation assumption: only the capital charge does.
  `tests/test_econ_parts.py` asserts it.
- **The square in step 37.** Doubling the calls more than triples the input. Run the fourth
  command with `--n 20` and then `--n 40` and watch the input column.

**Gate.** `tests/test_econ_parts.py`: `7 passed`. The tests check:
- steps 1–5, including the four share ranges;
- that the generation share of hours exceeds half at low MFU;
- that a decomposition range inside R&D leaves the total fixed, and serving's moves it;
- steps 24–27;
- the run-rates;
- the revenue requirement at three lives, with fixed running costs;
- steps 37–39, including the quadratic growth of input.

---

## M12 Stage 5 — The chapter, re-priced; the traced pass

**Purpose.** Compute every number the chapter's worked examples print, write them to
`econ_out/chapter_numbers.csv` with the Stage 2 tables, and follow one GPU-hour through every
file.

**Files.** `econ/run_all.py`, `tests/test_econ_golden.py`. Every worked step.

```bash
python econ/run_all.py --out-dir econ_out
python econ/run_all.py --trace
python -m pytest tests/test_econ_golden.py -q
```

**Executed in-container:**

```text
69 chapter numbers from 29 steps -> econ_out/chapter_numbers.csv (+ tornado, utilisation, rate and life sweeps)
  step  1  pretraining compute                                         4.5e+26 FLOPs
  step  1  pretraining GPU-hours                                   1.42857e+08 GPU-h
  step 39  capped plan, heavy user pays                                322.867 $
```

The `--trace` output is in `econ/WALKTHROUGH.md`, *The traced pass*.

**Re-pricing the chapter.** The build exists for this.
1. Change an entry in `econ/inputs.json`, for example a new rack price, a re-checked rent, or
   your own cost of capital. Keep its `low ≤ value ≤ high` and update `checked`.
2. Run `python econ/run_all.py --out-dir econ_out/<name>`.
3. Compare the two `chapter_numbers.csv` files.

`test_editing_the_inputs_reprices_the_chapter` does exactly this. It moves the rack price to the
dear end of its range, gets step 21's $2.6117, and checks that the pretraining cost does not move.

**Gate.** `tests/test_econ_golden.py`: `3 passed`. The tests check:
- all 69 numbers, each at the precision the chapter prints it;
- re-pricing;
- that `run_all.py` writes all five CSVs.

## M12 success criterion

Both must hold:
1. **`python -m pytest tests/test_econ_golden.py -q` passes.** Every number in the chapter's
   worked examples is reproduced from `econ/inputs.json` by the build's functions, and the
   CSVs are written.
2. **`python -m pytest tests -q` passes in full.** That is M5's 119 and M12's 25, so 144 on a
   repository holding M2–M5. On a repository extended by M6–M9, add their counts.

In-container, M12's 25 passed (`bash econ/smoke.sh`, 14 November 2026). The full suite needs the
whole repository, which the container did not hold: run it on the Mac and bring the last line back.

## M12 exercise hooks

The exercises are run in the chat as a directed drill; these are the levers they use.

| exercise | what to run | what to bring back |
|---|---|---|
| 1 (the hour, bottom-up, against market prices) | `econ/market.py` with the hardware overrides the drill gives you; `econ/sensitivity.py` | the cost per sold hour, the implied life, and the gap against the rents the drill names |
| 2 (the four-driver decomposition) | `econ/demand.py`; the S-1 lines in `econ/inputs.json` | your shares and the method behind them |
| 3 (the bubble arithmetic from primary sources) | `econ/capital.py`; `econ/margins.py`; the filings in the chapter's Reading list | the life effect and the revenue requirement at your inputs |
| 4 (token-price sensitivity, chat against agentic) | `econ/margins.py --c0 … --g … --n … --o … --price-factor …` | cost per task at three price scenarios, and the price at which the plan breaks |
