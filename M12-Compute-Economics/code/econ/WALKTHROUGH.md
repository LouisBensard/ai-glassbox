# M12 walkthrough — from chapter to code

This file links chapter M12 to `econ/`. It has four parts:
- the file-to-step table;
- one pass per file in dependency order: its purpose, then each function's inputs, outputs and
  chapter step, and the design decision behind it;
- the traced pass;
- the code-coverage table.

It extends the repository's `WALKTHROUGH.md`. Append it there under an **M12** heading;
nothing above it changes.

## Files and steps

| file | stage | chapter steps | depends on |
|---|---|---|---|
| `econ/inputs.json` | 0 | every worked step (34 of 34) | — |
| `econ/inputs.py` | 0 | infrastructure | `inputs.json` |
| `econ/explore_inputs.py` | 0 | the inputs, before use | `inputs.py` |
| `econ/hour.py` | 1 | 6, 7, 9, 12–21 | `inputs.py` |
| `econ/sensitivity.py` | 2 | 15, 16, 20, 21 | `hour.py` |
| `econ/market.py` | 3 | 22 | `hour.py` |
| `econ/tokens.py` | 3 | 23 | M5's `bench/cost.py` |
| `econ/demand.py` | 4 | 1–5 | `tokens.py` |
| `econ/capital.py` | 4 | 24–27 | `hour.py` |
| `econ/margins.py` | 4 | 28–30, 32, 37–39 | `hour.py`; `demand.py` in its report |
| `econ/run_all.py` | 5 | all; the traced pass | all of the above |
| `econ/smoke.sh` | — | infrastructure: every stage and test in one command | — |

Two conventions run through every file. Both follow M5's.
- **Run from the repository root.** Each script is run as `python econ/<file>.py` and puts the
  root on `sys.path`, as `bench/*.py` does.
- **Plain numbers in, dictionaries out.** Every function that implements a step takes plain
  numbers and returns a dictionary of named results. The functions can be called from a notebook
  or a test with the chapter's symbols and nothing else. Only `HourInputs`, a record, bundles
  steps 12–20's inputs, because the tornado and the market comparisons vary one field at a time.

---

## `econ/inputs.json` and `econ/inputs.py` — Stage 0

**Purpose.** One file holds every number the chapter starts from, with what kind of number it
is and when it was last checked. Every other file reads only this one, so re-pricing the chapter
is an edit here.

**Schema.** Each entry has these fields:
- `value`;
- `low` and `high`, optional, but both or neither;
- `unit`;
- `kind`: one of declared, physical, disclosed, reported, estimate or market;
- `section`;
- `step`, a list;
- `source`;
- `as_of`;
- `checked`.

Values may be numbers, dictionaries or lists. A dictionary groups figures that are checked
together: the S-1's lines, one provider's prices.

- `load_inputs(path=None) -> dict` — infrastructure. Reads and validates the file. It raises
  `InputError` on four conditions: a missing field, an unknown kind, an unparseable date, or a
  value outside its own range.
  - *Decision:* fail loudly at load, not at use. A typo in a range would otherwise surface as a
    wrong tornado row three files later.
- `value(doc, name, end="value")` — infrastructure. One entry's value, or its `low` or `high`.
- `stale_entries(doc, today, days=None) -> [(name, age)]` — infrastructure. Lists the datable
  entries checked more than `stale_after_days` (90) ago.
  - *Decision:* staleness is by kind. A declared choice or a physical constant does not go out of
    date. A price, a filing figure or a third party's estimate does.

## `econ/explore_inputs.py` — Stage 0

- `consistency_checks(doc) -> [(description, left, right, holds)]` — identities the disclosed
  figures must satisfy:
  - the S-1's revenue lines;
  - its functional costs against revenue plus the operating loss;
  - the task-mix and user-segment shares;
  - the rack's draw against NVIDIA's rating.
  - *Decision:* these are data checks, like M3's MinHash duplicate scan. They catch a
    transcription error before any model multiplies it.
- `main` — prints six sections: size, raw entries, ranges by width, dates, step coverage and
  identities. `--today` sets the date that staleness is judged against.
  - *Decision:* the ranges are sorted by width so that Stage 2 can show that width and influence
    are different things.

## `econ/hour.py` — Stage 1

**Part 2.**
- `campus_power(n_racks, gpus_per_rack, kw_per_gpu, pue) -> {gpus, p_it_mw, p_grid_mw, overhead_share, e_year_max_mwh}`
  — step 6.
  - *Decision:* the energy figure is labelled a maximum. The campus reaches it only at full load,
    and the chapter's text says so.
- `coolant_flow(q_watts, delta_t_k, cp, density) -> {kg_per_s, m3_per_s}` — step 7: $\dot m = Q/(c_p\,\Delta T)$.
  It is called twice, for water and for air, with their constants from the inputs file.
- `time_to_power(building, accelerators, queue_to_agreement, grid_build) -> {paths, months, binding}`
  — step 9.
  - *Decision:* the grid path is one sum, queue plus build, because the two are serial. The
    function returns which path binds, not only the maximum.

**Part 4A.**
- `HourInputs` (a frozen dataclass) and `hour_inputs(doc=None, **overrides)` — infrastructure.
  `hour_inputs` returns the chapter's base case: Campus C, a hyperscaler at 8%, u = 0.8. Keyword
  overrides replace single fields.
  - *Decision:* frozen, so that `dataclasses.replace` is the only way to vary an input. The base
    case cannot be mutated by accident.
- `it_capital_per_gpu(rack_price, gpus_per_rack)` — step 12. `facility_capital_per_gpu(facility_per_kw, kw_per_gpu)`
  — step 13.
  - *Decision:* the facility is priced per kW, not per GPU, because the plant is sized by power.
- `straight_line(capital, life_years)` — step 14. `life_sweep(h, lives, n_gpus)` — step 15.
  It returns the IT book cost per calendar hour at each life, with and without the facility,
  and the campus's annual IT charge.
- `capital_recovery_factor(r, life_years)` — step 16: $r / (1 - (1+r)^{-L})$, and $1/L$ at $r = 0$.
  - *Decision:* the $r = 0$ branch is explicit, not a limit. The book cost is therefore literally
    `financed_capital_per_hour(..., r=0)`, and the book and economic paths share code.
- `financed_capital_per_hour(k_it, k_fac, r, life_it, life_fac) -> {it, facility, total}` — step 16.
- `power_cost_per_hour(kw, usd_per_kwh)` — step 17. `energy_cost_per_hour(it_energy, pue)` — step 18.
  `other_opex_per_hour(other_per_kw_year, kw)` — step 19.
- `_lines(h)` — infrastructure: steps 12–19 evaluated once for `h`, so that the next three
  functions do not repeat them.
- `cost_per_sold_hour(h)` — step 20:

  $$
  \frac{c_{\text{cap}} + c_{\text{other}}}{u} + c_{\text{energy}} + \phi\,c_{\text{energy}}\,\frac{1-u}{u}
  $$

  *Decision:* energy is not divided by u. A busy hour pays its own energy in full. Each of the
  $(1-u)/u$ idle hours per sold hour pays $\phi$ of it. Dividing everything by u, the simpler
  model, overstates the idle hours' energy.
- `breakdown(h) -> {lines, total, shares, capital_share, energy_share}` — step 21's table.
- `per_mw_year(h)` — step 21's Epoch cross-check: the same model per MW of IT per year, on
  Epoch's basis of straight-line capital, energy at full draw and no financing.
  - *Decision:* the cross-check changes the basis, not the model. It sets r = 0, so that it is
    comparing like with like.
- `report`, `main` — infrastructure: prints every worked number of steps 6–21. `--r`, `--u` and
  `--life-it` override the base case.

## `econ/sensitivity.py` — Stage 2

- `TORNADO_INPUTS` — maps nine inputs-file entries to `HourInputs` fields, with a unit scale and
  a label. The scale handles `facility_per_mw_it`, which is per MW in the file and per kW in
  `HourInputs`.
- `tornado(h, doc) -> [row]` — step 21. Each input is moved to both ends of its file range, with
  every other field at `h`. The rows are sorted by swing.
  - *Decision:* the cheap end is whichever end gives the lower cost, not the `low` field. A
    longer life is cheaper, so for life the cheap end is `high`.
- `utilisation_sweep(h, us)` — step 20's table, economic and book. `rate_sweep(h, rates)` —
  step 16's table, per calendar hour and per sold hour.
- `write_csv(rows, path)` — infrastructure.
- `main` — prints the three tables and writes four CSVs. It prints a note when an override puts a
  field outside its file range. The gate is applied to the base case only.
  - *Decision:* the note exists because a tornado around an off-range base silently shows a
    move into the range. Stage 2's README shows the contract-owner case.

## `econ/market.py` — Stage 3

- `margin(price, h) -> {price, cost, margin, share}` — step 22.
- `implied_life(price, h, lo, hi, tol) -> L* or None` — step 22. It solves
  $c_{\text{sold}}(L) = p$ by bisection on the IT life.
  - *Decision:* bisection, because $c_{\text{sold}}$ falls monotonically in L. The root is
    therefore unique, and no derivative is needed.
  - It returns `None` when even a 50-year life cannot bring the cost down to the price. The
    floor is the running cost plus the facility charge.
- `rent_or_own(rent, h_renter) -> {rent, own_cost, saving_if_owned, own}` — step 22, priced with
  the renter's own r, u and life.
- `main` — the price table, both owners under contract, on-demand, and Lab K's decision.
  Hardware overrides (`--rack-price`, `--gpus-per-rack`, `--kw-per-gpu`, `--facility-per-kw`,
  `--life-it`, `--electricity`), `--rent` and `--on-demand` price any other server.

## `econ/tokens.py` — Stage 3

- `per_million(c_hour, utilisation, tokens_per_s)` — step 23. It calls M5's
  `bench/cost.py::dollars_per_million`.
  - *Decision:* the formula is not restated. One definition, in M5, serves both chapters, and
    `tests/test_econ_market.py` asserts that the two are the same function.
  - *The cost:* importing `bench/cost.py` imports `bench/roofline.py` and `accounting.py`. Both
    are pure Python, so no torch is needed.

## `econ/demand.py` — Stage 4

- `pretrain_cost(N, D, peak, mfu, price, n_gpus=None) -> {flops, gpu_hours, usd, run_hours, run_days}` — step 1.
- `rl_cost(N, T, peak, mfu_gen, mfu_train, price) -> {..., gen_share_of_hours, gen_share_of_flops}` — step 2.
  - *Decision:* generation and learning get separate utilisations. Generation is decode-like and
    bandwidth-bound (M5). One shared MFU would hide the step's point: a quarter of the FLOPs takes
    over half the hours.
- `experimentation_residual(rd, final_runs) -> {experimentation, final_share, per_dollar_of_final}` — step 3.
- `tokens_per_task(mix, w_fresh, w_cached) -> {per_task, blend}` — step 4's output-equivalent tokens.
- `serving_cost(users, tasks_per_user, tau, usd_per_million) -> {tokens, usd}` — step 4.
- `decompose(pre, rl, exp, serve, price, campus_gpus, ranges=None)` — step 5. It returns the
  shares, the GPU-hours, the GPUs held and the campuses.
  - *Decision:* ranges inside R&D leave the total fixed, because experimentation is the
    residual. Serving's range moves the total. This is the rule the chapter's share ranges use.
- `chapter_part1(doc)` — infrastructure: steps 1–5 at the file's values and ranges.

## `econ/capital.py` — Stage 4

- `first_year_statements(capex_it, capex_fac, life_it, life_fac) -> {capex, depreciation, dep_it, dep_fac, carried}` — step 24.
- `life_effect(revenue, cash_costs, capex_it, dep_fac, lives) -> [row]` — step 25:
  $\text{EBITDA} - K_{\text{IT}}/L - D_{\text{fac}}$.
- `cohort_effect(K, short, long)` — step 25's $\Delta D = K(1/L_s - 1/L_l)$.
- `debt_service_per_hour(debt, rate, term_years, n_gpus) -> {crf, annual, per_hour}` — step 26.
  It reuses `hour.capital_recovery_factor`: a loan's payment is the same annuity.
- `coverage(rent, cash_running_cost, service_per_hour)` — step 26.
- `round_trip(vendor_share, k_it, rent, term_years) -> {vendor_per_gpu, collected_per_gpu, share}` — step 27.
- `chapter_part4b(doc)` — infrastructure: steps 24–27 for Campus C.
  - *Decision:* capex is computed exactly, as $13M × 129.6 MW = $1.6848B, not from the rounded
    $1.685B. That is why the chapter reads $820.3M, $120.3M, $452.6M and $1.5965. Those figures
    were corrected when this build was written.

## `econ/margins.py` — Stage 4

- `run_rate(c28, s_month, peak_uplift, marketplace_share, marketplace_fee)` — step 28. It
  returns methods A and B, the peak week, and A net of the channel.
  - It uses 365.25 / 12 days per month, which the chapter rounds to 30.44.
- `gross_margins(revenue, cost_of_revenue, free_tier, channel_fees, all_compute)` — step 29.
- `subscriber_margin(tasks_per_month, tau, usd_per_million, price)` — step 30.
- `revenue_requirement(capex, ai_share, it_share, r, life_it, life_fac, rho, owner_margin, lab_compute_share, life_base=5)` — step 32.
  - *Decision:* running costs are ρ times the capital charge at the base life, and held fixed.
    Electricity and upkeep do not change with the depreciation assumption.
  - The chapter's formula said $(1+\rho)$ times the charge at every life. That disagreed with
    its own table, which held the running costs fixed. The formula was corrected when this build
    was written.
- `cahn_rule(vendor_dc_revenue_year)` — step 32: $2 \times 2 \times$ revenue.
- `agent_task_cost(c0, g, n, o, p_in, p_cache, p_out, cached=True)` — step 37:
  $I(n) = n c_0 + g\,n(n-1)/2$. Fresh tokens are $c_0 + (n-1)g$ and the rest are cached.
  - *Decision:* `cached=False` prices every input token as fresh. That gives the chapter's
    "seven times too high" comparison from the same function.
- `flat_plan_margin(price, segments, chat_cost, session_cost)` — step 38. It returns the
  per-segment margins, the mean, and the heaviest segment's share of cost.
- `metered_margin(markup)`, `capped_revenue(plan, allowance, cost, markup)` — step 39.
- `chapter_parts5to7(doc, serving, all_compute, c_per_million, tau_mix, it_share, rho)` —
  infrastructure. It takes the upstream results as arguments rather than importing
  `demand.py`, so the dependency points one way.
- `main` — the chapter's Parts 5–7. `--c0 --g --n --o --price-factor` price any trajectory
  instead.

## `econ/run_all.py` — Stage 5

- `_derived(doc)` — infrastructure: the intermediates shared by every part.
- `chapter_numbers(doc) -> [(step, quantity, value, unit)]` — 69 numbers from 29 steps, one row
  per printed figure. `tests/test_econ_golden.py` holds the chapter's printed values.
- `trace(doc)` — the traced pass below.
- `main` — writes `chapter_numbers.csv` and the four Stage 2 tables. `--trace` prints the pass.

---

## The traced pass: one GPU-hour, file by file

`python econ/run_all.py --trace`, executed in-container:

```text
             inputs.py        load_inputs -> 89 entries; rack_price 3,500,000 (declared, range 3,100,000-3,900,000, checked 2026-11-13)
             hour.py          hour_inputs -> rack 3,500,000, 72 GPUs, 1.8 kW, facility 13,000/kW, lives 5/14, r 0.08, 0.0871 $/kWh, PUE 1.15, other 300/kW-yr, idle 0.3, u 0.8
    step 12  hour.py          it_capital_per_gpu(3,500,000, 72) = 48,611.11
    step 13  hour.py          facility_capital_per_gpu(13,000, 1.8) = 23,400.00
    step 16  hour.py          capital_recovery_factor -> 0.25046 (IT), 0.12130 (facility); financed_capital_per_hour -> 1.3898 + 0.3240 = 1.7138 per calendar hour
steps 17-19  hour.py          power_cost_per_hour 0.15678; energy_cost_per_hour 0.18030; other_opex_per_hour 0.06164
    step 20  hour.py          cost_per_sold_hour = (1.7138 + 0.0616) / 0.8 + 0.1803 + 0.3 x 0.1803 x 0.2 / 0.8 = 2.4132
    step 21  sensitivity.py   tornado -> IT useful life (years) swings 1.3593, utilisation 1.1234
    step 22  market.py        under Lab K's contract (u = 1): margin(3.00) -> cost 1.9558, margin 1.0442 (34.8%); implied_life -> 2.62 years
    step 23  tokens.py        per_million(3.00, 0.6, 1200) -> bench/cost.py::dollars_per_million = 1.1574 per million
  steps 4-5  demand.py        serving_cost 8.48e+15 tokens x 1.1574 / 1e6 = $9,814.8M; decompose -> serving 50.0% of $19,614.8M
    step 29  margins.py       gross_margins(Lab K) -> reported 80.4%, serving 65.9%, all compute 51.0%
    step 32  margins.py       revenue_requirement (this hour's IT share and rho, 5-year life) -> end customers $347.4B a year
steps 37-38  margins.py       agent_task_cost -> $1.631; flat_plan_margin(Year B) -> -29.8%
```

How to read it:
- **The same hour appears three times.**
  - At u = 0.8 it is the owner's cost of an hour sold at the industry's utilisation: $2.4132.
  - At u = 1 it is the owner's cost under Lab K's contract: $1.9558, so the $3.00 rent leaves
    $1.04.
  - The $3.00 itself, divided by Lab K's own serving utilisation and throughput, is the $1.1574
    per million tokens that prices all of Lab K's serving.
- **Two of the hour's ratios carry on.** The IT share of capital (0.675) and the running-to-capital
  ratio ρ (0.141) are the inputs to step 32's revenue requirement. The cost of one hour becomes
  what the industry's 2026 spending must earn.
- **The token buyer is downstream of all of it.** Startup Q pays list prices, which are a lab's
  own cost per million plus its margin. Q's margin turns negative when its users' tokens per task
  grow faster than those prices fall.

---

## Code coverage (gate 5)

Every function in `econ/` against the chapter step that explains its mechanism. The repository
also holds M2–M5's code, which their own walkthroughs cover.

| file | function | chapter step, or status |
|---|---|---|
| `inputs.py` | `load_inputs`, `value`, `stale_entries`, `InputError`, constants | infrastructure, taught nowhere (the dating rule is the chapter's Flags: *Dated input*) |
| `explore_inputs.py` | `consistency_checks`, `main` | Stage 0 exploration; infrastructure |
| `hour.py` | `campus_power` | 6 |
| | `coolant_flow` | 7 |
| | `time_to_power` | 9 |
| | `HourInputs`, `hour_inputs`, `_lines`, `report`, `main` | infrastructure |
| | `it_capital_per_gpu` | 12 |
| | `facility_capital_per_gpu` | 13 |
| | `straight_line` | 14 |
| | `life_sweep` | 15 |
| | `capital_recovery_factor`, `financed_capital_per_hour` | 16 |
| | `power_cost_per_hour` | 17 |
| | `energy_cost_per_hour` | 18 |
| | `other_opex_per_hour` | 19 |
| | `cost_per_sold_hour` | 20 |
| | `breakdown`, `per_mw_year` | 21 |
| `sensitivity.py` | `tornado`, `TORNADO_INPUTS` | 21 |
| | `utilisation_sweep` | 20 |
| | `rate_sweep` | 16 |
| | `write_csv`, `_fmt`, `main` | infrastructure |
| `market.py` | `margin`, `implied_life`, `rent_or_own` | 22 |
| | `main` | infrastructure |
| `tokens.py` | `per_million` | 23 (M5 step 36) |
| | `main` | infrastructure |
| `demand.py` | `pretrain_cost` | 1 |
| | `rl_cost` | 2 |
| | `experimentation_residual` | 3 |
| | `tokens_per_task`, `serving_cost` | 4 |
| | `decompose` | 5 |
| | `chapter_part1`, `main` | infrastructure |
| `capital.py` | `first_year_statements` | 24 |
| | `life_effect`, `cohort_effect` | 25 |
| | `debt_service_per_hour`, `coverage` | 26 |
| | `round_trip` | 27 |
| | `chapter_part4b`, `main` | infrastructure |
| `margins.py` | `run_rate` | 28 |
| | `gross_margins` | 29 |
| | `subscriber_margin` | 30 |
| | `revenue_requirement`, `cahn_rule` | 32 |
| | `agent_task_cost` | 37 |
| | `flat_plan_margin` | 38 |
| | `metered_margin`, `capped_revenue` | 39 |
| | `chapter_parts5to7`, `main` | infrastructure |
| `run_all.py` | `chapter_numbers`, `trace`, `_derived`, `main` | infrastructure: assembles the steps above |
| `smoke.sh` | — | infrastructure |

**Chapter steps with no code, and why.**
- **8** (coupling) and **11** (why a lab rents) are arguments without a computation of their
  own. Step 11's numbers are computed in step 22 by `rent_or_own`.
- **31** is a layered table of disclosed figures. They live in `inputs.json`.
- **10** and **33–36** are prose sections.

Every function named in a chapter step's "In the repo" line exists. Every non-infrastructure
function is named in one.

**Executed:** all six stages and the 25 tests, in-container, on 14 November 2026
(`bash econ/smoke.sh`, 1.04 s). The outputs are pasted in `econ/README.md` stage by stage.
