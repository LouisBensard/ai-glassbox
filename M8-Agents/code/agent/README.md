# M8 lab — Agents

**What the lab does.** Builds chapter M8's agent: a tool loop and a Model Context Protocol
(MCP) client, with no agent framework. You look at the invented company's workspace and
record store (Stage 0), check the three tools and the answer checker (1), and talk to the
tool server over MCP (2). Then you put a model behind one interface (3), run the loop (4),
and connect the hosted model (5). Stage 6 runs repeated trials and writes the reliability
report: pass@1, pass^k, honest intervals, and a class for every failed trial. Stage 7 puts
the course's own model behind the same interface; that is exercise 4.

**Where it runs.** Everything runs on the Mac. The curriculum's compute line is
"negligible locally". The only cost is the hosted model in Stages 5 and 6:
- **Sonnet 5.5.** One run of T1 is about $0.013 in visible tokens (chapter step 15).
  Stage 6's 10 tasks × 5 trials is roughly $0.3–1.5 `[ESTIMATE]`. The range is wide because
  thinking tokens are billed as output, and caching cuts input cost by up to two-thirds.
- **Haiku 5.5.** About twenty times cheaper per token. Iterate on it first.

No rental is needed.

**What was executed here, and what was not.** The container that built this lab is a 2-core
CPU with no GPU, Python 3.13.18 and torch 2.15.0 (CPU). It had no API key and no route to
the model provider.
- **Executed:** every stage's commands and tests, on the scripted model, the fake Messages
  API, and the smoke model (`./run_smoke.sh m8`, 14 November 2026, 48 s). The output blocks
  below are excerpts of that run's log: lines are left out, never edited.
- **Not executed:** the hosted-model runs (Stage 5's real call, Stage 6 on Sonnet 5.5), and
  Stage 7 on a real checkpoint. Bring their output back.
- **Container copies.** Stage 7's code was executed against verbatim copies of the four
  inherited modules it imports: `model.py`, `tokeniser.py`, `posttrain/common.py` and
  `serve/constrain.py`.

**New, modified, unchanged.**
- **New:**
  - `agent/`: 14 Python files plus this README and `agent/WALKTHROUGH.md`
  - `tests/test_agent_*.py` (10 files, 99 tests)
  - `.env.example`
- **Modified:** `run_smoke.sh` (M8 section, `m8` switch), and `.gitignore`. If you already
  have a `.gitignore`, append the delivered file's six lines rather than replacing yours.
- **Unchanged:** every inherited source file. M8 adds no package. `agent/minigpt_model.py`
  imports M3's `model.py` and `tokeniser.py`, M4's `posttrain/common.py` and M5's
  `serve/constrain.py`, and changes none of them.

**The root README.** Add one row to its module table:

```text
| M8 — Agents | `M8-agents.md` | [M8 lab](agent/README.md) | **current: start at M8 Stage 0** |
```

**Chapter numbers versus your numbers.** The chapter's token counts are visible tokens at
ρ = 3.1 characters per token `[ESTIMATE]`. The scripted model estimates its usage the same
way, so its numbers are close to the chapter's but not equal. The replayed T1
(`agent.scripted.t1_turns`) reproduces the chapter exactly: 5,474 input tokens, 228 output,
$0.0132. The hosted model's counts are measurements and replace both.

| Stage | Purpose | Gate |
|---|---|---|
| 0 | the workspace and the record store, explored | fingerprint `21998c728b4e`; `tests/test_agent_seed.py` (6) |
| 1 | the three tools, the ten tasks, the checker | `tests/test_agent_tools.py`, `test_agent_tasks.py` (26) |
| 2 | MCP over stdio, modern and legacy | `tests/test_agent_mcp.py` (12) |
| 3 | one model interface; the scripted model | `tests/test_agent_models.py` (8) |
| 4 | the loop, its limits, compaction | T1 `check: PASS`; `tests/test_agent_loop.py` (12) |
| 5 | the hosted model | `tests/test_agent_anthropic.py` (10); on the Mac, T1 passes on Haiku 5.5 |
| 6 | repeated trials and the reliability report | visible 50/50, silent 35/50; `tests/test_agent_trials.py`, `test_agent_size.py` (10) |
| 7 | the course's model behind the interface | `tests/test_agent_minigpt.py` (15) |

---

## Setup (once)

```bash
cp .env.example .env              # then put your key in .env; git ignores it
python -c "from agent.env import get_api_key, model_setting; print('key set:', get_api_key() is not None, '| model:', model_setting(None))"
```

The key is read from the environment, or else from `.env`; the environment wins. With no key,
every command that names a hosted model says so in one line and runs the scripted model
instead. The default model is `claude-sonnet-5-5`. To change it, use `--model` on any
command, or `AGENT_MODEL` in `.env`: `claude-haiku-5-5` is the cheap one to iterate on.
`ANTHROPIC_BASE_URL` overrides the endpoint; the tests use it to point at a fake server.

All commands run from the repository root.

---

## M8 Stage 0 — Data: the workspace and the record store

**Purpose.** Build Halden Supply's 24 text files and its record store (40 customers, 320
orders), then look at them before any model does.

**Files.** `agent/seed.py`, `agent/explore_data.py`, `tests/test_agent_seed.py`. Chapter
steps 1, 9, 14, 19, 26 (the running example's facts, and the sizes step 26 prices).

**Data.** Generated by the repo, deterministic, nothing to fetch (curriculum: "a structured
record store seeded by a script in the repo"). The files are written text. The orders are
drawn with `random.Random` from seed 153. That is the first seed from 8 upward that meets
the constraints the tasks rely on, such as C-104 having exactly its five orders and every
open order fitting in one 50-row query. Amounts are stored as text, so no floating-point value ever
enters the store.

```bash
python -m agent.seed --out agent_data
python -m agent.explore_data --data agent_data
python -m pytest tests/test_agent_seed.py -q
```

**Executed in-container** (excerpt):

```text
wrote 24 files and store.sqlite (40 customers, 320 orders) to agent_data/
order seed used: 153
fingerprint: 21998c728b4e
== workspace files ==
24 text files, 14,890 characters, 14,918 bytes in UTF-8
== every line containing "lisbon", any case ==
  notes/2026-10-14-lisbon-visit.md:3: Met Orla Foods (customer C-104) in Lisbon on the Q4 plan; they asked us to hold their open orders until the depot move.
  policies/travel.md:7: Lisbon: per diem €95; book hotels through the travel desk.
== characters outside ASCII ==
  '€' x14
== orders ==
320 rows; fields: order_id, customer_id, status, amount, currency, placed_on
  by status:  cancelled 34, open 46, shipped 240
  amount:     min 61.54, median 1134.91, max 5990.50, total 549930.91  (stored as TEXT: '173.25')
== customer C-104 (task T1) ==
  O-1877  shipped    2040.00  2026-06-11
  O-2050  shipped     615.40  2026-07-29
  O-2291  open       1250.00  2026-09-02
  O-2318  open        980.50  2026-09-19
  O-2402  open       4312.25  2026-10-08
  open total 6542.75; all five 9198.15
== what an agent can afford to read ==
  files 14,890 + customers as JSON 3,725 + orders as JSON 43,285 = 61,900 characters, about 19,968 tokens at rho = 3.1
  query_records returns at most 50 rows: all 46 open orders fit in one query; the 240 shipped orders do not
6 passed
```

**What to notice.**
- **Two lines mention Lisbon.** One names the customer; the other is the travel policy.
  The second is the distractor step 9 points at.
- **C-104 has shipped orders as well as open ones.** The status filter matters: 6,542.75
  against 9,198.15 is the difference between a right answer and step 31's wrong-evidence
  failure.
- **The `€` sign appears 14 times.** It is the only character outside ASCII. The checker
  strips it, and the model's tokeniser pays for it.
- **The whole workspace is about 20,000 tokens.** That is step 26's preload, priced: one
  call of about 20,800 tokens against T1's 5,474 over five.

**Gate.** `fingerprint: 21998c728b4e`: a hash of every file and every row, the same on any
machine. `tests/test_agent_seed.py`: `6 passed`.

---

## M8 Stage 1 — The tools, the tasks and the checker

**Purpose.** The three tools as plain functions, before any protocol, and the ten tasks with
the checker that grades them against the store.

**Files.** `agent/tools.py` (`search_files`, `query_records`, `calculate`, `ToolError`,
`tool_specs`, `validate_input`), `agent/tasks.py` (`TASKS`, `check`, `parse_answer`, the
truth functions), `tests/test_agent_tools.py`, `tests/test_agent_tasks.py`. Chapter steps
2 (the declarations), 7 (validation), 14 (the tools), 18 (the error that names the fields),
19 (the checker).

```bash
python -m pytest tests/test_agent_tools.py tests/test_agent_tasks.py -q
python -c "from agent.tools import search_files; print(search_files('agent_data', 'Lisbon'))"
python -c "from agent.tools import query_records as q; print(q('agent_data/store.sqlite', 'orders', {'customer': 'C-104'}, None))"
```

The last command raises the `ToolError` that turn 2 of T1 gets back. Its message is 114
characters and names the six fields.

**Executed in-container:** `26 passed`.

**What the tests check.**
- **The declarations.** They are 369, 542 and 346 characters compact, as step 2 counts them.
- **The search.**
  - It returns the two Lisbon lines in path order.
  - It returns at most 10 hits, with a note line when there are more.
  - It refuses files outside the root and an empty query.
- **The query.**
  - An unknown field raises the error that names the valid ones.
  - Turn 3's three rows come back.
  - Silent mode matches nothing.
  - Values are parameters, not SQL, so `x' OR '1'='1` matches nothing.
  - At most 50 rows come back, with a note.
  - Unknown tables and fields are refused.
- **The calculator.**
  - It is exact decimal: `0.1 + 0.2` is `0.3`.
  - Six non-arithmetic inputs are refused, `__import__('os').getcwd()` and `2 ** 10` among
    them, and nothing is run as code.
  - Division by zero is a tool error.
- **The validator's messages.** For example, `missing required property 'query';
  unexpected property 'q'`.
- **The tasks.**
  - There are ten, in three levels.
  - All ten truths are recomputed from the store: 6542.75, 85, Madrid, 12, 198.04,
    1540.52, Castellane Hotels, 7415.33, 5538.29 and C-107.
  - T1's check passes `ANSWER: 6542.75` and fails the near misses 6542.7 and 8582.75, and
    prose with no `ANSWER:` line.
  - The last `ANSWER:` line wins.
  - Currency signs and thousands separators are stripped.
  - Text answers ignore case and a final full stop.

**Gate.** `26 passed`.

---

## M8 Stage 2 — MCP over stdio

**Purpose.** The same three tools behind a tool server, reached through the protocol:
discovery, the call, both kinds of error, and the fallback to an older server.

**Files.** `agent/mcp_server.py` (`handle`, `serve`), `agent/mcp_client.py` (`MCPClient`:
`connect`, `_meta`, `list_tools`, `call_tool`; `to_api_tool`, `to_tool_result`),
`tests/test_agent_mcp.py`. Chapter steps 10–14.

```bash
python -m agent.loop --task T2 --model scripted --wire
python -m agent.loop --task T2 --model scripted --legacy --wire
python -m pytest tests/test_agent_mcp.py -q
```

`--wire` prints every message the client sent to the server. `--legacy` starts the server
as a `2025-11-25` server.

**Executed in-container** (excerpt; lines cut at 150 characters):

```text
mcp -> {"jsonrpc": "2.0", "id": 1, "method": "server/discover", "params": {"_meta": {"io.modelcontextprotocol/protocolVersion": "2026-07-28", "io.modelcontex
mcp -> {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {"_meta": {"io.modelcontextprotocol/protocolVersion": "2026-07-28", "io.modelcontextprot
mcp -> {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "search_files", "arguments": {"query": "Porto"}, "_meta": {"io.modelcontextprot
check: PASS  (answer '85', truth '85', correct)
mcp -> {"jsonrpc": "2.0", "id": 1, "method": "server/discover", "params": {"_meta": {"io.modelcontextprotocol/protocolVersion": "2026-07-28", "io.modelcontex
mcp -> {"jsonrpc": "2.0", "id": 2, "method": "initialize", "params": {"protocolVersion": "2025-11-25", "capabilities": {}, "clientInfo": {"name": "minigpt-ag
mcp -> {"jsonrpc": "2.0", "method": "notifications/initialized"}
mcp -> {"jsonrpc": "2.0", "id": 3, "method": "tools/list", "params": {}}
mcp -> {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "search_files", "arguments": {"query": "Porto"}}}
check: PASS  (answer '85', truth '85', correct)
12 passed
```

**What to notice.**
- **Modern requests carry `_meta` on every message.** That is the statelessness of step 12.
- **The legacy server answers `server/discover` with `-32601`.** The client then falls back
  to `initialize` and `notifications/initialized`. After that, requests carry no `_meta`:
  the session holds what the handshake agreed.
- **The tool list is identical either way.** So is the answer.

**Gate.** `12 passed`. The tests check:
- the probe is the chapter's line;
- T1 runs over the wire;
- the legacy fallback works, including against a server that never answers the probe;
- an unknown tool is a protocol error handed to the model as an error result;
- invalid arguments are a tool error (`isError`);
- the `--silent-errors` and `--describe-fields` flags work;
- `-32602` for a modern request without `_meta`, and `-32022` listing the supported
  versions;
- notifications get no reply, and a legacy server refuses calls before `initialize`;
- an invalid request is rejected.

The per-call timeout is tested in Stage 4.

---

## M8 Stage 3 — One model interface, and the scripted model

**Purpose.** `Model.complete(system, tools, messages) -> Turn`, and a model that runs the
loop with no network: a replay of step 15's five turns, or a small policy that solves all
ten tasks and can be told to get the field name wrong.

**Files.** `agent/models.py` (`Turn`, `Model`, `PRICES`), `agent/scripted.py`
(`ScriptedModel`, `t1_turns`), `agent/plans.py` (the policy's per-task plans),
`tests/test_agent_models.py`. Chapter steps 15, 20, 29.

```bash
python -m pytest tests/test_agent_models.py -q
```

**Executed in-container:** `8 passed`.

The tests check that:
- `t1_turns()` carries step 15's usage: 840, 966, 1,074, 1,268 and 1,326 = 5,474 input; 228
  output; $0.0132 at Sonnet 5.5's prices;
- the policy with `p_wrong=1` writes exactly step 15's five turns, block for block;
- every task passes with `p_wrong` 0 and 1;
- against a silent store, the wrong field gives `ANSWER: 0`;
- `p_wrong=0.3` makes about 30% of seeds guess wrong.

**Gate.** `8 passed`.

---

## M8 Stage 4 — The loop

**Purpose.** Step 15's routine with its limits: call, validate, run, append, repeat, stop;
the trace saved after every turn; compaction when a threshold is set.

**Files.** `agent/loop.py` (`run_task`, `validate_call`, `Budget`, `Trace`, `compact`,
`SYSTEM_PROMPT`), `tests/test_agent_loop.py`. Chapter steps 1, 7, 9, 15–19, 24, 26.

```bash
python -m agent.loop --task T1 --model scripted --p-wrong 1 --trace traces/t1.json
python -m pytest tests/test_agent_loop.py -q
```

**Executed in-container:**

```text
turn        1  in    853  out    52  I'll look for the Lisbon note first.
              -> search_files {"query": "Lisbon"}
turn        2  in   1025  out    75  The note names Orla Foods, C-104. Now its open orders.
              -> query_records {"table": "orders", "where": {"customer": "C-104", "status": "open"}} ERROR
                 unknown field 'customer' in table 'orders'; fields are: order_id, customer_id, status, amount, curre
turn        3  in   1185  out    70  The field is customer_id; retrying.
              -> query_records {"table": "orders", "where": {"customer_id": "C-104", "status": "open"}}
turn        4  in   1449  out    58  Three open orders; adding them.
              -> calculate {"expression": "1250.00 + 980.50 + 4312.25"}
                 6542.75
turn        5  in   1553  out    35  Orla Foods (C-104) has three open orders totalling €6,542.75. | ANSWER: 6542.75
stop reason: answered
input tokens 6,065, output tokens 290, cost $0.0150 (estimated: the scripted model costs nothing)
check: PASS  (answer '6542.75', truth '6542.75', correct)
12 passed
```

(The scripted model's counts are its own estimate. They include the declarations' full
JSON, so they run about 10% above the chapter's 840, 966, …; the replay test reproduces the
chapter exactly.)

**What to notice.**
- **Five calls for four tool calls.** Turn 2's error is an observation, not a stop, and turn
  3 is a copy of the field the error named (step 18).
- **Each call reads everything before it.** The input grows every turn, by the turn plus its
  result (step 15's Δ).
- **`traces/t1.json`** holds every block, call, result, timing and token count. It is
  written after every turn, so a crashed run leaves its record (step 26's checkpoint).

**Gate.** `check: PASS`, and `12 passed`. The tests check:
- the replayed T1: 5,474 / 228 / $0.0132, and the checker passes;
- validation's error text for `{"q": "Lisbon"}`;
- the repeated-call stop at turn 4 after 4,062 tokens, and the same loop run to the turn
  limit at 17,406;
- the token, cost and time budgets;
- the `cut off` and `model error` stops;
- compaction before call 4 starting a new conversation from the task and the summary;
- the 10-second per-tool timeout;
- the legacy server.

---

## M8 Stage 5 — The hosted model

**Purpose.** The same loop on Sonnet 5.5 or Haiku 5.5 over the Messages API: thinking blocks
echoed unchanged, strict tool inputs where the schema allows them, automatic prompt
caching, retries, and the provider's own count of the first context.

**Files.** `agent/models.py` (`AnthropicModel`: `body`, `complete`, `count_tokens`, `_post`;
`APIError`, `_closed`), `agent/env.py` (`load_dotenv`, `get_api_key`, `model_setting`,
`make_model`), `.env.example`, `tests/test_agent_anthropic.py`. Chapter steps 3, 6, 8, 9, 22.

**Target: the Mac, with a key.** Cost: a few cents.

```bash
python -m pytest tests/test_agent_anthropic.py -q
python -m agent.loop --task T1 --model claude-haiku-5-5 --count-tokens --trace traces/t1_haiku.json
python -m agent.loop --task T1 --model claude-sonnet-5-5 --count-tokens --trace traces/t1_sonnet.json
```

**Executed in-container** (no key; the fallback, then the fake API):

```text
ANTHROPIC_API_KEY is not set (environment or .env), so claude-haiku-5-5 cannot be called; using the scripted model instead.
check: PASS  (answer '85', truth '85', correct)
10 passed
```

**What "worked" looks like on the Mac.** Not executed here.
- **The counted first context.** The line `first context, counted by the provider: N input
  tokens` gives step 3's c₀ measured. The chapter estimates ~840: 286 for the documented
  tool-use preamble plus ~554 of the chapter's own estimates. Write N down.
- **Cache reads from turn 2 on.** Turn 1 shows its input. Later turns show
  `(cache read …)`: automatic caching re-reading the previous turn's prefix at 0.05× the
  price (step 22).
- **Output above the visible text.** Thinking tokens are billed as output, so output exceeds
  the visible ~40 per turn (step 8).
- **The model's own path.** Sonnet 5.5 finds its own route through T1, in four to six
  calls. Whether it guesses the field name wrong is its business. The check must pass.

**What "merely ran" looks like.**
- **HTTP 400 on turn 2.** The thinking block was altered: `complete` must return the
  response's content unchanged (step 9).
- **No cache reads at all.** The prefix changed between calls, for example a timestamp in
  the system prompt.

**Gate.** `10 passed`, and on the Mac, `check: PASS` on T1 for the model you ran. The tests
check:
- the request body field by field and header by header;
- thinking blocks echoed byte for byte on the next request;
- `strict` set only on closed schemas;
- `retry-after` honoured, and 400 not retried;
- the cost of cache reads and writes;
- the fallback message, and a placeholder key counted as no key;
- `count_tokens` posting the request body without `max_tokens` to
  `/v1/messages/count_tokens`.

---

## M8 Stage 6 — Repeated trials and the reliability report

**Purpose.** Each task five times from a fresh context against a fresh server. Report
pass@1, pass^k, pass@k, Wilson intervals with and without the design-effect correction,
and a class for every failed trial. First on the scripted model, where the answer is known,
then on Sonnet 5.5.

**Files.** `agent/trials.py` (`pass_hat_k`, `pass_at_k`, `wilson`, `design_effect`,
`classify`, `run_one`, `summarise`, `render`), `tests/test_agent_trials.py`,
`tests/test_agent_size.py`. Chapter steps 28–31, 32 (the threshold).

**6a. Step 29's experiment, scripted** (seconds):

```bash
python -m agent.trials --model scripted --tasks T1 --trials 50 --p-wrong 0.3 --out runs/visible
python -m agent.trials --model scripted --tasks T1 --trials 50 --p-wrong 0.3 --silent-errors --out runs/silent
```

**Executed in-container:**

```text
| T1 | medium | 50/50 | 4.3 | 5,019 | — |
**pass@1** = 50/50 = 1.000; Wilson 95% [0.929, 1.000] treating trials as independent; design effect 1.00, N_eff 50.0, Wilson 95% [0.929, 1.000]

| T1 | medium | 35/50 | 3.7 | 4,106 | wrong evidence (#1), wrong evidence (#3), wrong evidence (#4), ...
**pass@1** = 35/50 = 0.700; Wilson 95% [0.562, 0.809] treating trials as independent; design effect 1.00, N_eff 50.0, Wilson 95% [0.562, 0.809]
| wrong evidence | 15 | T1 |
```

The two runs differ in one switch of the server. With visible errors, σ = 0.7 + 0.3 × 1 × 1 =
1.0. With silent errors, σ = 0.7. Step 29 predicted a 30-point gap; it measured exactly 30.
Every silent failure answered `ANSWER: 0` from an empty result, and the classifier calls it
wrong evidence (step 31's rule 7), not a guess.

**6b. The full report, scripted, silent errors** (seconds):

```bash
python -m agent.trials --model scripted --trials 5 --p-wrong 0.3 --silent-errors --out runs/smoke
python -m pytest tests/test_agent_trials.py tests/test_agent_size.py -q -s
```

```text
| T1 | medium | 2/5 | 3.4 | 3,641 | wrong evidence (#1), wrong evidence (#3), wrong evidence (#4) |
| T2 | easy | 5/5 | 2.0 | 1,874 | — |
| T3 | easy | 2/5 | 2.0 | 1,781 | no answer (#1), no answer (#3), no answer (#4) |
| T10 | hard | 2/5 | 9.4 | 14,741 | wrong evidence (#1), wrong evidence (#3), wrong evidence (#4) |
**pass@1** = 32/50 = 0.640; Wilson 95% [0.501, 0.759] treating trials as independent; design effect 2.08, N_eff 24.0, Wilson 95% [0.441, 0.800]
| k | pass@k | pass^k | (pass@1)^k if trials were independent |
| 1 | 0.640 | 0.640 | 0.640 |
| 5 | 1.000 | 0.400 | 0.107 |
Tasks passed on all 5 trials: 4/10; Wilson 95% [0.168, 0.687] with tasks as the units.
| no answer | 3 | T3 |
| wrong evidence | 15 | T1, T6, T7, T8, T10 |
Harness health threshold pass@1 >= 0.9: BELOW — read the failed traces before blaming the model.
  196  agent/loop.py
  130  agent/mcp_client.py
   93  agent/models.py
   39  agent/env.py
  458  harness total (limit 500)
10 passed
```

**What to notice in the scripted report.**
- **Failures are per seed, not per task.** Trials #1, #3 and #4 drew the wrong field. Every
  task with a `customer_id` query failed on exactly those trials. Four tasks never query by
  customer and never fail. That spread across tasks is the design effect: 2.08, so the fifty
  trials carry the information of 24.
- **pass^5 is 0.400, not 0.107.** Trials of one task are correlated, as step 30 says.
- **Two failure classes from one cause.** T3's failures are `no answer`: its plan gives up
  with `ANSWER: unknown` on an empty result. The others' are `wrong evidence`: an answer
  computed from the empty result.

**6c. Sonnet 5.5** (the module's measurement; on the Mac, a few minutes and well under a
dollar `[ESTIMATE]`):

```bash
python -m agent.trials --model claude-haiku-5-5 --trials 5 --out runs/haiku                  # cheap first
python -m agent.trials --model claude-sonnet-5-5 --trials 5 --out runs/sonnet
python -m agent.trials --model claude-sonnet-5-5 --trials 5 --describe-fields --out runs/sonnet-fields   # step 21's harness change
```

Each run writes `runs/<name>/report.md`, `report.json` and one trace per trial in
`runs/<name>/traces/`.

**What to stare at.**
- **pass@1 against 0.9.** Below it on this favourable family, read the failed traces before
  blaming the model (step 32).
- **pass^5 against (pass@1)^5.** The gap is the correlation between trials.
- **Every failed trial's class.** Then open its trace, and name the cause in step 31's cause
  table.
- **Cache reads in the tokens line.** They are step 22's caching, measured.
- **`--describe-fields`** against the plain run: fewer calls, and the field-name failures
  gone (step 21).

**Gate.**
- `tests/test_agent_trials.py`: `8 passed`. The tests check that:
  - step 30's illustrative counts reproduce pass@1 0.76, pass^2 0.66, pass^5 0.50, pass@2
    0.86, pass@5 0.90, deff 3.12, N_eff 16.0, and all six Wilson intervals;
  - the classifier's rules apply in order;
  - step 31's 9198.15 trial, replayed through the real loop and server, is wrong evidence;
  - a zero from an empty result is grounded;
  - `ANSWER: unknown` is no answer.
- `tests/test_agent_size.py`: `2 passed`. The harness is under 500 lines of code and imports
  only the standard library.

---

## M8 Stage 7 — The course's model behind the interface (exercise 4)

**Purpose.** Run M4's checkpoint in the loop, mask off and mask on, and record where it
fails.
- **Mask on:** decoded under an automaton compiled from the tools' schemas, by M5's
  `TokenIndex`.
- **The failure kinds:** no call, a malformed call, a call that fails validation, a call
  the tool rejects, no recovery after an error.

**Files.** `agent/minigpt_model.py` (`render`, `sketch`, `CallDFA`, `parse_call`,
`classify_output`, `generate`, `MiniGPTModel`, `smoke_model`), M5's
`serve/constrain.py::TokenIndex`, `apply_mask`, `tests/test_agent_minigpt.py`. Chapter
steps 3–7, 20.

**Target: the Mac** (MPS). Inference only: about a second per decoded turn `[ESTIMATE]`.

```bash
python -m agent.minigpt_model --ckpt posttrain/ckpt_grpo.pt --tokeniser data_fw/tokeniser.json --tasks T1,T2,T3 --mask both
python -m agent.minigpt_model --ckpt posttrain/ckpt_grpo.pt --tokeniser data_fw/tokeniser.json --tasks T1,T2,T3 --mask both --force-call
# which M4 stage each failure belongs to: the same with the base and the SFT checkpoints
python -m agent.minigpt_model --ckpt runs_fw/ckpt_s110m.pt --tokeniser data_fw/tokeniser.json --tasks T1 --mask both --force-call
python -m agent.minigpt_model --ckpt posttrain/ckpt_sft.pt --tokeniser data_fw/tokeniser.json --tasks T1 --mask both --force-call
python -m pytest tests/test_agent_minigpt.py -q
```

The two modes:
- **Without `--force-call`.** The model must choose to write ` CALL`. The mask switches on
  only once it has.
- **With `--force-call`.** The prompt ends in ` CALL`, so every turn is a call. This shows
  which tool and arguments the model picks when made to call.

The prompt is step 3's layout. When it outgrows the 512-token context, the oldest tokens are
dropped first, starting with the `Tools:` block; the report prints how many.

**Executed in-container** (`--smoke`: random weights, a 512-entry tokeniser trained on the
workspace, context 512):

```text
mask: 180 states x 512 tokens, compiled in 98 ms
  allowed after ' CALL '                               5 of 512
  allowed after ' CALL search_files {"'                2 of 512
  allowed after ' CALL search_files {"query": "'     476 of 512
== T1, mask off, forced call: stop cut off, 1 turns, cut off
  turn 1: 285 tokens in (0 dropped), 64 out, malformed call, no end-of-text; mask removed 0.000 mean
          ' CALLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLL'
== T1, mask on, forced call: stop repeated call, 3 turns, looped
  turn 1: 285 tokens in (0 dropped), 24 out, call; mask removed 0.959 mean
          ' CALL search_files {"query": ""}'  -> error: query must be a non-empty string
  turn 2: 343 tokens in (0 dropped), 24 out, call; mask removed 0.959 mean
          ' CALL search_files {"query": ""}'  -> error: query must be a non-empty string
  turn 3: 401 tokens in (0 dropped), 24 out, call; mask removed 0.959 mean
          ' CALL search_files {"query": ""}'
| task | mask | stop | turns | calls | malformed | schema-invalid | tool errors | result |
| T1 | off | cut off | 1 | 0 | 1 | 0 | 0 | cut off |
| T1 | on | repeated call | 3 | 3 | 0 | 0 | 2 | looped |
15 passed
```

**What the smoke run shows** (random weights: the shape, not the measurement).
- **Mask off, the output never becomes a call.** It is ` CALL` followed by 64 repeated
  `L`s: a malformed call, cut off.
- **Mask on, every call is well formed and still wrong.** The mask removed 96% of the
  model's probability at each step.
  - The output is a schema-valid `search_files` with an empty query, which the tool rejects.
  - The model repeats it.
  - The repeated-call stop ends the run.

That is chapter step 6: the mask fixes the format and nothing else. Step 18's recovery needs
a model that reads the error, and the loop's guard is what stops one that does not.

**What to record on the Mac, for exercise 4.** For each checkpoint, mask off and on:
- how many outputs were calls, malformed calls, schema-invalid calls, and calls the tool
  rejected;
- whether any turn changed after an error.

Then state which M4 training stage each failure corresponds to. That mapping is the
exercise, and the drill asks it.

**Gate.** `tests/test_agent_minigpt.py`: `15 passed`. The tests check that:
- `render` gives step 3's block exactly;
- the automaton accepts the chapter's calls and rejects:
  - undeclared tools and properties;
  - values outside the enum;
  - keys out of declared order;
- after ` CALL ` only `s`, `q` and `c` can follow;
- 200 random walks through the compiled index end, whenever they reach end-of-text, in calls
  that the harness's own validation accepts;
- with the mask on, every finished call in a real loop run passes validation.

---

## M8 traced pass

`agent/WALKTHROUGH.md` ends with T1 followed through every file. It names the functions,
the messages with their ids, the character and token counts, and the check. To reproduce
it:

```bash
python -m agent.loop --task T1 --model scripted --p-wrong 1 --wire --trace traces/t1.json
python -m pytest tests/test_agent_loop.py -q -k t1     # the replay with the chapter's exact usage
```

## M8 success criterion

All three must hold:
1. **The repository's test suite passes in full:** `python -m pytest tests -q`. In-container,
   the 99 M8 tests passed (`tests/test_agent_*.py`). With M2–M5's 119, the total is 218.
2. **The harness is under 500 lines of code with no agent framework:**
   `tests/test_agent_size.py`. In-container it measured 458.
3. **On the Mac, a reliability report for Sonnet 5.5, 10 tasks × 5 trials,** with pass@1,
   pass^5 and every failed trial classified (`runs/sonnet/report.md`). The failure-class
   counts must sum to 50 minus the passes; the classifier guarantees it, so check it.
   - pass@1 ≥ 0.9 is the harness-health threshold `[ESTIMATE]`. Below it, the report is
     still the deliverable, and its traces say where to look.
   - The curriculum's artifact also asks for the injection result. That moved to M9 with the
     rest of the security material; M9's build adds it to this report.

Criteria 1 and 2 were met in-container. Criterion 3 has not been measured: bring
`runs/sonnet/report.md` back.

## M8 exercise hooks

| exercise | what to run | what to bring back |
|---|---|---|
| 1 (the naive bound against published results) | `runs/sonnet/report.md`'s mean calls per task beside its pass rates | the per-step accuracy p your pass@1 implies for each task under p^n, and whether recovery shows |
| 2 (bare loop, 50 trials, all-of-five) | Stage 6c | pass@1, pass^5, the failure table, one trace per failure class |
| 3 (injection) | moved to M9 | — |
| 4 (your M4 checkpoint behind the same interface) | Stage 7, mask off and on, base / SFT / GRPO | the summary table per checkpoint, and the M4 stage each failure belongs to |
