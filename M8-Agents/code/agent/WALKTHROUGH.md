# minigpt — walkthrough, M8 additions

This file extends the root `WALKTHROUGH.md`, which covers M2–M5. It is kept beside the code
it explains, and later modules extend it here. It says what each file and function does,
which step of chapter M8 explains its mechanism, and the design decision behind it.
`agent/README.md` says how to run things. "Step n" below is M8's chapter step.

## File → chapter step

| File | Purpose | M8 chapter steps |
|---|---|---|
| `agent/seed.py` | the invented company: 24 text files, a record store of 40 customers and 320 orders, deterministic | 1, 9, 14, 19 (the facts the running example uses) |
| `agent/explore_data.py` | Stage 0: the data, looked at before any model | 9, 26 |
| `agent/tools.py` | the three tools, their declarations, the validator | 2, 7, 14, 18, 21, 23 |
| `agent/tasks.py` | the ten tasks, their truths computed from the store, the checker | 19 |
| `agent/mcp_server.py` | the tool server: MCP over stdio, modern and legacy | 11–14 |
| `agent/mcp_client.py` | the MCP client and the translation to the model API | 10–13 |
| `agent/models.py` | the model interface; the hosted model over the Messages API | 3, 6, 8, 9, 20, 22 |
| `agent/scripted.py`, `agent/plans.py` | the scripted model: step 15's replay and a policy for the ten tasks | 15, 20, 29 (a test double) |
| `agent/loop.py` | the harness: the loop, validation, limits, the trace, compaction | 1, 7, 9, 15–19, 24, 26 |
| `agent/env.py` | the key and the model setting | 8 |
| `agent/trials.py` | repeated trials, the metrics, the classifier, the report | 28–32 |
| `agent/minigpt_model.py` | the course's model behind the interface, under a call mask | 3–7, 20 |
| `tests/test_agent_*.py` | the stage gates (99 tests) | see `tests/` below |

**Dependency order.** The order below is dependency order: each file uses only files above
it.
- `seed.py` stands alone; `tools.py` and `tasks.py` read what it writes.
- The server wraps `tools.py`, and the client talks to the server.
- `models.py` is the interface; `scripted.py` and `minigpt_model.py` implement it.
- `loop.py` uses the client, the interface and `tools.validate_input`, and nothing else.
- `trials.py` sits on top of the loop and the checker.

**The harness.** It is `loop.py`, `mcp_client.py`, `models.py` and `env.py`: 458 lines of
code, standard library only (`tests/test_agent_size.py`). Everything else is the world the
harness acts in (seed, tools, server), the auditor (tasks, trials), or a model put behind
the interface (scripted, minigpt).

---

## `agent/seed.py`

**Purpose.** The world T1 runs in, built the same way on every machine: the facts the
chapter quotes are planted, and everything else is drawn.

| function | inputs → outputs | step | decision |
|---|---|---|---|
| `FILES`, `CUSTOMERS`, `CANON_ORDERS`, `NAMED_ORDERS` | written-out data | 1, 9, 19 | The files are prose written for the tasks, padded to 14,890 characters so step 26's preload has a realistic size. The Lisbon note's line 3 holds the customer, and the travel policy's line 7 is the distractor. C-104's five orders are fixed (three open, two shipped), so the status filter decides T1. |
| `_shuffle(seq, rng)` | → shuffled copy | — | Fisher–Yates on `rng.random()` alone. `random.shuffle` and `randrange` have changed between Python versions; `random()` has not. That is why the fingerprint is the same everywhere. |
| `_amount(rng)` | → integer cents | — | Four price bands, integer arithmetic, and the decimal string written last: no float ever becomes an amount. |
| `_draw_orders(seed)` | → 320 order rows | — | 315 drawn orders around C-104's five, with the status counts fixed (46 open, 34 cancelled, 240 shipped). |
| `constraints_hold(orders)` | → names of failed constraints | 19 | What the ten tasks need from the data. C-104 has exactly its five orders. C-122 has at least two cancelled ones (T6). The three customers in the October review each have an open order (T8). At least two open October orders are from enterprise customers (T9). The Porto customers' shipped totals have a unique maximum (T10). The damaged order O-2207 was shipped (T5). All open orders fit in one 50-row query, while the 240 shipped ones do not. |
| `build_orders()` | → the first passing seed's orders | — | A search from seed 8 upward, so the constraints are checked rather than hoped for. Seed 153 is the first that passes. |
| `write_store(path, orders)` | → SQLite file | 14 | Amounts are TEXT, so `'1250.00'` comes back exactly. |
| `fingerprint(out)` | → 12 hex characters | — | SHA-256 over every file and every row: Stage 0's gate, `21998c728b4e`. |
| `seed(out)`, `main` | rebuild the folder | — | Infrastructure. |

## `agent/explore_data.py`

**Purpose.** Stage 0's report. `rows` and `main` are infrastructure, taught nowhere. They
print what step 9 (the distractor), step 19 (C-104's orders) and step 26 (the preload's
size) depend on.

## `agent/tools.py`

**Purpose.** The three offices of the analogy. Each check closes a door named in step 14.

| function | inputs → outputs | step | decision |
|---|---|---|---|
| `ToolError` | exception | 13, 18 | A tool execution error: the request was understood and is wrong. The server turns it into an `isError` result, never a protocol error, so the model can read it. |
| `search_files(root, query)` | → `"path:line: text"` lines | 14, 23 | Lines, not files, and at most 10, with a note line saying how many more matched. Both are context decisions (step 23). Every path is resolved with `realpath` and refused outside the root. Matching ignores case. Results are sorted by path and line, so the same query gives the same text, and the cached prefix (step 22) survives. |
| `query_records(db, table, where, fields, silent)` | → (JSON text, rows) | 14, 18, 29 | The table comes from an enum. Field names are checked against the real columns before any SQL is built, values are passed as parameters, and the connection is read-only. An unknown field raises the 114-character error naming the six fields: step 18's diagnosis. `silent=True` makes it match nothing instead, which is step 29's d = 0. `ORDER BY` the first column, and `LIMIT 51`, so a truncation can be said rather than hidden. |
| `_unknown_field` | → the error text | 18 | One wording for every unknown field. |
| `calculate(expression)` | → decimal string | 14 | `ast.parse` and a whitelist of number, +, −, ×, / and unary minus. Every literal is re-read as `Decimal` from its source text, so `0.1` is exact. Nothing is ever evaluated as Python. |
| `FIELDS_NOTE`, `tool_specs(describe_fields)`, `TOOL_SPECS` | → the three declarations, in the server's form | 2, 21 | The descriptions are exactly step 2's. `query_records` lists no fields; that is the defect that causes turn 2. `describe_fields=True` adds the 121-character field list, which is step 21's harness change. |
| `validate_input(schema, value, path)` | → list of problems | 7 | The subset of JSON Schema the declarations use: type, properties, required, additionalProperties, enum, items. Written out (about 30 lines) rather than imported, because the harness takes no dependency. |

## `agent/tasks.py`

**Purpose.** Step 19's auditor: the truth recomputed from the world, and an exact rule for
reading the answer.

| function | inputs → outputs | step | decision |
|---|---|---|---|
| `Task`, `TASKS`, `TASKS_BY_ID` | ten tasks: 3 easy, 4 medium, 3 hard | 19, 32 | Each has a prompt, a level, an answer kind (number or text), and a truth function. |
| `truth_t1` … `truth_t10`, `_db`, `_one`, `_sum`, `_read` | store → the right answer | 19 | Computed from the seeded store and files when the check runs, never typed in. A change to the data cannot leave a stale answer key. |
| `parse_answer(text)` | → the value after the last `ANSWER:` line | 19 | The last line, so a model that revises its answer is judged on its final one, and a memo listing several numbers cannot pass by containing the right one. |
| `parse_number(value)` | → Decimal or None | 19 | Strips a currency sign or code and thousands separators. |
| `NON_ANSWERS`, `check(task, final_text, data)` | → `Check(passed, value, truth, reason)` | 19, 31 | Numbers within 0.005. Text ignores case and a final full stop. `ANSWER: unknown` and its kin return `value=None`, so the classifier calls them "no answer", not a guess. The caller checks the stop reason: a run stopped by a limit has nothing to check. |

## `agent/mcp_server.py`

**Purpose.** The three tools behind MCP over stdio (steps 11–14), in two eras.

| function | inputs → outputs | step | decision |
|---|---|---|---|
| `ServerState` | root, store, flags, era state, declarations | 12 | `--legacy` makes it a `2025-11-25` server. `--silent-errors` and `--describe-fields` are the two experiment switches. |
| `handle(msg, state)` | one JSON-RPC message → one response, or None | 11–13 | The routing, in order: discover, initialize, tools/list, tools/call. Modern requests must carry `_meta` with a supported version (`-32602` if missing, `-32022` listing versions if not supported). A legacy server answers `server/discover` with `-32601` and refuses calls before `initialize`. Notifications get no reply. |
| `_run_tool` | a call → a result | 13 | A `ToolError` becomes `isError: true` with the error as text, and arguments are validated first. `query_records` returns its rows twice: as text for the model, and as `structuredContent` for programs. |
| `_result`, `_error`, `_text_result`, `_log` | | 11 | Infrastructure. Logs go to stderr only: one stray line on stdout breaks the client (step 11's most common bug). |
| `serve(state)`, `main` | stdin → stdout loop | 11 | One message per line. A line that does not parse gets a parse error with a null id. |

## `agent/mcp_client.py`

**Purpose.** The client half of steps 10–13, written from the protocol's messages, with no
SDK.

| function | inputs → outputs | step | decision |
|---|---|---|---|
| `server_command(root, *flags)` | → argv | 11 | The server is started by the client as a subprocess. |
| `MCPClient.__init__`, `connect` | → a connected client | 11, 12 | It probes with `server/discover`. A `DiscoverResult` means modern. `-32022` means retry with a version the server lists. Anything else, or no reply within the timeout, means the legacy fallback: `initialize`, then `notifications/initialized`. The era decides whether later requests carry `_meta`. |
| `_meta()` | → the three `io.modelcontextprotocol/…` keys | 12 | Every modern request carries the version, capabilities `{}` and clientInfo, because the server keeps no session. |
| `_send`, `_read` | one line out; one parsed line in | 11 | `_read` reads raw bytes with `os.read` and a selector, and splits on newlines itself. Python's buffered `readline` would block past the timeout. `sent` keeps every message (printed by `agent.loop --wire`). |
| `_request(method, params)` | → result, or `ProtocolError` | 11, 13 | Waits for the response with the same id, and skips anything else. A timeout is re-raised with the limit, not the time left. |
| `list_tools()` | → declarations | 12 | Follows `nextCursor` across pages. |
| `call_tool(name, args)` | → `{content, isError, structuredContent?}` | 13 | A JSON-RPC error raises `ProtocolError`, and a tool error returns normally with `isError`. The two kinds stay apart until the translation. |
| `close`, `__enter__`, `__exit__` | | — | Infrastructure. |
| `to_api_tool(spec)` | server declaration → model API declaration | 13 | `inputSchema` becomes `input_schema`, and nothing else changes. |
| `to_tool_result(id, result, error)` | → `tool_result` block | 9, 13 | The text items are joined, and `is_error` is set only when true. A protocol error or timeout becomes an error result the model can read (`"protocol error -32602: …"`), rather than ending the task. |

## `agent/models.py`

**Purpose.** Step 20's seat: one method, and the hosted model behind it.

| function | inputs → outputs | step | decision |
|---|---|---|---|
| `Turn` (`text`, `tool_uses`) | blocks, stop reason, usage | 20 | The Messages API's own block format is the harness's internal format for every model, so nothing is translated twice. |
| `Model` (`complete`, `cost`) | the interface | 20, 22 | `cost` prices cache writes at 1.25× and reads at the model's read rate: 0.05 on Sonnet 5.5 and Opus 5.5, 0.1 on Haiku 5.5. |
| `RHO`, `TOOL_PREAMBLE`, `PRICES`, `CACHE_WRITE` | constants | 2, 3, 22 | ρ = 3.1 `[ESTIMATE]`; the documented 286-token preamble; prices as of November 2026. |
| `AnthropicModel.body` | → step 8's request body | 6, 8, 22 | The fields in the chapter's order. `tool_choice` is auto with parallel calls disabled: forced tool choice and adaptive thinking are refused together on Sonnet 5.5. `strict` is set per tool, only where `_closed` says the schema forbids extra fields everywhere. `query_records`' open `where` map cannot be compiled, so it stays non-strict. `cache_control` is set at the top level, for automatic caching. |
| `AnthropicModel.complete` | → Turn | 8, 9 | The response's content is returned unchanged. Thinking blocks and their signatures must come back byte for byte on the next request. |
| `AnthropicModel.count_tokens` | → the provider's input count | 3 | The same body, without `max_tokens` and the cache marker, posted to `/v1/messages/count_tokens`: step 3's c₀, measured (`agent.loop --count-tokens`). |
| `AnthropicModel._post` | one POST with retries | 8 | `urllib` from the standard library. 429, 5xx and 529 are retried with backoff 1, 2, 4… seconds, honouring `retry-after`. Anything else raises `APIError` at once. |
| `_closed`, `APIError`, `RETRYABLE` | | 6, 8 | |

## `agent/scripted.py` and `agent/plans.py`

**Purpose.** A model for testing the harness for free, deterministically. Not part of the
harness.

| function | inputs → outputs | step | decision |
|---|---|---|---|
| `t1_turns()` | → step 15's five turns, with step 15's usage | 15 | The chapter's trajectory as data. A replay reproduces 5,474 / 228 / $0.0132 exactly, which is how the chapter's arithmetic is tested. |
| `ScriptedModel(turns)` | replay | 20 | Returns the turns in order and raises if asked for one more: a loop that over-calls fails loudly. |
| `ScriptedModel(p_wrong, seed)` — `_next_action` | the policy | 15, 18, 29 | The model keeps no state between calls, like a real one. Each call re-runs the task's plan from the start, feeding it the results so far, and returns the first action not yet taken. With probability `p_wrong`, drawn once per run from `random.Random(seed)`, the first customer query says `customer`. After an error that names the fields, it retries with `RETRY_TEXT`. An empty result is believed: that is step 29's silent case. |
| `_task_id`, `_results`, `_estimate`, `_tool_id` | | — | Infrastructure. `_estimate`'s usage is characters / 3.1 plus the preamble, labelled as an estimate wherever it is priced. |
| `plans.plan_t1` … `plan_t10`, `Call`, `Final`, `Result`, helpers | one generator per task | — | Infrastructure (test double). Each plan is written like the trajectory a competent agent would take, using only what the tools return. |

## `agent/loop.py`

**Purpose.** The runner's routine (step 15) and everything around it (steps 16–19, 24, 26).

| function | inputs → outputs | step | decision |
|---|---|---|---|
| `SYSTEM_PROMPT` | 290 characters | 1 | Says to use the tools, never guess, use the calculator, and end with `ANSWER:`. |
| `Budget` | the limits | 17 | 12 turns, 60,000 input tokens summed, $0.25, 10 s per tool, 180 s per task, 3 identical calls. `compact_at` is off by default: step 24 shows compaction loses on a five-call task. |
| `Trace` (`input_tokens`, `output_tokens`, `cost`, `tool_results`, `save`) | the record | 15, 26, 31 | Input tokens include cache reads and writes, so budgets count what the model read, not what was billed. `save` writes after every turn, so a crashed run leaves its record (step 26's checkpoint). |
| `validate_call(tool_use, specs)` | → None or the error text | 7 | An unknown tool, or input failing the schema, becomes an error result. The call is never sent. |
| `run_task(task, model, client, budget, …)` | → Trace | 15–17 | The tools are read from the server at start (step 12), not built in. Each assistant turn is appended exactly as received (step 9). The repeated-call guard checks the third identical call before running it. The budgets are checked after each turn's results. The stop reasons are `answered`, `cut off`, `turn limit`, `token budget`, `cost budget`, `timeout`, `repeated call` and `model error`. The last one is a model API failure after retries: step 31's class 1, recorded rather than raised. |
| `compact(...)`, `COMPACT_INSTRUCTION`, `_estimate` | → a new conversation | 24 | The next call's size is estimated as the last call's input plus the appended characters / 3.1. Over `compact_at`, one extra call writes the summary, and the conversation restarts as task ‖ summary. That is a new conversation, not an edit, because of the thinking-block rule. |
| `_record` | | 15 | Infrastructure. |
| `main` | the CLI | 3, 11, 15 | `--wire` prints every MCP message; `--count-tokens` prints the provider's c₀; usage per turn includes cache reads. |

## `agent/env.py`

| function | inputs → outputs | step | decision |
|---|---|---|---|
| `load_dotenv()` | `.env` → environment | 8 | Never overrides a variable already set, so a shell export beats the file. |
| `get_api_key()` | → key or None | 8 | A placeholder (`sk-ant-your…`) counts as missing, so a copied `.env.example` falls back cleanly. |
| `model_setting(name)` | → model id | — | `--model`, else `AGENT_MODEL`, else `claude-sonnet-5-5`. |
| `make_model(...)` | → a Model | 20 | No key: the scripted model, with a one-line message. The key is never requested and never written anywhere. |

## `agent/trials.py`

**Purpose.** Steps 30–31: an honest number, and a reason for every failure.

| function | inputs → outputs | step | decision |
|---|---|---|---|
| `pass_hat_k(c, m, k)` | → C(c, k) / C(m, k) | 30 | The unbiased estimate of pᵏ for one task. |
| `pass_at_k(c, m, k)` | → 1 − C(m − c, k) / C(m, k) | 30 | |
| `wilson(x, n, z)` | → interval | 30 | x and n may be fractional, so the same function serves N_eff. |
| `design_effect(rates, m, p̂)` | → m s_r² / (p̂(1 − p̂)) | 30 | Floored at 1: correlation can only remove information here. |
| `BUDGET_STOPS`, `NUMBER`, `_grounded(value, task, results)` | → bool | 31 | A number is grounded if it equals a number in some tool result (within 0.005); a text answer, if it appears in one. A zero is also grounded when some result was `[]`, because the empty result is its evidence. That rule puts step 29's silent failures in "wrong evidence", where their cause is, instead of "ungrounded". |
| `classify(trace, task, chk)` | → one class | 31 | Rules 1–7 in order, first match wins. It runs only on failed trials, so every failure gets exactly one class. |
| `TrialRecord`, `run_one(...)` | → one trial | 30 | A fresh model (seed = trial number) and a fresh server per trial: trials share nothing but the task. |
| `summarise(records, m)` | → every number in the report | 30 | Per task, then averaged over tasks. pass^m is also reported with tasks as the units. |
| `render(s, records, title, scripted)` | → markdown | 30–32 | k in {1, 2, 3, 4, 5, 10, m}; the health threshold line (step 32); a scripted cost marked as an estimate. |
| `HEALTH_THRESHOLD`, `Z95`, `main` | | 32 | Infrastructure, except the 0.9 threshold `[ESTIMATE]`, which step 32 explains. |

## `agent/minigpt_model.py`

**Purpose.** Exercise 4: the course's own model in the same seat, with step 6's stencil.

| function | inputs → outputs | step | decision |
|---|---|---|---|
| `sketch(schema)`, `_first_sentence`, `render(tools, messages)` | → step 3's text | 3 | Generated from the declarations: name, a one-line schema sketch, and the description's first sentence. Later turns are `Response: CALL …` and `RESULT …` lines (newlines in a result become ` / `). The system prompt is not rendered, because M4's template has no slot for it. |
| `_NFA` (`lit`, `cls`, `seq`, `alt`, `star`, `opt`), `_value`, `_props`, `_strchar` | schema → NFA | 6 | Thompson construction from the schema: enums become alternatives, strings are quoted runs of printable characters, and objects take their declared keys in declared order. Required keys must appear, optional ones may. Open maps and arrays repeat with `, `. One layout per call: the model writes compact JSON, so the mask need not accept every spacing JSON allows. |
| `CallDFA` (`step`, `run`) | the automaton | 6 | The subset construction over all 256 Latin-1 characters gives 172 call states. In front of them are 6 prefix states for ` CALL `, a FREE state, and FORCED, for a prompt that already ends in ` CALL`. Leaving the prefix means plain text, where anything is allowed; so the mask constrains how a call is written, never whether there is one. The call's final state has no character transitions, so only end-of-text may follow the closing brace. `run` has `AnswerDFA`'s interface, so M5's `TokenIndex` compiles it unchanged. |
| `parse_call(text)`, `classify_output(text)` | → (name, input) or None; a kind | 4, 7 | Kinds: call, call kept writing (step 4's imitated-result failure), malformed call, text. A call line followed by more text is still run: the harness cuts at the line's end, as a stop sequence would. The kind is logged so the failure stays visible. |
| `generate(net, tok, prompt, n_max, index, state, …)` | → tokens, mass removed per step | 6 | M2's model forward over the last `context` tokens, each step. With an index, `apply_mask` (M5 step 30) runs on every step, and the probability mass it removed is recorded: step 32 of M5's measure of how far the stencil overrode the model. |
| `MiniGPTModel` (`load`, `compile`, `complete`, `cost`) | the interface | 20 | The mask is compiled from the tools the loop passes in, on the first call. A prompt over context − n_max drops its oldest tokens. Usage is real token counts; the cost is 0. One log entry per turn holds the prompt size, the tokens dropped, the raw output, the kind and the mass removed. |
| `smoke_model(data)`, `allowed_counts`, `main` | | 6 | Infrastructure for the smoke path and the Stage 7 report. `smoke_model` trains a 512-entry tokeniser on the workspace and builds a two-layer random model with context 512. |

## `tests/` (M8)

| file | gate | what it asserts |
|---|---|---|
| `test_agent_seed.py` (6) | Stage 0 | counts and the fingerprint; workspace size; only two lines mention Lisbon; C-104's five orders; status counts; amounts as text; every task constraint |
| `test_agent_tools.py` (20) | Stage 1 | step 2's declaration sizes; the search's lines, cap, note, root and empty-query refusals; the query's diagnosis, rows, silent mode, parameters, cap, refusals; exact decimals; six non-arithmetic inputs refused; division by zero; validator messages |
| `test_agent_tasks.py` (6) | Stage 1 | ten tasks in three levels; the ten truths; T1's near misses; the last `ANSWER:` wins; number parsing; text answers |
| `test_agent_mcp.py` (12) | Stage 2 | the probe line; T1 over the wire; legacy fallback, including a server that never answers the probe; protocol errors vs tool errors; both flags; `-32602`, `-32022`; notifications; invalid requests |
| `test_agent_models.py` (8) | Stage 3 | `t1_turns` is step 15; replay order; the policy reproduces step 15 block for block; all ten solved at p_wrong 0 and 1; the silent store's wrong answer; the per-run draw |
| `test_agent_loop.py` (12) | Stage 4 | step 15 replayed exactly; validation before the server; the repeated-call stop (4,062) against the turn limit (17,406); budgets; timeout; cut off and model error; compaction; per-tool timeout; legacy server |
| `test_agent_anthropic.py` (10) | Stage 5 | T1 through a fake API, body and headers; thinking echoed; retries; 400 not retried; strict only on closed schemas; cache pricing; the key rules; `count_tokens` |
| `test_agent_trials.py` (8) | Stage 6 | step 30's numbers; the classifier's order; step 31's 9198.15 trial replayed; grounding; give-up answers; `run_one` pass and silent failure |
| `test_agent_size.py` (2) | Stage 6 / criterion | the harness under 500 lines; standard library only |
| `test_agent_minigpt.py` (15) | Stage 7 | step 3's rendering; the call language (9 cases); the commit point; parsing; random walks through the index are valid calls; the masked model's calls pass validation in a real loop |

## Infrastructure, taught nowhere (M8)

The following contain no mechanism the chapter did not explain; they are drivers.
- Every `main`.
- `explore_data.rows`.
- `seed.seed`.
- `mcp_server._result`, `_error`, `_text_result`, `_log`.
- `MCPClient.close`, `__enter__`, `__exit__`.
- `loop._record`.
- `scripted._task_id`, `_results`, `_estimate`, `_tool_id`.
- All of `plans.py`.
- `tasks._db`, `_one`, `_sum`, `_read`, `_norm`.
- `minigpt_model.smoke_model`, `allowed_counts`.
- `trials.Z95`.
- `run_smoke.sh`'s M8 section.

---

# M8 traced pass: T1, from the task to the check

Real values from the replay of step 15 (`ScriptedModel(turns=t1_turns())`) through the real
loop, client, server, tools and checker, on the seeded data (fingerprint `21998c728b4e`).
Usage is step 15's, so every token number below is the chapter's. The hosted model differs
in its turns and its usage, and in no step.

1. **The task enters** (`tasks.TASKS["T1"]`, `loop.SYSTEM_PROMPT`; step 1). The prompt is
   105 characters; the system prompt, 290. `run_task` starts the message list as
   `[{"role": "user", "content": <task>}]`.
2. **The server starts and is probed** (`MCPClient.connect`, `mcp_server.handle`; steps 11,
   12). Request id 1 is `server/discover` with the three `_meta` keys. The reply lists
   `supportedVersions ["2026-07-28"]`, `capabilities {"tools": {}}`, and serverInfo
   `halden-tools 1.0`. The client is modern.
3. **Discovery and translation** (`list_tools`, `to_api_tool`; steps 12, 13). Request id 2 is
   `tools/list`. Three declarations come back, which are 369, 542 and 346 characters compact
   in the model API's form (`input_schema`).
4. **Turn 1** (`Model.complete`, `validate_call`, `call_tool`, `tools.search_files`,
   `to_tool_result`; steps 3–9, 14). The model reads 840 tokens and writes 40: text plus
   `tool_use` `toolu_01A`, `search_files {"query": "Lisbon"}`.
   - Validation returns None: the call is valid.
   - Request id 3 is `tools/call`, which runs in 2 ms.
   - The result is 236 characters, two lines: the visit note, then the travel policy.
   - The turn and a `tool_result` are appended.
5. **Turn 2, the error** (`tools.query_records` → `ToolError` → `isError`; steps 13, 18). The
   model reads 966 and writes 61: `query_records {"table": "orders", "where": {"customer":
   "C-104", "status": "open"}}`.
   - The call is schema-valid: `where` takes any field name, so validation cannot see the
     mistake.
   - Request id 4. The store finds no column `customer` and raises. The server returns a
     result with `isError: true`, which is a tool error, not a protocol error.
   - The client makes a `tool_result` with `is_error: true`, 114 characters naming the six
     fields.
6. **Turn 3, the recovery** (step 18). The model reads 1,074 and writes 56: the same call
   with `customer_id`. Request id 5 runs
   `SELECT order_id, customer_id, status, amount, currency, placed_on FROM orders WHERE
   customer_id = ? AND status = ? ORDER BY order_id LIMIT 51` with `C-104`, `open`, on a
   read-only connection. It returns three rows: 398 characters of JSON text, plus the same rows as
   `structuredContent`, which the client does not show the model.
7. **Turn 4, the arithmetic** (`tools.calculate`; step 14). The model reads 1,268 and writes
   46: `calculate {"expression": "1250.00 + 980.50 + 4312.25"}`. Request id 6. Two decimal
   additions give `"6542.75"`, 7 characters.
8. **Turn 5, the answer** (step 15). The model reads 1,326 and writes 25:
   `Orla Foods (C-104) has three open orders totalling €6,542.75.⏎ANSWER: 6542.75`. The stop
   reason is `end_turn`, so the task's stop reason is `answered`.
9. **The trace** (`Trace.save`; steps 15, 26). It has five turns and four calls, all valid,
   one with `is_error`. Input 840 + 966 + 1,074 + 1,268 + 1,326 = 5,474, output 228, and
   cost $0.0132 at Sonnet 5.5's prices. The JSON file is 4,271 bytes, rewritten after every
   turn. No limit came near: 5 of 12 turns, 5,474 of 60,000 tokens, $0.013 of $0.25.
10. **The check** (`tasks.check`, `truth_t1`; step 19). The truth is recomputed from the
    store: 1,250.00 + 980.50 + 4,312.25 = 6,542.75. `parse_answer` reads `6542.75`, and
    `parse_number` gives Decimal 6542.75. The difference is 0, so the check returns
    `Check(passed=True, value='6542.75', truth='6542.75', reason='correct')`. The classifier
    is not called; it runs on failed trials only.
11. **The same task, failed** (step 31). Replace turn 3's call with
    `{"customer_id": "C-104"}`, dropping the status, and turn 4's expression with all five
    amounts (`tests/test_agent_trials.py::test_step31_example_trace_is_wrong_evidence`):
    - the store returns five rows, `calculate` returns `9198.15`, and the answer is
      `ANSWER: 9198.15`;
    - rules 1–5 do not match;
    - 9198.15 appears in turn 4's result, so the value is grounded and rule 6 does not match;
    - it differs from the truth, so rule 7 applies: **wrong evidence**. Reading the trace
      names the cause, goal drift.
