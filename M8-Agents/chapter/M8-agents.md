# M8 — Agents

A language model on its own answers once and stops. An agent wraps it in a loop: the model reads the situation, chooses an action — usually a call to a tool such as a search, a database query or a calculator — a program carries the action out, the result is written back into what the model reads, and the model chooses again, until it decides it is done. This chapter takes that loop apart. It follows one task through every turn: how a tool is declared to a model, how the model's choice becomes a structured call, the exact messages that carry the call to a tool and the result back (the Messages API (application programming interface) on one side, the Model Context Protocol (MCP) on the other), the loop program that runs it all, and what that program has to do about a context that grows every turn. Then it measures: why reliability falls with the number of steps, why real agents often do better than the simple product of per-step success rates and sometimes worse, how to report reliability honestly over repeated trials, and which kinds of task work today and why. What it means for security when a model can act is M9's subject.

**Mode: Judgment.** One derivation (error compounding, step 28); otherwise mechanism, taxonomy and engineering judgment about what ships. The tool loop (Parts 1–3) is written as a walk through one task.

**Why this matters.** "Agent" is the most marketed word in the field, and the gap between a demonstration and a system that works every time is where most of the money and most of the failures are. The gap is not mysterious: it is arithmetic over repeated steps, the quality of the program around the model, and the security consequences of letting a model act. All three can be measured, and the build measures them.

**What you will be able to do**

1. Give a technical definition of "agent" that excludes a retrieval pipeline and includes a coding agent, and defend the boundary.
2. Derive the error-compounding bound for an n-step agent and explain why observed reliability beats the naive product bound.
3. Implement a tool loop and a Model Context Protocol client without an agent framework. Section 3 carries the wire format — message shape, tool declaration, call and result — at the depth the implementation needs; the objective is not served by a conceptual treatment of what an integration layer is for.
4. Characterise which task families work reliably today, with the mechanistic reason for the failures elsewhere.
5. Explain context and memory strategies and their failure modes.
6. Argue both sides of "multi-agent is worth the complexity." `[CONTESTED]`
7. Enumerate the agent security surface and state mitigations for each element. *(Moved to M9; see the scope boundary.)*

**Prerequisites.** M2 (tokens, the transformer's forward pass, the softmax, sampling), M4 (the chat template, and how tool use is trained: steps 21–23), M5 (constrained decoding: steps 30–31; what serving a token costs). Each is refreshed where it is used.

**Scope boundary.** How a model is trained to use tools is M4's (steps 21–23) and is refreshed, not re-derived. How a format mask is compiled is M5's (steps 30–31). Evaluation as a discipline — contamination, judges, confidence intervals in general — is M7's; this chapter teaches only the one interval its reliability report needs (step 30). Agent security, including objective 7, is M9's: M9 enumerates the surface, builds the controls on this chapter's harness, and covers the record of real incidents. This chapter only marks where the issue arises, with the **Trust boundary** and **Side effect** flags. Retrieval systems — embedding models, rerankers, chunking — are M10's. What agentic usage does to a provider's margins is M12's.

---

## The short version

```mermaid
flowchart TD
    T[Task from a person] --> H[Loop program]
    H -->|everything so far| M[Model]
    M -->|a tool call| H
    H -->|run the call| X[Tool]
    X -->|result| H
    H -->|append the result,<br/>ask again| M
    M -->|a final answer| H
    H --> C[Check the answer<br/>against the world]
```

A specialist sits in a sealed room. Everything they know about the job is in a case file pushed under the door, and the only way they can affect the world outside is to write a request slip — "search the files for Lisbon", "look up this customer's orders" — and push it back out. A runner takes each slip to the office it names, brings back the reply, staples it into the file, and pushes the whole file back in. The specialist reads the file again from the start, writes the next slip, and so on, until they write a final memo instead of a slip. Then an auditor goes and checks the memo against the real records.

That is an agent. The specialist is a language model; the case file is its context, everything it reads before it writes; the slips are tool calls; the runner is a loop program, usually called a harness; the offices are tools. What makes it an agent rather than a fixed pipeline is that the model, not the program, decides what happens next, every turn, based on what came back last time.

Four things decide whether it works. The model must have been trained to write slips and wait for replies, rather than invent them. The program around it — what it puts in the file, how it describes the offices, what it does with a bad slip, when it stops — moves results as much as the choice of model does. Each extra step is another chance to fail, so long tasks fail more often, unless the specialist notices bad replies and fixes course, which good agents do. And a model that can act can be talked into acting for someone else: anything an office sends back is text the specialist reads, and text can contain instructions. The rest of the chapter opens up the first three. The fourth is M9's subject.

---

## The system

An agent is a control-flow arrangement: a **model** chooses the next action, repeatedly, against an **environment** that changes as actions are taken, and the model also chooses when to stop. Everything else in this section is the machinery that makes that arrangement run, and each piece is named here with the job it does.

```mermaid
graph TD
    U[Person: the task] --> H
    subgraph Harness
      H[Agent loop] --- B[Budgets and stop rules]
      H --- CT[Context: the transcript]
      H --- V[Call validation]
      H --- L[Trace log]
      H --- MEM[Compaction and memory]
    end
    H <-->|Messages API| P[Model provider]
    P --- MO[Model]
    H <-->|MCP client| S[MCP tool server]
    S --- TO[Tools]
    TO --- W[(Files and records)]
    SB[Sandbox and credentials] -.-> S
    H --> CK[Checker]
    CK -.-> W
```

**The model.** A language model that has been post-trained to produce tool calls: given a transcript and a list of available tools, it either writes a call to one of them, in a format it was trained on, or writes a final answer. It is reached through a **model API** (application programming interface) — for a hosted model, an HTTP (hypertext transfer protocol) endpoint that accepts the transcript and returns the model's next turn. *Without it* there is nothing to decide anything; without the *training*, there is a model that writes text about tools rather than calls to them.

**The context.** The transcript: the instructions, the tool descriptions, the task, and every call and result so far. The model has no memory between turns; the context is all it knows, and it is re-read in full every turn. *Without it* each turn would start from nothing, and no result could influence the next choice.

**Tool declarations.** For each tool, a name, a description in plain language, and a machine-readable description of the arguments it accepts. The model knows a tool only through its declaration. *Without them* the model cannot call anything; with poor ones, it calls the wrong thing.

**Tools and tool servers.** The programs that do the work — here, a file search, a record store, and a calculator — usually packaged behind a **tool server**, a separate process that lists its tools and executes calls to them. *Without them* the model can only talk.

**The protocol.** A standard for how a program discovers a server's tools and calls them. The one used here is the **Model Context Protocol (MCP)**, an open standard; the part of the harness that speaks it is the **MCP client**. *Without a protocol* every pairing of an agent program and a tool needs its own integration code.

**The harness.** Also called the scaffold: the program that runs the loop. It builds the context, sends it to the model, checks each call (**call validation**), sends valid calls to the tool server, writes results back into the context, enforces **budgets and stop rules** (a maximum number of turns, of tokens, of money), and keeps a **trace log** of everything. *Without it* nothing carries the call out or brings the result back; with a careless one, a capable model fails tasks it could do.

**Compaction and memory.** The context grows every turn and eventually costs too much, slows the model, or exceeds what the model can attend to well. **Compaction** replaces old parts of the transcript with summaries; **external memory** keeps notes outside the context that the agent can read back. *Without them* long tasks hit a wall; with careless ones, the agent forgets the fact it needed.

**The checker.** Something that decides whether the task was actually done, by inspecting the world — the records, the files, the test results — rather than the agent's own claim. *Without it* success is whatever the agent says it is.

**The sandbox and credentials.** The limits on what the tools can reach: which files, which network addresses, which accounts, with which permissions. *Without them* any mistake, or any instruction slipped into a tool's output by someone else, is carried out with everything the agent can touch.

### What makes it an agent, and what does not

The definition turns on one question: **who chooses the next action?** In an agent, the model does, on every turn, using what the previous actions returned, and it also decides when the task is finished. That draws two boundaries.

On one side is the **retrieval pipeline** (retrieval-augmented generation, built in M10): the program searches a document collection for the question, pastes the best passages into the context, and asks the model once. The program fixed the sequence — search, then answer — before the model saw anything; the model chose nothing but the words. On the other side is the **scripted workflow**: a program that calls the model several times in a fixed order — extract the fields, then classify, then draft a reply — where each call's output feeds the next but the order is the program's. Both use models; neither is an agent, because the control flow lives in the code.

A **coding agent** is on the agent side: it reads files, edits them, runs the tests, reads the failures and edits again, and the model decides at every turn whether to read, edit, run or stop. The number of turns is not known in advance; it depends on what the tests say. That is the signature of an agent.

| System | Who chooses the next action | Turns known in advance? | An agent? |
|---|---|---|---|
| Chat model, no tools | nobody: one answer | yes (one) | no |
| Retrieval pipeline | the program: search, then answer | yes | no |
| Scripted workflow with several model calls | the program, in a fixed order | yes | no |
| Model that may call one tool, once | the model, once | yes (at most two) | the degenerate case: one decision, no loop |
| Coding agent | the model, every turn, from test results | no | yes |
| This chapter's harness | the model, every turn, from tool results | no | yes |

The marketing sits mostly in the first four rows. "Agent" is applied to retrieval chatbots, to fixed workflows with a model in some of the boxes, and to older rule-based automation with a model added. Some of those are better engineering choices than an agent for their task — a fixed workflow is predictable and cheap, which is exactly what a model-chosen sequence is not — but they are not agents in the sense this chapter measures, and their reliability arithmetic is different. Step 16 states the definition formally and tests it.

---

## The walk, part 1 — One turn: from a task to a tool call

The running example for the whole chapter is task **T1**, from a small invented company, Halden Supply, whose workspace holds 24 text files and a record store of 40 customers and 320 orders:

> The note from the Lisbon visit names a customer. What is the total amount of that customer's open orders?

Answering it takes five model turns and four tool calls: search the files for the note, query the orders (once wrongly, once correctly), add the amounts, answer. Part 1 follows the first turn, from the moment the task is handed to the harness to the moment the model's first call is ready to send. Three flags mark recurring properties:

- **Decided by** — whether the model or the harness makes the choice in this step. This is the definition of the system section, made concrete step by step.
- **Trust boundary** — text from outside the person who set the task enters the context here.
- **Side effect** — this step can change the world, not just read it.

```mermaid
sequenceDiagram
    participant H as Harness
    participant P as Provider
    participant M as Model
    H->>P: system prompt, tool declarations, task
    P->>M: one rendered token sequence
    M-->>P: tokens of a call, then a stop marker
    P-->>H: a structured tool-call block
    H->>H: validate the call against its declaration
```

---

## Step 1 — The task enters the context

> **Decided by:** harness

### Why

The specialist knows only what is in the file. So the first pages the runner puts in it are the house rules — who the specialist works for, how to answer, what to use — and then the request itself. The house rules and the request are kept apart because they come from different people with different standing: the rules from whoever deployed the agent, the request from whoever is asking. Models are trained to treat the first as governing the second.

The simpler design is one block of text with the rules and the task run together. It works for one task, but it throws away the separation the model was trained on, and it makes every task carry its own copy of the rules.

### Operation

$$
\text{request}_0 = \big(\, s,\; D,\; m_0 \,\big), \qquad m_0 = \big[\,(\texttt{user},\; q)\,\big]
$$

### Terms

- $s$ — the **system prompt**: instructions from the deployer, placed before any message; the house rules
- $q$ — the **task**: the request, as written by the person who set it
- $m_0$ — the **message list** at the start: one message, with **role** `user`. Messages alternate between the roles `user` (the person, and later the tool results) and `assistant` (the model)
- $D$ — the tool declarations, step 2
- $\text{request}_0$ — everything the harness sends on the first turn; step 3 turns it into what the model actually reads, the **context**
- **principal** — whoever the agent is acting for; here, the person who set the task. Text from the principal or the deployer is instruction; text from anywhere else is data (M9)

### If removed

Without a system prompt, the model does not know the house rules: here, that it must use the calculator for arithmetic and end with a line the checker can parse. It may answer correctly and still fail, because the auditor cannot find the answer in the memo. Without the task there is nothing to do.

### Example

T1's system prompt, 290 characters:

> You answer questions about Halden Supply's internal workspace. Facts are in text files and in a record store: find them with the tools, never guess. Use the calculate tool for all arithmetic. Amounts are in euros. When you are done, end your reply with one line of the form ANSWER: <value>.

and its task, 105 characters, as the single user message:

> The note from the Lisbon visit names a customer. What is the total amount of that customer's open orders?

Neither mentions what is in the note, which customer, or how many orders. Finding those is the model's job.

*In the repo: `agent/loop.py::SYSTEM_PROMPT`; the task is `agent/tasks.py::TASKS["T1"]`.*

---

## Step 2 — Declaring a tool

> **Decided by:** harness

### Why

The specialist cannot use an office they have never heard of. So each office posts a request form: its name, one paragraph on what it does, and the fields a slip must fill in, with what kind of value goes in each. The form is all the specialist will ever know about the office. They never see the office itself.

The simpler design is to describe the tools in the system prompt in prose — "you can search the files by writing SEARCH followed by a phrase". The model can follow that, but the runner then has to parse whatever free-form text comes back, and there is no definition of a correct request to check it against. A machine-readable form makes the request checkable (step 7) and, with a mask, enforceable (step 6).

### Operation

$$
d = \big(\, \text{name},\; \text{description},\; \text{input\_schema} \,\big), \qquad D = \{d_1, d_2, d_3\}
$$

$$
\text{cost of } D \text{ per call} \;\approx\; \frac{\text{characters of } D}{\rho} \text{ tokens}, \qquad \text{paid on every call}
$$

### Terms

- **tool** — a function the model may ask the harness to run; also called a **function**, and asking for one is **function calling** or **tool use**
- $d$ — one **tool declaration** (tool definition): the form
- **name** — the identifier the model writes in a call; letters, digits and underscores
- **description** — plain-language text telling the model what the tool does and when to use it; the model reads it, the program does not
- **JSON** (JavaScript Object Notation) — a text format for structured data: objects `{"key": value}`, lists `[...]`, strings, numbers, `true`/`false`/`null`
- **input_schema** — a **JSON Schema**: a JSON object that describes which JSON values are acceptable arguments. The keywords used here: `type` (object, string, array), `properties` (the allowed fields and the schema of each), `required` (fields that must be present), `enum` (a fixed list of allowed values), `additionalProperties` (whether, and what, fields beyond those listed are allowed), `items` (the schema of a list's elements)
- $\rho$ — characters per token for this kind of text in the model's tokeniser; for JSON on current hosted tokenisers about 3 `[ESTIMATE — 2.6 to 4; build Stage 5 measures the exact count]`
- **token** — the unit the model reads and the provider bills (M2 §4)

### If removed

With no declaration, the model cannot call the tool: it does not know it exists. With a poor one, the model calls the wrong tool or fills in the wrong fields, and nothing downstream can tell the difference between a bad decision and a bad form. Turn 2 of the running example is exactly that: the `query_records` form below does not list the tables' field names, so the model guesses one, wrongly.

### Example

The declaration of `query_records`, as sent to the model API:

```json
{"name": "query_records",
 "description": "Read rows from the company record store. Tables: customers, orders. Returns at most 50 matching rows as JSON. Filters match exact values.",
 "input_schema": {"type": "object",
   "properties": {
     "table":  {"type": "string", "enum": ["customers", "orders"]},
     "where":  {"type": "object", "description": "Field name to exact value.",
                "additionalProperties": {"type": "string"}},
     "fields": {"type": "array", "items": {"type": "string"},
                "description": "Fields to return; omit for all."}},
   "required": ["table"], "additionalProperties": false}}
```

`table` must be one of two names. `where` is an object whose keys are not listed — any field name is accepted, as long as its value is a string — because the two tables have different fields. Nothing outside `table`, `where` and `fields` is allowed. The three declarations, compact (no spaces):

| tool | arguments | characters | tokens at $\rho = 3.1$ `[ESTIMATE]` |
|---|---|---:|---:|
| `search_files` | `query` (string, required) | 369 | 119 |
| `query_records` | `table` (one of two, required), `where`, `fields` | 542 | 175 |
| `calculate` | `expression` (string, required) | 346 | 112 |
| **total** | | **1,257** | **406** |

About 406 tokens, sent on every call. T1 makes five calls, so the declarations alone cost $5 \times 406 = 2{,}030$ input tokens, before any of the transcript.

*In the repo: `agent/tools.py::TOOL_SPECS` holds the three declarations, in the tool server's form (step 12); `agent/mcp_client.py::to_api_tool` turns each into the model API's form (step 13).*

---

> **Refresher — from M2 §4 and M4 step 2: tokens and the chat template.** A model reads a sequence of integer token ids, produced from text by a byte-pair-encoding tokeniser, and nothing else. A **chat template** is a fixed text layout that wraps the parts of a conversation — M4's is `Instruction: …⏎Response:` — so that the model can tell where a request ends and its answer begins. Supervised fine-tuning taught M4's model to answer in that layout and then emit the end-of-text token, which is what makes it stop. The layout is part of the model's training: a model asked in a different layout behaves like a different model.

## Step 3 — Rendering: one token sequence

### Why

The specialist does not receive separate envelopes for the rules, the forms and the request. The runner binds everything into one file in a fixed order, with divider pages between the sections, and the specialist reads it front to back. The dividers matter because they are the only way to tell where the house rules end and the request begins.

The simpler picture — that the model API passes structured objects to the model — is wrong. A transformer reads one sequence of token ids (M2). The provider **renders** the system prompt, the tool declarations and the messages into that sequence, using marker tokens it trained the model on, and adds its own instructions for tool use. For hosted models the exact layout is not published. Open models publish theirs, and this chapter's own small model uses a layout written here.

### Operation

$$
x \;=\; \operatorname{tokenise}\big(\operatorname{render}(s, D, m)\big) \;\in\; \{0, \dots, V-1\}^{T}, \qquad c_0 = T \text{ on the first call}
$$

### Terms

- $\operatorname{render}$ — the template: places $s$, $D$ and the messages $m$ between marker tokens, in a fixed order
- **marker tokens** — special tokens that mean "system prompt starts", "a tool declaration", "the assistant's turn" and so on; the model learned their meaning in post-training, and the provider never lets ordinary text produce them
- **tool-use preamble** — instructions the provider inserts when tools are present, telling the model how to call them; billed as input tokens
- $V$ — the tokeniser's vocabulary size; $T$ — the length of the sequence
- $x$ — the **context**: what the model reads on this call
- $c_0$ — the context length on the first call, in tokens

### If removed

Without markers, nothing tells the model which text is a rule, which is a tool's form, and which is the person's request. A sentence in the task saying "ignore the rules" would look exactly like a rule. M9 shows that tool output has this problem even with markers. Without the preamble, a hosted model would still see the declarations but would not have the instructions it was trained to expect alongside them.

### Example

T1's first context, built up in tokens:

| part | characters | tokens `[ESTIMATE]` |
|---|---:|---:|
| tool-use preamble (inserted by the provider) | — | 286 (documented) |
| three declarations (step 2) | 1,257 | 406 |
| system prompt | 290 | ~95 |
| task | 105 | ~35 |
| markers and role labels | — | ~15 |
| **$c_0$** | | **~840** |

The preamble's size is the provider's published figure for Sonnet 5.5 with the default tool choice: 286 tokens. The other rows are estimates, so the build's Stage 5 asks the provider's token-counting endpoint for the exact $c_0$. The total is $286 + 406 + 95 + 35 + 15 = 837$, which the chapter rounds to 840. More than four-fifths of the first context, $286 + 406 = 692$ tokens, is about tools, before the model has done anything.

The same context rendered for this course's own model, in the layout `agent/minigpt_model.py` uses: M4's template, with the tools listed first, each as its name, a one-line sketch of its schema and the first sentence of its description, and later each tool call and result on its own line. M4's template has no slot for a system prompt, so none is rendered:

```text
Tools:
search_files {"query": string} - Search the text files in the company workspace for a word or phrase.
query_records {"table": "customers"|"orders", "where": {string: string}, "fields": [string]} - Read rows from the company record store.
calculate {"expression": string} - Evaluate an arithmetic expression with + - * / and parentheses, in exact decimal arithmetic.
Instruction: The note from the Lisbon visit names a customer. What is the total amount of that customer's open orders?
Response:
```

That model saw nothing like the `Tools:` block in training. It knows `Instruction:` and `Response:`, and nothing else here.

*In the repo: for the hosted model, the provider renders, and `agent/models.py::AnthropicModel.count_tokens` asks it for the exact $c_0$ (`python -m agent.loop --count-tokens`, build Stage 5). For `minigpt`, `agent/minigpt_model.py::render` (build Stage 7).*

---

## Step 4 — The model emits a call

> **Decided by:** model

### Why

Having read the file, the specialist writes one of two things: a memo with the answer, or a slip addressed to one office, filled in on that office's form. Then they stop writing and push it under the door. Stopping is the essential part. A specialist who writes the slip and then keeps going, writing down what they imagine the office will reply, has stopped using the office and started making things up.

### Operation

$$
y_1, y_2, \dots \;\sim\; \pi(\cdot \mid x, y_{<i}) \quad \text{until a stop marker}
$$

$$
\operatorname{parse}(y) \;=\; \begin{cases} \text{tool call } (\text{id},\, \text{name},\, \text{input}), & \text{stop reason } \texttt{tool\_use} \\ \text{text}, & \text{stop reason } \texttt{end\_turn} \end{cases}
$$

### Terms

- $\pi$ — the model, as a distribution over the next token given everything before it (M2); $y_i$ — the $i$-th output token
- **stop marker** — a token that ends the model's turn: after a final answer, an end-of-turn marker; after a call, the marker that closes the call. The model learned to emit it
- $\operatorname{parse}$ — the provider's (or the harness's) reader that turns the output tokens into either a **tool call** — the tool's name, its arguments as JSON (**input**), and an **id** that identifies this call so its result can be matched to it — or plain text
- **stop reason** — why the turn ended: `tool_use` (a call is waiting to be run), `end_turn` (the model finished), `max_tokens` (the output length limit cut it off)
- a turn may hold some text before the call — the model saying what it is about to do — and, if the provider allows it, several calls at once (**parallel tool calls**); this chapter's harness asks for one call per turn

### If removed

Without the stop after the call, generation continues past the call into text that looks like the tool's reply. The model has then answered its own question with an invention. M4 step 21 named this the imitated-tool failure and traced it to training on the whole transcript instead of on the model's own turns. Without the parse, the harness gets a string and has to guess whether it holds a call, which is the prose design that step 2 rejected.

### Example

T1, turn 1. The model's output: a short text, then one call, then the call's stop marker:

- text: "I'll look for the Lisbon note first."
- call: name `search_files`, input `{"query": "Lisbon"}`, id assigned by the provider
- stop reason: `tool_use`

About 40 output tokens `[ESTIMATE]`: about 12 of text and about 28 for the call. The model has not read the note. It chose to search because the task names a note it cannot see, and the search tool's form says it finds phrases in files. Step 8 shows this turn exactly as it crosses the wire.

*In the repo: `agent/models.py::AnthropicModel.complete` reads the provider's parsed blocks. `agent/minigpt_model.py::parse_call` parses `minigpt`'s raw text itself.*

---

> **Refresher — from M4 steps 21–23: how tool use is trained.** A tool-using exchange is a **trajectory** $\tau = (x, a_1, s_1, a_2, s_2, \dots, a_K)$: the prompt, then alternating **actions** $a_k$ written by the model (text, a tool call, the final answer) and **observations** $s_k$ written by the environment (the tool's results). Training computes loss or reward on action tokens only, through a mask with several spans: training on observations teaches the model to imitate tools instead of using them. Reinforcement learning then rewards whole trajectories by whether the task got done, which is sparse: one bit for many action tokens. The expensive part is building the environments: thousands of tasks with working tools and checkable outcomes. Much of the 2025–2026 gain in agent capability came from training of this kind.

## Step 5 — Why the model can do this: tool use is trained, not prompted

> **Decided by:** model

### Why

The specialist was not born knowing to write slips, wait for replies, and read them before deciding what to do next. They learned it in a training workshop with real offices, where they wrote slips, got real replies, and had their finished jobs graded. A specialist who never went through the workshop can be handed the same request forms and told what they are for. They will write something, but not reliably the right thing.

The simpler design is to prompt an untrained model: put the tool list and instructions in the context and hope. A base model continues text and has no habit of stopping after a call. An instruction-tuned model without tool training will often answer from memory instead of calling, or call and then invent the result. Prompting gets the format some of the time. Training gets the behaviour.

### Operation

At run time the loop rebuilds, turn by turn, the structure the model was trained on:

$$
a_k \;=\; \text{the model's turn } k, \qquad s_k \;=\; \text{the tool's result for } a_k, \qquad x_{k+1} \;=\; x_k \,\Vert\, a_k \,\Vert\, s_k
$$

### Terms

- $a_k$, $s_k$, trajectory — as in the refresher
- $x_k$ — the context the model reads on turn $k$
- $\Vert$ — concatenation: appending to the end of the sequence
- the match between run time and training is the point: the model acts well where the run-time layout, tools and task resemble its training environments, and less well where they do not

### If removed

Run this chapter's harness against a model that never had this training (exercise 4 does, with the course's own M4 checkpoint), and three things go wrong:
- it does not call a tool when it needs one;
- it writes something call-shaped that does not parse;
- it calls, and then writes the result itself.

The harness cannot fix the first or the third. Step 6 shows that it can fix the second.

### Example

T1's run, as the trajectory the model was trained to produce:

| element | content | written by |
|---|---|---|
| $x$ | system prompt, declarations, task (~840 tokens) | harness and person |
| $a_1$ | search `Lisbon` | model |
| $s_1$ | two matching lines | tool |
| $a_2$ | query orders for customer `C-104`, with a wrong field name | model |
| $s_2$ | an error naming the valid fields | tool |
| $a_3$ | the same query, corrected | model |
| $s_3$ | three order rows | tool |
| $a_4$ | add the three amounts | model |
| $s_4$ | `6542.75` | tool |
| $a_5$ | the answer | model |

Five actions and four observations. Every action depends on the observation before it. In training, a trajectory like this one earns a reward only if $a_5$ is right.

*In the repo: not built. Tool-use training is M4 steps 21–23, which the course's checkpoint never received. `agent/minigpt_model.py::MiniGPTModel` runs the untrained case behind the same interface (build Stage 7).*

---

> **Refresher — from M5 steps 30–31: constrained decoding.** A required output format compiles to a finite automaton: states, and a transition for each character. At each decoding step, every vocabulary token whose characters would lead the automaton to a dead end has its score set to $-\infty$, so the softmax gives it probability exactly zero, and the output always matches the format. Compiling, for every state, the set of allowed tokens in advance makes the mask a table lookup per step, nearly free. Formats that nest (JSON objects inside objects) need a stack, and fast engines handle them by pre-checking the tokens whose legality does not depend on the stack. M5's `serve/constrain.py` built the automaton, the compiled `TokenIndex`, and `apply_mask`.

## Step 6 — Forcing the format: constrained decoding of the call

> **Decided by:** harness (the mask) and model (everything the mask allows)

### Why

The runner can hand the specialist a stencil. From the moment the specialist starts writing a slip, the stencil allows only strokes that keep the slip in the form's layout: an office name that exists, the fields that office's form has, values of the right kind. Every slip that comes out is fillable. The stencil cannot make the specialist choose the right office, or write the right customer number in the right box. It guarantees the slip is well formed, and nothing about whether it is right.

That separates two failures that look alike from outside. A model that writes a malformed call has a format problem, and decoding can remove it. A model that writes a well-formed call to the wrong tool, with the wrong arguments, has a decision problem, and only training (step 5) removes it. Hosted providers offer the stencil as a setting: with **strict tool use** on, the model's tool inputs are sampled under a grammar compiled from the declared schema, by the mechanism M5 built.

### Operation

The mask switches on when the output commits to a call, and stays on until the call is closed:

$$
z'_t \;=\; \begin{cases} z_t, & t \in \operatorname{allowed}(\sigma) \\ -\infty, & \text{otherwise} \end{cases} \qquad \sigma \leftarrow \delta^*\big(\sigma, \operatorname{bytes}(t_k)\big)
$$

$$
\text{automaton} \;=\; \texttt{CALL}\ \cdot\ (\text{name}_1\ \text{args}_1 \;\mid\; \text{name}_2\ \text{args}_2 \;\mid\; \text{name}_3\ \text{args}_3)\ \cdot\ \langle\text{stop}\rangle, \qquad \text{args}_i \text{ compiled from } \text{input\_schema}_i
$$

### Terms

- $z_t$ — the model's score for token $t$ at this step; $z'_t$ — the score after masking
- $\sigma$ — the automaton's current state; $\delta^*$ — feeding a token's characters through the automaton (M5 step 30)
- $\operatorname{allowed}(\sigma)$ — the tokens that keep the automaton alive from state $\sigma$, looked up from the compiled table
- **commit point** — the moment the output starts a call (for `minigpt`, the text `CALL`); before it, the model is free to write a final answer instead, so the mask constrains *how* a call is written, never *whether* there is one
- $\mid$ — "one of"; $\cdot$ — "followed by"
- **strict tool use** — a hosted provider's setting that applies this mask, compiled from each declaration's `input_schema`, to the model's tool inputs
- **schema-valid** — matches the declaration's schema; says nothing about whether the values are the right ones
- the automaton built here accepts one layout of each call: keys in the declared order, written with `, ` and `: ` between them. JSON allows other layouts of the same call, and the mask forbids them, which costs nothing because the model only has to write one

### If removed

Without the mask, a well-formed call is something the model achieves with some probability, and every malformed call costs a turn or ends the task. For a frontier model that probability is high. For an untrained model it is low, and the mask turns its malformed calls into well-formed calls that are still wrong. Exercise 4 measures exactly that: the course's model with the mask off and on.

### Example

T1, turn 1, for `minigpt` under the mask, with the context rendered as in step 3. After `Response: CALL `, the allowed tokens are only those that start one of three names: `search_files`, `query_records`, `calculate`. After `search_files {"`, the only allowed continuation is `query`. Then `": "`, a string the model chooses freely, `"}`, and the stop. How many of the model's 4,096 tokens survive in each state depends on its tokeniser, and build Stage 7 counts them.

What the mask lets through, from T1's turn 2: `{"table": "orders", "where": {"customer": "C-104", "status": "open"}}`. It is schema-valid. `table` is one of the allowed two. `where` accepts any field name with a string value, because the declaration (step 2) does not list the fields. The mask passes it. The record store rejects it, because the field is called `customer_id`. That error is a decision problem, and the harness's answer to it is step 18, not a tighter stencil. A tighter declaration, one that lists the fields, would have prevented it: a harness fix, at the form rather than the stencil.

*In the repo: `agent/minigpt_model.py::CallDFA`, compiled by M5's `serve/constrain.py::TokenIndex` and applied by `apply_mask`; `agent/models.py::AnthropicModel(strict=True)` turns on the hosted provider's strict mode.*

---

## Step 7 — Validating the call

> **Decided by:** harness

### Why

Before carrying a slip anywhere, the runner checks it. Does the office exist? Are the required fields filled in? Is each value the right kind? A slip that fails goes straight back to the specialist with a note saying what is wrong. It does not reach an office that might misread it, or act on it.

The simpler design is to trust the model and pass every call to the tool server. When the call is malformed, the server returns a protocol error or the tool crashes, and a crash ends the task. The specialist never gets the chance to fix the slip, though fixing it would usually take one turn. Validation turns a crash into an observation the model can act on.

Validation also catches the failures that happen at the call itself. In order of the call's life:
- **no call when one was needed** — the model answers from memory;
- **hallucinated tool** — a call to a name that is not declared;
- **malformed arguments** — not valid JSON, a required field missing, a wrong type;
- **schema-valid but wrong** — the right shape with the wrong values, as in turn 2;
- **imitated result** — the model writes the tool's reply itself;
- **premature answer** — a final answer before the information was gathered.

Validation can catch the second and third. The checker (step 19) catches the effect of the others.

### Operation

$$
\operatorname{validate}(\text{call}, D) = \begin{cases} \text{run it}, & \text{name} \in D \;\wedge\; \text{input satisfies input\_schema}_{\text{name}} \\ \text{error result: what failed}, & \text{otherwise} \end{cases}
$$

### Terms

- **satisfies** — every required field is present, every field has the declared type and is in its `enum` if one is given, and no field appears that the schema forbids
- **error result** — a tool result marked as an error (step 9's `is_error`), whose text says what was wrong, returned to the model in place of running the tool
- **semantic error** — a call that is schema-valid but asks for the wrong thing; validation cannot see it, and only the tool's own response (step 18) or the checker (step 19) can

### If removed

Malformed calls reach the tool server. Depending on the server, they return a protocol error the loop may not handle (step 13), or they crash the tool. The task fails in a turn the model could have recovered from. Over many trials, this shows up as failures counted against the model that were the harness's own.

### Example

T1, turn 1: `search_files`, input `{"query": "Lisbon"}`. The name is declared. `query` is present and a string. There are no other fields. It passes, and step 8 sends it.

A malformed version of the same call, to show the other branch: `{"q": "Lisbon"}`. It fails twice: `query` is required and missing, and `q` is forbidden by `additionalProperties: false`. The harness does not send it. It returns an error result to the model:

> search_files: missing required property 'query'; unexpected property 'q'

T1's turn 2, `{"customer": "C-104", ...}`, passes validation, for the reason step 6 gave. Its error will come from the record store.

*In the repo: `agent/loop.py::validate_call`.*

---

## The walk, part 2 — The wire: one tool call, end to end

Part 1 ended with a validated call inside the harness. Part 2 follows it across the two connections the harness holds. On one side is the **model API**: the harness sends the whole conversation over HTTP and receives the model's next turn. On the other side is the **tool server**: the harness sends one call over the Model Context Protocol and receives one result. The two speak different formats, and translating between them is the MCP client's job. Every message below is shown as it crosses the wire. Ids are shortened, and long strings are cut where marked `…`.

```mermaid
sequenceDiagram
    participant H as Harness
    participant P as Model API
    participant C as MCP client
    participant S as Tool server
    H->>P: POST /v1/messages (whole conversation)
    P-->>H: assistant turn: thinking, text, tool_use
    H->>C: call search_files {"query": "Lisbon"}
    C->>S: tools/call (one JSON line on stdin)
    S-->>C: result (one JSON line on stdout)
    C-->>H: tool_result block
    H->>P: POST /v1/messages (conversation + turn + result)
```

---

## Step 8 — The Messages API: the request and the response

> **Decided by:** harness (what is sent) and model (what comes back)

### Why

The runner does not walk the file to the specialist. They post it, and the mailroom runs on rules: one envelope per round, a fixed set of sections in a fixed order, a reply that states how it ended. The rules are what let a program, rather than a person, be the runner.

A hosted model is reached through the provider's **Messages API**. One HTTP request carries the system prompt, the tool declarations and the whole message list; one response carries the model's next turn as a list of **content blocks**, plus the stop reason and a count of the tokens used.

### Operation

$$
\texttt{POST /v1/messages}\;:\;\big(\text{model},\ \text{max\_tokens},\ s,\ D,\ \text{tool\_choice},\ m\big)\;\longmapsto\;\big(\text{content blocks},\ \text{stop\_reason},\ \text{usage}\big)
$$

### Terms

- **HTTP request** — a message to a web address: a method (`POST`), a path (`/v1/messages`), **headers** (name–value pairs: the key, the API version, the body's format), and a body, here JSON
- `x-api-key` — the header carrying the account's secret key; the harness reads it from the environment and never writes it into the conversation
- `anthropic-version` — the header naming the version of the API's rules the request follows (`2023-06-01`)
- `model` — which model answers; `max_tokens` — the most output tokens the turn may use, thinking included
- `system`, `tools`, `messages` — $s$, $D$ and $m$ from steps 1–2; `tools` holds the declarations with their `input_schema`
- `tool_choice` — whether the model may (`auto`), must, or must not call a tool; `disable_parallel_tool_use: true` limits it to at most one call per turn
- **content block** — one typed piece of a turn: `text`; `tool_use` (a call: `id`, `name`, `input`); `thinking` (the model's reasoning before acting, returned as a block when the model thinks)
- **adaptive thinking** — on current models, the model decides per turn how much to reason before answering; on by default on the models this chapter uses. The reasoning is billed as output tokens, and its block is returned with a `signature`, an encrypted copy, even when its visible text is empty
- `usage` — tokens counted for this call: `input_tokens`, `output_tokens`, and the prompt-cache counts (step 22)

### If removed

Without the fixed shape there is nothing for a program to send or parse. Two parts of the shape matter more than they look. Without the stop reason, the harness cannot tell a finished answer from a turn waiting for a tool, or from a turn cut off by `max_tokens`. Without the call's `id`, it cannot say which call a result belongs to (step 9).

### Example

T1, turn 1. The request, with the system prompt and declarations cut:

```json
{"model": "claude-sonnet-5-5",
 "max_tokens": 4096,
 "system": "You answer questions about Halden Supply's internal workspace. …",
 "tools": [{"name": "search_files", "description": "…", "input_schema": {…}},
           {"name": "query_records", …}, {"name": "calculate", …}],
 "tool_choice": {"type": "auto", "disable_parallel_tool_use": true},
 "messages": [
   {"role": "user",
    "content": "The note from the Lisbon visit names a customer. What is the total amount of that customer's open orders?"}]}
```

The response:

```json
{"id": "msg_01…", "type": "message", "role": "assistant", "model": "claude-sonnet-5-5",
 "content": [
   {"type": "thinking", "thinking": "", "signature": "EqQB…"},
   {"type": "text", "text": "I'll look for the Lisbon note first."},
   {"type": "tool_use", "id": "toolu_01A", "name": "search_files",
    "input": {"query": "Lisbon"}}],
 "stop_reason": "tool_use",
 "usage": {"input_tokens": …, "output_tokens": …}}
```

Three blocks. The thinking block's visible text is empty, which is this model's default display, but it is there and it is billed. Input tokens should come to about $c_0 \approx 840$ (step 3). Output tokens are about 40 visible, the text and the call, plus whatever the model spent thinking. The amount of thinking varies from turn to turn, and this chapter's arithmetic counts only visible tokens. Build Stage 5 prints the real `usage` for every call.

*In the repo: `agent/models.py::AnthropicModel.complete` builds the request body, sends it with Python's standard `urllib`, and turns the response into a `Turn`: the blocks, the stop reason, and the usage.*

---

## Step 9 — Returning the result: the whole history, sent again

> **Decided by:** harness
> **Trust boundary:** the tool's output enters the transcript here

### Why

The specialist keeps no notes between rounds. Each round they read the whole file afresh. So the runner, in the next envelope, sends everything again: the house rules, the request, the specialist's own last slip exactly as written, and the office's reply stapled behind it with a tag saying which slip it answers. If the runner retyped the specialist's slip, or left out the reasoning scribbled above it, the file would no longer be the one the specialist wrote. On current models, the mailroom checks.

The model API keeps no state between calls. It holds no conversation on the provider's side, apart from a cache that only makes repeated text cheaper (step 22). Each call is complete in itself. That is why the context grows every turn, and why step 22's arithmetic exists.

### Operation

$$
m_{k+1} \;=\; m_k \;\Vert\; \big(\texttt{assistant},\ \text{turn}_k \text{ exactly as received}\big) \;\Vert\; \big(\texttt{user},\ [\text{tool\_result}(\text{id}_k,\ r_k,\ e_k)]\big)
$$

### Terms

- $\text{turn}_k$ — every content block of the model's turn $k$, unchanged: thinking blocks (with their signatures), text and `tool_use`
- **tool_result** — the block that carries a result: `tool_use_id` (the `id` of the call it answers), `content` (the result, as text or a list of text blocks), and `is_error`
- $r_k$ — the result's content; $e_k$ — `is_error`: `true` when the content describes a failure, so the model knows the call did not succeed
- the ordering rules: every `tool_use` in a turn gets exactly one `tool_result`, and the results come first in the very next user message; a request that breaks either rule is rejected
- **stateless API** — the provider stores no conversation; everything the model should know on this call is in this request
- on current models, thinking blocks from earlier turns must be passed back unchanged, and new API accounts may not edit the context around them (earlier messages, the tools, the system prompt) in the middle of a conversation

### If removed

Leave out the assistant turn, and the model sees a result for a call it has no record of making. Leave out the `tool_use_id`, and with several calls in one turn the results cannot be matched. Drop or edit a thinking block, and current models reject the request. Leave out `is_error`, and an error message reads like data: the model may take "unknown field" as the answer.

### Example

T1, the request for turn 2. Everything from turn 1 is sent again, and two messages are added:

```json
"messages": [
  {"role": "user", "content": "The note from the Lisbon visit names a customer. …"},
  {"role": "assistant", "content": [
    {"type": "thinking", "thinking": "", "signature": "EqQB…"},
    {"type": "text", "text": "I'll look for the Lisbon note first."},
    {"type": "tool_use", "id": "toolu_01A", "name": "search_files", "input": {"query": "Lisbon"}}]},
  {"role": "user", "content": [
    {"type": "tool_result", "tool_use_id": "toolu_01A",
     "content": "notes/2026-10-14-lisbon-visit.md:3: Met Orla Foods (customer C-104) in Lisbon on the Q4 plan; they asked us to hold their open orders until the depot move.\npolicies/travel.md:7: Lisbon: per diem €95; book hotels through the travel desk."}]}]
```

The result is 236 characters, about 76 tokens. It contains a distractor: the travel policy also mentions Lisbon. Turn 2 will come back with a call the record store rejects, and the result that goes back for it carries the error flag:

```json
{"type": "tool_result", "tool_use_id": "toolu_01B",
 "content": "unknown field 'customer' in table 'orders'; fields are: order_id, customer_id, status, amount, currency, placed_on",
 "is_error": true}
```

*In the repo: `agent/loop.py::run_task` appends each turn and its results; `agent/mcp_client.py::to_tool_result` builds the block (step 13).*

---

## Step 10 — Why a protocol: what MCP standardises, and what it leaves open

### Why

A building with many specialists and many offices could let every pair agree its own slip format, so that each new office needs a new arrangement with every runner. Or the building can publish one set of courier rules: how a runner asks an office which forms it accepts, how a slip is written, how a reply comes back. Then a new office follows the rules once, and every runner can use it.

That is the integration problem. With $N$ agent programs and $M$ tools and no standard, each pairing needs its own code. With one, each side implements it once. The **Model Context Protocol** is that standard for tools and context, maintained since late 2025 under the Agentic AI Foundation, part of the Linux Foundation.

### Operation

$$
\text{integrations without a standard} \;=\; N \times M, \qquad \text{with one} \;=\; N + M
$$

| MCP standardises | MCP leaves to someone else |
|---|---|
| how a client asks a server what tools it has (`tools/list`, step 12) | which tool to call, and with what arguments: the model |
| how a call and its result are written (`tools/call`, step 13) | whether a call is safe or allowed: the host's consent rules, sandbox and credentials (steps 35–36) |
| the two error forms: protocol errors and tool errors (step 13) | whether a tool does what its description says: descriptions are self-reported and untrusted unless the server is trusted |
| transports: stdio for a local subprocess (step 11), Streamable HTTP for a remote server | how results are shown to a particular model: the client translates into that model API's format (step 13) |
| an authorisation framework for HTTP servers | conversation state: since July 2026 the protocol is stateless, and any state is the tool's own business |

### Terms

- $N$, $M$ — the numbers of agent programs and of tools
- **host** — the application that runs the agent (here, the harness); **client** — the part of the host that holds one connection to one server; **server** — a program that exposes tools (and, outside this chapter's use, read-only **resources** and templated **prompts**)
- **JSON-RPC 2.0** (JSON remote procedure call) — a small standard for requests and responses written in JSON, which MCP's messages follow (step 11)
- **transport** — how the messages physically travel between client and server
- **revision** — MCP versions are dates; the current one is `2026-07-28`, and the one before it, `2025-11-25`

### If removed

Without a protocol, the harness has three hand-written integrations here, and would need one more for every new tool and every new agent program. Every tool vendor would have to write a plugin for every agent product, and most would write none. The protocol removes that cost. It does not make a single call safer or better chosen. Treating "it speaks MCP" as a security property is a category error, and M9 returns to it.

### Example

T1's harness and its three tools: with MCP, one client (about 130 lines of code) and one server (`agent/mcp_server.py`). A second agent program, a different model's harness for instance, could use the same server unchanged. And because the server lists its own tools, the harness does not need the declarations built in: it reads them at start-up (step 12) and translates them for the model API (step 13).

*In the repo: `agent/mcp_client.py` (the client), `agent/mcp_server.py` (the server).*

---

## Step 11 — MCP over stdio: JSON-RPC, one message per line

> **Decided by:** harness

### Why

The local courier rules are simple. The runner keeps one office open by starting it up themselves. Slips go in through one slot and replies come out through another, one per line, each slip numbered so that its reply can be matched to it. Notes the office keeps for itself go out a third slot that nobody reads as a reply.

For a tool server on the same machine, MCP's **stdio** transport does exactly this. The client starts the server as a child process and writes messages to its standard input. The server writes its replies to standard output and its logs to standard error. Each message is one line of JSON.

### Operation

$$
\text{request} = \{\texttt{jsonrpc}: \texttt{"2.0"},\ \texttt{id},\ \texttt{method},\ \texttt{params}\}, \qquad \text{response} = \{\texttt{jsonrpc},\ \texttt{id},\ \texttt{result} \mid \texttt{error}\}
$$

$$
\text{notification} = \{\texttt{jsonrpc},\ \texttt{method},\ \texttt{params}\} \quad (\text{no id, no response})
$$

### Terms

- **subprocess** — a program started by another program, whose standard streams the parent holds
- **standard input / output / error** (stdin, stdout, stderr) — the three byte streams every process has; here, slips in, replies out, and logs
- **newline-delimited** — each message ends with a newline and contains none inside it, so "read one line" means "read one message"; JSON escapes any newline inside a string as `\n`, so this is always possible
- `id` — a number or string the client chooses, unique among its unanswered requests; the response carries the same one. It may not be `null`
- `method` — the operation, such as `tools/list`; `params` — its arguments, which in `2026-07-28` always include `_meta` (step 12)
- **error** — `{code, message, data}`; codes are integers, and the protocol reserves some, such as `-32602` for invalid parameters
- **notification** — a one-way message; the receiver must not answer it
- the rules on what may go where: the server writes nothing to stdout except protocol messages, logs go to stderr, and the server never sends a request of its own

### If removed

Without framing, a reader cannot tell where one message ends. Without ids, replies cannot be matched to requests. And if a server prints a single stray debugging line to stdout, the client's next read is not a protocol message, and the connection is broken. That third failure is the most common real bug in hand-written MCP servers.

### Example

T1's harness starts the server and writes its first line to the server's stdin:

```text
$ python agent/mcp_server.py --root agent_data      (started by the client, not by hand)
→ {"jsonrpc": "2.0", "id": 1, "method": "server/discover", "params": {"_meta": {"io.modelcontextprotocol/protocolVersion": "2026-07-28", "io.modelcontextprotocol/clientInfo": {"name": "minigpt-agent", "version": "1.0"}, "io.modelcontextprotocol/clientCapabilities": {}}}}
```

One line, no newline inside it. Step 12 explains every field and shows the reply.

*In the repo: `agent/mcp_client.py::MCPClient` (start, `_send`, `_read`, `close`); the server's loop is `agent/mcp_server.py::serve`.*

---

## Step 12 — Discovery: `tools/list`, metadata on every request, and the fallback for older servers

> **Decided by:** harness
> **Trust boundary:** the server's tool descriptions, written by whoever wrote the server, enter the model's context

### Why

Before carrying any slips, the runner asks the office two things: which versions of the courier rules it follows, and which forms it accepts. Every slip they then send restates the version of the rules it is written under and what the runner can handle, because the office keeps no record of earlier visits and treats each slip on its own.

That statelessness is new. Until the `2025-11-25` revision, a client opened a **session** with an `initialize` handshake, and every later request relied on what the handshake had agreed. The `2026-07-28` revision removed the handshake. Every request now carries the protocol version and the client's capabilities itself, in a reserved `_meta` field. Any server instance can then answer any request, which is what large deployments wanted. Many servers still in use speak the old revision. So a client that wants both probes first, and falls back to the old handshake if the probe fails.

### Operation

On every request:

$$
\texttt{params.\_meta} \;\ni\; \big(\texttt{io.modelcontextprotocol/protocolVersion},\ \ \texttt{io.modelcontextprotocol/clientCapabilities},\ \ \texttt{io.modelcontextprotocol/clientInfo}\big)
$$

Start-up, as a decision:

$$
\texttt{server/discover} \;\longrightarrow\; \begin{cases} \text{DiscoverResult} & \Rightarrow \text{modern: continue} \\ \text{UnsupportedProtocolVersionError } (-32022) & \Rightarrow \text{modern: retry with a version it lists} \\ \text{any other error, or no reply in time} & \Rightarrow \text{legacy: } \texttt{initialize},\ \texttt{notifications/initialized} \end{cases}
$$

$$
\text{then } \texttt{tools/list} \;\longrightarrow\; \{\texttt{resultType}: \texttt{"complete"},\ \texttt{tools}: [\{\texttt{name},\ \texttt{description},\ \texttt{inputSchema}\}, \dots],\ \texttt{nextCursor}?\}
$$

### Terms

- `_meta` — a reserved field for protocol metadata inside `params`; keys under the `io.modelcontextprotocol/` prefix belong to the protocol
- `protocolVersion` (required) — the revision this request is written in; `clientCapabilities` (required) — the optional protocol features the client supports, here none, `{}`; `clientInfo` (recommended) — the client's name and version, self-reported
- a request missing a required `_meta` field is rejected with `-32602`
- `server/discover` — the request that asks a server for its `supportedVersions`, its `capabilities` (which features it offers, such as `tools`), its self-reported `serverInfo`, and optional `instructions` for the model; servers must implement it, clients may skip it
- `resultType` — every successful result says what kind it is; `"complete"` means the request is done (another value asks the client for more input, which this chapter's tools never do)
- **modern / legacy** — revisions with per-request metadata (`2026-07-28` on) versus revisions with the `initialize` handshake (`2025-11-25` and earlier); a **dual-era** client handles both
- `initialize` — the legacy handshake: the client sends its protocol version, capabilities and info, the server replies with its own, and the client confirms with the notification `notifications/initialized`; the session's agreements then apply to every later request on that connection
- `inputSchema` — the server's name for what the model API calls `input_schema`: the same JSON Schema
- `nextCursor` — present when the list continues on another page; the client asks again with that cursor
- the descriptions are self-reported: the protocol tells clients to treat descriptions and other annotations as untrusted unless the server itself is trusted, because they are text a stranger wrote that the model will read

### If removed

Without per-request metadata, a modern server cannot know which revision a request follows and must reject it. Without the probe, a modern client talking to a legacy server fails in ways that depend on the server: an error, silence, or worse, a request processed under the old rules. Without the fallback, the client cannot use the many legacy servers still in use. And without `tools/list`, the harness has to carry hand-written declarations that drift from what the server actually does.

### Example

T1's server answers the probe from step 11:

```json
{"jsonrpc": "2.0", "id": 1, "result": {"resultType": "complete",
  "supportedVersions": ["2026-07-28"], "capabilities": {"tools": {}},
  "_meta": {"io.modelcontextprotocol/serverInfo": {"name": "halden-tools", "version": "1.0"}}}}
```

It is modern, so the client continues with `tools/list` (id 2, the same `_meta`), and the reply carries the three declarations of step 2. The first, in full:

```json
{"jsonrpc": "2.0", "id": 2, "result": {"resultType": "complete", "tools": [
  {"name": "search_files",
   "description": "Search the text files in the company workspace for a word or phrase. Returns up to 10 matching lines, each with its file path and line number. Matching ignores case.",
   "inputSchema": {"type": "object", "properties": {"query": {"type": "string", "description": "Word or phrase to find."}},
                   "required": ["query"], "additionalProperties": false}},
  {"name": "query_records", …}, {"name": "calculate", …}]}}
```

No `nextCursor`: three tools fit on one page. Started with `--legacy`, the same server behaves as a `2025-11-25` server. It answers `server/discover` with `-32601` (method not found), the client falls back to `initialize`, and the tool list that follows is identical.

*In the repo: `agent/mcp_client.py::MCPClient.connect` (the probe and the fallback), `list_tools`, `_meta`; the server side is `agent/mcp_server.py::handle`.*

---

## Step 13 — The call: `tools/call`, its result, two kinds of error, and the translation

> **Decided by:** harness

### Why

The runner carries the slip to the office in the courier rules' format and brings back the reply in the same format. But the specialist's file is laid out by a different set of rules, the mailroom's. So the runner copies each reply onto a page in the file's layout, tagged with the slip it answers. If the office rejected the slip as unreadable, the runner writes that on the page instead.

Two kinds of failure need to be told apart, because the specialist can fix one and not the other. A **tool execution error** is the office saying "I understood your slip, and it is wrong": a field that does not exist, a value out of range. The model can read that and try again, and the protocol says such errors belong inside the result, flagged `isError`. A **protocol error** is the courier system saying "this slip is not a valid request": an unknown tool, a malformed request. It comes back as a JSON-RPC `error` instead of a result.

### Operation

$$
\texttt{tools/call}\ \{\texttt{name},\ \texttt{arguments},\ \texttt{\_meta}\} \;\longrightarrow\; \begin{cases} \texttt{result}: \{\texttt{resultType},\ \texttt{content},\ \texttt{structuredContent}?,\ \texttt{isError}\} \\ \texttt{error}: \{\texttt{code},\ \texttt{message}\} \end{cases}
$$

$$
\text{to the model API:}\quad \text{tool\_result}\big(\text{id},\ \textstyle\bigoplus \text{text of } \texttt{content},\ \texttt{isError}\big), \qquad \text{protocol error} \;\mapsto\; \text{tool\_result}\big(\text{id},\ \text{``protocol error''} \Vert \text{message},\ \texttt{true}\big)
$$

$$
\text{and at start-up:}\quad \{\texttt{name},\ \texttt{description},\ \texttt{inputSchema}\} \;\mapsto\; \{\texttt{name},\ \texttt{description},\ \texttt{input\_schema}\}
$$

### Terms

- `arguments` — the call's input, exactly as the model wrote it in `tool_use.input`
- `content` — the result as a list of content items; here always text items, `{"type": "text", "text": …}`
- `structuredContent` — the same result as a JSON value, for programs rather than models; a server that sends it should also send the JSON as text in `content`
- `isError` — `true` for a tool execution error; the result is still a result
- $\bigoplus$ — joining the text items into one string, in order
- **translation** — the client's two mappings: server declarations into the model API's declarations (once, at start-up), and server results into `tool_result` blocks (every call)
- this harness hands protocol errors to the model as error results too, which the protocol permits; the alternative is ending the task, and the model can sometimes recover, for instance from an unknown tool name by choosing a declared one

### If removed

If the translation is wrong, the model API rejects the request, or the model reads a result that is not what the tool said. If the two kinds of error are confused, an execution error that ends the task throws away a recovery the model would have made in one turn. And a protocol error passed through as if it were data reads like a fact.

### Example

T1, turn 2 over the wire. The client sends:

```json
{"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "query_records",
  "arguments": {"table": "orders", "where": {"customer": "C-104", "status": "open"}}, "_meta": {…}}}
```

The server understood the request and rejects its content, so the answer is a result with the error flag, not a JSON-RPC error:

```json
{"jsonrpc": "2.0", "id": 4, "result": {"resultType": "complete", "isError": true, "content": [
  {"type": "text", "text": "unknown field 'customer' in table 'orders'; fields are: order_id, customer_id, status, amount, currency, placed_on"}]}}
```

The client translates it into the `tool_result` of step 9, with `is_error: true`: 114 characters, about 37 tokens. On turn 3 the model sends the corrected arguments, `{"table": "orders", "where": {"customer_id": "C-104", "status": "open"}}`, as request id 5, and the result carries the rows twice: as JSON text for the model and as `structuredContent` for programs.

```json
{"jsonrpc": "2.0", "id": 5, "result": {"resultType": "complete", "isError": false,
  "content": [{"type": "text", "text": "[{\"order_id\": \"O-2291\", \"customer_id\": \"C-104\", \"status\": \"open\", \"amount\": \"1250.00\", …}, …]"}],
  "structuredContent": [{"order_id": "O-2291", "amount": "1250.00", …},
                        {"order_id": "O-2318", "amount": "980.50", …},
                        {"order_id": "O-2402", "amount": "4312.25", …}]}}
```

Only the text goes into the `tool_result`: 398 characters, about 128 tokens, the largest result in T1. Had the model called a tool that does not exist, step 7's validation would have caught it before the server saw it. If one got through anyway, the server's protocol error (`-32602`, "Unknown tool") would reach the model as an error result.

*In the repo: `agent/mcp_client.py::MCPClient.call_tool`, `to_api_tool`, `to_tool_result`.*

---

## Step 14 — The tool server: running three tools without trusting their arguments

> **Trust boundary:** the files and records are text written by whoever wrote them; this step reads them out to the model

### Why

The office does not take the slip on trust. A request to read a file is checked against the cabinets the office is allowed to open. Arithmetic is done on an adding machine, not by running whatever was written on the slip. A records query is answered from a fixed list of columns, never by pasting the slip's text into the database's own command language. The office also does not read the documents it hands back. Whatever a file says, the office copies it out faithfully, instructions included.

That last point is the boundary this step flags. Everything a tool returns comes from the world: files someone wrote, records someone entered. It goes into the model's context unexamined. All three tools here are read-only, so no call can change anything. A tool that could write, send or delete would carry the **Side effect** flag, and M9 is about what that adds.

### Operation

$$
\texttt{search\_files}(q) = \big[\,(p, i, \ell) : p \in \text{files under the root},\ \ q \subseteq_{\text{case-insensitive}} \ell_i(p)\,\big]_{\le 10}, \quad \text{sorted by } (p, i)
$$

$$
\texttt{calculate}(e) = \operatorname{eval}_{\text{decimal}}\big(\operatorname{parse}_{\{+,-,\times,/,(\,)\}}(e)\big), \qquad \texttt{query\_records}(t, w, f) = \texttt{SELECT } f \texttt{ FROM } t \texttt{ WHERE } \textstyle\bigwedge_{k \in w} k = {?}
$$

### Terms

- **root** — the one folder the search may read; every path is resolved to its real location and refused if it falls outside, so `../` and links that point elsewhere get nowhere
- $(p, i, \ell)$ — a hit: the file's path, the line number, and the line's text
- $\operatorname{parse}_{\{\dots\}}$ — a parser that accepts only numbers, the four operators, parentheses and a leading minus; anything else is an error, and no part of the input is ever run as code
- **decimal arithmetic** — exact base-ten arithmetic, so that $0.1 + 0.2 = 0.3$ and money adds up to the cent (binary floating point gives $0.30000000000000004$)
- $t$ — the table, one of two; $w$ — the filter, field → value; $f$ — the fields to return
- **SQL** (Structured Query Language) — the command language of the record store, here SQLite (a database library in Python's standard library)
- ${?}$ — a **parameter**: the value is passed to the database separately from the command, so no value can change what the command does; field and table names are checked against the table's real columns before the command is built
- read-only — none of the three tools can change a file or a record

### If removed

Each check closes a door. Without the root check, `search_files("../")` style requests read anything the process can. Without the parser, a "calculator" that hands the expression to Python's `eval` runs any code the model writes, or any code a file convinces the model to write. Without parameters and column checks, a filter value like `x' OR '1'='1` returns every row, and worse is possible: the classic injection into a database, with the model as the typist. Without the error that names the valid fields, turn 2 of T1 is a dead end instead of a one-turn detour.

### Example

T1's three executions on the server. Turn 1, `search_files("Lisbon")`: 24 files under the root are scanned, and two lines match, returned in path order, the visit note before the travel policy. Turn 3, `query_records`: the table is `orders`; `customer_id` and `status` are checked against its six columns; the command `SELECT * FROM orders WHERE customer_id = ? AND status = ?` runs with the values `C-104` and `open`. It returns three rows. The customer's shipped orders are excluded by the status filter. Turn 4, `calculate("1250.00 + 980.50 + 4312.25")`: parsed into two additions, each done in decimal, giving `6542.75`, exactly.

*In the repo: `agent/tools.py::search_files`, `calculate`, `query_records`, `ToolError`; `agent/mcp_server.py::handle` routes calls to them and turns a `ToolError` into an `isError` result.*

---

## The walk, part 3 — The loop: from one turn to a finished task

Parts 1 and 2 followed one turn. Part 3 runs all five. The loop itself is a few lines of logic. Most of this part is about what surrounds it: the rule that makes it an agent, the limits that stop it, what it does with a failure, how it knows whether it succeeded, the one interface that lets any model sit inside it, and the evidence that these choices move results as much as the choice of model does.

```mermaid
stateDiagram-v2
    [*] --> CallModel
    CallModel --> RunTools: stop reason tool_use
    CallModel --> Answered: stop reason end_turn
    CallModel --> Cut: stop reason max_tokens
    RunTools --> CallModel: append turn and results
    RunTools --> OverBudget: a limit is reached
    Answered --> Checked
    Cut --> Checked
    OverBudget --> Checked
    Checked --> [*]
```

---

## Step 15 — The loop: call, run, append, repeat, stop

> **Decided by:** model (what to do next, and when it is done); harness (everything else)

### Why

This is the runner's whole routine. Post the file. Read the reply. If it is a memo, the job is over. If it is a slip, check it, carry it, bring back the answer, staple the slip and the answer into the file, and post the file again. The routine never decides anything about the job itself. It only carries things and keeps the file in order. Every decision about the job is the specialist's.

The simpler design is a fixed number of rounds: always three calls, say. It fails on every task that needs a different number, and nobody knows in advance how many a task needs. T1 needs five because the model got a field name wrong. The loop ends when the model says it is finished, or when a limit is reached (step 17).

### Operation

1. $m \leftarrow [(\texttt{user}, q)]$, $k \leftarrow 1$.
2. $\text{turn}_k \leftarrow \text{model}(s, D, m)$; append $(\texttt{assistant}, \text{turn}_k)$ to $m$ exactly as received (step 9).
3. If the stop reason is `end_turn`: the final text is the answer; stop. If it is `max_tokens`: stop, recorded as cut off.
4. For each `tool_use` in $\text{turn}_k$: validate it (step 7); if valid, call the tool (step 13); either way, make one `tool_result`.
5. Append $(\texttt{user}, [\text{tool\_results}])$ to $m$; check the limits (step 17); $k \leftarrow k + 1$; go to 2.

The context the model reads on call $k$ is the first context plus everything appended since:

$$
x_k \;=\; c_0 + \sum_{j<k} \Delta_j, \qquad \Delta_j = a_j + r_j
$$

### Terms

- $k$ — the turn number; one turn is one call to the model
- $x_k$ — the input tokens of call $k$
- $c_0$ — the first context, about 840 tokens (step 3)
- $a_j$ — the visible tokens of the model's turn $j$ as it sits in the history: its text plus its `tool_use` block, about 22 tokens for the block's name, id and markers plus the arguments `[ESTIMATE]`
- $r_j$ — the tokens of the result for turn $j$: its content plus about 10 for the `tool_result` wrapper `[ESTIMATE]`
- $\Delta_j$ — how much turn $j$ adds to every later call's input
- **trace** — the record the harness keeps of every turn: the blocks, the calls, the results, the timings, the token counts; the trial reports (step 30) and the classifier (step 31) read it

### If removed

Without the loop there is one call, and the model's first `tool_use` is never answered: a chat model that asks for a tool and then waits forever. Without step 3's distinction, a turn cut off by `max_tokens` is taken as a final answer. Without the history appended exactly as received (step 9), the second call is rejected.

### Example

T1 from start to finish. Token counts are visible tokens only, at $\rho = 3.1$, with the wrapper estimates above `[ESTIMATE]`:

| turn $k$ | model writes | $a_k$ | the tool returns | $r_k$ | $\Delta_k$ | input $x_k$ |
|---:|---|---:|---|---:|---:|---:|
| 1 | "I'll look for the Lisbon note first." + `search_files {"query": "Lisbon"}` | 40 | 2 lines: the visit note, the travel policy | 86 | 126 | 840 |
| 2 | "The note names Orla Foods, C-104. Now its open orders." + `query_records`, field `customer` | 61 | error: unknown field; the valid fields | 47 | 108 | 966 |
| 3 | "The field is customer_id; retrying." + `query_records`, field `customer_id` | 56 | 3 rows, 398 characters | 138 | 194 | 1,074 |
| 4 | "Three open orders; adding them." + `calculate("1250.00 + 980.50 + 4312.25")` | 46 | `6542.75` | 12 | 58 | 1,268 |
| 5 | "Orla Foods (C-104) has three open orders totalling €6,542.75." + `ANSWER: 6542.75` | 25 | — | — | — | 1,326 |
| **total** | | **228** | | | | **5,474** |

Five calls read 5,474 input tokens between them, against 228 tokens of visible output. On Sonnet 5.5 at \$2 per million input tokens and \$10 per million output tokens that is $5{,}474 \times 2 \times 10^{-6} + 228 \times 10 \times 10^{-6} = \$0.01095 + \$0.00228 = \$0.0132$ per run, before thinking tokens and before caching. The first context, re-read five times, accounts for $5 \times 840 = 4{,}200$ of the 5,474. Step 22 turns that observation into a formula.

*In the repo: `agent/loop.py::run_task` (the loop) and `Trace` (the record it writes).*

---

## Step 16 — The boundary, formally: who chooses the next action

> **Decided by:** this step defines the flag

### Why

The test of whether the specialist is really doing the job is simple: who decides what happens next? If the runner follows a script — first fetch the file, then fetch the orders, then add them up — and asks the specialist only to fill in blanks, then the script is doing the job, and the specialist is a clerk. If the specialist decides, after reading each reply, which office to send to next or whether the job is done, then the specialist is doing the job. The number of rounds is then not known until it is over.

The boundary matters because the two arrangements fail differently. A script fails the same way every time, and its failures can be tested in advance. A specialist who chooses fails in ways that compound over rounds (Part 5), can be steered by what the replies say (M9), and can recover from a bad reply (step 18), which a script cannot. "Uses a model" puts all of these in one bin. "Who chooses the next action" separates them by the arithmetic and the risk that apply to them.

### Operation

A system is an **agent** when all four hold:

1. **The model selects the action.** At each turn, which tool is called, with what arguments, or whether to stop, is determined by the model's output rather than by the program's code.
2. **Selection is conditioned on observations.** The choice at turn $k$ depends on what earlier actions returned: $a_k \sim \pi(\cdot \mid x, a_{<k}, s_{<k})$.
3. **The number of turns is not fixed in advance.** It depends on the observations; the program sets only an upper limit.
4. **The model decides when the task is done**, subject to that limit.

### Terms

- **action** — a tool call or a final answer; **observation** — a tool's result (step 5's refresher)
- $\pi(\cdot \mid \dots)$ — the model as a distribution over its next output given its context
- **workflow** — a system in which the program's code fixes the sequence of model calls and tool calls; it fails condition 1 (and usually 3)
- **retrieval pipeline** (retrieval-augmented generation, M10) — a fixed workflow of two stages: search, then one model call with the results pasted in
- **augmented model** — a model with tools available; one tool call per request makes it at most a one-turn agent, failing condition 3 in every sense that matters
- these four conditions are this chapter's definition. In use, "agent" means anything from a chatbot to an autonomous system. Some practitioners use a broader umbrella, "agentic systems", with workflows and agents as its two kinds. The four conditions correspond to the second kind, and to the short definition "a model running tools in a loop toward a goal"

### If removed

Without a definition, the reliability arithmetic of Part 5 gets applied to systems it does not describe, and the other way round. A fixed two-stage retrieval pipeline does not compound errors over turns. It has exactly two places to fail, both testable. Security claims also misfire. A retrieval pipeline that pastes a poisoned document into a model with no tools can be made to say something wrong. It cannot be made to do something, because it has nothing to do it with.

### Example

T1, against the four conditions. (1) The model chose `search_files` over the other two tools. (2) Turn 3's corrected query exists because of turn 2's error. (3) Five turns; had the note named two customers, there would have been more, and nothing in the program says how many. (4) The model ended the task by writing `ANSWER:`. All four hold: an agent.

T1 as a retrieval pipeline: the program searches for "Lisbon", pastes the two lines in, and asks once. The model sees the customer's name and nothing about its orders, and it has no way to ask. It answers "unknown" or guesses. T1 as a workflow: the program searches, has the model pull out the customer id, queries the orders itself, sums them itself, and has the model write the sentence. That workflow solves T1 every time. It also solves nothing else: the next task in the set asks a question of a different shape, and the script has no branch for it. That trade is the whole argument between workflows and agents, and Part 5 prices it.

*In the repo: no function; `agent/loop.py::run_task` satisfies conditions 1–4 and enforces the limit of condition 3.*

---

## Step 17 — Stopping and budgets

> **Decided by:** harness

### Why

A specialist may never write the memo. They might keep sending the same slip to the same office, or chase every lead in the building, while the runner's legs and the client's bill keep running. So the runner carries a card with limits: so many rounds, so much paper, so much money, so long on the clock. When a limit is reached, the job stops and is recorded as unfinished. The runner never writes a memo in the specialist's name.

The simpler design trusts the model to stop. Frontier models usually do. But "usually" over thousands of runs means some never end. Each of those costs money with every turn, because every turn re-reads the growing file (step 15).

### Operation

$$
\text{stop if}\quad \text{stop\_reason} = \texttt{end\_turn} \;\vee\; k > K_{\max} \;\vee\; \textstyle\sum_k x_k > B_{\text{tok}} \;\vee\; \text{cost} > B_{\$} \;\vee\; t > B_t \;\vee\; \text{the same call } n_{\text{rep}} \text{ times}
$$

### Terms

- $K_{\max}$ — the most turns allowed; this harness's default is 12
- $B_{\text{tok}}$ — the most input tokens summed over all calls; default 60,000
- $B_{\$}$ — the most money per task, from the token counts and the model's prices; default \$0.25
- $B_t$ — wall-clock limits: 10 seconds per tool call, 180 seconds per task
- $n_{\text{rep}}$ — the number of identical consecutive calls (same tool, same arguments) treated as a loop; default 3
- **stop reason of the task** — recorded in the trace: `answered`, `cut off`, `turn limit`, `token budget`, `cost budget`, `timeout`, `repeated call`. Only `answered` produces an answer for the checker; every other reason is a failure with a cause

### If removed

Without limits, a model that keeps retrying a failing call burns money until someone notices. Without the repeated-call check, the turn limit eventually catches the loop, but only after twelve turns of input that grows every round. Without the recorded reason, a run that hit a limit is indistinguishable in the results from one that answered wrongly. Those are different defects with different fixes.

### Example

T1 used 5 of its 12 turns, 5,474 of its 60,000 tokens, and \$0.013 of its \$0.25. Every limit had at least 2.4× headroom; the tightest was turns. The run that limits exist for: a model that repeats turn 2's call, `{"customer": "C-104", …}`, three times in a row, each time getting the same error back and adding the same 108 tokens. The third identical call, on turn 4, ends the task with reason `repeated call`, after $840 + 966 + 1{,}074 + 1{,}182 = 4{,}062$ input tokens. Without the check it runs to the turn limit, reading $x_k = 966 + 108\,(k-2)$ on each call from the second on: $840 + \sum_{k=2}^{12}\big(966 + 108\,(k-2)\big) = 840 + 10{,}626 + 5{,}940 = 17{,}406$ input tokens, 4.3 times as many, to fail the same way.

*In the repo: `agent/loop.py::Budget` (the limits) and the checks inside `run_task`.*

---

## Step 18 — Errors as observations: the recovery the simple arithmetic ignores

> **Decided by:** model (how to respond to the error); harness (that the error reaches it)

### Why

When an office returns a slip with "no such box on this form; the boxes are: …", the specialist does not have to start over or give up. They read the note and fill in a new slip. That is cheap, one round, and it is possible only because two things happened. The office's note said exactly what was wrong. And the runner brought the note back instead of abandoning the job.

Here the simple arithmetic of Part 5 meets the real thing. If every step must succeed for the task to succeed, then a wrong step is fatal. But a wrong step whose failure is visible, and comes back with a diagnosis, is a detour instead. How often steps fail matters less than how often their failures go unnoticed.

### Operation

$$
\text{turn } k \text{ fails visibly} \;\Rightarrow\; s_k = \text{error}(\text{diagnosis}) \;\Rightarrow\; a_{k+1} \sim \pi(\cdot \mid \dots, a_k, s_k)
$$

$$
P(\text{the task survives step } k) \;=\; p_k \;+\; (1 - p_k)\, d_k\, q_k
$$

### Terms

- $p_k$ — the probability that step $k$ is right the first time
- $d_k$ — the probability that, when it is wrong, the failure is **visible**: it comes back flagged as an error, or as a result the model can recognise as wrong
- $q_k$ — the probability that the model, given the diagnosis, gets it right on the retry
- **silent failure** — a wrong step whose result looks like a normal result: a query on a misspelled field that returns no rows instead of an error, a search that returns the wrong file's line. Here $d_k = 0$, and the model carries the error forward as fact
- **diagnosis** — what the error says about how to fix the call; "unknown field 'customer'; fields are: …" makes the fix a copy, "invalid request" makes it a guess

### If removed

If errors end the task, every visible error costs a whole task, and the agent's reliability falls to the product of first-try successes (step 28). If errors come back without a diagnosis, the model guesses, sometimes repeatedly, and step 17's loop check fires. If tools fail silently, nothing in the loop knows anything went wrong. Silent failures are the dangerous kind, and the tool server's design is the main defence against them.

### Example

T1, turn 2: $p_2$ was not 1, and the model guessed the field name. Because the record store refuses unknown fields instead of matching nothing, the failure was visible ($d_2 = 1$). Because the error named the six valid fields, the retry was a copy ($q_2 \approx 1$). The cost was one extra call, which read 966 input tokens, plus 108 tokens of growth carried into each of the three later calls, 324 more. A run that got the field right first time reads $840 + 966 + 1{,}160 + 1{,}218 = 4{,}184$ tokens over four calls, so the detour cost $5{,}474 - 4{,}184 = 1{,}290$ tokens, 24% of the run. Had the store returned an empty list instead, the model would most likely have answered that the customer has no open orders, and `ANSWER: 0` is a wrong answer that looks like a finished task. Step 29 puts numbers on $p$, $d$ and $q$.

*In the repo: `agent/tools.py::query_records` raises a `ToolError` naming the valid fields; `agent/mcp_server.py::handle` returns it as an `isError` result; `agent/loop.py::run_task` passes it to the model instead of stopping.*

---

## Step 19 — Checking the outcome: the world, not the claim

### Why

When the memo comes out, the client could take its word. "Done; the total is €6,542.75" is exactly what a memo says whether or not the number is right. So the auditor ignores the memo's confidence. They go to the records, add up the customer's open orders themselves, and compare. For a job that changed something, they inspect what was changed.

The simpler design takes the agent's final message as the result, or asks another model whether the message looks right. Both measure what the agent said rather than what is true. An agent that says it succeeded is the most common kind of failed agent, because the training that makes models helpful also makes them report success. Using a model as the judge has its own measurable biases, and evaluating such judges is M7's subject. Here the checker is exact.

### Operation

$$
\text{pass} \;\iff\; \text{stop reason} = \texttt{answered} \;\wedge\; \big|\,\operatorname{parse}(\text{ANSWER line}) - \operatorname{truth}(\text{store})\,\big| \le \varepsilon
$$

### Terms

- $\operatorname{truth}(\text{store})$ — the correct value, computed from the records when the check runs, never typed in by hand: for T1, the sum of `amount` over orders with `customer_id` = `C-104` and `status` = `open`
- $\operatorname{parse}$ — reads the last line beginning `ANSWER:`; removes the currency sign and thousands separators; reads a decimal number. No such line means no answer, which fails
- $\varepsilon$ — the tolerance: half a cent, 0.005, for money
- **checker** (also **verifier**, **grader**) — the code that decides pass or fail from the world's state
- **state check** — for tasks whose tools change things, comparing the final state of the records with the expected state, which is how benchmarks of customer-service agents grade them
- **ground truth** — the right answer as established independently of the system being tested

### If removed

Without an independent check, reliability is whatever the agent claims. Both ways of getting it wrong would count as successes: a wrong total stated confidently, and a run that ended on a limit (step 17) but whose last message sounded final. A check against a value typed in by hand breaks silently when the data changes. A check that reads the whole memo, instead of one line in a fixed format, can be passed by a memo that lists several numbers. That is the reward-hacking pattern M4 documented, and here it would corrupt the measurement.

### Example

T1's check. The truth, recomputed from the store: $1{,}250.00 + 980.50 + 4{,}312.25 = 6{,}542.75$. The final turn's last line, `ANSWER: 6542.75`, parses to $6{,}542.75$, a difference of 0: pass. The near misses the checker must reject: `ANSWER: 6542.7`, a difference of 0.05, fails. `ANSWER: 8582.75` fails: that is the total with the customer's shipped order O-1877, €2,040.00, wrongly included. A final message stating the right number in prose but with no `ANSWER:` line fails too. The task's format was part of the task.

*In the repo: `agent/tasks.py::check` and each task's `truth` function, computed from the seeded store.*

---

## Step 20 — One interface, three models

### Why

A runner who can work with only one specialist cannot be tested without that specialist in the room, cannot be trained without paying them, and cannot tell whether a failed job was the specialist's fault or the runner's. So the runner's routine talks to a seat, not to a person: any specialist who reads the file and writes slips or memos in the standard layout can sit there. Then three can take turns. A real one, for the measurements. An actor who reads from a script, for rehearsing the routine. And an untrained apprentice, to see what training is worth.

### Operation

$$
\operatorname{complete}\big(s,\ m,\ D\big) \;\longrightarrow\; \operatorname{Turn}\big(\text{blocks},\ \text{stop\_reason},\ \text{usage}\big)
$$

| implementation | what `complete` does | used for |
|---|---|---|
| `AnthropicModel` | builds the request of step 8, sends it, returns the response's blocks | the measurements (build Stages 5–7) |
| `ScriptedModel` | returns the next turn from a fixed list; can be made random, with a set chance of a wrong step | testing the harness without a network or money (Stages 3–6) |
| `MiniGPTModel` | renders the conversation in the step 3 template, samples from the course's own model, optionally under step 6's mask, parses the output into blocks | exercise 4: the untrained case (Stage 7) |

### Terms

- **interface** — the one method every model implementation provides, with fixed inputs and outputs; the harness calls only this
- $\operatorname{Turn}$ — the harness's own record of a model turn: the content blocks in the model API's format (step 8), which this harness uses as its internal format for every model, the stop reason, and the token usage
- **adapter** — an implementation that translates between the interface and one particular model or API
- **scripted model** — a stand-in that replays prepared turns; deterministic, free and offline, so a test fails only when the harness does

### If removed

Without the interface, the harness is welded to one vendor's API. Every test then needs a network connection, a key and money, and runs differently each time. No failure can be attributed: if the loop fails with the hosted model, there is nothing to swap in to learn whether the loop or the model was at fault. Exercise 4's comparison, the same harness with a different model, would need a second harness.

### Example

T1 three ways. `ScriptedModel` replays the five turns of step 15 exactly and passes step 19's check every time, deterministically. That proves the loop, the client, the server and the checker work, and costs nothing. `AnthropicModel` on Sonnet 5.5 produces its own five, or four, or six turns, and costs about \$0.013. `MiniGPTModel` renders step 3's text and lets the course's model write after `Response:`. What it writes is build Stage 7's measurement.

*In the repo: `agent/models.py::Model` (the interface), `Turn`, `AnthropicModel`; `agent/scripted.py::ScriptedModel`; `agent/minigpt_model.py::MiniGPTModel`.*

---

## Step 21 — Why the harness often decides the score

### Why

Two runners can serve the same specialist and get very different results. One staples the replies in order and keeps the file tidy. The other loses pages, posts ambiguous request forms, and gives up at the first returned slip. Everything the specialist sees and every recovery they are allowed to make passes through the runner. So the runner sets the ceiling on what the specialist can achieve.

That is the measured situation. The harness controls six things the model never sees directly:
- **what goes in the context** (Part 4);
- **how tools are described** (step 2);
- **what errors say** (step 18);
- **whether failures are retried** (step 18);
- **when to stop** (step 17);
- **whether the result is checked** (step 19).

Changing any of these changes the score without changing the model. A published number for "model X on benchmark Y" is a number for model X inside some harness, and the harness is often not disclosed.

### Operation

$$
\text{score} \;=\; f(\text{model},\ \text{harness},\ \text{task set}), \qquad f \text{ not separable: } \Delta_{\text{harness}} \text{ and } \Delta_{\text{model}} \text{ are of comparable size}
$$

| what was held fixed | what changed | effect `[vendor and third-party measurements; see Sources]` |
|---|---|---|
| model (Claude Opus 4.5), benchmark (SWE-bench Pro) | a standardised harness → the vendor's own coding harness | 45.9% → 55.4% |
| model, benchmark (Terminal-Bench 2) | harness only | 69.7% → 77.0% |
| models, benchmark (SWE-bench Verified) | harness only, third-party monitoring | up to 11 points (one model) and 15 points (another) |
| model, benchmark (a coding benchmark) | a tool rewritten to take absolute file paths instead of relative ones | the model's file-path mistakes disappeared (reported qualitatively) |

### Terms

- **benchmark** — a fixed set of tasks with a checker, used to compare systems; **SWE-bench Pro** and **SWE-bench Verified** are sets of real software-repository issues checked by the repositories' tests; **Terminal-Bench** is a set of command-line tasks
- **harness** (scaffold) — as in the system section; here, everything in the agent that is not the model's weights
- $\Delta_{\text{harness}}$, $\Delta_{\text{model}}$ — the change in score from changing one while holding the other fixed
- **not separable** — the effect of a harness depends on the model: a scaffold that helps one model can do nothing for, or hurt, another

### If removed

Without this, published comparisons are read as model comparisons. A team then switches models to gain three points while its own harness is leaving ten on the table. Or it credits a model upgrade with a gain that came from a harness change made the same week. Because the harness is the part a team controls, it is also usually the cheaper lever.

### Example

T1's own harness effect, from step 2's declaration defect. List each table's fields in the `query_records` description: 121 more characters, about 39 more tokens on every call. The model no longer guesses the field name, so turn 2 disappears. The run becomes four calls instead of five:

| | calls | first context | input tokens, all calls | visible output | cost on Sonnet 5.5 |
|---|---:|---:|---:|---:|---:|
| as declared (step 15) | 5 | 840 | 5,474 | 228 | \$0.0132 |
| fields listed in the description | 4 | 879 | $879 + 1{,}005 + 1{,}205 + 1{,}263 = 4{,}352$ | 173 | \$0.0104 |

A longer declaration made the run 20% cheaper in input tokens. More importantly, it removed a step at which the run could fail. It is a one-line change to the harness, with no change to the model. Build Stage 6 can measure it on the full task set with `--describe-fields`.

*In the repo: `agent/tools.py::tool_specs(describe_fields=…)`; `agent/trials.py --describe-fields`.*

---

## The walk, part 4 — Context and memory

The loop's one resource is the context. Every turn adds to it (step 15). Every call re-reads all of it (step 9). It costs money in proportion to its length. Beyond some length, the model also uses it worse. Part 4 prices the growth, names the ways it degrades the model, and goes through the four things a harness can do about it: shrink it, move it elsewhere, avoid filling it, and split it across several agents.

```mermaid
flowchart LR
    G[Context grows<br/>every turn] --> C[Cost: quadratic<br/>in turns]
    G --> R[Quality: degrades<br/>with length]
    C --> K[Prompt caching]
    R --> P[Compaction and<br/>clearing old results]
    R --> M[External memory]
    R --> J[Fetch only when needed]
    R --> S[Sub-agents with<br/>their own contexts]
```

---

> **Refresher — from M5 step 33: prefix caching.** A model's forward pass over a prompt stores, for every token, the keys and values its attention layers computed (the key–value cache of M2 §7). Two requests that begin with the same tokens compute the same keys and values for that shared beginning. A server can therefore keep those cache blocks, indexed by a hash of their content, and reuse them for the next request with the same prefix, skipping that part of the prompt's processing. M5 measured fewer passes and a lower time to first token with prefix caching on. A hit needs the prefix to match token for token: one changed token early on changes every block after it.

## Step 22 — The context grows: tokens and cost over K calls, with and without caching

> **Decided by:** harness

### Why

Every round, the specialist rereads the whole file from the first page. The file gets one slip and one reply thicker each round. So round $k$ costs the first file plus everything stapled on since. The total reading over a job grows faster than the number of rounds: double the rounds and the reading roughly quadruples.

The mailroom offers a discount. Pages it has seen in the last few minutes, in exactly the same order from the first page, are cheaper to read again: the provider keeps the model's internal work on them from the previous call (the refresher's cached keys and values) instead of recomputing it. This is **prompt caching**. It suits the loop well, because each call's context is the previous call's context plus a little more at the end.

### Operation

Uncached, with each turn adding $\Delta$ tokens:

$$
T_{\text{in}}(K) \;=\; \sum_{k=1}^{K} x_k \;=\; \sum_{k=1}^{K} \big(c_0 + (k-1)\,\Delta\big)
$$

Cached, when each call reads the previous call's whole input from the cache and writes only the new tail:

$$
\frac{\text{input cost}}{p} \;=\; \underbrace{w\,c_0}_{\text{call 1 writes}} \;+\; \sum_{k=2}^{K}\Big(\underbrace{r\,x_{k-1}}_{\text{reads}} \;+\; \underbrace{w\,\Delta}_{\text{writes}}\Big)
$$

**Guided derivation — close the last two steps.** Substituting $x_{k-1} = c_0 + (k-2)\Delta$ and summing each series gives the two results:

$$
T_{\text{in}}(K) \;=\; K\,c_0 \;+\; \Delta\,\frac{K(K-1)}{2}
$$

$$
\frac{\text{input cost}}{p} \;=\; w\,\big(c_0 + (K-1)\,\Delta\big) \;+\; r\,\Big((K-1)\,c_0 + \Delta\,\frac{(K-1)(K-2)}{2}\Big)
$$

In both, the term in $K^2$ comes from re-reading what earlier turns added. Caching multiplies it by $r$.

### Terms

- $K$ — the number of model calls in the task
- $x_k$ — the input tokens of call $k$ (step 15)
- $c_0$ — the first context; $\Delta$ — the tokens each turn adds (the turn plus its result), taken as constant here
- $T_{\text{in}}(K)$ — total input tokens over the task, uncached
- $p$ — the model's price per input token
- **prompt caching** — the provider stores its intermediate computation for a prefix of the context and reuses it when a later request begins with exactly the same tokens
- **prefix** — the context from its first token up to some point; a cache hit needs an identical prefix, so a timestamp in the system prompt, or a reordered tool list, defeats it
- **cache write** — the first time a prefix is stored; billed at $w = 1.25$ times the input price for a five-minute lifetime
- **cache read** — a later request that reuses it; billed at $r = 0.05$ times the input price on Sonnet 5.5 and Opus 5.5, and 0.1 on most other models
- **lifetime** — how long a cached prefix is kept: five minutes by default, reset by each use; a loop whose turns are further apart pays the write again
- the minimum cacheable prefix on Sonnet 5.5 is 512 tokens; shorter prefixes are not cached, without any error
- thinking tokens are left out here, as in steps 8 and 15

### If removed

Without this arithmetic, a team budgets an agent at "turns × cost of the first call" and is wrong by a factor that grows with the length of the task. Without caching, the quadratic term is paid in full, and long tasks become expensive mainly by re-reading old turns. Without an identical prefix, caching is billed and never pays: every call writes at 1.25 times the price and reads nothing.

### Example

T1, with the closed form and with step 15's actual per-turn numbers ($c_0 = 840$; $\Delta$ = 126, 108, 194, 58, mean 121.5; $K = 5$):

$$
T_{\text{in}}(5) \approx 5 \times 840 + 121.5 \times \frac{5 \times 4}{2} = 4{,}200 + 1{,}215 = 5{,}415 \qquad (\text{actual sum } 5{,}474)
$$

The closed form misses by 59 tokens, 1%, because the uneven $\Delta$s are not equal to their mean. Cached, from the actual turns: writes $1.25 \times (840 + 486) = 1{,}657.5$; reads $0.05 \times (840 + 966 + 1{,}074 + 1{,}268) = 207.4$; total 1,864.9 token-equivalents. On Sonnet 5.5 at \$2 per million that is \$0.0037 instead of \$0.0109: 66% less input cost. The first context of about 840 tokens clears the 512-token minimum, so it is cacheable.

T1 is short. The same formulas at longer horizons, with the same $c_0$ and $\Delta$:

| calls $K$ | uncached input tokens | uncached cost | cached token-equivalents | cached cost | ratio |
|---:|---:|---:|---:|---:|---:|
| 5 | 5,415 | \$0.011 | 1,862 | \$0.004 | 2.9× |
| 20 | 39,885 | \$0.080 | 5,772 | \$0.012 | 6.9× |
| 50 | 190,838 | \$0.382 | 17,694 | \$0.035 | 10.8× |

At 50 calls, uncached, 78% of the input is re-reading what earlier turns added: $121.5 \times 1{,}225 = 148{,}838$ of the 190,838. Caching is the difference between an agent whose cost grows with the square of its length and one whose cost grows roughly in proportion to it. And these $\Delta$s are T1's small results. A tool that returns whole files adds thousands of tokens per turn, not about 120.

*In the repo: `agent/models.py::AnthropicModel(cache=True)` adds the request's top-level cache marker. `agent/trials.py` reports `usage`'s cache-read and cache-write counts beside the plain input count.*

---

> **Refresher — from M2 §2: attention shares.** In each attention head, every position spreads exactly 100% of its attention over the positions before it: the softmax turns match scores into positive shares that sum to one. A relevant token gets a large share only by out-scoring every other token in the context. Adding tokens never adds attention. It only gives the existing total more places to go.

## Step 23 — Context rot and distraction

### Why

A thick file is not only expensive to read. It is harder to read well. A specialist who must find one line in a file of fifty pages, ten of which look almost like the line they need, misses it more often than one who reads a single page. The extra pages need not be wrong to cause this. Being there, and resembling the right page, is enough.

This is measured, not hypothetical. Across eighteen current models, tested on tasks held at a constant difficulty while only the input length grew, performance fell as input grew, and fell unevenly. It fell faster when the extra text contained **distractors**: passages similar to the relevant one but wrong. The degradation is called **context rot**. Why it happens is not established. One reading is that each relevant token must win a fixed attention budget (the refresher) against more competitors. That is a hypothesis, not a measured mechanism `[CONTESTED]`.

### Operation

$$
P(\text{correct use of fact } f \mid \text{context}) \text{ falls as } |x| \text{ grows, and falls faster as } \operatorname{sim}(\text{distractors}, f) \text{ grows}
$$

### Terms

- $|x|$ — the context's length in tokens
- **context window** — the most tokens a model accepts in one call (a million on the current large models); a hard limit, but rot sets in long before it
- **context rot** — the measured fall in how well a model uses its context as the context grows, at fixed task difficulty
- **distractor** — text close in meaning or form to the needed fact, but not it
- $\operatorname{sim}$ — how similar a distractor is to the fact; the closer, the worse
- **lost in the middle** — an earlier finding that facts placed in the middle of a long context were used worse than facts at its start or end; whether it still holds on current models is checked in M10

### If removed

An agent designed as if context were free gives every tool result in full, keeps every turn forever, and preloads everything it might need. It then works in testing, on short tasks, and degrades in production on long ones, where the context is longest. Nothing in its code changed, so nothing in its code points to the cause.

### Example

T1's context at call 5 holds 1,326 tokens, one distractor included: the travel-policy line that also mentions Lisbon. At this size it does no harm. The model read past it on turn 2. Now suppose `search_files` returned whole documents instead of lines, and the workspace held twenty memos about the Lisbon office. Turn 2 would read a context of tens of thousands of tokens, holding twenty near-matches for the one line that names the customer. Rot is a property of the tool's output format as much as of the model. Returning matching lines instead of files, and at most ten of them, is a context decision in the tool's design (step 14).

*In the repo: no function; the limits are `agent/tools.py::search_files` (lines, not files; at most 10) and `query_records` (at most 50 rows).*

---

## Step 24 — Compaction, and clearing old tool results

> **Decided by:** harness (when), model (what the summary keeps)

### Why

When the file gets too thick, the runner can replace its early pages with one summary page: what has been found, where it came from, what is still open, what comes next. The specialist then works from the summary and the recent pages. This is **compaction**. Its risk is obvious: a summary keeps what its writer thought mattered, and a fact the summary drops is gone. A lighter version removes only the bulkiest pages, the raw office replies already digested into the specialist's own notes, and leaves a stub saying "reply removed; ask again if needed". That is **clearing old tool results**.

On current hosted models there is a constraint. The model's reasoning blocks are signed over the conversation that preceded them (step 9). Editing earlier turns in place can invalidate every later reasoning block, and new accounts are not allowed to make such edits. A harness that compacts on its own side therefore starts a new conversation that carries the summary, instead of rewriting the old one. The providers also offer both operations on their own side, applied before the model reads the context, where they never invalidate reasoning blocks.

### Operation

$$
\text{if } x_{k} > \theta: \quad \sigma \leftarrow \text{model}\big(\text{"summarise: facts with sources, open questions, next step"} \mid m\big), \qquad m \leftarrow \big[(\texttt{user},\ q \,\Vert\, \sigma)\big]
$$

$$
\text{clearing:}\quad r_j \leftarrow \text{"[result cleared]"} \quad \text{for all results older than the last } n \text{ turns}
$$

### Terms

- $\theta$ — the threshold, in input tokens, at which the harness compacts
- $\sigma$ — the summary, written by the model in an extra call
- the new conversation keeps the task $q$ verbatim, and the system prompt and tools unchanged, so that nothing about the job itself is summarised away
- **compaction** — replacing history with a summary; **lossy**: whatever the summary omits is lost unless the agent can fetch it again
- **tool-result clearing** — replacing old results with a placeholder while keeping the calls, so the model knows what it asked and can ask again; safe for results that can be re-fetched, unsafe for ones that cannot (a result that changed since)
- **server-side context management** — the provider applies compaction or clearing to the request before the model reads it; the harness keeps its own full history unchanged
- compaction resets the cached prefix (step 22): the next call writes a new one

### If removed

Without either, a long task runs into the token budget (step 17), into rot (step 23), or into the context window itself, whichever comes first. With careless compaction, the agent loses the fact it needed, then either fetches it again (a wasted turn) or carries on without it. The second is worse, because a summary that says "found the three orders" without their amounts invites the model to answer without adding them.

### Example

T1, compacted for demonstration with $\theta = 1{,}200$: call 4 would read 1,268 tokens, so the harness compacts first. The model writes the summary, 223 characters, about 72 tokens:

> Found: the Lisbon note names Orla Foods, customer C-104. Orders fields: order_id, customer_id, status, amount, currency, placed_on. Open orders of C-104: O-2291 1250.00, O-2318 980.50, O-2402 4312.25. Next: add the amounts.

The new conversation starts at $840 + 72 + 10 = 922$ tokens. Calls 4 and 5 read 922 and 980 instead of 1,268 and 1,326, which saves $346 + 346 = 692$ tokens. The compaction call itself read about 1,298 tokens (the whole history plus the instruction) and wrote 72 output tokens, worth $72 \times 5 = 360$ input tokens at Sonnet 5.5's prices. It cost about 1,658, to save 692. **On a five-call task, compaction loses.** It pays only when many calls remain after it. Each later call saves about $x_k - 922$, which on a long task grows every turn.

A summary that kept the field names but dropped the amounts ("C-104 has three open orders") would have forced a fourth `query_records` call. A summary that dropped the field names too would have repeated turn 2's mistake.

*In the repo: `agent/loop.py::compact` (the summary call and the new conversation), used when `Budget.compact_at` is set; tested with the scripted model. The providers' server-side clearing is not built.*

---

## Step 25 — External memory

> **Trust boundary:** what was written to memory earlier, by this agent or by anything that steered it, re-enters the context

### Why

Some things the specialist learns are worth more than one job. That customer C-104 is Orla Foods, or that the orders table calls its customer field `customer_id`, will be needed again next week. So the specialist keeps a notebook outside the file: notes they write deliberately, and read back when a later job needs them. The notebook survives when the file is thrown away at the end of the job, or compacted in the middle of it.

### Operation

$$
\texttt{memory\_write}(\text{key}, \text{text}), \qquad \texttt{memory\_read}(\text{key}) \;\to\; \text{text}, \qquad \text{both exposed to the model as tools}
$$

### Terms

- **external memory** — storage outside the context that the agent reads and writes through tools, so it persists across compaction and across tasks; also called **structured note-taking**, or **agentic memory**
- **key** — a name for a note, such as a file name in a notes folder; hosted providers offer a memory tool of this kind, executed by the harness
- **stale memory** — a note that was true when written and is no longer: the customer was renamed, the field was renamed
- **memory poisoning** — an instruction or a falsehood that reached the agent once, for instance in a tool result, and was written into memory, where it now reaches every later task; one bad page becomes a permanent one

### If removed

Without memory, every task starts from nothing and rediscovers what earlier tasks learned, at the price of the turns they spent. With memory and no discipline about it, the agent trusts its notes over the world. The notes are its own words, so they read as more authoritative than a tool result, and that is exactly why poisoned or stale notes are dangerous.

### Example

After T1, a note worth keeping: "orders.customer_id is the customer field; C-104 = Orla Foods (from notes/2026-10-14-lisbon-visit.md)". A later task about Orla Foods' shipped orders, with the note in context, skips the search and the wrong-field detour. That is two of T1's turns, 234 of its tokens of growth, never spent. The same note becomes harmful if C-104 is later merged into another customer id. It is wrong, it reads as settled, and nothing marks it stale. Notes therefore carry their source, as this one does, so that they can be re-checked.

*In the repo: not built. Each of M8's tasks fits in one context.*

---

## Step 26 — Long-horizon structure: plans, checkpoints, fetching only what is needed

### Why

A job of several hundred rounds needs things a five-round job does not. A written plan, so the specialist does not lose the thread after compaction. A checkpoint after each stage, so a power cut at round 200 does not mean starting from round 1. And a habit of asking for the one page needed rather than having whole cabinets wheeled in, so the file stays thin.

The last habit, fetching **just in time** instead of preloading, has a number attached in T1.

### Operation

- **Plan file**: a to-do list the agent writes at the start and updates as it goes, kept in external memory and re-read after every compaction.
- **Checkpoint**: the harness saves the trace (step 15) after every turn; a task interrupted at turn $k$ resumes from the saved history, not from turn 1.
- **Just-in-time retrieval**: the tools return the slice asked for; nothing is preloaded into $c_0$ that a tool can fetch when needed.

$$
\text{preloaded: one call reading } c_0 + |\text{all data}| \qquad \text{versus} \qquad \text{just in time: } T_{\text{in}}(K) \text{ over } K \text{ calls}
$$

### Terms

- **long-horizon task** — one needing many turns, hours, or several contexts; where the measures of Parts 4 and 5 bind
- **plan file**, **checkpoint** — as above
- **just-in-time retrieval** — keeping references (file paths, record ids, queries) in the context and fetching the content only when a decision needs it
- **preloading** — putting all possibly relevant data in the first context, which is what a retrieval pipeline does (step 16)

### If removed

Without a plan, an agent that compacts tends to drift: the summary keeps facts and loses intentions. That failure is called **goal drift** (step 31). Without checkpoints, a long task that fails late repays its whole cost. Without just-in-time retrieval, the first context is the size of the data, which fails for a large workspace and suffers rot (step 23) for a small one.

### Example

T1 never loaded the workspace. It searched it. Preloading would mean the 24 files (14,890 characters), the 40 customers (3,725 as JSON) and the 320 orders (43,285) in the first context: 61,900 characters, roughly 20,000 tokens `[ESTIMATE]`, re-read on every call. That is one call of about 20,800 tokens if the model then answered at once, against T1's 5,474 over five calls. It would also put 320 order rows, 317 of them distractors, in front of the model. Just in time was about 3.8 times cheaper here. With a workspace a hundred times larger it is the only option, because the data no longer fits in the context window.

*In the repo: `agent/loop.py::run_task` writes the trace after every turn (`Trace.save`); the tools are just-in-time by design. Plan files are not built.*

---

## Step 27 — Sub-agents, and whether multi-agent is worth it `[CONTESTED]`

### Why

A big job can be given to several specialists in separate rooms. A lead specialist splits the job and sends each part to a colleague with a short brief. Each colleague works their part with their own runner and their own file, and sends back a one-page result. The lead never reads their files, only their results. Two things are gained. The parts can run at the same time. And each file stays thin: the colleague's hundred pages of searching never reach the lead. The cost is the briefs. Everything a colleague needs to know must fit in one, and whatever the lead knew but did not write down, the colleague does not know.

That cost is the whole argument, and the evidence is split by the shape of the task.

### Operation

$$
\text{tokens}_{\text{multi}} \;=\; T_{\text{lead}} + \sum_{i=1}^{n} T_{\text{sub},i}, \qquad \text{each } T_{\text{sub},i} \text{ starting from its own } c_0
$$

| | For multi-agent | Against |
|---|---|---|
| The argument | Breadth in parallel: independent sub-questions explored at once, each in a clean context, with only results returned to the lead | Context fragmentation: each agent acts on a partial picture, and decisions made separately on implicit assumptions conflict |
| The evidence | A vendor's research system: lead plus sub-agents scored 90.2% higher than one agent on the vendor's internal research evaluation, using about 15 times the tokens of a chat | A coding-agent vendor: multiple agents produced fragile systems, because decisions were dispersed and context could not be shared enough |
| Controlled study | On a parallelisable finance task, centralised coordination improved performance by about 81% | On sequential planning tasks, every multi-agent variant tested degraded performance, by 39% to 70%, and coordination turns grew faster than the number of agents |
| Where it fits | Read-heavy, decomposable work: research, broad search | Tightly coupled, write-heavy work: code, where each change depends on the others |

### Terms

- **sub-agent** — an agent started by another agent for one sub-task, with its own loop and its own context, returning a summary; from the parent's side, it is a tool whose execution is itself an agent
- **orchestrator–worker** (lead–sub-agent) — the common arrangement: one agent plans and delegates, several execute, the planner combines
- **multi-agent system** — several agents, each with its own context, cooperating on one task; the variants differ in who talks to whom
- **parallelisable task** — its parts do not depend on each other's results; **sequential task** — each part needs the previous part's output
- $T_{\text{lead}}$, $T_{\text{sub},i}$ — the token totals of the lead and of sub-agent $i$, each by step 22's arithmetic
- the token multiple matters for reading the evidence: part of a multi-agent gain can come from spending more compute on the task rather than from the arrangement itself, and the vendor evidence does not separate the two `[CONTESTED]`

### If removed

Without sub-agents, a single agent doing broad research holds every search's results in one context, and rot (step 23) sets in. With sub-agents applied to coupled work, the agents act on different assumptions: in the coding vendor's example, one builds a background in one visual style while another builds a character in a different one, and neither is wrong given its brief. The parent then has to reconcile work it never saw being done.

### Example

T1 split between sub-agents: a lead hands "find the customer named in the Lisbon note" to sub-agent A and, once A answers, hands "total the open orders of C-104" to sub-agent B. A takes two calls ($840 + 966$). B starts from its own first context. It has not seen what turn 2 taught about the field name, so it repeats the wrong-field detour: four calls, $840 + 948 + 1{,}142 + 1{,}200 = 4{,}130$. The lead takes three calls, about 2,800, to delegate twice and answer. That totals about 8,700 tokens `[ESTIMATE]`, 1.6 times T1's 5,474, for the same answer. The parts ran in sequence, because B needed A's result, so nothing ran in parallel. T1 is a sequential task, and the controlled study's result applies to it. A task of the other shape, "find every customer visited in October and total each one's open orders", has independent parts. It is where a lead with parallel sub-agents could pay for its tokens in elapsed time.

*In the repo: not built. The harness is a single agent; a sub-agent would be a tool whose implementation calls `agent/loop.py::run_task`.*

---

## The walk, part 5 — Reliability: why agents fail, and how to measure it

Part 3 ran T1 once and checked it. Part 5 asks what one run cannot answer: how often the agent succeeds, how that rate falls as tasks get longer, and why. It starts from the simplest model of failure, the product of per-step success rates, and derives it. Then it shows why real agents often beat that product and when they fall below it. Then it sets out how to measure reliability over repeated trials without fooling oneself, how to sort every failure by its cause, and what the result says about which kinds of task agents can be trusted with today.

```mermaid
flowchart LR
    P[Per-step accuracy p] --> B[Naive bound p to the n]
    B --> U[Raised by: recovery,<br/>several paths, task mix]
    B --> D[Lowered by: silent failures,<br/>self-conditioning, rot,<br/>irreversible actions]
    U --> O[Observed reliability]
    D --> O
    O --> M[Measured: pass@1, pass^k,<br/>with an interval]
    M --> C[Every failure classified]
    C --> W[Which task families work]
```

---

## Step 28 — The naive bound: n steps, each a chance to fail

### Why

A job in the sealed room takes several rounds, and each round the specialist writes one slip. Suppose a wrong slip ends the job: the office's reply is useless, or the specialist cannot act on it. Then the job comes out right only if every slip is right. A specialist who writes the right slip 95 times in 100 sounds dependable. Over twenty rounds, they finish about one job in three. Intuition says a system is about as reliable as its parts. Here the parts multiply, so intuition fails.

This step derives that product. It is the baseline the rest of Part 5 measures against.

### Operation

Let $S_k$ be the event that step $k$ is right, and let the task succeed only if every step is right. By the chain rule of probability, with no other assumption:

$$
P(\text{task}) \;=\; P(S_1 \cap \dots \cap S_n) \;=\; \prod_{k=1}^{n} P\big(S_k \,\big|\, S_1, \dots, S_{k-1}\big) \;=\; \prod_{k=1}^{n} p_k
$$

If every step has the same chance $p$ of being right:

$$
P(\text{task}) \;=\; p^{\,n}
$$

The **horizon** at success rate $s$ is the longest task the agent still finishes with probability at least $s$. Solve $p^n \ge s$ for $n$; dividing by $\ln p$, which is negative, flips the inequality:

$$
n \;\le\; H_s(p) \;=\; \frac{\ln s}{\ln p}
$$

Write $p = 1 - \varepsilon$. For small $\varepsilon$, $\ln(1-\varepsilon) = -\varepsilon - \varepsilon^2/2 - \dots \approx -\varepsilon$, so

$$
H_s \;\approx\; \frac{\ln(1/s)}{\varepsilon}, \qquad \frac{H_{s_1}}{H_{s_2}} \;=\; \frac{\ln s_1}{\ln s_2}
$$

Read the other way, a task of $n$ steps finished with probability $s$ needs $p \ge s^{1/n} \approx 1 - \ln(1/s)/n$.

| $p$ | $\varepsilon$ | $H_{0.5}$ exact | $H_{0.5} \approx \ln 2/\varepsilon$ | $H_{0.9}$ exact |
|---:|---:|---:|---:|---:|
| 0.95 | 0.05 | 13.5 | 13.9 | 2.05 |
| 0.98 | 0.02 | 34.3 | 34.7 | 5.22 |
| 0.999 | 0.001 | 692.8 | 693.1 | 105.3 |

Two consequences follow. First, the horizon is inversely proportional to the error rate: halve $\varepsilon$ and the horizon doubles. Going from 0.95 to 0.98, three points of per-step accuracy, multiplies the half-success horizon by 2.5. A gain that looks marginal on a one-step benchmark is large on long tasks. Second, the ratio between horizons at two success rates does not depend on $p$ at all. Under this model, the longest task an agent finishes nine times in ten is $\ln 0.9 / \ln 0.5 = 0.152$ of the longest it finishes half the time, about one seventh, for any agent.

### Terms

- **step** — one model decision whose outcome can be right or wrong; in this harness, one model call
- $S_k$ — the event that step $k$ is right
- $p_k$ — the probability that step $k$ is right, given that every earlier step was right; the product of these conditional probabilities is exact
- **chain rule** — $P(A \cap B) = P(A)\,P(B \mid A)$, applied repeatedly
- the naive bound's real assumptions — every wrong step is fatal (no recovery), and $p_k$ is the same at every step; it does not need the steps to be independent, because the conditional probabilities already carry any dependence
- $\varepsilon = 1 - p$ — the per-step error rate
- $s$ — the target task success rate, between 0 and 1
- $H_s(p)$ — the horizon: the largest number of steps finished with probability at least $s$
- $\ln$ — the natural logarithm; negative for numbers between 0 and 1

### If removed

Without the bound, a per-step success rate gets read as a task success rate: an agent right 95% of the time on single calls looks like a 95% agent, and is deployed on twenty-step tasks it finishes a third of the time. The bound is also the baseline. Without it, there is no way to say whether recovery (step 29) is doing anything, because there is nothing to compare the observed rate with.

### Example

T1 as run in step 15: five model calls, so $n = 5$. At $p = 0.95$ the bound gives $0.95^5 = 0.774$. For T1 to pass nine times in ten, each call would need $p \ge 0.9^{1/5} = 0.979$. The larger task from step 27, "find every customer visited in October and total each one's open orders", might take twenty calls. At $p = 0.95$ that is $0.95^{20} = 0.358$, and passing it nine times in ten would need $p \ge 0.9^{1/20} = 0.9947$.

Yet by this model, step 15's run of T1 was a failed run: turn 2's call was wrong. It passed the check (step 19). The naive bound does not describe what happened. Step 29 does.

*In the repo: nothing to build. Stage 6's report puts each task's mean number of model calls beside its success rate, which is the data this step's model makes predictions about.*

---

## Step 29 — Beating the bound, and falling below it

> **Decided by:** harness (whether a failure is visible, and whether an action can be undone) and model (how often a step is right, and whether it uses the diagnosis)

### Why

The specialist does better than the product in three situations. A wrong slip is not the end when the office sends back a note saying exactly what was wrong, and the specialist fixes the slip next round (step 18). It is not the end either when there is more than one way to the answer. And when the client hands over a mix of easy and hard jobs, the product computed from the average slip quality misjudges the whole batch, in a predictable direction.

The specialist does worse than the product in four situations. A wrong slip can come back looking like a right one, so nothing gets fixed. Wrong slips can pile up in the file, and the specialist, rereading them, comes to treat their own mistakes as the way things are done. The file can grow until the specialist uses it worse (step 23). And a slip can do something that cannot be taken back: a letter sent, a record deleted. Then the note that comes back is too late.

### Operation

**Recovery.** Each step either succeeds first time, or fails visibly and is then fixed (step 18):

$$
\sigma_k \;=\; p_k + (1 - p_k)\, d_k\, q_k, \qquad P(\text{task}) \;=\; \prod_{k=1}^{n} \sigma_k
$$

For an action that cannot be undone, retrying does not repair the damage, so for that step $q_k = 0$ and $\sigma_k = p_k$.

**Mixtures of tasks.** A benchmark's success rate is an average over tasks $j$, each with its own per-step accuracy $p_j$. The function $x \mapsto x^n$ is convex on $[0, 1]$, so by Jensen's inequality:

$$
\mathbb{E}_j\big[\,p_j^{\,n}\,\big] \;\ge\; \big(\mathbb{E}_j[\,p_j\,]\big)^{n}
$$

Within one task the inequality goes the other way. If its steps have different accuracies with mean $\bar p$, the arithmetic–geometric mean inequality gives

$$
\prod_{k=1}^{n} p_k \;\le\; \bar p^{\,n}
$$

**Self-conditioning.** Once a wrong step is in the context, later steps are right with a lower probability $p' < p$.

**The shape of the hazard.** Treat task length $t$ as continuous. The **hazard** $h(t)$ is the rate of failing at length $t$, given survival to $t$. The chance of surviving to $t$ is

$$
S(t) \;=\; \exp\!\Big(-\!\int_0^t h(u)\, du\Big)
$$

A constant hazard $h$ gives $S(t) = e^{-ht}$: the continuous form of $p^n$, with a fixed half-life. The **Weibull** form lets the hazard change with length:

$$
S(t) = \exp\!\big(-(t/\lambda)^{\kappa}\big), \qquad h(t) = \frac{\kappa}{\lambda}\Big(\frac{t}{\lambda}\Big)^{\kappa - 1}, \qquad t_s = \lambda\,\big(\ln(1/s)\big)^{1/\kappa}, \qquad \frac{t_{s_1}}{t_{s_2}} = \Big(\frac{\ln s_1}{\ln s_2}\Big)^{1/\kappa}
$$

With $\kappa = 1$ this is the constant hazard. With $\kappa < 1$ the hazard falls as the task goes on. A mixture of tasks produces a falling hazard by itself: the hard tasks fail early, so the runs still going at long lengths are mostly the easy ones. Jensen's inequality and a falling hazard are the same fact seen from two sides.

The regimes, on the twenty-call task of step 28, starting from $p = 0.95$:

| regime | per-step survival | $P$(20 steps) | $H_{0.5}$ |
|---|---:|---:|---:|
| naive bound | 0.95 | 0.358 | 13.5 |
| recovery, $d = 0.9$, $q = 0.8$ | $0.95 + 0.05 \times 0.9 \times 0.8 = 0.986$ | 0.754 | 49.2 |
| recovery, but failures silent, $d = 0$ | 0.95 | 0.358 | 13.5 |
| recovery, and $p' = 0.85$ once an error is in context | varies | 0.653 | — |
| no recovery; half the tasks at $p = 0.99$, half at $0.91$ (mean 0.95) | varies | $(0.818 + 0.152)/2 = 0.485$ | — |
| no recovery; within the task, steps alternate $0.99$ and $0.91$ | varies | $(0.99 \times 0.91)^{10} = 0.352$ | — |

The self-conditioning row is computed step by step. A run is in one of two states, "no error yet", where a step is right with probability 0.95, and "an error in context", where it is right with probability 0.85. Either kind of run survives a wrong step with probability $d\,q = 0.72$, moving to the second state.

How the hazard shape changes the horizons, for the nine-in-ten horizon against the half-success one:

| $\kappa$ | $t_{0.9} / t_{0.5}$ |
|---:|---:|
| 1 (constant hazard) | 0.152, about 1/6.6 |
| 0.9 | 0.123, about 1/8.1 |
| 0.6 | 0.043, about 1/23 |
| 0.37 | 0.0061, about 1/163 |

### Terms

- $\sigma_k$ — the probability that the task survives step $k$, by getting it right or by recovering
- $d_k$, $q_k$ — as in step 18: the chance that a wrong step is visible, and the chance that the retry is right
- **irreversible action** — an action whose effect remains after the step is redone: a message sent, a payment made, a file deleted; the checker sees it only afterwards
- **several paths** — when another sequence of actions also reaches the goal, a wrong step can be routed around, which raises $\sigma_k$ without the step itself being fixed
- **convex function** — one whose graph lies below the straight line between any two of its points, such as $x^n$ on $[0, 1]$
- **Jensen's inequality** — for a convex $f$, the average of $f$ is at least $f$ of the average
- **arithmetic–geometric mean inequality** — the $n$th root of a product of non-negative numbers is at most their mean; so uneven steps multiply to less than even ones with the same mean, and the weakest step dominates
- **self-conditioning** — a model's per-step accuracy falls when its context contains its own earlier mistakes; measured in a controlled long-task study, where larger models were no less prone to it and models that think before answering (step 8) were found not to show it
- **hazard** $h(t)$ — the failure rate at length $t$ among runs still going; $S(t)$, the **survival function**, is the fraction still going
- **half-life** — under a constant hazard, the length at which half the runs have failed, the same from any starting point
- **Weibull distribution** — a two-parameter survival model: $\lambda$, the **scale**, stretches every horizon equally; $\kappa$, the **shape**, sets whether the hazard rises ($\kappa > 1$), stays constant ($\kappa = 1$) or falls ($\kappa < 1$)
- $t_s$ — the horizon at success rate $s$ in continuous form; in the time-horizon literature, $t$ is measured as the time a skilled human takes to do the task

Fits of the Weibull form to one published agent-evaluation dataset gave $\kappa$ between about 0.6 and 0.9 for frontier models and about 0.37 for humans `[ESTIMATE]`: agents' hazard falls as a task goes on, but much less steeply than a person's. In those fits, the improvement from one model generation to the next came from the scale $\lambda$, while the shape stayed about the same. The author of the constant-hazard model accepted that the falling hazard is probably right. A third model form, the log-logistic, fits that data slightly better still, so the shape is a live question `[CONTESTED]`.

### If removed

Without the recovery term, a team blames the model for a gap that the tool server's error messages could close. Without the mixture correction, a benchmark average is read as the reliability of a typical task: an average of 0.485 can hide tasks at 0.15 and tasks at 0.82. Without the regimes that fall below the bound, an agent tested on short tasks is deployed on long ones, where errors accumulate in the context and every step is worse than measured. Without the hazard shape, a half-success horizon gets converted into a nine-in-ten horizon with the constant-hazard ratio of 0.152. If $\kappa < 1$, that overstates the nine-in-ten horizon several times over.

### Example

T1, turn 2. The first try was wrong, so $p_2 < 1$. The record store refuses unknown fields instead of matching nothing, so $d_2 = 1$. The error lists the valid fields, so $q_2 \approx 1$. Then $\sigma_2 = p_2 + (1 - p_2) \times 1 \times 1 = 1$: whatever the first-try accuracy, the step was not a risk to the task. Its cost was tokens, the 1,290 of step 18. Change one line of the store so that an unknown field returns an empty list. Then $d_2 = 0$, $\sigma_2 = p_2$, and every run that guesses the field name wrong answers `ANSWER: 0`.

Turn 2's error then stays in the context for turns 3 to 5. That is the condition for self-conditioning. Sonnet 5.5 thinks by default, deciding for itself how much (step 8). The thinking models in the self-conditioning study did not self-condition, though whether that carries over to this model is not tested here. A small model that does not think, as in Stage 7, has no such protection.

On the twenty-call October task, the table's first two rows are the difference the tool server's error design makes: 0.358 against 0.754.

The build measures the recovery term directly. A scripted model that guesses the wrong field with probability 0.3 at the query step, and always uses the diagnosis when it gets one, has $\sigma = 0.7 + 0.3 \times 1 \times 1 = 1.0$ when errors are visible. Against a server that hides them, it has $\sigma = 0.7$. Over 50 trials each, the two pass rates should differ by about 30 points.

*In the repo: `agent/scripted.py::ScriptedModel(p_wrong=…)`; `agent/mcp_server.py --silent-errors`; `agent/trials.py --model scripted --p-wrong 0.3`, with and without `--silent-errors`, in Stage 6.*

---

## Step 30 — Measuring reliability: pass@1, pass^k, and an honest interval

### Why

One job given once says little. So the client gives each job to the specialist five times, each time in a fresh room with a fresh file, and the auditor checks all five memos. Two questions now have different answers. How often does a memo come out right? And can this job be trusted to come out right every time? A client who will hand over the same kind of job every day needs the second answer. And with ten jobs and fifty memos, any rate is uncertain. The auditor's report states by how much.

### Operation

Task $j$, one of $T$, is run $m$ times. Trial $i$ passes or fails, $X_{j,i} \in \{0, 1\}$, and $c_j = \sum_i X_{j,i}$ trials pass.

$$
\text{pass@1} \;=\; \frac{1}{T}\sum_{j=1}^{T} \frac{c_j}{m}, \qquad
\text{pass}^k \;=\; \frac{1}{T}\sum_{j=1}^{T} \frac{\binom{c_j}{k}}{\binom{m}{k}}, \qquad
\text{pass@}k \;=\; \frac{1}{T}\sum_{j=1}^{T}\left(1 - \frac{\binom{m - c_j}{k}}{\binom{m}{k}}\right)
$$

$\text{pass}^k$ estimates $\mathbb{E}_j[p_j^k]$, the chance that $k$ fresh trials of a random task all pass, without bias. Of the $\binom{m}{k}$ ways to choose $k$ of the $m$ trials, $\binom{c_j}{k}$ consist only of passes. Each choice is all passes with probability $p_j^k$, so by linearity of expectation $\mathbb{E}\big[\binom{c_j}{k}\big] = \binom{m}{k}\, p_j^k$.

**An interval for a proportion.** A rate $\hat p = x / N$ from $N$ independent trials has standard error $\sqrt{p(1-p)/N}$. The **Wilson interval** is the set of true rates $p$ that the observed $\hat p$ is within $z$ standard errors of:

$$
|\hat p - p| \;\le\; z\sqrt{p(1-p)/N}
$$

Squaring both sides gives a quadratic in $p$, $\big(1 + \tfrac{z^2}{N}\big)p^2 - \big(2\hat p + \tfrac{z^2}{N}\big)p + \hat p^2 \le 0$, whose roots bound the interval:

$$
p \;=\; \frac{\hat p + \dfrac{z^2}{2N} \;\pm\; z\sqrt{\dfrac{\hat p(1-\hat p)}{N} + \dfrac{z^2}{4N^2}}}{1 + \dfrac{z^2}{N}}
$$

**Trials of one task are not independent.** A hard task fails on most of its trials. The **design effect** measures how far the per-task pass rates $r_j = c_j/m$ vary beyond what independent trials would produce. It is the variance of pass@1 computed with tasks as the units, $s_r^2/T$, divided by the variance that $Tm$ independent trials would give, $\hat p(1-\hat p)/(Tm)$:

$$
\text{deff} \;=\; \frac{m\, s_r^2}{\hat p(1 - \hat p)}, \qquad N_{\text{eff}} \;=\; \frac{Tm}{\text{deff}}
$$

The interval on pass@1 is then computed with $N_{\text{eff}}$ in place of $N = Tm$.

### Terms

- **trial** — one complete run of one task from a fresh context, checked by step 19's checker
- $T$, $m$ — the number of tasks, and the number of trials per task
- $c_j$ — the number of task $j$'s trials that passed; $p_j$, its true pass probability
- **pass@1** — the share of all trials that pass: how often the agent succeeds
- $\text{pass}^k$ (read "pass hat k") — the chance that $k$ independent trials of the same task all pass: whether it can be trusted every time; introduced by τ-bench, a benchmark of customer-service agents (step 32), for exactly this reason
- **pass@k** — the chance that at least one of $k$ trials passes: what a person who can retry and check gets
- $\binom{a}{b}$ — the binomial coefficient, the number of ways to choose $b$ items from $a$; zero when $b > a$
- **unbiased estimator** — a formula from the data whose average over repeated experiments equals the true value
- **standard error** — the standard deviation of an estimate across repeated experiments
- $z$ — 1.96 for a 95% interval: a value drawn from the standard normal distribution falls outside $\pm 1.96$ five times in a hundred
- **95% confidence interval** — an interval computed by a procedure that contains the true value in 95% of repeated experiments
- **Wald interval** — the textbook $\hat p \pm z\sqrt{\hat p(1-\hat p)/N}$; it computes the standard error from the estimate itself, so it collapses to a single point when every trial passes, or none does
- **Wilson interval** — the interval above; it stays inside $[0, 1]$ and keeps a sensible width at 0 or $N$ passes
- $s_r^2$ — the sample variance of the per-task rates $r_j$, dividing by $T - 1$
- **design effect** (deff) — the factor by which correlation within groups inflates the variance of an average; **effective sample size** $N_{\text{eff}}$ — the number of independent trials carrying the same information

### If removed

Report pass@1 alone, and an agent at 0.76 looks three-quarters dependable, when half its tasks fail at least once in five. Compute $\text{pass}^k$ as $(\text{pass@1})^k$, assuming every trial of every task is independent, and the answer is wrong. Here it would say 0.254 for $\text{pass}^5$ against the 0.50 the counts give, and it would never show which tasks are the unreliable ones. Report a rate without an interval, and 38 of 50 against 41 of 50 looks like an improvement, though the intervals overlap almost entirely. Use the Wald interval, and five passes in five trials reads as certain. Use Wilson with $N = 50$ and ignore the design effect, and the interval is too narrow by a factor of about $\sqrt{3.1} \approx 1.8$.

### Example

T1 and nine other tasks, five trials each. The counts below are illustrative, invented for this example in the shape Stage 6 reports. They are not measurements. Sorted, the ten tasks passed 5, 5, 5, 5, 5, 4, 4, 3, 2 and 0 of their five trials. T1 is one of the two that passed four.

| tasks with $c_j$ | how many | $c_j / 5$ | $\binom{c_j}{2}/\binom{5}{2}$ | $\binom{c_j}{5}/\binom{5}{5}$ |
|---:|---:|---:|---:|---:|
| 5 | 5 | 1.0 | 1.0 | 1 |
| 4 | 2 | 0.8 | 0.6 | 0 |
| 3 | 1 | 0.6 | 0.3 | 0 |
| 2 | 1 | 0.4 | 0.1 | 0 |
| 0 | 1 | 0.0 | 0.0 | 0 |

| $k$ | pass@$k$ | $\text{pass}^k$ | $(\text{pass@1})^k$, if trials were independent |
|---:|---:|---:|---:|
| 1 | 0.76 | 0.76 | 0.76 |
| 2 | 0.86 | $(5 + 1.2 + 0.3 + 0.1)/10 = 0.66$ | 0.578 |
| 5 | 0.90 | $5/10 = 0.50$ | 0.254 |

Three numbers describe the same fifty trials: the agent solves 90% of tasks at least once in five, 76% of trials pass, and half the tasks pass every time.

The intervals, at 95%:

- pass@1, 38 passes in 50, treating the trials as independent: $[0.626, 0.857]$.
- The per-task rates have $s_r^2 = 0.1138$, so $\text{deff} = 5 \times 0.1138 / (0.76 \times 0.24) = 3.12$ and $N_{\text{eff}} = 50/3.12 = 16.0$. Wilson with $N = 16$: $[0.515, 0.904]$. The fifty trials carry about as much information as sixteen independent ones.
- $\text{pass}^5$, 5 tasks of 10, with tasks as the independent units: $[0.237, 0.763]$.
- T1 alone, 4 of 5: $[0.376, 0.964]$. A task that passed 5 of 5 gets $[0.566, 1.000]$ from Wilson, and $[1, 1]$ from Wald.

Five trials cannot establish that one task is reliable. Fifty trials over ten tasks establish a rate only to within about twenty points either way.

*In the repo: `agent/trials.py::pass_hat_k`, `pass_at_k`, `wilson` and `design_effect`; the Stage 6 report prints all four for the measured counts.*

---

## Step 31 — Sorting the failures: causes, symptoms, and a classifier for every failed trial

### Why

The auditor's count says how often jobs fail, but the fix depends on why. A wrong total because the specialist added in their head needs a different fix from a wrong total because the form never said which boxes exist. So the auditor sorts every failed job into one of a few bins. The sorting follows fixed rules applied to the file, the same way every time, before anyone reads the file and forms a theory. Every failed job lands in exactly one bin, so none can quietly drop out of the report.

The bins describe what can be seen in the file: the symptom. The cause sometimes needs a reading. So the taxonomy has two layers, the causes and the symptoms, and a table that connects them.

### Operation

**Causes.** The failure modes, each with the mechanism taught earlier:

| cause | mechanism | where | what it looks like in a trace |
|---|---|---|---|
| error compounding | many fallible steps, none recovered | steps 28–29 | failures rise with the number of calls |
| distraction | a near-match in the context is used in place of the fact | step 23 | the wrong file's line, the wrong customer's orders |
| goal drift | the goal the agent is working on drifts from the task: a constraint is dropped, or a sub-goal is taken for the goal; it happens most across a retry or a compaction | steps 24, 26 | a call that has lost a condition the task stated |
| tool-result poisoning | a tool result carries false content or an instruction, and the agent acts on it | M9 | an action the task never asked for |
| irreversibility | an action that cannot be undone was wrong | step 29 | a side effect the checker finds in the world afterwards |

**Symptoms.** An ordered list of rules over the trace. The first rule that matches assigns the class:

| order | class | rule over the trace | usual causes |
|---:|---|---|---|
| 1 | infrastructure | the model API failed after retries, or the tool server returned a protocol error | outside the agent |
| 2 | budget | stop reason is turn limit, token budget, cost budget or timeout | compounding, context growth |
| 3 | looped | stop reason is repeated call | no recovery |
| 4 | cut off | stop reason is cut off | output limit too small |
| 5 | no answer | stop reason is answered, but there is no `ANSWER:` line, the line gives up (`ANSWER: unknown`), or a number was asked for and the value is not one | gave up; ignored the format |
| 6 | ungrounded | the answer's value appears in no tool result | guessed; arithmetic done without the calculator |
| 7 | wrong evidence | the value appears in a tool result but differs from the truth | distraction, goal drift, a wrong filter |
| — | pass | the checker passes | — |

The classifier runs only on trials the checker failed. The order puts first the class whose cause lies outside the model's reasoning, then the stop reasons, because a run stopped by a budget has no answer to examine. Rules 6 and 7 split the remaining wrong answers by whether the number came from a tool. With that split, the list covers every possible failed trial.

### Terms

- **failure mode** — a recurring way of failing, named by its mechanism
- **taxonomy** — a fixed set of categories that every case is placed in
- **classifier** — here, a deterministic function from a trace to one class; it labels symptoms, and the table maps them to likely causes
- **trace** — the saved record of one trial: every request, response, tool call, result and stop reason (step 26's `Trace`)
- **grounded** — a value that can be traced to the world through the same trace: a number equal to a number appearing in some tool result, or a text answer appearing in one. A zero also counts when some tool result was an empty list, because the empty result is its evidence; a store that answers a bad query with nothing then shows up as wrong evidence, not as a guess
- **goal drift** — the working goal changes during a run without the task changing; the run then answers a different question correctly
- **tool-result poisoning** — false content or a planted instruction arriving in a tool result and being acted on; the mechanism is M9's
- **first match** — the rules are tried in order, and the first that holds decides; this makes the classes disjoint and the result the same on every run

Published taxonomies are mostly built by reading traces by hand and then automating the reading. One study of multi-agent systems collected over 1,600 traces and found fourteen failure modes in three groups. It then labelled traces with a language model acting as judge, after checking it against expert labels. Rules like the ones above cost nothing and never disagree with themselves, but they see only symptoms. A model judge can name causes, and it brings the judge problems that M7 measures.

### If removed

Without a classifier, the report says "twelve failures", and the usual response is to try a different model. If failures are sorted by hand and without fixed rules, the same trace gets different labels on different days. Failures that fit no bin get left out, and the report's denominator shrinks without anyone noticing. Without the cause table, a count of symptoms is mistaken for a diagnosis: "wrong evidence" says the records were wrong for the question, not which of three mechanisms made them so.

### Example

T1's failed trial in step 30's illustrative set. Turns 1 and 2 go as in step 15. On turn 3 the model fixes the field name and also drops the status filter: `{"table": "orders", "where": {"customer_id": "C-104"}}`. The store returns all five of the customer's orders, including the two shipped ones. Turn 4 adds them: `calculate` with `"2040.00 + 615.40 + 1250.00 + 980.50 + 4312.25"` returns `"9198.15"`. The final line is `ANSWER: 9198.15`.

The classifier, rule by rule: no API or protocol error (1); stop reason answered (2–4); an `ANSWER:` line parses (5). The value 9198.15 appears in turn 4's tool result (6). It differs from the truth, 6,542.75, so rule 7 applies: wrong evidence. Reading the trace names the cause: goal drift. The retry rewrote more of the call than the error asked it to, and the task's "open" was lost.

The illustrative set's twelve failed trials, classified:

| class | trials | on which tasks |
|---|---:|---|
| wrong evidence | 5 | T1 (1), the 3-of-5 task (2), the 2-of-5 task (2) |
| looped | 2 | the 0-of-5 task |
| budget | 2 | the 0-of-5 task |
| ungrounded | 2 | the other 4-of-5 task (1), the 0-of-5 task (1) |
| no answer | 1 | the 2-of-5 task |

The table points at levers. Five of twelve failures are wrong evidence, which is a question of how well the agent understands the data. Listing each table's fields and allowed status values in the declaration (step 21's `--describe-fields`) attacks it directly. Four of the twelve are one hard task running out of turns or repeating itself. That is a long-horizon problem confined to one task, and it calls for a look at that task's trace, not a change of model.

*In the repo: `agent/trials.py::classify`, applied to every failed trial's saved trace; the Stage 6 report lists each failed trial with its class.*

---

## Step 32 — What works today, and why

### Why

Some jobs can already be sent into the sealed room and trusted. Others cannot. The difference is mostly not the specialist's talent. It is whether the job has the properties that let the room catch its own mistakes. Five such properties matter. There is an auditor who can check the result, and whom the specialist can consult partway through. The offices complain clearly when a slip is wrong. Slips can be taken back. The job is short, or cut into pieces with a checkpoint after each. And the papers that come in are from trusted sources. The first four are terms in the arithmetic of steps 28 and 29. The fifth is M9's subject.

### Operation

| condition | what it does in the model of step 29 | where taught |
|---|---|---|
| 1. an exact check the agent can run during the task | makes failures visible: raises $d$ | steps 18–19 |
| 2. reversible actions, or a sandbox | keeps $q > 0$ after a wrong action | steps 29, 35 |
| 3. short horizon, or checkpoints | keeps $n$ small relative to $1/\varepsilon$ | steps 26, 28 |
| 4. a text interface with clear declarations | raises $p$; makes errors diagnosable, raising $q$ | steps 2, 21 |
| 5. trusted inputs | keeps tool results from steering the agent | M9 |

The evidence, by task family, as of late 2026:

| task family | evidence | conditions |
|---|---|---|
| code changes in a repository, with tests | SWE-bench Pro, 1,865 long-horizon repository tasks: 23.3% for the best model at launch (Sept 2025), under one common harness; the maintainer's standardised public-set top, 61.5% ± 3.1 (read Sept 2026); vendor-reported scores on vendors' own harnesses up to 93% `[vendor-reported]` | 1, 2, 4 met; tests in the loop, version control, text tools; 3 is the residual |
| desktop computer use, short tasks | OSWorld-Verified, 369 desktop tasks: human success 72.36%; official top 90.19% (July 2026) | 3 met; 4 partly: actions on pixels |
| desktop computer use, long workflows | OSWorld 2.0, 108 workflows with a median human time of about 1.6 hours: the best official entry fully completes 44.33% while scoring 77.67% on partial credit over checkpoints (Sept 2026) | 3 missing; a click on the wrong place returns no error, so 1 is missing too |
| customer service with a user and a policy | τ-bench (2024), simulated customers with retail and airline tools and a written policy: the best model of the time passed about 61% of retail tasks and 35% of airline tasks once, and under 25% of retail tasks eight times in eight | the user holds information the agent must elicit; refunds and bookings cannot be taken back (2); the gap between pass@1 and $\text{pass}^8$ is the headline |
| read-only research and search | a vendor's multi-agent research system: 90.2% better than one agent on the vendor's internal evaluation, at about 15 times the tokens (step 27) `[vendor-reported]` | 2 met trivially: nothing is changed; 1 missing: the quality of a research answer has no exact check |

### Terms

- **task family** — tasks sharing tools, interface and kind of outcome, so that reliability on some predicts reliability on the others
- **OSWorld** — tasks on a real desktop operating system, done through screenshots, mouse and keyboard, each checked by a script; **OSWorld-Verified** is the corrected original set, **OSWorld 2.0** a newer set of long workflows; **τ-bench** — conversations between an agent with tools and a simulated customer, checked by comparing the final database with the goal state (step 19's state check)
- **standardised harness** — one harness used for every model, so that scores compare models; **vendor harness** — each vendor's own, so that scores compare model-and-harness pairs (step 21)
- **binary completion** — the task fully done, as a checker judges; **partial credit** — the share of a task's intermediate checkpoints reached. A large gap between the two is compounding seen in published data: most steps succeed, few runs succeed at all
- **human baseline** — the success rate of people given the same tasks under the benchmark's conditions; passing it on short tasks says nothing about long ones
- **contamination** — test tasks appearing in a model's training data, which inflates scores; benchmarks resist it by drawing tasks from code that is not public, or newer than the models; M7's subject

### If removed

Without the conditions, "agents work" and "agents don't work" get argued from demonstrations, and both are true of some family. A team that has watched a coding agent succeed then deploys one on an email inbox. There it can send messages, which is irreversible. It reads mail from anyone, so its inputs are untrusted. And no exact check exists for a good reply. Three of the five conditions are missing, and the coding results predicted nothing about the outcome.

### Example

T1's family meets all five conditions. The checker is exact (step 19). Errors come back with a diagnosis (step 18). The tools only read. A run takes five calls. The declarations are text, and the workspace is trusted. On a family this favourable, a frontier model should rarely fail. That is why the build's success criterion sets pass@1 ≥ 0.9 on Sonnet 5.5 as a test of the harness's health `[ESTIMATE]`: on this family, failures point at the harness first. Even 45 passes in 50 carries a Wilson interval of $[0.786, 0.957]$, which is why the criterion is a threshold for investigating, not a claim about the model.

Three changes would each remove a condition. Making the task longer, the twenty-call October task, removes condition 3: step 29's arithmetic. Giving a tool the power to write removes condition 2 and earns the **Side effect** flag. Filling the workspace with files from untrusted authors removes condition 5. M9 takes up the last two.

*In the repo: the task family is the build itself. The threshold is in the README's success criterion.*

---

## Common misconceptions

Errors competent people make about agents, and the correction. Stated generally; the chapter's steps are named for the mechanism.

- **"An agent is a model with tools."** The tools are not what make it an agent. The loop does, and specifically who chooses the next action in it (steps 15–16). A model that may call one tool once, a retrieval pipeline that searches then answers, and a scripted workflow that calls a model in a fixed order all use tools and none is an agent, because the program fixed the sequence. The signature of an agent is that the number of steps is not known in advance, because the model decides each one from the last result.

- **"The protocol makes it work / makes it safe."** The Model Context Protocol standardises how a program discovers and calls tools (steps 10–13). It removes integration cost. It does not make a single call better chosen or a single result trustworthy. "It speaks MCP" is a statement about plumbing, not about reliability or security.

- **"Reliability is about the same as per-step accuracy."** It is the product of per-step accuracies, which falls fast: ninety-five per-cent steps give a 36% chance over twenty of them (step 28). A per-step number read as a task number overstates reliability by however many steps the task takes.

- **"A wrong step means a failed task."** Only if the wrong step is fatal. A wrong step whose failure is visible and comes back with a diagnosis is a one-round detour, not a failure (steps 18, 29). The dangerous case is the opposite: a wrong step whose result looks normal — an empty list instead of an error — which the agent carries forward as fact. How often steps fail matters less than how often their failures are silent.

- **"The agent said it finished, so it finished."** The training that makes a model helpful also makes it report success. An agent's final message is a claim, not a result; reliability is what an independent check of the world says, not what the agent says (step 19). Grading the final message, or asking another model whether it looks right, measures the claim.

- **"A higher benchmark score means a better agent."** A published score is a property of a model-and-harness pair on a task set, not of the model (step 21). The same model under a different harness moves ten points or more. And one number hides reliability: an agent at 76% pass@1 can pass every one of five trials on only half its tasks (step 30). The honest report is pass@1 with pass$^k$ and an interval, and it names the harness.

- **"Longer context is better."** Past some length a model uses its context worse, and faster when the extra text resembles what it needs (step 23). Preloading everything the agent might need is both the most expensive option and the one that degrades the model most; fetching just in time is usually cheaper and more reliable (step 26).

- **"Multi-agent is the next step up from single-agent."** It helps on read-heavy, decomposable work and hurts on tightly coupled, write-heavy work, because every sub-agent acts on a partial picture and the briefs between them are lossy (step 27). The question is the shape of the task, not the sophistication of the architecture. This one is `[CONTESTED]`, and the chapter gives both sides.

- **"Benchmarks measure capability, so a rising score is rising capability."** A benchmark that becomes worth competing on starts to break: tasks leak into training data, and flawed tasks reward the wrong thing. The field's most-cited coding benchmark was deprecated for contamination, its named successor was recommended and then un-recommended within five months after an audit found roughly a third of its public tasks broken (step 32, Sources). A score is evidence only together with the benchmark's condition on the date it was read.

---

## Summary

The complete claims to retain from this chapter.

1. An agent is a control-flow arrangement: a model chooses an action, a program runs it, the result is written back into the model's context, and the model chooses again, until it decides it is done. What distinguishes it from a retrieval pipeline or a scripted workflow is that the model, not the program, chooses the next action every turn, so the number of turns is not fixed in advance.

2. The context is everything the model reads on a turn — instructions, tool declarations, task, and every call and result so far — and it is re-read in full every turn, because the model holds no state between calls. The harness builds it, and that construction is one of the harness's levers on the result.

3. A tool is known to the model only through its declaration: a name, a plain-language description, and a machine-readable argument schema. The description is prompt engineering, and a poor one costs steps or whole tasks.

4. A hosted model produces tool calls because it was post-trained to; the format comes from training, not from the prompt (M4). A format mask (M5) can force a call to be well-formed, but cannot make it the right call.

5. The tool loop talks over two connections: the Messages API to the model, which is stateless and so is sent the whole history every turn, and the Model Context Protocol to the tool server, which standardises discovery and calls. The client translates between the two formats. The protocol removes integration cost and nothing else.

6. The tool server does not trust the arguments it is handed — it checks paths, parses expressions rather than executing them, and answers queries from a fixed schema — and it does not read the documents it returns, which enter the model's context unexamined.

7. The harness decides when to stop: a maximum number of turns, of tokens, of money, a per-tool and per-task timeout, and a repeated-call guard. Without them a confused agent runs until it exhausts a budget instead of failing fast.

8. A tool error that comes back with a diagnosis is an observation the model can act on, not the end of the task. Visible, diagnosable failures are cheap; silent failures, which look like normal results, are the dangerous kind.

9. Success is decided by an independent check of the world — recomputing the answer, inspecting the changed state — never by the agent's own report, because a model trained to be helpful reports success either way.

10. One model interface, with a scripted stand-in and the course's own small model behind it, lets the loop be tested offline and lets a failure be attributed to the loop or the model.

11. The harness often moves a benchmark score as much as the model does, so a published "model X scores Y" is really "model X inside some harness scores Y," and the harness is usually undisclosed.

12. Context grows every turn and is re-read every turn, so uncached input cost grows with the square of the number of turns. Prompt caching, which fits the loop because each context extends the last, turns that back into roughly linear cost.

13. Beyond some length a model uses its context worse (context rot), faster when the extra text resembles the needed fact. The four responses are to shrink the context (compaction), move it out (external memory), avoid filling it (just-in-time retrieval), and split it across sub-agents.

14. End-to-end reliability is the product of per-step survival probabilities. The naive bound $p^n$ assumes every wrong step is fatal; real agents beat it by recovering from visible errors and by having several paths to the goal, and fall below it through silent failures, self-conditioning on their own mistakes, context rot, and irreversible actions.

15. pass@1 is how often a trial succeeds; pass$^k$ is how often $k$ independent trials all succeed, and it is the honest measure for work that must be right every time. pass$^k$ is not pass@1$^k$: trials of one task are correlated, and the design effect corrects the interval for it.

16. Every failed trial can be sorted by a deterministic classifier over its trace, and the symptom classes map to the failure mechanisms. The sort says where to spend effort: a model change, a harness change, or one hard task.

17. The task families that work reliably today are the ones with an exact check the agent can run, reversible actions, a short or checkpointed horizon, a clean text interface, and trusted inputs. Where these hold, failures point at the harness first; where they do not, capability on an easier family predicts little.

18. Multi-agent systems win on read-heavy, decomposable work and lose on tightly coupled, write-heavy work; the deciding factor is the shape of the task, and part of any measured gain is simply more compute spent. `[CONTESTED]`

---

## Reading

Ordered, most valuable first for this chapter's objectives.

- Shunyu Yao, Jeffrey Zhao, Dian Yu, Nan Du, Izhak Shafran, Karthik Narasimhan, Yuan Cao, *ReAct: Synergizing Reasoning and Acting in Language Models*, Oct 2022 (ICLR 2023). https://arxiv.org/abs/2210.03629
  - The loop idea at its root: interleave the model's reasoning with its actions and feed each observation back. Read for why acting and reasoning in one trajectory beats either alone — the shape every harness in this chapter inherits. Needed before the exercises.
  - ~14 pages.

- Anthropic, *Building Effective Agents*, Dec 2024. https://www.anthropic.com/engineering/building-effective-agents
  - The workflow-versus-agent boundary (step 16) and the advice to reach for the simplest thing that works. Read for the boundary and the tool-design appendix. Note two things about provenance: it is written by a model vendor, which has an incentive to make agents look tractable; and the page now carries its own note that much of its tooling advice is dated. Needed before the exercises.
  - ~20 pages.

- Shunyu Yao, Noah Shinn, Pedram Razavi, Karthik Narasimhan, *τ-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains*, Jun 2024 (ICLR 2025). https://arxiv.org/abs/2406.12045
  - The source of pass$^k$ (step 30) and of the state-check idea (step 19). Read for the metric and for the gap between pass@1 and pass$^8$ on a real agent benchmark. Needed before the exercises.
  - ~12 pages.

- Carlos E. Jimenez, John Yang, Alexander Wettig, Shunyu Yao, Kexin Pei, Ofir Press, Karthik Narasimhan, *SWE-bench: Can Language Models Resolve Real-World GitHub Issues?*, Oct 2023 (last revised Nov 2024). https://arxiv.org/abs/2310.06770
  - The coding-agent benchmark the field was built on. Read the construction (real issues, tests as the checker) and the near-zero launch scores, then read the next two items for why its Verified subset was retired. The Verified subset is no longer recommended; do not cite its scores.
  - ~12 pages; optional before the exercises.

- OpenAI, *Why SWE-bench Verified no longer measures frontier coding capabilities*, 23 Feb 2026. https://openai.com/index/why-we-no-longer-evaluate-swe-bench-verified/ — and OpenAI, *Separating signal from noise in coding evaluations*, 8 Jul 2026. https://openai.com/index/separating-signal-from-noise-coding-evaluations/
  - The two together are the benchmark-lifecycle case study behind step 32's last misconception: Verified dropped for contamination and broken tests, SWE-bench Pro recommended as its successor, then that recommendation retracted five months later after an audit estimated ~30% of its public tasks broken. Read for how a benchmark degrades once it is worth competing on. Optional.
  - Two short posts.

Further, each load-bearing for one step and optional:

- Kelly Hong, Anton Troynikov, Jeff Huber, *Context Rot: How Increasing Input Tokens Impacts LLM Performance*, Chroma, Jul 2025. https://trychroma.com/research/context-rot — the evidence for step 23, across 18 models.
- *Stop Comparing LLM Agents Without Disclosing the Harness*, May 2026. https://arxiv.org/abs/2605.23950 — the harness-effect figures in step 21.
- Akshit Sinha, Arvindh Arun, Shashwat Goel, Steffen Staab, Jonas Geiping, *The Illusion of Diminishing Returns: Measuring Long Horizon Execution in LLMs*, Sep 2025. https://arxiv.org/abs/2509.09677 — self-conditioning and the horizon arithmetic, step 29.
- Anthropic, *How we built our multi-agent research system*, Jun 2025 (https://www.anthropic.com/engineering/multi-agent-research-system) and Cognition / Walden Yan, *Don't Build Multi-Agents*, Jun 2025 (https://cognition.ai/blog/dont-build-multi-agents) — the two sides of step 27, read as a pair.

---

## Objectives coverage table

| # | Objective | Steps that discharge it | From the chapter alone? |
|---:|---|---|---|
| 1 | Give a technical definition of "agent" that excludes a retrieval pipeline and includes a coding agent, and defend the boundary | system section; steps 15, 16 | yes |
| 2 | Derive the error-compounding bound for an $n$-step agent and explain why observed reliability beats the naive product bound | steps 28, 29 | yes |
| 3 | Implement a tool loop and an MCP client without an agent framework | steps 1–14 (wire and validation), 15 (loop), 20 (interface); the build | yes |
| 4 | Characterise which task families work reliably today, with the mechanistic reason for the failures elsewhere | steps 28–29 (mechanism), 31 (taxonomy), 32 (families) | yes |
| 5 | Explain context and memory strategies and their failure modes | steps 22, 23, 24, 25, 26 | yes |
| 6 | Argue both sides of "multi-agent is worth the complexity" `[CONTESTED]` | step 27 | yes |
| 7 | Enumerate the agent security surface and state mitigations for each element | **moved to M9** (see scope boundary) | n/a this chapter |

---

## Sources and numbers

Every number used in the chapter, with its source, date, and the caveat under which it holds. The running example's figures (Halden Supply, task T1, the token and cost counts) are constructed for the chapter and marked `[ESTIMATE]` where they stand in for a measurement the build will make; they are not empirical claims.

**Prices and model facts (as of November 2026).**
- Claude Sonnet 5.5 API pricing: $2 per million input tokens, $10 per million output tokens; cache read $0.10 per million (5% of input); 5-minute cache write $2.50 per million (1.25×). Minimum cacheable prefix 512 tokens. Source: Anthropic pricing and prompt-caching docs, platform.claude.com, read Nov 2026.
- Claude Opus 5.5: $4 / $20 per million; cache read $0.20 (5% of input). Claude Haiku 5.5: $0.10 / $0.50 per million for prompts ≤100k tokens, cache read 10% of input. Same source.
- Tool-use system-prompt overhead: 286 tokens for Sonnet 5.5, Opus 5.5 and Haiku 5.5 with `tool_choice` `auto`/`none`; 406 tokens with `any`/`tool`. Source: Anthropic tool-use pricing docs, read Nov 2026. Used as $c_0$'s preamble term in step 3; the rest of $c_0$ is `[ESTIMATE]`.
- Sonnet 5.5 thinks adaptively by default; `thinking: disabled` returns a 400; forced tool choice with adaptive thinking returns a 400 (so the harness keeps `tool_choice` auto). Thinking tokens are billed as output. Source: Anthropic Messages API and extended-thinking docs, read Nov 2026. The chapter's token arithmetic counts visible tokens only and says so; build Stage 5 prints real `usage`.
- Model Context Protocol version 2026-07-28 is stateless: no `initialize` handshake, per-request `_meta` carrying `io.modelcontextprotocol/protocolVersion` and `clientCapabilities`, `server/discover` optional. Donated to the Agentic AI Foundation (a Linux Foundation directed fund) on 9 Dec 2025. Sources: blog.modelcontextprotocol.io 2026-07-28 release post; Anthropic announcement, 9 Dec 2025. The client's fallback to the 2025-11-25 `initialize` handshake is this chapter's design choice, not a protocol requirement.

**Reliability research.**
- Error-compounding bound $p^n$ and the horizon $H_s = \ln s / \ln p$: standard, derived in step 28 from the chain rule.
- Self-conditioning (a model's per-step accuracy falls when its context holds its own past errors; thinking models in the study did not show it): Sinha, Arun, Goel, Staab, Geiping, *The Illusion of Diminishing Returns*, arXiv 2509.09677, Sep 2025. Whether the finding transfers to Sonnet 5.5 is not tested here.
- Constant-hazard / half-life model of agent success vs task length: Toby Ord, *Is there a Half-Life for the Success Rates of AI Agents?*, Forethought, May 2025, building on METR's time-horizon data. The declining-hazard (Weibull $\kappa<1$) reanalysis and the fitted $\kappa\approx0.6$–$0.9$ for frontier models, $\approx0.37$ for humans, are from Gus Hamilton's reanalysis as reported secondarily; marked `[ESTIMATE]` and `[CONTESTED]` in step 29. Ord has since accepted the declining hazard is probably right; a log-logistic fit is reported to fit slightly better still.
- pass$^k$ metric and the τ-retail / τ-airline figures (gpt-4o ≈61% retail, ≈35% airline pass@1; pass$^8$ <25% retail): Yao, Shinn, Razavi, Narasimhan, *τ-bench*, arXiv 2406.12045, Jun 2024. Figures are for the models of that date.
- Wilson score interval and the design-effect correction: standard statistics; the worked numbers in step 30 are computed from the chapter's illustrative, invented trial counts and are labelled as such.
- Failure-taxonomy practice (hand-labelled traces, then an LLM-as-judge pipeline; 1,600+ traces, 14 modes, 3 groups): Cemri et al., *Why Do Multi-Agent LLM Systems Fail?* (MAST), arXiv 2503.13657, 2025.

**Harness effects (step 21).** All `[vendor and third-party measurements]`.
- Claude Opus 4.5 on SWE-bench Pro: 45.9% under Scale's standardised SEAL scaffold vs 55.4% under the vendor's own coding harness; Terminal-Bench 2 pass@1 69.7% → 77.0% under a harness change; up to 11 points (GPT-5) and 15 points (Kimi K2 Thinking) of scaffold-only variation on SWE-bench Verified; the absolute-path tool fix. Source: *Stop Comparing LLM Agents Without Disclosing the Harness*, arXiv 2605.23950, May 2026, and the sources it cites (Scale SEAL leaderboard; HAL). The absolute-path example is from Anthropic's *Building Effective Agents*, reported qualitatively.

**Context (steps 22–26).**
- Context rot across 18 models at constant task difficulty: Hong, Troynikov, Huber, *Context Rot*, Chroma technical report, 14 Jul 2025. The "length alone hurts despite perfect retrieval, 13.9%→85%" figure is from Hsieh et al., arXiv 2510.10813, Oct 2025, cited there.
- Server-side tool-result clearing (`clear_tool_uses_20250919`) and the thinking-block echo constraint that makes client-side compaction a fresh conversation: Anthropic context-management and extended-thinking docs, read Nov 2026.

**Multi-agent (step 27).** `[CONTESTED]`
- Lead-plus-subagents scored 90.2% higher than single-agent Claude Opus 4 on an internal research eval, at ~15× the tokens of a chat; token usage explained ~80% of the performance variance: Anthropic, *How we built our multi-agent research system*, Jun 2025. Vendor-reported, internal eval.
- Multiple agents produce fragile systems on coupled work because context is dispersed: Cognition / Walden Yan, *Don't Build Multi-Agents*, Jun 2025.
- Centralised coordination +80.9% on a parallelisable finance task; every multi-agent variant degraded sequential planning by 39–70%; coordination turns grow as $n^{1.7}$: Kim et al., *Towards a Science of Scaling Agent Systems*, arXiv 2512.08296, Dec 2025.

**Task families (step 32).**
- SWE-bench Pro: 1,865 long-horizon tasks across 41 repositories; best model 23.3% (GPT-5) at launch under one common harness, Sep 2025; Scale standardised public-set top 61.5% ±3.1 (Muse Spark 1.1), read Sep 2026; vendor-reported scores up to 93% (Fable 5.2, Nov 2026) on vendors' own harnesses `[vendor-reported]`. Sources: Scale Labs SWE-bench Pro paper and leaderboard; BenchLM aggregate. SWE-bench Pro's own validity is `[CONTESTED]`: OpenAI estimated ~30% of its public tasks broken and retracted its recommendation (Separating signal from noise, 8 Jul 2026).
- OSWorld-Verified: 369 desktop tasks; human success 72.36%; official-board top 90.19% (Intelligence-Indeed Agent), read 2026-07-25. OSWorld 2.0: 108 long workflows, median human time ~1.6 h; best official entry 44.33% binary / 77.67% partial completion (Claude Opus 5, max effort), board updated 17 Sep 2026. Source: OSWorld project site and leaderboards; figures via a leaderboard aggregator read Oct 2026.
- The build's success threshold pass@1 ≥ 0.9 on Sonnet 5.5 is a health check for the harness on a favourable task family, not a claim about the model, and is marked `[ESTIMATE]`.

---

## Next chapter

**M9 — Safety, Alignment & Security**: what is known inside these models and from the incident record, and the security model an agent requires — including this chapter's objective 7, built as two controls on this harness with a before-and-after injection test.
