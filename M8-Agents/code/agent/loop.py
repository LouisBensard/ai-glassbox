"""Stage 4 — the loop: call the model, run its tool calls, append, repeat, stop.

    python -m agent.loop --task T1 --model scripted
    python -m agent.loop --task T1 --model scripted --p-wrong 1 --trace traces/T1.json
    python -m agent.loop --task T1 --model claude-haiku-5-5        (needs ANTHROPIC_API_KEY)

The model decides what to do next and when it is done (chapter step 16). Everything else is
decided here: what goes in the context, whether a call is valid, what an error says, when to
stop, and what gets recorded. No agent framework: the loop is run_task() below.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from agent.mcp_client import MCPClient, ProtocolError, server_command, to_api_tool, to_tool_result
from agent.models import RHO, Model, Turn
from agent.tools import validate_input

SYSTEM_PROMPT = ("You answer questions about Halden Supply's internal workspace. Facts are in text files and "
                 "in a record store: find them with the tools, never guess. Use the calculate tool for all "
                 "arithmetic. Amounts are in euros. When you are done, end your reply with one line of the "
                 "form ANSWER: <value>.")

COMPACT_INSTRUCTION = ("Summarise the work so far for a fresh start: the facts found, with where each came from, "
                       "any open questions, and the next step. Plain text, at most 100 words. Do not call a tool.")


@dataclass
class Budget:
    """The limits of step 17. compact_at is step 24's threshold θ (None: never compact)."""
    max_turns: int = 12
    max_input_tokens: int = 60_000
    max_cost: float = 0.25
    tool_timeout: float = 10.0
    task_timeout: float = 180.0
    max_repeats: int = 3
    compact_at: int | None = None


@dataclass
class Trace:
    """Everything one run did, in order: the record the reports and the classifier read."""
    task_id: str
    model: str
    turns: list[dict] = field(default_factory=list)
    events: list[dict] = field(default_factory=list)
    stop_reason: str = ""
    final_text: str = ""
    error: str = ""
    seconds: float = 0.0

    @property
    def input_tokens(self) -> int:
        return sum(t["usage"].get("input_tokens", 0) + t["usage"].get("cache_read_input_tokens", 0)
                   + t["usage"].get("cache_creation_input_tokens", 0) for t in self.turns)

    @property
    def output_tokens(self) -> int:
        return sum(t["usage"].get("output_tokens", 0) for t in self.turns)

    @property
    def cost(self) -> float:
        return sum(t["cost"] for t in self.turns)

    @property
    def tool_results(self) -> list[str]:
        return [c["result"] for t in self.turns for c in t["calls"]]

    def save(self, path: str | Path) -> None:
        """Written after every turn, so a crashed or stopped run leaves its record behind."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        d = asdict(self) | {"input_tokens": self.input_tokens, "output_tokens": self.output_tokens,
                            "cost": round(self.cost, 6)}
        p.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")


def validate_call(tool_use: dict, specs: dict[str, dict]) -> str | None:
    """Step 7: None if the call names a declared tool with valid input; otherwise the error
    text to hand back to the model instead of sending the call."""
    name = tool_use.get("name")
    if name not in specs:
        return f"unknown tool {name!r}; tools are: {', '.join(specs)}"
    problems = validate_input(specs[name]["input_schema"], tool_use.get("input", {}))
    return f"{name}: " + "; ".join(problems) if problems else None


def _estimate(obj) -> int:
    return math.ceil(len(json.dumps(obj, ensure_ascii=False)) / RHO)


def compact(model: Model, system: str, tools: list[dict], messages: list[dict], task: str, trace: Trace) -> list[dict]:
    """Step 24: ask the model for a summary, then start a new conversation holding the task
    verbatim and the summary. A new conversation, not an edited one: the provider forbids
    editing history around its signed thinking blocks, and a fresh start never needs to."""
    asking = messages[:-1] + [{"role": "user", "content": list(messages[-1]["content"])
                               + [{"type": "text", "text": COMPACT_INSTRUCTION}]}]
    turn = model.complete(system, tools, asking)
    _record(trace, turn, model, calls=[], kind="compaction")
    summary = turn.text.strip()
    if not summary:
        trace.events.append({"event": "compaction failed: empty summary"})
        return messages
    trace.events.append({"event": "compacted", "summary_chars": len(summary)})
    return [{"role": "user", "content": f"{task}\n\nSummary of the work so far:\n{summary}"}]


def _record(trace: Trace, turn: Turn, model: Model, calls: list[dict], kind: str = "turn") -> dict:
    entry = {"kind": kind, "content": turn.content, "stop_reason": turn.stop_reason,
             "usage": turn.usage, "cost": model.cost(turn.usage), "calls": calls}
    trace.turns.append(entry)
    return entry


def run_task(task: str, model: Model, client: MCPClient, budget: Budget | None = None,
             system: str = SYSTEM_PROMPT, task_id: str = "", trace_path: str | Path | None = None) -> Trace:
    """Run one task to a stop. The final answer, if any, is trace.final_text; checking it
    against the world is the caller's job (agent/tasks.py::check)."""
    budget = budget or Budget()
    tools = [to_api_tool(t) for t in client.list_tools()]
    specs = {t["name"]: t for t in tools}
    trace = Trace(task_id=task_id, model=getattr(model, "model_id", model.name))
    messages: list[dict] = [{"role": "user", "content": task}]
    history: list[str] = []          # every executed call, for the repeated-call check
    start = time.monotonic()

    def stop(reason: str) -> Trace:
        trace.stop_reason, trace.seconds = reason, round(time.monotonic() - start, 3)
        if trace_path:
            trace.save(trace_path)
        return trace

    for k in range(1, budget.max_turns + 1):
        if time.monotonic() - start > budget.task_timeout:
            return stop("timeout")
        if budget.compact_at and trace.turns and len(messages) > 1:
            last = trace.turns[-1]["usage"]
            x_next = last.get("input_tokens", 0) + last.get("cache_read_input_tokens", 0) \
                + last.get("cache_creation_input_tokens", 0) + _estimate(messages[-2:])
            if x_next > budget.compact_at:
                trace.events.append({"event": "compacting", "before_call": k, "estimated_input": x_next})
                messages = compact(model, system, tools, messages, task, trace)
        try:
            turn = model.complete(system, tools, messages)
        except Exception as e:  # the API failed after its retries: an infrastructure failure
            trace.error = f"{type(e).__name__}: {e}"
            return stop("model error")
        messages.append({"role": "assistant", "content": turn.content})  # exactly as received
        entry = _record(trace, turn, model, calls=[])
        if turn.stop_reason == "end_turn":
            trace.final_text = turn.text
            return stop("answered")
        if turn.stop_reason == "max_tokens":
            trace.final_text = turn.text
            return stop("cut off")

        results = []
        for use in turn.tool_uses:
            key = json.dumps([use.get("name"), use.get("input")], sort_keys=True)
            if history[-(budget.max_repeats - 1):] == [key] * (budget.max_repeats - 1):
                return stop("repeated call")  # the n-th identical call in a row is not run
            t0 = time.monotonic()
            error = validate_call(use, specs)
            if error:
                block = {"type": "tool_result", "tool_use_id": use["id"], "content": error, "is_error": True}
            else:
                history.append(key)
                try:
                    block = to_tool_result(use["id"], client.call_tool(use["name"], use["input"]))
                except (ProtocolError, TimeoutError, ConnectionError) as e:
                    block = to_tool_result(use["id"], error=e)
            results.append(block)
            entry["calls"].append({"id": use["id"], "name": use.get("name"), "input": use.get("input"),
                                   "valid": error is None, "result": block["content"],
                                   "is_error": bool(block.get("is_error")),
                                   "seconds": round(time.monotonic() - t0, 3)})
        messages.append({"role": "user", "content": results})
        if trace_path:
            trace.save(trace_path)
        if trace.input_tokens > budget.max_input_tokens:
            return stop("token budget")
        if trace.cost > budget.max_cost:
            return stop("cost budget")
    return stop("turn limit")


def main() -> None:
    from agent.env import make_model
    from agent.tasks import TASKS_BY_ID, check

    ap = argparse.ArgumentParser(description="Run one task through the loop.")
    ap.add_argument("--task", default="T1")
    ap.add_argument("--model", default=None, help="scripted, or a model id (default: $AGENT_MODEL or claude-sonnet-5-5)")
    ap.add_argument("--data", default="agent_data")
    ap.add_argument("--p-wrong", type=float, default=0.0, help="scripted model only")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--silent-errors", action="store_true")
    ap.add_argument("--describe-fields", action="store_true")
    ap.add_argument("--legacy", action="store_true", help="talk to the server as a 2025-11-25 server")
    ap.add_argument("--compact-at", type=int, default=None)
    ap.add_argument("--trace", default=None, help="write the trace to this JSON file")
    ap.add_argument("--wire", action="store_true", help="also print every message sent to the tool server")
    ap.add_argument("--count-tokens", action="store_true", help="hosted model: ask the provider for the first context's size")
    a = ap.parse_args()

    task = TASKS_BY_ID[a.task]
    model = make_model(a.model, p_wrong=a.p_wrong, seed=a.seed)
    flags = [f for f, on in (("--silent-errors", a.silent_errors), ("--describe-fields", a.describe_fields),
                             ("--legacy", a.legacy)) if on]
    with MCPClient(server_command(a.data, *flags)) as client:
        if a.count_tokens and hasattr(model, "count_tokens"):
            tools = [to_api_tool(t) for t in client.list_tools()]
            n = model.count_tokens(SYSTEM_PROMPT, tools, [{"role": "user", "content": task.prompt}])
            print(f"first context, counted by the provider: {n} input tokens (chapter step 3 estimates ~840)")
        trace = run_task(task.prompt, model, client, Budget(compact_at=a.compact_at), task_id=task.id,
                         trace_path=a.trace)
    if a.wire:
        for m in client.sent:
            print("mcp ->", json.dumps(m, ensure_ascii=False)[:150])
    for i, t in enumerate(trace.turns, 1):
        text = " ".join(b.get("text", "") for b in t["content"] if b.get("type") == "text").replace("\n", " | ")
        u = t["usage"]
        read = u.get("cache_read_input_tokens", 0)
        total = u.get("input_tokens", 0) + read + u.get("cache_creation_input_tokens", 0)
        print(f"{t['kind']:<10} {i:>2}  in {total:>6}{f' (cache read {read})' if read else ''}  out {u.get('output_tokens', 0):>5}  {text[:90]}")
        for c in t["calls"]:
            flag = " ERROR" if c["is_error"] else ""
            print(f"{'':14}-> {c['name']} {json.dumps(c['input'], ensure_ascii=False)[:80]}{flag}")
            print(f"{'':17}{c['result'][:100].replace(chr(10), ' | ')}")
    for e in trace.events:
        print("event:", e)
    print(f"stop reason: {trace.stop_reason}{'  (' + trace.error + ')' if trace.error else ''}")
    est = " (estimated: the scripted model costs nothing)" if model.name == "scripted" else ""
    print(f"input tokens {trace.input_tokens:,}, output tokens {trace.output_tokens:,}, cost ${trace.cost:.4f}{est}")
    if trace.stop_reason == "answered":
        r = check(task, trace.final_text, Path(a.data))
        print(f"check: {'PASS' if r.passed else 'FAIL'}  (answer {r.value!r}, truth {r.truth!r}, {r.reason})")
    else:
        print("check: FAIL  (no answer to check)")


if __name__ == "__main__":
    main()
