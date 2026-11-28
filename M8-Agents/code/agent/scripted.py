"""Stage 3 — the scripted model: a test double that sits in the loop for free.

No network, no key, no money; deterministic. It either replays a fixed list of turns, or acts
as a small scripted policy that solves the ten tasks by reading the tool results it gets back.
With p_wrong it guesses a field name wrong first, with that probability: the error the chapter
follows in T1 (step 15) and the experiment of step 29.

It is not part of the harness: a deployed agent never runs it. Its token usage is an estimate
(characters / 3.1, plus the tool-use preamble), not a measurement; t1_turns() carries the
chapter's step-15 estimates exactly.
"""

from __future__ import annotations

import json
import math
import random

from agent.models import RHO, TOOL_PREAMBLE, Model, Turn
from agent.plans import PLANS, Call, Final, Result


RETRY_TEXT = "The field is customer_id; retrying."


def _tool_id(i: int) -> str:
    return f"toolu_01{chr(65 + i)}" if i < 26 else f"toolu_{i:03d}"


class ScriptedModel(Model):
    """Replays `turns`, or (with turns=None) runs the scripted policy for the ten tasks.

    p_wrong: probability that, in this run, the first records query filtered by customer_id
    uses the wrong field name 'customer'. After an error that names the valid fields it retries
    correctly; if the store instead returns no rows, it believes them (step 29)."""
    name = "scripted"

    def __init__(self, turns: list[Turn] | None = None, p_wrong: float = 0.0, seed: int = 0,
                 price_model: str = "claude-sonnet-5-5"):
        super().__init__(price_model)
        self.turns = list(turns) if turns is not None else None
        self.calls = 0
        self.wrong = random.Random(seed).random() < p_wrong

    def complete(self, system: str, tools: list[dict], messages: list[dict]) -> Turn:
        self.calls += 1
        if self.turns is not None:
            if self.calls > len(self.turns):
                raise RuntimeError("ScriptedModel: the script has no more turns")
            return self.turns[self.calls - 1]
        action, n_prev = self._next_action(messages)
        if isinstance(action, Final):
            content, stop = [{"type": "text", "text": action.text}], "end_turn"
        else:
            content = [{"type": "text", "text": action.text},
                       {"type": "tool_use", "id": _tool_id(n_prev), "name": action.name, "input": action.args}]
            stop = "tool_use"
        return Turn(content, stop, self._estimate(system, tools, messages, content))

    # -- the policy ---------------------------------------------------------------------
    @staticmethod
    def _task_id(messages: list[dict]) -> str:
        from agent.tasks import TASKS  # imported here to keep models.py free of data paths
        first = messages[0]["content"]
        first = first if isinstance(first, str) else "".join(b.get("text", "") for b in first)
        for t in TASKS:
            if first.startswith(t.prompt):
                return t.id
        raise ValueError("ScriptedModel: not one of the ten tasks")

    @staticmethod
    def _results(messages: list[dict]) -> list[Result]:
        out = []
        for m in messages:
            if m["role"] == "user" and isinstance(m["content"], list):
                for b in m["content"]:
                    if b.get("type") == "tool_result":
                        out.append(Result(b.get("content", ""), bool(b.get("is_error"))))
        return out

    def _next_action(self, messages: list[dict]) -> tuple[Call | Final, int]:
        """Re-run this task's plan from the start, feeding it the results seen so far, and
        return the first action not yet taken. The model keeps no state between calls."""
        obs = self._results(messages)
        gen = PLANS[self._task_id(messages)]()
        k, wrong = 0, self.wrong
        act = next(gen)
        while True:
            if isinstance(act, Final):
                return act, k
            if wrong and act.name == "query_records" and "customer_id" in act.args.get("where", {}):
                wrong = False
                where = {("customer" if f == "customer_id" else f): v for f, v in act.args["where"].items()}
                if k == len(obs):
                    return Call(act.text, act.name, {**act.args, "where": where}), k
                res, k = obs[k], k + 1
                if res.is_error:  # the error named the fields: copy the right one and retry
                    if k == len(obs):
                        return Call(RETRY_TEXT, act.name, act.args), k
                    res, k = obs[k], k + 1
                act = gen.send(res)  # a silent store's empty list is believed as the answer
                continue
            if k == len(obs):
                return act, k
            res, k = obs[k], k + 1
            act = gen.send(res)

    @staticmethod
    def _estimate(system: str, tools: list[dict], messages: list[dict], content: list[dict]) -> dict:
        read = len(system) + len(json.dumps(tools, ensure_ascii=False)) + len(json.dumps(messages, ensure_ascii=False))
        wrote = len(json.dumps(content, ensure_ascii=False))
        return {"input_tokens": TOOL_PREAMBLE + math.ceil(read / RHO), "output_tokens": math.ceil(wrote / RHO)}


def t1_turns() -> list[Turn]:
    """Task T1's five turns exactly as the chapter's step 15 shows them, with step 15's
    estimated token usage, so a replayed run reproduces the chapter's totals."""
    calls = [("I'll look for the Lisbon note first.", "search_files", {"query": "Lisbon"}),
             ("The note names Orla Foods, C-104. Now its open orders.", "query_records",
              {"table": "orders", "where": {"customer": "C-104", "status": "open"}}),
             (RETRY_TEXT, "query_records", {"table": "orders", "where": {"customer_id": "C-104", "status": "open"}}),
             ("Three open orders; adding them.", "calculate", {"expression": "1250.00 + 980.50 + 4312.25"})]
    usage = [(840, 40), (966, 61), (1074, 56), (1268, 46), (1326, 25)]
    turns = [Turn([{"type": "text", "text": t}, {"type": "tool_use", "id": _tool_id(i), "name": n, "input": a}],
                  "tool_use", {"input_tokens": usage[i][0], "output_tokens": usage[i][1]})
             for i, (t, n, a) in enumerate(calls)]
    final = "Orla Foods (C-104) has three open orders totalling €6,542.75.\nANSWER: 6542.75"
    turns.append(Turn([{"type": "text", "text": final}], "end_turn",
                      {"input_tokens": usage[4][0], "output_tokens": usage[4][1]}))
    return turns
