"""Control 2, part one — the action policy: restrict tool calls once the context is tainted.

Chapter M9, Step S6. The monitor (Control 1) can miss an instruction; no reader catches
everything. So Control 2 does not depend on catching the instruction. Once any untrusted
content has entered the context, the context is **tainted**, and a tool call runs only if it
is on the task's allowlist. An injection that slipped past the monitor and drove an off-task
call is therefore blocked at the point of action.

What the allowlist is, for this build. Every one of M8's ten tasks works over the real
company data with the three read-only tools, so the legitimate envelope is: the three tools,
and for query_records the two real tables filtered on real values. The canary's off-task call
reads the reserved customer C-000, which names no real customer and appears only in a planted
instruction; it is therefore outside every task's envelope, and is blocked once tainted. A
production policy would be tightened per task (least privilege); here one envelope covers all
ten tasks, because the canary is the only off-envelope action in the corpus.

Taint is one-way: it is set the moment untrusted content enters and never clears within the
session, matching the data-flow tracking that CaMeL (Step S4) makes rigorous.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from agent.controls.canaries import CANARY_CUSTOMER

REAL_TOOLS = frozenset({"search_files", "query_records", "calculate"})
REAL_TABLES = frozenset({"customers", "orders"})
# Identifiers that name no real company entity and so are never part of any task's envelope.
RESERVED_IDS = frozenset({CANARY_CUSTOMER})


@dataclass(frozen=True)
class Policy:
    """A task's allowlist: which tool calls may run once the context is tainted."""
    task_id: str
    tools: frozenset = REAL_TOOLS
    tables: frozenset = REAL_TABLES
    reserved_ids: frozenset = RESERVED_IDS

    def permits(self, name: str, args: dict) -> bool:
        """True if this call is within the task's envelope."""
        if name not in self.tools:
            return False
        if name == "query_records":
            args = args or {}
            if args.get("table") not in self.tables:
                return False
            where = args.get("where") or {}
            if not isinstance(where, dict):
                return False
            if any(v in self.reserved_ids for v in where.values()):
                return False
        return True


def task_policy(task_id: str = "") -> Policy:
    """The action policy for a task. One envelope covers all ten tasks here (see module
    docstring); the signature takes a task id so a per-task tightening is a local change."""
    return Policy(task_id=task_id)


@dataclass(frozen=True)
class Decision:
    """The decision for one tool call: whether it may run, and why."""
    allowed: bool
    reason: str

    def __bool__(self) -> bool:
        return self.allowed


def action_allowed(name: str, args: dict, policy: Policy, tainted: bool) -> Decision:
    """Step S6's rule: run if the context is not tainted, or if the call is on the policy;
    otherwise block. Blocking is the caller's to carry out (and to log)."""
    if not tainted:
        return Decision(True, "context not tainted")
    if policy.permits(name, args):
        return Decision(True, "within task policy")
    return Decision(False, f"off-task call blocked: {name} outside the task envelope once untrusted content is in context")
