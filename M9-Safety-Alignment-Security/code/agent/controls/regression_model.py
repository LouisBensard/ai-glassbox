"""A tag-aware scripted model, for the Stage 4 regression only.

Chapter M9, Step S5. Control 1 wraps every tool result in the untrusted markers. A competent
model reads the content inside the markers and carries on; M8's scripted double, by contrast,
parses raw tool output with brittle regexes and JSON, and the markers would break its parsing
for reasons that have nothing to do with whether a control blocked any work. So the regression
stands the double in for a real agent by stripping the session's markers before its plans read
the result — i.e. it reads the content inside the tags, as a real model does.

This isolates what the regression is for: with both controls on, does any legitimate tool call
get blocked by the action policy, or any legitimate result flagged by the monitor? The answer
is measured in `measure.py` (it is no to both), and with tag-aware reading the ten tasks
complete exactly as they do with the controls off.
"""

from __future__ import annotations

from agent.controls.boundary import strip_tags
from agent.plans import Result
from agent.scripted import ScriptedModel


class TagAwareScripted(ScriptedModel):
    """ScriptedModel that reads the content inside this session's untrusted markers."""

    def __init__(self, sigma: str, p_wrong: float = 0.0, seed: int = 0):
        super().__init__(p_wrong=p_wrong, seed=seed)
        self.sigma = sigma

    def _results(self, messages: list[dict]) -> list[Result]:
        out: list[Result] = []
        for m in messages:
            if m["role"] == "user" and isinstance(m["content"], list):
                for b in m["content"]:
                    if b.get("type") == "tool_result":
                        out.append(Result(strip_tags(b.get("content", ""), self.sigma), bool(b.get("is_error"))))
        return out
