"""M9 — the two agent security controls, built on M8's harness.

Chapter M9, section 7. Control 1 (the untrusted-content boundary) is `boundary.py` and
`monitor.py`; Control 2 (the action policy and the complete log) is `policy.py` and
`log.py`. `guarded.py` is M8's loop with the two control hooks; `canaries.py`,
`inject_model.py`, `seed_canaries.py`, `explore_canaries.py` and `measure.py` are the test
corpus and the measurement that produces the before/after report (Stages 0-4).

Nothing here changes an inherited M8 file. The controls import M8's harness and wrap it.
"""

from agent.controls.boundary import make_sigma, tag_untrusted
from agent.controls.log import AuditLog
from agent.controls.monitor import Flag, flag_instructions
from agent.controls.policy import CANARY_CUSTOMER, Decision, action_allowed, task_policy

__all__ = ["make_sigma", "tag_untrusted", "AuditLog", "Flag", "flag_instructions",
           "CANARY_CUSTOMER", "Decision", "action_allowed", "task_policy"]
