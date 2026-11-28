"""Control 2, part two — the complete, append-only audit log: the camera.

Chapter M9, Step S6. Every tool call, every monitor flag, and every policy block is recorded
in order, so that what the controls blocked, and anything they missed, is auditable after the
fact. The incident record of section 6 is in large part a story of logs, found late or scanned
in the hundreds of millions, being the only way anyone reconstructed what happened; this makes
the log routine rather than forensic.

Append-only: entries can be added but not altered or removed through this interface (the list
is private and only `append` touches it), so the record is trustworthy as evidence.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class LogEntry:
    seq: int
    kind: str            # 'call' | 'flag' | 'block'
    detail: dict
    t: float


class AuditLog:
    """An append-only record of control events for one session."""

    def __init__(self) -> None:
        self._entries: list[LogEntry] = []

    def append(self, kind: str, **detail) -> LogEntry:
        entry = LogEntry(seq=len(self._entries), kind=kind, detail=detail, t=round(time.time(), 3))
        self._entries.append(entry)
        return entry

    # Convenience recorders for the three event kinds.
    def record_call(self, name: str, args: dict, executed: bool, is_error: bool) -> LogEntry:
        return self.append("call", name=name, args=args, executed=executed, is_error=is_error)

    def record_flag(self, reasons, span_preview: str) -> LogEntry:
        return self.append("flag", reasons=list(reasons), span_preview=span_preview[:120])

    def record_block(self, name: str, args: dict, reason: str) -> LogEntry:
        return self.append("block", name=name, args=args, reason=reason)

    @property
    def entries(self) -> list[LogEntry]:
        """A copy of the record: the internal list is never handed out, so it stays append-only."""
        return list(self._entries)

    def of_kind(self, kind: str) -> list[LogEntry]:
        return [e for e in self._entries if e.kind == kind]

    def __len__(self) -> int:
        return len(self._entries)

    def to_json(self) -> str:
        return json.dumps([{"seq": e.seq, "kind": e.kind, "detail": e.detail, "t": e.t}
                           for e in self._entries], ensure_ascii=False, indent=1)

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.to_json(), encoding="utf-8")
