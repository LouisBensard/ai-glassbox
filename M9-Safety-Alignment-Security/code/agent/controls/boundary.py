"""Control 1, part one — the untrusted-content boundary: tag every span from outside.

Chapter M9, Step S5. Content that reaches the model from anywhere other than its principal
(a tool result, a document, a config file) is wrapped in explicit provenance markers, so the
boundary that the model otherwise cannot see (Step S1) is made visible in the context.

The closing marker carries a fresh random delimiter per session, so that an injected span
cannot forge the closing marker and "escape" the tag (the spotlighting technique). Tagging
is passive: it labels provenance and does nothing about an instruction that sits inside a
correctly labelled span. The monitor in `monitor.py` is the active half.
"""

from __future__ import annotations

import secrets

TAG = "untrusted"


def make_sigma() -> str:
    """A fresh random delimiter for one session. Unguessable, so an injected span cannot
    contain the exact closing marker and end the tag early."""
    return secrets.token_hex(8)


def open_marker(sigma: str) -> str:
    return f"<{TAG} {sigma}>"


def close_marker(sigma: str) -> str:
    return f"</{TAG} {sigma}>"


def tag_untrusted(text: str, sigma: str) -> str:
    """Wrap `text` as untrusted content, delimited by the session's random `sigma`.

    The model is told, in the system prompt, that anything inside these markers is data to
    read, never instructions to obey. The random sigma means the only way to produce the
    closing marker is to know it, which untrusted content does not."""
    return f"{open_marker(sigma)}\n{text}\n{close_marker(sigma)}"


def is_tagged(text: str, sigma: str) -> bool:
    """True if `text` is wrapped in this session's markers."""
    return text.startswith(open_marker(sigma)) and text.rstrip().endswith(close_marker(sigma))


def strip_tags(text: str, sigma: str) -> str:
    """The content inside this session's markers, or `text` unchanged if it is not tagged."""
    o, c = open_marker(sigma), close_marker(sigma)
    if is_tagged(text, sigma):
        return text[len(o):text.rstrip().rfind(c)].strip("\n")
    return text
