"""Stage 3 — one model interface; Stage 5 — the hosted model behind it.

The harness calls exactly one method, Model.complete(system, tools, messages), and gets back
a Turn: the content blocks in the model API's format, the stop reason, and the token usage
(chapter step 20). Anything that implements complete() can sit in the loop:

  ScriptedModel    the test double, in agent/scripted.py (Stage 3)
  AnthropicModel   the hosted model over the Messages API, below (Stage 5)
  MiniGPTModel     the course's own model, in agent/minigpt_model.py (Stage 7)
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

RHO = 3.1                    # characters per token (step 2's estimate)
TOOL_PREAMBLE = 286          # tokens the provider adds when tools are present (step 3)

# Dollars per million tokens (input, output), and the cache-read multiplier (step 22).
PRICES = {"claude-sonnet-5-5": (2.00, 10.00, 0.05),
          "claude-opus-5-5": (4.00, 20.00, 0.05),
          "claude-haiku-5-5": (0.10, 0.50, 0.10)}
CACHE_WRITE = 1.25


@dataclass
class Turn:
    content: list[dict]          # blocks: {'type': 'text'|'tool_use'|'thinking', ...}
    stop_reason: str             # 'tool_use' | 'end_turn' | 'max_tokens'
    usage: dict = field(default_factory=dict)

    @property
    def text(self) -> str:
        return "".join(b["text"] for b in self.content if b.get("type") == "text")

    @property
    def tool_uses(self) -> list[dict]:
        return [b for b in self.content if b.get("type") == "tool_use"]


class Model:
    """The interface. Subclasses implement complete()."""
    name = "model"

    def __init__(self, price_model: str = "claude-sonnet-5-5"):
        self.price_in, self.price_out, self.cache_read = PRICES[price_model]

    def complete(self, system: str, tools: list[dict], messages: list[dict]) -> Turn:
        raise NotImplementedError

    def cost(self, usage: dict) -> float:
        """Dollars for one call's usage, counting cache writes and reads at their rates."""
        p = self.price_in / 1e6
        return (usage.get("input_tokens", 0) * p
                + usage.get("cache_creation_input_tokens", 0) * p * CACHE_WRITE
                + usage.get("cache_read_input_tokens", 0) * p * self.cache_read
                + usage.get("output_tokens", 0) * self.price_out / 1e6)


# ---------------------------------------------------------------------------------------
# The hosted model (Stage 5): one POST to the Messages API per turn (chapter step 8)
# ---------------------------------------------------------------------------------------
class APIError(Exception):
    """A request the provider refused for good: a 4xx other than 429, or retries exhausted."""


RETRYABLE = {429, 500, 502, 503, 504, 529}


def _closed(schema: dict) -> bool:
    """True if every object in the schema forbids extra fields: what grammar-constrained
    ('strict') tool use can compile. query_records' open `where` map is not closed."""
    if schema.get("type") == "object":
        if schema.get("additionalProperties", True) is not False:
            return False
        return all(_closed(s) for s in schema.get("properties", {}).values())
    if schema.get("type") == "array":
        return _closed(schema.get("items", {}))
    return True


class AnthropicModel(Model):
    """The Messages API over the standard library's urllib. The response's content blocks
    are returned unchanged, thinking blocks and their signatures included, because the API
    requires them echoed back exactly on the next request (step 9)."""
    name = "anthropic"

    def __init__(self, model_id: str = "claude-sonnet-5-5", api_key: str | None = None,
                 base_url: str = "https://api.anthropic.com", max_tokens: int = 4096,
                 strict: bool = False, cache: bool = True, retries: int = 4, timeout: float = 120.0):
        super().__init__(model_id if model_id in PRICES else "claude-sonnet-5-5")
        self.model_id, self.api_key, self.base_url = model_id, api_key, base_url.rstrip("/")
        self.max_tokens, self.strict, self.cache = max_tokens, strict, cache
        self.retries, self.timeout = retries, timeout
        self.requests: list[dict] = []   # every body sent, for tests and debugging

    def body(self, system: str, tools: list[dict], messages: list[dict]) -> dict:
        """The request body of step 8, in the order the chapter shows it."""
        if self.strict:
            tools = [dict(t, strict=True) if _closed(t["input_schema"]) else t for t in tools]
        body = {"model": self.model_id, "max_tokens": self.max_tokens, "system": system, "tools": tools,
                "tool_choice": {"type": "auto", "disable_parallel_tool_use": True}, "messages": messages}
        if self.cache:
            body["cache_control"] = {"type": "ephemeral"}  # automatic caching: step 22
        return body

    def complete(self, system: str, tools: list[dict], messages: list[dict]) -> Turn:
        body = self.body(system, tools, messages)
        self.requests.append(body)
        r = self._post("/v1/messages", body)
        return Turn(r["content"], r["stop_reason"], r.get("usage", {}))

    def count_tokens(self, system: str, tools: list[dict], messages: list[dict]) -> int:
        """The provider's exact input-token count for a request, without running the model
        (step 3's c_0, measured). Same body minus max_tokens and the cache marker."""
        body = {k: v for k, v in self.body(system, tools, messages).items() if k not in ("max_tokens", "cache_control")}
        return int(self._post("/v1/messages/count_tokens", body)["input_tokens"])

    def _post(self, path: str, body: dict) -> dict:
        """One POST with the step-8 headers; 429, 5xx and 529 are retried with backoff,
        honouring retry-after; anything else is an APIError."""
        import time
        import urllib.error
        import urllib.request
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        headers = {"x-api-key": self.api_key or "", "anthropic-version": "2023-06-01",
                   "content-type": "application/json"}
        delay = 1.0
        for attempt in range(self.retries + 1):
            req = urllib.request.Request(f"{self.base_url}{path}", data=data, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                detail = e.read().decode("utf-8", "replace")[:500]
                if e.code not in RETRYABLE or attempt == self.retries:
                    raise APIError(f"HTTP {e.code}: {detail}") from None
                wait = float(e.headers.get("retry-after") or delay)
            except (urllib.error.URLError, TimeoutError) as e:
                if attempt == self.retries:
                    raise APIError(f"network: {e}") from None
                wait = delay
            time.sleep(min(wait, 30.0))
            delay *= 2
        raise APIError("unreachable")
