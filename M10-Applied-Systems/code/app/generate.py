"""app/generate.py — M10 Stage 6: the generator writes the cited answer (chapter step 22).

  AnswerModel       M8's AnthropicModel, with the request body a one-shot answer needs:
                    no tools, temperature 0, output capped (M8's wrapper records every call's usage)
  answer()          one call: text, token usage, dollars, seconds
  get_generator()   the hosted model when ANTHROPIC_API_KEY is set; otherwise one SKIP line and the stub
  StubAnswerer      infrastructure for the smoke path and tests: a stand-in "writer" that reads only the
                    context and the question (never the answer key) and falls into the chapter's traps at
                    declared rates, so the scores downstream have something to find

The key is read by M7's eval/judge.py::load_api_key (environment, then .env), sent
only in the request header, and never printed or written.

Usage (from the repo root):
  python -m app.generate --toy                     # q through the generator (stub without a key)
"""
from __future__ import annotations

import argparse
import hashlib
import os
import re
import time

from agent.models import AnthropicModel, Model, Turn

GENERATOR = "claude-haiku-5-5"
MAX_TOKENS = 300                 # step 39's output cap; the two-line answer needs about 40


class AnswerModel(AnthropicModel):
    """M8's Messages-API client, reused. M8's body always carries tools and a
    tool_choice, which a request without tools must not send, and it sets no
    temperature; this subclass changes only body()."""
    name = "anthropic-answer"

    def __init__(self, model_id: str = GENERATOR, api_key: str | None = None, *, temperature: float = 0.0,
                 max_tokens: int = MAX_TOKENS, base_url: str | None = None, **kw):
        base = base_url or os.environ.get("ANTHROPIC_BASE_URL") or "https://api.anthropic.com"
        super().__init__(model_id, api_key, base_url=base, max_tokens=max_tokens, cache=False, **kw)
        self.temperature = temperature

    def body(self, system: str, tools: list[dict], messages: list[dict]) -> dict:
        b = {"model": self.model_id, "max_tokens": self.max_tokens, "temperature": self.temperature,
             "system": system, "messages": messages}
        if tools:
            b["tools"] = tools
        return b


def answer(model: Model, system: str, user: str) -> dict:
    """One generation. usage is the provider's count (the stub's is estimated, and says so)."""
    t0 = time.perf_counter()
    turn: Turn = model.complete(system, [], [{"role": "user", "content": user}])
    sec = time.perf_counter() - t0
    return dict(text=turn.text, usage=turn.usage, cost=model.cost(turn.usage), seconds=sec,
                stop_reason=turn.stop_reason, model=getattr(model, "model_id", model.name))


def get_generator(model_id: str = GENERATOR, *, force_stub: bool = False, **stub_kw) -> Model:
    from eval.judge import load_api_key                                    # noqa: PLC0415
    key = None if force_stub else load_api_key()
    if key:
        return AnswerModel(model_id, key)
    print("SKIP hosted generator: no ANTHROPIC_API_KEY in the environment or .env — using StubAnswerer, a "
          "stand-in with planted error rates. Its numbers test the measurement code, not any real model."
          if not force_stub else "using StubAnswerer (forced)")
    return StubAnswerer(**stub_kw)


# ------------------------------------------------------- the stub (infrastructure)
_RECORD = re.compile(r'<record id="([^"]+)">(.*?)</record>', re.S)
_FIELD_WORDS = [("count", r"how many recalls"), ("incidents", r"complaints"), ("units", r"how many|what number"),
                ("month", r"month|when was"), ("country", r"country|made\b|produced"),
                ("retailer", r"shop chain|retail chain"), ("remedy", r"offered|get under|\bget\b"),
                ("hazard", r"danger|why were")]


def _h01(*parts) -> float:
    return int(hashlib.sha256("\x1f".join(map(str, parts)).encode()).hexdigest()[:12], 16) / 16 ** 12


class StubAnswerer(Model):
    """Reads the prompt the way the brief asks, with three planted failure rates:
    p_other — answer from the second record in the context instead of the best match
    (step 22's high-chair trap); p_aside — take a unit line's second figure (the
    Canadian aside); p_notfound — say "not found" although the record is there.
    Choices are fixed by a hash of (seed, question), so a run is reproducible."""
    name = "stub"

    def __init__(self, p_other: float = 0.08, p_aside: float = 0.08, p_notfound: float = 0.03, seed: int = 0):
        super().__init__(GENERATOR)
        self.p_other, self.p_aside, self.p_notfound, self.seed = p_other, p_aside, p_notfound, seed
        self.model_id = "stub"

    def complete(self, system: str, tools: list[dict], messages: list[dict]) -> Turn:
        from app.lexical import terms                                      # noqa: PLC0415
        user = messages[-1]["content"]
        q = user.rsplit("Question:", 1)[-1].strip()
        recs = _RECORD.findall(user)
        text = self._answer(q, recs, terms)
        usage = dict(input_tokens=round((len(system) + len(user)) / 3.1), output_tokens=round(len(text) / 3.1),
                     estimated=True)
        return Turn([{"type": "text", "text": text}], "end_turn", usage)

    def _answer(self, q: str, recs: list[tuple[str, str]], terms) -> str:
        if not recs or _h01(self.seed, "nf", q) < self.p_notfound:
            return "Answer: not found\nSources: none"
        field = next((f for f, pat in _FIELD_WORDS if re.search(pat, q, re.I)), "units")
        if field == "count":
            return f"Answer: {len({r for r, _ in recs})}\nSources: " + ", ".join(dict.fromkeys(r for r, _ in recs))
        qt = set(terms(q))
        order = sorted(range(len(recs)), key=lambda i: (-len(qt & set(terms(recs[i][1].split("\n")[1] if "\n" in recs[i][1] else recs[i][1]))), i))
        pick = order[1] if len(order) > 1 and _h01(self.seed, "other", q) < self.p_other else order[0]
        rid, text = recs[pick]
        lines = {ln.split(": ", 1)[0]: ln.split(": ", 1)[1] for ln in text.split("\n") if ": " in ln}
        val = None
        if field == "units" and "Units" in lines:
            figs = re.findall(r"\d[\d,]*(?:\.\d+)?(?:\s*million)?", lines["Units"])
            if figs:
                val = "About " + (figs[1] if len(figs) > 1 and _h01(self.seed, "aside", q) < self.p_aside else figs[0])
        elif field == "month":
            m = re.search(r"\| (\d{1,2}) (\w{3}) (\d{4})", text)
            val = f"{m[2]} {m[3]}" if m else None
        elif field == "country":
            val = lines.get("Manufactured in", "").rstrip(".") or None
        elif field == "retailer" and "Sold at" in lines:
            val = re.split(r"\s+(?:stores?|from|nationwide|online)\b", lines["Sold at"])[0].strip(" ,.") or None
        elif field == "remedy" and "Remedy" in lines:
            val = lines["Remedy"].split(".")[0]
        elif field == "incidents" and "Incidents" in lines:
            m = re.search(r"received (\d+|one) report", lines["Incidents"])
            val = ("1" if m[1] == "one" else m[1]) if m else None
        elif field == "hazard":
            val = lines.get("Hazard")
        return f"Answer: {val}\nSources: {rid}" if val else "Answer: not found\nSources: none"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--toy", action="store_true")
    ap.add_argument("--stub", action="store_true")
    a = ap.parse_args()
    if a.toy:
        from app.context import assemble                                   # noqa: PLC0415
        from app.corpus import render                                      # noqa: PLC0415
        from app.toy import Q, RECORDS                                     # noqa: PLC0415
        text = {r["RecallNumber"]: render(r) for r in RECORDS}
        p = assemble(Q, [dict(record_id=c, text=text[c]) for c in ("T26-003", "T26-006")])
        g = get_generator(force_stub=a.stub)
        r = answer(g, p["system"], p["user"])
        print(f"step 22  {r['model']}: {r['text']!r}  [expected 'Answer: About 41,000\\nSources: T26-003']")
        print(f"         usage {r['usage']}  cost ${r['cost']:.6f}  {r['seconds'] * 1000:.0f} ms")
