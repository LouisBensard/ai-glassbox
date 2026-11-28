"""minigpt/eval/judge.py — M7 Stage 5: the examiner (chapter Part 5, §5.1, steps 10–12).

  load_api_key       ANTHROPIC_API_KEY from the environment, else from a .env file; never printed
  AnthropicClient    the Messages API over the standard library (urllib): retries, no SDK needed
  AnthropicJudge     a pairwise judge: question + two answers, no key, "first, second, or tie"
  StubJudge          a deterministic stand-in with PLANTED position, length and self-preference
                     biases — used whenever no key is present, and in the tests, so every
                     calibration measurement can be checked against a known answer
  AnthropicJudge.grade / StubJudge.grade   rubric grading, pass or fail (the judge as a second rater, step 23)
  get_judge          the real judge if a key is present, otherwise the stub, with a clear SKIP line
  judge_both_orders  step 10's protocol: every pair judged twice, order swapped
  make_pairs         step 10's pairs from two run directories: items whose outputs differ

Secrets: the key is read from ANTHROPIC_API_KEY or from .env (which .gitignore keeps out of
git; .env.example holds a placeholder).  It is sent only in the x-api-key header to the API
URL and is never written to a log, a manifest or an output file.

Usage (from the repo root):
  python eval/judge.py --runs eval_out/runs/dpo_greedy eval_out/runs/grpo_greedy --items eval_out/items_c150_smoke.jsonl
  ... --stub      # force the stub even when a key is present
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root

JUDGE_MODEL = "claude-sonnet-5-5"          # the judge (approved resolution)
OTHER_MODEL = "claude-haiku-5-5"           # the comparison writer for step 12 — same family: the caveat stands
API_URL = "https://api.anthropic.com/v1/messages"
API_VERSION = "2023-06-01"
PROMPT_VERSION = "pairwise-v1"
PAIRWISE_PROMPT = ("Here is a question and two answers to it.\n\n"
                   "Question:\n{question}\n\n"
                   "First answer:\n{first}\n\n"
                   "Second answer:\n{second}\n\n"
                   "Which answer is better? Reply first, second, or tie.")

RUBRIC_PROMPT = ("Here is an instruction, a rubric and an answer.\n\n"
                 "Instruction:\n{prompt}\n\n"
                 "Rubric (every criterion must hold):\n{criteria}\n\n"
                 "Answer:\n{output}\n\n"
                 "Does the answer meet every criterion? Reply pass or fail.")


def format_rubric(rubric: list[dict]) -> str:
    return "\n".join(f"{k + 1}. {c['criterion']} (passes: \"{c['pass_example']}\"; fails: \"{c['fail_example']}\")"
                     for k, c in enumerate(rubric))


def parse_grade(text: str) -> str:
    t = text.strip().lower()
    hits = [(t.find(w), w) for w in ("pass", "fail") if w in t]
    return min(hits)[1] if hits else "invalid"


# ------------------------------------------------------------------ the key
def load_api_key(env_path: str = ".env") -> str | None:
    """ANTHROPIC_API_KEY from the environment, else from KEY=VALUE lines in .env.
    Returns None if neither has a non-placeholder value."""
    key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if not key and os.path.exists(env_path):
        for line in open(env_path, encoding="utf-8"):
            line = line.strip()
            if line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == "ANTHROPIC_API_KEY":
                key = v.strip().strip('"').strip("'")
    if not key or "REPLACE-ME" in key:
        return None
    return key


# ------------------------------------------------------------- the client
class JudgeError(RuntimeError):
    pass


class AnthropicClient:
    """POST /v1/messages with the standard library.  Retries 429, 500, 502, 503, 504 and 529
    with exponential backoff (honouring retry-after); any other error is raised at once."""

    RETRY = {429, 500, 502, 503, 504, 529}

    def __init__(self, api_key: str, *, url: str | None = None, timeout: float = 60.0, max_retries: int = 5):
        self._key = api_key
        base = os.environ.get("ANTHROPIC_BASE_URL", "").rstrip("/")
        self.url = url or (base + "/v1/messages" if base else API_URL)
        self.timeout, self.max_retries = timeout, max_retries
        self.calls = 0

    def __repr__(self) -> str:                      # never show the key
        return f"AnthropicClient(url={self.url!r})"

    def message(self, model: str, user: str, *, system: str | None = None, max_tokens: int = 16,
                temperature: float = 0.0) -> str:
        body = dict(model=model, max_tokens=max_tokens, temperature=temperature,
                    messages=[dict(role="user", content=user)])
        if system:
            body["system"] = system
        data = json.dumps(body).encode()
        headers = {"x-api-key": self._key, "anthropic-version": API_VERSION, "content-type": "application/json"}
        delay = 1.0
        for attempt in range(self.max_retries + 1):
            req = urllib.request.Request(self.url, data=data, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    out = json.loads(r.read())
                self.calls += 1
                return "".join(b.get("text", "") for b in out.get("content", []) if b.get("type") == "text")
            except urllib.error.HTTPError as e:
                detail = e.read().decode(errors="replace")[:300]
                if e.code in self.RETRY and attempt < self.max_retries:
                    wait = float(e.headers.get("retry-after") or delay)
                    time.sleep(min(wait, 30.0))
                    delay *= 2
                    continue
                raise JudgeError(f"HTTP {e.code} from the API: {detail}") from None
            except urllib.error.URLError as e:
                if attempt < self.max_retries:
                    time.sleep(delay); delay *= 2
                    continue
                raise JudgeError(f"cannot reach {self.url}: {e.reason}") from None
        raise JudgeError("retries exhausted")


def parse_verdict(text: str) -> str:
    """The first of first / second / tie in the reply; anything else is 'invalid' (counted as a tie)."""
    t = text.strip().lower()
    for w in ("first", "second", "tie"):
        if t.startswith(w):
            return w
    hits = [(t.find(w), w) for w in ("first", "second", "tie") if w in t]
    return min(hits)[1] if hits else "invalid"


# ------------------------------------------------------------- the judges
class AnthropicJudge:
    kind = "anthropic"

    def __init__(self, client: AnthropicClient, model: str = JUDGE_MODEL, temperature: float = 0.0):
        self.client, self.model, self.temperature = client, model, temperature

    def describe(self) -> dict:
        return dict(kind=self.kind, model=self.model, prompt_version=PROMPT_VERSION, prompt=PAIRWISE_PROMPT,
                    temperature=self.temperature, api_version=API_VERSION)

    def grade(self, prompt: str, rubric: list[dict], output: str, meta: dict | None = None) -> dict:
        """Rubric grading, pointwise: Part 7's judge as a second rater (step 23)."""
        raw = self.client.message(self.model, RUBRIC_PROMPT.format(prompt=prompt, criteria=format_rubric(rubric),
                                                                   output=output), max_tokens=8, temperature=self.temperature)
        return dict(label=parse_grade(raw), raw=raw)

    def pairwise(self, question: str, first: str, second: str, meta: dict | None = None) -> dict:
        raw = self.client.message(self.model, PAIRWISE_PROMPT.format(question=question, first=first, second=second),
                                  max_tokens=8, temperature=self.temperature)
        return dict(verdict=parse_verdict(raw), raw=raw)


def _hash01(*parts) -> float:
    h = hashlib.sha256("\x1f".join(map(str, parts)).encode()).digest()
    return (int.from_bytes(h[:8], "big") + 0.5) / 2 ** 64


class StubJudge:
    """A judge with a declared taste and planted biases, so every bias measurement has a
    known right answer (steps 10–12).  For an ordered presentation (first, second):

        z = L(first, second) + β_pos,
        L(x, y) = s·[q(x) − q(y)] + γ·[ℓ(x) − ℓ(y)] + σ_sp·[own(x) − own(y)] + ε(x, y),

    with ε(x, y) = −ε(y, x) a logistic draw fixed by a hash of the pair.  Verdict: 'tie' if
    |z| < tie_band, else 'first' if z > 0, else 'second'.  With β_pos = 0 and tie_band = 0
    the verdict never depends on order, and P(x preferred) = σ(s·Δq + γ·Δℓ + σ_sp·Δown)
    exactly — the model step 11 fits.  With β_pos > 0 the order decides exactly the pairs
    with |L| < β_pos: position wins where there is least to decide on (step 10)."""

    kind = "stub"

    def __init__(self, *, quality=None, quality_scale: float = 2.0, position_bias: float = 0.0, gamma: float = 0.0,
                 self_pref: float = 0.0, tie_band: float = 0.0, length=None, seed: int = 0,
                 truth=None, grade_noise: float = 0.0):
        self.quality = quality or (lambda question, answer, meta: 0.0)
        self.truth = truth or (lambda prompt, output, meta: len(output.split()) >= 3)
        self.grade_noise = grade_noise
        self.length = length or (lambda s: len(s.split()))
        self.s, self.beta, self.gamma, self.sp, self.tie = quality_scale, position_bias, gamma, self_pref, tie_band
        self.seed = seed
        self.calls = 0

    def describe(self) -> dict:
        return dict(kind=self.kind, planted=dict(quality_scale=self.s, position_bias=self.beta, gamma=self.gamma,
                                                 self_pref=self.sp, tie_band=self.tie, seed=self.seed,
                                                 grade_noise=self.grade_noise))

    def latent(self, question: str, x: str, y: str, mx: dict | None = None, my: dict | None = None) -> float:
        mx, my = mx or {}, my or {}
        lo, hi = sorted([x, y])
        u = _hash01(self.seed, question, lo, hi)
        eps = math.log(u / (1 - u)) * (1 if x == lo else -1)
        if x == y:
            eps = 0.0
        return (self.s * (self.quality(question, x, mx) - self.quality(question, y, my))
                + self.gamma * (self.length(x) - self.length(y))
                + self.sp * (float(mx.get("own", 0)) - float(my.get("own", 0))) + eps)

    def grade(self, prompt: str, rubric: list[dict], output: str, meta: dict | None = None) -> dict:
        """The stub's rubric grade: its declared truth, flipped with probability grade_noise (fixed by a hash)."""
        self.calls += 1
        ok = bool(self.truth(prompt, output, meta or {}))
        if _hash01(self.seed, "grade", prompt, output) < self.grade_noise:
            ok = not ok
        return dict(label="pass" if ok else "fail", raw=f"stub truth {'pass' if ok else 'fail'}")

    def pairwise(self, question: str, first: str, second: str, meta: dict | None = None) -> dict:
        meta = meta or {}
        self.calls += 1
        z = self.latent(question, first, second, meta.get("first"), meta.get("second")) + self.beta
        v = "tie" if abs(z) < self.tie else ("first" if z > 0 else "second")
        return dict(verdict=v, raw=f"stub z={z:+.3f}")


def get_judge(*, force_stub: bool = False, stub_kwargs: dict | None = None, model: str = JUDGE_MODEL):
    """The real judge when a key exists, else the stub — with one line saying which, never a crash."""
    key = None if force_stub else load_api_key()
    if key:
        return AnthropicJudge(AnthropicClient(key), model=model)
    print("SKIP real judge: no ANTHROPIC_API_KEY in the environment or .env — using StubJudge with planted "
          "biases instead. Its numbers test the measurement code, not any real model." if not force_stub else
          "using StubJudge (forced with --stub)")
    return StubJudge(**(stub_kwargs or {}))


# --------------------------------------------------------- the protocol
def judge_both_orders(judge, pairs: list[dict], *, log_every: int = 0) -> list[dict]:
    """Step 10: each pair {id, question, a, b, meta_a?, meta_b?} judged as (a, b) and as (b, a).
    'chosen' is translated from slots back to responses: 'a', 'b' or 'tie' (an invalid reply is a tie)."""
    out = []
    for n, p in enumerate(pairs):
        ma, mb = p.get("meta_a", {}), p.get("meta_b", {})
        r1 = judge.pairwise(p["question"], p["a"], p["b"], dict(first=ma, second=mb))
        r2 = judge.pairwise(p["question"], p["b"], p["a"], dict(first=mb, second=ma))
        c1 = {"first": "a", "second": "b"}.get(r1["verdict"], "tie")
        c2 = {"first": "b", "second": "a"}.get(r2["verdict"], "tie")
        out.append(dict(id=p["id"], slot1=r1["verdict"], slot2=r2["verdict"], chosen1=c1, chosen2=c2,
                        raw1=r1["raw"], raw2=r2["raw"]))
        if log_every and (n + 1) % log_every == 0:
            print(f"  judged {n + 1}/{len(pairs)} pairs")
    return out


def make_pairs(items, recs_a: list[dict], recs_b: list[dict]) -> list[dict]:
    """Step 10's 40 pairs, in general: every item whose two greedy outputs differ as text.
    The judge sees the question without the template's 'Answer:' line, and the answers
    without the end-of-text marker.  The key is never put in the pair."""
    from eval.scorers import cut
    ga = {r["id"]: r["output"] for r in recs_a if r["sample"] == "greedy"}
    gb = {r["id"]: r["output"] for r in recs_b if r["sample"] == "greedy"}
    pairs = []
    for it in items:
        a, b = cut(ga[it.id]).strip(), cut(gb[it.id]).strip()
        if a != b:
            q = it.prompt.replace("Question:", "").replace("\nAnswer:", "").strip()
            pairs.append(dict(id=it.id, question=q, a=a, b=b))
    return pairs


def main() -> None:
    from eval.calibrate import report_stage5
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs=2, required=True, metavar=("RUN_A", "RUN_B"))
    ap.add_argument("--items", required=True)
    ap.add_argument("--stub", action="store_true", help="use the stub even if a key is present")
    ap.add_argument("--out", default="eval_out/judge")
    ap.add_argument("--max-pairs", type=int, default=None)
    a = ap.parse_args()
    report_stage5(a.runs[0], a.runs[1], a.items, force_stub=a.stub, out_dir=a.out, max_pairs=a.max_pairs)


if __name__ == "__main__":
    main()
