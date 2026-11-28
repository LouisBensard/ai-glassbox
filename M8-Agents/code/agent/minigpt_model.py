"""Stage 7 — the course's own model behind the same interface (chapter steps 3, 4, 6, 20; exercise 4).

  render          the conversation as text, in M4's template with the tools listed first (step 3)
  CallDFA         the language of one call, compiled from the tools' input schemas, behind the
                  commit point " CALL " (step 6); TokenIndex compiles it per token, exactly as
                  M5's serve/constrain.py does for the arithmetic answer
  generate        greedy (or sampled) decoding, optionally under the compiled mask
  classify_output / parse_call
                  what the model wrote: a call, a malformed call, a call it kept writing past,
                  or plain text (step 4)
  MiniGPTModel    complete(system, tools, messages) -> Turn, like every other model (step 20)

    python -m agent.minigpt_model --ckpt <M4 checkpoint> --tokeniser <tokeniser.json> --tasks T1 --mask both
    python -m agent.minigpt_model --smoke --tasks T1 --mask both --force-call      (random weights)

The model was never trained to use tools (M4 steps 21-23 were not run on it). This stage measures
what that costs; it is exercise 4. Needs the inherited repo on the path: model.py, tokeniser.py,
posttrain/common.py, serve/constrain.py.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch

from agent.models import Model, Turn

PREFIX = " CALL "  # the commit point: after these six characters the output is a call


# -- step 3: the context as text --------------------------------------------------------------
def sketch(schema: dict) -> str:
    """A one-line picture of a schema, for the Tools: block."""
    t = schema.get("type")
    if t == "string":
        return "|".join(json.dumps(v) for v in schema["enum"]) if "enum" in schema else "string"
    if t == "array":
        return f"[{sketch(schema.get('items', {}))}]"
    if t == "object":
        props = schema.get("properties")
        if props:
            return "{" + ", ".join(f"{json.dumps(k)}: {sketch(v)}" for k, v in props.items()) + "}"
        extra = schema.get("additionalProperties")
        return f"{{string: {sketch(extra)}}}" if isinstance(extra, dict) else "{}"
    return t or "value"


def _first_sentence(text: str) -> str:
    i = text.find(". ")
    return text if i < 0 else text[: i + 1]


def render(tools: list[dict], messages: list[dict]) -> str:
    """Tools first, then M4's Instruction:/Response: template; each earlier call on its
    Response: line, each result on one RESULT line. The system prompt has no slot in M4's
    template and is not rendered."""
    lines = ["Tools:"]
    lines += [f"{t['name']} {sketch(t['input_schema'])} - {_first_sentence(t['description'])}" for t in tools]
    for m in messages:
        c = m["content"]
        if m["role"] == "user" and isinstance(c, str):
            lines.append(f"Instruction: {c}")
        elif m["role"] == "user":
            for b in c:
                if b.get("type") == "tool_result":
                    body = b.get("content", "")
                    body = body if isinstance(body, str) else "".join(x.get("text", "") for x in body)
                    lines.append("RESULT " + ("error: " if b.get("is_error") else "") + body.replace("\n", " / "))
        else:
            calls = [b for b in c if b.get("type") == "tool_use"]
            text = "".join(b.get("text", "") for b in c if b.get("type") == "text")
            lines.append("Response: " + (f"CALL {calls[0]['name']} {json.dumps(calls[0]['input'], ensure_ascii=False)}"
                                         if calls else text.strip()))
    return "\n".join(lines + ["Response:"])


# -- step 6: the call's language, as a finite automaton ---------------------------------------------
def _strchar(ch: str) -> bool:
    """A character allowed inside a JSON string here: printable, not a quote, not a backslash
    (escapes are not generated). Bytes above 127 pass, so UTF-8 text gets through."""
    return ch not in '"\\' and ord(ch) >= 32 and ch != "\x7f"


class _NFA:
    """Thompson construction: fragments (start, end) joined by empty moves."""

    def __init__(self):
        self.edges: list[list[tuple]] = []   # node -> [(label, dst)]; label None (empty), a char, or a predicate

    def node(self) -> int:
        self.edges.append([])
        return len(self.edges) - 1

    def lit(self, s: str) -> tuple[int, int]:
        a = cur = self.node()
        for ch in s:
            nxt = self.node()
            self.edges[cur].append((ch, nxt))
            cur = nxt
        return a, cur

    def cls(self, pred) -> tuple[int, int]:
        a, b = self.node(), self.node()
        self.edges[a].append((pred, b))
        return a, b

    def seq(self, *frags) -> tuple[int, int]:
        for (_, e), (s, _) in zip(frags, frags[1:]):
            self.edges[e].append((None, s))
        return frags[0][0], frags[-1][1]

    def alt(self, *frags) -> tuple[int, int]:
        a, b = self.node(), self.node()
        for s, e in frags:
            self.edges[a].append((None, s))
            self.edges[e].append((None, b))
        return a, b

    def star(self, frag) -> tuple[int, int]:
        a, b = self.node(), self.node()
        s, e = frag
        self.edges[a] += [(None, s), (None, b)]
        self.edges[e] += [(None, s), (None, b)]
        return a, b

    def opt(self, frag) -> tuple[int, int]:
        return self.alt(frag, self.lit(""))


def _value(n: _NFA, schema: dict) -> tuple[int, int]:
    t = schema.get("type")
    if t == "string":
        if "enum" in schema:
            return n.alt(*[n.lit(json.dumps(v)) for v in schema["enum"]])
        return n.seq(n.lit('"'), n.star(n.cls(_strchar)), n.lit('"'))
    if t == "array":
        item = schema.get("items", {})
        return n.seq(n.lit("["), n.opt(n.seq(_value(n, item), n.star(n.seq(n.lit(", "), _value(n, item))))), n.lit("]"))
    if t == "object" and schema.get("properties"):
        req = set(schema.get("required", []))
        items = [(k, v, k in req) for k, v in schema["properties"].items()]
        return n.seq(n.lit("{"), _props(n, items, 0, False), n.lit("}"))
    if t == "object" and isinstance(schema.get("additionalProperties"), dict):
        key = {"type": "string"}
        pair = lambda: n.seq(_value(n, key), n.lit(": "), _value(n, schema["additionalProperties"]))  # noqa: E731
        return n.seq(n.lit("{"), n.opt(n.seq(pair(), n.star(n.seq(n.lit(", "), pair())))), n.lit("}"))
    if t == "object":
        return n.lit("{}")
    raise ValueError(f"CallDFA does not compile schema type {t!r}")


def _props(n: _NFA, items: list, i: int, emitted: bool) -> tuple[int, int]:
    """Declared properties in declared order; a required one must appear, an optional one may.
    The separator ', ' goes before every property after the first one present."""
    if i == len(items):
        return n.lit("")
    key, sub, required = items[i]
    present = n.seq(n.lit(", " if emitted else ""), n.lit(json.dumps(key) + ": "), _value(n, sub),
                    _props(n, items, i + 1, True))
    return present if required else n.alt(present, _props(n, items, i + 1, emitted))


class CallDFA:
    """The output of one turn, as a deterministic automaton over characters.

    States 0-5 have matched that many characters of " CALL "; state 6 is FREE: the output
    left the prefix, so it is plain text and anything goes. State 7, FORCED, is where a prompt
    that already ends in " CALL" starts: only the space that commits is allowed. From state 8 on
    is the call:
    a declared tool name, a space, and arguments matching that tool's schema in compact
    JSON (keys in declared order, separators ', ' and ': '). The call's final state has no
    outgoing characters, so the only token allowed after the closing brace is end-of-text.
    The mask therefore decides how a call is written, never whether there is one."""

    FREE, FORCED, CALL0 = 6, 7, 8
    ALPHABET = [chr(i) for i in range(256)]   # tokens are read as Latin-1, so every byte is one character

    def __init__(self, tools: list[dict]):
        n = _NFA()
        frag = n.alt(*[n.seq(n.lit(t["name"] + " "), _value(n, t["input_schema"])) for t in tools])
        start, final = frag
        closure = lambda S: self._closure(n, S)  # noqa: E731
        first = closure({start})
        ids, trans, todo = {first: 0}, [{}], [first]
        while todo:
            S = todo.pop()
            for ch in self.ALPHABET:
                T = closure({d for s in S for lab, d in n.edges[s]
                             if lab is not None and (lab == ch if isinstance(lab, str) else lab(ch))})
                if T:
                    if T not in ids:
                        ids[T] = len(trans)
                        trans.append({})
                        todo.append(T)
                    trans[ids[S]][ch] = ids[T]
        self.trans = trans
        self.call_accepting = {i for S, i in ids.items() if final in S}
        self.n_states = self.CALL0 + len(trans)
        self.accepting = frozenset(set(range(self.FREE + 1)) | {self.CALL0 + i for i in self.call_accepting})
        self.start = 0

    @staticmethod
    def _closure(n: _NFA, S: set) -> frozenset:
        stack, seen = list(S), set(S)
        while stack:
            for lab, d in n.edges[stack.pop()]:
                if lab is None and d not in seen:
                    seen.add(d)
                    stack.append(d)
        return frozenset(seen)

    def step(self, state: int, ch: str) -> int | None:
        if state < self.FREE:
            if ch != PREFIX[state]:
                return self.FREE
            return state + 1 if state + 1 < len(PREFIX) else self.CALL0
        if state == self.FREE:
            return self.FREE
        if state == self.FORCED:
            return self.CALL0 if ch == " " else None
        nxt = self.trans[state - self.CALL0].get(ch)
        return None if nxt is None else self.CALL0 + nxt

    def run(self, state: int | None, text: str) -> int | None:
        """delta*: the same interface as M5's AnswerDFA, so TokenIndex compiles it unchanged."""
        for ch in text:
            if state is None:
                return None
            state = self.step(state, ch)
        return state


# -- step 4: what came out ----------------------------------------------------------------------
def parse_call(text: str) -> tuple[str, dict] | None:
    """'CALL name {json}' on the first line -> (name, input); None if the line is not one."""
    line = text.strip().split("\n", 1)[0].strip()
    if not line.startswith("CALL "):
        return None
    name, _, args = line[5:].partition(" ")
    try:
        value = json.loads(args)
    except json.JSONDecodeError:
        return None
    return (name, value) if name and isinstance(value, dict) else None


def classify_output(text: str) -> str:
    """call | call, kept writing (step 4's imitated-result failure) | malformed call | text."""
    s = text.strip()
    if not s.startswith("CALL"):
        return "text"
    if parse_call(s) is None:
        return "malformed call"
    return "call" if "\n" not in s else "call, kept writing"


# -- decoding -------------------------------------------------------------------------------------
@torch.no_grad()
def generate(net, tok, prompt: list[int], n_max: int, index=None, state: int = 0,
             temperature: float = 0.0, rng: random.Random | None = None) -> tuple[list[int], list[float]]:
    """Up to n_max tokens after the prompt, stopping at end-of-text. With an index, every
    step's scores pass through apply_mask (M5 step 30) for the automaton's current state.
    Returns the tokens and, per masked step, the probability mass the mask removed."""
    from serve.constrain import apply_mask
    dev, ctx = net.tok_emb.weight.device, net.cfg.context
    seq, out, removed = list(prompt), [], []
    for i in range(n_max):
        logits = net(torch.tensor([seq[-ctx:]], device=dev))[0][0, -1].float()
        if index is not None:
            allowed = index.mask(state, last=i == n_max - 1)
            removed.append(1.0 - float(logits.softmax(-1)[allowed].sum()))
            logits = apply_mask(logits, allowed)
        if temperature <= 0:
            t = int(logits.argmax())
        else:
            p = (logits / temperature).softmax(-1).cpu().tolist()
            t = (rng or random.Random(0)).choices(range(len(p)), weights=p)[0]
        if index is not None:
            state = index.advance(state, t)
        out.append(t)
        if t == tok.eot_id:
            break
        seq.append(t)
    return out, removed


# -- step 20: the interface -----------------------------------------------------------------------
class MiniGPTModel(Model):
    """The course's model as a Model. mask=True decodes under the CallDFA mask; force_call=True
    ends the prompt with ' CALL' and starts the automaton there, so every turn is a call (used to
    see which tool and arguments the model picks when it is made to call)."""
    name = "minigpt"

    def __init__(self, net, tok, mask: bool = False, force_call: bool = False, n_max: int = 64,
                 temperature: float = 0.0, seed: int = 0):
        super().__init__()
        self.net, self.tok = net, tok
        self.mask, self.force_call, self.n_max = mask, force_call, n_max
        self.temperature, self.rng = temperature, random.Random(seed)
        self.dfa = self.index = None
        self.log: list[dict] = []   # one entry per turn: what went in, what came out, what kind it was
        self.model_id = f"minigpt{' +mask' if mask else ''}{' +force' if force_call else ''}"

    @classmethod
    def load(cls, ckpt: str, tokeniser: str, device: str | None = None, **kw) -> "MiniGPTModel":
        from posttrain.common import load_checkpoint, pick_device
        from tokeniser import Tokeniser
        net, _ = load_checkpoint(ckpt, pick_device(device))
        return cls(net, Tokeniser.load(tokeniser), **kw)

    def cost(self, usage: dict) -> float:
        return 0.0  # a local model: no bill

    def compile(self, tools: list[dict]):
        from serve.constrain import TokenIndex
        self.dfa = CallDFA(tools)
        self.index = TokenIndex(self.tok, self.dfa, self.net.tok_emb.weight.device)
        return self.index

    def complete(self, system: str, tools: list[dict], messages: list[dict]) -> Turn:
        if (self.mask or self.force_call) and self.index is None:
            self.compile(tools)
        lead = " CALL" if self.force_call else ""
        ids = self.tok.encode(render(tools, messages) + lead)
        room = self.net.cfg.context - self.n_max
        dropped = max(0, len(ids) - room)
        ids = ids[dropped:]                                    # the oldest tokens go first: the Tools: block
        state = CallDFA.FORCED if self.force_call else 0
        out, removed = generate(self.net, self.tok, ids, self.n_max, self.index if self.mask else None, state,
                                self.temperature, self.rng)
        eot = bool(out) and out[-1] == self.tok.eot_id
        raw = lead + self.tok.decode([t for t in out if t != self.tok.eot_id])
        kind = classify_output(raw)
        self.log.append({"turn": len(self.log) + 1, "prompt_tokens": len(ids), "dropped": dropped,
                         "output_tokens": len(out), "eot": eot, "kind": kind, "raw": raw,
                         "mass_removed_mean": sum(removed) / len(removed) if removed else 0.0,
                         "mass_removed_max": max(removed, default=0.0)})
        usage = {"input_tokens": len(ids), "output_tokens": len(out)}
        call = parse_call(raw)
        if call:  # a call line, even with text after it: the harness cuts at the line's end, as a stop sequence would
            block = {"type": "tool_use", "id": f"toolu_m{len(self.log):02d}", "name": call[0], "input": call[1]}
            return Turn([block], "tool_use", usage)
        return Turn([{"type": "text", "text": raw}], "end_turn" if eot else "max_tokens", usage)


# -- the smoke model: random weights, a tokeniser trained on the workspace ---------------------------
def smoke_model(data: Path, seed: int = 0, **kw) -> MiniGPTModel:
    """For running Stage 7 without a checkpoint: a 512-entry tokeniser trained on the workspace
    text and a two-layer model with random weights and a 512-token context. It exercises every
    code path; what it writes means nothing."""
    from model import Config, MiniGPT
    from tokeniser import Tokeniser
    text = "\n".join(p.read_text(encoding="utf-8") for p in sorted(Path(data).rglob("*")) if p.suffix in (".md", ".txt"))
    tok = Tokeniser.train(text, 512)
    torch.manual_seed(seed)
    net = MiniGPT(Config(vocab_size=512, d_model=32, n_layers=2, n_heads=2, n_kv_heads=2, d_ff=64, context=512)).eval()
    return MiniGPTModel(net, tok, **kw)


# -- the Stage 7 report ---------------------------------------------------------------------------
def allowed_counts(index, dfa: CallDFA, probes: list[str]) -> list[tuple[str, int]]:
    """How many tokens the mask allows after each probe text (step 6's example)."""
    return [(p, int(index.allowed[dfa.run(dfa.start, p)].sum())) for p in probes]


def main() -> None:
    from agent.loop import Budget, run_task
    from agent.mcp_client import MCPClient, server_command
    from agent.tasks import TASKS, TASKS_BY_ID, check
    from agent.trials import classify
    ap = argparse.ArgumentParser(description="Run the course's own model in the agent loop (exercise 4).")
    ap.add_argument("--ckpt", help="any minigpt checkpoint: M3 base, M4 SFT, DPO or GRPO")
    ap.add_argument("--tokeniser", help="the tokeniser.json the checkpoint was trained with")
    ap.add_argument("--smoke", action="store_true", help="random weights and a workspace tokeniser instead of a checkpoint")
    ap.add_argument("--data", default="agent_data")
    ap.add_argument("--tasks", default="T1")
    ap.add_argument("--mask", choices=["off", "on", "both"], default="both")
    ap.add_argument("--force-call", action="store_true", help="end every prompt with ' CALL' (the model must call)")
    ap.add_argument("--n-max", type=int, default=64)
    ap.add_argument("--max-turns", type=int, default=6)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    if not a.smoke and not (a.ckpt and a.tokeniser):
        ap.error("give --ckpt and --tokeniser, or --smoke")
    data = Path(a.data)
    modes = {"off": [False], "on": [True], "both": [False, True]}[a.mask]
    tasks = [TASKS_BY_ID[t] for t in a.tasks.split(",")] if a.tasks != "all" else TASKS
    rows = []
    for mask in modes:
        for task in tasks:
            kw = dict(mask=mask, force_call=a.force_call, n_max=a.n_max)
            m = smoke_model(data, **kw) if a.smoke else MiniGPTModel.load(a.ckpt, a.tokeniser, a.device, **kw)
            with MCPClient(server_command(data)) as client:
                trace = run_task(task.prompt, m, client, Budget(max_turns=a.max_turns), task_id=task.id)
            chk = check(task, trace.final_text, data) if trace.stop_reason == "answered" else None
            fail = "" if chk and chk.passed else classify(trace, task, chk)
            if m.index is not None and task is tasks[0]:
                d = m.dfa
                print(f"\nmask: {d.n_states} states x {m.tok.eot_id + 1} tokens, compiled in {1e3 * m.index.compile_s:.0f} ms")
                for p, c in allowed_counts(m.index, d, [" CALL ", ' CALL search_files {"', ' CALL search_files {"query": "']):
                    print(f"  allowed after {p!r:34s} {c:5d} of {m.tok.eot_id + 1}")
            print(f"\n== {task.id}, mask {'on' if mask else 'off'}{', forced call' if a.force_call else ''}: "
                  f"stop {trace.stop_reason}, {len(m.log)} turns, {'pass' if not fail else fail}")
            calls = [c for t in trace.turns for c in t["calls"]]
            for e, c in zip(m.log, calls + [None] * len(m.log)):
                res = "" if c is None else ("  -> invalid: " if not c["valid"] else "  -> error: " if c["is_error"] else "  -> ok: ")
                res += "" if c is None else c["result"][:70].replace("\n", " / ")
                print(f"  turn {e['turn']}: {e['prompt_tokens']} tokens in ({e['dropped']} dropped), {e['output_tokens']} out, "
                      f"{e['kind']}{'' if e['eot'] else ', no end-of-text'}; mask removed {e['mass_removed_mean']:.3f} mean")
                print(f"          {e['raw'][:110]!r}{res}")
            rows.append((task.id, "on" if mask else "off", trace.stop_reason, len(m.log),
                         sum(e["kind"] == "call" for e in m.log), sum(e["kind"] == "malformed call" for e in m.log),
                         sum(not c["valid"] for c in calls), sum(c["valid"] and c["is_error"] for c in calls),
                         "pass" if not fail else fail))
    print("\n| task | mask | stop | turns | calls | malformed | schema-invalid | tool errors | result |")
    print("|---|---|---|---:|---:|---:|---:|---:|---|")
    for r in rows:
        print("| " + " | ".join(str(x) for x in r) + " |")


if __name__ == "__main__":
    main()
