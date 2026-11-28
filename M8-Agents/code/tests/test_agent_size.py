"""The build's size rule: the harness is under 500 lines of code and uses no agent framework.

The harness is the program a deployed agent runs: the loop (agent/loop.py), the tool-protocol
client (agent/mcp_client.py), the model interface and the hosted model (agent/models.py), and
the settings (agent/env.py). Not counted: the tools and their server (the offices the harness
talks to), the tasks, checker and trials (the auditor), the seed (the world), and the scripted
model and its plans (a test double), and agent/minigpt_model.py (exercise 4's model, with its
call-mask compiler: a model put behind the interface, not part of the harness that hosts it). A code line is a line carrying code: blank lines, comments
and docstrings are not counted.
"""

import ast
import io
import sys
import tokenize
from pathlib import Path

AGENT = Path(__file__).resolve().parent.parent / "agent"
HARNESS = ["loop.py", "mcp_client.py", "models.py", "env.py"]
LIMIT = 500


def code_lines(path: Path) -> int:
    src = path.read_text(encoding="utf-8")
    docs = set()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                docs.update(range(first.lineno, first.end_lineno + 1))
    lines = set()
    skip = {tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT, tokenize.ENDMARKER}
    for tok in tokenize.generate_tokens(io.StringIO(src).readline):
        if tok.type not in skip:
            lines.update(range(tok.start[0], tok.end[0] + 1))
    return len(lines - docs)


def test_harness_under_500_code_lines():
    counts = {f: code_lines(AGENT / f) for f in HARNESS}
    total = sum(counts.values())
    print("\n" + "\n".join(f"{n:5}  agent/{f}" for f, n in counts.items()) + f"\n{total:5}  harness total (limit {LIMIT})")
    assert total < LIMIT


def test_harness_imports_only_the_standard_library():
    for f in HARNESS:
        for node in ast.walk(ast.parse((AGENT / f).read_text(encoding="utf-8"))):
            names = ([a.name for a in node.names] if isinstance(node, ast.Import)
                     else [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
            for name in names:
                top = name.split(".")[0]
                assert top in sys.stdlib_module_names or top in ("agent", "__future__"), f"agent/{f} imports {name}"
