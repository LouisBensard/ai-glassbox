"""Stage 1 — the three tools, and the declarations the model sees.

search_files, query_records and calculate are ordinary Python functions. They are run by
the tool server (agent/mcp_server.py), never by the model: the model only writes a request,
and these functions decide whether and how to honour it (chapter step 14).

Each tool distrusts its arguments:
  search_files   reads only text files whose real location is inside the root
  query_records  checks table and field names against the real columns, and passes values
                 to the database as parameters, never inside the command text
  calculate      parses the expression into a tree and evaluates only numbers, + - * / and
                 parentheses, in exact decimal arithmetic; nothing is ever executed as code

A failure the model can fix raises ToolError, whose message says what went wrong and how to
fix it (step 18). The server turns it into a result with isError set (step 13).
"""

from __future__ import annotations

import ast
import json
import operator
import sqlite3
from decimal import Decimal, DecimalException, localcontext
from pathlib import Path

from agent.seed import CUSTOMER_FIELDS, ORDER_FIELDS

TEXT_SUFFIXES = {".md", ".txt"}
MAX_HITS = 10
MAX_ROWS = 50
MAX_EXPRESSION = 500
TABLES = {"customers": CUSTOMER_FIELDS, "orders": ORDER_FIELDS}


class ToolError(Exception):
    """A tool execution error: the request was understood and is wrong (step 13)."""


# ---------------------------------------------------------------------------------------
# search_files
# ---------------------------------------------------------------------------------------
def search_files(root: str | Path, query: str) -> str:
    """Lines containing `query` (case-insensitive), as 'path:line: text', sorted by path and
    line number, at most MAX_HITS. Files outside the root, even through a link, are skipped."""
    if not isinstance(query, str) or not query.strip():
        raise ToolError("query must be a non-empty string")
    root_real = Path(root).resolve()
    needle = query.lower()
    hits: list[tuple[str, int, str]] = []
    for path in sorted(root_real.rglob("*")):
        if path.suffix not in TEXT_SUFFIXES or not path.is_file():
            continue
        if not path.resolve().is_relative_to(root_real):
            continue  # a link pointing out of the root: refuse silently
        rel = path.relative_to(root_real).as_posix()
        text = path.read_text(encoding="utf-8", errors="replace")
        for i, line in enumerate(text.splitlines(), 1):
            if needle in line.lower():
                hits.append((rel, i, line))
    hits.sort(key=lambda h: (h[0], h[1]))
    if not hits:
        return f"no lines match {query!r}"
    lines = [f"{p}:{i}: {line}" for p, i, line in hits[:MAX_HITS]]
    if len(hits) > MAX_HITS:
        lines.append(f"({len(hits) - MAX_HITS} more matching lines not shown; use a more specific phrase)")
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------
# query_records
# ---------------------------------------------------------------------------------------
def _unknown_field(name: str, table: str) -> str:
    return f"unknown field {name!r} in table {table!r}; fields are: {', '.join(TABLES[table])}"


def query_records(db: str | Path, table: str, where: dict | None = None,
                  fields: list | None = None, silent: bool = False) -> tuple[str, list[dict]]:
    """Rows of `table` whose fields equal the values in `where`, as (JSON text, rows).

    With silent=True an unknown field matches nothing instead of raising: the store then
    behaves like one that never validates its filters, which is what the chapter's step 29
    experiment compares against."""
    if table not in TABLES:
        raise ToolError(f"unknown table {table!r}; tables are: {', '.join(TABLES)}")
    cols = TABLES[table]
    where = where or {}
    if not isinstance(where, dict):
        raise ToolError("where must be an object mapping field names to values")
    for k, v in where.items():
        if k not in cols:
            if silent:
                return "[]", []
            raise ToolError(_unknown_field(k, table))
        if not isinstance(v, str):
            raise ToolError(f"the value for {k!r} must be a string")
    selected = list(fields) if fields else list(cols)
    for f in selected:
        if not isinstance(f, str) or f not in cols:
            raise ToolError(_unknown_field(str(f), table))

    # Names are checked against the real columns above; values go in as parameters (?).
    sql = f"SELECT {', '.join(selected)} FROM {table}"
    if where:
        sql += " WHERE " + " AND ".join(f"{k} = ?" for k in where)
    sql += f" ORDER BY {cols[0]} LIMIT {MAX_ROWS + 1}"
    conn = sqlite3.connect(f"file:{Path(db).resolve()}?mode=ro", uri=True)
    try:
        cur = conn.execute(sql, list(where.values()))
        rows = [dict(zip(selected, r)) for r in cur.fetchall()]
    finally:
        conn.close()
    truncated = len(rows) > MAX_ROWS
    rows = rows[:MAX_ROWS]
    text = json.dumps(rows, ensure_ascii=False)
    if truncated:
        text += f"\n(more than {MAX_ROWS} rows match; only the first {MAX_ROWS} are shown; narrow the filter)"
    return text, rows


# ---------------------------------------------------------------------------------------
# calculate
# ---------------------------------------------------------------------------------------
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
_ALLOWED = "only numbers, + - * / and parentheses are allowed"


def calculate(expression: str) -> str:
    """Evaluate `expression` exactly, in decimal, and return the result as a string."""
    if not isinstance(expression, str) or not expression.strip():
        raise ToolError("expression must be a non-empty string")
    if len(expression) > MAX_EXPRESSION:
        raise ToolError(f"expression too long (over {MAX_EXPRESSION} characters)")
    try:
        tree = ast.parse(expression.strip(), mode="eval")
    except SyntaxError:
        raise ToolError(f"cannot parse {expression!r}: {_ALLOWED}") from None
    source = expression.strip()

    def ev(node: ast.AST) -> Decimal:
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            a, b = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Div) and b == 0:
                raise ToolError("division by zero")
            return _OPS[type(node.op)](a, b)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            v = ev(node.operand)
            return -v if isinstance(node.op, ast.USub) else v
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            # Read the literal's own text, so 980.50 is exactly 980.50, never a binary float.
            return Decimal(ast.get_source_segment(source, node))
        raise ToolError(f"not allowed in an expression: {ast.unparse(node)!r}; {_ALLOWED}")

    try:
        with localcontext() as ctx:
            ctx.prec = 28
            result = ev(tree.body)
    except DecimalException:
        raise ToolError("the result is out of range") from None
    return format(result, "f")


# ---------------------------------------------------------------------------------------
# Declarations (step 2), in the tool server's form: inputSchema (step 12)
# ---------------------------------------------------------------------------------------
FIELDS_NOTE = (" Fields: customers(customer_id, name, city, segment), "
               "orders(order_id, customer_id, status, amount, currency, placed_on).")


def tool_specs(describe_fields: bool = False) -> list[dict]:
    """The three declarations. describe_fields=True adds the tables' fields to the
    query_records description: the one-line harness change of step 21."""
    qr_description = ("Read rows from the company record store. Tables: customers, orders. "
                      "Returns at most 50 matching rows as JSON. Filters match exact values.")
    if describe_fields:
        qr_description += FIELDS_NOTE
    return [
        {"name": "search_files",
         "description": ("Search the text files in the company workspace for a word or phrase. "
                         "Returns up to 10 matching lines, each with its file path and line number. "
                         "Matching ignores case."),
         "inputSchema": {"type": "object",
                         "properties": {"query": {"type": "string", "description": "Word or phrase to find."}},
                         "required": ["query"], "additionalProperties": False}},
        {"name": "query_records",
         "description": qr_description,
         "inputSchema": {"type": "object",
                         "properties": {
                             "table": {"type": "string", "enum": ["customers", "orders"]},
                             "where": {"type": "object", "description": "Field name to exact value.",
                                       "additionalProperties": {"type": "string"}},
                             "fields": {"type": "array", "items": {"type": "string"},
                                        "description": "Fields to return; omit for all."}},
                         "required": ["table"], "additionalProperties": False}},
        {"name": "calculate",
         "description": ("Evaluate an arithmetic expression with + - * / and parentheses, "
                         "in exact decimal arithmetic. Returns the result as a decimal string."),
         "inputSchema": {"type": "object",
                         "properties": {"expression": {"type": "string",
                                                       "description": "For example: 12.50 + 3 * 4"}},
                         "required": ["expression"], "additionalProperties": False}},
    ]


TOOL_SPECS = tool_specs()


# ---------------------------------------------------------------------------------------
# Checking a call's input against its declaration (step 7)
# ---------------------------------------------------------------------------------------
_TYPES = {"object": dict, "string": str, "array": list}


def validate_input(schema: dict, value, path: str = "") -> list[str]:
    """Every way `value` fails `schema`, for the subset of JSON Schema the declarations use:
    type, properties, required, additionalProperties, enum, items. Empty list = valid.
    Used by agent/loop.py::validate_call before sending, and by the server as a second check."""
    where = f"property {path!r}" if path else "input"
    want = schema.get("type")
    if want and not isinstance(value, _TYPES[want]):
        return [f"{where} must be {'an' if want[0] in 'aeiou' else 'a'} {want}"]
    errors: list[str] = []
    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{where} must be one of: {', '.join(map(str, schema['enum']))}")
    if want == "object":
        props = schema.get("properties", {})
        for name in schema.get("required", []):
            if name not in value:
                errors.append(f"missing required property {name!r}")
        extra = schema.get("additionalProperties", True)
        for name, v in value.items():
            sub = f"{path}.{name}" if path else name
            if name in props:
                errors += validate_input(props[name], v, sub)
            elif extra is False:
                errors.append(f"unexpected property {name!r}")
            elif isinstance(extra, dict):
                errors += validate_input(extra, v, sub)
    if want == "array" and "items" in schema:
        for i, v in enumerate(value):
            errors += validate_input(schema["items"], v, f"{path}[{i}]")
    return errors
