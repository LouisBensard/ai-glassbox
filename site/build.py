"""Build the AI Glassbox website from the Markdown files tracked in this repo.

Every tracked .md file inside a module folder (M0-..., M1-..., ...) becomes a page.
Module names and descriptions come from the README module table; phases come from
assets/make_course_map.py. Output is a static site with relative links, so it works
under any base path (for example https://<user>.github.io/ai-glassbox/).

    pip install -r site/requirements.txt
    python site/build.py            # writes site/_site/
    python -m http.server -d site/_site 8000
"""
from __future__ import annotations

import importlib.util
import logging
import os
import re
import shutil
import subprocess
import sys
import unicodedata
from dataclasses import dataclass, field
from html import escape
from pathlib import Path

from markdown_it import MarkdownIt
from mdit_py_plugins.dollarmath import dollarmath_plugin
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import TextLexer, get_lexer_by_name
from pygments.util import ClassNotFound

log = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parent.parent
SITE_SRC = Path(__file__).resolve().parent
DEFAULT_OUT = SITE_SRC / "_site"
GITHUB = "https://github.com/LouisBensard/ai-glassbox"
COPY_SUFFIXES = {".png", ".jpg", ".jpeg", ".svg", ".gif", ".pdf"}
PHASE_COLORS = ["#3fb950", "#2fb5a8", "#58a6ff", "#7c8cff", "#a371f7", "#d27ae6"]
KATEX = "https://cdn.jsdelivr.net/npm/katex@0.16.11/dist"
MERMAID = "https://cdn.jsdelivr.net/npm/mermaid@11.4.1/dist/mermaid.esm.min.mjs"

# Labels for documents that are not the chapter, lab guide or walkthrough.
EXTRA_LABELS = {
    "forward-pass": "Forward pass",
    "backward-pass": "Backward pass",
    "NOTES": "Notes",
    "errata": "Errata",
    "PROTOCOL": "Golden-set protocol",
    "report_2026-10-26": "Probe report, 26 Oct",
    "report_2026-10-28": "Probe report, 28 Oct",
}


# ---------------------------------------------------------------- data model

@dataclass
class Doc:
    src: str          # repo-relative path of the .md file
    label: str        # tab label
    order: int
    url: str          # site-relative directory, "" for the home page
    module: "Module | None" = None
    title: str = ""
    html: str = ""
    toc: list[tuple[int, str, str]] = field(default_factory=list)
    words: int = 0
    has_math: bool = False
    has_mermaid: bool = False


@dataclass
class Module:
    code: str
    folder: str
    name: str
    short: str
    covers: str
    phase: int
    docs: list[Doc] = field(default_factory=list)


def load_phases() -> list[tuple[str, str | None, list[tuple[str, str]]]]:
    spec = importlib.util.spec_from_file_location("course_map", REPO / "assets" / "make_course_map.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.PHASES


def tracked_markdown() -> list[str]:
    out = subprocess.run(["git", "ls-files", "*.md"], cwd=REPO, check=True,
                         capture_output=True, text=True).stdout
    return sorted(out.split())


def readme_table() -> dict[str, tuple[str, str, str]]:
    """Map module code -> (full name, folder, what it covers) from the README table."""
    rows = {}
    row = re.compile(r"^\| (M\d+) \| \[(.+?)\]\((.+?)/\) \| (.+?) \|")
    for line in (REPO / "README.md").read_text(encoding="utf-8").splitlines():
        m = row.match(line)
        if m:
            rows[m[1]] = (m[2], m[3], m[4])
    return rows


def classify(rel: Path) -> tuple[str, str, int]:
    """Return (url slug, tab label, sort order) for a module document."""
    if re.match(r"M\d+-", rel.name):
        return "", "Chapter", 0
    if rel.name.startswith("README"):
        return "lab", "Lab guide", 200
    if rel.name.startswith("WALKTHROUGH"):
        return "walkthrough", "Walkthrough", 300
    label = EXTRA_LABELS.get(rel.stem, rel.stem.replace("-", " ").replace("_", " ").capitalize())
    # Extra chapter files go before the lab guide, other extras after the walkthrough;
    # within each group they follow the order of EXTRA_LABELS.
    position = list(EXTRA_LABELS).index(rel.stem) if rel.stem in EXTRA_LABELS else 99
    order = (100 if "chapter" in rel.parts else 400) + position
    return rel.stem.lower(), label, order


def collect() -> tuple[list[tuple[str, str | None, int]], list[Module]]:
    phases = load_phases()
    table = readme_table()
    modules: dict[str, Module] = {}
    for i, (_, _, mods) in enumerate(phases):
        for code, short in mods:
            name, folder, covers = table[code]
            modules[folder] = Module(code, folder, name, short, covers, i)

    files = tracked_markdown()
    log.info("Tracked Markdown files: %d", len(files))
    for src in files:
        rel = Path(src)
        module = modules.get(rel.parts[0])
        if module is None:
            continue
        slug, label, order = classify(rel.relative_to(module.folder))
        base = module.folder.lower()
        url = f"{base}/{slug}/" if slug else f"{base}/"
        module.docs.append(Doc(src, label, order, url, module))
    ordered = sorted(modules.values(), key=lambda m: int(m.code[1:]))
    for m in ordered:
        m.docs.sort(key=lambda d: (d.order, d.label))
    log.info("Module documents: %d", sum(len(m.docs) for m in ordered))
    phase_list = [(name, tag, i) for i, (name, tag, _) in enumerate(phases)]
    return phase_list, ordered


# ---------------------------------------------------------------- markdown

_FORMATTER = HtmlFormatter(nowrap=True)


def render_fence(self, tokens, idx, options, env) -> str:
    tok = tokens[idx]
    lang = tok.info.strip().split()[0].lower() if tok.info.strip() else ""
    if lang == "mermaid":
        env["mermaid"] = True
        return f'<figure class="diagram"><pre class="mermaid">{escape(tok.content)}</pre></figure>\n'
    try:
        lexer = get_lexer_by_name(lang) if lang and lang != "text" else TextLexer()
    except ClassNotFound:
        lexer = TextLexer()
    code = highlight(tok.content, lexer, _FORMATTER)
    head = f'<div class="code-head"><span>{escape(lang or "text")}</span></div>'
    return f'<div class="codeblock">{head}<pre><code>{code}</code></pre></div>\n'


def make_markdown() -> MarkdownIt:
    md = MarkdownIt("commonmark", {"html": True}).enable("table")
    # Strict inline math so prices like "$630B and $2" stay text.
    dollarmath_plugin(md, allow_space=False, allow_digits=False, double_inline=True)
    md.add_render_rule("fence", render_fence)
    md.add_render_rule("table_open", lambda *a: '<div class="table-wrap"><table>\n')
    md.add_render_rule("table_close", lambda *a: "</table></div>\n")
    return md


def github_slug(text: str, seen: dict[str, int]) -> str:
    """Heading id the way GitHub makes it, so in-document links keep working."""
    s = "".join(ch for ch in text.strip().lower()
                if ch in " -_" or unicodedata.category(ch)[0] in "LNM")
    s = base = s.replace(" ", "-")
    while s in seen:
        seen[base] += 1
        s = f"{base}-{seen[base]}"
    seen[s] = 0
    return s


def heading_text(inline) -> str:
    return "".join(c.content for c in (inline.children or [])
                   if c.type in {"text", "code_inline", "math_inline"})


def render_doc(md: MarkdownIt, text: str) -> tuple[str, str, list[tuple[int, str, str]], dict]:
    """Return (title, html, headings, env). The first H1 becomes the title, not body."""
    env: dict = {}
    tokens = md.parse(text, env)
    seen: dict[str, int] = {}
    heads: list[tuple[int, str, str]] = []
    title, title_at = "", None
    for i, tok in enumerate(tokens):
        if tok.type != "heading_open":
            continue
        label = heading_text(tokens[i + 1])
        tok.attrSet("id", github_slug(label, seen))
        level = int(tok.tag[1])
        if title_at is None and level == 1 and not heads:
            title, title_at = label, i
            continue
        heads.append((level, tok.attrGet("id"), label))
    if title_at is not None:
        del tokens[title_at:title_at + 3]
    html = md.renderer.render(tokens, md.options, env)
    env["math"] = 'class="math' in html
    return title, html, heads, env


# ---------------------------------------------------------------- links

def rel_url(from_dir: str, to: str) -> str:
    """Relative URL from one site directory to a site path ("" is the root)."""
    target = to.rstrip("/") or "."
    out = os.path.relpath(target, from_dir.rstrip("/") or ".")
    if to.endswith("/") or to == "":
        out = "./" if out == "." else out + "/"
    return out


class Linker:
    def __init__(self, docs: list[Doc], modules: list[Module], out: Path) -> None:
        self.by_src = {d.src: d for d in docs}
        self.by_folder = {m.folder: m.docs[0] for m in modules}
        self.out = out

    def resolve(self, page: Doc, target: str) -> str:
        if re.match(r"^[a-z]+:|^#|^//", target):
            return target
        path, _, frag = target.partition("#")
        frag = f"#{frag}" if frag else ""
        if not path:
            return target
        abs_path = os.path.normpath(os.path.join(os.path.dirname(page.src), path))
        if abs_path in self.by_src:
            return rel_url(page.url, self.by_src[abs_path].url) + frag
        if abs_path == "README.md" or abs_path == ".":
            return rel_url(page.url, "") + frag
        if abs_path in self.by_folder:
            return rel_url(page.url, self.by_folder[abs_path].url) + frag
        file = REPO / abs_path
        if file.is_file() and file.suffix.lower() in COPY_SUFFIXES:
            dest = self.out / "files" / abs_path
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(file, dest)
            return rel_url(page.url, f"files/{abs_path}")
        kind = "tree" if file.is_dir() else "blob"
        return f"{GITHUB}/{kind}/main/{abs_path}{frag}"

    def rewrite(self, page: Doc, html: str) -> str:
        return re.sub(r'(href|src)="([^"]*)"',
                      lambda m: f'{m[1]}="{escape(self.resolve(page, m[2]), quote=True)}"', html)


# ---------------------------------------------------------------- templates

FAVICON = ("data:image/svg+xml,"
           "%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E"
           "%3Crect x='3' y='3' width='26' height='26' rx='7' fill='%230d1326' stroke='%2379a8ff' stroke-width='2.5'/%3E"
           "%3Crect x='10' y='10' width='12' height='12' rx='3' fill='%2379a8ff' opacity='.55'/%3E%3C/svg%3E")

THEME_BOOT = ("<script>(function(){var t;try{t=localStorage.getItem('theme')}catch(e){}"
              "if(t!=='light'&&t!=='dark')t=matchMedia('(prefers-color-scheme: dark)').matches?'dark':'light';"
              "document.documentElement.dataset.theme=t})()</script>")

ICON_SUN = ('<svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true"><circle cx="12" cy="12" r="4.2" fill="none" '
            'stroke="currentColor" stroke-width="1.8"/><path d="M12 2.5v2.2M12 19.3v2.2M4.6 4.6l1.6 1.6M17.8 17.8l1.6 1.6'
            'M2.5 12h2.2M19.3 12h2.2M4.6 19.4l1.6-1.6M17.8 6.2l1.6-1.6" stroke="currentColor" stroke-width="1.8" '
            'stroke-linecap="round"/></svg>')
ICON_MENU = ('<svg viewBox="0 0 24 24" width="20" height="20" aria-hidden="true"><path d="M4 7h16M4 12h16M4 17h16" '
             'stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/></svg>')
ICON_GH = ('<svg viewBox="0 0 16 16" width="18" height="18" aria-hidden="true"><path fill="currentColor" d="M8 0C3.58 0 0 '
           '3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23'
           '-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78'
           '-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 '
           '1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25'
           '.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z"/></svg>')


def head(title: str, page_url: str, description: str, math: bool, mermaid: bool) -> str:
    static = rel_url(page_url, "_static/")
    extra = ""
    if math:
        extra += f'<link rel="stylesheet" href="{KATEX}/katex.min.css" crossorigin="anonymous">'
        extra += f'<script defer src="{KATEX}/katex.min.js" crossorigin="anonymous"></script>'
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(title)}</title>
<meta name="description" content="{escape(description, quote=True)}">
<link rel="icon" href="{FAVICON}">
{THEME_BOOT}
<link rel="stylesheet" href="{static}style.css">
<link rel="stylesheet" href="{static}pygments.css">
{extra}
<script defer src="{static}app.js" data-mermaid="{MERMAID if mermaid else ''}"></script>
</head>"""


def topbar(page_url: str, with_menu: bool) -> str:
    menu = (f'<button class="icon-btn menu-btn" aria-label="Open navigation" data-menu>{ICON_MENU}</button>'
            if with_menu else "")
    return f"""<div class="progress" aria-hidden="true"><span></span></div>
<header class="topbar">
  {menu}
  <a class="brand" href="{rel_url(page_url, '')}"><span class="brand-mark" aria-hidden="true"></span>AI Glassbox</a>
  <div class="topbar-right">
    <a class="icon-btn" href="{GITHUB}" aria-label="Source on GitHub">{ICON_GH}</a>
    <button class="icon-btn" aria-label="Switch light or dark theme" data-theme-toggle>{ICON_SUN}</button>
  </div>
</header>"""


def sidebar(page: Doc, phases, modules: list[Module]) -> str:
    parts = [f'<nav class="sidebar" aria-label="Course"><a class="nav-overview" href="{rel_url(page.url, "")}">Overview</a>']
    for name, _, i in phases:
        parts.append(f'<div class="nav-phase" style="--c:{PHASE_COLORS[i]}">'
                     f'<div class="nav-phase-title"><span class="dot"></span>{escape(name)}</div>')
        for m in (m for m in modules if m.phase == i):
            active = page.module is m
            cls = "nav-mod active" if active else "nav-mod"
            parts.append(f'<a class="{cls}" href="{rel_url(page.url, m.docs[0].url)}">'
                         f'<span class="code">{m.code}</span><span>{escape(m.short)}</span></a>')
            if active and len(m.docs) > 1:
                parts.append('<div class="nav-docs">')
                for d in m.docs:
                    c = ' class="current"' if d is page else ""
                    parts.append(f'<a{c} href="{rel_url(page.url, d.url)}">{escape(d.label)}</a>')
                parts.append("</div>")
        parts.append("</div>")
    parts.append("</nav>")
    return "\n".join(parts)


def toc(page: Doc) -> str:
    if not page.toc:
        return '<aside class="toc"></aside>'
    top = min(level for level, _, _ in page.toc)
    items = [f'<a class="l{level - top}" href="#{hid}">{escape(text)}</a>'
             for level, hid, text in page.toc if level <= top + 1]
    return ('<aside class="toc" aria-label="On this page"><div class="toc-title">On this page</div>'
            f'<nav>{"".join(items)}</nav></aside>')


def read_time(words: int) -> str:
    minutes = max(1, round(words / 230))
    return f"{minutes} min read" if minutes < 60 else f"{minutes // 60} h {minutes % 60:02d} min read"


def doc_page(page: Doc, prev: Doc | None, nxt: Doc | None, phases, modules) -> str:
    m = page.module
    phase_name = phases[m.phase][0]
    tabs = "".join(f'<a class="tab{" active" if d is page else ""}" href="{rel_url(page.url, d.url)}">{escape(d.label)}</a>'
                   for d in m.docs)

    def pager(d: Doc | None, cls: str, hint: str) -> str:
        if d is None:
            return "<span></span>"
        return (f'<a class="pager-{cls}" href="{rel_url(page.url, d.url)}"><span class="hint">{hint}</span>'
                f'<span class="ptitle">{d.module.code} · {escape(d.label)}</span></a>')

    title = f"{page.label} · {m.code} {m.name} · AI Glassbox"
    return f"""{head(title, page.url, m.covers, page.has_math, page.has_mermaid)}
<body>
{topbar(page.url, True)}
<div class="scrim" data-menu></div>
<div class="layout">
{sidebar(page, phases, modules)}
<main id="main">
  <header class="doc-header" style="--c:{PHASE_COLORS[m.phase]}">
    <div class="eyebrow"><span class="dot"></span>Phase {m.phase + 1} · {escape(phase_name)}</div>
    <h1><span class="mcode">{m.code}</span>{escape(m.name)}</h1>
    <p class="lede">{escape(m.covers)}</p>
    <div class="doc-meta"><span>{escape(page.title)}</span><span>{read_time(page.words)}</span></div>
    {f'<nav class="tabs" aria-label="Documents in {m.code}">{tabs}</nav>' if len(m.docs) > 1 else ''}
  </header>
  <article class="prose">
{page.html}
  </article>
  <footer class="doc-foot">
    <div class="pager">{pager(prev, "prev", "Previous")}{pager(nxt, "next", "Next")}</div>
    <p class="source">Source: <a href="{GITHUB}/blob/main/{page.src}">{escape(page.src)}</a> · Text under
      <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>, code under MIT.</p>
  </footer>
</main>
{toc(page)}
</div>
</body>
</html>
"""


def readme_part(md: MarkdownIt, linker: Linker, home: Doc, start: str, stop: str) -> str:
    text = (REPO / "README.md").read_text(encoding="utf-8")
    a = text.index(start) + len(start)
    b = text.index(stop, a)
    _, html, _, _ = render_doc(md, text[a:b])
    return linker.rewrite(home, html)


def home_page(md: MarkdownIt, linker: Linker, phases, modules: list[Module]) -> str:
    home = Doc("README.md", "Overview", 0, "")
    intro = readme_part(md, linker, home, "\n", "## Course map")
    made = readme_part(md, linker, home, "## How this was made\n", "\n---")
    rows = []
    for name, tag, i in phases:
        cards = []
        for m in (m for m in modules if m.phase == i):
            cards.append(f'<a class="card" href="{m.docs[0].url}"><span class="card-code">{m.code}</span>'
                         f'<span class="card-name">{escape(m.name)}</span>'
                         f'<span class="card-text">{escape(m.covers)}</span></a>')
        chip = f'<span class="chip">{tag}</span>' if tag else ""
        rows.append(f'<section class="phase" style="--c:{PHASE_COLORS[i]}">'
                    f'<div class="phase-label"><span class="station">{i + 1}</span>'
                    f'<div><h3>{escape(name)}</h3>{chip}</div></div>'
                    f'<div class="cards">{"".join(cards)}</div></section>')
    first = modules[0].docs[0].url
    build = next(m for m in modules if m.code == "M2").docs[0].url
    total_words = sum(d.words for m in modules for d in m.docs)
    n_docs = sum(len(m.docs) for m in modules)
    return f"""{head("AI Glassbox — learning the field by building it", "",
                 "A self-taught course on the whole AI field: one language model built from scratch, then the field around it.",
                 False, False)}
<body class="home">
{topbar("", False)}
<main class="home-main">
  <section class="hero">
    <div class="eyebrow">A self-taught course · 18 modules · {n_docs} documents · {total_words // 1000}k words</div>
    <h1>AI Glassbox</h1>
    <p class="tagline">Learning the field by building it.</p>
    <div class="hero-text prose">{intro}</div>
    <div class="cta">
      <a class="btn primary" href="{first}">Start with M0</a>
      <a class="btn" href="{build}">Jump to the build (M2)</a>
    </div>
  </section>
  <section class="course">
    <div class="section-head"><h2>The course map</h2>
      <p>Six phases. <span class="chip">minigpt</span> marks the modules that extend one codebase.</p></div>
    <div class="phases">{"".join(rows)}</div>
  </section>
  <section class="made prose"><h2>How this was made</h2>{made}</section>
  <footer class="home-foot">Text under <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>,
    code under <a href="{GITHUB}/blob/main/LICENSE">MIT</a> · <a href="{GITHUB}">Source on GitHub</a></footer>
</main>
</body>
</html>
"""


# ---------------------------------------------------------------- build

def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def build(out: Path) -> None:
    phases, modules = collect()
    docs = [d for m in modules for d in m.docs]
    if out.exists():
        shutil.rmtree(out)
    md = make_markdown()
    linker = Linker(docs, modules, out)

    for d in docs:
        text = (REPO / d.src).read_text(encoding="utf-8")
        d.title, html, d.toc, env = render_doc(md, text)
        d.html = linker.rewrite(d, html)
        d.words = len(re.findall(r"\w+", text))
        d.has_math = env["math"]
        d.has_mermaid = env.get("mermaid", False)
        d.title = d.title or d.label

    for i, d in enumerate(docs):
        prev = docs[i - 1] if i > 0 else None
        nxt = docs[i + 1] if i + 1 < len(docs) else None
        write(out / d.url / "index.html", doc_page(d, prev, nxt, phases, modules))
    write(out / "index.html", home_page(md, linker, phases, modules))

    static = out / "_static"
    static.mkdir(parents=True, exist_ok=True)
    for name in ("style.css", "app.js"):
        shutil.copyfile(SITE_SRC / "static" / name, static / name)
    pyg = (HtmlFormatter(style="xcode", nobackground=True).get_style_defs(':root[data-theme="light"] .codeblock')
           + "\n" + HtmlFormatter(style="github-dark", nobackground=True).get_style_defs(':root[data-theme="dark"] .codeblock'))
    write(static / "pygments.css", pyg + "\n")
    log.info("Wrote %d pages to %s", len(docs) + 1, out)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    build(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_OUT)
