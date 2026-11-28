// AI Glassbox site: theme, navigation, reading progress, contents highlight,
// copy buttons, KaTeX math and Mermaid diagrams.
(function () {
  const root = document.documentElement;
  const script = document.currentScript;

  // Theme toggle
  function setTheme(theme) {
    root.dataset.theme = theme;
    try { localStorage.setItem("theme", theme); } catch (e) { /* storage blocked */ }
    renderDiagrams();
  }
  document.querySelectorAll("[data-theme-toggle]").forEach((btn) =>
    btn.addEventListener("click", () => setTheme(root.dataset.theme === "dark" ? "light" : "dark")));

  // Mobile navigation
  document.querySelectorAll("[data-menu]").forEach((el) =>
    el.addEventListener("click", () => document.body.classList.toggle("nav-open")));
  const current = document.querySelector(".nav-mod.active");
  if (current) current.scrollIntoView({ block: "center" });

  // Reading progress
  const bar = document.querySelector(".progress span");
  function onScroll() {
    const max = document.documentElement.scrollHeight - innerHeight;
    if (bar) bar.style.width = (max > 0 ? (scrollY / max) * 100 : 0) + "%";
  }
  addEventListener("scroll", onScroll, { passive: true });
  onScroll();

  // Heading anchors and "On this page" highlight
  const prose = document.querySelector("article.prose");
  if (prose) {
    prose.querySelectorAll("h1[id], h2[id], h3[id], h4[id]").forEach((h) => {
      const a = document.createElement("a");
      a.className = "anchor";
      a.href = "#" + h.id;
      a.textContent = "#";
      a.setAttribute("aria-hidden", "true");
      h.prepend(a);
    });
  }
  const tocLinks = [...document.querySelectorAll(".toc a")];
  if (tocLinks.length) {
    const byId = new Map(tocLinks.map((a) => [decodeURIComponent(a.hash.slice(1)), a]));
    const heads = [...byId.keys()].map((id) => document.getElementById(id)).filter(Boolean);
    let active = null;
    function spy() {
      let hit = heads[0];
      for (const h of heads) {
        if (h.getBoundingClientRect().top < 120) hit = h; else break;
      }
      const link = hit && byId.get(hit.id);
      if (link === active) return;
      if (active) active.classList.remove("on");
      active = link;
      if (active) {
        active.classList.add("on");
        const box = active.closest(".toc");
        const r = active.getBoundingClientRect(), b = box.getBoundingClientRect();
        if (r.top < b.top + 60 || r.bottom > b.bottom - 60) box.scrollTop += r.top - b.top - b.height / 3;
      }
    }
    let ticking = false;
    addEventListener("scroll", () => {
      if (!ticking) { ticking = true; requestAnimationFrame(() => { spy(); ticking = false; }); }
    }, { passive: true });
    spy();
  }

  // Copy buttons on code blocks
  document.querySelectorAll(".codeblock").forEach((block) => {
    const btn = document.createElement("button");
    btn.className = "copy";
    btn.type = "button";
    btn.textContent = "Copy";
    btn.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(block.querySelector("pre").innerText);
        btn.textContent = "Copied";
      } catch (e) {
        btn.textContent = "Press ⌘C";
      }
      setTimeout(() => (btn.textContent = "Copy"), 1400);
    });
    block.querySelector(".code-head").append(btn);
  });

  // Math (KaTeX is loaded only on pages that have math)
  function renderMath() {
    if (!window.katex) return;
    document.querySelectorAll(".math").forEach((el) => {
      const display = el.classList.contains("block");
      try {
        katex.render(el.textContent.trim(), el, { displayMode: display, throwOnError: false, strict: false });
      } catch (e) { /* leave the TeX source visible */ }
    });
    // Inline math wider than its paragraph gets its own sideways scroll.
    const wide = [...document.querySelectorAll(".math.inline")]
      .filter((el) => el.offsetWidth > el.parentElement.clientWidth);
    wide.forEach((el) => el.classList.add("wide"));
  }
  if (document.querySelector(".math")) {
    if (window.katex) renderMath(); else addEventListener("load", renderMath);
  }

  // Mermaid diagrams (loaded only on pages that have diagrams)
  const diagrams = [...document.querySelectorAll("pre.mermaid")];
  diagrams.forEach((el) => (el.dataset.src = el.textContent));
  let mermaidLib = null;
  async function renderDiagrams() {
    const url = script && script.dataset.mermaid;
    if (!diagrams.length || !url) return;
    if (!mermaidLib) mermaidLib = (await import(url)).default;
    const dark = root.dataset.theme === "dark";
    mermaidLib.initialize({
      startOnLoad: false,
      theme: "base",
      securityLevel: "strict",
      // Natural size: wide diagrams scroll sideways instead of shrinking their text.
      flowchart: { useMaxWidth: false },
      sequence: { useMaxWidth: false },
      state: { useMaxWidth: false },
      class: { useMaxWidth: false },
      er: { useMaxWidth: false },
      gantt: { useMaxWidth: false },
      timeline: { useMaxWidth: false },
      xyChart: { useMaxWidth: false },
      quadrantChart: { useMaxWidth: false },
      fontFamily: getComputedStyle(document.body).fontFamily,
      themeVariables: dark
        ? { darkMode: true, background: "#10172e", primaryColor: "#18234a", primaryBorderColor: "#4a64b8",
            primaryTextColor: "#e6eaf4", lineColor: "#7f8bb3", secondaryColor: "#1c2650", tertiaryColor: "#141c38",
            noteBkgColor: "#22305e", noteTextColor: "#e6eaf4", edgeLabelBackground: "#10172e", clusterBkg: "#141c38" }
        : { primaryColor: "#eef2ff", primaryBorderColor: "#8ea2e8", primaryTextColor: "#171c2b", lineColor: "#7a84a0",
            secondaryColor: "#f3f0ff", tertiaryColor: "#f7f8fc", noteBkgColor: "#fff8dc", edgeLabelBackground: "#ffffff" },
    });
    diagrams.forEach((el) => {
      el.removeAttribute("data-processed");
      el.textContent = el.dataset.src;
    });
    try {
      await mermaidLib.run({ nodes: diagrams, suppressErrors: true });
    } catch (e) { console.warn("Mermaid:", e); }
  }
  renderDiagrams();
})();
