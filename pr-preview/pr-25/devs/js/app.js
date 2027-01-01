"use strict";

/*
 * The documentation app: hash routing (#/mathing/dataholding), the tree, the breadcrumb,
 * the slide body, the child cards and keyboard navigation.
 * Slides come from FGX.slides (see registry.js); this file only renders them.
 */
(function () {
  const stage = document.getElementById("stage");
  const tree = document.getElementById("tree");
  const search = document.getElementById("search");
  const crumbs = document.getElementById("crumbs");
  const position = document.getElementById("position");
  const prev = document.getElementById("prev");
  const next = document.getElementById("next");
  const expanded = new Set(load("expanded", [""]));
  // "?open=all" opens every folding section (handy to print or to check the widgets).
  const OPEN_ALL = new URLSearchParams(location.search).get("open") === "all";

  // Depth-first order: the reading order of the tour.
  const reading = [];
  (function walk(id) {
    reading.push(id);
    for (const child of FGX.slides.get(id).children) walk(child);
  })("");

  function load(key, fallback) {
    try {
      const raw = localStorage.getItem("fgx-docs:" + key);
      return raw === null ? fallback : JSON.parse(raw);
    } catch (error) {
      return fallback;
    }
  }

  function save(key, value) {
    try {
      localStorage.setItem("fgx-docs:" + key, JSON.stringify(value));
    } catch (error) {
      /* storage can be disabled for file:// pages; the tour still works */
    }
  }

  function resolve(content) {
    return typeof content === "function" ? content() : content || "";
  }

  function currentId() {
    const id = decodeURIComponent(location.hash.replace(/^#\/?/, ""));
    return FGX.slides.has(id) ? id : "";
  }

  function ancestors(id) {
    const list = [];
    for (let p = FGX.parentOf(id); p !== null; p = FGX.parentOf(p)) list.unshift(p);
    return list;
  }

  /* ---------- slide ---------- */

  function render(id) {
    const slide = FGX.slides.get(id);
    const kicker = slide.kicker ? `<span class="pill">${slide.kicker}</span>` : "";
    // Library pages take the colour of their kind of code part (package, class, functions).
    const kind = (slide) => (slide.kind ? ` kind-${slide.kind}` : "");
    let body =
      `<article class="slide${kind(slide)}"><header><div class="kicker">${kicker}</div>` +
      `<h1>${slide.title}</h1><p class="lead">${slide.lead}</p></header>`;
    // Library pages start with their view of the project graph, in a folding section.
    const graphNode = FGX.graph.nodeForSlide(id);
    if (graphNode) body += '<details class="more graph-block"><summary>Graph</summary><div class="body"></div></details>';
    // Everything is in a section: the main content too, "Overview" unless the page names it.
    // Sections marked "before" (a class's Description) come right after the graph.
    const section = (s, index) => `<details class="more" data-index="${index}"><summary>${s.title}</summary><div class="body"></div></details>`;
    slide.sections.forEach((s, index) => { if (s.before) body += section(s, index); });
    const main = resolve(slide.main);
    if (main || slide.mount) {
      body +=
        `<details class="more main-block"><summary>${slide.mainTitle || "Overview"}</summary>` +
        `<div class="body main">${main}<div class="mount"></div></div></details>`;
    }
    slide.sections.forEach((s, index) => { if (!s.before) body += section(s, index); });
    if (slide.children.length) {
      const cards = slide.children.map(function (childId) {
        const child = FGX.slides.get(childId);
        return (
          `<a class="card${kind(child)}" href="#/${childId}"><div class="title">${child.title}</div>` +
          `<div class="text">${child.lead}</div></a>`
        );
      });
      const heading = slide.childrenTitle || `Inside ${slide.title}`;
      body += `<details class="more children-block"><summary>${heading}</summary><div class="body"><div class="cards">${cards.join("")}</div></div></details>`;
    }
    stage.innerHTML = body + "</article>";

    // The overview and the cards of the parts inside are open unless the reader closed them.
    for (const [selector, name] of [[".main-block", "main"], [".children-block", "children"]]) {
      const details = stage.querySelector(selector);
      if (!details) continue;
      const key = `open:${id}:${name}`;
      details.open = OPEN_ALL || load(key, true);
      details.addEventListener("toggle", () => save(key, details.open));
    }

    // The full-screen graph follows the reader from page to page, while there is a graph.
    if (!graphNode && document.body.classList.contains("graph-full")) document.body.classList.remove("graph-full");
    if (graphNode) {
      const details = stage.querySelector(".graph-block");
      const key = `open:${id}:graph`;
      let drawn = false;
      const fill = function () {
        if (drawn) return;
        drawn = true;
        FGX.widgets.projectGraph(details.querySelector(".body"), { focus: graphNode });
      };
      details.open = OPEN_ALL || document.body.classList.contains("graph-full") || load(key, true);
      if (details.open) fill();
      details.addEventListener("toggle", function () {
        if (details.open) fill();
        save(key, details.open);
      });
    }
    if (slide.mount) slide.mount(stage.querySelector(".main-block .mount"));
    stage.querySelectorAll("details.more[data-index]").forEach(function (details) {
      const section = slide.sections[+details.dataset.index];
      const key = `open:${id}:${section.title}`;
      let filled = false;
      const fill = function () {
        if (filled) return;
        filled = true;
        const target = details.querySelector(".body");
        target.innerHTML = resolve(section.html);
        if (section.mount) section.mount(target);
      };
      details.open = OPEN_ALL || load(key, Boolean(section.open));
      if (details.open) fill();
      details.addEventListener("toggle", function () {
        if (details.open) fill();
        save(key, details.open);
      });
    });

    document.title = `${slide.title.replace(/<[^>]+>/g, "")} · fgx`;
    renderCrumbs(id);
    if (search.value.trim()) renderSearch();
    else renderTree(id);
    const at = reading.indexOf(id);
    position.textContent = `${at + 1} / ${reading.length}`;
    prev.disabled = at === 0;
    next.disabled = at === reading.length - 1;
    stage.scrollTop = 0;
    renderToc();
  }

  /* ---------- outline of the page (right panel) ---------- */

  const tocList = document.getElementById("toc-list");

  /** The sections of the page, and inside each open one its headings and diagrams. */
  function renderToc() {
    const slide = FGX.slides.get(currentId());
    const items = [`<li><a href="#" data-target="top" class="toc-top">${strip(slide.title)}</a></li>`];
    stage.querySelectorAll("details.more").forEach(function (details, i) {
      details.id = `sec-${i}`;
      const title = details.querySelector(":scope > summary").textContent;
      const parts = details.open ? [...details.querySelectorAll(":scope > .body > h3, :scope > .body .diagram > figcaption > b")] : [];
      const sub = parts.map(function (part, j) {
        const target = part.closest(".diagram") || part;
        target.id = `sec-${i}-${j}`;
        return `<li><a href="#" data-target="${target.id}">${ui.escape(part.textContent)}</a></li>`;
      });
      items.push(
        `<li><a href="#" data-target="${details.id}"${details.open ? "" : ' class="folded"'}>${ui.escape(title)}</a>` +
          (sub.length ? `<ul>${sub.join("")}</ul>` : "") +
          "</li>"
      );
    });
    tocList.innerHTML = `<ul>${items.join("")}</ul>`;
    spy();
  }
  const ui = FGX.ui;

  // Opening or closing a section changes the outline (toggle events do not bubble: capture them).
  let pending = 0;
  stage.addEventListener("toggle", function () {
    cancelAnimationFrame(pending);
    pending = requestAnimationFrame(renderToc);
  }, true);

  tocList.addEventListener("click", function (event) {
    const link = event.target.closest("a[data-target]");
    if (!link) return;
    event.preventDefault();
    if (link.dataset.target === "top") {
      stage.scrollTo({ top: 0, behavior: "smooth" });
      return;
    }
    const target = document.getElementById(link.dataset.target);
    if (target.matches("details") && !target.open) target.open = true;
    target.scrollIntoView({ behavior: "smooth", block: "start" });
  });

  document.getElementById("toc-open").addEventListener("click", () => stage.querySelectorAll("details.more").forEach((d) => (d.open = true)));
  document.getElementById("toc-close").addEventListener("click", () => stage.querySelectorAll("details.more").forEach((d) => (d.open = false)));

  /** Mark, in the outline, the last section whose title has scrolled past the top. */
  function spy() {
    const top = stage.getBoundingClientRect().top + 90;
    let current = "top";
    for (const details of stage.querySelectorAll("details.more")) {
      if (details.getBoundingClientRect().top <= top) current = details.id;
    }
    tocList.querySelectorAll("a").forEach((a) => a.classList.toggle("active", a.dataset.target === current));
  }
  stage.addEventListener("scroll", () => requestAnimationFrame(spy), { passive: true });

  function renderCrumbs(id) {
    const parts = ancestors(id).map((a) => `<a href="#/${a}">${FGX.slides.get(a).title}</a>`);
    parts.push(`<span class="here">${FGX.slides.get(id).title}</span>`);
    crumbs.innerHTML = parts.join('<span class="sep">›</span>');
  }

  /* ---------- tree ---------- */

  function renderTree(id) {
    for (const a of ancestors(id)) expanded.add(a);
    const item = function (nodeId) {
      const slide = FGX.slides.get(nodeId);
      const open = expanded.has(nodeId);
      const hasChildren = slide.children.length > 0;
      const caret = hasChildren
        ? `<button class="caret" data-toggle="${nodeId}" aria-label="Expand or collapse">${open ? "▾" : "▸"}</button>`
        : '<span class="caret leaf"></span>';
      const current = nodeId === id ? ' class="current" aria-current="page"' : "";
      const link = `<a href="#/${nodeId}"${current} title="${strip(slide.title)}">${slide.title}</a>`;
      const kids = hasChildren && open ? `<ul>${slide.children.map(item).join("")}</ul>` : "";
      return `<li><div class="row">${caret}${link}</div>${kids}</li>`;
    };
    tree.innerHTML = `<ul>${item("")}</ul>`;
    const here = tree.querySelector("a.current");
    if (here) here.scrollIntoView({ block: "nearest" });
  }

  /* ---------- search ---------- */

  const strip = (html) => String(html).replace(/<[^>]+>/g, "");

  function hits() {
    const q = search.value.trim().toLowerCase();
    const scored = [];
    for (const id of reading) {
      const slide = FGX.slides.get(id);
      const title = strip(slide.title).toLowerCase();
      const text = `${title} ${id.toLowerCase()} ${strip(slide.lead).toLowerCase()}`;
      if (!text.includes(q)) continue;
      scored.push([title === q ? 0 : title.startsWith(q) ? 1 : title.includes(q) ? 2 : 3, id]);
    }
    return scored.sort((a, b) => a[0] - b[0]).map((x) => x[1]);
  }

  function renderSearch() {
    const found = hits();
    const here = currentId();
    const rows = found.slice(0, 80).map(function (id) {
      const slide = FGX.slides.get(id);
      const where = id.split("/").slice(0, -1).join(".") || "fgx";
      const current = id === here ? ' class="current"' : "";
      return `<li><a href="#/${id}"${current}><span>${slide.title}</span><small>${where}</small></a></li>`;
    });
    tree.innerHTML = found.length ? `<ul class="hits">${rows.join("")}</ul>` : '<p class="no-hits">Nothing found.</p>';
  }

  search.addEventListener("input", function () {
    if (search.value.trim()) renderSearch();
    else renderTree(currentId());
  });
  search.addEventListener("keydown", function (event) {
    if (event.key === "Enter") {
      const first = hits()[0];
      if (first !== undefined) go(first);
    } else if (event.key === "Escape") {
      search.value = "";
      renderTree(currentId());
      search.blur();
    }
  });

  tree.addEventListener("click", function (event) {
    const toggle = event.target.closest("[data-toggle]");
    if (!toggle) return;
    const nodeId = toggle.dataset.toggle;
    if (expanded.has(nodeId)) expanded.delete(nodeId);
    else expanded.add(nodeId);
    save("expanded", [...expanded]);
    renderTree(currentId());
  });

  /* ---------- navigation ---------- */

  function go(id) {
    if (id !== undefined && id !== null) location.hash = "#/" + id;
  }

  function step(delta) {
    const at = reading.indexOf(currentId());
    go(reading[at + delta]);
  }

  prev.addEventListener("click", () => step(-1));
  next.addEventListener("click", () => step(1));


  // Theme: automatic (light, or slate when the system is dark), light, slate (blue-gray) or dark.
  // Widgets redraw on the "fgx-theme" event.
  const themeButton = document.getElementById("theme");
  const THEMES = ["auto", "light", "slate", "dark"];
  function applyTheme(choice) {
    const system = matchMedia("(prefers-color-scheme: dark)").matches ? "slate" : "light";
    document.documentElement.dataset.theme = choice === "auto" ? system : choice;
    document.documentElement.dataset.themeChoice = choice;
    themeButton.textContent = { auto: "◐ Auto", light: "☀ Light", slate: "◑ Slate", dark: "☾ Dark" }[choice];
    document.dispatchEvent(new Event("fgx-theme"));
  }
  themeButton.addEventListener("click", function () {
    const now = document.documentElement.dataset.themeChoice || "auto";
    const choice = THEMES[(THEMES.indexOf(now) + 1) % THEMES.length];
    try { localStorage.setItem("fgx-docs:theme", choice); } catch (error) { /* file:// */ }
    applyTheme(choice);
  });
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => applyTheme(document.documentElement.dataset.themeChoice || "auto"));
  applyTheme(document.documentElement.dataset.themeChoice || "auto");


  document.addEventListener("keydown", function (event) {
    const tag = event.target.tagName;
    if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA" || event.altKey || event.ctrlKey || event.metaKey) return;
    const id = currentId();
    const slide = FGX.slides.get(id);
    if (event.key === "ArrowRight" || event.key === "PageDown") step(1);
    else if (event.key === "ArrowLeft" || event.key === "PageUp") step(-1);
    else if (event.key === "ArrowUp") go(slide.parent);
    else if (event.key === "ArrowDown") go(slide.children[0]);
    else if (event.key === "t") FGX.panels.toggle("side");
    else if (event.key === "o") FGX.panels.toggle("toc");
    else if (event.key === "/") search.focus();
    else if (event.key === "Escape" && document.body.classList.contains("graph-full")) {
      document.body.classList.remove("graph-full");
      document.dispatchEvent(new Event("fgx-graph-full"));
    }
    else return;
    event.preventDefault();
  });

  // Copy buttons of code blocks.
  stage.addEventListener("click", function (event) {
    const button = event.target.closest("[data-copy]");
    if (!button) return;
    const source = button.closest(".code").querySelector("pre.source").textContent;
    navigator.clipboard.writeText(source).then(
      () => { button.textContent = "copied"; setTimeout(() => (button.textContent = "copy"), 1200); },
      () => { button.textContent = "select it"; }
    );
  });

  window.addEventListener("hashchange", () => render(currentId()));
  render(currentId());
})();
