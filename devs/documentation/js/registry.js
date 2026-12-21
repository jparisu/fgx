"use strict";

/*
 * Slide registry and small HTML helpers.
 *
 * A slide registers with FGX.add({...}). Its id is its path in the project tree
 * ("" is the home slide, "mathing/dataholding/Grid" a class). Parents register
 * before their children; children keep their registration order.
 *
 * Slide fields:
 *   id, title, lead       (required) the lead is one sentence, also shown on cards
 *   kicker                kind of slide: "project", "module", "submodule", "class"
 *   kind                  Library pages: "package", "class", "functions" or "helpers" (sets their colour)
 *   main                  HTML of the first section, "Overview" unless mainTitle names it
 *   mainTitle             title of that section
 *   mount(el)             draws the always-visible widgets into the main block
 *   sections              [{title, html, open, before, mount(el)}] collapsible; "before" ones come first
 *
 * Library pages (src/...) are generated from the code; FGX.page(id, content) adds
 * hand-written content to one of them.
 */
window.FGX = (function () {
  const slides = new Map();
  const order = [];

  function parentOf(id) {
    if (id === "") return null;
    const cut = id.lastIndexOf("/");
    return cut < 0 ? "" : id.slice(0, cut);
  }

  function add(slide) {
    if (slides.has(slide.id)) throw new Error(`Slide '${slide.id}' is registered twice.`);
    const parent = parentOf(slide.id);
    if (parent !== null && !slides.has(parent)) {
      throw new Error(`Slide '${slide.id}' needs its parent '${parent}' first.`);
    }
    const entry = { kicker: "", main: "", sections: [], ...slide, parent, children: [] };
    slides.set(slide.id, entry);
    order.push(slide.id);
    if (parent !== null) slides.get(parent).children.push(slide.id);
  }

  // Hand-written content of Library pages, merged into the generated pages (see slides/library.js).
  const curated = new Map();
  function page(id, content) {
    curated.set(id, content);
  }

  return { slides, order, add, page, curated, parentOf, widgets: {}, ui: {} };
})();

/* ---------- HTML helpers (FGX.ui) ---------- */
(function (ui) {
  // Files open in the local checkout when the page is served from the repository root
  // (its path then holds /devs/documentation/), else on GitHub (GitHub Pages, make web, previews).
  const LOCAL = location.pathname.includes("/devs/documentation/");
  const ROOT = LOCAL ? "../../" : "https://github.com/jparisu/fgx/blob/main/";

  /** URL of a repository file, given its repository-relative path. */
  ui.sourceUrl = function (path) {
    return ROOT + path;
  };

  /** URL of a repository image, to show it in a page. */
  ui.assetUrl = function (path) {
    return (LOCAL ? "../../" : "https://raw.githubusercontent.com/jparisu/fgx/main/") + path;
  };

  ui.escape = function (text) {
    return String(text)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  };

  /** Link to a file of the repository, given its repository-relative path. */
  ui.file = function (path, label) {
    return `<a href="${ui.sourceUrl(path)}" target="_blank" rel="noopener"><code>${ui.escape(label || path)}</code></a>`;
  };

  /** Link to another slide. */
  ui.slide = function (id, label) {
    const slide = FGX.slides.get(id);
    const text = label || (slide ? slide.title : id);
    return `<a href="#/${id}">${text}</a>`;
  };

  /** List of documents: [{file | slide | href, name, note}], the note one sentence at most. */
  ui.links = function (items) {
    const rows = items.map(function (item) {
      let link;
      let path = "";
      if (item.file) {
        link = `<a href="${ui.sourceUrl(item.file)}" target="_blank" rel="noopener">${item.name}</a>`;
        path = `<code class="path">${ui.escape(item.file)}</code>`;
      } else if (item.slide !== undefined) link = ui.slide(item.slide, item.name);
      else link = `<a href="${item.href}" target="_blank" rel="noopener">${item.name}</a>`;
      const note = item.note ? `<span class="note">${item.note}</span>` : "";
      return `<li><span class="name">${link}${path}</span>${note}</li>`;
    });
    return `<ul class="links">${rows.join("")}</ul>`;
  };

  /** Python code with an optional printed output. */
  ui.code = function (source, options) {
    const opts = options || {};
    const title = opts.file ? ui.file(opts.file) : ui.escape(opts.title || "python");
    const output = opts.output
      ? `<div class="out-label">output</div><pre class="output">${ui.escape(opts.output.trimEnd())}</pre>`
      : "";
    const cls = opts.output ? "code has-output" : "code";
    return (
      `<div class="${cls}"><div class="bar"><span>${title}</span><button data-copy>copy</button></div>` +
      `<pre class="source">${FGX.highlight(source.trim())}</pre>${output}</div>`
    );
  };

  /** Small UML-like class card: {name, where, members: [string], note}. */
  ui.classbox = function (box) {
    const where = box.where ? ` <span class="where">${box.where}</span>` : "";
    const members = (box.members || []).map((m) => `<li>${ui.escape(m)}</li>`).join("");
    const note = box.note ? `<div class="note">${box.note}</div>` : "";
    return `<div class="classbox"><div class="name">${box.name}${where}</div><ul>${members}</ul>${note}</div>`;
  };

  /** Headline numbers: [{value, label}]. */
  ui.facts = function (items) {
    const cells = items.map(
      (f) => `<div class="fact"><div class="value">${f.value}</div><div class="label">${f.label}</div></div>`
    );
    return `<div class="facts">${cells.join("")}</div>`;
  };

  /** Plain table: head = [string], rows = [[html]], numeric = indexes of right-aligned columns. */
  ui.table = function (head, rows, numeric) {
    const nums = new Set(numeric || []);
    const th = head.map((h, i) => `<th${nums.has(i) ? ' class="num"' : ""}>${h}</th>`).join("");
    const body = rows
      .map((r) => `<tr>${r.map((c, i) => `<td${nums.has(i) ? ' class="num"' : ""}>${c}</td>`).join("")}</tr>`)
      .join("");
    return `<table class="plain"><thead><tr>${th}</tr></thead><tbody>${body}</tbody></table>`;
  };

  /** Spanish number format: decimal comma. */
  ui.number = function (value, decimals) {
    return value.toFixed(decimals).replace(".", ",");
  };
})(FGX.ui);
