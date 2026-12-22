"use strict";

/*
 * The Library pages: one per part of the code (module, submodule, class, function module),
 * generated from the project graph, so they always match the source. Each page shows the
 * part's description (its docstring), its graph and its API. Hand-written content added
 * with FGX.page(id, content) comes first: an intro (main), widgets and folding sections.
 */
(function () {
  const ui = FGX.ui;
  const { tree } = FGX.graph;
  const files = new Map(FGX.imports.files.map((f) => [f.path, f]));

  // Modules in reading order: the foundations first.
  const ORDER = ["mathing", "utilizing", "coring", "visualizing", "datasetting", "_validating", "explaining", "_applying", "_commanding"];

  const slideId = (node) => "src" + node.slice(3).replace(/\.py$/, "");
  const esc = ui.escape;


  /** Text with ``code`` and :role:`code` turned into <code>. */
  function rich(text) {
    return esc(String(text || ""))
      .replace(/:[\w:]+:`(~?)([^`]+)`/g, (_, short, target) => role(target, short === "~"))
      .replace(/``([^`]+)``/g, "<code>$1</code>")
      .replace(/\*\*([^*]+)\*\*/g, "<b>$1</b>");
  }

  /** A Sphinx role target as code; "~" keeps the last name; fgx parts link to their page. */
  function role(target, short) {
    const shown = `<code>${short ? target.split(".").pop() : target}</code>`;
    const parts = target.split(".");
    if (parts[0] !== "fgx") return shown;
    // fgx.a.b.Class (a file named like its class) or fgx.a.b.Class.Class (module.Class).
    for (let n = parts.length; n > 1; n--) {
      const id = parts.slice(0, n).join("/");
      for (const node of [id + ".py", id]) {
        if (tree.has(node)) return `<a href="#/${slideId(node)}">${shown}</a>`;
      }
    }
    return shown;
  }

  function kicker(id) {
    const node = tree.get(id);
    if (!node.leaf) return id.split("/").length === 2 ? "module" : "submodule";
    if (node.label.startsWith("_")) return "helpers";
    return files.get(id).kind === "class" ? "class" : "functions";
  }

  /** The kind of code part, which sets its colour: package, class, functions or helpers. */
  function kindOf(id) {
    const label = kicker(id);
    return label === "module" || label === "submodule" ? "package" : label;
  }

  /** A member as it is called: Grid(axes), .dim() → int, Grid.from_function(grid, f). */
  function call(member, owner) {
    if (member.kind === "class") return `class ${member.name}`;
    if (member.kind === "function") return `${member.name}${member.sig}`;
    if (member.name === "__init__") return `${owner}${member.sig.replace(/ → None$/, "")}`;
    if (member.name === "__getitem__") return member.sig.replace(/^\((.*)\)/, "[$1]");
    if (member.name === "__call__") return member.sig;
    if (member.kind === "property") return `.${member.name}${member.sig.replace(/^\(\)/, "")}`;
    if (member.kind === "classmethod" || member.kind === "staticmethod") return `${owner}.${member.name}${member.sig}`;
    return `.${member.name}${member.sig}`;
  }

  function apiTable(id) {
    const f = files.get(id);
    if (!f.members.length) return "";
    const owner = tree.get(id).label;
    const rows = f.members.map((m) => [`<code>${esc(call(m, owner))}</code>`, rich(m.doc)]);
    return ui.table([f.kind === "class" ? "Call" : "Name", "What it does"], rows);
  }

  /** "Extends X." with a link to each fgx base class. */
  function extendsLine(id) {
    const f = files.get(id);
    if (!f.bases.length) return "";
    const parts = f.bases.map(function (base) {
      const link = f.links.find((l) => l.extends && l.names.includes(base.replace(/\[.*$/, "")));
      if (!link) return `<code>${esc(base)}</code>`;
      const target = slideId(link.to);
      return ui.slide(target, `<code>${esc(base)}</code>`);
    });
    return `<p class="extends">Extends ${parts.join(", ")}.</p>`;
  }

  // The classes that extend each class directly, by file.
  const subclasses = new Map();
  for (const f of FGX.imports.files) {
    for (const link of f.links) {
      if (!link.extends) continue;
      if (!subclasses.has(link.to)) subclasses.set(link.to, new Set());
      subclasses.get(link.to).add(f.path);
    }
  }

  /** "Extended by Y, Z." with a link to each fgx class that extends this one directly. */
  function extendedByLine(id) {
    const kids = [...(subclasses.get(id) || [])].filter((k) => k !== id);
    if (!kids.length) return "";
    const label = (k) => tree.get(k).label;
    kids.sort((p, q) => label(p).localeCompare(label(q)));
    const parts = kids.map((k) => ui.slide(slideId(k), `<code>${esc(label(k))}</code>`));
    return `<p class="extends">Extended by ${parts.join(", ")}.</p>`;
  }

  function sourceLine(id) {
    const path = "src/" + id + (tree.get(id).leaf ? "" : "/");
    return `<p class="source">Source: ${ui.file(path)}</p>`;
  }


  /** "Description": the whole class docstring (examples left out), right after the graph. */
  function descriptionSection(id, own) {
    const f = files.get(id);
    if (!tree.get(id).leaf || !f || !f.about) return [];
    // The first paragraph is the page's lead, unless a hand-written lead replaced it.
    let blocks = f.about.blocks;
    if (!own.lead && blocks.length && blocks[0].p !== undefined) blocks = blocks.slice(1);
    if (!blocks.length && !f.about.sections.length) return [];
    const html = () =>
      '<div class="doc-desc">' +
      blocksHtml(blocks) +
      f.about.sections.map((s) => `<h3>${s.title}</h3>` + (s.items ? itemsHtml(s.items) : blocksHtml(s.blocks))).join("") +
      "</div>";
    return [{ title: "Description", open: true, before: true, html }];
  }

  function blocksHtml(blocks) {
    return blocks
      .map(function (b) {
        if (b.p !== undefined) return `<p>${rich(b.p)}</p>`;
        if (b.list) return `<ul>${b.list.map((item) => `<li>${rich(item)}</li>`).join("")}</ul>`;
        return `<pre class="doc-code">${esc(b.code)}</pre>`;
      })
      .join("");
  }

  function itemsHtml(items) {
    const rows = items.map(([name, type, text]) => `<dt><code>${esc(name)}</code>${type ? ` <span class="type">${esc(type)}</span>` : ""}</dt><dd>${rich(text)}</dd>`);
    return `<dl class="doc-items">${rows.join("")}</dl>`;
  }

  // Examples and figures, run and computed with fgx by examples/build.py.
  const EXAMPLES = FGX.examples || { examples: {}, figures: {}, pages: {} };

  /** The images an example saved, side by side, each named by its file. */
  function imagesHtml(images) {
    if (!images.length) return "";
    const figures = images.map((src) => {
      const name = src.split("--").pop();
      return `<figure><img src="data/${src}" alt="${esc(name)}, saved by the example"><figcaption>${esc(name)}</figcaption></figure>`;
    });
    return `<div class="example-images">${figures.join("")}</div>`;
  }

  /** "Gallery": what the parts of a package draw, side by side, from the images of their examples. */
  function gallerySection(id) {
    if (tree.get(id).leaf) return [];
    const inside = slideId(id) + "/";
    const drawn = Object.entries(EXAMPLES.examples).filter(([page, e]) => page.startsWith(inside) && (e.images || []).length);
    if (drawn.length < 2) return [];
    const cards = drawn.map(([page, e]) => {
      const name = page.split("/").pop();
      return `<a href="#/${page}"><img src="data/${e.images[e.images.length - 1]}" alt="${esc(name)}" loading="lazy"><b>${esc(name)}</b><span>${esc(e.caption)}</span></a>`;
    });
    return [{ title: "Gallery", open: true, html: () => `<div class="gallery">${cards.join("")}</div>` }];
  }

  /** "Example" (the script and what it printed) and "Try it" (its figure), when they exist. */
  function exampleSections(sid) {
    const sections = [];
    const example = EXAMPLES.examples[sid];
    if (example) {
      sections.push({
        title: "Example",
        open: true,
        html: () =>
          (example.caption ? `<p>${esc(example.caption)}</p>` : "") +
          ui.code(example.code, { file: example.file, output: example.output }) +
          imagesHtml(example.images || []),
      });
    }
    // The package page usually compares its classes; a class page shows its own (examples/build.py).
    const shown = (EXAMPLES.pages || {})[sid];
    const draw = shown && FGX.figures && (FGX.figures[shown.figure] || {})[shown.view];
    if (draw) {
      sections.push({
        title: "Try it",
        open: true,
        html: "",
        mount: (el) => draw(el, EXAMPLES.figures[shown.figure], shown.state),
      });
    }
    return sections;
  }

  /** The public names of a file and what each does, in a section of their own. */
  function apiSection(id) {
    if (!tree.get(id).leaf || !files.get(id).members.length) return [];
    return [{ title: "API", open: true, html: () => apiTable(id) }];
  }

  // Diagrams by the part they show: their folder mirrors src.
  const diagrams = new Map();
  for (const record of FGX.imports.diagrams || []) {
    if (!diagrams.has(record.node)) diagrams.set(record.node, []);
    diagrams.get(record.node).push(record);
  }

  function diagramSection(id) {
    const list = diagrams.get(id);
    if (!list) return [];
    return [
      {
        title: "Diagrams",
        open: true,
        html: "",
        mount: (el) => list.forEach((record) => FGX.widgets.diagram(el, record)),
      },
    ];
  }

  function children(id) {
    const kids = [...tree.get(id).children];
    if (id === "fgx") kids.sort((p, q) => ORDER.indexOf(tree.get(p).label) - ORDER.indexOf(tree.get(q).label));
    return kids;
  }

  (function walk(id) {
    const sid = slideId(id);
    const node = tree.get(id);
    const own = FGX.curated.get(sid) || {};
    const intro = typeof own.main === "function" ? own.main : () => own.main || "";
    FGX.add({
      id: sid,
      title: own.title || `<code>${esc(node.label)}</code>`,
      kicker: own.kicker || kicker(id),
      kind: kindOf(id),
      lead: own.lead || rich(node.doc),
      main: () => intro() + (node.leaf ? extendsLine(id) + extendedByLine(id) : "") + sourceLine(id),
      mount: own.mount,
      sections: [...descriptionSection(id, own), ...apiSection(id), ...exampleSections(sid), ...gallerySection(id), ...diagramSection(id), ...(own.sections || [])],
    });
    for (const c of children(id)) walk(c);
  })("fgx");
})();
