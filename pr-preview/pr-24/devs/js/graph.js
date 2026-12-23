"use strict";

/*
 * The project graph. One model, built from FGX.imports (generated from the source):
 *   - a tree: fgx > modules > submodules > files, plus "third-party" > packages;
 *   - the imports between files, with the imported names and their nature
 *     (import, base class, type hints only);
 *   - the descriptions (docstrings).
 * Every graph of the documentation is a view of this one model: a focus part with its
 * own parts inside, and the rest of the project outside, collapsed. Nodes expand and
 * collapse, so the Library graph is the full map of the project.
 */
(function () {
  const PACKAGE_NAMES = { mpl_toolkits: "matplotlib", PIL: "Pillow", sklearn: "scikit-learn" };
  const OPTIONAL = { plotly: "optional: fgx[plotly]", Pillow: "optional: fgx[image]" };
  const THIRD = "third-party";
  const NS = "http://www.w3.org/2000/svg";
  let uid = 0;

  /* ------------------------------------------------------------------ */
  /* Model                                                                */
  /* ------------------------------------------------------------------ */

  const tree = new Map(); // id (path) -> {id, label, parent, children, leaf, doc}

  function ensure(id, parent, label, leaf) {
    if (!tree.has(id)) {
      tree.set(id, { id, label, parent, children: [], leaf, doc: "" });
      if (parent !== null) tree.get(parent).children.push(id);
    }
    return tree.get(id);
  }

  ensure("", null, "", false);
  ensure("fgx", "", "fgx", false);
  ensure(THIRD, "", "third-party", false);

  for (const f of FGX.imports.files) {
    const parts = f.path.split("/");
    if (parts.length < 3) continue; // fgx/__main__.py and fgx/_version.py: entry points, not parts
    let parent = "fgx";
    for (let i = 1; i < parts.length - 1; i++) {
      const id = parts.slice(0, i + 1).join("/");
      ensure(id, parent, parts[i], false);
      parent = id;
    }
    ensure(f.path, parent, parts[parts.length - 1].replace(/\.py$/, ""), true).doc = f.doc;
  }
  for (const [id, doc] of Object.entries(FGX.imports.packages)) if (tree.has(id)) tree.get(id).doc = doc;

  const fileEdges = []; // {a, b, typed, extends, names}
  for (const f of FGX.imports.files) {
    if (!tree.has(f.path)) continue;
    for (const link of f.links) {
      if (tree.has(link.to)) fileEdges.push({ a: f.path, b: link.to, typed: link.typed, extends: link.extends, names: link.names });
    }
    for (const raw of f.packages) {
      const name = PACKAGE_NAMES[raw] || raw;
      const id = `${THIRD}/${name}`;
      ensure(id, THIRD, name, true).doc = OPTIONAL[name] ? `Third-party package (${OPTIONAL[name]}).` : "Third-party package.";
      if (!fileEdges.some((e) => e.a === f.path && e.b === id)) fileEdges.push({ a: f.path, b: id, typed: false, extends: false, names: [] });
    }
  }

  for (const node of tree.values()) {
    node.children.sort((p, q) => tree.get(p).leaf - tree.get(q).leaf || p.localeCompare(q));
  }

  /** True when id is root or inside it. */
  function isIn(id, root) {
    return root === "" || id === root || id.startsWith(root + "/");
  }

  function parentOf(id) {
    return tree.get(id).parent;
  }

  /** The page of a node, if the documentation has one. */
  function slideFor(id) {
    if (id !== "fgx" && !id.startsWith("fgx/")) return null;
    const slide = "src" + id.slice(3).replace(/\.py$/, "");
    return FGX.slides.has(slide) ? slide : null;
  }

  /** The node of a page of the Library branch, or null. */
  function nodeForSlide(slideId) {
    if (slideId !== "src" && !slideId.startsWith("src/")) return null;
    const base = "fgx" + slideId.slice(3);
    if (tree.has(base)) return base;
    if (tree.has(base + ".py")) return base + ".py";
    return null;
  }

  /** The namespace of a node: the ids of its ancestors, outermost first. */
  function namespace(id) {
    const list = [];
    for (let p = parentOf(id); p !== "" && p !== null; p = parentOf(p)) list.unshift(p);
    return list;
  }

  /** Dotted name: fgx.mathing.dataholding.Grid. */
  function dotted(id) {
    return [...namespace(id), id].map((x) => tree.get(x).label).join(".");
  }

  function plain(text) {
    return String(text || "")
      .replace(/<[^>]+>/g, "")
      .replace(/:[\w:]+:`~?([^`]+)`/g, "$1")
      .replace(/``([^`]+)``/g, "$1");
  }

  /** The description: the page's lead if there is a page, else the docstring. */
  function describe(id) {
    const slide = slideFor(id);
    if (slide) return plain(FGX.slides.get(slide).lead);
    return plain(tree.get(id).doc);
  }

  FGX.graph = { tree, fileEdges, isIn, slideFor, nodeForSlide, dotted, describe, THIRD };

  /* ------------------------------------------------------------------ */
  /* View                                                                 */
  /* ------------------------------------------------------------------ */

  // Shown parts of the view, kept between pages: the bands of external entities that use the
  // part (users) and that it uses (deps), the ↑↓ counters and the details panel.
  const SETTINGS = { users: false, deps: false, counters: true, details: true, styles: false };
  try {
    const stored = JSON.parse(localStorage.getItem("fgx-docs:graph") || "{}");
    if ("outside" in stored) stored.users = stored.deps = stored.outside; // the old single setting
    delete stored.outside;
    Object.assign(SETTINGS, stored);
  } catch (error) {
    /* storage can be disabled for file:// pages */
  }
  function saveSettings() {
    try {
      localStorage.setItem("fgx-docs:graph", JSON.stringify(SETTINGS));
    } catch (error) {
      /* ignore */
    }
  }

  function el(tag, attrs, parent) {
    const node = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs || {})) node.setAttribute(k, v);
    if (parent) parent.appendChild(node);
    return node;
  }

  function div(tag, attrs, parent) {
    const node = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (k === "text") node.textContent = v;
      else if (k === "html") node.innerHTML = v;
      else node.setAttribute(k, v);
    }
    if (parent) parent.appendChild(node);
    return node;
  }

  const esc = (text) => FGX.ui.escape(text);
  // The kind of a box, which sets its colour: package, class, functions or helpers (fgx only).
  const fileKinds = new Map(FGX.imports.files.map((f) => [f.path, f.kind]));
  function kindOf(id) {
    if (id !== "fgx" && !id.startsWith("fgx/")) return "external";
    const node = tree.get(id);
    if (!node.leaf) return "package";
    if (node.label.startsWith("_")) return "helpers";
    return fileKinds.get(id) === "class" ? "class" : "functions";
  }

  // Sizes of the drawing (SVG units).
  const LEAF_H = 56;
  const HEADER = 38;
  const PAD = 14;
  const GAP_X = 18;
  const ROW_GAP = 46;
  const MAX_ROW = 900;
  const BUTTON = 20;

  /**
   * Draw the view of the project graph centred on one part.
   *
   * The focus is drawn as a box that holds its parts. Expanding a part turns it into a
   * box of its own parts, inside its parent: a closer look, never a separate graph.
   * Arrows always join the smallest visible boxes, so they show which inner part uses which.
   *
   * options.focus: the node id, for example "fgx/mathing/dataholding".
   */
  FGX.widgets.projectGraph = function (container, options) {
    const focus = options.focus;
    const expanded = new Set();
    const params = new URLSearchParams(location.search);

    // Outside parts next to the focus, collapsed: the siblings of the focus and of each ancestor.
    const frontier = [];
    for (let a = focus; a !== ""; a = parentOf(a)) {
      for (const c of tree.get(parentOf(a)).children) {
        if (c === a) continue;
        if (c === THIRD) frontier.push(...tree.get(THIRD).children);
        else frontier.push(c);
      }
    }

    // Which outside nodes use the focus, or are used by it.
    const sides = new Map(); // id -> {users, deps}
    const mark = function (file, side) {
      for (let n = file; n !== "" && !isIn(focus, n); n = parentOf(n)) {
        if (!sides.has(n)) sides.set(n, { users: false, deps: false });
        sides.get(n)[side] = true;
      }
    };
    for (const e of fileEdges) {
      const inA = isIn(e.a, focus);
      const inB = isIn(e.b, focus);
      if (inA && !inB) mark(e.b, "deps");
      else if (!inA && inB) mark(e.a, "users");
    }
    const entities = frontier.filter((c) => sides.has(c));
    const sideOf = (id) => (sides.get(id).users ? "users" : "deps");
    // "?outside=all" in the address shows both bands of external entities.
    if (params.get("outside") === "all") SETTINGS.users = SETTINGS.deps = true;
    const showBand = (side) => SETTINGS[side];
    const showOutside = () => SETTINGS.users || SETTINGS.deps;

    const reset = function () {
      expanded.clear();
      if (!tree.get(focus).leaf) expanded.add(focus);
    };
    reset();
    // "?expand=fgx/coring,fgx/mathing" in the address opens these parts at first.
    for (const x of (params.get("expand") || "").split(",")) {
      if (x && tree.has(x) && !tree.get(x).leaf) expanded.add(x);
    }

    const root = div("div", { class: "widget connections" }, container);
    const body = div("div", { class: "graph-body" + (SETTINGS.details ? "" : " no-details") }, root);
    const scroller = div("div", { class: "graph-scroll" }, body);
    const box = el("svg", { role: "img", "aria-label": `Graph of ${dotted(focus)}` }, scroller);
    // The details of the part or arrow under the mouse, or of the selected one: a panel
    // right of the graph, as tall as the graph, that scrolls when the details are longer.
    const info = div("aside", { class: "graph-info", "aria-live": "polite" }, body);
    const infoText = div("div", { class: "graph-info-text" }, info);
    div("div", {
      class: "legend",
      html:
        '<span><i class="swatch-line" style="border-color: var(--dep)"></i>depends on</span>' +
        '<span><i class="swatch-line" style="border-color: var(--used); border-top-style: dashed"></i>used by</span>' +
        '<span><i class="swatch-line" style="border-color: var(--parent)"></i>extends (to a parent)</span>' +
        '<span><i class="swatch-line" style="border-color: var(--child); border-top-style: dashed"></i>extended by (a child)</span>' +
        '<span><i class="swatch-line" style="border-color: var(--edge); border-top-style: dotted"></i>type hints only</span>' +
        '<span><i class="swatch-box"></i>external entity</span>' +
        '<span><i class="swatch-kind kind-package"></i>package</span>' +
        '<span><i class="swatch-kind kind-class"></i>class</span>' +
        '<span><i class="swatch-kind kind-functions"></i>functions</span>' +
        '<span><i class="swatch-kind kind-helpers"></i>helpers</span>',
    }, root);
    const controls = div("div", { class: "graph-controls" }, root);

    // The selected part or arrow ({kind: "node" | "edge", id}); it stays across redraws.
    let selected = null;
    let shown = ""; // the details in the panel
    // Shows the selection (or this part) in the panel; set by draw().
    let restore = function () {};
    infoText.addEventListener("click", function (event) {
      const button = event.target.closest("[data-expand], [data-collapse]");
      if (!button) return;
      if (button.dataset.expand) {
        expanded.add(button.dataset.expand);
        draw();
      } else collapse(button.dataset.collapse);
    });
    box.addEventListener("click", function () {
      selected = null;
      restore();
    });

    drawControls();
    draw();

    function drawControls() {
      controls.innerHTML = "";
      if (entities.length) {
        const users = entities.filter((c) => sideOf(c) === "users").length;
        const deps = entities.length - users;
        const counts = [users ? `${users} use it` : "", deps ? `it uses ${deps}` : ""].filter(Boolean).join(", ");
        const b = div("button", { class: "toggle" + (showOutside() ? " on" : ""), text: `External entities (${counts})` }, controls);
        b.title = "Show or hide the parts outside this one that use it or that it uses";
        b.addEventListener("click", () => {
          SETTINGS.users = SETTINGS.deps = !showOutside();
          saveSettings();
          drawControls();
          draw();
        });
      }
      const c = div("button", { class: "toggle" + (SETTINGS.counters ? " on" : ""), text: `${SETTINGS.counters ? "Hide" : "Show"} ↑↓ counters` }, controls);
      c.title = "↑n: external entities that use it · ↓m: external entities it uses";
      c.addEventListener("click", () => { SETTINGS.counters = !SETTINGS.counters; saveSettings(); drawControls(); draw(); });
      const d = div("button", { class: "toggle" + (SETTINGS.details ? " on" : ""), text: "Details panel" }, controls);
      d.title = "Show or hide the details of the parts and arrows, right of the graph";
      d.addEventListener("click", () => {
        SETTINGS.details = !SETTINGS.details;
        saveSettings();
        body.classList.toggle("no-details", !SETTINGS.details);
        drawControls();
        draw(); // the graph takes the width the panel leaves
      });
      const styles = div("button", { class: "toggle" + (SETTINGS.styles ? " on" : ""), text: "Arrow colors" }, controls);
      styles.title = "Show the kind of every arrow without hovering: depends on, or extends";
      styles.addEventListener("click", () => { SETTINGS.styles = !SETTINGS.styles; saveSettings(); drawControls(); draw(); });
      const open = div("button", { class: "toggle", text: "Open all" }, controls);
      open.title = "Look inside every part, down to the files that are connected";
      open.addEventListener("click", openAll);
      const fold = div("button", { class: "toggle", text: "Close all" }, controls);
      fold.addEventListener("click", () => { reset(); draw(); });
      const full = div("button", { class: "toggle" + (document.body.classList.contains("graph-full") ? " on" : ""), text: "Full screen" }, controls);
      full.title = "Show only the graph (Esc to leave); the arrow keys and ↗ still move between pages";
      full.addEventListener("click", function () {
        document.body.classList.toggle("graph-full");
        drawControls();
        draw(); // the graph takes the width it gets
      });
    }

    /** Open every part inside this one, and the external entities down to the connected files. */
    function openAll() {
      for (const [id, node] of tree) {
        if (!node.leaf && (isIn(id, focus) || sides.has(id))) expanded.add(id);
      }
      SETTINGS.users = SETTINGS.deps = true;
      saveSettings();
      drawControls();
      draw();
    }

    // Leaving the full screen (Esc) redraws the graph at its normal width.
    document.addEventListener("fgx-graph-full", function () {
      if (!root.isConnected) return;
      drawControls();
      draw();
    });

    /** The boxes to draw: an expanded node is a container of its children. */
    function build(id, inside, depth) {
      const node = tree.get(id);
      if (expanded.has(id) && !node.leaf) {
        const kids = node.children.filter((c) => inside || sides.has(c)).map((c) => build(c, inside, depth + 1));
        if (kids.length) return { id, container: true, kids, inside, depth };
      }
      return { id, container: false, inside, depth };
    }

    function childUnder(parent, file) {
      let n = file;
      while (n !== null && n !== "" && parentOf(n) !== parent) n = parentOf(n);
      return n;
    }

    function draw() {
      box.innerHTML = "";

      // Boxes.
      const rootItem = build(focus, true, 0);
      const outsideItems = entities.filter((c) => showBand(sideOf(c))).map((c) => build(c, false, 0));
      const all = [];
      (function collect(items) {
        for (const item of items) {
          all.push(item);
          if (item.container) collect(item.kids);
        }
      })([rootItem, ...outsideItems]);
      const leaves = all.filter((i) => !i.container);
      const leafSet = new Set(leaves.map((i) => i.id));
      const itemOf = new Map(all.map((i) => [i.id, i]));
      const insideOf = (n) => isIn(n, focus);

      const rep = function (file) {
        for (let n = file; n !== "" && n !== null; n = parentOf(n)) if (leafSet.has(n)) return n;
        return null;
      };

      // Arrows between the smallest visible boxes (at least one end inside), with the imports behind them.
      const edges = new Map();
      for (const e of fileEdges) {
        const ra = rep(e.a);
        const rb = rep(e.b);
        if (!ra || !rb || ra === rb || (!insideOf(ra) && !insideOf(rb))) continue;
        const key = `${ra}>${rb}`;
        if (!edges.has(key)) edges.set(key, { from: ra, to: rb, typed: true, extends: false, items: [] });
        const edge = edges.get(key);
        edge.typed = edge.typed && e.typed;
        edge.extends = edge.extends || e.extends;
        edge.items.push(e);
      }

      // Outside links of each inside box (to the collapsed frontier), for the counters and the cards.
      const frontierOf = (file) => entities.find((c) => isIn(file, c));
      const outsideLinks = new Map();
      const linksOf = (n) => {
        if (!outsideLinks.has(n)) outsideLinks.set(n, { users: new Set(), deps: new Set() });
        return outsideLinks.get(n);
      };
      for (const e of fileEdges) {
        const inA = isIn(e.a, focus);
        const inB = isIn(e.b, focus);
        if (inA === inB) continue;
        const c = frontierOf(inA ? e.b : e.a);
        if (!c) continue;
        // Count it on the smallest visible box and on every container around it.
        for (let n = rep(inA ? e.a : e.b); n && isIn(n, focus); n = n === focus ? null : parentOf(n)) {
          if (itemOf.has(n)) linksOf(n)[inA ? "deps" : "users"].add(c);
        }
      }
      const countText = function (n) {
        const links = outsideLinks.get(n);
        if (!SETTINGS.counters || !links || !(links.users.size || links.deps.size)) return "";
        return [links.users.size ? `↑${links.users.size}` : "", links.deps.size ? `↓${links.deps.size}` : ""].filter(Boolean).join(" ");
      };

      // Measure, bottom-up: a container lays its parts in rows, a part above the parts it uses.
      const nsText = (id) => namespace(id).map((x) => tree.get(x).label).join(".");
      // Space of the buttons of a box: + or −, and ↗ when it has a page.
      const buttonsWidth = (id) => (tree.get(id).leaf ? 0 : BUTTON + 4) + (slideFor(id) && id !== focus ? BUTTON + 4 : 0);
      const leafWidth = function (id) {
        const node = tree.get(id);
        const nameW = node.label.length * 8.8 + 36 + (countText(id) ? 38 : 0);
        // The namespace is centred, so it keeps clear of the buttons on both sides.
        const nsW = nsText(id).length * 6.1 + 2 * buttonsWidth(id) + 20;
        return Math.min(360, Math.max(120, Math.round(Math.max(nameW, nsW))));
      };
      const headerWidth = (id) =>
        Math.round(Math.max(nsText(id).length * 6.1, tree.get(id).label.length * 8.6) + 40 + buttonsWidth(id) + (countText(id) ? 40 : 0));

      function measure(item) {
        if (!item.container) {
          item.w = leafWidth(item.id);
          item.h = LEAF_H;
          return;
        }
        item.kids.forEach(measure);
        const ids = new Set(item.kids.map((k) => k.id));
        const uses = new Map(item.kids.map((k) => [k.id, new Set()]));
        for (const e of fileEdges) {
          if (!isIn(e.a, item.id) || !isIn(e.b, item.id)) continue;
          const ka = childUnder(item.id, e.a);
          const kb = childUnder(item.id, e.b);
          if (ka !== kb && ids.has(ka) && ids.has(kb)) uses.get(ka).add(kb);
        }
        const layer = new Map();
        const depth = function (id, seen) {
          if (layer.has(id)) return layer.get(id);
          if (seen.has(id)) return 0;
          seen.add(id);
          const below = [...uses.get(id)].map((k) => depth(k, seen));
          const value = below.length ? 1 + Math.max(...below) : 0;
          layer.set(id, value);
          return value;
        };
        item.kids.forEach((k) => depth(k.id, new Set()));
        const rows = [];
        const top = Math.max(...layer.values());
        for (let l = top; l >= 0; l--) {
          const kids = item.kids.filter((k) => layer.get(k.id) === l).sort((p, q) => p.id.localeCompare(q.id));
          let row = [];
          let used = 0;
          for (const k of kids) {
            if (row.length && used + GAP_X + k.w > MAX_ROW) { rows.push(row); row = []; used = 0; }
            used += (row.length ? GAP_X : 0) + k.w;
            row.push(k);
          }
          if (row.length) rows.push(row);
        }
        item.rows = rows.map((kids) => ({
          kids,
          w: kids.reduce((a, k) => a + k.w, 0) + GAP_X * (kids.length - 1),
          h: Math.max(...kids.map((k) => k.h)),
        }));
        const innerW = Math.max(...item.rows.map((r) => r.w));
        const innerH = item.rows.reduce((a, r) => a + r.h, 0) + ROW_GAP * (item.rows.length - 1);
        item.w = Math.max(innerW + 2 * PAD, headerWidth(item.id));
        item.h = HEADER + innerH + PAD + 6;
      }

      function locate(item, x, y) {
        item.x = x;
        item.y = y;
        if (!item.container) return;
        let cy = y + HEADER;
        for (const row of item.rows) {
          let cx = x + (item.w - row.w) / 2;
          for (const k of row.kids) {
            locate(k, cx, cy + (row.h - k.h) / 2);
            cx += k.w + GAP_X;
          }
          cy += row.h + ROW_GAP;
        }
      }

      measure(rootItem);
      outsideItems.forEach(measure);

      // Outside boxes in bands above (they use the focus) and below (the focus uses them).
      const bandRows = function (items) {
        const rows = [];
        let row = [];
        let used = 0;
        for (const item of items) {
          if (row.length && used + GAP_X + item.w > Math.max(MAX_ROW, rootItem.w)) { rows.push(row); row = []; used = 0; }
          used += (row.length ? GAP_X : 0) + item.w;
          row.push(item);
        }
        if (row.length) rows.push(row);
        return rows.map((items) => ({ items, w: items.reduce((a, i) => a + i.w, 0) + GAP_X * (items.length - 1), h: Math.max(...items.map((i) => i.h)) }));
      };
      const usersBand = bandRows(outsideItems.filter((i) => sideOf(i.id) === "users"));
      const depsBand = bandRows(outsideItems.filter((i) => sideOf(i.id) === "deps"));
      const contentW = Math.max(rootItem.w, ...usersBand.map((r) => r.w), ...depsBand.map((r) => r.w));
      // As wide as its frame (drawn at full size), or wider when the parts need it.
      const width = Math.max(scroller.clientWidth || 700, contentW + 60);
      const BAND_LABEL = 26;
      let y = 10;
      const bands = [];
      const layBand = function (rows, side) {
        if (!rows.length) return;
        const top = y;
        y += BAND_LABEL;
        for (const row of rows) {
          let cx = (width - row.w) / 2;
          for (const item of row.items) {
            locate(item, cx, y + (row.h - item.h) / 2);
            cx += item.w + GAP_X;
          }
          y += row.h + 16;
        }
        bands.push({ side, top, bottom: y - 4 });
        y += 34;
      };
      layBand(usersBand, "users");
      locate(rootItem, (width - rootItem.w) / 2, y);
      y += rootItem.h + 34;
      layBand(depsBand, "deps");
      const height = y - 20;
      box.setAttribute("viewBox", `0 0 ${width} ${height}`);
      // Never drawn below 80 % of its size: a wide graph scrolls instead.
      box.style.minWidth = `${Math.round(width * 0.8)}px`;

      const id = "p" + ++uid;
      const defs = el("defs", {}, box);
      for (const kind of ["edge", "dep", "used", "parent", "child"]) {
        const marker = el("marker", { id: `${id}-${kind}`, viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: "auto-start-reverse" }, defs);
        el("path", { d: "M0,0 L10,5 L0,10 z", style: `fill: var(--${kind})` }, marker);
      }

      // Bands.
      for (const band of bands) {
        el("rect", { class: "band", x: 4, y: band.top, width: width - 8, height: band.bottom - band.top, rx: 12 }, box);
        el("text", { class: "band-label", x: 16, y: band.top + 18 }, box).textContent =
          band.side === "users" ? "uses this" : "used by this";
        svgButton(box, width - 12 - BUTTON, band.top + 6, "−", "fold", "Hide these external entities", function () {
          SETTINGS[band.side] = false;
          saveSettings();
          drawControls();
          draw();
        });
      }

      // Containers, outermost first.
      const containerLayer = el("g", {}, box);
      const headerLayer = el("g", {}, box); // drawn above the arrows
      const groups = new Map();
      for (const item of all.filter((i) => i.container).sort((p, q) => p.depth - q.depth)) {
        const outside = !insideOf(item.id);
        el("rect", {
          class: "container" + (outside ? " outside" : "") + (item.id === focus ? " focus" : ""),
          x: item.x, y: item.y, width: item.w, height: item.h, rx: 12,
          style: `--depth: ${item.depth}`,
        }, containerLayer);
        const g = el("g", { class: "container-head kind-package", tabindex: 0, role: "button", "aria-label": dotted(item.id) }, headerLayer);
        el("rect", { class: "head-hit", x: item.x, y: item.y, width: item.w, height: HEADER - 6, rx: 12 }, g);
        namespaceText(g, item.id, item.x + 14, item.y + 15, "start");
        el("text", { class: "head-name", x: item.x + 14, y: item.y + 31 }, g).textContent = tree.get(item.id).label;
        const right = nodeButtons(g, item.id, item.x + item.w - 10, item.y + 8, true);
        const counts = countText(item.id);
        if (counts) el("text", { class: "badge", x: right - 6, y: item.y + 23, "text-anchor": "end" }, g).textContent = counts;
        hoverable(g, item.id);
        groups.set(item.id, g);
      }

      // Arrows, each with a wide invisible twin that catches the mouse.
      const out = new Map();
      const inn = new Map();
      for (const e of edges.values()) {
        if (!out.has(e.from)) out.set(e.from, []);
        if (!inn.has(e.to)) inn.set(e.to, []);
        out.get(e.from).push(e.to);
        inn.get(e.to).push(e.from);
      }
      const cx = (n) => itemOf.get(n).x + itemOf.get(n).w / 2;
      const spread = function (n, other, list) {
        const sorted = [...list].sort((p, q) => cx(p) - cx(q));
        const item = itemOf.get(n);
        const span = item.w * 0.7;
        return item.x + (item.w - span) / 2 + (span * (sorted.indexOf(other) + 1)) / (sorted.length + 1);
      };
      const edgeLayer = el("g", {}, box);
      containerLayer.after(edgeLayer);
      const drawn = [...edges.values()].map(function (e) {
        const a = itemOf.get(e.from);
        const b = itemOf.get(e.to);
        const x1 = spread(e.from, e.to, out.get(e.from));
        const x2 = spread(e.to, e.from, inn.get(e.to));
        let d;
        if (a.y + a.h <= b.y) {
          const y1 = a.y + a.h;
          const y2 = b.y - 2;
          const mid = (y2 - y1) / 2;
          d = `M${x1},${y1} C${x1},${y1 + mid} ${x2},${y2 - mid} ${x2},${y2}`;
        } else if (b.y + b.h <= a.y) {
          const y1 = a.y;
          const y2 = b.y + b.h + 2;
          const mid = (y2 - y1) / 2;
          d = `M${x1},${y1} C${x1},${y1 + mid} ${x2},${y2 - mid} ${x2},${y2}`;
        } else {
          const top = Math.min(a.y, b.y);
          d = `M${x1},${a.y} C${x1},${top - 30} ${x2},${top - 30} ${x2},${b.y - 2}`;
        }
        const path = el("path", { class: "graph-edge" + (e.typed ? " typed" : ""), d, "marker-end": `url(#${id}-edge)` }, edgeLayer);
        const hit = el("path", { class: "edge-hit", d }, edgeLayer);
        const item = { ...e, key: `${e.from}>${e.to}`, path };
        hit.addEventListener("mouseenter", () => preview("edge", item.key));
        hit.addEventListener("mouseleave", () => restore());
        hit.addEventListener("click", (event) => { event.stopPropagation(); select("edge", item.key); });
        return item;
      });
      box.appendChild(headerLayer);

      // Leaf boxes: namespace small on top (each part links to its page), name big below.
      for (const item of leaves) {
        const n = item.id;
        const node = tree.get(n);
        const outside = !insideOf(n);
        const expandable = !node.leaf;
        const midX = item.x + item.w / 2;
        const midY = item.y + item.h / 2;
        const g = el("g", { class: "graph-node" + (outside ? " outside" : "") + (n === focus ? " focus" : "") + ` kind-${kindOf(n)}`, tabindex: 0, role: "button", "aria-label": dotted(n) }, box);
        el("rect", { x: item.x, y: item.y, width: item.w, height: item.h, rx: 8 }, g);
        el("rect", { class: "stripe", x: item.x + 4, y: item.y + 9, width: 4, height: item.h - 18, rx: 2 }, g);
        namespaceText(g, n, midX, midY - 8, "middle");
        el("text", { class: "name", x: midX, y: midY + 13, "text-anchor": "middle" }, g).textContent = node.label;
        nodeButtons(g, n, item.x + item.w - 5, item.y + 5, false);
        const counts = countText(n);
        if (counts) el("text", { class: "badge", x: item.x + item.w - 8, y: item.y + item.h - 7, "text-anchor": "end" }, g).textContent = counts;
        hoverable(g, n);
        groups.set(n, g);
      }

      /**
       * The buttons of a box, side by side and right-aligned at x: + (look inside) or
       * − (close), then ↗ (open its page). Returns the left edge of the group.
       */
      function nodeButtons(g, n, x, y, open) {
        const list = [];
        if (open && n !== focus) list.push({ glyph: "−", cls: "fold", label: "Close", run: () => collapse(n) });
        if (!open && !tree.get(n).leaf) list.push({ glyph: "+", cls: "fold", label: "Look inside", run: () => { expanded.add(n); draw(); } });
        const slide = slideFor(n);
        if (slide && n !== focus) list.push({ glyph: "↗", cls: "go", label: "Open its page", run: () => { location.hash = "#/" + slide; } });
        let left = x;
        for (const button of list.reverse()) {
          left -= BUTTON;
          svgButton(g, left, y, button.glyph, button.cls, button.label, button.run);
          left -= 4;
        }
        return left + 4;
      }

      /** A small square button drawn in the graph, with its label as a tooltip. */
      function svgButton(parent, x, y, glyph, cls, label, run) {
        const b = el("g", { class: "node-btn " + cls, role: "button", "aria-label": label }, parent);
        el("title", {}, b).textContent = label;
        el("rect", { x, y, width: BUTTON, height: BUTTON, rx: 5 }, b);
        el("text", { x: x + BUTTON / 2, y: y + BUTTON / 2 + 5, "text-anchor": "middle" }, b).textContent = glyph;
        b.addEventListener("click", (event) => { event.stopPropagation(); run(); });
      }

      function namespaceText(g, n, x, y, anchor) {
        const ns = el("text", { class: "ns", x, y, "text-anchor": anchor }, g);
        namespace(n).forEach(function (part, i) {
          if (i) el("tspan", {}, ns).textContent = ".";
          const span = el("tspan", {}, ns);
          span.textContent = tree.get(part).label;
          const slide = slideFor(part);
          if (part === focus) span.setAttribute("class", "ns-here");
          else if (slide) {
            span.setAttribute("class", "ns-link");
            span.addEventListener("click", (event) => { event.stopPropagation(); location.hash = "#/" + slide; });
          }
        });
      }

      function hoverable(g, n) {
        g.addEventListener("mouseenter", () => preview("node", n));
        g.addEventListener("focus", () => preview("node", n));
        g.addEventListener("mouseleave", () => restore());
        g.addEventListener("blur", () => restore());
        g.addEventListener("click", (event) => { event.stopPropagation(); select("node", n); });
        g.addEventListener("keydown", (event) => { if (event.key === "Enter") select("node", n); });
      }

      /* ---------- the details panel ---------- */

      const edgeOf = (key) => drawn.find((e) => e.key === key);

      /** Highlight a part or an arrow and show its details, while the mouse is on it. */
      function preview(kind, key) {
        if (kind === "node") {
          highlightNode(key);
          showInfo(nodeTip(key));
        } else {
          highlightEdge(edgeOf(key));
          showInfo(edgeTip(edgeOf(key)));
        }
      }

      /** Select a part or an arrow; selecting it again unselects it. */
      function select(kind, key) {
        selected = selected && selected.kind === kind && selected.id === key ? null : { kind, id: key };
        restore();
      }

      // Back to the selection, or to this part when nothing is selected.
      restore = function () {
        if (selected && selected.kind === "node" && groups.has(selected.id)) {
          highlightNode(selected.id);
          showInfo(nodeTip(selected.id));
        } else if (selected && selected.kind === "edge" && edgeOf(selected.id)) {
          highlightEdge(edgeOf(selected.id));
          showInfo(edgeTip(edgeOf(selected.id)));
        } else {
          selected = null;
          clear();
          showInfo(nodeTip(focus));
        }
      };

      /* ---------- hover: highlight and cards ---------- */

      const short = (path) => dotted(path).replace(/^fgx\./, "");
      const tag = (e) => (e.extends ? " <i>(extends)</i>" : e.typed ? " <i>(type hints)</i>" : "");
      const list = (items) => (items.length ? [...new Set(items)].join(", ") : "<span class='muted'>nothing</span>");
      // Arrows that leave a box (or a container: any arrow from inside it to outside it), and those that reach it.
      const leaving = (n) => drawn.filter((e) => isIn(e.from, n) && !isIn(e.to, n));
      const reaching = (n) => drawn.filter((e) => isIn(e.to, n) && !isIn(e.from, n));

      function nodeTip(n) {
        const doc = describe(n);
        const deps = leaving(n).map((e) => esc(tree.get(e.to).label) + tag(e));
        const users = reaching(n).map((e) => esc(tree.get(e.from).label) + tag(e));
        let html =
          `<div class="tip-ns">${esc(nsText(n)) || "&nbsp;"}</div><div class="tip-name">${esc(tree.get(n).label)}</div>` +
          (doc ? `<p class="tip-doc">${esc(doc)}</p>` : "") +
          `<dl><dt>Depends on</dt><dd>${list(deps)}</dd><dt>Used by</dt><dd>${list(users)}</dd>`;
        const links = outsideLinks.get(n);
        if (links) {
          // External entities in a hidden band: named here, since their arrows are not drawn.
          const names = (set) => list([...set].map((c) => esc(tree.get(c).label)));
          if (links.users.size && !showBand("users")) html += `<dt>External, used by</dt><dd>${names(links.users)}</dd>`;
          if (links.deps.size && !showBand("deps")) html += `<dt>External, uses</dt><dd>${names(links.deps)}</dd>`;
        }
        html += "</dl>";
        const actions = [];
        const item = itemOf.get(n);
        if (item && !item.container && !tree.get(n).leaf) actions.push(`<button type="button" class="toggle" data-expand="${esc(n)}">+ Look inside</button>`);
        if (item && item.container && n !== focus) actions.push(`<button type="button" class="toggle" data-collapse="${esc(n)}">− Close</button>`);
        const slide = slideFor(n);
        if (slide && n !== focus) actions.push(`<a class="toggle" href="#/${slide}">Open its page ↗</a>`);
        if (n.startsWith("fgx/")) {
          const path = "src/" + n + (tree.get(n).leaf ? "" : "/");
          actions.push(`<a class="toggle" href="${FGX.ui.sourceUrl(path)}" target="_blank" rel="noopener">Source ↗</a>`);
        }
        if (actions.length) html += `<div class="tip-actions">${actions.join("")}</div>`;
        return html;
      }

      function edgeTip(e) {
        const nature = e.extends ? "extends and imports" : e.typed ? "imports for type hints only" : "imports";
        const lines = e.items.slice(0, 10).map(function (item) {
          const verb = item.extends ? "extends" : "imports";
          const what = item.names.length ? item.names.map(esc).join(", ") : esc(short(item.b));
          const from = item.names.length ? ` <span class="muted">from ${esc(short(item.b))}</span>` : "";
          return `<li><b>${esc(short(item.a))}</b> ${verb} ${what}${from}${item.typed ? " <i>(type hints)</i>" : ""}</li>`;
        });
        if (e.items.length > 10) lines.push(`<li class="muted">and ${e.items.length - 10} more</li>`);
        return (
          `<div class="tip-ns">${esc(dotted(e.from))} → ${esc(dotted(e.to))}</div>` +
          `<div class="tip-name">${esc(tree.get(e.from).label)} → ${esc(tree.get(e.to).label)}</div>` +
          `<div class="tip-kind">${nature} · ${e.items.length} import${e.items.length === 1 ? "" : "s"}</div>` +
          `<ul class="tip-list">${lines.join("")}</ul>`
        );
      }

      function highlightNode(n) {
        const linked = new Set([n]);
        for (const e of drawn) {
          let kind = "edge";
          if (isIn(e.from, n) && !isIn(e.to, n)) { kind = e.extends ? "parent" : "dep"; linked.add(e.to); }
          else if (isIn(e.to, n) && !isIn(e.from, n)) { kind = e.extends ? "child" : "used"; linked.add(e.from); }
          else if (isIn(e.from, n) && isIn(e.to, n)) kind = "inner";
          setEdge(e, kind);
        }
        for (const [key, g] of groups) {
          const on = linked.has(key) || isIn(key, n) || isIn(n, key);
          g.classList.toggle("dim", !on);
          g.classList.toggle("hot", key === n);
        }
      }

      function highlightEdge(item) {
        for (const e of drawn) setEdge(e, e === item ? (item.extends ? "parent" : "dep") : "edge");
        for (const [key, g] of groups) {
          const on = key === item.from || key === item.to || isIn(item.from, key) || isIn(item.to, key);
          g.classList.toggle("dim", !on);
          g.classList.remove("hot");
        }
      }

      function setEdge(e, kind) {
        e.path.classList.remove("dep", "used", "parent", "child", "dim");
        if (kind === "edge") e.path.classList.add("dim");
        else if (kind !== "inner") e.path.classList.add(kind);
        e.path.setAttribute("marker-end", `url(#${id}-${kind === "inner" ? "edge" : kind})`);
      }

      restore();

      // At rest the arrows are grey, or, with "Arrow colors", coloured by what the tail does to
      // the head: depends on it, or extends it.
      function clear() {
        for (const e of drawn) {
          if (SETTINGS.styles) setEdge(e, e.extends ? "parent" : "dep");
          else {
            e.path.classList.remove("dep", "used", "parent", "child", "dim");
            e.path.setAttribute("marker-end", `url(#${id}-edge)`);
          }
        }
        for (const g of groups.values()) g.classList.remove("dim", "hot");
      }
    }

    function showInfo(html) {
      info.classList.toggle("selected", selected !== null);
      if (html === shown) return;
      shown = html;
      infoText.innerHTML = html;
      info.scrollTop = 0;
    }

    function collapse(x) {
      for (const e of [...expanded]) if (isIn(e, x)) expanded.delete(e);
      draw();
    }
  };
})();
