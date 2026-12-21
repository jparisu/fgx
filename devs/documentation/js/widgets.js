"use strict";

/*
 * Interactive figures, drawn with plain SVG (no libraries, works offline).
 * Every widget is a function (container, options) that draws into the container.
 */
(function (widgets) {
  const NS = "http://www.w3.org/2000/svg";

  function svg(tag, attrs, parent) {
    const node = document.createElementNS(NS, tag);
    for (const [key, value] of Object.entries(attrs || {})) node.setAttribute(key, value);
    if (parent) parent.appendChild(node);
    return node;
  }

  function html(tag, attrs, parent) {
    const node = document.createElement(tag);
    for (const [key, value] of Object.entries(attrs || {})) {
      if (key === "text") node.textContent = value;
      else if (key === "html") node.innerHTML = value;
      else node.setAttribute(key, value);
    }
    if (parent) parent.appendChild(node);
    return node;
  }

  /* ------------------------------------------------------------------ */
  /* Flow stepper: numbered steps on the left, the chosen step on the right */
  /* ------------------------------------------------------------------ */

  /** steps: [{title, where, text, pages: [slide ids]}] */
  widgets.flowStepper = function (container, steps) {
    const root = html("div", { class: "widget flow" }, container);
    const list = html("ol", { class: "flow-steps" }, root);
    const panel = html("div", { class: "flow-panel", "aria-live": "polite" }, root);
    const items = steps.map(function (step, i) {
      const li = html("li", { tabindex: 0, role: "button" }, list);
      html("span", { class: "flow-num", text: String(i + 1) }, li);
      const label = html("span", { class: "flow-label" }, li);
      html("b", { text: step.title }, label);
      html("small", { text: step.where }, label);
      li.addEventListener("click", () => show(i));
      li.addEventListener("keydown", function (event) {
        if (event.key === "Enter" || event.key === " ") { event.preventDefault(); show(i); }
        if (event.key === "ArrowDown" && i < steps.length - 1) { event.preventDefault(); items[i + 1].focus(); show(i + 1); }
        if (event.key === "ArrowUp" && i > 0) { event.preventDefault(); items[i - 1].focus(); show(i - 1); }
      });
      return li;
    });

    function show(i) {
      items.forEach((li, k) => li.classList.toggle("on", k === i));
      const step = steps[i];
      const links = step.pages
        .map(function (id) {
          const name = id.split("/").pop();
          const ns = id.split("/").slice(1, -1).join(".");
          return `<a class="flow-link" href="#/${id}"><small>${ns || "fgx"}</small>${name} ↗</a>`;
        })
        .join("");
      panel.innerHTML =
        `<div class="flow-where">step ${i + 1} of ${steps.length} · ${step.where}</div>` +
        `<h3>${step.title}</h3><p>${step.text}</p><div class="flow-links">${links}</div>`;
    }

    show(0);
  };

  /* ------------------------------------------------------------------ */
  /* PlantUML diagram (rendered to SVG at build time)                     */
  /* ------------------------------------------------------------------ */

  /**
   * Show one diagram. The SVG is inlined so that every class name in it links to the
   * class's page; where it cannot be read (a file:// page), it is shown as an image.
   * record: {source, svg, title, kind, node} from FGX.imports.diagrams.
   */
  widgets.diagram = function (container, record) {
    const ui = FGX.ui;
    const name = record.svg.split("/").pop().replace(/\.svg$/, "").replace(/_/g, " ");
    const title = record.title !== record.source.split("/").pop().replace(/\.puml$/, "") ? record.title : name;
    const root = html("figure", { class: "diagram" }, container);
    const head = html("figcaption", {}, root);
    html("span", { class: "diagram-kind", text: record.kind === "sequence" ? "sequence" : "classes" }, head);
    html("b", { text: title }, head);
    const tools = html("span", { class: "diagram-tools" }, head);
    const size = html("button", { class: "toggle", text: "Actual size" }, tools);
    html("a", { href: record.svg, target: "_blank", rel: "noopener", text: "SVG ↗" }, tools);
    html("a", { href: ui.sourceUrl(record.source), target: "_blank", rel: "noopener", text: "source ↗" }, tools);
    const canvas = html("div", { class: "diagram-canvas fit" }, root);
    size.addEventListener("click", function () {
      const fit = canvas.classList.toggle("fit");
      size.textContent = fit ? "Actual size" : "Fit width";
    });

    const missing = function () {
      canvas.classList.add("missing");
      canvas.innerHTML =
        "<p>This diagram is not rendered here. Run <code>make diagrams</code> (needs Java and Graphviz), " +
        `or read its ${ui.file(record.source, "PlantUML source")}.</p>`;
      size.hidden = true;
    };

    fetch(record.svg)
      .then((response) => (response.ok ? response.text() : Promise.reject(new Error(String(response.status)))))
      .then(function (text) {
        canvas.innerHTML = text;
        linkClasses(canvas);
      })
      .catch(function () {
        const img = html("img", { src: record.svg, alt: title }, canvas);
        img.addEventListener("error", missing);
      });
  };

  /** Make every SVG text that names a class (with a unique name) open the class's page. */
  function linkClasses(canvas) {
    const pages = new Map();
    const seen = new Set();
    for (const node of FGX.graph.tree.values()) {
      if (!node.leaf || !node.id.startsWith("fgx/")) continue;
      if (seen.has(node.label)) pages.delete(node.label);
      else pages.set(node.label, FGX.graph.slideFor(node.id));
      seen.add(node.label);
    }
    for (const text of canvas.querySelectorAll("svg text")) {
      const slide = pages.get(text.textContent.trim());
      if (!slide) continue;
      text.classList.add("diagram-link");
      const tip = document.createElementNS("http://www.w3.org/2000/svg", "title");
      tip.textContent = `Open ${text.textContent.trim()}`;
      text.appendChild(tip);
      text.addEventListener("click", () => { location.hash = "#/" + slide; });
    }
  }

})(FGX.widgets);
