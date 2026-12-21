"use strict";

/*
 * The two side panels: the tree of pages (left) and the outline of the current page (right).
 * Each one is resized by dragging its inner edge (a double click gives back its first width)
 * and hidden with its own button, the top bar or the keyboard (t, o). The choices are kept.
 */
(function () {
  const body = document.body;
  const PANELS = {
    side: { hiddenClass: "no-tree", edge: "side-resizer", sign: 1, min: 180, max: 520, width: 280 },
    toc: { hiddenClass: "no-toc", edge: "toc-resizer", sign: -1, min: 170, max: 460, width: 230 },
  };
  let state = {};
  try {
    state = JSON.parse(localStorage.getItem("fgx-docs:panels") || "{}");
  } catch (error) {
    /* storage can be disabled for file:// pages */
  }
  function store() {
    try {
      localStorage.setItem("fgx-docs:panels", JSON.stringify(state));
    } catch (error) {
      /* ignore */
    }
  }

  function setWidth(name, width) {
    body.style.setProperty(`--${name}-w`, `${Math.round(width)}px`);
    state[name].width = Math.round(width);
  }

  /** Show or hide a panel. On a narrow window the tree opens over the page instead. */
  function toggle(name) {
    if (name === "side" && window.innerWidth <= 860) {
      body.classList.toggle("tree-open");
      return;
    }
    const hidden = !body.classList.contains(PANELS[name].hiddenClass);
    body.classList.toggle(PANELS[name].hiddenClass, hidden);
    state[name].hidden = hidden;
    store();
    window.dispatchEvent(new Event("resize"));
  }

  function draggable(name, panel) {
    const edge = document.getElementById(panel.edge);
    edge.addEventListener("pointerdown", function (event) {
      event.preventDefault();
      const startX = event.clientX;
      const startWidth = state[name].width || panel.width;
      body.classList.add("resizing");
      const move = function (moveEvent) {
        const width = startWidth + panel.sign * (moveEvent.clientX - startX);
        setWidth(name, Math.min(panel.max, Math.max(panel.min, width)));
      };
      // The window follows the pointer, even when it leaves the thin edge.
      const up = function () {
        window.removeEventListener("pointermove", move);
        window.removeEventListener("pointerup", up);
        body.classList.remove("resizing");
        store();
        window.dispatchEvent(new Event("resize"));
      };
      window.addEventListener("pointermove", move);
      window.addEventListener("pointerup", up);
    });
    edge.addEventListener("dblclick", function () {
      setWidth(name, panel.width);
      store();
    });
  }

  for (const [name, panel] of Object.entries(PANELS)) {
    state[name] = state[name] || {};
    setWidth(name, state[name].width || panel.width);
    // The outline starts hidden on a window too narrow for three columns, unless chosen.
    const hidden = state[name].hidden ?? (name === "toc" && window.innerWidth < 1180);
    body.classList.toggle(panel.hiddenClass, hidden);
    draggable(name, panel);
  }

  document.getElementById("toggle-nav").addEventListener("click", () => toggle("side"));
  document.getElementById("hide-side").addEventListener("click", () => toggle("side"));
  document.getElementById("toggle-toc").addEventListener("click", () => toggle("toc"));
  document.getElementById("hide-toc").addEventListener("click", () => toggle("toc"));

  FGX.panels = { toggle };
})();
