"use strict";

/*
 * The interactive figures of the examples (the <package>__figures.py files under examples/fgx/).
 *
 * Every number comes from FGX.examples.figures[package], computed with fgx by
 * examples/build.py: these functions only draw it and follow the mouse. Each package has
 * views (FGX.figures[package][view]): the package page usually compares its classes
 * ("compare"), a class page shows one ("one"); FGX.examples.pages says which page shows which.
 */
(function () {
  const NS = "http://www.w3.org/2000/svg";
  const figures = (FGX.figures = {});
  function view(pkg, name, draw) {
    (figures[pkg] = figures[pkg] || {})[name] = draw;
  }
  let uid = 0;

  /* ---------- small helpers ---------- */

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

  /** A labelled select; options are [value, label] pairs. */
  function choice(parent, text, options, value, onChange) {
    const label = html("label", {}, parent);
    label.append(text + " ");
    const input = html("select", {}, label);
    for (const [key, name] of options) {
      const option = html("option", { value: key, text: name }, input);
      if (key === value) option.selected = true;
    }
    input.addEventListener("change", () => onChange(input.value));
    return input;
  }

  /** A labelled slider of whole numbers. */
  function slider(parent, text, min, max, value, onChange) {
    const label = html("label", {}, parent);
    label.append(text + " ");
    const input = html("input", { type: "range", min, max, value, step: 1 }, label);
    const out = html("b", { text: String(value) }, label);
    input.addEventListener("input", function () {
      out.textContent = input.value;
      onChange(+input.value);
    });
    return input;
  }

  /** A short number for ticks and labels. */
  function short(value) {
    if (Math.abs(value) >= 100 || Number.isInteger(value)) return String(Math.round(value * 100) / 100);
    return String(+value.toPrecision(3));
  }

  /** About `count` round ticks between lo and hi. */
  function ticks(lo, hi, count) {
    const span = hi - lo || 1;
    const raw = span / count;
    const power = 10 ** Math.floor(Math.log10(raw));
    const step = [1, 2, 2.5, 5, 10].map((m) => m * power).find((s) => s >= raw);
    const list = [];
    for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-9; v += step) list.push(+v.toFixed(10));
    return list;
  }

  /**
   * A chart: an SVG with a plotting frame, linear scales, ticks, a light grid and the
   * axis titles. Returns {svg, x, y, frame} where x and y map data to the SVG.
   */
  function chart(parent, a) {
    const W = a.width || 560;
    const H = a.height || 300;
    const M = { left: 54, right: 16, top: 14, bottom: 46, ...(a.margin || {}) };
    const plot = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": a.label || "figure" }, parent);
    const [x0, x1] = a.x;
    const [y0, y1] = a.y;
    const x = (v) => M.left + ((W - M.left - M.right) * (v - x0)) / (x1 - x0);
    const y = (v) => H - M.bottom - ((H - M.top - M.bottom) * (v - y0)) / (y1 - y0);
    const g = svg("g", { class: "axis" }, plot);
    for (const v of a.yTicks || ticks(y0, y1, 4)) {
      svg("line", { class: "grid-line", x1: M.left, x2: W - M.right, y1: y(v), y2: y(v) }, g);
      svg("text", { x: M.left - 7, y: y(v) + 4, "text-anchor": "end" }, g).textContent = (a.yFormat || short)(v);
    }
    for (const v of a.xTicks || ticks(x0, x1, 6)) {
      svg("text", { x: x(v), y: H - M.bottom + 16, "text-anchor": "middle" }, g).textContent = (a.xFormat || short)(v);
    }
    svg("line", { x1: M.left, x2: W - M.right, y1: H - M.bottom, y2: H - M.bottom }, g);
    if (a.xTitle) svg("text", { class: "axis-title", x: (M.left + W - M.right) / 2, y: H - 8, "text-anchor": "middle" }, plot).textContent = a.xTitle;
    if (a.yTitle) {
      const cy = (M.top + H - M.bottom) / 2;
      svg("text", { class: "axis-title", x: 13, y: cy, "text-anchor": "middle", transform: `rotate(-90 13 ${cy})` }, plot).textContent = a.yTitle;
    }
    return { svg: plot, x, y, frame: { W, H, M } };
  }

  /** A line through (xs[k], ys[k]). */
  function line(c, xs, ys, cls) {
    const d = xs.map((v, k) => `${k ? "L" : "M"}${c.x(v).toFixed(1)},${c.y(ys[k]).toFixed(1)}`).join("");
    return svg("path", { class: "series " + cls, d }, c.svg);
  }

  /**
   * A crosshair that follows the mouse over the frame and reports the nearest of xs.
   * onMove(k) receives the index, or null when the mouse leaves.
   */
  function crosshair(c, xs, onMove) {
    const { W, H, M } = c.frame;
    const hair = svg("line", { class: "crosshair", y1: M.top, y2: H - M.bottom, visibility: "hidden" }, c.svg);
    const hit = svg("rect", { x: M.left, y: M.top, width: W - M.left - M.right, height: H - M.top - M.bottom, fill: "transparent" }, c.svg);
    hit.addEventListener("mousemove", function (event) {
      const box = c.svg.getBoundingClientRect();
      const px = ((event.clientX - box.left) / box.width) * W;
      let best = 0;
      for (let k = 1; k < xs.length; k++) if (Math.abs(c.x(xs[k]) - px) < Math.abs(c.x(xs[best]) - px)) best = k;
      hair.setAttribute("x1", c.x(xs[best]));
      hair.setAttribute("x2", c.x(xs[best]));
      hair.setAttribute("visibility", "visible");
      onMove(best);
    });
    hit.addEventListener("mouseleave", function () {
      hair.setAttribute("visibility", "hidden");
      onMove(null);
    });
  }

  /** Direct labels and a legend line: [[class, text]]. */
  function legend(parent, items) {
    const row = html("div", { class: "legend" }, parent);
    for (const [cls, text] of items) row.insertAdjacentHTML("beforeend", `<span><i class="swatch-line ${cls}"></i>${text}</span>`);
    return row;
  }

  /** The code a figure stands for, and what fgx returned: [[call, result]] or plain lines. */
  function readout(element, lines) {
    const width = Math.max(0, ...lines.filter(Array.isArray).map(([call]) => call.length));
    element.textContent = lines.map((l) => (Array.isArray(l) ? `${l[0].padEnd(width)}  →  ${l[1]}` : l)).join("\n");
  }

  function frameFor(container) {
    const root = html("div", { class: "widget figure" }, container);
    return { root, controls: html("div", { class: "controls" }, root) };
  }

  // Sequential ramps, one hue light -> dark (light theme) and dark -> light (other themes).
  const RAMP_LIGHT = ["#eef4fb", "#c6dbf3", "#93bbe8", "#5c95d8", "#2f6fbf", "#154c8f"];
  const RAMP_DARK = ["#1b2636", "#1f3a5c", "#285a8e", "#3d7fc4", "#6fa6e3", "#b9d6f5"];
  const isDark = () => document.documentElement.dataset.theme !== "light";

  function rampColor(t) {
    const ramp = isDark() ? RAMP_DARK : RAMP_LIGHT;
    const x = Math.max(0, Math.min(1, t)) * (ramp.length - 1);
    const i = Math.min(Math.floor(x), ramp.length - 2);
    const hex = (code) => [1, 3, 5].map((k) => parseInt(code.slice(k, k + 2), 16));
    const a = hex(ramp[i]);
    const b = hex(ramp[i + 1]);
    return `rgb(${a.map((v, k) => Math.round(v + (b[k] - v) * (x - i))).join(",")})`;
  }

  /* ---------- dataholding: Grid ---------- */

  const gridOne = function (container, data, preset) {
    const state = { temp: data.start.temp, hum: data.start.hum, hot: [2, 1] };
    Object.assign(state, preset || {});
    const { root, controls } = frameFor(container);
    slider(controls, "temp values", 1, data.sizes.temp, state.temp, (v) => { state.temp = v; draw(); });
    slider(controls, "hum values", 1, data.sizes.hum, state.hum, (v) => { state.hum = v; draw(); });
    const place = html("div", { class: "figure-plot narrow" }, root);
    const out = html("div", { class: "readout" }, root);

    function draw() {
      const c = data.cases[`${state.temp}x${state.hum}`];
      state.hot = [Math.min(state.hot[0], c.temp.length - 1), Math.min(state.hot[1], c.hum.length - 1)];
      place.innerHTML = "";
      const xMax = Math.max(10, c.temp[c.temp.length - 1]);
      const yMax = Math.max(0.25, c.hum[c.hum.length - 1]);
      const ch = chart(place, {
        label: "Points of the grid", x: [-xMax * 0.08, xMax * 1.08], y: [-yMax * 0.12, yMax * 1.12],
        xTicks: c.temp, yTicks: c.hum, xTitle: 'axis "temp"', yTitle: 'axis "hum"',
      });
      const guides = svg("g", {}, ch.svg);
      c.temp.forEach(function (t, i) {
        c.hum.forEach(function (h, j) {
          const dot = svg("circle", { class: "grid-dot", cx: ch.x(t), cy: ch.y(h), r: 7, tabindex: 0 }, ch.svg);
          dot.classList.toggle("hot", i === state.hot[0] && j === state.hot[1]);
          const pick = function () {
            state.hot = [i, j];
            ch.svg.querySelectorAll(".grid-dot.hot").forEach((d) => d.classList.remove("hot"));
            dot.classList.add("hot");
            guide();
          };
          dot.addEventListener("mouseenter", pick);
          dot.addEventListener("focus", pick);
        });
      });
      function guide() {
        const [i, j] = state.hot;
        guides.innerHTML = "";
        const { H, M } = ch.frame;
        svg("line", { class: "guide", x1: ch.x(c.temp[i]), x2: ch.x(c.temp[i]), y1: ch.y(c.hum[j]), y2: H - M.bottom }, guides);
        svg("line", { class: "guide", x1: M.left, x2: ch.x(c.temp[i]), y1: ch.y(c.hum[j]), y2: ch.y(c.hum[j]) }, guides);
        readout(out, [c.code, "", ...c.calls, [`grid.point(${i}, ${j})`, c.points[i][j]]]);
      }
      guide();
    }
    draw();
  };

  /* ---------- dataholding: HyperPlane ---------- */

  const hyperPlaneOne = function (container, data, preset) {
    const state = { fn: Object.keys(data.functions)[0], axis: "hum", stat: "mean", hot: null };
    Object.assign(state, preset || {});
    const { root, controls } = frameFor(container);
    choice(controls, "f =", Object.entries(data.functions).map(([k, f]) => [k, f.text]), state.fn, (v) => { state.fn = v; draw(); });
    choice(controls, "reduce axis", [["hum", '"hum"'], ["temp", '"temp"']], state.axis, (v) => { state.axis = v; state.hot = null; draw(); });
    choice(controls, "statistic", data.statistics.map((s) => [s, `"${s}"`]), state.stat, (v) => { state.stat = v; draw(); });
    const panels = html("div", { class: "two" }, root);
    const left = html("div", {}, panels);
    const right = html("div", {}, panels);
    const info = html("div", { class: "info" }, root);
    const out = html("div", { class: "readout" }, root);
    document.addEventListener("fgx-theme", () => { if (root.isConnected) draw(); });
    let cells = [];
    let dots = [];

    function draw() {
      const f = data.functions[state.fn];
      const r = f.reduced[`${state.axis}:${state.stat}`];
      const other = state.axis === "hum" ? "temp" : "hum";
      const xs = data[other];
      // Values: a heat map, one hue from low to high.
      left.innerHTML = "";
      const W = 460;
      const H = 300;
      const M = { left: 50, right: 12, top: 10, bottom: 70 };
      const heat = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Values of the HyperPlane" }, left);
      const cw = (W - M.left - M.right) / data.temp.length;
      const chh = (H - M.top - M.bottom) / data.hum.length;
      const flat = f.values.flat();
      const lo = Math.min(...flat);
      const hi = Math.max(...flat);
      cells = [];
      data.temp.forEach(function (t, i) {
        data.hum.forEach(function (h, j) {
          const rect = svg("rect", {
            class: "cell", x: M.left + i * cw, y: H - M.bottom - (j + 1) * chh, width: cw, height: chh,
            style: `fill: ${rampColor(hi === lo ? 0.5 : (f.values[i][j] - lo) / (hi - lo))}`,
          }, heat);
          rect.addEventListener("mouseenter", () => hover({ cell: [i, j], index: state.axis === "hum" ? i : j }));
          cells.push({ rect, i, j });
        });
      });
      heat.addEventListener("mouseleave", () => hover(null));
      const g = svg("g", { class: "axis" }, heat);
      data.temp.forEach((t, i) => { if (!(i % 2)) svg("text", { x: M.left + (i + 0.5) * cw, y: H - M.bottom + 15, "text-anchor": "middle" }, g).textContent = short(t); });
      data.hum.forEach((h, j) => { svg("text", { x: M.left - 6, y: H - M.bottom - (j + 0.5) * chh + 4, "text-anchor": "end" }, g).textContent = short(h); });
      svg("text", { class: "axis-title", x: M.left + (W - M.left - M.right) / 2, y: H - M.bottom + 32, "text-anchor": "middle" }, heat).textContent = 'axis "temp"';
      svg("text", { class: "axis-title", x: 12, y: (M.top + H - M.bottom) / 2, "text-anchor": "middle", transform: `rotate(-90 12 ${(M.top + H - M.bottom) / 2})` }, heat).textContent = 'axis "hum"';
      const id = "grad" + ++uid;
      const grad = svg("linearGradient", { id }, svg("defs", {}, heat));
      for (let k = 0; k <= 10; k++) svg("stop", { offset: `${k * 10}%`, "stop-color": rampColor(k / 10) }, grad);
      svg("rect", { x: M.left, y: H - 26, width: W - M.left - M.right, height: 8, rx: 4, fill: `url(#${id})` }, heat);
      svg("text", { class: "value-label", x: M.left, y: H - 5 }, heat).textContent = "min " + short(lo);
      svg("text", { class: "value-label", x: W - M.right, y: H - 5, "text-anchor": "end" }, heat).textContent = "max " + short(hi);

      // The reduced line, as fgx returned it.
      right.innerHTML = "";
      const spread = Math.max(...r.values) - Math.min(...r.values) || 1;
      const c = chart(right, {
        width: 460, label: "Reduced values", margin: { bottom: 70 },
        x: [xs[0], xs[xs.length - 1]], y: [Math.min(...r.values) - spread * 0.1, Math.max(...r.values) + spread * 0.1],
        xTicks: xs.filter((_, k) => xs.length <= 5 || !(k % 2)), xTitle: `remaining axis "${other}"`, yTitle: `${state.stat} over "${state.axis}"`,
      });
      line(c, xs, r.values, "s1");
      dots = r.values.map((v, k) => svg("circle", { class: "line-dot", cx: c.x(xs[k]), cy: c.y(v), r: 4.5 }, c.svg));
      crosshair(c, xs, (k) => hover(k === null ? null : { index: k }));
      readout(out, [
        data.code,
        `hp = HyperPlane.from_function(grid, lambda temp, hum: ${f.text})`,
        "",
        ["hp.shape()", data.shape],
        `line = hp.reduce("${state.axis}", "${state.stat}")`,
        ["line.grid().keys()", r.keys],
        ["line.shape()", r.shape],
      ]);
      highlight();

      function hover(hot) {
        state.hot = hot;
        highlight();
      }
      function highlight() {
        const h = state.hot;
        for (const cell of cells) {
          const inSlice = Boolean(h) && (state.axis === "hum" ? cell.i === h.index : cell.j === h.index);
          cell.rect.classList.toggle("slice", inSlice);
          cell.rect.classList.toggle("hot", Boolean(h && h.cell && h.cell[0] === cell.i && h.cell[1] === cell.j));
        }
        dots.forEach((dot, k) => dot.classList.toggle("hot", Boolean(h) && h.index === k));
        if (!h) {
          info.textContent = "";
          return;
        }
        let text = "";
        if (h.cell) {
          const [i, j] = h.cell;
          text += `<b>hp[${i}, ${j}]</b> = ${short(f.values[i][j])} at temp = ${short(data.temp[i])}, hum = ${short(data.hum[j])} · `;
        }
        info.innerHTML = text + `<b>line[${h.index}]</b> = ${short(r.values[h.index])}, the ${state.stat} of the outlined cells, at ${other} = ${short(xs[h.index])}`;
      }
    }
    draw();
  };

  /* ---------- distributing: parametrizing ---------- */

  const parametrizingOne = function (container, data, preset) {
    const families = Object.keys(data.families);
    const state = { family: "GaussianDistribution", k: 0 };
    Object.assign(state, preset || {});
    const { root, controls } = frameFor(container);
    choice(controls, "distribution", families.map((f) => [f, f]), state.family, (v) => { state.family = v; state.k = 0; fill(); draw(); });
    const params = html("span", {}, controls);
    const panels = html("div", { class: "two" }, root);
    const left = html("div", {}, panels);
    const right = html("div", {}, panels);
    const info = html("div", { class: "info" }, root);
    const out = html("div", { class: "readout" }, root);

    function fill() {
      params.innerHTML = "";
      choice(params, "parameters", data.families[state.family].map((c, k) => [String(k), c.call]), String(state.k), (v) => { state.k = +v; draw(); });
    }

    function draw() {
      const d = data.families[state.family][state.k];
      const top = Math.max(...d.pdf, ...d.sample) * 1.1;
      left.innerHTML = "";
      right.innerHTML = "";
      const a = chart(left, { width: 460, label: "Density", x: [data.x[0], data.x[data.x.length - 1]], y: [0, top], xTitle: "x", yTitle: "density" });
      const w = (a.x(data.edges[1]) - a.x(data.edges[0])) * 0.92;
      d.sample.forEach((v, k) => { if (v > 0) svg("rect", { class: "bar", x: a.x(data.edges[k]) + 0.5, y: a.y(v), width: w, height: a.y(0) - a.y(v) }, a.svg); });
      line(a, data.x, d.pdf, "s1");
      svg("line", { class: "marker", x1: a.x(d.mean), x2: a.x(d.mean), y1: a.y(0), y2: a.y(top) }, a.svg);
      const b = chart(right, { width: 460, label: "Cumulative probability", x: [data.x[0], data.x[data.x.length - 1]], y: [0, 1.05], yTicks: [0, 0.25, 0.5, 0.75, 1], xTitle: "x", yTitle: "cumulative probability" });
      line(b, data.x, d.cdf, "s1");
      const show = (k) => {
        info.innerHTML = k === null ? "" : `x = ${short(data.x[k])} · <b>pdf</b> = ${short(d.pdf[k])} · <b>cdf</b> = ${short(d.cdf[k])}`;
      };
      crosshair(a, data.x, show);
      crosshair(b, data.x, show);
      readout(out, [`d = ${d.call}`, "", ...d.calls.map(([call, value]) => [`d.${call}`, value])]);
      info.innerHTML = "";
    }
    legend(root, [["s1", "density and cumulative probability"], ["bar-swatch", `histogram of d.sample(${data.n}, rng=0)`], ["marker-swatch", "mean"]]);
    root.append(info, out);
    fill();
    draw();
  };

  /* ---------- distributing: sampling ---------- */

  const samplingOne = function (container, data, preset) {
    const state = { n: String(data.sizes[1]), estimate: "kde" };
    Object.assign(state, preset || {});
    const { root, controls } = frameFor(container);
    choice(controls, "samples", data.sizes.map((n) => [String(n), String(n)]), state.n, (v) => { state.n = v; draw(); });
    choice(controls, "fitted", [["histogram", "histogram"], ["kde", "KDE"], ["weighted histogram", "weighted histogram"], ["weighted kde", "weighted KDE"]], state.estimate, (v) => { state.estimate = v; draw(); });
    const place = html("div", { class: "figure-plot" }, root);
    legend(root, [["s1", "fitted density"], ["ref", "density the samples come from"], ["rug-swatch", "samples (lighter: smaller weight)"]]);
    const info = html("div", { class: "info" }, root);
    const out = html("div", { class: "readout" }, root);

    function draw() {
      const c = data.cases[state.n];
      const e = c.estimates[state.estimate];
      const weighted = state.estimate.startsWith("weighted");
      const top = Math.max(...e.pdf, ...data.truth) * 1.1;
      place.innerHTML = "";
      const ch = chart(place, { width: 720, height: 300, label: "Fitted density", x: [data.x[0], data.x[data.x.length - 1]], y: [-top * 0.08, top], xTitle: "x", yTitle: "density", yTicks: ticks(0, top, 4) });
      c.samples.forEach((s, k) => {
        const opacity = weighted ? 0.25 + 0.75 * c.weights[k] : 0.8;
        svg("line", { class: "rug", x1: ch.x(s), x2: ch.x(s), y1: ch.y(-top * 0.07), y2: ch.y(-top * 0.01), style: `opacity: ${opacity}` }, ch.svg);
      });
      line(ch, data.x, data.truth, "ref");
      line(ch, data.x, e.pdf, "s1");
      crosshair(ch, data.x, (k) => {
        info.innerHTML = k === null ? "" : `x = ${short(data.x[k])} · <b>fitted</b> ${short(e.pdf[k])} · <b>true</b> ${short(data.truth[k])}`;
      });
      readout(out, [
        `samples  # ${state.n} values: 60 % around 0, 40 % around 4`,
        ...(state.estimate.includes("histogram") ? ["bins = MarginalLocality([np.linspace(-6.0, 10.0, 33)])"] : [`kernel = NormalizedGaussianKernel(Bandwidth.from_widths(silverman_bandwidth(samples)))  # width ${c.width}`]),
        ...(weighted ? ["weights = np.where(samples < 2.0, 1.0, 0.25)"] : []),
        `d = ${e.call}`,
        "",
        ["d.mean()", e.mean],
        ["d.variance()", e.variance],
      ]);
      info.innerHTML = "";
    }
    draw();
  };

  /* ---------- localiting ---------- */

  const localitingOne = function (container, data, preset) {
    const state = { locality: "kernel", reference: data.references[1] };
    Object.assign(state, preset || {});
    const { root, controls } = frameFor(container);
    choice(controls, "locality", Object.keys(data.localities).map((k) => [k, k]), state.locality, (v) => { state.locality = v; draw(); });
    choice(controls, "reference value", data.references.map((r) => [r, r]), state.reference, (v) => { state.reference = v; draw(); });
    const place = html("div", { class: "figure-plot" }, root);
    legend(root, [["s1", "weight of each value"], ["dot-swatch", "values in the data"], ["marker-swatch", "reference value"]]);
    const info = html("div", { class: "info" }, root);
    const out = html("div", { class: "readout" }, root);

    function draw() {
      const l = data.localities[state.locality];
      const r = l.references[state.reference];
      place.innerHTML = "";
      const ch = chart(place, { width: 720, height: 300, label: "Weights around the reference", x: [data.x[0], data.x[data.x.length - 1]], y: [0, 1.08], yTicks: [0, 0.25, 0.5, 0.75, 1], xTitle: "value of the feature", yTitle: "weight (1 = the largest)" });
      line(ch, data.x, r.curve, "s1 area-line");
      svg("line", { class: "marker", x1: ch.x(+state.reference), x2: ch.x(+state.reference), y1: ch.y(0), y2: ch.y(1.08) }, ch.svg);
      data.data.forEach((v, k) => svg("circle", { class: "data-dot", cx: ch.x(v), cy: ch.y(r.data[k]), r: 3.2 }, ch.svg));
      crosshair(ch, data.x, (k) => { info.innerHTML = k === null ? l.meaning : `value ${short(data.x[k])} · <b>weight</b> ${short(r.curve[k])}`; });
      info.textContent = l.meaning;
      readout(out, [
        `locality = ${l.call}`,
        `weights = locality.localities(np.array([${state.reference}]), values)`,
        "",
        ["weights.max()", `${r.max}    (the figure divides every weight by it)`],
      ]);
    }
    draw();
  };

  /* ---------- localiting: kerneling ---------- */

  /**
   * mode "one": a kernel at three widths; "cyclic": the month kernel against a linear one;
   * "compare": every kernel at one width, next to the month kernel.
   */
  function kerneling(container, data, preset, mode) {
    const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
    const kernels = Object.keys(data.kernels);
    const state = { kernel: kernels[0], width: data.widths[1], month: "1" };
    Object.assign(state, preset || {});
    const root = html("div", { class: "widget figure" }, container);
    const panels = html("div", { class: mode === "compare" ? "two" : "" }, root);
    const out = html("div", { class: "readout" }, root);

    if (mode !== "cyclic") {
      const left = html("div", {}, panels);
      const controls = html("div", { class: "controls" }, left);
      if (mode === "one") choice(controls, "kernel", kernels.map((k) => [k, k]), state.kernel, (v) => { state.kernel = v; drawShape(); });
      else choice(controls, "width", data.widths.map((w) => [w, w]), state.width, (v) => { state.width = v; drawShape(); });
      const place = html("div", { class: mode === "one" ? "figure-plot" : "" }, left);
      legend(left, mode === "one" ? data.widths.map((w, k) => [`s${k + 1}`, `width ${w}`]) : kernels.map((k, i) => [`s${i + 1}`, k]));
      var drawShape = function () {
        const curves = mode === "one" ? data.widths.map((w) => data.kernels[state.kernel][w]) : kernels.map((k) => data.kernels[k][state.width]);
        const top = Math.max(...curves.flat()) * 1.1;
        place.innerHTML = "";
        const c = chart(place, { width: mode === "one" ? 720 : 460, label: "Kernel shapes", x: [data.x[0], data.x[data.x.length - 1]], y: [0, top], xTitle: "distance from the reference", yTitle: "locality" });
        curves.forEach((curve, k) => line(c, data.x, curve, `s${k + 1}`));
        write();
      };
    }
    if (mode !== "one") {
      const right = html("div", {}, panels);
      const controls = html("div", { class: "controls" }, right);
      choice(controls, "reference month", MONTHS.map((m, k) => [String(k + 1), m]), state.month, (v) => { state.month = v; drawMonths(); });
      const place = html("div", { class: mode === "cyclic" ? "figure-plot" : "" }, right);
      legend(right, [["s1", "CyclicKernel, period 12"], ["s2", "GaussianKernel"]]);
      var drawMonths = function () {
        const m = data.months[state.month];
        place.innerHTML = "";
        const top = Math.max(...m.linear, ...m.cyclic) * 1.15;
        const c = chart(place, { width: mode === "cyclic" ? 720 : 460, label: "Months", x: [0.4, 12.6], y: [0, top], xTicks: [1, 3, 5, 7, 9, 11], xFormat: (v) => MONTHS[v - 1], yTitle: "locality to the reference month" });
        const w = mode === "cyclic" ? 18 : 11;
        m.cyclic.forEach((v, k) => {
          svg("rect", { class: "bar s1-fill", x: c.x(k + 1) - w - 1, y: c.y(v), width: w, height: c.y(0) - c.y(v), rx: 2 }, c.svg);
          svg("rect", { class: "bar s2-fill", x: c.x(k + 1) + 1, y: c.y(m.linear[k]), width: w, height: c.y(0) - c.y(m.linear[k]), rx: 2 }, c.svg);
        });
        write();
      };
    }

    function write() {
      const lines = [];
      if (mode === "one") lines.push(`kernel = ${state.kernel}(Bandwidth.from_widths(np.array([width])))  # width ${data.widths.join(", ")}`);
      if (mode === "compare") kernels.forEach((k) => lines.push(`${k}(Bandwidth.from_widths(np.array([${state.width}])))`));
      if (mode !== "one") {
        lines.push(`months = CyclicKernel(GaussianKernel(Bandwidth.from_widths(np.array([${data.month_width}]))), [12.0])`);
        lines.push(`months.localities(np.array([${state.month}.0]), np.arange(1.0, 13.0).reshape(-1, 1))`);
      }
      readout(out, lines);
    }
    if (mode !== "cyclic") drawShape();
    if (mode !== "one") drawMonths();
  }

  /* ---------- localiting: marginalizing ---------- */

  const marginalizingOne = function (container, data, preset) {
    const state = { smoothness: data.smoothness[0], limits: data.limits[0], reference: data.references[0] };
    Object.assign(state, preset || {});
    const { root, controls } = frameFor(container);
    choice(controls, "reference value", data.references.map((r) => [r, r]), state.reference, (v) => { state.reference = v; draw(); });
    choice(controls, "smoothness", data.smoothness.map((s) => [s, s]), state.smoothness, (v) => { state.smoothness = v; draw(); });
    choice(controls, "limits", data.limits.map((l) => [l, `"${l}"`]), state.limits, (v) => { state.limits = v; draw(); });
    const place = html("div", { class: "figure-plot" }, root);
    legend(root, [["s1", "weight of each value"], ["band-swatch", "bins"], ["marker-swatch", "reference value"]]);
    const info = html("div", { class: "info" }, root);
    const out = html("div", { class: "readout" }, root);

    function draw() {
      const curve = data.cases[`${state.smoothness}|${state.limits}|${state.reference}`];
      place.innerHTML = "";
      const ch = chart(place, { width: 720, height: 280, label: "Bin weights", x: [data.x[0], data.x[data.x.length - 1]], y: [0, 1.1], yTicks: [0, 0.25, 0.5, 0.75, 1], xTitle: "value of the feature", yTitle: "weight" });
      data.edges.slice(0, -1).forEach((e, k) => {
        if (!(k % 2)) svg("rect", { class: "bin-band", x: ch.x(e), y: ch.y(1.1), width: ch.x(data.edges[k + 1]) - ch.x(e), height: ch.y(0) - ch.y(1.1) }, ch.svg);
      });
      line(ch, data.x, curve, "s1");
      svg("line", { class: "marker", x1: ch.x(+state.reference), x2: ch.x(+state.reference), y1: ch.y(0), y2: ch.y(1.1) }, ch.svg);
      crosshair(ch, data.x, (k) => { info.innerHTML = k === null ? "" : `value ${short(data.x[k])} · <b>weight</b> ${short(curve[k])}`; });
      readout(out, [
        `limits = BinLimits([np.array([${data.edges.map((e) => e.toFixed(1)).join(", ")}])])`,
        `locality = MarginalLocality(limits, smoothness=${state.smoothness}, limits="${state.limits}")`,
        `locality.localities(np.array([${state.reference}]), values)`,
      ]);
      info.innerHTML = "";
    }
    draw();
  };

  /* ---------- randoming ---------- */

  const randomingPairs = function (container, data, preset) {
    const state = { pair: "same" };
    Object.assign(state, preset || {});
    const names = { same: "two generators, the same seed", different: "two generators, different seeds", reset: "one generator, before and after reset()" };
    const { root, controls } = frameFor(container);
    choice(controls, "draws of", Object.keys(data.cases).map((k) => [k, names[k] || k]), state.pair, (v) => { state.pair = v; draw(); });
    const place = html("div", { class: "figure-plot narrow" }, root);
    const out = html("div", { class: "readout" }, root);

    function draw() {
      const c = data.cases[state.pair];
      place.innerHTML = "";
      const ch = chart(place, { width: 420, height: 380, label: "One draw against the other", x: [0, 1], y: [0, 1], xTicks: [0, 0.5, 1], yTicks: [0, 0.5, 1], xTitle: c.labels[0], yTitle: c.labels[1] });
      svg("line", { class: "marker", x1: ch.x(0), y1: ch.y(0), x2: ch.x(1), y2: ch.y(1) }, ch.svg);
      c.x.forEach((v, k) => svg("circle", { class: "data-dot strong", cx: ch.x(v), cy: ch.y(c.y[k]), r: 4 }, ch.svg));
      readout(out, c.lines);
    }
    draw();
  };
  /* ---------- comparisons: the classes of a package side by side ---------- */

  /** parametrizing: the three distributions with the same mean and variance. */
  function parametrizingCompare(container, data, preset) {
    const means = Object.keys(data.matched);
    const families = Object.keys(data.families);
    const state = { mean: means[1] };
    Object.assign(state, preset || {});
    const { root, controls } = frameFor(container);
    choice(controls, "mean m and variance m²: m =", means.map((m) => [m, m]), state.mean, (v) => { state.mean = v; draw(); });
    const panels = html("div", { class: "two" }, root);
    const left = html("div", {}, panels);
    const right = html("div", {}, panels);
    legend(root, families.map((f, k) => [`s${k + 1}`, f]));
    const info = html("div", { class: "info" }, root);
    const out = html("div", { class: "readout" }, root);

    function draw() {
      const cases = families.map((f) => data.matched[state.mean][f]);
      const top = Math.min(Math.max(...cases.map((c) => Math.max(...c.pdf))) * 1.1, 3);
      left.innerHTML = "";
      right.innerHTML = "";
      const a = chart(left, { width: 460, label: "Densities", x: [data.x[0], data.x[data.x.length - 1]], y: [0, top], xTitle: "x", yTitle: "density" });
      const b = chart(right, { width: 460, label: "Cumulative probabilities", x: [data.x[0], data.x[data.x.length - 1]], y: [0, 1.05], yTicks: [0, 0.25, 0.5, 0.75, 1], xTitle: "x", yTitle: "cumulative probability" });
      cases.forEach((c, k) => {
        line(a, data.x, c.pdf.map((v) => Math.min(v, top)), `s${k + 1}`);
        line(b, data.x, c.cdf, `s${k + 1}`);
      });
      const show = (k) => {
        info.innerHTML = k === null ? "" : `x = ${short(data.x[k])} · ` + families.map((f, i) => `<b>${f.replace("Distribution", "")}</b> pdf ${short(cases[i].pdf[k])}, cdf ${short(cases[i].cdf[k])}`).join(" · ");
      };
      crosshair(a, data.x, show);
      crosshair(b, data.x, show);
      readout(out, cases.map((c) => [c.call, `mean ${c.moments[0]}, variance ${c.moments[1]}`]));
      info.innerHTML = "";
    }
    draw();
  }

  /** sampling: the histogram and the KDE of one sample, with or without weights. */
  function samplingCompare(container, data, preset) {
    const state = { n: String(data.sizes[1]), weights: "none" };
    Object.assign(state, preset || {});
    const { root, controls } = frameFor(container);
    choice(controls, "samples", data.sizes.map((n) => [String(n), String(n)]), state.n, (v) => { state.n = v; draw(); });
    choice(controls, "weights", [["none", "none"], ["weighted", "1 below 2, 0.25 above"]], state.weights, (v) => { state.weights = v; draw(); });
    const place = html("div", { class: "figure-plot" }, root);
    legend(root, [["s1", "histogram"], ["s2", "KDE"], ["ref", "density the samples come from"], ["rug-swatch", "samples"]]);
    const info = html("div", { class: "info" }, root);
    const out = html("div", { class: "readout" }, root);

    function draw() {
      const c = data.cases[state.n];
      const prefix = state.weights === "none" ? "" : "weighted ";
      const histogram = c.estimates[prefix + "histogram"];
      const kde = c.estimates[prefix + "kde"];
      const top = Math.max(...histogram.pdf, ...kde.pdf, ...data.truth) * 1.1;
      place.innerHTML = "";
      const ch = chart(place, { width: 720, height: 300, label: "Histogram and KDE", x: [data.x[0], data.x[data.x.length - 1]], y: [-top * 0.08, top], xTitle: "x", yTitle: "density", yTicks: ticks(0, top, 4) });
      c.samples.forEach((v, k) => {
        const opacity = prefix ? 0.25 + 0.75 * c.weights[k] : 0.8;
        svg("line", { class: "rug", x1: ch.x(v), x2: ch.x(v), y1: ch.y(-top * 0.07), y2: ch.y(-top * 0.01), style: `opacity: ${opacity}` }, ch.svg);
      });
      line(ch, data.x, data.truth, "ref");
      line(ch, data.x, histogram.pdf, "s1");
      line(ch, data.x, kde.pdf, "s2");
      crosshair(ch, data.x, (k) => {
        info.innerHTML = k === null ? "" : `x = ${short(data.x[k])} · <b>histogram</b> ${short(histogram.pdf[k])} · <b>KDE</b> ${short(kde.pdf[k])} · <b>true</b> ${short(data.truth[k])}`;
      });
      readout(out, [
        `samples  # ${state.n} values: 60 % around 0, 40 % around 4`,
        ...(prefix ? ["weights = np.where(samples < 2.0, 1.0, 0.25)"] : []),
        [histogram.call, `mean ${histogram.mean}, variance ${histogram.variance}`],
        [kde.call, `mean ${kde.mean}, variance ${kde.variance}`],
      ]);
      info.innerHTML = "";
    }
    draw();
  }

  /** localiting: the four localities around the same reference value. */
  function localitingCompare(container, data, preset) {
    const names = Object.keys(data.localities);
    const state = { reference: data.references[1] };
    Object.assign(state, preset || {});
    const { root, controls } = frameFor(container);
    choice(controls, "reference value", data.references.map((r) => [r, r]), state.reference, (v) => { state.reference = v; draw(); });
    const place = html("div", { class: "figure-plot" }, root);
    legend(root, names.map((name, k) => [`s${k + 1}`, `${name}: ${data.localities[name].meaning}`]));
    const info = html("div", { class: "info" }, root);
    const out = html("div", { class: "readout" }, root);

    function draw() {
      place.innerHTML = "";
      const ch = chart(place, { width: 720, height: 300, label: "Localities compared", x: [data.x[0], data.x[data.x.length - 1]], y: [0, 1.08], yTicks: [0, 0.25, 0.5, 0.75, 1], xTitle: "value of the feature", yTitle: "weight (1 = the largest)" });
      svg("line", { class: "marker", x1: ch.x(+state.reference), x2: ch.x(+state.reference), y1: ch.y(0), y2: ch.y(1.08) }, ch.svg);
      const curves = names.map((name) => data.localities[name].references[state.reference].curve);
      curves.forEach((curve, k) => line(ch, data.x, curve, `s${k + 1}`));
      crosshair(ch, data.x, (k) => {
        info.innerHTML = k === null ? "" : `value ${short(data.x[k])} · ` + names.map((name, i) => `<b>${name}</b> ${short(curves[i][k])}`).join(" · ");
      });
      readout(out, [
        ...names.map((name) => `${name} = ${data.localities[name].call}`),
        "",
        ...names.map((name) => [`${name}.localities(np.array([${state.reference}]), values).max()`, data.localities[name].references[state.reference].max]),
      ]);
      info.innerHTML = "";
    }
    draw();
  }

  /** marginalizing: the three smoothness values for one reference and limits policy. */
  function marginalizingCompare(container, data, preset) {
    const state = { limits: data.limits[0], reference: data.references[0] };
    Object.assign(state, preset || {});
    const { root, controls } = frameFor(container);
    choice(controls, "reference value", data.references.map((r) => [r, r]), state.reference, (v) => { state.reference = v; draw(); });
    choice(controls, "limits", data.limits.map((l) => [l, `"${l}"`]), state.limits, (v) => { state.limits = v; draw(); });
    const place = html("div", { class: "figure-plot" }, root);
    legend(root, [...data.smoothness.map((sm, k) => [`s${k + 1}`, `smoothness ${sm}`]), ["band-swatch", "bins"], ["marker-swatch", "reference value"]]);
    const info = html("div", { class: "info" }, root);
    const out = html("div", { class: "readout" }, root);

    function draw() {
      const curves = data.smoothness.map((sm) => data.cases[`${sm}|${state.limits}|${state.reference}`]);
      place.innerHTML = "";
      const ch = chart(place, { width: 720, height: 280, label: "Smoothness compared", x: [data.x[0], data.x[data.x.length - 1]], y: [0, 1.1], yTicks: [0, 0.25, 0.5, 0.75, 1], xTitle: "value of the feature", yTitle: "weight" });
      data.edges.slice(0, -1).forEach((e, k) => {
        if (!(k % 2)) svg("rect", { class: "bin-band", x: ch.x(e), y: ch.y(1.1), width: ch.x(data.edges[k + 1]) - ch.x(e), height: ch.y(0) - ch.y(1.1) }, ch.svg);
      });
      svg("line", { class: "marker", x1: ch.x(+state.reference), x2: ch.x(+state.reference), y1: ch.y(0), y2: ch.y(1.1) }, ch.svg);
      curves.forEach((curve, k) => line(ch, data.x, curve, `s${k + 1}`));
      crosshair(ch, data.x, (k) => {
        info.innerHTML = k === null ? "" : `value ${short(data.x[k])} · ` + data.smoothness.map((sm, i) => `<b>smoothness ${sm}</b> ${short(curves[i][k])}`).join(" · ");
      });
      readout(out, [
        `limits = BinLimits([np.array([${data.edges.map((e) => e.toFixed(1)).join(", ")}])])`,
        `MarginalLocality(limits, smoothness=s, limits="${state.limits}").localities(np.array([${state.reference}]), values)  # s: ${data.smoothness.join(", ")}`,
      ]);
      info.innerHTML = "";
    }
    draw();
  }

  /* ---------- utilizing: imaging ---------- */

  /** What trim_white_borders keeps of one figure, for the chosen tolerance. */
  function imagingTolerance(container, data, preset) {
    const state = { tolerance: data.tolerances[0] };
    Object.assign(state, preset || {});
    const { root, controls } = frameFor(container);
    choice(controls, "tolerance", data.tolerances.map((t) => [t, t]), state.tolerance, (v) => { state.tolerance = v; draw(); });
    const panels = html("div", { class: "two images" }, root);
    const before = html("figure", {}, panels);
    const after = html("figure", {}, panels);
    const out = html("div", { class: "readout" }, root);
    before.innerHTML = `<img src="${data.original}" alt="The figure before trimming"><figcaption>before: ${data.size}</figcaption>`;

    function draw() {
      const c = data.cases[state.tolerance];
      after.innerHTML = `<img src="${c.image}" alt="The figure after trimming"><figcaption>after: ${c.size}</figcaption>`;
      readout(out, [["trim_white_borders(image, tolerance=" + state.tolerance + ").size", c.size]]);
    }
    draw();
  }

  /* ---------- coring ---------- */

  /** A filled band between lower and upper. */
  function area(c, xs, lower, upper, cls) {
    const top = xs.map((v, k) => `${k ? "L" : "M"}${c.x(v).toFixed(1)},${c.y(upper[k]).toFixed(1)}`).join("");
    const bottom = xs.map((_, k) => xs.length - 1 - k).map((k) => `L${c.x(xs[k]).toFixed(1)},${c.y(lower[k]).toFixed(1)}`).join("");
    return svg("path", { class: "band-area " + cls, d: top + bottom + "Z" }, c.svg);
  }

  /**
   * The toy model on the four synthetic datasets of the paper. mode "compare": PDP, m-PDP and
   * l-PDP; "summary": the l-PDP with one standard deviation and its reliability; "bandwidth":
   * the l-PDP for three bandwidth factors. The "summary" view also draws the figure of
   * fgx.explaining.summarizing, whose data holds only the l-PDP cases.
   */
  function coring(container, data, preset, mode) {
    const NAMES = { uniform: "uniform x2", non_uniform_x2: "non-uniform x2", non_uniform_x1: "non-uniform x1", correlation: "correlated x1 and x2" };
    const state = { scenario: "correlation", factor: "1.0" };
    Object.assign(state, preset || {});
    const { root, controls } = frameFor(container);
    choice(controls, "data", data.scenarios.map((s) => [s, NAMES[s] || s]), state.scenario, (v) => { state.scenario = v; draw(); });
    if (mode !== "bandwidth") choice(controls, "bandwidth factor", data.factors.map((f) => [f, f]), state.factor, (v) => { state.factor = v; draw(); });
    const place = html("div", { class: "figure-plot" }, root);
    const below = html("div", { class: "figure-plot" }, root);
    const keys = {
      compare: [["s1", "PDP"], ["s2", "m-PDP"], ["s3", "l-PDP"], ["dot-swatch", "data: x1 and the model's prediction"]],
      summary: [["s3", "l-PDP"], ["band-swatch", "l-PDP ± one standard deviation"], ["dot-swatch", "data"]],
      bandwidth: [...data.factors.map((f, k) => [`s${k + 1}`, `l-PDP, bandwidth factor ${f}`]), ["ref", "PDP"]],
    };
    legend(root, keys[mode]);
    const info = html("div", { class: "info" }, root);
    const out = html("div", { class: "readout" }, root);

    function draw() {
      const c = data.cases[state.scenario];
      const l = c.lpdp[state.factor];
      const series = {
        compare: [[c.pdp, "s1"], [c.mpdp, "s2"], [l.y, "s3"]],
        summary: [[l.y, "s3"]],
        bandwidth: [...data.factors.map((f, k) => [c.lpdp[f].y, `s${k + 1}`]), [c.pdp, "ref"]],
      }[mode];
      const values = [...c.points.y, ...series.flatMap(([ys]) => ys), ...(mode === "summary" ? [...l.lower, ...l.upper] : [])];
      const lo = Math.min(...values);
      const hi = Math.max(...values);
      const pad = (hi - lo) * 0.06;
      place.innerHTML = "";
      below.innerHTML = "";
      const ch = chart(place, { width: 720, height: 320, label: "Explanations of x1", x: [c.x[0], c.x[c.x.length - 1]], y: [lo - pad, hi + pad], xTitle: "x1", yTitle: "prediction" });
      if (mode !== "bandwidth") c.points.x.forEach((v, k) => svg("circle", { class: "data-dot muted", cx: ch.x(v), cy: ch.y(c.points.y[k]), r: 2.6 }, ch.svg));
      if (mode === "summary") area(ch, c.x, l.lower, l.upper, "s3-fill");
      series.forEach(([ys, cls]) => line(ch, c.x, ys, cls));
      if (mode === "summary") {
        const r = chart(below, { width: 720, height: 150, label: "Reliability", x: [c.x[0], c.x[c.x.length - 1]], y: [0, 1.05], yTicks: [0, 0.5, 1], xTitle: "x1", yTitle: "reliability", margin: { bottom: 40 } });
        line(r, c.x, l.reliability, "s3");
      }
      crosshair(ch, c.x, (k) => {
        if (k === null) { info.innerHTML = ""; return; }
        const parts = { compare: [["PDP", c.pdp], ["m-PDP", c.mpdp], ["l-PDP", l.y]], summary: [["l-PDP", l.y], ["lower", l.lower], ["upper", l.upper], ["reliability", l.reliability]], bandwidth: data.factors.map((f) => [`factor ${f}`, c.lpdp[f].y]) }[mode];
        info.innerHTML = `x1 = ${short(c.x[k])} · ` + parts.map(([name, ys]) => `<b>${name}</b> ${short(ys[k])}`).join(" · ");
      });
      const factor = mode === "bandwidth" ? "f" : state.factor;
      readout(out, [
        `data = SyntheticRegressionDatasetAsset("${state.scenario}", rng=0).feature_dataframe()`,
        "base = RegressionBaseConfiguration(toy_regression_model, data)",
        'x1 = NumericalFeatureConfiguration.from_default(data, "x1", n_points=60)',
        `localities = default_localities(data, [x1], bandwidth_factor=${factor})`,
        "context = ExplanationContext(ExplanationConfiguration(base, [x1], localities))",
        mode === "compare" ? 'ExplanationSummary1D(context.generate(locality)).pdp_curve()  # locality: "uniform", "marginal", "kernel"' :
          mode === "summary" ? 'summary = ExplanationSummary1D(context.generate("kernel")); summary.band("std", k=1.0); summary.reliability()' :
          `ExplanationSummary1D(context.generate("kernel")).pdp_curve()  # f: ${data.factors.join(", ")}`,
      ]);
      info.innerHTML = "";
    }
    draw();
  }

  /* ---------- datasetting ---------- */

  /** The bundled datasets: pick one and a column, see its distribution. */
  function datasettingCatalog(container, all, preset) {
    const data = all.catalog;
    const names = Object.keys(data);
    const state = { dataset: names[0], column: null };
    Object.assign(state, preset || {});
    const { root, controls } = frameFor(container);
    choice(controls, "dataset", names.map((n) => [n, n]), state.dataset, (v) => { state.dataset = v; state.column = null; fillColumns(); draw(); });
    const columns = html("span", {}, controls);
    const place = html("div", { class: "figure-plot" }, root);
    const info = html("div", { class: "info" }, root);
    const out = html("div", { class: "readout" }, root);
    const credit = html("p", { class: "credit" }, root);

    function fillColumns() {
      const d = data[state.dataset];
      const names = Object.keys(d.columns);
      state.column = state.column && d.columns[state.column] ? state.column : names[0];
      columns.innerHTML = "";
      choice(columns, "column", names.map((n) => [n, n === d.target ? `${n} (target)` : n]), state.column, (v) => { state.column = v; draw(); });
    }

    function draw() {
      const d = data[state.dataset];
      const col = d.columns[state.column];
      const top = Math.max(...col.counts) * 1.12;
      place.innerHTML = "";
      if (col.kind === "numeric") {
        const e = col.edges;
        const c = chart(place, { width: 720, height: 280, label: "Distribution of the column", x: [e[0], e[e.length - 1]], y: [0, top], xTitle: state.column, yTitle: "rows" });
        col.counts.forEach((n, k) => svg("rect", { class: "bar s1-fill", x: c.x(e[k]) + 0.5, y: c.y(n), width: Math.max(1, c.x(e[k + 1]) - c.x(e[k]) - 1), height: c.y(0) - c.y(n) }, c.svg));
      } else {
        const n = col.labels.length;
        const c = chart(place, { width: 720, height: 280, label: "Counts of the column", x: [-0.6, n - 0.4], y: [0, top], xTicks: col.labels.map((_, k) => k), xFormat: (k) => col.labels[k], xTitle: state.column, yTitle: "rows" });
        col.counts.forEach((v, k) => svg("rect", { class: "bar s1-fill", x: c.x(k) - 0.3 * (c.x(1) - c.x(0)), y: c.y(v), width: 0.6 * (c.x(1) - c.x(0)), height: c.y(0) - c.y(v), rx: 2 }, c.svg));
      }
      info.innerHTML = `<b>${state.dataset}</b>: ${d.problem}, ${d.rows} rows, target <code>${d.target}</code> · ${d.license}`;
      credit.textContent = d.credit;
      readout(out, [`asset = load_dataset("${state.dataset}")`, `asset.full_dataframe()["${state.column}"]`]);
    }
    fillColumns();
    draw();
  }

  /** The four point clouds of the paper's synthetic data. */
  function datasettingScenarios(container, all, preset) {
    const data = all.scenarios;
    const NAMES = { uniform: "uniform", non_uniform_x2: "non-uniform x2", non_uniform_x1: "non-uniform x1", correlation: "correlation" };
    const state = { scenario: "correlation" };
    Object.assign(state, preset || {});
    const { root, controls } = frameFor(container);
    choice(controls, "scenario", Object.keys(data).map((k) => [k, NAMES[k] || k]), state.scenario, (v) => { state.scenario = v; draw(); });
    const place = html("div", { class: "figure-plot narrow" }, root);
    const out = html("div", { class: "readout" }, root);

    function draw() {
      const d = data[state.scenario];
      const lo = Math.min(...d.x1, ...d.x2);
      const hi = Math.max(...d.x1, ...d.x2);
      place.innerHTML = "";
      const c = chart(place, { width: 460, height: 420, label: "x1 against x2", x: [lo, hi], y: [lo, hi], xTitle: "x1", yTitle: "x2" });
      d.x1.forEach((v, k) => svg("circle", { class: "data-dot", cx: c.x(v), cy: c.y(d.x2[k]), r: 2.6 }, c.svg));
      readout(out, [`data = sample_scenario("${state.scenario}", rng=0)  # ${d.x1.length} rows of x1 and x2`]);
    }
    draw();
  }

  /* ---------- _validating ---------- */

  /** Held-out rows: the model against the explanation, and the error of every locality. */
  function validatingCompare(container, data, preset) {
    const NAMES = { uniform: "uniform", non_uniform_x2: "non-uniform x2", non_uniform_x1: "non-uniform x1", correlation: "correlated x1 and x2" };
    const localities = Object.keys(data.cases[data.scenarios[0]]);
    const state = { scenario: "correlation", locality: "kernel, width x 1.0" };
    Object.assign(state, preset || {});
    const { root, controls } = frameFor(container);
    choice(controls, "data", data.scenarios.map((s) => [s, NAMES[s] || s]), state.scenario, (v) => { state.scenario = v; draw(); });
    const pick = choice(controls, "locality", localities.map((l) => [l, l]), state.locality, (v) => { state.locality = v; draw(); });
    const panels = html("div", { class: "two" }, root);
    const left = html("div", {}, panels);
    const right = html("div", {}, panels);
    legend(root, [["dot-swatch", "one held-out row"], ["marker-swatch", "explanation = model"]]);
    const out = html("div", { class: "readout" }, root);

    function draw() {
      const cases = data.cases[state.scenario];
      const c = cases[state.locality];
      const all = Object.values(cases).flatMap((k) => k.model);
      const lo = Math.min(...all);
      const hi = Math.max(...all);
      left.innerHTML = "";
      right.innerHTML = "";
      const a = chart(left, { width: 460, height: 340, label: "Model against explanation", x: [lo, hi], y: [lo, hi], xTitle: "the model's prediction", yTitle: "explained from the other rows" });
      svg("line", { class: "marker", x1: a.x(lo), y1: a.y(lo), x2: a.x(hi), y2: a.y(hi) }, a.svg);
      c.model.forEach((v, k) => svg("circle", { class: "data-dot", cx: a.x(v), cy: a.y(c.explained[k]), r: 3.2 }, a.svg));
      // The error of every locality: one bar each, the chosen one strong; click a bar to choose it.
      const top = Math.max(...localities.map((l) => cases[l].mae)) * 1.18;
      const W = 460;
      const row = 48;
      const plot = svg("svg", { viewBox: `0 0 ${W} 340`, role: "img", "aria-label": "Mean absolute error of each locality" }, right);
      svg("text", { class: "axis-title", x: 16, y: 26 }, plot).textContent = "mean absolute error (shorter is better)";
      localities.forEach((l, k) => {
        const y = 48 + k * (row + 8);
        const g = svg("g", { class: "bar-row", style: "cursor: pointer" }, plot);
        svg("rect", { x: 0, y: y - 4, width: W, height: row, fill: "transparent" }, g);
        svg("text", { class: "value-label", x: 16, y: y + 10 }, g).textContent = l;
        svg("rect", { class: "bar s1-fill", x: 16, y: y + 17, width: Math.max(2, ((W - 110) * cases[l].mae) / top), height: 14, rx: 3, style: l === state.locality ? "" : "opacity: 0.35" }, g);
        svg("text", { class: "value-label", x: 24 + Math.max(2, ((W - 110) * cases[l].mae) / top), y: y + 29 }, g).textContent = short(cases[l].mae);
        g.addEventListener("click", () => { state.locality = l; pick.value = l; draw(); });
      });
      readout(out, [
        `suite = ValidationSuite.from_product([base], localities, [[x1]], ks=[${data.folds}], statistics=["mean"], rng=0)`,
        `reports = ValidationRunner().run(suite)  # ${data.rows} rows, ${data.folds} folds`,
        ["report.mae()", String(c.mae)],
        ["report.r2()", String(c.r2)],
      ]);
    }
    draw();
  }

  /* ---------- explaining ---------- */

  /** The techniques of one grid row as Python: "PDP" is ["PDP"], "ICE + PDP" is [["ICE", "PDP"]]. */
  function techniqueRow(t) {
    const names = t.split(" + ").map((name) => `"${name}"`);
    return names.length === 1 ? `[${names[0]}]` : `[[${names.join(", ")}]]`;
  }

  /** Figures drawn by ExplanationGridPlot. "one": a technique row; "compare": two side by side. */
  function explaining(container, data, preset, mode) {
    const NAMES = { uniform: "independent features", correlation: "correlated features" };
    const state = { scenario: "correlation", technique: "ICE + PDP", other: "l-ICE + l-PDP" };
    Object.assign(state, preset || {});
    if (!data.techniques.includes(state.technique)) state.technique = data.techniques[0];
    if (!data.techniques.includes(state.other)) state.other = data.techniques[data.techniques.length > 1 ? 1 : 0];
    const { root, controls } = frameFor(container);
    const options = data.techniques.map((t) => [t, t]);
    choice(controls, "data", data.scenarios.map((s) => [s, NAMES[s] || s]), state.scenario, (v) => { state.scenario = v; draw(); });
    choice(controls, "technique", options, state.technique, (v) => { state.technique = v; draw(); });
    if (mode === "compare") choice(controls, "against", options, state.other, (v) => { state.other = v; draw(); });
    const place = html("div", { class: mode === "compare" ? "two images smooth" : "images smooth" }, root);
    const out = html("div", { class: "readout" }, root);

    function draw() {
      const shown = mode === "compare" ? [state.technique, state.other] : [state.technique];
      place.innerHTML = shown.map((t) => `<figure><img src="${data.images[state.scenario][t]}" alt="${t} of x1"><figcaption>${t}</figcaption></figure>`).join("");
      readout(out, [
        `data = sample_scenario("${state.scenario}", n=300, rng=0)`,
        'x1 = NumericalFeatureConfiguration.from_default(data, "x1")',
        "context = ExplanationContext(ExplanationConfiguration(base, [x1]))",
        ...shown.map((t) => `ExplanationGridPlot(context, ${techniqueRow(t)}, width=5.0)`),
      ]);
    }
    draw();
  }

  /* ---------- _applying ---------- */

  /** Real runs of run_application: the figure, the score, the notes and the script. */
  function applyingRun(container, data, preset) {
    const state = { dataset: data.datasets[0], model: data.models[0] };
    Object.assign(state, preset || {});
    const { root, controls } = frameFor(container);
    choice(controls, "dataset", data.datasets.map((d) => [d, d]), state.dataset, (v) => { state.dataset = v; draw(); });
    choice(controls, "model", data.models.map((m) => [m, m]), state.model, (v) => { state.model = v; draw(); });
    const place = html("div", { class: "images smooth" }, root);
    const info = html("div", { class: "info" }, root);
    const code = html("div", {}, root);

    function draw() {
      const c = data.cases[state.dataset][state.model];
      place.innerHTML = `<figure><img src="${c.image}" alt="The figure of the run"><figcaption>result.image</figcaption></figure>`;
      info.innerHTML = `<b>${c.score}</b> on the test rows · ${c.rows}` + c.notes.map((n) => `<br>${FGX.ui.escape(n)}`).join("");
      code.innerHTML = `<details class="script"><summary>result.python_code: the script that repeats this run</summary>${FGX.ui.code(c.code, { title: "python" })}</details>`;
    }
    draw();
  }

  /* ---------- the views of each package ---------- */

  const DATAHOLDING = "src/mathing/dataholding";
  view(DATAHOLDING, "grid", (c, d, s) => gridOne(c, d.grid, s));
  view(DATAHOLDING, "hyperplane", (c, d, s) => hyperPlaneOne(c, d.hyperplane, s));
  view("src/mathing/distributing/parametrizing", "one", parametrizingOne);
  view("src/mathing/distributing/parametrizing", "compare", parametrizingCompare);
  view("src/mathing/distributing/sampling", "one", samplingOne);
  view("src/mathing/distributing/sampling", "compare", samplingCompare);
  view("src/mathing/localiting", "one", localitingOne);
  view("src/mathing/localiting", "compare", localitingCompare);
  for (const mode of ["one", "cyclic", "compare"]) {
    view("src/mathing/localiting/kerneling", mode, (c, d, s) => kerneling(c, d, s, mode));
  }
  view("src/mathing/localiting/marginalizing", "one", marginalizingOne);
  view("src/mathing/localiting/marginalizing", "compare", marginalizingCompare);
  view("src/mathing/randoming", "pairs", randomingPairs);
  view("src/utilizing/imaging", "tolerance", imagingTolerance);
  for (const mode of ["compare", "summary", "bandwidth"]) view("src/coring", mode, (c, d, s) => coring(c, d, s, mode));
  view("src/explaining/summarizing", "summary", (c, d, s) => coring(c, d, s, "summary"));
  view("src/_validating", "compare", validatingCompare);
  for (const mode of ["one", "compare"]) view("src/explaining", mode, (c, d, s) => explaining(c, d, s, mode));
  view("src/_applying", "run", applyingRun);
  view("src/datasetting", "catalog", datasettingCatalog);
  view("src/datasetting", "scenarios", datasettingScenarios);
})();
