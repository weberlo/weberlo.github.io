import { formula, onMathReady, svgFormula } from "./figure-math.js";

(() => {
  const root = document.getElementById("projection-and-spline");
  if (!root) return;
  const get = (q) => root.querySelector(q);
  const plane = get(".state"),
    plot = get(".spline"),
    network = get(".network"),
    wires = get(".paths"),
    range = get("#projection-range"),
    number = get("#projection-value");
  // All three ReLUs use the same projection s = ax + bv. Only c and d vary by neuron.
  const model = {
    x: 1.25,
    v: -0.75,
    a: 1,
    b: 1,
    d: [1, 0, -1],
    c: [2, -3, 1],
    bias: 0,
    active: 0,
    field: "d0",
  };
  const viewButtons = [...root.querySelectorAll("[data-view]")];
  const valueButtons = [...root.querySelectorAll("[data-neuron]")];
  const defaultRanges = { activations: [0, 6], weighted: [-10, 10], output: [-3, 3] };
  let view = "output";
  let preview = null;
  const keys = ["x", "v", "a0", "b0", "d0", "c0", "a1", "b1", "d1", "c1", "a2", "b2", "d2", "c2", "bias"];
  const sub = ["₁", "₂", "₃"],
    units = [0, 1, 2],
    abs = Math.abs,
    limit = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
  // Round values such as 1.575 consistently even after floating-point arithmetic.
  const rounded = (v) => (Math.sign(v) * Math.round(Math.abs(v) * 100 + 1e-9)) / 100;
  const fmt = (v) => rounded(v).toFixed(2).replace("-", "−");
  const concise = (v) => String(rounded(v)).replace("-", "−");
  // Keep plain labels for assistive text and convert their indices for TeX.
  const notation = (text) => text
    .replace("x̂", "\\hat{x}")
    .replace("b_out", "b_{\\mathrm{out}}")
    .replaceAll("α", "\\alpha")
    .replaceAll("β", "\\beta")
    .replace(/[₁₂₃₅]/g, digit => "_" + (digit.charCodeAt(0) - 0x2080));
  const math = (node, text) => formula(node, notation(text), text);
  const sym = (k) => {
    if (k === "bias") return "b_out";
    if (k.length !== 2) return k;
    const letter = { a: "α", b: "β" }[k[0]] ?? k[0];
    return letter + sub[+k[1]];
  };
  function meta(k) {
    if (k === "bias") return ["Output bias", -4, 4, 0.05];
    if (k.length === 1) return [k === "x" ? "Position" : "Velocity", -2, 2, 0.01];
    if (k[0] === "d") return ["Hidden bias", -3, 3, 0.05];
    if (k[0] === "c") return ["Output weight", -5, 5, 0.05];
    return ["Input weight", -2, 2, 0.05];
  }
  // The diagram uses zero-based keys (a0, b0, d0, c0) and one-based labels.
  const isInputWeight = (k) => k.length === 2 && (k[0] === "a" || k[0] === "b");
  const linked = (k) => isInputWeight(k) && isInputWeight(model.field) && model.field[0] === k[0];
  function read(k) {
    if (isInputWeight(k)) return model[k[0]];
    return k.length === 2 ? model[k[0]][+k[1]] : model[k];
  }
  function compute() {
    const { a, b, x, v, c, d, bias } = model;
    const i = preview ?? model.active;
    const s = a * x + b * v;
    const knots = d.map((value) => -value);
    const relu = (t, j) => Math.max(0, t + d[j]);
    const h = units.map((j) => relu(s, j));
    const contributions = h.map((value, j) => value * c[j]);
    const f = (t) => units.reduce((sum, j) => sum + c[j] * relu(t, j), bias);
    return { i, a, b, n2: a * a + b * b, s, h, contributions, knots, relu, f, y: f(s) };
  }
  const el = (host, tag, attrs = {}, str) => {
    const e = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
    if (str !== undefined) e.textContent = str;
    host.appendChild(e);
    return e;
  };
  const line = (host, x1, y1, x2, y2, stroke, width = 1, extra = {}) =>
    el(host, "line", { x1, y1, x2, y2, stroke, "stroke-width": width, ...extra });
  const path = (host, d, stroke, width = 1, extra = {}) =>
    el(host, "path", {
      d,
      stroke,
      "stroke-width": width,
      fill: "none",
      "stroke-linecap": "round",
      "stroke-linejoin": "round",
      ...extra,
    });
  const dot = (host, cx, cy, r, fill, stroke = "none", width = 0) =>
    el(host, "circle", { cx, cy, r, fill, stroke, "stroke-width": width });
  // The plot is redrawn when the point moves. Keep a single SVG per axis label.
  const axisLabels = new Map();
  function label(host, x, y, str, anchor = "middle", fill = "var(--sub)", cls = "") {
    if (cls === "coord" || cls === "annot") {
      const key = (host === plane ? "input:" : "output:") + str;
      if (!axisLabels.has(key)) axisLabels.set(key, el(host, "g", { class: cls, color: fill }));
      const group = axisLabels.get(key);
      group.setAttribute("transform", "translate(" + x + " " + y + ")");
      svgFormula(group, str);
      host.appendChild(group);
      return group;
    }
    return el(
      host,
      "text",
      { x, y, "text-anchor": anchor, "dominant-baseline": "middle", fill, class: cls },
      str,
    );
  }
  const ink = "var(--ink)",
    grid = "var(--grid)",
    axis = "var(--axis)",
    paper = "var(--paper)",
    proj = "var(--s)",
    out = "var(--g)",
    pt = "var(--pt)",
    active = "var(--active)";
  const neuronColor = (j) => `var(--neuron-${j + 1})`;
  const dashed = { "stroke-dasharray": "4 4" };
  const clean = (svg, w, h) => {
    svg.replaceChildren();
    svg.setAttribute("viewBox", [0, 0, w, h].join(" "));
  };
  function term(a, b) {
    let t = "";
    for (const [c, v] of [
      [a, "x"],
      [b, "v"],
    ]) {
      if (!c) continue;
      t += t ? (c < 0 ? " − " : " + ") : c < 0 ? "−" : "";
      t += (abs(c) === 1 ? "" : concise(abs(c))) + v;
    }
    return t || "0";
  }
  function feet(w, h) {
    const r = Math.min(w - 56, h - 46) / (1 + Math.SQRT2);
    return { r, cx: w / 2 + 3, cy: h / 2 - 2, u: r / 2 };
  }
  function drawPlane(t, w, h) {
    clean(plane, w, h);
    const { r, cx, cy, u } = feet(w, h),
      X = (x) => cx + x * u,
      Y = (v) => cy - v * u;
    const { a, b, n2, s, i } = t;
    const x = X(model.x),
      y = Y(model.v);
    plane.setAttribute(
      "aria-label",
      "Initial state " + fmt(model.x) + ", " + fmt(model.v) + ". Projection s = " + fmt(s) + ".",
    );
    for (let k = -2; k <= 2; k++) {
      line(plane, X(k), Y(-2), X(k), Y(2), k ? grid : axis);
      line(plane, X(-2), Y(k), X(2), Y(k), k ? grid : axis);
      label(plane, X(k), Y(-2) + 14, concise(k));
      label(plane, X(-2) - 10, Y(k), concise(k), "end");
    }
    label(plane, X(2) + 12, cy, "x", "middle", ink, "coord");
    label(plane, cx, Y(2) - 10, "v", "middle", ink, "coord");
    const marks = [[x, y, 10]],
      segments = [
        [cx, cy - r, cx, cy + r],
        [cx - r, cy, cx + r, cy],
      ];
    function markText(px, py, str, color, isPoint) {
      const hw = isPoint ? 17 : 8,
        hh = 8;
      for (const [dx, dy] of [
        [0, -21],
        [0, 21],
        [hw + 12, 0],
        [-hw - 12, 0],
        [-hw - 4, 17],
        [hw + 4, -17],
        [hw + 4, 17],
        [-hw - 4, -17],
        [0, -30],
        [0, 30],
      ]) {
        const tx = px + dx,
          ty = py + dy;
        if (abs(tx - cx) + hw > r - 2 || abs(ty - cy) + hh > r - 2) continue;
        if (marks.some(([xx, yy, rr]) => abs(xx - tx) < hw + rr && abs(yy - ty) < hh + rr)) continue;
        if (
          segments.some(([x1, y1, x2, y2]) => {
            const vx = x2 - x1,
              vy = y2 - y1;
            if (
              tx + hw < Math.min(x1, x2) ||
              tx - hw > Math.max(x1, x2) ||
              ty + hh < Math.min(y1, y2) ||
              ty - hh > Math.max(y1, y2)
            )
              return false;
            return abs(vx * (ty - y1) - vy * (tx - x1)) < hw * abs(vy) + hh * abs(vx);
          })
        )
          continue;
        label(plane, tx, ty, str, "middle", color, isPoint ? "annot" : "coord");
        marks.push([tx, ty, hw]);
        break;
      }
    }
    if (n2 > 0) {
      const dx = a / Math.sqrt(n2),
        dy = -b / Math.sqrt(n2);
      const r0 = Math.max(r / Math.max(abs(dx), abs(dy)), (abs(s) * u) / Math.sqrt(n2) + 10);
      // The foot is s times the weight vector divided by its squared length.
      const fx = X((a * s) / n2),
        fy = Y((b * s) / n2),
        ex = cx + r0 * dx,
        ey = cy + r0 * dy;
      marks.push([fx, fy, 6]);
      segments.push([cx - r0 * dx, cy - r0 * dy, ex, ey], [x, y, fx, fy]);
      const clip = el(el(plane, "defs"), "clipPath", { id: "projection-plane-clip" });
      el(clip, "rect", { x: cx - r, y: cy - r, width: r * 2, height: r * 2 });
      const boundaries = el(plane, "g", { "clip-path": "url(#projection-plane-clip)" });
      const offset = t.knots[i];
      const px = X((a * offset) / n2),
        py = Y((b * offset) / n2),
        sx = -4 * r * dy,
        sy = 4 * r * dx;
      segments.push([px - sx, py - sy, px + sx, py + sy]);
      line(boundaries, px - sx, py - sy, px + sx, py + sy, active, 1.3, {
        "stroke-dasharray": "3 4",
        opacity: 0.65,
      });
      line(plane, cx - r0 * dx, cy - r0 * dy, ex, ey, proj, 2);

      const headX = ex - 9 * dx,
        headY = ey - 9 * dy;
      path(
        plane,
        `M${headX + 4 * dy} ${headY - 4 * dx} L${ex} ${ey} L${headX - 4 * dy} ${headY + 4 * dx}`,
        proj,
        2,
      );
      line(plane, x, y, fx, fy, "var(--sub)", 1.45, dashed);
      const d = Math.hypot(x - fx, y - fy);
      if (d > 23) {
        const side = (fx - cx) * dx + (fy - cy) * dy > 0 ? -1 : 1;
        const xx = side * 10 * dx,
          yy = side * 10 * dy,
          Xp = (10 * (x - fx)) / d,
          Yp = (10 * (y - fy)) / d;
        path(plane, "M" + (fx + xx) + " " + (fy + yy) + "l" + Xp + " " + Yp + "l" + -xx + " " + -yy, axis, 1.2);
      }
      if (abs(px - cx) <= r && abs(py - cy) <= r) markUnit(plane, i, px, py, 4.3, true);
      const diamond = el(plane, "g", { transform: "translate(" + fx + " " + fy + ") rotate(45)" });
      el(diamond, "rect", {
        x: -5,
        y: -5,
        width: 10,
        height: 10,
        rx: 1.2,
        fill: proj,
        stroke: paper,
        "stroke-width": 1.6,
      });
      if (d > 25) markText(fx, fy, "s", proj, false);
    } else {
      dot(plane, cx, cy, 5, proj, paper, 1.5);
    }
    dot(plane, x, y, 13, "color-mix(in srgb,var(--pt) 17%,transparent)");
    dot(plane, x, y, 7.5, pt, paper, 2);
    markText(x, y, "(x, v)", ink, true);
  }
  function steps(lo, hi, count) {
    const raw = (hi - lo) / count,
      base = 10 ** Math.floor(Math.log10(raw));
    const inc = [1, 2, 2.5, 5, 10].find((m) => m * base >= raw) * base;
    const ticks = [];
    for (let k = Math.ceil(lo / inc); k <= Math.floor(hi / inc); k++) ticks.push(k * inc);
    return ticks;
  }
  // Shape and color both identify the unit, even when several curves share a segment.
  function markUnit(host, j, x, y, r, hollow = false) {
    const color = neuronColor(j);
    const fill = hollow ? paper : color,
      stroke = hollow ? color : paper;
    if (j === 0) return dot(host, x, y, r, fill, stroke, 1.6);
    return el(host, "rect", {
      x: -r,
      y: -r,
      width: 2 * r,
      height: 2 * r,
      transform: `translate(${x} ${y}) rotate(${j === 2 ? 45 : 0})`,
      fill,
      stroke,
      "stroke-width": 1.6,
    });
  }

  function curveSamples(t) {
    const { s, knots, f } = t;
    const span = Math.ceil(Math.max(2.5, abs(s) * 1.12, Math.max(...knots.map(abs)) + 0.3) * 2) / 2;
    // The curve is exactly linear between adjacent ReLU thresholds.
    const xs = [-span, ...knots.slice().sort((a, b) => a - b), span];
    const output = view === "output",
      weighted = view === "weighted";
    const ys = xs.map(f);
    const series = output ? [] : units.map((j) => xs.map((q) => t.relu(q, j) * (weighted ? model.c[j] : 1)));
    return { span, xs, ys, series };
  }

  function drawCurve(t, w, h) {
    clean(plot, w, h);
    const { s, y, knots, f, i } = t;
    const { span, xs, ys, series } = curveSamples(t);
    const output = view === "output",
      weighted = view === "weighted";
    const values = weighted ? t.contributions : t.h;
    const [ymin, ymax] = defaultRanges[view];
    const visible = (v) => v >= ymin && v <= ymax;
    const inset = Math.round(Math.min(w * 0.12, h * 0.135)),
      L = 38,
      R = w - 24,
      T = Math.max(36, inset),
      B = h - inset - 4;
    const X = (q) => L + ((R - L) * (q + span)) / (2 * span),
      Y = (q) => T + ((B - T) * (ymax - q)) / (ymax - ymin);
    const title = output ? "Output spline" : weighted ? "Weighted contributions" : "Neuron activations";
    const readings = output ? "" : values.map((v, j) => `, neuron ${j + 1}: ${fmt(v)}`).join("");
    plot.setAttribute(
      "aria-label",
      `${title}, y-axis ${concise(ymin)} to ${concise(ymax)}, s = ${fmt(s)}${readings}, predicted position ${fmt(y)}`,
    );
    for (const v of steps(ymin, ymax, 6)) {
      line(plot, L, Y(v), R, Y(v), v ? grid : axis);
      label(plot, L - 8, Y(v), concise(v), "end");
    }
    const xticks = steps(-span, span, w < 290 ? 5 : 7);
    for (const q of xticks) {
      line(plot, X(q), T, X(q), B, q ? grid : axis);
      label(plot, X(q), B + 14, concise(q));
    }
    label(plot, R + 8, Y(0), "s", "middle", ink, "coord");
    // Clip the traces, keeping markers centered on the boundary fully visible.
    const clip = el(el(plot, "defs"), "clipPath", { id: "projection-spline-clip" });
    el(clip, "rect", { x: 0, y: T, width: w, height: B - T });
    const clipped = { "clip-path": "url(#projection-spline-clip)" };
    const trace = (samples) => "M" + xs.map((q, j) => [X(q), Y(samples[j])].join(",")).join(" L");
    const curve = trace(ys);
    const k = knots[i];
    const order = [...units.filter((j) => j !== i), i];
    line(plot, X(k), T, X(k), B, active, 1.25, { "stroke-dasharray": "3 4", opacity: 0.7 });
    if (t.n2) line(plot, X(s), output ? Y(limit(y, ymin, ymax)) : T, X(s), B, proj, 1.4, dashed);
    if (output) {
      path(plot, curve + " L" + R + " " + Y(0) + " L" + L + " " + Y(0) + " Z", "none", 0, {
        ...clipped,
        fill: "color-mix(in srgb,var(--g) 8%,transparent)",
      });
      path(plot, curve, out, 3, clipped);
      for (const j of order) {
        const v = knots[j], value = f(v);
        if (visible(value)) markUnit(plot, j, X(v), Y(value), j === i ? 5.2 : 3.8, true);
      }
    } else {
      for (const j of order) {
        const group = el(plot, "g", { "data-unit": j, opacity: preview !== null && j !== i ? 0.22 : 1 });
        path(group, trace(series[j]), neuronColor(j), j === i ? 3 : 2.2, clipped);
        markUnit(group, j, X(knots[j]), Y(0), 3.6, true);
        if (visible(values[j])) markUnit(group, j, X(s), Y(values[j]), j === i ? 5.5 : 4.5);
      }
      if (weighted) {
        path(plot, curve, "#111", 2.2, { ...clipped, "stroke-dasharray": "6 5" });
        if (visible(y)) dot(plot, X(s), Y(y), 4, "#111", paper, 1.4);
      }
    }
    if (t.n2) {
      const q = X(s);
      path(
        plot,
        "M" + (q - 4) + " " + (B - 1) + "L" + q + " " + (B + 4) + "L" + (q + 4) + " " + (B - 1),
        "none",
        0,
        { fill: proj },
      );
    }
    if (output && visible(y)) {
      dot(plot, X(s), Y(y), 10.5, "color-mix(in srgb,var(--pt) 16%,transparent)");
      dot(plot, X(s), Y(y), 6, pt, paper, 1.8);
    }
  }
  const buttons = new Map();
  const partType = (k) =>
    k === "bias" ? "output" : k.length === 1 ? "input" : k[0] === "d" ? "hidden" : "weight";
  function tone(k) {
    if (partType(k) === "input") return pt;
    if (k === "bias") return out;
    return isInputWeight(k) ? proj : neuronColor(+k[1]);
  }
  function select(k) {
    model.field = k;
    if (k.length === 2) model.active = +k[1];
    paint();
    announce();
  }
  function setValue(k, val) {
    const [, lo, hi, step] = meta(k);
    const v = Number((Math.round(limit(val, lo, hi) / step) * step).toFixed(2));
    if (k.length === 1 || k === "bias") model[k] = v;
    else if (isInputWeight(k)) model[k[0]] = v;
    else model[k[0]][+k[1]] = v;
  }
  for (const k of keys) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "part " + partType(k);
    b.style.setProperty("--tone", tone(k));
    b.dataset.key = k;
    const face = document.createElement("span");
    face.className = "face";
    b.append(face);
    network.appendChild(b);
    buttons.set(k, b);
    if (k.length === 2 && !isInputWeight(k)) watchUnit(b, +k[1]);
    let drag = null,
      skipClick = false;
    b.addEventListener("pointerdown", (e) => {
      if (e.button !== 0 || !e.isPrimary) return;
      skipClick = false;
      drag = { x: e.clientX, orig: read(k), pointer: e.pointerId, moved: false };
      b.setPointerCapture(e.pointerId);
    });
    b.addEventListener("pointermove", (e) => {
      if (!drag || e.pointerId !== drag.pointer) return;
      const diff = e.clientX - drag.x;
      if (!drag.moved && abs(diff) < 5) return;
      if (!drag.moved) {
        drag.moved = true;
        select(k);
      }
      setValue(k, drag.orig + diff * (k === "x" || k === "v" ? 0.01 : 0.025));
      paint();
    });
    function finish() {
      if (drag?.moved) {
        skipClick = true;
        announce();
      }
      drag = null;
    }
    b.addEventListener("pointerup", finish);
    b.addEventListener("pointercancel", finish);
    b.addEventListener("click", (e) => {
      if (skipClick && e.detail) {
        skipClick = false;
        return;
      }
      select(k);
    });
    b.addEventListener("keydown", (e) => {
      const sign = { ArrowRight: 1, ArrowUp: 1, ArrowLeft: -1, ArrowDown: -1 }[e.key];
      if (!sign) return;
      e.preventDefault();
      model.field = k;
      if (k.length === 2) model.active = +k[1];
      setValue(k, read(k) + sign * meta(k)[3] * (e.shiftKey ? 10 : 1));
      paint();
      announce();
    });
  }
  function showPart(k, t) {
    const b = buttons.get(k),
      face = b.firstElementChild,
      type = partType(k),
      v = read(k),
      i = +k[1];
    const hot = model.field === k;
    b.setAttribute("aria-pressed", String(hot));
    b.toggleAttribute("data-related", !hot && (linked(k) || k === "d" + model.active));
    const hidden = type === "hidden";
    const node = hidden || type === "output";
    if (!face.firstChild) {
      face.innerHTML = node
        ? '<span class="reading"><span class="notation"></span><span data-value></span></span><span class="bias"></span>'
        : '<span class="notation"></span><span data-value></span>';
    }
    const title = node ? (hidden ? "h" + sub[i] : "x̂₅") : sym(k);
    math(face.querySelector(".notation"), title);
    const val = node ? (hidden ? t.h[i] : t.y) : v;
    const value = type === "weight" ? concise(val) : fmt(val);
    face.querySelector("[data-value]").textContent = value;
    let desc;
    if (node) {
      math(face.querySelector(".bias"), sym(k) + " = " + concise(v));
      desc = (hidden ? "ReLU " + (i + 1) : "Predicted position") + " = " + value + ", bias " + concise(v);
    } else {
      desc = meta(k)[0] + (type === "weight" ? " " + sym(k) + " = " : " ") + value;
    }
    b.setAttribute("aria-label", desc + ". Edit " + sym(k));
  }
  // Use the same coordinates for the network buttons and their SVG connections.
  function layout() {
    const W = network.clientWidth,
      small = W < 485,
      mid = W < 590;
    const gap = small ? 92 : 89,
      H = gap * 3 + 26,
      ys = units.map((j) => 25 + gap * (j + 0.5)),
      center = ys[1];
    const inSize = small ? 44 : mid ? 54 : 62,
      iw = small ? 44 : mid ? 61 : 70,
      hw = small ? 56 : mid ? 91 : 108,
      ow = small ? 76 : mid ? 84 : 95;
    const ix = inSize / 2 + 2,
      ox = W - ow / 2 - 2;
    const hx = (inSize + W - ow) / 2,
      space = small ? Math.max(2, Math.round((W - 246) * 0.17)) : Math.round((W - 265) / 8);
    // On phones the 44px weight buttons extend beyond their visible labels.
    const labelWidth = small ? 34 : iw;
    const ax = hx - hw / 2 - iw / 2 - space,
      wx = hx + hw / 2 + iw / 2 + space;
    const inY = { x: center - gap * 0.62, v: center + gap * 0.62 };
    network.style.height = H + "px";
    network.classList.toggle("compact", small);
    clean(wires, W, H);
    const put = (k, x, y, w, h) => {
      const style = buttons.get(k).style;
      Object.assign(style, { left: x + "px", top: y + "px", width: w + "px", height: h + "px" });
    };
    for (const [x, title] of [
      [ix, "Inputs"],
      [hx, "ReLU"],
      [ox, "Output"],
    ])
      label(wires, x, 11, title, "middle", ink, "column");
    for (const k of ["x", "v"]) put(k, ix, inY[k], inSize, inSize);
    put("bias", ox, center, ow, small ? 74 : 64);
    // Horizontal tangents keep each path level where it meets its weight label.
    function bend(x0, y0, x1, y1, start, end) {
      const dx = x1 - x0;
      return `C${x0 + start * dx} ${y0} ${x1 - end * dx} ${y1} ${x1} ${y1}`;
    }
    function wire(k, d, ex, ey) {
      const sel =
        model.field === k ||
        model.field === "d" + k[1] ||
        linked(k) ||
        (model.field === "x" && k[0] === "a") ||
        (model.field === "v" && k[0] === "b") ||
        (model.field === "bias" && k[0] === "c");
      const stroke = sel ? tone(k) : "color-mix(in srgb,var(--ink) 32%,var(--paper))";
      const hot = model.field === k;
      path(wires, d, stroke, hot ? 2.6 : sel ? 1.9 : 1.25);
      if (!small)
        path(
          wires,
          "M" + (ex - 6) + " " + (ey - 3.2) + "L" + ex + " " + ey + "L" + (ex - 6) + " " + (ey + 3.2),
          stroke,
          sel ? 1.8 : 1.2,
        );
      const hit = path(wires, d, "transparent", 15, { class: "hit" });
      hit.addEventListener("click", () => select(k));
    }
    for (const j of units) {
      const cy = ys[j];
      put("d" + j, hx, cy, hw, small ? 61 : 60);
      for (const k of ["a", "b"]) {
        const dy = k === "a" ? -1 : 1;
        const y0 = inY[k === "a" ? "x" : "v"] + (j - 1) * 11;
        const x0 = ix + inSize / 2 - 3,
          y1 = cy + dy * 21,
          lx = ax,
          ex = hx - hw / 2 - 2;
        const endY = cy + dy * 15;
        const before = lx - labelWidth / 2 + 1,
          after = lx + labelWidth / 2;
        const d = `M${x0} ${y0} ${bend(x0, y0, before, y1, 0.42, 0.43)} H${after} ${bend(after, y1, ex, endY, 0.6, 0.4)}`;
        wire(k + j, d, ex, endY);
        put(k + j, lx, y1, iw, 42);
      }
      const x0 = hx + hw / 2 + 1,
        ex = ox - ow / 2 - 2,
        ey = center + (j - 1) * 17;
      const after = wx + labelWidth / 2 - 1;
      wire("c" + j, `M${x0} ${cy} H${after} ${bend(after, cy, ex, ey, 0.48, 0.42)}`, ex, ey);
      put("c" + j, wx, cy, iw, 42);
    }
    const pw = plane.clientWidth,
      stacked = pw === plot.clientWidth;
    const ph = stacked ? 225 : Math.min(292, Math.max(220, pw * 0.8));
    plane.style.height = ph + "px";
    plot.style.height = (stacked ? 195 : ph) + "px";
  }
  // A preview changes the plotted emphasis without changing the parameter being edited.
  function watchUnit(button, j) {
    function highlight(index) {
      if (preview === index) return;
      preview = index;
      renderPlots(compute());
    }
    button.addEventListener("pointerenter", (e) => {
      if (e.pointerType !== "touch") highlight(j);
    });
    button.addEventListener("pointerleave", (e) => {
      if (e.pointerType !== "touch") highlight(null);
    });
    button.addEventListener("focus", () => highlight(j));
    button.addEventListener("blur", () => highlight(null));
    button.addEventListener("click", (e) => {
      if (e.pointerType === "touch") button.focus({ preventScroll: true });
    });
  }
  function refreshView() {
    paint();
    get("[data-announce]").textContent = plot.getAttribute("aria-label");
  }
  for (const button of viewButtons) {
    button.addEventListener("click", () => {
      view = button.dataset.view;
      preview = null;
      for (const item of viewButtons) item.setAttribute("aria-pressed", String(item === button));
      refreshView();
    });
  }
  valueButtons.forEach((button, j) => {
    button.style.setProperty("--tone", neuronColor(j));
    watchUnit(button, j);
    button.addEventListener("click", () => select((view === "weighted" ? "c" : "d") + j));
  });

  function renderPlots(t) {
    const { i, knots, h, contributions } = t;
    const output = view === "output",
      weighted = view === "weighted";
    get(".panes").style.setProperty("--active", neuronColor(i));
    get("[data-output-info]").hidden = !output;
    get(".curve-values").hidden = output;
    const yLabel = get("[data-y]");
    yLabel.hidden = view === "activations";
    yLabel.classList.toggle("total", weighted);
    math(yLabel, "x̂₅ = " + fmt(t.y));
    const d = model.d[i];
    const arg = d === 0 ? "s" : `s ${d < 0 ? "−" : "+"} ${concise(abs(d))}`;
    const name = weighted ? "c" + sub[i] + "h" + sub[i] : "h" + sub[i];
    const factor = weighted ? concise(model.c[i]) + " " : "";
    const compact = weighted && plot.clientWidth < 310;
    const lhs = name + (compact ? " = " : "(s) = ");
    const expression = get("[data-function]");
    if (output) {
      formula(expression, "b_{\\mathrm{out}} + \\sum_i c_i h_i", "b_out + ∑ᵢ cᵢhᵢ");
    } else {
      const text = lhs + factor + "ReLU(" + arg + ")";
      formula(expression, notation(text).replace("ReLU", "\\operatorname{ReLU}"), text);
    }
    get("[data-knot]").textContent = "Breakpoint " + (i + 1) + " at " + concise(knots[i]);
    math(get("[data-contrib]"), "c" + sub[i] + "h" + sub[i] + " = " + fmt(contributions[i]));
    for (const j of units) {
      const highlighted = preview === j;
      buttons.get("d" + j).toggleAttribute("data-highlight", highlighted);
      if (output) continue;
      const button = valueButtons[j];
      const v = weighted ? contributions[j] : h[j];
      const label = (weighted ? "c" + sub[j] : "") + "h" + sub[j];
      const tex = notation(label) + (compact ? "{=}" : "=") + fmt(v);
      formula(button, tex, label + " = " + fmt(v));
      button.toggleAttribute("data-highlight", highlighted);
      button.setAttribute(
        "aria-label",
        `Neuron ${j + 1}, ${weighted ? "contribution" : "activation"} ${fmt(v)}. Edit ${weighted ? "output weight" : "bias"}`,
      );
    }
    drawPlane(t, plane.clientWidth, plane.clientHeight);
    drawCurve(t, plot.clientWidth, plot.clientHeight);
  }

  function paint() {
    if (!root.clientWidth) return;
    const t = compute(),
      k = model.field;
    const [title, lo, hi, step] = meta(k);
    const detail =
      k.length === 2
        ? isInputWeight(k)
          ? "Shared by all three"
          : "Neuron " + (+k[1] + 1)
        : k === "bias"
          ? "Linear output"
          : "Initial state";
    const field = get("[data-field]");
    if (field.dataset.key !== k) {
      field.dataset.key = k;
      field.replaceChildren(title + " ", document.createElement("span"));
    }
    math(field.lastElementChild, sym(k));
    get("[data-detail]").textContent = detail;
    for (const ctl of [range, number]) {
      ctl.min = lo;
      ctl.max = hi;
      ctl.step = step;
      ctl.setAttribute("aria-label", title + " " + sym(k) + ", " + detail);
      if (ctl === number && document.activeElement === ctl) continue;
      if (ctl.valueAsNumber !== read(k)) ctl.valueAsNumber = read(k);
    }
    math(get("[data-s]"), "s = " + fmt(t.s));
    get(".editor").style.setProperty("--active", tone(k));
    math(get("[data-pair]"), "(" + fmt(model.x) + ", " + fmt(model.v) + ")");
    math(get("[data-direction]"), "s = " + term(t.a, t.b));
    for (const k of keys) showPart(k, t);
    layout();
    renderPlots(t);
  }
  function announce() {
    const t = compute();
    get("[data-announce]").textContent =
      `${sym(model.field)} = ${fmt(read(model.field))}, s = ${fmt(t.s)}, output ${fmt(t.y)}`;
  }
  range.addEventListener("input", () => {
    setValue(model.field, range.valueAsNumber);
    paint();
  });
  range.addEventListener("change", announce);
  number.addEventListener("input", () => {
    if (
      Number.isFinite(number.valueAsNumber) &&
      !number.validity.rangeOverflow &&
      !number.validity.rangeUnderflow
    ) {
      setValue(model.field, number.valueAsNumber);
      paint();
    }
  });
  function commit() {
    if (Number.isFinite(number.valueAsNumber)) setValue(model.field, number.valueAsNumber);
    number.valueAsNumber = read(model.field);
    paint();
    announce();
  }
  number.addEventListener("change", commit);
  number.addEventListener("blur", commit);
  number.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      number.blur();
    }
  });
  let pointer = null;
  function dragState(e) {
    if (pointer !== e.pointerId) return;
    const r = plane.getBoundingClientRect(),
      { cx, cy, u } = feet(r.width, r.height);
    setValue("x", (e.clientX - r.left - cx) / u);
    setValue("v", (cy - e.clientY + r.top) / u);
    paint();
  }
  plane.addEventListener("pointerdown", (e) => {
    if (e.button !== 0 || !e.isPrimary) return;
    const r = plane.getBoundingClientRect(),
      g = feet(r.width, r.height);
    if (abs(e.clientX - r.left - g.cx) > g.r + 10 || abs(e.clientY - r.top - g.cy) > g.r + 10) return;
    pointer = e.pointerId;
    plane.setPointerCapture(pointer);
    dragState(e);
  });
  plane.addEventListener("pointermove", dragState);
  for (const event of ["pointerup", "pointercancel", "lostpointercapture"])
    plane.addEventListener(event, (e) => {
      if (pointer !== e.pointerId) return;
      pointer = null;
      announce();
    });
  get("[data-explorer]").hidden = false;
  let width = 0;
  new ResizeObserver(() => {
    if (width !== root.clientWidth) {
      width = root.clientWidth;
      paint();
    }
  }).observe(root);
  paint();
  onMathReady(paint);
})();
