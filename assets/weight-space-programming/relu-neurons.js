const root = document.getElementById("relu-neurons");
const plots = [...root.querySelectorAll(".rn-plot")];
const readings = [...root.querySelectorAll("[data-reading]")];
const controls = [...root.querySelectorAll('input[type="range"]')];
const range = root.querySelector("[data-limit]");
const input = root.querySelector("[data-input]");
const intervals = root.querySelector("[data-intervals]");
const colors = ["var(--rn-first)", "var(--rn-second)", "var(--rn-ink)"];
const left = 30, padding = 12;
let probe = 2.1;
let cursors = [];

function format(value) {
  return (Math.abs(value) < 0.00001 ? 0 : value).toFixed(2).replace("-", "−");
}

function add(parent, tag, attributes, text) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
  if (text !== undefined) node.textContent = text;
  parent.append(node);
  return node;
}

function showSlopes([first, second]) {
  const [a, b] = [first, second].sort((a, b) => a.knot - b.knot);
  const rows = [["s < " + format(a.knot), 0]];
  if (a.knot !== b.knot) rows.push([format(a.knot) + " < s < " + format(b.knot), a.weight]);
  rows.push(["s > " + format(b.knot), a.weight + b.weight]);
  intervals.replaceChildren();
  for (const [label, slope] of rows) {
    const row = document.createElement("div");
    row.className = "rn-row";
    for (const value of [label, format(slope)]) {
      const span = document.createElement("span");
      span.textContent = value;
      row.append(span);
    }
    intervals.append(row);
  }
  plots[2].setAttribute("aria-label", "Sum. Slopes from left to right are " +
    rows.map(row => format(row[1])).join(", ") + ".");
}

function drawPanel(svg, index, neurons, stacked) {
  const width = svg.getBoundingClientRect().width;
  const height = stacked ? 154 : Math.min(288, Math.round(width * 0.85) + 25);
  const top = 10, right = width - padding, bottom = height - (stacked ? 25 : 41);
  // All panels use the same fixed bounds, even while the weights change.
  const limit = Number(range.value);
  const step = limit === 42 ? 14 : limit / (stacked || limit === 2 ? 2 : 4);
  const x = s => left + (s + 4) * (right - left) / 8;
  const y = value => bottom - (value + limit) * (bottom - top) / (2 * limit);
  const parts = index === 2 ? neurons : [neurons[index]];
  const evaluate = s => parts.reduce((sum, n) => sum + n.weight * Math.max(0, s - n.knot), 0);
  const points = [...new Set([-4, ...parts.map(n => n.knot), 4])].sort((a, b) => a - b);
  const line = (x1, y1, x2, y2, stroke, extra = {}) =>
    add(svg, "line", { x1, y1, x2, y2, stroke, ...extra });
  const label = (x, y, value, anchor = "middle") =>
    add(svg, "text", { x, y, "text-anchor": anchor, fill: "var(--rn-muted)" }, String(value).replace("-", "−"));
  const grid = tick => tick === 0 ? "var(--rn-axis)" : "var(--rn-grid)";
  svg.replaceChildren();
  svg.setAttribute("height", height);
  for (let s = -4; s <= 4; s += width >= 345 ? 1 : 2) {
    line(x(s), top, x(s), bottom, grid(s));
    label(x(s), bottom + 17, s);
  }
  if (!stacked) label((left + right) / 2, height - 3, "Input s");
  for (let value = -limit; value <= limit; value += step) {
    line(left, y(value), right, y(value), grid(value));
    label(left - 7, y(value) + 4, value, "end");
  }
  for (const n of parts) {
    line(x(n.knot), top, x(n.knot), bottom, n.color, {
      "stroke-width": 1.4, "stroke-dasharray": "4 4", "stroke-dashoffset": n.index * 4, opacity: 0.72,
    });
  }

  // Draw the exact linear segments. Clip, rather than saturate, off-scale values.
  const clipId = "rn-clip-" + index;
  const clip = add(add(svg, "defs", {}), "clipPath", { id: clipId });
  add(clip, "rect", { x: left - 2, y: top, width: right - left + 4, height: bottom - top });
  add(svg, "polyline", {
    points: points.map(s => x(s) + "," + y(evaluate(s))).join(" "),
    fill: "none", stroke: colors[index], "stroke-width": index === 2 ? 3 : 2.6,
    "stroke-linecap": "round", "stroke-linejoin": "round", "clip-path": "url(#" + clipId + ")",
  });
  for (let j = 1; j < points.length; j++) {
    const a = points[j - 1], b = points[j], u = evaluate(a), v = evaluate(b);
    for (const sign of [1, -1]) {
      if ((sign * u > limit) === (sign * v > limit)) continue;
      const px = x(a + (b - a) * (sign * limit - u) / (v - u));
      const py = y(sign * limit);
      add(svg, "polygon", {
        points: [px + "," + (py - sign * 6), (px - 4) + "," + (py + sign), (px + 4) + "," + (py + sign)].join(" "),
        fill: colors[index],
      });
    }
  }
  for (const n of parts) {
    const value = evaluate(n.knot);
    if (Math.abs(value) > limit) continue;
    const concentric = index === 2 && neurons[0].knot === neurons[1].knot && n.index === 0;
    add(svg, "circle", { cx: x(n.knot), cy: y(value), r: concentric ? 6.8 : 4,
      fill: "white", stroke: n.color, "stroke-width": 2.2 });
  }

  const guide = line(0, top, 0, bottom, "var(--rn-axis)", { "stroke-width": 1.2 });
  const dot = add(svg, "circle", { r: 4.8, fill: colors[index], stroke: "white", "stroke-width": 1.5 });
  return s => {
    const value = evaluate(s);
    guide.setAttribute("x1", x(s));
    guide.setAttribute("x2", x(s));
    dot.setAttribute("cx", x(s));
    dot.setAttribute("cy", y(value));
    dot.setAttribute("visibility", Math.abs(value) > limit ? "hidden" : "visible");
    readings[index].textContent = (value > limit ? "↑ " : value < -limit ? "↓ " : "") + format(value);
  };
}

function updateCursor() {
  input.textContent = format(probe);
  for (const move of cursors) move(probe);
}

function draw() {
  const width = plots[0].getBoundingClientRect().width;
  if (width <= left + padding) return;
  const stacked = plots[1].getBoundingClientRect().top > plots[0].getBoundingClientRect().top + 1;
  const neurons = [0, 1].map(index => {
    const knot = -controls[2 * index].valueAsNumber;
    const weight = controls[2 * index + 1].valueAsNumber;
    plots[index].setAttribute("aria-label", "Neuron " + (index + 1) + ". Breakpoint at " +
      format(knot) + ", slope after activation " + format(weight) + ".");
    return { index, knot, weight, color: colors[index] };
  });
  for (const control of controls) {
    root.querySelector('output[for="' + control.id + '"]').value = format(control.valueAsNumber);
  }
  showSlopes(neurons);
  cursors = plots.map((plot, index) => drawPanel(plot, index, neurons, stacked));
  updateCursor();
}

function inspect(event) {
  const rect = event.currentTarget.getBoundingClientRect();
  const ratio = (event.clientX - rect.left - left) / (rect.width - left - padding);
  probe = Math.round(100 * (8 * Math.max(0, Math.min(1, ratio)) - 4)) / 100;
  updateCursor();
}

for (const plot of plots) {
  plot.addEventListener("pointerdown", inspect);
  plot.addEventListener("pointermove", inspect);
}
for (const control of controls) control.addEventListener("input", draw);
range.addEventListener("change", draw);
root.querySelector("[data-explorer]").hidden = false;
draw();
new ResizeObserver(draw).observe(root);
