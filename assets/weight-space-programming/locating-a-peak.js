const root = document.getElementById("locating-a-peak");
const field = root.querySelector(".peak-field");
const [source, result] = field.querySelectorAll("canvas");
const svg = field.querySelector("svg");
const buttons = root.querySelectorAll("[data-mode]");
const countInput = root.querySelector("#peak-count");
const countOutput = root.querySelector("output");
const status = root.querySelector('[role="status"]');

// Even counts include both the 0 and π/2 slices at every combined setting.
const counts = [0, 1, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32];
countInput.max = counts.length - 1;

const ink = "var(--ink)", muted = "var(--sub)";
const blue = "var(--blue)", orange = "var(--orange)";
const format = value => value.toFixed(2).replace("-", "−");
const snap = value => Math.max(-1.5, Math.min(1.5, Math.round(20 * value) / 20));
const stops = [
  [0, "#f5f7fa"], [0.18, "#d4c3e9"], [0.5, "#9d79cc"],
  [0.8, "#694899"], [1, "#35294f"],
];
let px = 0.65, py = -0.45;
let orientation = "v", dragging = false, frame = 0, inspect;

// For an isotropic Gaussian, integrating along a line multiplies the
// one-dimensional profile by a constant. Divide it out for unit-height ridges.
const gaussian = t => Math.exp(-0.5 * (t / 0.175) ** 2);
const profile = Float64Array.from({ length: 2049 }, (_, i) => gaussian(i / 2048));

function normals(count) {
  if (count === 1 && orientation === "h") return [[0, 1]];
  return Array.from({ length: count }, (_, i) => {
    if (2 * i === count) return [0, 1];
    const theta = i * Math.PI / count;
    return [Math.cos(theta), Math.sin(theta)];
  });
}

function palette() {
  const strip = document.createElement("canvas");
  strip.width = 256;
  strip.height = 1;
  const context = strip.getContext("2d");
  const gradient = context.createLinearGradient(0, 0, 256, 0);
  for (const [t, color] of stops) gradient.addColorStop(t, color);
  context.fillStyle = gradient;
  context.fillRect(0, 0, 256, 1);
  return new Uint32Array(context.getImageData(0, 0, 256, 1).data.buffer);
}

const colors = palette();

function paint(canvas, x, y, size, px, py, directions) {
  Object.assign(canvas.style, {
    left: x + "px", top: y + "px", width: size + "px", height: size + "px",
  });
  const res = Math.min(dragging ? 260 : 560, Math.ceil(size * (window.devicePixelRatio || 1)));
  if (canvas.width !== res || canvas.height !== res) canvas.width = canvas.height = res;
  const ctx = canvas.getContext("2d");
  const image = ctx.createImageData(res, res);
  const pixels = new Uint32Array(image.data.buffer);
  const dx = Array.from({ length: res }, (_, i) => 4 * (i + 0.5) / res - 2 - px);
  const gx = dx.map(gaussian);

  for (let j = 0, k = 0; j < res; j++) {
    const dy = 2 - 4 * (j + 0.5) / res - py;
    const gy = gaussian(dy);
    for (let i = 0; i < res; i++) {
      let value = gx[i] * gy;
      if (directions) {
        let sum = 0;
        for (let a = 0; a < directions.length; a++) {
          const t = Math.abs(dx[i] * directions[a][0] + dy * directions[a][1]);
          // Beyond this distance the contribution is below 1e-7.
          if (t < 1) sum += profile[Math.round(t * 2048)];
        }
        value = directions.length ? sum / directions.length : 0;
      }
      pixels[k++] = colors[Math.round(255 * value)];
    }
  }
  ctx.putImageData(image, 0, 0);
}

function el(tag, attrs, parent = svg) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  parent.appendChild(node);
  return node;
}

function label(x, y, text, anchor = "start", fill = ink, size = 12, weight = 400) {
  const node = el("text", { x, y, fill, "text-anchor": anchor, "font-size": size, "font-weight": weight });
  node.textContent = text;
  return node;
}

function line(x1, y1, x2, y2, stroke, opacity, dashed = false) {
  el("line", {
    x1, y1, x2, y2, stroke, opacity,
    "stroke-width": dashed ? 1.4 : 1, "stroke-dasharray": dashed ? "4 3" : "none",
  });
}

function grid(x, y, size) {
  for (let i = 0; i <= 4; i++) {
    const a = x + size * i / 4, b = y + size * i / 4;
    const alpha = i === 0 || i === 4 ? 0.22 : i === 2 ? 0.18 : 0.095;
    line(a, y, a, y + size, ink, alpha);
    line(x, b, x + size, b, ink, alpha);
    label(a, y + size + 17, String(i - 2).replace("-", "−"), "middle", muted, 11);
    label(x - 7, b + 4, String(2 - i).replace("-", "−"), "end", muted, 11);
  }
  label(x + size + 14, y + size + 17, "x", "middle", ink, 13).setAttribute("font-style", "italic");
  label(x - 10, y - 10, "y", "middle", ink, 13).setAttribute("font-style", "italic");
}

function projections(x, y, size, height, px, py, directions) {
  const tx = x + size * (px + 2) / 4, ty = y + size * (2 - py) / 4;
  const top = y - 7, side = x + size + 7;
  const font = size < 210 ? 11 : 12;
  if (directions.some(([, b]) => b === 0)) {
    const points = [];
    for (let i = 0; i <= size; i++) {
      points.push([x + i, top - height * gaussian(4 * i / size - 2 - px)]);
    }
    el("polygon", { points: [[x, top], ...points, [x + size, top]].join(" "), fill: blue, opacity: 0.16 });
    el("polyline", { points: points.join(" "), stroke: blue, "stroke-width": 2, fill: "none" });
    line(x, top, x + size, top, blue, 0.5);
    line(tx, top - height, tx, y + size, blue, 0.94, true);
    el("circle", { cx: tx, cy: top - height, r: 3.2, fill: blue });
    label(px < 0 ? x + size - 4 : x + 4, top - height * 0.43,
      "θ = 0 · x = " + format(px), px < 0 ? "end" : "start", blue, font);
  }
  if (directions.some(([a]) => a === 0)) {
    const points = [];
    for (let i = 0; i <= size; i++) {
      points.push([side + height * gaussian(2 - 4 * i / size - py), y + i]);
    }
    el("polygon", { points: [[side, y], ...points, [side, y + size]].join(" "), fill: orange, opacity: 0.17 });
    el("polyline", { points: points.join(" "), stroke: orange, "stroke-width": 2, fill: "none" });
    line(side, y, side, y + size, orange, 0.5);
    line(x, ty, side + height, ty, orange, 0.94, true);
    el("circle", { cx: side + height, cy: ty, r: 3.2, fill: orange });
    const lx = side + height * 0.53 + 3, ly = py < 0 ? y + 5 : y + size - 5;
    const text = label(lx, ly, "θ = π/2 · y = " + format(py), py < 0 ? "start" : "end", orange, font);
    text.setAttribute("transform", "rotate(90 " + lx + " " + ly + ")");
  }
  el("circle", { cx: tx, cy: ty, r: 4, fill: "white" });
}

function legend(x, y, size, titleY, px, py, directions) {
  const count = directions.length;
  const mode = count === 1 ? orientation : null;
  const title = count === 0 ? "No Projections" : mode === "v" ? "Vertical Ridge" :
    mode === "h" ? "Horizontal Ridge" : "Sum of " + count + " Ridges";
  const xText = !count || mode === "h" ? "x unknown" : "x = " + format(px);
  const yText = !count || mode === "v" ? "y unknown" : "y = " + format(py);
  label(x, titleY, title, "start", ink, size < 210 ? 13 : 14, 600);
  label(x, y - 39, xText + " " + yText, "start", ink, 13);
  result.setAttribute("aria-label", title + ". " + xText + ", " + yText + ". Maximum " + count + ".");
  if (!count) {
    inspect = null;
    return;
  }
  const gradient = el("linearGradient", { id: "peak-scale" }, el("defs", {}));
  for (const [offset, color] of stops) el("stop", { offset, "stop-color": color }, gradient);
  const start = x + 21, width = size - 44;
  label(x + 3, y - 14, "0", "start", muted, 11);
  el("rect", { x: start, y: y - 22, width, height: 8, fill: "url(#peak-scale)" });
  label(x + size, y - 14, count, "end", muted, 11);
  const reading = label(x + size, titleY, "Max " + count, "end");
  const probe = el("g", { visibility: "hidden", fill: "white", stroke: ink, "stroke-width": 1.5 });
  const marker = el("circle", { r: 4 }, probe);
  const scaleMark = el("circle", { r: 3.6, cy: y - 18 }, probe);
  inspect = event => {
    if (!event) {
      probe.setAttribute("visibility", "hidden");
      reading.textContent = "Max " + count;
      return;
    }
    const box = result.getBoundingClientRect();
    const u = (event.clientX - box.left) / box.width, v = (event.clientY - box.top) / box.height;
    const dx = 4 * u - 2 - px, dy = 2 - 4 * v - py;
    const sum = directions.reduce((total, [a, b]) => total + gaussian(a * dx + b * dy), 0);
    reading.textContent = "Here " + format(sum);
    marker.setAttribute("cx", x + u * size);
    marker.setAttribute("cy", y + v * size);
    scaleMark.setAttribute("cx", start + width * sum / count);
    probe.setAttribute("visibility", "visible");
  };
}

function draw() {
  frame = 0;
  const width = Math.floor(field.getBoundingClientRect().width);
  if (!width) return;
  const stacked = width < 548;
  const margin = stacked ? Math.min(42, Math.floor(width * 0.14)) : Math.min(55, Math.round(width * 0.075));
  const size = stacked ? Math.min(296, width - 2 * margin - 6) : Math.floor((width - 2 * margin - 60) / 2);
  const x = stacked ? Math.floor((width - size) / 2) : 25, y = 37 + margin;
  const rx = stacked ? x : width - size - 21, ry = stacked ? y + size + 111 : y;
  const height = ry + size + 29;
  svg.setAttribute("height", height);
  svg.setAttribute("viewBox", "0 0 " + width + " " + height);
  svg.replaceChildren();

  const directions = normals(counts[countInput.valueAsNumber]);
  paint(source, x, y, size, px, py, null);
  paint(result, rx, ry, size, px, py, directions);
  grid(x, y, size);
  grid(rx, ry, size);
  label(x, 17, "Original Function", "start", ink, 14, 600);
  projections(x, y, size, margin - 12, px, py, directions);
  legend(rx, ry, size, stacked ? ry - 61 : 17, px, py, directions);
}

function schedule() {
  if (!frame) frame = requestAnimationFrame(draw);
}

function finish() {
  if (frame) cancelAnimationFrame(frame);
  draw();
  status.textContent = result.getAttribute("aria-label");
}

function syncControls() {
  const count = counts[countInput.valueAsNumber];
  countOutput.value = count;
  countInput.setAttribute("aria-valuetext", count + (count === 1 ? " projection" : " projections"));
  for (const button of buttons) {
    const selected = count === 1 && button.dataset.mode === orientation;
    button.setAttribute("aria-pressed", String(selected));
  }
}

for (const button of buttons) {
  button.addEventListener("click", () => {
    orientation = button.dataset.mode;
    countInput.value = "1";
    syncControls();
    finish();
  });
}
countInput.addEventListener("input", () => {
  syncControls();
  schedule();
});
countInput.addEventListener("change", finish);

function move(event) {
  const box = source.getBoundingClientRect();
  px = snap((event.clientX - box.left) * 4 / box.width - 2);
  py = snap(2 - (event.clientY - box.top) * 4 / box.height);
  schedule();
}

source.addEventListener("keydown", event => {
  if (event.altKey || event.ctrlKey || event.metaKey) return;
  switch (event.key) {
    case "ArrowLeft": px = snap(px - 0.05); break;
    case "ArrowRight": px = snap(px + 0.05); break;
    case "ArrowDown": py = snap(py - 0.05); break;
    case "ArrowUp": py = snap(py + 0.05); break;
    default: return;
  }
  event.preventDefault();
  schedule();
  status.textContent = "Peak at x = " + format(px) + ", y = " + format(py);
});
source.addEventListener("pointerdown", event => {
  if (!event.isPrimary || event.button !== 0) return;
  source.setPointerCapture(event.pointerId);
  dragging = true;
  move(event);
});
source.addEventListener("pointermove", event => {
  if (dragging && source.hasPointerCapture(event.pointerId)) move(event);
});
source.addEventListener("lostpointercapture", () => {
  dragging = false;
  finish();
});
result.addEventListener("pointermove", event => inspect?.(event));
result.addEventListener("pointerdown", event => inspect?.(event));
result.addEventListener("pointerleave", () => inspect?.());

root.querySelector("[data-explorer]").hidden = false;
syncControls();
draw();
new ResizeObserver(schedule).observe(root);
