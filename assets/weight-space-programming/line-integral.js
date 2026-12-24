import { radianLabel } from "./figure-math.js";

const figure = document.getElementById("line-integral");

// Each hill is max(0, 1 - ((x - cx)/a)^2 - ((v - cv)/b)^2)^2.
// All three supports lie inside the unit disk, so [-1, 1] suffices for q and s.
const d = Math.sqrt(3) / 6;
const hills = [
  { x: -0.5, v: -d, a: 0.285, b: 0.285, color: [131, 83, 169] },
  { x:  0.5, v: -d, a: 0.285, b: 0.285, color: [15, 145, 127] },
  { x:    0, v: 2 * d, a: 0.15, b: 0.38, color: [205, 94, 60] },
];

function height(hill, x, v) {
  const dx = (x - hill.x) / hill.a;
  const dv = (v - hill.v) / hill.b;
  return Math.max(0, 1 - dx * dx - dv * dv) ** 2;
}

function direction(theta) {
  const a = Math.cos(theta), b = Math.sin(theta);
  // Complete the square in q. Integrating (1 - t^2)^2 from -1 to 1 gives 16/15.
  const parts = hills.map(hill => {
    const center = a * hill.x + b * hill.v;
    const width = Math.hypot(a * hill.a, b * hill.b);
    const peak = 16 * hill.a * hill.b / (15 * width);
    return s => peak * Math.max(0, 1 - ((s - center) / width) ** 2) ** 2.5;
  });
  return { a, b, parts, integral: s => parts.reduce((sum, part) => sum + part(s), 0) };
}

const ink = "#262e3a", blue = "#225e9d", muted = "#526176", paper = "#f5f7fa";
const fmt = x => (Math.abs(x) < 0.0005 ? 0 : x).toFixed(3).replace("-", "−");
const clamp = (x, low, high) => Math.min(high, Math.max(low, x));

function frame(canvas) {
  const { width: w, height: h } = canvas.getBoundingClientRect();
  const ratio = Math.min(3, window.devicePixelRatio || 1);
  const W = Math.round(w * ratio), H = Math.round(h * ratio);
  if (canvas.width !== W || canvas.height !== H) {
    canvas.width = W;
    canvas.height = H;
  }
  const c = canvas.getContext("2d");
  c.setTransform(W / w, 0, 0, H / h, 0, 0);
  c.clearRect(0, 0, w, h);
  c.lineJoin = "round";
  c.lineCap = "round";
  c.font = "12px " + getComputedStyle(canvas).fontFamily;
  c.textAlign = "center";
  c.textBaseline = "middle";
  return { c, w, h };
}

function line(c, x, y, X, Y, color, width = 1, dash = []) {
  c.beginPath();
  c.moveTo(x, y);
  c.lineTo(X, Y);
  c.strokeStyle = color;
  c.lineWidth = width;
  c.setLineDash(dash);
  c.stroke();
  c.setLineDash([]);
}

function dot(c, x, y, r, color) {
  c.beginPath();
  c.arc(x, y, r, 0, Math.PI * 2);
  c.fillStyle = color;
  c.fill();
}

function arrow(c, x, y, dx, dy, color) {
  c.beginPath();
  c.moveTo(x, y);
  c.lineTo(x - 9 * dx + 4 * dy, y - 9 * dy - 4 * dx);
  c.lineTo(x - 9 * dx - 4 * dy, y - 9 * dy + 4 * dx);
  c.closePath();
  c.fillStyle = color;
  c.fill();
}

function drawSource(c, w) {
  const r = w / 2;
  c.fillStyle = paper;
  c.fillRect(0, 0, w, w);
  for (let i = 1; i < 4; i++) {
    const p = i * w / 4, color = i === 2 ? "#aab9c9" : "#dce3eb";
    line(c, 0, p, w, p, color);
    line(c, p, 0, p, w, color);
  }
  for (const hill of hills) {
    c.save();
    c.translate(r * (1 + hill.x), r * (1 - hill.v));
    c.scale(r * hill.a, r * hill.b);
    const gradient = c.createRadialGradient(0, 0, 0, 0, 0, 1);
    for (let k = 0; k <= 32; k++) {
      const t = k / 32;
      gradient.addColorStop(t, "rgba(" + hill.color + "," + (1 - t * t) ** 2 + ")");
    }
    c.fillStyle = gradient;
    c.fillRect(-1, -1, 2, 2);
    c.restore();
    for (const z of [0.1, 0.4, 0.75]) {
      const radius = r * Math.sqrt(1 - Math.sqrt(z));
      c.beginPath();
      c.ellipse(r * (1 + hill.x), r * (1 - hill.v), radius * hill.a, radius * hill.b, 0, 0, Math.PI * 2);
      c.strokeStyle = "rgba(" + hill.color + ",0.6)";
      c.lineWidth = 0.85;
      c.stroke();
    }
  }
}

// A single gradient running along u gives the same height everywhere on a
// perpendicular line. Mix the colors in proportion to the three integrals.
function drawRidge(c, w, { a, b, parts }) {
  const r = w / 2;
  const gradient = c.createLinearGradient(r * (1 - a), r * (1 + b), r * (1 + a), r * (1 - b));
  const background = [245, 247, 250];
  for (let i = 0; i <= 512; i++) {
    const s = 2 * i / 512 - 1;
    const rgb = [...background];
    parts.forEach((part, j) => {
      const amount = part(s) / 0.7;
      for (let k = 0; k < 3; k++) rgb[k] += amount * (hills[j].color[k] - background[k]);
    });
    gradient.addColorStop(i / 512, "rgb(" + rgb.map(Math.round).join(",") + ")");
  }
  c.fillStyle = gradient;
  c.fillRect(0, 0, w, w);
}

// Both fields use the same geometry. Keep the typeset labels upright and
// place them near their anchors, clear of the two lines and earlier labels.
function placeVectors(w, { a, b }, s, anchors, occupied) {
  const r = w / 2;
  for (const [x, y] of Object.values(anchors)) occupied.push([x, y, 6, 6]);
  for (const [name, [x, y]] of Object.entries(anchors)) {
    const labels = figure.querySelectorAll(".vector-field > ." + name);
    const bounds = labels[0].getBoundingClientRect();
    const hw = bounds.width / 2, hh = bounds.height / 2;
    // Half-extents of the label projected onto the normal and tangent.
    const dn = Math.abs(a) * hw + Math.abs(b) * hh;
    const dq = Math.abs(b) * hw + Math.abs(a) * hh;
    let best = Infinity, cx, cy;
    for (let i = -60; i <= 60; i += 5) {
      for (let j = -60; j <= 60; j += 5) {
        const X = clamp(x + i, hw + 3, w - hw - 3);
        const Y = clamp(y + j, hh + 3, w - hh - 3);
        const distance = Math.hypot(X - x, Y - y);
        if (distance >= best) continue;
        const n = a * (X - r) - b * (Y - r);
        const q = -b * (X - r) - a * (Y - r);
        const fromLine = Math.abs(n - r * s) - dn;
        const fromNormal = Math.max(Math.abs(q) - dq, -n - dn, n - 0.86 * r - dn);
        let gap = Math.min(fromLine, fromNormal);
        for (const [u, v, rx, ry] of occupied) {
          gap = Math.min(gap, Math.max(Math.abs(X - u) - hw - rx, Math.abs(Y - v) - hh - ry));
        }
        const score = distance + 60 * Math.max(0, 2 - gap);
        // Keep equal placements stable as the user drags the line.
        if (score < best - 0.01) {
          best = score;
          cx = X;
          cy = Y;
        }
      }
    }
    occupied.push([cx, cy, hw, hh]);
    for (const label of labels) {
      label.style.left = 100 * cx / w + "%";
      label.style.top = 100 * cy / w + "%";
    }
  }
}

function drawField(canvas, G, s, original) {
  const { c, w } = frame(canvas);
  const { a, b } = G, r = w / 2;
  if (original) drawSource(c, w);
  else drawRidge(c, w, G);

  // In screen coordinates +v points up. The normal is (a,-b), +q is (-b,-a).
  const x = r * (1 + s * a), y = r * (1 - s * b);
  const dx = -b, dy = -a;
  const tipX = r * (1 + 0.86 * a), tipY = r * (1 - 0.86 * b);
  line(c, r, r, tipX, tipY, "#ffffff", 3.5);
  line(c, r, r, tipX, tipY, blue, 1.8);
  arrow(c, tipX, tipY, a, -b, blue);
  dot(c, r, r, 2.5, blue);

  line(c, x - w * dx, y - w * dy, x + w * dx, y + w * dy, "#ffffff", 4);
  line(c, x - w * dx, y - w * dy, x + w * dx, y + w * dy, ink, 1.7);
  const edge = (p, t) => Math.abs(t) < 1e-9 ? Infinity : ((t > 0 ? w : 0) - p) / t;
  const length = Math.min(edge(x, dx), edge(y, dy)) - 4;
  // When the dot is right at the border, draw the arrow just behind it.
  const head = length > 10 ? length : -12;
  const qTipX = x + head * dx, qTipY = y + head * dy;
  arrow(c, qTipX, qTipY, dx, dy, ink);
  dot(c, x, y, 4.5, "#fff");
  dot(c, x, y, 2.9, ink);

  if (original) {
    // Keep labels off the moving arrows, especially on narrow screens.
    const candidates = [
      [[0.25, 0.865], [0.08, 0.645], [0.25, 0.46], [0.405, 0.80]],
      [[0.75, 0.865], [0.92, 0.645], [0.75, 0.46], [0.595, 0.80]],
      [[0.665, 0.21], [0.335, 0.21], [0.65, 0.35], [0.35, 0.35]],
    ];
    function clearance([X, Y]) {
      const normal = a * (X - 0.5) - b * (Y - 0.5);
      const along = dx * (X - 0.5) + dy * (Y - 0.5);
      const fromArrow = Math.hypot(along, normal - clamp(normal, 0, 0.43));
      return w * Math.min(fromArrow, Math.abs(normal - s / 2));
    }
    const letters = candidates.map((positions, i) => {
      const [X, Y] = positions.find(p => clearance(p) > 12) ||
        positions.reduce((p, q) => clearance(p) > clearance(q) ? p : q);
      dot(c, X * w, Y * w, 8, paper);
      c.fillStyle = ink;
      c.fillText("ABC"[i], X * w, Y * w + 0.5);
      return [X * w, Y * w, 8, 8];
    });
    placeVectors(w, G, s, {
      normal: [tipX, tipY],
      tangent: [qTipX, qTipY],
      offset: [x, y],
    }, letters);
  }
}

const left = 26, right = 10;
function drawProfile(canvas, G, s, slice) {
  const { c, w, h } = frame(canvas);
  const top = 8, bottom = h - 22, maxY = slice ? 1 : 0.7;
  const X = t => left + (t + 1) * (w - left - right) / 2;
  const Y = z => bottom - z / maxY * (bottom - top);
  const ticks = slice ? [0, 0.5, 1] : [0, 0.2, 0.4, 0.6, 0.7];
  c.fillStyle = muted;
  c.textAlign = "right";
  for (const y of ticks) {
    if (h < 140 && y === 0.6) continue;
    line(c, left, Y(y), w - right, Y(y), y === 0 ? "#95a4b6" : "#dce3eb");
    c.fillText(String(y), left - 4, Y(y));
  }
  c.textAlign = "center";
  for (const t of (w < 212 ? [-1, 0, 1] : [-1, -0.5, 0, 0.5, 1])) {
    line(c, X(t), top, X(t), bottom, "#dce3eb");
    c.fillText(String(t).replace("-", "−"), X(t), bottom + 14);
  }

  const n = Math.max(256, Math.ceil(w * 1.5));
  const totals = new Float64Array(n + 1);
  const abscissa = i => 2 * i / n - 1;
  function trace() {
    c.beginPath();
    for (let i = 0; i <= n; i++) c.lineTo(X(abscissa(i)), Y(totals[i]));
  }
  hills.forEach((hill, j) => {
    trace();
    for (let i = n; i >= 0; i--) {
      const t = abscissa(i);
      totals[i] += slice
        ? height(hill, G.a * s - G.b * t, G.b * s + G.a * t)
        : G.parts[j](t);
      c.lineTo(X(t), Y(totals[i]));
    }
    c.closePath();
    c.fillStyle = "rgba(" + hill.color + ",0.7)";
    c.fill();
  });
  trace();
  c.strokeStyle = ink;
  c.lineWidth = 1.65;
  c.stroke();
  if (!slice) {
    line(c, X(s), top, X(s), bottom, ink, 1.2, [3, 3]);
    dot(c, X(s), Y(G.integral(s)), 5, "#fff");
    dot(c, X(s), Y(G.integral(s)), 3.5, ink);
  }
}

function setupIntegral(root) {
  const get = selector => root.querySelector(selector);
  const source = get("[data-source]"), ridge = get("[data-ridge]");
  const slice = get("[data-slice]"), projection = get("[data-projection]");
  const angle = get("#integral-angle"), offset = get("#integral-offset");
  const steps = Number(angle.max);
  const theta = () => angle.valueAsNumber * Math.PI / steps;
  let s = -d, G = direction(theta());

  function render() {
    if (!source.clientWidth) return;
    G = direction(theta());
    const value = fmt(G.integral(s));
    const label = radianLabel(angle.valueAsNumber, steps);
    offset.value = s;
    get("[data-radians]").textContent = label;
    angle.setAttribute("aria-valuetext", label + " radians");
    get("[data-offset]").textContent = fmt(s);
    get("[data-area]").textContent = value;
    get("[data-integral]").textContent = value;
    drawField(source, G, s, true);
    drawField(ridge, G, s, false);
    drawProfile(slice, G, s, true);
    drawProfile(projection, G, s, false);
  }
  function announce() {
    get('[role="status"]').textContent = "Normal angle " + angle.getAttribute("aria-valuetext") +
      ", offset " + fmt(s) + ", line integral " + fmt(G.integral(s)) + ".";
  }
  for (const input of [angle, offset]) {
    input.oninput = () => {
      if (input === offset) s = offset.valueAsNumber;
      render();
    };
    input.onchange = announce;
  }
  for (const canvas of [source, ridge, projection]) {
    function pick(event) {
      const box = canvas.getBoundingClientRect();
      const x = event.clientX - box.left, y = event.clientY - box.top;
      const t = canvas === projection
        ? 2 * (x - left) / (box.width - left - right) - 1
        : G.a * (2 * x / box.width - 1) + G.b * (1 - 2 * y / box.height);
      s = clamp(t, -1, 1);
      render();
    }
    canvas.onpointerdown = event => {
      canvas.setPointerCapture(event.pointerId);
      pick(event);
    };
    canvas.onpointermove = event => {
      if (canvas.hasPointerCapture(event.pointerId)) pick(event);
    };
    canvas.onlostpointercapture = announce;
  }
  get("[data-explorer]").hidden = false;
  render();
  const resize = new ResizeObserver(render);
  resize.observe(root);
  // MathJax can change the label dimensions after the first paint.
  for (const label of source.parentElement.querySelectorAll(":scope > span")) resize.observe(label);
  document.fonts.ready.then(render);
}

if (figure) setupIntegral(figure);
