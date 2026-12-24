const root = document.getElementById('ramp-filter-integral');
const get = id => root.querySelector('#rfi-' + id);
const S = get('s'), T = get('t'), sweep = get('sweep');
const svgIn = get('input'), svgD = get('integrand'), svgOut = get('result');
const blue = 'var(--rfi-p)', orange = 'var(--rfi-n)', ink = 'var(--rfi-ink)',
      quiet = 'var(--rfi-quiet)', bg = '#fff', grid = 'var(--rfi-rule)', axis = 'var(--rfi-axis)';
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const fmt = (n, k = 3, plus = false) => {
  const x = Math.abs(n) < .5 * Math.pow(10, -k) ? 0 : n;
  return (x > 0 && plus ? '+' : '') + x.toFixed(k).replace('-', '−');
};
// Exact vertical projections of the two radial bumps centered at offsets 1 and 3.
// Each bump is (1 - r²/R²)² inside its disk and zero elsewhere.
const R = .36, A = 16 * R / 15, pi = Math.PI;

function proj(s) {
  const x = (s - (s < 2 ? 1 : 3)) / R;
  return Math.abs(x) < 1 ? A * Math.pow(1 - x * x, 2.5) : 0;
}
// Removable limit of the centered second difference at t=0.

function limit(s) {
  const x = (s - (s < 2 ? 1 : 3)) / R;
  return Math.abs(x) < 1 ? 5 * A * (1 - 4 * x * x) * Math.sqrt(1 - x * x) / (pi * R * R) : 0;
}
// Precompute every prefix of the t integral. The quadrature spacing
// is forty times finer than the chart's slider spacing.
const m = 400, step = .01, sub = 40, N = m * sub, dt = step / sub;
const samples = Float64Array.from({length: N + 1}, (_, i) => proj(i * dt));
const p = Float64Array.from({length: m + 1}, (_, i) => samples[sub * i]);
const full = new Float64Array(m + 1);
const parts = Array.from({length: m + 1}, () => new Float64Array(m + 1));

function integrand(i, k) {
  if (k === 0) return limit(i * step);
  const q = i * sub, l = q - k, r = q + k;
  return (2 * p[i] - (l >= 0 ? samples[l] : 0) - (r <= N ? samples[r] : 0)) /
      (pi * k * k * dt * dt);
}
for (let i = 0; i <= m; i++) {
  let last = limit(i * step), value = 0;
  for (let k = 1; k <= N; k++) {
    const next = integrand(i, k);
    value += (last + next) * (.5 * dt);
    last = next;
    if (k % sub === 0) parts[k / sub][i] = value;
  }
  // Both neighbors vanish identically for t>=4. Add the exact infinite tail.
  full[i] = value + 2 * p[i] / (4 * pi);
}

function node(parent, tag, attributes, label) {
  const el = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [k, v] of Object.entries(attributes)) {
    if (k === 'tooltip')
      node(el, 'title', {}, v);
    else
      el.setAttribute(k, v);
  }
  if (label !== undefined) el.textContent = label;
  parent.appendChild(el);
  return el;
}

function frame(el, height, lo, hi, ticks, xletter) {
  const w = Math.max(220, Math.round(el.getBoundingClientRect().width));
  const x0 = 46, x1 = w - 24, y0 = el === svgIn ? 30 : 11, y1 = height - 25;
  const X = v => x0 + (x1 - x0) * v / 4, Y = v => y1 - (v - lo) / (hi - lo) * (y1 - y0);
  el.setAttribute('viewBox', '0 0 ' + w + ' ' + height);
  el.setAttribute('height', height);
  el.replaceChildren();
  const line = (a, b, c, d, color, thick = 1, dash = 'none') => node(el, 'line', {
    x1: a,
    y1: b,
    x2: c,
    y2: d,
    stroke: color,
    'stroke-width': thick,
    'stroke-dasharray': dash,
    'pointer-events': 'none'
  });
  const label = (x, y, value, align = 'middle', col = quiet) => node(
      el, 'text', {
        x,
        y,
        'text-anchor': align,
        'dominant-baseline': 'central',
        fill: col,
        'pointer-events': 'none'
      },
      value);
  for (let v = 0; v <= 4.001; v += (w < 490 ? 1 : .5)) {
    line(X(v), y0, X(v), y1, grid);
    label(X(v), y1 + 14, v);
  }
  label(x1 + 16, y1 + 14, xletter, 'middle', ink).setAttribute('font-style', 'italic');
  for (const v of ticks) {
    line(x0, Y(v), x1, Y(v), v === 0 ? axis : grid, v === 0 ? 1.15 : 1);
    label(x0 - 7, Y(v), String(+v.toPrecision(5)).replace('-', '−'), 'end');
  }
  function path(data, col, weight = 2, dash = 'none', fill = 'none', opacity = 1) {
    let d = '';
    for (let k = 0; k < data.length; k++) {
      d += (k ? 'L' : 'M') + X(data[k][0]).toFixed(2) + ' ' + Y(data[k][1]).toFixed(2);
    }
    if (fill !== 'none') d += 'Z';
    return node(el, 'path', {
      d,
      fill,
      stroke: col,
      'stroke-width': weight,
      'stroke-linejoin': 'round',
      'stroke-linecap': 'round',
      'stroke-dasharray': dash,
      opacity,
      'pointer-events': 'none'
    });
  }
  const series = (values, col, weight, dash) =>
      path(Array.from(values, (y, k) => [4 * k / (values.length - 1), y]), col, weight, dash);
  const probe = (v, col = quiet) => line(X(v), y0, X(v), y1, col, 1.1, '3 3');
  const point = (x, y, col, tooltip, r = 4.8, hollow = false) => node(el, 'circle', {
    cx: X(x),
    cy: Y(y),
    r,
    fill: hollow ? bg : col,
    stroke: hollow ? col : bg,
    'stroke-width': 1.7,
    tooltip: tooltip
  });
  return {el, X, Y, w, x0, x1, y0, y1, line, label, path, series, point, probe};
}
let si = Math.round(S.valueAsNumber / step), ti = Math.round(T.valueAsNumber / step), raf = 0,
    anim = 0, lastIndex = -1, density, range;

function updateIntegral() {
  if (lastIndex === si) return;
  density = Array.from({length: 1001}, (_, l) => integrand(si, l * (N / 1000)));
  const min = Math.min(0, ...density), max = Math.max(0, ...density);
  const raw = (max - min) / 4, unit = 10 ** Math.floor(Math.log10(raw));
  const stepY = [1, 2, 2.5, 5, 10].find(k => k * unit >= raw) * unit;
  const start = Math.floor(min / stepY), end = Math.ceil(max / stepY);
  const ticks = Array.from({length: end - start + 1}, (_, k) => (start + k) * stepY);
  range = [start * stepY, end * stepY, ticks];
  lastIndex = si;
}

function drawInput(s, t) {
  const g = frame(svgIn, 161, 0, .4, [0, .2, .4], 's');
  const left = s - t, right = s + t, a = proj(left), b = proj(right), middle = p[si];
  const xL = Math.max(0, left), xR = Math.min(4, right);
  g.series(p, blue, 2.5);
  if (t > 0) {
    const center = g.X(s);
    g.line(center, 9, center, g.y0, blue, 1, '3 3');
    for (const x of [left, right]) {
      const end = g.X(clamp(x, 0, 4));
      const mid = (center + end) / 2;
      g.line(center, 13, end, 13, quiet, 1);
      if (x >= 0 && x <= 4) {
        g.line(end, 9, end, 17, quiet, 1);
        g.line(end, 18, end, g.Y(proj(x)), axis, 1, '2 3');
        if (Math.abs(end - center) > 19) {
          node(g.el, 'rect', {x: mid - 5, y: 4, width: 10, height: 18, fill: bg});
          g.label(mid, 12, 't', 'middle', ink).setAttribute('font-style', 'italic');
        }
      }
    }
    const chord = x => a + (b - a) * (x - left) / (2 * t);
    g.line(g.X(xL), g.Y(chord(xL)), g.X(xR), g.Y(chord(xR)), quiet, 1.25, '4 3');
    for (const [x, y, name] of [[left, a, 'Left neighbor'], [right, b, 'Right neighbor']]) {
      if (x < -1e-8 || x > 4 + 1e-8) {
        const sign = x < 0 ? -1 : 1, xp = x < 0 ? g.x0 : g.x1, yp = g.Y(0);
        node(g.el, 'path', {
          d: 'M' + xp + ' ' + (yp - 4) + 'l' + sign * 6 + ' 4l' + (-sign * 6) + ' 4Z',
          fill: quiet,
          tooltip: name + ' outside the plot at ' + fmt(x, 2)
        });
      } else {
        g.line(g.X(x), g.Y(y), g.X(x), g.Y(0), quiet, .9, '2 3');
        node(g.el, 'rect', {
          x: g.X(x) - 3.9,
          y: g.Y(y) - 3.9,
          width: 7.8,
          height: 7.8,
          fill: bg,
          stroke: ink,
          'stroke-width': 1.5,
          tooltip: name + ' at ' + fmt(x, 2) + ' · ' + fmt(y)
        });
      }
    }
    const mid = (a + b) / 2;
    g.line(g.X(s), g.Y(mid), g.X(s), g.Y(middle), middle >= mid ? blue : orange, 3);
    if (Math.abs(g.Y(middle) - g.Y(mid)) > 8)
      g.line(g.X(s) - 4, g.Y(mid), g.X(s) + 4, g.Y(mid), ink, 1.6);
  }
  g.probe(s, blue);
  g.point(s, middle, blue, 'P₀(' + fmt(s, 2) + ') = ' + fmt(middle), 5.3);
  get('left').textContent = fmt(a);
  get('center').textContent = fmt(middle);
  get('right').textContent = fmt(b);
  svgIn.setAttribute(
      'aria-label',
      'At ' + fmt(s, 2) + ' the projection is ' + fmt(middle) + '. At distance ' + fmt(t, 2) +
          ' the two values are ' + fmt(a) + ' and ' + fmt(b) + '.');
}

function drawIntegrand(s, t) {
  updateIntegral();
  const g = frame(svgD, 155, ...range, 't');
  // Split the filled curve at its zeros and the moving upper bound.
  const tIdx = ti * 2.5;
  for (const positive of [true, false]) {
    const color = positive ? blue : orange;
    const curve = density.map((v, k) => [k * .004, positive ? Math.max(v, 0) : Math.min(v, 0)]);
    const a = curve.slice(0, Math.ceil(tIdx)), b = curve.slice(Math.floor(tIdx) + 1);
    const at = integrand(si, ti * sub);
    const bound = [t, positive ? Math.max(at, 0) : Math.min(at, 0)];
    if (t > 0) g.path([[0, 0], ...a, bound, [t, 0]], 'none', 0, 'none', color, .38);
    if (t < 4) g.path([[t, 0], bound, ...b, [4, 0]], 'none', 0, 'none', color, .105);
  }
  let cells = [[0, density[0]]];
  for (let k = 1; k < density.length; k++) {
    const q = density[k - 1], r = density[k], x = k * .004;
    if ((q >= 0) !== (r >= 0)) {
      const crossing = [x - .004 + .004 * q / (q - r), 0];
      cells.push(crossing);
      g.path(cells, q >= 0 ? blue : orange, 1.9);
      cells = [crossing];
    }
    cells.push([x, r]);
  }
  g.path(cells, density.at(-1) >= 0 ? blue : orange, 1.9);
  const at = integrand(si, ti * sub);
  g.probe(t, ink);
  g.point(t, at, at >= 0 ? blue : orange, 't = ' + fmt(t, 2) + ' · ' + fmt(at, 4, true));
  const out = get('height');
  out.textContent = fmt(at, 3, true);
  out.className = 'rf-val ' + (at >= 0 ? 'rf-pos' : 'rf-neg');
  const area = parts[ti][si], rest = parts[m][si] - area, tail = full[si] - parts[m][si];
  for (const [key, v] of [['sofar', area], ['remainder', rest], ['tail', tail]]) {
    get(key).textContent = fmt(v, 4, true);
    get(key).className = 'rf-val ' + (Math.abs(v) < .00005 ? '' : v > 0 ? 'rf-pos' : 'rf-neg');
  }
  svgD.setAttribute(
      'aria-label',
      'Signed area from zero to ' + fmt(t, 2) + ' is ' + fmt(area, 4) +
          '. From there to four it is ' + fmt(rest, 4) + '. The remaining tail is ' + fmt(tail, 4) +
          '.');
}

function drawResult(s) {
  const g = frame(svgOut, 144, -1.5, 2.1, [-1.5, -1, 0, 1, 2], 's');
  g.series(full, blue, 2.6);
  g.series(parts[ti], quiet, 1.8, '5 4');
  g.probe(s);
  const at = full[si], partial = parts[ti][si];
  g.point(s, partial, quiet, 'Partial integral ' + fmt(partial, 4, true), 5.3, true);
  g.point(s, at, blue, 'Full integral ' + fmt(at, 4, true), 4.8);
  get('at').textContent = fmt(s, 2);
  get('net').textContent = fmt(at, 4, true);
  svgOut.setAttribute(
      'aria-label',
      'At offset ' + fmt(s, 2) + ' the integral so far is ' + fmt(partial, 4) +
          ' and the full value is ' + fmt(at, 4) + '.');
}

function draw() {
  const s = si * step, t = ti * step;
  S.value = String(s);
  T.value = String(t);
  get('so').value = fmt(s, 2);
  get('to').value = fmt(t, 2);
  drawInput(s, t);
  drawIntegrand(s, t);
  drawResult(s);
}

function stop() {
  if (anim) cancelAnimationFrame(anim);
  anim = 0;
  sweep.textContent = 'Sweep t';
}
S.addEventListener('input', () => {
  stop();
  si = Math.round(S.valueAsNumber * 100);
  draw()
});
T.addEventListener('input', () => {
  stop();
  ti = Math.round(T.valueAsNumber * 100);
  draw()
});
for (const plot of [svgIn, svgD, svgOut]) {
  function select(event) {
    const r = plot.getBoundingClientRect(),
          value = clamp(Math.round(400 * (event.clientX - r.left - 46) / (r.width - 70)), 0, m);
    if (plot === svgD)
      ti = value;
    else
      si = value;
    draw();
  }
  plot.addEventListener('pointerdown', ev => {
    stop();
    plot.setPointerCapture(ev.pointerId);
    select(ev)
  });
  plot.addEventListener('pointermove', ev => {
    if (plot.hasPointerCapture(ev.pointerId)) select(ev)
  });
}
sweep.addEventListener('click', () => {
  if (anim) {
    stop();
    return;
  }
  const start = performance.now();
  sweep.textContent = 'Pause';
  function tick(now) {
    const u = clamp((now - start) / 5600, 0, 1), i = Math.round(m * u * u);
    if (i !== ti) {
      ti = i;
      draw()
    }
    if (u >= 1) {
      stop()
    } else
      anim = requestAnimationFrame(tick);
  }
  anim = requestAnimationFrame(tick);
});
root.querySelector('[data-explorer]').hidden = false;
draw();
let lastWidth = -1;
new ResizeObserver(entries => {
  const w = entries[0].contentRect.width;
  if (w !== lastWidth) {
    lastWidth = w;
    cancelAnimationFrame(raf);
    raf = requestAnimationFrame(draw)
  }
}).observe(root);
