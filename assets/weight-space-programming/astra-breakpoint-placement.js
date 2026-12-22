const root = document.getElementById('astra-breakpoint-placement');
const el = id => root.querySelector('#ak-' + id);
const slider = el('count'), ns = 'http://www.w3.org/2000/svg';
// Keep the projected-square density and sampling interval from the worked example.
const d = .032, angle = 4 * Math.PI / 13, A = 2 * Math.cos(angle), B = 2 * Math.sin(angle),
      L = A + B;
const weight = s => Math.max(0, Math.min(1, (L - Math.abs(s)) / (2 * A))) / (2 * B);
// One extra sample on each side for the second differences at the edges.
const radius = Math.ceil(L / d) + 1;
const lorentzian = s => .25 / (1 + 4 * s ** 2);
const samples = Array.from({length: 2 * radius + 1}, (_, i) => lorentzian((i - radius) * d));
const gridPoints = samples.map((_, i) => (i - radius) * d).filter(s => Math.abs(s) < L);

function lerp(a, x) {
  const i = Math.max(0, Math.min(a.length - 2, Math.floor(x)));
  return a[i] + (x - i) * (a[i + 1] - a[i]);
}
const target = s => lerp(samples, radius + s / d);
const reference = [-L, ...gridPoints, L].map(s => [s, target(s)]);
const bend = samples.slice(1, -1).map(
    (y, i) => Math.abs(samples[i] + samples[i + 2] - 2 * y) / d ** 2);
const cumulative = [0];
let last = 0;
for (let i = 0; i <= 300; i++) {
  const s = L * i / 300;
  const rho = (weight(s) * lerp(bend, radius - 1 + s / d) ** 2) ** .2 + .07;
  if (i) cumulative.push(cumulative[i - 1] + (rho + last) * L / 600);
  last = rho;
}

function knots(n, adaptive) {
  const pos = [];
  for (let k = 0; k <= n / 2; k++) {
    const f = (2 * k + 1) / (n + 1);
    if (!adaptive) {
      pos.push(f * L);
      continue;
    }
    const mass = f * cumulative[300];
    const i = cumulative.findIndex(v => v >= mass);
    pos.push((i - 1 + (mass - cumulative[i - 1]) / (cumulative[i] - cumulative[i - 1])) * L / 300);
  }
  return pos.slice().reverse().map(v => -v).concat(pos);
}
// Identical curvature correction on both grids. Endpoints are not breakpoints.

function correct(xs) {
  const y = xs.map(target), h = xs.slice(1).map((x, i) => x - xs[i]);
  const slopes = h.map((gap, i) => (y[i + 1] - y[i]) / gap);
  const second = slopes.slice(1).map((v, i) => 2 * (v - slopes[i]) / (h[i + 1] + h[i]));
  return y.map(
      (v, i) => v -
          second[Math.min(second.length - 1, Math.max(0, i - 1))] * (h[i - 1] ?? h[0]) *
              (h[i] ?? h[h.length - 1]) / 12);
}

function model(n, adaptive) {
  const xs = knots(n, adaptive), ys = correct(xs);
  const at = x => {
    let k = 1;
    while (k < xs.length - 1 && x > xs[k]) k++;
    return ys[k - 1] + (ys[k] - ys[k - 1]) * (x - xs[k - 1]) / (xs[k] - xs[k - 1]);
  };
  const residual = s => at(s) - target(s);
  const weightedError = s => weight(s) * residual(s) ** 2;
  // Between cuts both density and residual are linear. Their product p(s) r(s)^2
  // is a cubic. Draw it as a Bézier and integrate that same curve exactly.
  const cuts = [-L, ...gridPoints, ...xs.slice(1, -1), A - B, B - A, L].sort((a, b) => a - b);
  const area = [[-L, 0]];
  let mse = 0;
  for (let i = 1; i < cuts.length; i++) {
    const a = cuts[i - 1], b = cuts[i], h = b - a;
    if (h <= 0) continue;
    const p = weight(a), q = weight(b), u = residual(a), v = residual(b);
    const c1 = (q * u * u + 2 * p * u * v) / 3, c2 = (p * v * v + 2 * q * u * v) / 3;
    area.push([a + h / 3, c1], [b - h / 3, c2], [b, q * v * v]);
    // Each cubic Bernstein basis function integrates to 1/4 on the unit interval.
    mse += h * (p * u * u + c1 + c2 + q * v * v) / 4;
  }
  return {xs, ys, at, weightedError, mse, area};
}
const ink = 'var(--ak-ink)', sub = 'var(--ak-sub)', axis = 'var(--ak-axis)',
      grid = 'var(--ak-grid)', bg = '#fff';
const fmt = (n, f = 3) => n.toFixed(f).replace('-', '−');
const short = n => String(+n.toPrecision(4)).replace('-', '−');

function sci(n, compact = false) {
  if (n === 0) return '0';
  const [a, b] = n.toExponential(2).split('e');
  const prefix = compact ? Number(a) + '×10' : a + ' × 10';
  return prefix + b.split('').map(c => c === '-' ? '⁻' : '⁰¹²³⁴⁵⁶⁷⁸⁹'[+c]).join('');
}

function element(parent, tag, attrs, value) {
  const e = document.createElementNS(ns, tag);
  for (const [key, val] of Object.entries(attrs)) {
    if (key === 'tooltip')
      element(e, 'title', {}, val);
    else
      e.setAttribute(key, val);
  }
  if (value !== undefined) e.textContent = value;
  parent.appendChild(e);
  return e;
}
const XMIN = -2.8, XMAX = 2.8;
let charts = [], results = [], focus = null;

function panel(key, fit, cap) {
  const chart = el(key), uniform = key === 'u';
  const color = uniform ? 'var(--ak-orange)' : 'var(--ak-blue)';
  const w = Math.max(242, Math.round(chart.getBoundingClientRect().width));
  const x0 = 57, x1 = w - 18, y0 = 16, y1 = w >= 365 ? 207 : 188, y2 = y1 + 51, y3 = y2 + 84;
  const X = x => x0 + (x - XMIN) * (x1 - x0) / (XMAX - XMIN);
  const Y = y => y1 - (y + .05) * (y1 - y0) / .3, E = e => y3 - e * (y3 - y2) / cap;
  chart.replaceChildren();
  const offsetY = y3 + 38, height = offsetY + 13;
  chart.setAttribute('viewBox', '0 0 ' + w + ' ' + height);
  chart.setAttribute('height', height);
  const put = (tag, attrs, value) => element(chart, tag, attrs, value);
  const line = (x, y, u, v, stroke = grid, width = 1, dash = 'none') =>
      put('line',
          {x1: x, y1: y, x2: u, y2: v, stroke, 'stroke-width': width, 'stroke-dasharray': dash});
  const label = (x, y, t, align = 'middle', c = sub) =>
      put('text', {x, y, fill: c, 'text-anchor': align, 'dominant-baseline': 'central'}, t);
  const path = (data, y, stroke, width, dash = 'none', fill = 'none', cubic = false) => put('path', {
    d: data.map(([s, v], i) => {
      const cmd = !i ? 'M' : !cubic ? 'L' : i % 3 === 1 ? 'C' : ' ';
      return cmd + X(s).toFixed(3) + ' ' + y(v).toFixed(3);
    }).join(''),
    stroke,
    'stroke-width': width,
    fill,
    'stroke-dasharray': dash,
    'stroke-linejoin': 'round',
    'stroke-linecap': 'round'
  });
  for (const x of [-2.8, -1.4, 0, 1.4, 2.8]) {
    line(X(x), y0, X(x), y1, x === 0 ? axis : grid);
    line(X(x), y2, X(x), y3, x === 0 ? axis : grid);
    label(X(x), y3 + 16, short(x));
  }
  for (const v of [-.05, 0, .05, .1, .15, .2, .25]) {
    line(x0, Y(v), x1, Y(v), v === 0 ? axis : grid);
    label(x0 - 6, Y(v), short(v), 'end');
  }
  for (const v of [0, cap / 2, cap]) {
    line(x0, E(v), x1, E(v), v === 0 ? axis : grid);
    label(x0 - 6, E(v), cap < .001 ? sci(v, true) : short(v), 'end');
  }
  label(x0, y1 + 31, 'Weighted Squared Error', 'start', ink).setAttribute('font-weight', '500');
  label((x0 + x1) / 2, offsetY, 'Offset s');
  path(fit.xs.map((x, i) => [x, fit.ys[i]]), Y, color, 2.45);
  path(reference, Y, ink, 1.45, '4 4');
  for (let i = 1; i < fit.xs.length - 1; i++) {
    const x = X(fit.xs[i]), y = Y(fit.ys[i]), r = fit.xs.length > 16 && w < 350 ? 2.8 : 3.6;
    const tip = 'Breakpoint ' + i + ' · s = ' + fmt(fit.xs[i]) + ' · Value ' + fmt(fit.ys[i], 4);
    const style = {fill: color, stroke: bg, 'stroke-width': 1, tooltip: tip};
    if (uniform)
      put('rect', {x: x - r, y: y - r, width: 2 * r, height: 2 * r, ...style});
    else
      put('circle', {cx: x, cy: y, r: r + .35, ...style});
    line(x, y1 + 3, x, y1 + 10, color, 1.7);
  }
  path(fit.area, E, color, 1.7, 'none', color, true).setAttribute('fill-opacity', .14);
  const probe = put('g', {'pointer-events': 'none', visibility: 'hidden'});
  function point(s) {
    if (s === null) {
      probe.setAttribute('visibility', 'hidden');
      return
    }
    probe.setAttribute('visibility', 'visible');
    probe.replaceChildren();
    for (const [a, b] of [[y0, y1], [y2, y3]])
      element(
          probe, 'line',
          {x1: X(s), x2: X(s), y1: a, y2: b, stroke: sub, 'stroke-dasharray': '3 3'});
    for (const cy of [Y(fit.at(s)), E(fit.weightedError(s))])
      element(probe, 'circle', {cx: X(s), cy, r: 4, fill: color, stroke: bg, 'stroke-width': 1.4});
  }
  el(key + '-mse').value = sci(fit.mse);
  chart.setAttribute(
      'aria-label',
      (uniform ? 'Uniform' : 'Adaptive') + ' approximation with ' + (fit.xs.length - 2) +
          ' interior breakpoints. Weighted mean squared error ' + fit.mse.toPrecision(3) +
          '. Weighted squared error is plotted below on the same scale for both methods.');
  return {
    point,
    offset: clientX => {
      const r = chart.getBoundingClientRect();
      return Math.max(
          -L,
          Math.min(L, XMIN + ((clientX - r.left) * w / r.width - x0) / (x1 - x0) * (XMAX - XMIN)));
    }
  };
}

function highlight(s) {
  focus = s;
  charts.forEach(z => z.point(s));
  el('detail').textContent = s === null ? 'Hover or tap to compare weighted squared errors.' :
      'Weighted Squared Error at s = ' + fmt(s, 2) + '  ·  Uniform ' +
      sci(results[0].weightedError(s)) + '  ·  Adaptive ' + sci(results[1].weightedError(s));
}

function draw() {
  const n = slider.valueAsNumber;
  el('number').value = n;
  results = [model(n, false), model(n, true)];
  const limit = Math.max(...results.flatMap(z => z.area.map(pt => pt[1])));
  const unit = 10 ** Math.floor(Math.log10(limit));
  const cap = Math.ceil(limit / unit) * unit;
  charts = results.map((r, i) => panel(i ? 'a' : 'u', r, cap));
  const delta = 100 * (1 - results[1].mse / results[0].mse);
  el('gain').textContent =
      'Adaptive MSE ' + Math.abs(delta).toFixed(1) + '% ' + (delta >= 0 ? 'Lower' : 'Higher');
  highlight(focus);
}
['u', 'a'].forEach((key, i) => {
  const c = el(key);
  const inspect = e => {
    if (charts[i]) highlight(charts[i].offset(e.clientX))
  };
  c.addEventListener('pointerdown', inspect);
  c.addEventListener('pointermove', inspect);
  c.addEventListener('pointerleave', () => highlight(null));
  c.addEventListener('pointercancel', () => highlight(null));
});
slider.addEventListener('input', () => {
  focus = null;
  draw();
});
root.querySelector('[data-explorer]').hidden = false;
draw();
let lastW = 0;
new ResizeObserver(items => {
  const w = items[0].contentRect.width;
  if (w !== lastW) {
    lastW = w;
    draw();
  }
}).observe(root);
