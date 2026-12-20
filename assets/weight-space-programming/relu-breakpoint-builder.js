const root = document.getElementById('relu-breakpoint-builder');
const get = id => root.querySelector('#rbb-' + id);
const chart = get('chart'), add = get('plus'), remove = get('minus');
// Initial affine term 2s. Every pair gives a threshold and a signed slope change.
const neurons = [[1, -3], [1.5, 4], [2, -5], [2.5, 4]];
const blue = 'var(--rbb-blue)', orange = 'var(--rbb-orange)', ink = 'var(--rbb-ink)',
      muted = 'var(--rbb-sub)', rule = 'var(--rbb-axis)', grid = 'var(--rbb-grid)', back = '#fff';
let count = 1;
const value = (s, n) =>
    neurons.slice(0, n).reduce((y, [r, c]) => y + c * Math.max(0, s - r), 2 * s);
const slope = n => neurons.slice(0, n).reduce((v, [r, c]) => v + c, 2);
const num = (x, sign = true) => (x > 0 && sign ? '+' : '') + String(x).replace('-', '−');

function node(tag, attrs, text) {
  const child = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === 'tooltip') {
      const tip = document.createElementNS('http://www.w3.org/2000/svg', 'title');
      tip.textContent = v;
      child.appendChild(tip);
    } else
      child.setAttribute(k, v);
  }
  if (text !== undefined) child.textContent = text;
  chart.appendChild(child);
  return child;
}

function draw() {
  const w = Math.max(240, Math.round(chart.getBoundingClientRect().width));
  const left = 28, right = w - 24, top = 32, bottom = top + Math.min(304, Math.max(214, w * .425));
  const X = s => left + s * (right - left) / 3, Y = h => bottom - h * (bottom - top) / 6;
  const line = (x1, y1, x2, y2, c = grid, thick = 1, dash = 'none') =>
      node('line', {x1, y1, x2, y2, stroke: c, 'stroke-width': thick, 'stroke-dasharray': dash});
  const label = (x, y, txt, align = 'middle', color = muted) =>
      node('text', {x, y, 'text-anchor': align, fill: color, 'dominant-baseline': 'central'}, txt);
  function curve(points, color, thick, dash = 'none') {
    return node('path', {
      d: points.map(([s, h], i) => (i ? 'L' : 'M') + X(s) + ' ' + Y(h)).join(''),
      fill: 'none',
      stroke: color,
      'stroke-width': thick,
      'stroke-dasharray': dash,
      'stroke-linejoin': 'round',
      'stroke-linecap': 'round'
    });
  }
  chart.setAttribute('viewBox', '0 0 ' + w + ' ' + (bottom + 43));
  chart.setAttribute('height', bottom + 43);
  chart.replaceChildren();
  const [r, c] = count ? neurons[count - 1] : [null, 0];
  const old = slope(Math.max(0, count - 1)), current = slope(count);
  for (let j = 0; j <= 6; j++) {
    const x = j / 2;
    line(X(x), top, X(x), bottom, j === 0 ? rule : grid);
    line(left, Y(j), right, Y(j), j === 0 ? rule : grid);
    label(left - 10, Y(j), j, 'end');
    const tick = label(X(x), bottom + 17, x, 'middle', x === r ? orange : muted);
    if (x === r) tick.setAttribute('font-weight', '600');
  }
  label(left, top - 16, 'Output', 'start', ink);
  label(right + 16, bottom + 17, 's', 'middle', ink).setAttribute('font-style', 'italic');
  if (count) {
    const pivot = value(r, count), previousEnd = value(3, count - 1), end = value(3, count);
    node('polygon', {
      points: [[X(r), Y(pivot)], [right, Y(previousEnd)], [right, Y(end)]]
                  .map(pt => pt.join(','))
                  .join(' '),
      fill: orange,
      'fill-opacity': .18
    });
    line(X(r), top, X(r), bottom, orange, 1.2, '3 4');
    label(X(r), top - 16, w > 440 ? 'New Breakpoint' : 'New', 'middle', orange)
        .setAttribute('font-weight', '500');
    // The dashed continuation is exactly the result before the latest change in slope.
    curve([[r, pivot], [3, previousEnd]], muted, 2, '6 5');
    node('circle', {
      cx: right,
      cy: Y(previousEnd),
      r: 3.6,
      fill: back,
      stroke: muted,
      'stroke-width': 1.6,
      tooltip: 'Previous output at s = 3  ·  ' + num(previousEnd, false)
    });
    // The vertical distance between the two lines equals the newest weighted ReLU.
    const s = r + .82 * (3 - r), y0 = Y(value(s, count - 1)), y1 = Y(value(s, count));
    const dir = Math.sign(y1 - y0);
    const x = X(s), width = Math.min(4, (right - X(r)) * .12);
    line(x, y0, x, y1, orange, 1.7);
    line(x - width, y0, x + width, y0, orange, 1.5);
    node('polygon', {
      points: [[x, y1], [x - width, y1 - dir * 7], [x + width, y1 - dir * 7]]
                  .map(p => p.join(','))
                  .join(' '),
      fill: orange,
      tooltip: 'Change at s = ' + s.toFixed(2) + '  ·  ' +
          num(+(value(s, count) - value(s, count - 1)).toFixed(2))
    });
  }
  const xs = [0, ...neurons.slice(0, count).map(p => p[0]), 3];
  curve(xs.map(s => [s, value(s, count)]), blue, 2.8);
  for (let i = 0; i < count; i++) {
    const [s, change] = neurons[i], newest = i === count - 1;
    node('circle', {
      cx: X(s),
      cy: Y(value(s, count)),
      r: newest ? 5.6 : 4,
      stroke: back,
      'stroke-width': 1.6,
      fill: newest ? orange : blue,
      tooltip: 'Neuron ' + (i + 1) + ' · Breakpoint ' + s + ' · Slope ' + num(slope(i)) + ' → ' +
          num(slope(i + 1))
    });
  }
  node('circle', {
    cx: right,
    cy: Y(value(3, count)),
    r: 3.8,
    fill: blue,
    stroke: back,
    'stroke-width': 1.1,
    tooltip: 'Current output at s = 3  ·  ' + num(value(3, count), false)
  });
  get('number').textContent = count;
  get('at').value = count ? r : '—';
  get('bias').value = count ? num(-r) : '—';
  get('weight').value = count ? num(c) : '—';
  get('slope').value = count ? num(old) + ' → ' + num(current) : num(current);
  get('current').textContent = count ? 'Current Output' : 'Initial Line';
  get('prior-key').style.visibility = get('delta-key').style.visibility =
      count ? 'visible' : 'hidden';
  remove.disabled = count === 0;
  add.disabled = count === neurons.length;
  chart.setAttribute(
      'aria-label',
      count ? 'After ' + count + ' added neurons the newest breakpoint is at ' + r +
              '. The line to its left is unchanged. The slope changes from ' + old + ' to ' +
              current + '.' :
              'The initial line has slope 2 and intercept zero.');
}

function step(delta) {
  count = Math.max(0, Math.min(neurons.length, count + delta));
  draw();
}
add.addEventListener('click', () => step(1));
remove.addEventListener('click', () => step(-1));
root.querySelector('[data-explorer]').hidden = false;
draw();
let lastWidth = 0;
new ResizeObserver(([entry]) => {
  if (lastWidth !== entry.contentRect.width) {
    lastWidth = entry.contentRect.width;
    draw();
  }
}).observe(root);
