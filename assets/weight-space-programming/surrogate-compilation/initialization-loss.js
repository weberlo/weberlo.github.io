const figure = document.getElementById('initialization-loss');
const select = figure.querySelector('select');
const plot = figure.querySelector('.loss-plot');
const svg = plot.querySelector('svg');
const instructions = figure.querySelector('#loss-instructions');
const methods = ['astra', 'random'];
const epochFormat = new Intl.NumberFormat('en-US');

function exponent(n) {
  return String(n).split('').map(c => c === '-' ? '⁻' : '⁰¹²³⁴⁵⁶⁷⁸⁹'[c]).join('');
}

function formatMSE(n) {
  const [coefficient, power] = n.toExponential(2).split('e');
  return Number(power) ? coefficient + ' × 10' + exponent(Number(power)) : coefficient;
}

function add(parent, tag, attrs, text) {
  const el = document.createElementNS(svg.namespaceURI, tag);
  for (const [name, value] of Object.entries(attrs)) el.setAttribute(name, value);
  if (text) el.textContent = text;
  parent.append(el);
  return el;
}

function start(data) {
  // The JSON stores MSE in trillionths, with one value for each epoch including zero.
  const last = data.epochs;
  const loss = key => figure.querySelector('[data-start="' + key + '"]');
  const input = figure.querySelector('input');
  let pinned = last;
  let epoch = last;
  let locate, update;

  function draw() {
    const width = plot.clientWidth, height = plot.clientHeight;
    if (!width || !height) return;
    const left = 41, right = width - 19, top = 14, bottom = height - 55;
    // Leave one short linear segment for the point before the first optimizer step.
    const offset = .54;
    const spacing = (right - left) / (offset + Math.log10(last));
    const x = e => left + (e === 0 ? 0 : spacing * (offset + Math.log10(e)));
    const y = value => top + (bottom - top) * (1 - Math.log10(value / data.scale)) / 7;
    locate = px => {
      const u = (px - left) / spacing;
      return u < offset / 2 ? 0 : Math.min(last, Math.round(10 ** (u - offset)));
    };
    svg.replaceChildren();
    const axes = add(svg, 'g', {'text-anchor': 'middle'});
    for (const e of [0, 1, 10, 100, 1000, last]) {
      add(axes, 'line', {x1:x(e), x2:x(e), y1:top, y2:bottom, stroke:'var(--grid)'});
      add(axes, 'text', {x:x(e), y:bottom + 20}, epochFormat.format(e));
    }
    add(axes, 'text', {x:(left + right) / 2, y:height - 7, class:'loss-axis-title'}, 'Epoch');
    for (let p = -6; p <= 1; p++) {
      const pos = y(10 ** p * data.scale);
      const style = p === -5 ? {stroke:'#727980', 'stroke-dasharray':'5 4'} : {stroke:'var(--grid)'};
      add(axes, 'line', {x1:left, x2:right, y1:pos, y2:pos, ...style});
      add(axes, 'text', {x:left - 8, y:pos + 4, 'text-anchor':'end'}, '10' + exponent(p));
    }
    const target = y(1e-5 * data.scale);
    add(axes, 'text', {x:left + 9, y:target + 18, 'text-anchor':'start'}, 'Target');
    const band = add(svg, 'g', {opacity:'.15'});
    const lines = add(svg, 'g', {fill:'none', 'stroke-linejoin':'round'});
    const cursor = add(svg, 'line', {y1:top, y2:bottom, stroke:'#536473', 'stroke-dasharray':'2 3'});
    const xs = Array.from({length:last + 1}, (_, i) => x(i).toFixed(2));
    const points = values => values.map((v,i) => xs[i] + ',' + y(v).toFixed(2));
    const series = methods.map(key => {
      const rate = select.value === 'best' ? String(data.best[key]) : select.value;
      const {mean, min, max} = data.series[key][rate];
      const color = 'var(--' + key + ')';
      const label = loss(key);
      label.querySelector('small').textContent = '(' + rate + ')';
      add(band, 'polygon', {points:points(min).concat(points(max).reverse()).join(' '), fill:color});
      add(lines, 'polyline', {points:points(mean).join(' '), stroke:color, 'stroke-width':1.25, opacity:'.86'});
      add(lines, 'circle', {cx:left, cy:y(mean[0]), r:3, fill:color});
      const dot = add(svg, 'circle', {r:4, fill:color, stroke:'white', 'stroke-width':1.25});
      return {mean, dot, readout:label.querySelector('strong'), rate};
    });
    update = next => {
      epoch = Math.min(last, Math.max(0, next));
      const pos = x(epoch);
      if (document.activeElement !== input) input.value = epoch;
      cursor.setAttribute('x1', pos);
      cursor.setAttribute('x2', pos);
      cursor.setAttribute('opacity', epoch === last ? 0 : .85);
      for (const {mean, dot, readout} of series) {
        dot.setAttribute('cx', pos);
        dot.setAttribute('cy', y(mean[epoch]));
        readout.textContent = formatMSE(mean[epoch] / data.scale);
      }
      plot.setAttribute('aria-valuenow', epoch);
      plot.setAttribute('aria-valuetext', 'Epoch ' + epoch + '. ' + series.map(({mean, rate}, i) =>
        (i ? 'Random' : 'GPT-6.3 Astra') + ' at ' + rate + ', test MSE ' +
        (mean[epoch] / data.scale).toExponential(2)).join('. '));
    };
    update(epoch);
  }

  select.value = 'best';
  select.disabled = false;
  select.addEventListener('change', draw);
  draw();
  new ResizeObserver(draw).observe(plot);
  function inspect(event) {
    if (!locate || document.activeElement === input) return;
    const next = locate(event.clientX - plot.getBoundingClientRect().left);
    if (next !== epoch) update(next);
  }
  plot.addEventListener('pointerdown', event => {
    input.blur();
    inspect(event);
    pinned = epoch;
  });
  plot.addEventListener('pointermove', event => {
    inspect(event);
    if (event.pointerType === 'touch') pinned = epoch;
  });
  plot.addEventListener('pointerleave', event => {
    if (event.pointerType === 'mouse' && update) update(pinned);
  });
  plot.addEventListener('keydown', event => {
    const steps = {ArrowRight:1, ArrowUp:1, ArrowLeft:-1, ArrowDown:-1, PageUp:100,
                   PageDown:-100, Home:-last, End:last};
    if (!Object.hasOwn(steps, event.key) || !update) return;
    event.preventDefault();
    update(epoch + steps[event.key]);
    pinned = epoch;
  });

  input.disabled = false;
  input.addEventListener('focus', () => input.select());
  input.addEventListener('input', () => {
    if (!Number.isInteger(input.valueAsNumber) || !input.validity.valid) return;
    pinned = input.valueAsNumber;
    update(pinned);
  });
  input.addEventListener('blur', () => { input.value = pinned; });
  input.addEventListener('keydown', event => {
    if (event.key === 'Enter') input.blur();
  });
}

async function load() {
  try {
    const response = await fetch(figure.dataset.source);
    if (!response.ok) throw new Error('Missing epoch data');
    start(await response.json());
  } catch (error) {
    console.error(error);
    plot.hidden = true;
    select.disabled = true;
    select.closest('label').hidden = true;
    instructions.textContent = 'The chart could not load. The final means for the best rates are shown above.';
  }
}

const observer = new IntersectionObserver(entries => {
  if (entries.some(entry => entry.isIntersecting)) {
    observer.disconnect();
    load();
  }
}, {rootMargin:'900px'});
observer.observe(figure);
