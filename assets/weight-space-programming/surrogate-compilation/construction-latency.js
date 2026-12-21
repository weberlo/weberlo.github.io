const svgNS = 'http://www.w3.org/2000/svg';
const versions = { gpt6: 'GPT-6', gpt62: 'GPT-6.2', gpt63: 'GPT-6.3' };

function timing(method) {
  const value = method.construction;
  const amount = method.dollars
    ? '$' + value.toFixed(value < .01 ? 4 : 3)
    : value.toFixed(1) + ' s';
  return amount + ' · ' + method.latency.toFixed(3) + ' µs';
}

function methodsFor(data, scenario, dollars = false) {
  const { gpuHourly, searchGpuSeconds, perMillion } = data.pricing;
  const gpuCost = seconds => seconds * gpuHourly / 3600;
  // Concurrent runs reduce elapsed time, but we pay for every GPU second.
  const search = dollars
    ? gpuCost(scenario === 'given' ? 0 : searchGpuSeconds)
    : data.searchSeconds[scenario];
  const methods = [];
  for (const { key, model, mode, trials } of data.groups) {
    const points = trials.filter(([, , mse]) => mse <= 1e-5).map(([seconds, latency, , tokens]) => {
      // Architecture search already produced the trained checkpoints.
      if (mode === 'trained') {
        const training = dollars ? gpuCost(seconds) : seconds;
        return [scenario === 'given' ? training : search, latency];
      }
      // All requests were short-context. Both arrays use uncached input, cached input,
      // and output (including reasoning), in that order.
      const generation = dollars
        ? tokens.reduce((sum, count, i) => sum + count * perMillion[model][i], 0) / 1e6
        : seconds;
      return [mode === 'fixed' ? generation + search : generation, latency];
    });
    if (!points.length) continue;
    const name = mode === 'trained' ? 'Gradient-Based Training' : versions[model] + (mode === 'free' ? ' Free' : ' Fixed');
    const mean = index => points.reduce((sum, pair) => sum + pair[index], 0) / points.length;
    methods.push({ key, mode, name, trials: points, dollars, construction: mean(0), latency: mean(1) });
  }
  const frontier = methods.filter(a => !methods.some(b =>
    b.construction <= a.construction && b.latency <= a.latency &&
    (b.construction < a.construction || b.latency < a.latency)
  )).sort((a, b) => a.construction - b.construction);
  return { methods, frontier };
}

function svg(parent, tag, attributes, text) {
  const node = document.createElementNS(svgNS, tag);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  if (text) node.textContent = text;
  parent.append(node);
  return node;
}

function drawAxes(root, width, height, dollars) {
  const left = 30;
  const right = width - 24;
  const top = 4;
  const bottom = height - 56;
  // Keep the same scale in both views, including the slowest passing trial.
  const limit = dollars ? 1.25 : 210;
  const x = value => left + (right - left) * value / limit;
  // Reserve one more line when the training label wraps on narrow plots.
  const labelSpace = (width < 400 ? 53 : 40) + (width < 520 ? 18 : 0);
  const lastTick = bottom - labelSpace;
  const y = latency => lastTick - Math.log(latency) / Math.log(40) * (lastTick - top);
  for (let value = 0; value <= limit; value += dollars ? .25 : 30) {
    const px = x(value);
    const text = dollars ? '$' + value.toFixed(2) : String(value);
    svg(root, 'line', { x1: px, x2: px, y1: top, y2: bottom });
    svg(root, 'text', { x: px, y: bottom + 19, 'text-anchor': 'middle' }, text);
  }
  for (const latency of [1, 2, 3, 5, 10, 20, 40]) {
    const py = y(latency);
    svg(root, 'line', { y1: py, y2: py, x1: left, x2: right });
    svg(root, 'text', { x: left - 8, y: py + 4, 'text-anchor': 'end' }, latency);
  }
  svg(root, 'path', { d: `M${left} ${top} V${bottom} H${right}`, class: 'frontier-axis' });
  svg(root, 'text', {
    x: (left + right) / 2, y: height - 6, class: 'frontier-title', 'text-anchor': 'middle',
  }, dollars ? 'Construction Cost (USD)' : 'Construction Time (s)');
  return { x, y };
}

function frontierPath(frontier, { x, y }) {
  const [first, ...rest] = frontier;
  if (!first) return '';
  const path = [`M${x(first.construction)} ${y(first.latency)}`];
  for (const method of rest) {
    path.push(`H${x(method.construction)} V${y(method.latency)}`);
  }
  return path.join(' ');
}

// Put the three 3×64 labels below the fastest trial, keeping them close to
// their markers and leaving space between adjacent labels even on a phone.
function placeLabels(points, scales, width) {
  const lower = [];
  const allTrials = Array.from(points.values()).flatMap(point => point.method.trials);
  const lowestTrial = Math.min(...allTrials.map(([, latency]) => latency));
  const gap = width < 400 ? 4 : 10;
  for (const point of points.values()) {
    const { label, method } = point;
    const w = label.offsetWidth;
    const h = label.offsetHeight;
    const px = scales.x(method.construction);
    const py = scales.y(method.latency);
    if (method.mode === 'free') {
      const left = Math.min(width - w - 3, scales.x(method.dollars ? .55 : 106) + 6);
      // Keep the two shallow-network labels above the cluster of ~2 µs trials.
      const top = method.key === 'gpt6' ? py - h / 2
        : method.key === 'gpt62' ? scales.y(2.9) - 2 * h - 8 : scales.y(2.9) - h;
      Object.assign(point, { left, top, w, h, px, py });
    } else {
      Object.assign(point, { left: px - w / 2, top: scales.y(lowestTrial) + 7, w, h, px, py });
      lower.push(point);
    }
  }
  lower.sort((a, b) => a.px - b.px);
  let edge = 28;
  for (const point of lower) {
    point.left = Math.max(point.left, edge);
    edge = point.left + point.w + gap;
  }
  edge = width - 2;
  for (const point of lower.reverse()) {
    point.left = Math.min(point.left, edge - point.w);
    edge = point.left - gap;
  }
}

function mount(figure, data) {
  const dollars = figure.dataset.metric === 'usd';
  const plot = figure.querySelector('.frontier-plot');
  const detail = figure.querySelector('output');
  const searchCheckbox = figure.querySelector('.frontier-search input');
  const scenario = () => searchCheckbox.checked ? 'parallel' : 'given';
  const root = svg(plot, 'svg', { 'aria-hidden': 'true' });
  const axes = svg(root, 'g', { class: 'frontier-axes' });
  const step = svg(root, 'path', { class: 'frontier-step' });
  const leaders = svg(root, 'g', { class: 'frontier-leaders' });
  const points = new Map();
  let active = null;
  let scales;
  const help = detail.textContent;

  function inspect(key) {
    if (active === key) return;
    active = key;
    drawTrials();
  }

  function hover(target, key) {
    target.addEventListener('pointerenter', event => {
      if (event.pointerType !== 'touch') inspect(key);
    });
    target.addEventListener('pointerleave', event => {
      if (event.pointerType !== 'touch' && active === key) inspect(null);
    });
    target.addEventListener('click', event => {
      if (event.pointerType !== 'mouse') inspect(active === key ? null : key);
    });
  }

  for (const group of methodsFor(data, scenario(), dollars).methods) {
    const label = document.createElement('button');
    label.className = 'frontier-label';
    label.type = 'button';
    label.dataset.mode = group.mode;
    label.setAttribute('aria-pressed', 'false');
    const title = document.createElement('strong');
    const value = document.createElement('span');
    label.append(title, value);
    plot.append(label);
    hover(label, group.key);
    label.addEventListener('focus', () => {
      if (label.matches(':focus-visible')) inspect(group.key);
    });
    label.addEventListener('blur', () => {
      if (active === group.key) inspect(null);
    });
    const dot = svg(root, 'circle', { class: 'frontier-point', 'data-mode': group.mode });
    hover(dot, group.key);
    points.set(group.key, { label, title, value, dot });
  }
  const trials = svg(root, 'g', { class: 'frontier-trials' });

  function drawTrials() {
    trials.replaceChildren();
    for (const [key, point] of points) {
      point.label.setAttribute('aria-pressed', String(key === active));
      point.dot.classList.toggle('is-active', key === active);
    }
    if (!active) {
      detail.textContent = help;
      return;
    }
    const method = points.get(active).method;
    for (const [construction, latency] of method.trials) {
      svg(trials, 'circle', { cx: scales.x(construction), cy: scales.y(latency), r: 3 });
    }
    detail.textContent = `${method.name} · ${timing(method)} · ${method.trials.length} passing trials`;
  }

  function draw() {
    const { width, height } = plot.getBoundingClientRect();
    if (!width) return;
    const mode = scenario();
    const { methods, frontier } = methodsFor(data, mode, dollars);
    axes.replaceChildren();
    leaders.replaceChildren();
    scales = drawAxes(axes, width, height, dollars);
    step.setAttribute('d', frontierPath(frontier, scales));

    for (const method of methods) {
      const point = points.get(method.key);
      point.method = method;
      const { label, title, value, dot } = point;
      const optimal = frontier.includes(method);
      title.textContent = method.mode === 'trained' && width < 520
        ? method.name.replace(' Training', '\nTraining') : method.name;
      value.textContent = width < 400 && method.mode !== 'free'
        ? timing(method).replace(' · ', '\n') : timing(method);
      label.dataset.state = dot.dataset.state = optimal ? 'optimal' : 'dominated';
      label.setAttribute('aria-label', `${method.name}. ${timing(method)}. ${method.trials.length} passing trials. ${optimal ? 'On the Pareto frontier.' : ''}`);
    }
    placeLabels(points, scales, width);
    for (const { label, dot, method, left, top, w, h, px, py } of points.values()) {
      label.style.left = left + 'px';
      label.style.top = top + 'px';
      const endX = Math.max(left + 7, Math.min(left + w - 7, px));
      const endY = Math.max(top + 2, Math.min(top + h - 2, py));
      svg(leaders, 'line', { x1: px, y1: py, x2: endX, y2: endY, 'data-mode': method.mode });
      dot.setAttribute('cx', px);
      dot.setAttribute('cy', py);
      dot.setAttribute('r', width < 360 ? 3.6 : width < 520 ? 4.6 : 6);
    }
    drawTrials();
  }

  searchCheckbox.addEventListener('change', () => {
    active = null;
    draw();
  });
  document.addEventListener('pointerdown', event => {
    if (active && !event.target.closest('.frontier-label, .frontier-point')) inspect(null);
  });
  document.addEventListener('keydown', event => {
    if (event.key === 'Escape') inspect(null);
  });
  new ResizeObserver(draw).observe(plot);
  document.fonts.ready.then(draw);
  draw();
}

for (const figure of document.querySelectorAll('[data-construction-latency]')) {
  fetch(figure.dataset.source)
    .then(response => {
      if (!response.ok) throw new Error('Could not load timing data');
      return response.json();
    })
    .then(data => mount(figure, data))
    .catch(() => { figure.querySelector('output').textContent = 'The timing plot could not load.'; });
}
