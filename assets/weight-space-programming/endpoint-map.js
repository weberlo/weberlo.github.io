import { integrate } from './oscillator-model.js';

// Velocities can reach 3.495 at μ = 1. This scale fits [−4, 4) in a signed
// 16-bit sample. The selected point always uses the full-precision solver.
const precision = 8192;

// Trace half-unit contours by interpolating crossings on the four cell edges.
function drawContours(ctx, values, width, intervals) {
  const size = intervals + 1;
  const lines = new Path2D();
  const zero = new Path2D();
  for (let y = 0; y < intervals; y++) {
    for (let x = 0; x < intervals; x++) {
      const i = y * size + x;
      const a = values[i], b = values[i + 1];
      const c = values[i + size + 1], d = values[i + size];
      const low = Math.min(a, b, c, d), high = Math.max(a, b, c, d);
      for (let k = Math.floor(2 * low) + 1; k <= 2 * high; k++) {
        const level = k / 2;
        const path = k === 0 ? zero : lines;
        let pending = false;
        function cross(px, py) {
          if (pending) path.lineTo(px, py);
          else path.moveTo(px, py);
          pending = !pending;
        }
        if ((a < level) !== (b < level)) cross(x + (level - a) / (b - a), y);
        if ((b < level) !== (c < level)) cross(x + 1, y + (level - b) / (c - b));
        if ((c < level) !== (d < level)) cross(x + (level - d) / (c - d), y + 1);
        if ((d < level) !== (a < level)) cross(x, y + (level - a) / (d - a));
      }
    }
  }
  ctx.save();
  ctx.scale(ctx.canvas.width / intervals, ctx.canvas.height / intervals);
  ctx.strokeStyle = '#1b344c';
  ctx.lineCap = 'round';
  ctx.globalAlpha = 0.35;
  ctx.lineWidth = 0.75 * intervals / width;
  ctx.stroke(lines);
  ctx.globalAlpha = 1;
  ctx.lineWidth = 1.55 * intervals / width;
  ctx.stroke(zero);
  ctx.restore();
}

function makePalette(scale) {
  // One signed scale covers the transients as well as the final endpoints.
  const legend = scale.getContext('2d');
  const ramp = legend.createLinearGradient(0, 0, scale.width, 0);
  const stops = ['#162e5e', '#21558a', '#3988ae', '#7cbccd', '#c0e1e5', '#fbf8ee',
                 '#fadeb7', '#f6ae70', '#e17546', '#ba422b', '#7c2130'];
  stops.forEach((color, i) => ramp.addColorStop(i / (stops.length - 1), color));
  legend.fillStyle = ramp;
  legend.fillRect(0, 0, scale.width, 1);
  return legend.getImageData(0, 0, scale.width, 1).data;
}

// Opposite initial states stay opposite. Cache one trajectory per pair.
function makeGrid(intervals, steps, dt, colors) {
  const size = intervals + 1;
  const cells = size * size;
  const half = (cells + 1) / 2;
  const positions = new Int16Array((steps + 1) * half);
  const velocities = new Int16Array((steps + 1) * half);
  let cachedMu, filled;

  function compute(mu, batch = half) {
    if (cachedMu !== mu) {
      cachedMu = mu;
      filled = 0;
    }
    const end = Math.min(half, filled + batch);
    for (let i = filled; i < end; i++) {
      const x0 = 4 * (i % size) / intervals - 2;
      const v0 = 2 - 4 * Math.floor(i / size) / intervals;
      const path = integrate(mu, x0, v0, steps * dt, dt);
      for (let k = 0, offset = i; k <= steps; k++, offset += half) {
        positions[offset] = Math.round(precision * path.x[k]);
        velocities[offset] = Math.round(precision * path.v[k]);
      }
    }
    filled = end;
    return filled === half;
  }

  const surface = document.createElement('canvas');
  surface.width = surface.height = size;
  const brush = surface.getContext('2d');
  const image = brush.createImageData(size, size);
  const values = new Float64Array(cells);

  function render(ctx, component, step) {
    const frame = component === 0 ? positions : velocities;
    const width = ctx.canvas.getBoundingClientRect().width;
    if (!width) return;
    const pixels = Math.round(width * Math.min(3, window.devicePixelRatio || 1));
    if (ctx.canvas.width !== pixels || ctx.canvas.height !== pixels) {
      ctx.canvas.width = ctx.canvas.height = pixels;
    }

    for (let i = 0; i < half; i++) {
      const initial = component === 0 ? 4 * (i % size) / intervals - 2
                                      : 2 - 4 * Math.floor(i / size) / intervals;
      const value = step ? frame[step * half + i] / precision : initial;
      values[i] = value;
      values[cells - 1 - i] = -value;
    }
    for (let i = 0; i < cells; i++) {
      const unit = Math.max(0, Math.min(1, (values[i] + 3.5) / 7));
      const j = 4 * Math.round(unit * (colors.length / 4 - 1));
      image.data[4 * i] = colors[j];
      image.data[4 * i + 1] = colors[j + 1];
      image.data[4 * i + 2] = colors[j + 2];
      image.data[4 * i + 3] = 255;
    }
    brush.putImageData(image, 0, 0);
    ctx.drawImage(surface, 0.5, 0.5, intervals, intervals, 0, 0, pixels, pixels);
    drawContours(ctx, values, width, intervals);
  }

  return { compute, render };
}

function mount(plot) {
  const fields = [...plot.querySelectorAll('.endpoint-field')];
  const views = fields.map(field => field.querySelector('canvas').getContext('2d'));
  if (views.some(view => !view)) return;
  const colors = makePalette(plot.querySelector('.endpoint-scale canvas'));
  const readouts = plot.querySelectorAll('[data-value]');
  const muInput = plot.querySelector('[data-mu]');
  const muValue = plot.querySelector('[data-mu-value]');
  const inputs = [plot.querySelector('[data-x]'), plot.querySelector('[data-v]')];
  const time = plot.querySelector('[data-time]');
  const play = plot.querySelector('[data-play]');
  const clock = plot.querySelector('[data-clock]');
  const horizon = Number(time.max), dt = Number(time.step);
  const steps = Math.round(horizon / dt);
  const preview = makeGrid(24, steps, dt, colors);
  const full = makeGrid(96, steps, dt, colors);
  let grid, mu, trajectory, refineTimer;
  let step = Math.round(time.valueAsNumber / dt);
  let animation = null;

  function readPoint() {
    const pair = [trajectory.x[step], trajectory.v[step]];
    pair.forEach((value, i) => {
      readouts[i].textContent = (Math.abs(value) < 0.0005 ? 0 : value).toFixed(3);
    });
  }

  function setPoint(x, v) {
    const clamp = z => Math.max(-2, Math.min(2, Math.round(z * 100) / 100));
    const x0 = clamp(x), v0 = clamp(v);
    [x0, v0].forEach((z, i) => {
      if (inputs[i].valueAsNumber !== z) inputs[i].value = z.toFixed(2);
    });
    plot.style.setProperty('--point-x', (x0 + 2) * 25 + '%');
    plot.style.setProperty('--point-v', (2 - v0) * 25 + '%');
    trajectory = integrate(mu, x0, v0, horizon, dt);
    readPoint();
  }

  function draw() {
    views.forEach((ctx, i) => grid.render(ctx, i, step));
    time.value = String(step * dt);
    clock.textContent = (step * dt).toFixed(2) + ' / ' + horizon.toFixed(2);
    readPoint();
  }

  // Keep the same RK4 time step while dragging. Refine the spatial grid in
  // small batches so scrubbing and playback remain responsive.
  function refine() {
    if (full.compute(mu, 192)) {
      grid = full;
      draw();
    } else {
      refineTimer = setTimeout(refine, 0);
    }
  }

  function selectMu() {
    clearTimeout(refineTimer);
    mu = muInput.valueAsNumber;
    muValue.textContent = mu.toFixed(3);
    muInput.setAttribute('aria-valuetext', muValue.textContent);
    preview.compute(mu);
    grid = preview;
    setPoint(trajectory?.x[0] ?? inputs[0].valueAsNumber, trajectory?.v[0] ?? inputs[1].valueAsNumber);
    draw();
    refineTimer = setTimeout(refine, 120);
  }

  function pause() {
    cancelAnimationFrame(animation);
    animation = null;
    play.textContent = 'Play';
  }

  play.addEventListener('click', () => {
    if (animation !== null) return pause();
    if (step === steps) {
      step = 0;
      draw();
    }
    play.textContent = 'Pause';
    const first = step;
    let start;
    function advance(now) {
      start ??= now;
      const next = Math.min(steps, first + Math.round(Math.max(0, now - start) / (1000 * dt)));
      if (next !== step) {
        step = next;
        draw();
      }
      if (step === steps) pause();
      else animation = requestAnimationFrame(advance);
    }
    animation = requestAnimationFrame(advance);
  });

  time.addEventListener('input', () => {
    pause();
    step = Math.round(time.valueAsNumber / dt);
    draw();
  });
  muInput.addEventListener('input', selectMu);
  inputs.forEach(input => {
    input.addEventListener('input', () => {
      if (inputs.every(el => el.validity.valid && Number.isFinite(el.valueAsNumber))) {
        setPoint(inputs[0].valueAsNumber, inputs[1].valueAsNumber);
      }
    });
    input.addEventListener('change', () => {
      setPoint(Number.isFinite(inputs[0].valueAsNumber) ? inputs[0].valueAsNumber : trajectory.x[0],
               Number.isFinite(inputs[1].valueAsNumber) ? inputs[1].valueAsNumber : trajectory.v[0]);
    });
  });

  for (const field of fields) {
    function pick(event) {
      const box = field.getBoundingClientRect();
      setPoint(4 * (event.clientX - box.left) / box.width - 2,
               2 - 4 * (event.clientY - box.top) / box.height);
    }
    field.addEventListener('pointerdown', event => {
      if (!event.isPrimary || event.button !== 0) return;
      field.setPointerCapture(event.pointerId);
      pick(event);
    });
    field.addEventListener('pointermove', event => {
      if (field.hasPointerCapture(event.pointerId)) pick(event);
    });
  }
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) pause();
  });
  plot.hidden = false;
  selectMu();
  plot.closest('figure').querySelector('[data-oscillator-fallback]').hidden = true;
  new ResizeObserver(draw).observe(fields[0]);
}

document.querySelectorAll('[data-endpoint-map]').forEach(mount);
