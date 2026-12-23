import { COLORS, MUS, integrate, sample } from './oscillator-model.js';

// Fixed axes keep dragging and comparisons stable across the initial-state domain.
const PHASE_LIMITS = { x: 3, v: 3.5 };
const INITIAL_STATE_LIMIT = 2;

const plot = document.querySelector('[data-oscillator]');
const canvas = plot.querySelector('canvas');
const ctx = canvas.getContext('2d');

if (ctx) {
  mountOscillator(plot, canvas, ctx);
}

function mountOscillator(plot, canvas, ctx) {
  const timeInput = plot.querySelector('[data-time]');
  const clock = plot.querySelector('[data-clock]');
  const playButton = plot.querySelector('[data-play]');
  const horizon = Number(timeInput.max);
  const startMarker = plot.querySelector('[data-start]');
  const startX = plot.querySelector('[data-start-x]');
  const startV = plot.querySelector('[data-start-v]');
  let x0 = 1.5;
  let v0 = 0;
  // The sparse-network draft keeps the five-trajectory comparison.
  const muInput = plot.querySelector('[data-mu]');
  const muValue = plot.querySelector('[data-mu-value]');
  const legend = muInput ? null : buildLegend(plot.querySelector('[data-instances]'), draw);
  let trajectories = simulate();
  const labelFont = `12px ${getComputedStyle(plot).fontFamily}`;
  let time = 0;
  let frame = null;
  let drag = null;

  function simulate() {
    if (!muInput) return MUS.map(mu => integrate(mu, x0, v0, horizon));
    const mu = muInput.valueAsNumber;
    muValue.textContent = mu.toFixed(3);
    muInput.setAttribute('aria-valuetext', muValue.textContent);
    return [integrate(mu, x0, v0, horizon)];
  }

  muInput?.addEventListener('input', () => {
    trajectories = simulate();
    draw();
  });

  function draw() {
    const { width, height } = canvas.getBoundingClientRect();
    const scale = Math.min(window.devicePixelRatio || 1, 2);
    const pixelWidth = Math.round(width * scale);
    const pixelHeight = Math.round(height * scale);
    if (canvas.width !== pixelWidth || canvas.height !== pixelHeight) {
      canvas.width = pixelWidth;
      canvas.height = pixelHeight;
    }

    ctx.setTransform(scale, 0, 0, scale, 0, 0);
    ctx.clearRect(0, 0, width, height);
    const { box, X, Y } = phaseCoordinates(width, height);
    startMarker.style.left = `${X(x0)}px`;
    startMarker.style.top = `${Y(v0)}px`;
    ctx.font = labelFont;
    drawGrid(ctx, box, PHASE_LIMITS, X, Y);

    ctx.save();
    ctx.beginPath();
    ctx.rect(box.left, box.top, box.width, box.height);
    ctx.clip();
    drawFlowField(ctx, box, PHASE_LIMITS, X, Y, muInput ? trajectories[0].mu : MUS[2]);
    drawStartingDomain(ctx, X, Y);

    trajectories.forEach((trajectory, index) => {
      if (legend && legend[index].getAttribute('aria-pressed') === 'false') {
        return;
      }
      const color = muInput ? COLORS[1] : COLORS[index];
      drawCurve(ctx, trajectory, X, Y, horizon, color, muInput ? 0.65 : 0.32, 1.5);
      drawCurve(ctx, trajectory, X, Y, time, color, 1, 2);
      drawEndpoint(ctx, X(trajectory.x[trajectory.n]), Y(trajectory.v[trajectory.n]), color);
      const [x, v] = sample(trajectory, time);
      const px = X(x);
      const py = Y(v);
      ctx.beginPath();
      ctx.arc(px, py, 4, 0, 2 * Math.PI);
      ctx.fillStyle = color;
      ctx.fill();
      ctx.strokeStyle = '#fff';
      ctx.lineWidth = 1;
      ctx.stroke();
    });

    ctx.restore();
  }

  function setInitialState(x, v) {
    const nextX = initialCoordinate(x);
    const nextV = initialCoordinate(v);
    if (nextX === x0 && nextV === v0) return;

    x0 = nextX;
    v0 = nextV;
    trajectories = simulate();
    startX.textContent = x0.toFixed(2);
    startV.textContent = v0.toFixed(2);
    draw();
  }

  function dragStartTo(event) {
    const rect = canvas.getBoundingClientRect();
    const { toState } = phaseCoordinates(rect.width, rect.height);
    const [x, v] = toState(
      event.clientX - rect.left - drag.offsetX,
      event.clientY - rect.top - drag.offsetY,
    );
    setInitialState(x, v);
  }

  startMarker.addEventListener('pointerdown', event => {
    if (event.button !== 0 || drag) return;

    const marker = startMarker.getBoundingClientRect();
    drag = {
      pointerId: event.pointerId,
      offsetX: event.clientX - (marker.left + marker.width / 2),
      offsetY: event.clientY - (marker.top + marker.height / 2),
    };
    startMarker.setPointerCapture(event.pointerId);
    pause();
  });
  startMarker.addEventListener('pointermove', event => {
    if (event.pointerId === drag?.pointerId) dragStartTo(event);
  });
  startMarker.addEventListener('pointerup', event => {
    if (event.pointerId === drag?.pointerId) dragStartTo(event);
  });
  startMarker.addEventListener('lostpointercapture', event => {
    if (event.pointerId === drag?.pointerId) drag = null;
  });

  function setTime(value) {
    time = value;
    timeInput.value = String(time);
    clock.textContent = time.toFixed(2) + ' / ' + horizon.toFixed(2);
    draw();
  }

  function pause() {
    cancelAnimationFrame(frame);
    frame = null;
    playButton.textContent = 'Play';
  }

  function play() {
    const initialTime = time < horizon ? time : 0;
    const startedAt = performance.now();
    playButton.textContent = 'Pause';
    function advance(now) {
      setTime(Math.min(horizon, initialTime + Math.max(0, now - startedAt) / 1000));
      if (time < horizon) {
        frame = requestAnimationFrame(advance);
      } else {
        pause();
      }
    }
    frame = requestAnimationFrame(advance);
  }

  playButton.addEventListener('click', () => {
    if (frame === null) {
      play();
    } else {
      pause();
    }
  });
  timeInput.addEventListener('input', () => {
    const selectedTime = Number(timeInput.value);
    pause();
    setTime(selectedTime);
  });
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) {
      pause();
    }
  });

  plot.hidden = false;
  if (legend) typesetLegend(legend);
  plot.closest('figure').querySelector('[data-oscillator-fallback]').hidden = true;
  new ResizeObserver(draw).observe(canvas);
  setTime(Number(timeInput.value));
  document.fonts?.ready.then(draw);
}

function buildLegend(container, draw) {
  return MUS.map((mu, index) => {
    const label = 'μ = ' + mu.toFixed(3);
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = label;
    button.setAttribute('aria-label', 'Show trajectory for μ = ' + mu.toFixed(3));
    button.setAttribute('aria-pressed', 'true');
    button.style.setProperty('--trajectory-color', COLORS[index]);
    button.addEventListener('click', () => {
      button.setAttribute('aria-pressed', String(button.getAttribute('aria-pressed') === 'false'));
      draw();
    });
    container.append(button);
    return button;
  });
}

function typesetLegend(labels) {
  const render = () => {
    const mathJax = window.MathJax;
    mathJax?.startup?.promise.then(() => {
      labels.forEach((button, index) => {
        button.replaceChildren(mathJax.tex2svg('\\mu = ' + MUS[index].toFixed(3), { display: false }));
      });
    });
  };

  if (window.MathJax?.startup?.promise) {
    render();
  } else {
    document.getElementById('post-mathjax')?.addEventListener('load', render, { once: true });
  }
}

function phaseCoordinates(width, height) {
  const box = { left: 42, top: 27, width: width - 57, height: height - 72 };
  const scaleX = box.width / (2 * PHASE_LIMITS.x);
  const scaleV = box.height / (2 * PHASE_LIMITS.v);
  return {
    box,
    X: x => box.left + (x + PHASE_LIMITS.x) * scaleX,
    Y: v => box.top + (PHASE_LIMITS.v - v) * scaleV,
    toState: (px, py) => [
      (px - box.left) / scaleX - PHASE_LIMITS.x,
      PHASE_LIMITS.v - (py - box.top) / scaleV,
    ],
  };
}

function initialCoordinate(value) {
  const clamped = Math.max(-INITIAL_STATE_LIMIT, Math.min(INITIAL_STATE_LIMIT, value));
  return Math.round(clamped * 100) / 100;
}

function drawGrid(ctx, box, limits, X, Y) {
  ctx.lineWidth = 1;
  ctx.fillStyle = '#445366';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';
  for (let x = Math.ceil(-limits.x); x <= limits.x; x++) {
    ctx.strokeStyle = x === 0 ? '#a4b5c6' : '#dce5ee';
    ctx.beginPath();
    ctx.moveTo(X(x), box.top);
    ctx.lineTo(X(x), box.top + box.height);
    ctx.stroke();
    ctx.fillText(x, X(x), box.top + box.height + 8);
  }

  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  for (let v = Math.ceil(-limits.v); v <= limits.v; v++) {
    ctx.strokeStyle = v === 0 ? '#a4b5c6' : '#dce5ee';
    ctx.beginPath();
    ctx.moveTo(box.left, Y(v));
    ctx.lineTo(box.left + box.width, Y(v));
    ctx.stroke();
    ctx.fillText(v, box.left - 8, Y(v));
  }

}

function drawFlowField(ctx, box, limits, X, Y, mu) {
  ctx.strokeStyle = '#91a4b7';
  ctx.lineWidth = 0.8;
  ctx.beginPath();
  for (let x = -limits.x + 0.15; x < limits.x; x += 0.4) {
    for (let v = -limits.v + 0.15; v < limits.v; v += 0.5) {
      const acceleration = -x + mu * (1 - x * x) * v;
      const dx = v * box.width / (2 * limits.x);
      const dy = -acceleration * box.height / (2 * limits.v);
      const length = Math.hypot(dx, dy);
      if (length < 1e-10) {
        continue;
      }
      const u = dx / length;
      const w = dy / length;
      const tipX = X(x) + 4.5 * u;
      const tipY = Y(v) + 4.5 * w;
      ctx.moveTo(X(x) - 4.5 * u, Y(v) - 4.5 * w);
      ctx.lineTo(tipX, tipY);
      ctx.moveTo(tipX - 3 * u - 2 * w, tipY - 3 * w + 2 * u);
      ctx.lineTo(tipX, tipY);
      ctx.lineTo(tipX - 3 * u + 2 * w, tipY - 3 * w - 2 * u);
    }
  }
  ctx.stroke();
}

function drawStartingDomain(ctx, X, Y) {
  const left = X(-INITIAL_STATE_LIMIT);
  const top = Y(INITIAL_STATE_LIMIT);
  const width = X(INITIAL_STATE_LIMIT) - left;
  const height = Y(-INITIAL_STATE_LIMIT) - top;
  ctx.fillStyle = '#4183c40a';
  ctx.fillRect(left, top, width, height);
  ctx.strokeStyle = '#70869b';
  ctx.lineWidth = 1;
  ctx.setLineDash([4, 5]);
  ctx.strokeRect(left, top, width, height);
  ctx.setLineDash([]);
}

function drawCurve(ctx, trajectory, X, Y, time, color, opacity, width) {
  ctx.strokeStyle = color;
  ctx.globalAlpha = opacity;
  ctx.lineWidth = width;
  ctx.lineJoin = 'round';
  ctx.lineCap = 'round';
  ctx.beginPath();
  ctx.moveTo(X(trajectory.x[0]), Y(trajectory.v[0]));
  const stop = Math.min(trajectory.n, Math.floor(time / trajectory.h));
  for (let index = 1; index <= stop; index++) {
    ctx.lineTo(X(trajectory.x[index]), Y(trajectory.v[index]));
  }
  const [x, v] = sample(trajectory, time);
  ctx.lineTo(X(x), Y(v));
  ctx.stroke();
  ctx.globalAlpha = 1;
}

function drawEndpoint(ctx, x, y, color) {
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.4;
  ctx.beginPath();
  ctx.moveTo(x, y - 4);
  ctx.lineTo(x + 4, y);
  ctx.lineTo(x, y + 4);
  ctx.lineTo(x - 4, y);
  ctx.closePath();
  ctx.stroke();
}
