import { formula, onMathReady, svgFormula } from "./figure-math.js";

(() => {
  const root = document.getElementById("two-relu-hinges");
  const canvas = root.querySelector("canvas");
  const ctx = canvas.getContext("2d");
  const inputAxis = root.querySelector(".hinge-input-axis");
  if (!ctx) return;
  const controls = [...root.querySelectorAll("input[data-setting]")];
  const network = root.querySelector("[data-network]");
  const weights = [...network.querySelectorAll("[data-weight]")];
  const handles = [...root.querySelectorAll("[data-handle]")];
  const displays = Object.fromEntries([...root.querySelectorAll("[data-value]")].map(el => [el.dataset.value, el]));
  const inks = [...root.querySelectorAll("[data-ink]")];
  const slopeReadout = root.querySelector("[data-slope]");
  const announcement = root.querySelector("[data-announcement]");
  const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)");
  const leftX = -4;
  const rightX = 4;
  const knotLimit = 3;
  const knots = { knot1: -1.5, knot2: 1 };
  let plotX;
  let drag = null;
  let frame = 0;

  function readControls() {
    return {
      ...knots,
      ...Object.fromEntries(controls.map(el => [el.dataset.setting, el.valueAsNumber])),
    };
  }

  let drawn = readControls();

  function format(number, decimals, signed = false) {
    const rounded = Number(number.toFixed(decimals));
    const prefix = rounded < 0 ? "−" : rounded > 0 && signed ? "+" : "";
    return prefix + Math.abs(rounded).toFixed(decimals);
  }

  function parts({ knot1, slope1, knot2, slope2 }) {
    return [{ knot: knot1, slope: slope1 }, { knot: knot2, slope: slope2 }];
  }

  function activeSlopeSummary(values) {
    const [first, second] = parts(values).sort((a, b) => a.knot - b.knot);
    const total = first.slope + second.slope;
    return first.knot === second.knot ? [0, total] : [0, first.slope, total];
  }

  function updateReadout(values) {
    for (const key of Object.keys(displays)) {
      displays[key].textContent = format(values[key], 1, key.startsWith("slope"));
    }
    for (const label of weights) {
      const value = format(values[label.dataset.weight], 1, true);
      svgFormula(label, "\\times " + value, "× " + value);
    }
    handles.forEach((handle, index) => {
      const knot = format(values[handle.dataset.handle], 1);
      handle.setAttribute("aria-label", "Hinge " + (index + 1) + " knot at " + knot);
    });
    const slopes = activeSlopeSummary(values)
      .map(value => format(value, Number.isInteger(Math.round(value * 10) / 10) ? 0 : 1, true));
    formula(slopeReadout, slopes.join(" \\to "), slopes.join(" → "));
    slopeReadout.setAttribute("aria-label", slopes.join(", then "));
  }

  function hinge(x, { knot, slope }) {
    return slope * Math.max(0, x - knot);
  }

  function layoutNetwork() {
    const { width, height } = network.getBoundingClientRect();
    const nodes = [...network.querySelectorAll("[data-neuron]")];
    const labelWidths = nodes.map(node => node.querySelector(".hinge-neuron-name").getBBox().width);
    const inputX = Math.max(36 + Math.max(labelWidths[0], labelWidths[1]), width * .22);
    const outputX = Math.min(width - 36 - labelWidths[2], width * .78);
    const middleY = height / 2;
    const yPositions = [middleY - 33, middleY + 33];
    nodes[2].setAttribute("transform", "translate(" + outputX + " " + middleY + ")");
    yPositions.forEach((y, index) => {
      const key = "slope" + (index + 1);
      const line = network.querySelector('[data-connection="' + key + '"]');
      const startX = inputX + 22;
      const endX = outputX - 21;
      const side = index === 0 ? -1 : 1;
      const endY = middleY + side * 9;
      for (const [attribute, value] of Object.entries({ x1: startX, y1: y, x2: endX, y2: endY })) {
        line.setAttribute(attribute, value);
      }
      nodes[index].setAttribute("transform", "translate(" + inputX + " " + y + ")");
      const x = (startX + endX) / 2, labelY = (y + endY) / 2 + side * 13;
      weights[index].setAttribute("transform", "translate(" + x + " " + labelY + ")");
    });
  }

  function markKnot(x, y, label, color, surface, font) {
    ctx.beginPath();
    ctx.arc(x, y, 11, 0, Math.PI * 2);
    ctx.fillStyle = surface;
    ctx.fill();
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.stroke();
    ctx.fillStyle = color;
    ctx.font = font;
    ctx.textAlign = "left";
    ctx.textBaseline = "alphabetic";
    // Center the painted glyph inside the circle independently of the font baseline.
    const glyph = ctx.measureText(label);
    ctx.fillText(
      label,
      x + (glyph.actualBoundingBoxLeft - glyph.actualBoundingBoxRight) / 2,
      y + (glyph.actualBoundingBoxAscent - glyph.actualBoundingBoxDescent) / 2,
    );
  }

  function draw(values) {
    drawn = values;
    const hinges = parts(values);
    const xs = [leftX, values.knot1, values.knot2, rightX].sort((a, b) => a - b);
    const single = hinges.map(part => xs.map(x => hinge(x, part)));
    const sum = xs.map((_, index) => single[0][index] + single[1][index]);
    const results = [...single[0], ...single[1], ...sum];
    const low = Math.min(-3, ...results) - .25;
    const high = Math.max(5, ...results) + .25;
    const step = [1, 2, 3, 4, 6, 8].find(tick => (high - low) / tick <= 7) || 10;
    const minY = Math.floor(low / step) * step;
    const maxY = Math.ceil(high / step) * step;
    const { width, height } = canvas.getBoundingClientRect();
    if (width < 100 || height < 100) return;
    const ink = Object.fromEntries(inks.map(el => [el.dataset.ink, getComputedStyle(el).color]));
    const fontFamily = getComputedStyle(root).fontFamily;
    const fontSize = Math.max(11, parseFloat(getComputedStyle(root).fontSize) * .86);
    const ratio = Math.min(window.devicePixelRatio || 1, 3);
    const pixelWidth = Math.round(width * ratio);
    const pixelHeight = Math.round(height * ratio);
    if (canvas.width !== pixelWidth || canvas.height !== pixelHeight) {
      canvas.width = pixelWidth;
      canvas.height = pixelHeight;
    }
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.clearRect(0, 0, width, height);
    ctx.font = fontSize + "px " + fontFamily;
    const plot = {
      left: 17 + ctx.measureText("−24").width,
      right: width - 16,
      top: fontSize + 11,
      bottom: height - fontSize * 2 - 16,
    };
    plotX = plot;
    const xPixel = x => plot.left + (x - leftX) / (rightX - leftX) * (plot.right - plot.left);
    const yPixel = y => plot.bottom - (y - minY) / (maxY - minY) * (plot.bottom - plot.top);

    function segment(x1, y1, x2, y2, color) {
      ctx.strokeStyle = color;
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();
    }

    ctx.lineWidth = 1;
    ctx.lineCap = "butt";
    ctx.setLineDash([]);
    ctx.fillStyle = ink.labels;
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (let y = minY; y <= maxY; y += step) {
      const py = yPixel(y);
      segment(plot.left, py, plot.right, py, ink.grid);
      ctx.fillText(format(y, 0), plot.left - 8, py);
    }
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (let x = leftX; x <= rightX; x += width < 460 ? 2 : 1) {
      const px = xPixel(x);
      segment(px, plot.top, px, plot.bottom, ink.grid);
      ctx.fillText(format(x, 0), px, plot.bottom + 7);
    }
    ctx.textAlign = "left";
    ctx.fillText("Output", plot.left, 0);
    inputAxis.style.left = (plot.left + plot.right) / 2 + "px";

    function trace(series, color, weight) {
      ctx.strokeStyle = color;
      ctx.lineWidth = weight;
      ctx.lineJoin = "round";
      ctx.lineCap = "round";
      ctx.beginPath();
      ctx.moveTo(xPixel(xs[0]), yPixel(series[0]));
      for (let index = 1; index < xs.length; index++) ctx.lineTo(xPixel(xs[index]), yPixel(series[index]));
      ctx.stroke();
    }

    trace(single[0], ink.first, 1.85);
    trace(single[1], ink.second, 1.85);
    trace(sum, ink.sum, 3.25);

    const anchors = hinges.map(part => xPixel(part.knot));
    const overlap = Math.abs(anchors[0] - anchors[1]) < 44;
    const zero = yPixel(0);
    handles.forEach((handle, index) => {
      // Separate coincident or nearby knots vertically so both hit targets remain reachable.
      const top = zero + (overlap ? (index === 0 ? -24 : 24) : 0);
      if (overlap) {
        ctx.lineWidth = 1;
        segment(anchors[index], zero, anchors[index], top, ink.axis);
      }
      markKnot(anchors[index], top, String(index + 1), index === 0 ? ink.first : ink.second, ink.surface, "500 " + fontSize + "px " + fontFamily);
      handle.style.left = anchors[index] + "px";
      handle.style.top = top + "px";
    });
  }

  function renderSelection(animate) {
    const target = readControls();
    updateReadout(target);
    cancelAnimationFrame(frame);
    if (!animate || reduceMotion.matches) {
      draw(target);
      return;
    }
    const start = drawn;
    const started = performance.now();
    function tick(now) {
      const progress = Math.max(0, Math.min(1, (now - started) / 95));
      const eased = 1 - (1 - progress) ** 2;
      draw({
        ...target,
        slope1: start.slope1 + (target.slope1 - start.slope1) * eased,
        slope2: start.slope2 + (target.slope2 - start.slope2) * eased,
      });
      if (progress < 1) frame = requestAnimationFrame(tick);
      else draw(target);
    }
    frame = requestAnimationFrame(tick);
  }

  function quantize(value) {
    return Math.round(Math.min(knotLimit, Math.max(-knotLimit, value)) * 10) / 10;
  }

  function saveSelection() {
    announcement.textContent = "Sum slope from left to right: " + slopeReadout.getAttribute("aria-label");
  }

  controls.forEach(control => {
    control.addEventListener("input", () => renderSelection(true));
    control.addEventListener("change", saveSelection);
  });
  handles.forEach(handle => {
    const key = handle.dataset.handle;
    handle.addEventListener("pointerdown", event => {
      if (event.button !== 0 || drag || !plotX) return;
      event.preventDefault();
      handle.focus({ preventScroll: true });
      drag = { pointerId: event.pointerId, offset: event.clientX - handle.getBoundingClientRect().left - handle.offsetWidth / 2 };
      handle.setPointerCapture(event.pointerId);
    });
    handle.addEventListener("pointermove", event => {
      if (event.pointerId !== drag?.pointerId) return;
      const x = event.clientX - canvas.getBoundingClientRect().left - drag.offset;
      const position = leftX + (x - plotX.left) / (plotX.right - plotX.left) * (rightX - leftX);
      const next = quantize(position);
      if (next === knots[key]) return;
      knots[key] = next;
      renderSelection(false);
    });
    function finish(event) {
      if (event.pointerId !== drag?.pointerId) return;
      drag = null;
      saveSelection();
    }
    for (const type of ["pointerup", "pointercancel", "lostpointercapture"]) handle.addEventListener(type, finish);
    handle.addEventListener("keydown", event => {
      const next = {
        ArrowLeft: knots[key] - .1,
        ArrowRight: knots[key] + .1,
        Home: -knotLimit,
        End: knotLimit,
      }[event.key];
      if (next === undefined) return;
      event.preventDefault();
      knots[key] = quantize(next);
      renderSelection(false);
      saveSelection();
    });
  });
  new ResizeObserver(() => draw(drawn)).observe(canvas);
  new ResizeObserver(layoutNetwork).observe(network);
  layoutNetwork();
  renderSelection(false);
  onMathReady(() => updateReadout(readControls()));
  document.fonts.ready.then(() => {
    draw(drawn);
    layoutNetwork();
  });
})();
