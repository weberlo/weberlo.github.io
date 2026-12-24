// The projection controls divide a half-turn into equal steps. Keep the
// angle exact so the slider and the equations use the same multiples of π.
export function radianLabel(index, steps) {
  if (index === 0) return "0";
  let a = index, b = steps;
  while (b) [a, b] = [b, a % b];
  const numerator = index / a, denominator = steps / a;
  const multiple = numerator === 1 ? "π" : numerator + "π";
  return denominator === 1 ? multiple : multiple + "/" + denominator;
}

// Use the same TeX input and SVG output as the surrounding post. The charts
// remain interactive with plain labels while the deferred MathJax script loads.
let renderer;
const ready = new Promise(resolve => {
  const start = () => window.MathJax?.startup?.promise.then(() => {
    renderer = window.MathJax;
    resolve();
  });
  if (window.MathJax?.startup?.promise) start();
  else document.getElementById("post-mathjax")?.addEventListener("load", start, { once: true });
});

export function onMathReady(redraw) {
  ready.then(redraw);
}

// Reuse the last rendering of each label. Dragging one weight should not
// typeset the rest of the network again.
const last = new WeakMap();
export function formula(node, tex, fallback = tex) {
  if (!renderer) {
    node.textContent = fallback;
    return;
  }
  if (last.get(node) === tex) return;
  const math = renderer.tex2svg(tex.replaceAll("−", "-"), { display: false });
  node.replaceChildren(math);
  last.set(node, tex);
}

// Inside an SVG, use the actual MathJax paths, centered on the group's origin.
export function svgFormula(group, tex, fallback = tex) {
  if (!renderer) {
    const label = document.createElementNS(group.namespaceURI, "text");
    label.setAttribute("text-anchor", "middle");
    label.setAttribute("dominant-baseline", "central");
    label.setAttribute("fill", "currentColor");
    label.textContent = fallback;
    group.replaceChildren(label);
    return;
  }
  if (last.get(group) === tex) return;
  const svg = renderer.tex2svg(tex.replaceAll("−", "-"), { display: false }).querySelector("svg");
  for (const [pos, size] of [["x", "width"], ["y", "height"]]) {
    svg.setAttribute(pos, -parseFloat(svg.getAttribute(size)) / 2 + "ex");
  }
  svg.style.overflow = "visible";
  svg.style.pointerEvents = "none";
  group.setAttribute("aria-label", fallback);
  group.replaceChildren(svg);
  last.set(group, tex);
}
