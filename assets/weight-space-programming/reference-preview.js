const heading = 'h2, h3, h4';
const entry = document.querySelector('article.post .entry');
const preview = document.createElement('aside');
preview.className = 'reference-preview';
preview.setAttribute('aria-label', 'Reference preview');
preview.innerHTML = `
  <header>
    <a></a>
    <button type="button" aria-label="Close preview">×</button>
  </header>`;
const jump = preview.querySelector('a');
let active, anchorTop, timer;

// This module precedes the chart modules in the post. Save their markup before
// they add controls and drawing surfaces. Each preview starts at the defaults.
const charts = new Map();
for (const figure of entry.querySelectorAll('.post-figure[id]')) {
  const module = figure.nextElementSibling;
  if (module?.matches('script[type="module"][src]') && new URL(module.src).origin === location.origin) {
    charts.set(figure.id, { template: figure.cloneNode(true), src: module.src });
  }
}

// Static labels can still be TeX when the templates are captured. Typeset
// their detached copies once and keep them out of the article's math list.
window.MathJax?.startup?.promise.then(async () => {
  const templates = Array.from(charts.values(), chart => chart.template);
  await MathJax.typesetPromise(templates);
  MathJax.typesetClear(templates);
});

function excerpt(target) {
  let first = target, last = target;
  if (target.matches(heading)) {
    // Stop at the next peer or ancestor heading, including the folded appendix.
    for (let el = target.nextElementSibling; el; el = el.nextElementSibling) {
      if (el.matches('.post-appendix') ||
          (el.matches(heading) && el.tagName <= target.tagName)) break;
      last = el;
    }
  } else if (target.id === 'piecewise-linear-expansion') {
    // The anchor is an empty paragraph immediately before the display equation.
    const marker = target.parentElement;
    first = marker.previousElementSibling;
    last = marker.nextElementSibling.nextElementSibling;
  }
  const content = document.createDocumentFragment();
  for (let node = first; node; node = node.nextSibling) {
    content.append((charts.get(node.id)?.template ?? node).cloneNode(true));
    if (node === last) break;
  }
  return content;
}

function mountCharts(frame) {
  const doc = frame.contentDocument;
  // Use the article's existing renderer for dynamic mathematical labels.
  frame.contentWindow.MathJax = window.MathJax;
  const observer = new frame.contentWindow.IntersectionObserver(entries => {
    for (const { target, isIntersecting } of entries) {
      if (!isIntersecting || !frame.isConnected) continue;
      observer.unobserve(target);
      const script = doc.createElement('script');
      script.type = 'module';
      script.src = charts.get(target.id).src;
      doc.body.append(script);
    }
  }, { root: doc, rootMargin: '160px 0px' });
  for (const figure of doc.querySelectorAll('.post-figure[id]')) {
    if (charts.has(figure.id)) observer.observe(figure);
  }
}

// Keep SVG IDs, MathJax glyphs and figure-specific CSS in their own document.
// Only copy the referenced passage, never navigate or unfold the article.
function render(frame, content, inAppendix) {
  const doc = frame.contentDocument;
  for (const css of document.querySelectorAll('link[rel="stylesheet"], style')) {
    doc.head.append(doc.importNode(css, true));
  }
  const body = doc.querySelector('.entry');
  if (inAppendix) body.classList.add('post-appendix');
  content.querySelectorAll('script, style, link, noscript').forEach(el => el.remove());
  body.append(content);

  mountCharts(frame);
  // A slider or canvas may capture the pointer beyond the frame boundary.
  doc.addEventListener('pointerdown', () => clearTimeout(timer), true);
  doc.addEventListener('pointerup', event => {
    if (event.pointerType === 'mouse' && !preview.matches(':hover')) leave();
  }, true);

  for (const link of body.querySelectorAll('a[href]')) {
    if (link.matches('[href^="#"]')) link.href = new URL(link.hash, location.href);
    link.target = '_parent';
  }
  doc.addEventListener('keydown', escape);
  new ResizeObserver(() => {
    frame.style.height = Math.ceil(body.getBoundingClientRect().height) + 'px';
  }).observe(body);
}

function show(link, target, touch = false) {
  hide();
  active = link;
  const box = link.getBoundingClientRect();
  anchorTop = box.top;
  const content = excerpt(target);
  const type = target.matches(heading) ? 'section' :
    target.querySelector('table') ? 'table' :
    target.matches('.post-figure') ? 'figure' : 'equation';
  jump.href = link.href;
  const follows = link.compareDocumentPosition(target) & Node.DOCUMENT_POSITION_FOLLOWING;
  jump.textContent = 'Jump to ' + type + (follows ? ' ↓' : ' ↑');
  preview.classList.toggle('wide', !!content.querySelector('.post-figure, .post-table'));
  preview.toggleAttribute('data-touch', touch);

  const frame = document.createElement('iframe');
  frame.title = 'Preview of ' + link.textContent;
  frame.srcdoc = `<!doctype html>
    <html lang="en"><head><style>
      html { overscroll-behavior: contain; }
      body article.post .entry { padding: 16px; font-size: 17px; }
      body article.post .entry > :first-child { margin-top: 0; }
      body article.post .entry > :last-child { margin-bottom: 0; }
    </style></head>
    <body><article class="post"><div class="entry"></div></article></body></html>`;
  frame.addEventListener('load', () => render(frame, content, !!target.closest('.post-appendix')), { once: true });
  preview.append(frame);
  entry.append(preview);

  if (!touch) {
    const below = innerHeight - box.bottom;
    const above = box.top > below;
    const left = box.left + (box.width - preview.offsetWidth) / 2;
    const limit = document.documentElement.clientWidth - preview.offsetWidth - 12;
    preview.style.left = Math.max(12, Math.min(left, limit)) + 'px';
    preview.style[above ? 'bottom' : 'top'] = (above ? innerHeight - box.top : box.bottom) + 7 + 'px';
    preview.style.setProperty('--available', Math.max(box.top, below) - 19 + 'px');
  }
}

function hide() {
  clearTimeout(timer);
  if (!active) return;
  active = null;
  preview.remove();
  preview.querySelector('iframe')?.remove();
  preview.removeAttribute('style');
  preview.removeAttribute('data-touch');
}

function escape(event) {
  if (event.key !== 'Escape') return;
  clearTimeout(timer);
  if (!active) return;
  if (preview.contains(document.activeElement)) active.focus({ preventScroll: true });
  hide();
}

function leave() {
  clearTimeout(timer);
  if (!preview.hasAttribute('data-touch')) timer = setTimeout(hide, 200);
}

for (const link of entry.querySelectorAll('a[href^="#"]')) {
  const target = document.getElementById(link.hash.slice(1));
  if (!target || !entry.contains(target)) continue;

  function schedule() {
    clearTimeout(timer);
    if (active !== link) timer = setTimeout(() => show(link, target), 250);
  }
  link.addEventListener('pointerenter', event => {
    if (event.pointerType === 'mouse' && !event.buttons) schedule();
  });
  link.addEventListener('pointerleave', leave);
  link.addEventListener('focus', () => {
    if (link.matches(':focus-visible')) schedule();
  });
  link.addEventListener('blur', () => {
    // Browsers may report a null relatedTarget when focus moves into a frame.
    if (!active) clearTimeout(timer);
    requestAnimationFrame(() => {
      if (active === link && !preview.contains(document.activeElement) &&
          !preview.hasAttribute('data-touch')) hide();
    });
  });
  link.addEventListener('keydown', event => {
    if (event.key === 'ArrowDown' && active === link) {
      event.preventDefault();
      preview.querySelector('iframe').focus({ preventScroll: true });
    }
  });

  let touch = false;
  link.addEventListener('pointerdown', event => { touch = event.pointerType === 'touch'; });
  link.addEventListener('click', event => {
    if (touch && event.detail && !event.metaKey && !event.ctrlKey && !event.shiftKey && !event.altKey) {
      event.preventDefault();
      event.stopPropagation(); // The appendix normally opens on click.
      show(link, target, true);
    } else {
      hide();
    }
  });
}

preview.addEventListener('pointerenter', () => clearTimeout(timer));
preview.addEventListener('pointerleave', event => {
  if (!event.buttons) leave();
});
preview.querySelector('button').addEventListener('click', hide);
jump.addEventListener('click', () => setTimeout(hide, 0));
document.addEventListener('pointerdown', event => {
  if (!preview.contains(event.target) && !active?.contains(event.target)) hide();
});
document.addEventListener('keydown', escape);
window.addEventListener('scroll', () => {
  // Loading an image above the link can change scrollY without moving the link.
  if (active && Math.abs(active.getBoundingClientRect().top - anchorTop) > 1) hide();
}, { passive: true });
window.addEventListener('resize', hide);
