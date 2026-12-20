const root = document.getElementById('astra-breakpoint-placement');
const el = id => root.querySelector('#ak-' + id);
const slider = el('count'), ns = 'http://www.w3.org/2000/svg';
// Free CIQ, generated examples. GPT-6.3, i1-r0, c4, direction 4 of 0..12.
// Radon projections (position, velocity), frozen knots and corrected position values.
// Frozen constructor SHA-256 218ad4ba9d8ffa824a3875bc1579665ed77da371619dde95425fba0568dd538b.
// The position and velocity samples include the 0.032 line-integration spacing.
// clang-format off
const source = {
  p: [
    [
      0, 0.000014480661, 0.000305366427, 0.001762514887, 0.005980641867,
      0.015160379344, 0.031941552081, 0.059210213369, 0.099902613957, 0.156820549014,
      0.232467363955, 0.32891046826, 0.447673757012, 0.58966151628, 0.755113972369,
      0.943593558024, 1.154000087341, 1.384612341688, 1.63315302305, 1.896873582143,
      2.172655113347, 2.457121284206, 2.746758976541, 3.038042399913, 3.327556118741,
      3.612112712473, 3.888860508378, 4.15537717309, 4.409744874128, 4.650602875639,
      4.877173662067, 5.089258814554, 5.287201053785, 5.471809115878, 5.64424236868,
      5.805852328798, 5.957978517193, 6.10171036996, 6.237805922444, 6.366830801398,
      6.489237211616, 6.605398454686, 6.715629109854, 6.820198218911, 6.919338469657,
      7.013252863136, 7.102119720741, 7.186096524382, 7.265322910975, 7.339923056944,
      7.410007600482, 7.47567523286, 7.53701396395, 7.594102145279, 7.647009380498,
      7.695797310794, 7.740520136977, 7.781225159991, 7.817953302952, 7.850739363832,
      7.87961235069, 7.904595831878, 7.925707987927, 7.942961953162, 7.956365876458,
      7.965923037389, 7.971632057438, 7.97348680515, 7.971476695449, 7.965586495615,
      7.955796645267, 7.94208303914, 7.924417349057, 7.902766769892, 7.877094345266,
      7.847358791832, 7.813514766031, 7.775512739444, 7.733299208792, 7.686816835422,
      7.636004340797, 7.580796998894, 7.521126476303, 7.456921215598, 7.388106692465,
      7.314605502786, 7.236337868823, 7.153221902292, 7.065173942723, 6.972109074472,
      6.873941621226, 6.770585608206, 6.661955332449, 6.547966180979, 6.428535095549,
      6.303581419015, 6.173027726728, 6.036800611624, 5.894831659741, 5.747058337986,
      5.59342503637, 5.43388423755, 5.268397618487, 5.096937243421, 4.91948693287,
      4.73604371882, 4.546619360061, 4.351241994623, 4.149957966268, 3.942833793196,
      3.729958272557, 3.51144473495, 3.287433417547, 3.058093903426, 2.823627550441,
      2.584269797029, 2.340292211259, 2.092004113351, 1.839753578056, 1.583927614139,
      1.324951327947, 1.063285911201, 0.799425351706, 0.5338918476, 0.267230004551,
      0, -0.267230004551, -0.5338918476, -0.799425351706, -1.063285911201,
      -1.324951327947, -1.583927614139, -1.839753578056, -2.092004113351, -2.340292211259,
      -2.584269797029, -2.823627550441, -3.058093903426, -3.287433417547, -3.51144473495,
      -3.729958272557, -3.942833793196, -4.149957966268, -4.351241994623, -4.546619360061,
      -4.73604371882, -4.91948693287, -5.096937243421, -5.268397618487, -5.43388423755,
      -5.59342503637, -5.747058337986, -5.894831659741, -6.036800611624, -6.173027726728,
      -6.303581419015, -6.428535095549, -6.547966180979, -6.661955332449, -6.770585608206,
      -6.873941621226, -6.972109074472, -7.065173942723, -7.153221902292, -7.236337868823,
      -7.314605502786, -7.388106692465, -7.456921215598, -7.521126476303, -7.580796998894,
      -7.636004340797, -7.686816835422, -7.733299208792, -7.775512739444, -7.813514766031,
      -7.847358791832, -7.877094345266, -7.902766769892, -7.924417349057, -7.94208303914,
      -7.955796645267, -7.965586495615, -7.971476695449, -7.97348680515, -7.971632057438,
      -7.965923037389, -7.956365876458, -7.942961953162, -7.925707987927, -7.904595831878,
      -7.87961235069, -7.850739363832, -7.817953302952, -7.781225159991, -7.740520136977,
      -7.695797310794, -7.647009380498, -7.594102145279, -7.53701396395, -7.47567523286,
      -7.410007600482, -7.339923056944, -7.265322910975, -7.186096524382, -7.102119720741,
      -7.013252863136, -6.919338469657, -6.820198218911, -6.715629109854, -6.605398454686,
      -6.489237211616, -6.366830801398, -6.237805922444, -6.10171036996, -5.957978517193,
      -5.805852328798, -5.64424236868, -5.471809115878, -5.287201053785, -5.089258814554,
      -4.877173662067, -4.650602875639, -4.409744874128, -4.15537717309, -3.888860508378,
      -3.612112712473, -3.327556118741, -3.038042399913, -2.746758976541, -2.457121284206,
      -2.172655113347, -1.896873582143, -1.63315302305, -1.384612341688, -1.154000087341,
      -0.943593558024, -0.755113972369, -0.58966151628, -0.447673757012, -0.32891046826,
      -0.232467363955, -0.156820549014, -0.099902613957, -0.059210213369, -0.031941552081,
      -0.015160379344, -0.005980641867, -0.001762514887, -0.000305366427, -0.000014480661,
      0
    ],
    [
      0, -0.000007546349, -0.000161231142, -0.000942559911, -0.003238490818,
      -0.008309869109, -0.017717395081, -0.033225403866, -0.056695613575, -0.089979260551,
      -0.134813821635, -0.192728994606, -0.264965445036, -0.352408884635, -0.455541239326,
      -0.574409963793, -0.708615923925, -0.857319694203, -1.019265589594, -1.192822261242,
      -1.376038238934, -1.566710388156, -1.762462848762, -1.960833696106, -2.159366203657,
      -2.355701327891, -2.547667732128, -2.73336545708, -2.911239118752, -3.080136336654,
      -3.239346949877, -3.388618453876, -3.528143001179, -3.658511253149, -3.780628344704,
      -3.895587232456, -4.004494740691, -4.108258346953, -4.207505487801, -4.302701172977,
      -4.394215473385, -4.482352617163, -4.567367900109, -4.649478700934, -4.728872140748,
      -4.805710638047, -4.880136073625, -4.952272983103, -5.022231052428, -5.090107096284,
      -5.155986638289, -5.219945194882, -5.282049314161, -5.342357424591, -5.400920525576,
      -5.457782751554, -5.512981817122, -5.566549387474, -5.618511351415, -5.668888034757,
      -5.717694347469, -5.764939865903, -5.810628883813, -5.854760390473, -5.897328017059,
      -5.938319938105, -5.97771871428, -6.015501118687, -6.051637884882, -6.086093450498,
      -6.118825617877, -6.149785215532, -6.178915668788, -6.206152557588, -6.231423096778,
      -6.254645630496, -6.275729012232, -6.294571965865, -6.311062438408, -6.325076867773,
      -6.336479421423, -6.345121257287, -6.350839680804, -6.353457380814, -6.352781596112,
      -6.348603353511, -6.340696729289, -6.328818147327, -6.312705845654, -6.292079380069,
      -6.266639345067, -6.236067325398, -6.200026011581, -6.158159748383, -6.110095308313,
      -6.055443226503, -5.993799514487, -5.924747912098, -5.847862837597, -5.762712880487,
      -5.668864990574, -5.565889450688, -5.453365523582, -5.330887819157, -5.198073397329,
      -5.054569486731, -4.900061736043, -4.734282908195, -4.55702186747, -4.368132647904,
      -4.167543376129, -3.955264811029, -3.73139822498, -3.496142334768, -3.249798976991,
      -2.992777230333, -2.725595717586, -2.44888285568, -2.163374877633, -1.869911522521,
      -1.569429373414, -1.262952913039, -0.951583455534, -0.636486193263, -0.318875664695,
      0, 0.318875664695, 0.636486193263, 0.951583455534, 1.262952913039,
      1.569429373414, 1.869911522521, 2.163374877633, 2.44888285568, 2.725595717586,
      2.992777230333, 3.249798976991, 3.496142334768, 3.73139822498, 3.955264811029,
      4.167543376129, 4.368132647904, 4.55702186747, 4.734282908195, 4.900061736043,
      5.054569486731, 5.198073397329, 5.330887819157, 5.453365523582, 5.565889450688,
      5.668864990574, 5.762712880487, 5.847862837597, 5.924747912098, 5.993799514487,
      6.055443226503, 6.110095308313, 6.158159748383, 6.200026011581, 6.236067325398,
      6.266639345067, 6.292079380069, 6.312705845654, 6.328818147327, 6.340696729289,
      6.348603353511, 6.352781596112, 6.353457380814, 6.350839680804, 6.345121257287,
      6.336479421423, 6.325076867773, 6.311062438408, 6.294571965865, 6.275729012232,
      6.254645630496, 6.231423096778, 6.206152557588, 6.178915668788, 6.149785215532,
      6.118825617877, 6.086093450498, 6.051637884882, 6.015501118687, 5.97771871428,
      5.938319938105, 5.897328017059, 5.854760390473, 5.810628883813, 5.764939865903,
      5.717694347469, 5.668888034757, 5.618511351415, 5.566549387474, 5.512981817122,
      5.457782751554, 5.400920525576, 5.342357424591, 5.282049314161, 5.219945194882,
      5.155986638289, 5.090107096284, 5.022231052428, 4.952272983103, 4.880136073625,
      4.805710638047, 4.728872140748, 4.649478700934, 4.567367900109, 4.482352617163,
      4.394215473385, 4.302701172977, 4.207505487801, 4.108258346953, 4.004494740691,
      3.895587232456, 3.780628344704, 3.658511253149, 3.528143001179, 3.388618453876,
      3.239346949877, 3.080136336654, 2.911239118752, 2.73336545708, 2.547667732128,
      2.355701327891, 2.159366203657, 1.960833696106, 1.762462848762, 1.566710388156,
      1.376038238934, 1.192822261242, 1.019265589594, 0.857319694203, 0.708615923925,
      0.574409963793, 0.455541239326, 0.352408884635, 0.264965445036, 0.192728994606,
      0.134813821635, 0.089979260551, 0.056695613575, 0.033225403866, 0.017717395081,
      0.008309869109, 0.003238490818, 0.000942559911, 0.000161231142, 0.000007546349,
      0
    ]
  ],
  knots: [
      -2.7820972252496246, -2.1825427979015037, -1.7203502690968813, -1.3298248953615057, -0.9988272504703867,
      -0.7710616835117488, -0.5952878237415122, -0.4415258476079488, -0.2923875662889165, -0.12723056414135223,
      0.12723056414135223, 0.2923875662889165, 0.4415258476079488, 0.5952878237415122, 0.7710616835117488,
      0.9988272504703867, 1.3298248953615057, 1.7203502690968813, 2.1825427979015037, 2.7820972252496246
    ],
  values: [
      0.200639824063, 0.217201284435, 0.224607598229, 0.226045653873, 0.216248127043,
      0.197203518176, 0.172173795223, 0.140992938733, 0.101308019417, 0.046939730769,
      -0.046939730769, -0.101308019417, -0.140992938733, -0.172173795223, -0.197203518176,
      -0.216248127043, -0.226045653873, -0.224607598229, -0.217201284435, -0.200639824063
    ]
};
// clang-format on
const d = .032, angle = 4 * Math.PI / 13, A = 2 * Math.cos(angle), B = 2 * Math.sin(angle),
      L = A + B;
const weight = s => Math.max(0, Math.min(1, (L - Math.abs(s)) / (2 * A))) / (2 * B);
const profile = source.p.map(p => p.map((v, i) => {
  let sum = v * Math.PI / 2;
  for (let k = 1 - i % 2; k < p.length; k += 2) sum -= 2 * p[k] / (Math.PI * (i - k) ** 2);
  return sum / (26 * d);
}));

function lerp(a, x) {
  const i = Math.max(0, Math.min(a.length - 2, Math.floor(x)));
  return a[i] + (x - i) * (a[i + 1] - a[i]);
}
const target = s => lerp(profile[0], 125 + s / d);
const bend = profile[0].slice(1, -1).map(
    (_, i) =>
        Math.hypot(...profile.map(channel => channel[i] + channel[i + 2] - 2 * channel[i + 1])) /
        d ** 2);
const cumulative = [0];
let last = 0;
for (let i = 0; i <= 300; i++) {
  const s = L * i / 300;
  const rho = (weight(s) * lerp(bend, 124 + s / d) ** 2) ** .2 + .07;
  if (i) cumulative.push(cumulative[i - 1] + (rho + last) * L / 600);
  last = rho;
}

function knots(n, adaptive) {
  if (n === 18 && adaptive) return source.knots.slice();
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
  const xs = knots(n, adaptive), ys = adaptive && n === 18 ? source.values : correct(xs);
  const at = x => {
    let k = 1;
    while (k < xs.length - 1 && x > xs[k]) k++;
    return ys[k - 1] + (ys[k] - ys[k - 1]) * (x - xs[k - 1]) / (xs[k] - xs[k - 1]);
  };
  // Exact weighted squared error against the linearly interpolated reference grid.
  // Split at every slope or density change, then integrate the cubic on each interval.
  const grid = Array.from({length: 251}, (_, i) => (i - 125) * d).filter(s => Math.abs(s) < L);
  const cuts = [-L, ...grid, ...xs.slice(1, -1), A - B, B - A, L].sort((a, b) => a - b);
  const error = s => Math.abs(at(s) - target(s));
  let mse = 0;
  const residual = [[cuts[0], error(cuts[0])]];
  for (let i = 1; i < cuts.length; i++) {
    const a = cuts[i - 1], b = cuts[i], half = (b - a) / 2, mid = a + half;
    if (half <= 0) continue;
    for (const x of [mid - half / Math.sqrt(3), mid + half / Math.sqrt(3)])
      mse += half * weight(x) * error(x) ** 2;
    const da = at(a) - target(a), db = at(b) - target(b);
    if (da * db < 0) residual.push([a + (b - a) * da / (da - db), 0]);
    residual.push([b, Math.abs(db)]);
  }
  return {xs, ys, at, error, mse, residual, reference: [-L, ...grid, L].map(s => [s, target(s)])};
}
const ink = 'var(--ak-ink)', sub = 'var(--ak-sub)', axis = 'var(--ak-axis)',
      grid = 'var(--ak-grid)', bg = '#fff';
const fmt = (n, f = 3) => n.toFixed(f).replace('-', '−');
const short = n => String(+n.toPrecision(4)).replace('-', '−');

function sci(n) {
  const [a, b] = n.toExponential(2).split('e');
  return a + ' × 10' + b.split('').map(c => c === '-' ? '⁻' : '⁰¹²³⁴⁵⁶⁷⁸⁹'[+c]).join('');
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
  const x0 = 53, x1 = w - 18, y0 = 16, y1 = w >= 365 ? 207 : 188, y2 = y1 + 51, y3 = y2 + 84;
  const X = x => x0 + (x - XMIN) * (x1 - x0) / (XMAX - XMIN);
  const Y = y => y1 - (y + .25) * (y1 - y0) / .5, E = e => y3 - e * (y3 - y2) / cap;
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
  const path = (data, y, stroke, width, dash = 'none', fill = 'none') => put('path', {
    d: data.map(([s, v], i) => (i ? 'L' : 'M') + X(s).toFixed(3) + ' ' + y(v).toFixed(3)).join(''),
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
  for (const v of [-.25, -.125, 0, .125, .25]) {
    line(x0, Y(v), x1, Y(v), v === 0 ? axis : grid);
    label(x0 - 6, Y(v), short(v), 'end');
  }
  for (const v of [0, cap / 2, cap]) {
    line(x0, E(v), x1, E(v), v === 0 ? axis : grid);
    label(x0 - 6, E(v), short(v), 'end');
  }
  label(x0, y1 + 31, 'Absolute Error', 'start', ink).setAttribute('font-weight', '500');
  label((x0 + x1) / 2, offsetY, 'Offset s');
  path(fit.xs.map((x, i) => [x, fit.ys[i]]), Y, color, 2.45);
  path(fit.reference, Y, ink, 1.45, '4 4');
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
  path([[-L, 0], ...fit.residual, [L, 0]], E, 'none', 0, 'none', color)
      .setAttribute('fill-opacity', .14);
  path(fit.residual, E, color, 1.7);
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
    for (const cy of [Y(fit.at(s)), E(fit.error(s))])
      element(probe, 'circle', {cx: X(s), cy, r: 4, fill: color, stroke: bg, 'stroke-width': 1.4});
  }
  el(key + '-mse').value = sci(fit.mse);
  chart.setAttribute(
      'aria-label',
      (uniform ? 'Uniform' : 'Adaptive') + ' approximation with ' + (fit.xs.length - 2) +
          ' interior breakpoints. Weighted mean squared error ' + fit.mse.toPrecision(3) +
          '. Absolute error is plotted below on the same scale for both methods.');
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
  el('detail').textContent = s === null ? 'Final Position · μ = 0.387 · θ = 4π/13' :
                                          's = ' + fmt(s, 2) + '  ·  Uniform Error ' +
          fmt(results[0].error(s), 5) + '  ·  Adaptive Error ' + fmt(results[1].error(s), 5);
}

function draw() {
  const n = slider.valueAsNumber;
  el('number').value = n;
  results = [model(n, false), model(n, true)];
  const limit = Math.max(...results.flatMap(z => z.residual.map(pt => pt[1])));
  const cap = [.001, .002, .003, .004, .006, .008, .01, .016, .02, .03, .04, .06, .08, .1].find(
                  v => v >= limit) ||
      limit;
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
