// Client-side SVG charts for the color analysis, each downloadable as PNG.
//
// Colors come from the page theme (CSS variables) and are written into the SVG
// as plain attributes, so an exported chart looks the same outside the page.

const NS = 'http://www.w3.org/2000/svg';
export const TAB10 = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f',
  '#bcbd22', '#17becf'];

function node(tag, attrs = {}, parent = null, text = null) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) if (v !== undefined && v !== null) e.setAttribute(k, v);
  if (text !== null) e.textContent = text;
  if (parent) parent.appendChild(e);
  return e;
}

export function theme() {
  const cs = getComputedStyle(document.documentElement);
  const v = (name, fallback) => (cs.getPropertyValue(name) || '').trim() || fallback;
  return { text: v('--text', '#1f2328'), sub: v('--text-sub', '#59636e'), grid: v('--border', '#d0d7de'),
    bg: v('--surface', '#ffffff'), font: 'system-ui, -apple-system, "Segoe UI", sans-serif' };
}

function frame(container, w, h, title, t) {
  container.textContent = '';
  const s = node('svg', { viewBox: `0 0 ${w} ${h}`, width: '100%', role: 'img', 'aria-label': title,
    'font-family': t.font, 'font-size': 12, xmlns: NS });
  node('rect', { x: 0, y: 0, width: w, height: h, fill: t.bg }, s);
  node('title', {}, s, title);
  container.appendChild(s);
  return s;
}

const hex = rgb => '#' + rgb.map(v => v.toString(16).padStart(2, '0')).join('');

function textColorOn(rgb) {
  const lum = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2];
  return lum > 150 ? '#111' : '#fff';
}

// ------------------------------------------------------------------ pie

export function pieChart(container, clusters, { showLabels = true, minPercent = 0.5 } = {}) {
  const t = theme();
  const W = 520, H = 380, cx = 260, cy = 195, r = 125;
  const s = frame(container, W, H, 'Share of each color group (pie chart)', t);
  const items = clusters.filter(c => c.count > 0).sort((a, b) => b.count - a.count);
  const total = items.reduce((acc, c) => acc + c.count, 0);
  if (!total) return s;
  let ang = -Math.PI / 2; // start at the top, go clockwise
  for (const c of items) {
    const frac = c.count / total;
    const a0 = ang, a1 = ang + frac * 2 * Math.PI;
    ang = a1;
    const large = a1 - a0 > Math.PI ? 1 : 0;
    const p0 = [cx + r * Math.cos(a0), cy + r * Math.sin(a0)], p1 = [cx + r * Math.cos(a1), cy + r * Math.sin(a1)];
    const d = items.length === 1
      ? `M ${cx - r} ${cy} a ${r} ${r} 0 1 0 ${2 * r} 0 a ${r} ${r} 0 1 0 ${-2 * r} 0`
      : `M ${cx} ${cy} L ${p0[0]} ${p0[1]} A ${r} ${r} 0 ${large} 1 ${p1[0]} ${p1[1]} Z`;
    const wedge = node('path', { d, fill: hex(c.rgb), stroke: t.bg, 'stroke-width': 1.5 }, s);
    node('title', {}, wedge, `${c.display || c.label}: ${c.percent.toFixed(2)} %`);
    if (showLabels && c.percent >= minPercent) {
      const mid = (a0 + a1) / 2, cos = Math.cos(mid), sin = Math.sin(mid);
      const x1 = cx + r * 1.02 * cos, y1 = cy + r * 1.02 * sin, x2 = cx + r * 1.14 * cos, y2 = cy + r * 1.14 * sin;
      node('polyline', { points: `${x1},${y1} ${x2},${y2} ${x2 + (cos >= 0 ? 10 : -10)},${y2}`, fill: 'none',
        stroke: t.sub, 'stroke-width': 1 }, s);
      const anchor = cos >= 0 ? 'start' : 'end', tx = x2 + (cos >= 0 ? 13 : -13);
      node('text', { x: tx, y: y2 - 2, 'text-anchor': anchor, fill: t.text, 'font-weight': 600 }, s, c.display || c.label);
      node('text', { x: tx, y: y2 + 12, 'text-anchor': anchor, fill: t.sub }, s, `${c.percent.toFixed(1)} %`);
    }
  }
  return s;
}

// ------------------------------------------------------------------ bars

export function barChart(container, clusters) {
  const t = theme();
  const items = clusters.slice().sort((a, b) => b.percent - a.percent);
  const rowH = 28, W = 520, left = 150, right = 70, H = Math.max(80, items.length * rowH + 30);
  const s = frame(container, W, H, 'Share of each color group (bar chart)', t);
  const max = Math.max(1e-9, ...items.map(c => c.percent));
  items.forEach((c, i) => {
    const y = 15 + i * rowH;
    node('rect', { x: 10, y: y + 4, width: 16, height: 16, rx: 3, fill: hex(c.rgb), stroke: t.grid }, s);
    node('text', { x: 34, y: y + 17, fill: t.text }, s, (c.display || c.label).slice(0, 18));
    const bw = (W - left - right) * c.percent / max;
    const bar = node('rect', { x: left, y: y + 3, width: Math.max(1, bw), height: 18, rx: 3, fill: hex(c.rgb),
      stroke: t.grid }, s);
    node('title', {}, bar, `${c.display || c.label}: ${c.percent.toFixed(2)} %`);
    node('text', { x: left + bw + 6, y: y + 17, fill: t.text }, s, `${c.percent.toFixed(1)} %`);
  });
  return s;
}

// ------------------------------------------------------------------ scatter panels

function convexHull(pts) {
  // Andrew's monotone chain; pts: [[x, y], ...]
  const p = pts.slice().sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  if (p.length < 3) return p;
  const cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const lower = [], upper = [];
  for (const q of p) {
    while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], q) <= 0) lower.pop();
    lower.push(q);
  }
  for (let i = p.length - 1; i >= 0; i--) {
    const q = p[i];
    while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], q) <= 0) upper.pop();
    upper.push(q);
  }
  upper.pop(); lower.pop();
  return lower.concat(upper);
}

function markerSide(count, pointSize, sizeMode, maxCount) {
  const c = Math.max(1, count);
  let area;
  if (sizeMode === 'linear') area = pointSize * c * Math.sqrt(maxCount) / maxCount;
  else if (sizeMode === 'log') area = pointSize * Math.log1p(c) * Math.sqrt(maxCount) / Math.log1p(maxCount);
  else if (sizeMode === 'const') area = pointSize * 4;
  else area = pointSize * Math.sqrt(c);
  return Math.max(1.5, Math.sqrt(area) * 0.42);
}

function niceStep(span) {
  const raw = span / 6, mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const f = raw / mag;
  return (f < 1.5 ? 1 : f < 3.5 ? 2 : f < 7.5 ? 5 : 10) * mag;
}

function scatter(container, bins, clusters, { xKey, yKey, achro, title, xLabel, yLabel, square, pointSize = 12,
  sizeMode = 'sqrt', highlight = null }) {
  const t = theme();
  const idx = [];
  for (let i = 0; i < bins.n.length; i++) if (!!bins.achro[i] === achro) idx.push(i);
  const byCluster = new Map();
  for (const i of idx) {
    const k = bins.k[i];
    if (!byCluster.has(k)) byCluster.set(k, []);
    byCluster.get(k).push(i);
  }
  const ks = [...byCluster.keys()].sort((a, b) => a - b);
  const legendRows = Math.ceil(ks.length / 6);
  const W = 520, plotH = square ? 470 : 330, m = { l: 48, r: 16, t: 14, b: 44 + legendRows * 18 };
  const H = plotH + m.t + m.b;
  const s = frame(container, W, H, title, t);
  const xs = idx.map(i => bins[xKey][i]), ys = idx.map(i => bins[yKey][i]);
  const pw = W - m.l - m.r, ph = plotH;
  let x0, x1, y0, y1;
  if (square) {
    // Tight bounds around the data and the neutral point (0, 0), equal scale on both axes
    x0 = Math.min(0, ...xs); x1 = Math.max(0, ...xs); y0 = Math.min(0, ...ys); y1 = Math.max(0, ...ys);
    const pad = Math.max(5, 0.08 * Math.max(x1 - x0, y1 - y0));
    x0 -= pad; x1 += pad; y0 -= pad; y1 += pad;
    const span = Math.max((x1 - x0) / pw, (y1 - y0) / ph);
    const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
    x0 = cx - span * pw / 2; x1 = cx + span * pw / 2; y0 = cy - span * ph / 2; y1 = cy + span * ph / 2;
  } else {
    x0 = 0; x1 = 100; y0 = 0; y1 = Math.max(5, ...ys) * 1.1;
  }
  const sx = v => m.l + (v - x0) / (x1 - x0) * pw, sy = v => m.t + ph - (v - y0) / (y1 - y0) * ph;
  const xstep = square ? niceStep(x1 - x0) : 20, ystep = square ? xstep : niceStep(y1 - y0);
  for (let v = Math.ceil(x0 / xstep) * xstep; v <= x1; v += xstep) {
    node('line', { x1: sx(v), y1: m.t, x2: sx(v), y2: m.t + ph, stroke: t.grid,
      'stroke-width': Math.abs(v) < 1e-9 && square ? 1.2 : 0.5 }, s);
    node('text', { x: sx(v), y: m.t + ph + 15, 'text-anchor': 'middle', fill: t.sub, 'font-size': 10 }, s,
      String(Math.round(v * 100) / 100));
  }
  for (let v = Math.ceil(y0 / ystep) * ystep; v <= y1; v += ystep) {
    node('line', { x1: m.l, y1: sy(v), x2: m.l + pw, y2: sy(v), stroke: t.grid,
      'stroke-width': Math.abs(v) < 1e-9 && square ? 1.2 : 0.5 }, s);
    node('text', { x: m.l - 6, y: sy(v) + 3, 'text-anchor': 'end', fill: t.sub, 'font-size': 10 }, s,
      String(Math.round(v * 100) / 100));
  }
  node('text', { x: m.l + pw / 2, y: m.t + ph + 32, 'text-anchor': 'middle', fill: t.text }, s, xLabel);
  node('text', { x: 13, y: m.t + ph / 2, 'text-anchor': 'middle', fill: t.text,
    transform: `rotate(-90 13 ${m.t + ph / 2})` }, s, yLabel);
  if (!idx.length) {
    node('text', { x: m.l + pw / 2, y: m.t + ph / 2, 'text-anchor': 'middle', fill: t.sub }, s, 'No bins in this group');
    return s;
  }
  // cluster hulls behind the points
  for (const k of ks) {
    const pts = byCluster.get(k).map(i => [sx(bins[xKey][i]), sy(bins[yKey][i])]);
    if (pts.length < 3) continue;
    const hull = convexHull(pts);
    const col = TAB10[k % TAB10.length];
    const dim = highlight !== null && highlight !== k;
    const poly = node('polygon', { points: hull.map(p => p.map(v => v.toFixed(1)).join(',')).join(' '), fill: col,
      'fill-opacity': dim ? 0.04 : 0.15, stroke: col, 'stroke-width': dim ? 1 : 2, 'stroke-opacity': dim ? 0.4 : 1 }, s);
    const c = clusters[k];
    node('title', {}, poly, c ? (c.display || c.label) : `C${k + 1}`);
  }
  // points: biggest first so small bins stay visible
  const maxCount = Math.max(...idx.map(i => bins.n[i]));
  idx.sort((a, b) => bins.n[b] - bins.n[a]);
  const g = node('g', {}, s);
  for (const i of idx) {
    const side = markerSide(bins.n[i], pointSize, sizeMode, maxCount);
    node('rect', { x: (sx(bins[xKey][i]) - side / 2).toFixed(1), y: (sy(bins[yKey][i]) - side / 2).toFixed(1),
      width: side.toFixed(1), height: side.toFixed(1), fill: bins.rgb[i], 'fill-opacity': 0.9 }, g);
  }
  // legend below the plot: hull color per cluster
  ks.forEach((k, j) => {
    const x = m.l + (j % 6) * (pw / 6), y = m.t + ph + 44 + Math.floor(j / 6) * 18;
    node('rect', { x, y: y - 9, width: 10, height: 10, fill: TAB10[k % TAB10.length] }, s);
    const c = clusters[k];
    node('text', { x: x + 14, y, fill: t.text, 'font-size': 11 }, s, (c ? (c.display || c.label) : `C${k + 1}`).slice(0, 12));
  });
  return s;
}

export function abChart(container, bins, clusters, opts = {}) {
  return scatter(container, bins, clusters, { ...opts, xKey: 'a', yKey: 'b', achro: false, square: true,
    title: 'Chromatic bins in the a*b* plane', xLabel: 'a*  (green ← → red)', yLabel: 'b*  (blue ← → yellow)' });
}

export function achroChart(container, bins, clusters, opts = {}) {
  return scatter(container, bins, clusters, { ...opts, xKey: 'L', yKey: 'C', achro: true, square: false,
    title: 'Achromatic bins (dark or grey)', xLabel: 'L*  lightness', yLabel: 'C  chroma' });
}

// ------------------------------------------------------------------ PNG export

export async function downloadPng(svgEl, filename, scale = 2) {
  const vb = svgEl.viewBox.baseVal;
  const clone = svgEl.cloneNode(true);
  clone.setAttribute('width', vb.width * scale);
  clone.setAttribute('height', vb.height * scale);
  const xml = new XMLSerializer().serializeToString(clone);
  const img = new Image();
  img.src = 'data:image/svg+xml;charset=utf-8,' + encodeURIComponent(xml);
  await img.decode();
  const c = document.createElement('canvas');
  c.width = vb.width * scale;
  c.height = vb.height * scale;
  c.getContext('2d').drawImage(img, 0, 0, c.width, c.height);
  const blob = await new Promise(res => c.toBlob(res, 'image/png'));
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 1000);
}

export { textColorOn, hex };
