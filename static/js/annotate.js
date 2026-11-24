// Mark colors by hand: pick a color, see every pixel like it, save named categories.
//
// The server sends the adjusted photo (/adjusted) and a distance map (/distance) when the
// color, the weights or an adjustment change. This page draws every view itself and
// thresholds the distances in the browser, so the tolerance slider is instant. Saving
// sends the same parameters, and the server selects exactly the same pixels (both use
// tolerance steps of 0.1, see flaca/annotate.py).

import { api, ApiError, el, toast, upload } from './app.js';

const $ = id => document.getElementById(id);
const $$ = sel => [...document.querySelectorAll(sel)];
const API = '/api/v1/annotator';

const S = {
  sid: null, width: 0, height: 0, filename: '',
  view: 'highlight', picking: false, space: false,
  adj: null,              // ImageData: the adjusted photo
  dist: null,             // {fine, coarse}: Uint8Arrays (see flaca.annotate.distance_png)
  obj: null, objCount: 0, // the detected object (Uint8Array, 1 = object) for object-relative shares
  cats: null,             // {bits: Uint32Array, colors: [[r, g, b], ...]}: the saved categories
  loaded: { adj: null, dist: null },
  layers: {}, order: [], history: { undo: 0, redo: 0 },
  expanded: new Set(),
};

// ---------------------------------------------------------------- small helpers

const keyOf = o => JSON.stringify(o);
// Marking colors of the categories in the "Categories" view (well separated, not the sampled colors,
// which by design look like the photo around them)
const MARKS = ['#e6194b', '#3cb44b', '#4363d8', '#f58231', '#911eb4', '#42d4f4', '#f032e6', '#bfef45', '#469990',
  '#9a6324', '#800000', '#000075', '#ffe119', '#fabed4', '#aaffc3', '#808000', '#dcbeff', '#ffd8b1', '#a9a9a9',
  '#000000', '#ffffff', '#e6beff', '#008080', '#ff8c00'];
const markOf = i => MARKS[i % MARKS.length];
const fmt = v => `${v.toFixed(v >= 10 ? 1 : 2)} %`;
const hexToRgb = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16));
const rgbToHex = rgb => '#' + rgb.map(v => Math.round(v).toString(16).padStart(2, '0')).join('');
const ICON = {
  chevron: '<svg viewBox="0 0 24 24" aria-hidden="true"><path fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round" d="M9 6l6 6-6 6"/></svg>',
  chevronDown: '<svg viewBox="0 0 24 24" aria-hidden="true"><path fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round" d="M6 9l6 6 6-6"/></svg>',
  pencil: '<svg viewBox="0 0 24 24" aria-hidden="true"><path fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" d="M4 20h4L19 9l-4-4L4 16zM13.5 6.5l4 4"/></svg>',
  trash: '<svg viewBox="0 0 24 24" aria-hidden="true"><path fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" d="M4 7h16M9 7V4h6v3M6 7l1 13h10l1-13"/></svg>',
};
function iconButton(icon, label, onclick, extra = '') {
  const b = el('button', { class: `icon-btn ${extra}`.trim(), type: 'button', 'aria-label': label, title: label, onclick });
  b.innerHTML = ICON[icon];
  return b;
}

function adjValues() {
  const a = {};
  $$('.adj').forEach(s => { a[s.dataset.key] = parseFloat(s.value); });
  return a;
}
const weights = () => ({ wl: parseFloat($('wl').value), wa: parseFloat($('wa').value), wb: parseFloat($('wb').value) });
const targetHex = () => $('color').value.toLowerCase();
const tolerance = () => parseFloat($('tol').value);
const brushSize = () => parseInt($('brush').value, 10);

/** POST JSON, get an image back (errors come as JSON, like api()). */
async function postImage(url, json, raw) {
  let res;
  try {
    res = await fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json', Accept: 'image/*' }, body: JSON.stringify(json) });
  } catch (e) {
    throw new ApiError('The server could not be reached. Please check your connection and try again.', 'network', 0);
  }
  if (!res.ok) {
    let d = null;
    try { d = await res.json(); } catch (e) { /* not JSON */ }
    throw new ApiError((d && d.message) || 'Something went wrong on the server. Please try again.', d && d.error, res.status);
  }
  return decodeImage(await res.blob(), raw);
}

/** Blob -> ImageData. raw: keep the stored values exactly (no color management). */
async function decodeImage(blob, raw) {
  const bmp = await createImageBitmap(blob, raw ? { colorSpaceConversion: 'none', premultiplyAlpha: 'none' } : {});
  const c = document.createElement('canvas');
  c.width = bmp.width;
  c.height = bmp.height;
  const cx = c.getContext('2d', { willReadFrequently: true });
  cx.drawImage(bmp, 0, 0);
  return cx.getImageData(0, 0, c.width, c.height);
}

async function getImage(url, raw) {
  const res = await fetch(url);
  if (res.status === 404) return null;
  if (!res.ok) throw new ApiError('Could not load a picture from the server.', null, res.status);
  return decodeImage(await res.blob(), raw);
}

function channel(img, c) {
  const n = img.width * img.height, out = new Uint8Array(n), d = img.data;
  for (let i = 0; i < n; i++) out[i] = d[i * 4 + c];
  return out;
}

let busyTimer = null;
function busy(text, delay = 150) {
  clearTimeout(busyTimer);
  busyTimer = setTimeout(() => { $('busy-text').textContent = text; $('busy').hidden = false; }, delay);
}
function idle() { clearTimeout(busyTimer); $('busy').hidden = true; }

function handleError(e) {
  if (e instanceof ApiError && e.code === 'session_expired') { expire(e.message); return; }
  toast(e.message || 'Something went wrong. Please try again.', 'error');
}

// ---------------------------------------------------------------- canvas: zoom, pan, drawing

const canvas = $('canvas'), ctx = canvas.getContext('2d');
const stage = $('stage');
const viewCanvas = document.createElement('canvas');
const viewCtx = viewCanvas.getContext('2d');
let viewData = null;
const T = { scale: 1, ox: 0, oy: 0, dpr: 1 };
let mouse = null;         // canvas pixels
let drag = null;
let brushFlashUntil = 0;

function resize() {
  const r = stage.getBoundingClientRect();
  T.dpr = window.devicePixelRatio || 1;
  canvas.width = Math.max(1, Math.round(r.width * T.dpr));
  canvas.height = Math.max(1, Math.round(r.height * T.dpr));
  draw();
}
new ResizeObserver(resize).observe(stage);

function fit() {
  if (!S.width) return;
  const pad = 16 * T.dpr;
  T.scale = Math.min((canvas.width - 2 * pad) / S.width, (canvas.height - 2 * pad) / S.height);
  T.ox = (canvas.width - S.width * T.scale) / 2;
  T.oy = (canvas.height - S.height * T.scale) / 2;
  draw();
}

function zoomAt(f, sx = canvas.width / 2, sy = canvas.height / 2) {
  const wx = (sx - T.ox) / T.scale, wy = (sy - T.oy) / T.scale;
  T.scale = Math.min(40, Math.max(0.05, T.scale * f));
  T.ox = sx - wx * T.scale;
  T.oy = sy - wy * T.scale;
  draw();
}

const toImage = (sx, sy) => [(sx - T.ox) / T.scale, (sy - T.oy) / T.scale];
function eventCanvas(e) {
  const r = canvas.getBoundingClientRect();
  return [(e.clientX - r.left) * T.dpr, (e.clientY - r.top) * T.dpr];
}

/** The square the eyedropper averages, in image pixels (as flaca.annotate.sample_color). */
function brushSquare(ix, iy) {
  const half = Math.floor(brushSize() / 2);
  const x = Math.floor(ix), y = Math.floor(iy);
  return [x - half, y - half, 2 * half + 1];
}

function strokeSquare(x0, y0, side) {
  ctx.lineWidth = 3 * T.dpr;
  ctx.strokeStyle = 'rgba(0, 0, 0, 0.75)';
  ctx.strokeRect(x0, y0, side, side);
  ctx.lineWidth = 1.5 * T.dpr;
  ctx.strokeStyle = '#fff';
  ctx.strokeRect(x0, y0, side, side);
}

function draw() {
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (!viewData) return;
  ctx.setTransform(T.scale, 0, 0, T.scale, T.ox, T.oy);
  ctx.imageSmoothingEnabled = T.scale < 2;
  ctx.drawImage(viewCanvas, 0, 0);
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  if (S.picking && mouse) {
    const [ix, iy] = toImage(...mouse);
    const [x, y, side] = brushSquare(ix, iy);
    strokeSquare(x * T.scale + T.ox, y * T.scale + T.oy, side * T.scale);
    ctx.fillStyle = '#fff';
    ctx.fillRect(mouse[0] - 5 * T.dpr, mouse[1], 10 * T.dpr, T.dpr);
    ctx.fillRect(mouse[0], mouse[1] - 5 * T.dpr, T.dpr, 10 * T.dpr);
  }
  if (performance.now() < brushFlashUntil) {
    // brush-size preview: the eyedropper's square at the current zoom, in the middle of the view
    const side = (2 * Math.floor(brushSize() / 2) + 1) * T.scale;
    strokeSquare(canvas.width / 2 - side / 2, canvas.height / 2 - side / 2, side);
  }
  $('zoom-label').textContent = `${Math.round(T.scale * 100)} %`;
  updateBrushPreview();
}

function updateBrushPreview() {
  const side = (2 * Math.floor(brushSize() / 2) + 1) * T.scale / T.dpr;
  const p = $('brush-preview');
  const s = Math.max(3, Math.min(34, side));
  p.style.width = p.style.height = `${s}px`;
  p.title = `${Math.round(side)} screen pixels at the current zoom`;
}

canvas.addEventListener('wheel', e => {
  if (!viewData) return;
  e.preventDefault();
  zoomAt(Math.exp(-e.deltaY * (e.deltaMode === 1 ? 0.05 : 0.0015)), ...eventCanvas(e));
}, { passive: false });

canvas.addEventListener('pointerdown', e => {
  if (!viewData) return;
  canvas.focus();
  const pan = e.button === 1 || (e.button === 0 && (!S.picking || S.space));
  if (pan) {
    drag = { x: e.clientX, y: e.clientY, ox: T.ox, oy: T.oy };
    canvas.setPointerCapture(e.pointerId);
    stage.classList.add('panning');
    e.preventDefault();
  } else if (e.button === 0 && S.picking) {
    const [ix, iy] = toImage(...eventCanvas(e));
    sampleAt(Math.floor(ix), Math.floor(iy));
  }
});
canvas.addEventListener('pointermove', e => {
  mouse = eventCanvas(e);
  if (drag) {
    T.ox = drag.ox + (e.clientX - drag.x) * T.dpr;
    T.oy = drag.oy + (e.clientY - drag.y) * T.dpr;
  }
  if (S.picking) showLoupe(e);
  draw();
});
const endDrag = () => { drag = null; stage.classList.remove('panning'); };
canvas.addEventListener('pointerup', endDrag);
canvas.addEventListener('pointercancel', endDrag);
canvas.addEventListener('pointerleave', () => { mouse = null; $('loupe').hidden = true; draw(); });

/** The eyedropper's live preview: the average color under the square (from the displayed photo). */
function showLoupe(e) {
  const lp = $('loupe');
  if (!S.adj || !mouse) { lp.hidden = true; return; }
  const [ix, iy] = toImage(...mouse);
  const [x0, y0, side] = brushSquare(ix, iy);
  const W = S.width, H = S.height, d = S.adj.data;
  let r = 0, g = 0, b = 0, n = 0;
  for (let y = Math.max(0, y0); y < Math.min(H, y0 + side); y++) {
    for (let x = Math.max(0, x0); x < Math.min(W, x0 + side); x++) {
      const j = (y * W + x) * 4;
      r += d[j]; g += d[j + 1]; b += d[j + 2]; n++;
    }
  }
  if (!n) { lp.hidden = true; return; }
  const hex = rgbToHex([r / n, g / n, b / n]);
  $('loupe-swatch').style.background = hex;
  $('loupe-hex').textContent = hex;
  const rect = stage.getBoundingClientRect();
  lp.style.left = `${Math.min(rect.width - 110, e.clientX - rect.left + 18)}px`;
  lp.style.top = `${Math.min(rect.height - 34, e.clientY - rect.top + 18)}px`;
  lp.hidden = false;
}

// ---------------------------------------------------------------- the views (drawn here)

const DIM = new Float32Array(256), HEAT = new Float32Array(256);
for (let g = 0; g < 256; g++) {
  const q = Math.max(0, 1 - g / 2.55 / 100);
  DIM[g] = 0.3 + 0.7 * q * q;  // as flaca.annotate.render_views
  HEAT[g] = q * q * q;
}

let selCache = null;
/** Selected pixels (1) for the current tolerance: distance <= tolerance, in steps of 0.1. */
function selection() {
  if (!S.dist) return null;
  const t = Math.round(tolerance() * 10);
  if (selCache && selCache.t === t && selCache.dist === S.dist) return selCache.sel;
  const fine = S.dist.fine, sel = new Uint8Array(fine.length);
  for (let i = 0; i < fine.length; i++) sel[i] = fine[i] <= t ? 1 : 0;
  selCache = { t, dist: S.dist, sel };
  return sel;
}

function compose() {
  if (!S.adj) return;
  const W = S.width, H = S.height, n = W * H;
  if (!viewData || viewData.width !== W || viewData.height !== H) {
    viewCanvas.width = W;
    viewCanvas.height = H;
    viewData = viewCtx.createImageData(W, H);
  }
  const src = S.adj.data, out = viewData.data;
  const sel = selection();
  const mode = S.dist || S.view === 'categories' ? S.view : 'photo';
  if (mode === 'photo') {
    out.set(src);
  } else if (mode === 'highlight') {
    const coarse = S.dist.coarse;
    for (let i = 0, j = 0; i < n; i++, j += 4) {
      const f = DIM[coarse[i]];
      out[j] = src[j] * f; out[j + 1] = src[j + 1] * f; out[j + 2] = src[j + 2] * f; out[j + 3] = 255;
    }
    // white outline: selected pixels next to an unselected one (8 neighbours, like a 3x3 erosion)
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const i = y * W + x;
        if (!sel[i]) continue;
        let edge = false;
        for (let dy = -1; dy <= 1 && !edge; dy++) {
          const yy = y + dy;
          if (yy < 0 || yy >= H) continue;
          for (let dx = -1; dx <= 1; dx++) {
            const xx = x + dx;
            if (xx >= 0 && xx < W && !sel[yy * W + xx]) { edge = true; break; }
          }
        }
        if (edge) { const j = i * 4; out[j] = out[j + 1] = out[j + 2] = 255; }
      }
    }
  } else if (mode === 'heat') {
    const [tr, tg, tb] = hexToRgb(targetHex()), coarse = S.dist.coarse;
    for (let i = 0, j = 0; i < n; i++, j += 4) {
      const p = HEAT[coarse[i]], q = 255 * (1 - p);
      out[j] = q + tr * p; out[j + 1] = q + tg * p; out[j + 2] = q + tb * p; out[j + 3] = 255;
    }
  } else if (mode === 'isolate') {
    for (let i = 0, j = 0; i < n; i++, j += 4) {
      if (sel[i]) { out[j] = src[j]; out[j + 1] = src[j + 1]; out[j + 2] = src[j + 2]; }
      else { out[j] = out[j + 1] = out[j + 2] = 255; }
      out[j + 3] = 255;
    }
  } else if (mode === 'categories') {
    const bits = S.cats ? S.cats.bits : null, colors = S.cats ? S.cats.colors : [];
    for (let i = 0, j = 0; i < n; i++, j += 4) {
      let r = src[j] * 0.45, g = src[j + 1] * 0.45, b = src[j + 2] * 0.45;
      const v = bits ? bits[i] : 0;
      if (v) {
        const c = colors[31 - Math.clz32(v)] || [255, 0, 255];  // the last category wins
        r = r * 0.35 + c[0] * 0.65; g = g * 0.35 + c[1] * 0.65; b = b * 0.35 + c[2] * 0.65;
      }
      out[j] = r; out[j + 1] = g; out[j + 2] = b; out[j + 3] = 255;
    }
  }
  viewCtx.putImageData(viewData, 0, 0);
  draw();
  updateStats(sel);
  drawMinis();
}

function updateStats(sel) {
  const box = $('sel-stats');
  if (!S.sid) { box.textContent = 'Open a photo to start.'; return; }
  if (!sel) { box.textContent = 'Pick a color to see the pixels like it.'; return; }
  let n = 0, no = 0;
  const obj = S.obj;
  for (let i = 0; i < sel.length; i++) if (sel[i]) { n++; if (obj && obj[i]) no++; }
  box.textContent = `Selected: ${fmt(100 * n / sel.length)} of the image` + (obj ? ` · ${fmt(100 * no / S.objCount)} of the object` : '');
}

let minisPending = false;
function drawMinis() {
  if (minisPending) return;
  minisPending = true;
  requestAnimationFrame(() => {
    minisPending = false;
    if (!S.adj || !S.dist) return;
    const W = S.width, H = S.height, mw = 120, mh = Math.max(1, Math.round(H * mw / W));
    const sel = selection(), coarse = S.dist.coarse, src = S.adj.data, [tr, tg, tb] = hexToRgb(targetHex());
    for (const [id, kind] of [['mini-heat', 'heat'], ['mini-iso', 'isolate']]) {
      const c = $(id);
      c.width = mw; c.height = mh;
      const cx = c.getContext('2d'), img = cx.createImageData(mw, mh), o = img.data;
      for (let y = 0; y < mh; y++) {
        const sy = Math.min(H - 1, Math.floor((y + 0.5) * H / mh));
        for (let x = 0; x < mw; x++) {
          const i = sy * W + Math.min(W - 1, Math.floor((x + 0.5) * W / mw)), j = (y * mw + x) * 4;
          if (kind === 'heat') {
            const p = HEAT[coarse[i]], q = 255 * (1 - p);
            o[j] = q + tr * p; o[j + 1] = q + tg * p; o[j + 2] = q + tb * p;
          } else if (sel[i]) { o[j] = src[i * 4]; o[j + 1] = src[i * 4 + 1]; o[j + 2] = src[i * 4 + 2]; }
          else { o[j] = o[j + 1] = o[j + 2] = 255; }
          o[j + 3] = 255;
        }
      }
      cx.putImageData(img, 0, 0);
    }
  });
}

function setView(mode) {
  S.view = mode;
  $$('[data-view]').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.view === mode)));
  compose();
}
$$('[data-view]').forEach(b => b.addEventListener('click', () => setView(b.dataset.view)));

// ---------------------------------------------------------------- talking to the server

let inflight = false, again = false;
/** Fetches what the current settings need (adjusted photo, distance map); at most one round at a time. */
async function refresh() {
  if (!S.sid) return;
  if (inflight) { again = true; return; }
  const adjs = adjValues();
  const adjKey = keyOf(adjs);
  const distKey = keyOf({ adjs, hex: targetHex(), ...weights() });
  const needAdj = adjKey !== S.loaded.adj, needDist = distKey !== S.loaded.dist;
  if (!needAdj && !needDist) return;
  inflight = true;
  const prevDen = S.loaded.adj ? JSON.parse(S.loaded.adj).den : 0;
  busy(needAdj && adjs.den > 0 && adjs.den !== prevDen ? 'Denoising… this can take a few seconds' : 'Working…');
  const sid = S.sid;
  try {
    const [img, dist] = await Promise.all([
      needAdj ? postImage(`${API}/adjusted`, { sid, adjs }, false) : null,
      needDist ? postImage(`${API}/distance`, { sid, adjs, hex: targetHex(), ...weights() }, true) : null,
    ]);
    if (sid !== S.sid) return;
    if (img) { S.adj = img; S.loaded.adj = adjKey; }
    if (dist) { S.dist = { fine: channel(dist, 0), coarse: channel(dist, 1) }; S.loaded.dist = distKey; }
    compose();
  } catch (e) {
    handleError(e);
  } finally {
    idle();
    inflight = false;
    if (again) { again = false; refresh(); }
  }
}

async function start(r, { adjs = null, layers = null } = {}) {
  S.sid = r.sid;
  S.width = r.width;
  S.height = r.height;
  S.filename = r.filename || '';
  S.dist = null; S.cats = null; S.obj = null; selCache = null;
  S.expanded = new Set();
  // the sliders: the project's adjustments, or the defaults
  $$('.adj').forEach(s => { s.value = adjs && s.dataset.key in adjs ? adjs[s.dataset.key] : s.dataset.default; });
  syncAdjOutputs();
  S.adj = await decodeImage(await (await fetch(`data:image/jpeg;base64,${r.image}`)).blob(), false);
  S.loaded = { adj: adjs ? null : keyOf(adjValues()), dist: null };
  $('empty').hidden = true;
  ['btn-pick', 'btn-pick-2', 'btn-zoom-out', 'btn-fit', 'btn-zoom-in', 'btn-save', 'btn-save-project', 'btn-report',
    'btn-suggest'].forEach(id => { $(id).disabled = false; });
  if (r.object && r.object.found) {
    const m = await getImage(`${API}/object.png?sid=${S.sid}`, true);
    if (m) {
      S.obj = channel(m, 0).map(v => (v > 127 ? 1 : 0));
      S.objCount = S.obj.reduce((a, v) => a + v, 0) || 1;
    }
  }
  applyLayers(layers || { layers: {}, order: [], history: { undo: 0, redo: 0 } });
  renderSuggestions(r.clusters || []);
  compose();
  fit();
  refresh();
  if (r.object && r.object.found && r.object.message === 'Outline from the cutter') toast(`Using your outline from the cutter (${r.object.percent_of_image.toFixed(0)} % of the image): percentages are also given relative to it.`);
  else if (r.object && r.object.found) toast(`Object found (${r.object.percent_of_image.toFixed(0)} % of the image): percentages are also given relative to it.`);
}

function expire(message) {
  S.sid = null;
  S.adj = S.dist = null;
  viewData = null;
  $('empty').hidden = false;
  ['btn-pick', 'btn-pick-2', 'btn-zoom-out', 'btn-fit', 'btn-zoom-in', 'btn-save', 'btn-save-project', 'btn-report',
    'btn-suggest', 'btn-undo', 'btn-redo'].forEach(id => { $(id).disabled = true; });
  setPicking(false);
  applyLayers({ layers: {}, order: [], history: { undo: 0, redo: 0 } });
  draw();
  updateStats(null);
  toast(message || 'This session has expired. Please open the photo again.', 'warn', 9000);
}

async function openImage(file) {
  if (!file) return;
  const fd = new FormData();
  fd.append('file', file);
  busy('Uploading…', 0);
  try {
    const r = await upload(`${API}/upload`, fd, p => busy(p < 1 ? `Uploading… ${Math.round(p * 100)} %` : 'Looking for the object…', 0));
    await start(r);
  } catch (e) { handleError(e); } finally { idle(); }
}

// Opened from the cutter (/annotate?upload=<id>): start on that photo, with its outline as the object
const fromUpload = new URLSearchParams(location.search).get('upload');
if (fromUpload) {
  history.replaceState(null, '', location.pathname);
  busy('Opening the cut-out…', 0);
  api(`${API}/from_upload/${encodeURIComponent(fromUpload)}`, { method: 'POST' })
    .then(r => start(r)).catch(handleError).finally(idle);
}

$('btn-open').addEventListener('click', () => $('file-input').click());
$('file-input').addEventListener('change', e => { openImage(e.target.files[0]); e.target.value = ''; });
$('drop-input').addEventListener('change', e => { openImage(e.target.files[0]); e.target.value = ''; });
const drop = $('drop');
['dragenter', 'dragover'].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.add('over'); }));
['dragleave', 'drop'].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.remove('over'); }));
drop.addEventListener('drop', e => openImage(e.dataTransfer.files[0]));

// ---------------------------------------------------------------- color, eyedropper, tolerance, weights

function setColor(hex, { fetch = true } = {}) {
  hex = hex.toLowerCase();
  $('color').value = hex;
  $('hex').value = hex;
  $('hex').removeAttribute('aria-invalid');
  if (fetch) refresh();
}
$('color').addEventListener('input', () => setColor($('color').value));
$('hex').addEventListener('change', () => {
  let v = $('hex').value.trim();
  if (!v.startsWith('#')) v = '#' + v;
  if (/^#[0-9a-f]{6}$/i.test(v)) setColor(v);
  else { $('hex').setAttribute('aria-invalid', 'true'); toast('Enter a color as # and six hex digits, e.g. #a0623e.', 'warn'); }
});

function setPicking(on) {
  S.picking = on && !!S.sid;
  $('btn-pick').setAttribute('aria-pressed', String(S.picking));
  stage.classList.toggle('picking', S.picking);
  if (!S.picking) $('loupe').hidden = true;
  draw();
}
$('btn-pick').addEventListener('click', () => setPicking(!S.picking));
$('btn-pick-2').addEventListener('click', () => { setPicking(true); canvas.focus(); });

async function sampleAt(x, y) {
  if (x < 0 || y < 0 || x >= S.width || y >= S.height) return;
  try {
    const r = await api(`${API}/sample`, { json: { sid: S.sid, x, y, brush: brushSize(), adjs: adjValues() } });
    setColor(r.hex);
  } catch (e) { handleError(e); }
}

function setBrush(v) {
  $('brush').value = Math.max(1, Math.min(100, v));
  $('brush-out').textContent = `${brushSize()} px`;
  brushFlashUntil = performance.now() + 1200;
  draw();
  setTimeout(draw, 1250);
}
$('brush').addEventListener('input', () => setBrush(brushSize()));

function setTolerance(v) {
  $('tol').value = Math.max(0, Math.min(parseFloat($('tol').max), v));
  $('tol-out').textContent = tolerance().toFixed(1).replace(/\.0$/, '');
  compose();
}
$('tol').addEventListener('input', () => setTolerance(tolerance()));

['wl', 'wa', 'wb'].forEach(id => $(id).addEventListener('input', () => {
  $(`${id}-out`).textContent = parseFloat($(id).value).toFixed(1);
  refresh();
}));

// ---------------------------------------------------------------- adjustments

function syncAdjOutputs() {
  let any = false;
  $$('.adj').forEach(s => {
    $(`${s.id}-out`).textContent = s.value;
    const off = parseFloat(s.value) !== parseFloat(s.dataset.default);
    document.querySelector(`[data-reset="${s.dataset.key}"]`).disabled = !off;
    any = any || off;
  });
  $('btn-reset-all').disabled = !any;
}
$$('.adj').forEach(s => {
  // denoise is slow: only when the slider is let go
  s.addEventListener(s.dataset.key === 'den' ? 'change' : 'input', () => { syncAdjOutputs(); refresh(); });
  if (s.dataset.key === 'den') s.addEventListener('input', syncAdjOutputs);
});
$$('[data-reset]').forEach(b => b.addEventListener('click', () => {
  const s = $(`adj-${b.dataset.reset}`);
  s.value = s.dataset.default;
  syncAdjOutputs();
  refresh();
}));
$('btn-reset-all').addEventListener('click', () => {
  $$('.adj').forEach(s => { s.value = s.dataset.default; });
  syncAdjOutputs();
  refresh();
});

// ---------------------------------------------------------------- categories

function applyLayers(r) {
  S.layers = r.layers || {};
  S.order = r.order || Object.keys(S.layers);
  S.history = r.history || S.history;
  for (const n of [...S.expanded]) if (!S.layers[n]) S.expanded.delete(n);
  renderCats();
  loadCategoryBits();
}

async function loadCategoryBits() {
  if (!S.sid || !S.order.length) { S.cats = null; if (S.view === 'categories') compose(); return; }
  try {
    const img = await getImage(`${API}/layers.png?sid=${S.sid}&n=${S.history.undo}`, true);
    if (img && img.width === S.width) {
      const n = img.width * img.height, d = img.data, bits = new Uint32Array(n);
      for (let i = 0; i < n; i++) bits[i] = d[i * 4] | (d[i * 4 + 1] << 8) | (d[i * 4 + 2] << 16);
      S.cats = { bits, colors: S.order.map((_, i) => hexToRgb(markOf(i))) };
    } else S.cats = null;
  } catch (e) { S.cats = null; }
  if (S.view === 'categories') compose();
}

async function layerOp(path, payload = {}, message = null) {
  try {
    applyLayers(await api(`${API}/${path}`, { json: { sid: S.sid, ...payload } }));
    if (message) undoToast(message);
  } catch (e) { handleError(e); }
}

function undoToast(message) {
  const t = el('div', { class: 'toast' }, message + ' ');
  t.append(el('button', { class: 'btn small', type: 'button', text: 'Undo', onclick: () => { t.remove(); layerOp('undo'); } }));
  let box = document.querySelector('.toasts');
  if (!box) { box = el('div', { class: 'toasts', role: 'status', 'aria-live': 'polite' }); document.body.append(box); }
  box.append(t);
  setTimeout(() => t.remove(), 8000);
}

function renderCats() {
  const list = $('cats');
  list.textContent = '';
  $('cats-empty').hidden = S.order.length > 0;
  const dl = $('cat-names');
  dl.textContent = '';
  S.order.forEach(name => dl.append(el('option', { value: name })));
  S.order.forEach((name, ci) => {
    const L = S.layers[name];
    const open = S.expanded.has(name);
    const li = el('li', { class: 'cat', 'data-name': name, style: `border-left-color: ${markOf(ci)}` });
    const toggle = el('button', { class: 'icon-btn', type: 'button', 'aria-expanded': String(open),
      'aria-label': `${open ? 'Hide' : 'Show'} the selections of ${name}`, title: open ? 'Hide the selections' : 'Show the selections',
      onclick: () => { open ? S.expanded.delete(name) : S.expanded.add(name); renderCats(); } });
    toggle.innerHTML = open ? ICON.chevronDown : ICON.chevron;
    const nm = el('span', { class: 'name', text: name, title: 'Double-click to rename' });
    nm.addEventListener('dblclick', () => renameCat(name, nm));
    const hasObj = L.object_pct !== null && L.object_pct !== undefined;
    const pct = el('span', { class: 'pct' }, hasObj ? `${fmt(L.object_pct)} of object` : fmt(L.total_pct),
      el('small', { text: hasObj ? `${fmt(L.total_pct)} of image` : 'of the image' }));
    li.append(el('div', { class: 'cat-head' }, toggle, el('span', { class: 'chip', style: `background: ${L.color}`, title: `Color of the first selection: ${L.color}` }), nm, pct,
      iconButton('pencil', `Rename ${name}`, () => renameCat(name, nm)),
      iconButton('trash', `Delete ${name}`, () => layerOp('delete_layer', { category: name }, `Deleted “${name}”.`), 'danger')));
    if (open) {
      const subs = el('ul', { class: 'subs' });
      L.subs.forEach((s, i) => {
        const cb = el('input', { type: 'checkbox', 'aria-label': `Count ${s.label || s.hex} in ${name}`,
          title: 'Count this selection in the category' });
        cb.checked = !!s.active;
        cb.addEventListener('change', () => layerOp('toggle_sublayer', { category: name, index: i }));
        const label = el('input', { type: 'text', value: s.label || s.hex, maxlength: 60, 'aria-label': `Name of selection ${i + 1} in ${name}` });
        label.addEventListener('change', () => layerOp('rename_sublayer', { category: name, index: i, name: label.value }));
        label.addEventListener('keydown', e => { if (e.key === 'Enter') label.blur(); e.stopPropagation(); });
        const hasSubObj = s.pct_object !== null && s.pct_object !== undefined;
        subs.append(el('li', { class: `sub${s.active ? '' : ' off'}` }, cb,
          el('span', { class: 'chip', style: `background: ${s.hex}`, title: s.hex }), label,
          el('span', { class: 'pct', title: `${s.hex} · tolerance ${s.thr}`, text: hasSubObj ? fmt(s.pct_object) : fmt(s.pct) }),
          iconButton('trash', `Delete ${s.label || 'this selection'}`, () => layerOp('delete_sublayer', { category: name, index: i },
            `Deleted “${s.label || 'the selection'}”.`), 'danger')));
      });
      const body = el('div', { class: 'cat-body' }, subs,
        el('img', { class: 'cat-mask', src: `data:image/png;base64,${L.mask}`, alt: `Where ${name} is: white`, width: 320 }));
      li.append(body);
    }
    list.append(li);
  });
  $('btn-undo').disabled = !S.sid || !S.history.undo;
  $('btn-redo').disabled = !S.sid || !S.history.redo;
}

function renameCat(name, nameEl) {
  const input = el('input', { class: 'rename', type: 'text', value: name, maxlength: 60, 'aria-label': 'New name of the category' });
  nameEl.replaceWith(input);
  input.focus();
  input.select();
  let done = false;
  const finish = save => {
    if (done) return;
    done = true;
    const v = input.value.trim();
    if (!save || !v || v === name) { renderCats(); return; }
    if (S.expanded.delete(name)) S.expanded.add(v);
    layerOp('rename_layer', { category: name, name: v });
  };
  input.addEventListener('keydown', e => { if (e.key === 'Enter') finish(true); if (e.key === 'Escape') finish(false); e.stopPropagation(); });
  input.addEventListener('blur', () => finish(true));
}

$('save-form').addEventListener('submit', async ev => {
  ev.preventDefault();
  const name = $('cat-name').value.trim();
  if (!name) { $('cat-name').focus(); toast('Enter a name for the category first.', 'warn'); return; }
  if (!S.dist) { toast('Pick a color first.', 'warn'); return; }
  try {
    const r = await api(`${API}/save`, { json: { sid: S.sid, name, hex: targetHex(), thr: tolerance(), ...weights(), adjs: adjValues() } });
    S.expanded.add(name);
    applyLayers(r);
  } catch (e) { handleError(e); }
});
$('btn-undo').addEventListener('click', () => layerOp('undo'));
$('btn-redo').addEventListener('click', () => layerOp('redo'));

// ---------------------------------------------------------------- suggested colors

function renderSuggestions(clusters) {
  const box = $('suggestions');
  box.textContent = '';
  clusters.forEach(c => {
    const name = c.name ? c.name[0].toUpperCase() + c.name.slice(1) : c.label;
    box.append(el('button', { type: 'button', title: `Use ${c.hex}${c.munsell ? ` (≈ ${c.munsell})` : ''}`, onclick: () => setColor(c.hex) },
      el('i', { style: `background: ${c.hex}` }), `${name} · ${c.percent.toFixed(1)} %`));
  });
}
$('suggest-form').addEventListener('submit', async ev => {
  ev.preventDefault();
  const btn = $('btn-suggest');
  btn.disabled = true;
  busy('Grouping the colors…');
  try {
    const r = await api(`${API}/cluster`, { json: { sid: S.sid, k: parseInt($('k').value, 10), l: parseFloat($('l-thresh').value),
      c: parseFloat($('c-thresh').value), ab: parseFloat($('ab-step').value), adjs: adjValues() } });
    renderSuggestions(r.clusters);
    (r.notes || []).forEach(n => toast(n, 'warn'));
  } catch (e) { handleError(e); } finally { btn.disabled = !S.sid; idle(); }
});

// ---------------------------------------------------------------- report and project

const dialog = $('report-dialog');
$('btn-report').addEventListener('click', async () => {
  const body = $('report-body');
  body.textContent = 'Preparing the preview…';
  $('report-pdf').href = `${API}/report?sid=${S.sid}`;
  dialog.showModal();
  try {
    const r = await api(`${API}/report_data?sid=${S.sid}`);
    body.textContent = '';
    body.append(el('div', { class: 'report-images' },
      el('figure', {}, el('img', { src: `data:image/jpeg;base64,${r.original}`, alt: 'The photo as uploaded' }), el('figcaption', { class: 'small muted', text: 'Original' })),
      el('figure', {}, el('img', { src: `data:image/jpeg;base64,${r.adjusted}`, alt: 'The photo with the adjustments' }), el('figcaption', { class: 'small muted', text: 'Adjusted (used for marking)' }))));
    if (!r.layers.length) body.append(el('p', { class: 'muted', text: 'No categories saved yet.' }));
    r.layers.forEach(L => {
      const share = L.object_pct !== null && L.object_pct !== undefined ? `${fmt(L.object_pct)} of the object · ${fmt(L.total_pct)} of the image` : `${fmt(L.total_pct)} of the image`;
      const rows = L.subs.map(s => el('tr', {}, el('td', {}, el('span', { class: 'swatch', style: `display:inline-block;width:0.9rem;height:0.9rem;border-radius:3px;vertical-align:-0.1rem;background:${s.hex}` }), ` ${s.label || s.hex}`),
        el('td', { class: 'num', text: s.hex }), el('td', { class: 'num', text: String(s.thr) }), el('td', { class: 'num', text: fmt(s.pct) })));
      body.append(el('h3', { style: 'margin-top: 1.2rem', text: `${L.name} — ${share}` }),
        el('div', { class: 'report-images' }, el('figure', {}, el('img', { src: `data:image/jpeg;base64,${L.image}`, alt: `Only ${L.name}` })),
          el('div', { class: 'table-wrap' }, el('table', { class: 'data' },
            el('thead', {}, el('tr', {}, ...['Selection', 'Color', 'Tolerance', '% of image'].map((h, i) => el('th', { class: i ? 'num' : '', text: h })))),
            el('tbody', {}, ...rows)))));
    });
  } catch (e) { dialog.close(); handleError(e); }
});
['report-close', 'report-cancel'].forEach(id => $(id).addEventListener('click', () => dialog.close()));

$('btn-save-project').addEventListener('click', async () => {
  try {
    const data = await api(`${API}/export_project?sid=${S.sid}`);
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([JSON.stringify(data)], { type: 'application/json' }));
    const stem = (S.filename.replace(/\.[^.]+$/, '') || 'project').replace(/[^\w-]+/g, '_').slice(0, 40);
    a.download = `flaca_${stem}.json`;
    document.body.append(a);
    a.click();
    setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 1000);
  } catch (e) { handleError(e); }
});
$('btn-open-project').addEventListener('click', () => $('project-input').click());
$('project-input').addEventListener('change', async e => {
  const f = e.target.files[0];
  e.target.value = '';
  if (!f) return;
  let proj;
  try { proj = JSON.parse(await f.text()); } catch (err) { toast('This file is not a FLACA project.', 'error'); return; }
  busy('Opening the project…', 0);
  try {
    const r = await api(`${API}/import_project`, { json: proj });
    await start(r, { adjs: r.adjs, layers: r });
    if (r.state) restoreTool(r.state);
  } catch (err) { handleError(err); } finally { idle(); }
});

/** The color, tolerance and weights a project was saved with. */
function restoreTool(st) {
  if (st.hex) setColor(st.hex, { fetch: false });
  if (st.tolerance !== undefined) setTolerance(st.tolerance);
  for (const [id, key] of [['wl', 'wl'], ['wa', 'wa'], ['wb', 'wb']]) {
    if (st[key] !== undefined) { $(id).value = st[key]; $(`${id}-out`).textContent = parseFloat(st[key]).toFixed(1); }
  }
  refresh();
}

// ---------------------------------------------------------------- keys

window.addEventListener('keydown', e => {
  const t = e.target;
  if (t && (t.tagName === 'INPUT' || t.tagName === 'TEXTAREA' || t.tagName === 'SELECT' || t.isContentEditable)) return;
  if (dialog.open || !S.sid) return;
  const mod = e.ctrlKey || e.metaKey;
  const k = e.key;
  if (mod && k.toLowerCase() === 'z') { e.preventDefault(); layerOp(e.shiftKey ? 'redo' : 'undo'); return; }
  if (mod && k.toLowerCase() === 'y') { e.preventDefault(); layerOp('redo'); return; }
  if (mod || e.altKey) return;
  if (e.code === 'Space') { S.space = true; if (t === canvas) e.preventDefault(); return; }
  const views = { 1: 'photo', 2: 'highlight', 3: 'heat', 4: 'isolate', 5: 'categories' };
  if (views[k]) setView(views[k]);
  else if (k === 'i' || k === 'I') setPicking(!S.picking);
  else if (k === 'Escape') setPicking(false);
  else if (k === 'f' || k === 'F' || k === '0') fit();
  else if (k === '+' || k === '=') zoomAt(1.25);
  else if (k === '-' || k === '_') zoomAt(0.8);
  else if (k === '[') setBrush(brushSize() - 2);
  else if (k === ']') setBrush(brushSize() + 2);
  else if (k === ',') setTolerance(tolerance() - 0.5);
  else if (k === '.') setTolerance(tolerance() + 0.5);
  else if (k.startsWith('Arrow') && t === canvas) {
    const step = 60 * T.dpr;
    T.ox += k === 'ArrowLeft' ? step : k === 'ArrowRight' ? -step : 0;
    T.oy += k === 'ArrowUp' ? step : k === 'ArrowDown' ? -step : 0;
    draw();
  } else return;
  e.preventDefault();
});
window.addEventListener('keyup', e => { if (e.code === 'Space') S.space = false; });
$('btn-zoom-in').addEventListener('click', () => zoomAt(1.25));
$('btn-zoom-out').addEventListener('click', () => zoomAt(0.8));
$('btn-fit').addEventListener('click', fit);

syncAdjOutputs();
setBrush(brushSize());
brushFlashUntil = 0;
updateStats(null);
window.flacaAnnotate = { S, compose, refresh, selection, setColor, setTolerance, setView, layerOp, get T() { return T; } };
