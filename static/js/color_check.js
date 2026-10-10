// Step 2 of the color analysis: check (or change) the outline, choose settings, analyze.

import { api, busy, toast, withButton } from './app.js';
import { loadLabels, loadPhoto } from './labelview.js';

const $ = id => document.getElementById(id);
const page = JSON.parse($('page-data').textContent);
let upload = page.upload;
const params = new URLSearchParams(location.search);

const canvas = $('canvas');
const ctx = canvas.getContext('2d');
let photo = null;        // ImageData of the preview
let mask = null;         // {width, height, data} analyzed area at preview size
let scaleF = 1;          // preview px per original px
let mode = 'view';       // 'view' | 'smart' | 'scale'
let smartPoints = [];    // [[x, y, 1|0], ...] original px
let scalePts = [];
let kTouched = false;

// ---------------------------------------------------------------- drawing

function draw() {
  if (!photo) return;
  const out = ctx.createImageData(photo.width, photo.height);
  const s = photo.data, o = out.data, m = mask ? mask.data : null;
  for (let i = 0, j = 0; i < photo.width * photo.height; i++, j += 4) {
    const inside = !m || m[i] > 127;
    const f = inside ? 1 : 0.32;
    o[j] = s[j] * f; o[j + 1] = s[j + 1] * f; o[j + 2] = s[j + 2] * f; o[j + 3] = s[j + 3];
  }
  ctx.putImageData(out, 0, 0);
  const lw = Math.max(2, photo.width / 500);
  const polys = (upload.outline && upload.outline.polygons) || [];
  for (const poly of polys) {
    ctx.beginPath();
    poly.forEach(([x, y], i) => (i ? ctx.lineTo(x * scaleF, y * scaleF) : ctx.moveTo(x * scaleF, y * scaleF)));
    ctx.closePath();
    ctx.lineWidth = lw * 2.2; ctx.strokeStyle = 'rgba(255,255,255,0.9)'; ctx.stroke();
    ctx.lineWidth = lw; ctx.strokeStyle = '#e11d74'; ctx.stroke();
  }
  for (const [x, y, lab] of smartPoints) {
    ctx.beginPath(); ctx.arc(x * scaleF, y * scaleF, lw * 3.2, 0, 2 * Math.PI);
    ctx.fillStyle = lab ? '#16a34a' : '#dc2626'; ctx.fill();
    ctx.lineWidth = lw; ctx.strokeStyle = '#fff'; ctx.stroke();
  }
  const sc = upload.scale ? [[upload.scale.line[0], upload.scale.line[1]], [upload.scale.line[2], upload.scale.line[3]]] : null;
  const line = scalePts.length ? scalePts : sc;
  if (line) {
    ctx.lineWidth = lw * 1.5; ctx.strokeStyle = '#facc15';
    ctx.beginPath(); ctx.moveTo(line[0][0] * scaleF, line[0][1] * scaleF);
    if (line[1]) ctx.lineTo(line[1][0] * scaleF, line[1][1] * scaleF);
    ctx.stroke();
    for (const p of line) { ctx.beginPath(); ctx.arc(p[0] * scaleF, p[1] * scaleF, lw * 2.5, 0, 2 * Math.PI); ctx.fillStyle = '#facc15'; ctx.fill(); }
  }
}

async function refreshMask() {
  mask = await loadLabels(`/api/v1/uploads/${upload.id}/mask.png?t=${Date.now()}`);
  draw();
}

// ---------------------------------------------------------------- outline state

function showOutline() {
  const o = upload.outline || {};
  const d = o.detection;
  const msg = $('outline-msg'), badge = $('confidence');
  msg.className = 'notice';
  badge.hidden = true;
  if (upload.mesh) {
    // The texture of a 3D model: the model decides which texels are measured
    $('outline-h').textContent = 'Check the settings';
    msg.textContent = 'The texture of your 3D model: only the texture pixels the model uses are measured (shown bright), each with the surface it covers on the model.';
    ['btn-detect', 'btn-whole', 'btn-adjust', 'multi-label', 'tool-row'].forEach(id => { $(id).hidden = true; });
    return;
  }
  $('btn-detect').hidden = !(o.mode === 'none' && !upload.has_alpha);
  $('btn-whole').hidden = o.mode === 'none' || o.mode === 'alpha';
  $('btn-adjust').textContent = o.mode === 'none' ? 'Draw an outline' : 'Adjust outline';
  if (o.mode === 'alpha') {
    msg.textContent = 'The image is already cut out: its transparent background is not measured.';
  } else if (o.mode === 'polygons') {
    msg.textContent = 'Your own outline is used.';
    msg.classList.add('ok');
  } else if (o.mode === 'mask') {
    msg.textContent = 'The outline of an earlier analysis is used.';
    msg.classList.add('ok');
  } else if (o.mode === 'auto' && d) {
    msg.textContent = d.message + (d.n_objects > 1 ? ` (${d.n_objects} objects)` : '');
    badge.hidden = false;
    badge.className = 'badge ' + { high: 'ok', medium: 'warn', low: 'danger' }[d.confidence];
    badge.textContent = { high: 'Outline: good', medium: 'Outline: please check', low: 'Outline: unsure' }[d.confidence];
    if (d.confidence !== 'high') msg.classList.add('warn');
  } else {
    msg.textContent = d && d.method === 'none' ? d.message : 'The whole image will be measured.';
  }
}

async function setUpload(u) {
  upload = u;
  showOutline();
  await refreshMask();
  suggestK();
}

async function detect(multi = $('multi').checked) {
  const b = busy($('stage'), 'Finding the object…');
  try {
    await setUpload(await api(`/api/v1/uploads/${upload.id}/detect`, { json: { multi } }));
  } catch (e) {
    toast(e.message, 'error');
  } finally { b.done(); }
}

$('btn-whole').addEventListener('click', async () => {
  try { await setUpload(await api(`/api/v1/uploads/${upload.id}/outline`, { method: 'PUT', json: { mode: 'none' } })); }
  catch (e) { toast(e.message, 'error'); }
});
$('btn-detect').addEventListener('click', () => detect());
$('multi').addEventListener('change', () => detect());
$('btn-good').addEventListener('click', () => $('settings').requestSubmit());

// ---------------------------------------------------------------- suggested k

let suggestTimer = null;
function suggestK() {
  clearTimeout(suggestTimer);
  suggestTimer = setTimeout(async () => {
    const help = $('k-suggest');
    help.textContent = 'Counting the distinct colors…';
    try {
      const r = await api(`/api/v1/uploads/${upload.id}/suggest-k`);
      help.innerHTML = '';
      help.append(`We found about ${r.k} distinct colors. `);
      if (!kTouched) $('k').value = r.k;
      else {
        const use = document.createElement('button');
        use.type = 'button'; use.className = 'btn small'; use.textContent = `Use ${r.k}`;
        use.onclick = () => { $('k').value = r.k; kTouched = false; use.remove(); };
        help.append(use);
      }
      drawCurve(r);
    } catch (e) { help.textContent = ''; }
  }, 150);
}

function drawCurve(r) {
  const box = $('k-curve');
  if (!r.curve || !r.curve.length) { box.textContent = ''; return; }
  const W = 300, H = 90, pad = 18;
  const ks = r.curve.map(c => c.k), sil = r.curve.map(c => c.silhouette), ine = r.curve.map(c => c.inertia);
  const x = k => pad + (k - ks[0]) / Math.max(1, ks[ks.length - 1] - ks[0]) * (W - 2 * pad);
  const ys = v => H - pad - (v - Math.min(...sil)) / Math.max(1e-9, Math.max(...sil) - Math.min(...sil)) * (H - 2 * pad);
  const yi = v => H - pad - (v - Math.min(...ine)) / Math.max(1e-9, Math.max(...ine) - Math.min(...ine)) * (H - 2 * pad);
  const path = (f, arr) => arr.map((v, i) => `${i ? 'L' : 'M'}${x(ks[i]).toFixed(1)},${f(v).toFixed(1)}`).join(' ');
  box.innerHTML = `<svg viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="Silhouette and inertia by k">
    <path d="${path(yi, ine)}" fill="none" stroke="currentColor" stroke-opacity="0.35" stroke-width="1.5"/>
    <path d="${path(ys, sil)}" fill="none" stroke="var(--primary)" stroke-width="2"/>
    <line x1="${x(r.k)}" x2="${x(r.k)}" y1="6" y2="${H - pad}" stroke="var(--accent)" stroke-dasharray="3 2"/>
    ${ks.map(k => `<text x="${x(k)}" y="${H - 4}" font-size="9" text-anchor="middle" fill="currentColor">${k}</text>`).join('')}
  </svg><div class="small muted">Teal: silhouette (higher = better separated) · grey: within-group spread (elbow ${r.elbow}) · dashed: suggestion</div>`;
}
$('k').addEventListener('input', () => { kTouched = true; });

// ---------------------------------------------------------------- canvas interaction (smart, scale)

function eventPx(ev) {
  const r = canvas.getBoundingClientRect();
  return [(ev.clientX - r.left) * canvas.width / r.width / scaleF, (ev.clientY - r.top) * canvas.height / r.height / scaleF];
}

canvas.addEventListener('contextmenu', ev => { if (mode !== 'view') ev.preventDefault(); });
canvas.addEventListener('mousedown', async ev => {
  if (mode === 'smart') {
    ev.preventDefault();
    const [x, y] = eventPx(ev);
    smartPoints.push([x, y, ev.button === 2 || ev.altKey ? 0 : 1]);
    draw();
    await runSmart();
  } else if (mode === 'scale') {
    const p = eventPx(ev);
    if (scalePts.length >= 2) scalePts = [];
    scalePts.push(p);
    $('scale-save').disabled = scalePts.length < 2;
    draw();
  }
});

async function runSmart() {
  if (!smartPoints.length) { await detect(); return; }
  $('smart-status').textContent = 'Working…';
  try {
    await setUpload(await api(`/api/v1/uploads/${upload.id}/smart`, { json: { points: smartPoints } }));
    $('smart-status').textContent = `${smartPoints.length} point${smartPoints.length > 1 ? 's' : ''}`;
  } catch (e) { $('smart-status').textContent = e.message; }
}

async function smartReady() {
  let st = await api('/api/v1/smart/status');
  if (st.ready) return true;
  if (!st.available) return false;
  if (!confirm(`Smart selection needs a one-time download of about ${st.size_mb} MB. Download it now?`)) return false;
  const b = busy($('stage'), 'Downloading the smart selection model…');
  try {
    st = await api('/api/v1/smart/download', { json: {} });
    while (st.downloading) {
      b.say(`Downloading the smart selection model… ${Math.round(st.progress * 100)} %`);
      await new Promise(r => setTimeout(r, 700));
      st = await api('/api/v1/smart/status');
    }
  } finally { b.done(); }
  if (st.error) { toast(st.error, 'error'); $('btn-smart').hidden = true; return false; }
  return st.ready;
}

if (page.smart && page.smart.available) {
  $('btn-smart').hidden = false;
  $('btn-smart').addEventListener('click', async () => {
    if (!(await smartReady())) return;
    mode = 'smart';
    smartPoints = [];
    $('smart-panel').hidden = false;
    $('scale-panel').hidden = true;
    $('stage').classList.add('interactive');
    $('smart-status').textContent = 'Click on the object.';
  });
  $('smart-undo').addEventListener('click', async () => { smartPoints.pop(); draw(); await runSmart(); });
  $('smart-done').addEventListener('click', () => { mode = 'view'; $('smart-panel').hidden = true; $('stage').classList.remove('interactive'); });
}

function showScale() {
  const sc = upload.scale;
  $('scale-info').textContent = sc ? `Scale: ${sc.length} ${sc.unit} = ${Math.hypot(sc.line[2] - sc.line[0], sc.line[3] - sc.line[1]).toFixed(0)} px (${(sc.px_per_mm * 10).toFixed(1)} px per cm)` : '';
  $('scale-clear').hidden = !sc;
}
$('btn-scale').addEventListener('click', () => {
  mode = 'scale'; scalePts = [];
  $('scale-panel').hidden = false; $('smart-panel').hidden = true;
  $('stage').classList.add('interactive');
  $('scale-length').focus();
});
$('scale-cancel').addEventListener('click', () => { mode = 'view'; scalePts = []; $('scale-panel').hidden = true; $('stage').classList.remove('interactive'); draw(); });
$('scale-save').addEventListener('click', async () => {
  const length = parseFloat($('scale-length').value);
  if (!(length > 0) || scalePts.length < 2) { toast('Click both ends of the scale bar and enter its length.', 'warn'); return; }
  try {
    upload = await api(`/api/v1/uploads/${upload.id}/scale`, { method: 'PUT', json: {
      x1: scalePts[0][0], y1: scalePts[0][1], x2: scalePts[1][0], y2: scalePts[1][1], length, unit: $('scale-unit').value } });
    mode = 'view'; scalePts = []; $('scale-panel').hidden = true; $('stage').classList.remove('interactive');
    showScale(); draw();
  } catch (e) { toast(e.message, 'error'); }
});
$('scale-clear').addEventListener('click', async () => {
  upload = await api(`/api/v1/uploads/${upload.id}/scale`, { method: 'DELETE' });
  scalePts = []; showScale(); draw();
});

// ---------------------------------------------------------------- settings

const form = $('settings');
const NUMERIC = new Set(['k', 'L_thresh', 'C_thresh', 'ab_step', 'weight_L', 'weight_a', 'weight_b', 'weight_C', 'weight_h',
  'random_seed', 'shrink_img', 'point_size', 'top_n_chroma', 'top_n_achro', 'exclude_edge_px', 'glare_L', 'glare_C',
  'shadow_L', 'smooth_size', 'texture_k', 'texture_size']);

function readParams() {
  const p = {};
  for (const elx of form.elements) {
    if (!elx.name) continue;
    if (elx.type === 'checkbox') p[elx.name] = elx.checked;
    else if (NUMERIC.has(elx.name)) p[elx.name] = elx.value === '' ? null : Number(elx.value);
    else p[elx.name] = elx.value;
  }
  if (!$('edge-on').checked) p.exclude_edge_px = 0;
  return p;
}

function writeParams(p) {
  for (const elx of form.elements) {
    if (!elx.name || !(elx.name in p)) continue;
    if (elx.type === 'checkbox') elx.checked = !!p[elx.name];
    else elx.value = p[elx.name] === null ? '' : p[elx.name];
  }
  $('edge-on').checked = p.exclude_edge_px > 0;
  if (p.exclude_edge_px > 0) form.elements.exclude_edge_px.value = p.exclude_edge_px;
  syncForm();
}

function syncForm() {
  $('edge-field').hidden = !$('edge-on').checked;
  const out = form.querySelector('#edge-field output');
  out.textContent = `${form.elements.exclude_edge_px.value} px`;
  $('texture-k-field').hidden = !$('texture-on').checked;
  const p = readParams();
  const changes = [];
  if (p.exclude_glare) changes.push('glare left out');
  if (p.exclude_shadow) changes.push('deep shadows left out');
  if (p.exclude_achromatic) changes.push('dark and grey areas left out');
  if (p.exclude_edge_px) changes.push('edge band left out');
  if (p.smooth_size) changes.push('speckles cleaned up');
  if (p.scaled_weights) changes.push('scaled weights');
  const w = $('changes-warning');
  w.hidden = !changes.length;
  w.textContent = changes.length ? `Optional extras on (${changes.join(', ')}): the percentages will differ from the plain method.` : '';
}
form.addEventListener('input', syncForm);
form.addEventListener('change', syncForm);

$('btn-reset').addEventListener('click', () => { writeParams(page.defaults); kTouched = false; suggestK(); });

// ---------------------------------------------------------------- repeat an earlier analysis (its JSON export)

$('btn-repeat').addEventListener('click', () => $('repeat-file').click());
$('repeat-file').addEventListener('change', async ev => {
  const f = ev.target.files[0];
  ev.target.value = '';
  if (!f) return;
  let saved;
  try { saved = JSON.parse(await f.text()); } catch (e) { toast('This file is not a FLACA JSON export.', 'error'); return; }
  const run = settingsOnly => api('/api/v1/analyses/reproduce', { json: { upload_id: upload.id, reproduce: saved, settings_only: settingsOnly } });
  const b = busy($('stage'), 'Repeating the analysis…');
  try {
    location.href = (await run(false)).url;
  } catch (e) {
    if (e.status === 409 && confirm(`${e.message}\n\nUse only its settings for this image?`)) {
      try { location.href = (await run(true)).url; return; } catch (e2) { toast(e2.message, 'error'); }
    } else if (e.status !== 409) toast(e.message, 'error');
    b.done();
  }
});

form.addEventListener('submit', async ev => {
  ev.preventDefault();
  $('analyze-error').hidden = true;
  const btn = $('btn-analyze');
  await withButton(btn, async () => {
    const b = busy($('stage'), 'Measuring colors…');
    try {
      const r = await api('/api/v1/analyses', { json: { upload_id: upload.id, params: readParams() } });
      location.href = r.url;
    } catch (e) {
      b.done();
      $('analyze-error').textContent = e.message;
      $('analyze-error').hidden = false;
    }
  }, 'Measuring…');
});

// ---------------------------------------------------------------- start

(async function init() {
  const b = busy($('stage'), 'Loading the photo…');
  try {
    photo = await loadPhoto(upload.preview_url);
    canvas.width = photo.width; canvas.height = photo.height;
    scaleF = photo.width / upload.width;
    const from = params.get('from');
    if (from) {
      try { writeParams((await api(`/api/v1/analyses/${from}`)).params); kTouched = true; } catch (e) { /* expired */ }
    } else syncForm();
    showScale();
    b.done();
    const o = upload.outline || {};
    if (!upload.mesh && o.mode === 'none' && !upload.has_alpha && params.get('detect') !== '0' && !o.detection) await detect(false);
    else { showOutline(); await refreshMask(); suggestK(); }
  } catch (e) {
    b.done();
    $('outline-msg').className = 'notice error';
    $('outline-msg').textContent = e.message || 'The photo could not be loaded.';
  }
})();
