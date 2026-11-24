// The cutting tool: outline an object (by hand or automatically), export it or measure its colors.

import { api, busy, dropzone, toast, upload as uploadFile, withButton } from './app.js';
import { PolygonEditor } from './polyedit.js';

const $ = id => document.getElementById(id);
const page = JSON.parse($('page-data').textContent);
let up = page.upload;

const COLORS = ['255,255,255', '0,0,0', '128,128,128', '255,0,0', '0,255,0', '0,0,255', '255,255,0', '0,255,255',
  '255,0,255', '255,165,0', '128,0,128', '0,128,0', '255,192,203', '0,128,128', '165,42,42', '245,245,220',
  '128,0,0', '0,0,128', '255,215,0', '192,192,192', '75,0,130', '250,128,114', '64,224,208', '107,142,35'];
let background = COLORS[0];

const editor = new PolygonEditor($('canvas'), {
  onChange: (ed, viewOnly) => {
    $('zoom').textContent = `${ed.zoomPercent} %`;
    if (viewOnly) return;
    const polys = ed.getPolygons();
    const pts = ed.polys.reduce((a, p) => a + p.pts.length, 0);
    $('status').textContent = ed.drawing ? `Drawing: ${ed.drawing.pts.length} points — click the first point or press C to close.`
      : polys.length ? `${polys.length} outline${polys.length > 1 ? 's' : ''}, ${pts} points.` : 'Click on the image to start an outline, or use Auto-detect.';
    $('btn-undo').disabled = !ed.undoStack.length;
    $('btn-redo').disabled = !ed.redoStack.length;
    $('btn-close').disabled = !ed.drawing;
    $('btn-clear').disabled = !ed.polys.length;
  },
  onStatus: msg => { $('status').textContent = msg; },
});

// ---------------------------------------------------------------- swatches

const sw = $('swatches');
COLORS.forEach((c, i) => {
  const b = document.createElement('button');
  b.type = 'button';
  b.style.background = `rgb(${c})`;
  b.title = `Background rgb(${c})`;
  b.setAttribute('aria-label', `Background color rgb(${c})`);
  b.setAttribute('aria-pressed', String(i === 0));
  b.onclick = () => { background = c; sw.querySelectorAll('button').forEach(x => x.setAttribute('aria-pressed', String(x === b))); };
  sw.appendChild(b);
});

// ---------------------------------------------------------------- loading

async function loadUpload(u) {
  up = u;
  const res = await fetch(u.preview_url);
  if (!res.ok) throw new Error('The image could not be loaded.');
  const bmp = await createImageBitmap(await res.blob());
  $('empty').hidden = true;
  editor.setImage(bmp, u.width, u.height);
  const polys = (u.outline && u.outline.polygons) || [];
  if (polys.length) editor.setPolygons(polys);
  else editor.onChange(editor);
  ['btn-auto', 'btn-new', 'btn-fit', 'btn-analyze', 'btn-annotate', 'btn-png-alpha', 'btn-png-flat'].forEach(id => { $(id).disabled = false; });
  history.replaceState(null, '', `/cut?upload=${u.id}${page.back ? '&back=check' : ''}`);
}

dropzone($('drop'), async file => {
  const b = busy($('editor'), 'Uploading…');
  try {
    const u = await uploadFile('/api/v1/uploads', (() => { const f = new FormData(); f.append('file', file); return f; })(),
      p => b.say(p < 1 ? `Uploading… ${Math.round(p * 100)} %` : 'Reading the image…'));
    await loadUpload(u);
  } catch (e) { toast(e.message, 'error'); } finally { b.done(); }
});

// ---------------------------------------------------------------- actions

$('btn-auto').addEventListener('click', () => withButton($('btn-auto'), async () => {
  try {
    const u = await api(`/api/v1/uploads/${up.id}/detect`, { json: { multi: $('multi').checked } });
    up = u;
    const polys = u.outline.polygons || [];
    if (!polys.length) toast((u.outline.detection && u.outline.detection.message) || 'No object found.', 'warn');
    else { editor.setPolygons(polys); toast(u.outline.detection.message, u.outline.detection.confidence === 'high' ? 'info' : 'warn'); }
  } catch (e) { toast(e.message, 'error'); }
}, 'Detecting…'));
$('btn-new').addEventListener('click', () => editor.newOutline());
$('btn-close').addEventListener('click', () => editor.closeCurrent());
$('btn-undo').addEventListener('click', () => editor.undo());
$('btn-redo').addEventListener('click', () => editor.redo());
$('btn-fit').addEventListener('click', () => editor.fit());
$('btn-clear').addEventListener('click', () => { if (confirm('Remove all outlines?')) editor.clear(); });

async function saveOutline() {
  const polys = editor.getPolygons();
  return api(`/api/v1/uploads/${up.id}/outline`, { method: 'PUT', json: polys.length ? { mode: 'polygons', polygons: polys } : { mode: 'none' } });
}

$('btn-analyze').addEventListener('click', () => withButton($('btn-analyze'), async () => {
  try { await saveOutline(); location.href = `/color/check/${up.id}`; } catch (e) { toast(e.message, 'error'); }
}));

$('btn-annotate').addEventListener('click', () => withButton($('btn-annotate'), async () => {
  try { await saveOutline(); location.href = `/annotate?upload=${up.id}`; } catch (e) { toast(e.message, 'error'); }
}));

async function exportPng(alpha, btn) {
  const polys = editor.getPolygons();
  if (!polys.length) { toast('Draw or detect an outline first.', 'warn'); return; }
  await withButton(btn, async () => {
    const res = await fetch(`/api/v1/uploads/${up.id}/cut`, { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ polygons: polys, background, alpha, crop: $('crop').checked }) });
    if (!res.ok) { let m = 'The export failed.'; try { m = (await res.json()).message || m; } catch (e) {} toast(m, 'error'); return; }
    const a = document.createElement('a');
    a.href = URL.createObjectURL(await res.blob());
    a.download = alpha ? 'cut_alpha.png' : 'cut_flat.png';
    document.body.appendChild(a); a.click();
    setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 1000);
  }, 'Preparing…');
}
$('btn-png-alpha').addEventListener('click', () => exportPng(true, $('btn-png-alpha')));
$('btn-png-flat').addEventListener('click', () => exportPng(false, $('btn-png-flat')));

if (page.back && up) {
  $('back-card').hidden = false;
  $('btn-cancel').href = `/color/check/${up.id}`;
  $('btn-use').addEventListener('click', () => withButton($('btn-use'), async () => {
    try { await saveOutline(); location.href = `/color/check/${up.id}`; } catch (e) { toast(e.message, 'error'); }
  }));
}

if (up) loadUpload(up).catch(e => toast(e.message, 'error'));
window.flacaCutter = { editor }; // for tests and debugging
