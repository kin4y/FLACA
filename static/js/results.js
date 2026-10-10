// Color analysis results: image views, the editable color list, shape, statistics, charts.
// Every view is drawn in the browser from one label map (see labelview.js). Renaming,
// hiding and merging colors are applied here at once and saved on the server, so the
// downloads include them.

import { api, capitalize as cap, el, fmtArea, fmtInt, isAdvanced, toast } from './app.js';
import { LabelView, loadLabels, loadPhoto } from './labelview.js';
import { abChart, achroChart, barChart, downloadPng, pieChart } from './charts.js';

export { fmtArea };

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

// Texture groups: light (smooth) to dark (rough)
const TEXTURE_COLORS = [[253, 231, 37], [94, 201, 98], [33, 145, 140], [59, 82, 139], [68, 1, 84], [180, 222, 44],
  [53, 183, 121], [49, 104, 142], [72, 40, 120], [144, 215, 67], [30, 155, 138], [40, 174, 128]];

const EYE = '<svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true"><path fill="none" stroke="currentColor" stroke-width="2" d="M1 12s4-7 11-7 11 7 11 7-4 7-11 7S1 12 1 12z"/><circle cx="12" cy="12" r="3" fill="none" stroke="currentColor" stroke-width="2"/></svg>';
const EYE_OFF = '<svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true"><path fill="none" stroke="currentColor" stroke-width="2" d="M1 12s4-7 11-7 11 7 11 7-4 7-11 7S1 12 1 12z"/><path stroke="currentColor" stroke-width="2" d="M3 3l18 18"/></svg>';

export async function initResults({ analysisUrl }) {
  const status = $('#view-status');
  let data;
  try {
    data = await api(analysisUrl);
  } catch (e) {
    status.textContent = e.message;
    return;
  }
  const [photo, labels] = await Promise.all([loadPhoto(data.preview.photo_url), loadLabels(data.preview.labels_url)]);
  const canvas = $('#view-canvas');
  const k = data.original_clusters.length;
  const view = new LabelView(canvas, photo, labels, data.original_clusters);
  const state = { mode: 'highlight', selected: null, grouping: 'color' };
  let textureLabels = null;
  const textureGroups = data.texture ? data.texture.groups.map((g, i) => ({ ...g, rgb: TEXTURE_COLORS[i % TEXTURE_COLORS.length],
    display: `${g.label} ${g.name}` })) : [];

  // ---------------------------------------------------------------- the current (edited) clusters
  let groups = [], byIndex = new Map();
  function useData(d) {
    data = d;
    groups = d.clusters.map(c => ({ ...c, display: `${cap(c.name) || c.label} (${c.label})` }));
    byIndex = new Map(groups.map(g => [g.index, g]));
    if (state.grouping === 'color') applyToView();
    if (state.selected !== null && !byIndex.has(state.selected)) state.selected = null;
  }
  function applyToView() {
    const pal = new Array(k).fill(null).map(() => ({ rgb: [255, 0, 255] }));
    groups.forEach(g => { pal[g.index] = { rgb: g.rgb }; });
    view.setPalette(pal);
    view.setRemap(Object.fromEntries(data.remap.map((r, i) => [i, r])));
    view.hidden = new Set(data.edits.hidden);
  }
  useData(data);
  if (groups.length) state.selected = groups[0].index;

  async function saveEdits(edits, message, undoEdits) {
    try {
      useData(await api(`${analysisUrl}/edits`, { method: 'PUT', json: edits }));
      redraw();
      if (message) {
        const t = el('div', { class: 'toast' }, message + ' ');
        if (undoEdits) t.append(el('button', { class: 'btn small', type: 'button', text: 'Undo', onclick: () => { t.remove(); saveEdits(undoEdits); } }));
        let box = document.querySelector('.toasts');
        if (!box) { box = el('div', { class: 'toasts', role: 'status', 'aria-live': 'polite' }); document.body.append(box); }
        box.append(t);
        setTimeout(() => t.remove(), 8000);
      }
    } catch (e) { toast(e.message, 'error'); }
  }
  const currentEdits = () => JSON.parse(JSON.stringify(data.edits));

  // ---------------------------------------------------------------- the color list
  const list = $('#cluster-list');
  let dragFrom = null;
  let mergeFrom = null;   // keyboard merge: M on a color, then Enter on the color to merge it into

  function renderList() {
    // keep the keyboard focus on the same row (or its button) across the rebuild
    const active = document.activeElement;
    const focusRow = active && list.contains(active) ? active.closest('.cluster') : null;
    const focusIndex = focusRow ? focusRow.dataset.index : null;
    const focusEye = !!(active && active.classList && active.classList.contains('eye'));
    renderRows();
    if (focusIndex !== null) {
      const r = list.querySelector(`.cluster[data-index="${focusIndex}"]`);
      const target = r && (focusEye ? r.querySelector('.eye') : r);
      if (target) target.focus();
    }
  }

  function renderRows() {
    list.textContent = '';
    if (state.grouping === 'texture') {
      textureGroups.forEach((g, i) => list.append(row({ index: i, rgb: g.rgb, title: cap(g.name), sub: `${g.label} · roughness ${g.roughness}`,
        pct: g.percent, extra: [] }, false)));
      return;
    }
    groups.forEach(g => {
      const extra = [];
      if (g.area_mm2 !== undefined) extra.push(fmtArea(g.area_mm2));
      if (g.area_mesh_mm2 !== undefined) extra.push(`${fmtArea(g.area_mesh_mm2)} · ${g.percent_surface.toFixed(1)} % of surface`);
      const sub = [g.label, g.munsell ? `≈ ${g.munsell}` : null, isAdvanced() && g.stats ? `${g.stats.patches} patches` : null]
        .filter(Boolean).join(' · ');
      list.append(row({ index: g.index, rgb: g.rgb, title: cap(g.name), sub, pct: g.percent, extra, hidden: g.hidden,
        merged: g.members.length > 1 }, true));
    });
  }

  function row(item, editable) {
    const li = el('li', { class: 'cluster', tabindex: 0, 'data-index': item.index, role: 'button',
      'aria-pressed': String(state.selected === item.index), draggable: editable ? 'true' : null,
      title: editable ? 'Click: highlight · double-click the name or F2: rename · drag onto another color, or press M and then Enter on the other color: merge' : null });
    li.classList.toggle('active', state.selected === item.index);
    li.classList.toggle('drop-target', editable && mergeFrom === item.index);
    li.classList.toggle('hidden-cluster', !!item.hidden);
    const eye = editable ? el('button', { class: 'eye', type: 'button', 'aria-label': item.hidden ? 'Show this color' : 'Hide this color',
      title: item.hidden ? 'Show' : 'Hide' }) : el('span');
    if (editable) {
      eye.innerHTML = item.hidden ? EYE_OFF : EYE;
      eye.addEventListener('click', e => {
        e.stopPropagation();
        const ed = currentEdits();
        ed.hidden = item.hidden ? ed.hidden.filter(i => i !== item.index) : [...ed.hidden, item.index];
        saveEdits(ed);
      });
    }
    const name = el('span', { class: 'name', text: item.title });
    const body = el('span', {}, name, el('span', { class: 'sub', text: item.sub }));
    if (item.merged) {
      body.append(el('button', { class: 'btn small ghost', type: 'button', text: 'Split', title: 'Undo this merge',
        onclick: e => {
          e.stopPropagation();
          const ed = currentEdits();
          const g = byIndex.get(item.index);
          ed.merges = ed.merges.filter(([t, s]) => !(g.members.includes(t) && g.members.includes(s)));
          saveEdits(ed, 'Merge undone.');
        } }));
    }
    li.append(eye, el('span', { class: 'swatch', style: `background: rgb(${item.rgb.join(',')})` }), body,
      el('span', { class: 'pct' }, `${item.pct.toFixed(1)} %`, item.extra.length ? el('small', { text: item.extra.join(' · ') }) : null));
    li.addEventListener('click', () => select(item.index));
    li.addEventListener('keydown', e => {
      if (e.target !== li) return;  // keys in the row's own buttons and inputs
      if (editable && mergeFrom !== null && (e.key === 'Enter' || e.key === 'Escape')) {
        e.preventDefault();
        const from = mergeFrom;
        mergeFrom = null;
        if (e.key === 'Enter' && from !== item.index) merge(item.index, from);
        else renderList();
        return;
      }
      if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); select(item.index); }
      if (e.key === 'F2' && editable) { e.preventDefault(); rename(item.index, name); }
      if ((e.key === 'm' || e.key === 'M') && editable && groups.length > 1) {
        e.preventDefault();
        mergeFrom = item.index;
        renderList();
        toast(`Merging ${byIndex.get(item.index).label}: go to the color to merge it into and press Enter (Esc cancels).`, 'info', 6000);
      }
    });
    if (editable) {
      name.addEventListener('dblclick', e => { e.stopPropagation(); rename(item.index, name); });
      li.addEventListener('dragstart', e => { dragFrom = item.index; e.dataTransfer.effectAllowed = 'move'; e.dataTransfer.setData('text/plain', String(item.index)); });
      li.addEventListener('dragend', () => { dragFrom = null; $$('.cluster.drop-target').forEach(x => x.classList.remove('drop-target')); });
      li.addEventListener('dragover', e => { if (dragFrom !== null && dragFrom !== item.index) { e.preventDefault(); li.classList.add('drop-target'); } });
      li.addEventListener('dragleave', () => li.classList.remove('drop-target'));
      li.addEventListener('drop', e => {
        e.preventDefault();
        li.classList.remove('drop-target');
        const from = dragFrom ?? parseInt(e.dataTransfer.getData('text/plain'), 10);
        if (from === null || Number.isNaN(from) || from === item.index) return;
        merge(item.index, from);
      });
    }
    return li;
  }

  function merge(target, source) {
    const before = currentEdits();
    const ed = currentEdits();
    ed.merges.push([target, source]);
    const a = byIndex.get(target), b = byIndex.get(source);
    saveEdits(ed, `Merged ${b.label} into ${a.label}.`, before);
  }

  function rename(index, nameEl) {
    const g = byIndex.get(index);
    const input = el('input', { class: 'rename', type: 'text', value: cap(g.name), 'aria-label': 'Color name', maxlength: 60 });
    nameEl.replaceWith(input);
    input.focus();
    input.select();
    let done = false;
    const finish = save => {
      if (done) return;
      done = true;
      if (!save) { renderList(); return; }
      const ed = currentEdits();
      const v = input.value.trim();
      if (v && v.toLowerCase() !== (g.auto_name || '').toLowerCase()) ed.names[index] = v; else delete ed.names[index];
      saveEdits(ed);
    };
    input.addEventListener('keydown', e => { if (e.key === 'Enter') finish(true); if (e.key === 'Escape') finish(false); e.stopPropagation(); });
    input.addEventListener('blur', () => finish(true));
    input.addEventListener('click', e => e.stopPropagation());
  }

  function select(i) {
    state.selected = state.selected === i && state.mode !== 'original' ? null : i;
    if (state.mode === 'original') state.mode = 'highlight';
    showSelection();
  }

  // ---------------------------------------------------------------- views
  /** Everything after the data changed (edits, grouping). */
  function redraw() {
    renderList();
    renderTables();
    showSelection();
  }

  /** Only the selection or the view mode changed: the rows stay (a rebuilt row would lose a double-click). */
  function showSelection() {
    view.render(state.mode, state.selected);
    $$('[data-view]').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.view === state.mode)));
    $$('#cluster-list .cluster').forEach(li => {
      const on = Number(li.dataset.index) === state.selected;
      li.classList.toggle('active', on);
      li.setAttribute('aria-pressed', String(on));
    });
    drawCharts();
  }
  $$('[data-view]').forEach(b => b.addEventListener('click', () => { state.mode = b.dataset.view; showSelection(); }));
  $('#view-all').addEventListener('click', () => { state.selected = null; if (state.mode === 'original') state.mode = 'highlight'; showSelection(); });

  if (data.texture) {
    $('#grouping').hidden = false;
    $$('[data-grouping]').forEach(b => b.addEventListener('click', async () => {
      state.grouping = b.dataset.grouping;
      $$('[data-grouping]').forEach(x => x.setAttribute('aria-pressed', String(x === b)));
      if (state.grouping === 'texture') {
        textureLabels = textureLabels || await loadLabels(data.texture.labels_url);
        view.setLabels(textureLabels, textureGroups);
      } else { view.setLabels(labels, data.original_clusters); applyToView(); }
      state.selected = null;
      redraw();
    }));
  }

  const tip = $('#hover-tip');
  canvas.addEventListener('mousemove', ev => {
    const [x, y] = view.eventToPixel(ev);
    const lab = view.labelAt(x, y);
    let text = null;
    if (state.grouping === 'texture') {
      if (lab !== null && textureGroups[lab]) text = `${textureGroups[lab].display} · ${textureGroups[lab].percent.toFixed(1)} %`;
    } else if (lab !== null && byIndex.has(lab)) {
      const g = byIndex.get(lab);
      text = `${g.display} · ${g.percent.toFixed(1)} %`;
    }
    if (!text) {
      const code = view.labels.data[Math.floor(y) * view.width + Math.floor(x)];
      if (data.exclusion_codes[code]) text = `Not measured: ${data.exclusion_codes[code]}`;
    }
    if (!text) { tip.hidden = true; return; }
    tip.hidden = false;
    tip.textContent = text;
    const r = canvas.parentElement.getBoundingClientRect();
    tip.style.left = `${ev.clientX - r.left + 14}px`;
    tip.style.top = `${ev.clientY - r.top + 14}px`;
  });
  canvas.addEventListener('mouseleave', () => { tip.hidden = true; });
  canvas.addEventListener('click', ev => {
    const lab = view.labelAt(...view.eventToPixel(ev));
    if (lab !== null) { state.selected = lab; if (state.mode === 'original') state.mode = 'highlight'; showSelection(); }
  });

  // ---------------------------------------------------------------- side cards (static)
  const area = $('#area-list');
  const kv = (dt, dd) => { area.append(el('dt', { text: dt }), el('dd', { text: dd })); };
  kv('Measured pixels', fmtInt(data.total));
  if (data.object_pixels !== data.total) kv('Object pixels', fmtInt(data.object_pixels));
  for (const [why, v] of Object.entries(data.excluded)) kv(`Left out: ${why}`, `${fmtInt(v.pixels)} (${v.percent_of_object.toFixed(1)} %)`);
  const o = data.outline || {};
  kv('Outline', data.mesh ? 'the texture pixels the model uses' : { alpha: 'transparent background',
    auto: o.detection && o.detection.method === 'smart' ? 'smart selection' : 'detected automatically',
    polygons: 'drawn by hand', mask: 'from an earlier analysis', none: 'whole image' }[o.mode] || '—');
  kv(data.mesh ? 'Texture' : 'Image', `${data.image.width} × ${data.image.height} px`);
  if (Object.keys(data.excluded).length) $('#excluded-legend').hidden = false;
  if (data.scale) $('#area-unit').textContent = 'areas from your scale';
  if (data.mesh) $('#area-unit').textContent = 'areas on the 3D surface';

  // ---------------------------------------------------------------- 3D model
  function renderMesh() {
    const m = data.mesh;
    if (!m || !m.area) return;
    $('#mesh-card').hidden = false;
    const box = $('#mesh-kv');
    box.textContent = '';
    const add = (dt, dd) => box.append(el('dt', { text: dt }), el('dd', { text: dd }));
    add('Model surface', fmtArea(m.area_mm2));
    if (Math.abs(m.measured_area - m.area) > 1e-5 * m.area) add('Measured surface', fmtArea(m.measured_area_mm2));
    if (m.faces) add('Triangles', fmtInt(m.faces));
    $('#mesh-unit').value = m.unit;
    $('#mesh-note').textContent = m.weighted
      ? 'Areas and surface shares weight every texture pixel by the surface it covers on the model. The percentages in the list count texture pixels.'
      : 'This texture came from an older version of FLACA: areas are estimated from the share of texture pixels.';
    const link = $('#mesh-view');
    link.hidden = !m.viewer_url;
    if (m.viewer_url) link.href = m.viewer_url;
  }
  renderMesh();
  $('#mesh-unit').addEventListener('change', async ev => {
    try {
      useData(await api(`${analysisUrl}/mesh`, { method: 'PUT', json: { unit: ev.target.value } }));
      renderMesh();
      redraw();
    } catch (e) { toast(e.message, 'error'); }
  });

  if (data.shape) {
    $('#shape-card').hidden = false;
    const s = data.shape, sl = $('#shape-list');
    const add = (dt, dd) => sl.append(el('dt', { text: dt }), el('dd', { text: dd }));
    if (s.area_cm2 !== undefined) add('Area', `${s.area_cm2.toFixed(2)} cm²`);
    add('Area (pixels)', fmtInt(s.area_px));
    if (s.length_mm !== undefined) add('Length × width', `${s.length_mm.toFixed(1)} × ${s.width_mm.toFixed(1)} mm`);
    else add('Length × width', `${fmtInt(s.length_px)} × ${fmtInt(s.width_px)} px`);
    add('Perimeter', s.perimeter_mm !== undefined ? `${s.perimeter_mm.toFixed(1)} mm` : `${fmtInt(s.perimeter_px)} px`);
    add('Aspect ratio', s.aspect_ratio ? s.aspect_ratio.toFixed(2) : '—');
    add('Circularity', s.circularity !== null ? s.circularity.toFixed(3) : '—');
    add('Solidity', s.solidity !== null ? s.solidity.toFixed(3) : '—');
    add('Convexity', s.convexity !== null ? s.convexity.toFixed(3) : '—');
    add('Equivalent diameter', s.equivalent_diameter_mm !== undefined ? `${s.equivalent_diameter_mm.toFixed(1)} mm` : `${fmtInt(s.equivalent_diameter_px)} px`);
    add('Orientation', `${s.orientation_deg.toFixed(0)}°`);
    if (s.objects > 1) add('Objects', String(s.objects));
    $('#shape-scale').textContent = data.scale ? `Scale: ${data.scale.length} ${data.scale.unit} as drawn on the photo.` :
      'Add a scale in step 2 to get sizes in mm and cm².';
  }

  // ---------------------------------------------------------------- tables (follow the edits)
  function renderTables() {
    const rt = $('#regions-table');
    rt.textContent = '';
    rt.append(el('thead', {}, el('tr', {}, ...['Color', 'Patches', 'Specks', 'Largest patch', 'Mean patch', 'Spread', 'Pattern']
      .map((h, i) => el('th', { class: i ? 'num' : '', text: h })))));
    const tb = el('tbody');
    groups.forEach(g => {
      const s = g.stats || {};
      tb.append(el('tr', {}, el('td', { text: g.display }), el('td', { class: 'num', text: s.patches }),
        el('td', { class: 'num', text: s.specks }), el('td', { class: 'num', text: `${s.largest_patch_pct} %` }),
        el('td', { class: 'num', text: `${fmtInt(s.mean_patch_px || 0)} px` }), el('td', { class: 'num', text: s.spread }),
        el('td', { text: s.pattern })));
    });
    rt.append(tb);

    if (!data.texture) return;
    $('#texture-card').hidden = false;
    const tt = $('#texture-table');
    tt.textContent = '';
    const tg = data.texture.groups;
    tt.append(el('thead', {}, el('tr', {}, el('th', { text: 'Color' }),
      ...tg.map(g => el('th', { class: 'num', text: `${g.label} ${g.name}` })), el('th', { class: 'num', text: 'All' }))));
    const body = el('tbody');
    const cross = data.texture.cross_pixels;
    const total = Object.values(cross).flat().reduce((a, b) => a + b, 0) || 1;
    groups.forEach(g => {
      const r = cross[String(g.index)] || [];
      const rs = r.reduce((a, b) => a + b, 0) || 1;
      body.append(el('tr', {}, el('td', { text: g.display }),
        ...r.map(v => el('td', { class: 'num', text: `${(100 * v / rs).toFixed(1)} %` })),
        el('td', { class: 'num', text: `${(100 * rs / total).toFixed(1)} %` })));
    });
    const colTotals = tg.map((_, j) => Object.values(cross).reduce((a, r) => a + (r[j] || 0), 0));
    body.append(el('tr', {}, el('td', { text: 'All colors' }),
      ...colTotals.map(v => el('td', { class: 'num', text: `${(100 * v / total).toFixed(1)} %` })), el('td', { class: 'num', text: '100 %' })));
    tt.append(body);
  }

  // ---------------------------------------------------------------- charts
  const opts = { pointSize: data.params.point_size, sizeMode: data.params.size_mode };
  let shareKind = 'pie';
  function drawCharts() {
    const items = groups;
    if (shareKind === 'pie') pieChart($('#chart-share'), items, { showLabels: data.params.pie_show_labels });
    else barChart($('#chart-share'), items);
    // hulls per (merged) cluster: relabel the bins through the remap
    const bins = { ...data.bins, k: data.bins.k.map(c => data.remap[c]) };
    const hl = state.grouping === 'color' ? state.selected : null;
    const named = []; groups.forEach(g => { named[g.index] = g; });
    abChart($('#chart-ab'), bins, named, { ...opts, highlight: hl });
    achroChart($('#chart-achro'), bins, named, { ...opts, highlight: hl });
  }
  $$('[data-share]').forEach(b => b.addEventListener('click', () => {
    shareKind = b.dataset.share;
    $$('[data-share]').forEach(x => x.setAttribute('aria-pressed', String(x === b)));
    drawCharts();
  }));
  $$('[data-download]').forEach(b => b.addEventListener('click', () => {
    const svg = $(`#${b.dataset.download} svg`);
    if (svg) downloadPng(svg, `flaca_${b.dataset.download.replace('chart-', '')}.png`);
  }));
  document.addEventListener('flaca:theme', drawCharts);
  document.addEventListener('flaca:mode', renderList);

  status.textContent = `${data.preview.width} × ${data.preview.height} px view · percentages from all ${fmtInt(data.total)} measured pixels`;
  redraw();
  window.flacaResults = { view, state, get data() { return data; }, redraw, merge };
}
