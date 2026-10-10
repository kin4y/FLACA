// Color analysis results: image views, cluster list, shape, statistics and charts.
// Every view is drawn in the browser from one label map (see labelview.js).

import { api, el, fmtInt, isAdvanced } from './app.js';
import { LabelView, loadLabels, loadPhoto } from './labelview.js';
import { abChart, achroChart, barChart, downloadPng, pieChart } from './charts.js';

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

// Texture groups: light (smooth) to dark (rough)
const TEXTURE_COLORS = [[253, 231, 37], [94, 201, 98], [33, 145, 140], [59, 82, 139], [68, 1, 84], [180, 222, 44],
  [53, 183, 121], [49, 104, 142], [72, 40, 120], [144, 215, 67], [30, 155, 138], [40, 174, 128]];

function fmtArea(mm2) {
  if (mm2 >= 1e6) return `${(mm2 / 1e6).toFixed(3)} m²`;
  if (mm2 >= 100) return `${(mm2 / 100).toFixed(mm2 >= 1e4 ? 1 : 2)} cm²`;
  return `${mm2.toFixed(1)} mm²`;
}

function meshArea(v, unit) { return `${v.toPrecision(4)} ${unit}²`; }

export async function initResults({ analysisUrl }) {
  const status = $('#view-status');
  let data;
  try {
    data = await api(analysisUrl);
  } catch (e) {
    status.textContent = e.message;
    return;
  }
  const clusters = data.clusters.map(c => ({ ...c, display: c.name ? `${c.name} (${c.label})` : c.label }));
  const [photo, labels] = await Promise.all([loadPhoto(data.preview.photo_url), loadLabels(data.preview.labels_url)]);
  const canvas = $('#view-canvas');
  const view = new LabelView(canvas, photo, labels, clusters);
  const state = { mode: 'highlight', selected: clusters.length ? 0 : null, grouping: 'color' };
  let textureLabels = null;
  const textureGroups = data.texture ? data.texture.groups.map((g, i) => ({ ...g, rgb: TEXTURE_COLORS[i % TEXTURE_COLORS.length],
    display: `${g.label} ${g.name}` })) : [];

  // ---------------------------------------------------------------- cluster list
  const list = $('#cluster-list');
  function renderList() {
    list.textContent = '';
    const items = state.grouping === 'color' ? clusters : textureGroups;
    items.forEach((c, i) => {
      const pct = state.grouping === 'color' ? c.percent : c.percent;
      const extra = [];
      if (state.grouping === 'color') {
        if (c.area_mm2 !== undefined) extra.push(fmtArea(c.area_mm2));
        if (c.area_mesh !== undefined && data.mesh) extra.push(meshArea(c.area_mesh, data.mesh.unit || 'm'));
      }
      const sub = state.grouping === 'color'
        ? [c.label, c.munsell ? `≈ ${c.munsell}` : null, isAdvanced() && c.stats ? `${c.stats.patches} patches` : null].filter(Boolean).join(' · ')
        : `roughness ${c.roughness}`;
      const li = el('li', { class: 'cluster', tabindex: 0, 'data-index': i, role: 'button', 'aria-pressed': String(state.selected === i) },
        el('span'),
        el('span', { class: 'swatch', style: `background: rgb(${c.rgb.join(',')})` }),
        el('span', {}, el('span', { class: 'name', text: c.name ? c.name[0].toUpperCase() + c.name.slice(1) : c.label }),
          el('span', { class: 'sub', text: sub })),
        el('span', { class: 'pct' }, `${pct.toFixed(1)} %`, extra.length ? el('small', { text: extra.join(' · ') }) : null));
      li.classList.toggle('active', state.selected === i);
      li.addEventListener('click', () => select(i));
      li.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); select(i); } });
      list.appendChild(li);
    });
  }

  function select(i) {
    state.selected = state.selected === i && state.mode !== 'original' ? null : i;
    if (state.mode === 'original') state.mode = 'highlight';
    redraw();
  }

  function redraw() {
    view.render(state.mode, state.selected);
    $$('[data-view]').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.view === state.mode)));
    renderList();
    drawCharts();
  }

  $$('[data-view]').forEach(b => b.addEventListener('click', () => { state.mode = b.dataset.view; redraw(); }));
  $('#view-all').addEventListener('click', () => { state.selected = null; if (state.mode === 'original') state.mode = 'highlight'; redraw(); });

  if (data.texture) {
    $('#grouping').hidden = false;
    $$('[data-grouping]').forEach(b => b.addEventListener('click', async () => {
      state.grouping = b.dataset.grouping;
      $$('[data-grouping]').forEach(x => x.setAttribute('aria-pressed', String(x === b)));
      if (state.grouping === 'texture') {
        textureLabels = textureLabels || await loadLabels(data.texture.labels_url);
        view.setLabels(textureLabels, textureGroups);
      } else view.setLabels(labels, clusters);
      state.selected = null;
      redraw();
    }));
  }

  // hover read-out
  const tip = $('#hover-tip');
  canvas.addEventListener('mousemove', ev => {
    const [x, y] = view.eventToPixel(ev);
    const k = view.labelAt(x, y);
    const items = state.grouping === 'color' ? clusters : textureGroups;
    let text = null;
    if (k !== null && items[k]) text = `${items[k].display} · ${items[k].percent.toFixed(1)} %`;
    else {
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
    const k = view.labelAt(...view.eventToPixel(ev));
    if (k !== null) { state.selected = k; if (state.mode === 'original') state.mode = 'highlight'; redraw(); }
  });

  // ---------------------------------------------------------------- side cards
  const area = $('#area-list');
  const kv = (dt, dd) => { area.append(el('dt', { text: dt }), el('dd', { text: dd })); };
  kv('Measured pixels', fmtInt(data.total));
  if (data.object_pixels !== data.total) kv('Object pixels', fmtInt(data.object_pixels));
  for (const [why, v] of Object.entries(data.excluded)) kv(`Left out: ${why}`, `${fmtInt(v.pixels)} (${v.percent_of_object.toFixed(1)} %)`);
  const o = data.outline || {};
  kv('Outline', { alpha: 'transparent background', auto: o.detection && o.detection.method === 'smart' ? 'smart selection' : 'detected automatically',
    polygons: 'drawn by hand', none: 'whole image' }[o.mode] || '—');
  kv('Image', `${data.image.width} × ${data.image.height} px`);
  if (Object.keys(data.excluded).length) $('#excluded-legend').hidden = false;
  if (data.scale) $('#area-unit').textContent = 'area from your scale';

  if (data.mesh && data.mesh.area) {
    $('#mesh-card').hidden = false;
    const u = data.mesh.unit || 'm';
    $('#mesh-text').textContent = `Total surface of the model: ${meshArea(data.mesh.area, u)}` +
      (data.mesh.weighted ? ' (texture pixels weighted by the surface they cover).' : '.');
  }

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

  // region statistics (advanced)
  const rt = $('#regions-table');
  rt.append(el('thead', {}, el('tr', {}, ...['Color', 'Patches', 'Specks', 'Largest patch', 'Mean patch', 'Spread', 'Pattern']
    .map((h, i) => el('th', { class: i ? 'num' : '', text: h })))));
  const tb = el('tbody');
  clusters.forEach(c => {
    const s = c.stats || {};
    tb.append(el('tr', {}, el('td', { text: c.display }), el('td', { class: 'num', text: s.patches }),
      el('td', { class: 'num', text: s.specks }), el('td', { class: 'num', text: `${s.largest_patch_pct} %` }),
      el('td', { class: 'num', text: `${fmtInt(s.mean_patch_px)} px` }), el('td', { class: 'num', text: s.spread }),
      el('td', { text: s.pattern })));
  });
  rt.append(tb);

  // texture cross table
  if (data.texture) {
    $('#texture-card').hidden = false;
    const tt = $('#texture-table');
    const groups = data.texture.groups;
    tt.append(el('thead', {}, el('tr', {}, el('th', { text: 'Color' }),
      ...groups.map(g => el('th', { class: 'num', text: `${g.label} ${g.name}` })), el('th', { class: 'num', text: 'All' }))));
    const body = el('tbody');
    const cross = data.texture.cross_pixels;
    const total = cross.flat().reduce((a, b) => a + b, 0) || 1;
    clusters.forEach((c, i) => {
      const row = cross[i] || [];
      const rs = row.reduce((a, b) => a + b, 0) || 1;
      body.append(el('tr', {}, el('td', { text: c.display }),
        ...row.map(v => el('td', { class: 'num', text: `${(100 * v / rs).toFixed(1)} %` })),
        el('td', { class: 'num', text: `${(100 * rs / total).toFixed(1)} %` })));
    });
    const colTotals = groups.map((_, j) => cross.reduce((a, r) => a + (r[j] || 0), 0));
    body.append(el('tr', {}, el('td', { text: 'All colors' }),
      ...colTotals.map(v => el('td', { class: 'num', text: `${(100 * v / total).toFixed(1)} %` })), el('td', { class: 'num', text: '100 %' })));
    tt.append(body);
    tt.parentElement.append(el('p', { class: 'small muted', text: 'Rows: share of each color in each texture group. Last row and column: share of the measured area.' }));
  }

  // ---------------------------------------------------------------- charts
  const opts = { pointSize: data.params.point_size, sizeMode: data.params.size_mode };
  let shareKind = 'pie';
  function drawCharts() {
    const items = clusters;
    if (shareKind === 'pie') pieChart($('#chart-share'), items, { showLabels: data.params.pie_show_labels });
    else barChart($('#chart-share'), items);
    const hl = state.grouping === 'color' ? state.selected : null;
    abChart($('#chart-ab'), data.bins, clusters, { ...opts, highlight: hl });
    achroChart($('#chart-achro'), data.bins, clusters, { ...opts, highlight: hl });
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
  window.flacaResults = { view, state, data, redraw };
}
