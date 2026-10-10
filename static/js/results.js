// Color analysis results: the image views, the cluster list and the charts.
// All views are drawn in the browser from one label map (see labelview.js).

import { LabelView, loadLabels, loadPhoto } from './labelview.js';
import { abChart, achroChart, barChart, downloadPng, pieChart } from './charts.js';

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

export async function initResults({ analysisUrl }) {
  const status = $('#view-status');
  const say = msg => { if (status) status.textContent = msg; };
  say('Loading…');
  let data;
  try {
    const res = await fetch(analysisUrl);
    data = await res.json();
    if (!res.ok) throw new Error(data.message || 'The analysis could not be loaded.');
  } catch (e) {
    say(e.message);
    return;
  }
  const clusters = data.clusters.map(c => ({ ...c, display: c.label }));
  const [photo, labels] = await Promise.all([loadPhoto(data.preview.photo_url), loadLabels(data.preview.labels_url)]);
  const canvas = $('#view-canvas');
  const view = new LabelView(canvas, photo, labels, clusters);
  const state = { mode: 'highlight', selected: clusters.length ? 0 : null };

  function redraw() {
    view.render(state.mode, state.selected);
    $$('.bucket-btn').forEach(b => b.classList.toggle('active', +b.dataset.index === state.selected));
    $$('[data-view]').forEach(b => b.classList.toggle('active', b.dataset.view === state.mode));
    drawCharts();
  }

  $$('.bucket-btn').forEach(b => b.addEventListener('click', () => {
    const k = +b.dataset.index;
    state.selected = state.selected === k && state.mode !== 'highlight' ? null : k;
    if (state.mode === 'original') state.mode = 'highlight';
    redraw();
  }));
  $$('[data-view]').forEach(b => b.addEventListener('click', () => {
    state.mode = b.dataset.view;
    if (state.mode === 'outline' || state.mode === 'map') state.selected = state.selected ?? null;
    redraw();
  }));
  const allBtn = $('#view-all');
  if (allBtn) allBtn.addEventListener('click', () => { state.selected = null; redraw(); });

  // Hover: which cluster is under the cursor
  const tip = $('#hover-tip');
  canvas.addEventListener('mousemove', ev => {
    const [x, y] = view.eventToPixel(ev);
    const k = view.labelAt(x, y);
    if (!tip) return;
    if (k === null || !clusters[k]) { tip.hidden = true; return; }
    const c = clusters[k];
    tip.hidden = false;
    tip.textContent = `${c.display} · ${c.percent.toFixed(1)} %`;
    const r = canvas.getBoundingClientRect();
    tip.style.left = `${ev.clientX - r.left + 14}px`;
    tip.style.top = `${ev.clientY - r.top + 14}px`;
  });
  canvas.addEventListener('mouseleave', () => { if (tip) tip.hidden = true; });
  canvas.addEventListener('click', ev => {
    const k = view.labelAt(...view.eventToPixel(ev));
    if (k !== null) { state.selected = k; if (state.mode === 'original') state.mode = 'highlight'; redraw(); }
  });

  // Charts
  const opts = { pointSize: data.params.point_size, sizeMode: data.params.size_mode };
  let shareKind = 'pie';
  function drawCharts() {
    const share = $('#chart-share');
    if (share) {
      if (shareKind === 'pie') pieChart(share, clusters, { showLabels: data.params.pie_show_labels });
      else barChart(share, clusters);
    }
    const ab = $('#chart-ab'), ach = $('#chart-achro');
    if (ab) abChart(ab, data.bins, clusters, { ...opts, highlight: state.selected });
    if (ach) achroChart(ach, data.bins, clusters, { ...opts, highlight: state.selected });
  }
  $$('[data-share]').forEach(b => b.addEventListener('click', () => { shareKind = b.dataset.share; drawCharts(); }));
  $$('[data-download]').forEach(b => b.addEventListener('click', () => {
    const svg = $(`#${b.dataset.download} svg`);
    if (svg) downloadPng(svg, `${b.dataset.download}.png`);
  }));
  matchMedia('(prefers-color-scheme: dark)').addEventListener('change', drawCharts);

  say(`${data.preview.width} × ${data.preview.height} px preview · statistics from all ${data.total.toLocaleString()} analyzed pixels`);
  redraw();
  window.flacaResults = { view, state, data, redraw }; // handy for debugging and tests
}
