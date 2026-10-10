// The colors of a 3D model's analysis, shown on the model (three.js 0.126, vendored).
//
// The textures are drawn in the browser from the analysis' label map (labelview.js),
// like the views of the results page, so switching colors needs no server call.

import { api, capitalize as cap, el, fmtArea, fmtInt } from './app.js';
import { LabelView, loadLabels, loadPhoto } from './labelview.js';

const $ = sel => document.querySelector(sel);
const $$ = sel => [...document.querySelectorAll(sel)];
const NOT_USED = 255;

/** Gives texels the model does not use the color of a used neighbor, a few texels deep,
 *  so the GPU's texture filtering does not pull dark seams into the model. */
function padIslands(img, labels, passes = 4) {
  const w = img.width, h = img.height, d = img.data, lab = labels.data;
  let filled = new Uint8Array(w * h);
  for (let i = 0; i < w * h; i++) filled[i] = lab[i] !== NOT_USED ? 1 : 0;
  for (let p = 0; p < passes; p++) {
    const next = filled.slice();
    let changed = false;
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const i = y * w + x;
        if (filled[i]) continue;
        const n = x > 0 && filled[i - 1] ? i - 1 : x < w - 1 && filled[i + 1] ? i + 1
          : y > 0 && filled[i - w] ? i - w : y < h - 1 && filled[i + w] ? i + w : -1;
        if (n < 0) continue;
        d[i * 4] = d[n * 4]; d[i * 4 + 1] = d[n * 4 + 1]; d[i * 4 + 2] = d[n * 4 + 2]; d[i * 4 + 3] = 255;
        next[i] = 1;
        changed = true;
      }
    }
    filled = next;
    if (!changed) break;
  }
}

function webglMessage(box, text) {
  box.textContent = '';
  box.append(el('div', { class: 'message' }, el('p', { class: 'muted', text })));
}

export async function initMeshView({ analysisUrl }) {
  const status = $('#viewer-status');
  const box = $('#viewer');
  let data;
  try {
    data = await api(analysisUrl);
  } catch (e) {
    status.textContent = e.message;
    return;
  }
  const m = data.mesh;
  const [photo, labels] = await Promise.all([loadPhoto(data.preview.photo_url), loadLabels(data.preview.labels_url)]);

  // ---------------------------------------------------------------- the texture (a canvas)
  const texCanvas = document.createElement('canvas');
  const view = new LabelView(texCanvas, photo, labels, data.original_clusters);
  const groups = data.clusters.map(g => ({ ...g, title: cap(g.name) || g.label }));
  const pal = new Array(data.original_clusters.length).fill(null).map(() => ({ rgb: [255, 0, 255] }));
  groups.forEach(g => { pal[g.index] = { rgb: g.rgb }; });
  view.setPalette(pal);
  view.setRemap(Object.fromEntries(data.remap.map((r, i) => [i, r])));
  view.hidden = new Set(data.edits.hidden);
  const state = { mode: 'map', selected: null };
  let texture = null;

  function paint() {
    view.render(state.mode, state.selected);
    padIslands(view.out, view.labels);
    view.ctx.putImageData(view.out, 0, 0);
    if (texture) texture.needsUpdate = true;
    $$('[data-view]').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.view === state.mode)));
    $$('#legend .cluster').forEach(li => {
      const on = Number(li.dataset.index) === state.selected;
      li.classList.toggle('active', on);
      li.setAttribute('aria-pressed', String(on));
    });
  }

  // ---------------------------------------------------------------- legend and model facts
  const legend = $('#legend');
  groups.forEach(g => {
    const li = el('li', { class: 'cluster', tabindex: 0, role: 'button', 'data-index': g.index, 'aria-pressed': 'false',
      title: 'Highlight this color on the model' },
      el('span'),
      el('span', { class: 'swatch', style: `background: ${g.hex}` }),
      el('span', {}, el('span', { class: 'name', text: g.title }),
        el('span', { class: 'sub', text: [g.label, g.munsell ? `≈ ${g.munsell}` : null].filter(Boolean).join(' · ') })),
      el('span', { class: 'pct' }, fmtArea(g.area_mesh_mm2),
        el('small', { text: `${g.percent_surface.toFixed(1)} % of surface` })));
    const pick = () => {
      state.selected = state.selected === g.index ? null : g.index;
      if (state.selected !== null) state.mode = 'highlight';
      paint();
    };
    li.addEventListener('click', pick);
    li.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); pick(); } });
    legend.append(li);
  });
  $('#show-all').addEventListener('click', () => { state.selected = null; if (state.mode === 'highlight') state.mode = 'map'; paint(); });
  $$('[data-view]').forEach(b => b.addEventListener('click', () => { state.mode = b.dataset.view; paint(); }));

  const kv = $('#model-kv');
  const add = (dt, dd) => kv.append(el('dt', { text: dt }), el('dd', { text: dd }));
  if (m.model_name) add('File', m.model_name);
  add('Surface', fmtArea(m.area_mm2));
  if (Math.abs(m.measured_area - m.area) > 1e-5 * m.area) add('Measured', fmtArea(m.measured_area_mm2));
  if (m.faces) add('Triangles', fmtInt(m.faces));
  add('Model unit', { m: '1 meter', cm: '1 centimeter', mm: '1 millimeter' }[m.unit] || m.unit);
  $('#model-note').textContent = m.weighted
    ? 'Every texture pixel counts with the surface it covers on the model.'
    : 'Areas are estimated from the share of texture pixels (texture from an older FLACA version).';
  paint();

  // ---------------------------------------------------------------- three.js
  if (!window.THREE || !THREE.OBJLoader || !THREE.OrbitControls) {
    webglMessage(box, 'The 3D viewer could not be loaded.');
    status.textContent = '';
    return;
  }
  let renderer;
  try {
    renderer = new THREE.WebGLRenderer({ antialias: true });
  } catch (e) {
    webglMessage(box, 'This browser cannot show 3D graphics (WebGL is switched off or not supported). The areas on the right are still valid.');
    status.textContent = '';
    window.flacaMesh = { state, view, data, paint, webgl: false };
    return;
  }
  renderer.setPixelRatio(Math.min(2, window.devicePixelRatio || 1));
  renderer.outputEncoding = THREE.sRGBEncoding;
  renderer.domElement.setAttribute('tabindex', '0');
  renderer.domElement.setAttribute('aria-label', '3D model: drag to turn, scroll to zoom');
  box.append(renderer.domElement);

  texture = new THREE.CanvasTexture(texCanvas);
  texture.encoding = THREE.sRGBEncoding;
  texture.anisotropy = renderer.capabilities.getMaxAnisotropy();

  const scene = new THREE.Scene();
  const background = () => {
    const c = getComputedStyle(document.documentElement).getPropertyValue('--surface-2').trim();
    scene.background = new THREE.Color(c || '#e3e7ec');
  };
  background();
  document.addEventListener('flaca:theme', background);
  const camera = new THREE.PerspectiveCamera(40, 1, 0.01, 1000);
  const controls = new THREE.OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  scene.add(new THREE.AmbientLight(0xffffff, 0.75));
  [[1, 1, 1, 0.45], [-1, 0.2, 1, 0.3], [0, -0.5, -1, 0.25]].forEach(([x, y, z, i]) => {
    const l = new THREE.DirectionalLight(0xffffff, i);
    l.position.set(x, y, z);
    scene.add(l);
  });
  const shaded = new THREE.MeshLambertMaterial({ map: texture, side: THREE.DoubleSide });
  const flat = new THREE.MeshBasicMaterial({ map: texture, side: THREE.DoubleSide });
  const meshes = [];
  let home = null;

  function resize() {
    const w = box.clientWidth, h = box.clientHeight;
    renderer.setSize(w, h, false);
    camera.aspect = w / Math.max(1, h);
    camera.updateProjectionMatrix();
  }
  new ResizeObserver(resize).observe(box);
  resize();

  function frame(object) {
    const sphere = new THREE.Box3().setFromObject(object).getBoundingSphere(new THREE.Sphere());
    const r = sphere.radius || 1;
    object.position.sub(sphere.center);
    camera.near = r / 100;
    camera.far = r * 100;
    const dist = r / Math.sin((camera.fov * Math.PI) / 360) * 1.1;
    home = { pos: new THREE.Vector3(0, 0, dist), target: new THREE.Vector3(0, 0, 0) };
    resetView();
  }
  function resetView() {
    if (!home) return;
    camera.position.copy(home.pos);
    controls.target.copy(home.target);
    camera.updateProjectionMatrix();
    controls.update();
  }
  $('#reset-view').addEventListener('click', resetView);
  $('#flat').addEventListener('change', ev => meshes.forEach(mm => { mm.material = ev.target.checked ? flat : shaded; }));

  new THREE.OBJLoader().load(m.model_url, object => {
    object.traverse(child => {
      if (!child.isMesh) return;
      if (!child.geometry.attributes.normal) child.geometry.computeVertexNormals();
      child.material = shaded;
      meshes.push(child);
    });
    scene.add(object);
    frame(object);
    status.textContent = `${fmtArea(m.area_mm2)} of surface · ${groups.length} colors`;
  }, xhr => {
    if (xhr.lengthComputable) status.textContent = `Loading the model… ${Math.round(100 * xhr.loaded / xhr.total)} %`;
  }, () => {
    webglMessage(box, 'The model could not be loaded. The results may have expired; please run the analysis again.');
    status.textContent = '';
  });

  renderer.setAnimationLoop(() => {
    controls.update();
    renderer.render(scene, camera);
  });
  window.flacaMesh = { state, view, data, paint, webgl: true, scene, meshes };
}
