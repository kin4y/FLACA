import base64
import binascii

import cv2
import numpy as np
from fastapi import APIRouter, File, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, Response
from pydantic import BaseModel

import time

from flaca.annotate import (AdjustCache, clean_adjustments, composite, hex_to_rgb, render_views, sample_color,
                            working_copy)
from flaca.color import analyze_histogram, color_histogram, rgb_hex
from flaca.io import ImageLoadError, encode_jpeg, encode_png, open_image
from flaca.params import ColorParams, ParamError
from flaca.report import annotator_pdf
from flaca.sessions import SessionExpired
from flaca.shape import detect_object
from hosting import SESSIONS, cpu_slot

router = APIRouter(prefix="/annotator")

# --- HTML TEMPLATE ---
HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>FLACA Web Workspace</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
    <style>
        body { background: #121212; color: #e0e0e0; font-family: system-ui, sans-serif; overflow: hidden; height: 100vh; display: flex; flex-direction: column; }
        #top-nav { background: #1e1e1e; padding: 10px 20px; border-bottom: 1px solid #333; flex-shrink: 0; z-index: 100; }
        #main-container { display: flex; flex: 1; overflow: hidden; }
        #sidebar { width: 420px; background: #1e1e1e; border-right: 1px solid #333; padding: 20px; overflow-y: auto; flex-shrink: 0; }
        #workspace { flex: 1; position: relative; background: #000; overflow: hidden; display: flex; align-items: center; justify-content: center; }
        
        canvas { cursor: none; image-rendering: pixelated; outline: none; }
        
        .slider-group { margin-bottom: 15px; }
        .slider-group label { display: block; font-size: 0.8rem; margin-bottom: 3px; color: #888; text-transform: uppercase; }
        .slider-group span { color: #3498db; font-weight: bold; float: right; font-family: monospace; }
        input[type="range"] { width: 100%; height: 6px; background: #333; border-radius: 5px; outline: none; }
        
        #preview-pane { position: absolute; bottom: 20px; right: 20px; display: flex; flex-direction: column; gap: 15px; pointer-events: auto; }
        .mini-preview { width: 350px; background: rgba(25,25,25,0.95); border: 1px solid #444; border-radius: 8px; padding: 12px; box-shadow: 0 10px 30px rgba(0,0,0,0.8); }
        .mini-preview canvas { width: 100%; height: auto; border-radius: 4px; border: 1px solid #333; cursor: pointer; }
        .mini-preview h6 { font-size: 0.7rem; margin: 0 0 10px 0; color: #aaa; display: flex; justify-content: space-between; align-items: center; }
        
        .adj-panel { background: #1a1a1a; padding: 15px; border-radius: 8px; border: 1px solid #333; margin-bottom: 20px; }
        .adj-panel h6 { color: #3498db; font-size: 0.75rem; text-transform: uppercase; margin-bottom: 15px; border-bottom: 1px solid #333; padding-bottom: 5px; }
        
        .layer-item { background: #262626; border-radius: 8px; margin-bottom: 12px; border: 1px solid #333; overflow: hidden; }
        .layer-header { padding: 10px 15px; cursor: pointer; display: flex; justify-content: space-between; align-items: center; background: #2d2d2d; }
        .layer-header:hover { background: #353535; }
        .sub-list { padding: 10px 15px; background: #1e1e1e; border-top: 1px solid #333; }
        .sub-item { display: flex; align-items: center; gap: 10px; margin-bottom: 8px; font-size: 0.8rem; }
        .sub-name-input { background: none; border: none; border-bottom: 1px solid #444; color: #fff; width: 150px; }
        
        .swatch { width: 34px; height: 34px; border-radius: 6px; border: 1px solid #555; cursor: pointer; transition: transform 0.1s; }
        .swatch:hover { transform: scale(1.1); border-color: #fff; }
        
        .btn-xs { padding: 2px 5px; font-size: 0.65rem; }
    </style>
</head>
<body>
    <div id="top-nav" class="d-flex justify-content-between align-items-center">
        <h5 class="m-0" style="color: #3498db; font-weight: 800;">🏺 FLACA <span style="color: #fff; font-weight: 300;">Engine</span></h5>
        <div class="d-flex align-items-center gap-2">
            <a href="/" class="btn btn-sm btn-outline-secondary px-3 me-2">HOME</a>
            <span id="busy-spinner" class="spinner-border spinner-border-sm text-info d-none" role="status" aria-label="Working"></span>
            <span id="status-msg" class="text-secondary me-3" style="font-size: 0.8rem;" aria-live="polite">Ready</span>
            <input type="file" id="file-input" class="d-none" accept="image/*">
            <input type="file" id="project-input" class="d-none" accept=".json">
            <button class="btn btn-sm btn-outline-light px-3" onclick="document.getElementById('file-input').click()">UPLOAD</button>
            <button class="btn btn-sm btn-outline-info ms-2 px-3" onclick="exportProject()">SAVE PROJECT</button>
            <button class="btn btn-sm btn-outline-warning ms-2 px-3" onclick="document.getElementById('project-input').click()">LOAD PROJECT</button>
            <button class="btn btn-sm btn-primary ms-2 px-3" onclick="previewReport()">GENERATE REPORT</button>
        </div>
    </div>

    <div id="main-container">
        <div id="sidebar">
            <!-- IMAGE ADJUSTMENTS SUBMENU -->
            <div class="adj-panel">
                <h6>✨ Global Image Adjustments <button class="btn btn-xs btn-outline-danger float-end" onclick="resetAdjustments()">RESET</button></h6>
                <div class="slider-group">
                    <label>Brightness <span id="v_bri">1.0</span></label>
                    <input type="range" class="adj-slider" id="s_bri" min="0" max="3" step="0.1" value="1.0">
                </div>
                <div class="slider-group">
                    <label>Contrast <span id="v_con">1.0</span></label>
                    <input type="range" class="adj-slider" id="s_con" min="0" max="3" step="0.1" value="1.0">
                </div>
                <div class="slider-group">
                    <label>Saturation <span id="v_sat">1.0</span></label>
                    <input type="range" class="adj-slider" id="s_sat" min="0" max="3" step="0.1" value="1.0">
                </div>
                <div class="slider-group">
                    <label>Hue Shift <span id="v_hue">0</span></label>
                    <input type="range" class="adj-slider" id="s_hue" min="-180" max="180" step="1" value="0">
                </div>
                <div class="slider-group">
                    <label>Gamma <span id="v_gam">1.0</span></label>
                    <input type="range" class="adj-slider" id="s_gam" min="0.1" max="3" step="0.1" value="1.0">
                </div>
                <div class="slider-group">
                    <label>Sharpness <span id="v_sha">1.0</span></label>
                    <input type="range" class="adj-slider" id="s_sha" min="0" max="5" step="0.1" value="1.0">
                </div>
                <div class="slider-group">
                    <label>Blur <span id="v_blu">0</span></label>
                    <input type="range" class="adj-slider" id="s_blu" min="0" max="10" step="1" value="0">
                </div>
                <div class="slider-group">
                    <label>Temperature <span id="v_tem">0</span></label>
                    <input type="range" class="adj-slider" id="s_tem" min="-100" max="100" step="1" value="0">
                </div>
                <div class="slider-group">
                    <label>Tint (G-M) <span id="v_tin">0</span></label>
                    <input type="range" class="adj-slider" id="s_tin" min="-100" max="100" step="1" value="0">
                </div>
                <div class="slider-group">
                    <label>Denoise <span id="v_den">0</span></label>
                    <input type="range" class="adj-slider" id="s_den" min="0" max="20" step="1" value="0">
                </div>
            </div>

            <div class="slider-group">
                <label>Target Color</label>
                <div class="d-flex gap-3 align-items-center bg-dark p-2 rounded border border-secondary">
                    <input type="color" id="color-picker" class="form-control form-control-color p-0 border-0" value="#3498db" style="width: 50px; height: 30px; background: none;">
                    <span id="hex-label" style="float:none; font-family: monospace;">#3498db</span>
                </div>
            </div>

            <div class="form-check form-switch mb-3 p-0" style="padding-left: 2.5em !important;">
                <input class="form-check-input" type="checkbox" id="pipette-toggle">
                <label class="form-check-label text-info fw-bold">🧪 PIPETTE MODE</label>
            </div>

            <div class="slider-group">
                <label>Pipette Brush Size <span id="brush-val">15</span></label>
                <input type="range" id="brush-slider" min="1" max="100" value="15">
            </div>

            <hr style="border-color: #444;">

            <div class="slider-group">
                <label>Selection Threshold <span id="thr-val">10</span></label>
                <input type="range" id="thr-slider" min="0" max="25" value="10">
            </div>

            <div class="adj-panel">
                <h6>⚖️ Similarity Weights</h6>
                <div class="slider-group"><label>L* <span id="wl-val">1.0</span></label><input type="range" id="wl-slider" min="0" max="5" step="0.1" value="1.0"></div>
                <div class="slider-group"><label>a* <span id="wa-val">1.0</span></label><input type="range" id="wa-slider" min="0" max="5" step="0.1" value="1.0"></div>
                <div class="slider-group"><label>b* <span id="wb-val">1.0</span></label><input type="range" id="wb-slider" min="0" max="5" step="0.1" value="1.0"></div>
            </div>

            <div class="form-check form-switch mb-3 p-0" style="padding-left: 2.5em !important;">
                <input class="form-check-input" type="checkbox" id="light-toggle">
                <label class="form-check-label fw-bold text-warning">💡 LIGHT ON (HIDE MASK)</label>
            </div>

            <div class="mb-3">
                <label class="form-label text-secondary fw-bold" style="font-size: 0.75rem;">ANNOTATION CATEGORY</label>
                <input type="text" id="layer-name" class="form-control form-control-sm bg-dark text-white border-secondary" placeholder="e.g. Moss">
                <button class="btn btn-outline-primary btn-sm w-100 mt-2" onclick="saveLayer()">SAVE & MERGE</button>
            </div>

            <div id="layer-list"></div>
            
            <hr style="border-color: #444;">
            <div class="adj-panel">
                <h6>🧬 FLACA Clustering</h6>
                <div class="slider-group"><label>K Clusters <span id="k-val-disp">5</span></label><input type="range" id="k-val" min="2" max="20" value="5" oninput="document.getElementById('k-val-disp').innerText=this.value"></div>
                <div class="slider-group"><label>L* Threshold <span id="l-val">10</span></label><input type="range" id="l-thresh" min="0" max="50" value="10" oninput="document.getElementById('l-val').innerText=this.value"></div>
                <div class="slider-group"><label>Chroma Threshold <span id="c-val">6</span></label><input type="range" id="c-thresh" min="0" max="25" value="6" oninput="document.getElementById('c-val').innerText=this.value"></div>
                <div class="slider-group"><label>ab_step <span id="ab-val">1.0</span></label><input type="range" id="ab-step" min="0.1" max="10" step="0.1" value="1.0" oninput="document.getElementById('ab-val').innerText=this.value"></div>
                <button class="btn btn-outline-info btn-sm w-100 mb-2" onclick="runClustering()">RUN ANALYSIS</button>
                <div id="cluster-results" class="d-flex flex-wrap gap-2"></div>
            </div>
        </div>

        <div id="workspace">
            <canvas id="main-canvas"></canvas>
            <div id="preview-pane">
                <div class="mini-preview"><h6>HEATMAP <button class="btn btn-xs btn-outline-info" onclick="toggleFullscreen('heat-canvas')">⛶</button></h6><canvas id="heat-canvas"></canvas></div>
                <div class="mini-preview"><h6>ISOLATION <button class="btn btn-xs btn-outline-info" onclick="toggleFullscreen('mask-canvas')">⛶</button></h6><canvas id="mask-canvas"></canvas></div>
            </div>
        </div>
    </div>

    <!-- Modals -->
    <div class="modal fade" id="previewModal" tabindex="-1"><div class="modal-dialog modal-xl"><div class="modal-content bg-dark text-white border-secondary"><div class="modal-header border-secondary bg-black"><h5 class="modal-title">📄 Analysis Preview</h5><button type="button" class="btn-close btn-close-white" data-bs-dismiss="modal"></button></div><div id="report-preview-body" class="modal-body bg-black" style="max-height: 75vh; overflow-y: auto; padding: 40px;"></div><div class="modal-footer border-secondary bg-black"><button type="button" class="btn btn-secondary" data-bs-dismiss="modal">Cancel</button><button type="button" class="btn btn-success" onclick="downloadPDF()">Export PDF</button></div></div></div></div>
    <div class="modal fade" id="fsModal" tabindex="-1"><div class="modal-dialog modal-fullscreen"><div class="modal-content bg-black"><div class="modal-header border-0 bg-dark"><button type="button" class="btn-close btn-close-white" data-bs-dismiss="modal"></button></div><div class="modal-body d-flex align-items-center justify-content-center p-0"><canvas id="fs-canvas" style="max-width: 95%; max-height: 95%; object-fit: contain;"></canvas></div></div></div></div>

    <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/js/bootstrap.bundle.min.js"></script>
    <script>
        let originalImg = new Image(), sid = null;
        let zoom = 1.0, panX = 0, panY = 0, mouseX = 0, mouseY = 0, isDragging = false, lastMouseX = 0, lastMouseY = 0;
        const mainCanvas = document.getElementById('main-canvas'), ctx = mainCanvas.getContext('2d');
        const heatCanvas = document.getElementById('heat-canvas'), maskCanvas = document.getElementById('mask-canvas');

        function resizeCanvas() { mainCanvas.width = mainCanvas.parentElement.clientWidth; mainCanvas.height = mainCanvas.parentElement.clientHeight; }
        window.addEventListener('resize', resizeCanvas); resizeCanvas();
        function loop() { draw(); requestAnimationFrame(loop); } requestAnimationFrame(loop);

        // Every server call goes through api(): it reports expired sessions and errors instead of failing silently
        async function api(path, payload, isForm) {
            const opts = isForm ? { method: 'POST', body: payload } : (payload === undefined ? {} : { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload) });
            const res = await fetch(path, opts);
            let data = null; try { data = await res.json(); } catch (e) {}
            if (!res.ok || (data && data.error)) {
                const msg = (data && data.message) || 'Something went wrong. Please try again.';
                setStatus(msg); if (data && data.error === 'session_expired') { sid = null; alert(msg); }
                throw new Error(msg);
            }
            return data;
        }
        function showImage(b64) {
            originalImg = new Image(); originalImg.src = 'data:image/jpeg;base64,' + b64;
            originalImg.onload = () => { zoom = Math.min(mainCanvas.width/originalImg.width, mainCanvas.height/originalImg.height)*0.9; panX = mainCanvas.width/2; panY = mainCanvas.height/2; updateMask(); setStatus("Ready"); };
        }
        document.getElementById('file-input').onchange = async (e) => {
            const formData = new FormData(); formData.append('file', e.target.files[0]); setStatus("Uploading...");
            const data = await api('/annotator/upload', formData, true); sid = data.sid; showImage(data.image);
            document.getElementById('layer-list').innerHTML = ''; document.getElementById('cluster-results').innerHTML = '';
        };
        document.getElementById('project-input').onchange = async (e) => {
            const f = e.target.files[0]; if (!f) return; setStatus("Loading project...");
            let proj; try { proj = JSON.parse(await f.text()); } catch (err) { setStatus("This file is not a FLACA project."); return; }
            const data = await api('/annotator/import_project', proj); sid = data.sid; showImage(data.image);
            renderLayers(data.layers); renderClusters(data.clusters || []); e.target.value = '';
        };

        mainCanvas.onwheel = (e) => {
            if (!sid) return; e.preventDefault(); const rect = mainCanvas.getBoundingClientRect(); const mx = e.clientX-rect.left, my = e.clientY-rect.top;
            const delta = e.deltaY < 0 ? 1.15 : 0.85; const newZoom = Math.min(100, Math.max(0.1, zoom * delta));
            panX = mx - (mx - panX) * (newZoom / zoom); panY = my - (my - panY) * (newZoom / zoom); zoom = newZoom;
        };
        mainCanvas.onmousedown = (e) => { if (document.getElementById('pipette-toggle').checked) sampleColor(e); else { isDragging = true; lastMouseX = e.clientX; lastMouseY = e.clientY; } };
        window.onmousemove = (e) => { const rect = mainCanvas.getBoundingClientRect(); mouseX = e.clientX-rect.left; mouseY = e.clientY-rect.top; if (isDragging) { panX += (e.clientX-lastMouseX); panY += (e.clientY-lastMouseY); lastMouseX = e.clientX; lastMouseY = e.clientY; } };
        window.onmouseup = () => isDragging = false;

        function draw() {
            ctx.fillStyle = '#000'; ctx.fillRect(0, 0, mainCanvas.width, mainCanvas.height);
            if (!originalImg.src) return;
            const w = originalImg.width * zoom, h = originalImg.height * zoom;
            ctx.drawImage(originalImg, panX - w/2, panY - h/2, w, h);
            if (mouseX >= 0 && mouseX <= mainCanvas.width && mouseY >= 0 && mouseY <= mainCanvas.height) {
                const bSize = parseInt(document.getElementById('brush-slider').value); const cursorR = (bSize * zoom) / 2;
                ctx.save(); ctx.beginPath(); ctx.arc(mouseX, mouseY, cursorR, 0, Math.PI * 2); ctx.strokeStyle = 'white'; ctx.lineWidth = 2; ctx.stroke();
                ctx.beginPath(); ctx.arc(mouseX, mouseY, Math.max(0, cursorR - 1.5), 0, Math.PI * 2); ctx.strokeStyle = 'black'; ctx.lineWidth = 1; ctx.stroke();
                ctx.fillStyle = 'rgba(255,255,255,0.8)'; ctx.fillRect(mouseX-6, mouseY, 12, 1); ctx.fillRect(mouseX, mouseY-6, 1, 12); ctx.restore();
            }
        }

        // At most one /process request in flight: while one runs, later slider moves are
        // collected and only the latest state is sent when it returns.
        let busy = false, again = false, lastDen = 0;
        async function updateMask() {
            if (!sid) return;
            if (busy) { again = true; return; }
            busy = true;
            const adjs = {}; document.querySelectorAll('.adj-slider').forEach(s => adjs[s.id.split('_')[1]] = parseFloat(s.value));
            const params = {
                sid, hex: document.getElementById('color-picker').value,
                thr: document.getElementById('thr-slider').value, light: document.getElementById('light-toggle').checked,
                wl: document.getElementById('wl-slider').value, wa: document.getElementById('wa-slider').value, wb: document.getElementById('wb-slider').value,
                adjs: adjs
            };
            const spin = document.getElementById('busy-spinner');
            const t = setTimeout(() => { spin.classList.remove('d-none'); setStatus(adjs.den !== lastDen ? 'Denoising… this can take a few seconds' : 'Working…'); }, 150);
            try {
                const data = await api('/annotator/process', params);
                lastDen = adjs.den;
                const visImg = new Image(); visImg.src = 'data:image/jpeg;base64,' + data.vis; visImg.onload = () => { originalImg = visImg; };
                updateMini(heatCanvas, data.heat); updateMini(maskCanvas, data.mask);
                setStatus('Ready');
            } catch (e) { /* api() already shows the message */ }
            finally {
                clearTimeout(t); spin.classList.add('d-none'); busy = false;
                if (again) { again = false; updateMask(); }
            }
        }

        function updateMini(canvas, b64) { const img = new Image(); img.src = 'data:image/jpeg;base64,' + b64; img.onload = () => { canvas.width = img.width; canvas.height = img.height; canvas.getContext('2d').drawImage(img, 0, 0); }; }

        async function sampleColor(e) {
            const w = originalImg.width * zoom, h = originalImg.height * zoom; const ix = (mouseX - (panX - w/2)) / zoom, iy = (mouseY - (panY - h/2)) / zoom;
            const data = await api('/annotator/sample', { sid, x: Math.round(ix), y: Math.round(iy), brush: document.getElementById('brush-slider').value }); document.getElementById('color-picker').value = data.hex; document.getElementById('hex-label').innerText = data.hex; updateMask();
        }

        async function saveLayer() {
            const name = document.getElementById('layer-name').value; if (!name) return alert("Enter name");
            const data = await api('/annotator/save', { sid, name }); renderLayers(data.layers);
        }

        function esc(s) { return String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c])); }
        function el(tag, cls, text) { const e = document.createElement(tag); if (cls) e.className = cls; if (text !== undefined) e.textContent = text; return e; }
        function renderLayers(layers) {
            const list = document.getElementById('layer-list'); list.innerHTML = '<h6 class="text-secondary mt-3">SAVED CATEGORIES</h6>';
            for (const [name, data] of Object.entries(layers)) {
                const item = el('div', 'layer-item');
                const head = el('div', 'layer-header'); head.append(el('span', '', name), el('span', 'badge bg-primary', (data.object_pct !== null && data.object_pct !== undefined ? data.object_pct.toFixed(2) + '% of object · ' : '') + data.total_pct.toFixed(2) + '% of image'));
                const subs = el('div', 'sub-list d-none'); head.onclick = () => subs.classList.toggle('d-none');
                data.subs.forEach((s, i) => {
                    const row = el('div', 'sub-item');
                    const cb = el('input'); cb.type = 'checkbox'; cb.checked = s.active; cb.onchange = () => toggleSub(name, i);
                    const sw = el('div'); sw.style.cssText = `background:${s.hex}; width:12px; height:12px;`;
                    const inp = el('input', 'sub-name-input'); inp.value = s.label || s.hex; inp.onchange = () => renameSub(name, i, inp.value);
                    row.append(cb, sw, inp, el('span', 'ms-auto', (s.pct_object !== null && s.pct_object !== undefined ? s.pct_object.toFixed(2) + '% obj · ' : '') + s.pct.toFixed(2) + '%')); subs.append(row);
                });
                const img = el('img', 'mt-2 w-100 rounded'); img.src = 'data:image/png;base64,' + data.mask; subs.append(img);
                item.append(head, subs); list.appendChild(item);
            }
        }

        async function toggleSub(category, index) { const data = await api('/annotator/toggle_sublayer', { sid, category, index }); renderLayers(data.layers); updateMask(); }
        async function renameSub(category, index, newName) { await api('/annotator/rename_sublayer', { sid, category, index, name: newName }); }
        async function runClustering() {
            const data = await api('/annotator/cluster', { sid, k: document.getElementById('k-val').value, l: document.getElementById('l-thresh').value, c: document.getElementById('c-thresh').value, ab: document.getElementById('ab-step').value }); renderClusters(data.clusters);
        }
        function renderClusters(clusters) {
            const resDiv = document.getElementById('cluster-results'); resDiv.innerHTML = '';
            clusters.forEach(c => { const btn = document.createElement('div'); btn.className = 'swatch'; btn.style.backgroundColor = c.hex; btn.onclick = () => { document.getElementById('color-picker').value = c.hex; updateMask(); }; resDiv.appendChild(btn); });
        }

        async function previewReport() {
            const data = await api('/annotator/report_data?sid=' + sid);
            const body = document.getElementById('report-preview-body');
            body.innerHTML = `<div class="row mb-5"><div class="col-md-6 text-center"><h6>Original</h6><img src="data:image/jpeg;base64,${data.original}" class="w-100 rounded"></div><div class="col-md-6 text-center"><h6>Adjusted</h6><img src="data:image/jpeg;base64,${data.adjusted}" class="w-100 rounded"></div></div>`;
            data.layers.forEach(layer => { body.innerHTML += `<div class="mb-5 p-4 border border-secondary rounded bg-dark shadow"><div class="d-flex justify-content-between mb-3"><h4 class="m-0 text-info fw-bold">${esc(layer.name)}</h4><span class="badge bg-primary fs-5">${layer.total_pct.toFixed(2)}% Area</span></div><div class="row"><div class="col-md-7"><img src="data:image/jpeg;base64,${layer.image}" class="w-100 rounded border border-secondary" style="background:white;"></div><div class="col-md-5"><ul class="list-unstyled">${layer.subs.map(s => `<li><div class="d-flex align-items-center gap-2 mb-2"><div style="background:${s.hex}; width:15px; height:15px;"></div><span><b>${esc(s.label || s.hex)}</b>: ${s.pct.toFixed(2)}%</span></div></li>`).join('')}</ul></div></div></div>`; });
            new bootstrap.Modal('#previewModal').show();
        }

        async function exportProject() { const data = await api('/annotator/export_project?sid=' + sid); const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([JSON.stringify(data)], {type:'application/json'})); a.download = `flaca_project.json`; a.click(); }
        function downloadPDF() { window.open('/annotator/report?sid=' + sid, '_blank'); }
        function setStatus(msg) { document.getElementById('status-msg').innerText = msg; }
        function resetAdjustments() { document.querySelectorAll('.adj-slider').forEach(s => { s.value = s.defaultValue; const v = document.getElementById(s.id.replace('s_', 'v_')); if (v) v.innerText = s.defaultValue; }); updateMask(); }

        document.querySelectorAll('input[type="range"]').forEach(s => { s.oninput = (e) => { const valElem = document.getElementById(e.target.id.replace('s_', 'v_').replace('-slider', '-val')); if (valElem) valElem.innerText = e.target.value; if (!e.target.id.includes('brush') && !e.target.id.includes('k-val')) updateMask(); }; });
        document.getElementById('color-picker').oninput = updateMask; document.getElementById('light-toggle').onchange = updateMask;
    </script>
</body>
</html>
"""

# --- BACKEND LOGIC ---

class SidReq(BaseModel):
    sid: str = ""


class ProcessReq(SidReq):
    hex: str = "#3498db"
    thr: float = 10.0
    light: bool = False
    wl: float = 1.0
    wa: float = 1.0
    wb: float = 1.0
    adjs: dict = {}


class SaveReq(SidReq):
    name: str


class SubReq(SidReq):
    category: str
    index: int


class RenameReq(SubReq):
    name: str = ""


class SampleReq(SidReq):
    x: float
    y: float
    brush: float = 15


class ClusterReq(SidReq):
    k: int = 5
    l: float = 10.0
    c: float = 6.0
    ab: float = 1.0


class AnnotatorError(Exception):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.message, self.status = message, status


def get_session(sid):
    sess = SESSIONS.get(sid, "annotator")
    if sess is None:
        raise SessionExpired(sid)
    return sess


def to_b64_jpg(img):
    return base64.b64encode(encode_jpeg(img, 95)).decode()


def to_b64_png(arr):
    return base64.b64encode(encode_png(arr)).decode()


def object_pct(sess, mask):
    """Share of the detected object covered by `mask` (None without an object)."""
    obj = sess.get('object_mask')
    if obj is None or not obj.any():
        return None
    return float((mask & obj).sum() / obj.sum() * 100)


def sub_meta(s, sess=None):
    out = {"hex": s['hex'], "pct": s['pct'], "thr": s['thr'], "active": s['active'], "label": s['label'],
           "params": s['params']}
    if sess is not None:
        out["pct_object"] = object_pct(sess, s['mask'])
    return out


def ui_layers(sess):
    out = {}
    shape = sess['raw_orig'].shape[:2]
    for name, layer in sess['layers'].items():
        comp = composite(layer)
        if comp is None:
            comp = np.zeros(shape, bool)
        out[name] = {"total_pct": float(comp.mean() * 100), "object_pct": object_pct(sess, comp),
                     "mask": to_b64_png((comp * 255).astype(np.uint8)),
                     "subs": [sub_meta(s, sess) for s in layer['subs']]}
    return out


def find_object(arr):
    """The object's mask for object-relative percentages (None if no separate object is found)."""
    det = detect_object(arr)
    if det.method == "none" or det.coverage > 0.97:
        return None, det
    return det.full_mask((arr.shape[1], arr.shape[0]), rgb=arr), det


def new_session(arr, layers=None, adjs=None, clusters=None):
    with cpu_slot():
        obj, det = find_object(arr)
    return SESSIONS.new("annotator", raw_orig=arr, raw_adj=arr, cache=AdjustCache(arr), layers=layers or {},
                        adjs=adjs or {}, clusters=clusters or [], last_mask=None, last_hex="#3498db",
                        last_tol=10, last_weights=(1.0, 1.0, 1.0), object_mask=obj, detection=det)


def object_info(sess):
    obj = sess.get('object_mask')
    det = sess.get('detection')
    return {"found": obj is not None, "percent_of_image": float(obj.mean() * 100) if obj is not None else None,
            "message": det.message if det is not None else ""}


@router.get("", response_class=HTMLResponse)
async def index(): return HTML_TEMPLATE


@router.post("/upload")
def upload(file: UploadFile = File(...)):
    try:
        with cpu_slot():
            arr = working_copy(open_image(file.file.read()))
    except ImageLoadError as e:
        return JSONResponse({"error": "bad_image", "message": str(e)}, 400)
    sess = new_session(arr)
    return {"sid": sess.id, "image": to_b64_jpg(arr), "object": object_info(sess)}


@router.post("/process")
def process(req: ProcessReq, response: Response):
    t0 = time.perf_counter()
    sess = get_session(req.sid)
    try:
        t_rgb = hex_to_rgb(req.hex)
    except ValueError as e:
        raise AnnotatorError(str(e))
    adjs = clean_adjustments(req.adjs)
    with sess.lock, cpu_slot():
        sess['adjs'] = adjs
        adj, dist = sess['cache'].distance(adjs, t_rgb, req.wl, req.wa, req.wb)
        sess['raw_adj'] = adj
        mask = dist <= req.thr
        sess.update({"last_mask": mask, "last_hex": req.hex, "last_tol": req.thr,
                     "last_weights": (req.wl, req.wa, req.wb)})
        vis, heat, iso = render_views(adj, dist, mask, t_rgb, req.light)
        out = {"vis": to_b64_jpg(vis), "heat": to_b64_jpg(heat), "mask": to_b64_jpg(iso)}
    response.headers["Server-Timing"] = f"process;dur={(time.perf_counter() - t0) * 1000:.1f}"
    return out


@router.post("/save")
def save_layer(req: SaveReq):
    sess = get_session(req.sid)
    mask = sess['last_mask']
    if mask is None:
        raise AnnotatorError("Pick a color first, then save the selection.")
    name = req.name.strip()
    if not name:
        raise AnnotatorError("Enter a name for the category.")
    subs = sess['layers'].setdefault(name, {"subs": []})['subs']
    subs.append({"mask": mask, "hex": sess['last_hex'], "pct": float(mask.mean() * 100), "thr": sess['last_tol'],
                 "active": True, "label": f"Selection {len(subs) + 1}", "params": {"weights": sess['last_weights']}})
    return {"layers": ui_layers(sess)}


def _sub(sess, req):
    layer = sess['layers'].get(req.category)
    if layer is None or not 0 <= req.index < len(layer['subs']):
        raise AnnotatorError("This selection no longer exists.")
    return layer['subs'][req.index]


@router.post("/toggle_sublayer")
def toggle_sub(req: SubReq):
    sess = get_session(req.sid)
    s = _sub(sess, req)
    s['active'] = not s['active']
    return {"layers": ui_layers(sess)}


@router.post("/rename_sublayer")
async def rename_sub(req: RenameReq):
    sess = get_session(req.sid)
    _sub(sess, req)['label'] = req.name
    return {"status": "ok"}


@router.post("/sample")
async def sample(req: SampleReq):
    sess = get_session(req.sid)
    c = sample_color(sess['raw_adj'], int(round(req.x)), int(round(req.y)), req.brush)
    if c is None:
        return {"hex": sess['last_hex']}
    return {"hex": rgb_hex(c)}


@router.post("/cluster")
def cluster(req: ClusterReq):
    sess = get_session(req.sid)
    try:
        params = ColorParams(k=req.k, L_thresh=req.l, C_thresh=req.c, ab_step=req.ab, weight_L=0, weight_a=1,
                             weight_b=1, weight_C=0, weight_h=0, random_seed=42).validate()
    except ParamError as e:
        raise AnnotatorError(str(e))
    with cpu_slot():
        res = analyze_histogram(color_histogram(sess['raw_adj'].reshape(-1, 3), keep_inverse=False), params)
    results = [{"label": c.label, "percent": c.percent, "hex": c.hex} for c in res.clusters]
    sess['clusters'] = results
    return {"clusters": results, "notes": res.warnings}


@router.get("/report_data")
def report_data(sid: str = ""):
    sess = get_session(sid)
    adj = sess['raw_adj']
    layers = []
    for name, data in sess['layers'].items():
        comp = composite(data)
        iso = np.full_like(adj, 255)
        if comp is not None:
            iso[comp] = adj[comp]
        layers.append({"name": name, "total_pct": float(comp.mean() * 100) if comp is not None else 0.0,
                       "object_pct": object_pct(sess, comp) if comp is not None else None,
                       "image": to_b64_jpg(iso),
                       "subs": [{k: v for k, v in sub_meta(s, sess).items() if k != "active"}
                                for s in data['subs'] if s['active']]})
    return {"original": to_b64_jpg(sess['raw_orig']), "adjusted": to_b64_jpg(adj), "adjs": sess['adjs'],
            "layers": layers}


@router.get("/report")
def report(sid: str = ""):
    sess = get_session(sid)
    with cpu_slot():
        pdf = annotator_pdf(sess, composite)
    return Response(pdf, media_type="application/pdf", headers={"Content-Disposition": "attachment;filename=report.pdf"})


@router.get("/export_project")
def export_project(sid: str = ""):
    sess = get_session(sid)
    layers_export = {}
    for name, data in sess['layers'].items():
        layers_export[name] = {"subs": [dict(sub_meta(s), mask_png=to_b64_png((s['mask'] * 255).astype(np.uint8)))
                                        for s in data['subs']]}
    return {"version": 3.0, "image_jpg": to_b64_jpg(sess['raw_orig']), "layers": layers_export,
            "adjs": sess['adjs'], "clusters": sess['clusters']}


@router.post("/import_project")
def import_project(data: dict):
    try:
        arr = np.asarray(open_image(base64.b64decode(data['image_jpg'])).convert('RGB')).copy()
        layers = {}
        for name, l_data in data.get('layers', {}).items():
            subs = []
            for s in l_data['subs']:
                mask_arr = cv2.imdecode(np.frombuffer(base64.b64decode(s['mask_png']), np.uint8), cv2.IMREAD_GRAYSCALE)
                if mask_arr is None or mask_arr.shape != arr.shape[:2]:
                    raise ValueError("mask size")
                subs.append({"mask": mask_arr > 127, "hex": s['hex'], "pct": s['pct'], "thr": s['thr'],
                             "active": s.get('active', True), "label": s.get('label', ''), "params": s['params']})
            layers[name] = {"subs": subs}
    except (KeyError, TypeError, ValueError, ImageLoadError, binascii.Error):
        raise AnnotatorError("This file is not a valid FLACA project.")
    sess = new_session(arr, layers, data.get('adjs', {}), data.get('clusters', []))
    return {"sid": sess.id, "image": to_b64_jpg(arr), "layers": ui_layers(sess), "clusters": sess["clusters"],
            "adjs": sess['adjs'], "object": object_info(sess)}
