import html
import json
import logging
import os
import shutil
import uuid

import numpy as np
from fastapi import APIRouter, File, Form, UploadFile
from fastapi.responses import HTMLResponse, RedirectResponse

from config import STATIC_DIR, TEMP_DIR, color_defaults
from flaca import render
from flaca.io import ImageLoadError
from flaca.params import ColorParams, ParamError
from flaca.pipeline import run_analysis
from hosting import SESSIONS
from ui_templates import page_layout

router = APIRouter()
log = logging.getLogger("flaca.color")

esc = html.escape


def save_png(sess, png_bytes, prefix):
    path = os.path.join(STATIC_DIR, f"{prefix}_{uuid.uuid4().hex}.png")
    with open(path, "wb") as f:
        f.write(png_bytes)
    sess.add_file(path)
    return f"/static_results/{os.path.basename(path)}"


def color_form(p, preprocessed_file=None, reuse_path=None):
    if preprocessed_file:
        inp = (f'<div class="info-box">✅ Ready: {esc(preprocessed_file)}<input type="hidden" name="preprocessed_file" '
               f'value="{esc(preprocessed_file, quote=True)}"><a href="/color_analysis" style="color:#f87171">Cancel</a></div>')
    elif reuse_path:
        inp = (f'<div class="info-box">🔄 Re-using Image<input type="hidden" name="reuse_path" '
               f'value="{esc(reuse_path, quote=True)}"><div style="margin-top:5px; border-top:1px solid #444">'
               f'<label>Or New:</label><input type="file" name="ref_image"></div></div>')
    else:
        inp = '<label>Upload Image</label><input type="file" name="ref_image" required>'
    v = {k: esc(str(p.get(k, color_defaults.get(k))), quote=True) for k in color_defaults}
    return f"""
    <h3>Settings</h3>
    <form action="/color_analyze" enctype="multipart/form-data" method="post">
        {inp}
        <label>K (Colors)</label><input type="number" name="k" value="{v['k']}" min="1">

        <label>Feature Weights (0.0 - 5.0)</label>
        <div style="display:grid; grid-template-columns: 1fr 1fr; gap:5px; background:var(--bg-element); padding:5px; border-radius:4px;">
            <div><span style="font-size:0.8rem">L* (Light)</span><input type="number" step="0.1" name="weight_L" value="{v['weight_L']}"></div>
            <div><span style="font-size:0.8rem">C (Chroma)</span><input type="number" step="0.1" name="weight_C" value="{v['weight_C']}"></div>
            <div><span style="font-size:0.8rem">a* (Red/Grn)</span><input type="number" step="0.1" name="weight_a" value="{v['weight_a']}"></div>
            <div><span style="font-size:0.8rem">b* (Blu/Yel)</span><input type="number" step="0.1" name="weight_b" value="{v['weight_b']}"></div>
            <div><span style="font-size:0.8rem">Hue (Angle)</span><input type="number" step="0.1" name="weight_h" value="{v['weight_h']}"></div>
        </div>

        <button type="button" onclick="toggleAdv()" class="btn btn-secondary" style="font-size:0.8rem; margin-top:10px;">Advanced ⚙️</button>
        <div id="adv" class="hidden" style="margin-top:10px; padding:10px; border:1px solid var(--border);">
          <label>L_thresh</label><input type="number" step="0.1" name="L_thresh" value="{v['L_thresh']}">
          <label>C_thresh</label><input type="number" step="0.01" name="C_thresh" value="{v['C_thresh']}">
          <label>ab_step</label><input type="number" step="0.1" name="ab_step" value="{v['ab_step']}">
          <label>point_size</label><input type="number" name="point_size" value="{v['point_size']}">
          <label>shrink_img</label><input type="number" step="0.01" name="shrink_img" value="{v['shrink_img']}">
          <label>Show Plots</label><select name="show_plots_final"><option value="True">Yes</option><option value="False">No</option></select>
        </div>
        <input type="submit" value="Run Analysis" style="margin-top:15px;">
        <button formaction="/color_restore_defaults" formmethod="post" class="btn btn-secondary">Reset</button>
    </form>
    <script>function toggleAdv(){{ document.getElementById('adv').classList.toggle('hidden'); }}</script>
    """


@router.get("/color_analysis", response_class=HTMLResponse)
async def color_analysis_page(preprocessed: str = None):
    return page_layout("""<div class="info-box"><h4>🎨 FLACA</h4><p>Upload image to start.</p></div>""",
                       sidebar=color_form(color_defaults, preprocessed_file=preprocessed))


@router.post("/color_restore_defaults", response_class=HTMLResponse)
async def color_restore_defaults():
    return page_layout("Defaults restored.", sidebar=color_form(color_defaults))


def resolve_source(ref_image, preprocessed_file, reuse_path):
    """Path of the image to analyze: a new upload, a stored cut-out or a re-used upload."""
    if ref_image and ref_image.filename:
        # Never trust the client filename: keep only the extension
        ext = os.path.splitext(ref_image.filename)[1].lower()[:10]
        src = os.path.join(TEMP_DIR, f"{uuid.uuid4().hex}{ext}")
        with open(src, "wb") as f:
            shutil.copyfileobj(ref_image.file, f)
        return src
    if preprocessed_file:
        cand = os.path.join(TEMP_DIR, os.path.basename(preprocessed_file))
        if os.path.exists(cand):
            return cand
    if reuse_path and os.path.exists(reuse_path) and \
            os.path.dirname(os.path.abspath(reuse_path)) == os.path.abspath(TEMP_DIR):
        return reuse_path
    return None


@router.post("/color_analyze", response_class=HTMLResponse)
async def color_analyze(
    ref_image: UploadFile = File(None), preprocessed_file: str = Form(None), reuse_path: str = Form(None),
    k: int = Form(5), L_thresh: float = Form(color_defaults["L_thresh"]), C_thresh: float = Form(color_defaults["C_thresh"]),
    ab_step: float = Form(1.0), point_size: int = Form(12), random_seed: int = Form(42), shrink_img: float = Form(1),
    show_plots_final: str = Form("True"), weight_L: float = Form(0.0), weight_a: float = Form(1.0),
    weight_b: float = Form(1.0), weight_C: float = Form(0.0), weight_h: float = Form(0.0)
):
    form = locals().copy()
    for key in ['ref_image', 'preprocessed_file', 'reuse_path']:
        form.pop(key, None)

    src = resolve_source(ref_image, preprocessed_file, reuse_path)
    if not src:
        return page_layout("<h3>❌ Error</h3><p>No valid image provided.</p>")

    try:
        params = ColorParams.from_dict(form)
        an = run_analysis(src, params)
    except (ParamError, ImageLoadError, ValueError) as e:
        return page_layout(f"<h3>❌ Analysis Error</h3><p>{esc(str(e))}</p>")
    except Exception:
        log.exception("color analysis failed")
        return page_layout("<h3>❌ Analysis Error</h3><p>Something went wrong while analyzing the image.</p>")

    sess = SESSIONS.new("color", analysis=an, params=params.to_dict(), source_path=src)
    urls = []
    if params.show_plots_final:
        urls.append(save_png(sess, render.fig_to_png(render.fig_panels(
            an.result.bins, an.result.bin_labels, an.result.k, title_suffix="(Clustered)",
            point_size=params.point_size, size_mode=params.size_mode, top_n_chroma=params.top_n_chroma,
            top_n_achro=params.top_n_achro)), "analysis"))
        urls.append(save_png(sess, render.fig_to_png(render.fig_cluster_pie(an.result, params.pie_show_labels)),
                             "analysis"))
    rgb = an.picture.rgb
    masks = {}
    for c in an.clusters:
        fig = render.fig_image(render.highlight_image(rgb, an.cluster_mask(c.index)), f"Cluster {c.label}")
        masks[c.index] = save_png(sess, render.fig_to_png(fig), f"mask_{c.index}")
    sess.update(analysis_urls=urls, masks=masks)
    return RedirectResponse(url=f"/color_results/{sess.id}", status_code=303)


def mesh_meta(source_path):
    """The sidecar written by the 3D mesh workflow, or None."""
    try:
        with open(source_path + ".json") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def render_color_results_page(bundle_id, sess):
    an = sess["analysis"]
    area_m2 = None
    meta = mesh_meta(sess["source_path"])
    if meta:
        area_m2 = meta.get("area_m2")
        sess["obj_path"] = meta.get("obj_path")

    export_3d_html = ""
    if meta and area_m2 is not None:
        export_3d_html = f"""
        <div class="panel" style="border-color:var(--accent); background:rgba(234, 88, 12, 0.1); margin-bottom: 20px;">
            <div style="display:flex; justify-content:space-between; align-items:center;">
                <div>
                    <h4 style="margin:0; color:var(--accent);">☁️ 3D Mesh Workflow Detected</h4>
                    <p style="font-size:0.9rem; margin:5px 0 0 0; color:var(--text-sub);">
                        Total Calculated Surface Area: <strong>{area_m2:.2f} m²</strong>
                    </p>
                </div>
                <form action="/api/export_mesh_result" method="post" style="margin:0;">
                    <input type="hidden" name="bundle_id" value="{esc(bundle_id, quote=True)}">
                    <button class="btn" style="background-color:var(--accent); width:auto; margin:0;">
                        📐 Wrap Texture & View 3D
                    </button>
                </form>
            </div>
        </div>
        """

    notes = "".join(f'<div class="info-box">ℹ️ {esc(n)}</div>' for n in an.result.warnings)

    dashboard_html = """
    <style>
        .bucket-btn { display: flex; align-items: center; justify-content: space-between; padding: 12px; background: var(--bg-element); border: 2px solid transparent; border-radius: 6px; cursor: pointer; margin-bottom: 8px; transition: 0.2s; color: var(--text-main); text-align: left; }
        .bucket-btn:hover { border-color: var(--border); }
        .bucket-btn.active { border-color: var(--primary); background: rgba(13, 148, 136, 0.1); }
        .bucket-color { width: 20px; height: 20px; border-radius: 4px; border: 1px solid rgba(255,255,255,0.2); flex-shrink: 0; }
    </style>
    <script>
        function showMask(url, btnId) {
            document.getElementById('interactive-mask').src = url;
            document.querySelectorAll('.bucket-btn').forEach(btn => btn.classList.remove('active'));
            document.getElementById(btnId).classList.add('active');
        }
    </script>
    <div style="display: grid; grid-template-columns: 300px 1fr; gap: 20px; margin-top: 20px;">
        <div id="bucket-list">
            <h4 style="margin-top:0">Color Buckets</h4>
    """
    first_url = None
    for c in an.clusters:
        k, pct = c.index, c.percent
        sqm_text = (f"<br><span style='font-size:0.8rem; color:var(--text-sub)'>~ {(pct / 100.0) * area_m2:.4f} m²</span>"
                    if area_m2 else "")
        mask_url = sess["masks"].get(k, "")
        if not first_url:
            first_url = mask_url
        active_class = "active" if k == 0 else ""
        dashboard_html += f"""
        <button id="btn-cluster-{k}" class="bucket-btn {active_class}" onclick="showMask('{mask_url}', 'btn-cluster-{k}')">
            <div style="display:flex; align-items:center; gap:10px;">
                <div class="bucket-color" style="background-color: {c.hex};"></div>
                <div><strong>{c.label}</strong>: {pct:.1f}% {sqm_text}</div>
            </div>
        </button>
        """
    dashboard_html += f"""
        </div>
        <div style="background: #000; border-radius: 8px; border: 1px solid var(--border); overflow: hidden; display: flex; align-items: center; justify-content: center; min-height: 400px;">
            <img id="interactive-mask" src="{first_url}" style="max-width: 100%; max-height: 60vh; cursor: pointer;" onclick="openLightbox(this.src)">
        </div>
    </div>
    """
    primary_plots_html = "".join(f'<div class="gallery-item-large" onclick="openLightbox(\'{p}\')"><img src="{p}"></div>'
                                 for p in sess["analysis_urls"])
    main = f"""
        <h3 style="margin-top:0">Analysis Dashboard</h3>
        {export_3d_html}
        {notes}
        {dashboard_html}
        <hr>
        <h4>Core Distributions</h4>
        <div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(280px, 1fr)); gap:15px;">{primary_plots_html}</div>

        <form action="/color_restart" method="post" style="margin-top:20px;"><input type="hidden" name="bundle_id" value="{esc(bundle_id, quote=True)}"><button class="btn btn-secondary">🔄 Restart with New Settings</button></form>
    """
    return page_layout(main, sidebar=color_form(sess['params'], reuse_path=sess['source_path']))


@router.get("/color_results/{bundle_id}", response_class=HTMLResponse)
async def color_results_page(bundle_id: str):
    sess = SESSIONS.get(bundle_id, "color")
    if not sess:
        return page_layout("<h3>Session Expired</h3><p>The analysis session was not found or has expired.</p>")
    return render_color_results_page(bundle_id, sess)


@router.post("/color_visualize", response_class=HTMLResponse)
async def color_visualize(bundle_id: str = Form(...), cluster: str = Form(...), visualization: str = Form("highlight")):
    sess = SESSIONS.get(bundle_id, "color")
    if not sess:
        return page_layout("Session Expired")
    an = sess["analysis"]
    match = [c for c in an.clusters if c.label == cluster]
    if not match:
        return page_layout(f"<h3>Visual Error</h3><p>Cluster {esc(cluster)} not found.</p>")
    mask = an.cluster_mask(match[0].index)
    if visualization == "highlight":
        img = render.highlight_image(an.picture.rgb, mask)
    else:
        img = np.repeat(np.where(mask, 255, 0).astype(np.uint8)[..., None], 3, axis=2)
    url = save_png(sess, render.fig_to_png(render.fig_image(img, f"Cluster {cluster}")), f"vis_{match[0].index}")
    sess.setdefault("visuals", []).append({"url": url, "label": f"{cluster} ({visualization})"})
    return RedirectResponse(url=f"/color_results/{bundle_id}", status_code=303)


@router.post("/color_restart", response_class=HTMLResponse)
async def color_restart(bundle_id: str = Form(...)):
    sess = SESSIONS.get(bundle_id, "color")
    if sess:
        sess['visuals'] = []
        return page_layout("<h3>Restarting...</h3>", sidebar=color_form(sess['params'], reuse_path=sess.get('source_path')))
    return page_layout("<h3>Session Expired</h3>")
