import hashlib
import html
import json
import logging
import os
import uuid

from fastapi import APIRouter, File, Form, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response

from config import TEMP_DIR, color_defaults
from flaca import render
from flaca.cache import file_digest
from flaca.io import ImageLoadError
from flaca.params import ColorParams, ParamError
from flaca.pipeline import cached_analysis
from flaca.sessions import SessionExpired
from hosting import SESSIONS, cpu_slot
from ui_templates import page_layout

router = APIRouter()
log = logging.getLogger("flaca.color")

esc = html.escape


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
    """(path, sha256) of the image to analyze: a new upload, a stored cut-out or a re-used upload."""
    if ref_image and ref_image.filename:
        # Never trust the client filename: keep only the extension
        ext = os.path.splitext(ref_image.filename)[1].lower()[:10]
        src = os.path.join(TEMP_DIR, f"{uuid.uuid4().hex}{ext}")
        h = hashlib.sha256()
        with open(src, "wb") as f:
            for block in iter(lambda: ref_image.file.read(1 << 20), b""):
                h.update(block)
                f.write(block)
        return src, h.hexdigest()
    if preprocessed_file:
        cand = os.path.join(TEMP_DIR, os.path.basename(preprocessed_file))
        if os.path.exists(cand):
            return cand, file_digest(cand)
    if reuse_path and os.path.exists(reuse_path) and \
            os.path.dirname(os.path.abspath(reuse_path)) == os.path.abspath(TEMP_DIR):
        return reuse_path, file_digest(reuse_path)
    return None, None


@router.post("/color_analyze", response_class=HTMLResponse)
def color_analyze(
    ref_image: UploadFile = File(None), preprocessed_file: str = Form(None), reuse_path: str = Form(None),
    k: int = Form(5), L_thresh: float = Form(color_defaults["L_thresh"]), C_thresh: float = Form(color_defaults["C_thresh"]),
    ab_step: float = Form(1.0), point_size: int = Form(12), random_seed: int = Form(42), shrink_img: float = Form(1),
    show_plots_final: str = Form("True"), weight_L: float = Form(0.0), weight_a: float = Form(1.0),
    weight_b: float = Form(1.0), weight_C: float = Form(0.0), weight_h: float = Form(0.0)
):
    form = locals().copy()
    for key in ['ref_image', 'preprocessed_file', 'reuse_path']:
        form.pop(key, None)

    src, digest = resolve_source(ref_image, preprocessed_file, reuse_path)
    if not src:
        return page_layout("<h3>❌ Error</h3><p>No valid image provided.</p>")

    try:
        params = ColorParams.from_dict(form)
        with cpu_slot():
            an, cached = cached_analysis(src, params, digest=digest)
    except (ParamError, ImageLoadError, ValueError) as e:
        return page_layout(f"<h3>❌ Analysis Error</h3><p>{esc(str(e))}</p>")
    except Exception:
        log.exception("color analysis failed")
        return page_layout("<h3>❌ Analysis Error</h3><p>Something went wrong while analyzing the image.</p>")

    sess = SESSIONS.new("color", analysis=an, params=params.to_dict(), source_path=src, digest=digest, cached=cached)
    return RedirectResponse(url=f"/color_results/{sess.id}", status_code=303)


def mesh_meta(source_path):
    """The sidecar written by the 3D mesh workflow, or None."""
    try:
        with open(source_path + ".json") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


RESULTS_CSS = """
<style>
    .results-grid { display: grid; grid-template-columns: 280px minmax(0, 1fr); gap: 20px; margin-top: 20px; }
    .bucket-btn { display: flex; align-items: center; justify-content: space-between; padding: 12px; background: var(--bg-element); border: 2px solid transparent; border-radius: 6px; cursor: pointer; margin: 0 0 8px 0; transition: 0.2s; color: var(--text-main); text-align: left; }
    .bucket-btn:hover { border-color: var(--border); background: var(--bg-element); }
    .bucket-btn.active { border-color: var(--primary); background: rgba(13, 148, 136, 0.1); }
    .bucket-color { width: 20px; height: 20px; border-radius: 4px; border: 1px solid rgba(255,255,255,0.2); flex-shrink: 0; }
    .view-toolbar { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 10px; }
    .view-toolbar button { width: auto; margin: 0; padding: 0.35rem 0.8rem; font-size: 0.8rem; background: var(--bg-element); border: 1px solid var(--border); color: var(--text-main); }
    .view-toolbar button.active { background: var(--primary); border-color: var(--primary); color: #fff; }
    .canvas-wrap { position: relative; border-radius: 8px; border: 1px solid var(--border); overflow: hidden; display: flex; justify-content: center;
        background: repeating-conic-gradient(#2a2a2e 0% 25%, #1c1c1f 0% 50%) 50% / 20px 20px; }
    .canvas-wrap canvas { max-width: 100%; max-height: 65vh; display: block; image-rendering: auto; cursor: crosshair; }
    #hover-tip { position: absolute; pointer-events: none; background: rgba(0,0,0,0.8); color: #fff; padding: 3px 8px; border-radius: 4px; font-size: 0.8rem; white-space: nowrap; }
    #view-status { font-size: 0.8rem; color: var(--text-sub); margin-top: 6px; }
    .charts { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 15px; }
    .charts figure { margin: 0; background: var(--bg-element); border: 1px solid var(--border); border-radius: 8px; padding: 10px; }
    .charts figcaption { display: flex; gap: 6px; align-items: center; justify-content: space-between; font-size: 0.85rem; margin-bottom: 6px; color: var(--text-sub); }
    .charts figcaption button, .charts figcaption a { width: auto; margin: 0; padding: 0.2rem 0.6rem; font-size: 0.75rem; background: var(--bg-panel); border: 1px solid var(--border); color: var(--text-main); border-radius: 4px; text-decoration: none; }
    :root { --text: #f4f4f5; --surface: #27272a; }
</style>
"""


def render_color_results_page(bundle_id, sess):
    an = sess["analysis"]
    area_m2 = None
    meta = mesh_meta(sess["source_path"])
    if meta:
        area_m2 = meta.get("area_m2")
        sess["obj_path"] = meta.get("obj_path")
    sid = esc(bundle_id, quote=True)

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
                    <input type="hidden" name="bundle_id" value="{sid}">
                    <button class="btn" style="background-color:var(--accent); width:auto; margin:0;">
                        📐 Wrap Texture & View 3D
                    </button>
                </form>
            </div>
        </div>
        """

    notes = "".join(f'<div class="info-box">ℹ️ {esc(n)}</div>' for n in an.result.warnings)
    buckets = ""
    for c in an.clusters:
        sqm_text = (f"<br><span style='font-size:0.8rem; color:var(--text-sub)'>~ {(c.percent / 100.0) * area_m2:.4f} m²</span>"
                    if area_m2 else "")
        buckets += f"""
        <button class="bucket-btn" data-index="{c.index}" type="button">
            <div style="display:flex; align-items:center; gap:10px;">
                <div class="bucket-color" style="background-color: {c.hex};"></div>
                <div><strong>{c.label}</strong>: {c.percent:.1f}% {sqm_text}</div>
            </div>
        </button>"""

    api = f"/api/v1/analyses/{sid}"
    main = f"""
        {RESULTS_CSS}
        <h3 style="margin-top:0">Analysis Dashboard</h3>
        {export_3d_html}
        {notes}
        <div class="results-grid">
            <div id="bucket-list">
                <h4 style="margin-top:0">Color Buckets</h4>
                {buckets}
                <button id="view-all" class="btn btn-secondary" type="button" style="margin-top:4px">Show all colors</button>
            </div>
            <div>
                <div class="view-toolbar" role="toolbar" aria-label="View">
                    <button type="button" data-view="original">Original</button>
                    <button type="button" data-view="highlight">Highlight</button>
                    <button type="button" data-view="isolate">Isolate</button>
                    <button type="button" data-view="outline">Outline</button>
                    <button type="button" data-view="map">Cluster map</button>
                </div>
                <div class="canvas-wrap"><canvas id="view-canvas"></canvas><div id="hover-tip" hidden></div></div>
                <div id="view-status"></div>
            </div>
        </div>
        <hr>
        <h4>Core Distributions</h4>
        <div class="charts">
            <figure><figcaption><span>Share per color</span><span>
                <button type="button" data-share="pie">Pie</button><button type="button" data-share="bars">Bars</button>
                <button type="button" data-download="chart-share">PNG</button></span></figcaption><div id="chart-share"></div></figure>
            <figure><figcaption><span>a*b* plane (chromatic)</span><span>
                <button type="button" data-download="chart-ab">PNG</button>
                <a href="{api}/charts/panels.png" download>Classic plot</a></span></figcaption><div id="chart-ab"></div></figure>
            <figure><figcaption><span>Dark &amp; grey (achromatic)</span><span>
                <button type="button" data-download="chart-achro">PNG</button></span></figcaption><div id="chart-achro"></div></figure>
        </div>

        <form action="/color_restart" method="post" style="margin-top:20px;"><input type="hidden" name="bundle_id" value="{sid}"><button class="btn btn-secondary">🔄 Restart with New Settings</button></form>
        <script type="module">
            import {{ initResults }} from '/static/js/results.js';
            initResults({{ analysisUrl: '{api}' }});
        </script>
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
    """Pre-v2 endpoint: the results page now draws every view itself."""
    if not SESSIONS.get(bundle_id, "color"):
        return page_layout("Session Expired")
    return RedirectResponse(url=f"/color_results/{bundle_id}", status_code=303)


@router.post("/color_restart", response_class=HTMLResponse)
async def color_restart(bundle_id: str = Form(...)):
    sess = SESSIONS.get(bundle_id, "color")
    if sess:
        sess['visuals'] = []
        return page_layout("<h3>Restarting...</h3>", sidebar=color_form(sess['params'], reuse_path=sess.get('source_path')))
    return page_layout("<h3>Session Expired</h3>")


# ------------------------------------------------------------------------------------------
# JSON API used by the results page
# ------------------------------------------------------------------------------------------

def _analysis_session(sid):
    sess = SESSIONS.get(sid, "color")
    if sess is None:
        raise SessionExpired(sid)
    return sess


@router.get("/api/v1/analyses/{sid}")
def api_analysis(sid: str):
    sess = _analysis_session(sid)
    an = sess["analysis"]
    p = an.params
    with cpu_slot():
        prev = an.preview_assets()
    base = f"/api/v1/analyses/{sid}"
    return {
        "id": sid,
        "params": p.to_dict(),
        "image": {"width": an.size[0], "height": an.size[1]},
        "preview": {"width": prev["width"], "height": prev["height"], "photo_url": f"{base}/photo.jpg",
                    "labels_url": f"{base}/labels.png"},
        "total": an.result.total,
        "k_requested": an.result.k_requested,
        "notes": an.result.warnings,
        "clusters": render.palette(an.result),
        "bins": render.bins_payload(an.result.bins, an.result.bin_labels, p.top_n_chroma, p.top_n_achro),
        "cached": bool(sess.get("cached")),
        "timings_ms": {k: round(v * 1000, 1) for k, v in an.timings.items()},
    }


@router.get("/api/v1/analyses/{sid}/photo.jpg")
def api_photo(sid: str):
    an = _analysis_session(sid)["analysis"]
    with cpu_slot():
        prev = an.preview_assets()
    return Response(prev["jpeg"], media_type="image/jpeg", headers={"Cache-Control": "private, max-age=3600"})


@router.get("/api/v1/analyses/{sid}/labels.png")
def api_labels(sid: str):
    an = _analysis_session(sid)["analysis"]
    with cpu_slot():
        prev = an.preview_assets()
    return Response(prev["labels_png"], media_type="image/png", headers={"Cache-Control": "private, max-age=3600"})


@router.get("/api/v1/analyses/{sid}/charts/{name}.png")
def api_chart(sid: str, name: str):
    """Server-rendered matplotlib plots (the classic look; also used in the PDF report)."""
    an = _analysis_session(sid)["analysis"]
    p = an.params
    with cpu_slot():
        if name == "panels":
            fig = render.fig_panels(an.result.bins, an.result.bin_labels, an.result.k, title_suffix="(Clustered)",
                                    point_size=p.point_size, size_mode=p.size_mode, top_n_chroma=p.top_n_chroma,
                                    top_n_achro=p.top_n_achro)
        elif name == "bins":
            fig = render.fig_panels(an.result.bins, None, 0, title_suffix="(Bins)", point_size=p.point_size,
                                    size_mode=p.size_mode, top_n_chroma=p.top_n_chroma, top_n_achro=p.top_n_achro)
        elif name == "pie":
            fig = render.fig_cluster_pie(an.result, p.pie_show_labels)
        else:
            return JSONResponse({"error": "not_found", "message": "Unknown chart."}, 404)
        png = render.fig_to_png(fig)
    return Response(png, media_type="image/png",
                    headers={"Content-Disposition": f'attachment; filename="flaca_{name}.png"'})
