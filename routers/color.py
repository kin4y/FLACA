"""Color analysis: 1 upload -> 2 check the object outline -> 3 results.

Pages: /color, /color/check/{upload}, /color/results/{analysis}
API:   /api/v1/analyses (+ /{id}, photo, labels, texture, charts)
The pre-v2 URLs (/color_analysis, /color_analyze, /color_results/...) still work.
"""
import json
import logging
import os

import numpy as np
from fastapi import APIRouter, File, Form, Request, UploadFile
from fastapi.responses import JSONResponse, RedirectResponse, Response
from pydantic import BaseModel

from config import TEMP_DIR
from flaca import render, smart
from flaca.cache import file_digest
from flaca.io import ImageLoadError
from flaca.params import DEFAULTS, ColorParams, ParamError
from flaca.pipeline import cached_analysis
from flaca.regions import EXCLUSION_NAMES, region_stats
from flaca.sessions import SessionExpired
from flaca.shape import shape_descriptors
from hosting import SESSIONS, cpu_slot
from routers.uploads import (UploadProblem, get_picture, get_upload, new_upload, object_mask, outline_json,
                             save_file, upload_json)
from web import error_page, render as render_page

router = APIRouter()
log = logging.getLogger("flaca.color")


# ------------------------------------------------------------------------------------------ pages

@router.get("/color")
async def color_start(request: Request):
    return render_page(request, "color_upload.html", active="color")


@router.get("/color/check/{uid}")
async def color_check(request: Request, uid: str):
    sess = SESSIONS.get(uid, "upload")
    if sess is None:
        return error_page(request, "This upload has expired",
                          "Uploads are kept for a limited time. Please upload the image again.", 410, "/color",
                          "Upload an image")
    return render_page(request, "color_check.html", active="color", upload=upload_json(sess),
                       defaults=DEFAULTS.to_dict(), smart=smart.status())


@router.get("/color/results/{aid}")
async def color_results(request: Request, aid: str):
    sess = SESSIONS.get(aid, "color")
    if sess is None:
        return error_page(request, "These results have expired",
                          "Results are kept for a limited time. Please run the analysis again.", 410, "/color",
                          "Start a new analysis")
    an = sess["analysis"]
    return render_page(request, "color_results.html", active="color", aid=aid, clusters=an.clusters,
                       upload_id=sess.get("upload_id"), notes=an.result.warnings,
                       changed=an.params.changes_numbers)


# ------------------------------------------------------------------------------------------ analysis API

class AnalysisReq(BaseModel):
    upload_id: str
    params: dict = {}


def start_analysis(up, params):
    """Runs (or reuses) the analysis of an upload; returns the new color session."""
    with up.lock, cpu_slot():
        pic = get_picture(up)
        mask = object_mask(up)
        an, cached = cached_analysis(up["path"], params, object_mask=mask, digest=up["digest"], picture=pic)
    return SESSIONS.new("color", analysis=an, params=params.to_dict(), upload_id=up.id, source_path=up["path"],
                        outline=outline_json(up), scale=up.get("scale"), mesh=up.get("mesh"), cached=cached)


@router.post("/api/v1/analyses")
def create_analysis(req: AnalysisReq):
    up = get_upload(req.upload_id)
    try:
        params = ColorParams.from_dict(req.params)
        sess = start_analysis(up, params)
    except (ParamError, ImageLoadError, ValueError) as e:
        raise UploadProblem(str(e))
    return {"id": sess.id, "url": f"/color/results/{sess.id}"}


def _analysis_session(aid):
    sess = SESSIONS.get(aid, "color")
    if sess is None:
        raise SessionExpired(aid)
    return sess


def _px_per_mm(sess, an):
    """Scale in analyzed-image pixels per millimeter, or None."""
    sc = sess.get("scale")
    if not sc:
        return None
    return sc["px_per_mm"] * an.params.shrink_img


def analysis_json(aid, sess):
    an = sess["analysis"]
    p = an.params
    with cpu_slot():
        prev = an.preview_assets()
        cache = sess.setdefault("_json_extras", {})
        if "stats" not in cache:
            labels = prev["labels"]
            scale = an.size[0] / prev["width"]
            cache["stats"] = region_stats(labels, an.result.k, pixel_scale=scale)
            region = labels != 255
            ppm = _px_per_mm(sess, an)
            cache["shape"] = shape_descriptors(region, px_per_mm=ppm, pixel_scale=scale) \
                if an.has_outline else None
    base = f"/api/v1/analyses/{aid}"
    ppm = _px_per_mm(sess, an)
    clusters = render.palette(an.result)
    for c, st in zip(clusters, cache["stats"]):
        c["stats"] = st
        c["percent_of_object"] = 100.0 * c["count"] / an.region_pixels if an.region_pixels else c["percent"]
        if ppm:
            c["area_mm2"] = c["count"] / ppm ** 2
    mesh = sess.get("mesh")
    if mesh and mesh.get("area"):
        for c in clusters:
            c["area_mesh"] = mesh["area"] * c["percent"] / 100.0
    excluded = {k: {"pixels": v, "percent_of_object": 100.0 * v / an.region_pixels}
                for k, v in an.excluded.items()}
    tex = None
    if an.texture is not None:
        tex = {"groups": an.texture.groups, "cross_pixels": [[int(v) for v in row] for row in an.texture.cross],
               "labels_url": f"{base}/texture.png"}
    return {
        "id": aid,
        "params": p.to_dict(),
        "changes_numbers": p.changes_numbers,
        "image": {"width": an.size[0], "height": an.size[1]},
        "preview": {"width": prev["width"], "height": prev["height"], "photo_url": f"{base}/photo.jpg",
                    "labels_url": f"{base}/labels.png"},
        "total": an.result.total,
        "object_pixels": an.region_pixels,
        "k_requested": an.result.k_requested,
        "notes": an.result.warnings,
        "clusters": clusters,
        "excluded": excluded,
        "exclusion_codes": {str(code): name for code, name in EXCLUSION_NAMES.items()},
        "bins": render.bins_payload(an.result.bins, an.result.bin_labels, p.top_n_chroma, p.top_n_achro),
        "outline": sess.get("outline"),
        "shape": cache["shape"],
        "scale": sess.get("scale"),
        "mesh": mesh,
        "texture": tex,
        "upload_id": sess.get("upload_id"),
        "cached": bool(sess.get("cached")),
        "timings_ms": {k: round(v * 1000, 1) for k, v in an.timings.items()},
    }


@router.get("/api/v1/analyses/{aid}")
def api_analysis(aid: str):
    return analysis_json(aid, _analysis_session(aid))


@router.get("/api/v1/analyses/{aid}/photo.jpg")
def api_photo(aid: str):
    an = _analysis_session(aid)["analysis"]
    with cpu_slot():
        prev = an.preview_assets()
    return Response(prev["jpeg"], media_type="image/jpeg", headers={"Cache-Control": "private, max-age=3600"})


@router.get("/api/v1/analyses/{aid}/labels.png")
def api_labels(aid: str):
    an = _analysis_session(aid)["analysis"]
    with cpu_slot():
        prev = an.preview_assets()
    return Response(prev["labels_png"], media_type="image/png", headers={"Cache-Control": "private, max-age=3600"})


@router.get("/api/v1/analyses/{aid}/texture.png")
def api_texture(aid: str):
    an = _analysis_session(aid)["analysis"]
    if an.texture is None:
        return JSONResponse({"error": "not_found", "message": "This analysis has no texture groups."}, 404)
    import cv2
    with cpu_slot():
        prev = an.preview_assets()
        small = cv2.resize(an.texture.labels_small, (prev["width"], prev["height"]), interpolation=cv2.INTER_NEAREST)
    return Response(render.label_map_png(small), media_type="image/png")


@router.get("/api/v1/analyses/{aid}/charts/{name}.png")
def api_chart(aid: str, name: str):
    """Server-rendered matplotlib plots (the classic look; also used in the PDF report)."""
    an = _analysis_session(aid)["analysis"]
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


# ------------------------------------------------------------------------------------------ pre-v2 URLs

def _mesh_sidecar(path):
    try:
        with open(path + ".json") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def upload_from_temp(fname):
    """An upload session for a file the pre-v2 tools wrote into temp_uploads (cut-outs, mesh textures)."""
    path = os.path.join(TEMP_DIR, os.path.basename(fname or ""))
    if not fname or not os.path.isfile(path):
        return None
    meta = _mesh_sidecar(path)
    sess = new_upload(path, file_digest(path), os.path.basename(path))
    sess.files.remove(path)  # the file belongs to the temp-folder cleanup, not to this session
    if sess["has_alpha"]:
        sess["outline"] = {"mode": "alpha"}
    if meta:
        sess["mesh"] = {"area": meta.get("area_m2"), "unit": meta.get("unit", "m"), "obj_path": meta.get("obj_path"),
                        "weighted": bool(meta.get("weighted"))}
    return sess


@router.get("/color_analysis")
async def legacy_color_analysis(request: Request, preprocessed: str = None):
    if preprocessed:
        try:
            sess = upload_from_temp(preprocessed)
        except ImageLoadError:
            sess = None
        if sess is None:
            return error_page(request, "Image not found", "The prepared image is no longer available.", 404,
                              "/color", "Upload an image")
        return RedirectResponse(f"/color/check/{sess.id}", status_code=303)
    return RedirectResponse("/color", status_code=303)


@router.post("/color_analyze")
def legacy_color_analyze(
    request: Request,
    ref_image: UploadFile = File(None), preprocessed_file: str = Form(None), reuse_path: str = Form(None),
    k: int = Form(5), L_thresh: float = Form(DEFAULTS.L_thresh), C_thresh: float = Form(DEFAULTS.C_thresh),
    ab_step: float = Form(1.0), point_size: int = Form(12), random_seed: int = Form(42), shrink_img: float = Form(1),
    show_plots_final: str = Form("True"), weight_L: float = Form(0.0), weight_a: float = Form(1.0),
    weight_b: float = Form(1.0), weight_C: float = Form(0.0), weight_h: float = Form(0.0)
):
    """The pre-v2 form post: analyzes right away (whole image, or the cut-out's alpha) and shows the results."""
    form = {k_: v for k_, v in locals().items() if k_ not in ("request", "ref_image", "preprocessed_file", "reuse_path")}
    try:
        if ref_image is not None and ref_image.filename:
            path, digest = save_file(ref_image.file, ref_image.filename)
            up = new_upload(path, digest, ref_image.filename)
            if up["has_alpha"]:
                up["outline"] = {"mode": "alpha"}
        elif preprocessed_file or reuse_path:
            up = upload_from_temp(preprocessed_file or reuse_path)
        else:
            up = None
        if up is None:
            return error_page(request, "No image", "No valid image was provided.", 400, "/color", "Upload an image")
        sess = start_analysis(up, ColorParams.from_dict(form))
    except (ParamError, ImageLoadError, ValueError) as e:
        return error_page(request, "The analysis could not run", str(e), 400, "/color", "Try again")
    return RedirectResponse(f"/color/results/{sess.id}", status_code=303)


@router.get("/color_results/{aid}")
async def legacy_results(aid: str):
    return RedirectResponse(f"/color/results/{aid}", status_code=303)


@router.post("/color_visualize")
async def legacy_visualize(bundle_id: str = Form(...), cluster: str = Form(""), visualization: str = Form("highlight")):
    return RedirectResponse(f"/color/results/{bundle_id}", status_code=303)


@router.post("/color_restart")
async def legacy_restart(bundle_id: str = Form(...)):
    sess = SESSIONS.get(bundle_id, "color")
    if sess and sess.get("upload_id") and SESSIONS.get(sess["upload_id"], "upload"):
        return RedirectResponse(f"/color/check/{sess['upload_id']}", status_code=303)
    return RedirectResponse("/color", status_code=303)


@router.post("/color_restore_defaults")
async def legacy_restore_defaults():
    return RedirectResponse("/color", status_code=303)
