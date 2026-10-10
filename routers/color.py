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
from flaca.edits import EditError, apply_edits, clean_edits, remap_labels
from flaca.io import ImageLoadError
from flaca.mesh import UNITS_MM, resample_weights
from flaca.params import DEFAULTS, ColorParams, ParamError
from flaca.pipeline import NOT_ANALYZED, cached_analysis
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
    sess = SESSIONS.new("color", analysis=an, params=params.to_dict(), upload_id=up.id, source_path=up["path"],
                        outline=outline_json(up), scale=up.get("scale"), mesh=up.get("mesh"), cached=cached,
                        texel_weights=up.get("texel_weights"), obj_path=up.get("obj_path"),
                        upload_meta={"filename": up["filename"], "digest": up["digest"]})
    if up.get("obj_path"):
        sess.add_file(up["obj_path"])  # shared with the upload: deleted when neither needs it any more
    return sess


@router.post("/api/v1/analyses")
def create_analysis(req: AnalysisReq):
    up = get_upload(req.upload_id)
    try:
        params = ColorParams.from_dict(req.params)
        sess = start_analysis(up, params)
    except (ParamError, ImageLoadError, ValueError) as e:
        raise UploadProblem(str(e))
    return {"id": sess.id, "url": f"/color/results/{sess.id}"}


class ReproduceReq(BaseModel):
    upload_id: str
    reproduce: dict                 # the "reproduce" block of a JSON export (or the whole export)
    settings_only: bool = False     # only the parameters: keep this upload's outline, no edits


@router.post("/api/v1/analyses/reproduce")
def reproduce_analysis(req: ReproduceReq):
    """Repeats an earlier analysis from its JSON export: same outline, parameters and edits.

    The image must be the same file (same SHA-256); with settings_only, only the
    parameters are used, for another image.
    """
    import base64
    import binascii
    import cv2
    from routers.uploads import restore_outline
    up = get_upload(req.upload_id)
    block = req.reproduce.get("reproduce") if isinstance(req.reproduce.get("reproduce"), dict) else req.reproduce
    if not isinstance(block, dict) or not isinstance(block.get("params"), dict):
        raise UploadProblem("This file does not contain FLACA analysis settings (a 'reproduce' block).")
    try:
        params = ColorParams.from_dict(block["params"])
    except ParamError as e:
        raise UploadProblem(str(e))
    if not req.settings_only:
        if block.get("image_sha256") and block["image_sha256"] != up["digest"]:
            raise UploadProblem("This file belongs to another image: its fingerprint (SHA-256) does not match. "
                                "Open the same image file, or use only the settings.", 409)
        outline = block.get("outline") or {}
        mask = None
        if outline.get("mask_png"):
            try:
                mask = cv2.imdecode(np.frombuffer(base64.b64decode(outline["mask_png"]), np.uint8),
                                    cv2.IMREAD_GRAYSCALE)
            except (binascii.Error, ValueError):
                mask = None
            if mask is None:
                raise UploadProblem("The saved outline in this file is damaged.")
            mask = mask > 127
        with up.lock, cpu_slot():
            restore_outline(up, outline, mask)
    try:
        sess = start_analysis(up, params)
    except (ImageLoadError, ValueError) as e:
        raise UploadProblem(str(e))
    if not req.settings_only and block.get("edits"):
        try:
            sess["edits"] = clean_edits(block["edits"], sess["analysis"].result.k)
        except (EditError, TypeError, ValueError):
            raise UploadProblem("The renamed and merged colors in this file do not fit this analysis.")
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


def mesh_areas(sess, an, remap):
    """Surface area (model units²) per (merged) cluster from the texel weights, or None without weights."""
    weights = sess.get("texel_weights")
    if weights is None:
        return None
    if weights.shape != an.labels.shape:  # analyzed at a lower resolution (shrink_img < 1)
        cached = sess.get("_weights_resampled")
        if cached is None or cached.shape != an.labels.shape:
            cached = sess["_weights_resampled"] = resample_weights(weights, (an.labels.shape[1], an.labels.shape[0]))
        weights = cached
    lab = remap_labels(an.labels, remap)
    ok = lab < 250
    sums = np.bincount(lab[ok], weights=weights[ok], minlength=an.result.k)
    return {int(i): float(v) for i, v in enumerate(sums)}


def mesh_json(aid, sess, an, groups, remap):
    """The 3D card's numbers; adds area_mesh (model units²), area_mesh_mm2 and percent_surface to the groups."""
    mesh = sess.get("mesh")
    if not mesh or not mesh.get("area"):
        return None
    unit = mesh.get("unit", "m")
    mm = UNITS_MM.get(unit, 1000.0)
    sums = mesh_areas(sess, an, remap)
    for g in groups:
        # without texel weights (a pre-v2 sidecar): the share of texels times the total area
        g["area_mesh"] = sums[g["index"]] if sums is not None else mesh["area"] * g["percent"] / 100.0
        g["area_mesh_mm2"] = g["area_mesh"] * mm * mm
    measured = sum(g["area_mesh"] for g in groups)
    for g in groups:
        g["percent_surface"] = 100.0 * g["area_mesh"] / measured if measured else 0.0
    has_model = bool(sess.get("obj_path")) and os.path.isfile(sess["obj_path"])
    return {"area": mesh["area"], "unit": unit, "unit_mm": mm, "area_mm2": mesh["area"] * mm * mm,
            "measured_area": measured, "measured_area_mm2": measured * mm * mm, "weighted": sums is not None,
            "faces": mesh.get("faces"), "texture": mesh.get("texture"), "model_name": mesh.get("model_name"),
            "viewer_url": f"/mesh/view/{aid}" if has_model else None,
            "model_url": f"/api/v1/analyses/{aid}/model.obj" if has_model else None}


def analysis_json(aid, sess):
    an = sess["analysis"]
    p = an.params
    groups, remap, edits = apply_edits(an.result, sess.get("edits"))
    with cpu_slot():
        prev = an.preview_assets()
        cache = sess.setdefault("_json_extras", {})
        scale = an.size[0] / prev["width"]
        key = tuple(remap)
        if cache.get("stats_key") != key:
            labels = remap_labels(prev["labels"], remap)
            cache["stats"] = {s_["cluster"]: s_ for s_ in region_stats(labels, [g["index"] for g in groups],
                                                                       pixel_scale=scale)}
            cache["stats_key"] = key
        if "shape" not in cache:
            region = prev["labels"] != 255
            cache["shape"] = shape_descriptors(region, px_per_mm=_px_per_mm(sess, an), pixel_scale=scale) \
                if an.has_outline else None
    base = f"/api/v1/analyses/{aid}"
    ppm = _px_per_mm(sess, an)
    for g in groups:
        g["stats"] = cache["stats"].get(g["index"])
        g["percent_of_object"] = 100.0 * g["count"] / an.region_pixels if an.region_pixels else g["percent"]
        if ppm:
            g["area_mm2"] = g["count"] / ppm ** 2
    mesh = mesh_json(aid, sess, an, groups, remap)
    excluded = {k_: {"pixels": v, "percent_of_object": 100.0 * v / an.region_pixels}
                for k_, v in an.excluded.items()}
    tex = None
    if an.texture is not None:
        cross = np.zeros((an.result.k, an.texture.k), np.int64)
        for i, row in enumerate(an.texture.cross):
            cross[remap[i]] += np.asarray(row, np.int64)
        tex = {"groups": an.texture.groups, "cross_pixels": {str(g["index"]): cross[g["index"]].tolist() for g in groups},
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
        "clusters": groups,
        "remap": remap,
        "edits": {"names": {str(k_): v for k_, v in edits["names"].items()}, "merges": edits["merges"],
                  "hidden": edits["hidden"]},
        "original_clusters": render.palette(an.result),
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
        "timings_ms": {k_: round(v * 1000, 1) for k_, v in an.timings.items()},
    }


class EditsReq(BaseModel):
    names: dict = {}
    merges: list = []
    hidden: list = []


@router.put("/api/v1/analyses/{aid}/edits")
def put_edits(aid: str, req: EditsReq):
    sess = _analysis_session(aid)
    try:
        sess["edits"] = clean_edits(req.model_dump(), sess["analysis"].result.k)
    except (EditError, TypeError, ValueError) as e:
        raise UploadProblem(str(e) if isinstance(e, EditError) else "These edits are not valid.")
    return analysis_json(aid, sess)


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


def _report_figures(an, data):
    """Classic matplotlib plots for the PDF, following the merges."""
    p = an.params
    remap = np.asarray(data["remap"])
    legend = [(g["index"], g["label"]) for g in data["clusters"]]
    figs = {}
    if p.show_plots_final:
        figs["panels"] = render.fig_to_png(render.fig_panels(
            an.result.bins, remap[an.result.bin_labels], an.result.k, title_suffix="(Clustered)",
            point_size=p.point_size, size_mode=p.size_mode, top_n_chroma=p.top_n_chroma, top_n_achro=p.top_n_achro,
            legend=legend))
    if p.show_plots_initial:
        figs["bins"] = render.fig_to_png(render.fig_panels(
            an.result.bins, None, 0, title_suffix="(Bins)", point_size=p.point_size, size_mode=p.size_mode,
            top_n_chroma=p.top_n_chroma, top_n_achro=p.top_n_achro))
    g = data["clusters"]
    figs["pie"] = render.fig_to_png(render.fig_pie([c["count"] for c in g], [c["rgb"] for c in g],
                                                   [c["label"] for c in g], [c["percent"] for c in g],
                                                   show_labels=p.pie_show_labels))
    return figs


def _download(content, media_type, filename):
    return Response(content, media_type=media_type, headers={"Content-Disposition": f'attachment; filename="{filename}"'})


def outline_mask_png(sess, an):
    """The exact measured area as a PNG, for outlines that a few numbers cannot rebuild (else None)."""
    mode = (sess.get("outline") or {}).get("mode")
    if mode not in ("auto", "mask"):
        return None
    from flaca.io import encode_png
    return encode_png(((an.labels != NOT_ANALYZED) * 255).astype(np.uint8))


@router.get("/api/v1/analyses/{aid}/export.{fmt}")
def api_export(aid: str, fmt: str):
    from flaca import report
    sess = _analysis_session(aid)
    an = sess["analysis"]
    data = analysis_json(aid, sess)
    meta = sess.get("upload_meta") or {}
    stem = os.path.splitext(meta.get("filename") or "")[0][:40] or "analysis"
    stem = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in stem)
    if fmt == "json":
        with cpu_slot():
            mask_png = outline_mask_png(sess, an)
        return _download(json.dumps(report.analysis_export(data, meta, mask_png), indent=1, default=str).encode(),
                         "application/json", f"flaca_{stem}.json")
    if fmt == "csv":
        return _download(report.analysis_csv(data).encode("utf-8-sig"), "text/csv", f"flaca_{stem}.csv")
    with cpu_slot():
        if fmt == "zip":
            return _download(report.masks_zip(an, data, meta, outline_mask_png(sess, an)), "application/zip",
                             f"flaca_{stem}_masks.zip")
        if fmt == "pdf":
            return _download(report.analysis_pdf(an, data, meta, _report_figures(an, data)), "application/pdf",
                             f"flaca_{stem}.pdf")
    return JSONResponse({"error": "not_found", "message": "Unknown export format."}, 404)


@router.get("/api/v1/analyses/{aid}/labels_full.png")
def api_labels_full(aid: str):
    from flaca import report
    sess = _analysis_session(aid)
    an = sess["analysis"]
    data_remap = apply_edits(an.result, sess.get("edits"))[1]
    with cpu_slot():
        png = render.label_map_png(report.label_map_full(an, data_remap))
    return _download(png, "image/png", "flaca_label_map.png")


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
    if meta and meta.get("area_m2"):
        # A texture written by the pre-v2 3D workflow: its total area, in meters, without texel weights
        sess["mesh"] = {"area": meta["area_m2"], "unit": meta.get("unit", "m"), "weighted": False}
        sess["obj_path"] = meta.get("obj_path")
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
