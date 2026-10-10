"""Mark colors by hand (the annotator).

Pick a color (type it, or sample it from the photo), see every pixel within a
tolerance of it, and save these selections into named categories (layers) made of
toggleable, renamable sub-selections. Layer operations can be undone.

Page: /annotate (/annotator redirects there)
API:  /api/v1/annotator/... (`api` below); the pre-v2 /annotator/... URLs are the same endpoints.

The page draws its views itself: it gets the adjusted photo (/adjusted) and a
distance map (/distance) once per color or adjustment change, and thresholds the
distances in the browser, so the tolerance slider needs no server call.
"""
import base64
import binascii
import time
from typing import Optional

import cv2
import numpy as np
from fastapi import APIRouter, File, Request, UploadFile
from fastapi.responses import JSONResponse, RedirectResponse, Response
from pydantic import BaseModel

from flaca.annotate import (ADJ_SPECS, MAX_PREVIEW_TOL, AdjustCache, clean_adjustments, composite, distance_png,
                            hex_to_rgb, layer_bits_png, mask_thumbnail, render_views, sample_color, select,
                            working_copy)
from flaca.color import analyze_histogram, color_histogram, rgb_hex
from flaca.io import ImageLoadError, encode_jpeg, encode_png, open_image
from flaca.names import name_clusters
from flaca.params import DEFAULTS, ColorParams, ParamError
from flaca.report import annotator_pdf
from flaca.sessions import SessionExpired
from flaca.shape import detect_object
from hosting import SESSIONS, cpu_slot
from web import render

pages = APIRouter()
api = APIRouter()

HISTORY_LIMIT = 100


@pages.get("/annotate")
async def annotate_page(request: Request):
    return render(request, "annotate.html", active="annotate", adjustments=ADJ_SPECS,
                  defaults={"k": 5, "L_thresh": DEFAULTS.L_thresh, "C_thresh": DEFAULTS.C_thresh, "ab_step": 1.0,
                            "max_tol": int(MAX_PREVIEW_TOL)})


@pages.get("/annotator")
async def legacy_annotator_page():
    return RedirectResponse("/annotate", status_code=303)


# ------------------------------------------------------------------------------------------ requests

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


class AdjustReq(SidReq):
    adjs: dict = {}


class DistanceReq(AdjustReq):
    hex: str = "#3498db"
    wl: float = 1.0
    wa: float = 1.0
    wb: float = 1.0


class SaveReq(SidReq):
    name: str
    # The selection to save. Without hex: the last one /process computed (pre-v2 behavior).
    hex: Optional[str] = None
    thr: float = 10.0
    wl: float = 1.0
    wa: float = 1.0
    wb: float = 1.0
    adjs: Optional[dict] = None


class SubReq(SidReq):
    category: str
    index: int


class RenameReq(SubReq):
    name: str = ""


class CategoryReq(SidReq):
    category: str


class RenameCategoryReq(CategoryReq):
    name: str


class SampleReq(SidReq):
    x: float
    y: float
    brush: float = 15
    adjs: Optional[dict] = None


class ClusterReq(SidReq):
    k: int = 5
    l: float = 10.0
    c: float = 6.0
    ab: float = 1.0
    adjs: Optional[dict] = None


class AnnotatorError(Exception):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.message, self.status = message, status


# ------------------------------------------------------------------------------------------ helpers

def get_session(sid):
    sess = SESSIONS.get(sid, "annotator")
    if sess is None:
        raise SessionExpired(sid)
    return sess


def to_b64_jpg(img):
    return base64.b64encode(encode_jpeg(img, 95)).decode()


def to_b64_png(arr):
    return base64.b64encode(encode_png(arr)).decode()


def _rgb(hexstr):
    try:
        return hex_to_rgb(hexstr)
    except ValueError as e:
        raise AnnotatorError(str(e))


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
    """{name: {...}} as before v2, each with a small mask picture."""
    out = {}
    shape = sess['raw_orig'].shape[:2]
    for name, layer in sess['layers'].items():
        comp = composite(layer)
        if comp is None:
            comp = np.zeros(shape, bool)
        out[name] = {"total_pct": float(comp.mean() * 100), "object_pct": object_pct(sess, comp),
                     "mask": base64.b64encode(mask_thumbnail(comp)).decode(),
                     "color": layer['subs'][0]['hex'] if layer['subs'] else "#888888",
                     "subs": [sub_meta(s, sess) for s in layer['subs']]}
    return out


def layers_reply(sess, **extra):
    layers = ui_layers(sess)
    hist = sess['history']
    return {"layers": layers, "order": list(layers), "history": {"undo": len(hist['undo']), "redo": len(hist['redo'])},
            **extra}


def _snapshot(sess):
    return [(name, [dict(s) for s in layer['subs']]) for name, layer in sess['layers'].items()]


def _restore(sess, snap):
    sess['layers'] = {name: {"subs": [dict(s) for s in subs]} for name, subs in snap}


def remember(sess):
    """Call before changing the layers: the change can then be undone."""
    hist = sess['history']
    hist['undo'].append(_snapshot(sess))
    del hist['undo'][:-HISTORY_LIMIT]
    hist['redo'].clear()


def find_object(arr):
    """The object's mask for object-relative percentages (None if no separate object is found)."""
    det = detect_object(arr)
    if det.method == "none" or det.coverage > 0.97:
        return None, det
    return det.full_mask((arr.shape[1], arr.shape[0]), rgb=arr), det


def new_session(arr, layers=None, adjs=None, clusters=None, filename="", object_mask=None, detection=None):
    if object_mask is None and detection is None:
        with cpu_slot():
            object_mask, detection = find_object(arr)
    return SESSIONS.new("annotator", raw_orig=arr, raw_adj=arr, cache=AdjustCache(arr), layers=layers or {},
                        adjs=clean_adjustments(adjs), clusters=clusters or [], last_mask=None, last_hex="#3498db",
                        last_tol=10, last_weights=(1.0, 1.0, 1.0), object_mask=object_mask, detection=detection,
                        history={"undo": [], "redo": []}, filename=filename, cluster_params=None)


def object_info(sess):
    obj = sess.get('object_mask')
    det = sess.get('detection')
    return {"found": obj is not None, "percent_of_image": float(obj.mean() * 100) if obj is not None else None,
            "message": det.message if det is not None else ""}


def session_reply(sess, **extra):
    h, w = sess['raw_orig'].shape[:2]
    return {"sid": sess.id, "image": to_b64_jpg(sess['raw_orig']), "width": w, "height": h,
            "filename": sess.get('filename', ''), "object": object_info(sess), **extra}


def _adjusted(sess, adjs):
    """The adjusted image for these adjustments (cached); also the session's current one."""
    adjs = clean_adjustments(adjs)
    with sess.lock, cpu_slot():
        rgb, _ = sess['cache'].adjusted(adjs)
        sess['adjs'] = adjs
        sess['raw_adj'] = rgb
    return rgb


# ------------------------------------------------------------------------------------------ image and views

@api.post("/upload")
def upload(file: UploadFile = File(...)):
    try:
        with cpu_slot():
            arr = working_copy(open_image(file.file.read()))
    except ImageLoadError as e:
        return JSONResponse({"error": "bad_image", "message": str(e)}, 400)
    sess = new_session(arr, filename=(file.filename or "")[:120])
    return session_reply(sess)


@api.post("/process")
def process(req: ProcessReq, response: Response):
    """The pre-v2 views, rendered on the server (the page now draws them itself from /distance)."""
    t0 = time.perf_counter()
    sess = get_session(req.sid)
    t_rgb = _rgb(req.hex)
    adjs = clean_adjustments(req.adjs)
    with sess.lock, cpu_slot():
        sess['adjs'] = adjs
        adj, dist = sess['cache'].distance(adjs, t_rgb, req.wl, req.wa, req.wb)
        sess['raw_adj'] = adj
        mask = select(dist, req.thr)
        sess.update({"last_mask": mask, "last_hex": req.hex, "last_tol": req.thr,
                     "last_weights": (req.wl, req.wa, req.wb)})
        vis, heat, iso = render_views(adj, dist, mask, t_rgb, req.light)
        out = {"vis": to_b64_jpg(vis), "heat": to_b64_jpg(heat), "mask": to_b64_jpg(iso)}
    response.headers["Server-Timing"] = f"process;dur={(time.perf_counter() - t0) * 1000:.1f}"
    return out


@api.post("/adjusted")
def adjusted_image(req: AdjustReq):
    """The photo with the adjustments applied (JPEG)."""
    t0 = time.perf_counter()
    rgb = _adjusted(get_session(req.sid), req.adjs)
    return Response(encode_jpeg(rgb, 92), media_type="image/jpeg",
                    headers={"Server-Timing": f"adjusted;dur={(time.perf_counter() - t0) * 1000:.1f}"})


@api.post("/distance")
def distance(req: DistanceReq):
    """Every pixel's color distance to the target color, as a PNG (see flaca.annotate.distance_png)."""
    t0 = time.perf_counter()
    sess = get_session(req.sid)
    t_rgb = _rgb(req.hex)
    adjs = clean_adjustments(req.adjs)
    with sess.lock, cpu_slot():
        rgb, dist = sess['cache'].distance(adjs, t_rgb, req.wl, req.wa, req.wb)
        sess.update(adjs=adjs, raw_adj=rgb, last_hex=req.hex, last_weights=(req.wl, req.wa, req.wb))
        png = distance_png(dist)
    return Response(png, media_type="image/png",
                    headers={"Server-Timing": f"distance;dur={(time.perf_counter() - t0) * 1000:.1f}"})


@api.get("/object.png")
def object_png(sid: str = ""):
    """The detected object (255 inside), for percentages relative to it."""
    obj = get_session(sid).get('object_mask')
    if obj is None:
        return JSONResponse({"error": "not_found", "message": "No separate object was found in this image."}, 404)
    return Response(encode_png(obj.astype(np.uint8) * 255), media_type="image/png")


@api.get("/layers.png")
def layers_png(sid: str = ""):
    """The active selections of every category, one bit per category (see flaca.annotate.layer_bits_png)."""
    sess = get_session(sid)
    with sess.lock:
        masks = [composite(layer) for layer in sess['layers'].values()]
    try:
        png = layer_bits_png(masks)
    except ValueError:
        return JSONResponse({"error": "not_found", "message": "There are no saved selections yet."}, 404)
    return Response(png, media_type="image/png", headers={"Cache-Control": "no-store"})


@api.post("/sample")
def sample(req: SampleReq):
    sess = get_session(req.sid)
    rgb = _adjusted(sess, req.adjs) if req.adjs is not None else sess['raw_adj']
    c = sample_color(rgb, int(round(req.x)), int(round(req.y)), req.brush)
    if c is None:
        return {"hex": sess['last_hex']}
    return {"hex": rgb_hex(c)}


# ------------------------------------------------------------------------------------------ categories (layers)

@api.post("/save")
def save_layer(req: SaveReq):
    sess = get_session(req.sid)
    name = req.name.strip()[:60]
    if not name:
        raise AnnotatorError("Enter a name for the category.")
    if req.hex is not None:
        t_rgb = _rgb(req.hex)
        adjs = clean_adjustments(req.adjs if req.adjs is not None else sess['adjs'])
        with sess.lock, cpu_slot():
            _, dist = sess['cache'].distance(adjs, t_rgb, req.wl, req.wa, req.wb)
            mask = select(dist, req.thr)
        hexval, tol, weights = req.hex.lower(), req.thr, (req.wl, req.wa, req.wb)
        params = {"weights": weights, "adjustments": adjs}
    else:
        mask = sess['last_mask']
        if mask is None:
            raise AnnotatorError("Pick a color first, then save the selection.")
        hexval, tol, weights = sess['last_hex'], sess['last_tol'], sess['last_weights']
        params = {"weights": weights}
    with sess.lock:
        remember(sess)
        subs = sess['layers'].setdefault(name, {"subs": []})['subs']
        subs.append({"mask": mask, "hex": hexval, "pct": float(mask.mean() * 100), "thr": tol,
                     "active": True, "label": f"Selection {len(subs) + 1}", "params": params})
        return layers_reply(sess)


def _sub(sess, category, index):
    layer = sess['layers'].get(category)
    if layer is None or not 0 <= index < len(layer['subs']):
        raise AnnotatorError("This selection no longer exists.")
    return layer['subs'][index]


@api.post("/toggle_sublayer")
def toggle_sub(req: SubReq):
    sess = get_session(req.sid)
    with sess.lock:
        _sub(sess, req.category, req.index)
        remember(sess)
        s = _sub(sess, req.category, req.index)
        s['active'] = not s['active']
        return layers_reply(sess)


@api.post("/rename_sublayer")
def rename_sub(req: RenameReq):
    sess = get_session(req.sid)
    with sess.lock:
        if _sub(sess, req.category, req.index)['label'] == req.name[:60]:
            return layers_reply(sess, status="ok")
        remember(sess)
        _sub(sess, req.category, req.index)['label'] = req.name[:60]
        return layers_reply(sess, status="ok")


@api.post("/delete_sublayer")
def delete_sub(req: SubReq):
    sess = get_session(req.sid)
    with sess.lock:
        _sub(sess, req.category, req.index)
        remember(sess)
        subs = sess['layers'][req.category]['subs']
        subs.pop(req.index)
        if not subs:
            del sess['layers'][req.category]
        return layers_reply(sess)


@api.post("/rename_layer")
def rename_layer(req: RenameCategoryReq):
    sess = get_session(req.sid)
    new = req.name.strip()[:60]
    if not new:
        raise AnnotatorError("Enter a name for the category.")
    with sess.lock:
        if req.category not in sess['layers']:
            raise AnnotatorError("This category no longer exists.")
        if new == req.category:
            return layers_reply(sess)
        if new in sess['layers']:
            raise AnnotatorError(f"There is already a category called “{new}”.")
        remember(sess)
        sess['layers'] = {(new if k == req.category else k): v for k, v in sess['layers'].items()}
        return layers_reply(sess)


@api.post("/delete_layer")
def delete_layer(req: CategoryReq):
    sess = get_session(req.sid)
    with sess.lock:
        if req.category not in sess['layers']:
            raise AnnotatorError("This category no longer exists.")
        remember(sess)
        del sess['layers'][req.category]
        return layers_reply(sess)


@api.post("/undo")
def undo(req: SidReq):
    sess = get_session(req.sid)
    with sess.lock:
        hist = sess['history']
        if hist['undo']:
            hist['redo'].append(_snapshot(sess))
            _restore(sess, hist['undo'].pop())
        return layers_reply(sess)


@api.post("/redo")
def redo(req: SidReq):
    sess = get_session(req.sid)
    with sess.lock:
        hist = sess['history']
        if hist['redo']:
            hist['undo'].append(_snapshot(sess))
            _restore(sess, hist['redo'].pop())
        return layers_reply(sess)


@api.get("/layers")
def get_layers(sid: str = ""):
    sess = get_session(sid)
    with sess.lock:
        return layers_reply(sess)


# ------------------------------------------------------------------------------------------ color suggestions

@api.post("/cluster")
def cluster(req: ClusterReq):
    sess = get_session(req.sid)
    try:
        params = ColorParams(k=req.k, L_thresh=req.l, C_thresh=req.c, ab_step=req.ab, weight_L=0, weight_a=1,
                             weight_b=1, weight_C=0, weight_h=0, random_seed=42).validate()
    except ParamError as e:
        raise AnnotatorError(str(e))
    rgb = _adjusted(sess, req.adjs) if req.adjs is not None else sess['raw_adj']
    with cpu_slot():
        res = analyze_histogram(color_histogram(rgb.reshape(-1, 3), keep_inverse=False), params)
        name_clusters(res)
    results = [{"label": c.label, "percent": c.percent, "hex": c.hex, "name": c.name, "munsell": c.munsell}
               for c in res.clusters]
    sess['clusters'] = results
    sess['cluster_params'] = {"k": req.k, "L_thresh": req.l, "C_thresh": req.c, "ab_step": req.ab}
    return {"clusters": results, "notes": res.warnings}


# ------------------------------------------------------------------------------------------ report and project

@api.get("/report_data")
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
            "layers": layers, "object": object_info(sess)}


@api.get("/report")
def report(sid: str = ""):
    sess = get_session(sid)
    with sess.lock, cpu_slot():
        pdf = annotator_pdf(sess, composite)
    return Response(pdf, media_type="application/pdf", headers={"Content-Disposition": "attachment;filename=report.pdf"})


@api.get("/export_project")
def export_project(sid: str = ""):
    sess = get_session(sid)
    layers_export = {}
    for name, data in sess['layers'].items():
        layers_export[name] = {"subs": [dict(sub_meta(s), mask_png=to_b64_png((s['mask'] * 255).astype(np.uint8)))
                                        for s in data['subs']]}
    return {"version": 3.0, "image_jpg": to_b64_jpg(sess['raw_orig']), "layers": layers_export,
            "adjs": sess['adjs'], "clusters": sess['clusters']}


@api.post("/import_project")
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
    return session_reply(sess, layers=ui_layers(sess), order=list(sess['layers']), clusters=sess["clusters"],
                         adjs=sess['adjs'], history={"undo": 0, "redo": 0})
