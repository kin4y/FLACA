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
from PIL import Image
from pydantic import BaseModel

from flaca.annotate import (ADJ_SPECS, MAX_PREVIEW_TOL, AdjustCache, clean_adjustments, composite, distance_png,
                            hex_to_rgb, layer_bits_png, mask_thumbnail, render_views, sample_color, select,
                            working_copy)
from flaca.color import analyze_histogram, color_histogram, rgb_hex
from flaca.io import ImageLoadError, encode_jpeg, encode_png, open_image, resize_mask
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


def new_session(arr, layers=None, adjs=None, clusters=None, filename="", detect=True, object_mask=None,
                object_message="", **extra):
    """A new annotator session. detect=False keeps `object_mask` (e.g. from a project file) as it is."""
    detection = None
    if detect:
        with cpu_slot():
            object_mask, detection = find_object(arr)
    return SESSIONS.new("annotator", raw_orig=arr, raw_adj=arr, cache=AdjustCache(arr), layers=layers or {},
                        adjs=clean_adjustments(adjs), clusters=clusters or [], last_mask=None, last_hex="#3498db",
                        last_tol=10, last_weights=(1.0, 1.0, 1.0), object_mask=object_mask, detection=detection,
                        object_message=object_message, history={"undo": [], "redo": []}, filename=filename,
                        cluster_params=None, **extra)


def object_info(sess):
    obj = sess.get('object_mask')
    det = sess.get('detection')
    return {"found": obj is not None, "percent_of_image": float(obj.mean() * 100) if obj is not None else None,
            "message": det.message if det is not None else sess.get('object_message', "")}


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


@api.post("/from_upload/{uid}")
def from_upload(uid: str):
    """Starts a session on an upload from the cutter or color analysis; its outline becomes the object."""
    from routers.uploads import get_picture, get_upload, object_mask
    upl = get_upload(uid)
    with cpu_slot():
        pic = get_picture(upl)
        arr = working_copy(Image.fromarray(pic.rgb))
        size = (arr.shape[1], arr.shape[0])
        mask = object_mask(upl)
        if pic.alpha is not None:
            # a transparent cut-out: only the visible pixels are the object
            mask = pic.valid if mask is None else (resize_mask(mask, pic.size) & pic.valid)
        if mask is not None:
            mask = resize_mask(mask, size)
    if mask is None or not mask.any():
        sess = new_session(arr, filename=upl.get("filename", ""))
    else:
        sess = new_session(arr, filename=upl.get("filename", ""), detect=False, object_mask=mask,
                           object_message="Outline from the cutter")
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
        hexval, tol, weights = req.hex.lower(), req.thr, (req.wl, req.wa, req.wb)
        with sess.lock, cpu_slot():
            rgb, dist = sess['cache'].distance(adjs, t_rgb, req.wl, req.wa, req.wb)
            mask = select(dist, req.thr)
            # what was saved is what the page shows: it is the session's current state too
            sess.update(adjs=adjs, raw_adj=rgb, last_hex=hexval, last_tol=tol, last_weights=weights)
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


PROJECT_FORMAT = "flaca-annotator-project"
PROJECT_VERSION = 4.0


def _png_b64(arr):
    return base64.b64encode(encode_png(np.ascontiguousarray(arr))).decode()


def _mask_b64(mask):
    return _png_b64(mask.astype(np.uint8) * 255)


def _decode_png(b64, flags):
    arr = cv2.imdecode(np.frombuffer(base64.b64decode(b64), np.uint8), flags)
    if arr is None:
        raise ValueError("not a PNG")
    return arr


def _decode_mask(b64, shape):
    m = _decode_png(b64, cv2.IMREAD_GRAYSCALE)
    if m.shape != shape:
        raise ValueError("mask size")
    return m > 127


@api.get("/export_project")
def export_project(sid: str = ""):
    """The whole project (format 4.0): the photo (lossless), every selection's mask and settings,
    the object, the adjustments and the last tool settings."""
    from flaca import __version__, git_hash
    from flaca.report import _now
    sess = get_session(sid)
    with sess.lock:
        h, w = sess['raw_orig'].shape[:2]
        categories = []
        for name, layer in sess['layers'].items():
            selections = []
            for s in layer['subs']:
                p = s.get('params') or {}
                wl, wa, wb = (p.get('weights') or (1.0, 1.0, 1.0))[:3]
                selections.append({"label": s['label'], "hex": s['hex'], "tolerance": s['thr'],
                                   "weights": {"L": wl, "a": wa, "b": wb}, "adjustments": p.get('adjustments'),
                                   "active": s['active'], "percent_of_image": s['pct'],
                                   "percent_of_object": object_pct(sess, s['mask']), "mask_png": _mask_b64(s['mask'])})
            categories.append({"name": name, "selections": selections})
        obj = sess.get('object_mask')
        info = object_info(sess)
        lw = sess['last_weights']
        return {
            "format": PROJECT_FORMAT, "version": PROJECT_VERSION,
            "flaca": {"version": __version__, "git": git_hash(), "saved": _now()},
            "image": {"filename": sess.get('filename', ''), "width": w, "height": h, "png": _png_b64(sess['raw_orig'])},
            "object": {"found": obj is not None, "message": info["message"],
                       "mask_png": _mask_b64(obj) if obj is not None else None},
            "adjustments": sess['adjs'],
            "tool": {"hex": sess['last_hex'], "tolerance": sess['last_tol'],
                     "weights": {"L": lw[0], "a": lw[1], "b": lw[2]}},
            "categories": categories,
            "suggestions": {"params": sess.get('cluster_params'), "colors": sess['clusters']},
        }


def _import_v4(data):
    img = data['image']
    arr = np.asarray(open_image(base64.b64decode(img['png']), exif_rotate=False).convert('RGB')).copy()
    shape = arr.shape[:2]
    layers = {}
    for cat in data.get('categories') or []:
        subs = []
        for s in cat['selections']:
            mask = _decode_mask(s['mask_png'], shape)
            wts = s.get('weights') or {}
            params = {"weights": (float(wts.get('L', 1.0)), float(wts.get('a', 1.0)), float(wts.get('b', 1.0)))}
            if s.get('adjustments') is not None:
                params["adjustments"] = clean_adjustments(s['adjustments'])
            subs.append({"mask": mask, "hex": str(s['hex']), "pct": float(mask.mean() * 100),
                         "thr": float(s['tolerance']), "active": bool(s.get('active', True)),
                         "label": str(s.get('label', ''))[:60], "params": params})
        layers[str(cat['name'])[:60]] = {"subs": subs}
    obj = data.get('object') or {}
    obj_mask = _decode_mask(obj['mask_png'], shape) if obj.get('found') and obj.get('mask_png') else None
    sugg = data.get('suggestions') or {}
    sess = new_session(arr, layers, data.get('adjustments'), sugg.get('colors') or [],
                       filename=str(img.get('filename') or '')[:120], detect=False, object_mask=obj_mask,
                       object_message=str(obj.get('message') or ''))
    sess['cluster_params'] = sugg.get('params')
    tool = data.get('tool') or {}
    if tool.get('hex'):
        wts = tool.get('weights') or {}
        sess.update(last_hex=str(tool['hex']), last_tol=float(tool.get('tolerance', 10)),
                    last_weights=(float(wts.get('L', 1.0)), float(wts.get('a', 1.0)), float(wts.get('b', 1.0))))
    return sess


def _import_v3(data):
    """Projects saved before FLACA 2.0 (format 3.0: JPEG photo, layers by name)."""
    arr = np.asarray(open_image(base64.b64decode(data['image_jpg'])).convert('RGB')).copy()
    layers = {}
    for name, l_data in data.get('layers', {}).items():
        subs = []
        for s in l_data['subs']:
            subs.append({"mask": _decode_mask(s['mask_png'], arr.shape[:2]), "hex": s['hex'], "pct": s['pct'],
                         "thr": s['thr'], "active": s.get('active', True), "label": s.get('label', ''),
                         "params": s['params']})
        layers[name] = {"subs": subs}
    return new_session(arr, layers, data.get('adjs', {}), data.get('clusters', []))


@api.post("/import_project")
def import_project(data: dict):
    """Opens a saved project: format 4.0, or 3.0 from FLACA before 2.0."""
    try:
        version = float(data.get('version', 0))
    except (TypeError, ValueError):
        version = 0
    if version >= 5:
        raise AnnotatorError("This project was saved by a newer version of FLACA. Please update FLACA to open it.")
    try:
        sess = _import_v4(data) if data.get('format') == PROJECT_FORMAT or version >= 4 else _import_v3(data)
    except (KeyError, TypeError, ValueError, ImageLoadError, binascii.Error, cv2.error):
        raise AnnotatorError("This file is not a valid FLACA project.")
    lw = sess['last_weights']
    return session_reply(sess, layers=ui_layers(sess), order=list(sess['layers']), clusters=sess["clusters"],
                         adjs=sess['adjs'], history={"undo": 0, "redo": 0},
                         state={"hex": sess['last_hex'], "tolerance": sess['last_tol'], "wl": lw[0], "wa": lw[1],
                                "wb": lw[2]} if version >= 4 else None)
