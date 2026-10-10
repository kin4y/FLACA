"""Uploads shared by the tools, and everything about the object's outline.

An upload is a session ("upload" kind) holding the stored file and what the
user decided about it: the detected or edited outline and an optional scale.
The color analysis, the polygon cutter and the 3D workflow all start from one.
"""
import hashlib
import logging
import math
import os
import uuid
from typing import List, Optional

import numpy as np
from fastapi import APIRouter, File, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel

from config import TEMP_DIR
from flaca import smart
from flaca.cache import LRU, file_digest
from flaca.cutout import polygon_mask
from flaca.io import ImageLoadError, encode_jpeg, encode_png, fit_size, load_picture, resize_mask, resize_rgb
from flaca.pipeline import PREVIEW_MP
from flaca.sessions import SessionExpired
from flaca.shape import Detection, detect_object, mask_polygons
from hosting import SESSIONS, cpu_slot

router = APIRouter()
log = logging.getLogger("flaca.uploads")

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp", ".bmp", ".heic", ".heif", ".gif"}
_PICTURES = LRU(4)  # (digest, shrink) -> Picture


class UploadProblem(Exception):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.message, self.status = message, status


def get_picture(sess, shrink_img=1.0):
    key = (sess["digest"], shrink_img)
    pic = _PICTURES.get(key)
    if pic is None:
        pic = _PICTURES.put(key, load_picture(sess["path"], shrink_img=shrink_img))
    return pic


def get_upload(uid):
    sess = SESSIONS.get(uid, "upload")
    if sess is None:
        raise SessionExpired(uid)
    return sess


def save_file(fileobj, filename):
    """Stores an uploaded file under a random name; returns (path, sha256)."""
    ext = os.path.splitext(filename or "")[1].lower()[:10]
    if ext not in IMAGE_EXTS:
        ext = ".img"
    path = os.path.join(TEMP_DIR, f"{uuid.uuid4().hex}{ext}")
    h = hashlib.sha256()
    with open(path, "wb") as f:
        for block in iter(lambda: fileobj.read(1 << 20), b""):
            h.update(block)
            f.write(block)
    return path, h.hexdigest()


def new_upload(path, digest, filename="", **extra):
    """Creates an upload session for a stored image file (validates that it is an image)."""
    pic = _PICTURES.get((digest, 1.0))
    if pic is None:
        pic = load_picture(path)
        _PICTURES.put((digest, 1.0), pic)
    w, h = pic.size
    sess = SESSIONS.new("upload", path=path, digest=digest, filename=os.path.basename(filename or "")[:120],
                        width=w, height=h, has_alpha=pic.alpha is not None and bool((pic.alpha == 0).any()),
                        outline={"mode": "none"}, detection=None, scale=None, **extra)
    sess.add_file(path)
    return sess


def upload_json(sess):
    return {"id": sess.id, "width": sess["width"], "height": sess["height"], "has_alpha": sess["has_alpha"],
            "filename": sess["filename"], "preview_url": f"/api/v1/uploads/{sess.id}/preview",
            "outline": outline_json(sess), "scale": sess.get("scale"), "mesh": sess.get("mesh")}


def outline_json(sess):
    o = sess["outline"]
    d = sess.get("detection")
    out = {"mode": o["mode"], "polygons": o.get("polygons") or (d.polygons if d and o["mode"] == "auto" else [])}
    if d is not None:
        out["detection"] = d.to_json()
    for key in ("multi", "points", "source"):
        if key in o:
            out[key] = o[key]
    return out


def restore_outline(sess, outline, mask=None):
    """Sets the outline an earlier analysis used (see /api/v1/analyses/reproduce).

    With `mask` (the exact analyzed area of that analysis) the result is the same however the
    outline was made; without it the outline is made again the same way.
    """
    mode = (outline or {}).get("mode") or "none"
    if mask is not None:
        polys = mask_polygons(mask, mask.shape[1] / sess["width"])
        sess["outline"] = {"mode": "mask", "polygons": polys, "source": "an earlier analysis"}
        sess["outline_mask"] = mask
    elif mode == "polygons":
        polys = [p for p in outline.get("polygons") or [] if len(p) >= 3]
        if not polys:
            raise UploadProblem("The saved outline has no polygons.")
        sess["outline"] = {"mode": "polygons", "polygons": polys}
    elif mode == "auto":
        if outline.get("detection") == "smart":
            raise UploadProblem("This outline was made with smart selection and needs the outline mask, "
                                "which this file does not contain.")
        pic = get_picture(sess)
        det = detect_object(pic.rgb, pic.alpha if sess["has_alpha"] else None, multi=bool(outline.get("multi")))
        if det.method == "none":
            raise UploadProblem("The object could not be found again in this image.")
        sess["detection"] = det
        sess["outline"] = {"mode": "auto", "multi": bool(outline.get("multi"))}
    else:  # "alpha" or "none": the whole (visible) image
        sess["outline"] = {"mode": "alpha" if sess["has_alpha"] else "none"}


# ------------------------------------------------------------------------------------------ uploads

@router.post("/api/v1/uploads")
def create_upload(file: UploadFile = File(...)):
    path, digest = save_file(file.file, file.filename)
    try:
        with cpu_slot():
            sess = new_upload(path, digest, file.filename)
    except ImageLoadError as e:
        os.remove(path)
        raise UploadProblem(str(e))
    if sess["has_alpha"]:
        # A cut-out image: its transparent background is the outline
        sess["outline"] = {"mode": "alpha"}
    return upload_json(sess)


@router.get("/api/v1/uploads/{uid}")
def get_upload_info(uid: str):
    return upload_json(get_upload(uid))


@router.get("/api/v1/uploads/{uid}/preview")
def upload_preview(uid: str):
    sess = get_upload(uid)
    with sess.lock:
        if "preview" not in sess:
            with cpu_slot():
                pic = get_picture(sess)
                size, _ = fit_size(*pic.size, PREVIEW_MP)
                rgb = resize_rgb(pic.rgb, size, pic.alpha)
                if sess["has_alpha"]:
                    alpha = (resize_mask(pic.alpha > 0, size) * 255).astype(np.uint8)
                    sess["preview"] = (encode_png(np.dstack([rgb, alpha])), "image/png", size)
                else:
                    sess["preview"] = (encode_jpeg(rgb, 90), "image/jpeg", size)
    data, mime, _ = sess["preview"]
    return Response(data, media_type=mime, headers={"Cache-Control": "private, max-age=3600"})


# ------------------------------------------------------------------------------------------ outline

class DetectReq(BaseModel):
    multi: bool = False


@router.post("/api/v1/uploads/{uid}/detect")
def detect(uid: str, req: DetectReq = DetectReq()):
    sess = get_upload(uid)
    with sess.lock, cpu_slot():
        pic = get_picture(sess)
        det = detect_object(pic.rgb, pic.alpha if sess["has_alpha"] else None, multi=req.multi)
    sess["detection"] = det
    sess["detect_multi"] = bool(req.multi)
    if det.method == "none":
        sess["outline"] = {"mode": "none"}
    elif det.method == "alpha":
        sess["outline"] = {"mode": "alpha"}
    else:
        sess["outline"] = {"mode": "auto", "multi": bool(req.multi)}
    return upload_json(sess)


class OutlineReq(BaseModel):
    mode: str                       # "polygons" (edited), "auto" (the detection), "none" (whole image)
    polygons: Optional[List[List[List[float]]]] = None


@router.put("/api/v1/uploads/{uid}/outline")
def set_outline(uid: str, req: OutlineReq):
    sess = get_upload(uid)
    if req.mode == "polygons":
        polys = [p for p in (req.polygons or []) if len(p) >= 3]
        if not polys:
            raise UploadProblem("Draw at least one outline with three or more points.")
        sess["outline"] = {"mode": "polygons", "polygons": polys}
    elif req.mode == "auto":
        if sess.get("detection") is None or sess["detection"].method == "none":
            raise UploadProblem("There is no detected outline to use.")
        sess["outline"] = {"mode": "auto", "multi": bool(sess.get("detect_multi"))}
    elif req.mode == "none":
        sess["outline"] = {"mode": "alpha" if sess["has_alpha"] else "none"}
    else:
        raise UploadProblem("Unknown outline mode.")
    return upload_json(sess)


def object_mask(sess):
    """Bool mask of the chosen outline (full resolution, except a "mask" outline: see below), or None
    for the whole image.

    (Transparent pixels are never analyzed, so an "alpha" outline needs no mask.)
    """
    o = sess["outline"]
    pic = get_picture(sess)
    if o["mode"] == "polygons":
        return polygon_mask((pic.size[1], pic.size[0]), o["polygons"]) > 0
    if o["mode"] == "auto" and sess.get("detection") is not None:
        det = sess["detection"]
        cached = sess.get("_full_mask")
        if cached is None or cached[0] is not det:
            sess["_full_mask"] = (det, det.full_mask(pic.size, rgb=pic.rgb))
        return sess["_full_mask"][1]
    if o["mode"] == "mask" and sess.get("outline_mask") is not None:
        # as saved, at the resolution of the analysis it came from: the pipeline fits masks to its
        # own resolution, so a mask of an analysis with shrink_img < 1 is used without resampling
        return sess["outline_mask"]
    return None


@router.get("/api/v1/uploads/{uid}/mask.png")
def mask_png(uid: str):
    """The chosen analysis area at preview resolution (255 = analyzed)."""
    sess = get_upload(uid)
    with sess.lock, cpu_slot():
        pic = get_picture(sess)
        size, _ = fit_size(*pic.size, PREVIEW_MP)
        m = object_mask(sess)
        if m is None:
            m = pic.valid
        small = resize_mask(m, size)
    return Response(encode_png((small * 255).astype(np.uint8)), media_type="image/png")


@router.get("/api/v1/uploads/{uid}/suggest-k")
def suggest(uid: str):
    """"We found about N distinct colors": a suggested k for the current outline."""
    from flaca.color import make_bins
    from flaca.params import DEFAULTS
    from flaca.pipeline import get_prepared
    from flaca.suggest import suggest_k
    sess = get_upload(uid)
    with sess.lock, cpu_slot():
        pic = get_picture(sess)
        prep = get_prepared(pic, sess["digest"])
        m = object_mask(sess)
        valid = pic.valid if m is None else (pic.valid & resize_mask(m, pic.size))
        inv = prep.inverse[valid.reshape(-1)]
        if inv.size == 0:
            raise UploadProblem("The outline contains no pixels.")
        cnt = np.bincount(inv, minlength=len(prep.colors))
        keep = cnt > 0
        bins = make_bins(prep.lab[keep], cnt[keep], DEFAULTS.L_thresh, DEFAULTS.C_thresh, DEFAULTS.ab_step)
        res = suggest_k(bins, DEFAULTS.weights)
    return res


# ------------------------------------------------------------------------------------------ scale

class ScaleReq(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float
    length: float
    unit: str = "mm"


@router.put("/api/v1/uploads/{uid}/scale")
def set_scale(uid: str, req: ScaleReq):
    sess = get_upload(uid)
    if sess.get("mesh"):
        raise UploadProblem("This is the texture of a 3D model: its areas come from the model, not from a scale.")
    px = math.hypot(req.x2 - req.x1, req.y2 - req.y1)
    mm = req.length * {"mm": 1.0, "cm": 10.0, "m": 1000.0, "in": 25.4}.get(req.unit, 0)
    if px < 5 or mm <= 0:
        raise UploadProblem("Draw a longer line along the scale bar and enter its length.")
    sess["scale"] = {"px_per_mm": px / mm, "line": [req.x1, req.y1, req.x2, req.y2], "length": req.length,
                     "unit": req.unit}
    return upload_json(sess)


@router.delete("/api/v1/uploads/{uid}/scale")
def clear_scale(uid: str):
    sess = get_upload(uid)
    sess["scale"] = None
    return upload_json(sess)


# ------------------------------------------------------------------------------------------ smart selection

@router.get("/api/v1/smart/status")
def smart_status():
    return smart.status()


@router.post("/api/v1/smart/download")
def smart_download():
    return smart.start_download()


class SmartReq(BaseModel):
    points: List[List[float]]       # [[x, y, 1 = object | 0 = background], ...] in image pixels


@router.post("/api/v1/uploads/{uid}/smart")
def smart_select(uid: str, req: SmartReq):
    sess = get_upload(uid)
    st = smart.status()
    if not st["ready"]:
        raise UploadProblem("Smart selection is not ready yet.", 409)
    with sess.lock, cpu_slot():
        pic = get_picture(sess)
        size, s = fit_size(*pic.size, PREVIEW_MP)
        si = sess.get("_smart")
        if si is None:
            si = sess["_smart"] = smart.SmartImage(resize_rgb(pic.rgb, size, pic.alpha))
        pts = [[x * s, y * s, 1 if lab > 0 else 0] for x, y, lab in req.points]
        if len(pts) <= 1:
            si.reset()
        mask, iou = si.predict(pts)
        if pic.alpha is not None:
            mask &= resize_mask(pic.alpha > 0, size)
    polys = mask_polygons(mask, s)
    det = Detection(mask, polys, s, "smart", float(mask.mean()), "high" if iou > 0.85 else "medium",
                    "Smart selection: click more points to refine (right-click or Alt-click marks background).",
                    n_objects=len(polys))
    sess["detection"] = det
    sess["outline"] = {"mode": "auto", "points": [[float(x), float(y), 1 if lab > 0 else 0] for x, y, lab in req.points]}
    return upload_json(sess)
