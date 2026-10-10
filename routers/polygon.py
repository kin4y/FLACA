"""The cutting tool: outline an object, replace the background, crop, export, or measure it.

Page: /cut (/polygon_cutter redirects there)
API:  POST /api/v1/uploads/{id}/cut, plus the pre-v2 /api/process_cut_download and
      /api/process_cut_and_store (they take the image in the request).
"""
import json
import os
import uuid
from typing import List

from fastapi import APIRouter, File, Form, Request, UploadFile
from fastapi.responses import JSONResponse, RedirectResponse, Response
from pydantic import BaseModel

from config import TEMP_DIR
from flaca.cutout import cut_polygons, parse_color
from flaca.io import ImageLoadError, encode_png, load_picture
from hosting import SESSIONS, cpu_slot
from routers.uploads import get_picture, get_upload, upload_json
from web import render

router = APIRouter()


@router.get("/cut")
async def cutter_page(request: Request, upload: str = None, back: str = None):
    sess = SESSIONS.get(upload, "upload") if upload else None
    return render(request, "cutter.html", active="cut", upload=upload_json(sess) if sess else None,
                  back=bool(back and sess))


@router.get("/polygon_cutter")
async def legacy_cutter_page():
    return RedirectResponse("/cut", status_code=303)


class CutReq(BaseModel):
    polygons: List[List[List[float]]] = []
    background: str = "255,255,255"
    alpha: bool = True
    crop: bool = False


@router.post("/api/v1/uploads/{uid}/cut")
def cut_upload(uid: str, req: CutReq):
    sess = get_upload(uid)
    with cpu_slot():
        rgb = get_picture(sess).rgb
        out = cut_polygons(rgb, req.polygons, background=parse_color(req.background), export_alpha=req.alpha,
                           crop_to_poly=req.crop)
        png = encode_png(out)
    return Response(png, media_type="image/png",
                    headers={"Content-Disposition": f'attachment; filename="cut_{"alpha" if req.alpha else "flat"}.png"'})


# ------------------------------------------------------------------------------------------ pre-v2 API

def cut_polygons_from_image_bytes(image_bytes: bytes, polygons, background=(255, 255, 255), export_alpha=True,
                                  crop_to_poly=False):
    """Masks the image with the polygons, fills the background (RGB tuple) and optionally crops."""
    rgb = load_picture(image_bytes).rgb
    out = cut_polygons(rgb, polygons, background=background, export_alpha=export_alpha, crop_to_poly=crop_to_poly)
    return encode_png(out), "image/png"


def _parse_meta(meta):
    try:
        m = json.loads(meta)
    except (TypeError, ValueError):
        m = {}
    return m if isinstance(m, dict) else {}


@router.post("/api/process_cut_download")
def process_cut_download(image: UploadFile = File(...), meta: str = Form(...)):
    m = _parse_meta(meta)
    try:
        with cpu_slot():
            b_out, mime = cut_polygons_from_image_bytes(image.file.read(), m.get("polygons", []),
                                                        background=parse_color(m.get("background", "255,255,255")),
                                                        export_alpha=m.get("alpha", True), crop_to_poly=m.get("crop", False))
    except ImageLoadError as e:
        return JSONResponse({"error": "bad_image", "message": str(e)}, 400)
    return Response(b_out, media_type=mime)


@router.post("/api/process_cut_and_store")
def process_cut_and_store(image: UploadFile = File(...), meta: str = Form(...)):
    m = _parse_meta(meta)
    try:
        with cpu_slot():
            b_out, _ = cut_polygons_from_image_bytes(image.file.read(), m.get("polygons", []),
                                                     background=parse_color(m.get("background", "255,255,255")),
                                                     export_alpha=True, crop_to_poly=m.get("crop", False))
    except ImageLoadError as e:
        return JSONResponse({"error": "bad_image", "message": str(e)}, 400)
    fname = f"cut_{uuid.uuid4().hex}.png"
    with open(os.path.join(TEMP_DIR, fname), "wb") as f:
        f.write(b_out)
    return JSONResponse({"filename": fname})
