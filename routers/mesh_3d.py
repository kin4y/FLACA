"""The 3D model workflow: 1 upload a textured model -> 2 check -> 3 results -> colors on the model.

Steps 2 and 3 are the color analysis pages; the texture is analyzed where the model
uses it, and every texel is weighted by the surface it covers (flaca/mesh.py).

Pages: /mesh (upload), /mesh/view/{analysis}
API:   POST /api/v1/meshes, GET /api/v1/analyses/{id}/model.obj, PUT /api/v1/analyses/{id}/mesh
The pre-v2 URLs (/mesh_upload, /api/process_mesh, /api/export_mesh_result, /view_mesh/...) still work.
"""
import hashlib
import logging
import os
import shutil
import uuid

import numpy as np
from fastapi import APIRouter, File, Form, Request, UploadFile
from fastapi.responses import FileResponse, RedirectResponse
from pydantic import BaseModel

from config import TEMP_DIR
from flaca.io import ImageLoadError, encode_png, open_image
from flaca.mesh import UNITS_MM, MeshError, load_mesh, texel_weights
from flaca.sessions import SessionExpired
from hosting import SESSIONS, cpu_slot
from routers.color import analysis_json
from routers.uploads import UploadProblem, new_upload, upload_json
from web import error_page, render

router = APIRouter()
log = logging.getLogger("flaca.mesh")

UNIT_NAMES = {"m": "meter", "cm": "centimeter", "mm": "millimeter"}


@router.get("/mesh")
async def mesh_page(request: Request):
    return render(request, "mesh_upload.html", active="mesh", units=UNIT_NAMES)


@router.get("/mesh_upload")
async def legacy_mesh_page():
    return RedirectResponse("/mesh", status_code=303)


def _store(upload, prefix, ext):
    path = os.path.join(TEMP_DIR, f"{prefix}_{uuid.uuid4().hex}{ext}")
    with open(path, "wb") as f:
        shutil.copyfileobj(upload.file, f)
    return path


def _remove(*paths):
    for p in paths:
        try:
            if p:
                os.remove(p)
        except OSError:
            pass


def create_mesh_upload(obj_file, tex_file, unit="m"):
    """Reads a model and its texture into an upload session for the color analysis.

    The stored texture gets an alpha channel, so only texels the model uses are
    analyzed. The session keeps each texel's surface area (texel_weights) for the
    area results, and the model file for the 3D view.
    """
    if unit not in UNITS_MM:
        raise UploadProblem("Choose the unit of the model: m, cm or mm.")
    obj_path = _store(obj_file, "model", ".obj")
    tex_path = None
    try:
        with cpu_slot():
            mesh = load_mesh(obj_path)
            tex = np.array(open_image(tex_file.file, exif_rotate=False).convert("RGBA"))
            h, w = tex.shape[:2]
            weights, covered = texel_weights(mesh, w, h)
            if not covered.any():
                raise MeshError("The model's texture coordinates do not touch the texture.")
            tex[..., 3] = np.where(covered, 255, 0).astype(np.uint8)
            png = encode_png(tex)
            del tex
        tex_path = os.path.join(TEMP_DIR, f"texture_{uuid.uuid4().hex}.png")
        with open(tex_path, "wb") as f:
            f.write(png)
        info = {"area": float(mesh.area), "unit": unit, "weighted": True, "faces": int(len(mesh.faces)),
                "texture": [int(w), int(h)], "model_name": os.path.basename(obj_file.filename or "model.obj")[:120]}
        with cpu_slot():
            sess = new_upload(tex_path, hashlib.sha256(png).hexdigest(), tex_file.filename or "texture.png",
                              mesh=info, texel_weights=weights, obj_path=obj_path)
    except (MeshError, ImageLoadError) as e:
        _remove(obj_path, tex_path)
        raise UploadProblem(str(e))
    except Exception:
        _remove(obj_path, tex_path)
        log.exception("mesh processing failed")
        raise UploadProblem("The model or its texture could not be processed.")
    sess.add_file(obj_path)
    if sess["has_alpha"]:
        sess["outline"] = {"mode": "alpha"}
    return sess


@router.post("/api/v1/meshes")
def create_mesh(obj_file: UploadFile = File(...), tex_file: UploadFile = File(...), unit: str = Form("m")):
    sess = create_mesh_upload(obj_file, tex_file, unit)
    return {**upload_json(sess), "url": f"/color/check/{sess.id}"}


@router.post("/api/process_mesh")
def process_mesh(request: Request, obj_file: UploadFile = File(...), tex_file: UploadFile = File(...),
                 unit: str = Form("m")):
    """The pre-v2 form post (it had no unit field: meters, as before)."""
    try:
        sess = create_mesh_upload(obj_file, tex_file, unit)
    except UploadProblem as e:
        return error_page(request, "The 3D model could not be used", e.message, 400, "/mesh", "Try again")
    return RedirectResponse(f"/color/check/{sess.id}", status_code=303)


# ------------------------------------------------------------------------------------------ viewer

def _mesh_session(aid):
    sess = SESSIONS.get(aid, "color")
    if sess is None:
        raise SessionExpired(aid)
    if not sess.get("mesh") or not sess.get("obj_path") or not os.path.isfile(sess["obj_path"]):
        raise UploadProblem("This analysis has no 3D model.", 404)
    return sess


@router.get("/mesh/view/{aid}")
async def mesh_view(request: Request, aid: str):
    sess = SESSIONS.get(aid, "color")
    if sess is None:
        return error_page(request, "These results have expired",
                          "Results are kept for a limited time. Please upload the model again.", 410, "/mesh",
                          "Upload a model")
    if not sess.get("mesh") or not sess.get("obj_path") or not os.path.isfile(sess["obj_path"]):
        return error_page(request, "No 3D model", "This analysis did not come from a 3D model.", 404,
                          f"/color/results/{aid}", "Back to the results")
    return render(request, "mesh_view.html", active="mesh", aid=aid)


@router.get("/view_mesh/{aid}")
async def legacy_view_mesh(aid: str):
    return RedirectResponse(f"/mesh/view/{aid}", status_code=303)


@router.post("/api/export_mesh_result")
async def legacy_export_mesh_result(bundle_id: str = Form(...)):
    """Pre-v2: rendered one texture file per color. The viewer now draws them itself."""
    return RedirectResponse(f"/mesh/view/{bundle_id}", status_code=303)


@router.get("/api/v1/analyses/{aid}/model.obj")
def model_obj(aid: str):
    sess = _mesh_session(aid)
    return FileResponse(sess["obj_path"], media_type="text/plain; charset=utf-8",
                        headers={"Cache-Control": "private, max-age=3600"})


class MeshReq(BaseModel):
    unit: str


@router.put("/api/v1/analyses/{aid}/mesh")
def set_mesh_unit(aid: str, req: MeshReq):
    """Changes what one model unit is (areas follow; nothing is recomputed)."""
    sess = SESSIONS.get(aid, "color")
    if sess is None:
        raise SessionExpired(aid)
    if not sess.get("mesh"):
        raise UploadProblem("This analysis has no 3D model.", 404)
    if req.unit not in UNITS_MM:
        raise UploadProblem("The unit must be m, cm or mm.")
    sess["mesh"] = {**sess["mesh"], "unit": req.unit}
    up = SESSIONS.get(sess.get("upload_id"), "upload")
    if up is not None and up.get("mesh"):
        up["mesh"] = {**up["mesh"], "unit": req.unit}
    return analysis_json(aid, sess)
