"""Smoke tests for every route of the web app, through FastAPI's TestClient."""
import base64
import io
import json
import os
import re

import numpy as np
from PIL import Image

from conftest import data_bytes, png_bytes

ADJS = {"bri": 1.0, "con": 1.0, "sat": 1.0, "hue": 0, "gam": 1.0, "sha": 1.0,
        "blu": 0, "tem": 0, "tin": 0, "den": 0}

SQUARE = [[20, 20], [200, 20], [200, 150], [20, 150]]


def _decode_png(content):
    return np.array(Image.open(io.BytesIO(content)))


# ---------------------------------------------------------------- home

def test_home(client):
    r = client.get("/")
    assert r.status_code == 200
    for href in ("/polygon_cutter", "/color_analysis", "/annotator"):
        assert href in r.text


# ---------------------------------------------------------------- polygon cutter

def test_polygon_page(client):
    r = client.get("/polygon_cutter")
    assert r.status_code == 200 and "canvas" in r.text


def _cut(client, img_bytes, **meta):
    meta = {"polygons": [SQUARE], "background": "255,0,0", "alpha": True, "crop": False, **meta}
    return client.post("/api/process_cut_download", files={"image": ("img.png", img_bytes, "image/png")},
                       data={"meta": json.dumps(meta)})


def test_polygon_cut_alpha(client, small_photo_png):
    r = _cut(client, small_photo_png, alpha=True)
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"
    out = _decode_png(r.content)
    assert out.shape == (180, 240, 4)
    assert out[80, 100, 3] == 255 and out[5, 5, 3] == 0


def test_polygon_cut_flat(client, small_photo_png):
    out = _decode_png(_cut(client, small_photo_png, alpha=False).content)
    assert out.shape == (180, 240, 3)
    assert tuple(out[5, 5]) == (255, 0, 0)  # background fill outside the polygon


def test_polygon_cut_crop(client, small_photo_png):
    out = _decode_png(_cut(client, small_photo_png, crop=True).content)
    # inclusive bounding box of the square (181 px) plus 10 px padding on each side
    assert out.shape[:2] == (151, 201)


def test_polygon_cut_and_store(client, small_photo_png):
    r = client.post("/api/process_cut_and_store", files={"image": ("img.png", small_photo_png, "image/png")},
                    data={"meta": json.dumps({"polygons": [SQUARE], "background": "255,255,255"})})
    assert r.status_code == 200
    fname = r.json()["filename"]
    assert os.path.exists(os.path.join("temp_uploads", fname))


# ---------------------------------------------------------------- color analysis

def _analyze(client, files=None, **form):
    data = {"k": "3", "L_thresh": "30", "C_thresh": "0.1", "ab_step": "1.0", "shrink_img": "1"}
    data.update({k: str(v) for k, v in form.items()})
    return client.post("/color_analyze", files=files, data=data, follow_redirects=False)


def test_color_pages(client):
    r = client.get("/color_analysis")
    assert r.status_code == 200 and "ref_image" in r.text
    assert client.post("/color_restore_defaults").status_code == 200
    r = client.get("/color_results/does-not-exist")
    assert r.status_code == 200 and "Expired" in r.text


def test_color_analysis_flow(client, small_photo_png):
    r = _analyze(client, files={"ref_image": ("photo.png", small_photo_png, "image/png")})
    assert r.status_code == 303
    loc = r.headers["location"]
    assert loc.startswith("/color_results/")
    bid = loc.rsplit("/", 1)[1]
    page = client.get(loc)
    assert page.status_code == 200
    assert "C1" in page.text and "C3" in page.text
    pcts = [float(x) for x in re.findall(r"</strong>: ([\d.]+)%", page.text)]
    assert len(pcts) == 3 and abs(sum(pcts) - 100) < 0.5

    r = client.post("/color_visualize", data={"bundle_id": bid, "cluster": "C1"}, follow_redirects=False)
    assert r.status_code == 303
    r = client.post("/color_restart", data={"bundle_id": bid})
    assert r.status_code == 200


def test_color_analysis_from_cut(client, small_photo_png):
    fname = client.post("/api/process_cut_and_store", files={"image": ("img.png", small_photo_png, "image/png")},
                        data={"meta": json.dumps({"polygons": [SQUARE]})}).json()["filename"]
    r = client.get(f"/color_analysis?preprocessed={fname}")
    assert r.status_code == 200 and fname in r.text
    r = _analyze(client, preprocessed_file=fname)
    assert r.status_code == 303 and r.headers["location"].startswith("/color_results/")


def test_color_analysis_without_image(client):
    r = _analyze(client)
    assert r.status_code == 200 and "No valid image" in r.text


# ---------------------------------------------------------------- annotator

def _post(client, path, payload):
    r = client.post(path, json=payload)
    assert r.status_code == 200, r.text
    return r.json()


def test_annotator_flow(client, small_photo_png):
    assert client.get("/annotator").status_code == 200
    up = client.post("/annotator/upload", files={"file": ("p.png", small_photo_png, "image/png")}).json()
    sid = up["sid"]
    assert base64.b64decode(up["image"])[:2] == b"\xff\xd8"  # JPEG preview

    proc = _post(client, "/annotator/process", {"sid": sid, "hex": "#a0623e", "thr": 12, "light": False,
                                                 "wl": 1, "wa": 1, "wb": 1, "adjs": ADJS})
    assert set(proc) >= {"vis", "heat", "mask"}
    adj = dict(ADJS, bri=1.2, hue=10, gam=1.1, blu=1, tem=5, tin=-5, den=3)
    _post(client, "/annotator/process", {"sid": sid, "hex": "#a0623e", "thr": 12, "light": True,
                                         "wl": 1, "wa": 1, "wb": 1, "adjs": adj})
    _post(client, "/annotator/process", {"sid": sid, "hex": "#a0623e", "thr": 12, "light": False,
                                         "wl": 1, "wa": 1, "wb": 1, "adjs": ADJS})

    hexval = _post(client, "/annotator/sample", {"sid": sid, "x": 120, "y": 90, "brush": 9})["hex"]
    assert re.fullmatch(r"#[0-9a-f]{6}", hexval)

    layers = _post(client, "/annotator/save", {"sid": sid, "name": "Body"})["layers"]
    assert len(layers["Body"]["subs"]) == 1
    layers = _post(client, "/annotator/save", {"sid": sid, "name": "Body"})["layers"]
    assert len(layers["Body"]["subs"]) == 2
    layers = _post(client, "/annotator/toggle_sublayer", {"sid": sid, "category": "Body", "index": 0})["layers"]
    assert layers["Body"]["subs"][0]["active"] is False
    _post(client, "/annotator/rename_sublayer", {"sid": sid, "category": "Body", "index": 1, "name": "Rim"})

    clusters = _post(client, "/annotator/cluster", {"sid": sid, "k": 3, "l": 10, "c": 6, "ab": 1})["clusters"]
    assert len(clusters) == 3 and abs(sum(c["percent"] for c in clusters) - 100) < 0.01

    rd = client.get(f"/annotator/report_data?sid={sid}").json()
    assert set(rd) >= {"original", "adjusted", "layers"} and rd["layers"][0]["name"] == "Body"

    pdf = client.get(f"/annotator/report?sid={sid}")
    assert pdf.status_code == 200 and pdf.content[:4] == b"%PDF"

    proj = client.get(f"/annotator/export_project?sid={sid}").json()
    assert proj["layers"]["Body"]["subs"][1]["label"] == "Rim"
    assert len(proj["clusters"]) == 3

    imp = _post(client, "/annotator/import_project", proj)
    assert imp["sid"] != sid
    assert len(imp["layers"]["Body"]["subs"]) == 2
    assert imp["layers"]["Body"]["subs"][0]["active"] is False


# ---------------------------------------------------------------- 3D mesh

QUAD_OBJ = b"""v 0 0 0
v 2 0 0
v 2 1 0
v 0 1 0
vt 0 0
vt 1 0
vt 1 1
vt 0 1
f 1/1 2/2 3/3
f 1/1 3/3 4/4
"""


def test_mesh_flow(client):
    assert client.get("/mesh_upload").status_code == 200
    tex = np.zeros((64, 64, 3), np.uint8)
    tex[:, :32] = (180, 90, 60)
    tex[:, 32:] = (60, 90, 160)
    r = client.post("/api/process_mesh", files={"obj_file": ("quad.obj", QUAD_OBJ, "text/plain"),
                                                "tex_file": ("tex.png", png_bytes(tex), "image/png")},
                    follow_redirects=False)
    assert r.status_code == 303
    loc = r.headers["location"]
    assert loc.startswith("/color_analysis?preprocessed=")
    fname = loc.split("=", 1)[1]
    assert os.path.exists(os.path.join("temp_uploads", fname + ".json"))

    r = _analyze(client, preprocessed_file=fname, k=2)
    assert r.status_code == 303
    loc = r.headers["location"]
    bid = loc.rsplit("/", 1)[1]
    page = client.get(loc).text
    assert "3D Mesh" in page and "m²" in page

    r = client.post("/api/export_mesh_result", data={"bundle_id": bid}, follow_redirects=False)
    assert r.status_code == 303
    viewer = client.get(r.headers["location"])
    assert viewer.status_code == 200 and "OBJLoader" in viewer.text


# ---------------------------------------------------------------- token gate

def test_token_gate_off(client):
    assert client.get("/").status_code == 200


def test_token_gate_on(client, monkeypatch):
    import hosting
    monkeypatch.setattr(hosting, "TOKENS", {"tok-123"})
    r = client.get("/")
    assert r.status_code == 401 and "Access required" in r.text
    assert client.get("/?token=wrong").status_code == 401
    assert client.post("/annotator/process", json={}).status_code == 401
    r = client.get("/?token=tok-123", follow_redirects=False)
    assert r.status_code == 303 and "flaca_token" in r.headers.get("set-cookie", "")
    assert r.headers["location"].rstrip("/").endswith("testserver")
    assert client.get("/").status_code == 200  # the client now sends the cookie
