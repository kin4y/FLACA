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
    for href in ("/color", "/annotate", "/cut", "/mesh"):
        assert f'href="{href}"' in r.text
    for img in ("home_measure.jpg", "home_mark.jpg", "home_cut.jpg"):
        assert client.get(f"/static/img/{img}").status_code == 200


def test_old_urls_redirect(client):
    for old, new in [("/polygon_cutter", "/cut"), ("/color_analysis", "/color"), ("/annotator", "/annotate"),
                     ("/mesh_upload", "/mesh"), ("/color_results/abc", "/color/results/abc"),
                     ("/view_mesh/abc", "/mesh/view/abc")]:
        r = client.get(old, follow_redirects=False)
        assert r.status_code in (301, 302, 303, 307, 308) and r.headers["location"] == new, old
    for page in ("/color", "/annotate", "/cut", "/mesh"):
        assert client.get(page).status_code == 200


# ---------------------------------------------------------------- error pages

def test_not_found(client):
    page = client.get("/does-not-exist")
    assert page.status_code == 404 and "Page not found" in page.text and 'href="/color"' in page.text
    assert "text/html" in page.headers["content-type"]
    api = client.get("/api/v1/does-not-exist")
    assert api.status_code == 404 and api.json()["error"] == "not_found"
    assert client.get("/static/nope.css").status_code == 404
    wrong = client.get("/api/v1/analyses")  # POST only
    assert wrong.status_code == 405 and wrong.json()["error"] == "method_not_allowed"


def test_unexpected_errors_are_friendly(app_module, monkeypatch, caplog):
    from fastapi.testclient import TestClient
    import routers.color
    import routers.uploads

    def boom(*a, **k):
        raise RuntimeError("secret internal detail")
    monkeypatch.setattr(routers.color, "render_page", boom)
    monkeypatch.setattr(routers.uploads, "get_upload", boom)
    with TestClient(app_module.app, raise_server_exceptions=False) as c:
        page = c.get("/color")
        assert page.status_code == 500 and "Something went wrong" in page.text
        assert "secret" not in page.text and "Traceback" not in page.text
        api = c.get("/api/v1/uploads/whatever")
        assert api.status_code == 500 and api.json()["error"] == "server_error"
        assert "secret" not in api.text
    assert "secret internal detail" in caplog.text  # the details are in the server log


# ---------------------------------------------------------------- polygon cutter

def test_polygon_page(client):
    r = client.get("/polygon_cutter")  # redirects to /cut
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
    """The pre-v2 form post, which still analyzes right away."""
    data = {"k": "3", "L_thresh": "30", "C_thresh": "0.1", "ab_step": "1.0", "shrink_img": "1"}
    data.update({k: str(v) for k, v in form.items()})
    return client.post("/color_analyze", files=files, data=data, follow_redirects=False)


def _result_pcts(html):
    return [float(x) for x in re.findall(r'<span class="pct">([\d.]+)%</span>', html)]


def test_color_pages(client):
    r = client.get("/color")
    assert r.status_code == 200 and "dropzone" in r.text
    # pre-v2 URLs redirect to the new pages
    r = client.get("/color_analysis", follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/color"
    r = client.post("/color_restore_defaults", follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/color"
    r = client.get("/color_results/does-not-exist")
    assert r.status_code == 410 and "expired" in r.text
    assert client.get("/color/check/does-not-exist").status_code == 410


def test_color_analysis_flow(client, small_photo_png):
    """Upload -> detect -> suggest k -> analyze -> results, through the JSON API."""
    up = client.post("/api/v1/uploads", files={"file": ("photo.png", small_photo_png, "image/png")}).json()
    assert up["width"] == 240 and up["height"] == 180 and not up["has_alpha"]
    assert client.get(f"/color/check/{up['id']}").status_code == 200
    prev = client.get(up["preview_url"])
    assert prev.status_code == 200 and prev.headers["content-type"] == "image/jpeg"
    det = client.post(f"/api/v1/uploads/{up['id']}/detect", json={}).json()
    assert det["outline"]["mode"] == "auto" and det["outline"]["polygons"]
    assert det["outline"]["detection"]["confidence"] in ("high", "medium")
    sk = client.get(f"/api/v1/uploads/{up['id']}/suggest-k").json()
    assert 2 <= sk["k"] <= 10 and len(sk["curve"]) == 9
    mask = _decode_png(client.get(f"/api/v1/uploads/{up['id']}/mask.png").content)
    assert 0.2 < (mask > 0).mean() < 0.7
    r = client.post("/api/v1/analyses", json={"upload_id": up["id"], "params": {"k": 3}}).json()
    page = client.get(r["url"])
    assert page.status_code == 200 and "C1" in page.text and "C3" in page.text
    data = client.get(f"/api/v1/analyses/{r['id']}").json()
    assert len(data["clusters"]) == 3 and abs(sum(c["percent"] for c in data["clusters"]) - 100) < 1e-6
    assert data["outline"]["mode"] == "auto" and data["shape"]["area_px"] > 0
    assert data["object_pixels"] < 240 * 180
    assert all(c["name"] and c["munsell"] for c in data["clusters"])
    # the whole image instead of the outline
    client.put(f"/api/v1/uploads/{up['id']}/outline", json={"mode": "none"})
    whole = client.post("/api/v1/analyses", json={"upload_id": up["id"], "params": {"k": 3}}).json()
    assert client.get(f"/api/v1/analyses/{whole['id']}").json()["object_pixels"] == 240 * 180
    # an edited outline
    poly = [[20, 20], [200, 20], [200, 150], [20, 150]]
    o = client.put(f"/api/v1/uploads/{up['id']}/outline", json={"mode": "polygons", "polygons": [poly]}).json()
    assert o["outline"]["mode"] == "polygons"
    own = client.post("/api/v1/analyses", json={"upload_id": up["id"], "params": {"k": 3}}).json()
    assert client.get(f"/api/v1/analyses/{own['id']}").json()["object_pixels"] == 181 * 131  # boundary included
    bad = client.post("/api/v1/analyses", json={"upload_id": up["id"], "params": {"k": 0}})
    assert bad.status_code == 400 and "between 1 and" in bad.json()["message"]


def test_legacy_color_form_still_works(client, small_photo_png):
    r = _analyze(client, files={"ref_image": ("photo.png", small_photo_png, "image/png")})
    assert r.status_code == 303
    loc = r.headers["location"]
    assert loc.startswith("/color/results/")
    aid = loc.rsplit("/", 1)[1]
    page = client.get(loc)
    assert page.status_code == 200
    pcts = _result_pcts(page.text)
    assert len(pcts) == 3 and abs(sum(pcts) - 100) < 0.5
    assert client.get(f"/color_results/{aid}", follow_redirects=False).headers["location"] == loc
    r = client.post("/color_visualize", data={"bundle_id": aid, "cluster": "C1"}, follow_redirects=False)
    assert r.status_code == 303
    r = client.post("/color_restart", data={"bundle_id": aid}, follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"].startswith("/color/check/")


def test_color_analysis_from_cut(client, small_photo_png):
    fname = client.post("/api/process_cut_and_store", files={"image": ("img.png", small_photo_png, "image/png")},
                        data={"meta": json.dumps({"polygons": [SQUARE]})}).json()["filename"]
    r = client.get(f"/color_analysis?preprocessed={fname}", follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"].startswith("/color/check/")
    uid = r.headers["location"].rsplit("/", 1)[1]
    info = client.get(f"/api/v1/uploads/{uid}").json()
    assert info["has_alpha"] and info["outline"]["mode"] == "alpha"
    r = _analyze(client, preprocessed_file=fname)
    assert r.status_code == 303 and r.headers["location"].startswith("/color/results/")
    aid = r.headers["location"].rsplit("/", 1)[1]
    assert client.get(f"/api/v1/analyses/{aid}").json()["total"] == 181 * 131


def test_color_analysis_without_image(client):
    r = _analyze(client)
    assert r.status_code == 400 and "No valid image" in r.text


def test_upload_errors(client):
    r = client.post("/api/v1/uploads", files={"file": ("x.jpg", b"not an image", "image/jpeg")})
    assert r.status_code == 400 and "not an image" in r.json()["message"]
    assert client.get("/api/v1/uploads/nope").status_code == 410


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
    assert proj["format"] == "flaca-annotator-project" and proj["version"] == 4.0
    assert proj["categories"][0]["name"] == "Body" and proj["categories"][0]["selections"][1]["label"] == "Rim"
    assert len(proj["suggestions"]["colors"]) == 3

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
    """The pre-v2 form post: model + texture -> step 2 -> results -> 3D viewer."""
    assert client.get("/mesh").status_code == 200
    tex = np.zeros((64, 64, 3), np.uint8)
    tex[:, :32] = (180, 90, 60)
    tex[:, 32:] = (60, 90, 160)
    r = client.post("/api/process_mesh", files={"obj_file": ("quad.obj", QUAD_OBJ, "text/plain"),
                                                "tex_file": ("tex.png", png_bytes(tex), "image/png")},
                    follow_redirects=False)
    assert r.status_code == 303
    loc = r.headers["location"]
    assert loc.startswith("/color/check/")
    uid = loc.rsplit("/", 1)[1]
    info = client.get(f"/api/v1/uploads/{uid}").json()
    assert info["mesh"]["unit"] == "m" and info["mesh"]["area"] == 2.0  # no unit field: meters, as before v2

    aid = client.post("/api/v1/analyses", json={"upload_id": uid, "params": {"k": 2}}).json()["id"]
    data = client.get(f"/api/v1/analyses/{aid}").json()
    assert data["mesh"]["area"] > 0 and data["mesh"]["weighted"]
    assert abs(sum(c["area_mesh"] for c in data["clusters"]) - data["mesh"]["area"]) < 1e-5

    r = client.post("/api/export_mesh_result", data={"bundle_id": aid}, follow_redirects=False)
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
