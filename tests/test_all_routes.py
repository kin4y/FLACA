"""Every route of the app, opened with the token gate on.

The sweep runs real flows (uploads, analyses, the annotator, a 3D model) through every
endpoint and fails if a route of the app was not opened, so a new route cannot be left
out. Without the token every route must be refused.
"""
import json
import re

import pytest

from conftest import data_bytes, png_bytes

TOKEN = "gate-test-token"
SQUARE = [[20, 20], [200, 20], [200, 150], [20, 150]]
ADJS = {"bri": 1.1, "con": 1.0, "sat": 1.0, "hue": 0, "gam": 1.0, "sha": 1.0, "blu": 0, "tem": 0, "tin": 0, "den": 0}


def app_routes(app):
    """(method, path template) of every API route and page in the schema."""
    return {(m.upper(), path) for path, ops in app.openapi()["paths"].items() for m in ops}


def _regex(path):
    parts = re.split(r"(\{[^}]+\})", path)
    return re.compile("^" + "".join("[^/]+" if p.startswith("{") else re.escape(p) for p in parts) + "$")


class Sweep:
    """A TestClient wrapper that records which routes were opened and checks every answer."""

    def __init__(self, client, routes):
        self.client = client
        self.routes = [(m, p, _regex(p)) for m, p in routes]
        self.opened = set()

    def __call__(self, method, url, ok=(200,), **kw):
        kw.setdefault("follow_redirects", False)
        r = self.client.request(method, url, **kw)
        path = url.split("?")[0]
        self.opened |= {(m, p) for m, p, rx in self.routes if m == method and rx.match(path)}
        assert r.status_code != 401, f"{method} {url}: refused although the token was given"
        assert r.status_code < 500, f"{method} {url}: {r.status_code} {r.text[:300]}"
        assert r.status_code in ok, f"{method} {url}: {r.status_code} (expected {ok}) {r.text[:300]}"
        return r


@pytest.fixture()
def gated(app_module, monkeypatch):
    import hosting
    from flaca import smart
    monkeypatch.setattr(hosting, "TOKENS", {TOKEN})
    monkeypatch.setattr(smart, "MODE", "local")  # no model download from the tests
    from fastapi.testclient import TestClient
    with TestClient(app_module.app) as c:
        yield c


def test_every_route_with_the_token(app_module, gated):
    S = Sweep(gated, app_routes(app_module.app))
    REDIRECT = (303,)
    r = S("GET", f"/?token={TOKEN}", ok=REDIRECT)
    assert "flaca_token" in r.headers["set-cookie"]
    photo = data_bytes("sherd_photo.jpg")
    small = png_bytes(__import__("numpy").array(__import__("PIL.Image", fromlist=["Image"]).open(
        __import__("io").BytesIO(photo)).convert("RGB").resize((240, 180))))

    # pages
    for page in ("/", "/color", "/cut", "/annotate", "/mesh", "/docs"):
        assert "Access required" not in S("GET", page).text
    S("GET", "/polygon_cutter", ok=REDIRECT)
    S("GET", "/color_analysis", ok=REDIRECT)
    S("GET", "/annotator", ok=REDIRECT)
    S("GET", "/mesh_upload", ok=REDIRECT)
    S("GET", "/static/css/flaca.css")

    # uploads and the outline
    up = S("POST", "/api/v1/uploads", files={"file": ("p.png", small, "image/png")}).json()
    uid = up["id"]
    S("GET", f"/api/v1/uploads/{uid}")
    S("GET", f"/api/v1/uploads/{uid}/preview")
    S("POST", f"/api/v1/uploads/{uid}/detect", json={"multi": False})
    S("GET", f"/api/v1/uploads/{uid}/mask.png")
    S("GET", f"/api/v1/uploads/{uid}/suggest-k")
    S("PUT", f"/api/v1/uploads/{uid}/scale", json={"x1": 10, "y1": 170, "x2": 110, "y2": 170, "length": 5, "unit": "cm"})
    S("DELETE", f"/api/v1/uploads/{uid}/scale")
    S("GET", "/api/v1/smart/status")
    S("POST", "/api/v1/smart/download", json={})
    S("POST", f"/api/v1/uploads/{uid}/smart", json={"points": [[120, 90, 1]]}, ok=(200, 409))
    S("PUT", f"/api/v1/uploads/{uid}/outline", json={"mode": "polygons", "polygons": [SQUARE]})
    S("POST", f"/api/v1/annotator/from_upload/{uid}")
    S("PUT", f"/api/v1/uploads/{uid}/outline", json={"mode": "auto"})

    # the cutter
    S("GET", f"/cut?upload={uid}")
    S("POST", f"/api/v1/uploads/{uid}/cut", json={"polygons": [SQUARE], "background": "0,0,0", "alpha": False, "crop": True})
    meta = {"meta": json.dumps({"polygons": [SQUARE]})}
    S("POST", "/api/process_cut_download", files={"image": ("p.png", small, "image/png")}, data=meta)
    fname = S("POST", "/api/process_cut_and_store", files={"image": ("p.png", small, "image/png")}, data=meta).json()["filename"]
    S("GET", f"/color_analysis?preprocessed={fname}", ok=REDIRECT)

    # color analysis, results, downloads, edits, reproduce
    S("GET", f"/color/check/{uid}")
    a = S("POST", "/api/v1/analyses", json={"upload_id": uid, "params": {"k": 3, "texture": True}}).json()
    aid = a["id"]
    S("GET", a["url"])
    S("GET", f"/api/v1/analyses/{aid}")
    S("PUT", f"/api/v1/analyses/{aid}/edits", json={"names": {"0": "Slip"}, "merges": [[1, 2]], "hidden": []})
    for asset in ("photo.jpg", "labels.png", "texture.png", "labels_full.png", "charts/panels.png", "charts/bins.png",
                  "charts/pie.png", "export.csv", "export.zip", "export.pdf"):
        S("GET", f"/api/v1/analyses/{aid}/{asset}")
    export = S("GET", f"/api/v1/analyses/{aid}/export.json").json()
    again = S("POST", "/api/v1/analyses/reproduce", json={"upload_id": uid, "reproduce": export}).json()
    S("GET", again["url"])
    S("GET", f"/mesh/view/{aid}", ok=(404,))           # a photo has no 3D model
    S("GET", f"/api/v1/analyses/{aid}/model.obj", ok=(404,))

    # the pre-v2 color URLs
    legacy = S("POST", "/color_analyze", files={"ref_image": ("p.png", small, "image/png")}, data={"k": "3"}, ok=REDIRECT)
    laid = legacy.headers["location"].rsplit("/", 1)[1]
    S("GET", f"/color_results/{laid}", ok=REDIRECT)
    S("POST", "/color_visualize", data={"bundle_id": laid, "cluster": "C1"}, ok=REDIRECT)
    S("POST", "/color_restart", data={"bundle_id": laid}, ok=REDIRECT)
    S("POST", "/color_restore_defaults", ok=REDIRECT)

    # the 3D model
    import test_mesh
    files = {"obj_file": ("two.obj", test_mesh.TWO_SQUARES_OBJ, "text/plain"),
             "tex_file": ("t.png", test_mesh._texture_png(), "image/png")}
    m = S("POST", "/api/v1/meshes", files=files, data={"unit": "cm"}).json()
    S("POST", "/api/process_mesh", files=files, ok=REDIRECT)
    maid = S("POST", "/api/v1/analyses", json={"upload_id": m["id"], "params": {"k": 2}}).json()["id"]
    S("GET", f"/mesh/view/{maid}")
    S("GET", f"/view_mesh/{maid}", ok=REDIRECT)
    S("POST", "/api/export_mesh_result", data={"bundle_id": maid}, ok=REDIRECT)
    S("GET", f"/api/v1/analyses/{maid}/model.obj")
    S("PUT", f"/api/v1/analyses/{maid}/mesh", json={"unit": "mm"})

    # the annotator (v2 API; the pre-v2 /annotator/... aliases are the same functions)
    A = "/api/v1/annotator"
    sid = S("POST", f"{A}/upload", files={"file": ("p.png", small, "image/png")}).json()["sid"]
    tool = {"sid": sid, "hex": "#a0623e", "wl": 1, "wa": 1, "wb": 1, "adjs": ADJS}
    S("POST", f"{A}/adjusted", json={"sid": sid, "adjs": ADJS})
    S("POST", f"{A}/distance", json=tool)
    S("POST", f"{A}/process", json={**tool, "thr": 12, "light": False})
    S("GET", f"{A}/object.png?sid={sid}")
    S("POST", f"{A}/sample", json={"sid": sid, "x": 120, "y": 90, "brush": 9, "adjs": ADJS})
    S("POST", f"{A}/save", json={**tool, "name": "Body", "thr": 12})
    S("POST", f"{A}/save", json={**tool, "name": "Body", "thr": 6})
    S("GET", f"{A}/layers.png?sid={sid}")
    S("GET", f"{A}/layers?sid={sid}")
    S("POST", f"{A}/toggle_sublayer", json={"sid": sid, "category": "Body", "index": 1})
    S("POST", f"{A}/rename_sublayer", json={"sid": sid, "category": "Body", "index": 0, "name": "Core"})
    S("POST", f"{A}/rename_layer", json={"sid": sid, "category": "Body", "name": "Clay"})
    S("POST", f"{A}/delete_sublayer", json={"sid": sid, "category": "Clay", "index": 1})
    S("POST", f"{A}/undo", json={"sid": sid})
    S("POST", f"{A}/redo", json={"sid": sid})
    S("POST", f"{A}/cluster", json={"sid": sid, "k": 3, "l": 10, "c": 6, "ab": 1})
    S("GET", f"{A}/report_data?sid={sid}")
    S("GET", f"{A}/report?sid={sid}")
    project = S("GET", f"{A}/export_project?sid={sid}").json()
    S("POST", f"{A}/import_project", json=project)
    S("POST", f"{A}/delete_layer", json={"sid": sid, "category": "Clay"})
    for alias in ("/annotator/layers", "/annotator/export_project"):
        S("GET", f"{alias}?sid={sid}")

    missing = sorted(set(app_routes(app_module.app)) - S.opened)
    assert not missing, f"routes the sweep did not open: {missing}"


def test_every_route_without_the_token(app_module, gated):
    """The gate stands before every route: pages get the token page, API callers JSON."""
    for method, path in sorted(app_routes(app_module.app)):
        url = re.sub(r"\{[^}]+\}", "x", path)
        r = gated.request(method, url, follow_redirects=False)
        assert r.status_code == 401, f"{method} {url} -> {r.status_code}"
        if url.startswith("/api/"):
            assert r.json()["error"] == "unauthorized"
        else:
            assert "Access required" in r.text
    for url in ("/static/css/flaca.css", "/annotator/layers", "/docs"):
        assert gated.get(url).status_code == 401
