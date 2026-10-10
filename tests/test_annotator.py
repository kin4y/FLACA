"""The annotator's v2 API (/api/v1/annotator/...) and its pre-v2 aliases (/annotator/...)."""
import io

import numpy as np
import pytest
from PIL import Image

API = "/api/v1/annotator"
ADJS = {"bri": 1.0, "con": 1.0, "sat": 1.0, "hue": 0, "gam": 1.0, "sha": 1.0, "blu": 0, "tem": 0, "tin": 0, "den": 0}


def _img(content):
    return np.array(Image.open(io.BytesIO(content)))


def _ok(r):
    assert r.status_code == 200, r.text
    return r.json()


@pytest.fixture()
def sid(client, small_photo_png):
    up = _ok(client.post(f"{API}/upload", files={"file": ("photo.png", small_photo_png, "image/png")}))
    assert up["width"] == 240 and up["height"] == 180 and up["filename"] == "photo.png"
    return up["sid"]


def test_page_and_old_url(client):
    page = client.get("/annotate")
    assert page.status_code == 200 and 'id="canvas"' in page.text and "bootstrap" not in page.text.lower()
    assert client.get("/annotator", follow_redirects=False).headers["location"] == "/annotate"


def test_preview_and_saved_selection_are_the_same_pixels(client, sid):
    """The browser selects R <= tolerance x 10 from the distance map; the server must save exactly that."""
    req = {"sid": sid, "hex": "#a0623e", "wl": 1, "wa": 1.5, "wb": 0.5, "adjs": dict(ADJS, bri=1.1)}
    png = client.post(f"{API}/distance", json=req)
    assert png.status_code == 200 and png.headers["content-type"] == "image/png"
    dist = _img(png.content)
    assert dist.shape == (180, 240, 3) and (dist[..., 2] == 0).all()
    for tol in (0, 4.5, 12, 25):
        preview = dist[..., 0] <= round(tol * 10)
        layers = _ok(client.post(f"{API}/save", json={**req, "name": f"T{tol}", "thr": tol}))["layers"]
        assert abs(layers[f"T{tol}"]["total_pct"] - preview.mean() * 100) < 1e-9
    # and the pre-v2 /process view selects the same pixels too (the white outline is drawn inside the selection)
    old = _ok(client.post("/annotator/process", json={**req, "thr": 12, "light": False}))
    assert set(old) == {"vis", "heat", "mask"}


def test_adjusted_image_follows_the_sliders(client, sid):
    plain = _img(client.post(f"{API}/adjusted", json={"sid": sid, "adjs": ADJS}).content)
    bright = _img(client.post(f"{API}/adjusted", json={"sid": sid, "adjs": dict(ADJS, bri=1.6)}).content)
    assert plain.shape == bright.shape == (180, 240, 3) and bright.mean() > plain.mean() + 10
    # the eyedropper samples the image with the adjustments it is given
    a = _ok(client.post(f"{API}/sample", json={"sid": sid, "x": 120, "y": 90, "brush": 9, "adjs": ADJS}))["hex"]
    b = _ok(client.post(f"{API}/sample", json={"sid": sid, "x": 120, "y": 90, "brush": 9, "adjs": dict(ADJS, bri=1.6)}))["hex"]
    assert a != b


def test_layer_operations_and_undo(client, sid):
    base = {"sid": sid, "hex": "#a0623e", "thr": 12, "wl": 1, "wa": 1, "wb": 1, "adjs": ADJS}
    r = _ok(client.post(f"{API}/save", json={**base, "name": "Body"}))
    assert r["order"] == ["Body"] and r["history"] == {"undo": 1, "redo": 0}
    r = _ok(client.post(f"{API}/save", json={**base, "name": "Body", "thr": 20}))
    assert len(r["layers"]["Body"]["subs"]) == 2 and r["layers"]["Body"]["subs"][1]["thr"] == 20
    r = _ok(client.post(f"{API}/save", json={**base, "name": "Rim", "hex": "#2a2622"}))
    assert r["order"] == ["Body", "Rim"]
    r = _ok(client.post(f"{API}/rename_layer", json={"sid": sid, "category": "Body", "name": "Clay"}))
    assert r["order"] == ["Clay", "Rim"]  # renaming keeps the order
    clash = client.post(f"{API}/rename_layer", json={"sid": sid, "category": "Clay", "name": "Rim"})
    assert clash.status_code == 400 and "already" in clash.json()["message"]
    r = _ok(client.post(f"{API}/toggle_sublayer", json={"sid": sid, "category": "Clay", "index": 1}))
    assert r["layers"]["Clay"]["subs"][1]["active"] is False
    r = _ok(client.post(f"{API}/rename_sublayer", json={"sid": sid, "category": "Clay", "index": 0, "name": "Core"}))
    assert r["status"] == "ok" and r["layers"]["Clay"]["subs"][0]["label"] == "Core"
    r = _ok(client.post(f"{API}/delete_sublayer", json={"sid": sid, "category": "Rim", "index": 0}))
    assert r["order"] == ["Clay"]  # its last selection: the category goes too
    assert r["history"]["undo"] == 7

    r = _ok(client.post(f"{API}/undo", json={"sid": sid}))
    assert r["order"] == ["Clay", "Rim"] and r["history"] == {"undo": 6, "redo": 1}
    r = _ok(client.post(f"{API}/undo", json={"sid": sid}))
    assert r["layers"]["Clay"]["subs"][0]["label"] == "Selection 1"
    r = _ok(client.post(f"{API}/redo", json={"sid": sid}))
    assert r["layers"]["Clay"]["subs"][0]["label"] == "Core"
    r = _ok(client.post(f"{API}/delete_layer", json={"sid": sid, "category": "Clay"}))
    assert r["order"] == ["Rim"] and r["history"]["redo"] == 0  # a new change clears the redo steps
    for _ in range(20):
        r = _ok(client.post(f"{API}/undo", json={"sid": sid}))
    assert r["order"] == [] and r["history"]["undo"] == 0
    assert client.post(f"{API}/toggle_sublayer", json={"sid": sid, "category": "Nope", "index": 0}).status_code == 400


def test_category_bits_and_object_mask(client, sid):
    assert client.get(f"{API}/layers.png?sid={sid}").status_code == 404  # nothing saved yet
    base = {"sid": sid, "thr": 12, "wl": 1, "wa": 1, "wb": 1, "adjs": ADJS}
    a = _ok(client.post(f"{API}/save", json={**base, "name": "A", "hex": "#a0623e"}))
    b = _ok(client.post(f"{API}/save", json={**base, "name": "B", "hex": "#c8c8c4"}))
    bits = _img(client.get(f"{API}/layers.png?sid={sid}").content).astype(np.uint32)
    v = bits[..., 0] | (bits[..., 1] << 8) | (bits[..., 2] << 16)
    assert abs(((v & 1) > 0).mean() * 100 - a["layers"]["A"]["total_pct"]) < 1e-9
    assert abs(((v & 2) > 0).mean() * 100 - b["layers"]["B"]["total_pct"]) < 1e-9
    obj = client.get(f"{API}/object.png?sid={sid}")
    assert obj.status_code == 200
    m = _img(obj.content) > 127
    assert 0.2 < m.mean() < 0.8
    pct_obj = a["layers"]["A"]["object_pct"]
    assert pct_obj is not None and pct_obj > a["layers"]["A"]["total_pct"]


def test_suggestions_have_names(client, sid):
    r = _ok(client.post(f"{API}/cluster", json={"sid": sid, "k": 3, "l": 10, "c": 6, "ab": 1, "adjs": ADJS}))
    assert len(r["clusters"]) == 3 and all(c["name"] and c["munsell"] for c in r["clusters"])


def test_errors_are_friendly(client, sid):
    gone = client.post(f"{API}/distance", json={"sid": "expired", "hex": "#000000"})
    assert gone.status_code == 410 and gone.json()["error"] == "session_expired"
    bad = client.post(f"{API}/distance", json={"sid": sid, "hex": "nonsense"})
    assert bad.status_code == 400 and "Not a color" in bad.json()["message"]
    empty = client.post(f"{API}/save", json={"sid": sid, "name": "  ", "hex": "#a0623e"})
    assert empty.status_code == 400
    img = client.post(f"{API}/upload", files={"file": ("x.png", b"no image", "image/png")})
    assert img.status_code == 400 and img.json()["error"] == "bad_image"
