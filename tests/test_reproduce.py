"""The "Reproduce" block of a color analysis' JSON export re-creates the same result."""
import hashlib

import pytest

from conftest import data_bytes

CLUSTER_FIELDS = ("index", "label", "members", "name", "auto_name", "munsell", "hex", "rgb", "lab", "count",
                  "percent", "hidden", "percent_of_object")
PARAMS = {"k": 5, "weight_L": 0.5, "exclude_edge_px": 6, "smooth_size": 6, "random_seed": 7}
EDITS = {"names": {"0": "Slip"}, "merges": [[1, 2]], "hidden": [3]}
SQUARE = [[40, 30], [420, 40], [400, 320], [60, 330]]


def _fresh_caches():
    """The analysis caches would hand back the first result: recompute everything."""
    from flaca import pipeline
    from routers import uploads
    pipeline._RESULTS.clear()
    pipeline._PREPARED.clear()
    uploads._PICTURES.clear()


def _upload(client, name):
    r = client.post("/api/v1/uploads", files={"file": (name, data_bytes(name), "application/octet-stream")})
    assert r.status_code == 200, r.text
    return r.json()


def _summary(data):
    return {"clusters": [{k: c[k] for k in CLUSTER_FIELDS} for c in data["clusters"]], "total": data["total"],
            "object_pixels": data["object_pixels"], "excluded": data["excluded"], "params": data["params"],
            "edits": data["edits"], "notes": data["notes"]}


def _analysis_with_export(client, name, outline, params=PARAMS):
    up = _upload(client, name)
    if outline in ("auto", "auto_multi"):
        det = client.post(f"/api/v1/uploads/{up['id']}/detect", json={"multi": outline == "auto_multi"}).json()
        assert det["outline"]["mode"] == "auto"
    elif outline == "polygons":
        client.put(f"/api/v1/uploads/{up['id']}/outline", json={"mode": "polygons", "polygons": [SQUARE]})
    aid = client.post("/api/v1/analyses", json={"upload_id": up["id"], "params": params}).json()["id"]
    r = client.put(f"/api/v1/analyses/{aid}/edits", json=EDITS)
    assert r.status_code == 200, r.text
    original = client.get(f"/api/v1/analyses/{aid}").json()
    export = client.get(f"/api/v1/analyses/{aid}/export.json").json()
    return original, export


def _repeat(client, name, block, settings_only=False):
    _fresh_caches()
    up = _upload(client, name)
    r = client.post("/api/v1/analyses/reproduce", json={"upload_id": up["id"], "reproduce": block,
                                                        "settings_only": settings_only})
    assert r.status_code == 200, r.text
    assert r.json()["url"] == f"/color/results/{r.json()['id']}"
    return client.get(f"/api/v1/analyses/{r.json()['id']}").json()


@pytest.mark.parametrize("name,outline", [
    ("sherd_photo.jpg", "auto"),          # automatic detection
    ("sherd_photo.jpg", "auto_multi"),    # ... with "several objects"
    ("sherd_photo.jpg", "polygons"),      # drawn by hand
    ("noise_stains.png", "none"),         # whole image
    ("wall_cut_alpha.png", "alpha"),      # a cut-out with a transparent background
])
def test_reproduce_block_recreates_the_result(client, name, outline):
    original, export = _analysis_with_export(client, name, outline)
    block = export["reproduce"]
    assert block["image_sha256"] == hashlib.sha256(data_bytes(name)).hexdigest()
    assert block["params"] == original["params"] and block["edits"] == original["edits"]
    assert ("mask_png" in block["outline"]) == outline.startswith("auto")
    again = _repeat(client, name, block)
    assert _summary(again) == _summary(original)


def test_automatic_outline_is_found_again_without_the_mask(client):
    """Older exports have no outline mask: the detection runs again and finds the same outline."""
    original, export = _analysis_with_export(client, "sherd_photo.jpg", "auto")
    block = export["reproduce"]
    del block["outline"]["mask_png"]
    again = _repeat(client, "sherd_photo.jpg", block)
    assert again["outline"]["mode"] == "auto"
    assert _summary(again) == _summary(original)


def test_reduced_resolution_and_chained_repeats(client):
    """shrink_img < 1, and repeating the repeat (its outline is then the saved mask)."""
    original, export = _analysis_with_export(client, "sherd_photo.jpg", "auto", dict(PARAMS, shrink_img=0.5))
    again = _repeat(client, "sherd_photo.jpg", export)  # the whole export works too
    assert again["outline"]["mode"] == "mask"
    assert _summary(again) == _summary(original)
    export2 = client.get(f"/api/v1/analyses/{again['id']}/export.json").json()
    third = _repeat(client, "sherd_photo.jpg", export2["reproduce"])
    assert _summary(third) == _summary(original)


def test_another_image_needs_settings_only(client):
    _, export = _analysis_with_export(client, "sherd_photo.jpg", "polygons")
    up = _upload(client, "noise_stains.png")
    r = client.post("/api/v1/analyses/reproduce", json={"upload_id": up["id"], "reproduce": export["reproduce"]})
    assert r.status_code == 409 and "another image" in r.json()["message"]
    other = _repeat(client, "noise_stains.png", export["reproduce"], settings_only=True)
    assert other["params"] == export["reproduce"]["params"] and other["outline"]["mode"] == "none"
    assert not other["edits"]["merges"]
    bad = client.post("/api/v1/analyses/reproduce", json={"upload_id": up["id"], "reproduce": {"hello": 1}})
    assert bad.status_code == 400


def test_pdf_report_still_renders_with_the_reproduce_section(client):
    original, _ = _analysis_with_export(client, "sherd_photo.jpg", "auto")
    pdf = client.get(f"/api/v1/analyses/{original['id']}/export.pdf")
    assert pdf.status_code == 200 and pdf.content[:4] == b"%PDF" and len(pdf.content) < 3_000_000
