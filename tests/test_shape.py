"""Phase 3: shape detection and the shape-aware extras."""
import numpy as np
import pytest

import synth
from flaca import io as fio
from flaca.params import ColorParams
from flaca.pipeline import analyze_picture
from flaca.regions import EDGE, GLARE, majority_smooth, region_stats, superpixels
from flaca.shape import detect_object, shape_descriptors
from conftest import png_bytes


def iou(a, b):
    return (a & b).sum() / max(1, (a | b).sum())


@pytest.fixture(scope="module")
def sherd():
    return synth.sherd_photo(1200, 900, seed=21)


@pytest.mark.parametrize("bg", [(196, 196, 192), (245, 244, 240), (150, 120, 90)])
def test_detects_the_sherd(bg):
    rgb, truth = synth.sherd_photo(1200, 900, seed=21, background=bg)
    d = detect_object(rgb)
    assert d.method == "grabcut" and d.confidence in ("high", "medium")
    assert iou(d.full_mask((1200, 900), rgb=rgb), truth) > 0.99
    assert len(d.polygons) == 1 and len(d.polygons[0]) >= 8


def test_dark_band_on_dark_cloth_is_joined():
    rgb, truth = synth.sherd_photo(1200, 900, seed=21, background=(40, 40, 45))
    d = detect_object(rgb)
    assert iou(d.full_mask((1200, 900), rgb=rgb), truth) > 0.98
    assert "joined" in d.message and d.confidence != "high"


def test_several_objects():
    a, ma = synth.sherd_photo(700, 700, seed=3)
    b, mb = synth.sherd_photo(700, 700, seed=9)
    rgb, truth = np.hstack([a, b]), np.hstack([ma, mb])
    single = detect_object(rgb)
    assert single.n_objects == 1 and "1 more object" in single.message
    multi = detect_object(rgb, multi=True)
    assert multi.n_objects == 2 and iou(multi.full_mask((1400, 700), rgb=rgb), truth) > 0.98


def test_no_object_on_a_plain_surface():
    d = detect_object(synth.plaster_photo(800, 600))
    assert d.method == "none" and d.polygons == [] and "whole image" in d.message


def test_alpha_is_the_outline():
    rgba = synth.flat_two_color_alpha()
    d = detect_object(rgba[..., :3], rgba[..., 3])
    assert d.method == "alpha" and d.confidence == "high"
    assert iou(d.full_mask((300, 200)), rgba[..., 3] > 0) > 0.99


def test_shape_descriptors_of_a_disc():
    yy, xx = np.mgrid[0:400, 0:400]
    disc = (xx - 200) ** 2 + (yy - 200) ** 2 <= 100 ** 2
    s = shape_descriptors(disc, px_per_mm=10)
    assert abs(s["circularity"] - 1) < 0.1 and abs(s["solidity"] - 1) < 0.02
    assert abs(s["equivalent_diameter_px"] - 200) < 2 and abs(s["aspect_ratio"] - 1) < 0.02
    assert abs(s["area_cm2"] - np.pi * 10 ** 2 / 100) < 0.05  # r = 10 mm
    half = shape_descriptors(disc[::2, ::2], pixel_scale=2.0)
    assert abs(half["area_px"] - s["area_px"]) / s["area_px"] < 0.02


def test_exclusions_are_counted_and_labeled(sherd):
    rgb, truth = sherd
    pic = fio.picture_from_array(rgb)
    plain = analyze_picture(pic, ColorParams(k=4), object_mask=truth)
    assert plain.excluded == {} and plain.result.total == truth.sum()
    ring = analyze_picture(pic, ColorParams(k=4, exclude_edge_px=8), object_mask=truth)
    n_ring = ring.excluded["edge ring"]
    assert ring.result.total + n_ring == truth.sum()
    assert (ring.labels == EDGE).sum() == n_ring
    # the ring hugs the outline: every ring pixel is within 8 px of the background
    import cv2
    dist = cv2.distanceTransform(truth.astype(np.uint8), cv2.DIST_L2, 3)
    assert dist[ring.labels == EDGE].max() <= 8.5
    # glare: a white blob on the sherd is left out
    glare_img = rgb.copy()
    glare_img[400:430, 500:560] = (250, 250, 248)
    g = analyze_picture(fio.picture_from_array(glare_img), ColorParams(k=4, exclude_glare=True), object_mask=truth)
    assert g.excluded["glare"] >= 30 * 60 and (g.labels[400:430, 500:560] == GLARE).all()


def test_speckle_cleanup_removes_salt_and_pepper():
    rng = np.random.default_rng(0)
    img = np.zeros((300, 400, 3), np.uint8)
    img[:, :200] = (180, 90, 60)
    img[:, 200:] = (60, 90, 170)
    specks = rng.random((300, 400)) < 0.03
    img[specks] = (230, 230, 60)
    pic = fio.picture_from_array(img)
    raw = analyze_picture(pic, ColorParams(k=3))
    clean = analyze_picture(pic, ColorParams(k=3, smooth_size=12))
    small = sorted(c.percent for c in raw.clusters)[0]
    assert 2 < small < 4  # the yellow specks are their own color group
    assert sorted(c.percent for c in clean.clusters)[0] < 0.5
    assert abs(sum(c.percent for c in clean.clusters) - 100) < 1e-6


def test_region_stats_tell_one_stain_from_many_spots():
    lab = np.full((200, 200), 0, np.uint8)
    lab[20:80, 20:80] = 1                       # one big stain
    rng = np.random.default_rng(1)
    for y, x in rng.integers(10, 190, (40, 2)):
        lab[y:y + 3, x:x + 3] = 2               # many small spots
    st = {s["cluster"]: s for s in region_stats(lab, 3)}
    assert st[1]["patches"] == 1 and st[1]["pattern"] == "one main area"
    assert st[2]["patches"] >= 30 and st[2]["pattern"] == "scattered spots"
    assert st[2]["spread"] > st[1]["spread"]


def test_texture_groups_split_smooth_from_rough():
    import cv2
    rng = np.random.default_rng(1)
    h, w = 600, 800
    img = np.full((h, w, 3), (150, 110, 80), np.float32)
    rough = cv2.GaussianBlur(rng.normal(0, 22, (h, w // 2)).astype(np.float32), (0, 0), 1.0) * 1.6
    img[:, w // 2:] += rough[..., None]
    img = np.clip(img, 0, 255).astype(np.uint8)
    an = analyze_picture(fio.picture_from_array(img), ColorParams(k=2, texture=True, texture_k=2))
    t = an.texture
    assert [g["name"] for g in t.groups] == ["smoother", "rougher"]
    tl = t.labels_small
    left, right = tl[:, : tl.shape[1] // 2 - 8], tl[:, tl.shape[1] // 2 + 8:]
    assert (left == 0).mean() > 0.95 and (right == 1).mean() > 0.95
    assert sum(sum(r) for r in t.cross) == an.result.total


def test_suggested_k_and_names(sherd):
    from flaca.color import make_bins
    from flaca.names import color_name, munsell
    from flaca.pipeline import prepare
    from flaca.suggest import suggest_k
    rgb, truth = sherd
    prep = prepare(fio.picture_from_array(rgb))
    cnt = np.bincount(prep.inverse[truth.ravel()], minlength=len(prep.colors))
    keep = cnt > 0
    bins = make_bins(prep.lab[keep], cnt[keep], 10, 6, 1.0)
    r = suggest_k(bins, {"a": 1, "b": 1})
    assert 3 <= r["k"] <= 6 and [c["k"] for c in r["curve"]] == list(range(2, 11))
    from flaca.color import srgb_to_lab
    lab = srgb_to_lab(np.array([[185, 96, 63]], np.uint8))[0]
    assert color_name(lab) == "terracotta"
    notation, de = munsell(lab)
    assert notation.endswith("/8") and "R" in notation and de < 4


def test_scale_and_smart_status_api(client, small_photo_png):
    up = client.post("/api/v1/uploads", files={"file": ("p.png", small_photo_png, "image/png")}).json()
    r = client.put(f"/api/v1/uploads/{up['id']}/scale", json={"x1": 10, "y1": 10, "x2": 110, "y2": 10,
                                                               "length": 5, "unit": "cm"})
    assert abs(r.json()["scale"]["px_per_mm"] - 2.0) < 1e-9
    bad = client.put(f"/api/v1/uploads/{up['id']}/scale", json={"x1": 0, "y1": 0, "x2": 1, "y2": 0, "length": 5})
    assert bad.status_code == 400
    client.post(f"/api/v1/uploads/{up['id']}/detect", json={})
    a = client.post("/api/v1/analyses", json={"upload_id": up["id"], "params": {"k": 3}}).json()
    data = client.get(f"/api/v1/analyses/{a['id']}").json()
    assert abs(sum(c["area_mm2"] for c in data["clusters"]) - data["total"] / 4.0) < 1e-6
    assert data["shape"]["area_cm2"] > 0
    st = client.get("/api/v1/smart/status").json()
    assert set(st) >= {"available", "ready", "downloading", "progress"}


def test_annotator_reports_object_percentages(client, small_photo_png):
    up = client.post("/annotator/upload", files={"file": ("p.png", small_photo_png, "image/png")}).json()
    assert up["object"]["found"] and 20 < up["object"]["percent_of_image"] < 70
    sid = up["sid"]
    client.post("/annotator/process", json={"sid": sid, "hex": "#a0623e", "thr": 25})
    layer = client.post("/annotator/save", json={"sid": sid, "name": "Body"}).json()["layers"]["Body"]
    assert layer["object_pct"] > layer["total_pct"]
    assert layer["subs"][0]["pct_object"] == pytest.approx(layer["object_pct"])


def test_annotator_opens_a_cut_out(client):
    img = np.full((600, 800, 3), 240, np.uint8)
    img[150:450, 200:600] = (160, 60, 40)
    uid = client.post("/api/v1/uploads", files={"file": ("t.png", png_bytes(img), "image/png")}).json()["id"]
    client.put(f"/api/v1/uploads/{uid}/outline",
               json={"mode": "polygons", "polygons": [[[200, 150], [600, 150], [600, 450], [200, 450]]]})
    r = client.post(f"/api/v1/annotator/from_upload/{uid}").json()
    assert r["object"]["message"] == "Outline from the cutter"
    assert r["object"]["percent_of_image"] == pytest.approx(25, abs=0.5)

    # a transparent PNG: the visible pixels are the object
    rgba = np.dstack([img, np.zeros(img.shape[:2], np.uint8)])
    rgba[100:300, 100:300, 3] = 255
    uid = client.post("/api/v1/uploads", files={"file": ("a.png", png_bytes(rgba), "image/png")}).json()["id"]
    r = client.post(f"/api/v1/annotator/from_upload/{uid}").json()
    assert r["object"]["percent_of_image"] == pytest.approx(200 * 200 / (800 * 600) * 100, abs=0.5)

    assert client.post("/api/v1/annotator/from_upload/expired").status_code == 410
