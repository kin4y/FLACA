"""Unit tests for the flaca package."""
import os
import time
import warnings

import numpy as np
import pytest
from skimage.color import rgb2lab

from flaca import color, io as fio
from flaca.cutout import cut_polygons
from flaca.params import ColorParams, ParamError
from flaca.pipeline import NOT_ANALYZED, analyze_picture
from flaca.sessions import SessionExpired, SessionStore


def test_lab_matches_skimage():
    rng = np.random.default_rng(0)
    rgb = np.vstack([rng.integers(0, 256, (20000, 3)), np.repeat(np.arange(256)[:, None], 3, 1)]).astype(np.uint8)
    ref = rgb2lab(rgb.reshape(-1, 1, 3) / 255.0).reshape(-1, 3)
    assert np.abs(color.srgb_to_lab(rgb) - ref).max() < 1e-9


def test_histogram_paths_agree(monkeypatch):
    rng = np.random.default_rng(1)
    px = rng.integers(0, 40, (50000, 3)).astype(np.uint8)
    a = color.color_histogram(px)
    monkeypatch.setattr(color, "_LUT_MIN_PIXELS", 10)
    b = color.color_histogram(px)
    assert np.array_equal(a.colors, b.colors) and np.array_equal(a.counts, b.counts)
    assert np.array_equal(a.inverse, b.inverse)
    assert np.array_equal(a.colors[a.inverse], px)


def test_reduced_k_is_reported_not_written_back():
    import ColorClassifier_manual as ccm
    rgb = np.array([[200, 50, 50]] * 50 + [[50, 50, 200]] * 50, np.uint8)
    cfg = ccm.AnalysisConfig(n_clusters=5)
    seg = ccm.ColorSegmenter(cfg, raw_rgb=rgb)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        seg.run_clustering()
    assert cfg.n_clusters == 5 and seg.n_clusters == 2
    assert any("only 2 distinct color bins" in str(w.message) for w in caught)
    assert seg.warnings


def test_object_mask_limits_the_analysis():
    rgb = np.zeros((40, 40, 3), np.uint8)
    rgb[:, :20] = (200, 40, 40)
    rgb[:, 20:] = (40, 40, 200)
    pic = fio.picture_from_array(rgb)
    mask = np.zeros((40, 40), bool)
    mask[:, 10:30] = True
    an = analyze_picture(pic, ColorParams(k=2), object_mask=mask)
    assert an.result.total == 800
    assert sorted(round(c.percent) for c in an.clusters) == [50, 50]
    assert (an.labels[:, :10] == NOT_ANALYZED).all()


def test_params_validation():
    with pytest.raises(ParamError):
        ColorParams.from_dict({"k": "0"})
    with pytest.raises(ParamError):
        ColorParams.from_dict({"weight_a": 0, "weight_b": 0})
    p = ColorParams.from_dict({"k": "7", "show_plots_final": "False", "top_n_chroma": ""})
    assert p.k == 7 and p.show_plots_final is False and p.top_n_chroma is None


def test_resize_labels_takes_the_majority():
    lab = np.zeros((4, 4), np.uint8)
    lab[:, 3] = 1          # one column of 1s in every 2x2 block on the right
    lab[0, 0] = 255
    out = fio.resize_labels(lab, (2, 2), 2)
    assert out.tolist() == [[0, 0], [0, 0]]
    lab[:, 2] = 1
    assert fio.resize_labels(lab, (2, 2), 2).tolist() == [[0, 1], [0, 1]]


def test_alpha_aware_downscale_does_not_bleed():
    rgb = np.zeros((8, 8, 3), np.uint8)
    rgb[:] = (255, 0, 0)            # background color hidden under alpha 0
    rgb[:, 3:] = (10, 200, 10)      # the object
    alpha = np.zeros((8, 8), np.uint8)
    alpha[:, 3:] = 255
    small = fio.resize_rgb(rgb, (4, 4), alpha)
    # Output column 1 averages a hidden red column with an object column: it must stay object-colored
    assert (small[:, 1] == (10, 200, 10)).all()
    assert (small[:, 2:] == (10, 200, 10)).all()


def test_session_store_limits_and_expiry(tmp_path):
    st = SessionStore(max_per_kind=2, max_age_sec=60)
    f = tmp_path / "x.png"
    f.write_bytes(b"x")
    a = st.new("color")
    a.add_file(str(f))
    b = st.new("color")
    st.new("annotator")
    st.get(a.id)          # a becomes the most recently used
    st.new("color")       # evicts b, the least recently used color session
    assert st.get(b.id) is None and st.get(a.id) is not None
    assert st.kinds() == {"color": 2, "annotator": 1}
    a.touched = time.time() - 120
    st.cleanup()
    assert st.get(a.id) is None and not f.exists()
    with pytest.raises(SessionExpired):
        st.require("nope")
    assert st.get("x", "color") is None


def test_overlapping_polygons_are_united():
    rgb = np.full((100, 100, 3), 100, np.uint8)
    a = [[10, 10], [60, 10], [60, 60], [10, 60]]
    b = [[40, 40], [90, 40], [90, 90], [40, 90]]
    out = cut_polygons(rgb, [a, b], export_alpha=True)
    assert out[50, 50, 3] == 255 and out[20, 20, 3] == 255 and out[95, 5, 3] == 0


def test_exif_orientation_is_applied():
    from PIL import Image
    import io
    img = Image.new("RGB", (40, 20), (255, 0, 0))
    exif = img.getexif()
    exif[0x0112] = 6  # rotate 90 degrees clockwise when displayed
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif)
    pic = fio.load_picture(buf.getvalue())
    assert pic.size == (20, 40)


def test_unreadable_upload_gives_friendly_error():
    with pytest.raises(fio.ImageLoadError, match="not an image"):
        fio.load_picture(b"definitely not an image")


# ---------------------------------------------------------------- web-level fixes

def test_annotator_expired_session_is_clean(client):
    for path, payload in [("/annotator/process", {"sid": "gone", "hex": "#ffffff"}),
                          ("/annotator/save", {"sid": "gone", "name": "x"}),
                          ("/annotator/cluster", {"sid": "gone"})]:
        r = client.post(path, json=payload)
        assert r.status_code == 410 and r.json()["error"] == "session_expired"
    r = client.get("/annotator/report?sid=gone")
    assert r.status_code == 410
    r = client.post("/annotator/save", json={})
    assert r.status_code == 400 and "name" in r.json()["message"]


def test_annotator_report_writes_no_temp_files(client, small_photo_png):
    before = set(os.listdir("."))
    sid = client.post("/annotator/upload", files={"file": ("p.png", small_photo_png, "image/png")}).json()["sid"]
    client.post("/annotator/process", json={"sid": sid, "hex": "#a0623e", "thr": 15})
    client.post("/annotator/save", json={"sid": sid, "name": "Körper — ñ"})  # non-Latin-1 name
    r = client.get(f"/annotator/report?sid={sid}")
    assert r.status_code == 200 and r.content[:4] == b"%PDF"
    assert set(os.listdir(".")) == before


def test_pages_escape_user_values(client, small_photo_png):
    evil = '"><script>alert(1)</script>.png'
    up = client.post("/api/v1/uploads", files={"file": (evil, small_photo_png, "image/png")}).json()
    page = client.get(f"/color/check/{up['id']}").text
    assert "<script>alert(1)</script>" not in page
    r = client.get('/color_analysis?preprocessed="><script>alert(1)</script>')
    assert "<script>alert(1)</script>" not in r.text
