"""Tests for flaca.colour_context (item E-18): the six multiscale
neighbourhood colour means.

The context is pure NumPy/OpenCV (no torch, no weights), so every test
runs unconditionally in the web-app container. The checks:
  - the exact channel values (bit-identical to a direct cv2.GaussianBlur
    of the shadow-corrected CIELab planes);
  - chunk equivalence (the row-chunked memmap equals the full-image
    result on every row, including the photo edges - the identical
    border handling the item requires);
  - the 49-channel feature bank (43 + 6, no position features);
  - the guarded loader (a stale, incomplete or corrupt spec or model
    counts as absent, so the report falls back instead of crashing);
  - the chunked predict / predict_proba equal the full classifier.
"""
import json
import os
import tempfile

import cv2
import joblib
import numpy as np
import pytest

import flaca.colour_context as cc
from flaca import pixel_features, pixel_model as pm, scene


def _photo(h=240, w=320, seed=0):
    """A photo-like uint8 RGB with coherent colour structure (so the
    channels vary across the frame)."""
    rng = np.random.default_rng(seed)
    img = np.empty((h, w, 3), np.float32)
    img[:] = (205, 160, 105)
    for _ in range(6):
        cx, cy = rng.uniform(0, w), rng.uniform(0, h)
        r = rng.uniform(20, min(h, w) / 2)
        col = rng.uniform(40, 220, 3)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        a = np.clip(1.0 - np.hypot(xx - cx, yy - cy) / r, 0, 1)[..., None]
        img[:] = img * (1 - a) + col * a
    img += 4 * rng.standard_normal(img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------------------
# The feature bank
# --------------------------------------------------------------------------------------

def test_feature_names_are_the_43_plus_6_context_no_position():
    assert cc.N_CONTEXT == 6
    assert cc.N_FEATURES == pixel_features.N_FEATURES + 6 == 49
    assert cc.FEATURE_NAMES[:pixel_features.N_FEATURES] == pixel_features.FEATURE_NAMES
    assert cc.FEATURE_NAMES[pixel_features.N_FEATURES:] == tuple(cc.CONTEXT_NAMES)
    assert "x" not in cc.FEATURE_NAMES and "y" not in cc.FEATURE_NAMES
    assert cc.HALO >= int(round(3.0 * max(cc.SIGMAS)))   # covers the sigma-24 reach


def _shadow_cielab(ref, rgb):
    lab = scene.lab_cv2(rgb)
    labc = lab.copy()
    labc[..., 0] -= scene.shading(lab)
    ciel = scene.cv2_lab_to_cielab(labc)
    return (ciel[..., 0].astype(np.float32), ciel[..., 1].astype(np.float32),
            ciel[..., 2].astype(np.float32))


def test_context_is_exactly_the_gaussian_means_of_shadow_cielab():
    rgb = _photo()
    got = cc.compute_context(rgb)
    assert got.shape == rgb.shape[:2] + (6,) and got.dtype == np.float32
    lp, a, b = _shadow_cielab(None, rgb)
    want = np.stack([
        cv2.GaussianBlur(lp, (0, 0), 8.0), cv2.GaussianBlur(a, (0, 0), 8.0),
        cv2.GaussianBlur(b, (0, 0), 8.0),
        cv2.GaussianBlur(lp, (0, 0), 24.0), cv2.GaussianBlur(a, (0, 0), 24.0),
        cv2.GaussianBlur(b, (0, 0), 24.0)], axis=-1).astype(np.float32)
    assert np.array_equal(got, want)


def test_chunked_mmap_is_bit_identical_to_the_full_image():
    rgb = _photo(h=300, w=250, seed=1)
    full = cc.compute_context(rgb)
    h = rgb.shape[0]
    for chunk in (1, 7, 32, 128):
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "c.mmap")
            cc.write_context_mmap(rgb, p, row_chunk=chunk)
            got = np.array(cc.read_context(p, (h, rgb.shape[1])))
        assert got.dtype == np.float32
        assert np.array_equal(got, full), chunk


def test_context_slice_matches_the_full_image_at_the_photo_edges():
    # the identical-border-handling guarantee: a slice that hugs the top
    # or bottom edge, and one that straddles an interior boundary, must
    # equal the full-image computation row for row
    rgb = _photo(h=280, w=200, seed=2)
    full = cc.compute_context(rgb)
    lp, a, b = cc._shadow_cielab(rgb)
    h = full.shape[0]
    for (r0, r1) in ((0, 1), (0, 30), (100, 101), (119, 130),
                     (h - 30, h), (h - 1, h)):
        assert np.array_equal(full[r0:r1], cc.context_slice(lp, a, b, r0, r1)), (r0, r1)


def test_context_rejects_a_non_uint8_input():
    rgb = _photo()
    with pytest.raises(ValueError):
        cc.compute_context(rgb.astype(np.float32))
    with pytest.raises(ValueError):
        cc.compute_context(np.zeros((10, 10, 2), np.uint8))   # 2 channels, not 3/4
    # a 3-channel uint8 image is accepted
    assert cc.compute_context(rgb).shape == rgb.shape[:2] + (6,)


# --------------------------------------------------------------------------------------
# Chunked prediction equals the full classifier
# --------------------------------------------------------------------------------------

def test_predict_rows_and_proba_match_the_full_classifier():
    rng = np.random.default_rng(3)
    h, w = 40, 30
    feats = rng.normal(size=(h, w, pixel_features.N_FEATURES)).astype(np.float32)
    ctx = rng.normal(size=(h, w, cc.N_CONTEXT)).astype(np.float32)
    Xflat = np.ascontiguousarray(np.concatenate(
        (feats.reshape(-1, pixel_features.N_FEATURES), ctx.reshape(-1, cc.N_CONTEXT)), axis=1))
    y = (Xflat[:, 0] > 0).astype(np.int32) * 2 + 1   # two palette classes
    clf = pm.fit_model("logreg", Xflat, y)
    got = cc.predict_rows(clf, feats, ctx, row_chunk=7)
    assert np.array_equal(got, clf.predict(Xflat).reshape(h, w))
    proba = cc.predict_proba_rows(clf, feats, ctx, clf.classes_, row_chunk=7)
    want = clf.predict_proba(Xflat).reshape(h, w, -1)
    assert proba.shape == (h, w, len(clf.classes_))
    assert np.allclose(proba, want, rtol=0, atol=1e-6)
    with pytest.raises(ValueError):
        cc.predict_proba_rows(clf, feats, ctx, [99], row_chunk=7)


# --------------------------------------------------------------------------------------
# The guarded loader (a toy 49-feature logreg, no torch needed)
# --------------------------------------------------------------------------------------

def _toy_context_spec(**overrides):
    spec = {
        "version": cc.CONTEXT_MODEL_VERSION,
        "features_version": pixel_features.FEATURES_VERSION,
        "context_version": cc.CONTEXT_VERSION,
        "context_sigmas": list(cc.SIGMAS),
        "algorithm": "logreg", "slic_size": 0,
        "n_features": cc.N_FEATURES,
        "feature_names": list(cc.FEATURE_NAMES),
        "classes": list(pm.COLOUR_CLASSES),
    }
    spec.update(overrides)
    return spec


def _save_toy_context(models_dir, spec=None):
    rng = np.random.default_rng(0)
    X = rng.normal(0, 3.0, size=(4000, cc.N_FEATURES)).astype(np.float32)
    y = (np.arange(4000) % 5).astype(np.int32) + 1   # palette ids 1..5
    clf = pm.fit_model("logreg", X, y)
    d = os.path.join(models_dir, cc.CONTEXT_MODEL_VERSION)
    os.makedirs(d, exist_ok=True)
    joblib.dump(clf, os.path.join(d, "model.joblib"))
    with open(os.path.join(d, "spec.json"), "w") as f:
        json.dump(spec if spec is not None else _toy_context_spec(), f)
    return clf


def test_context_load_is_none_without_any_files(tmp_path, monkeypatch):
    monkeypatch.setenv("FLACA_MODELS_DIR", str(tmp_path))
    assert cc.context_load() is None
    st = cc.status()
    assert st["available"] is False and st["reason"]
    assert st["version"] == cc.CONTEXT_MODEL_VERSION
    assert st["context_version"] == cc.CONTEXT_VERSION


def test_context_load_accepts_a_valid_toy_model(tmp_path, monkeypatch):
    monkeypatch.setenv("FLACA_MODELS_DIR", str(tmp_path))
    _save_toy_context(str(tmp_path))
    loaded = cc.context_load()
    assert loaded is not None
    clf, spec = loaded
    assert spec == _toy_context_spec()
    assert clf.n_features_in_ == cc.N_FEATURES
    st = cc.status()
    assert st["available"] is True and st["algorithm"] == "logreg" and st["slic_size"] == 0


@pytest.mark.parametrize("overrides", [
    {"version": "pixel-colour-v1"},
    {"context_version": "colour-context-v0"},
    {"context_sigmas": [8.0, 32.0]},
    {"context_sigmas": [8.0]},
    {"context_sigmas": "8,24"},
    {"features_version": pixel_features.FEATURES_VERSION - 1},
    {"n_features": 43},
    {"feature_names": list(cc.FEATURE_NAMES[:-1])},
    {"classes": [1, 2, 3, 4]},
    {"classes": [1, 2, 3, 4, 6]},
    {"algorithm": "hgb"},
    {"slic_size": 16},
])
def test_context_load_refuses_a_stale_spec(tmp_path, monkeypatch, overrides):
    monkeypatch.setenv("FLACA_MODELS_DIR", str(tmp_path))
    _save_toy_context(str(tmp_path))
    d = os.path.join(str(tmp_path), cc.CONTEXT_MODEL_VERSION)
    with open(os.path.join(d, "spec.json"), "w") as f:
        json.dump(_toy_context_spec(**overrides), f)
    assert cc.context_load() is None
    assert cc.status()["available"] is False


def test_context_load_refuses_non_object_and_corrupt_files(tmp_path, monkeypatch):
    monkeypatch.setenv("FLACA_MODELS_DIR", str(tmp_path))
    d = os.path.join(str(tmp_path), cc.CONTEXT_MODEL_VERSION)
    os.makedirs(d, exist_ok=True)
    for value in (None, [1, 2, 3], "a string", 42):
        with open(os.path.join(d, "spec.json"), "w") as f:
            json.dump(value, f)
        assert cc.context_load() is None
    _save_toy_context(str(tmp_path))
    assert cc.context_load() is not None
    with open(os.path.join(d, "model.joblib"), "wb") as f:
        f.write(b"not a joblib archive")
    assert cc.context_load() is None


def test_context_load_refuses_a_model_trained_on_the_wrong_bank(tmp_path, monkeypatch):
    # a classifier fitted on the 43 bank with a 49-feature spec is stale
    monkeypatch.setenv("FLACA_MODELS_DIR", str(tmp_path))
    d = os.path.join(str(tmp_path), cc.CONTEXT_MODEL_VERSION)
    os.makedirs(d, exist_ok=True)
    rng = np.random.default_rng(1)
    X = rng.normal(0, 3.0, size=(4000, pixel_features.N_FEATURES)).astype(np.float32)
    y = (np.arange(4000) % 5).astype(np.int32) + 1
    joblib.dump(pm.fit_model("logreg", X, y), os.path.join(d, "model.joblib"))
    with open(os.path.join(d, "spec.json"), "w") as f:
        json.dump(_toy_context_spec(), f)
    assert cc.context_load() is None
