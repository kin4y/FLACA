"""Tests for flaca.condition_autocontext (item E-22).

The leak protocol is the heart of the item:
  - the training context of one held-out train strip is computed inside
    that strip's own crop with reflect101 borders - the holdout strips
    on either side never enter the Gaussian;
  - the 24-channel layout is exactly the E-20 eight centre channels
    plus the Gaussian means of every channel at fixed sigma 8 and 24;
  - inference runs the SAME blur over the full frame, so the meta sees
    exactly 24 channels per pixel, in the fixed order;
  - the loader keeps the E-20 guarantees: the frozen meta recipe
    verified on the model file, the pinned base digests (model.joblib
    AND spec.json per base), and the fixed channel layout.

No torch needed: the context math, the meta recipe and the guarded
loader are pure cv2/sklearn/numpy.
"""
import json
import os

import cv2
import joblib
import numpy as np
import pytest

import flaca.condition_autocontext as ca
import flaca.condition_fusion as cf
import flaca.pixel_features as pf


def _toy_base_file(directory, name, payload=b"toy-base-model-bytes",
                   spec_payload=b'{"version": "toy"}'):
    d = os.path.join(directory, name)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "model.joblib"), "wb") as f:
        f.write(payload)
    with open(os.path.join(d, "spec.json"), "wb") as f:
        f.write(spec_payload)
    return os.path.join(d, "model.joblib")


def _toy_meta24(X=None, y=None, n=800):
    """A meta-model in the FROZEN (unchanged E-20) recipe on 24
    channels with all four classes."""
    rng = np.random.default_rng(0)
    if X is None:
        X = rng.normal(size=(n, ca.N_CHANNELS)).astype(np.float32)
    if y is None:
        y = (np.arange(n) % 4).astype(np.int32) + 1
    return ca.fit_meta(X, y)


def _save_autocontext(models_dir, meta=None, spec=None):
    """A loadable auto-context model under models_dir: the meta
    classifier plus the spec pinning the two base digests (computed
    from the files that _toy_base_file wrote)."""
    if meta is None:
        meta = _toy_meta24()
    bases = {}
    for name, _ in ca.BASES:
        bases[name] = {"model_sha256": cf.base_model_sha256(name),
                       "spec_sha256": cf.base_spec_sha256(name)}
    d = os.path.join(models_dir, ca.AUTOCONTEXT_VERSION)
    os.makedirs(d, exist_ok=True)
    joblib.dump(meta, os.path.join(d, "model.joblib"))
    if spec is None:
        spec = ca.spec_block(bases, {}, {}, 100, {1: 25, 2: 25, 3: 25, 4: 25},
                             "photo.jpg", (100, 100))
    with open(os.path.join(d, "spec.json"), "w") as f:
        json.dump(spec, f)
    return spec


def _setup_models(tmp_path):
    models = str(tmp_path / "models")
    for name, _ in ca.BASES:
        _toy_base_file(models, name)
    return models


def _strip_mask(h, w, x0, x1):
    """A full-height column band, x0..x1 inclusive."""
    m = np.zeros((h, w), bool)
    m[:, x0:x1 + 1] = True
    return m


# --------------------------------------------------------------------------------------
# The 24-channel layout and the fixed blur
# --------------------------------------------------------------------------------------

def test_channel_layout_is_centre_plus_two_fixed_sigmas():
    assert ca.N_CHANNELS == 24
    assert ca.CENTRE_CHANNELS == 8
    assert len(ca.CHANNEL_NAMES) == ca.N_CHANNELS
    # the first eight are the E-20 centre channels, in the same order
    assert ca.CHANNEL_NAMES[:8] == cf.CHANNEL_NAMES
    # then every channel again at sigma 8, then at sigma 24
    for i, name in enumerate(cf.CHANNEL_NAMES):
        assert ca.CHANNEL_NAMES[8 + i] == f"{name} s8"
        assert ca.CHANNEL_NAMES[16 + i] == f"{name} s24"
    assert ca.context_block() == {"sigmas": [8.0, 24.0],
                                  "border": "reflect101",
                                  "centre_channels": 8}


def test_autocontext_rows_is_centre_plus_the_fixed_gaussians():
    # the inference layout: [centre, sigma-8 means, sigma-24 means],
    # each block the plain reflect101 Gaussian of the centre channels
    rng = np.random.default_rng(1)
    h, w = 37, 41
    p1 = rng.random((h, w, 4)).astype(np.float32)
    p2 = rng.random((h, w, 4)).astype(np.float32)
    centre = ca.centre_channels(p1, p2)
    rows = ca.autocontext_rows(centre)
    assert rows.shape == (h, w, 24)
    assert np.array_equal(rows[:, :, :8], centre)
    want8 = cv2.GaussianBlur(centre, (0, 0), sigmaX=8.0,
                             borderType=cv2.BORDER_REFLECT101)
    want24 = cv2.GaussianBlur(centre, (0, 0), sigmaX=24.0,
                              borderType=cv2.BORDER_REFLECT101)
    assert np.array_equal(rows[:, :, 8:16], want8)
    assert np.array_equal(rows[:, :, 16:24], want24)
    # centre_channels keeps the E-20 order
    assert np.array_equal(centre[:, :, :4], p1)
    assert np.array_equal(centre[:, :, 4:], p2)


def test_centre_channels_rejects_bad_grids():
    p1 = np.zeros((4, 5, 4), np.float32)
    p2 = np.zeros((4, 6, 4), np.float32)
    with pytest.raises(ValueError):
        ca.centre_channels(p1, p2)
    p3 = np.zeros((4, 5, 3), np.float32)
    with pytest.raises(ValueError):
        ca.centre_channels(p1, p3)


# --------------------------------------------------------------------------------------
# The leak-free strip context
# --------------------------------------------------------------------------------------

def test_strip_oof_24_equals_the_strip_crop_blur():
    # the training context: the eight OOF centre rows plus the same
    # reflect101 Gaussian means of the strip's OWN crop - computed
    # independently, this must be bit-identical to what the function
    # returns
    h, w0 = 100, 40
    rng = np.random.default_rng(2)
    oof8 = rng.random((h * w0, 8)).astype(np.float32)
    w = w0 + 40                       # frame wider than the strip
    mask = _strip_mask(h, w, 40, 79)
    rows = ca.strip_oof_24(oof8, mask)
    assert rows.shape == (h * w0, 24)
    assert rows.dtype == np.float32
    crop = oof8.reshape(h, w0, 8)
    b8 = cv2.GaussianBlur(crop, (0, 0), sigmaX=8.0,
                          borderType=cv2.BORDER_REFLECT101)
    b24 = cv2.GaussianBlur(crop, (0, 0), sigmaX=24.0,
                           borderType=cv2.BORDER_REFLECT101)
    assert np.array_equal(rows[:, :8], oof8)
    assert np.array_equal(rows[:, 8:16], b8.reshape(-1, 8))
    assert np.array_equal(rows[:, 16:24], b24.reshape(-1, 8))


def test_strip_context_never_crosses_into_the_holdout():
    # holdout-injection leakage: put extreme values in the frame
    # outside the strip (the holdout strips' territory) and show that
    # (a) the full-frame blur WOULD have been corrupted at the strip
    # edge (so the test can detect a leaky implementation) while
    # (b) strip_oof_24's context is exactly the strip-crop blur -
    # the holdout content has no influence, and far from the strip
    # edge (beyond the sigma-24 kernel reach of 96 px in OpenCV 5)
    # the strip-crop context equals the full-frame (inference) blur
    # on the strip's own values.
    h, w = 200, 520
    strip_w = 220
    mask = _strip_mask(h, w, 200, 419)
    rng = np.random.default_rng(3)
    crop_vals = rng.random((h, strip_w, 8)).astype(np.float32)
    oof8 = crop_vals.reshape(-1, 8)
    rows = ca.strip_oof_24(oof8, mask)

    # the buggy alternative: one full-frame grid (strip values inside,
    # extremes outside) blurred over the whole frame
    grid = np.full((h, w, 8), 50.0, np.float32)
    grid[:, 200:420] = crop_vals
    full8 = cv2.GaussianBlur(grid, (0, 0), sigmaX=8.0,
                             borderType=cv2.BORDER_REFLECT101)
    full24 = cv2.GaussianBlur(grid, (0, 0), sigmaX=24.0,
                              borderType=cv2.BORDER_REFLECT101)
    crop8 = cv2.GaussianBlur(crop_vals, (0, 0), sigmaX=8.0,
                             borderType=cv2.BORDER_REFLECT101)
    crop24 = cv2.GaussianBlur(crop_vals, (0, 0), sigmaX=24.0,
                              borderType=cv2.BORDER_REFLECT101)

    # (a) a full-frame blur WOULD leak the holdout extremes into the
    #     strip edge: the kernel reach is 32 px at sigma 8 and 96 px
    #     at sigma 24 (OpenCV 5 auto kernel)
    assert float(np.abs(full8[:, 200:232, :] - crop8[:, :32, :]).max()) > 1.0
    assert float(np.abs(full24[:, 324:420, :] - crop24[:, 124:220, :]).max()) > 1.0
    # (b) beyond the sigma-24 reach (96 px) from the strip edge the
    #     two blur domains read the same values and agree exactly -
    #     the crop protocol and the full-frame inference operation
    #     are the same Gaussian
    assert np.array_equal(full8[:, 297:323, :], crop8[:, 97:123, :])
    assert np.array_equal(full24[:, 297:323, :], crop24[:, 97:123, :])
    # (c) the strip's training context is the strip-crop blur - it
    #     equals the crop blur even at the edge, where the full-frame
    #     blur carries the holdout extremes
    assert np.array_equal(rows[:, 8:16], crop8.reshape(-1, 8))
    assert np.array_equal(rows[:, 16:24], crop24.reshape(-1, 8))
    assert float(np.abs(rows[:, 8:16].reshape(h, strip_w, 8)[:, :32, :] -
                        full8[:, 200:232, :]).max()) > 1.0


def test_strip_oof_24_rejects_bad_inputs():
    rng = np.random.default_rng(4)
    h, w = 10, 40
    oof8 = rng.random((h * 8, 8)).astype(np.float32)
    with pytest.raises(ValueError):                   # empty mask
        ca.strip_oof_24(oof8, np.zeros((h, w), bool))
    hole = _strip_mask(h, w, 0, 7)
    hole[5, 3] = False                                # a hole in the band
    with pytest.raises(ValueError):
        ca.strip_oof_24(oof8, hole)
    with pytest.raises(ValueError):                   # rows != strip px
        ca.strip_oof_24(oof8[:-1], _strip_mask(h, w, 0, 7))
    with pytest.raises(ValueError):                   # wrong channel count
        ca.strip_oof_24(oof8[:, :4], _strip_mask(h, w, 0, 7))


# --------------------------------------------------------------------------------------
# The unchanged meta recipe and the exact 24-channel inference
# --------------------------------------------------------------------------------------

def test_fit_meta_is_the_unchanged_recipe_on_24_channels(tmp_path, monkeypatch):
    monkeypatch.setenv("FLACA_MODELS_DIR", str(tmp_path / "models"))
    rng = np.random.default_rng(5)
    X = rng.normal(size=(1200, ca.N_CHANNELS)).astype(np.float32)
    y = (np.arange(1200) % 4).astype(np.int32) + 1
    clf = ca.fit_meta(X, y)
    assert clf.C == cf.META_C
    assert clf.class_weight == cf.META_CLASS_WEIGHT
    assert clf.random_state == cf.SEED
    assert clf.max_iter == cf.META_MAX_ITER
    assert clf.solver == cf.META_SOLVER
    assert clf.l1_ratio == cf.META_L1_RATIO
    assert list(clf.classes_) == list(ca.META_CLASSES)
    assert clf.n_features_in_ == ca.N_CHANNELS
    clf2 = ca.fit_meta(X, y)                          # deterministic
    assert np.array_equal(clf.coef_, clf2.coef_)
    assert np.array_equal(clf.intercept_, clf2.intercept_)


def test_predict_proba_rows_is_the_exact_24_channel_inference():
    # inference: the meta sees exactly [centre, s8, s24] per pixel over
    # the full frame - recomputed by hand, the row-chunked call must
    # agree, and a meta fitted on any other channel count must not
    # predict at all
    rng = np.random.default_rng(6)
    X = rng.normal(size=(900, ca.N_CHANNELS)).astype(np.float32)
    y = (np.arange(900) % 4).astype(np.int32) + 1
    meta = ca.fit_meta(X, y)
    h, w = 37, 51                                      # neither divides 128
    p1 = rng.random((h, w, 4)).astype(np.float32)
    p2 = rng.random((h, w, 4)).astype(np.float32)
    out = ca.predict_proba_rows(meta, p1, p2, row_chunk=16)
    centre = ca.centre_channels(p1, p2)
    rows = ca.autocontext_rows(centre)
    want = meta.predict_proba(np.ascontiguousarray(rows).reshape(-1, 24))
    want = want.reshape(h, w, 4)
    assert out.shape == (h, w, 4)
    assert np.allclose(out, want, atol=1e-6)
    assert np.allclose(out.sum(axis=-1), 1.0, atol=1e-5)

    with pytest.raises(ValueError):                   # grid mismatch
        ca.predict_proba_rows(meta, p1, np.zeros((h, w + 1, 4), np.float32))
    meta8 = cf.fit_meta(rng.normal(size=(400, 8)).astype(np.float32),
                        (np.arange(400) % 4) + 1)     # the E-20 8-channel meta
    with pytest.raises(ValueError):                   # 24 columns, 8 features
        ca.predict_proba_rows(meta8, p1, p2)


# --------------------------------------------------------------------------------------
# The guarded loader: recipe, bases, layout
# --------------------------------------------------------------------------------------

def test_spec_block_roundtrips_through_the_loader(tmp_path, monkeypatch):
    models = _setup_models(tmp_path)
    monkeypatch.setenv("FLACA_MODELS_DIR", models)
    spec = _save_autocontext(models)
    assert spec["version"] == ca.AUTOCONTEXT_VERSION
    assert spec["classes"] == list(ca.META_CLASSES)
    assert spec["n_channels"] == ca.N_CHANNELS
    assert spec["channel_names"] == list(ca.CHANNEL_NAMES)
    assert spec["context"] == ca.context_block()
    assert spec["meta"] == cf.meta_spec_block()
    loaded = ca.autocontext_load()
    assert loaded is not None
    meta, spec2 = loaded
    assert spec2 == spec
    assert meta.n_features_in_ == ca.N_CHANNELS
    assert ca.status()["available"] is True


def test_loader_rejects_a_retuned_meta_model_file(tmp_path, monkeypatch):
    # review E-20-1 F1, carried over: the frozen recipe is verified on
    # the MODEL FILE, not only in spec.json
    models = _setup_models(tmp_path)
    monkeypatch.setenv("FLACA_MODELS_DIR", models)
    _save_autocontext(models)
    assert ca.autocontext_load() is not None
    from sklearn.linear_model import LogisticRegression
    rng = np.random.default_rng(7)
    X = rng.normal(size=(800, ca.N_CHANNELS)).astype(np.float32)
    y = (np.arange(800) % 4).astype(np.int32) + 1
    frozen = {"max_iter": cf.META_MAX_ITER, "C": cf.META_C,
              "class_weight": cf.META_CLASS_WEIGHT,
              "solver": cf.META_SOLVER, "l1_ratio": cf.META_L1_RATIO,
              "random_state": cf.SEED}
    d = os.path.join(models, ca.AUTOCONTEXT_VERSION)
    model_p = os.path.join(d, "model.joblib")

    def _save_bad(**over):
        kw = dict(frozen)
        kw.update(over)
        joblib.dump(LogisticRegression(**kw).fit(X, y), model_p)

    _save_bad(C=10.0, class_weight=None, max_iter=300, random_state=7)
    assert ca.autocontext_load() is None
    for over in ({"C": 10.0}, {"class_weight": None}, {"max_iter": 300},
                 {"random_state": 7}, {"solver": "newton-cholesky"},
                 {"solver": "saga", "l1_ratio": 1.0}):
        _save_bad(**over)
        assert ca.autocontext_load() is None, over
    from sklearn.ensemble import HistGradientBoostingClassifier
    joblib.dump(HistGradientBoostingClassifier(random_state=0).fit(X, y),
                model_p)
    assert ca.autocontext_load() is None
    _save_autocontext(models)
    assert ca.autocontext_load() is not None


def test_loader_rejects_a_stale_meta_recipe(tmp_path, monkeypatch):
    models = _setup_models(tmp_path)
    monkeypatch.setenv("FLACA_MODELS_DIR", models)
    spec = _save_autocontext(models)
    for key, bad in (("C", 10.0), ("class_weight", None), ("seed", 7),
                     ("max_iter", 4000), ("algorithm", "hgb")):
        s = json.loads(json.dumps(spec))
        s["meta"][key] = bad
        _save_autocontext(models, spec=s)
        assert ca.autocontext_load() is None, key
        assert ca.status()["available"] is False


def test_loader_rejects_version_classes_channels_and_context(tmp_path, monkeypatch):
    models = _setup_models(tmp_path)
    monkeypatch.setenv("FLACA_MODELS_DIR", models)
    spec = _save_autocontext(models)
    for key, bad in (("version", "condition-autocontext-v2"),
                     ("classes", [1, 2, 3]),
                     ("n_channels", 8),
                     ("features_version", pf.FEATURES_VERSION + 1)):
        s = json.loads(json.dumps(spec))
        s[key] = bad
        _save_autocontext(models, spec=s)
        assert ca.autocontext_load() is None, key
    s = json.loads(json.dumps(spec))
    s["channel_names"] = list(reversed(ca.CHANNEL_NAMES))
    _save_autocontext(models, spec=s)
    assert ca.autocontext_load() is None
    # the fixed context: a different sigma or border is a different
    # experiment, refused (the item allows no sweep)
    s = json.loads(json.dumps(spec))
    s["context"]["sigmas"] = [16.0, 24.0]
    _save_autocontext(models, spec=s)
    assert ca.autocontext_load() is None
    s = json.loads(json.dumps(spec))
    s["context"]["border"] = "reflect"
    _save_autocontext(models, spec=s)
    assert ca.autocontext_load() is None


def test_loader_rejects_non_object_and_corrupt_files(tmp_path, monkeypatch):
    models = _setup_models(tmp_path)
    monkeypatch.setenv("FLACA_MODELS_DIR", models)
    _save_autocontext(models)
    d = os.path.join(models, ca.AUTOCONTEXT_VERSION)
    for content in ("null", "[1, 2]", "7", "not json at all"):
        with open(os.path.join(d, "spec.json"), "w") as f:
            f.write(content)
        assert ca.autocontext_load() is None, content
    with open(os.path.join(d, "model.joblib"), "wb") as f:
        f.write(b"corrupt")
    _save_autocontext(models)
    os.remove(os.path.join(d, "spec.json"))
    assert ca.autocontext_load() is None          # missing spec
    _save_autocontext(models)
    os.remove(os.path.join(d, "model.joblib"))
    assert ca.autocontext_load() is None          # missing model file


def test_loader_rejects_a_changed_base_model(tmp_path, monkeypatch):
    # THE guard: the on-disk base models must be byte-identical to the
    # pinned digests, or the report falls back instead of running the
    # auto-context on something else
    models = _setup_models(tmp_path)
    monkeypatch.setenv("FLACA_MODELS_DIR", models)
    _save_autocontext(models)
    assert ca.autocontext_load() is not None
    for name, _ in ca.BASES:
        p = os.path.join(models, name, "model.joblib")
        with open(p, "ab") as f:
            f.write(b"x")
        assert ca.autocontext_load() is None, name
        assert ca.status()["reason"].startswith("a pinned base model"), name
        with open(p, "wb") as f:
            f.write(b"toy-base-model-bytes")
        assert ca.autocontext_load() is not None, name


def test_loader_rejects_a_changed_base_spec(tmp_path, monkeypatch):
    # review E-20-1 F2, carried over: the DINO base's PCA lives in its
    # spec.json - a changed spec (model file untouched) must be refused
    models = _setup_models(tmp_path)
    monkeypatch.setenv("FLACA_MODELS_DIR", models)
    _save_autocontext(models)
    assert ca.autocontext_load() is not None
    for name, _ in ca.BASES:
        p = os.path.join(models, name, "spec.json")
        with open(p, "ab") as f:
            f.write(b"x")
        assert ca.autocontext_load() is None, name
        assert ca.status()["reason"].startswith("a pinned base"), name
        with open(p, "wb") as f:
            f.write(b'{"version": "toy"}')
        assert ca.autocontext_load() is not None, name


def test_loader_rejects_a_meta_with_the_wrong_channels_or_classes(
        tmp_path, monkeypatch):
    # the meta must have been fitted on exactly 24 channels: the E-20
    # fusion meta (8 channels) or a 2-class toy must not load
    models = _setup_models(tmp_path)
    monkeypatch.setenv("FLACA_MODELS_DIR", models)
    from sklearn.linear_model import LogisticRegression
    rng = np.random.default_rng(8)
    meta8 = cf.fit_meta(rng.normal(size=(400, 8)).astype(np.float32),
                        (np.arange(400) % 4) + 1)
    _save_autocontext(models, meta=meta8)
    assert ca.autocontext_load() is None          # n_features_in_ 8 != 24
    two = LogisticRegression(max_iter=100).fit(
        rng.normal(size=(400, ca.N_CHANNELS)), np.arange(400) % 2 + 1)
    _save_autocontext(models, meta=two)
    assert ca.autocontext_load() is None          # classes_ != 1..4


def test_status_reports_the_reason_when_absent(tmp_path, monkeypatch):
    monkeypatch.setenv("FLACA_MODELS_DIR", str(tmp_path / "none"))
    st = ca.status()
    assert st["available"] is False
    assert st["reason"].startswith("spec not found")
