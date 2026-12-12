"""Tests for flaca.pixel_model: the saved-model plumbing, the SLIC
majority-vote cleanup, and the cross-strip validation helpers.

Everything runs on small synthetic data - no photo, no model files. The
SLIC test images are coherent (a gradient plus blobs): skimage's slic
collapses to one segment on per-pixel white noise (measured, E-8).
"""
import json

import joblib
import numpy as np
import pytest

import synth
from flaca import pixel_features, pixel_model as pm


def _blobs(n=3000, d=6, seed=42):
    """Four well-separated gaussian blobs -> (X, y) with labels 1-4."""
    rng = np.random.default_rng(seed)
    centers = rng.normal(0, 12, size=(4, d))
    X = np.empty((n, d), np.float32)
    y = np.empty(n, np.int32)
    for c in range(4):
        sel = np.arange(c * n // 4, (c + 1) * n // 4)
        X[sel] = centers[c] + rng.normal(0, 1.0, size=(len(sel), d)).astype(np.float32)
        y[sel] = c + 1
    return X, y


def test_fit_model_both_algorithms_separate_the_blobs():
    X, y = _blobs()
    for algo in pm.ALGORITHMS:
        clf = pm.fit_model(algo, X, y)
        assert (clf.predict(X) == y).mean() > 0.95
        # deterministic: a second fit makes identical predictions
        clf2 = pm.fit_model(algo, X, y)
        assert np.array_equal(clf.predict(X), clf2.predict(X))
    with pytest.raises(ValueError):
        pm.fit_model("nope", X, y)


def test_predict_rows_matches_full_predict():
    X, y = _blobs(1200, d=43)
    clf = pm.fit_model("hgb", X, y)
    h, w = 40, 30
    feats = np.ascontiguousarray(X[:h * w].reshape(h, w, 43), np.float32)
    out = pm.predict_rows(clf, feats, row_chunk=7)
    assert out.shape == (h, w)
    full = clf.predict(np.ascontiguousarray(feats.reshape(-1, 43))).reshape(h, w)
    assert np.array_equal(out, full)


def test_stratified_subsample_is_proportional_and_deterministic():
    y = np.repeat([1, 2, 3, 4], [100, 400, 200, 300])
    idx = pm.stratified_subsample(y, 200)
    assert len(idx) == 200 and idx.min() >= 0 and idx.max() < len(y)
    assert len(np.unique(idx)) == 200                    # without replacement
    ys = y[idx]
    for c in (1, 2, 3, 4):
        assert abs((ys == c).mean() - (y == c).mean()) < 0.05
    assert np.array_equal(pm.stratified_subsample(y, 200), pm.stratified_subsample(y, 200))
    # a small input comes back whole and sorted
    assert np.array_equal(pm.stratified_subsample(y[:50], 200), np.arange(50))


def test_iou_per_class_ignores_the_truths_zero_pixels():
    pred = np.array([1, 1, 2, 3, 4, 2, 4, 1, 2, 3])
    truth = np.array([1, 2, 2, 3, 4, 0, 4, 1, 2, 3])
    r = pm.iou_per_class(pred, truth)
    assert r[1] == pytest.approx(2 / 3)     # pred {0,1,7} vs truth {0,7}
    assert r[2] == pytest.approx(2 / 3)     # the truth-0 pred pixel is ignored: {2,8} vs {1,2,8}
    assert r[3] == 1.0
    assert r[4] == 1.0                      # the truth-0 pixel at idx 5 ignored
    assert r["mIoU"] == pytest.approx((2 / 3 + 2 / 3 + 1.0 + 1.0) / 4)
    # a class nobody predicts or scores has IoU 0, not NaN
    pred0 = np.zeros_like(pred)
    assert pm.iou_per_class(pred0, truth)[1] == 0.0


def test_validation_iou_scores_only_the_held_out_strip():
    # the cross-strip protocol (item E-9): each fold is scored on the
    # held-out strip only. All four classes are present on both strips;
    # pred is an oracle on the validating strip and 0 on the fit strip.
    h, w = 8, 16
    truth = np.zeros((h, w), np.int32)
    truth[0:2, :] = 1
    truth[2:4, :] = 2
    truth[4:6, :] = 3
    truth[6:8, :] = 4
    # right strip held out
    va_r = np.zeros((h, w), bool)
    va_r[:, 8:] = True
    pred = np.where(va_r, truth, 0).astype(np.int32)
    r = pm.validation_iou(pred, truth, va_r)
    assert r["mIoU"] == 1.0                 # the oracle scores a perfect fold
    assert r[1] == r[2] == r[3] == r[4] == 1.0
    # left strip held out: the same oracle property
    va_l = np.zeros((h, w), bool)
    va_l[:, :8] = True
    pred_l = np.where(va_l, truth, 0).astype(np.int32)
    assert pm.validation_iou(pred_l, truth, va_l)["mIoU"] == 1.0
    # the pre-fix full-frame evaluation scores the fit strip's zeros too,
    # so the same oracle lands at 0.5 - the regression that review E-9-1
    # (F1) caught in tools/train_pixel.py
    r_all = pm.iou_per_class(pred, truth)
    assert r_all["mIoU"] == pytest.approx(0.5)
    assert r_all["mIoU"] < 1.0


def test_training_mask_excludes_the_unknown_class():
    y = np.array([0, 1, 2, 0, 3, 4, 1, 0], np.int32)
    m = pm.training_mask(y)
    assert list(m) == [False, True, True, False, True, True, True, False]
    # the contract's nonzero labels are exactly the trainable rows
    assert np.array_equal(y[m], np.array([1, 2, 3, 4, 1]))


def test_fit_on_the_training_mask_never_learns_or_predicts_zero():
    X, y = _blobs(800, d=6)
    y = y.astype(np.int32)
    y[::7] = 0                                       # the contract's unknown/edge pixels
    m = pm.training_mask(y)
    clf = pm.fit_model("logreg", np.ascontiguousarray(X[m]), y[m])
    assert 0 not in clf.classes_
    assert set(clf.classes_) == {1, 2, 3, 4}
    pred = clf.predict(np.ascontiguousarray(X))      # also on the 0-rows
    assert (pred > 0).all()
    # the fit on the mask still separates the blobs
    assert (clf.predict(X[m]) == y[m]).mean() > 0.9


def test_train_strips_split_on_x_not_on_rows():
    h, w = 8, 24
    left, right = pm.train_strips(h, w, mid_x=12)
    # x of a flat (row-major) index is flat_index % width
    xx = (np.arange(h * w) % w).reshape(h, w)
    assert np.array_equal(left, xx < 12)
    assert np.array_equal(right, xx >= 12)
    assert np.array_equal(left.ravel(), (np.arange(h * w) % w) < 12)
    # with a split mask: only where split == 1
    split = np.zeros((h, w), np.uint8)
    split[:, :20] = 1
    l2, r2 = pm.train_strips(h, w, split, mid_x=12)
    assert l2[:, :12].all() and not l2[:, 12:].any()
    assert r2[:, 12:20].all() and not r2[:, 20:].any()
    # the split point is derived from the gap in the train columns:
    # train x 0-2 and 6-8 -> mid = ceil((2 + 6) / 2) = 4
    split2 = np.zeros((h, w), np.uint8)
    split2[:, :3] = 1
    split2[:, 6:9] = 1
    l3, r3 = pm.train_strips(h, w, split2)
    assert l3[:, :3].all() and not l3[:, 3:].any()
    assert r3[:, 6:9].all() and not r3[:, 9:].any()
    # no gap at all: mid falls back to w // 2
    split3 = np.zeros((h, w), np.uint8)
    split3[:, :12] = 1
    l4, r4 = pm.train_strips(h, w, split3)
    assert l4[:, :12].all() and not l4[:, 12:].any() and not r4.any()


def test_slic_cleanup_is_uniform_deterministic_and_removes_noise():
    rgb = synth.gradient(w=160, h=160)
    rng = np.random.default_rng(0)
    base = np.full((160, 160), 2, np.int32)
    base[40:120, 40:120] = 1
    noisy = base.copy()
    flip = rng.random(noisy.shape) < 0.1
    noisy[flip] = 1 + (noisy[flip] == 1)            # salt-and-pepper 1<->2
    out = pm.slic_cleanup(noisy, rgb, 16)
    assert out.shape == noisy.shape and out.dtype == np.int32
    assert np.array_equal(out, pm.slic_cleanup(noisy, rgb, 16))     # deterministic
    # the noise far from the block boundary is gone (the block is 40:120,
    # so the corner windows are far outside it)
    assert (out[60:100, 60:100] == 1).mean() > 0.95
    assert (out[10:35, 10:35] == 2).mean() > 0.9
    assert (out[125:-10, 125:-10] == 2).mean() > 0.9
    # size 0: the labels come back untouched
    assert np.array_equal(pm.slic_cleanup(noisy, rgb, 0), noisy)
    assert np.array_equal(pm.slic_cleanup(noisy, rgb, None), noisy)


def test_slic_cleanup_ties_go_to_the_smaller_id():
    rgb = synth.gradient(w=160, h=160)
    lab = np.full((160, 160), 3, np.int32)
    lab[:80, :] = 1                                 # 12800 px
    lab[80:, :] = 2                                 # 12800 px: an exact tie
    out = pm.slic_cleanup(lab, rgb, 400)            # one superpixel for all
    assert (out == 1).all()


def test_slic_labels_leaves_no_prediction_pixels_at_zero():
    # a validation strip: the top half is predicted, the bottom half is not
    sp = np.zeros((8, 8), np.int32)                 # one 8x8 superpixel grid
    lab = np.zeros(4 * 8, np.int32)
    lab[:2 * 8] = np.tile([1, 1, 2, 2], 4)          # 8 of each: an exact tie
    valid = np.zeros(4 * 8, bool)
    valid[:2 * 8] = True
    out = pm.slic_labels(sp, lab, 4, 8, valid=valid)
    assert (out[:2 * 8] == 1).all()                 # tie -> the smaller id
    assert (out[2 * 8:] == 0).all()                 # not predicted: stays 0


def _spec(algorithm="hgb", slic_size=0, **over):
    spec = {"version": pm.PIXEL_VERSION,
            "features_version": pixel_features.FEATURES_VERSION,
            "algorithm": algorithm, "slic_size": slic_size,
            "n_features": pixel_features.N_FEATURES,
            "feature_names": list(pixel_features.FEATURE_NAMES)}
    spec.update(over)
    return spec


def test_save_load_roundtrip_and_status(tmp_path, monkeypatch):
    monkeypatch.setenv("FLACA_MODELS_DIR", str(tmp_path))
    assert pm.load() is None                        # nothing there yet
    assert pm.status()["available"] is False
    X, y = _blobs(1500)
    clf = pm.fit_model("hgb", X, y)
    d = pm.model_dir()
    import os
    os.makedirs(d, exist_ok=True)
    joblib.dump(clf, os.path.join(d, "model.joblib"))
    with open(os.path.join(d, "spec.json"), "w") as f:
        json.dump(_spec(), f)
    got = pm.load()
    assert got is not None
    clf2, spec = got
    assert np.array_equal(clf2.predict(X), clf.predict(X))
    assert spec["algorithm"] == "hgb"
    st = pm.status()
    assert st["available"] is True and st["algorithm"] == "hgb" and st["slic_size"] == 0
    # a stale spec (another feature bank) must not load: the fallback wins
    with open(os.path.join(d, "spec.json")) as f:
        old = json.load(f)
    old["n_features"] = 99
    with open(os.path.join(d, "spec.json"), "w") as f:
        json.dump(old, f)
    assert pm.load() is None
    assert pm.status()["available"] is False
    # a v1-bank spec (no features_version: the Gabor-theta bug era) must
    # not load either, or a model trained on the wrong orientations would
    # be applied to the new features silently
    with open(os.path.join(d, "spec.json")) as f:
        old = json.load(f)
    old["n_features"] = pixel_features.N_FEATURES
    old.pop("features_version", None)
    with open(os.path.join(d, "spec.json"), "w") as f:
        json.dump(old, f)
    assert pm.load() is None
    assert pm.status()["available"] is False
