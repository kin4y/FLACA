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


def test_corrupt_model_files_count_as_absent(tmp_path, monkeypatch):
    # item E-11: a half-written (torn-off) model or spec file must count
    # as absent - the report falls back to the engine, it does not crash
    import os
    monkeypatch.setenv("FLACA_MODELS_DIR", str(tmp_path))
    X, y = _blobs(1500)
    d = pm.model_dir()
    os.makedirs(d, exist_ok=True)
    joblib.dump(pm.fit_model("hgb", X, y), os.path.join(d, "model.joblib"))
    with open(os.path.join(d, "spec.json"), "w") as f:
        json.dump(_spec(), f)
    assert pm.load() is not None and pm.status()["available"] is True
    with open(os.path.join(d, "model.joblib"), "wb") as f:
        f.write(b"not a joblib archive")
    assert pm.load() is None
    # the spec is still valid here: 'available' means loadable, so
    # status must already say absent (review E-11-1 F2)
    assert pm.status()["available"] is False
    with open(os.path.join(d, "spec.json"), "wb") as f:
        f.write(b"{ not json")
    assert pm.load() is None
    assert pm.status()["available"] is False
    # the colour layer behaves the same way
    d2 = pm.colour_model_dir()
    os.makedirs(d2, exist_ok=True)
    joblib.dump(pm.fit_model("logreg", X, y), os.path.join(d2, "model.joblib"))
    spec = {"version": pm.COLOUR_VERSION,
            "features_version": pixel_features.FEATURES_VERSION,
            "algorithm": "logreg", "slic_size": 0,
            "n_features": pixel_features.N_FEATURES,
            "feature_names": list(pixel_features.FEATURE_NAMES),
            "classes": list(pm.COLOUR_CLASSES)}
    with open(os.path.join(d2, "spec.json"), "w") as f:
        json.dump(spec, f)
    assert pm.colour_load() is not None and pm.colour_status()["available"] is True
    with open(os.path.join(d2, "model.joblib"), "wb") as f:
        f.write(b"not a joblib archive")
    assert pm.colour_load() is None
    assert pm.colour_status()["available"] is False
    with open(os.path.join(d2, "spec.json"), "wb") as f:
        f.write(b"{ not json")
    assert pm.colour_load() is None
    assert pm.colour_status()["available"] is False


def test_valid_non_object_specs_count_as_absent(tmp_path, monkeypatch):
    # review E-11-1 F1: spec.json may hold valid JSON that is not an
    # object (null, an array, a scalar, a string). The loaders must
    # treat it as absent, not raise AttributeError on spec.get.
    import os
    monkeypatch.setenv("FLACA_MODELS_DIR", str(tmp_path))
    X, y = _blobs(1500)
    d = pm.model_dir()
    os.makedirs(d, exist_ok=True)
    joblib.dump(pm.fit_model("hgb", X, y), os.path.join(d, "model.joblib"))
    for value in (None, [1, 2], 42, "pixel-v1"):
        with open(os.path.join(d, "spec.json"), "w") as f:
            json.dump(value, f)
        assert pm.load() is None
        assert pm.status()["available"] is False
    d2 = pm.colour_model_dir()
    os.makedirs(d2, exist_ok=True)
    joblib.dump(pm.fit_model("logreg", X, y), os.path.join(d2, "model.joblib"))
    for value in (None, [1, 2], 42, "pixel-colour-v1"):
        with open(os.path.join(d2, "spec.json"), "w") as f:
            json.dump(value, f)
        assert pm.colour_load() is None
        assert pm.colour_status()["available"] is False
    # a valid dict spec loads again: the model file was never the problem
    with open(os.path.join(d, "spec.json"), "w") as f:
        json.dump(_spec(), f)
    assert pm.load() is not None and pm.status()["available"] is True


def test_incomplete_object_specs_count_as_absent(tmp_path, monkeypatch):
    # review E-11-2 F1: an object spec that is missing the algorithm
    # (or has a disallowed algorithm / a bad SLIC size) must count as
    # absent - the unflagged default report would otherwise KeyError on
    # spec['algorithm'] instead of falling back to the engine.
    import os
    monkeypatch.setenv("FLACA_MODELS_DIR", str(tmp_path))
    X, y = _blobs(1500)
    d = pm.model_dir()
    os.makedirs(d, exist_ok=True)
    joblib.dump(pm.fit_model("hgb", X, y), os.path.join(d, "model.joblib"))
    base = _spec()
    broken_no_algorithm = {k: v for k, v in base.items() if k != "algorithm"}
    for broken in (broken_no_algorithm,
                   dict(base, algorithm="xgboost"),
                   dict(base, slic_size="fast"),
                   dict(base, slic_size=64)):
        with open(os.path.join(d, "spec.json"), "w") as f:
            json.dump(broken, f)
        assert pm.load() is None
        assert pm.status()["available"] is False
    # the colour layer behaves the same way
    d2 = pm.colour_model_dir()
    os.makedirs(d2, exist_ok=True)
    joblib.dump(pm.fit_model("logreg", X, y), os.path.join(d2, "model.joblib"))
    cbase = {"version": pm.COLOUR_VERSION,
             "features_version": pixel_features.FEATURES_VERSION,
             "algorithm": "logreg", "slic_size": 0,
             "n_features": pixel_features.N_FEATURES,
             "feature_names": list(pixel_features.FEATURE_NAMES),
             "classes": list(pm.COLOUR_CLASSES)}
    cno_algorithm = {k: v for k, v in cbase.items() if k != "algorithm"}
    for broken in (cno_algorithm,
                   dict(cbase, algorithm="xgboost"),
                   dict(cbase, slic_size=64)):
        with open(os.path.join(d2, "spec.json"), "w") as f:
            json.dump(broken, f)
        assert pm.colour_load() is None
        assert pm.colour_status()["available"] is False
    # the complete specs load again
    with open(os.path.join(d, "spec.json"), "w") as f:
        json.dump(base, f)
    with open(os.path.join(d2, "spec.json"), "w") as f:
        json.dump(cbase, f)
    assert pm.load() is not None and pm.colour_load() is not None


def test_predict_proba_rows_chunked_is_exact():
    # item E-13: the cleanup needs the probabilities, not the argmax -
    # the row-chunked grid must equal the one-shot predict_proba
    from sklearn.linear_model import LogisticRegression
    rng = np.random.default_rng(3)
    feats = rng.random((20, 17, 5))
    clf = LogisticRegression().fit(feats.reshape(-1, 5), rng.integers(0, 3, 20 * 17))
    got = pm.predict_proba_rows(clf, feats, clf.classes_, row_chunk=3)
    want = clf.predict_proba(feats.reshape(-1, 5)).reshape(20, 17, -1)
    assert got.shape == (20, 17, len(clf.classes_))
    assert np.allclose(got, want, atol=1e-6)
    with pytest.raises(ValueError):
        pm.predict_proba_rows(clf, feats, [1, 0, 2])


# --------------------------------------------------------------------------------------
# The colour layer (item E-10)
# --------------------------------------------------------------------------------------

def test_colour_training_mask_only_intact_paint_pixels():
    cond = np.array([1, 1, 2, 3, 4, 1, 1, 1, 2, 1], np.int32)
    colour = np.array([1, 5, 1, 2, 3, 6, 7, 0, 2, 3], np.int32)
    m = pm.colour_training_mask(cond, colour)
    # intact (cond 1) with a paint id 1..5 only
    assert list(m) == [True, True, False, False, False, False, False, False, False, True]
    # cond 1 with the scene-region ids 6 (gray) and 7 (not paint) is NOT
    # trainable: those classes must never become paint ids (item E-10)
    assert not pm.colour_training_mask(np.array([1, 1]), np.array([6, 7])).any()
    # the contract's 0 (unknown/edge) is never trainable
    assert not pm.colour_training_mask(np.array([1]), np.array([0]))[0]
    # works on 2-D masks too
    m2 = pm.colour_training_mask(np.array([[1, 2]]), np.array([[1, 3]]))
    assert list(m2) == [True, False]


def test_colour_iou_oracle_sits_at_the_contract_ceiling():
    # the scorer's colour classes are 1..7; the contract forbids
    # predicting 6 (gray) and 7 (not paint) - colour 0 on loss, stains
    # and not-mural - so even an oracle that gets every intact-paint
    # pixel right caps at a 5/7 mean IoU
    h, w = 14, 16
    cond = np.zeros((h, w), np.int32)
    truth = np.zeros((h, w), np.int32)
    cond[0:10, :] = 1                          # the intact rows
    for c in range(5):                         # all five paint classes present
        truth[2 * c:2 * c + 2, :] = c + 1
    truth[10:12, :] = 6
    truth[12:14, :] = 7
    va = np.zeros((h, w), bool)
    va[:, 8:] = True
    pred = np.where(va & (cond == 1), truth, 0).astype(np.int32)
    r = pm.validation_iou(pred, truth, va, classes=pm.SCORER_COLOUR_CLASSES)
    assert r[1] == r[2] == r[3] == r[4] == r[5] == 1.0
    assert r[6] == 0.0 and r[7] == 0.0         # 6/7 can never be predicted
    assert r["mIoU"] == pytest.approx(5 / 7)
    # the scorer's 7-class scheme is what the colour layer validates with
    assert set(pm.SCORER_COLOUR_CLASSES) == {1, 2, 3, 4, 5, 6, 7}


def test_predict_colour_only_on_the_intact_pixels():
    X, y = _blobs(2000, d=43)
    clf = pm.fit_model("logreg", X, y)
    h, w = 40, 50
    feats = np.ascontiguousarray(X[:h * w].reshape(h, w, 43), np.float32)
    intact = np.zeros((h, w), bool)
    intact[5:20, 10:40] = True
    out = pm.predict_colour(clf, feats, intact, row_chunk=7)
    assert out.shape == (h, w) and out.dtype == np.int32
    assert (out[~intact] == 0).all()               # 0 on loss, stains, not mural
    sub = out[intact]
    direct = clf.predict(np.ascontiguousarray(feats[intact]))
    assert np.array_equal(sub, direct)
    assert set(np.unique(out)) <= {0, 1, 2, 3, 4}
    # a frame with no intact paint at all comes back all 0, no crash
    assert not pm.predict_colour(clf, feats, np.zeros((h, w), bool)).any()
    # a flat (h*w,) intact mask is accepted
    out2 = pm.predict_colour(clf, feats, intact.ravel(), row_chunk=9)
    assert np.array_equal(out, out2)


def test_colour_slic_vote_never_crosses_the_non_intact_pixels():
    rgb = synth.gradient(w=160, h=160)
    lab = np.zeros((160, 160), np.int32)
    lab[20:80, 20:80] = 1                          # 60x60 of class 1
    lab[80:140, 20:80] = 2                         # 60x60 of class 2
    out = pm.slic_cleanup(lab, rgb, 400)           # one superpixel for all
    # the majority over the PAINTED pixels decides (3600 vs 3600 is a tie
    # -> the smaller id), and the non-intact (0) pixels stay 0: the vote
    # never merges across loss, stains or not-mural (item E-10)
    assert (out[lab > 0] == 1).all()
    assert (out[lab == 0] == 0).all()
    # with a majority, the minority painted block is cleaned to the winner
    lab2 = np.zeros((160, 160), np.int32)
    lab2[20:120, 20:120] = 3
    lab2[100:120, 100:120] = 4                      # a small 20x20 class-4 patch
    out2 = pm.slic_cleanup(lab2, rgb, 400)
    assert (out2[lab2 > 0] == 3).all()
    assert (out2[lab2 == 0] == 0).all()
    # size 0: untouched
    assert np.array_equal(pm.slic_cleanup(lab, rgb, 0), lab)


def test_colour_save_load_roundtrip_and_status(tmp_path, monkeypatch):
    import os
    monkeypatch.setenv("FLACA_MODELS_DIR", str(tmp_path))
    assert pm.colour_load() is None
    assert pm.colour_status()["available"] is False
    X, y = _blobs(1500, d=6)
    clf = pm.fit_model("logreg", X, y)
    d = pm.colour_model_dir()
    os.makedirs(d, exist_ok=True)
    joblib.dump(clf, os.path.join(d, "model.joblib"))
    spec = {"version": pm.COLOUR_VERSION,
            "features_version": pixel_features.FEATURES_VERSION,
            "algorithm": "logreg", "slic_size": 8,
            "n_features": pixel_features.N_FEATURES,
            "feature_names": list(pixel_features.FEATURE_NAMES),
            "classes": list(pm.COLOUR_CLASSES)}
    with open(os.path.join(d, "spec.json"), "w") as f:
        json.dump(spec, f)
    got = pm.colour_load()
    assert got is not None
    clf2, spec2 = got
    assert np.array_equal(clf2.predict(X), clf.predict(X))
    assert spec2["slic_size"] == 8
    st = pm.colour_status()
    assert st["available"] is True and st["algorithm"] == "logreg" and st["slic_size"] == 8
    # the two layers coexist: a condition spec in the other dir is
    # unaffected, and a condition spec here must not load as a colour model
    with open(os.path.join(d, "spec.json")) as f:
        old = json.load(f)
    old["version"] = pm.PIXEL_VERSION
    old["classes"] = list(pm.CONDITION_CLASSES)
    with open(os.path.join(d, "spec.json"), "w") as f:
        json.dump(old, f)
    assert pm.colour_load() is None
    assert pm.colour_status()["available"] is False
    # a stale feature bank is refused like for the condition layer
    with open(os.path.join(d, "spec.json")) as f:
        old = json.load(f)
    old["version"] = pm.COLOUR_VERSION
    old["classes"] = list(pm.COLOUR_CLASSES)
    old["n_features"] = 99
    with open(os.path.join(d, "spec.json"), "w") as f:
        json.dump(old, f)
    assert pm.colour_load() is None
