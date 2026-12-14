"""Tests for tools/train_condition_autocontext.py (item E-22).

The leakage protocol is the heart of the item, carried over from E-20:
  - the OOF probabilities come from the reused E-20 oof_fold verbatim
    (opposite-strip frozen HGB fits, fold-specific train-only DINO
    PCA);
  - the meta-classifier is fit on the 24 OOF rows of the two train
    strips only - no holdout pixel, even garbage sitting in the OOF
    buffer, may reach any fit or score;
  - the 24 rows of one strip are its OOF centre rows plus the strip-
    crop reflect101 Gaussian context, independent of the holdout.
The torch/weights-dependent paths (the real tiled channels, the
end-to-end smoke run) skip cleanly in the web-app test container.
"""
import importlib.util
import json
import os
import shutil

import joblib
import numpy as np
import pytest

import flaca.condition_autocontext as ca
import flaca.condition_fusion as cf
import flaca.features as features
import flaca.pixel_dino as pd
from flaca import pixel_features, pixel_model as pm

HERE = os.path.dirname(os.path.abspath(__file__))
TRAINER = os.path.join(HERE, "..", "tools", "train_condition_autocontext.py")


def _load_trainer():
    spec = importlib.util.spec_from_file_location("train_condition_autocontext_test", TRAINER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


trainer = _load_trainer()


def _have_model():
    """torch AND timm AND a usable weights file (flaca.features.status
    covers all three, as in the E-17/E-20 trainer tests)."""
    return bool(features.status()["available"])


NEEDS_MODEL = pytest.mark.skipif(
    not _have_model(),
    reason="torch, timm or the DINOv2 weights are not available here")


def _synthetic_strips(h, w):
    """Two full-height train strips with a holdout gap between them, and
    four learnable classes cycling through each strip's pixels."""
    left = np.zeros((h, w), bool)
    left[:, 0:8] = True
    right = np.zeros((h, w), bool)
    right[:, 12:20] = True
    ycond = np.zeros((h, w), np.uint8)
    y = (np.arange(h)[:, None] + np.arange(w)[None, :]) % 4 + 1
    for strip in (left, right):
        ycond[strip] = y[strip]
        for c in (1, 2, 3, 4):
            assert (ycond[strip] == c).sum() > 0
    return left, right, ycond


def test_display_size_keeps_the_longest_edge_at_1600():
    assert trainer.display_size(4032, 3024) == (1600, 1200)
    assert trainer.display_size(800, 600) == (800, 600)


def test_fit_and_validate_is_fit_on_the_train_strips_oof_rows_only():
    """The no-holdout-fit guarantee on the 24-channel rows: the saved
    meta sees exactly the 24 OOF rows of the two train strips
    (nonzero labels), the nested folds each see one strip's 24 rows,
    and garbage rows in the holdout gap of the OOF buffer change
    nothing - they are not selected at all."""
    h, w = 6, 20
    rng = np.random.default_rng(11)
    oof8 = rng.random((h * w, ca.CENTRE_CHANNELS)).astype(np.float32)
    # extreme garbage in the holdout gap: a meta that leaked it would
    # visibly tilt toward one class
    left, right, ycond = _synthetic_strips(h, w)
    holdout = np.ones((h, w), bool)
    holdout &= ~(left | right)
    oof8[holdout.ravel()] = 0.0
    oof8[holdout.ravel(), 0] = 1.0            # "pixel says class 1, fully"
    ycond[holdout] = 1
    # the gap rows are labelled too: a fit that leaked "every
    # nonzero-labelled row of the buffer" would fit them

    yc = ycond.ravel()
    li = np.flatnonzero(left.ravel())
    ri = np.flatnonzero(right.ravel())
    # the trainer's own construction of the 24 rows, per strip
    left24 = ca.strip_oof_24(oof8[li], left)
    right24 = ca.strip_oof_24(oof8[ri], right)
    meta, nested = trainer.fit_and_validate(left24, right24,
                                            ycond[left], ycond[right])

    # the saved meta == the fit on the UNION of the two strips' 24 rows
    X = np.concatenate((left24, right24))
    y = np.concatenate((ycond[left].astype(np.int32),
                        ycond[right].astype(np.int32)))
    nz = pm.training_mask(y)
    want = ca.fit_meta(X[nz], y[nz])
    assert np.array_equal(meta.coef_, want.coef_)
    assert np.array_equal(meta.intercept_, want.intercept_)

    # ...and NOT the fit on every nonzero-labelled band of the frame
    # buffer: a leaky implementation that also contexted and fitted
    # the holdout gap (extreme OOF values, all labelled 1) would give
    # a different (deterministic) meta
    gap = np.zeros((h, w), bool)
    gap[:, 8:12] = True
    assert not (gap & ~holdout).any()
    gi = np.flatnonzero(gap.ravel())
    gap24 = ca.strip_oof_24(oof8[gi], gap)
    leaked = ca.fit_meta(np.concatenate((X, gap24)),
                         np.concatenate((y, ycond[gap].astype(np.int32))))
    assert not np.array_equal(meta.coef_, leaked.coef_)

    # each nested fold: a meta fit on ONE strip's 24 rows, scored on
    # the OTHER strip's 24 rows - recomputed by hand, the table must
    # agree
    for name, (Xf, yf, Xv, yv) in (("left_to_right",
                                    (left24, ycond[left], right24, ycond[right])),
                                   ("right_to_left",
                                    (right24, ycond[right], left24, ycond[left]))):
        yf = yf.astype(np.int32)
        yv = yv.astype(np.int32)
        nzf = pm.training_mask(yf)
        m = ca.fit_meta(Xf[nzf], yf[nzf])
        pv = m.predict_proba(Xv)
        pred = np.asarray(m.classes_, np.int32)[np.argmax(pv, axis=1)]
        iou = pm.iou_per_class(pred, yv, classes=pm.CONDITION_CLASSES)
        for k, v in iou.items():
            assert nested[name][k] == pytest.approx(v, abs=1e-12), (name, k)


def test_fit_and_validate_nested_folds_fit_one_strip_only():
    """The nested proxy's per-direction meta must be fit on that
    direction's TRAIN strip's 24 rows only: a fold that leaked the
    other strip's rows would give a different (deterministic) fit."""
    h, w = 6, 20
    rng = np.random.default_rng(12)
    oof8 = rng.random((h * w, ca.CENTRE_CHANNELS)).astype(np.float32)
    left, right, ycond = _synthetic_strips(h, w)
    li = np.flatnonzero(left.ravel())
    ri = np.flatnonzero(right.ravel())
    yc = ycond.ravel()
    left24 = ca.strip_oof_24(oof8[li], left)
    right24 = ca.strip_oof_24(oof8[ri], right)
    _, nested = trainer.fit_and_validate(left24, right24,
                                         ycond[left], ycond[right])

    # left_to_right is scored on the RIGHT strip by a meta fit on the
    # LEFT 24 rows. Scoring the left-fitted meta by hand must
    # reproduce the table; a meta fit on the RIGHT rows (the leak)
    # must not be the same fit.
    yf = ycond[left].astype(np.int32)
    yv = ycond[right].astype(np.int32)
    nzf = pm.training_mask(yf)
    m_left = ca.fit_meta(left24[nzf], yf[nzf])
    nzr = pm.training_mask(yv)
    m_right = ca.fit_meta(right24[nzr], yv[nzr])
    pv = m_left.predict_proba(right24)
    pred = np.asarray(m_left.classes_, np.int32)[np.argmax(pv, axis=1)]
    iou = pm.iou_per_class(pred, yv, classes=pm.CONDITION_CLASSES)
    for k, v in iou.items():
        assert nested["left_to_right"][k] == pytest.approx(v, abs=1e-12), k
    # the two strips carry different label mixes, so the two fits
    # differ (sanity of the test itself: the leak is detectable)
    assert not np.array_equal(m_left.coef_, m_right.coef_)


def test_nested_proxy_maps_proba_columns_through_the_fitted_classes():
    """review E-20-1 F3, carried over: the nested proxy's
    predict_proba columns are ordered by the FITTED per-direction
    meta's own class order. A fitting strip that lacks a middle
    condition class (classes_ [1, 3, 4]) must not have its remaining
    columns relabelled through the fixed META_CLASSES."""
    h, w = 6, 20
    rng = np.random.default_rng(13)
    oof8 = rng.random((h * w, ca.CENTRE_CHANNELS)).astype(np.float32)
    left, right, ycond = _synthetic_strips(h, w)
    li = np.flatnonzero(left.ravel())
    ri = np.flatnonzero(right.ravel())
    # the LEFT strip (the fitting strip of left_to_right) sees only
    # classes 1, 3, 4: the fitted meta's classes_ becomes [1, 3, 4]
    yc = ycond.ravel().copy().astype(np.int32)
    yc[li] = np.tile([1, 3, 4], li.size // 3)
    assert set(np.unique(yc[li])) == {1, 3, 4}
    assert set(np.unique(yc[ri])) == {1, 2, 3, 4}
    left24 = ca.strip_oof_24(oof8[li], left)
    right24 = ca.strip_oof_24(oof8[ri], right)
    _, nested = trainer.fit_and_validate(left24, right24, yc[li], yc[ri])

    # by hand: fit on the left 24 rows only, score the right strip,
    # and map the argmax column through the FITTED meta's own classes_
    yf = yc[li]
    nzf = pm.training_mask(yf)
    m = ca.fit_meta(left24[nzf], yf[nzf])
    assert list(m.classes_) == [1, 3, 4]
    pv = m.predict_proba(right24)
    assert pv.shape == (ri.size, 3)
    pred = np.asarray(m.classes_, np.int32)[np.argmax(pv, axis=1)]
    want = pm.iou_per_class(pred, yc[ri], classes=pm.CONDITION_CLASSES)
    for k, v in want.items():
        assert nested["left_to_right"][k] == pytest.approx(v, abs=1e-12), k

    # the buggy fixed-META_CLASSES mapping gives a DIFFERENT table (the
    # test is not vacuous: the mislabelling is detectable on this data)
    pred_bad = np.array(ca.META_CLASSES, np.int32)[np.argmax(pv, axis=1)]
    bad = pm.iou_per_class(pred_bad, yc[ri], classes=pm.CONDITION_CLASSES)
    assert bad["mIoU"] != pytest.approx(want["mIoU"], abs=1e-12)


@NEEDS_MODEL
def test_folds_fit_their_own_train_only_pca(tmp_path):
    """The OOF path is the E-20 oof_fold reused verbatim: each fold's
    DINO PCA must be fitted exclusively on that fold's train tokens
    (the review E-17-1 F1 protocol, pinned here through the E-22
    trainer's own handle so the reuse cannot drift)."""
    rng = np.random.default_rng(7)
    rgb = np.empty((518, 518, 3), np.float32)
    rgb[:, :259] = (190, 70, 60) + 6 * rng.normal(size=(518, 259, 3))
    rgb[:, 259:] = (60, 70, 190) + 6 * rng.normal(size=(518, 259, 3))
    rgb = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
    h, w = rgb.shape[:2]

    tr_left = np.zeros((h, w), bool)
    tr_left[:, 0:172] = True
    tr_right = np.zeros((h, w), bool)
    tr_right[:, 345:518] = True

    r = rgb[..., 0].astype(np.float64)
    b = rgb[..., 2].astype(np.float64)
    br, lum = b - r, rgb.astype(np.float64).mean(axis=2)
    ycond = np.zeros((h, w), np.uint8)
    for strip in (tr_left, tr_right):
        mb, ml = np.median(br[strip]), np.median(lum[strip])
        ycond[strip & (br >= mb) & (lum >= ml)] = 1
        ycond[strip & (br >= mb) & (lum < ml)] = 2
        ycond[strip & (br < mb) & (lum >= ml)] = 3
        ycond[strip & (br < mb) & (lum < ml)] = 4
        for c in (1, 2, 3, 4):
            assert (ycond[strip] == c).sum() > 1000

    features.reset()
    tokens = pd.tile_tokens(rgb)
    features.reset()
    assert tokens is not None

    # the PCA each fold must use: its own train tokens only
    t_l = pd.train_tokens(tokens, tr_left)
    m_l, c_l, _ = pd.fit_pca(t_l)
    t_r = pd.train_tokens(tokens, tr_right)
    m_r, c_r, _ = pd.fit_pca(t_r)

    feats = np.zeros((h, w, pixel_features.N_FEATURES), np.float32)
    fold_l, meta_l = trainer.FUSION_TRAINER.oof_fold(tokens, feats, rgb, tr_left,
                                                     tr_right, ycond, str(tmp_path),
                                                     "left_to_right")
    fold_r, meta_r = trainer.FUSION_TRAINER.oof_fold(tokens, feats, rgb, tr_right,
                                                     tr_left, ycond, str(tmp_path),
                                                     "right_to_left")
    assert fold_l.shape == (int(tr_right.sum()), ca.CENTRE_CHANNELS)
    assert fold_r.shape == (int(tr_left.sum()), ca.CENTRE_CHANNELS)
    assert fold_l.dtype == np.float32
    # 8 channels = two probability vectors, each summing to 1
    assert np.allclose(fold_l.sum(axis=1), 2.0, atol=1e-4)
    assert meta_l["train_tokens"] == t_l.shape[0]
    assert np.array_equal(meta_l["pca_mean"], m_l)
    assert np.array_equal(meta_l["pca_comp"], c_l)
    assert meta_r["train_tokens"] == t_r.shape[0]
    assert np.array_equal(meta_r["pca_mean"], m_r)
    assert np.array_equal(meta_r["pca_comp"], c_r)
    assert set(meta_l["pixel"]) == {1, 2, 3, 4, "mIoU"}
    assert set(meta_l["dino"]) == {1, 2, 3, 4, "mIoU"}

    # ...and NOT the PCA of both strips (what a shared, leaky
    # implementation would use): the halves are different colours, so
    # the shared mean sits between the two fold means
    m_b, _, _ = pd.fit_pca(np.concatenate((t_l, t_r)))
    assert float(np.linalg.norm(m_b - m_l)) > 0.5
    assert float(np.linalg.norm(m_b - m_r)) > 0.5
    assert not np.array_equal(meta_l["pca_mean"], m_b)
    assert not np.array_equal(meta_r["pca_mean"], m_b)
    features.reset()


def _save_train_dir(directory, h, w, photo):
    """Two train strips with a gap: left (x 0-89) and right (x 240-329).

    The condition labels are the four quadrants of (blueness, luminance)
    inside the strips, so a colour/texture model can learn them."""
    os.makedirs(directory, exist_ok=True)
    from PIL import Image
    r = photo[..., 0].astype(np.float64)
    g = photo[..., 1].astype(np.float64)
    b = photo[..., 2].astype(np.float64)
    blue = b - r
    lum = (r + g + b) / 3
    strip = np.zeros((h, w), bool)
    strip[:, 0:90] = True
    strip[:, 240:330] = True
    mb, ml = np.median(blue[strip]), np.median(lum[strip])
    cond = np.zeros((h, w), np.uint8)
    cond[strip & (blue >= mb) & (lum >= ml)] = 1
    cond[strip & (blue >= mb) & (lum < ml)] = 2
    cond[strip & (blue < mb) & (lum >= ml)] = 3
    cond[strip & (blue < mb) & (lum < ml)] = 4
    for c in (1, 2, 3, 4):
        assert (cond == c).sum() > 200
    split = np.full((h, w), 2, np.uint8)
    split[:, 0:90] = 1
    split[:, 240:330] = 1
    Image.fromarray(cond).save(os.path.join(directory, "condition.png"))
    Image.fromarray(split).save(os.path.join(directory, "split.png"))
    return cond, split


def _save_toy_base(models_dir):
    """The existing all-TRAIN base models, as toy files the trainer pins
    by digest (the auto-context spec's guard reads these at train time)."""
    rng = np.random.default_rng(0)
    X = rng.normal(0, 3.0, size=(2000, pixel_features.N_FEATURES)).astype(np.float32)
    y = (np.arange(2000) % 4).astype(np.int32) + 1
    clf_p = pm.fit_model("logreg", X, y)
    d = os.path.join(models_dir, pm.PIXEL_VERSION)
    os.makedirs(d, exist_ok=True)
    joblib.dump(clf_p, os.path.join(d, "model.joblib"))
    with open(os.path.join(d, "spec.json"), "w") as f:
        json.dump({"version": pm.PIXEL_VERSION,
                   "features_version": pixel_features.FEATURES_VERSION,
                   "algorithm": "logreg", "slic_size": 0,
                   "n_features": pixel_features.N_FEATURES,
                   "feature_names": list(pixel_features.FEATURE_NAMES),
                   "classes": [1, 2, 3, 4]}, f)
    X = rng.normal(0, 3.0, size=(2000, pd.N_FEATURES)).astype(np.float32)
    clf_d = pm.fit_model("logreg", X, y)
    d = os.path.join(models_dir, pd.DINO_VERSION)
    os.makedirs(d, exist_ok=True)
    joblib.dump(clf_d, os.path.join(d, "model.joblib"))
    with open(os.path.join(d, "spec.json"), "w") as f:
        json.dump({"version": pd.DINO_VERSION,
                   "features_version": pixel_features.FEATURES_VERSION,
                   "algorithm": "logreg", "slic_size": 0,
                   "n_features": pd.N_FEATURES,
                   "feature_names": list(pd.FEATURE_NAMES),
                   "classes": [1, 2, 3, 4],
                   "dino": pd.dino_spec_block(np.zeros(384), np.eye(384)[:16],
                                              np.linspace(0.5, 0.01, 16), 1000)}, f)


@NEEDS_MODEL
def test_trainer_end_to_end_on_a_synthetic_photo(tmp_path, monkeypatch, capsys):
    import sys
    from PIL import Image
    import synth

    photo = synth.plaster_photo(w=518, h=560)
    photo_path = str(tmp_path / "photo.jpg")
    Image.fromarray(photo).save(photo_path, quality=95)
    h, w = photo.shape[:2]
    cond, split = _save_train_dir(str(tmp_path / "train"), h, w, photo)
    models = str(tmp_path / "models")
    os.makedirs(models, exist_ok=True)
    shutil.copyfile(features.weights_path(),
                    os.path.join(models, features.WEIGHTS_NAME))
    _save_toy_base(models)
    monkeypatch.setenv("FLACA_MODELS_DIR", models)

    old_argv = sys.argv
    sys.argv = ["train_condition_autocontext.py", "--image", photo_path,
                "--train", str(tmp_path / "train"),
                "--runs", str(tmp_path / "runs"),
                "--models", os.path.join(models, ca.AUTOCONTEXT_VERSION)]
    try:
        trainer.main()
    finally:
        sys.argv = old_argv
    features.reset()

    # the saved auto-context model: a SEPARATE model, the unchanged
    # meta recipe, the fixed context layout, the pinned bases
    with open(os.path.join(models, ca.AUTOCONTEXT_VERSION, "spec.json")) as f:
        spec = json.load(f)
    assert spec["version"] == ca.AUTOCONTEXT_VERSION
    assert spec["classes"] == [1, 2, 3, 4]
    assert spec["n_channels"] == ca.N_CHANNELS
    assert spec["channel_names"] == list(ca.CHANNEL_NAMES)
    assert spec["context"] == ca.context_block()
    assert spec["meta"] == cf.meta_spec_block()
    for name, _ in ca.BASES:
        p = os.path.join(models, name, "model.joblib")
        assert spec["bases"][name]["model_sha256"] == cf.sha256_file(p)
        sp = os.path.join(models, name, "spec.json")
        assert spec["bases"][name]["spec_sha256"] == cf.sha256_file(sp)
    assert spec["train_px"] == int((cond > 0).sum())

    # the run archive: both OOF folds (the reused E-20 protocol) and
    # the nested proxy, held-out-only, in both directions
    with open(str(tmp_path / "runs" / "metrics.json")) as f:
        m = json.load(f)
    assert m["n_channels"] == ca.N_CHANNELS
    assert m["context"] == ca.context_block()
    assert set(m["oof_folds"]) == {"left_to_right", "right_to_left"}
    left, right = pm.train_strips(h, w, split)
    assert m["oof_folds"]["left_to_right"]["held_out_px"] == int(right.sum())
    assert m["oof_folds"]["right_to_left"]["held_out_px"] == int(left.sum())
    for name in m["oof_folds"]:
        assert m["oof_folds"][name]["train_px"] <= pm.MAX_PX_PER_FIT
        assert m["oof_folds"][name]["base_pixel_per_class"]["mIoU"] > 0.3
        assert m["oof_folds"][name]["base_dino_per_class"]["mIoU"] > 0.3
        assert m["oof_folds"][name]["train_tokens"] > 0
    assert set(m["nested_cross_strip"]) == {"left_to_right", "right_to_left"}
    for name in m["nested_cross_strip"]:
        assert 0.0 <= m["nested_cross_strip"][name]["mIoU"] <= 1.0
    assert 0.0 <= m["nested_cross_strip_mean_miou"] <= 1.0
    for key in ("features_seconds", "dino_tiles_seconds", "oof_seconds",
                "meta_seconds", "preview_seconds", "total_seconds"):
        assert m["timing_seconds"][key] > 0

    # the guarded loader accepts exactly what the trainer wrote
    loaded = ca.autocontext_load()
    assert loaded is not None
    meta, spec2 = loaded
    assert spec2 == spec
    assert meta.n_features_in_ == ca.N_CHANNELS
    assert list(meta.classes_) == [1, 2, 3, 4]

    # the preview: the existing (toy) bases over the full frame, the
    # same reflect101 context, the meta and the unchanged tau-2
    # cleanup - the report's inference, archived
    assert m["preview"]["skipped"] is None
    assert os.path.exists(str(tmp_path / "runs" / "pred_condition.png"))
    pred = np.array(Image.open(str(tmp_path / "runs" / "pred_condition.png"))
                    .convert("L"))
    assert pred.shape == (h, w)
    total = sum(m["preview"]["prediction_shares_pct"].values())
    assert 99.0 < total <= 100.1       # rounded 2dp shares may drift by 0.1
