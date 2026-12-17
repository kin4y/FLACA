"""Wiring tests for the --dino-condition opt-in in tools/daily_report.py
(item E-17).

The report is run end to end on a small synthetic photo with
FLACA_MODELS_DIR pointed at a temp dir. The opt-in tiled-DINOv2 condition
model must:
  - take precedence over the default learned condition when loadable;
  - apply the SAME frozen persistence cleanup (topology.TAU_CONDITION) to
    its full-frame probabilities;
  - apply the existing pixel-colour-v1 palette only after the adopted
    (dino) condition (0 off the dino intact mask);
  - fall back to the default condition layer when the model is
    absent/stale, or when the 16 channels cannot be computed (no
    torch/weights, or the photo is shorter than one 518 px tile) - and on
    that fallback the contract label maps stay byte-identical to the
    unflagged report.

The torch/weights-dependent paths (the real tiled channels) skip cleanly
in the web-app test container.
"""
import importlib.util
import json
import os
import sys
import tempfile

import joblib
import numpy as np
import pytest
from PIL import Image

import flaca.colour_context as cc
import flaca.features as features
import flaca.pixel_dino as pd
import synth
from flaca import pixel_features, pixel_model as pm, topology

HERE = os.path.dirname(os.path.abspath(__file__))
DAILY_REPORT = os.path.join(HERE, "..", "tools", "daily_report.py")


def _load_daily_report():
    spec = importlib.util.spec_from_file_location("daily_report_dino_test", DAILY_REPORT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


daily = _load_daily_report()


def _have_torch():
    try:
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


NEEDS_MODEL = pytest.mark.skipif(
    not _have_torch() or not os.path.exists(features.weights_path()),
    reason="torch or the DINOv2 weights are not available here")


def _save_photo(directory, w=240, h=180):
    rgb = synth.plaster_photo(w=w, h=h)
    p = os.path.join(str(directory), "photo.jpg")
    Image.fromarray(rgb).save(p, quality=95)
    return p


def _run_report(photo, out, monkeypatch, extra=()):
    features.reset()
    old_argv = sys.argv
    sys.argv = ["daily_report.py", "--image", photo, "--out", out, *extra]
    try:
        daily.main()
    finally:
        sys.argv = old_argv
        features.reset()
    with open(os.path.join(out, "metrics.json")) as f:
        return json.load(f)


def _features_of(photo):
    rgb = np.asarray(Image.open(photo).convert("RGB"))
    with tempfile.TemporaryDirectory() as td:
        fp = os.path.join(td, "feat.mmap")
        pixel_features.write_features_mmap(rgb, fp)
        return pixel_features.read_features(fp, rgb.shape[:2])


def _save_toy_model(models_dir, algorithm="hgb", slic_size=0):
    rng = np.random.default_rng(0)
    X = rng.normal(0, 3.0, size=(4000, pixel_features.N_FEATURES)).astype(np.float32)
    y = (X[:, 0] > 0).astype(np.int32) * 2 + 1          # two classes, 1 and 3
    clf = pm.fit_model(algorithm, X, y)
    os.makedirs(models_dir, exist_ok=True)
    joblib.dump(clf, os.path.join(models_dir, "model.joblib"))
    spec = {"version": pm.PIXEL_VERSION,
            "features_version": pixel_features.FEATURES_VERSION,
            "algorithm": algorithm, "slic_size": slic_size,
            "n_features": pixel_features.N_FEATURES,
            "feature_names": list(pixel_features.FEATURE_NAMES)}
    with open(os.path.join(models_dir, "spec.json"), "w") as f:
        json.dump(spec, f)
    return clf


def _save_toy_colour_model(models_dir, algorithm="logreg", slic_size=0):
    rng = np.random.default_rng(1)
    X = rng.normal(0, 3.0, size=(4000, pixel_features.N_FEATURES)).astype(np.float32)
    y = (np.arange(4000) % 2).astype(np.int32) * 2 + 1      # palette ids 1 and 3
    clf = pm.fit_model(algorithm, X, y)
    os.makedirs(models_dir, exist_ok=True)
    joblib.dump(clf, os.path.join(models_dir, "model.joblib"))
    spec = {"version": pm.COLOUR_VERSION,
            "features_version": pixel_features.FEATURES_VERSION,
            "algorithm": algorithm, "slic_size": slic_size,
            "n_features": pixel_features.N_FEATURES,
            "feature_names": list(pixel_features.FEATURE_NAMES),
            "classes": list(pm.COLOUR_CLASSES)}
    with open(os.path.join(models_dir, "spec.json"), "w") as f:
        json.dump(spec, f)
    return clf


def _save_toy_dino(models_dir, algorithm="logreg", slic_size=0):
    """A valid 59-feature dino model: the loader accepts it, but the dino
    block's PCA is synthetic (zero mean, identity components) - enough to
    exercise the guarded path and the report wiring without a real fit."""
    rng = np.random.default_rng(2)
    X = rng.normal(0, 3.0, size=(4000, pd.N_FEATURES)).astype(np.float32)
    y = (np.arange(4000) % 4).astype(np.int32) + 1          # condition 1,2,3,4
    clf = pm.fit_model(algorithm, X, y)
    d = os.path.join(models_dir, pd.DINO_VERSION)
    os.makedirs(d, exist_ok=True)
    joblib.dump(clf, os.path.join(d, "model.joblib"))
    spec = {"version": pd.DINO_VERSION,
            "features_version": pixel_features.FEATURES_VERSION,
            "algorithm": algorithm, "slic_size": slic_size,
            "n_features": pd.N_FEATURES,
            "feature_names": list(pd.FEATURE_NAMES),
            "classes": [1, 2, 3, 4],
            "dino": pd.dino_spec_block(np.zeros(384), np.eye(384)[:16],
                                       np.linspace(0.5, 0.01, 16), 1000)}
    with open(os.path.join(d, "spec.json"), "w") as f:
        json.dump(spec, f)
    return clf


def _save_toy_context(models_dir):
    """A valid 49-feature context colour model (the loader accepts it):
    the 43 pixel features + the six neighbourhood colour means (item E-18),
    so it can be combined with the dino condition below."""
    rng = np.random.default_rng(2)
    X = rng.normal(0, 3.0, size=(4000, cc.N_FEATURES)).astype(np.float32)
    y = (np.arange(4000) % 5).astype(np.int32) + 1          # palette ids 1..5
    clf = pm.fit_model("logreg", X, y)
    d = os.path.join(models_dir, cc.CONTEXT_MODEL_VERSION)
    os.makedirs(d, exist_ok=True)
    joblib.dump(clf, os.path.join(d, "model.joblib"))
    spec = {"version": cc.CONTEXT_MODEL_VERSION,
            "features_version": pixel_features.FEATURES_VERSION,
            "context_version": cc.CONTEXT_VERSION,
            "context_sigmas": list(cc.SIGMAS),
            "algorithm": "logreg", "slic_size": 0,
            "n_features": cc.N_FEATURES,
            "feature_names": list(cc.FEATURE_NAMES),
            "classes": [1, 2, 3, 4, 5]}
    with open(os.path.join(d, "spec.json"), "w") as f:
        json.dump(spec, f)
    return clf


def _label_bytes(out):
    cond = open(os.path.join(out, "labels", "condition.png"), "rb").read()
    colour = open(os.path.join(out, "labels", "colour.png"), "rb").read()
    return cond, colour


# --------------------------------------------------------------------------------------
# The dino_condition_labels helper (no torch needed for the degenerate paths)
# --------------------------------------------------------------------------------------

def test_dino_condition_labels_none_without_the_model(tmp_path, monkeypatch):
    monkeypatch.setenv("FLACA_MODELS_DIR", str(tmp_path / "models"))
    rgb = synth.plaster_photo(w=600, h=560)
    assert daily.dino_condition_labels(rgb) is None


def test_dino_condition_labels_none_when_shorter_than_one_tile(tmp_path, monkeypatch):
    # a loadable model, but a photo shorter than one 518 px tile on an
    # axis: the channels cannot be computed, so the helper reports None
    # (the report then falls back) rather than raising
    monkeypatch.setenv("FLACA_MODELS_DIR", str(tmp_path / "models"))
    _save_toy_dino(str(tmp_path / "models"))
    assert pd.dino_load() is not None
    rgb = synth.plaster_photo(w=240, h=180)
    assert daily.dino_condition_labels(rgb) is None


@NEEDS_MODEL
def test_dino_condition_labels_apply_the_frozen_cleanup(tmp_path, monkeypatch):
    # the written grid is exactly the full-frame dino probabilities
    # cleaned at the frozen scale - the same contract as the default
    # learned condition (item E-13), not a raw argmax
    import shutil
    models = str(tmp_path / "models")
    os.makedirs(models, exist_ok=True)
    shutil.copyfile(features.weights_path(),
                    os.path.join(models, features.WEIGHTS_NAME))
    monkeypatch.setenv("FLACA_MODELS_DIR", models)
    _save_toy_dino(models)
    rgb = synth.plaster_photo(w=518, h=560)
    feats = _features_of_from_rgb(rgb)
    res = daily.dino_condition_labels(rgb, feats=feats)
    assert res is not None
    labels, proba, classes, dspec = res
    assert labels.shape == rgb.shape[:2] and labels.dtype == np.uint8
    assert proba.shape == rgb.shape[:2] + (len(classes),)
    assert classes == [1, 2, 3, 4]
    want = topology.clean_layer(proba, classes, topology.TAU_CONDITION).astype(np.uint8)
    assert np.array_equal(labels, want)
    assert set(np.unique(labels)) <= {0, 1, 2, 3, 4}
    features.reset()


def _features_of_from_rgb(rgb):
    with tempfile.TemporaryDirectory() as td:
        fp = os.path.join(td, "feat.mmap")
        pixel_features.write_features_mmap(rgb, fp)
        return pixel_features.read_features(fp, rgb.shape[:2])


# --------------------------------------------------------------------------------------
# Report-level fallbacks (no torch needed): the flag must land back on the
# default condition layer, byte-identical contract labels
# --------------------------------------------------------------------------------------

def test_dino_flag_without_the_model_keeps_the_default(tmp_path, monkeypatch):
    # pixel-v1 + colour present (the learned default), no dino model:
    # --dino-condition falls back to the default and the contract labels
    # are byte-identical to the unflagged report
    monkeypatch.setenv("FLACA_MODELS_DIR", str(tmp_path / "models"))
    _save_toy_model(str(tmp_path / "models" / "pixel-v1"))
    _save_toy_colour_model(str(tmp_path / "models" / pm.COLOUR_VERSION))
    photo = _save_photo(tmp_path)

    metrics_a = _run_report(photo, str(tmp_path / "a"), monkeypatch)
    metrics_b = _run_report(photo, str(tmp_path / "b"), monkeypatch,
                            extra=("--dino-condition",))
    assert metrics_b["labels_model"] == metrics_a["labels_model"]
    assert "dino" not in metrics_b["labels_model"]
    assert _label_bytes(str(tmp_path / "a")) == _label_bytes(str(tmp_path / "b"))


def test_dino_flag_with_valid_model_but_small_photo_keeps_the_default(tmp_path, monkeypatch):
    # a LOADABLE dino model, but the photo is shorter than one 518 px
    # tile, so the 16 channels cannot be computed: the report falls back
    # to the default condition layer and the labels stay byte-identical
    monkeypatch.setenv("FLACA_MODELS_DIR", str(tmp_path / "models"))
    _save_toy_model(str(tmp_path / "models" / "pixel-v1"))
    _save_toy_colour_model(str(tmp_path / "models" / pm.COLOUR_VERSION))
    _save_toy_dino(str(tmp_path / "models"))
    assert pd.dino_load() is not None
    photo = _save_photo(tmp_path)                       # 240x180 < 518

    metrics_a = _run_report(photo, str(tmp_path / "a"), monkeypatch)
    metrics_b = _run_report(photo, str(tmp_path / "b"), monkeypatch,
                            extra=("--dino-condition",))
    assert metrics_b["labels_model"] == metrics_a["labels_model"]
    assert "dino" not in metrics_b["labels_model"]
    assert _label_bytes(str(tmp_path / "a")) == _label_bytes(str(tmp_path / "b"))


def test_dino_flag_with_stale_model_keeps_the_default(tmp_path, monkeypatch):
    # a dino spec that is stale (wrong feature bank) is refused by the
    # loader, so the flag falls back to the default condition layer
    monkeypatch.setenv("FLACA_MODELS_DIR", str(tmp_path / "models"))
    _save_toy_model(str(tmp_path / "models" / "pixel-v1"))
    _save_toy_colour_model(str(tmp_path / "models" / pm.COLOUR_VERSION))
    _save_toy_dino(str(tmp_path / "models"))
    d = os.path.join(str(tmp_path / "models"), pd.DINO_VERSION, "spec.json")
    with open(d) as f:
        spec = json.load(f)
    spec["n_features"] = pixel_features.N_FEATURES       # stale: 43, not 59
    with open(d, "w") as f:
        json.dump(spec, f)
    assert pd.dino_load() is None
    photo = _save_photo(tmp_path)

    metrics_a = _run_report(photo, str(tmp_path / "a"), monkeypatch)
    metrics_b = _run_report(photo, str(tmp_path / "b"), monkeypatch,
                            extra=("--dino-condition",))
    assert metrics_b["labels_model"] == metrics_a["labels_model"]
    assert _label_bytes(str(tmp_path / "a")) == _label_bytes(str(tmp_path / "b"))


# --------------------------------------------------------------------------------------
# The dino condition actually applied (torch + weights + a photo that tiles)
# --------------------------------------------------------------------------------------

@NEEDS_MODEL
def test_dino_flag_applies_the_dino_condition_and_colour_contract(tmp_path, monkeypatch):
    # a photo that tiles (>=518 on both axes), a loadable dino model and
    # the colour model: --dino-condition drives 03 and labels/condition.png
    # from the cleaned dino probabilities, and the existing pixel-colour-v1
    # palette is applied only after the adopted (dino) condition
    import shutil
    models = str(tmp_path / "models")
    os.makedirs(models, exist_ok=True)
    shutil.copyfile(features.weights_path(),
                    os.path.join(models, features.WEIGHTS_NAME))
    monkeypatch.setenv("FLACA_MODELS_DIR", models)
    _save_toy_colour_model(os.path.join(models, pm.COLOUR_VERSION))
    _save_toy_dino(models)
    photo = _save_photo(tmp_path, w=518, h=560)
    out = str(tmp_path / "out")
    metrics = _run_report(photo, out, monkeypatch, extra=("--dino-condition",))

    assert metrics["labels_model"].startswith("pixel-dino-v1")
    assert "tiled DINOv2" in metrics["condition"]["model"]
    assert metrics["topology"]["tau_condition"] == topology.TAU_CONDITION
    assert "colour_model" in metrics
    assert metrics["colour_model"].get("cleanup_tau") == topology.TAU_COLOUR

    # the written condition grid is exactly the cleaned dino probabilities
    rgb = np.asarray(Image.open(photo).convert("RGB"))
    clf_d, dspec = pd.dino_load()
    d = dspec["dino"]
    with tempfile.TemporaryDirectory() as td:
        dp = os.path.join(td, "dino.mmap")
        assert pd.compute_dino_channels(
            rgb, np.asarray(d["pca_mean"], np.float64),
            np.asarray(d["pca_components"], np.float64), dp) == dp
        dino_stack = pd.read_dino(dp, rgb.shape[:2])
        proba = pd.predict_proba_rows(clf_d, _features_of(photo), dino_stack, clf_d.classes_)
    want = topology.clean_layer(proba, [int(c) for c in clf_d.classes_],
                                topology.TAU_CONDITION).astype(np.uint8)
    cond = np.array(Image.open(os.path.join(out, "labels", "condition.png")))
    assert np.array_equal(cond, want)

    # the colour contract after the adopted (dino) condition: palette ids
    # only on the dino intact (1) pixels, and one id per intact pixel
    colour = np.array(Image.open(os.path.join(out, "labels", "colour.png")))
    assert ((colour > 0) & (cond != 1)).sum() == 0
    assert ((cond == 1) & (colour == 0)).sum() == 0
    features.reset()


# --------------------------------------------------------------------------------------
# The E-19 combination: --dino-condition and --context-colour together.
# The dino flag drives the condition layer, the context flag drives the colour
# layer; the two must compose, the colour written only on the dino intact mask.
# --------------------------------------------------------------------------------------

@NEEDS_MODEL
def test_dino_flag_with_context_colour_uses_both_layers(tmp_path, monkeypatch):
    # both opt-ins at once on a photo that tiles (>= 518 px on both axes):
    # --dino-condition drives 03 and labels/condition.png from the cleaned
    # dino probabilities, and --context-colour drives labels/colour.png from
    # the cleaned 49-feature context palette on the dino intact mask
    # (item E-19). The context palette takes precedence over the default
    # colour layer, and --context-colour must not touch the condition.
    import shutil
    models = str(tmp_path / "models")
    os.makedirs(models, exist_ok=True)
    shutil.copyfile(features.weights_path(),
                    os.path.join(models, features.WEIGHTS_NAME))
    monkeypatch.setenv("FLACA_MODELS_DIR", models)
    _save_toy_colour_model(os.path.join(models, pm.COLOUR_VERSION))   # default colour
    _save_toy_context(models)                                          # context colour
    _save_toy_dino(models)                                             # dino condition
    photo = _save_photo(tmp_path, w=518, h=560)
    out = str(tmp_path / "out")
    metrics = _run_report(photo, out, monkeypatch,
                          extra=("--dino-condition", "--context-colour"))

    # both layers named in the provenance: the dino condition, and the
    # context palette (not the default 43-feature palette) for the colour
    assert metrics["labels_model"].startswith("pixel-dino-v1")
    assert "pixel-colour-context-v1" in metrics["labels_model"]
    assert metrics["colour_model"]["n_features"] == cc.N_FEATURES
    assert metrics["colour_model"]["context_version"] == cc.CONTEXT_VERSION
    assert metrics["colour_model"]["cleanup_tau"] == topology.TAU_COLOUR
    assert metrics["topology"]["tau_condition"] == topology.TAU_CONDITION

    # the condition is byte-identical to the --dino-condition-only run:
    # --context-colour must not touch the condition layer
    _run_report(photo, str(tmp_path / "dino_only"), monkeypatch,
                extra=("--dino-condition",))
    assert open(os.path.join(out, "labels", "condition.png"), "rb").read() == \
        open(os.path.join(str(tmp_path / "dino_only"), "labels", "condition.png"),
             "rb").read()

    # the colour is exactly the cleaned 49-feature context probabilities
    # with colour 0 only off the dino intact mask (the E-13 contract)
    rgb = np.asarray(Image.open(photo).convert("RGB"))
    clf_x, _ = cc.context_load()
    feats = _features_of_from_rgb(rgb)
    with tempfile.TemporaryDirectory() as td:
        cp = os.path.join(td, "c.mmap")
        cc.write_context_mmap(rgb, cp)
        ctx = cc.read_context(cp, rgb.shape[:2])
        proba = cc.predict_proba_rows(clf_x, feats, ctx, clf_x.classes_)
    want_full = topology.clean_layer(
        proba, [int(c) for c in clf_x.classes_], topology.TAU_COLOUR,
        unknown="argmax").astype(np.uint8)
    cond = np.array(Image.open(os.path.join(out, "labels", "condition.png")))
    want = np.where(cond == 1, want_full, 0).astype(np.uint8)
    colour = np.array(Image.open(os.path.join(out, "labels", "colour.png")))
    assert np.array_equal(colour, want)
    assert ((colour > 0) & (cond != 1)).sum() == 0
    assert ((cond == 1) & (colour == 0)).sum() == 0
    features.reset()
