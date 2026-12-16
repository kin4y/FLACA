"""Wiring tests for the E-25 default promotion in tools/daily_report.py.

The scored E-19 combination (the tiled-DINOv2 condition model, item
E-17, plus the multiscale-context colour palette, item E-18) becomes
the no-flags default when its model files are present:
  - on a photo that tiles (torch + weights available), the no-flags
    report is byte-identical to the --dino-condition --context-colour
    run;
  - each layer falls back independently to the previous default
    (pixel-v1 condition, pixel-colour-v1 colour, then the engine)
    when its model is absent, stale or cannot run (no torch/weights,
    or the photo shorter than one 518 px tile);
  - --learned-condition / --learned-colour explicitly select the
    legacy layers; --engine-* still force the engine; --dino-condition
    and --context-colour are accepted compatibility no-ops.

The --fusion-condition / --autocontext-condition precedence is
covered by their own test files (E-20/E-22). The torch/weights-
dependent paths (the real tiled channels) skip cleanly in the web-app
test container.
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
    spec = importlib.util.spec_from_file_location("daily_report_default_e25_test", DAILY_REPORT)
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


def _label_bytes(out):
    cond = open(os.path.join(out, "labels", "condition.png"), "rb").read()
    colour = open(os.path.join(out, "labels", "colour.png"), "rb").read()
    return cond, colour


def _features_of_from_rgb(rgb):
    with tempfile.TemporaryDirectory() as td:
        fp = os.path.join(td, "feat.mmap")
        pixel_features.write_features_mmap(rgb, fp)
        return pixel_features.read_features(fp, rgb.shape[:2])


def _save_toy_model(models_dir, algorithm="hgb", slic_size=0):
    """A loadable pixel-v1 condition model (classes 1 and 3)."""
    rng = np.random.default_rng(0)
    X = rng.normal(0, 3.0, size=(4000, pixel_features.N_FEATURES)).astype(np.float32)
    y = (X[:, 0] > 0).astype(np.int32) * 2 + 1
    clf = pm.fit_model(algorithm, X, y)
    d = os.path.join(models_dir, pm.PIXEL_VERSION)
    os.makedirs(d, exist_ok=True)
    joblib.dump(clf, os.path.join(d, "model.joblib"))
    spec = {"version": pm.PIXEL_VERSION,
            "features_version": pixel_features.FEATURES_VERSION,
            "algorithm": algorithm, "slic_size": slic_size,
            "n_features": pixel_features.N_FEATURES,
            "feature_names": list(pixel_features.FEATURE_NAMES)}
    with open(os.path.join(d, "spec.json"), "w") as f:
        json.dump(spec, f)
    return clf


def _save_toy_colour_model(models_dir, algorithm="logreg", slic_size=0):
    rng = np.random.default_rng(1)
    X = rng.normal(0, 3.0, size=(4000, pixel_features.N_FEATURES)).astype(np.float32)
    y = (np.arange(4000) % 2).astype(np.int32) * 2 + 1      # palette ids 1 and 3
    clf = pm.fit_model(algorithm, X, y)
    d = os.path.join(models_dir, pm.COLOUR_VERSION)
    os.makedirs(d, exist_ok=True)
    joblib.dump(clf, os.path.join(d, "model.joblib"))
    spec = {"version": pm.COLOUR_VERSION,
            "features_version": pixel_features.FEATURES_VERSION,
            "algorithm": algorithm, "slic_size": slic_size,
            "n_features": pixel_features.N_FEATURES,
            "feature_names": list(pixel_features.FEATURE_NAMES),
            "classes": list(pm.COLOUR_CLASSES)}
    with open(os.path.join(d, "spec.json"), "w") as f:
        json.dump(spec, f)
    return clf


def _save_toy_dino(models_dir, algorithm="logreg", slic_size=0):
    """A valid 59-feature dino model (the loader accepts it, the PCA
    block is synthetic): enough for the guarded path and the report
    wiring without a real fit."""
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
    """A valid 49-feature context colour model (the loader accepts it)."""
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


# --------------------------------------------------------------------------------------
# The new no-flags default (no torch needed): the condition falls back
# layer by layer on a photo that does not tile, the context palette
# (pure NumPy/OpenCV) is the colour default
# --------------------------------------------------------------------------------------

def test_unflagged_small_photo_falls_back_condition_keeps_context_colour(
        tmp_path, monkeypatch):
    # all four models present, but the photo is shorter than one 518 px
    # tile, so the dino channels cannot be computed: the condition
    # layer falls back to the legacy pixel-v1, and the context palette
    # (which needs no torch) is still the colour default (item E-25)
    models = str(tmp_path / "models")
    monkeypatch.setenv("FLACA_MODELS_DIR", models)
    _save_toy_model(models)
    _save_toy_colour_model(models)
    _save_toy_dino(models)
    _save_toy_context(models)
    photo = _save_photo(tmp_path)                       # 240x180 < 518

    metrics_a = _run_report(photo, str(tmp_path / "a"), monkeypatch)
    assert metrics_a["labels_model"] == (
        "pixel-v1 (hgb, SLIC 0) + cleanup tau 2"
        " + pixel-colour-context-v1 (logreg, +6 neighbourhood means)"
        " + cleanup tau 2")

    # the explicit legacy selection reproduces the pre-E-25 default:
    # the same pixel-v1 condition, the plain pixel-colour-v1 palette
    metrics_b = _run_report(photo, str(tmp_path / "b"), monkeypatch,
                            extra=("--learned-condition", "--learned-colour"))
    assert metrics_b["labels_model"] == (
        "pixel-v1 (hgb, SLIC 0) + cleanup tau 2"
        " + pixel-colour-v1 (logreg, SLIC 0) + cleanup tau 2")

    # the condition layer is byte-identical (both the legacy pixel-v1),
    # and the unflagged grid is exactly the cleaned pixel-v1
    # probabilities
    assert (open(os.path.join(str(tmp_path / "a"), "labels", "condition.png"), "rb").read()
            == open(os.path.join(str(tmp_path / "b"), "labels", "condition.png"), "rb").read())
    rgb = np.asarray(Image.open(photo).convert("RGB"))
    feats = _features_of_from_rgb(rgb)
    clf_c, _ = pm.load()
    proba = pm.predict_proba_rows(clf_c, feats, clf_c.classes_)
    want = topology.clean_layer(proba, [int(c) for c in clf_c.classes_],
                                topology.TAU_CONDITION).astype(np.uint8)
    cond = np.array(Image.open(os.path.join(str(tmp_path / "a"),
                                            "labels", "condition.png")))
    assert np.array_equal(cond, want)

    # the unflagged colour is exactly the cleaned 49-feature context
    # probabilities with colour 0 only off the adopted intact paint
    clf_x, _ = cc.context_load()
    with tempfile.TemporaryDirectory() as td:
        cp = os.path.join(td, "c.mmap")
        cc.write_context_mmap(rgb, cp)
        ctx = cc.read_context(cp, rgb.shape[:2])
        xproba = cc.predict_proba_rows(clf_x, feats, ctx, clf_x.classes_)
    want_full = topology.clean_layer(
        xproba, [int(c) for c in clf_x.classes_], topology.TAU_COLOUR,
        unknown="argmax").astype(np.uint8)
    colour = np.array(Image.open(os.path.join(str(tmp_path / "a"),
                                              "labels", "colour.png")))
    assert np.array_equal(colour, np.where(cond == 1, want_full, 0).astype(np.uint8))
    assert ((colour > 0) & (cond != 1)).sum() == 0
    assert ((cond == 1) & (colour == 0)).sum() == 0


def test_unflagged_without_the_dino_model_is_byte_identical(tmp_path, monkeypatch):
    # an absent dino model and a loadable one that cannot tile the
    # photo both land on the legacy pixel-v1 condition: the unflagged
    # reports are byte-identical
    models_a = str(tmp_path / "models_a")
    models_b = str(tmp_path / "models_b")
    for m in (models_a, models_b):
        _save_toy_model(m)
        _save_toy_colour_model(m)
        _save_toy_context(m)
    _save_toy_dino(models_b)                            # present, but cannot tile
    photo = _save_photo(tmp_path)                       # 240x180 < 518

    monkeypatch.setenv("FLACA_MODELS_DIR", models_a)
    metrics_a = _run_report(photo, str(tmp_path / "a"), monkeypatch)
    monkeypatch.setenv("FLACA_MODELS_DIR", models_b)
    metrics_b = _run_report(photo, str(tmp_path / "b"), monkeypatch)
    assert metrics_a["labels_model"] == metrics_b["labels_model"]
    assert metrics_a["labels_model"].startswith("pixel-v1 (")
    assert "dino" not in metrics_a["labels_model"]
    assert _label_bytes(str(tmp_path / "a")) == _label_bytes(str(tmp_path / "b"))


def test_unflagged_without_the_context_model_keeps_the_legacy_palette(
        tmp_path, monkeypatch):
    # no context model: the colour falls back to the legacy
    # pixel-colour-v1; a STALE context spec is refused by the guarded
    # loader and leaves the report byte-identical
    models = str(tmp_path / "models")
    monkeypatch.setenv("FLACA_MODELS_DIR", models)
    _save_toy_model(models)
    _save_toy_colour_model(models)
    _save_toy_dino(models)
    photo = _save_photo(tmp_path)                       # 240x180 < 518

    metrics_a = _run_report(photo, str(tmp_path / "a"), monkeypatch)
    assert metrics_a["labels_model"] == (
        "pixel-v1 (hgb, SLIC 0) + cleanup tau 2"
        " + pixel-colour-v1 (logreg, SLIC 0) + cleanup tau 2")

    _save_toy_context(models)
    d = os.path.join(models, cc.CONTEXT_MODEL_VERSION, "spec.json")
    with open(d) as f:
        spec = json.load(f)
    spec["n_features"] = pixel_features.N_FEATURES      # stale: 43, not 49
    with open(d, "w") as f:
        json.dump(spec, f)
    assert cc.context_load() is None
    metrics_b = _run_report(photo, str(tmp_path / "b"), monkeypatch)
    assert metrics_b["labels_model"] == metrics_a["labels_model"]
    assert _label_bytes(str(tmp_path / "a")) == _label_bytes(str(tmp_path / "b"))


def test_engine_colour_with_the_new_condition_default(tmp_path, monkeypatch):
    # --engine-colour forces the scene classes for the colour even
    # though the context palette is the new default; the condition
    # layer still falls back per layer (small photo -> legacy pixel-v1)
    models = str(tmp_path / "models")
    monkeypatch.setenv("FLACA_MODELS_DIR", models)
    _save_toy_model(models)
    _save_toy_colour_model(models)
    _save_toy_dino(models)
    _save_toy_context(models)
    photo = _save_photo(tmp_path)
    metrics = _run_report(photo, str(tmp_path / "out"), monkeypatch,
                          extra=("--engine-colour",))
    assert metrics["labels_model"].startswith("pixel-v1 (")
    assert "colour_model" not in metrics
    assert "colors_learned" not in metrics
    cond = np.array(Image.open(os.path.join(str(tmp_path / "out"),
                                            "labels", "condition.png")))
    colour = np.array(Image.open(os.path.join(str(tmp_path / "out"),
                                              "labels", "colour.png")))
    # the scene-class ids sit on the adopted condition's intact (1)
    assert ((colour > 0) & (cond != 1)).sum() == 0


def test_legacy_opt_in_flags_are_compatibility_no_ops(tmp_path, monkeypatch):
    # the former opt-in flags are accepted: with every model present
    # they give the same unflagged default report
    models = str(tmp_path / "models")
    monkeypatch.setenv("FLACA_MODELS_DIR", models)
    _save_toy_model(models)
    _save_toy_colour_model(models)
    _save_toy_dino(models)
    _save_toy_context(models)
    photo = _save_photo(tmp_path)
    _run_report(photo, str(tmp_path / "a"), monkeypatch)
    _run_report(photo, str(tmp_path / "b"), monkeypatch, extra=("--dino-condition",))
    _run_report(photo, str(tmp_path / "c"), monkeypatch, extra=("--context-colour",))
    _run_report(photo, str(tmp_path / "d"), monkeypatch,
                extra=("--dino-condition", "--context-colour"))
    la = _label_bytes(str(tmp_path / "a"))
    assert _label_bytes(str(tmp_path / "b")) == la
    assert _label_bytes(str(tmp_path / "c")) == la
    assert _label_bytes(str(tmp_path / "d")) == la


# --------------------------------------------------------------------------------------
# The scored combination as the no-flags default (torch + weights + a
# photo that tiles)
# --------------------------------------------------------------------------------------

@NEEDS_MODEL
def test_unflagged_default_is_byte_identical_to_the_scored_combination(
        tmp_path, monkeypatch):
    # the item's guarantee at the test level: with a photo that tiles,
    # the no-flags report is the scored E-19 combination, byte-identical
    # to the --dino-condition --context-colour run
    import shutil
    models = str(tmp_path / "models")
    os.makedirs(models, exist_ok=True)
    shutil.copyfile(features.weights_path(),
                    os.path.join(models, features.WEIGHTS_NAME))
    monkeypatch.setenv("FLACA_MODELS_DIR", models)
    _save_toy_model(models)
    _save_toy_colour_model(models)
    _save_toy_dino(models)
    _save_toy_context(models)
    photo = _save_photo(tmp_path, w=518, h=560)

    metrics_a = _run_report(photo, str(tmp_path / "a"), monkeypatch)
    _run_report(photo, str(tmp_path / "b"), monkeypatch,
                extra=("--dino-condition", "--context-colour"))
    assert metrics_a["labels_model"].startswith("pixel-dino-v1")
    assert "pixel-colour-context-v1" in metrics_a["labels_model"]
    assert metrics_a["topology"]["tau_condition"] == topology.TAU_CONDITION
    for key in ("labels/condition.png", "labels/colour.png",
                "03_condition.png", "02_colors.png"):
        assert (open(os.path.join(str(tmp_path / "a"), key), "rb").read()
                == open(os.path.join(str(tmp_path / "b"), key), "rb").read()), key
    features.reset()


@NEEDS_MODEL
def test_learned_flags_select_the_legacy_layers_when_dino_can_run(
        tmp_path, monkeypatch):
    # the explicit legacy selectors: on a photo that tiles,
    # --learned-condition runs the legacy pixel-v1 (not the default
    # dino) while the colour keeps the new context default, and
    # --learned-colour the legacy palette while the condition keeps
    # the default dino
    import shutil
    models = str(tmp_path / "models")
    os.makedirs(models, exist_ok=True)
    shutil.copyfile(features.weights_path(),
                    os.path.join(models, features.WEIGHTS_NAME))
    monkeypatch.setenv("FLACA_MODELS_DIR", models)
    _save_toy_model(models)
    _save_toy_colour_model(models)
    _save_toy_dino(models)
    _save_toy_context(models)
    photo = _save_photo(tmp_path, w=518, h=560)
    rgb = np.asarray(Image.open(photo).convert("RGB"))
    feats = _features_of_from_rgb(rgb)

    metrics_a = _run_report(photo, str(tmp_path / "a"), monkeypatch,
                            extra=("--learned-condition",))
    assert metrics_a["labels_model"].startswith("pixel-v1 (")
    assert "dino" not in metrics_a["labels_model"]
    # the colour keeps the new default palette
    assert "pixel-colour-context-v1" in metrics_a["labels_model"]
    # the written condition grid is exactly the cleaned pixel-v1
    # probabilities - the dino model was skipped, not run
    clf_c, _ = pm.load()
    proba = pm.predict_proba_rows(clf_c, feats, clf_c.classes_)
    want = topology.clean_layer(proba, [int(c) for c in clf_c.classes_],
                                topology.TAU_CONDITION).astype(np.uint8)
    cond_a = np.array(Image.open(os.path.join(str(tmp_path / "a"),
                                              "labels", "condition.png")))
    assert np.array_equal(cond_a, want)

    metrics_b = _run_report(photo, str(tmp_path / "b"), monkeypatch,
                            extra=("--learned-colour",))
    # the condition keeps the new default layer
    assert metrics_b["labels_model"].startswith("pixel-dino-v1")
    assert "pixel-colour-v1" in metrics_b["labels_model"]
    assert "pixel-colour-context-v1" not in metrics_b["labels_model"]
    # the written colour grid is exactly the cleaned legacy palette with
    # colour 0 only off the adopted (dino) intact mask
    clf_k, _ = pm.colour_load()
    proba_k = pm.predict_proba_rows(clf_k, feats, clf_k.classes_)
    want_full_k = topology.clean_layer(
        proba_k, [int(c) for c in clf_k.classes_], topology.TAU_COLOUR,
        unknown="argmax").astype(np.uint8)
    cond_b = np.array(Image.open(os.path.join(str(tmp_path / "b"),
                                              "labels", "condition.png")))
    colour_b = np.array(Image.open(os.path.join(str(tmp_path / "b"),
                                                "labels", "colour.png")))
    assert np.array_equal(colour_b, np.where(cond_b == 1, want_full_k, 0).astype(np.uint8))
    assert ((colour_b > 0) & (cond_b != 1)).sum() == 0
    assert ((cond_b == 1) & (colour_b == 0)).sum() == 0
    features.reset()
