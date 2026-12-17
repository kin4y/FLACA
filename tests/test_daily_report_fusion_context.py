"""Wiring tests for the E-21 composition: --fusion-condition together
with --context-colour in tools/daily_report.py.

The report is run end to end on small synthetic photos with
FLACA_MODELS_DIR pointed at a temp dir. The composition must:
  - keep the E-20 stacked fusion as the CONDITION source: with both
    flags, labels/condition.png and 03_condition.png are byte-identical
    to the --fusion-condition-alone run (the context layer never touches
    the condition grid);
  - keep the E-18 multiscale-context model as the COLOUR source: the
    written colour grid is exactly the cleaned 49-feature probabilities
    with colour 0 only off the FUSED condition's intact paint (the E-13
    contract);
  - fall back layer by layer, byte-identically, when either model is
    absent, stale or cannot compute: no fusion model -> the default
    cleaned pixel-v1 condition under the context colour; no context
    model (or a stale one) -> the unchanged pixel-colour-v1 palette on
    the fused condition; photo shorter than one 518 px tile -> the
    fusion condition falls back to the default layer and the context
    colour still applies on that mask.

The torch/weights-dependent paths (the real tiled DINO channels) skip
cleanly in the web-app test container.
"""
import importlib.util
import json
import os
import shutil
import sys
import tempfile

import joblib
import numpy as np
import pytest
from PIL import Image

import flaca.colour_context as cc
import flaca.condition_fusion as cf
import flaca.features as features
import flaca.pixel_dino as pd
import synth
from flaca import pixel_features, pixel_model as pm, topology

HERE = os.path.dirname(os.path.abspath(__file__))
DAILY_REPORT = os.path.join(HERE, "..", "tools", "daily_report.py")


def _load_daily_report():
    spec = importlib.util.spec_from_file_location("daily_report_fusion_ctx_test", DAILY_REPORT)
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
    old_argv = sys.argv
    sys.argv = ["daily_report.py", "--image", photo, "--out", out, *extra]
    try:
        daily.main()
    finally:
        sys.argv = old_argv
    with open(os.path.join(out, "metrics.json")) as f:
        return json.load(f)


def _features_of_from_rgb(rgb):
    with tempfile.TemporaryDirectory() as td:
        fp = os.path.join(td, "feat.mmap")
        pixel_features.write_features_mmap(rgb, fp)
        return pixel_features.read_features(fp, rgb.shape[:2])


def _label_bytes(out):
    cond = open(os.path.join(out, "labels", "condition.png"), "rb").read()
    colour = open(os.path.join(out, "labels", "colour.png"), "rb").read()
    return cond, colour


def _save_toy_model(models_dir, algorithm="hgb", slic_size=0):
    """A valid 43-feature pixel-v1 model with all four condition classes
    (the fusion requires the bases' classes to be 1-4 in order)."""
    rng = np.random.default_rng(0)
    X = rng.normal(0, 3.0, size=(4000, pixel_features.N_FEATURES)).astype(np.float32)
    y = (np.arange(4000) % 4).astype(np.int32) + 1
    clf = pm.fit_model(algorithm, X, y)
    d = os.path.join(models_dir, pm.PIXEL_VERSION)
    os.makedirs(d, exist_ok=True)
    joblib.dump(clf, os.path.join(d, "model.joblib"))
    spec = {"version": pm.PIXEL_VERSION,
            "features_version": pixel_features.FEATURES_VERSION,
            "algorithm": algorithm, "slic_size": slic_size,
            "n_features": pixel_features.N_FEATURES,
            "feature_names": list(pixel_features.FEATURE_NAMES),
            "classes": [1, 2, 3, 4]}
    with open(os.path.join(d, "spec.json"), "w") as f:
        json.dump(spec, f)
    return clf


def _save_toy_colour_model(models_dir, algorithm="logreg", slic_size=0):
    rng = np.random.default_rng(1)
    X = rng.normal(0, 3.0, size=(4000, pixel_features.N_FEATURES)).astype(np.float32)
    y = (np.arange(4000) % 5).astype(np.int32) + 1      # palette ids 1..5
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
    """A valid 59-feature dino model with all four condition classes: the
    loader accepts it, but the dino block's PCA is synthetic (zero mean,
    identity components) - enough for the guarded path and the report
    wiring without a real fit."""
    rng = np.random.default_rng(2)
    X = rng.normal(0, 3.0, size=(4000, pd.N_FEATURES)).astype(np.float32)
    y = (np.arange(4000) % 4).astype(np.int32) + 1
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


def _save_toy_fusion(models_dir, spec=None):
    """A valid fusion model pinning the digests of the base models that
    sit on disk in models_dir at call time. The meta is fitted with the
    FROZEN recipe (cf.fit_meta): the loader verifies the model file is
    that recipe (review E-20-1 F1)."""
    rng = np.random.default_rng(4)
    X = rng.normal(size=(2000, cf.N_CHANNELS)).astype(np.float32)
    y = (np.arange(2000) % 4).astype(np.int32) + 1
    meta = cf.fit_meta(X, y)
    bases = {name: {"model_sha256": cf.base_model_sha256(name),
                    "spec_sha256": cf.base_spec_sha256(name)}
             for name, _ in cf.BASES}
    d = os.path.join(models_dir, cf.FUSION_VERSION)
    os.makedirs(d, exist_ok=True)
    joblib.dump(meta, os.path.join(d, "model.joblib"))
    if spec is None:
        spec = cf.spec_block(bases, {}, {}, 100, {1: 25, 2: 25, 3: 25, 4: 25},
                             "photo.jpg", (100, 100))
    with open(os.path.join(d, "spec.json"), "w") as f:
        json.dump(spec, f)
    return spec


def _save_toy_context(models_dir):
    """A valid 49-feature context colour model (the loader accepts it)."""
    rng = np.random.default_rng(5)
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
# The composition itself (torch + weights + a photo that tiles)
# --------------------------------------------------------------------------------------

@NEEDS_MODEL
def test_combined_flags_fusion_condition_and_context_colour(tmp_path, monkeypatch):
    # a photo that tiles (>=518 on both axes), the pinned bases, the
    # fusion model AND the context model: --fusion-condition
    # --context-colour must keep the fusion as the condition source
    # (labels/condition.png and 03_condition.png byte-identical to the
    # fusion-alone run) and the context model as the colour source
    # (the cleaned 49-feature probabilities, 0 off the FUSED intact
    # paint, item E-21)
    models = str(tmp_path / "models")
    os.makedirs(models, exist_ok=True)
    shutil.copyfile(features.weights_path(),
                    os.path.join(models, features.WEIGHTS_NAME))
    monkeypatch.setenv("FLACA_MODELS_DIR", models)
    _save_toy_model(models)
    _save_toy_colour_model(models)
    _save_toy_dino(models)
    _save_toy_fusion(models)
    _save_toy_context(models)
    photo = _save_photo(tmp_path, w=518, h=560)

    metrics_f = _run_report(photo, str(tmp_path / "fusion"), monkeypatch,
                            extra=("--fusion-condition",))
    metrics = _run_report(photo, str(tmp_path / "both"), monkeypatch,
                          extra=("--fusion-condition", "--context-colour"))

    # both layers named in the provenance
    assert metrics["labels_model"].startswith("condition-fusion-v1")
    assert "pixel-colour-context-v1" in metrics["labels_model"]
    assert metrics["colour_model"]["n_features"] == cc.N_FEATURES
    assert metrics["colour_model"]["cleanup_tau"] == topology.TAU_COLOUR
    assert metrics["topology"]["tau_condition"] == topology.TAU_CONDITION

    # the condition source stays the fusion: the contract grid AND the
    # rendered 03 are byte-identical to the fusion-alone run
    cond_f = np.array(Image.open(os.path.join(str(tmp_path / "fusion"), "labels", "condition.png")))
    cond_b = np.array(Image.open(os.path.join(str(tmp_path / "both"), "labels", "condition.png")))
    assert np.array_equal(cond_f, cond_b)
    assert (cond_b == 1).any()
    assert (open(os.path.join(str(tmp_path / "fusion"), "labels", "condition.png"), "rb").read()
            == open(os.path.join(str(tmp_path / "both"), "labels", "condition.png"), "rb").read())
    assert (open(os.path.join(str(tmp_path / "fusion"), "03_condition.png"), "rb").read()
            == open(os.path.join(str(tmp_path / "both"), "03_condition.png"), "rb").read())

    # the colour source is the context model: the written grid is
    # exactly the cleaned 49-feature probabilities with colour 0 only
    # off the fused intact paint (the E-13 contract)
    rgb = np.asarray(Image.open(photo).convert("RGB"))
    feats = _features_of_from_rgb(rgb)
    clf_x, _ = cc.context_load()
    with tempfile.TemporaryDirectory() as td:
        cp = os.path.join(td, "c.mmap")
        cc.write_context_mmap(rgb, cp)
        ctx = cc.read_context(cp, rgb.shape[:2])
        proba = cc.predict_proba_rows(clf_x, feats, ctx, clf_x.classes_)
    want_full = topology.clean_layer(
        proba, [int(c) for c in clf_x.classes_], topology.TAU_COLOUR,
        unknown="argmax").astype(np.uint8)
    want = np.where(cond_b == 1, want_full, 0).astype(np.uint8)
    colour = np.array(Image.open(os.path.join(str(tmp_path / "both"), "labels", "colour.png")))
    assert np.array_equal(colour, want)
    assert ((colour > 0) & (cond_b != 1)).sum() == 0
    assert ((cond_b == 1) & (colour == 0)).sum() == 0

    # with E-25 the context palette is the no-flags colour default, so
    # the fusion-alone run already carries it: condition AND colour
    # byte-identical to the both-flags run
    assert metrics_f["labels_model"] == metrics["labels_model"]
    assert "pixel-colour-context-v1" in metrics_f["labels_model"]
    assert _label_bytes(str(tmp_path / "fusion")) == _label_bytes(str(tmp_path / "both"))

    # the unchanged 43-feature pixel-colour-v1 palette is selected
    # explicitly with --learned-colour, on the same fused mask
    metrics_l = _run_report(photo, str(tmp_path / "legacy"), monkeypatch,
                            extra=("--fusion-condition", "--learned-colour"))
    assert metrics_l["labels_model"].startswith("condition-fusion-v1")
    assert "pixel-colour-v1" in metrics_l["labels_model"]
    assert "pixel-colour-context-v1" not in metrics_l["labels_model"]
    clf_k, _ = pm.colour_load()
    proba_k = pm.predict_proba_rows(clf_k, feats, clf_k.classes_)
    want_full_k = topology.clean_layer(
        proba_k, [int(c) for c in clf_k.classes_], topology.TAU_COLOUR,
        unknown="argmax").astype(np.uint8)
    want_k = np.where(cond_f == 1, want_full_k, 0).astype(np.uint8)
    colour_l = np.array(Image.open(os.path.join(str(tmp_path / "legacy"), "labels", "colour.png")))
    assert np.array_equal(colour_l, want_k)
    # --learned-colour must not touch the condition layer
    assert (open(os.path.join(str(tmp_path / "fusion"), "labels", "condition.png"), "rb").read()
            == open(os.path.join(str(tmp_path / "legacy"), "labels", "condition.png"), "rb").read())
    features.reset()


# --------------------------------------------------------------------------------------
# Fallbacks: one layer missing/stale falls back byte-identically, the
# other layer still applies
# --------------------------------------------------------------------------------------

@NEEDS_MODEL
def test_combined_flags_without_context_model_keep_fusion_and_default_palette(tmp_path, monkeypatch):
    # fusion present, no context model: --fusion-condition
    # --context-colour falls back to the unchanged pixel-colour-v1
    # palette on the fused condition, byte-identical to the
    # fusion-alone run (condition AND colour)
    models = str(tmp_path / "models")
    os.makedirs(models, exist_ok=True)
    shutil.copyfile(features.weights_path(),
                    os.path.join(models, features.WEIGHTS_NAME))
    monkeypatch.setenv("FLACA_MODELS_DIR", models)
    _save_toy_model(models)
    _save_toy_colour_model(models)
    _save_toy_dino(models)
    _save_toy_fusion(models)
    photo = _save_photo(tmp_path, w=518, h=560)

    metrics_f = _run_report(photo, str(tmp_path / "fusion"), monkeypatch,
                            extra=("--fusion-condition",))
    metrics = _run_report(photo, str(tmp_path / "both"), monkeypatch,
                          extra=("--fusion-condition", "--context-colour"))
    assert metrics["labels_model"].startswith("condition-fusion-v1")
    assert "pixel-colour-v1" in metrics["labels_model"]
    assert "context" not in metrics["labels_model"]
    assert metrics["labels_model"] == metrics_f["labels_model"]
    assert _label_bytes(str(tmp_path / "fusion")) == _label_bytes(str(tmp_path / "both"))
    assert (open(os.path.join(str(tmp_path / "fusion"), "03_condition.png"), "rb").read()
            == open(os.path.join(str(tmp_path / "both"), "03_condition.png"), "rb").read())
    features.reset()


@NEEDS_MODEL
def test_combined_flags_with_stale_context_model_keep_fusion_and_default_palette(tmp_path, monkeypatch):
    # a STALE context model (n_features 43, not 49) is refused by the
    # guarded loader, so the flag falls back to the default palette
    # while the fusion condition still applies - byte-identical to the
    # fusion-alone run
    models = str(tmp_path / "models")
    os.makedirs(models, exist_ok=True)
    shutil.copyfile(features.weights_path(),
                    os.path.join(models, features.WEIGHTS_NAME))
    monkeypatch.setenv("FLACA_MODELS_DIR", models)
    _save_toy_model(models)
    _save_toy_colour_model(models)
    _save_toy_dino(models)
    _save_toy_fusion(models)
    _save_toy_context(models)
    d = os.path.join(models, cc.CONTEXT_MODEL_VERSION, "spec.json")
    with open(d) as f:
        spec = json.load(f)
    spec["n_features"] = pixel_features.N_FEATURES      # stale: 43, not 49
    with open(d, "w") as f:
        json.dump(spec, f)
    assert cc.context_load() is None
    photo = _save_photo(tmp_path, w=518, h=560)

    metrics_f = _run_report(photo, str(tmp_path / "fusion"), monkeypatch,
                            extra=("--fusion-condition",))
    metrics = _run_report(photo, str(tmp_path / "both"), monkeypatch,
                          extra=("--fusion-condition", "--context-colour"))
    assert metrics["labels_model"].startswith("condition-fusion-v1")
    assert "pixel-colour-v1" in metrics["labels_model"]
    assert "context" not in metrics["labels_model"]
    assert metrics["labels_model"] == metrics_f["labels_model"]
    assert _label_bytes(str(tmp_path / "fusion")) == _label_bytes(str(tmp_path / "both"))
    features.reset()


def test_combined_flags_without_fusion_model_fall_back_to_default_condition(tmp_path, monkeypatch):
    # no fusion model at all: --fusion-condition --context-colour falls
    # back to the default cleaned pixel-v1 condition, and the context
    # colour still applies on that mask. Byte-identical to the
    # --context-colour-alone run (the fusion flag is a clean no-op)
    models = str(tmp_path / "models")
    monkeypatch.setenv("FLACA_MODELS_DIR", models)
    _save_toy_model(models)
    _save_toy_context(models)
    photo = _save_photo(tmp_path)                     # 240x180

    metrics_ctx = _run_report(photo, str(tmp_path / "ctx"), monkeypatch,
                              extra=("--context-colour",))
    metrics_both = _run_report(photo, str(tmp_path / "both"), monkeypatch,
                               extra=("--fusion-condition", "--context-colour"))
    assert metrics_both["labels_model"] == metrics_ctx["labels_model"]
    assert metrics_both["labels_model"].startswith("pixel-v1")
    assert "pixel-colour-context-v1" in metrics_both["labels_model"]
    assert "fusion" not in metrics_both["labels_model"]
    assert _label_bytes(str(tmp_path / "ctx")) == _label_bytes(str(tmp_path / "both"))


def test_combined_flags_with_small_photo_fall_back_to_default_condition(tmp_path, monkeypatch):
    # a LOADABLE fusion with its pinned bases, but the photo is shorter
    # than one 518 px tile, so the 16 tiled channels cannot be
    # computed: the fusion condition falls back to the default cleaned
    # pixel-v1 layer, the context colour still applies on that mask,
    # and the result is byte-identical to the --context-colour-alone
    # run (the fusion flag is a clean no-op)
    models = str(tmp_path / "models")
    monkeypatch.setenv("FLACA_MODELS_DIR", models)
    _save_toy_model(models)
    _save_toy_context(models)
    _save_toy_dino(models)
    _save_toy_fusion(models)
    assert cf.fusion_load() is not None
    photo = _save_photo(tmp_path)                     # 240x180 < 518

    metrics_ctx = _run_report(photo, str(tmp_path / "ctx"), monkeypatch,
                              extra=("--context-colour",))
    metrics_both = _run_report(photo, str(tmp_path / "both"), monkeypatch,
                               extra=("--fusion-condition", "--context-colour"))
    assert metrics_both["labels_model"] == metrics_ctx["labels_model"]
    assert metrics_both["labels_model"].startswith("pixel-v1")
    assert "pixel-colour-context-v1" in metrics_both["labels_model"]
    assert "fusion" not in metrics_both["labels_model"]
    assert _label_bytes(str(tmp_path / "ctx")) == _label_bytes(str(tmp_path / "both"))
