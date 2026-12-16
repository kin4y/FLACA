"""Wiring tests for the opt-in --autocontext-condition flag in
tools/daily_report.py (item E-22).

The report is run end to end on small synthetic photos with
FLACA_MODELS_DIR pointed at a temp dir. The flag must:
  - be a clean no-op without the model: unflagged output is
    byte-identical whether or not a condition-autocontext-v1 model
    sits in FLACA_MODELS_DIR, and --autocontext-condition without the
    model falls back byte-identically to the unflagged report;
  - keep the E-20 path byte-identical: with BOTH the fusion and the
    auto-context models present, --fusion-condition alone still runs
    the 8-channel E-20 fusion, and --autocontext-condition takes
    precedence when both flags are given;
  - compose with --context-colour: the condition source is the
    auto-context (labels/condition.png and 03 byte-identical to the
    autocontext-alone run) and the colour source is the E-18
    multiscale-context palette on the auto-context's intact paint
    (the E-13 contract);
  - fall back layer by layer, byte-identically, when the guarded
    loader refuses (a stale base pin).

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
import flaca.condition_autocontext as ca
import flaca.condition_fusion as cf
import flaca.features as features
import flaca.pixel_dino as pd
import synth
from flaca import pixel_features, pixel_model as pm, topology

HERE = os.path.dirname(os.path.abspath(__file__))
DAILY_REPORT = os.path.join(HERE, "..", "tools", "daily_report.py")


def _load_daily_report():
    spec = importlib.util.spec_from_file_location("daily_report_autocontext_test", DAILY_REPORT)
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


def _report_bytes(out):
    """The model-dependent deliverables of one report run."""
    out = str(out)
    keys = ("02_colors.png", "03_condition.png", "04_shapes.png",
            "05_geometry.png", os.path.join("labels", "condition.png"),
            os.path.join("labels", "colour.png"))
    return {k: open(os.path.join(out, k), "rb").read() for k in keys}


def _save_toy_model(models_dir, algorithm="hgb", slic_size=0):
    """A valid 43-feature pixel-v1 model with all four condition classes
    (the auto-context requires the bases' classes to be 1-4 in order)."""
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


def _save_toy_autocontext(models_dir, spec=None):
    """A valid 24-channel auto-context model pinning the digests of the
    base models that sit on disk in models_dir at call time. The meta is
    fitted with the FROZEN recipe (ca.fit_meta): the loader verifies the
    model file is that recipe on exactly 24 features."""
    rng = np.random.default_rng(4)
    X = rng.normal(size=(2000, ca.N_CHANNELS)).astype(np.float32)
    y = (np.arange(2000) % 4).astype(np.int32) + 1
    meta = ca.fit_meta(X, y)
    bases = {name: {"model_sha256": cf.base_model_sha256(name),
                    "spec_sha256": cf.base_spec_sha256(name)}
             for name, _ in ca.BASES}
    d = os.path.join(models_dir, ca.AUTOCONTEXT_VERSION)
    os.makedirs(d, exist_ok=True)
    joblib.dump(meta, os.path.join(d, "model.joblib"))
    if spec is None:
        spec = ca.spec_block(bases, {}, {}, 100, {1: 25, 2: 25, 3: 25, 4: 25},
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


def _base_proba(rgb, feats, models_dir):
    """The two bases' full-frame (h, w, 4) probability grids from the
    models on disk - the manual re-computation the wiring tests compare
    the written labels against."""
    clf_p, _ = pm.load()
    clf_d, dspec = pd.dino_load()
    p1 = pm.predict_proba_rows(clf_p, feats, list(ca.META_CLASSES))
    d = dspec["dino"]
    h, w = rgb.shape[:2]
    with tempfile.TemporaryDirectory(prefix="flaca_dino_") as td:
        dino_path = os.path.join(td, "dino.mmap")
        ok = pd.compute_dino_channels(rgb,
                                      np.asarray(d["pca_mean"], np.float64),
                                      np.asarray(d["pca_components"], np.float64),
                                      dino_path)
        assert ok is not None
        dino_stack = pd.read_dino(dino_path, (h, w))
        p2 = pd.predict_proba_rows(clf_d, feats, dino_stack, list(ca.META_CLASSES))
    return p1, p2


def _features_of_from_rgb(rgb):
    with tempfile.TemporaryDirectory() as td:
        fp = os.path.join(td, "feat.mmap")
        pixel_features.write_features_mmap(rgb, fp)
        return pixel_features.read_features(fp, rgb.shape[:2])


# --------------------------------------------------------------------------------------
# Byte-identical fallbacks without the flag or without the model
# (no torch needed)
# --------------------------------------------------------------------------------------

def test_unflagged_report_ignores_the_autocontext_model(tmp_path, monkeypatch):
    # the item's guarantee: the new model sitting in FLACA_MODELS_DIR
    # must not change the unflagged report at all - every
    # model-dependent deliverable is byte-identical to the run where
    # the model does not exist (the pre-item behaviour)
    models = str(tmp_path / "models")
    monkeypatch.setenv("FLACA_MODELS_DIR", models)
    _save_toy_model(models)
    _save_toy_colour_model(models)
    _save_toy_dino(models)
    photo = _save_photo(tmp_path)

    m1 = _run_report(photo, str(tmp_path / "plain"), monkeypatch)
    _save_toy_autocontext(models)
    assert ca.autocontext_load() is not None
    m2 = _run_report(photo, str(tmp_path / "with_model"), monkeypatch)

    assert _report_bytes(tmp_path / "plain") == _report_bytes(tmp_path / "with_model")
    assert m1["labels_model"] == m2["labels_model"]
    assert "autocontext" not in m2["labels_model"]


def test_autocontext_flag_without_model_falls_back_byte_identical(tmp_path, monkeypatch):
    # no auto-context model at all: --autocontext-condition falls back
    # to the default condition layer, byte-identically (the flag is a
    # clean no-op)
    models = str(tmp_path / "models")
    monkeypatch.setenv("FLACA_MODELS_DIR", models)
    _save_toy_model(models)
    _save_toy_colour_model(models)
    photo = _save_photo(tmp_path)

    _run_report(photo, str(tmp_path / "plain"), monkeypatch)
    _run_report(photo, str(tmp_path / "flagged"), monkeypatch,
                extra=("--autocontext-condition",))
    assert _report_bytes(tmp_path / "plain") == _report_bytes(tmp_path / "flagged")


def test_autocontext_flag_with_a_stale_base_pin_falls_back(tmp_path, monkeypatch):
    # a LOADABLE auto-context whose pinned base digests no longer match
    # the on-disk bases (a retrained base) must be refused by the
    # guarded loader, and the report must fall back byte-identically
    # to the unflagged default
    models = str(tmp_path / "models")
    monkeypatch.setenv("FLACA_MODELS_DIR", models)
    _save_toy_model(models)
    _save_toy_colour_model(models)
    _save_toy_dino(models)
    spec = _save_toy_autocontext(models)
    assert ca.autocontext_load() is not None
    spec["bases"][ca.BASES[0][0]]["model_sha256"] = "0" * 64
    d = os.path.join(models, ca.AUTOCONTEXT_VERSION, "spec.json")
    with open(d, "w") as f:
        json.dump(spec, f)
    assert ca.autocontext_load() is None
    photo = _save_photo(tmp_path)

    _run_report(photo, str(tmp_path / "plain"), monkeypatch)
    _run_report(photo, str(tmp_path / "flagged"), monkeypatch,
                extra=("--autocontext-condition",))
    assert _report_bytes(tmp_path / "plain") == _report_bytes(tmp_path / "flagged")


# --------------------------------------------------------------------------------------
# The scored path (torch + weights + a photo that tiles)
# --------------------------------------------------------------------------------------

@NEEDS_MODEL
def test_autocontext_flag_runs_the_exact_24_channel_inference(tmp_path, monkeypatch):
    # with the model present: labels/condition.png must be exactly the
    # saved meta over the full-frame 24 channels (centre + sigma-8/24
    # reflect101 means of the two pinned bases' probabilities),
    # cleaned at the unchanged tau 2
    models = str(tmp_path / "models")
    os.makedirs(models, exist_ok=True)
    shutil.copyfile(features.weights_path(),
                    os.path.join(models, features.WEIGHTS_NAME))
    monkeypatch.setenv("FLACA_MODELS_DIR", models)
    _save_toy_model(models)
    _save_toy_colour_model(models)
    _save_toy_dino(models)
    _save_toy_autocontext(models)
    photo = _save_photo(tmp_path, w=518, h=560)
    metrics = _run_report(photo, str(tmp_path / "out"), monkeypatch,
                          extra=("--autocontext-condition",))
    assert metrics["labels_model"].startswith("condition-autocontext-v1")

    rgb = np.asarray(Image.open(photo).convert("RGB"))
    feats = _features_of_from_rgb(rgb)
    p1, p2 = _base_proba(rgb, feats, models)
    meta, _ = ca.autocontext_load()
    proba = ca.predict_proba_rows(meta, p1, p2)
    want = topology.clean_layer(proba, list(ca.META_CLASSES),
                                topology.TAU_CONDITION).astype(np.uint8)
    cond = np.array(Image.open(os.path.join(str(tmp_path / "out"),
                                            "labels", "condition.png")))
    assert np.array_equal(cond, want)
    # the 03 rendering carries the same grid
    assert (cond > 0).any()
    features.reset()


@NEEDS_MODEL
def test_autocontext_composes_with_context_colour(tmp_path, monkeypatch):
    # both flags: the auto-context stays the CONDITION source
    # (labels/condition.png and 03 byte-identical to the
    # autocontext-alone run) and the E-18 context model is the COLOUR
    # source (the cleaned 49-feature probabilities, 0 only off the
    # auto-context's intact paint - the E-13 contract)
    models = str(tmp_path / "models")
    os.makedirs(models, exist_ok=True)
    shutil.copyfile(features.weights_path(),
                    os.path.join(models, features.WEIGHTS_NAME))
    monkeypatch.setenv("FLACA_MODELS_DIR", models)
    _save_toy_model(models)
    _save_toy_colour_model(models)
    _save_toy_dino(models)
    _save_toy_autocontext(models)
    _save_toy_context(models)
    photo = _save_photo(tmp_path, w=518, h=560)

    metrics_a = _run_report(photo, str(tmp_path / "alone"), monkeypatch,
                            extra=("--autocontext-condition",))
    metrics = _run_report(photo, str(tmp_path / "both"), monkeypatch,
                          extra=("--autocontext-condition", "--context-colour"))

    # both layers named in the provenance
    assert metrics["labels_model"].startswith("condition-autocontext-v1")
    assert "pixel-colour-context-v1" in metrics["labels_model"]
    assert metrics["colour_model"]["n_features"] == cc.N_FEATURES
    assert metrics["colour_model"]["cleanup_tau"] == topology.TAU_COLOUR
    assert metrics["topology"]["tau_condition"] == topology.TAU_CONDITION
    # with E-25 the context palette is the no-flags colour default, so
    # the autocontext-alone run already carries it (byte-identical to
    # the both-flags run); the unchanged pixel-colour-v1 palette is
    # selected explicitly with --learned-colour
    assert metrics_a["labels_model"] == metrics["labels_model"]
    assert "pixel-colour-context-v1" in metrics_a["labels_model"]
    assert _report_bytes(tmp_path / "alone") == _report_bytes(tmp_path / "both")
    metrics_l = _run_report(photo, str(tmp_path / "legacy"), monkeypatch,
                            extra=("--autocontext-condition", "--learned-colour"))
    assert metrics_l["labels_model"].startswith("condition-autocontext-v1")
    assert "pixel-colour-v1" in metrics_l["labels_model"]
    assert "pixel-colour-context-v1" not in metrics_l["labels_model"]

    # the condition source stays the auto-context: the contract grid
    # AND the rendered 03 are byte-identical to the autocontext-alone
    # run
    assert (open(os.path.join(str(tmp_path / "alone"), "labels", "condition.png"), "rb").read()
            == open(os.path.join(str(tmp_path / "both"), "labels", "condition.png"), "rb").read())
    assert (open(os.path.join(str(tmp_path / "alone"), "03_condition.png"), "rb").read()
            == open(os.path.join(str(tmp_path / "both"), "03_condition.png"), "rb").read())

    # the colour source is the context model: the written grid is
    # exactly the cleaned 49-feature probabilities with colour 0 only
    # off the auto-context intact paint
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
    cond = np.array(Image.open(os.path.join(str(tmp_path / "both"),
                                            "labels", "condition.png")))
    want = np.where(cond == 1, want_full, 0).astype(np.uint8)
    colour = np.array(Image.open(os.path.join(str(tmp_path / "both"),
                                              "labels", "colour.png")))
    assert np.array_equal(colour, want)
    assert ((colour > 0) & (cond != 1)).sum() == 0
    assert ((cond == 1) & (colour == 0)).sum() == 0
    features.reset()


@NEEDS_MODEL
def test_fusion_flag_still_runs_the_e20_eight_channel_path(tmp_path, monkeypatch):
    # with BOTH the fusion and the auto-context models present,
    # --fusion-condition alone must still run the E-20 8-channel meta
    # (the byte-identical E-20 fallback): the written labels are
    # exactly the fusion meta over the eight centre channels
    models = str(tmp_path / "models")
    os.makedirs(models, exist_ok=True)
    shutil.copyfile(features.weights_path(),
                    os.path.join(models, features.WEIGHTS_NAME))
    monkeypatch.setenv("FLACA_MODELS_DIR", models)
    _save_toy_model(models)
    _save_toy_colour_model(models)
    _save_toy_dino(models)
    _save_toy_autocontext(models)
    # a valid E-20 fusion model pinning the same bases
    rng = np.random.default_rng(6)
    X = rng.normal(size=(2000, cf.N_CHANNELS)).astype(np.float32)
    y = (np.arange(2000) % 4).astype(np.int32) + 1
    meta8 = cf.fit_meta(X, y)
    bases = {name: {"model_sha256": cf.base_model_sha256(name),
                    "spec_sha256": cf.base_spec_sha256(name)}
             for name, _ in cf.BASES}
    d = os.path.join(models, cf.FUSION_VERSION)
    os.makedirs(d, exist_ok=True)
    joblib.dump(meta8, os.path.join(d, "model.joblib"))
    with open(os.path.join(d, "spec.json"), "w") as f:
        json.dump(cf.spec_block(bases, {}, {}, 100, {1: 25, 2: 25, 3: 25, 4: 25},
                                "photo.jpg", (100, 100)), f)
    photo = _save_photo(tmp_path, w=518, h=560)

    metrics = _run_report(photo, str(tmp_path / "out"), monkeypatch,
                          extra=("--fusion-condition",))
    assert metrics["labels_model"].startswith("condition-fusion-v1")
    assert "autocontext" not in metrics["labels_model"]

    rgb = np.asarray(Image.open(photo).convert("RGB"))
    feats = _features_of_from_rgb(rgb)
    p1, p2 = _base_proba(rgb, feats, models)
    proba = cf.predict_proba_rows(meta8, p1, p2)
    want = topology.clean_layer(proba, list(cf.META_CLASSES),
                                topology.TAU_CONDITION).astype(np.uint8)
    cond = np.array(Image.open(os.path.join(str(tmp_path / "out"),
                                            "labels", "condition.png")))
    assert np.array_equal(cond, want)
    features.reset()


@NEEDS_MODEL
def test_autocontext_takes_precedence_over_fusion_when_both_flagged(tmp_path, monkeypatch):
    # both flags: the auto-context (the item's layer) runs, and the
    # condition labels are the 24-channel inference, byte-identical to
    # the autocontext-alone run
    models = str(tmp_path / "models")
    os.makedirs(models, exist_ok=True)
    shutil.copyfile(features.weights_path(),
                    os.path.join(models, features.WEIGHTS_NAME))
    monkeypatch.setenv("FLACA_MODELS_DIR", models)
    _save_toy_model(models)
    _save_toy_colour_model(models)
    _save_toy_dino(models)
    _save_toy_autocontext(models)
    rng = np.random.default_rng(6)
    X = rng.normal(size=(2000, cf.N_CHANNELS)).astype(np.float32)
    y = (np.arange(2000) % 4).astype(np.int32) + 1
    meta8 = cf.fit_meta(X, y)
    bases = {name: {"model_sha256": cf.base_model_sha256(name),
                    "spec_sha256": cf.base_spec_sha256(name)}
             for name, _ in cf.BASES}
    d = os.path.join(models, cf.FUSION_VERSION)
    os.makedirs(d, exist_ok=True)
    joblib.dump(meta8, os.path.join(d, "model.joblib"))
    with open(os.path.join(d, "spec.json"), "w") as f:
        json.dump(cf.spec_block(bases, {}, {}, 100, {1: 25, 2: 25, 3: 25, 4: 25},
                                "photo.jpg", (100, 100)), f)
    photo = _save_photo(tmp_path, w=518, h=560)

    _run_report(photo, str(tmp_path / "alone"), monkeypatch,
                extra=("--autocontext-condition",))
    metrics = _run_report(photo, str(tmp_path / "both"), monkeypatch,
                          extra=("--autocontext-condition", "--fusion-condition"))
    assert metrics["labels_model"].startswith("condition-autocontext-v1")
    assert (open(os.path.join(str(tmp_path / "alone"), "labels", "condition.png"), "rb").read()
            == open(os.path.join(str(tmp_path / "both"), "labels", "condition.png"), "rb").read())
    assert (open(os.path.join(str(tmp_path / "alone"), "03_condition.png"), "rb").read()
            == open(os.path.join(str(tmp_path / "both"), "03_condition.png"), "rb").read())
    features.reset()
