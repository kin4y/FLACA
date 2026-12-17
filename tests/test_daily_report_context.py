"""Wiring tests for the --context-colour opt-in in tools/daily_report.py
(item E-18).

The report is run end to end on a small synthetic photo with
FLACA_MODELS_DIR pointed at a temp dir. The opt-in multiscale-context
colour model (pure NumPy/OpenCV, no torch needed) must:
  - take precedence over the default colour layer when loadable;
  - keep the default cleaned pixel-v1 condition UNCHANGED, so
    labels/condition.png is byte-identical to the unflagged report;
  - clean its full-frame 49-feature probabilities at the frozen
    topology.TAU_COLOUR and write colour 0 only off the cleaned
    condition's intact paint (the E-13 contract);
  - fall back to the default colour layer when the model is absent or
    stale - and on that fallback the contract label maps stay
    byte-identical to the unflagged report.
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
import flaca.pixel_dino as pd
import synth
from flaca import pixel_features, pixel_model as pm, topology

HERE = os.path.dirname(os.path.abspath(__file__))
DAILY_REPORT = os.path.join(HERE, "..", "tools", "daily_report.py")


def _load_daily_report():
    spec = importlib.util.spec_from_file_location("daily_report_context_test", DAILY_REPORT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


daily = _load_daily_report()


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


def _save_toy_model(models_dir, algorithm="logreg", slic_size=0):
    """A loadable pixel-v1 condition model (two classes, 1 and 3)."""
    rng = np.random.default_rng(0)
    X = rng.normal(0, 3.0, size=(4000, pixel_features.N_FEATURES)).astype(np.float32)
    y = (X[:, 0] > 0).astype(np.int32) * 2 + 1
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


def _save_toy_dino(models_dir):
    """A loadable 59-feature dino condition model (item E-17): the loader
    accepts it, but its PCA is synthetic. It is used to prove the dino flag
    falls back cleanly when the photo is shorter than one 518 px tile -
    loading the model needs no torch, only the report's channel step does."""
    rng = np.random.default_rng(2)
    X = rng.normal(0, 3.0, size=(4000, pd.N_FEATURES)).astype(np.float32)
    y = (np.arange(4000) % 4).astype(np.int32) + 1          # condition 1,2,3,4
    clf = pm.fit_model("logreg", X, y)
    d = os.path.join(models_dir, pd.DINO_VERSION)
    os.makedirs(d, exist_ok=True)
    joblib.dump(clf, os.path.join(d, "model.joblib"))
    spec = {"version": pd.DINO_VERSION,
            "features_version": pixel_features.FEATURES_VERSION,
            "algorithm": "logreg", "slic_size": 0,
            "n_features": pd.N_FEATURES,
            "feature_names": list(pd.FEATURE_NAMES),
            "classes": [1, 2, 3, 4],
            "dino": pd.dino_spec_block(np.zeros(384), np.eye(384)[:16],
                                       np.linspace(0.5, 0.01, 16), 1000)}
    with open(os.path.join(d, "spec.json"), "w") as f:
        json.dump(spec, f)
    return clf


# --------------------------------------------------------------------------------------
# Fallbacks (no torch needed): the flag must land back on the default colour
# layer, byte-identical contract labels
# --------------------------------------------------------------------------------------

def test_context_flag_without_the_model_keeps_the_default(tmp_path, monkeypatch):
    monkeypatch.setenv("FLACA_MODELS_DIR", str(tmp_path / "models"))
    _save_toy_model(str(tmp_path / "models" / "pixel-v1"))
    _save_toy_colour_model(str(tmp_path / "models" / pm.COLOUR_VERSION))
    photo = _save_photo(tmp_path)

    metrics_a = _run_report(photo, str(tmp_path / "a"), monkeypatch)
    metrics_b = _run_report(photo, str(tmp_path / "b"), monkeypatch,
                            extra=("--context-colour",))
    assert metrics_b["labels_model"] == metrics_a["labels_model"]
    assert "context" not in metrics_b["labels_model"]
    assert _label_bytes(str(tmp_path / "a")) == _label_bytes(str(tmp_path / "b"))


def test_context_flag_with_stale_model_keeps_the_default(tmp_path, monkeypatch):
    monkeypatch.setenv("FLACA_MODELS_DIR", str(tmp_path / "models"))
    _save_toy_model(str(tmp_path / "models" / "pixel-v1"))
    _save_toy_colour_model(str(tmp_path / "models" / pm.COLOUR_VERSION))
    _save_toy_context(str(tmp_path / "models"))
    d = os.path.join(str(tmp_path / "models"), cc.CONTEXT_MODEL_VERSION, "spec.json")
    with open(d) as f:
        spec = json.load(f)
    spec["n_features"] = pixel_features.N_FEATURES       # stale: 43, not 49
    with open(d, "w") as f:
        json.dump(spec, f)
    assert cc.context_load() is None
    photo = _save_photo(tmp_path)

    metrics_a = _run_report(photo, str(tmp_path / "a"), monkeypatch)
    metrics_b = _run_report(photo, str(tmp_path / "b"), monkeypatch,
                            extra=("--context-colour",))
    assert metrics_b["labels_model"] == metrics_a["labels_model"]
    assert _label_bytes(str(tmp_path / "a")) == _label_bytes(str(tmp_path / "b"))


def test_context_flag_with_bad_context_version_falls_back(tmp_path, monkeypatch):
    # a context_version mismatch (a model trained on a different context)
    # is refused by the guarded loader, so the flag falls back
    monkeypatch.setenv("FLACA_MODELS_DIR", str(tmp_path / "models"))
    _save_toy_model(str(tmp_path / "models" / "pixel-v1"))
    _save_toy_colour_model(str(tmp_path / "models" / pm.COLOUR_VERSION))
    _save_toy_context(str(tmp_path / "models"))
    d = os.path.join(str(tmp_path / "models"), cc.CONTEXT_MODEL_VERSION, "spec.json")
    with open(d) as f:
        spec = json.load(f)
    spec["context_version"] = "colour-context-v0"
    with open(d, "w") as f:
        json.dump(spec, f)
    assert cc.context_load() is None
    photo = _save_photo(tmp_path)

    metrics_a = _run_report(photo, str(tmp_path / "a"), monkeypatch)
    metrics_b = _run_report(photo, str(tmp_path / "b"), monkeypatch,
                            extra=("--context-colour",))
    assert metrics_b["labels_model"] == metrics_a["labels_model"]
    assert _label_bytes(str(tmp_path / "a")) == _label_bytes(str(tmp_path / "b"))


# --------------------------------------------------------------------------------------
# The context colour actually applied
# --------------------------------------------------------------------------------------

def test_context_flag_applies_the_context_colour(tmp_path, monkeypatch):
    models = str(tmp_path / "models")
    monkeypatch.setenv("FLACA_MODELS_DIR", models)
    _save_toy_model(os.path.join(models, "pixel-v1"))
    _save_toy_context(models)                    # no pixel-colour-v1
    photo = _save_photo(tmp_path)
    out = str(tmp_path / "out")
    metrics = _run_report(photo, out, monkeypatch, extra=("--context-colour",))

    # the condition stays the default cleaned pixel-v1; only the colour
    # layer carries the context model
    assert metrics["labels_model"].startswith("pixel-v1")
    assert "pixel-colour-context-v1" in metrics["labels_model"]
    assert metrics["colour_model"]["cleanup_tau"] == topology.TAU_COLOUR
    assert metrics["colour_model"]["n_features"] == cc.N_FEATURES
    assert metrics["colour_model"]["context_version"] == cc.CONTEXT_VERSION

    # the written condition grid is byte-identical to the default (no-flag)
    # report: --context-colour must not touch the condition layer
    _run_report(photo, str(tmp_path / "def"), monkeypatch)
    assert open(os.path.join(out, "labels", "condition.png"), "rb").read() == \
        open(os.path.join(str(tmp_path / "def"), "labels", "condition.png"), "rb").read()

    # the written colour grid is exactly the cleaned 49-feature probabilities
    # with colour 0 only off the cleaned condition's intact paint (E-13)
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


# --------------------------------------------------------------------------------------
# The E-19 combination: --dino-condition and --context-colour together.
# Here the photo is shorter than one 518 px tile, so the dino condition cannot
# compute its channels and falls back to the default cleaned condition: the
# composition must be byte-identical to --context-colour alone.
# --------------------------------------------------------------------------------------

def test_context_flag_with_dino_condition_falls_back_cleanly(tmp_path, monkeypatch):
    # --dino-condition and --context-colour at once, with a LOADABLE dino
    # model but a photo shorter than one 518 px tile (the channel step needs
    # torch and cannot run here): the dino condition falls back to the
    # default cleaned pixel-v1 condition, and the context colour still
    # applies on that intact mask. The result must be byte-identical to the
    # --context-colour-alone run, with the condition layer untouched
    # (item E-19's combined-flag contract).
    monkeypatch.setenv("FLACA_MODELS_DIR", str(tmp_path / "models"))
    _save_toy_model(str(tmp_path / "models" / "pixel-v1"))
    _save_toy_context(str(tmp_path / "models"))
    _save_toy_dino(str(tmp_path / "models"))           # present, but the photo is small
    assert pd.dino_load() is not None
    photo = _save_photo(tmp_path)                     # 240x180, shorter than one tile

    metrics_ctx = _run_report(photo, str(tmp_path / "ctx"), monkeypatch,
                              extra=("--context-colour",))
    metrics_both = _run_report(photo, str(tmp_path / "both"), monkeypatch,
                               extra=("--dino-condition", "--context-colour"))

    # the dino flag is a clean no-op fallback: no dino in the provenance,
    # the default condition is still what ran
    assert "dino" not in metrics_both["labels_model"]
    assert metrics_both["labels_model"].startswith("pixel-v1")
    # the context colour still applies, and the whole result equals the
    # --context-colour-alone run (byte-identical condition AND colour)
    assert "pixel-colour-context-v1" in metrics_both["labels_model"]
    assert metrics_both["colour_model"]["n_features"] == cc.N_FEATURES
    assert metrics_both["labels_model"] == metrics_ctx["labels_model"]
    assert _label_bytes(str(tmp_path / "ctx")) == _label_bytes(str(tmp_path / "both"))
