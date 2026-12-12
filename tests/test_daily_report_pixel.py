"""Wiring tests for the optional learned condition model in
tools/daily_report.py (item E-9).

The report is run end to end on a small synthetic photo, with
FLACA_MODELS_DIR pointed at a temp dir (no DINOv2 weights, so the scene
fallback runs):
  - without the model files the flaca.condition engine writes the labels
    (labels_model = "engine") - the existing behaviour;
  - with a saved pixel model the report uses it for 03 and
    labels/condition.png (labels_model = "pixel-v1 ..."), and the written
    grid must equal the model's own direct prediction on the same photo.
"""
import importlib.util
import json
import os
import sys
import tempfile

import joblib
import numpy as np
from PIL import Image

import flaca.features as features
import synth
from flaca import pixel_features, pixel_model as pm

HERE = os.path.dirname(os.path.abspath(__file__))
DAILY_REPORT = os.path.join(HERE, "..", "tools", "daily_report.py")


def _load_daily_report():
    spec = importlib.util.spec_from_file_location("daily_report_pixel_test", DAILY_REPORT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


daily = _load_daily_report()


def _save_photo(directory):
    rgb = synth.plaster_photo(w=240, h=180)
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


def test_no_model_falls_back_to_the_engine(tmp_path, monkeypatch):
    monkeypatch.setenv("FLACA_MODELS_DIR", str(tmp_path / "models"))
    photo = _save_photo(tmp_path)
    metrics = _run_report(photo, str(tmp_path / "out"), monkeypatch)
    assert metrics["labels_model"] == "engine"
    assert metrics["condition"]["model"] == "scene+texture v1"
    assert os.path.exists(str(tmp_path / "out" / "labels" / "condition.png"))
    cond = np.array(Image.open(str(tmp_path / "out" / "labels" / "condition.png")))
    assert cond.shape == (180, 240) and cond.dtype == np.uint8
    assert set(np.unique(cond)) <= {0, 1, 2, 3, 4}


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


def test_learned_model_drives_03_and_the_condition_labels(tmp_path, monkeypatch):
    monkeypatch.setenv("FLACA_MODELS_DIR", str(tmp_path / "models"))
    models_dir = str(tmp_path / "models" / "pixel-v1")
    clf = _save_toy_model(models_dir)
    photo = _save_photo(tmp_path)
    out = str(tmp_path / "out")
    metrics = _run_report(photo, out, monkeypatch, extra=("--learned-condition",))

    assert metrics["labels_model"].startswith("pixel-v1")
    assert metrics["condition"]["model"].startswith("pixel model hgb")
    assert metrics["condition_regions"] == []
    assert os.path.exists(os.path.join(out, "03_condition.png"))

    # the contract label is exactly the model's own prediction on the
    # display-size photo (features -> row-chunked predict, same recipe)
    rgb = np.asarray(Image.open(photo).convert("RGB"))
    with tempfile.TemporaryDirectory() as td:
        fp = os.path.join(td, "feat.mmap")
        pixel_features.write_features_mmap(rgb, fp)
        feats = pixel_features.read_features(fp, rgb.shape[:2])
        direct = pm.predict_rows(clf, feats).astype(np.uint8)
    written = np.array(Image.open(os.path.join(out, "labels", "condition.png")))
    assert written.shape == (180, 240)
    assert np.array_equal(written, direct)
    assert set(np.unique(written)) <= {1, 3}            # the toy model's classes

    # colour.png follows the learned condition: ids only on intact (1) pixels
    colour = np.array(Image.open(os.path.join(out, "labels", "colour.png")))
    assert ((colour > 0) & (written != 1)).sum() == 0


def test_learned_condition_labels_none_without_the_model(tmp_path, monkeypatch):
    monkeypatch.setenv("FLACA_MODELS_DIR", str(tmp_path / "models"))
    rgb = synth.plaster_photo(w=120, h=90)
    assert daily.learned_condition_labels(rgb) is None


def test_learned_path_is_off_by_default(tmp_path, monkeypatch):
    # with the model files present but no --learned-condition flag, the
    # report must stay on the engine (the learned model's scored run still
    # misses the fragmentation <2.013 and run-time <600 s gates, review
    # E-9-1 F2; the item's negative branch: disabled by default)
    monkeypatch.setenv("FLACA_MODELS_DIR", str(tmp_path / "models"))
    _save_toy_model(str(tmp_path / "models" / "pixel-v1"))
    photo = _save_photo(tmp_path)
    metrics = _run_report(photo, str(tmp_path / "out"), monkeypatch)
    assert metrics["labels_model"] == "engine"
    assert metrics["condition"]["model"] == "scene+texture v1"
