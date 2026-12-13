"""Wiring tests for the learned condition/colour models in
tools/daily_report.py (items E-9/E-10, defaulted by E-11, persistence-
cleaned by E-13).

The report is run end to end on a small synthetic photo, with
FLACA_MODELS_DIR pointed at a temp dir (no DINOv2 weights, so the scene
fallback runs):
  - without the model files the flaca.condition engine writes the labels
    (labels_model = "engine");
  - with the model files present the learned models are the DEFAULT
    (item E-11): 03 and labels/condition.png from pixel-v1, 02 and
    labels/colour.png from pixel-colour-v1, unless the --engine-*
    ablation switches force an engine;
  - the default grids are the persistence-cleaned probability grids
    (item E-13): the written condition grid equals
    clean_layer(predict_proba) and colour 0 is applied only after the
    cleaned condition mask is final - intact paint may never carry
    colour 0, and every written colour id is model-supported;
  - a stale, corrupt or incomplete model spec (wrong feature bank, a
    non-object JSON, a missing algorithm) falls back to its engine
    automatically.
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
from flaca import pixel_features, pixel_model as pm, topology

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


def _features_of(photo):
    rgb = np.asarray(Image.open(photo).convert("RGB"))
    with tempfile.TemporaryDirectory() as td:
        fp = os.path.join(td, "feat.mmap")
        pixel_features.write_features_mmap(rgb, fp)
        return pixel_features.read_features(fp, rgb.shape[:2])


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
    assert "topology" not in metrics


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


def test_learned_condition_is_the_default_when_the_model_is_present(tmp_path, monkeypatch):
    # items E-11/E-13: with the condition model files present and no
    # flags, the cleaned learned grid drives 03 and labels/condition.png
    monkeypatch.setenv("FLACA_MODELS_DIR", str(tmp_path / "models"))
    _save_toy_model(str(tmp_path / "models" / "pixel-v1"))
    photo = _save_photo(tmp_path)
    out = str(tmp_path / "out")
    metrics = _run_report(photo, out, monkeypatch)
    assert metrics["labels_model"] == "pixel-v1 (hgb, SLIC 0) + cleanup tau 2"
    assert metrics["condition"]["model"].startswith("pixel model hgb")
    assert "persistence cleanup" in metrics["condition"]["model"]
    assert metrics["condition_regions"] == []
    assert metrics["topology"]["tau_condition"] == topology.TAU_CONDITION
    before, after = metrics["topology"]["components"]["condition"]
    assert before >= after >= 0
    assert "colour_model" not in metrics


def test_learned_condition_labels_are_the_cleaned_probability_grid(tmp_path, monkeypatch):
    # item E-13's contract: the written grid is exactly the full-frame
    # predict_proba cleaned at the frozen scale - not the raw argmax
    monkeypatch.setenv("FLACA_MODELS_DIR", str(tmp_path / "models"))
    models_dir = str(tmp_path / "models" / "pixel-v1")
    clf = _save_toy_model(models_dir)
    photo = _save_photo(tmp_path)
    out = str(tmp_path / "out")
    _run_report(photo, out, monkeypatch)

    feats = _features_of(photo)
    proba = pm.predict_proba_rows(clf, feats, clf.classes_)
    want = topology.clean_layer(proba, [int(c) for c in clf.classes_],
                                topology.TAU_CONDITION).astype(np.uint8)
    written = np.array(Image.open(os.path.join(out, "labels", "condition.png")))
    assert written.shape == (180, 240) and written.dtype == np.uint8
    assert np.array_equal(written, want)
    # the toy model's classes, plus 0 where no cleaned class survives
    # (the condition layer's not-paint semantics)
    assert set(np.unique(written)) <= {0, 1, 3}

    # colour.png follows the learned condition: ids only on intact (1) pixels
    colour = np.array(Image.open(os.path.join(out, "labels", "colour.png")))
    assert ((colour > 0) & (written != 1)).sum() == 0


def test_learned_condition_labels_none_without_the_model(tmp_path, monkeypatch):
    monkeypatch.setenv("FLACA_MODELS_DIR", str(tmp_path / "models"))
    rgb = synth.plaster_photo(w=120, h=90)
    assert daily.learned_condition_labels(rgb) is None


def test_learned_condition_labels_accepts_a_shared_feature_stack(tmp_path, monkeypatch):
    # item E-10 shares one feature stack between the condition and the
    # colour layer: passing a precomputed stack must give the same grid
    monkeypatch.setenv("FLACA_MODELS_DIR", str(tmp_path / "models"))
    _save_toy_model(str(tmp_path / "models" / pm.PIXEL_VERSION))
    rgb = synth.plaster_photo(w=120, h=90)
    a, spec = daily.learned_condition_labels(rgb)
    with tempfile.TemporaryDirectory() as td:
        fp = os.path.join(td, "feat.mmap")
        pixel_features.write_features_mmap(rgb, fp)
        feats = pixel_features.read_features(fp, rgb.shape[:2])
        b, spec2 = daily.learned_condition_labels(rgb, feats=feats)
    assert spec is not None and spec == spec2
    assert np.array_equal(a, b)


def test_learned_colour_is_the_default_when_the_model_is_present(tmp_path, monkeypatch):
    # item E-11: with the colour model files present and no flags, the
    # learned palette drives 02 and labels/colour.png
    monkeypatch.setenv("FLACA_MODELS_DIR", str(tmp_path / "models"))
    _save_toy_colour_model(str(tmp_path / "models" / pm.COLOUR_VERSION))
    photo = _save_photo(tmp_path)
    metrics = _run_report(photo, str(tmp_path / "out"), monkeypatch)
    assert metrics["labels_model"] == "engine + pixel-colour-v1 (logreg, SLIC 0)"
    assert "colour_model" in metrics
    assert "colors_learned" in metrics


def test_cleaned_labels_contract_with_both_models(tmp_path, monkeypatch):
    # item E-13: both models present, no flags. The colour layer cleans
    # its UNZEROED full-frame probabilities and applies 0 only after the
    # cleaned condition mask is final: every intact pixel carries one
    # palette id, no colour id sits off intact, and every written id is
    # supported by the colour model's own probabilities.
    monkeypatch.setenv("FLACA_MODELS_DIR", str(tmp_path / "models"))
    _save_toy_model(str(tmp_path / "models" / "pixel-v1"))
    clf_c = _save_toy_colour_model(str(tmp_path / "models" / pm.COLOUR_VERSION))
    photo = _save_photo(tmp_path)
    out = str(tmp_path / "out")
    metrics = _run_report(photo, out, monkeypatch)

    assert metrics["labels_model"] == ("pixel-v1 (hgb, SLIC 0) + cleanup tau 2"
                                       " + pixel-colour-v1 (logreg, SLIC 0) + cleanup tau 2")
    assert metrics["topology"]["tau_colour"] == topology.TAU_COLOUR
    assert "cleanup_tau" in metrics["colour_model"]
    cond = np.array(Image.open(os.path.join(out, "labels", "condition.png")))
    colour = np.array(Image.open(os.path.join(out, "labels", "colour.png")))
    assert ((colour > 0) & (cond != 1)).sum() == 0      # ids only on intact
    assert ((cond == 1) & (colour == 0)).sum() == 0     # and one id per intact pixel
    # the colour grid is the cleaned unzeroed grid masked by the cleaned
    # condition's intact paint
    feats = _features_of(photo)
    cproba = pm.predict_proba_rows(clf_c, feats, clf_c.classes_)
    cfull = topology.clean_layer(cproba, [int(c) for c in clf_c.classes_],
                                 topology.TAU_COLOUR, unknown="argmax").astype(np.uint8)
    assert np.array_equal(colour, np.where(cond == 1, cfull, 0).astype(np.uint8))
    # every written id has model support at its pixel (review E-12-1 F1)
    ys, xs = np.where(colour > 0)
    classes = [int(c) for c in clf_c.classes_]
    for y, x in zip(ys, xs):
        assert cproba[y, x, classes.index(int(colour[y, x]))] > 0


def test_engine_condition_opt_out_keeps_the_learned_colour(tmp_path, monkeypatch):
    # item E-11: --engine-condition forces the flaca.condition engine for
    # 03 and labels/condition.png while the learned colour model stays on
    monkeypatch.setenv("FLACA_MODELS_DIR", str(tmp_path / "models"))
    _save_toy_model(str(tmp_path / "models" / "pixel-v1"))
    _save_toy_colour_model(str(tmp_path / "models" / pm.COLOUR_VERSION))
    photo = _save_photo(tmp_path)
    out = str(tmp_path / "out")
    metrics = _run_report(photo, out, monkeypatch, extra=("--engine-condition",))
    assert metrics["labels_model"] == "engine + pixel-colour-v1 (logreg, SLIC 0)"
    assert metrics["condition"]["model"] == "scene+texture v1"
    assert "topology" not in metrics
    cond = np.array(Image.open(os.path.join(out, "labels", "condition.png")))
    colour = np.array(Image.open(os.path.join(out, "labels", "colour.png")))
    # the contract still holds: colour ids only on the engine's intact (1)
    assert ((colour > 0) & (cond != 1)).sum() == 0


def test_engine_colour_opt_out_keeps_the_learned_condition(tmp_path, monkeypatch):
    # item E-11: --engine-colour forces the scene-aware classes for 02 and
    # labels/colour.png while the learned condition model stays on
    monkeypatch.setenv("FLACA_MODELS_DIR", str(tmp_path / "models"))
    _save_toy_model(str(tmp_path / "models" / "pixel-v1"))
    _save_toy_colour_model(str(tmp_path / "models" / pm.COLOUR_VERSION))
    photo = _save_photo(tmp_path)
    out = str(tmp_path / "out")
    metrics = _run_report(photo, out, monkeypatch, extra=("--engine-colour",))
    assert metrics["labels_model"] == "pixel-v1 (hgb, SLIC 0) + cleanup tau 2"
    assert "colour_model" not in metrics
    assert "colors_learned" not in metrics
    cond = np.array(Image.open(os.path.join(out, "labels", "condition.png")))
    colour = np.array(Image.open(os.path.join(out, "labels", "colour.png")))
    # the scene-class ids sit on the learned condition's intact (1) pixels
    assert ((colour > 0) & (cond != 1)).sum() == 0


def test_learned_colour_with_the_engine_condition(tmp_path, monkeypatch):
    # only the colour model present: the adopted condition is the
    # engine's contract grid, and the colour ids sit on its intact
    # pixels (the item E-10 path, without the cleanup)
    monkeypatch.setenv("FLACA_MODELS_DIR", str(tmp_path / "models"))
    clf_c = _save_toy_colour_model(str(tmp_path / "models" / pm.COLOUR_VERSION))
    photo = _save_photo(tmp_path)
    out = str(tmp_path / "out")
    metrics = _run_report(photo, out, monkeypatch)
    assert metrics["labels_model"] == "engine + pixel-colour-v1 (logreg, SLIC 0)"
    cond = np.array(Image.open(os.path.join(out, "labels", "condition.png")))
    colour = np.array(Image.open(os.path.join(out, "labels", "colour.png")))
    assert ((colour > 0) & (cond != 1)).sum() == 0
    feats = _features_of(photo)
    direct = pm.predict_colour(clf_c, feats, cond == 1).astype(np.uint8)
    assert np.array_equal(colour, direct)


def _stale_spec(path):
    with open(path) as f:
        spec = json.load(f)
    spec["features_version"] = pixel_features.FEATURES_VERSION - 1
    with open(path, "w") as f:
        json.dump(spec, f)


def test_stale_condition_model_falls_back_to_the_engine(tmp_path, monkeypatch):
    # item E-11: a stale feature spec is refused by the default, the
    # flaca.condition engine takes over without any flag
    monkeypatch.setenv("FLACA_MODELS_DIR", str(tmp_path / "models"))
    _save_toy_model(str(tmp_path / "models" / "pixel-v1"))
    _stale_spec(str(tmp_path / "models" / "pixel-v1" / "spec.json"))
    photo = _save_photo(tmp_path)
    metrics = _run_report(photo, str(tmp_path / "out"), monkeypatch)
    assert metrics["labels_model"] == "engine"
    assert metrics["condition"]["model"] == "scene+texture v1"
    assert "topology" not in metrics


def test_stale_colour_model_falls_back_to_the_engine(tmp_path, monkeypatch):
    # item E-11: same fallback for the colour layer
    monkeypatch.setenv("FLACA_MODELS_DIR", str(tmp_path / "models"))
    _save_toy_colour_model(str(tmp_path / "models" / pm.COLOUR_VERSION))
    _stale_spec(str(tmp_path / "models" / pm.COLOUR_VERSION / "spec.json"))
    photo = _save_photo(tmp_path)
    metrics = _run_report(photo, str(tmp_path / "out"), monkeypatch)
    assert metrics["labels_model"] == "engine"
    assert "colour_model" not in metrics


def _write_spec(path, value):
    with open(path, "w") as f:
        json.dump(value, f)


def test_non_object_condition_spec_falls_back_to_the_engine(tmp_path, monkeypatch):
    # review E-11-1 F1: spec.json holding valid JSON that is not an
    # object (null here) must fall back to the engine in the unflagged
    # default report, not crash it
    monkeypatch.setenv("FLACA_MODELS_DIR", str(tmp_path / "models"))
    _save_toy_model(str(tmp_path / "models" / "pixel-v1"))
    _write_spec(str(tmp_path / "models" / "pixel-v1" / "spec.json"), None)
    photo = _save_photo(tmp_path)
    metrics = _run_report(photo, str(tmp_path / "out"), monkeypatch)
    assert metrics["labels_model"] == "engine"
    assert metrics["condition"]["model"] == "scene+texture v1"


def test_non_object_colour_spec_falls_back_to_the_engine(tmp_path, monkeypatch):
    # review E-11-1 F1: same fallback for the colour layer (an array)
    monkeypatch.setenv("FLACA_MODELS_DIR", str(tmp_path / "models"))
    _save_toy_colour_model(str(tmp_path / "models" / pm.COLOUR_VERSION))
    _write_spec(str(tmp_path / "models" / pm.COLOUR_VERSION / "spec.json"), [1, 2, 3])
    photo = _save_photo(tmp_path)
    metrics = _run_report(photo, str(tmp_path / "out"), monkeypatch)
    assert metrics["labels_model"] == "engine"
    assert "colour_model" not in metrics


def test_missing_algorithm_spec_falls_back_to_the_engine(tmp_path, monkeypatch):
    # review E-11-2 F1: an object spec missing 'algorithm' must fall
    # back per layer (it used to KeyError the unflagged report at
    # spec['algorithm']), and an invalid slic_size is refused too
    monkeypatch.setenv("FLACA_MODELS_DIR", str(tmp_path / "models"))
    d = str(tmp_path / "models" / "pixel-v1")
    _save_toy_model(d)
    with open(d + "/spec.json") as f:
        spec = json.load(f)
    del spec["algorithm"]
    _write_spec(d + "/spec.json", spec)
    photo = _save_photo(tmp_path)
    metrics = _run_report(photo, str(tmp_path / "out"), monkeypatch)
    assert metrics["labels_model"] == "engine"
    assert metrics["condition"]["model"] == "scene+texture v1"

    d2 = str(tmp_path / "models" / pm.COLOUR_VERSION)
    _save_toy_colour_model(d2)
    with open(d2 + "/spec.json") as f:
        spec = json.load(f)
    spec["slic_size"] = 64
    _write_spec(d2 + "/spec.json", spec)
    metrics = _run_report(photo, str(tmp_path / "out2"), monkeypatch)
    assert metrics["labels_model"] == "engine"
    assert "colour_model" not in metrics


def test_corrupt_condition_model_falls_back_to_the_engine(tmp_path, monkeypatch):
    # item E-11: a torn-off model file (valid spec) must fall back
    # without crashing the unflagged report
    monkeypatch.setenv("FLACA_MODELS_DIR", str(tmp_path / "models"))
    d = str(tmp_path / "models" / "pixel-v1")
    _save_toy_model(d)
    with open(d + "/model.joblib", "wb") as f:
        f.write(b"not a joblib archive")
    photo = _save_photo(tmp_path)
    metrics = _run_report(photo, str(tmp_path / "out"), monkeypatch)
    assert metrics["labels_model"] == "engine"
    assert metrics["condition"]["model"] == "scene+texture v1"
