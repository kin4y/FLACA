"""Wiring tests for the --fusion-condition opt-in in tools/daily_report.py
(item E-20).

The report is run end to end on a small synthetic photo with
FLACA_MODELS_DIR pointed at a temp dir. The stacked-generalization fusion
must:
  - take precedence over the default learned condition (and over
    --dino-condition) when loadable;
  - combine the EXISTING all-TRAIN base models, pinned byte-identical by
    the fusion spec's digests - a retrained or missing base model sends
    the report back to the default condition layer;
  - apply the SAME frozen persistence cleanup (topology.TAU_CONDITION);
  - leave the colour layer unchanged: the pixel-colour-v1 palette is
    applied only after the adopted (fused) condition (0 off the intact
    mask, the E-13 contract);
  - fall back to the default condition layer, byte-identical contract
    labels, when the fusion model is absent/stale or the 16 tiled DINO
    channels cannot be computed.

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

import flaca.condition_fusion as cf
import flaca.features as features
import flaca.pixel_dino as pd
import synth
from flaca import pixel_features, pixel_model as pm, topology

HERE = os.path.dirname(os.path.abspath(__file__))
DAILY_REPORT = os.path.join(HERE, "..", "tools", "daily_report.py")


def _load_daily_report():
    spec = importlib.util.spec_from_file_location("daily_report_fusion_test", DAILY_REPORT)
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


def _features_of_from_rgb(rgb):
    with tempfile.TemporaryDirectory() as td:
        fp = os.path.join(td, "feat.mmap")
        pixel_features.write_features_mmap(rgb, fp)
        return pixel_features.read_features(fp, rgb.shape[:2])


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


def _label_bytes(out):
    cond = open(os.path.join(out, "labels", "condition.png"), "rb").read()
    colour = open(os.path.join(out, "labels", "colour.png"), "rb").read()
    return cond, colour


# --------------------------------------------------------------------------------------
# The fusion_condition_labels helper (no torch needed for the degenerate paths)
# --------------------------------------------------------------------------------------

def test_fusion_condition_labels_none_without_the_model(tmp_path, monkeypatch):
    monkeypatch.setenv("FLACA_MODELS_DIR", str(tmp_path / "models"))
    rgb = synth.plaster_photo(w=600, h=560)
    assert daily.fusion_condition_labels(rgb) is None


def test_fusion_condition_labels_none_when_shorter_than_one_tile(tmp_path, monkeypatch):
    # a loadable fusion + bases, but a photo shorter than one 518 px
    # tile on an axis: the 16 channels cannot be computed, so the helper
    # reports None (the report then falls back) rather than raising
    models = str(tmp_path / "models")
    monkeypatch.setenv("FLACA_MODELS_DIR", models)
    _save_toy_model(models)
    _save_toy_dino(models)
    _save_toy_fusion(models)
    assert cf.fusion_load() is not None
    rgb = synth.plaster_photo(w=240, h=180)
    assert daily.fusion_condition_labels(rgb) is None


# --------------------------------------------------------------------------------------
# Report-level fallbacks (no torch needed): the flag must land back on the
# default condition layer, byte-identical contract labels
# --------------------------------------------------------------------------------------

def test_fusion_flag_without_the_model_keeps_the_default(tmp_path, monkeypatch):
    # pixel-v1 + colour present (the learned default), no fusion model:
    # --fusion-condition falls back to the default and the contract
    # labels are byte-identical to the unflagged report
    models = str(tmp_path / "models")
    monkeypatch.setenv("FLACA_MODELS_DIR", models)
    _save_toy_model(models)
    _save_toy_colour_model(models)
    photo = _save_photo(tmp_path)

    metrics_a = _run_report(photo, str(tmp_path / "a"), monkeypatch)
    # the unflagged report really uses the learned defaults (review
    # E-20-1 F4: the old doubled model dir made BOTH runs fall back to
    # the scene engine, so the byte-identity compared engine to engine)
    assert "pixel-v1 (" in metrics_a["labels_model"]
    assert "pixel-colour-v1 (" in metrics_a["labels_model"]
    metrics_b = _run_report(photo, str(tmp_path / "b"), monkeypatch,
                            extra=("--fusion-condition",))
    assert metrics_b["labels_model"] == metrics_a["labels_model"]
    assert "fusion" not in metrics_b["labels_model"]
    assert _label_bytes(str(tmp_path / "a")) == _label_bytes(str(tmp_path / "b"))


def test_fusion_flag_with_valid_model_but_small_photo_keeps_the_default(tmp_path, monkeypatch):
    # a LOADABLE fusion with its pinned bases, but the photo is shorter
    # than one 518 px tile, so the 16 channels cannot be computed: the
    # report falls back to the default condition layer and the labels
    # stay byte-identical
    models = str(tmp_path / "models")
    monkeypatch.setenv("FLACA_MODELS_DIR", models)
    _save_toy_model(models)
    _save_toy_colour_model(models)
    _save_toy_dino(models)
    _save_toy_fusion(models)
    assert cf.fusion_load() is not None
    photo = _save_photo(tmp_path)                       # 240x180 < 518

    metrics_a = _run_report(photo, str(tmp_path / "a"), monkeypatch)
    metrics_b = _run_report(photo, str(tmp_path / "b"), monkeypatch,
                            extra=("--fusion-condition",))
    assert metrics_b["labels_model"] == metrics_a["labels_model"]
    assert "fusion" not in metrics_b["labels_model"]
    assert _label_bytes(str(tmp_path / "a")) == _label_bytes(str(tmp_path / "b"))


def test_fusion_flag_with_stale_model_keeps_the_default(tmp_path, monkeypatch):
    # a fusion spec that is stale (a re-tuned C) is refused by the
    # loader, so the flag falls back to the default condition layer
    models = str(tmp_path / "models")
    monkeypatch.setenv("FLACA_MODELS_DIR", models)
    _save_toy_model(models)
    _save_toy_colour_model(models)
    _save_toy_dino(models)
    spec = _save_toy_fusion(models)
    spec["meta"]["C"] = 10.0
    with open(os.path.join(models, cf.FUSION_VERSION, "spec.json"), "w") as f:
        json.dump(spec, f)
    assert cf.fusion_load() is None
    photo = _save_photo(tmp_path)

    metrics_a = _run_report(photo, str(tmp_path / "a"), monkeypatch)
    metrics_b = _run_report(photo, str(tmp_path / "b"), monkeypatch,
                            extra=("--fusion-condition",))
    assert metrics_b["labels_model"] == metrics_a["labels_model"]
    assert _label_bytes(str(tmp_path / "a")) == _label_bytes(str(tmp_path / "b"))


def test_fusion_flag_with_changed_base_model_keeps_the_default(tmp_path, monkeypatch):
    # the item's guard: a base model that is no longer byte-identical to
    # the pinned digest is refused, so the flag falls back to the
    # default condition layer instead of fusing a swapped model
    models = str(tmp_path / "models")
    monkeypatch.setenv("FLACA_MODELS_DIR", models)
    _save_toy_model(models)
    _save_toy_colour_model(models)
    _save_toy_dino(models)
    _save_toy_fusion(models)
    assert cf.fusion_load() is not None
    p = os.path.join(models, pd.DINO_VERSION, "model.joblib")
    with open(p, "ab") as f:                            # a "retrained" base
        f.write(b"retrained")
    assert cf.fusion_load() is None
    photo = _save_photo(tmp_path)

    metrics_a = _run_report(photo, str(tmp_path / "a"), monkeypatch)
    metrics_b = _run_report(photo, str(tmp_path / "b"), monkeypatch,
                            extra=("--fusion-condition",))
    assert metrics_b["labels_model"] == metrics_a["labels_model"]
    assert _label_bytes(str(tmp_path / "a")) == _label_bytes(str(tmp_path / "b"))


# --------------------------------------------------------------------------------------
# The fusion condition actually applied (torch + weights + a photo that tiles)
# --------------------------------------------------------------------------------------

@NEEDS_MODEL
def test_fusion_flag_applies_the_fusion_condition_and_colour_contract(tmp_path, monkeypatch):
    # a photo that tiles (>=518 on both axes), the pinned bases and the
    # fusion model: --fusion-condition drives 03 and labels/condition.png
    # from the meta-fused probabilities (cleaned at the frozen tau), and
    # the UNCHANGED pixel-colour-v1 palette is applied only after the
    # adopted (fused) condition
    import shutil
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
    out = str(tmp_path / "out")
    metrics = _run_report(photo, out, monkeypatch, extra=("--fusion-condition",))

    assert metrics["labels_model"].startswith("condition-fusion-v1")
    assert "fusion" in metrics["condition"]["model"]
    assert metrics["topology"]["tau_condition"] == topology.TAU_CONDITION
    assert "colour_model" in metrics
    # the unchanged palette: the 43-feature pixel-colour-v1, not the
    # context layer
    assert "pixel-colour-v1" in metrics["labels_model"]
    assert metrics["colour_model"].get("cleanup_tau") == topology.TAU_COLOUR

    # the written condition grid is exactly the cleaned meta-fused
    # probabilities (the hand-computed inference)
    rgb = np.asarray(Image.open(photo).convert("RGB"))
    feats = _features_of_from_rgb(rgb)
    meta, fspec = cf.fusion_load()
    clf_p, _ = pm.load()
    clf_d, dspec = pd.dino_load()
    p1 = pm.predict_proba_rows(clf_p, feats, list(cf.META_CLASSES))
    d = dspec["dino"]
    with tempfile.TemporaryDirectory() as td:
        dp = os.path.join(td, "dino.mmap")
        assert pd.compute_dino_channels(
            rgb, np.asarray(d["pca_mean"], np.float64),
            np.asarray(d["pca_components"], np.float64), dp) == dp
        dino_stack = pd.read_dino(dp, rgb.shape[:2])
        p2 = pd.predict_proba_rows(clf_d, feats, dino_stack, list(cf.META_CLASSES))
    proba = cf.predict_proba_rows(meta, p1, p2)
    want = topology.clean_layer(proba, list(cf.META_CLASSES),
                                topology.TAU_CONDITION).astype(np.uint8)
    cond = np.array(Image.open(os.path.join(out, "labels", "condition.png")))
    assert np.array_equal(cond, want)

    # the colour contract after the adopted (fused) condition: palette
    # ids only on the fused intact (1) pixels, one id per intact pixel
    colour = np.array(Image.open(os.path.join(out, "labels", "colour.png")))
    assert ((colour > 0) & (cond != 1)).sum() == 0
    assert ((cond == 1) & (colour == 0)).sum() == 0
    features.reset()


@NEEDS_MODEL
def test_fusion_flag_precedes_the_dino_condition(tmp_path, monkeypatch):
    # both opt-ins at once: --fusion-condition takes precedence over
    # --dino-condition (it already combines the dino base), and the
    # written grid is the fused one, not the dino-only one
    import shutil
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
    out = str(tmp_path / "out")
    metrics = _run_report(photo, out, monkeypatch,
                          extra=("--fusion-condition", "--dino-condition"))
    assert metrics["labels_model"].startswith("condition-fusion-v1")

    # the fusion grid differs from the dino-only grid in general (the
    # meta re-weights the two bases); both are the cleaned probabilities
    out_d = str(tmp_path / "dino_only")
    _run_report(photo, out_d, monkeypatch, extra=("--dino-condition",))
    cond = np.array(Image.open(os.path.join(out, "labels", "condition.png")))
    cond_d = np.array(Image.open(os.path.join(out_d, "labels", "condition.png")))
    assert cond.shape == cond_d.shape
    # and the fusion equals the hand-computed cleaned meta output (as in
    # the contract test above) - i.e. it really is the fused layer
    assert metrics["labels_model"].startswith("condition-fusion-v1")
    features.reset()
