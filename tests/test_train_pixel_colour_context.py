"""Tests for tools/train_pixel_colour_context.py (item E-18).

The trainer is pure NumPy/OpenCV/sklearn (no torch, no weights), so the
end-to-end smoke run on a small synthetic photo runs unconditionally in
the web-app container.
"""
import importlib.util
import json
import os

import numpy as np
import pytest
from PIL import Image

import flaca.colour_context as cc
from flaca import pixel_features, pixel_model as pm

HERE = os.path.dirname(os.path.abspath(__file__))
TRAINER = os.path.join(HERE, "..", "tools", "train_pixel_colour_context.py")


def _load_trainer():
    spec = importlib.util.spec_from_file_location("train_pixel_colour_context_test", TRAINER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


trainer = _load_trainer()


def test_display_size_keeps_the_longest_edge_at_1600():
    assert trainer.display_size(4032, 3024) == (1600, 1200)
    assert trainer.display_size(800, 600) == (800, 600)
    assert trainer.display_size(100, 4000) == (40, 1600)


def test_combined_rows_is_the_43_plus_6_bank_in_row_major_order():
    rng = np.random.default_rng(0)
    h, w = 5, 4
    feats = rng.normal(size=(h, w, pixel_features.N_FEATURES)).astype(np.float32)
    ctx = rng.normal(size=(h, w, cc.N_CONTEXT)).astype(np.float32)
    idx = np.array([0, 1, h * w - 1, 7])
    rows = trainer._combined_rows(feats, ctx, idx)
    assert rows.shape == (4, cc.N_FEATURES) and rows.dtype == np.float32
    for k, i in enumerate(idx):
        y, x = divmod(int(i), w)
        assert np.array_equal(rows[k, :43], feats[y, x])
        assert np.array_equal(rows[k, 43:], ctx[y, x])
    # the flat index's column is x = idx % w (the E-8 split-bug rule)
    assert np.array_equal(idx % w, [0, 1, w - 1, 3])


def _make_train_dir(directory, h, w):
    """Four full-width horizontal paint bands (so each vertical train strip
    contains every colour), all intact paint, over a plaster ground.

    The left and right strips carry the same bands, so a model fit on one
    strip generalizes to the other (the cross-strip proxy is learnable).
    Returns the condition and colour grids.
    """
    rng = np.random.default_rng(11)
    bands = [(50, 70, 160), (150, 110, 50), (50, 150, 110), (175, 135, 95),
             (95, 45, 45)]
    rgb = np.empty((h, w, 3), np.float32)
    colour = np.zeros((h, w), np.uint8)
    bh = h // len(bands)
    for i, col in enumerate(bands):
        rgb[i * bh:(i + 1) * bh, :] = col
        colour[i * bh:(i + 1) * bh, :] = i + 1
    rgb = np.clip(rgb + 3 * rng.standard_normal(rgb.shape), 0, 255).astype(np.uint8)
    cond = np.ones((h, w), np.uint8)      # every pixel is intact paint here
    split = np.full((h, w), 2, np.uint8)  # 1 = train strip, 2 = gap/holdout
    split[:, :w // 4] = 1
    split[:, 3 * w // 4:] = 1
    os.makedirs(directory, exist_ok=True)
    Image.fromarray(rgb).save(os.path.join(directory, "photo.jpg"), quality=95)
    Image.fromarray(cond).save(os.path.join(directory, "condition.png"))
    Image.fromarray(colour).save(os.path.join(directory, "colour.png"))
    Image.fromarray(split).save(os.path.join(directory, "split.png"))
    return cond, colour, split


def test_trainer_end_to_end_on_a_synthetic_photo(tmp_path, monkeypatch, capsys):
    h, w = 240, 360
    train = str(tmp_path / "train")
    _make_train_dir(train, h, w)
    photo = os.path.join(train, "photo.jpg")
    models = str(tmp_path / "models")
    monkeypatch.setenv("FLACA_MODELS_DIR", models)

    import sys
    old_argv = sys.argv
    sys.argv = ["train_pixel_colour_context.py", "--image", photo,
                "--train", train, "--runs", str(tmp_path / "runs"),
                "--models", os.path.join(models, cc.CONTEXT_MODEL_VERSION)]
    try:
        trainer.main()
    finally:
        sys.argv = old_argv

    # the saved model: the 49-feature bank, the fixed logreg / SLIC 0 recipe
    with open(os.path.join(models, cc.CONTEXT_MODEL_VERSION, "spec.json")) as f:
        spec = json.load(f)
    assert spec["version"] == cc.CONTEXT_MODEL_VERSION
    assert spec["context_version"] == cc.CONTEXT_VERSION
    assert spec["context_sigmas"] == list(cc.SIGMAS)
    assert spec["n_features"] == 49
    assert spec["feature_names"][:43] == list(pixel_features.FEATURE_NAMES)
    assert spec["feature_names"][43:] == list(cc.CONTEXT_NAMES)
    assert "x" not in spec["feature_names"] and "y" not in spec["feature_names"]
    assert spec["algorithm"] == "logreg" and spec["slic_size"] == 0
    assert spec["seed"] == 42 and spec["max_px_per_fit"] == 200000
    assert spec["classes"] == list(pm.COLOUR_CLASSES)

    # the guarded loader accepts exactly what the trainer wrote
    loaded = cc.context_load()
    assert loaded is not None
    clf, spec2 = loaded
    assert spec2 == spec
    assert clf.n_features_in_ == 49

    # the run archive: both cross-strip folds, held-out-only 7-class IoU
    with open(os.path.join(str(tmp_path / "runs"), "metrics.json")) as f:
        m = json.load(f)
    assert set(m["cross_strip"]) == {"left_to_right", "right_to_left"}
    for name in m["cross_strip"]:
        per = m["cross_strip"][name]["per_class"]
        assert set(int(k) for k in per if k != "mIoU") == set(pm.SCORER_COLOUR_CLASSES)
        assert per["mIoU"] > 0.4           # the bands are learnable
        assert m["cross_strip"][name]["train_px"] <= 200000
    assert m["selection"]["cross_strip_mean_miou"] > 0.4
    assert m["n_features"] == 49
    for key in ("features_seconds", "context_seconds", "cross_strip_seconds",
                "refit_seconds", "predict_seconds", "total_seconds"):
        assert m["timing_seconds"][key] > 0
    assert os.path.exists(str(tmp_path / "runs" / "pred_colour.png"))
    pred = np.array(Image.open(str(tmp_path / "runs" / "pred_colour.png")))
    assert pred.shape == (h, w)
    # the preview paints ids only on intact paint, and the bands are found
    assert set(np.unique(pred)) <= {0, 1, 2, 3, 4, 5}
    bh = h // 5
    for c in (1, 2, 3, 4, 5):
        band = pred[(c - 1) * bh + 10: c * bh - 10, :]
        assert (band == c).mean() > 0.7


def test_trainer_is_deterministic(tmp_path, monkeypatch, capsys):
    h, w = 180, 240
    monkeypatch.setenv("FLACA_MODELS_DIR", str(tmp_path / "models"))
    import sys

    def run(runs):
        train = str(tmp_path / "train")
        _make_train_dir(train, h, w)
        photo = os.path.join(train, "photo.jpg")
        old_argv = sys.argv
        sys.argv = ["train_pixel_colour_context.py", "--image", photo, "--train", train,
                    "--runs", runs, "--models",
                    os.path.join(str(tmp_path / "models"), cc.CONTEXT_MODEL_VERSION)]
        try:
            trainer.main()
        finally:
            sys.argv = old_argv
        with open(os.path.join(runs, "metrics.json")) as f:
            return json.load(f)

    a = run(str(tmp_path / "a"))
    b = run(str(tmp_path / "b"))
    assert a["selection"] == b["selection"]
    for name in ("left_to_right", "right_to_left"):
        assert a["cross_strip"][name]["per_class"] == b["cross_strip"][name]["per_class"]
