"""Tests for tools/train_pixel_dino.py (item E-17).

The frozen ablation needs torch and the pinned DINOv2 weights for the
end-to-end smoke run (it skips there, like the E-1/E-16 trainer tests);
the pure helpers run everywhere.
"""
import importlib.util
import json
import os
import shutil

import numpy as np
import pytest

import flaca.features as features
import flaca.pixel_dino as pd
from flaca import pixel_features, pixel_model as pm

HERE = os.path.dirname(os.path.abspath(__file__))
TRAINER = os.path.join(HERE, "..", "tools", "train_pixel_dino.py")


def _load_trainer():
    spec = importlib.util.spec_from_file_location("train_pixel_dino_test", TRAINER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


trainer = _load_trainer()


def _have_torch():
    try:
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


NEEDS_MODEL = pytest.mark.skipif(
    not _have_torch() or not os.path.exists(features.weights_path()),
    reason="torch or the DINOv2 weights are not available here")


def test_display_size_keeps_the_longest_edge_at_1600():
    assert trainer.display_size(4032, 3024) == (1600, 1200)
    assert trainer.display_size(800, 600) == (800, 600)
    assert trainer.display_size(100, 4000) == (40, 1600)


def test_combined_rows_is_the_43_plus_16_bank_in_row_major_order():
    rng = np.random.default_rng(0)
    h, w = 5, 4
    feats = rng.normal(size=(h, w, pixel_features.N_FEATURES)).astype(np.float32)
    dino = rng.normal(size=(h, w, pd.N_COMPONENTS)).astype(np.float32)
    idx = np.array([0, 1, h * w - 1, 7])
    rows = trainer._combined_rows(feats, dino, idx)
    assert rows.shape == (4, pd.N_FEATURES) and rows.dtype == np.float32
    for k, i in enumerate(idx):
        y, x = divmod(int(i), w)
        assert np.array_equal(rows[k, :43], feats[y, x])
        assert np.array_equal(rows[k, 43:], dino[y, x])
    # the flat index's column is x = idx % w (the E-8 split-bug rule)
    assert np.array_equal(idx % w, [0, 1, w - 1, 3])


def _save_train_dir(directory, h, w, photo):
    """Two train strips with a gap: left (x 0-89) and right (x 240-329).

    The condition labels are the four quadrants of (blueness, luminance)
    inside the strips, so a colour/texture model can learn them (the
    plaster photo has coherent blue-paint patches and an ochre ground).
    """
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
        assert (cond == c).sum() > 200     # every class is representable
    split = np.full((h, w), 2, np.uint8)
    split[:, 0:90] = 1
    split[:, 240:330] = 1
    Image.fromarray(cond).save(os.path.join(directory, "condition.png"))
    Image.fromarray(split).save(os.path.join(directory, "split.png"))
    return cond, split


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
    # the pinned weights must sit inside the (hermetic) temp models dir
    models = str(tmp_path / "models")
    os.makedirs(models, exist_ok=True)
    shutil.copyfile(features.weights_path(),
                    os.path.join(models, features.WEIGHTS_NAME))
    monkeypatch.setenv("FLACA_MODELS_DIR", models)

    old_argv = sys.argv
    sys.argv = ["train_pixel_dino.py", "--image", photo_path,
                "--train", str(tmp_path / "train"),
                "--runs", str(tmp_path / "runs"),
                "--models", os.path.join(models, pd.DINO_VERSION)]
    try:
        trainer.main()
    finally:
        sys.argv = old_argv
    features.reset()

    # the saved model: the 59-feature bank, no position features
    with open(os.path.join(models, pd.DINO_VERSION, "spec.json")) as f:
        spec = json.load(f)
    assert spec["version"] == pd.DINO_VERSION
    assert spec["n_features"] == 59
    assert spec["feature_names"][:43] == list(pixel_features.FEATURE_NAMES)
    assert spec["feature_names"][43:] == [f"dino{i}" for i in range(16)]
    assert "x" not in spec["feature_names"] and "y" not in spec["feature_names"]
    assert spec["algorithm"] == "hgb" and spec["slic_size"] == 0
    assert spec["seed"] == 42 and spec["max_px_per_fit"] == 200000
    d = spec["dino"]
    assert d["tile"] == 518 and d["stride"] == 259 and d["patch"] == 14
    assert d["weights_sha256"] == features.WEIGHTS_SHA256
    assert d["train_tokens"] > 0
    assert len(d["explained_variance_ratio"]) == 16
    # train-only PCA: only the token centres inside left|right count -
    # recomputed from the same strips the trainer used, so the spec's
    # train_tokens must agree with the mask, not just be nonzero
    left, right = pm.train_strips(h, w, split)
    train = left | right
    n_train_centres = 0
    for ty in pd.tile_origins(h):
        for tx in pd.tile_origins(w):
            cy, cx = pd._token_centres(ty, tx, 37)
            n_train_centres += int(train[np.ix_(cy, cx)].sum())
    assert n_train_centres > 0
    assert d["train_tokens"] == n_train_centres

    # the guarded loader accepts exactly what the trainer wrote
    loaded = pd.dino_load()
    assert loaded is not None
    clf, spec2 = loaded
    assert spec2 == spec
    assert clf.n_features_in_ == 59

    # the run archive: both cross-strip folds, held-out-only IoU, timings
    with open(os.path.join(str(tmp_path / "runs"), "metrics.json")) as f:
        m = json.load(f)
    assert set(m["cross_strip"]) == {"left_to_right", "right_to_left"}
    for name in m["cross_strip"]:
        miou = m["cross_strip"][name]["per_class"]["mIoU"]
        assert miou > 0.3                          # the labels are learnable
        assert m["cross_strip"][name]["train_px"] <= 200000
    assert m["selection"]["cross_strip_mean_miou"] > 0.4
    for key in ("features_seconds", "dino_tiles_seconds", "dino_channels_seconds",
                "cross_strip_seconds", "refit_seconds", "predict_seconds",
                "total_seconds"):
        assert m["timing_seconds"][key] > 0
    assert m["n_tiles"] == 2                     # x: [0], y: [0, 42]
    assert os.path.exists(str(tmp_path / "runs" / "pred_condition.png"))
    pred = np.array(Image.open(str(tmp_path / "runs" / "pred_condition.png")))
    assert pred.shape == (h, w)
    total = sum(m["prediction_shares_pct"].values())
    assert 99.0 < total <= 100.0
