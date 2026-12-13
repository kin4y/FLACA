"""Tests for flaca.pixel_dino (item E-17): tiled frozen-DINOv2 channels.

The heavy tests need torch and the pinned DINOv2 weights in
FLACA_MODELS_DIR; the web-app test image has neither, so they skip
there. The pure helpers (the tiling rule, the blend weights, the
projection, the guarded loader) must work without torch and are tested
unconditionally.
"""
import json
import os
import tempfile

import joblib
import numpy as np
import pytest

import flaca.features as features
import flaca.pixel_dino as pd
import synth
from flaca import pixel_features, pixel_model as pm

TILE = pd.TILE


def _have_model():
    """torch AND timm AND a usable weights file: flaca.features.status
    covers all three (flaca.features imports timm to run the model, so
    torch alone is not enough - review E-17-1 F3)."""
    return bool(features.status()["available"])


NEEDS_MODEL = pytest.mark.skipif(
    not _have_model(),
    reason="torch, timm or the DINOv2 weights are not available here")

# a photo-like image that needs 2 x 2 tiles: x origins [0, 122],
# y origins [0, 42] (each axis edge-anchored to a 518 px tile)
PHOTO = None


def _photo():
    global PHOTO
    if PHOTO is None:
        PHOTO = synth.plaster_photo(w=640, h=560)
    return PHOTO


# --------------------------------------------------------------------------------------
# Tiling
# --------------------------------------------------------------------------------------

def test_tile_origins_edge_anchored():
    assert pd.tile_origins(1200) == [0, 259, 518, 682]
    assert pd.tile_origins(1600) == [0, 259, 518, 777, 1036, 1082]
    assert pd.tile_origins(518) == [0]
    assert pd.tile_origins(777) == [0, 259]        # the grid already reaches the edge
    assert pd.tile_origins(1036) == [0, 259, 518]
    with pytest.raises(ValueError):
        pd.tile_origins(517)
    with pytest.raises(ValueError):
        pd.tile_origins(1200, tile=0)


def test_tile_origins_cover_every_pixel():
    for length in (518, 519, 600, 700, 777, 1000, 1036, 1037, 1200, 1600, 2000, 259 * 7):
        o = pd.tile_origins(length)
        assert all(b > a for a, b in zip(o, o[1:])), o
        assert 0 <= o[0] and o[-1] == length - TILE
        assert all(0 <= s <= length - TILE for s in o)
        cov = np.zeros(length, bool)
        for s in o:
            cov[s:s + TILE] = True
        assert cov.all(), (length, o)
        # 50 % overlap: adjacent origins are at most one stride apart
        # (interior steps are exactly STRIDE; only the final edge-anchored
        # step is shorter) - a non-overlapping, tile-spaced tiling fails
        assert all(0 < b - a <= pd.STRIDE for a, b in zip(o, o[1:]))


def test_tile_weight_grid_is_positive_centred_and_symmetric():
    w = pd.tile_weight_grid()
    assert w.shape == (TILE, TILE) and w.dtype == np.float32
    assert (w > 0).all()                          # no covering tile is ever dropped
    assert w.max() == 1.0                          # the centre
    ys, xs = np.unravel_index(int(w.argmax()), w.shape)
    assert abs(ys - (TILE - 1) / 2.0) <= 1 and abs(xs - (TILE - 1) / 2.0) <= 1
    assert np.array_equal(w, w[::-1, ::-1])        # symmetric about the centre
    # non-increasing from the centre pixel to the right edge, strictly
    # decreasing once the two symmetric centre pixels are past
    row = w[(TILE - 1) // 2, (TILE - 1) // 2:]
    assert (np.diff(row) <= 0).all()
    assert (np.diff(row[1:]) < 0).all()
    # the corner (distance sqrt(2) * half tile) weighs about a third
    assert 0.2 < w[0, 0] < 0.4


# --------------------------------------------------------------------------------------
# The feature bank
# --------------------------------------------------------------------------------------

def test_feature_names_are_the_43_plus_16_dino_no_position():
    assert pd.N_FEATURES == 59
    assert pd.FEATURE_NAMES[:pixel_features.N_FEATURES] == pixel_features.FEATURE_NAMES
    assert pd.FEATURE_NAMES[pixel_features.N_FEATURES:] == tuple(
        f"dino{i}" for i in range(pd.N_COMPONENTS))
    assert "x" not in pd.FEATURE_NAMES and "y" not in pd.FEATURE_NAMES


def test_spec_block_pins_the_weights_and_the_tiling():
    block = pd.dino_spec_block(np.zeros(384), np.eye(384)[:16],
                               np.linspace(0.5, 0.01, 16), 1000)
    assert block["weights_sha256"] == features.WEIGHTS_SHA256
    assert block["weights_size"] == features.WEIGHTS_SIZE
    assert block["weights_name"] == features.WEIGHTS_NAME
    assert block["tile"] == 518 and block["stride"] == 259 and block["patch"] == 14
    assert block["n_components"] == 16
    assert len(block["pca_mean"]) == 384
    assert len(block["pca_components"]) == 16 and len(block["pca_components"][0]) == 384
    assert block["train_tokens"] == 1000


def test_project_tokens_is_exact():
    t = np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4)
    mean = np.full(4, 1.0)
    comp = np.eye(4)[:2]
    p = pd.project_tokens(t, mean, comp)
    want = (t.astype(np.float64) - mean) @ comp.T
    assert p.dtype == np.float32 and p.shape == (2, 3, 2)
    assert np.array_equal(p, want.astype(np.float32))


# --------------------------------------------------------------------------------------
# The guarded loader (no torch needed: a toy 59-feature classifier)
# --------------------------------------------------------------------------------------

def _toy_dino_spec(**overrides):
    spec = {
        "version": pd.DINO_VERSION,
        "features_version": pixel_features.FEATURES_VERSION,
        "algorithm": "logreg", "slic_size": 0,
        "n_features": pd.N_FEATURES,
        "feature_names": list(pd.FEATURE_NAMES),
        "classes": [1, 2],
        "dino": pd.dino_spec_block(np.zeros(384), np.eye(384)[:16],
                                   np.linspace(0.5, 0.01, 16), 1000),
    }
    spec.update(overrides)
    return spec


def _save_toy_dino(models_dir, spec=None):
    rng = np.random.default_rng(0)
    X = rng.normal(0, 1, size=(2000, pd.N_FEATURES)).astype(np.float32)
    y = (X[:, 0] > 0).astype(np.int32) + 1
    clf = pm.fit_model("logreg", X, y)
    d = os.path.join(models_dir, pd.DINO_VERSION)
    os.makedirs(d, exist_ok=True)
    joblib.dump(clf, os.path.join(d, "model.joblib"))
    with open(os.path.join(d, "spec.json"), "w") as f:
        json.dump(spec if spec is not None else _toy_dino_spec(), f)
    return clf


def test_dino_load_is_none_without_any_files(tmp_path, monkeypatch):
    monkeypatch.setenv("FLACA_MODELS_DIR", str(tmp_path))
    assert pd.dino_load() is None
    st = pd.status()
    assert st["available"] is False and st["reason"]


def test_dino_load_accepts_a_valid_toy_model(tmp_path, monkeypatch):
    monkeypatch.setenv("FLACA_MODELS_DIR", str(tmp_path))
    clf = _save_toy_dino(str(tmp_path))
    loaded = pd.dino_load()
    assert loaded is not None
    clf2, spec = loaded
    assert spec == _toy_dino_spec()
    assert clf2.n_features_in_ == pd.N_FEATURES
    st = pd.status()
    assert st["available"] is True and st["algorithm"] == "logreg"


@pytest.mark.parametrize("overrides", [
    {"version": "pixel-v1"},
    {"n_features": 43},
    {"feature_names": list(pd.FEATURE_NAMES[:-1])},
    {"classes": [5]},
    {"classes": "1,2,3,4"},
    {"classes": [1, 2.0]},
    {"algorithm": "xgb"},
    {"slic_size": 64},
    {},  # handled below per case
])
def test_dino_load_refuses_a_stale_spec(tmp_path, monkeypatch, overrides):
    monkeypatch.setenv("FLACA_MODELS_DIR", str(tmp_path))
    _save_toy_dino(str(tmp_path))
    d = os.path.join(str(tmp_path), pd.DINO_VERSION)
    spec = _toy_dino_spec(**overrides)
    if overrides == {}:
        del spec["dino"]
    with open(os.path.join(d, "spec.json"), "w") as f:
        json.dump(spec, f)
    assert pd.dino_load() is None
    assert pd.status()["available"] is False


def test_dino_load_refuses_a_bad_dino_block(tmp_path, monkeypatch):
    monkeypatch.setenv("FLACA_MODELS_DIR", str(tmp_path))
    _save_toy_dino(str(tmp_path))
    d = os.path.join(str(tmp_path), pd.DINO_VERSION)
    cases = [
        {"tile": 1036},
        {"stride": 518},
        {"patch": 28},
        {"n_components": 32},
        {"weights_sha256": "0" * 64},
        {"weights_size": 1},
        {"pca_mean": "nope"},
        {"pca_mean": [0.0] * 383},
        {"pca_components": np.eye(384)[:15].tolist()},
        {"pca_components": [[0.0] * 384 for _ in range(16)] + ["extra"]},
        {"explained_variance_ratio": [0.1] * 15},
        {"train_tokens": 0},
    ]
    for i, case in enumerate(cases):
        spec = _toy_dino_spec()
        spec["dino"].update(case)
        with open(os.path.join(d, "spec.json"), "w") as f:
            json.dump(spec, f)
        assert pd.dino_load() is None, (i, case)


def test_dino_load_refuses_non_object_and_corrupt_files(tmp_path, monkeypatch):
    monkeypatch.setenv("FLACA_MODELS_DIR", str(tmp_path))
    d = os.path.join(str(tmp_path), pd.DINO_VERSION)
    os.makedirs(d, exist_ok=True)
    for value in (None, [1, 2, 3], "a string", 42):
        with open(os.path.join(d, "spec.json"), "w") as f:
            json.dump(value, f)
        assert pd.dino_load() is None
    _save_toy_dino(str(tmp_path))
    assert pd.dino_load() is not None
    with open(os.path.join(d, "model.joblib"), "wb") as f:
        f.write(b"not a joblib archive")
    assert pd.dino_load() is None


def test_dino_load_refuses_a_model_trained_on_the_wrong_bank(tmp_path, monkeypatch):
    # a classifier fitted on 43 features with a 59-feature spec is stale
    monkeypatch.setenv("FLACA_MODELS_DIR", str(tmp_path))
    d = os.path.join(str(tmp_path), pd.DINO_VERSION)
    os.makedirs(d, exist_ok=True)
    rng = np.random.default_rng(1)
    X = rng.normal(0, 1, size=(2000, pixel_features.N_FEATURES)).astype(np.float32)
    y = (X[:, 0] > 0).astype(np.int32) + 1
    joblib.dump(pm.fit_model("logreg", X, y), os.path.join(d, "model.joblib"))
    with open(os.path.join(d, "spec.json"), "w") as f:
        json.dump(_toy_dino_spec(), f)
    assert pd.dino_load() is None


# --------------------------------------------------------------------------------------
# Degradation without the weights (no torch needed)
# --------------------------------------------------------------------------------------

def test_compute_channels_none_without_weights(tmp_path, monkeypatch):
    monkeypatch.setenv("FLACA_MODELS_DIR", str(tmp_path))  # an empty models dir
    features.reset()
    rgb = np.zeros((600, 600, 3), np.uint8)
    assert pd.tile_tokens(rgb) is None
    out = pd.compute_dino_channels(rgb, np.zeros(384), np.eye(384)[:16],
                                   str(tmp_path / "x.mmap"))
    assert out is None
    assert not os.path.exists(str(tmp_path / "x.mmap"))
    features.reset()


def test_compute_channels_rejects_a_small_photo(tmp_path, monkeypatch):
    monkeypatch.setenv("FLACA_MODELS_DIR", str(tmp_path))
    features.reset()
    with pytest.raises(ValueError):
        pd.compute_dino_channels(np.zeros((100, 100, 3), np.uint8),
                                 np.zeros(384), np.eye(384)[:16],
                                 str(tmp_path / "x.mmap"))
    with pytest.raises(ValueError):
        pd.tile_tokens(np.zeros((100, 100, 3), np.uint8))
    with pytest.raises(ValueError):
        pd.tile_tokens(np.zeros((100, 100, 3), np.float32))
    features.reset()


# --------------------------------------------------------------------------------------
# The tiled pipeline (torch + weights)
# --------------------------------------------------------------------------------------

@NEEDS_MODEL
def test_tile_tokens_cover_the_photo_with_2x2_tiles():
    rgb = _photo()
    features.reset()
    tok = pd.tile_tokens(rgb)
    features.reset()
    assert tok is not None
    assert set(tok) == {(0, 0), (42, 0), (0, 122), (42, 122)}
    for t in tok.values():
        assert t.shape == (37, 37, 384) and t.dtype == np.float32
        assert np.isfinite(t).all()


def _token_centres(ty, tx, n):
    off = 7 + 14 * np.arange(n)
    return ty + off, tx + off


@NEEDS_MODEL
def test_train_tokens_take_only_tokens_centred_in_train():
    rgb = _photo()
    h, w = rgb.shape[:2]
    features.reset()
    tok = pd.tile_tokens(rgb)
    features.reset()
    train = np.zeros((h, w), bool)
    train[:, :w // 3] = True
    tt = pd.train_tokens(tok, train)
    n = 0
    for (ty, tx), t in tok.items():
        cy, cx = _token_centres(ty, tx, t.shape[0])
        n += int(train[np.ix_(cy, cx)].sum())
    assert n > 0 and tt.shape == (n, 384) and tt.dtype == np.float32
    # a token is kept when its centre (not just any of its 14x14 px) is in train:
    # one pixel column of "train" keeps exactly the tokens whose centre sits on it
    edge = np.zeros((h, w), bool)
    edge[:, w // 3] = True
    n2 = 0
    for (ty, tx), t in tok.items():
        cy, cx = _token_centres(ty, tx, t.shape[0])
        n2 += int(edge[np.ix_(cy, cx)].sum())
    tt2 = pd.train_tokens(tok, edge)
    assert tt2.shape == (n2, 384)
    with pytest.raises(ValueError):
        pd.train_tokens(tok, np.zeros((h, w), bool))


@NEEDS_MODEL
def test_pca_is_fitted_on_train_tokens_only_and_deterministic():
    # two flat colours with sensor noise: left half reddish, right blue
    rng = np.random.default_rng(7)
    rgb = np.empty((560, 640, 3), np.float32)
    rgb[:, :320] = (190, 70, 60) + 6 * rng.normal(size=(560, 320, 3))
    rgb[:, 320:] = (60, 70, 190) + 6 * rng.normal(size=(560, 320, 3))
    rgb = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
    h, w = rgb.shape[:2]
    train = np.zeros((h, w), bool)
    train[:, :320] = True
    features.reset()
    tok = pd.tile_tokens(rgb)
    features.reset()
    tt = pd.train_tokens(tok, train)
    mean, comp, evr = pd.fit_pca(tt)
    assert mean.shape == (384,) and comp.shape == (16, 384) and evr.shape == (16,)
    assert np.isfinite(mean).all() and np.isfinite(comp).all()
    # the PCA mean is the TRAIN tokens' mean - the holdout half must not pull it
    frame = np.concatenate(list(tok.values()))
    assert np.allclose(mean, tt.astype(np.float64).mean(axis=0), atol=1e-5)
    d_frame = float(np.linalg.norm(mean - frame.mean(axis=0)))
    assert d_frame > 0.5
    assert float(np.linalg.norm(mean - tt.astype(np.float64).mean(axis=0))) < d_frame / 10
    # deterministic: the same tokens give the same components
    mean2, comp2, evr2 = pd.fit_pca(tt)
    assert np.array_equal(mean, mean2) and np.array_equal(comp, comp2)
    assert np.array_equal(evr, evr2)


@NEEDS_MODEL
def test_streaming_matches_the_naive_pixel_blend():
    rgb = _photo()
    h, w = rgb.shape[:2]
    features.reset()
    tok = pd.tile_tokens(rgb)
    features.reset()
    # a hand-checkable projection: the first 16 coordinates (mean 0,
    # components = identity rows)
    mean = np.zeros(384)
    comp = np.eye(384)[:16]
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "dino.mmap")
        assert pd.compute_dino_channels(rgb, mean, comp, path) == path
        out = np.array(pd.read_dino(path, (h, w)))
        assert out.shape == (h, w, 16) and out.dtype == np.float32
        assert np.isfinite(out).all()
        wgrid = pd.tile_weight_grid()
        # probes: one-tile corners, mid-edge (two tiles) and centre (four)
        probes = [(0, 0), (1, 1), (300, 639), (559, 639), (280, 320),
                  (258, 258), (42, 122), (41, 121), (517, 517)]
        for (py, px) in probes:
            num = np.zeros(16, np.float64)
            den = 0.0
            for (ty, tx), t in tok.items():
                if not (ty <= py < ty + TILE and tx <= px < tx + TILE):
                    continue
                wv = wgrid[py - ty, px - tx]
                tokv = t[(py - ty) // 14, (px - tx) // 14]
                proj = pd.project_tokens(tokv[None, :], mean, comp)[0]
                num += wv * proj.astype(np.float64)
                den += wv
            assert den > 0.0
            ref = (num / den).astype(np.float32)
            assert np.allclose(out[py, px], ref, rtol=1e-5, atol=1e-4), (py, px)
        # the block y<42, x<122 is covered by tile (0, 0) alone: there the
        # "blend" is exactly that tile's projection
        tilepx = np.repeat(np.repeat(pd.project_tokens(tok[(0, 0)], mean, comp),
                                     14, axis=0), 14, axis=1)
        assert np.allclose(out[:42, :122], tilepx[:42, :122],
                           rtol=1e-6, atol=1e-6)


@NEEDS_MODEL
def test_dino_channels_are_deterministic():
    rgb = _photo()
    h, w = rgb.shape[:2]
    mean = np.zeros(384)
    comp = np.eye(384)[:16]
    with tempfile.TemporaryDirectory() as td:
        a = os.path.join(td, "a.mmap")
        b = os.path.join(td, "b.mmap")
        pd.compute_dino_channels(rgb, mean, comp, a)
        pd.compute_dino_channels(rgb, mean, comp, b)
        assert np.array_equal(np.array(pd.read_dino(a, (h, w))),
                              np.array(pd.read_dino(b, (h, w))))
