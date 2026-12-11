"""Tests for flaca.features (optional DINOv2 patch features).

The web-app test image has no torch and no model file: the heavy tests skip
there, and the module must still import and degrade to None with a reason.
"""
import os

import numpy as np
import pytest

import flaca.features as features
import synth


def _have_torch():
    try:
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


NEEDS_MODEL = pytest.mark.skipif(
    not _have_torch() or not os.path.exists(features.weights_path()),
    reason="torch or the DINOv2 weights are not available here")

# A small photo-like image; patch_features rescales it to the model's square input
SMALL = synth.noise_stains()  # (240, 320, 3) uint8


def test_degrades_cleanly_without_weights(tmp_path, monkeypatch):
    monkeypatch.setenv("FLACA_MODELS_DIR", str(tmp_path))  # an empty models dir
    features.reset()
    assert features.patch_features(SMALL) is None
    st = features.status()
    assert st["available"] is False and st["reason"]
    if _have_torch():
        assert "model file" in st["reason"]
    features.reset()


def test_bad_input_is_rejected():
    with pytest.raises(ValueError):
        features.patch_features(np.zeros((10, 10), np.uint8))  # no channel dimension
    with pytest.raises(ValueError):
        features.patch_features(np.zeros((10, 10, 3), np.float32))  # not uint8
    with pytest.raises(ValueError):
        features.patch_features(SMALL, size=100)  # not a supported size


@NEEDS_MODEL
def test_shape_and_normalized():
    f = features.patch_features(SMALL)
    assert f is not None and f.shape == (37, 37, features.FEATURE_DIM)
    assert f.dtype == np.float32 and np.isfinite(f).all()
    # timm's norm=True is the final LayerNorm: token norms are not 1, but they
    # must all sit in one sane band (no dead or blown-up patches)
    norms = np.linalg.norm(f.reshape(-1, features.FEATURE_DIM), axis=1)
    assert norms.min() > 1 and norms.max() < 5 * norms.min()


@NEEDS_MODEL
def test_small_input_size():
    f = features.patch_features(SMALL, size=224)
    assert f is not None and f.shape == (16, 16, features.FEATURE_DIM)


@NEEDS_MODEL
def test_deterministic_and_cached():
    f1 = features.patch_features(SMALL)
    f2 = features.patch_features(SMALL)  # a cache hit
    assert np.array_equal(f1, f2)
    assert features.cache_info() >= 1
    features.cache_clear()
    assert features.cache_info() == 0
    f3 = features.patch_features(SMALL)  # recomputed, same values
    assert np.array_equal(f1, f3)


@NEEDS_MODEL
def test_returned_grid_is_a_copy():
    """Mutating the result must not corrupt the cache (E-1 review, F2)."""
    f1 = features.patch_features(SMALL)
    f1[:] = 0.0
    f2 = features.patch_features(SMALL)  # served from the cache
    assert not np.all(f2 == 0)
    features.cache_clear()
