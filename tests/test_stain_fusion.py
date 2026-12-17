"""Tests for flaca.condition_fusion.stain_fuse (item E-26).

No torch needed: stain_fuse is a pure row-wise operation on
four-class probability grids. It must replace ONLY the stain/deposit
channel, renormalize every row, and keep the DINO grid's relative
probabilities for classes 1/2/4 exactly.
"""
import numpy as np
import pytest

import flaca.condition_fusion as cf


def test_stain_channel_index_is_the_class_3_column():
    # the contract's stain/deposit class is 3; its column in the
    # (1, 2, 3, 4) probability order is index 2
    assert cf.STAIN_CLASS == 3
    assert cf.STAIN_CHANNEL == cf.META_CLASSES.index(3) == 2


def test_stain_fuse_exact_synthetic_rows():
    # exact hand-computable rows: DINO keeps (0.5, 0.3, -, 0.1) and the
    # fused stain is 0.8, so row 0 renormalizes to 1.7 total and row 1
    # (fused stain 0.1 == DINO stain 0.1, sum already 1) is unchanged
    p_dino = np.array([[[0.5, 0.3, 0.1, 0.1],
                        [0.1, 0.2, 0.1, 0.6]]], np.float32)
    p_fused = np.array([[[0.05, 0.10, 0.80, 0.05],
                         [0.30, 0.50, 0.10, 0.10]]], np.float32)
    out = cf.stain_fuse(p_dino, p_fused)
    assert out.shape == (1, 2, 4)
    assert out.dtype == np.float32
    # the stain channel is exactly the fused one, before and after the
    # renormalization divides by the row sum (0.5+0.3+0.8+0.1 = 1.7)
    assert out[0, 0, cf.STAIN_CHANNEL] == pytest.approx(0.8 / 1.7, abs=1e-6)
    assert out[0, 1, cf.STAIN_CHANNEL] == pytest.approx(0.1, abs=1e-6)
    # every row sums to 1
    assert np.allclose(out.sum(axis=-1), 1.0, atol=1e-6)
    # the kept DINO entries are divided by the SAME row sum
    assert out[0, 0, 0] == pytest.approx(0.5 / 1.7, abs=1e-6)
    assert out[0, 0, 1] == pytest.approx(0.3 / 1.7, abs=1e-6)
    assert out[0, 0, 3] == pytest.approx(0.1 / 1.7, abs=1e-6)
    # row 1: fused stain equals DINO's own (0.1) and the DINO row
    # already sums to 1, so renormalization divides by ~1 - the row is
    # DINO's row
    assert np.allclose(out[0, 1], p_dino[0, 1], atol=1e-6)


def test_stain_fuse_keeps_non_stain_ratios_unchanged():
    # the item's contract: DINO's RELATIVE probabilities for classes
    # 1/2/4 survive the replacement. On a random grid the pairwise
    # ratios of the three kept channels must equal the DINO ratios
    # (the stain channel takes the fused value instead)
    rng = np.random.default_rng(0)
    p_dino = rng.random((5, 7, 4)).astype(np.float32)
    p_dino /= p_dino.sum(axis=-1, keepdims=True)
    p_fused = rng.random((5, 7, 4)).astype(np.float32)
    p_fused /= p_fused.sum(axis=-1, keepdims=True)
    out = cf.stain_fuse(p_dino, p_fused)
    kept = [i for i in range(4) if i != cf.STAIN_CHANNEL]
    for i, j in ((0, 1), (0, 3), (1, 3)):
        assert i in kept and j in kept
        ratio_in = p_dino[..., i] / p_dino[..., j]
        ratio_out = out[..., i] / out[..., j]
        assert np.allclose(ratio_out, ratio_in, rtol=1e-5, atol=1e-7)
    # and the stain channel is exactly the fused one (post-normalization)
    totals = (p_dino.sum(axis=-1) - p_dino[..., cf.STAIN_CHANNEL]
              + p_fused[..., cf.STAIN_CHANNEL])
    assert np.allclose(out[..., cf.STAIN_CHANNEL],
                       p_fused[..., cf.STAIN_CHANNEL] / totals,
                       rtol=1e-5, atol=1e-6)
    assert np.allclose(out.sum(axis=-1), 1.0, atol=1e-5)


def test_stain_fuse_is_identical_when_the_stain_channels_agree():
    # if the fused grid's stain channel equals DINO's own, the result
    # is DINO's grid: the rows sum to exactly 1.0 (powers of two), so
    # the renormalization divides by exactly 1 and is a no-op
    p_dino = np.array([[[0.5, 0.25, 0.125, 0.125],
                        [0.25, 0.25, 0.25, 0.25]]], np.float32)
    p_fused = np.array([[[0.6, 0.2, 0.125, 0.15],
                         [0.1, 0.65, 0.25, 0.0]]], np.float32)
    out = cf.stain_fuse(p_dino, p_fused)
    assert np.array_equal(out, p_dino)


def test_stain_fuse_all_zero_row_stays_zero():
    # a padded / masked row (no probability mass) must stay zero, not
    # become NaN or 1/4
    p_dino = np.zeros((1, 2, 4), np.float32)
    p_fused = np.zeros((1, 2, 4), np.float32)
    p_fused[0, 1, cf.STAIN_CHANNEL] = 0.9
    out = cf.stain_fuse(p_dino, p_fused)
    assert np.array_equal(out[0, 0], np.zeros(4, np.float32))
    assert np.isfinite(out).all()
    # the other row takes the fused stain and normalizes to 1
    # (0.3 + 0.3 + 0.9 + 0.1 = 1.6 after the replacement)
    p_dino[0, 1] = [0.3, 0.3, 0.3, 0.1]
    out = cf.stain_fuse(p_dino, p_fused)
    assert out[0, 1, cf.STAIN_CHANNEL] == pytest.approx(0.9 / 1.6, abs=1e-6)
    assert np.allclose(out[0, 1].sum(), 1.0, atol=1e-6)


def test_stain_fuse_rejects_bad_shapes():
    a = np.zeros((3, 4, 4), np.float32)
    with pytest.raises(ValueError):
        cf.stain_fuse(a, np.zeros((3, 5, 4), np.float32))   # width
    with pytest.raises(ValueError):
        cf.stain_fuse(a, np.zeros((4, 4, 4), np.float32))   # height
    with pytest.raises(ValueError):
        cf.stain_fuse(np.zeros((3, 4, 3), np.float32), a)   # channels
    with pytest.raises(ValueError):
        cf.stain_fuse(np.zeros((3, 4), np.float32), a)      # not a grid


def test_stain_fuse_does_not_mutate_its_inputs():
    p_dino = np.array([[[0.5, 0.3, 0.1, 0.1]]], np.float32)
    p_fused = np.array([[[0.05, 0.10, 0.80, 0.05]]], np.float32)
    d0, f0 = p_dino.copy(), p_fused.copy()
    cf.stain_fuse(p_dino, p_fused)
    assert np.array_equal(p_dino, d0)
    assert np.array_equal(p_fused, f0)
