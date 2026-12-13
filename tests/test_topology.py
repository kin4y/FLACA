"""Tests for flaca.topology (signed-distance persistence cleanup, item E-13).

Everything is checked on small synthetic masks with hand-computed
lifetimes, so the test image (no GUDHI, no network) exercises the tested
NumPy/SciPy path exactly as the report runs it. The GUDHI cross-check
test skips when the optional library is absent.
"""
import numpy as np
import pytest
from scipy.ndimage import binary_erosion

from flaca import topology
from flaca.topology import (TAU_COLOUR, TAU_CONDITION, choose_scale, clean_layer,
                            component_lifetimes, crosscheck_gudhi, gudhi_available,
                            hole_lifetimes, layer_scales, per_class_components,
                            prune_mask, sdf)

CROSS = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], bool)


def disk(mask, cy, cx, r):
    yy, xx = np.mgrid[0:mask.shape[0], 0:mask.shape[1]]
    mask |= (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r


def erode_until_empty(mask):
    """The number of 4-connected erosions that remove the mask - the
    brute-force oracle for the inradius: a component vanishes exactly
    when its maximum L2 distance to the complement is passed."""
    m = mask.copy()
    k = 0
    while m.any():
        m = binary_erosion(m, structure=CROSS)
        k += 1
    return k


def test_sdf_known_values():
    mask = np.zeros((9, 9), bool)
    disk(mask, 4, 4, 2)                    # the 13-pixel disk, radius 2
    s = sdf(mask)
    assert s[4, 4] == pytest.approx(np.sqrt(5.0))   # nearest outside (3,6)
    assert s[4, 2] == 1.0                   # edge pixel
    assert s[4, 7] == -1.0                  # outside, adjacent
    assert s[0, 0] == pytest.approx(-3.0 * np.sqrt(2.0))   # nearest paint pixel (3,3)
    assert (s[mask] > 0).all() and (s[~mask] < 0).all()


def test_component_lifetimes_hand_computed():
    mask = np.zeros((20, 30), bool)
    mask[2:7, 2:7] = True                   # 5x5 block: inradius 3.0
    mask[12:15, 20:23] = True               # 3x3 block: inradius 2.0
    labels, life = component_lifetimes(mask)
    assert len(life) == 2
    assert np.allclose(sorted(life), [2.0, 3.0])
    assert labels[4, 4] == labels[3, 3]     # one component per block
    assert labels[13, 21] != labels[4, 4]


def test_component_lifetime_matches_erosion_oracle():
    mask = np.zeros((24, 24), bool)
    disk(mask, 12, 12, 6)
    mask[2:5, 2:5] = True                   # 3x3 speckle in the corner
    labels, life = component_lifetimes(mask)
    assert len(life) == 2
    for i in range(1, int(labels.max()) + 1):
        k = erode_until_empty(labels == i)
        comp = life[i - 1]
        assert k - 1 < comp <= k + 1e-9     # inradius = erosion depth


def test_component_touching_the_border_is_limited_by_the_border():
    mask = np.zeros((10, 20), bool)
    mask[:, :8] = True                      # a slab touching the left edge
    labels, life = component_lifetimes(mask)
    assert len(life) == 1
    assert life[0] == 4.0                   # limited by the image border


def test_hole_lifetimes():
    mask = np.zeros((24, 24), bool)
    disk(mask, 12, 12, 8)
    mask[12, 12] = False                    # a 1 px hole: lifetime 1.0
    mask[15:18, 15:18] = False              # a 3x3 hole in the disk: 2.0
    hl, life = hole_lifetimes(mask)
    assert len(life) == 2
    assert hl[12, 12] != 0 and hl[16, 16] != 0 and hl[12, 12] != hl[16, 16]
    assert np.allclose(sorted(life), [1.0, 2.0])
    # the outside background (border-touching) is never a hole
    assert hl[0, 0] == 0 and hl[23, 23] == 0


def test_prune_mask_exact():
    mask = np.zeros((48, 60), bool)
    disk(mask, 24, 24, 10)                  # the real feature (a ring, inradius 3.0)
    disk(mask, 40, 52, 1)                   # a speckle (inradius ~1.4)
    small_hole = np.zeros((48, 60), bool)
    small_hole[23:26, 30:33] = True         # 3x3 hole in the ring -> 2.0
    big_hole = np.zeros((48, 60), bool)
    big_hole[20:29, 20:29] = True            # 9x9 hole in the disk -> 5.0
    mask &= ~(small_hole | big_hole)
    out = prune_mask(mask, tau=3.0)
    expected = mask.copy()
    expected[39:42, 51:54] = False           # the speckle is gone
    expected[small_hole] = True              # the small hole is filled
    # the big hole (inradius 4) survives
    assert (out == expected).all()
    # and the disk itself is untouched apart from the filled hole
    assert out[24, 16] and not out[40, 52]


def test_prune_keeps_a_feature_with_a_thin_scratch():
    mask = np.zeros((30, 40), bool)
    disk(mask, 15, 12, 6)
    mask[15, 18:30] = True                  # a 1px scratch bridging out
    out = prune_mask(mask, tau=3.0)
    # one 8-connected component with the disk's inradius: kept whole
    assert (out == mask).all()


def test_prune_never_fills_the_outside_background():
    mask = np.zeros((20, 20), bool)
    disk(mask, 10, 10, 6)
    out = prune_mask(mask, tau=0.5)
    assert (out == mask).all()              # nothing below 0.5, border bg safe


def test_prune_empty_and_full():
    assert not prune_mask(np.zeros((5, 5), bool), 3.0).any()
    full = np.ones((5, 5), bool)
    assert prune_mask(full, 3.0).all()


def test_clean_layer_reassigns_and_zeros():
    proba = np.zeros((16, 16, 2))
    proba[..., 1] = 0.8                     # background -> class 2
    proba[..., 0] = 0.2
    disk_mask = np.zeros((16, 16), bool)
    disk(disk_mask, 8, 8, 5)
    proba[disk_mask, 0] = 0.7               # the disk -> class 1
    proba[disk_mask, 1] = 0.3
    speckle = np.zeros((16, 16), bool)
    speckle[13:16, 1:4] = True              # a 3x3 speckle of class 1
    proba[speckle, 0] = 0.8
    proba[speckle, 1] = 0.2
    out = clean_layer(proba, (1, 2), tau=3.0)
    expected = np.full((16, 16), 2, np.int32)
    expected[disk_mask] = 1
    expected[speckle] = 0                   # pruned: no class remains
    assert (out == expected).all()


def test_clean_layer_fills_a_short_hole_with_the_best_remaining_class():
    proba = np.zeros((16, 16, 2))
    proba[..., 0] = 0.9                     # class 1 everywhere
    proba[..., 1] = 0.1
    dot = np.zeros((16, 16), bool)
    dot[7:10, 7:10] = True                  # a 3x3 class-2 dot in the class-1 sea
    proba[dot, 1] = 0.85
    proba[dot, 0] = 0.15
    out = clean_layer(proba, (1, 2), tau=3.0)
    # the class-2 dot is a short-lived component of its own mask -> dropped;
    # the class-1 mask's short hole is filled -> the dot pixels stay class 1
    assert (out == 1).all()


def test_clean_layer_keeps_zero_off_valid():
    proba = np.zeros((8, 8, 2))
    proba[..., 0] = 0.6
    proba[..., 1] = 0.4
    valid = np.zeros((8, 8), bool)
    valid[:6, :] = True                     # the intact strip (inradius 3.0)
    out = clean_layer(proba, (1, 2), tau=3.0, valid=valid)
    assert (out[:6, :] == 1).all()
    assert not out[6:, :].any()             # colour 0 off the intact paint


def test_clean_layer_argmax_fallback_keeps_the_model_prediction():
    # a class-1 disk (r3, inradius 3) holding a 3x3 class-3 block
    # (inradius 2): at tau 3 the disk's remaining ring (inradius 1.0)
    # AND the block are both pruned, while the class-2 background
    # (inradius 5.0) survives, so no cleaned class survives at any
    # disk pixel. unknown="argmax" must keep the model's own prediction
    # there (the E-10 contract: every intact pixel carries a palette
    # id); the default writes 0 (the condition layer's semantics)
    proba = np.zeros((20, 20, 3))
    proba[..., 1] = 0.6                      # background -> class 2
    proba[..., 0] = 0.2
    proba[..., 2] = 0.2
    disk_mask = np.zeros((20, 20), bool)
    disk(disk_mask, 10, 10, 3)
    proba[disk_mask, 0] = 0.8
    proba[disk_mask, 1] = 0.1
    proba[disk_mask, 2] = 0.1
    block = np.zeros((20, 20), bool)
    block[9:12, 9:12] = True                 # a 3x3 class-3 block in the disk
    proba[block, 2] = 0.8
    proba[block, 0] = 0.1
    raw = np.array([1, 2, 3])[np.argmax(proba, axis=-1)]
    out = clean_layer(proba, (1, 2, 3), tau=3.0, unknown="argmax")
    assert (out == raw).all()                 # exactly the model's own labels
    assert (out > 0).all()                    # no not-paint on model paint
    out0 = clean_layer(proba, (1, 2, 3), tau=3.0)
    assert (out0[disk_mask] == 0).all()       # default: the pruned pixels are 0
    assert (out0[~disk_mask] == 2).all()


def test_clean_layer_unknown_must_be_zero_or_argmax():
    with pytest.raises(ValueError):
        clean_layer(np.zeros((4, 4, 2)), (1, 2), 1.0, unknown="paint")


def test_per_class_components_counts_each_class():
    g = np.zeros((8, 8), np.int32)
    g[:, :4] = 1                              # one union component...
    g[:, 4:] = 2                              # ...two per-class pieces
    assert per_class_components(g) == 2
    g2 = np.zeros((8, 12), np.int32)
    g2[1:3, 1:3] = 3
    g2[5:7, 8:10] = 3                          # class 3: two 2x2 blocks
    g2[1:3, 6:8] = 5                           # class 5: one 2x2 block
    assert per_class_components(g2) == 3
    assert per_class_components(np.zeros((4, 4), np.int32)) == 0


def test_clean_layer_class_order_mismatch_raises():
    with pytest.raises(ValueError):
        clean_layer(np.zeros((4, 4, 2)), (1, 2, 3), 1.0)


def test_frozen_scales_are_the_train_derived_values():
    # item E-13 freezes the train-derived scales: chosen from the
    # train-strip draft masks' lifetime distributions (no qualifying
    # internal gap on either layer, so the 2.0 floor) and frozen before
    # the holdout was ever scored. The report must only ever read them.
    assert TAU_CONDITION == 2.0
    assert TAU_COLOUR == 2.0


def test_choose_scale_picks_the_gap():
    x = np.concatenate([np.full(60, 1.5), np.full(60, 11.0)])
    tau = choose_scale(x)
    assert 1.5 < tau < 11.0
    # an unbroken distribution falls back to the percentile floor
    y = np.linspace(1.0, 12.0, 200)
    tau2 = choose_scale(y)
    assert abs(tau2 - max(2.0, np.percentile(y, 10))) < 1e-9
    # a too-small distribution uses the floor
    assert choose_scale(np.array([0.5, 1.0, 1.5])) == 2.0
    assert choose_scale(np.zeros(0)) == 2.0


def test_layer_scales_one_value_per_layer():
    a = np.zeros((24, 24), bool)
    disk(a, 12, 12, 8)
    b = np.zeros((24, 24), bool)
    b[2:5, 2:5] = True
    tau = layer_scales([a, b])
    assert isinstance(tau, float) and tau >= 2.0


def test_lifetimes_deterministic():
    rng = np.random.default_rng(11)
    mask = rng.random((32, 32)) < 0.4
    l1 = component_lifetimes(mask)
    l2 = component_lifetimes(mask)
    assert (l1[0] == l2[0]).all()
    assert np.allclose(l1[1], l2[1])


@pytest.mark.skipif(not gudhi_available(), reason="gudhi not installed")
def test_gudhi_crosscheck_agrees_with_inradii():
    mask = np.zeros((40, 50), bool)
    yy, xx = np.mgrid[0:40, 0:50]
    mask |= ((yy - 20) ** 2 + (xx - 25) ** 2 <= 144) & ~((yy - 20) ** 2 + (xx - 25) ** 2 <= 25)
    mask |= (yy - 33) ** 2 + (xx - 8) ** 2 <= 4
    assert crosscheck_gudhi(mask) == 0.0
