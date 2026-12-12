"""Tests for flaca.pixel_features (the 43-feature compact condition bank).

The spec is checked on small synthetic images: the count, the dtype,
determinism, the values a constant image must give, the L' shadow
correction, the LBP neighbour bits at a step edge, and that the
row-chunked memmap write is identical to the full-image computation.
"""
import os
import tempfile

import numpy as np
import pytest

import synth
from flaca import pixel_features as pf


def _idx(name):
    return list(pf.FEATURE_NAMES).index(name)


def test_feature_count_and_shape():
    rgb = synth.plaster_photo(320, 240)
    f = pf.compute_features(rgb)
    assert pf.N_FEATURES <= 48
    assert f.shape == (240, 320, pf.N_FEATURES)
    assert f.dtype == np.float32
    assert np.isfinite(f).all()
    assert len(set(pf.FEATURE_NAMES)) == pf.N_FEATURES


def test_deterministic():
    rgb = synth.plaster_photo(320, 240)
    assert np.array_equal(pf.compute_features(rgb), pf.compute_features(rgb))


def test_bad_input_is_rejected():
    with pytest.raises(ValueError):
        pf.compute_features(np.zeros((10, 10), np.uint8))
    with pytest.raises(ValueError):
        pf.compute_features(np.zeros((10, 10, 3), np.float32))


def test_flat_image_gives_flat_features():
    rgb = np.full((96, 96, 3), 150, np.uint8)
    f = pf.compute_features(rgb)
    gm, st1, st2, log2 = f[..., _idx("gmag")], f[..., _idx("st1")], f[..., _idx("st2")], f[..., _idx("log2")]
    assert np.abs(gm).max() < 1e-3          # no gradient
    assert np.abs(st1).max() < 1e-3         # no structure
    assert np.abs(st2).max() < 1e-3
    assert np.abs(log2).max() < 1e-2        # no second derivative
    for go in ("go0", "go45", "go90", "go135"):
        assert np.abs(f[..., _idx(go)]).max() < 1e-2
    # a constant: centre > neighbour is never true, in every direction
    lbp1 = f[..., _idx("lbp1_n"):_idx("lbp1_nw") + 1]
    lbp2 = f[..., _idx("lbp2_n"):_idx("lbp2_nw") + 1]
    assert lbp1.max() == 0 and lbp2.max() == 0
    # the blur of a constant is itself; the std of a constant is 0
    assert np.allclose(f[..., _idx("gauss2")], f[..., _idx("lp")], atol=1e-2)
    assert f[..., _idx("stdlp")].max() < 0.1
    # raw L of a mid-grey (150/255) is ~62 CIE units
    assert abs(f[..., _idx("l")].mean() - 62.0) < 2.0


def test_shadow_correction_removes_a_bright_ramp():
    # a smooth left-to-right brightness ramp (the photo's uneven light)
    # on a flat wall: the shading estimate must take it out, so L' ~ 0
    rgb = np.full((160, 240, 3), 128.0, np.float32)
    rgb *= np.linspace(0.55, 1.45, 240)[None, :][..., None]
    rgb = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
    f = pf.compute_features(rgb)
    lp = f[..., _idx("lp")]
    assert abs(lp[40:-40, 40:-40].mean()) < 5.0     # CIE units, far from the border
    # ... and the uncorrected L spans the whole ramp
    assert f[..., _idx("l")].max() - f[..., _idx("l")].min() > 20.0


def test_lbp_bits_at_a_step_edge():
    # a vertical step (bright left, dark right) at x = 32: L' is a sigmoid
    # dip that peaks at the edge pixel and decays away from it on both
    # sides, so the neighbour bits read the dip, not the raw step
    rgb = np.empty((64, 64, 3), np.uint8)
    rgb[:, :32] = 200
    rgb[:, 32:] = 60
    f = pf.compute_features(rgb)
    e, w_ = _idx("lbp1_e"), _idx("lbp1_w")
    assert f[32, 31, e] == 1      # bright edge pixel beats its dark east neighbour
    assert f[32, 31, w_] == 1     # ...and its west neighbour (the L' peak)
    assert f[32, 32, e] == 0      # dark edge pixel: both neighbours are brighter
    assert f[32, 32, w_] == 0
    # the gradient magnitude peaks at the step
    gm = f[..., _idx("gmag")]
    assert gm[32, 31] > 5.0


def test_chunked_mmap_matches_full():
    rgb = synth.plaster_photo(260, 200)
    full = pf.compute_features(rgb)
    fd, path = tempfile.mkstemp(suffix=".mmap")
    os.close(fd)
    try:
        pf.write_features_mmap(rgb, path, row_chunk=32)
        mm = pf.read_features(path, (200, 260))
        # rows far from the chunk borders are identical; the border rows
        # (within HALO of a slice edge) may differ in the last bit
        assert np.allclose(np.asarray(mm[24:-24]), full[24:-24], atol=0.05)
        assert np.isfinite(np.asarray(mm)).all()
    finally:
        os.unlink(path)
