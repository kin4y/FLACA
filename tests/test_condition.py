"""Tests for flaca.condition (paint loss per band).

The core specification is checked on the no-DINOv2 fallback (deterministic,
no torch needed, so it runs in the web-app test image too): a synthetic red
band on cream plaster under a 15 % vertical shadow gradient, with two
rectangular loss windows flaked down to plaster. The intact/loss split must
land within 5 percentage points of the ground truth, the four classes must
cover the band region, and the loss pixels must be measurably different
from the intact ones (lower chroma, rougher texture).

The DINOv2 path (validity, determinism) skips where torch or the weights
are missing, like the flaca.scene tests.
"""
import os
import tempfile

import cv2
import numpy as np
import pytest

import flaca.features as features
import flaca.scene as scene
from flaca import condition
from flaca.condition import (BG, DARK, INTACT, LOSS, WHITE, _assign, _mark_stucco_lost,
                             _open_masks, _smooth, local_texture)


def _have_torch():
    try:
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


NEEDS_MODEL = pytest.mark.skipif(
    not _have_torch() or not os.path.exists(features.weights_path()),
    reason="torch or the DINOv2 weights are not available here")

SIZE = 518
RED_Y0, RED_Y1 = 60, 160
BAND_X0, BAND_X1 = 60, 458
# rectangular loss windows (y0, y1, x0, x1) flaked down to plaster
WINDOWS = ((80, 110, 120, 200), (105, 145, 280, 400))
# the band zone the code measures: the band's rows times its horizontal
# extent (the family span minus/plus 2 px), i.e. cols 58:461
ZONE_COLS = (58, 461)
ZONE_N = (RED_Y1 - RED_Y0) * (ZONE_COLS[1] - ZONE_COLS[0])


def condition_image(seed=0):
    """Cream plaster, one flat red band, 1.5 % low-frequency texture, a 15 %
    shadow gradient (darker towards the bottom), and the loss windows
    (plaster colour with flaking grain).

    The texture is luma-only (one channel applied to all of RGB): a
    per-channel texture would shift the cream plaster's a* up into the
    "warm" paint family (a* > 1.5, b*/a* < 8), which the band and region
    logic is tuned not to read as paint on the benchmark photo (plaster
    a* 0-1.5 there)."""
    rng = np.random.default_rng(seed)
    h = w = SIZE
    img = np.full((h, w, 3), (214, 198, 168), np.float32)
    img[RED_Y0:RED_Y1, BAND_X0:BAND_X1] = (150, 70, 52)
    for y0, y1, x0, x1 in WINDOWS:
        img[y0:y1, x0:x1] = (214, 198, 168)
        img[y0:y1, x0:x1] += 10.0 * rng.standard_normal((y1 - y0, x1 - x0, 3))
    g = 40
    gh = gw = SIZE // g + 3
    grid = rng.standard_normal((gh, gw, 1), dtype=np.float32)
    noise = cv2.resize(grid, (w, h), interpolation=cv2.INTER_CUBIC)[..., 0]
    img *= (1 + 0.015 * noise / noise.std())[..., None]
    img *= (1 - 0.15 * np.linspace(0, 1, h)[:, None])[..., None]
    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


def ground_truth_loss_pct():
    """Share of the band zone covered by the loss windows (interiors,
    eroded 2 px so the sharp edges are not counted)."""
    loss = sum((y1 - y0 - 4) * (x1 - x0 - 4) for y0, y1, x0, x1 in WINDOWS)
    return loss / ZONE_N * 100.0


def _fallback_condition(image=None):
    """condition_map with the model file hidden, so the fallback scene runs."""
    old = os.environ.get("FLACA_MODELS_DIR")
    os.environ["FLACA_MODELS_DIR"] = tempfile.mkdtemp()
    features.reset()
    try:
        return condition.condition_map(image if image is not None else condition_image())
    finally:
        features.reset()
        if old is None:
            os.environ.pop("FLACA_MODELS_DIR", None)
        else:
            os.environ["FLACA_MODELS_DIR"] = old


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------

def test_bad_input_is_rejected():
    with pytest.raises(ValueError):
        condition.condition_map(np.zeros((10, 10), np.uint8))
    with pytest.raises(ValueError):
        condition.condition_map(np.zeros((10, 10, 3), np.float32))


def test_local_texture_flat_and_noisy():
    flat = np.full((100, 100, 3), (200, 180, 150), np.uint8)
    t = local_texture(scene.lab_cv2(flat))
    assert t.max() < 0.5
    rng = np.random.default_rng(0)
    noisy = np.clip(200 + 12 * rng.standard_normal((100, 100, 3)), 0, 255).astype(np.uint8)
    t = local_texture(scene.lab_cv2(noisy))
    assert np.median(t[10:-10, 10:-10]) > 2.0


def test_assign_margin_keeps_the_worn_fringe():
    """A pixel between the paint and plaster prototypes stays intact unless
    the plaster prototype wins by more than the margin."""
    protos = {INTACT: np.array([50.0, 30.0, 27.0, 1.0]),
              LOSS: np.array([78.0, 1.0, 14.0, 4.0])}
    paint = np.array([[50.0, 30.0, 27.0, 1.0]])        # the paint itself
    plaster = np.array([[78.0, 1.0, 14.0, 4.0]])       # bare plaster
    borderline = np.array([[64.0, 15.0, 20.0, 2.5]])   # between, within the margin
    keys = list(protos)
    out = _assign(np.vstack([paint, plaster, borderline]), protos)
    assert out[0] == keys.index(INTACT)
    assert out[1] == keys.index(LOSS)
    assert out[2] == keys.index(INTACT)


def test_smooth_removes_speckle_keeps_blobs():
    region = np.ones((40, 40), bool)
    lab = np.full((40, 40), INTACT, np.int32)
    lab[20, 20] = LOSS                # a 1 px speck
    lab[5:10, 5:10] = LOSS            # a 5x5 blob
    out = _smooth(lab, region)
    assert out[20, 20] == INTACT
    assert (out[6:9, 6:9] == LOSS).all()


def test_open_masks_removes_thin_keeps_blobs():
    region = np.ones((40, 40), bool)
    lab = np.full((40, 40), INTACT, np.int32)
    lab[5:7, 10:30] = LOSS            # a 2 px wide line
    lab[20:28, 20:28] = LOSS          # an 8x8 blob
    out = _open_masks(lab.copy(), region)
    assert (out[10:30] != LOSS).all() or (out[5:7, 10:30] == LOSS).sum() <= 2
    assert (out[21:27, 21:27] == LOSS).all()


def test_mark_stucco_lost_helper():
    """The stucco-lost zones (outside the scene's wall mask) are marked
    loss; region pixels and other background stay untouched."""
    labels = np.zeros((10, 10), np.int32)
    labels[4:8, 2:8] = INTACT
    wm = np.ones((10, 10), bool)
    wm[:3, :] = False                  # a stucco-lost strip on top
    n = _mark_stucco_lost(labels, wm)
    assert n == 30
    assert (labels[:3, :] == LOSS).all()
    assert (labels[4:8, 2:8] == INTACT).all()
    assert (labels[8:, :] == BG).all()


# --------------------------------------------------------------------------------------
# The fallback: the full specification
# --------------------------------------------------------------------------------------

def test_fallback_red_band_intact_loss_split():
    res = _fallback_condition()
    names = [r.name for r in res.regions]
    assert names == ["top red/brown band"], f"unexpected regions: {names}"
    band = res.regions[0]
    # the region is the band zone (rows 60:160, cols ~58:461), up to a few
    # pixels of detection jitter and the scene's wall-mask exclusions
    assert 0.90 * ZONE_N <= band.n_px <= 1.05 * ZONE_N
    # the intact/loss split, within 5 percentage points of the ground truth
    gt = ground_truth_loss_pct()
    assert abs(band.shares["loss_pct"] - gt) <= 5.0, \
        f"loss {band.shares['loss_pct']} % vs ground truth {gt:.1f} %"
    assert abs(band.shares["intact_pct"] - (100.0 - gt)) <= 5.0
    # the four classes cover the region
    total = sum(band.shares.values())
    assert abs(total - 100.0) < 0.5
    # loss pixels are measurably different from intact ones
    cm = band.class_means
    assert cm["loss"]["chroma"] <= cm["intact"]["chroma"] - 3.0
    assert cm["loss"]["t"] >= 1.3 * cm["intact"]["t"]
    # the label grid is valid and covers exactly the region pixels
    assert set(np.unique(res.labels)) <= {BG, INTACT, LOSS, DARK, WHITE}
    assert res.mapped_px == band.n_px


def test_fallback_shadow_gradient_does_not_split_the_band():
    """The band spans a 15 % shadow gradient; after shadow correction the
    loss share of the band's top half and bottom half must agree."""
    res = _fallback_condition()
    lab = res.labels
    top = (lab[RED_Y0:RED_Y0 + 30, ZONE_COLS[0]:ZONE_COLS[1]] == LOSS).mean()
    bot = (lab[RED_Y1 - 30:RED_Y1, ZONE_COLS[0]:ZONE_COLS[1]] == LOSS).mean()
    assert abs(top - bot) < 0.10     # the two loss windows sit in different halves


def test_fallback_deterministic():
    r1 = _fallback_condition()
    r2 = _fallback_condition()
    assert np.array_equal(r1.labels, r2.labels)
    assert [r.shares for r in r1.regions] == [r.shares for r in r2.regions]


def test_fallback_plain_wall_has_no_regions():
    """A plain cream wall: no band, no figures, nothing to measure."""
    h = w = 240
    img = np.full((h, w, 3), (214, 198, 168), np.float32)
    img *= (1 - 0.15 * np.linspace(0, 1, h)[:, None])[..., None]
    res = _fallback_condition(np.clip(np.rint(img), 0, 255).astype(np.uint8))
    assert res.regions == []
    assert (res.labels == BG).all()


def test_fallback_stucco_lost_strip_marked_loss():
    """The person's check (F2, 2026-12-11): the top strip is not a ceiling
    but wall where the stucco has completely come off. The scene step
    excludes it from the painted wall; the condition map must mark it as
    loss, not leave it out of the map."""
    h = w = 240
    img = np.full((h, w, 3), (214, 198, 168), np.float32)
    img[0:30, :] = (238, 236, 232)    # the bare substrate of the stucco-lost zone
    img[60:140, 40:200] = (150, 70, 52)
    img = np.clip(np.rint(img), 0, 255).astype(np.uint8)
    old = os.environ.get("FLACA_MODELS_DIR")
    os.environ["FLACA_MODELS_DIR"] = tempfile.mkdtemp()
    features.reset()
    try:
        sres = scene.scene_map(img)
        res = condition.condition_map(img, sres)
        assert any(r["excluded"] and r["name"].startswith("stucco lost")
                   for r in sres.regions)
        lost = ~sres.wall_mask
        assert int(lost.sum()) > 0
        assert (res.labels[lost] == LOSS).all()
        assert res.stucco_lost_px == int(lost.sum())
    finally:
        features.reset()
        if old is None:
            os.environ.pop("FLACA_MODELS_DIR", None)
        else:
            os.environ["FLACA_MODELS_DIR"] = old


# --------------------------------------------------------------------------------------
# The DINOv2 path (skips where torch or the weights are missing)
# --------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def dino_condition():
    return condition.condition_map(condition_image())


@NEEDS_MODEL
def test_dino_condition_is_valid(dino_condition):
    res = dino_condition
    assert res.model == condition.MODEL_NAME
    assert set(np.unique(res.labels)) <= {BG, INTACT, LOSS, DARK, WHITE}
    names = [r.name for r in res.regions]
    assert "top red/brown band" in names
    band = next(r for r in res.regions if r.name == "top red/brown band")
    assert abs(sum(band.shares.values()) - 100.0) < 0.5
    assert band.shares["intact_pct"] > 50.0   # the band is mostly intact
    assert band.shares["loss_pct"] > 5.0      # ...and the windows are found


@NEEDS_MODEL
def test_dino_condition_deterministic(dino_condition):
    again = condition.condition_map(condition_image())
    assert np.array_equal(dino_condition.labels, again.labels)
