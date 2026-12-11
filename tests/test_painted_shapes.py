"""Tests for flaca.painted_shapes (clean painted shapes, engine of 04_shapes.png).

The core specification is checked on the no-DINOv2 fallback (deterministic,
no torch needed, so it runs in the web-app test image too): a synthetic
cream-plaster wall with

  - a stucco-lost strip across the top (the substrate shows, the scene step
    excludes it),
  - one flat red band split by a 10 px plaster flaking gap (two band pieces),
  - three yellow scallop lobes in the scallop zone below the band,
  - two blue-green figure blobs lower on the wall.

painted_shapes must find exactly 2 band, 3 scallop and 2 figure shapes plus
1 stucco-lost edge, and every outline must follow its paint-family boundary
(>= 90 % of the contour within 3 px of the family mask's edge, >= 40 % of
the interior paint-family) instead of being a random pixel set.
"""
import os
import tempfile

import cv2
import numpy as np
import pytest
from scipy.ndimage import binary_erosion as nd_binary_erosion

import flaca.features as features
from flaca import condition, painted_shapes, scene
from flaca.painted_shapes import (TYPE_BAND, TYPE_FIGURE, TYPE_SCALLOP, TYPE_STUCCO,
                                  PaintedShape, draw_shapes)

SIZE = 518
STRIP_Y0, STRIP_Y1 = 0, 30
BAND_Y0, BAND_Y1 = 60, 160
BAND_X0, BAND_X1 = 60, 458
BAND_GAP = (255, 265)                    # 10 px plaster gap splitting the band
SCALLOPS = ((150, 182, 14), (259, 182, 14), (368, 182, 14))   # (cx, cy, r)
FIGURES = ((180, 340, 20), (340, 400, 20))

PLASTER = (214, 198, 168)     # a* ~1, not a paint family
SUBSTRATE = (238, 236, 232)   # the bare substrate of the stucco-lost strip
BAND_RGB = (168, 58, 84)      # red: a* 47, b* 9 - warm, not yellow/ochre
YELLOW_RGB = (200, 150, 50)   # a* 9, b* 57 - warm and yellow (b* > 18)
FIGURE_RGB = (40, 110, 130)   # a* -15, b* -18 - the green (blue-green) family


def shapes_image():
    """The synthetic wall as a uint8 image, with 1.5 % low-frequency
    luma-only texture (the test_condition convention): flat colours would
    degenerate the fallback k-means (zero within-colour variance), and a
    per-channel texture would shift the plaster's a* into the warm family."""
    rng = np.random.default_rng(7)
    img = np.full((SIZE, SIZE, 3), PLASTER, np.float32)
    img[STRIP_Y0:STRIP_Y1, :] = SUBSTRATE
    img[BAND_Y0:BAND_Y1, BAND_X0:BAND_X1] = BAND_RGB
    img[BAND_Y0:BAND_Y1, BAND_GAP[0]:BAND_GAP[1]] = PLASTER
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    for cx, cy, r in SCALLOPS:
        img[(xx - cx) ** 2 + (yy - cy) ** 2 <= r * r] = YELLOW_RGB
    for cx, cy, r in FIGURES:
        img[(xx - cx) ** 2 + (yy - cy) ** 2 <= r * r] = FIGURE_RGB
    g = 40
    grid = rng.standard_normal((SIZE // g + 3, SIZE // g + 3, 1), dtype=np.float32)
    noise = cv2.resize(grid, (SIZE, SIZE), interpolation=cv2.INTER_CUBIC)[..., 0]
    img *= (1 + 0.015 * noise / noise.std())[..., None]
    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


def _fallback_scene(image=None):
    """scene_map with the model file hidden, so the fallback scene runs."""
    old = os.environ.get("FLACA_MODELS_DIR")
    os.environ["FLACA_MODELS_DIR"] = tempfile.mkdtemp()
    features.reset()
    try:
        return scene.scene_map(image if image is not None else shapes_image())
    finally:
        features.reset()
        if old is None:
            os.environ.pop("FLACA_MODELS_DIR", None)
        else:
            os.environ["FLACA_MODELS_DIR"] = old


def _fallback_shapes(image=None, scene_res=None):
    old = os.environ.get("FLACA_MODELS_DIR")
    os.environ["FLACA_MODELS_DIR"] = tempfile.mkdtemp()
    features.reset()
    try:
        return painted_shapes.painted_shapes(
            image if image is not None else shapes_image(), scene_res)
    finally:
        features.reset()
        if old is None:
            os.environ.pop("FLACA_MODELS_DIR", None)
        else:
            os.environ["FLACA_MODELS_DIR"] = old


@pytest.fixture(scope="module")
def img():
    return shapes_image()


@pytest.fixture(scope="module")
def sres():
    return _fallback_scene()


@pytest.fixture(scope="module")
def res(sres):
    return painted_shapes.painted_shapes(shapes_image(), sres)


@pytest.fixture(scope="module")
def ciel(sres):
    _, c = condition.feature_grid(shapes_image())
    return c


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------

def _family_mask(ciel, wm, family):
    a, b = ciel[..., 1], ciel[..., 2]
    return scene._band_family_mask(a, b, family) & wm


def _contour_on_the_paint(contour, ref_mask):
    """(fraction of the contour within 3 px of the reference mask's
    boundary, fraction of the contour's interior that is the reference
    mask) - the item's two 'outlines follow the paint' checks. The
    boundary is 8-connected, like the cv2.findContours contour."""
    h, w = ref_mask.shape
    bnd = ref_mask & ~nd_binary_erosion(ref_mask, structure=np.ones((3, 3), bool))
    dist = cv2.distanceTransform((~bnd).astype(np.uint8), cv2.DIST_L2, 0)
    pts = contour.reshape(-1, 2)
    within = float(np.mean(dist[pts[:, 1], pts[:, 0]] <= 3.0))
    fill = np.zeros((h, w), bool)
    cv2.fillPoly(fill, [contour], True)
    paint = int((fill & ref_mask).sum()) / max(1, int(fill.sum()))
    return within, paint


# --------------------------------------------------------------------------------------
# The synthetic wall: counts and types
# --------------------------------------------------------------------------------------

def test_scene_finds_the_stucco_lost_strip(sres):
    assert any(r["excluded"] and r["name"].startswith("stucco lost") for r in sres.regions)


def test_shape_counts(res):
    n = {t: sum(1 for s in res if s.type == t) for t in painted_shapes.TYPE_ORDER}
    assert n[TYPE_BAND] == 2, n        # the flaking gap splits the band in two
    assert n[TYPE_SCALLOP] == 3, n     # the three scallop lobes
    assert n[TYPE_FIGURE] == 2, n      # the two figure blobs
    # the stucco-lost strip is outlined; the fallback scene may split the
    # strip's neighbourhood into a second excluded region (k-means has no
    # semantics), and each excluded region is outlined
    assert n[TYPE_STUCCO] >= 1, n
    in_strip = [s for s in res if s.type == TYPE_STUCCO
                and s.contour[:, 0, 1].max() <= STRIP_Y1 + 5]
    assert len(in_strip) == 1, n


def test_band_shapes_are_the_warm_band(res):
    bands = [s for s in res if s.type == TYPE_BAND]
    assert all(s.band == "warm" for s in bands)
    for s in bands:
        # the two pieces sit in the band's rows, left and right of the gap
        assert s.contour[:, 0, 1].min() >= BAND_Y0 - 5
        assert s.contour[:, 0, 1].max() <= BAND_Y1 + 5


def test_shape_fields(res):
    for s in res:
        assert isinstance(s, PaintedShape)
        assert s.area > 0
        assert s.outline_length > 0
        assert s.polygon.shape[1:] == (1, 2)
        assert s.polygon.shape[0] >= 3
        d = s.to_dict()
        assert d["type"] == s.type
        assert d["area"] == s.area
        assert d["outline_length"] == s.outline_length
        assert d["bbox"][2] >= d["bbox"][0] and d["bbox"][3] >= d["bbox"][1]


# --------------------------------------------------------------------------------------
# The outlines follow the paint (not random pixel sets)
# --------------------------------------------------------------------------------------

def test_band_outlines_follow_the_warm_paint(res, sres, ciel):
    ref = _family_mask(ciel, sres.wall_mask, "warm")
    for s in [x for x in res if x.type == TYPE_BAND]:
        within, paint = _contour_on_the_paint(s.contour, ref)
        assert within >= 0.90, (within, paint)
        assert paint >= 0.40, (within, paint)


def test_scallop_outlines_follow_the_yellow_paint(res, sres, ciel):
    a, b = ciel[..., 1], ciel[..., 2]
    yellow = _family_mask(ciel, sres.wall_mask, "warm") & (b > painted_shapes.YELLOW_BSTAR_MIN)
    for s in [x for x in res if x.type == TYPE_SCALLOP]:
        within, paint = _contour_on_the_paint(s.contour, yellow)
        assert within >= 0.90, (within, paint)
        assert paint >= 0.40, (within, paint)


def test_figure_outlines_follow_the_green_paint(res, sres, ciel):
    ref = _family_mask(ciel, sres.wall_mask, "green")
    for s in [x for x in res if x.type == TYPE_FIGURE]:
        within, paint = _contour_on_the_paint(s.contour, ref)
        assert within >= 0.90, (within, paint)
        assert paint >= 0.40, (within, paint)


def test_stucco_outlines_follow_the_strip_edge(res, sres):
    # each stucco shape is a piece of one excluded region; check it against
    # that region's mask (the region holding one of the shape's contour points)
    for s in [x for x in res if x.type == TYPE_STUCCO]:
        y, x = int(s.contour[0, 0, 1]), int(s.contour[0, 0, 0])
        region = next(r for r in sres.regions if (sres.labels == r["id"])[y, x])
        m = sres.labels == region["id"]
        within, paint = _contour_on_the_paint(s.contour, m)
        assert within >= 0.90, (within, paint)
        assert paint >= 0.90, (within, paint)   # a strip piece is its own region


# --------------------------------------------------------------------------------------
# Drawing, determinism, negative cases
# --------------------------------------------------------------------------------------

def test_draw_shapes_returns_an_image(img, res):
    out = draw_shapes(img, res)
    assert out.shape == img.shape
    assert not np.array_equal(out, img)             # the outlines are drawn
    # every drawn pixel is one of the four type colours
    drawn = np.flatnonzero(np.any(out != img, axis=2).ravel())
    cols = {painted_shapes.TYPE_COLORS[t] for t in painted_shapes.TYPE_ORDER}
    for t in drawn:
        y, x = divmod(int(t), img.shape[1])
        assert tuple(out[y, x]) in cols


def test_deterministic(img, sres, res):
    again = _fallback_shapes(img, scene_res=sres)
    assert [(s.type, s.area, s.outline_length) for s in again] == \
           [(s.type, s.area, s.outline_length) for s in res]
    for a, b in zip(again, res):
        assert np.array_equal(a.polygon, b.polygon)


def test_plain_wall_has_no_shapes():
    h = w = 240
    img = np.full((h, w, 3), PLASTER, np.uint8)
    assert _fallback_shapes(img) == []


def test_bad_input_is_rejected():
    with pytest.raises(ValueError):
        painted_shapes.painted_shapes(np.zeros((10, 10), np.uint8))
    with pytest.raises(ValueError):
        painted_shapes.painted_shapes(np.zeros((10, 10, 3), np.float32))
