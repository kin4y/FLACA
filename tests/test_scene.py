"""Tests for flaca.scene (scene-aware colour classes).

Two paths, tested at the strength each one deserves:

* The fallback (no DINOv2: k-means on the pixels' shadow-corrected Lab) is
  classical and fully deterministic, so the tests assert the full
  specification on it: the two paint bands are recovered as scene regions,
  every region is colour-homogeneous (per-region Lab within dE 3 of its
  mean), the band colours become real classes (a* > 10 red, a* < 0
  blue-green), the shadow gradient is removed, nothing is named moss, and
  two runs give identical results.

* The DINOv2 scene path is deterministic (the forward and every k-means are
  seeded) but the model was trained on natural photos, and on flat
  synthetic colours it is out-of-distribution: it still finds coherent
  scene regions and the band colours become real classes, but the region
  borders do not snap to the bands as tightly as on a real photo (where it
  is validated with measured numbers, see the research journal). The tests
  therefore assert validity, determinism, region coherence and the band
  classes, with tolerances that hold with margin.

Both paths also detect the photo's painted bands (runs of rows dominated
by one paint family) and give each band its own class, worn pixels
included: that is how a worn band stays a paint class instead of smearing
into the plaster classes.

The web-app test image has no torch and no model file, so the DINOv2 tests
skip there; the fallback and helper tests run everywhere.
"""
import os

import cv2
import numpy as np
import pytest
from skimage.color import rgb2lab

import flaca.features as features
import flaca.scene as scene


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
# The two paint bands, and the interiors / boxes the tests check against
RED_Y0, RED_Y1 = 60, 160
BG_Y0, BG_Y1 = 250, 350
BAND_X0, BAND_X1 = 60, 458
RED_INTERIOR = (slice(RED_Y0 + 15, RED_Y1 - 15), slice(BAND_X0 + 20, BAND_X1 - 20))
BG_INTERIOR = (slice(BG_Y0 + 15, BG_Y1 - 15), slice(BAND_X0 + 20, BAND_X1 - 20))

# Names (flaca.names) whose base is a red/brown paint name
RED_BASES = {"reddish brown", "dark red", "red", "rust", "terracotta",
             "brown", "light brown"}


def scene_image(size=SIZE, seed=0):
    """Plaster with two flat paint bands, a small (about 1.5 %) low-frequency
    texture and a 15 % shadow gradient (darker towards the bottom)."""
    rng = np.random.default_rng(seed)
    h = w = size
    img = np.full((h, w, 3), (214, 198, 168), np.float32)
    img[RED_Y0:RED_Y1, BAND_X0:BAND_X1] = (150, 70, 52)      # red-brown band
    img[BG_Y0:BG_Y1, BAND_X0:BAND_X1] = (64, 128, 132)       # blue-green band
    g = 40
    grid = rng.standard_normal((size // g + 3, size // g + 3, 3), dtype=np.float32)
    noise = cv2.resize(grid, (w, h), interpolation=cv2.INTER_CUBIC)
    img *= (1 + 0.015 * noise / noise.std())
    img *= (1 - 0.15 * np.linspace(0, 1, h)[:, None])[..., None]
    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


def _base(name):
    """'khaki (darker)' -> 'khaki', 'reddish brown 2' -> 'reddish brown'
    (flaca.names disambiguates repeats with (lighter)/(darker) or a number)."""
    n = name.split(" (")[0]
    if " " in n and n.rsplit(" ", 1)[1].isdigit():
        n = n.rsplit(" ", 1)[0]
    return n


def _no_moss(res):
    for c in res.classes:
        assert "moss" not in c.name and "vegetation" not in c.name, \
            f"class {c.label} is named {c.name!r}"


def _class_masks_match_counts(res):
    """class_labels == c.index must select exactly c.count pixels for every
    class (guards the renumbering in scene_map: a wrong permutation leaves
    the reported percentages right but the map painted with the wrong
    colours)."""
    total = 0
    for c in res.classes:
        n = int((res.class_labels == c.index).sum())
        assert n == c.count, f"{c.label}: mask has {n} px, class count {c.count}"
        total += n
    assert total == res.class_labels.size


def _plaster_spread(img, box):
    """90-10 percentile spread of the plaster's L*, photo vs corrected."""
    lab = scene.lab_cv2(img)
    labc = scene.shadow_corrected_lab(img)[0]
    m = cv2.erode((~box).astype(np.uint8), np.ones((41, 41), np.uint8)) > 0
    s0 = np.percentile(lab[m, 0] / 2.55, 90) - np.percentile(lab[m, 0] / 2.55, 10)
    sp = np.percentile(labc[m, 0] / 2.55, 90) - np.percentile(labc[m, 0] / 2.55, 10)
    return s0, sp


# --------------------------------------------------------------------------------------
# Pure helpers (no torch needed)
# --------------------------------------------------------------------------------------

def test_bad_input_is_rejected():
    with pytest.raises(ValueError):
        scene.scene_map(np.zeros((10, 10), np.uint8))
    with pytest.raises(ValueError):
        scene.scene_map(np.zeros((10, 10, 3), np.float32))


def test_cv2_lab_to_cielab_matches_skimage():
    rgb = np.array([[150, 70, 52], [214, 198, 168], [64, 128, 132],
                    [5, 5, 5], [250, 250, 250]], np.uint8).reshape(-1, 3)
    mine = scene.cv2_lab_to_cielab(cv2.cvtColor(rgb[:, None, :], cv2.COLOR_RGB2LAB)
                                   .astype(np.float32)[:, 0, :])
    ref = rgb2lab(rgb.astype(np.float64) / 255.0)
    # cv2's 8-bit Lab quantises: at most about 0.5 per channel
    assert np.abs(mine - ref).max() < 0.6


def test_shading_removes_a_smooth_gradient():
    h = w = 400
    img = np.full((h, w, 3), (200, 180, 150), np.float32)
    img *= (1 - 0.2 * np.linspace(0, 1, h)[:, None])[..., None]
    rgb = np.clip(np.rint(img), 0, 255).astype(np.uint8)
    labc, shade = scene.shadow_corrected_lab(rgb)
    core = cv2.erode(np.ones((h, w), np.uint8), np.ones((61, 61), np.uint8)) > 0
    spread_corr = np.percentile(labc[core, 0] / 2.55, 90) - np.percentile(labc[core, 0] / 2.55, 10)
    spread_photo = np.percentile(scene.lab_cv2(rgb)[core, 0] / 2.55, 90) \
        - np.percentile(scene.lab_cv2(rgb)[core, 0] / 2.55, 10)
    assert spread_photo > 8            # the gradient is really there
    assert spread_corr < 2             # ...and the correction removes it


def test_pick_k_elbow():
    assert scene.pick_k_elbow([0, 0, 0]) == 1                  # identical points
    assert scene.pick_k_elbow([100, 90, 85]) == 1              # 2nd centre: 10 % of the variance
    assert scene.pick_k_elbow([100, 50, 45]) == 2              # 3rd centre adds little
    assert scene.pick_k_elbow([100, 50, 20]) == 3              # 3rd centre adds a lot


def test_region_subclusters_two_blobs():
    rng = np.random.default_rng(0)
    x1 = rng.normal(0, 1, (300, 3))
    x2 = rng.normal(20, 1, (300, 3))
    labels, k = scene._region_subclusters(np.vstack([x1, x2]), seed=42)
    assert k == 2
    assert (labels[:300] == 0).mean() > 0.98 and (labels[300:] == 1).mean() > 0.98


def test_strip_roles():
    labels = np.full((100, 100), 3, np.int32)   # the wall, everywhere else
    labels[0:5, :] = 0            # the whole top strip, one piece
    labels[8:13, :20] = 1         # in the top strip, but two disconnected pieces
    labels[8:13, 30:50] = 1       # (50 % < the 60 % one-piece threshold)
    labels[80:, :] = 2            # the whole bottom strip, one piece
    roles = scene.strip_roles(labels)
    assert roles[0] == "stucco lost (top)"
    assert roles[1] == ""        # not one connected piece
    assert roles[2] == "stucco lost (bottom)"
    assert roles[3] == ""        # the middle


def test_majority_smooth_removes_salt():
    labels = np.ones((100, 100), np.int32)
    labels[50, 50] = 0
    labels[10:12, 10] = 0        # a 1 x 2 speck
    lab = np.full((100, 100, 3), (180, 128, 128), np.float32)
    out = scene.majority_smooth(labels, lab)
    assert out[50, 50] == 1
    assert (out[10:12, 10] == 1).all()
    assert (out == 1).all()


def test_region_entries_skip_empty_regions():
    """A region with zero pixels after the upsample and smoothing must not
    become a 0.0 % 'wall j' entry (its sort key would be the mean of an
    empty array)."""
    labels = np.array([
        [0, 0, 0],
        [0, 2, 3],
        [3, 3, 3],
    ], np.int32)  # id 1 is missing
    entries = scene._region_entries(labels, ["", "", "", ""])
    assert [e["id"] for e in entries] == [0, 2, 3]
    assert [e["name"] for e in entries] == ["wall 1", "wall 2", "wall 3"]
    assert all(e["percent"] > 0 for e in entries)
    assert sum(e["percent"] for e in entries) == pytest.approx(100.0, abs=0.1)


def test_region_entries_order_and_roles():
    labels = np.array([
        [0, 0],
        [1, 2],
        [2, 2],
        [2, 2],
    ], np.int32)  # id 3 is missing; 0 on top, then 1, then 2
    entries = scene._region_entries(labels, ["stucco lost (top)", "", "", ""])
    assert [e["id"] for e in entries] == [0, 1, 2]
    assert entries[0]["name"] == "stucco lost (top)" and entries[0]["excluded"]
    assert [e["name"] for e in entries[1:]] == ["wall 1", "wall 2"]


# --------------------------------------------------------------------------------------
# The no-DINOv2 fallback: the full specification, on the deterministic path
# --------------------------------------------------------------------------------------

def _fallback_scene():
    """scene_map with the model file hidden, so the fallback path runs."""
    import tempfile
    old = os.environ.get("FLACA_MODELS_DIR")
    os.environ["FLACA_MODELS_DIR"] = tempfile.mkdtemp()
    features.reset()
    try:
        return scene.scene_map(scene_image())
    finally:
        features.reset()
        if old is None:
            os.environ.pop("FLACA_MODELS_DIR", None)
        else:
            os.environ["FLACA_MODELS_DIR"] = old


def test_fallback_recovers_regions_and_colours():
    res = _fallback_scene()
    assert res.model == "kmeans-lab (no DINOv2)"
    assert res.token_size is None
    assert res.labels.shape == (SIZE, SIZE)
    assert res.k in scene.K_CANDIDATES
    assert set(np.unique(res.labels)) == set(range(res.k))
    _class_masks_match_counts(res)
    # the two paint bands are each mostly one scene region
    for interior in (RED_INTERIOR, BG_INTERIOR):
        vals, cnts = np.unique(res.labels[interior], return_counts=True)
        assert cnts.max() / cnts.sum() > 0.8
    # each region is colour-homogeneous in the shadow-corrected Lab
    ciel = scene.cv2_lab_to_cielab(scene.shadow_corrected_lab(scene_image())[0])
    ker = np.ones((31, 31), np.uint8)
    for c in range(res.k):
        m = res.labels == c
        if m.sum() < 0.05 * SIZE * SIZE:
            continue
        core = cv2.erode(m.astype(np.uint8), ker) > 0
        if core.sum() < 200:
            continue
        x = ciel[core]
        de = np.sqrt(((x - x.mean(axis=0)) ** 2).sum(axis=1))
        assert np.median(de) < 3.0, f"region {c} not homogeneous: median dE {np.median(de):.2f}"
    # the bands become real paint classes: a red and a blue-green one
    assert any(c.lab[1] > 10 and _base(c.name) in RED_BASES for c in res.classes)
    assert any(c.lab[1] < -10 for c in res.classes)
    _no_moss(res)
    # the shadow gradient is gone from the plaster
    box = np.zeros((SIZE, SIZE), bool)
    box[RED_Y0:RED_Y1, BAND_X0:BAND_X1] = True
    box[BG_Y0:BG_Y1, BAND_X0:BAND_X1] = True
    s0, sp = _plaster_spread(scene_image(), box)
    assert s0 > 5 and sp < 0.3 * s0


def test_fallback_deterministic():
    r1 = _fallback_scene()
    r2 = _fallback_scene()
    assert np.array_equal(r1.class_labels, r2.class_labels)
    assert [c.percent for c in r1.classes] == [c.percent for c in r2.classes]


def test_fallback_bands_are_own_classes():
    """The two paint bands each become one class (worn pixels included),
    with the band's paint colour, as one connected strip."""
    res = _fallback_scene()
    bands = {c.band: c for c in res.classes if c.band}
    assert set(bands) == {"warm", "green"}
    red, green = bands["warm"], bands["green"]
    assert red.lab[1] > 10 and _base(red.name) in RED_BASES
    assert green.lab[1] < -10
    for c, interior in ((red, RED_INTERIOR), (green, BG_INTERIOR)):
        m = res.class_labels == c.index
        assert m[interior].mean() > 0.85, f"class {c.label} misses its band interior"
    assert scene.largest_cc(res.class_labels == red.index) > 0.8
    assert scene.largest_cc(res.class_labels == green.index) > 0.8
    _no_moss(res)


# --------------------------------------------------------------------------------------
# The DINOv2 scene (skips where torch or the weights are missing)
# --------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def dino_scene():
    return scene.scene_map(scene_image())


def _dominant_region(labels, interior):
    vals, cnts = np.unique(labels[interior], return_counts=True)
    return int(vals[cnts.argmax()])


@NEEDS_MODEL
def test_dino_scene_is_valid(dino_scene):
    res = dino_scene
    assert res.model == features.MODEL_NAME
    assert res.token_size == features.DEFAULT_SIZE
    assert res.k in scene.K_CANDIDATES
    assert res.labels.shape == (SIZE, SIZE)
    assert set(np.unique(res.labels)) == set(range(res.k))
    _class_masks_match_counts(res)
    assert len(res.regions) == res.k
    assert all(r["percent"] > 0 for r in res.regions)
    assert abs(sum(r["percent"] for r in res.regions) - 100.0) < 0.5
    # the wall mask excludes exactly the excluded regions
    excl = {i for i, r in enumerate(res.regions) if r["excluded"]}
    assert (res.wall_mask == ~np.isin(res.labels, sorted(excl))).all()
    excl_pct = sum(r["percent"] for r in res.regions if r["excluded"])
    assert abs(res.wall_share_pct - (100.0 - excl_pct)) < 0.5
    # every class is named, with a Munsell notation, and none is moss
    for c in res.classes:
        assert c.name and c.munsell
        assert c.hex.startswith("#")
    _no_moss(res)


@NEEDS_MODEL
def test_dino_bands_are_scene_regions(dino_scene):
    """Each band's interior is mostly one scene region (60 %; on this
    synthetic image it measures about 84 %, on a real photo it is higher)."""
    labels = dino_scene.labels
    for interior in (RED_INTERIOR, BG_INTERIOR):
        region = _dominant_region(labels, interior)
        share = float((labels[interior] == region).mean())
        assert share > 0.6, f"band interior only {share:.0%} one region"


@NEEDS_MODEL
def test_dino_class_names_are_the_paint_colours(dino_scene):
    """The two bands come back as real paint classes: a red/brown one
    (a* > 5, Munsell says red/brown) and a blue-green one (a* < 0 or b* < 0)."""
    reds = [c for c in dino_scene.classes if c.lab[1] > 5 and _base(c.name) in RED_BASES]
    assert reds, f"no red/brown class: {[(c.name, round(c.lab[1], 1)) for c in dino_scene.classes]}"
    assert any("yr" in c.munsell.lower() or "r" in c.munsell.split()[0].lower()
               for c in reds), f"red Munsell notations: {[c.munsell for c in reds]}"
    assert any(c.lab[1] < 0 or c.lab[2] < 0 for c in dino_scene.classes)
    _no_moss(dino_scene)


@NEEDS_MODEL
def test_dino_shadow_correction_on_the_plaster(dino_scene):
    """The plaster spans the 15 % shadow gradient: its photo L* spread must
    be large, its corrected L' spread small."""
    box = np.zeros((SIZE, SIZE), bool)
    box[RED_Y0:RED_Y1, BAND_X0:BAND_X1] = True
    box[BG_Y0:BG_Y1, BAND_X0:BAND_X1] = True
    s0, sp = _plaster_spread(scene_image(), box)
    assert s0 > 5
    assert sp < 0.5 * s0


@NEEDS_MODEL
def test_dino_deterministic(dino_scene):
    features.cache_clear()
    again = scene.scene_map(scene_image())
    assert np.array_equal(dino_scene.class_labels, again.class_labels)
    assert [c.percent for c in dino_scene.classes] == [c.percent for c in again.classes]


@NEEDS_MODEL
def test_dino_bands_are_own_classes(dino_scene):
    """The band classes come from the row profile, not the model: both bands
    are single classes with the paint colours on the DINOv2 path too."""
    bands = {c.band: c for c in dino_scene.classes if c.band}
    assert "warm" in bands and "green" in bands
    red, green = bands["warm"], bands["green"]
    assert red.lab[1] > 5 and _base(red.name) in RED_BASES
    assert green.lab[1] < 0
    m = dino_scene.class_labels == red.index
    assert m[RED_INTERIOR].mean() > 0.8
    _no_moss(dino_scene)
