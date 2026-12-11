"""Clean painted shapes for one photo (the engine of 04_shapes.png).

Where the k-means baseline outlined every colour-class blob - borders that
agree with no painted edge (the person's feedback of 2026-12-11) - this
draws only the painted shapes: the bands, the scallops, the figures and
the stucco-lost edges. Each shape is a contour of a paint-family mask,
so every outline lies on the boundary between paint and plaster:

1. Bands. The photo's horizontal painted bands (scene._painted_bands)
   are known row ranges; the band's mask is its paint family (warm =
   red/brown, green = blue-green, scene._band_family_mask) restricted to
   the band's rows, closed 3x3 over the worn speckles. Flaking can split
   a band in two (the red band has a flaking gap near the right side),
   so up to the two largest connected components become contours.
2. Scallops. The scallop zone (the rows below the red band, the
   condition step's "yellow band" row range) holds a row of scallop
   lobes. The mask is the scallop paint family - warm yellow paint,
   a* > 1.5 and b* > 18, which includes the saturated scallop yellow
   (a* ~2, b* ~20) that the warm band family's b*/a* < 8 rule drops -
   in the zone, closed over the flaking; one contour per connected
   component large enough to be a lobe.
3. Figures. The condition step's "ochre/blue figures" region holds the
   remaining paint. The mask is the figure family (blue and blue-green
   paint, the scene's green family, plus ochre - warm paint with
   b* >= 15) in the region, closed ~5 px to bridge small flake holes;
   one contour per connected component large enough to be a figure.
4. Stucco-lost edges. The scene step's excluded strips are wall where
   the stucco is completely off (not a ceiling or a floor); the person
   found their boundaries good. One contour per connected piece of each
   strip.

A component whose filled interior is less than MIN_PAINT_FRACTION of the
raw paint family is dropped at selection, for all four types: the
closing bridged flake specks (or a dark stain holding paint specks)
into a net, not a painted shape. The number is the item's own done-when
bar - "40 % of its interior pixels are paint-family" - so a shape the
outlines could not satisfy is never drawn.

Per shape: type, the contour (cv2.findContours) plus its approxPolyDP
polygon, the area and the outline length. Deterministic for a given
photo (no RNG); it only reuses the scene and condition API, so the two
can be developed independently.
"""
import cv2
import numpy as np
from dataclasses import dataclass
from typing import List, Optional

from scipy.ndimage import binary_closing, label as _nd_label

from . import condition, scene
from .scene import SceneResult

# shape types
TYPE_BAND = "band"
TYPE_SCALLOP = "scallop"
TYPE_FIGURE = "figure"
TYPE_STUCCO = "stucco-lost"
TYPE_ORDER = (TYPE_BAND, TYPE_SCALLOP, TYPE_FIGURE, TYPE_STUCCO)

# outline colours on the photo (bands red, scallops orange, figures blue,
# stucco-lost grey - the report's 04_shapes.png)
TYPE_COLORS = {
    TYPE_BAND: (255, 0, 0),
    TYPE_SCALLOP: (255, 165, 0),
    TYPE_FIGURE: (0, 90, 255),
    TYPE_STUCCO: (140, 140, 140),
}

# paint families, in shadow-corrected CIELab (a*, b*), reusing the scene's
SCALLOP_ASTAR_MIN = 1.5  # scallop family: redness (cream/buff plaster is a* <= 1.5)
YELLOW_BSTAR_MIN = 18.0  # ... plus strong yellowness (plaster b* stays <= 17);
                          # includes the saturated scallop yellow (a* ~2,
                          # b* ~20) the warm band family's b*/a* < 8 rule drops
OCHRE_BSTAR_MIN = 15.0    # ochre family: warm paint with b* above this

# masks (structuring-element sizes, px)
BAND_CLOSE = 3            # 3x3 closing over the worn speckles of a band
SCALLOP_CLOSE = 7         # 7x7 closing radius 3: bridges flake gaps, and a
                          # closing cannot move a boundary further out than
                          # its radius (the outline stays on the paint edge)
FIGURE_CLOSE = 5          # 5x5 closing to bridge small flake holes in figures

# size floors (fractions of the WALL, so a shape is sized relative to the
# painted surface, not the photo)
SCALLOP_MIN = 0.001       # a scallop lobe: at least 0.1 % of the wall
FIGURE_MIN = 0.0015       # a figure: at least 0.15 % of the wall
CC_MIN = 0.0015           # bands and strips: a component below 0.15 % of
                          # the wall is flaking speckle, not a shape piece
CC_FRACTION = 0.15        # ... and below 15 % of its band/strip mask
MAX_CC_PER_BAND = 2       # a band is one shape: at most two contours
MIN_PAINT_FRACTION = 0.40 # a shape's filled interior must be at least this
                          # much of the raw paint family - the item's own
                          # done-when bar, applied at selection
POLY_EPS = 0.001          # approxPolyDP: 0.1 % of the outline length


@dataclass
class PaintedShape:
    type: str                  # TYPE_BAND / TYPE_SCALLOP / TYPE_FIGURE / TYPE_STUCCO
    contour: np.ndarray        # (n, 1, 2) int32, the raw cv2.findContours output
    polygon: np.ndarray        # (m, 1, 2) int32, approxPolyDP simplification
    area: int                  # the contour's area in px
    outline_length: int        # the contour's arc length in px
    band: str = ""             # the paint family of a band shape ("warm"/"green")

    def to_dict(self):
        """The shape as JSON-safe data (the polygon is too big for metrics)."""
        ys, xs = self.contour[:, 0, 1], self.contour[:, 0, 0]
        return {"type": self.type,
                "band": self.band or None,
                "area": self.area,
                "outline_length": self.outline_length,
                "n_points": int(self.polygon.shape[0]),
                "bbox": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]}


def _contour_shapes(mask, shape_type, family=None, band=""):
    """The shapes of one mask's connected components (RETR_EXTERNAL, one
    contour per component). The shape's area is its filled interior in px.
    When `family` - the raw, unclosed paint-family mask - is given, a
    component whose filled interior is less than MIN_PAINT_FRACTION of it
    is dropped (the closing bridged a flake net, not a painted shape).
    Returns [] for an empty mask."""
    out = []
    if not mask.any():
        return out
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                               cv2.CHAIN_APPROX_SIMPLE)
    h, w = mask.shape
    for c in cnts:
        fill = np.zeros((h, w), bool)
        cv2.fillPoly(fill, [c], True)
        if family is not None and (fill & family).sum() < MIN_PAINT_FRACTION * fill.sum():
            continue
        length = int(round(cv2.arcLength(c, True)))
        poly = cv2.approxPolyDP(c, POLY_EPS * max(1, length), True)
        out.append(PaintedShape(shape_type, c, poly.reshape(-1, 1, 2),
                                int(fill.sum()), length, band))
    return out


def _keep_components(mask, min_area, min_fraction=0.0, max_n=None):
    """The mask restricted to its connected components: each at least
    `min_area` px and at least `min_fraction` of the largest component,
    the largest `max_n` components (None = all). Deterministic: ties go to
    the component with the smallest label."""
    n, count = _nd_label(mask, structure=np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], np.int32))
    if count == 0:
        return np.zeros_like(mask)
    sizes = np.bincount(n[mask])[1:]
    keep = np.zeros(count + 1, bool)
    order = np.argsort(-sizes, kind="stable")
    chosen = 0
    for i in order:
        if max_n is not None and chosen >= max_n:
            break
        if sizes[i] < min_area or sizes[i] < min_fraction * sizes[order[0]]:
            continue
        keep[i + 1] = True
        chosen += 1
    return keep[n] & mask


# --------------------------------------------------------------------------------------
# The four shape families
# --------------------------------------------------------------------------------------

def _band_masks(bands, ciel, wm):
    """[(family, raw, mask)]: each painted band's paint-family pixels
    within the band's rows, wall only (raw), and the same closed 3x3 over
    the worn speckles (mask)."""
    h, w = wm.shape[:2]
    a, b = ciel[..., 1], ciel[..., 2]
    out = []
    for family, y0, y1 in bands:
        fam = scene._band_family_mask(a, b, family)
        m = np.zeros((h, w), bool)
        m[y0:y1, :] = True
        m &= wm & fam
        out.append((family, m, binary_closing(m, structure=np.ones((3, 3)))))
    return out


def _scallop_family(ciel, wm, bands):
    """(h, w) bool: the scallop paint family (a* > 1.5 and b* > 18 -
    warm yellow paint, saturated scallop yellow included, plaster out)
    in the rows below the red band (the condition step's yellow-zone
    row range), wall only. No closing."""
    a, b = ciel[..., 1], ciel[..., 2]
    warm = [x for x in bands if x[0] == "warm"]
    if not warm:
        return np.zeros(wm.shape, bool)
    h = wm.shape[0]
    y1r = warm[0][2]
    rowm = np.zeros(wm.shape, bool)
    rowm[y1r:min(h, y1r + int(condition.YELLOW_ZONE_FRAC * h)), :] = True
    return (a > SCALLOP_ASTAR_MIN) & (b > YELLOW_BSTAR_MIN) & rowm & wm


def _scallop_mask(raw):
    """The scallop family in the scallop zone, closed over the flaking."""
    return binary_closing(raw, structure=np.ones((SCALLOP_CLOSE, SCALLOP_CLOSE)))


def _figure_family(ciel, regions, shape):
    """(h, w) bool: the figure family (blue | blue-green | ochre) in the
    figures zone, no closing."""
    a, b = ciel[..., 1], ciel[..., 2]
    zone = _zone(regions, condition.REGION_NAMES[3], shape)
    warm = scene._band_family_mask(a, b, "warm")
    green = scene._band_family_mask(a, b, "green")
    ochre = warm & (b >= OCHRE_BSTAR_MIN)
    return (green | ochre) & zone


def _figure_mask(raw):
    """The figure family, closed ~5 px to bridge small flake holes."""
    return binary_closing(raw, structure=np.ones((FIGURE_CLOSE, FIGURE_CLOSE)))


def _zone(regions, name, shape):
    """The condition step's region mask for `name` (empty when absent)."""
    for rname, mask, _fam in regions:
        if rname == name:
            return mask
    return np.zeros(shape, bool)


def _stucco_masks(scene_res):
    """[(name, mask)]: the connected pieces of each excluded (stucco-lost)
    strip, the scene step's region labels."""
    out = []
    for r in scene_res.regions:
        if not r["excluded"]:
            continue
        out.append((r["name"], scene_res.labels == r["id"]))
    return out


# --------------------------------------------------------------------------------------
# The shapes
# --------------------------------------------------------------------------------------

def painted_shapes(rgb, scene_res: Optional[SceneResult] = None) -> List[PaintedShape]:
    """The photo's painted shapes: bands, scallops, figures and the
    stucco-lost edges, each a contour of a paint-family mask.

    rgb: (H, W, 3) or (H, W, 4) uint8, RGB. scene_res: a flaca.scene
    SceneResult to reuse (its wall mask, band detection and excluded
    strips); computed here when None. Returns the shapes in TYPE_ORDER,
    deterministic for a given rgb."""
    rgb = np.asarray(rgb)
    if rgb.ndim not in (2, 3) or rgb.shape[-1] not in (3, 4) or rgb.dtype != np.uint8:
        raise ValueError("rgb must be a (H, W, 3) or (H, W, 4) uint8 array")
    rgb = rgb[..., :3]

    if scene_res is None:
        scene_res = scene.scene_map(rgb)
    _, ciel = condition.feature_grid(rgb)
    wm = scene_res.wall_mask
    wall_px = max(1, int(wm.sum()))
    bands = scene._painted_bands(ciel, wm)
    regions = condition.paint_regions(ciel, wm)
    shapes: List[PaintedShape] = []

    # (1) bands: up to two contours per band (flaking can split one in two)
    for family, raw, m in _band_masks(bands, ciel, wm):
        kept = _keep_components(m, CC_MIN * wall_px, CC_FRACTION, MAX_CC_PER_BAND)
        shapes.extend(_contour_shapes(kept, TYPE_BAND, family=raw, band=family))

    # (2) scallops: one contour per lobe above the floor
    sraw = _scallop_family(ciel, wm, bands)
    shapes.extend(_contour_shapes(_keep_components(_scallop_mask(sraw),
                                                   SCALLOP_MIN * wall_px),
                                  TYPE_SCALLOP, family=sraw))

    # (3) figures: one contour per figure above the floor
    fraw = _figure_family(ciel, regions, wm.shape)
    shapes.extend(_contour_shapes(_keep_components(_figure_mask(fraw),
                                                   FIGURE_MIN * wall_px),
                                  TYPE_FIGURE, family=fraw))

    # (4) stucco-lost edges: the pieces of each excluded strip
    for _name, m in _stucco_masks(scene_res):
        kept = _keep_components(m, CC_MIN * wall_px, CC_FRACTION, MAX_CC_PER_BAND)
        shapes.extend(_contour_shapes(kept, TYPE_STUCCO, family=m))

    shapes.sort(key=lambda s: TYPE_ORDER.index(s.type))
    return shapes


def draw_shapes(rgb, shapes, thickness=2):
    """The photo with the shapes' outlines drawn in the per-type colours
    (bands red, scallops orange, figures blue, stucco-lost grey)."""
    out = rgb.copy()
    by_type = {}
    for s in shapes:
        by_type.setdefault(s.type, []).append(s)
    for t in TYPE_ORDER:
        for s in by_type.get(t, []):
            cv2.drawContours(out, [s.contour], -1, TYPE_COLORS[t], thickness)
    return out
