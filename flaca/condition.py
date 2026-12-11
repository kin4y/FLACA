"""Paint loss per band: the condition map of one photo (engine of 03_condition.png).

The scene step (flaca.scene) already knows WHERE the painted bands are; this
module asks, for every band, what is still there:

1. Paint regions. The photo's horizontal painted bands (scene._painted_bands,
   runs of rows dominated by one paint family) become regions: the top
   red/brown band, the blue-green band (all blue-green strips), the yellow
   scallop zone just below the red band, and - for the rest of the wall -
   the ochre/blue figures (the remaining paint-family pixels; cream plaster
   is in neither family, so it is not a figure). A band region is the
   band's rows times its horizontal extent, so the flaked cores INSIDE the
   band are part of the region (that is what is being measured); the bare
   plaster beside the band is not.
2. Prototypes, per region, in shadow-corrected CIELab plus texture
   (t = local std of L over a 7 px window, CIE units):
     - PAINT (intact): the region's high-chroma core - the top 20 % of the
       region's paint-family pixels by chroma, kept to the smooth-texture
       half. (Cream plaster has chroma ~17, all in b*: the paint core is
       picked within the family, where the paint's chroma outranks it.)
     - PLASTER (loss): the low-a*, yellowish (cream/buff), bright-L'
       pixels from the region's flaked cores plus a 41 px ring of the
       surrounding bare plaster. Paint hues (a* > 3.5 ochre, a* < -3.5
       green/blue) cannot pass.
     - DARK PATCH: clearly below the paint in L' (shadow-corrected, so a
       deep shadow is bright again and cannot pass) and low chroma (dark
       blue paint is paint, not soot).
     - WHITE DEPOSIT: low chroma and clearly brighter than the plaster
       (lime or salt crust, not plaster, not white paint core).
   A class whose candidate set is too small (< 30 px) is absent from the
   region: the map only claims what is there.
3. Assignment. Every region pixel goes to the nearest prototype in
   (L', a*, b*, t). Non-intact classes must win by a 2-unit margin over
   intact, so the worn-paint fringe between paint and plaster - which sits
   in between in Lab - stays with the paint and the boundary follows the
   flaking edge. One 3x3 majority-vote pass (a flip needs a 3-vote margin,
   region-restricted) removes single-pixel speckle; then a 3 px
   morphological open on the loss/dark/white masks. Whatever is left of
   the region is intact, so the four classes always cover the region.
4. Stains (goal 4) are intentionally NOT a class yet: on this photo they
   do not separate cleanly from the four classes, and they stay a later
   item.
5. The stucco-lost zones. The scene step's excluded strips are not a
   ceiling or a floor (the person's correction, 2026-12-11): they are
   wall where the stucco has completely come off. The paint is 100 % gone
   there, so they are marked LOSS on the map and counted in the map's
   shares, but they stay out of the painted-wall percentages.

Deterministic (no RNG), models only through flaca.scene, no network.
"""
import numpy as np
import cv2
from dataclasses import dataclass
from typing import Dict, List, Optional

from . import scene
from .scene import SceneResult

MODEL_NAME = "scene+texture v1"

# class ids in the label grid: 0 is the background (no painted region)
BG, INTACT, LOSS, DARK, WHITE = 0, 1, 2, 3, 4
CLASS_NAMES = {INTACT: "intact", LOSS: "loss", DARK: "dark patch", WHITE: "white deposit"}
CLASS_COLORS = {INTACT: (40, 40, 40), LOSS: (255, 200, 0),
                DARK: (120, 0, 160), WHITE: (245, 245, 245)}
SHARE_KEYS = {INTACT: "intact_pct", LOSS: "loss_pct", DARK: "dark_pct", WHITE: "white_pct"}

# prototype selection (all thresholds in CIELab units; t in CIE lightness)
PAINT_CHROMA_PCT = 80     # paint core: the top 20 % of the family pixels by chroma
PAINT_CORE_CHROMA = 3.0   # a core whose median chroma is below this: no real paint
PLASTER_ASTAR_MAX = 3.5   # plaster candidates: |a*| below this (cream/buff, not paint)
PLASTER_BSTAR_MIN = 5.0   # ... and yellowish (cream b* ~ 12-17; blue paint b* < 0)
DARK_LIGHT_GAP = 12.0     # dark: at least this far below the paint in L'
DARK_CHROMA_MAX = 4.0     # ... and low chroma (dark paint is paint, not soot)
WHITE_CHROMA_MAX = 6.0    # white: low chroma (deposits ~ 4; cream plaster ~ 15)
WHITE_LIGHT_GAP = 6.0     # ... and at least this far above the plaster in L'
RING_PX = 41              # plaster ring around the region (half its width)
MIN_PX = 30               # fewer candidate pixels: the class is absent
MIN_REGION_PX = 200       # smaller regions are not analysed

# assignment
TEX_WEIGHT = 1.0          # weight of the texture axis in the prototype distance
ASSIGN_MARGIN = 2.0       # non-intact classes must win over intact by this much
SMOOTH_MARGIN = 3         # 3x3 majority: a flip needs the winner at least this
                          # many votes above the current class
OPEN_PX = 3               # morphological open on the non-default class masks
TEXTURE_WIN = 7           # local-std window for the texture feature

# paint-region layout
YELLOW_ZONE_FRAC = 0.08   # the scallop zone: this far below the red band's bottom
BAND_MIN_PX = 0.002       # a band zone smaller than 0.2 % of the photo: ignored

REGION_NAMES = ("top red/brown band", "blue-green band", "yellow band", "ochre/blue figures")


def local_texture(lab_cv2, win=TEXTURE_WIN):
    """Local std of L (cv2 scale) over a win x win window, in CIE units."""
    L = np.asarray(lab_cv2[..., 0], np.float32)
    mean = cv2.blur(L, (win, win))
    var = cv2.blur(L * L, (win, win)) - mean * mean
    return np.sqrt(np.maximum(var, 0.0)) / 2.55


def feature_grid(rgb):
    """(feats, ciel): shadow-corrected CIELab plus the texture feature
    t = local std of L (7 px, CIE units), in (h, w, 4) float32, and the
    shadow-corrected CIELab grid itself."""
    lab = scene.lab_cv2(rgb)
    labc = lab.copy()
    labc[..., 0] -= scene.shading(lab)
    ciel = scene.cv2_lab_to_cielab(labc)
    return np.dstack((ciel, local_texture(lab))).astype(np.float32), ciel


@dataclass
class RegionStat:
    name: str
    n_px: int
    percent_of_wall: float
    shares: Dict[str, float]          # 'intact_pct'... share of the region, %
    class_means: Dict[str, dict]      # class -> {n, lab, chroma, t} of its pixels
    prototypes: Dict[str, list]       # class -> (L', a*, b*, t)


@dataclass
class ConditionResult:
    labels: np.ndarray                # (h, w) int32, 0 background .. 4 white
    regions: List[RegionStat]
    wall_share_pct: float
    model: str = MODEL_NAME
    stucco_lost_px: int = 0           # stucco-lost wall zones, marked loss

    @property
    def mapped_px(self):
        """All pixels the map covers: the paint regions plus the
        stucco-lost zones (the map's shares are relative to this)."""
        return int((self.labels >= INTACT).sum())


# --------------------------------------------------------------------------------------
# Paint regions
# --------------------------------------------------------------------------------------

def _band_zone(wm, fam, family, y0, y1):
    """The band's rows times its horizontal extent (wall pixels only): the
    flaked cores inside the band stay in the region, the plaster beside it
    does not."""
    h, w = wm.shape
    m = fam[family] & wm
    m = m[y0:y1, :]
    if int(m.sum()) < BAND_MIN_PX * h * w:
        return np.zeros((h, w), bool)
    cols = np.where(m.any(axis=0))[0]
    x0, x1 = max(0, cols.min() - 2), min(w, cols.max() + 3)
    zone = np.zeros((h, w), bool)
    zone[y0:y1, x0:x1] = wm[y0:y1, x0:x1]
    return zone


def paint_regions(ciel, wm):
    """[(name, mask, family)]: the photo's paint regions, in the order of
    REGION_NAMES, mutually disjoint (earlier regions win the shared
    pixels). family is 'warm' / 'green' / 'mixed' and marks the paint
    family the region's paint core is picked from."""
    h, w = wm.shape
    a, b = ciel[..., 1], ciel[..., 2]
    fam = {f: scene._band_family_mask(a, b, f) for f in scene.BAND_FAMILIES}
    bands = scene._painted_bands(ciel, wm)
    warm = sorted([x for x in bands if x[0] == "warm"], key=lambda x: x[1])
    green = sorted([x for x in bands if x[0] == "green"], key=lambda x: x[1])

    out = []
    used = np.zeros((h, w), bool)
    # 1. the top red/brown band
    if warm:
        z = _band_zone(wm, fam, "warm", *warm[0][1:])
        out.append((REGION_NAMES[0], z, "warm"))
        used |= z
    # 2. the blue-green band (all blue-green strips)
    zg = np.zeros((h, w), bool)
    for _, y0, y1 in green:
        zg |= _band_zone(wm, fam, "green", y0, y1)
    out.append((REGION_NAMES[1], zg, "green"))
    used |= zg
    # 3. the yellow scallop zone below the red band
    zy = np.zeros((h, w), bool)
    if warm:
        y1r = warm[0][2]
        rows = slice(y1r, min(h, y1r + int(YELLOW_ZONE_FRAC * h)))
        m = fam["warm"] & wm & ~used
        my = np.zeros((h, w), bool)
        my[rows, :] = m[rows, :]
        if int(my.sum()) >= BAND_MIN_PX * h * w:
            cols = np.where(my.any(axis=0))[0]
            x0, x1 = max(0, cols.min() - 2), min(w, cols.max() + 3)
            zy = np.zeros((h, w), bool)
            zy[rows, x0:x1] = my[rows, x0:x1]
    out.append((REGION_NAMES[2], zy, "warm"))
    used |= zy
    # 4. the figures: the remaining paint-family wall pixels
    zf = wm & (fam["warm"] | fam["green"]) & ~used
    out.append((REGION_NAMES[3], zf, "mixed"))
    return out


# --------------------------------------------------------------------------------------
# Prototypes
# --------------------------------------------------------------------------------------

def _region_prototypes(feats, ciel, mask, wm, family):
    """{class_id: (L', a*, b*, t)} for the classes present in one region."""
    a, b = ciel[..., 1], ciel[..., 2]
    famw = scene._band_family_mask(a, b, "warm")
    famg = scene._band_family_mask(a, b, "green")
    famm = {"warm": famw, "green": famg, "mixed": famw | famg}[family]
    x = feats[mask]                       # (n, 4)
    C = np.hypot(a, b)[mask]
    protos: Dict[int, np.ndarray] = {}
    # paint core: the region's paint-family pixels, top 20 % by chroma,
    # smooth texture; a core that is not clearly paint (buff plaster)
    # disqualifies the region
    in_fam = famm[mask]
    if int(in_fam.sum()) < 2 * MIN_PX:
        return {}
    C_fam = C[in_fam]
    cut = np.percentile(C_fam, PAINT_CHROMA_PCT)
    sel = in_fam & (C >= cut) & (x[:, 3] <= np.median(x[:, 3]))
    if int(sel.sum()) < MIN_PX:
        sel = in_fam & (C >= cut)
    if int(sel.sum()) < MIN_PX or float(np.median(C[sel])) < PAINT_CORE_CHROMA:
        return {}
    protos[INTACT] = x[sel].mean(axis=0)
    # plaster: cream/buff, bright L', in the region plus the surrounding ring
    ring = cv2.dilate(mask.astype(np.uint8), np.ones((RING_PX, RING_PX), np.uint8)) > 0
    cand = feats[ring & wm]
    ca = np.abs(cand[:, 1]) < PLASTER_ASTAR_MAX
    cand = cand[ca & (cand[:, 2] > PLASTER_BSTAR_MIN)]
    if cand.shape[0] >= 2 * MIN_PX:
        bright = cand[:, 0] >= np.percentile(cand[:, 0], 50)
        if int(bright.sum()) >= MIN_PX:
            protos[LOSS] = cand[bright].mean(axis=0)
    # dark patch: below the paint in L', low chroma
    dark = (x[:, 0] < protos[INTACT][0] - DARK_LIGHT_GAP) & \
           (np.hypot(x[:, 1], x[:, 2]) < DARK_CHROMA_MAX)
    if int(dark.sum()) >= MIN_PX:
        protos[DARK] = x[dark].mean(axis=0)
    # white deposit: low chroma, brighter than the plaster (or the paint)
    ref = protos.get(LOSS, protos[INTACT])
    white = (np.hypot(x[:, 1], x[:, 2]) < WHITE_CHROMA_MAX) & \
            (x[:, 0] >= ref[0] + WHITE_LIGHT_GAP)
    if int(white.sum()) >= MIN_PX:
        protos[WHITE] = x[white].mean(axis=0)
    return protos


# --------------------------------------------------------------------------------------
# Assignment
# --------------------------------------------------------------------------------------

def _assign(x, protos):
    """Position of the winning prototype in list(protos), per row of x
    (n,4). A non-intact class wins only where it is the nearest prototype
    AND beats intact by ASSIGN_MARGIN, so the worn-paint fringe between
    paint and plaster - which sits in between in Lab - stays with the
    paint."""
    xt = x.copy()
    xt[:, 3] *= TEX_WEIGHT
    keys = list(protos)
    P = np.array([np.concatenate([p[:3], [p[3] * TEX_WEIGHT]])
                  for p in (protos[k] for k in keys)])
    D = np.sqrt(((xt[:, None, :] - P[None, :, :]) ** 2).sum(axis=2))   # (n, k)
    i_intact = keys.index(INTACT)
    best = D.argmin(axis=1)
    idx = np.arange(x.shape[0])
    out = np.full(x.shape[0], i_intact, np.int32)
    for j, k in enumerate(keys):
        if k == INTACT:
            continue
        out[(best == j) & (D[idx, i_intact] - D[idx, j] >= ASSIGN_MARGIN)] = j
    return out


def _smooth(labels, region):
    """One 3x3 majority-vote pass, region-restricted, with SMOOTH_MARGIN."""
    r = region.astype(np.float32)
    kern = np.ones((3, 3), np.float32)
    lab = labels
    votes = np.stack([cv2.filter2D(r * (lab == c).astype(np.float32), -1, kern)
                      for c in range(INTACT, WHITE + 1)])
    best = votes.argmax(axis=0) + INTACT
    win = np.take_along_axis(votes, (best - INTACT)[None], axis=0)[0]
    curv = np.take_along_axis(votes, (lab - INTACT).clip(min=0)[None], axis=0)[0]
    flip = region & (best != lab) & (win >= curv + SMOOTH_MARGIN)
    lab = np.where(flip, best, lab)
    lab = lab.astype(np.int32)
    lab[~region] = 0
    return lab


def _open_masks(labels, region):
    """3 px morphological open on loss/dark/white; the rest of the region
    is intact, so the region stays fully covered."""
    k = np.ones((OPEN_PX, OPEN_PX), np.uint8)
    for c in (LOSS, DARK, WHITE):
        m = ((labels == c) & region).astype(np.uint8)
        if not m.any():
            continue
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
        labels[(labels == c) & region] = BG
        labels[m > 0] = c
    labels[region & (labels == BG)] = INTACT
    return labels


# --------------------------------------------------------------------------------------
# The condition map
# --------------------------------------------------------------------------------------

def _mark_stucco_lost(labels, wm):
    """Mark the wall zones where the stucco is completely lost (the scene
    step's excluded strips) as LOSS on the map: the paint is 100 % gone
    there. Returns the number of such pixels."""
    lost = ~wm
    labels[lost] = LOSS
    return int(lost.sum())


def condition_map(rgb, scene_res: Optional[SceneResult] = None):
    """The condition map of one photo (paint loss per band).

    rgb: (H, W, 3) or (H, W, 4) uint8, RGB. scene_res: a flaca.scene
    SceneResult to reuse (its wall mask and band detection); computed here
    when None. Returns a ConditionResult whose label grid marks every paint
    region pixel as intact / loss / dark patch / white deposit, and the
    stucco-lost zones (the scene step's excluded strips) as loss; the rest
    is background. Deterministic for a given rgb.
    """
    rgb = np.asarray(rgb)
    if rgb.ndim not in (2, 3) or rgb.shape[-1] not in (3, 4) or rgb.dtype != np.uint8:
        raise ValueError("rgb must be a (H, W, 3) or (H, W, 4) uint8 array")
    rgb = rgb[..., :3]
    h, w = rgb.shape[:2]

    feats, ciel = feature_grid(rgb)
    if scene_res is None:
        scene_res = scene.scene_map(rgb)
    wm = scene_res.wall_mask
    wall_total = int(wm.sum())
    labels = np.zeros((h, w), np.int32)
    stats: List[RegionStat] = []
    for name, mask, family in paint_regions(ciel, wm):
        n = int(mask.sum())
        if n < MIN_REGION_PX:
            continue
        protos = _region_prototypes(feats, ciel, mask, wm, family)
        if not protos:
            continue
        x = feats[mask]
        lab = np.array(list(protos), np.int32)[_assign(x, protos)]
        m3 = mask.copy()
        lm = np.zeros((h, w), np.int32)
        lm[mask] = lab
        lm = _smooth(lm, m3)
        lm = _open_masks(lm, m3)
        labels[m3] = lm[m3]
        # per-class means and shares of the region
        lm_r = lm[m3]                        # the labels of the region pixels
        class_means = {}
        shares = {}
        for c in (INTACT, LOSS, DARK, WHITE):
            if c not in protos:
                shares[SHARE_KEYS[c]] = 0.0
                continue
            m = lm_r == c
            y = x[m]
            shares[SHARE_KEYS[c]] = round(float(m.sum()) / n * 100.0, 2)
            if int(m.sum()):
                class_means[CLASS_NAMES[c]] = {
                    "n": int(m.sum()),
                    "lab": [round(float(v), 2) for v in y[:, :3].mean(axis=0)],
                    "chroma": round(float(np.hypot(y[:, 1], y[:, 2]).mean()), 2),
                    "t": round(float(y[:, 3].mean()), 2),
                }
        stats.append(RegionStat(
            name=name, n_px=n, percent_of_wall=round(n / max(1, wall_total) * 100.0, 2),
            shares=shares, class_means=class_means,
            prototypes={CLASS_NAMES[c]: [round(float(v), 2) for v in p]
                        for c, p in protos.items()}))
    # The stucco-lost zones (the scene step's excluded strips) are wall,
    # not ceiling/floor: the paint is 100 % gone, so the map marks them loss.
    stucco_lost_px = _mark_stucco_lost(labels, wm)
    return ConditionResult(labels=labels, regions=stats,
                           wall_share_pct=round(wall_total / (h * w) * 100.0, 2),
                           stucco_lost_px=stucco_lost_px)
