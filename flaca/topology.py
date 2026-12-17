"""Signed-distance persistence cleanup for binary class masks (item E-13).

For one one-vs-rest class mask M (the pixels a layer's argmax assigned to a
class), a feature of M (a connected component, or a hole of M) is
*short-lived* when it disappears quickly under the signed-distance
filtration:

- a component's lifetime is its inradius, the maximum signed distance of
  its pixels (the level at which the component's erosion, the sublevel
  cores of the clamped signed-distance cubical complex, vanishes);
- a hole's lifetime is the inradius of the hole, the maximum distance of
  the hole's pixels to the mask (the level at which the mask's dilation
  fills the hole).

The opposite phase and the image outside are at level 0 (GUDHI's
non-periodic CubicalComplex convention): a feature touching the frame
border is only as deep as the border allows. A component is pruned when
its lifetime is below the layer's persistence scale; a hole is filled the
same way. No morphological opening or closing is used anywhere: the
scroll holes, scallop gaps and crack cells that persist (deep inradii)
survive, and the speckle (shallow inradii) does not.

The lifetime is the same quantity a cubical persistence computation
returns: on the clamped signed distance f = s inside M, 0 outside, the
core of every border-free component of M is an H1 class of the sublevel
filtration whose death value is exactly the component's inradius.
flaca.topology computes the lifetimes directly (exact, vectorised, with
the pixel locations a prune step needs); crosscheck_gudhi() verifies the
component inradii against GUDHI's CubicalComplex where it is installed.
GUDHI is MIT-licensed; without it this module is pure NumPy/SciPy.

Note on the *signed* (unclamped) distance: its raw H1 pairs anchor each
feature's birth to the local minimum of the surrounding background, so a
speckle sitting in a deep plaster region carries a large raw lifetime and
a single threshold cannot separate it from a real feature (measured on a
synthetic ring+speckle, GUDHI 3.13: speckle raw life ~6 vs inradius ~2).
The clamped inradius is the stable, location-tagged quantity, which is
why the module works with it.
"""
import numpy as np
from scipy import ndimage

CONN8 = ndimage.generate_binary_structure(2, 2)   # a square joins its corners
CONN4 = ndimage.generate_binary_structure(2, 1)   # the dual for holes

# The frozen persistence scales (item E-13). They were chosen from the
# TRAIN-strip draft masks' component + hole lifetime distributions with
# choose_scale - the largest-internal-gap rule found no qualifying gap on
# either layer, so both took the 2.0 floor - and frozen before the
# holdout was ever scored (item E-12; the selection run is recorded in
# /lab/runs/topology-cleanup/scales.json). The report only ever reads
# them: they are a property of the training data, never of the photo.
TAU_CONDITION = 2.0
TAU_COLOUR = 2.0


def _edt_to_outside(mask):
    """L2 distance from the mask's pixels to the complement OR the image
    border (a one-ring zero padding, the complex's outside at level 0)."""
    mask = np.ascontiguousarray(mask, bool)
    padded = np.pad(mask, 1, mode="constant", constant_values=False)
    return ndimage.distance_transform_edt(padded)[1:-1, 1:-1]


def sdf(mask):
    """The signed L2 distance of the mask, positive inside, negative
    outside; the image outside counts as the complement (the complex's
    outside at level 0)."""
    mask = np.ascontiguousarray(mask, bool)
    d_c = _edt_to_outside(mask)
    d_m = ndimage.distance_transform_edt(np.pad(~mask, 1, constant_values=True))[1:-1, 1:-1]
    return d_c - d_m


def component_lifetimes(mask):
    """The 8-connected components of the mask and each one's lifetime
    (inradius: the maximum signed distance of its pixels, the level at
    which the component's erosion core vanishes in the clamped
    signed-distance cubical complex).

    Returns (labels, lifetimes): labels is a (h, w) uint32 grid (0
    outside the mask, 1..n per component in ndimage order) and
    lifetimes[i-1] the float lifetime of component i.
    """
    mask = np.ascontiguousarray(mask, bool)
    labels, n = ndimage.label(mask, structure=CONN8)
    if n == 0:
        return labels.astype(np.uint32), np.zeros(0, np.float64)
    depth = _edt_to_outside(mask)
    inner = labels > 0
    life = np.zeros(n + 1, np.float64)
    np.maximum.at(life, labels[inner], depth[inner])
    return labels.astype(np.uint32), life[1:]


def hole_lifetimes(mask):
    """The holes of the (8-connected) mask - the 4-connected background
    components that do not touch the image border - and each hole's
    lifetime (the inradius of the hole: the maximum distance of its
    pixels to the mask, the level at which the mask's dilation fills it).

    Returns (hole_labels, lifetimes): hole_labels is a (h, w) uint32
    grid (0 outside holes, 1..m per hole) and lifetimes[i-1] the float
    lifetime of hole i. The background component that touches the frame
    border is the outside, not a hole: it is never filled.
    """
    mask = np.ascontiguousarray(mask, bool)
    bg, n = ndimage.label(~mask, structure=CONN4)
    if n == 0:
        return np.zeros(mask.shape, np.uint32), np.zeros(0, np.float64)
    border = np.zeros(bg.shape, bool)
    border[0, :] = border[-1, :] = border[:, 0] = border[:, -1] = True
    touching = set(np.unique(bg[border]).tolist()) - {0}
    hole = bg.copy()
    for t in touching:
        hole[hole == t] = 0
    ids = np.unique(hole)
    ids = ids[ids > 0]
    if ids.size == 0:
        return hole.astype(np.uint32), np.zeros(0, np.float64)
    # relabel 1..m and measure the inradius to the mask
    remap = np.zeros(n + 1, np.int64)
    for i, t in enumerate(ids, start=1):
        remap[t] = i
    hole = remap[hole].astype(np.uint32)
    # distance of the hole's pixels to the mask: the EDT of the padded
    # background (the image outside is background, not mask)
    depth = ndimage.distance_transform_edt(np.pad(~mask, 1, constant_values=True))[1:-1, 1:-1]
    life = np.zeros(ids.size + 1, np.float64)
    inner = hole > 0
    np.maximum.at(life, hole[inner], depth[inner])
    return hole, life[1:]


def prune_mask(mask, tau):
    """The mask with its short-lived speckle removed: every component
    whose lifetime is below `tau` is dropped, every hole whose lifetime
    is below `tau` is filled. Components are pruned first, then the
    holes of the pruned mask are measured (a dropped bridge cannot
    create a hole that outlives the pruning scale), so the result is the
    mask the persistence criterion keeps. No morphology is applied."""
    mask = np.ascontiguousarray(mask, bool)
    if not mask.any():
        return mask.copy()
    out = mask.copy()
    labels, life = component_lifetimes(mask)
    if len(life):
        drop = np.zeros(len(life) + 1, bool)
        drop[1:] = life < tau
        if drop.any():
            out[drop[labels]] = False
    if out.any():
        hole_labels, hole_life = hole_lifetimes(out)
        if len(hole_life):
            fill = np.zeros(len(hole_life) + 1, bool)
            fill[1:] = hole_life < tau
            if fill.any():
                out[fill[hole_labels]] = True
    return out


def per_class_components(grid):
    """The total number of 8-connected components across every nonzero
    class of a label grid: the per-class fragmentation a persistence
    cleanup prunes. The union of the classes' masks (grid > 0) would
    count only the separation between classes, not the fragmentation
    within them (two side-by-side class regions are one union component
    but two per-class pieces)."""
    grid = np.asarray(grid)
    total = 0
    for c in np.unique(grid):
        if int(c) > 0:
            total += int(ndimage.label(grid == c, structure=CONN8)[1])
    return total


def clean_layer(proba, classes, tau, valid=None, unknown="zero"):
    """Persistence-cleanup a per-class probability grid, then re-argmax
    over the classes that survive.

    proba: (h, w, C) float, proba[..., i] the probability of
    classes[i]. First the layer's label is the argmax over `classes` on
    the valid pixels; then each class's one-vs-rest mask is pruned with
    prune_mask(tau); finally every valid pixel is reassigned to the
    argmax of the probabilities of the classes whose cleaned mask still
    contains it. Pixels off `valid` stay 0 - for the colour layer
    (item E-10's contract) the not-paint mask is applied that way at
    the final output.

    unknown: what a valid pixel gets at which no cleaned class
    survives. "zero" (the default) writes 0, the contract's unknown -
    the condition layer's semantics; "argmax" writes the pixel's raw
    argmax class, the model's own prediction, so the label stays
    supported by the model - the colour layer's contract (item E-10)
    requires a palette id on every intact pixel, and a persistence-
    pruned fragment must not silently become not-paint (review E-12-1
    F1).

    Returns the cleaned (h, w) int32 grid.
    """
    proba = np.asarray(proba, np.float64)
    h, w, c = proba.shape
    classes = tuple(int(x) for x in classes)
    if len(classes) != c:
        raise ValueError(f"{c} probability columns but {len(classes)} classes")
    if unknown not in ("zero", "argmax"):
        raise ValueError(f"unknown must be 'zero' or 'argmax', got {unknown!r}")
    valid = np.ones((h, w), bool) if valid is None else np.asarray(valid, bool).reshape(h, w)
    label = np.zeros((h, w), np.int64)
    label[valid] = np.array(classes, np.int64)[np.argmax(proba[valid], axis=-1)]

    cleaned = []
    for i in range(c):
        m = (label == classes[i]) & valid
        cleaned.append(prune_mask(m, tau) if m.any() else m)
    remaining = np.stack(cleaned, axis=-1)          # (h, w, C) bool
    cand = np.where(remaining, proba, -np.inf)
    out = np.zeros((h, w), np.int32)
    some = valid & remaining.any(axis=-1)
    out[some] = np.array(classes, np.int32)[np.argmax(cand[some], axis=-1)]
    if unknown == "argmax":
        none = valid & ~remaining.any(axis=-1)
        out[none] = label[none].astype(np.int32)
    return out


def choose_scale(lifetimes, min_per_side=25):
    """One persistence scale per layer, from the TRAIN masks'
    component/hole lifetime distributions only (item E-12): the midpoint
    of the largest internal gap in the sorted lifetimes - at least
    min_per_side lifetimes below AND above it, and at least twice the
    median gap (so a gapless, evenly spaced distribution, where the
    "largest gap" is floating-point noise, is not treated as a gap) -
    the break between the short-lived speckle cluster and the
    real-structure cluster. When no such gap exists the 10 % percentile
    with a 2.0 floor is used instead.

    The choice is frozen before the holdout is ever scored: it is a
    function of the train-strip draft masks alone.
    """
    x = np.sort(np.asarray(lifetimes, np.float64).ravel())
    x = x[np.isfinite(x) & (x > 0)]
    n = x.size
    if n < 2 * min_per_side:
        return float(max(2.0, np.percentile(x, 10))) if n else 2.0
    gaps = np.diff(x)
    i = int(np.argmax(gaps))
    if (i + 1 < min_per_side or n - (i + 1) < min_per_side
            or gaps[i] < 2.0 * np.median(gaps)):
        return float(max(2.0, np.percentile(x, 10)))
    return float(0.5 * (x[i] + x[i + 1]))


def layer_scales(masks, min_per_side=25):
    """The layer's persistence scale from a list of its TRAIN one-vs-rest
    masks: one value, from the combined component + hole lifetime
    distribution of the whole layer."""
    all_life = []
    for m in masks:
        _, cl = component_lifetimes(m)
        _, hl = hole_lifetimes(m)
        all_life.append(cl)
        all_life.append(hl)
    return choose_scale(np.concatenate(all_life) if all_life else np.zeros(0))


def gudhi_available():
    """Whether the optional GUDHI cross-check can run (pip install --user
    gudhi; the test image has no network, so tests skip it)."""
    try:
        import gudhi  # noqa: F401
        return True
    except ImportError:
        return False


def crosscheck_gudhi(mask, tol=1e-6):
    """Verify the component inradii against GUDHI's CubicalComplex on the
    clamped signed distance (the opposite phase and the image outside at
    level 0): every H1 pair whose lifetime is at least 1 is the erosion
    core of one border-free mask component, and its death value is that
    component's inradius. Returns the max absolute difference between
    the two multisets of inradii (0.0 when they match); raises
    RuntimeError on a mismatch and ImportError when GUDHI is absent.
    Grid-corner artifacts (H1 pairs with lifetime < 1) are ignored: they
    are below any pruning scale chosen by choose_scale."""
    import gudhi
    mask = np.ascontiguousarray(mask, bool)
    f = np.where(mask, _edt_to_outside(mask), 0.0)
    cc = gudhi.CubicalComplex(vertices=f)
    cc.compute_persistence()
    pairs = cc.persistence_intervals_in_dimension(1)
    deaths = sorted(b for a, b in pairs if b - a >= 1.0)
    labels, life = component_lifetimes(mask)
    border = np.zeros(labels.shape, bool)
    border[0, :] = border[-1, :] = border[:, 0] = border[:, -1] = True
    keep = []
    for i in range(1, int(labels.max()) + 1):
        if not (labels == i)[border].any():
            keep.append(float(life[i - 1]))
    mine = sorted(keep)
    if len(mine) != len(deaths):
        raise RuntimeError(f"gudhi crosscheck: {len(mine)} border-free components "
                           f"but {len(deaths)} long H1 pairs")
    diff = max(abs(a - b) for a, b in zip(mine, deaths))
    if diff > tol:
        raise RuntimeError(f"gudhi crosscheck: inradius mismatch {diff:.3f}")
    return diff
