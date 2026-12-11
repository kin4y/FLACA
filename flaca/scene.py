"""Scene-aware colour classes for one photo (the engine behind 02_colors.png).

Where the baseline clustered every pixel by colour, this first splits the
photo into spatially coherent SCENE regions and only then looks at colour:

1. Scene map. The DINOv2 patch features (flaca.features) are clustered with
   k-means (k from 8..12 chosen by mean largest connected component, the
   criterion of tools/dinov2_probe.py; seed 42, n_init=10). The token map is
   upsampled to the photo size with a guided filter on the shadow-corrected
   lightness, so the region borders snap to the photo's Lab edges. Without
   torch or the model file the scene falls back to plain k-means on the
   pixels' (L', a*, b*) - the pre-DINOv2 baseline - and everything after is
   unchanged.
2. Shadow correction. L' = L - smooth large-scale lightness, the same
   Gaussian estimate as the report's 05 page (sigma = max(w, h) / 40), so a
   band in the shadow is the same class as the same band in the light.
3. Colour classes. Within each scene region the pixels are clustered in
   (L', a*, b*) with 1-3 k-means clusters (inertia elbow): a band in the
   shadow and the same band in the light are one class. A class's reported
   Lab is the mean photo colour of its pixels, so the name and the Munsell
   notation describe what is in the photo; the classes are named with
   flaca.names.name_clusters.
4. Exclusions. A region that sits (up to one pixel row) entirely in the top
   strip y < 0.15 or the bottom strip y > 0.75 as one connected piece
   (>= 60 %) is the ceiling or the floor: excluded=true. Every class
   percentage is relative to the wall (the non-excluded pixels), which the
   report states.
"""
import numpy as np
import cv2
from dataclasses import dataclass
from typing import List, Optional

from scipy.ndimage import label as _nd_label
from sklearn.cluster import KMeans

from . import features
from .color import rgb_hex
from .names import name_clusters

SEED = 42
K_CANDIDATES = (8, 9, 10, 11, 12)
TOP_FRAC = 0.15
BOTTOM_FRAC = 0.75
CC_MIN = 0.60        # the strip region must be one connected piece
STRIP_MIN = 0.995    # "entirely in the strip", up to one row of pixels
SUBSAMPLE = 2_000_000  # k-means fits work on at most this many points
_CONNECT4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], np.int32)


@dataclass
class SceneClass:
    index: int
    region: int
    label: str
    count: int
    wall_count: int
    percent: float        # share of the WALL; 0.0 for excluded regions
    rgb: tuple
    lab: tuple            # mean photo colour, CIELab (D65)
    excluded: bool
    name: str = ""
    munsell: str = ""

    @property
    def hex(self):
        return rgb_hex(self.rgb)


@dataclass
class SceneResult:
    labels: np.ndarray          # (h, w) int32, scene region id
    class_labels: np.ndarray    # (h, w) int32, final class id
    classes: List[SceneClass]
    regions: List[dict]         # {name, percent (of the photo), excluded}
    model: str
    token_size: Optional[int]   # DINOv2 input size used, None for the fallback
    k: int                      # number of scene regions
    wall_mask: np.ndarray       # (h, w) bool, the wall (non-excluded) pixels
    wall_share_pct: float


# --------------------------------------------------------------------------------------
# Shadow correction
# --------------------------------------------------------------------------------------

def lab_cv2(rgb):
    """(h, w, 3) uint8 RGB -> (h, w, 3) float32 in OpenCV's Lab scale."""
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)


def shading(lab):
    """Smooth large-scale lightness: Gaussian of L (cv2 scale), sigma = max(w,h)/40."""
    h, w = lab.shape[:2]
    return cv2.GaussianBlur(lab[..., 0], (0, 0), sigmaX=max(w, h) / 40.0)


def shadow_corrected_lab(rgb):
    """((h, w, 3) float32, shade): L' = L - shading plus a*, b* unchanged
    (cv2 scale), and the shading estimate itself."""
    lab = lab_cv2(rgb)
    shade = shading(lab)
    out = lab.copy()
    out[..., 0] -= shade
    return out, shade


def cv2_lab_to_cielab(lab_cv2):
    """OpenCV 8-bit Lab scale -> CIELab (D65): L/2.55, a-128, b-128."""
    lab = np.asarray(lab_cv2, np.float64)
    out = np.empty_like(lab)
    out[..., 0] = lab[..., 0] / 2.55
    out[..., 1] = lab[..., 1] - 128.0
    out[..., 2] = lab[..., 2] - 128.0
    return out


# --------------------------------------------------------------------------------------
# Scene regions
# --------------------------------------------------------------------------------------

def largest_cc(mask):
    """Largest 4-connected component as a fraction of the mask (0 if empty)."""
    n = int(mask.sum())
    if n == 0:
        return 0.0
    comp, _ = _nd_label(mask, structure=_CONNECT4)
    sizes = np.bincount(comp[mask])[1:]
    return float(sizes.max()) / n


def coherence(labels_img):
    """Per-region largest connected component, in % of the region."""
    k = int(labels_img.max()) + 1
    return np.array([largest_cc(labels_img == c) * 100.0 for c in range(k)])


def _pick_k(toks, grid_shape, wh, seed=SEED):
    """k from 8..12 with the best mean largest connected component, fitted."""
    best_k, best_score, best_km = None, -1.0, None
    for k in K_CANDIDATES:
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(toks)
        img = cv2.resize(km.labels_.reshape(grid_shape), wh, interpolation=cv2.INTER_NEAREST)
        score = float(coherence(img).mean())
        if score > best_score:
            best_k, best_score, best_km = k, score, km
    return best_k, best_km


def _guided_upsample(grid, wh, guide):
    """Upsample a token label grid so its borders follow the guide's edges.

    Each region's binary token map is bilinearly upsampled (a soft map with a
    transition about one token wide) and passed through a guided filter with
    the shadow-corrected lightness as guide: the local linear model
    f ~ a*guide + b re-sharpens each transition at the guide's edge, which is
    where the real scene border is. Deterministic; the argmax tie goes to the
    smallest region id.
    """
    h, w = wh
    k = int(grid.max()) + 1
    radius = max(4, int(round(h / grid.shape[0] / 2)))
    ks = (2 * radius + 1, 2 * radius + 1)
    g = guide.astype(np.float32)
    mean_g = cv2.blur(g, ks)
    var_g = cv2.blur(g * g, ks) - mean_g * mean_g
    inv = 1.0 / (var_g + 1e-3)
    soft = np.stack([cv2.resize((grid == c).astype(np.float32), (w, h),
                                interpolation=cv2.INTER_LINEAR) for c in range(k)])
    a = np.empty_like(soft)
    b = np.empty_like(soft)
    for c in range(k):
        p = soft[c]
        mean_p = cv2.blur(p, ks)
        cov = cv2.blur(g * p, ks) - mean_g * mean_p
        ac = cov * inv
        a[c] = cv2.blur(ac, ks)
        b[c] = cv2.blur(mean_p - ac * mean_g, ks)
    return (a * g[None] + b).argmax(0).astype(np.int32)


def _edge_energy(lab):
    """Mean |Sobel| of the three Lab channels, as an edge mask."""
    e = np.zeros(lab.shape[:2], np.float32)
    for i in range(3):
        e += np.abs(cv2.Sobel(lab[..., i], cv2.CV_32F, 1, 0, ksize=3))
        e += np.abs(cv2.Sobel(lab[..., i], cv2.CV_32F, 0, 1, ksize=3))
    return e / 6.0


def majority_smooth(labels, lab, radius=1, iters=1, keep=0.7):
    """Edge-constrained majority smoothing: one pixel may be reassigned only
    when its neighbourhood (weighted down at Lab edges) clearly votes for
    another region; a pixel whose own label stays near the winning vote is
    kept, so coherent regions cannot be eroded by a thin neighbour."""
    e = _edge_energy(lab)
    scale = max(1e-6, float(np.percentile(e, 95)))
    w = (1.0 - np.clip(e / (3.0 * scale), 0.0, 1.0)).astype(np.float32)
    kern = np.ones((2 * radius + 1, 2 * radius + 1), np.float32)
    for _ in range(iters):
        k = int(labels.max()) + 1
        votes = np.stack([cv2.filter2D(w * (labels == c).astype(np.float32), -1, kern)
                          for c in range(k)])
        best = votes.argmax(0)
        best_v = np.take_along_axis(votes, best[None], axis=0)[0]
        cur_v = np.take_along_axis(votes, labels[None], axis=0)[0]
        keep_mask = cur_v >= keep * best_v
        labels = np.where(keep_mask, labels, best).astype(np.int32)
    return labels


def strip_roles(labels, top_frac=TOP_FRAC, bottom_frac=BOTTOM_FRAC,
                cc_min=CC_MIN, strip_min=STRIP_MIN):
    """'ceiling' / 'floor' / '' per region: one connected piece (>= cc_min)
    that sits (up to one row) entirely in the top or bottom strip - the
    probe's strip check."""
    h, w = labels.shape
    k = int(labels.max()) + 1
    yy = (np.arange(h) / h)[:, None]
    top = np.broadcast_to(yy < top_frac, (h, w))
    bot = np.broadcast_to(yy > bottom_frac, (h, w))
    roles = []
    for c in range(k):
        m = labels == c
        n = int(m.sum())
        role = ""
        if n and largest_cc(m) >= cc_min:
            if int((m & top).sum()) >= strip_min * n:
                role = "ceiling"
            elif int((m & bot).sum()) >= strip_min * n:
                role = "floor"
        roles.append(role)
    return roles


def _subsample(X, n, seed):
    if X.shape[0] <= n:
        return X
    rng = np.random.default_rng(seed)
    return X[rng.choice(X.shape[0], n, replace=False)]


def _fallback_scene(labc, seed=SEED):
    """No DINOv2: k-means on the pixels' (L', a*, b*), same k criterion."""
    h, w = labc.shape[:2]
    X = np.ascontiguousarray(labc.reshape(-1, 3), np.float32)
    Xs = _subsample(X, SUBSAMPLE, seed)
    best_k, best_score, best_km = None, -1.0, None
    for k in K_CANDIDATES:
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(Xs)
        score = float(coherence(km.predict(X).reshape(h, w)).mean())
        if score > best_score:
            best_k, best_score, best_km = k, score, km
    return best_km.predict(X).reshape(h, w).astype(np.int32), best_k


# --------------------------------------------------------------------------------------
# Colour classes within the regions
# --------------------------------------------------------------------------------------

def pick_k_elbow(inertias):
    """1-3 clusters from the k=1,2,3 inertia values (the elbow): k=1 when a
    second centre explains < 15 % of the variance, k=3 when a third centre
    explains at least half of what the second explained, else k=2."""
    I1 = float(inertias[0])
    if len(inertias) < 2 or I1 <= 0:
        return 1
    d2 = I1 - float(inertias[1])
    if d2 < 0.15 * I1:
        return 1
    if len(inertias) < 3:
        return 2
    return 3 if (float(inertias[1]) - float(inertias[2])) >= 0.5 * d2 else 2


def _region_subclusters(X, seed):
    """(labels, k): k-means with 1-3 clusters on the region's (L', a*, b*).

    The fit uses all of the region's pixels (up to SUBSAMPLE): fitting on a
    small subsample shifts the inertias enough to flip the elbow decision
    (measured on the benchmark photo: the red band's region went from
    k=3 to k=2)."""
    kmax = min(3, max(1, X.shape[0] // 8))
    Xs = _subsample(np.ascontiguousarray(X), SUBSAMPLE, seed)
    inerts, fits = [], {}
    for k in range(1, kmax + 1):
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(Xs)
        inerts.append(float(km.inertia_))
        fits[k] = km
    k = pick_k_elbow(inerts)
    return fits[k].predict(X).astype(np.int32), k


class _Nameable:
    """Adapter so flaca.names.name_clusters can name SceneClass objects."""

    def __init__(self, clusters):
        self.clusters = clusters


# --------------------------------------------------------------------------------------
# The scene
# --------------------------------------------------------------------------------------

def scene_map(rgb, seed=SEED):
    """Scene-aware colour classes of one photo.

    rgb: (H, W, 3) or (H, W, 4) uint8, RGB. Returns a SceneResult with the
    scene regions (labels), the final classes (class_labels, classes), the
    ceiling/floor exclusions and the wall mask. Every percentage in classes
    is relative to the wall; every percentage in regions is of the photo.
    Deterministic for a given rgb (fixed seeds, no network, models from
    flaca.features / FLACA_MODELS_DIR).
    """
    rgb = np.asarray(rgb)
    if rgb.ndim not in (2, 3) or rgb.shape[-1] not in (3, 4) or rgb.dtype != np.uint8:
        raise ValueError("rgb must be a (H, W, 3) or (H, W, 4) uint8 array")
    rgb = rgb[..., :3]
    h, w = rgb.shape[:2]
    lab = lab_cv2(rgb)
    labc = lab.copy()
    labc[..., 0] -= shading(lab)

    feat = features.patch_features(rgb, size=features.DEFAULT_SIZE)
    token_size = features.DEFAULT_SIZE
    if feat is None:
        feat = features.patch_features(rgb, size=224)
        token_size = 224

    if feat is not None:
        k, km = _pick_k(feat.reshape(-1, feat.shape[-1]), feat.shape[:2], (w, h), seed)
        grid = km.labels_.reshape(feat.shape[:2]).astype(np.uint8)
        labels = _guided_upsample(grid, (h, w), labc[..., 0])
        model = features.MODEL_NAME
    else:
        labels, k = _fallback_scene(labc, seed)
        token_size = None
        model = "kmeans-lab (no DINOv2)"

    labels = majority_smooth(labels, labc)
    roles = strip_roles(labels)
    n_k = int(labels.max()) + 1
    excl = np.array([r != "" for r in roles], dtype=bool)
    wall_mask = ~excl[labels]
    wall_total = int(wall_mask.sum())

    flat_lab = labc.reshape(-1, 3)
    flat_lab_photo = lab.reshape(-1, 3)
    flat_rgb = rgb.reshape(-1, 3)
    flat_wall = wall_mask.ravel()
    classes: List[SceneClass] = []
    class_id = np.full(h * w, -1, np.int32)
    for c in range(n_k):
        m = (labels == c).ravel()
        idx = np.flatnonzero(m)
        sub, ksub = _region_subclusters(flat_lab[idx], seed)
        for s in range(ksub):
            pix = idx[sub == s]
            classes.append(SceneClass(
                index=len(classes), region=c, label="", count=int(pix.size),
                wall_count=int(flat_wall[pix].sum()), percent=0.0,
                rgb=tuple(int(v) for v in flat_rgb[pix].mean(axis=0).round()),
                lab=tuple(float(v) for v in cv2_lab_to_cielab(flat_lab_photo[pix].mean(axis=0))),
                excluded=bool(excl[c])))
            class_id[pix] = len(classes) - 1

    wall_first = sorted([c for c in classes if not c.excluded],
                        key=lambda c: (-c.wall_count, -c.count))
    excluded = sorted([c for c in classes if c.excluded], key=lambda c: -c.count)
    ordered = wall_first + excluded
    remap = np.array([c.index for c in ordered], np.int32)
    class_id = remap[class_id]
    for i, c in enumerate(ordered):
        c.index = i
        c.label = f"C{i + 1}"
        c.percent = (c.wall_count / wall_total * 100.0) if wall_total else 0.0
    classes = ordered
    name_clusters(_Nameable(classes))

    regions = []
    j = 1  # "wall i" is numbered top to bottom over the non-excluded regions
    for c in sorted(range(n_k), key=lambda c: float((labels == c).nonzero()[0].mean())):
        role = roles[c]
        regions.append({
            "name": role if role else f"wall {j}",
            "percent": round(float((labels == c).sum()) / (h * w) * 100.0, 2),
            "excluded": bool(excl[c]),
        })
        if not role:
            j += 1

    return SceneResult(labels=labels, class_labels=class_id.reshape(h, w), classes=classes,
                       regions=regions, model=model, token_size=token_size, k=n_k,
                       wall_mask=wall_mask, wall_share_pct=wall_total / (h * w) * 100.0)
