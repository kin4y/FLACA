"""Color engine: CIELab conversion, chromatic/achromatic split, a*b* binning and
weighted k-means on the bins.

All per-pixel work happens on the image's *unique colors*: every pixel with the
same RGB value gets the same Lab value, bin and cluster, so the histogram of
unique colors is all the clustering needs. A 12 MP photo usually has a few
hundred thousand unique colors, so this is 10-100x less work than converting
every pixel, and it gives exactly the same numbers.

The results are plain dataclasses; nothing in here draws.
"""
import warnings
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
from skimage.color import lab2rgb
from sklearn.cluster import KMeans

from .params import FEATURES

# --------------------------------------------------------------------------------------
# sRGB (D65, 2 degree observer) -> CIELab, the same formulas as skimage.color.rgb2lab
# --------------------------------------------------------------------------------------

_XYZ_FROM_RGB = np.array([[0.412453, 0.357580, 0.180423],
                          [0.212671, 0.715160, 0.072169],
                          [0.019334, 0.119193, 0.950227]])
_WHITE_D65 = np.array([0.95047, 1.0, 1.08883])
_v = np.arange(256, dtype=np.float64) / 255.0
_LINEAR_FROM_U8 = np.where(_v > 0.04045, np.power((_v + 0.055) / 1.055, 2.4), _v / 12.92)
del _v


def srgb_to_lab(rgb_u8):
    """(N, 3) uint8 sRGB -> (N, 3) float64 CIELab (matches skimage to ~1e-13)."""
    rgb_u8 = np.asarray(rgb_u8, dtype=np.uint8).reshape(-1, 3)
    t = (_LINEAR_FROM_U8[rgb_u8] @ _XYZ_FROM_RGB.T) / _WHITE_D65
    f = np.where(t > 0.008856, np.cbrt(t), 7.787 * t + 16.0 / 116.0)
    return np.column_stack([116.0 * f[:, 1] - 16.0, 500.0 * (f[:, 0] - f[:, 1]), 200.0 * (f[:, 1] - f[:, 2])])


def lab_to_srgb_u8(lab):
    """(N, 3) Lab -> (N, 3) uint8 sRGB, clipped and truncated like the pre-v2 engine."""
    lab = np.asarray(lab, dtype=np.float64).reshape(-1, 1, 3)
    if lab.shape[0] == 0:
        return np.zeros((0, 3), np.uint8)
    rgb = lab2rgb(lab).reshape(-1, 3)
    return (np.clip(rgb, 0.0, 1.0) * 255).astype(np.uint8)


def rgb_hex(rgb):
    return "#%02x%02x%02x" % tuple(int(v) for v in rgb)


# --------------------------------------------------------------------------------------
# Unique-color histogram
# --------------------------------------------------------------------------------------

_LUT_MIN_PIXELS = 1_500_000  # above this, a 2^24 lookup table beats sorting


def pack_rgb(rgb_flat):
    """(N, 3) uint8 -> (N,) int32 codes 0xRRGGBB (built in place: one int32 array, no temporaries)."""
    rgb_flat = np.asarray(rgb_flat).reshape(-1, 3)
    codes = rgb_flat[:, 0].astype(np.int32)
    codes <<= 8
    codes |= rgb_flat[:, 1]
    codes <<= 8
    codes |= rgb_flat[:, 2]
    return codes


def unpack_rgb(codes):
    codes = np.asarray(codes, dtype=np.int64)
    return np.column_stack([(codes >> 16) & 255, (codes >> 8) & 255, codes & 255]).astype(np.uint8)


@dataclass
class ColorHistogram:
    colors: np.ndarray            # (n, 3) uint8, sorted by RGB code
    counts: np.ndarray            # (n,) int64 pixels per color
    inverse: Optional[np.ndarray]  # (N,) int32: color index of every input pixel

    @property
    def total(self):
        return int(self.counts.sum())


def color_histogram(rgb_flat, keep_inverse=True):
    """Unique colors of (N, 3) uint8 pixels, their counts and (optionally) each pixel's color index."""
    codes = pack_rgb(rgb_flat)
    if codes.size >= _LUT_MIN_PIXELS:
        full = np.bincount(codes, minlength=1 << 24)
        uniq = np.flatnonzero(full)
        counts = full[uniq].astype(np.int64)
        del full
        inverse = None
        if keep_inverse:
            lut = np.empty(1 << 24, np.int32)
            lut[uniq] = np.arange(uniq.size, dtype=np.int32)
            # Look the codes up in place: the code array becomes the index array
            np.take(lut, codes, out=codes)
            inverse = codes
    else:
        if keep_inverse:
            uniq, inverse, counts = np.unique(codes, return_inverse=True, return_counts=True)
            inverse = inverse.astype(np.int32).ravel()
        else:
            uniq, counts = np.unique(codes, return_counts=True)
            inverse = None
        counts = counts.astype(np.int64)
    return ColorHistogram(unpack_rgb(uniq), counts, inverse)


# --------------------------------------------------------------------------------------
# Binning
# --------------------------------------------------------------------------------------

def bin_names(n):
    """A, B, ..., Z, A1, B1, ... (the pre-v2 bin naming)."""
    return np.array([chr(ord("A") + i % 26) + ("" if i < 26 else str(i // 26)) for i in range(n)])


@dataclass
class Bins:
    """Pixels grouped by (achromatic flag, round(a*/step), round(b*/step))."""
    keys: np.ndarray          # (n, 3) int32: achromatic flag, a bin, b bin (sorted like np.unique(axis=0))
    counts: np.ndarray        # (n,) int64
    L: np.ndarray             # (n,) float64 mean L* of the bin's pixels
    a: np.ndarray
    b: np.ndarray
    C: np.ndarray             # chroma of the mean a*, b*
    rgb: np.ndarray           # (n, 3) uint8
    is_achro: np.ndarray      # (n,) bool
    color_to_bin: np.ndarray  # (n_colors,) int32
    names: np.ndarray = None

    def __post_init__(self):
        if self.names is None:
            self.names = bin_names(len(self.counts))

    @property
    def n(self):
        return len(self.counts)

    @property
    def lab(self):
        return np.column_stack([self.L, self.a, self.b])


_OFF = 1 << 20  # offset that keeps bin indices of any ab_step >= 0.001 non-negative in 21 bits


def make_bins(colors_lab, color_counts, L_thresh, C_thresh, ab_step):
    """Bins the unique colors (Lab values + pixel counts) exactly like the pre-v2 engine binned pixels."""
    L, a, b = colors_lab[:, 0], colors_lab[:, 1], colors_lab[:, 2]
    C = np.hypot(a, b)
    achro = (L < L_thresh) | (C < C_thresh)
    step = max(ab_step, 0.001)
    a_bin = np.round(a / step).astype(np.int64)
    b_bin = np.round(b / step).astype(np.int64)
    # One int64 per color whose numeric order is the lexicographic order of (flag, a_bin, b_bin)
    packed = (achro.astype(np.int64) << 42) | ((a_bin + _OFF) << 21) | (b_bin + _OFF)
    ukeys, color_to_bin = np.unique(packed, return_inverse=True)
    color_to_bin = color_to_bin.astype(np.int32).ravel()
    n = ukeys.size
    w = color_counts.astype(np.float64)
    counts = np.bincount(color_to_bin, weights=w, minlength=n).round().astype(np.int64)
    safe = np.maximum(counts, 1)
    mL = np.bincount(color_to_bin, weights=w * L, minlength=n) / safe
    ma = np.bincount(color_to_bin, weights=w * a, minlength=n) / safe
    mb = np.bincount(color_to_bin, weights=w * b, minlength=n) / safe
    keys = np.column_stack([ukeys >> 42, ((ukeys >> 21) & ((1 << 21) - 1)) - _OFF,
                            (ukeys & ((1 << 21) - 1)) - _OFF]).astype(np.int32)
    lab = np.column_stack([mL, ma, mb])
    return Bins(keys=keys, counts=counts, L=mL, a=ma, b=mb, C=np.hypot(ma, mb), rgb=lab_to_srgb_u8(lab),
                is_achro=keys[:, 0] == 1, color_to_bin=color_to_bin)


# --------------------------------------------------------------------------------------
# Clustering
# --------------------------------------------------------------------------------------

def bin_features(bins, weights, scaled_weights=False):
    """Feature matrix for k-means: the selected Lab features of every bin, standardized.

    Each feature with a weight > 0 is used. As in the pre-v2 engine the columns are
    standardized after weighting, so a positive weight only switches a feature on;
    with scaled_weights=True the weight also scales the standardized column.
    """
    cols, used = [], []
    for name in FEATURES:
        w = float(weights.get(name, 0.0))
        if w <= 0:
            continue
        if name == "h":
            col = np.arctan2(bins.b, bins.a) * w * 10.0
        else:
            col = getattr(bins, name) * w
        cols.append(col)
        used.append((name, w))
    if not cols:
        raise ValueError("No features selected for clustering.")
    X = np.column_stack(cols)
    mu = X.mean(axis=0)
    std = X.std(axis=0) + 1e-8
    Xn = (X - mu) / std
    if scaled_weights:
        Xn = Xn * np.array([w for _, w in used])
    return Xn, used


@dataclass
class Cluster:
    index: int
    label: str              # "C1", "C2", ...
    count: int              # pixels
    percent: float          # of all analyzed pixels
    rgb: tuple              # center as sRGB (count-weighted mean of the bin colors, as before v2)
    lab: tuple              # center as CIELab (mean Lab of the cluster's pixels)
    bins: np.ndarray        # member bin indices
    name: str = ""          # human color name, filled in by flaca.names
    munsell: str = ""       # approximate Munsell notation

    @property
    def hex(self):
        return rgb_hex(self.rgb)


@dataclass
class ColorResult:
    k_requested: int
    clusters: List[Cluster]
    bins: Bins
    bin_labels: np.ndarray        # (n_bins,) cluster index of every bin
    color_labels: np.ndarray      # (n_colors,) cluster index of every unique color
    total: int                    # analyzed pixels
    features: list = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    @property
    def k(self):
        return len(self.clusters)


@dataclass
class KMeansFit:
    labels: np.ndarray      # (n_bins,) int32 cluster of every bin
    k: int                  # clusters actually used (can be below the requested k)
    features: list          # [(feature name, weight), ...]
    notes: List[str]        # messages for the user
    centers: np.ndarray     # cluster centers in the standardized feature space


def cluster_bins(bins, k, weights, seed=42, n_init=10, scaled_weights=False):
    """Weighted k-means on the bins (each bin weighted by its pixel count).

    n_init=10 is part of the method: with fewer restarts k-means often settles
    in a different local optimum (see the README's working-resolution study).
    """
    X, used = bin_features(bins, weights, scaled_weights)
    notes = []
    k_eff = k
    if bins.n < k:
        k_eff = max(1, bins.n)
        notes.append(f"The image has only {bins.n} distinct color bin{'s' if bins.n != 1 else ''}, "
                     f"so {k_eff} color group{'s are' if k_eff != 1 else ' is'} used instead of {k}.")
    km = KMeans(n_clusters=k_eff, random_state=seed, n_init=n_init)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        labels = km.fit_predict(X, sample_weight=bins.counts)
    if any("distinct clusters" in str(c.message) for c in caught):
        empty = k_eff - len(np.unique(labels))
        notes.append(f"{empty} of the {k_eff} color groups came out empty: the image has fewer "
                     "clearly different colors than requested.")
    return KMeansFit(labels.astype(np.int32), k_eff, used, notes, km.cluster_centers_)


def build_clusters(bins, labels, k_eff, total):
    clusters = []
    for k in range(k_eff):
        members = np.flatnonzero(labels == k)
        count = int(bins.counts[members].sum())
        if count > 0:
            w = bins.counts[members].astype(np.float64)
            rgb = (np.sum(bins.rgb[members].astype(np.float64) * w[:, None], axis=0) / count).astype(np.uint8)
            lab = tuple(float(v) for v in (bins.lab[members] * w[:, None]).sum(axis=0) / count)
        else:
            rgb, lab = np.zeros(3, np.uint8), (0.0, 0.0, 0.0)
        clusters.append(Cluster(index=k, label=f"C{k + 1}", count=count,
                                percent=(count / total) * 100 if total else 0.0,
                                rgb=tuple(int(v) for v in rgb), lab=lab, bins=members))
    return clusters


def analyze_histogram(hist, params, n_init=10, scaled_weights=False):
    """Bins + k-means for a color histogram. `params` is a flaca.params.ColorParams."""
    if hist.total == 0:
        raise ValueError("The provided image/mask contains no valid visible pixels to analyze.")
    lab = srgb_to_lab(hist.colors)
    bins = make_bins(lab, hist.counts, params.L_thresh, params.C_thresh, params.ab_step)
    fit = cluster_bins(bins, params.k, params.weights, params.random_seed, n_init=n_init,
                       scaled_weights=scaled_weights)
    clusters = build_clusters(bins, fit.labels, fit.k, hist.total)
    return ColorResult(k_requested=params.k, clusters=clusters, bins=bins, bin_labels=fit.labels,
                       color_labels=fit.labels[bins.color_to_bin], total=hist.total, features=fit.features,
                       warnings=fit.notes)


def recount(result, pixel_labels, valid=None):
    """Re-derives cluster counts and percentages from a (possibly edited) per-pixel label array."""
    lab = pixel_labels if valid is None else pixel_labels[valid]
    lab = lab[lab < 250]
    counts = np.bincount(lab, minlength=result.k)[:result.k]
    total = int(counts.sum())
    for c in result.clusters:
        c.count = int(counts[c.index])
        c.percent = (c.count / total) * 100 if total else 0.0
    result.total = total
    return result
