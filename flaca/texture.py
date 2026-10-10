"""Texture groups: clusters the object's surface by texture instead of color.

Per SLIC superpixel (at <= 1 MP) we compute cheap texture features:
- uniform LBP histograms of the lightness, P=8 at radius 1 and 3 (10 bins each)
- the mean local standard deviation of L* (5 x 5 window)
- the mean gradient energy of L* (log scale)
and group the superpixels with weighted k-means (weight = pixels inside the
object). Features are computed once per image, mask and patch size, and cached.
"""
from dataclasses import dataclass, field
from typing import List

import cv2
import numpy as np
from skimage.feature import local_binary_pattern
from sklearn.cluster import KMeans

from .cache import LRU
from .color import srgb_to_lab
from .io import fit_size, resize_mask, resize_rgb
from .regions import SUPERPIXEL_MP, superpixels

_FEATURES = LRU(4)


@dataclass
class TextureFeatures:
    sp: np.ndarray          # (h, w) int32 superpixel id, -1 outside the object
    ids: np.ndarray         # superpixel ids that have features
    X: np.ndarray           # (n, 22) feature rows
    weights: np.ndarray     # pixels of each superpixel inside the object
    roughness: np.ndarray   # mean gradient energy per superpixel (for naming)
    scale: float            # working / original


@dataclass
class TextureResult:
    k: int
    groups: List[dict]               # per group: index, label, roughness, percent
    labels_small: np.ndarray         # (h, w) uint8 group per working-resolution pixel, 255 outside
    cross: List[List[int]] = field(default_factory=list)  # pixels per (color cluster, texture group)


def _local_std(L, k=5):
    m = cv2.blur(L, (k, k))
    m2 = cv2.blur(L * L, (k, k))
    return np.sqrt(np.maximum(m2 - m * m, 0))


def texture_features(rgb, region, size, key=None):
    if key is not None:
        hit = _FEATURES.get(key)
        if hit is not None:
            return hit
    (w, h), s = fit_size(rgb.shape[1], rgb.shape[0], SUPERPIXEL_MP)
    small = resize_rgb(rgb, (w, h))
    mask = resize_mask(region, (w, h))
    L = srgb_to_lab(small.reshape(-1, 3))[:, 0].astype(np.float32).reshape(h, w)
    gray = np.clip(L * 2.55, 0, 255).astype(np.uint8)
    lbp1 = local_binary_pattern(gray, 8, 1, "uniform").astype(np.int32)
    lbp3 = local_binary_pattern(gray, 8, 3, "uniform").astype(np.int32)
    lstd = _local_std(L)
    gx = cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3)
    genergy = np.log1p(gx * gx + gy * gy)

    sp, _ = superpixels(rgb, size)
    if sp.shape != (h, w):
        sp = cv2.resize(sp, (w, h), interpolation=cv2.INTER_NEAREST)
    sp = np.where(mask, sp, -1)
    flat = sp.ravel()
    inside = flat >= 0
    ids, inv, counts = np.unique(flat[inside], return_inverse=True, return_counts=True)
    n = len(ids)
    feats = np.zeros((n, 22), np.float64)
    for b in range(10):
        feats[:, b] = np.bincount(inv, weights=(lbp1.ravel()[inside] == b), minlength=n)
        feats[:, 10 + b] = np.bincount(inv, weights=(lbp3.ravel()[inside] == b), minlength=n)
    feats[:, :20] /= counts[:, None]
    feats[:, 20] = np.bincount(inv, weights=lstd.ravel()[inside], minlength=n) / counts
    rough = np.bincount(inv, weights=genergy.ravel()[inside], minlength=n) / counts
    feats[:, 21] = rough
    # Remap superpixel ids to 0..n-1 inside the object
    sp_compact = np.full(flat.shape, -1, np.int32)
    sp_compact[inside] = inv
    out = TextureFeatures(sp_compact.reshape(h, w), np.arange(n), feats, counts.astype(np.float64), rough, s)
    if key is not None:
        _FEATURES.put(key, out)
    return out


def texture_groups(tf, k=3, seed=42):
    """Groups the superpixels; groups are numbered from smoothest to roughest."""
    n = len(tf.ids)
    if n == 0:
        return None
    k = max(1, min(k, n))
    X = tf.X
    mu, sd = X.mean(axis=0), X.std(axis=0) + 1e-8
    Xn = (X - mu) / sd
    km = KMeans(n_clusters=k, random_state=seed, n_init=10)
    lab = km.fit_predict(Xn, sample_weight=tf.weights)
    # order groups by roughness so the numbering means something
    rough = np.array([np.average(tf.roughness[lab == g], weights=tf.weights[lab == g]) if (lab == g).any() else 0
                      for g in range(k)])
    order = np.argsort(rough)
    rank = np.empty(k, np.int32)
    rank[order] = np.arange(k)
    lab = rank[lab]
    rough = rough[order]
    names = _group_names(k)
    sp = tf.sp
    labels_small = np.full(sp.shape, 255, np.uint8)
    inside = sp >= 0
    labels_small[inside] = lab[sp[inside]].astype(np.uint8)
    total = tf.weights.sum()
    groups = [{"index": g, "label": f"T{g + 1}", "name": names[g], "roughness": round(float(rough[g]), 3),
               "percent": float(tf.weights[lab == g].sum() / total * 100)} for g in range(k)]
    return TextureResult(k=k, groups=groups, labels_small=labels_small)


def _group_names(k):
    if k == 1:
        return ["uniform"]
    if k == 2:
        return ["smoother", "rougher"]
    if k == 3:
        return ["smooth", "medium", "rough"]
    return ["smoothest"] + [f"level {i}" for i in range(2, k)] + ["roughest"]


def cross_table(color_labels, texture_small, k_color, k_texture):
    """Pixels per (color cluster, texture group) at the color label map's resolution."""
    H, W = color_labels.shape
    tex = cv2.resize(texture_small, (W, H), interpolation=cv2.INTER_NEAREST)
    ok = (color_labels < 250) & (tex < 250)
    key = color_labels[ok].astype(np.int64) * k_texture + tex[ok]
    return np.bincount(key, minlength=k_color * k_texture).reshape(k_color, k_texture).tolist()
