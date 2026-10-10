"""Suggests a number of color groups (k).

k-means runs for k = 2..10 on the color bins (cheap: bins << pixels). Each k
gets a silhouette score weighted by the bins' pixel counts (computed on the
most populated bins), and the weighted inertia curve gives an elbow. The
elbow sets the scale and the silhouette decides locally: the suggestion is the
best-scoring k among elbow - 1, elbow and elbow + 1. (The weighted silhouette
alone nearly always prefers k = 2 on photos, because the dominant color
outweighs the rest; that is coarser than what people see.)
"""
import numpy as np
from sklearn.cluster import KMeans

from .color import bin_features

SAMPLE_BINS = 1500


def weighted_silhouette(X, labels, w):
    """Silhouette with every point weighted by w (its pixel count)."""
    k = labels.max() + 1
    if k < 2:
        return 0.0
    D = np.sqrt(np.maximum(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1), 0))
    onehot = np.zeros((len(X), k))
    onehot[np.arange(len(X)), labels] = w
    sums = D @ onehot                     # weighted distance sums to every cluster
    weight = onehot.sum(axis=0)           # total weight per cluster
    own = labels
    own_w = weight[own] - w               # exclude the point itself
    a = np.where(own_w > 0, sums[np.arange(len(X)), own] / np.maximum(own_w, 1e-12), 0.0)
    other = sums / np.maximum(weight, 1e-12)
    other[:, weight <= 0] = np.inf        # clusters without members in this sample
    other[np.arange(len(X)), own] = np.inf
    b = other.min(axis=1)
    if not np.isfinite(b).all():          # fewer than two clusters are present in the sample
        return 0.0
    s = np.where(own_w > 0, (b - a) / np.maximum(np.maximum(a, b), 1e-12), 0.0)
    return float((s * w).sum() / w.sum())


def elbow(ks, inertia):
    """k with the largest distance below the line from the first to the last point (normalized curve)."""
    ks, y = np.asarray(ks, float), np.asarray(inertia, float)
    if len(ks) < 3 or y[0] <= y[-1]:
        return int(ks[0])
    xn = (ks - ks[0]) / (ks[-1] - ks[0])
    yn = (y - y[-1]) / (y[0] - y[-1])
    return int(ks[np.argmax((1 - xn) - yn)])


def suggest_k(bins, weights, seed=42, k_min=2, k_max=10):
    """{'k': suggestion, 'curve': [{'k', 'silhouette', 'inertia'}], 'elbow': k, 'best_silhouette': k}."""
    X, _ = bin_features(bins, weights)
    w = bins.counts.astype(np.float64)
    k_max = int(min(k_max, bins.n))
    if k_max < k_min:
        return {"k": max(1, bins.n), "curve": [], "elbow": None, "best_silhouette": None}
    top = np.argsort(w)[::-1][:SAMPLE_BINS]
    curve = []
    for k in range(k_min, k_max + 1):
        km = KMeans(n_clusters=k, random_state=seed, n_init=4).fit(X, sample_weight=w)
        sil = weighted_silhouette(X[top], km.labels_[top], w[top])
        curve.append({"k": k, "silhouette": round(sil, 4), "inertia": float(km.inertia_)})
    ks = [c["k"] for c in curve]
    sils = {c["k"]: c["silhouette"] for c in curve}
    best = max(ks, key=lambda k: sils[k])
    el = elbow(ks, [c["inertia"] for c in curve])
    pick = max([k for k in (el - 1, el, el + 1) if k in sils], key=lambda k: sils[k])
    return {"k": int(pick), "curve": curve, "elbow": int(el), "best_silhouette": int(best)}
