"""Shape-aware extras for the color analysis (all optional except the statistics).

- exclusions: an edge ring inside the outline, specular glare, deep shadow and
  (on request) every dark/grey pixel can be left out of the percentages; the
  label map marks them with their own codes so the views can show them hatched
- smoothing: relabel each SLIC superpixel by the majority of its pixels
  ("Clean up speckles")
- region statistics per cluster: connected patches, largest patch, mean patch
  size and how spread out the color is over the object
"""
import cv2
import numpy as np
from skimage.segmentation import slic

from .io import fit_size, resize_rgb

# Label codes of pixels that are not counted (cluster indices are < 250)
ACHROMATIC = 251
SHADOW = 252
GLARE = 253
EDGE = 254
NOT_ANALYZED = 255

EXCLUSION_NAMES = {EDGE: "edge ring", GLARE: "glare", SHADOW: "deep shadow", ACHROMATIC: "dark or grey"}

SUPERPIXEL_MP = 1.0


def color_exclusions(lab, params):
    """Exclusion code (0 = keep) for each color, from its Lab value."""
    L, C = lab[:, 0], np.hypot(lab[:, 1], lab[:, 2])
    codes = np.zeros(len(lab), np.uint8)
    if params.exclude_achromatic:
        codes[(L < params.L_thresh) | (C < params.C_thresh)] = ACHROMATIC
    if params.exclude_shadow:
        codes[L < params.shadow_L] = SHADOW
    if params.exclude_glare:
        codes[(L > params.glare_L) & (C < params.glare_C)] = GLARE
    return codes


def edge_ring(valid, width_px):
    """Pixels of `valid` closer than width_px to its outline."""
    if width_px <= 0:
        return np.zeros_like(valid)
    padded = np.pad(valid.astype(np.uint8), 1)  # the image border counts as outline too
    dist = cv2.distanceTransform(padded, cv2.DIST_L2, 3)[1:-1, 1:-1]
    return valid & (dist <= width_px)


def superpixels(rgb, size, max_mp=SUPERPIXEL_MP):
    """SLIC superpixels of about `size` px (at the working resolution) -> (labels, scale).

    SLIC runs on the whole image (its mask option is ~50x slower); superpixels that
    cross the outline are split by the analysis mask later anyway.
    """
    (w, h), s = fit_size(rgb.shape[1], rgb.shape[0], max_mp)
    small = resize_rgb(rgb, (w, h))
    n = max(1, int(w * h / max(size, 2) ** 2))
    sp = slic(small, n_segments=n, compactness=10, start_label=0, max_num_iter=5, enforce_connectivity=True)
    return sp.astype(np.int32), s


def majority_smooth(labels, sp_small, k):
    """Gives every analyzed pixel the most common cluster of its superpixel.

    labels: (H, W) uint8 full-resolution label map (codes >= 250 are left alone).
    sp_small: superpixel ids at a lower resolution, scaled up here.
    """
    H, W = labels.shape
    sp = cv2.resize(sp_small, (W, H), interpolation=cv2.INTER_NEAREST).ravel()
    lab = labels.ravel()
    ok = lab < 250
    n_sp = int(sp_small.max()) + 1
    votes = np.bincount(sp[ok] * k + lab[ok], minlength=n_sp * k).reshape(n_sp, k)
    winner = votes.argmax(axis=1).astype(np.uint8)
    out = lab.copy()
    out[ok] = winner[sp[ok]]
    return out.reshape(H, W)


def region_stats(labels, k, pixel_scale=1.0, min_patch_px=None):
    """Patch statistics per cluster on a (working-resolution) label map.

    k: number of clusters, or an explicit list of the label values to describe.
    pixel_scale: original pixels per label-map pixel (along one axis), so that sizes
    are reported in original pixels. Patches smaller than min_patch_px (label-map
    pixels; default 0.005 % of the analyzed area, at least 3) count as specks.
    """
    values = list(range(k)) if isinstance(k, int) else list(k)
    analyzed = labels < 250
    total = int(analyzed.sum())
    if total == 0:
        return []
    ys, xs = np.nonzero(analyzed)
    cy, cx = ys.mean(), xs.mean()
    obj_rms = np.sqrt(((ys - cy) ** 2 + (xs - cx) ** 2).mean()) + 1e-9
    if min_patch_px is None:
        min_patch_px = max(3, int(round(total * 5e-5)))
    out = []
    a2 = pixel_scale ** 2
    for c in values:
        m = labels == c
        area = int(m.sum())
        if area == 0:
            out.append({"cluster": c, "patches": 0, "specks": 0, "largest_patch_pct": 0.0, "mean_patch_px": 0.0,
                        "spread": 0.0, "pattern": "absent"})
            continue
        n, _, st, _ = cv2.connectedComponentsWithStats(m.view(np.uint8), connectivity=8)
        areas = st[1:, cv2.CC_STAT_AREA]
        big = areas[areas >= min_patch_px]
        yy, xx = np.nonzero(m)
        rms = np.sqrt(((yy - yy.mean()) ** 2 + (xx - xx.mean()) ** 2).mean())
        spread = float(rms / obj_rms)
        largest = float(areas.max() / area)
        if largest >= 0.6:
            pattern = "one main area"
        elif len(big) >= 10 and spread >= 0.7:
            pattern = "scattered spots"
        else:
            pattern = "several patches"
        out.append({"cluster": c, "patches": int(len(big)), "specks": int(len(areas) - len(big)),
                    "largest_patch_pct": round(100 * largest, 2),
                    "mean_patch_px": round(float(big.mean()) * a2, 1) if len(big) else 0.0,
                    "spread": round(spread, 3), "pattern": pattern})
    return out
