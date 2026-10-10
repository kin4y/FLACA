"""Automatic object/background segmentation and object shape measurements.

detect_object() finds the photographed object without any model download:

1. Background model: median Lab color of a strip along the image border
   (outer 5 %), and how much the border varies (median absolute deviation).
2. Every pixel's Lab distance to that background color.
3. GrabCut, initialized from a rectangle 3 % inside the image edges and the
   distance map: pixels very close to the background color are definite
   background, clearly different ones probable foreground. Runs at <= 1 MP.
4. Cleanup: morphological open/close, keep the largest connected component
   (optionally every component over 2 % of the image), fill holes.
5. The mask plus an editable outline polygon (findContours + approxPolyDP)
   in the coordinates of the original image.
"""
from dataclasses import dataclass, field
from typing import List, Optional

import cv2
import numpy as np

from .color import srgb_to_lab
from .io import fit_size, resize_mask, resize_rgb

DETECT_MP = 0.6     # GrabCut resolution (accuracy is flat between 0.25 and 1 MP, time is not)
BORDER_FRAC = 0.05
INSET_FRAC = 0.03
MIN_OTHER_FRAC = 0.02
GRABCUT_SEED = 20250


@dataclass
class Detection:
    mask: np.ndarray              # (h, w) bool at detection resolution
    polygons: List[list]          # outlines in original-image pixel coordinates [[x, y], ...]
    scale: float                  # detection size / original size
    method: str                   # "grabcut", "alpha", "none", "smart", "polygon"
    coverage: float               # object share of the image (0..1)
    confidence: str               # "high", "medium", "low"
    message: str = ""             # explanation for the user
    background_lab: Optional[list] = None
    n_objects: int = 0
    color_maps: Optional[tuple] = field(default=None, repr=False)  # local (object, background) Lab maps

    def full_mask(self, size, rgb=None):
        """The mask at another resolution (w, h), with smooth edges. With the full-size
        photo `rgb`, the outline is refined pixel by pixel (see refine_edges)."""
        m = smooth_resize_mask(self.mask, size)
        if rgb is not None and self.color_maps is not None and size[0] > self.mask.shape[1]:
            m = refine_edges(rgb, m, *self.color_maps, radius=int(np.ceil(1.5 * size[0] / self.mask.shape[1])))
        return m

    def to_json(self):
        return {"polygons": self.polygons, "method": self.method, "coverage": round(self.coverage, 4),
                "confidence": self.confidence, "message": self.message, "n_objects": self.n_objects,
                "background_lab": self.background_lab}


def smooth_resize_mask(mask, size):
    if (mask.shape[1], mask.shape[0]) == tuple(size):
        return mask.astype(bool)
    if size[0] < mask.shape[1]:
        return resize_mask(mask, size)
    # Upscaling: blur the 0/255 mask a little so the edges do not come out as staircases
    m = cv2.GaussianBlur(mask.astype(np.uint8) * 255, (0, 0), 0.7)
    return cv2.resize(m, size, interpolation=cv2.INTER_LINEAR) >= 128


def _border_strip(h, w, frac=BORDER_FRAC):
    b = max(2, int(round(min(h, w) * frac)))
    strip = np.zeros((h, w), bool)
    strip[:b, :] = strip[-b:, :] = True
    strip[:, :b] = strip[:, -b:] = True
    return strip


def background_model(lab, frac=BORDER_FRAC):
    """(median Lab of the border strip, spread of the border's distance to it)."""
    h, w = lab.shape[:2]
    border = lab[_border_strip(h, w, frac)]
    med = np.median(border, axis=0)
    d = np.linalg.norm(border - med, axis=1)
    return med, float(np.median(d) * 1.4826 + 1e-6)


def local_color_maps(lab, mask, sigma=4.0):
    """Typical object and background colors around every pixel (normalized blur)."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    inner = (cv2.erode(mask.astype(np.uint8), k) > 0).astype(np.float32)
    outer = (cv2.dilate(mask.astype(np.uint8), k) == 0).astype(np.float32)
    maps = []
    for w in (inner, outer):
        den = cv2.GaussianBlur(w, (0, 0), sigma) + 1e-6
        num = cv2.GaussianBlur(lab * w[..., None], (0, 0), sigma)
        maps.append(num / den[..., None])
    return maps[0], maps[1]


def refine_edges(rgb, mask, obj_map, bg_map, radius=3, margin=0.7):
    """Re-decides the pixels within `radius` of the outline from their own color.

    The mask comes from a downscaled photo, so its outline is only accurate to a few
    full-resolution pixels. A pixel in that thin band moves to the object (or the
    background) when its Lab color is clearly closer (by `margin`) to the object's
    (background's) local color; otherwise the upscaled mask decides.
    """
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    m8 = mask.astype(np.uint8)
    band = (cv2.dilate(m8, k) > 0) & ~(cv2.erode(m8, k) > 0)
    ys, xs = np.nonzero(band)
    if len(ys) == 0:
        return mask
    sy, sx = obj_map.shape[0] / mask.shape[0], obj_map.shape[1] / mask.shape[1]
    yd = np.clip(((ys + 0.5) * sy).astype(np.int32), 0, obj_map.shape[0] - 1)
    xd = np.clip(((xs + 0.5) * sx).astype(np.int32), 0, obj_map.shape[1] - 1)
    lab = srgb_to_lab(rgb[ys, xs]).astype(np.float32)
    d_obj = np.linalg.norm(lab - obj_map[yd, xd], axis=1)
    d_bg = np.linalg.norm(lab - bg_map[yd, xd], axis=1)
    new = mask[ys, xs].copy()
    new[d_obj < margin * d_bg] = True
    new[d_bg < margin * d_obj] = False
    out = mask.copy()
    out[ys, xs] = new
    out = cv2.morphologyEx(out.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
    return fill_holes(out)


def bridge_parts(mask, components_mask, main_label, labels, stats, max_gap):
    """Joins parts of one object that a background-colored band split apart."""
    main = labels == main_label
    dist = cv2.distanceTransform((~main).astype(np.uint8), cv2.DIST_L2, 3)
    main_area = stats[main_label, cv2.CC_STAT_AREA]
    joined, gap = [], 0.0
    for i in range(1, len(stats)):
        if i == main_label or stats[i, cv2.CC_STAT_AREA] < 0.1 * main_area:
            continue
        d = float(dist[labels == i].min())
        if d <= max_gap:
            joined.append(i)
            gap = max(gap, d)
    if not joined:
        return main, 0
    union = main | np.isin(labels, joined)
    k = int(2 * np.ceil(gap) + 3)
    closed = cv2.morphologyEx(union.astype(np.uint8), cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))).astype(bool)
    return fill_holes(closed), len(joined)


def fill_holes(mask):
    m = mask.astype(np.uint8)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = np.zeros_like(m)
    cv2.drawContours(out, contours, -1, 1, thickness=cv2.FILLED)
    return out.astype(bool)


def keep_components(mask, multi=False, min_frac=MIN_OTHER_FRAC):
    """Largest connected component, plus (multi=True) all others above min_frac of the image."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return np.zeros_like(mask, bool), 0
    areas = stats[1:, cv2.CC_STAT_AREA]
    order = np.argsort(areas)[::-1] + 1
    keep = [order[0]]
    if multi:
        limit = min_frac * mask.size
        keep += [i for i in order[1:] if stats[i, cv2.CC_STAT_AREA] >= limit]
    return np.isin(lab, keep), len(keep)


def mask_polygons(mask, scale=1.0, epsilon_frac=0.002, min_points=3):
    """Outer contours of a mask as polygons in original-image coordinates."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    polys = []
    for c in sorted(contours, key=cv2.contourArea, reverse=True):
        if cv2.contourArea(c) < 4:
            continue
        eps = max(0.7, epsilon_frac * cv2.arcLength(c, True))
        approx = cv2.approxPolyDP(c, eps, True).reshape(-1, 2).astype(np.float64)
        if len(approx) < min_points:
            continue
        # contour points are pixel centers: +0.5 maps them to the original image's pixel grid
        pts = (approx + 0.5) / scale
        polys.append([[round(float(x), 1), round(float(y), 1)] for x, y in pts])
    return polys


def detect_object(rgb, alpha=None, multi=False, max_mp=DETECT_MP, iterations=4):
    """Finds the object in an RGB photo. With an alpha channel the alpha is the answer."""
    H, W = rgb.shape[:2]
    if alpha is not None and (alpha == 0).any():
        (w, h), s = fit_size(W, H, max_mp)
        mask = resize_mask(alpha > 0, (w, h))
        polys = mask_polygons(mask, s)
        return Detection(mask, polys, s, "alpha", float(mask.mean()), "high",
                         "The image is already cut out: its transparent background is used.",
                         n_objects=len(polys))

    (w, h), s = fit_size(W, H, max_mp)
    small = resize_rgb(rgb, (w, h))
    lab = srgb_to_lab(small.reshape(-1, 3)).reshape(h, w, 3).astype(np.float32)
    bg, spread = background_model(lab)
    dist = np.linalg.norm(lab - bg.astype(np.float32), axis=2)

    # Thresholds relative to how uniform the background is
    sure_bg = max(3.0, 1.5 * spread)
    likely_fg = max(18.0, 4.0 * spread)

    gc = np.full((h, w), cv2.GC_PR_BGD, np.uint8)
    ix, iy = max(1, int(round(w * INSET_FRAC))), max(1, int(round(h * INSET_FRAC)))
    inner = np.zeros((h, w), bool)
    inner[iy:h - iy, ix:w - ix] = True
    gc[~inner] = cv2.GC_BGD
    gc[inner & (dist > likely_fg)] = cv2.GC_PR_FGD
    gc[inner & (dist < sure_bg)] = cv2.GC_BGD

    fg_seed = gc == cv2.GC_PR_FGD
    if fg_seed.sum() < 0.002 * h * w:
        empty = np.zeros((h, w), bool)
        return Detection(empty, [], s, "none", 0.0, "low",
                         "No object stands out from the background. The whole image will be analyzed.",
                         background_lab=[round(float(v), 2) for v in bg])
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    try:
        # GrabCut seeds its color models with k-means on OpenCV's random generator (one per thread,
        # advanced by every earlier call): a fixed seed makes the same photo give the same outline
        cv2.setRNGSeed(GRABCUT_SEED)
        cv2.grabCut(small, gc, None, bgd, fgd, iterations, cv2.GC_INIT_WITH_MASK)
        mask = (gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)
    except cv2.error:  # e.g. one class has too few pixels for its color model
        mask = fg_seed

    k = max(3, int(round(min(h, w) * 0.006)) | 1)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    m = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, ker)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, ker)
    n_cc, cc, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    bridged = others = 0
    if n_cc > 1 and not multi:
        main_label = int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) + 1
        mask, bridged = bridge_parts(m, m, main_label, cc, stats, max_gap=0.03 * np.hypot(h, w))
        n_obj = 1
        others = int(sum(1 for i in range(1, n_cc) if stats[i, cv2.CC_STAT_AREA] >= MIN_OTHER_FRAC * h * w)) - 1 - bridged
    else:
        mask, n_obj = keep_components(m.astype(bool), multi=multi)
    mask = fill_holes(mask)
    coverage = float(mask.mean())
    polys = mask_polygons(mask, s)
    color_maps = local_color_maps(lab, mask) if mask.any() else None

    # How sure are we?
    bg_list = [round(float(v), 2) for v in bg]
    if n_obj == 0 or coverage < 0.01:
        return Detection(np.zeros((h, w), bool), [], s, "none", 0.0, "low",
                         "No object stands out from the background. The whole image will be analyzed.",
                         background_lab=bg_list)
    contrast = float(np.median(dist[mask])) / (sure_bg + 1e-6)
    notes = []
    if coverage > 0.95:
        conf = "low"
        notes.append("The object seems to fill the whole image. Please check the outline.")
    elif spread > 12 or contrast < 3:
        conf = "medium"
        notes.append("The background is uneven or similar to the object. Please check the outline.")
    else:
        conf = "high"
        notes.append("Object found.")
    if bridged:
        conf = "medium" if conf == "high" else conf
        notes.append("Parts of the object looked like the background and were joined; please check the outline.")
    if others > 0:
        what = "them" if others > 1 else "it"
        notes.append(f"{others} more object{'s' if others > 1 else ''} found; switch on "
                     f"\u201cSeveral objects\u201d to include {what}.")
    return Detection(mask, polys, s, "grabcut", coverage, conf, " ".join(notes), background_lab=bg_list,
                     n_objects=n_obj, color_maps=color_maps)


# --------------------------------------------------------------------------------------
# Shape descriptors
# --------------------------------------------------------------------------------------

def shape_descriptors(mask, px_per_mm=None, pixel_scale=1.0):
    """Measurements of the object in `mask` (bool).

    pixel_scale: original pixels per mask pixel (mask at a lower resolution than the
    photo). px_per_mm: optional scale in original pixels per millimeter.
    """
    m = mask.astype(np.uint8)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    area_px = float(np.count_nonzero(m)) * pixel_scale ** 2
    # The pixel staircase overestimates the length of curved outlines by ~6 %: measure the
    # perimeter on the outline simplified to 1 px tolerance instead
    perim = sum(cv2.arcLength(cv2.approxPolyDP(c, 1.0, True), True) for c in contours) * pixel_scale
    pts = np.vstack(contours).reshape(-1, 2)
    x, y, w, h = cv2.boundingRect(pts)
    hull = cv2.convexHull(pts)
    hull_area = cv2.contourArea(hull) * pixel_scale ** 2
    contour_area = sum(cv2.contourArea(c) for c in contours) * pixel_scale ** 2
    hull_perim = cv2.arcLength(hull, True) * pixel_scale
    rect = cv2.minAreaRect(pts.astype(np.float32))
    (rw, rh) = rect[1]
    longest, shortest = max(rw, rh) * pixel_scale, min(rw, rh) * pixel_scale
    if len(pts) >= 5:
        (_, _), (ma, MA), angle = cv2.fitEllipse(pts.astype(np.float32))
        orientation = float(angle)  # degrees, of the ellipse's major axis from the image's vertical
    else:
        orientation = 0.0
    eq_diam = float(np.sqrt(4 * area_px / np.pi))
    out = {
        "objects": len(contours),
        "area_px": round(area_px, 1),
        "perimeter_px": round(perim, 1),
        "bbox_px": [int(x * pixel_scale), int(y * pixel_scale), int(w * pixel_scale), int(h * pixel_scale)],
        "length_px": round(longest, 1),
        "width_px": round(shortest, 1),
        "aspect_ratio": round(longest / shortest, 3) if shortest > 0 else None,
        "circularity": round(4 * np.pi * contour_area / perim ** 2, 4) if perim > 0 else None,
        "solidity": round(contour_area / hull_area, 4) if hull_area > 0 else None,
        "convexity": round(hull_perim / perim, 4) if perim > 0 else None,
        "equivalent_diameter_px": round(eq_diam, 1),
        "orientation_deg": round(orientation, 1),
    }
    if px_per_mm:
        mm = 1.0 / px_per_mm
        out.update({
            "area_cm2": round(area_px * mm * mm / 100.0, 3),
            "perimeter_mm": round(perim * mm, 2),
            "length_mm": round(longest * mm, 2),
            "width_mm": round(shortest * mm, 2),
            "equivalent_diameter_mm": round(eq_diam * mm, 2),
        })
    return out
