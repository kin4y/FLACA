"""Polygon cutting: mask an image with polygons, replace the background, crop."""
import numpy as np
import cv2

CROP_PADDING = 10


def parse_color(value, default=(255, 255, 255)):
    """'r,g,b' -> (r, g, b)."""
    try:
        r, g, b = [int(float(x)) for x in str(value).split(",")]
        return tuple(int(np.clip(v, 0, 255)) for v in (r, g, b))
    except (TypeError, ValueError):
        return default


def clean_polygons(polygons):
    """Polygons with at least 3 points as int32 arrays (image pixel coordinates)."""
    out = []
    for poly in polygons or []:
        try:
            pts = np.asarray(poly, dtype=np.float64).reshape(-1, 2)
        except (TypeError, ValueError):
            continue
        if len(pts) >= 3 and np.isfinite(pts).all():
            out.append(pts.astype(np.int32).reshape(-1, 1, 2))
    return out


def fill_union(mask, polygons, value=255):
    """Fills every polygon. One fillPoly call per polygon: a single call with several
    polygons uses the even-odd rule and would cut overlaps out as holes."""
    for p in polygons:
        cv2.fillPoly(mask, [p], value)
    return mask


def polygon_mask(shape, polygons):
    return fill_union(np.zeros(shape[:2], dtype=np.uint8), clean_polygons(polygons))


def cut_polygons(rgb, polygons, background=(255, 255, 255), export_alpha=True, crop_to_poly=False):
    """Returns (H', W', 4) RGBA (alpha = inside) or (H', W', 3) RGB with the background filled."""
    h, w = rgb.shape[:2]
    pts = clean_polygons(polygons)
    mask = fill_union(np.zeros((h, w), dtype=np.uint8), pts)
    if crop_to_poly and pts:
        x, y, w_rect, h_rect = cv2.boundingRect(np.concatenate(pts))
        x, y = max(0, x - CROP_PADDING), max(0, y - CROP_PADDING)
        w_rect = min(w - x, w_rect + 2 * CROP_PADDING)
        h_rect = min(h - y, h_rect + 2 * CROP_PADDING)
        rgb = rgb[y:y + h_rect, x:x + w_rect]
        mask = mask[y:y + h_rect, x:x + w_rect]
    out = np.empty_like(rgb)
    out[:] = background
    inside = mask.astype(bool)
    out[inside] = rgb[inside]
    if export_alpha:
        return np.dstack([out, mask])
    return out
