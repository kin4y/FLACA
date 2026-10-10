"""Annotator engine: image adjustments, color-similarity maps and layers.

The user picks a target color; every pixel whose weighted Lab distance to it is
within the tolerance is selected. Selections are saved into named layers
(categories) made of toggleable sub-selections.
"""
import cv2
import numpy as np
from PIL import Image, ImageEnhance

from .color import srgb_to_lab

MAX_SIDE = 1000  # the annotator works on a copy whose longer side is at most this

ADJ_DEFAULTS = {"bri": 1.0, "con": 1.0, "sat": 1.0, "hue": 0.0, "gam": 1.0, "sha": 1.0,
                "blu": 0.0, "tem": 0.0, "tin": 0.0, "den": 0.0}


def clean_adjustments(adjs):
    """Known adjustment keys as floats, defaults for missing or invalid values."""
    out = {}
    for k, default in ADJ_DEFAULTS.items():
        try:
            out[k] = float((adjs or {}).get(k, default))
        except (TypeError, ValueError):
            out[k] = default
    return out


def working_copy(img):
    """RGB uint8 array of a PIL image, downscaled so the longer side is <= MAX_SIDE."""
    img = img.convert("RGB")
    if max(img.size) > MAX_SIDE:
        img.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
    return np.asarray(img).copy()


def apply_adjustments(arr, adjs):
    """Brightness, contrast, saturation, hue, gamma, blur, temperature/tint, denoise (in that order)."""
    adjs = clean_adjustments(adjs)
    img = Image.fromarray(arr)
    img = ImageEnhance.Brightness(img).enhance(adjs["bri"])
    img = ImageEnhance.Contrast(img).enhance(adjs["con"])
    img = ImageEnhance.Color(img).enhance(adjs["sat"])

    cv_img = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    if adjs["hue"] != 0:
        hsv = cv2.cvtColor(cv_img, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 0] = (hsv[:, :, 0] + adjs["hue"]) % 180
        cv_img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    if adjs["gam"] != 1.0:
        table = np.array([((i / 255.0) ** (1.0 / adjs["gam"])) * 255 for i in np.arange(0, 256)]).astype("uint8")
        cv_img = cv2.LUT(cv_img, table)
    if adjs["blu"] > 0:
        k = int(adjs["blu"]) * 2 + 1
        cv_img = cv2.GaussianBlur(cv_img, (k, k), 0)
    if adjs["tem"] != 0 or adjs["tin"] != 0:
        b, g, r = cv2.split(cv_img.astype(np.float32))
        r += adjs["tem"]
        b -= adjs["tem"]
        g += adjs["tin"]
        cv_img = cv2.merge([np.clip(b, 0, 255), np.clip(g, 0, 255), np.clip(r, 0, 255)]).astype(np.uint8)
    if adjs["den"] > 0:
        cv_img = cv2.fastNlMeansDenoisingColored(cv_img, None, adjs["den"], adjs["den"], 7, 21)
    return cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)


def image_lab(rgb):
    """(H, W, 3) uint8 -> (H, W, 3) float32 Lab."""
    return srgb_to_lab(rgb.reshape(-1, 3)).astype(np.float32).reshape(rgb.shape)


def hex_to_rgb(hexstr):
    h = str(hexstr).strip().lstrip("#")
    if len(h) != 6:
        raise ValueError(f"Not a color: {hexstr}")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], dtype=np.uint8)


def distance_map(lab, target_rgb, wl=1.0, wa=1.0, wb=1.0):
    """Weighted Euclidean Lab distance of every pixel to the target color."""
    t = srgb_to_lab(np.asarray(target_rgb, np.uint8).reshape(1, 3))[0].astype(np.float32)
    d = lab - t
    return np.sqrt(wl * d[..., 0] ** 2 + wa * d[..., 1] ** 2 + wb * d[..., 2] ** 2)


def render_views(adj_rgb, dist, mask, target_rgb, light=False):
    """The three annotator views: highlight (main canvas), heat map, isolation."""
    if light:
        vis = adj_rgb.copy()
    else:
        vis = (adj_rgb * (0.3 + 0.7 * (np.clip(1.0 - dist / 100, 0, 1) ** 2))[:, :, None]).astype(np.uint8)
        if mask.any():
            edge = mask ^ cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
            vis[edge] = (255, 255, 255)
    p = np.clip(1.0 - dist / 100, 0, 1) ** 3
    heat = (255.0 * (1.0 - p)[:, :, None] + np.asarray(target_rgb, np.float32) * p[:, :, None]).astype(np.uint8)
    iso = np.where(mask[:, :, None], adj_rgb, 255).astype(np.uint8)
    return vis, heat, iso


def sample_color(rgb, x, y, brush):
    """Mean color of a square brush around (x, y), or None outside the image."""
    h, w = rgb.shape[:2]
    half = int(brush) // 2
    reg = rgb[max(0, y - half):min(h, y + half + 1), max(0, x - half):min(w, x + half + 1)]
    if reg.size == 0:
        return None
    return np.mean(reg, axis=(0, 1)).astype(np.uint8)


def composite(layer):
    """Union of a layer's active sub-selections (None if the layer is empty)."""
    comp = None
    for s in layer["subs"]:
        if s.get("active", True):
            comp = s["mask"].copy() if comp is None else (comp | s["mask"])
    return comp
