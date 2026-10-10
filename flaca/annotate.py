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

# The adjustment sliders of the page (one place for labels, ranges and defaults)
ADJ_SPECS = [
    {"key": "bri", "label": "Brightness", "min": 0, "max": 3, "step": 0.1},
    {"key": "con", "label": "Contrast", "min": 0, "max": 3, "step": 0.1},
    {"key": "sat", "label": "Saturation", "min": 0, "max": 3, "step": 0.1},
    {"key": "hue", "label": "Hue shift", "min": -180, "max": 180, "step": 1},
    {"key": "gam", "label": "Gamma", "min": 0.1, "max": 3, "step": 0.1},
    {"key": "sha", "label": "Sharpness", "min": 0, "max": 5, "step": 0.1},
    {"key": "blu", "label": "Blur", "min": 0, "max": 10, "step": 1},
    {"key": "tem", "label": "Temperature", "min": -100, "max": 100, "step": 1},
    {"key": "tin", "label": "Tint (green–magenta)", "min": -100, "max": 100, "step": 1},
    {"key": "den", "label": "Denoise (slow)", "min": 0, "max": 20, "step": 1},
]
for _s in ADJ_SPECS:
    _s["default"] = ADJ_DEFAULTS[_s["key"]]

# Tolerances are used in steps of 0.1 ΔE, so the selection the browser previews from the
# distance map (distance_png) and the selection the server saves are exactly the same pixels.
TOL_SCALE = 10.0
MAX_PREVIEW_TOL = 25.4   # the preview channel of distance_png holds distances up to here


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


def denoise(arr, strength):
    """Non-local-means denoising (slow: run once per strength and cache, see AdjustCache)."""
    if strength <= 0:
        return arr
    bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    return cv2.cvtColor(cv2.fastNlMeansDenoisingColored(bgr, None, strength, strength, 7, 21), cv2.COLOR_BGR2RGB)


def apply_tone(arr, adjs):
    """Brightness, contrast, saturation, sharpness, hue, gamma, blur, temperature/tint (in that order)."""
    adjs = clean_adjustments(adjs)
    img = Image.fromarray(arr)
    for key, enhancer in (("bri", ImageEnhance.Brightness), ("con", ImageEnhance.Contrast),
                          ("sat", ImageEnhance.Color), ("sha", ImageEnhance.Sharpness)):
        if adjs[key] != 1.0:
            img = enhancer(img).enhance(adjs[key])
    cv_img = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
    if adjs["hue"] != 0:
        hsv = cv2.cvtColor(cv_img, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 0] = (hsv[:, :, 0] + adjs["hue"]) % 180
        cv_img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    if adjs["gam"] != 1.0 and adjs["gam"] > 0:
        table = (((np.arange(256) / 255.0) ** (1.0 / adjs["gam"])) * 255).astype(np.uint8)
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
    return cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)


def apply_adjustments(arr, adjs):
    """All adjustments: denoise first (on the original), then the tone adjustments."""
    adjs = clean_adjustments(adjs)
    return apply_tone(denoise(arr, adjs["den"]), adjs)


class AdjustCache:
    """Caches each stage of the annotator's image pipeline for one photo.

    Denoise runs on the original and is redone only when its strength changes;
    the tone adjustments and the Lab image are redone only when a tone slider
    changes; the distance map only when the color or the weights change.
    """

    def __init__(self, rgb):
        self.orig = rgb
        self._den = (0.0, rgb)
        self._adj = None   # (tone key, adjusted rgb, lab)
        self._dist = None  # (key, distance map)

    def adjusted(self, adjs):
        adjs = clean_adjustments(adjs)
        if self._den[0] != adjs["den"]:
            self._den = (adjs["den"], denoise(self.orig, adjs["den"]))
            self._adj = None
        key = tuple((k, adjs[k]) for k in sorted(adjs) if k != "den")
        if self._adj is None or self._adj[0] != key:
            rgb = apply_tone(self._den[1], adjs)
            self._adj = (key, rgb, image_lab(rgb))
            self._dist = None
        return self._adj[1], self._adj[2]

    def distance(self, adjs, target_rgb, wl=1.0, wa=1.0, wb=1.0):
        rgb, lab = self.adjusted(adjs)
        key = (self._adj[0], tuple(int(v) for v in target_rgb), float(wl), float(wa), float(wb))
        if self._dist is None or self._dist[0] != key:
            self._dist = (key, distance_map(lab, target_rgb, wl, wa, wb))
        return rgb, self._dist[1]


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


def tolerance_steps(tol):
    return int(round(float(tol) * TOL_SCALE))


def select(dist, tol):
    """Pixels within the tolerance (distance <= tol, with the tolerance in steps of 0.1)."""
    return np.ceil(dist * TOL_SCALE) <= tolerance_steps(tol)


def distance_png(dist):
    """The distance map for the browser: an RGB PNG.

    R = ceil(distance x 10), 255 = more than 25.4: the browser selects R <= tolerance x 10,
        exactly like select();
    G = distance 0..100 scaled to 0..255, for the heat map and the highlight's shading.
    """
    from .io import encode_png
    fine = np.minimum(np.ceil(dist * TOL_SCALE), 255).astype(np.uint8)
    coarse = np.rint(np.clip(dist, 0, 100) * 2.55).astype(np.uint8)
    return encode_png(np.dstack([fine, coarse, np.zeros_like(fine)]))


def layer_bits_png(masks):
    """Up to 24 masks as one RGB PNG: bit i of (R | G << 8 | B << 16) = pixel is in mask i."""
    from .io import encode_png
    bits = None
    for i, m in enumerate(masks[:24]):
        if m is None:
            continue
        if bits is None:
            bits = np.zeros(m.shape, np.uint32)
        bits |= m.astype(np.uint32) << np.uint32(i)
    if bits is None:
        raise ValueError("no masks")
    rgb = np.dstack([(bits >> s) & 0xFF for s in (0, 8, 16)]).astype(np.uint8)
    return encode_png(rgb)


def mask_thumbnail(mask, max_width=320):
    """A small 0/255 PNG of a mask (for the category list)."""
    from .io import encode_png
    h, w = mask.shape
    m = mask.astype(np.uint8) * 255
    if w > max_width:
        m = cv2.resize(m, (max_width, max(1, round(h * max_width / w))), interpolation=cv2.INTER_AREA)
    return encode_png(m)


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
