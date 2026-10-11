"""Deterministic synthetic images for the FLACA tests and benchmark.

Every generator takes a size and a seed and always returns the same pixels, so
golden values recorded from them stay valid. Images are returned as uint8 numpy
arrays (H, W, 3) or (H, W, 4).
"""
import numpy as np
import cv2


def _smooth_noise(rng, h, w, cell, channels=1):
    """Zero-mean, roughly unit-variance noise with features about `cell` pixels wide."""
    gh, gw = max(2, h // cell + 3), max(2, w // cell + 3)
    grid = rng.standard_normal((gh, gw, channels)).astype(np.float32)
    up = cv2.resize(grid, (w, h), interpolation=cv2.INTER_CUBIC)
    return up.reshape(h, w, channels)


def _fbm(rng, h, w, cells, amps, channels=1):
    out = np.zeros((h, w, channels), np.float32)
    for cell, amp in zip(cells, amps):
        out += amp * _smooth_noise(rng, h, w, max(2, int(cell)), channels)
    return out


def _camera(img, rng, blur_sigma, luma_noise, chroma_noise):
    """Optical softness plus sensor noise, then quantization to uint8."""
    if blur_sigma > 0:
        img = cv2.GaussianBlur(img, (0, 0), blur_sigma)
    h, w = img.shape[:2]
    img = img + luma_noise * rng.standard_normal((h, w, 1), dtype=np.float32)
    img = img + chroma_noise * rng.standard_normal((h, w, 3), dtype=np.float32)
    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


def flat_two_color_alpha(w=300, h=200):
    """A flat two-color elliptical object on a white, fully transparent background."""
    rgba = np.zeros((h, w, 4), np.uint8)
    rgba[..., :3] = 255
    yy, xx = np.mgrid[0:h, 0:w]
    inside = ((xx - w / 2) / (w * 0.4)) ** 2 + ((yy - h / 2) / (h * 0.38)) ** 2 <= 1
    left = xx < w * 0.55
    rgba[inside & left, :3] = (178, 92, 58)
    rgba[inside & ~left, :3] = (52, 78, 128)
    rgba[inside, 3] = 255
    return rgba


def gradient(w=320, h=240):
    """Hue sweeps left to right, saturation grows top to bottom."""
    hue = np.linspace(0, 300, w, dtype=np.float32)[None, :].repeat(h, 0)
    sat = np.linspace(0.15, 0.9, h, dtype=np.float32)[:, None].repeat(w, 1)
    val = np.full((h, w), 0.85, np.float32)
    hsv = np.dstack([hue, sat, val])
    rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    return np.clip(np.rint(rgb * 255), 0, 255).astype(np.uint8)


def noise_stains(w=320, h=240, seed=3):
    """Beige noisy surface with dark stains, green (moss) stains and white specks."""
    rng = np.random.default_rng(seed)
    img = np.empty((h, w, 3), np.float32)
    img[:] = (200, 180, 150)
    img += 8 * rng.standard_normal((h, w, 3), dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    def blob(cx, cy, r, color, softness):
        d = np.hypot(xx - cx, yy - cy) / r
        a = np.clip((1.0 - d) / softness, 0, 1)[..., None]
        img[:] = img * (1 - a) + np.asarray(color, np.float32) * a

    for _ in range(5):
        blob(rng.uniform(20, w - 20), rng.uniform(20, h - 20), rng.uniform(10, 35), (95, 70, 50), 0.35)
    for _ in range(3):
        blob(rng.uniform(20, w - 20), rng.uniform(20, h - 20), rng.uniform(12, 28), (110, 130, 80), 0.5)
    for _ in range(40):
        blob(rng.uniform(0, w), rng.uniform(0, h), rng.uniform(1.2, 2.5), (245, 245, 240), 0.3)
    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


def sherd_photo(w=480, h=360, seed=11, background=(196, 196, 192)):
    """A painted pottery sherd photographed on a grey card.

    Returns (rgb uint8, object mask bool). Feature sizes scale with the image,
    sensor noise does not, like a real camera.
    """
    rng = np.random.default_rng(seed)
    s = min(w, h) / 360.0
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = w * 0.5, h * 0.52

    # Background card with vignetting, slight texture and a soft drop shadow
    vign = 1 - 0.12 * ((xx / w - 0.3) ** 2 + (yy / h - 0.2) ** 2)
    bg = np.asarray(background, np.float32) * vign[..., None]
    bg += 2.5 * _smooth_noise(rng, h, w, max(3, int(6 * s)))

    ang = np.arctan2(yy - cy, xx - cx)
    pert = 1 + 0.08 * np.sin(3 * ang + 0.5) + 0.05 * np.sin(5 * ang + 1.3) + 0.03 * np.sin(11 * ang)
    del ang
    r = np.hypot((xx - cx) / (w * 0.36), (yy - cy) / (h * 0.38)) / pert
    rs = np.hypot((xx - cx - 9 * s) / (w * 0.36), (yy - cy - 12 * s) / (h * 0.38)) / pert
    del pert
    bg *= (1 - 0.25 * np.clip((1.08 - rs) / 0.1, 0, 1))[..., None]
    del rs

    # Sherd body: terracotta with brightness texture and small hue drift
    tex = _fbm(rng, h, w, [90 * s, 30 * s, 8 * s, 2.5 * s], [0.6, 0.45, 0.3, 0.25])
    body = np.empty((h, w, 3), np.float32)
    body[:] = (172, 98, 62)
    body *= (1 + 0.07 * tex)
    del tex
    body += 6 * _smooth_noise(rng, h, w, int(60 * s) + 2, 3)

    # Burnt (fire-clouded) zones, cream slip, black painted band
    burn = np.clip((_smooth_noise(rng, h, w, int(70 * s) + 2)[..., 0] - 0.55) / 0.4, 0, 1)[..., None]
    body = body * (1 - 0.75 * burn) + np.float32([70, 52, 44]) * (0.75 * burn)
    del burn
    slip = np.clip((_smooth_noise(rng, h, w, int(50 * s) + 2)[..., 0] - 0.8) / 0.2, 0, 1)[..., None]
    body = body * (1 - slip) + np.float32([214, 190, 150]) * slip
    del slip
    band_y = cy + 0.18 * h * np.sin(xx / w * 2 * np.pi * 0.8 + 0.4) - 0.08 * h
    band = np.clip(1.5 - np.abs(yy - band_y) / (11 * s), 0, 1)[..., None]
    del band_y
    body = body * (1 - band) + np.float32([40, 33, 31]) * band
    del band

    # Light from the top left, darker towards the rim
    light = 1.06 - 0.22 * ((xx - cx) / w + (yy - cy) / h) - 0.25 * np.clip((r - 0.8) / 0.2, 0, 1) ** 2
    body *= light[..., None]
    del light, xx, yy

    # Grit inclusions
    n_grit = int(w * h / 900)
    gx, gy = rng.integers(0, w, n_grit), rng.integers(0, h, n_grit)
    bright = rng.random(n_grit) < 0.5
    body[gy[bright], gx[bright]] = (230, 220, 200)
    body[gy[~bright], gx[~bright]] = (60, 45, 38)

    # Anti-aliased edge: about one pixel of transition
    px = 1.0 / (0.37 * min(w, h))
    a = np.clip((1.0 - r) / px + 0.5, 0, 1)[..., None]
    img = body * a + bg * (1 - a)
    mask = r < 1.0
    del body, bg, a, r
    rgb = _camera(img, rng, blur_sigma=0.6, luma_noise=2.5, chroma_noise=1.2)
    return rgb, mask


def plaster_photo(w=480, h=360, seed=5):
    """A painted plaster wall: ochre ground, patchy blue paint, a crack, dark dots."""
    rng = np.random.default_rng(seed)
    s = min(w, h) / 360.0
    tex = _fbm(rng, h, w, [120 * s, 40 * s, 10 * s, 3 * s], [0.5, 0.45, 0.35, 0.3])
    img = np.empty((h, w, 3), np.float32)
    img[:] = (205, 160, 105)
    img *= (1 + 0.08 * tex)
    del tex
    img += 7 * _smooth_noise(rng, h, w, int(80 * s) + 2, 3)

    paint = _fbm(rng, h, w, [140 * s, 25 * s, 4 * s], [1.0, 0.35, 0.25])[..., 0]
    blue = np.clip((paint - 0.25) / 0.12, 0, 1)[..., None]
    del paint
    blue_col = np.float32([110, 150, 165]) * (1 + 0.06 * _smooth_noise(rng, h, w, int(20 * s) + 2))
    img = img * (1 - blue) + blue_col * blue
    del blue, blue_col

    # A crack along a wandering diagonal line
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    path = 0.25 * w + (yy / h) * 0.5 * w + 0.05 * w * np.sin(yy / h * 9.0)
    crack = np.clip(1.2 - np.abs(xx - path) / (3.5 * s), 0, 1)[..., None]
    del path, xx, yy
    img = img * (1 - crack) + np.float32([125, 112, 98]) * crack
    del crack

    n_dots = int(w * h / 1500)
    dx, dy = rng.integers(0, w, n_dots), rng.integers(0, h, n_dots)
    img[dy, dx] = (55, 50, 48)
    return _camera(img, rng, blur_sigma=0.5, luma_noise=3.0, chroma_noise=1.5)


def wall_photo_crop(media_path="media/wall_painting_source.jpg"):
    """A real wall-painting photo, cropped from a screenshot of the pre-v2 polygon cutter."""
    from PIL import Image
    with Image.open(media_path) as im:
        return np.array(im.convert("RGB").crop((1705, 352, 2255, 1205)))


def cut_with_polygon(rgb, polygon, background=(255, 0, 0), alpha=True):
    """Hard polygon cut, the same way the polygon cutter exports it."""
    h, w = rgb.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [np.asarray(polygon, np.int32).reshape(-1, 1, 2)], 255)
    out = np.empty_like(rgb)
    out[:] = background
    inside = mask.astype(bool)
    out[inside] = rgb[inside]
    if alpha:
        return np.dstack([out, mask])
    return out
