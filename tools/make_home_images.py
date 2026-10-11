"""Builds the example images on the home page (static/img/home_*.jpg) with FLACA itself.

    python tools/make_home_images.py
"""
import os
import sys

import cv2
import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tests")]

import synth  # noqa: E402
from flaca.annotate import distance_map, image_lab  # noqa: E402
from flaca.io import picture_from_array  # noqa: E402
from flaca.params import ColorParams  # noqa: E402
from flaca.pipeline import analyze_picture  # noqa: E402
from flaca.shape import detect_object  # noqa: E402

OUT = os.path.join(ROOT, "static", "img")
W, H = 640, 400


def save(name, rgb):
    Image.fromarray(rgb).save(os.path.join(OUT, name), quality=82, optimize=True, progressive=True)


def fit(rgb, w=W, h=H):
    s = max(w / rgb.shape[1], h / rgb.shape[0])
    big = cv2.resize(rgb, (int(round(rgb.shape[1] * s)), int(round(rgb.shape[0] * s))), interpolation=cv2.INTER_AREA)
    y, x = (big.shape[0] - h) // 2, (big.shape[1] - w) // 2
    return big[y:y + h, x:x + w]


def checker(h, w, a=(225, 228, 232), b=(245, 246, 248), n=16):
    yy, xx = np.mgrid[0:h, 0:w]
    out = np.empty((h, w, 3), np.uint8)
    out[:] = a
    out[((yy // n) + (xx // n)) % 2 == 0] = b
    return out


def measure():
    rgb, _ = synth.sherd_photo(960, 600, seed=21)
    an = analyze_picture(picture_from_array(rgb), ColorParams(k=5), object_mask=detect_object(rgb).full_mask((960, 600), rgb=rgb))
    cmap = np.full_like(rgb, 255)
    for c in an.clusters:
        cmap[an.labels == c.index] = c.rgb
    out = rgb.copy()
    out[:, 480:] = np.where((an.labels[:, 480:] < 250)[..., None], cmap[:, 480:], rgb[:, 480:] * 0.5)
    out[:, 478:482] = 255
    save("home_measure.jpg", fit(out))


def mark():
    wall = synth.wall_photo_crop(os.path.join(ROOT, "media", "wall_painting_source.jpg"))
    lab = image_lab(wall)
    dist = distance_map(lab, (110, 150, 165))
    mask = dist < 22
    out = (wall * 0.3).astype(np.uint8)
    out[mask] = wall[mask]
    edge = mask ^ cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    out[edge] = 255
    save("home_mark.jpg", fit(np.rot90(out).copy()))


def cut():
    rgb, mask = synth.sherd_photo(960, 600, seed=7, background=(120, 140, 160))
    bg = checker(600, 960)
    out = np.where(mask[..., None], rgb, bg)
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, (255, 255, 255), 6)
    cv2.drawContours(out, contours, -1, (225, 29, 116), 3)
    save("home_cut.jpg", fit(out))


def mesh():
    """A lit vase with a painted texture (a stand-in for a textured 3D model)."""
    h, w = 600, 960
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    t = yy / h
    radius = 120 + 90 * np.sin(np.pi * (t * 0.9 + 0.05)) ** 1.5 - 40 * np.exp(-((t - 0.12) / 0.06) ** 2)
    u = (xx - w / 2) / radius
    inside = (np.abs(u) < 1) & (t > 0.06) & (t < 0.96)
    shade = np.sqrt(np.clip(1 - u ** 2, 0, 1)) * (0.85 - 0.25 * u)
    tex = synth.plaster_photo(w, h, seed=11).astype(np.float32)
    band = (np.abs(t - 0.45) < 0.035) | (np.abs(t - 0.62) < 0.02)
    tex[band] = (40, 33, 31)
    img = np.empty((h, w, 3), np.float32)
    img[:] = (30, 34, 42)
    img[inside] = (tex * shade[..., None])[inside]
    save("home_mesh.jpg", fit(np.clip(img, 0, 255).astype(np.uint8)))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    measure()
    mark()
    cut()
    mesh()
    print("wrote", sorted(f for f in os.listdir(OUT) if f.startswith("home_")))
