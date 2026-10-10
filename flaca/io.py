"""Image input and resolution handling.

- open any image Pillow can read (plus HEIC/HEIF through pillow-heif)
- apply the EXIF orientation, so phone photos are upright
- RGBA becomes RGB plus a valid mask (alpha > 0)
- working-resolution copies for previews, maps and shape detection
  (area interpolation; premultiplied alpha, so a transparent background's
  color cannot bleed into the object's edge pixels)
"""
import io as _io
import os
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

MAX_MEGAPIXELS = float(os.environ.get("FLACA_MAX_MEGAPIXELS", "150"))
Image.MAX_IMAGE_PIXELS = int(MAX_MEGAPIXELS * 1e6)


class ImageLoadError(ValueError):
    """The upload is not an image FLACA can read. The message is shown to the user."""


_heif_registered = False


def register_heif():
    """Lets Pillow open iPhone HEIC/HEIF photos if pillow-heif is installed."""
    global _heif_registered
    if _heif_registered:
        return True
    try:
        from pillow_heif import register_heif_opener
        register_heif_opener()
        _heif_registered = True
    except ImportError:
        pass
    return _heif_registered


def open_image(src, exif_rotate=True):
    """Opens a path, bytes or file object as a fully loaded, upright PIL image.

    exif_rotate=False keeps the pixels as stored (3D textures: their UV mapping refers to the stored layout).
    """
    register_heif()
    if isinstance(src, (bytes, bytearray, memoryview)):
        src = _io.BytesIO(src)
    try:
        img = Image.open(src)
        img.load()
    except Image.DecompressionBombError:
        raise ImageLoadError(f"This image is too large. Please use an image under {MAX_MEGAPIXELS:g} megapixels.")
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError):
        raise ImageLoadError("This file is not an image FLACA can read. "
                             "Please use JPG, PNG, TIFF, WebP or HEIC.")
    if not exif_rotate:
        return img
    try:
        img = ImageOps.exif_transpose(img)
    except Exception:  # broken EXIF data: keep the pixels as stored
        pass
    return img


def has_transparency(img):
    return bool(getattr(img, "has_transparency_data", img.mode in ("RGBA", "LA", "PA")))


@dataclass
class Picture:
    """An image as the engine sees it."""
    rgb: np.ndarray                  # (H, W, 3) uint8
    alpha: Optional[np.ndarray]      # (H, W) uint8, None if the image has no transparency
    source_size: Tuple[int, int]     # (width, height) before shrink_img, after EXIF rotation

    @property
    def size(self):
        return self.rgb.shape[1], self.rgb.shape[0]

    @property
    def valid(self):
        """Pixels to analyze: the visible ones (alpha > 0)."""
        if self.alpha is None:
            return np.ones(self.rgb.shape[:2], dtype=bool)
        return self.alpha > 0


def picture_from_pil(img, shrink_img=1.0):
    source_size = img.size
    alpha_present = has_transparency(img)
    if shrink_img != 1.0:
        # The pre-v2 resize, kept bit for bit so old results can be reproduced
        w, h = img.size
        img = img.convert("RGBA").resize((max(1, int(w * shrink_img)), max(1, int(h * shrink_img))),
                                         Image.LANCZOS)
    if alpha_present:
        arr = np.asarray(img.convert("RGBA"))
        return Picture(np.ascontiguousarray(arr[..., :3]), np.ascontiguousarray(arr[..., 3]), source_size)
    return Picture(np.ascontiguousarray(np.asarray(img.convert("RGB"))), None, source_size)


def load_picture(src, shrink_img=1.0):
    """Loads an image file/bytes. shrink_img != 1 applies the legacy LANCZOS downscale."""
    return picture_from_pil(open_image(src), shrink_img)


def picture_from_array(arr):
    arr = np.asarray(arr, dtype=np.uint8)
    if arr.ndim == 2:
        arr = np.dstack([arr] * 3)
    if arr.shape[2] == 4:
        return Picture(np.ascontiguousarray(arr[..., :3]), np.ascontiguousarray(arr[..., 3]),
                       (arr.shape[1], arr.shape[0]))
    return Picture(np.ascontiguousarray(arr[..., :3]), None, (arr.shape[1], arr.shape[0]))


# --------------------------------------------------------------------------------------
# Working resolution
# --------------------------------------------------------------------------------------

def fit_size(width, height, max_mp):
    """Size that fits within max_mp megapixels (never upscales). max_mp <= 0 means full size."""
    if not max_mp or max_mp <= 0 or width * height <= max_mp * 1e6:
        return (width, height), 1.0
    s = (max_mp * 1e6 / (width * height)) ** 0.5
    return (max(1, int(round(width * s))), max(1, int(round(height * s)))), s


def resize_rgb(rgb, size, alpha=None):
    """Area-interpolated RGB at `size` (w, h). With alpha, colors are premultiplied first."""
    if (rgb.shape[1], rgb.shape[0]) == tuple(size):
        return rgb
    if alpha is None:
        return cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
    a = alpha.astype(np.float32) * (1 / 255.0)
    pm = cv2.resize(rgb.astype(np.float32) * a[..., None], size, interpolation=cv2.INTER_AREA)
    a_small = cv2.resize(a, size, interpolation=cv2.INTER_AREA)
    out = pm / np.maximum(a_small, 1e-6)[..., None]
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def resize_mask(mask, size):
    """Resizes a boolean mask. Downscaled pixels are inside when at least half covered."""
    if (mask.shape[1], mask.shape[0]) == tuple(size):
        return mask
    interp = cv2.INTER_AREA if size[0] < mask.shape[1] else cv2.INTER_LINEAR
    return cv2.resize(mask.astype(np.uint8) * 255, size, interpolation=interp) >= 128


def resize_labels(labels, size, n_labels):
    """Downscales a label map so each output pixel gets the label covering most of it.

    labels: (H, W) uint8 with values < n_labels or >= 250 (special codes).
    """
    if (labels.shape[1], labels.shape[0]) == tuple(size):
        return labels
    if size[0] >= labels.shape[1]:
        return cv2.resize(labels, size, interpolation=cv2.INTER_NEAREST)
    codes = np.flatnonzero(np.bincount(labels.ravel(), minlength=256))
    best = np.zeros((size[1], size[0]), np.uint8)
    out = np.full((size[1], size[0]), 255, np.uint8)
    for c in codes:
        cover = cv2.resize((labels == c).astype(np.uint8) * 255, size, interpolation=cv2.INTER_AREA)
        take = cover > best
        out[take] = c
        best[take] = cover[take]
    return out


def encode_jpeg(rgb, quality=88):
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes()


def encode_png(arr):
    if arr.ndim == 3 and arr.shape[2] == 3:
        arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGRA)
    ok, buf = cv2.imencode(".png", arr, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    return buf.tobytes()
