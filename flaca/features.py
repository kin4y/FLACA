"""Optional DINOv2 patch features.

A self-supervised ViT-S/14 (facebookresearch/dinov2, Apache-2.0) turned into a
per-patch embedding: the photo is rescaled to a square (518 px by default) and
each 14 x 14 px patch becomes one 384-d vector (the model's final LayerNorm
applied). The vectors carry semantic information (material, texture, scene
role) that raw color does not, so clustering on them finds spatially coherent
scene regions (ceiling, wall zones, floor strip) instead of color-class
borders. Measured on the benchmark photo: ~1.7 s per 518 px forward on 3 CPU
threads, and k-means on the tokens recovers the ceiling strip, the floor strip
and the wall zones (see the research journal of 2026-12-11).

Like flaca/smart.py this is an optional extra: torch and the model file
(about 88 MB in FLACA_MODELS_DIR) are imported and loaded lazily. Without
them, patch_features() returns None and status() says why; nothing else in
FLACA depends on this module.
"""
import hashlib
import logging
import os
import threading

import cv2
import numpy as np

log = logging.getLogger("flaca.features")

MODEL_NAME = "vit_small_patch14_dinov2"
WEIGHTS_NAME = "dinov2_vits14_pretrain.pth"
WEIGHTS_SIZE = 88283115
WEIGHTS_SHA256 = "b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9"
PATCH = 14
SIZES = (224, 518)
DEFAULT_SIZE = 518
FEATURE_DIM = 384

# ImageNet channel statistics (the model's training normalization)
_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)

_lock = threading.Lock()
_models = {}          # size -> model (each input size has its own position embedding)
_file_error = None    # set once the weights file fails its checks
_cache = {}
_CACHE_MAX = 8


def models_dir():
    """Where the model files live (FLACA_MODELS_DIR, else <repo>/models)."""
    return os.environ.get("FLACA_MODELS_DIR") or os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")


def weights_path():
    return os.path.join(models_dir(), WEIGHTS_NAME)


def image_digest(rgb):
    """sha256 of the raw pixels: the key for the feature cache."""
    return hashlib.sha256(np.ascontiguousarray(rgb).tobytes()).hexdigest()


def status():
    """Cheap availability check (no model loading).

    Returns a dict: available (bool), reason (str or None), plus the model
    name and the token grid at DEFAULT_SIZE for display.
    """
    info = {"available": False, "reason": None, "model": MODEL_NAME,
            "size": DEFAULT_SIZE, "tokens": DEFAULT_SIZE // PATCH}
    if _models:
        info["available"] = True
        return info
    try:
        import torch  # noqa: F401
        import timm  # noqa: F401
    except ImportError as e:
        info["reason"] = f"{e.name} is not installed"
        return info
    path = weights_path()
    if not os.path.exists(path):
        info["reason"] = f"model file not found: {path}"
    elif os.path.getsize(path) != WEIGHTS_SIZE:
        info["reason"] = (f"model file has the wrong size: {path} "
                          f"({os.path.getsize(path)} bytes, expected {WEIGHTS_SIZE})")
    elif _file_error:
        info["reason"] = _file_error
    else:
        info["available"] = True  # looks usable; the file is checked on first use
    return info


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _load(size):
    """Load the model for one input size (thread-safe). Returns (model, None) or (None, reason)."""
    global _file_error
    with _lock:
        if size in _models:
            return _models[size], None
        try:
            import torch
            import torch.nn.functional as F
            import timm
        except ImportError as e:
            return None, f"{e.name} is not installed"
        path = weights_path()
        if not os.path.exists(path):
            return None, f"model file not found: {path}"
        if os.path.getsize(path) != WEIGHTS_SIZE:
            return None, f"model file has the wrong size: {path}"
        if _file_error is None and _sha256(path) != WEIGHTS_SHA256:
            _file_error = f"model file checksum does not match: {path}"
        if _file_error:
            return None, _file_error
        try:
            state = torch.load(path, weights_only=True, map_location="cpu")
            # The checkpoint's position embedding is for 518 px (37 x 37 patches +
            # class token); for another size it is resampled the way the DINOv2
            # reference implementation does.
            pe = state.pop("pos_embed")
            model = timm.create_model(MODEL_NAME, pretrained=False, num_classes=0, img_size=(size, size))
            missing, unexpected = model.load_state_dict(state, strict=False)
            missing = [k for k in missing if k != "pos_embed"]  # set below, resampled
            if missing:
                return None, f"model file does not match {MODEL_NAME}: missing {missing[:3]}"
            if unexpected:
                log.info("features: ignored %d unexpected keys from the checkpoint: %s",
                         len(unexpected), unexpected[:3])
            n = size // PATCH
            old = int(round((pe.shape[1] - 1) ** 0.5))
            grid = pe[0, 1:].reshape(old, old, -1).permute(2, 0, 1)
            grid = F.interpolate(grid.unsqueeze(0), size=(n, n), mode="bilinear", align_corners=False)[0]
            model.pos_embed.data.copy_(torch.cat([pe[0, :1], grid.flatten(1).transpose(0, 1)], 0).unsqueeze(0))
            model.eval()
        except Exception as e:
            return None, f"could not load the model: {e}"
        _models[size] = model
        return _models[size], None


def _prepare(rgb, size):
    """RGB uint8 at (size, size), ImageNet-normalized, as a (1, 3, size, size) float32 tensor."""
    import torch
    x = cv2.resize(np.ascontiguousarray(rgb[..., :3]), (size, size), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    x = (x - _MEAN[None, None, :]) / _STD[None, None, :]
    return torch.from_numpy(np.ascontiguousarray(x)).permute(2, 0, 1).unsqueeze(0)


def patch_features(rgb, size=DEFAULT_SIZE):
    """Patch features of one photo.

    rgb: (H, W, 3) or (H, W, 4) uint8, RGB. The photo is rescaled to a square
    size x size (518 by default; 224 is also supported) and each
    (size/14) x (size/14) patch becomes one 384-d vector (final LayerNorm).
    Returns (size/14, size/14, 384) float32, or None when torch or the model
    file is missing (see status()). Results are cached per image digest; the
    returned array is a copy the caller may mutate.
    """
    if size not in SIZES:
        raise ValueError(f"size must be one of {SIZES}")
    rgb = np.asarray(rgb)
    if rgb.ndim not in (2, 3) or rgb.shape[-1] not in (3, 4) or rgb.dtype != np.uint8:
        raise ValueError("rgb must be a (H, W, 3) or (H, W, 4) uint8 array")
    model, err = _load(size)
    if model is None:
        log.info("patch_features unavailable: %s", err)
        return None
    digest = image_digest(rgb)
    key = (digest, size)
    with _lock:
        if key in _cache:
            return _cache[key].copy()
    import torch
    with torch.no_grad():
        out = model.get_intermediate_layers(_prepare(rgb, size), n=1, reshape=True, norm=True)
    feat = np.ascontiguousarray(out[0][0].permute(1, 2, 0).numpy().astype(np.float32))
    with _lock:
        _cache[key] = feat
        while len(_cache) > _CACHE_MAX:
            _cache.pop(next(iter(_cache)))
    # A copy: callers may mutate the result without corrupting the cache.
    return feat.copy()


def cache_clear():
    """Forget the cached feature grids (the model itself stays loaded)."""
    with _lock:
        _cache.clear()


def cache_info():
    """Number of (image, size) feature grids currently cached."""
    with _lock:
        return len(_cache)


def reset():
    """Drop the loaded models and the feature cache (used by the tests)."""
    global _file_error
    with _lock:
        _models.clear()
        _file_error = None
        _cache.clear()
