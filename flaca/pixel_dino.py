"""Tiled DINOv2 condition channels, streamed to a memmap (item E-17).

Goal 2c's resolution fix: a frozen ViT-S/14 (facebookresearch/dinov2,
Apache-2.0, the same pinned weights flaca.features uses) run on NATIVE
518x518 tiles of the photo instead of on the whole photo rescaled to
518 px. On a 1200x1600 display frame the whole-photo forward gives one
token every ~40 px; the tiles give one token every 14 native px (the
model's patch size), with 50 % overlap and edge-anchored tiles so every
pixel is covered.

Per pixel the 16 saved channels are the distance-weighted blend of the
covering tiles' token projections:

  out[p] = sum_t w_t(p) * P(token_t(p)) / sum_t w_t(p)

P is a deterministic PCA to 16 components fitted on the tokens whose
centre falls in the TRAIN strips only (never the holdout), and
w_t(p) = 1 / (1 + d^2 / R^2) with d the distance of p to the tile's
centre and R the half tile, normalized to 1.0 at the tile centre -
strictly positive for every pixel a tile covers, so every covering
tile contributes.

Memory: the 384-channel frame is never materialized (it would be ~2.9 GB
for the benchmark). Each tile is projected to 16 dimensions right after
its forward, expanded to its 518x518 pixels (one token covers exactly
14 native pixels, no interpolation) and accumulated into a float32
memmap of shape (H, W, 16) - 123 MB for the benchmark.

Like flaca.features this module degrades cleanly without torch or the
weights file: tile_tokens() and compute_dino_channels() return None and
status() says why. The saved model (FLACA_MODELS_DIR/pixel-dino-v1) is
a classifier on the 59-channel bank (the unchanged 43 flaca.pixel_
features plus these 16, no position features) with a guarded loader in
the flaca.pixel_model pattern: a stale, incomplete or corrupt spec or
model counts as absent, so the report falls back instead of crashing.
"""
import json
import logging
import os

import numpy as np

from . import features
from . import pixel_features
from .pixel_model import ALGORITHMS, SLIC_SIZES

log = logging.getLogger("flaca.pixel_dino")

TILE = 518                  # the model's native input, native pixels (no rescale)
STRIDE = TILE // 2          # 50 % overlap
PATCH = features.PATCH      # 14: one token covers exactly 14 native pixels
N_COMPONENTS = 16
N_FEATURES = pixel_features.N_FEATURES + N_COMPONENTS
FEATURE_NAMES = pixel_features.FEATURE_NAMES + tuple(
    f"dino{i}" for i in range(N_COMPONENTS))
assert len(FEATURE_NAMES) == N_FEATURES

DINO_VERSION = "pixel-dino-v1"
DINO_CLASSES = (1, 2, 3, 4)  # the condition contract classes the model predicts

_weight_grid = None


def models_base():
    """$FLACA_MODELS_DIR, else <repo>/models (read at call time, as in
    flaca.pixel_model, so tests and the lab can point it anywhere)."""
    return os.environ.get("FLACA_MODELS_DIR") or os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")


# --------------------------------------------------------------------------------------
# Tiling
# --------------------------------------------------------------------------------------

def tile_origins(length, tile=TILE, stride=STRIDE):
    """The tile origins along one axis of length `length`.

    Grid origins every `stride` pixels (50 % overlap by default), plus
    an edge-anchored tile whose far edge sits exactly on the image edge
    when the grid's last tile does not reach it - so the union of the
    tiles always covers [0, length) and the last origin is length - tile.
    Raises ValueError when the axis is shorter than one tile."""
    if tile <= 0 or stride <= 0:
        raise ValueError("tile and stride must be positive")
    if length < tile:
        raise ValueError(f"axis length {length} is shorter than the tile {tile}")
    origins = list(range(0, length - tile + 1, stride))
    edge = length - tile
    if origins[-1] != edge:
        origins.append(edge)
    return origins


def tile_weight_grid():
    """The (TILE, TILE) blend weight of one tile, cached.

    w(y, x) = 1 / (1 + d^2 / R^2), d the Euclidean distance to the tile
    centre and R the half tile, normalized so the centre pixel's weight
    is exactly 1.0. The weight is strictly positive at every pixel of
    the tile (the corner weight is ~0.33), so no covering tile can be
    silently dropped from the blend."""
    global _weight_grid
    if _weight_grid is None:
        c = (TILE - 1) / 2.0
        yy, xx = np.mgrid[0:TILE, 0:TILE].astype(np.float64)
        d2 = (yy - c) ** 2 + (xx - c) ** 2
        r2 = (TILE / 2.0) ** 2
        w = 1.0 / (1.0 + d2 / r2)
        _weight_grid = (w / w.max()).astype(np.float32)
    return _weight_grid


def _token_centres(ty, tx, n):
    """The (n, n) token-centre pixel coordinates of tile (ty, tx).

    Token (i, j) covers the 14x14 native block
    [ty + 14i, ty + 14i + 14) x [tx + 14j, tx + 14j + 14); its centre is
    the block's middle pixel, ty + 14i + 7."""
    off = PATCH // 2 + PATCH * np.arange(n)
    return ty + off, tx + off


# --------------------------------------------------------------------------------------
# Tiles and the streaming projection
# --------------------------------------------------------------------------------------

def _prepare_tile(tile):
    """A native 518x518 uint8 RGB crop as a (1, 3, 518, 518) float32
    tensor with the model's ImageNet normalization. No rescaling: the
    crop is exactly the model's input size, which is what makes each
    token cover 14 native pixels instead of ~40."""
    import torch
    x = np.ascontiguousarray(tile).astype(np.float32) / 255.0
    x = (x - features._MEAN[None, None, :]) / features._STD[None, None, :]
    return torch.from_numpy(np.ascontiguousarray(x)).permute(2, 0, 1).unsqueeze(0)


def tile_tokens(rgb, size=TILE):
    """The frozen model's patch tokens of every native tile of the photo.

    rgb: (H, W, 3) uint8 RGB. Returns {(ty, tx): (37, 37, 384) float32}
    keyed by tile origin, or None when torch or the pinned weights file
    is unavailable (see status()). The crops are exact - the model sees
    native pixels, not a rescaled photo."""
    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("rgb must be a (H, W, 3) uint8 array")
    h, w = rgb.shape[:2]
    if h < size or w < size:
        raise ValueError(f"photo is {w}x{h} px; each axis needs at least the {size} px tile")
    model, err = features._load(size)
    if model is None:
        log.info("tile_tokens unavailable: %s", err)
        return None
    import torch
    n = size // PATCH
    out = {}
    for ty in tile_origins(h, size):
        for tx in tile_origins(w, size):
            x = _prepare_tile(rgb[ty:ty + size, tx:tx + size])
            with torch.no_grad():
                t = model.get_intermediate_layers(x, n=1, reshape=True, norm=True)
            out[(ty, tx)] = np.ascontiguousarray(
                t[0][0].permute(1, 2, 0).numpy().astype(np.float32))
    return out


def train_tokens(tokens, train_mask):
    """The tokens whose centre falls in the TRAIN mask, as (N, 384) float32.

    train_mask: (H, W) bool (the benchmark's train strips). The PCA must
    be fitted on train tokens only - a token centred on the holdout
    strips is a leak, and the item's protocol is train-only fitting.
    Raises ValueError when no token centre falls in the mask."""
    train_mask = np.asarray(train_mask, bool)
    parts = []
    for (ty, tx), t in tokens.items():
        cy, cx = _token_centres(ty, tx, t.shape[0])
        m = train_mask[np.ix_(cy, cx)]
        if m.any():
            parts.append(t[m])
    if not parts:
        raise ValueError("no token centre falls inside the train mask")
    return np.concatenate(parts).astype(np.float32)


def fit_pca(train_tokens, n_components=N_COMPONENTS):
    """A deterministic PCA on the train-centred tokens.

    svd_solver='full' has no random step (LAPACK SVD + sklearn's
    deterministic sign flip), so the same tokens always give the same
    components - the spec persisted by the trainer is the spec the
    report reads back. Returns (mean (384,) float64, components
    (k, 384) float64, explained_variance_ratio (k,) float64)."""
    from sklearn.decomposition import PCA
    x = np.ascontiguousarray(np.asarray(train_tokens, np.float64))
    if x.shape[0] <= n_components:
        raise ValueError(f"need more train tokens ({x.shape[0]}) than components ({n_components})")
    if x.shape[1] < n_components:
        raise ValueError(f"tokens have {x.shape[1]} channels; need at least {n_components}")
    pca = PCA(n_components=n_components, svd_solver="full")
    pca.fit(x)
    return pca.mean_, pca.components_, pca.explained_variance_ratio_


def project_tokens(tokens, mean, components):
    """Project (..., 384) float32 tokens to (..., 16) float32:
    ((t - mean) @ components.T).astype(float32), computed in float64 so
    the trainer's channels and the report's channels are the same
    formula and come out bit-identical."""
    t = np.ascontiguousarray(np.asarray(tokens, np.float64))
    m = np.asarray(mean, np.float64)
    c = np.ascontiguousarray(np.asarray(components, np.float64))
    return ((t - m) @ c.T).astype(np.float32)


def compute_dino_channels(rgb, pca_mean, pca_components, out_path, weight=None):
    """Stream the blended 16 PCA channels of one photo into a float32
    memmap at out_path, shape (H, W, 16).

    Each tile is projected to 16 dimensions right after its forward and
    accumulated (distance-weighted) into the memmap, so the 384-channel
    frame is never materialized. Returns out_path, or None when torch or
    the pinned weights are unavailable (the caller falls back).
    Raises ValueError when the photo is too small for one tile."""
    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("rgb must be a (H, W, 3) uint8 array")
    h, w = rgb.shape[:2]
    if h < TILE or w < TILE:
        raise ValueError(f"photo is {w}x{h} px; each axis needs at least the {TILE} px tile")
    tokens = tile_tokens(rgb)
    if tokens is None:
        return None
    if weight is None:
        weight = tile_weight_grid()
    acc = np.memmap(out_path, dtype=np.float32, mode="w+", shape=(h, w, N_COMPONENTS))
    wsum = np.zeros((h, w), np.float32)
    for (ty, tx), t in tokens.items():
        proj = project_tokens(t, pca_mean, pca_components)
        # one token covers exactly 14 native pixels: block-expand, no
        # interpolation - the token IS the patch's embedding
        tilepx = np.repeat(np.repeat(proj, PATCH, axis=0), PATCH, axis=1)
        reg = (slice(ty, ty + TILE), slice(tx, tx + TILE))
        acc[reg] += tilepx * weight[:, :, None]
        wsum[reg] += weight
    if wsum.min() <= 0:
        acc._mmap.close()
        raise RuntimeError("tile coverage has a gap: some pixel is covered by no tile")
    for r0 in range(0, h, 128):  # normalize in row chunks, in place
        r1 = min(h, r0 + 128)
        acc[r0:r1] /= wsum[r0:r1, :, None]
    acc.flush()
    return out_path


def read_dino(path, shape):
    """Open a file written by compute_dino_channels; shape is (H, W)."""
    return np.memmap(path, dtype=np.float32, mode="r", shape=shape + (N_COMPONENTS,))


def _chunk59(feats, dino, r0, r1):
    """One row chunk of the 59-channel bank: the 43 pixel features plus
    the 16 DINO channels, materialized per chunk only."""
    return np.ascontiguousarray(np.concatenate(
        (np.ascontiguousarray(feats[r0:r1]), np.ascontiguousarray(dino[r0:r1])), axis=-1))


def predict_rows(clf, feats, dino, row_chunk=128):
    """Row-chunked predict of the 59-feature model on the two (H, W,
    43) / (H, W, 16) stacks -> (H, W) int32."""
    h, w = feats.shape[:2]
    out = np.empty((h, w), np.int32)
    for r0 in range(0, h, row_chunk):
        r1 = min(h, r0 + row_chunk)
        X = _chunk59(feats, dino, r0, r1)
        out[r0:r1] = clf.predict(X.reshape(-1, N_FEATURES)).reshape(r1 - r0, w)
    return out


def predict_proba_rows(clf, feats, dino, classes, row_chunk=128):
    """Row-chunked predict_proba of the 59-feature model as an
    (H, W, C) float32 grid, column i the probability of classes[i]
    (the model's own class order, as in flaca.pixel_model)."""
    h, w = feats.shape[:2]
    classes = list(classes)
    if list(np.asarray(clf.classes_).tolist()) != classes:
        raise ValueError("classes must be the model's own class order")
    out = np.zeros((h, w, len(classes)), np.float32)
    for r0 in range(0, h, row_chunk):
        r1 = min(h, r0 + row_chunk)
        X = _chunk59(feats, dino, r0, r1)
        p = clf.predict_proba(X.reshape(-1, N_FEATURES))
        out[r0:r1] = p.reshape(r1 - r0, w, -1)
    return out


# --------------------------------------------------------------------------------------
# The saved model (item E-17): guarded loader, the flaca.pixel_model pattern
# --------------------------------------------------------------------------------------

def dino_model_dir():
    """Where the model lives: $FLACA_MODELS_DIR/pixel-dino-v1 (or the
    repo's models/ dir)."""
    return os.path.join(models_base(), DINO_VERSION)


def _dino_spec_path():
    return os.path.join(dino_model_dir(), "spec.json")


def _dino_model_path():
    return os.path.join(dino_model_dir(), "model.joblib")


def _read_spec(path):
    """spec.json as a dict, or None when the file is missing, is not
    JSON, or is valid JSON that is not an object (null, an array, a
    scalar): a half-written or otherwise unusable spec counts as absent
    (review E-11-1 F1's rule), so the report falls back instead of
    raising on spec.get."""
    try:
        with open(path) as f:
            spec = json.load(f)
    except (OSError, ValueError):
        return None
    return spec if isinstance(spec, dict) else None


def _load_model_file(path):
    """model.joblib as a classifier, or None when the file is corrupt or
    unreadable: a torn-off archive counts as absent, so 'available'
    really means 'loadable' (review E-11-1 F2's rule)."""
    try:
        import joblib
        return joblib.load(path)
    except Exception:
        return None


def dino_spec_block(mean, components, evr, train_tokens):
    """The spec.json 'dino' block of one fitted model: the frozen tiling
    parameters, the pinned weights' identity, and the train-only PCA.
    Everything the loader refuses on a mismatch lives here."""
    return {
        "tile": TILE, "stride": STRIDE, "patch": PATCH,
        "n_components": N_COMPONENTS,
        "weights_name": features.WEIGHTS_NAME,
        "weights_sha256": features.WEIGHTS_SHA256,
        "weights_size": features.WEIGHTS_SIZE,
        "pca_mean": [float(v) for v in np.asarray(mean, np.float64)],
        "pca_components": [[float(v) for v in row]
                           for row in np.asarray(components, np.float64)],
        "explained_variance_ratio": [float(v) for v in np.asarray(evr, np.float64)],
        "train_tokens": int(train_tokens),
    }


def _dino_block_ok(spec):
    """The 'dino' block: frozen tiling parameters, the pinned weights'
    identity (a model trained on different weights would be a different
    feature bank), and a finite PCA of the right shape."""
    d = spec.get("dino")
    if not isinstance(d, dict):
        return False
    if (d.get("tile") != TILE or d.get("stride") != STRIDE or d.get("patch") != PATCH
            or d.get("n_components") != N_COMPONENTS):
        return False
    if (d.get("weights_sha256") != features.WEIGHTS_SHA256
            or d.get("weights_size") != features.WEIGHTS_SIZE):
        return False
    try:
        mean = np.asarray(d.get("pca_mean"), np.float64)
        comp = np.asarray(d.get("pca_components"), np.float64)
        evr = np.asarray(d.get("explained_variance_ratio"), np.float64)
    except (TypeError, ValueError):
        return False
    if mean.shape != (features.FEATURE_DIM,):
        return False
    if comp.shape != (N_COMPONENTS, features.FEATURE_DIM):
        return False
    if evr.shape != (N_COMPONENTS,):
        return False
    if not (np.isfinite(mean).all() and np.isfinite(comp).all() and np.isfinite(evr).all()):
        return False
    try:
        n_tok = int(d.get("train_tokens"))
    except (TypeError, ValueError):
        return False
    return n_tok > 0


def _dino_spec_ok(spec):
    return (spec.get("version") == DINO_VERSION
            and spec.get("features_version") == pixel_features.FEATURES_VERSION
            and spec.get("n_features") == N_FEATURES
            and spec.get("feature_names") == list(FEATURE_NAMES)
            and isinstance(spec.get("classes"), list)
            and 1 <= len(spec["classes"]) <= len(DINO_CLASSES)
            and all(isinstance(c, int) and 1 <= c <= 4 for c in spec["classes"])
            and spec.get("algorithm") in ALGORITHMS
            and spec.get("slic_size") in SLIC_SIZES
            and _dino_block_ok(spec))


def status():
    """Cheap availability check (no model loading, no torch import).

    Available means the spec is a compatible object AND model.joblib
    exists (loadability is checked by dino_load, as in
    flaca.pixel_model.status). The DINOv2 weights file is NOT required
    to read the spec - it is required to compute the channels, which
    compute_dino_channels reports on its own."""
    info = {"available": False, "reason": None, "dir": dino_model_dir(),
            "version": DINO_VERSION, "n_components": N_COMPONENTS, "n_features": N_FEATURES}
    if not os.path.exists(_dino_spec_path()):
        info["reason"] = f"spec not found: {_dino_spec_path()}"
        return info
    if not os.path.exists(_dino_model_path()):
        info["reason"] = f"model file not found: {_dino_model_path()}"
        return info
    spec = _read_spec(_dino_spec_path())
    if spec is None:
        info["reason"] = f"spec is not a readable object: {_dino_spec_path()}"
        return info
    if not _dino_spec_ok(spec):
        info["reason"] = "spec is stale or incomplete (see the dino block)"
        return info
    info["available"] = True
    info["algorithm"] = spec.get("algorithm")
    info["slic_size"] = spec.get("slic_size")
    return info


def dino_load():
    """(classifier, spec) of the saved pixel-dino-v1 model, or None when
    it is absent, stale (version/feature-bank/weights mismatch or a bad
    dino block) or unreadable (corrupt spec or model file): the caller
    then falls back to the default condition path."""
    if not (os.path.exists(_dino_spec_path()) and os.path.exists(_dino_model_path())):
        return None
    spec = _read_spec(_dino_spec_path())
    if spec is None or not _dino_spec_ok(spec):
        return None
    clf = _load_model_file(_dino_model_path())
    if clf is None:
        return None
    if getattr(clf, "n_features_in_", None) != N_FEATURES:
        return None
    return clf, spec
