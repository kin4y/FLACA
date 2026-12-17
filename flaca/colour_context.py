"""Multiscale neighbourhood colour context for the supervised palette (item E-18).

The 43-feature colour bank (flaca.pixel_features) filters LIGHTNESS at
several scales, but its chromaticity is only the centre pixel's a*, b*
plus a 7x7 standard deviation. When one painted passage is shaded unevenly
the centre pixel's chroma drifts and the palette model splits one colour
into several ids (the critic's "blue id changes with shading"). This module
adds the six cheapest supervised channels that carry the local chromatic
context: the Gaussian means of the shadow-corrected CIELab at two fixed
neighbourhood radii,

    sigma 8 px:   L'@8  a*@8  b*@8
    sigma 24 px:  L'@24 a*@24 b*@24

(six float32 channels). L', a*, b* are the same shadow-corrected CIELab
that flaca.pixel_features uses (flaca.scene's shading, CIE units), so the
context is computed in the exact space the palette is learned in.

Every channel is a plain cv2.GaussianBlur of one CIELab plane with OpenCV's
default border handling (BORDER_REFLECT101). That default is what runs in
BOTH training and inference, so the two can never disagree about the
border. compute_context (the whole image at once) and a row-chunked
write_context_mmap are bit-identical: a chunk is blurred on a slice with a
HALO of context rows on each side, and the halo is three times the
sigma-24 kernel's half-support, so the slice's own border handling can
never reach the requested rows - the chunk equals the full-image blur on
every row (tests/test_colour_context.py asserts it, including at the image
edges).

The saved model (FLACA_MODELS_DIR/pixel-colour-context-v1, the trainer in
tools/train_pixel_colour_context.py) is a classifier on the 49-channel
bank (the unchanged 43 flaca.pixel_features plus these six) with a guarded
loader in the flaca.pixel_dino pattern: a stale, incomplete or corrupt spec
or model counts as absent, so the daily report falls back instead of
crashing. Nothing here touches the condition layer, ToMATo, DINO, shapes or
geometry.
"""
import json
import os

import numpy as np
import cv2

from . import scene
from . import pixel_features
from .pixel_model import COLOUR_CLASSES

# the two fixed neighbourhood radii, in pixels of the working resolution
SIGMAS = (8.0, 24.0)
# six channels, grouped by sigma: (L', a*, b*) at each radius
CONTEXT_NAMES = ("l8", "a8", "b8", "l24", "a24", "b24")
N_CONTEXT = 6
N_FEATURES = pixel_features.N_FEATURES + N_CONTEXT
FEATURE_NAMES = pixel_features.FEATURE_NAMES + tuple(CONTEXT_NAMES)
assert len(FEATURE_NAMES) == N_FEATURES
assert len(CONTEXT_NAMES) == N_CONTEXT

# the feature-bank version stamped into the spec and validated at load: it
# changes whenever these channels change, so a model trained on a different
# context is refused (the flaca.pixel_dino pattern).
CONTEXT_VERSION = "colour-context-v1"
# the saved model's version (the dir under FLACA_MODELS_DIR)
CONTEXT_MODEL_VERSION = "pixel-colour-context-v1"

# The sigma-24 Gaussian's auto-kernel half-support is round(3*sigma) = 72 px
# (OpenCV ksize = 2*round(3*sigma)+1 = 145), so the blur at a row only reads
# that row plus/minus 72. A HALO of three times that covers the reach with
# margin: for any row chunk the slice's border handling at its own edges is
# >= HALO rows away from the requested rows, so the chunked blur equals the
# full-image blur on every row - interior or at the photo edges.
HALO = 3 * int(round(3.0 * max(SIGMAS)))


def models_base():
    """$FLACA_MODELS_DIR, else <repo>/models (read at call time, as in
    flaca.pixel_model / flaca.pixel_dino, so tests and the lab can point it
    anywhere)."""
    return os.environ.get("FLACA_MODELS_DIR") or os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")


def _validate(rgb):
    rgb = np.asarray(rgb)
    if rgb.ndim not in (2, 3) or rgb.shape[-1] not in (3, 4) or rgb.dtype != np.uint8:
        raise ValueError("rgb must be a (H, W, 3) or (H, W, 4) uint8 array")
    return rgb[..., :3]


def _shadow_cielab(rgb):
    """The full-image shadow-corrected CIELab (L', a*, b*), CIE units.

    Exactly the planes flaca.pixel_features._prepare keeps (its raw L is
    dropped here): OpenCV Lab, L -= flaca.scene's shading, then the CIE
    scale. float32, so the context is in the same space as the 43 bank."""
    rgb = _validate(rgb)
    lab = scene.lab_cv2(rgb)
    labc = lab.copy()
    labc[..., 0] -= scene.shading(lab)
    ciel = scene.cv2_lab_to_cielab(labc)
    return (ciel[..., 0].astype(np.float32), ciel[..., 1].astype(np.float32),
            ciel[..., 2].astype(np.float32))


def context_slice(lp, a, b, row0, row1):
    """The (row1 - row0, W, 6) context rows row0..row1 (exclusive).

    lp, a, b are the full-image shadow-corrected CIELab grids of
    _shadow_cielab. Each channel is a cv2.GaussianBlur of one plane
    (sigma 8, then 24), applied on a slice with a HALO of context rows on
    each side; because the halo is three times the sigma-24 kernel's
    half-support, the returned rows are identical to the full-image
    computation on EVERY row (the slice's own border handling never reaches
    them). The border mode is cv2's default in both calls, so training
    (full image) and inference (chunked) handle the photo edges the same
    way."""
    h, w = lp.shape
    a0 = max(0, row0 - HALO)
    b0 = min(h, row1 + HALO)
    sl = slice(row0 - a0, row1 - a0)
    f = np.empty((row1 - row0, w, N_CONTEXT), np.float32)
    i = 0
    for s in SIGMAS:
        for plane in (lp, a, b):
            f[..., i] = cv2.GaussianBlur(plane[a0:b0], (0, 0), float(s))[sl]
            i += 1
    return f


def compute_context(rgb):
    """The full (H, W, 6) float32 context channels of one photo."""
    lp, a, b = _shadow_cielab(rgb)
    return context_slice(lp, a, b, 0, lp.shape[0])


def write_context_mmap(rgb, path, row_chunk=128):
    """Compute the context channels row-chunk by chunk into a float32
    memmap at path, shape (H, W, 6). The chunked result is identical to
    compute_context (see context_slice); the memmap keeps the working set
    small. Returns path."""
    lp, a, b = _shadow_cielab(rgb)
    h, w = lp.shape
    mm = np.memmap(path, dtype=np.float32, mode="w+", shape=(h, w, N_CONTEXT))
    for r0 in range(0, h, row_chunk):
        r1 = min(h, r0 + row_chunk)
        mm[r0:r1] = context_slice(lp, a, b, r0, r1)
    mm.flush()
    return path


def read_context(path, shape):
    """Open a file written by write_context_mmap; shape is (H, W)."""
    return np.memmap(path, dtype=np.float32, mode="r", shape=shape + (N_CONTEXT,))


# --------------------------------------------------------------------------------------
# Row-chunked prediction of the 49-feature model (43 bank + 6 context)
# --------------------------------------------------------------------------------------

def _chunk49(feats, ctx, r0, r1):
    """One row chunk of the 49-channel bank: the 43 pixel features plus
    the 6 context channels, materialized per chunk only."""
    return np.ascontiguousarray(np.concatenate(
        (np.ascontiguousarray(feats[r0:r1]), np.ascontiguousarray(ctx[r0:r1])), axis=-1))


def predict_rows(clf, feats, ctx, row_chunk=128):
    """Row-chunked predict of the 49-feature colour model on the (H, W, 43)
    feature stack and the (H, W, 6) context stack -> (H, W) int32."""
    h, w = feats.shape[:2]
    out = np.empty((h, w), np.int32)
    for r0 in range(0, h, row_chunk):
        r1 = min(h, r0 + row_chunk)
        X = _chunk49(feats, ctx, r0, r1)
        out[r0:r1] = clf.predict(X.reshape(-1, N_FEATURES)).reshape(r1 - r0, w)
    return out


def predict_proba_rows(clf, feats, ctx, classes, row_chunk=128):
    """Row-chunked predict_proba of the 49-feature model as an
    (H, W, C) float32 grid, column i the probability of classes[i]
    (the model's own class order, as in flaca.pixel_model). The persistence
    cleanup (flaca.topology, item E-13) needs the probabilities, not the
    argmax, so the colour layer's tau-2 cleanup can prune and reassign."""
    h, w = feats.shape[:2]
    classes = list(classes)
    if list(np.asarray(clf.classes_).tolist()) != [int(c) for c in classes]:
        raise ValueError("classes must be the model's own class order")
    out = np.zeros((h, w, len(classes)), np.float32)
    for r0 in range(0, h, row_chunk):
        r1 = min(h, r0 + row_chunk)
        X = _chunk49(feats, ctx, r0, r1)
        p = clf.predict_proba(X.reshape(-1, N_FEATURES))
        out[r0:r1] = p.reshape(r1 - r0, w, -1)
    return out


# --------------------------------------------------------------------------------------
# The saved model (item E-18): guarded loader, the flaca.pixel_dino pattern
# --------------------------------------------------------------------------------------

def context_model_dir():
    """Where the model lives: $FLACA_MODELS_DIR/pixel-colour-context-v1
    (or the repo's models/ dir)."""
    return os.path.join(models_base(), CONTEXT_MODEL_VERSION)


def _context_spec_path():
    return os.path.join(context_model_dir(), "spec.json")


def _context_model_path():
    return os.path.join(context_model_dir(), "model.joblib")


def _read_spec(path):
    """spec.json as a dict, or None when the file is missing, is not JSON,
    or is valid JSON that is not an object (null, an array, a scalar): a
    half-written or otherwise unusable spec counts as absent (the
    flaca.pixel_model / flaca.pixel_dino rule), so the report falls back
    instead of raising on spec.get."""
    try:
        with open(path) as f:
            spec = json.load(f)
    except (OSError, ValueError):
        return None
    return spec if isinstance(spec, dict) else None


def _load_model_file(path):
    """model.joblib as a classifier, or None when the file is corrupt or
    unreadable: a torn-off archive counts as absent, so 'available' really
    means 'loadable'."""
    try:
        import joblib
        return joblib.load(path)
    except Exception:
        return None


def _sigmas_ok(spec):
    """The frozen context radii: a list of exactly the two SIGMAS, as
    numbers (a model trained at different radii is a different bank)."""
    s = spec.get("context_sigmas")
    if not isinstance(s, (list, tuple)) or len(s) != len(SIGMAS):
        return False
    try:
        return [float(v) for v in s] == list(SIGMAS)
    except (TypeError, ValueError):
        return False


def _spec_ok(spec):
    """The full compatibility check: the model version, the 43 bank's
    version, the CONTEXT VERSION and radii (the item's requirement), the
    49 feature names, the palette classes and the fixed recipe (logreg,
    SLIC 0). Anything off counts as absent."""
    return (spec.get("version") == CONTEXT_MODEL_VERSION
            and spec.get("features_version") == pixel_features.FEATURES_VERSION
            and spec.get("context_version") == CONTEXT_VERSION
            and _sigmas_ok(spec)
            and spec.get("n_features") == N_FEATURES
            and spec.get("feature_names") == list(FEATURE_NAMES)
            and spec.get("classes") == list(COLOUR_CLASSES)
            and spec.get("algorithm") == "logreg"
            and spec.get("slic_size") == 0)


def status():
    """Cheap availability check (no model loading, no torch import).

    Available means the spec is a compatible object AND model.joblib
    exists (loadability is checked by context_load, as in
    flaca.pixel_model.status / flaca.pixel_dino.status)."""
    info = {"available": False, "reason": None, "dir": context_model_dir(),
            "version": CONTEXT_MODEL_VERSION, "context_version": CONTEXT_VERSION,
            "n_features": N_FEATURES}
    if not os.path.exists(_context_spec_path()):
        info["reason"] = f"spec not found: {_context_spec_path()}"
        return info
    if not os.path.exists(_context_model_path()):
        info["reason"] = f"model file not found: {_context_model_path()}"
        return info
    spec = _read_spec(_context_spec_path())
    if spec is None:
        info["reason"] = f"spec is not a readable object: {_context_spec_path()}"
        return info
    if not _spec_ok(spec):
        info["reason"] = "spec is stale or incomplete (version/features/context)"
        return info
    info["available"] = True
    info["algorithm"] = spec.get("algorithm")
    info["slic_size"] = spec.get("slic_size")
    return info


def context_load():
    """(classifier, spec) of the saved pixel-colour-context-v1 model, or
    None when it is absent, stale (version/feature-bank/context-version
    mismatch) or unreadable (corrupt spec or model file): the caller then
    falls back to the default colour layer."""
    if not (os.path.exists(_context_spec_path()) and os.path.exists(_context_model_path())):
        return None
    spec = _read_spec(_context_spec_path())
    if spec is None or not _spec_ok(spec):
        return None
    clf = _load_model_file(_context_model_path())
    if clf is None:
        return None
    if getattr(clf, "n_features_in_", None) != N_FEATURES:
        return None
    return clf, spec
