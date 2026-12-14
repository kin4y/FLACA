"""Learned spatial auto-context for the condition fusion (item E-22).

E-20's stacked-generalization meta-classifier (flaca.condition_fusion)
reads only each pixel's OWN two base probability vectors: it improved
stain/deposit to 0.617 but gave back DINO loss accuracy (0.854 versus
0.916) and scattered light-brown frieze paint, because a single dark
crack and an intact frieze pixel carry similar centre probabilities.
Auto-context (Tu and Bai, DOI 10.1109/TPAMI.2009.203; Gadde et al.,
arXiv:1606.06437) gives the meta-classifier the NEIGHBOURHOOD of those
probabilities: the classifier can learn that surrounded intact frieze
survives while an isolated dark crack is loss, instead of applying
unconditional smoothing.

The 24 meta-channels, per pixel:

  [0:4]   pixel-v1 p1..p4          (the E-20 centre channels)
  [4:8]   pixel-dino-v1 p1..p4
  [8:16]  the same eight channels, Gaussian mean at sigma 8
  [16:24] the same eight channels, Gaussian mean at sigma 24

A "Gaussian mean" is the plain cv2.GaussianBlur of one channel with
OpenCV's auto kernel (ksize derived from sigma: 8*sigma+1 in OpenCV
5.0, i.e. a reach of 4*sigma - 32 px at sigma 8, 96 px at sigma 24)
and BORDER_REFLECT101 - the same operation E-18 uses for its
neighbourhood colour means, so the two context layers share one blur
contract.

Leak-free protocol (the E-20 oof_fold, tools/train_condition_fusion.py,
carried over unchanged): every train strip's OOF probability rows come
from the OPPOSITE strip's frozen HGB fits and fold-specific train-only
DINO PCA. The context of those rows is computed INDEPENDENTLY INSIDE
each held-out train-strip crop (the same blur on the strip's own
300-px-wide crop, reflect101 borders), never across into the hidden
holdout strips. At inference the SAME blur runs over the full frame
(the report's autocontext_condition_labels), so training and
deployment differ only in the border neighbourhood - which is exactly
the spatial context the model is allowed to learn.

The meta-classifier is the UNCHANGED E-20 recipe: one fixed
class-balanced multinomial logistic regression (C=1, seed 42,
max_iter 2000, lbfgs, pure l2) - flaca.condition_fusion.fit_meta on
24 channels instead of 8. Nothing is tuned on holdout scores.

The saved model (FLACA_MODELS_DIR/condition-autocontext-v1) is the meta
classifier plus a spec.json pinning the sha256 of the two base models'
model.joblib AND spec.json files, exactly as the E-20 fusion spec does.
The guarded loader refuses to run the auto-context unless the on-disk
bases are byte-identical to the pinned ones, unless the model file is
the frozen recipe itself, and unless the spec's channel layout,
sigmas and meta block all match this module's constants: a stale,
incomplete or corrupt spec or model counts as absent, and the daily
report falls back to the default condition layer instead of crashing.
"""
import json
import os
import time

import cv2
import numpy as np

from . import pixel_features
from . import condition_fusion as cf

AUTOCONTEXT_VERSION = "condition-autocontext-v1"
META_CLASSES = (1, 2, 3, 4)          # the condition contract classes, in order
# the two fixed neighbourhood radii, in pixels of the working resolution
SIGMAS = (8.0, 24.0)
# OpenCV's reflect101 border, explicit: training (the strip crop) and
# inference (the full frame) must never disagree about the border
BORDER = cv2.BORDER_REFLECT101
CENTRE_CHANNELS = 8                  # the E-20 eight base-probability channels
N_CHANNELS = CENTRE_CHANNELS * 3     # centre + one blur per sigma
# (base model dir, its probability channels): the fixed channel order of
# the centre block, [pixel-v1 p1..p4, pixel-dino-v1 p1..p4]
BASES = cf.BASES
# the frozen E-20 meta recipe's seed and C, re-exported for the report
# strings (the meta itself is cf.fit_meta, unchanged)
SEED = cf.SEED
META_C = cf.META_C
assert sum(n for _, n in BASES) == CENTRE_CHANNELS

_CENTRE_NAMES = (tuple(f"pixel-v1 p{c}" for c in META_CLASSES)
                 + tuple(f"pixel-dino-v1 p{c}" for c in META_CLASSES))
CHANNEL_NAMES = _CENTRE_NAMES + tuple(f"{n} s{int(s)}" for s in SIGMAS
                                      for n in _CENTRE_NAMES)
assert len(CHANNEL_NAMES) == N_CHANNELS


def models_base():
    """$FLACA_MODELS_DIR, else <repo>/models (read at call time, as in
    flaca.condition_fusion)."""
    return cf.models_base()


def autocontext_model_dir():
    """Where the auto-context model lives:
    $FLACA_MODELS_DIR/condition-autocontext-v1 (or the repo's models/)."""
    return os.path.join(models_base(), AUTOCONTEXT_VERSION)


# --------------------------------------------------------------------------------------
# The context channels: one fixed blur, crop and full frame
# --------------------------------------------------------------------------------------

def blur_channels(grid8, sigma):
    """The Gaussian mean of every one of the eight channels at one fixed
    sigma: one cv2.GaussianBlur over the whole (h, w, 8) stack with
    OpenCV's auto kernel (ksize 8*sigma+1 in OpenCV 5.0, reach
    4*sigma) and BORDER_REFLECT101. OpenCV blurs each channel
    independently with the same kernel, so the stack call is
    bit-identical to per-channel calls. float32 in and out, same
    shape."""
    grid8 = np.ascontiguousarray(grid8, np.float32)
    if grid8.ndim != 3 or grid8.shape[-1] != CENTRE_CHANNELS:
        raise ValueError("grid8 must be (h, w, 8) float32")
    return cv2.GaussianBlur(grid8, (0, 0), sigmaX=float(sigma),
                            borderType=BORDER)


def centre_channels(p1, p2):
    """The E-20 eight centre channels, (h, w, 8) float32, from the two
    base models' (h, w, 4) probability grids in BASES order. Raises
    ValueError on shape mismatch, as flaca.condition_fusion does."""
    p1 = np.asarray(p1, np.float32)
    p2 = np.asarray(p2, np.float32)
    if p1.shape != p2.shape or p1.ndim != 3 or p1.shape[-1] != 4:
        raise ValueError("p1 and p2 must be (h, w, 4) grids of the same shape")
    return np.ascontiguousarray(np.concatenate((p1, p2), axis=-1))


def context_stack(centre):
    """(h, w, 16) context channels: the same eight centre channels
    blurred at each of the two fixed sigmas, in SIGMAS order."""
    return np.ascontiguousarray(np.concatenate(
        [blur_channels(centre, s) for s in SIGMAS], axis=-1))


def autocontext_rows(centre):
    """The 24 meta-channels of one frame from its (h, w, 8) centre
    channels: [centre, sigma-8 means, sigma-24 means] - the inference
    form of the layout, the same blur over the full frame."""
    return np.ascontiguousarray(np.concatenate(
        (centre, context_stack(centre)), axis=-1))


def strip_oof_24(oof8, strip_mask):
    """The 24 OOF rows of ONE held-out train strip, leak-free.

    oof8: (n, 8) float32, the strip's out-of-fold base probabilities in
    row-major strip order (the E-20 oof_fold output for the strip).
    strip_mask: (h, w) bool of that train strip - the benchmark's strips
    are full-height column bands (x 0-300, x 600-900), and the crop is
    the band's bounding box.

    The context is computed on the strip's own crop with the same
    reflect101 blur - the holdout strips on either side never enter the
    Gaussian, so no holdout pixel (probabilities or labels) shapes a
    training row. Returns (n, 24) float32 in the same row-major order as
    oof8. Raises ValueError when the mask is not a full-height column
    band: the OOF protocol is defined for the benchmark's strip layout,
    and a misaligned crop would silently corrupt the rows."""
    oof8 = np.asarray(oof8, np.float32)
    strip_mask = np.asarray(strip_mask, bool)
    if oof8.ndim != 2 or oof8.shape[1] != CENTRE_CHANNELS:
        raise ValueError("oof8 must be (n, 8) float32")
    if oof8.shape[0] != strip_mask.sum():
        raise ValueError("oof8 has no row per strip pixel")
    cols = np.flatnonzero(strip_mask.any(axis=0))
    if cols.size == 0:
        raise ValueError("the strip mask is empty")
    x0, x1 = int(cols[0]), int(cols[-1])
    band = strip_mask[:, x0:x1 + 1]
    if not band.all():
        raise ValueError("the strip mask must be a full-height column band")
    h = strip_mask.shape[0]
    crop = oof8.reshape(h, x1 - x0 + 1, CENTRE_CHANNELS).copy()
    # crop rows are row-major over the band, which equals the strip's
    # row-major order: a full band has exactly oof8's rows, in order
    ctx = context_stack(crop)
    rows = np.empty((oof8.shape[0], N_CHANNELS), np.float32)
    rows[:, :CENTRE_CHANNELS] = oof8
    rows[:, CENTRE_CHANNELS:N_CHANNELS] = ctx.reshape(-1, N_CHANNELS - CENTRE_CHANNELS)
    return rows


def fit_meta(X, y):
    """The UNCHANGED E-20 meta recipe on 24 channels: one fixed
    class-balanced multinomial logistic regression (seed 42, C=1,
    max_iter 2000, lbfgs, pure l2) - flaca.condition_fusion.fit_meta,
    re-exported so the auto-context trainer cannot drift from the
    frozen recipe."""
    return cf.fit_meta(X, y)


def predict_proba_rows(meta, p1, p2, row_chunk=128):
    """The meta model's four-class probabilities of the whole frame, in
    row chunks, from the two base models' (h, w, 4) probability grids
    and the full-frame 24-channel context (the inference layout).

    Returns an (h, w, 4) float32 grid, column i the probability of
    META_CLASSES[i]; the persistence cleanup (flaca.topology) needs the
    probabilities, not the argmax, as in the other condition layers.
    Raises ValueError when the two grids have a different shape."""
    centre = centre_channels(p1, p2)
    rows = autocontext_rows(centre)
    h, w = centre.shape[:2]
    out = np.zeros((h, w, len(META_CLASSES)), np.float32)
    for r0 in range(0, h, row_chunk):
        r1 = min(h, r0 + row_chunk)
        X = np.ascontiguousarray(rows[r0:r1])
        p = meta.predict_proba(X.reshape(-1, N_CHANNELS))
        out[r0:r1] = p.reshape(r1 - r0, w, -1)
    return out


# --------------------------------------------------------------------------------------
# The saved model: guarded loader, the flaca.condition_fusion pattern
# --------------------------------------------------------------------------------------

def _spec_path():
    return os.path.join(autocontext_model_dir(), "spec.json")


def _model_path():
    return os.path.join(autocontext_model_dir(), "model.joblib")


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


def context_block():
    """The spec.json 'context' block: the fixed auto-context layout.
    The loader refuses a model trained with any other radii, border or
    channel order, so a re-tuned context cannot load silently - the
    item fixes sigma 8/24 and reflect101, no sweep."""
    return {"sigmas": [float(s) for s in SIGMAS],
            "border": "reflect101",
            "centre_channels": CENTRE_CHANNELS}


def _context_block_ok(spec):
    return spec.get("context") == context_block()


def _meta_block_ok(spec):
    """The frozen E-20 meta recipe, unchanged (C=1, balanced, 2000,
    seed 42) - the auto-context adds channels, never hyperparameters."""
    m = spec.get("meta")
    return isinstance(m, dict) and m == cf.meta_spec_block()


def _meta_model_ok(clf):
    """The MODEL FILE itself must be the frozen recipe: a
    LogisticRegression with the frozen C, class weight, solver,
    regularization contract (pure l2, l1_ratio 0.0), iteration cap and
    seed (review E-20-1 F1, carried over). The spec's meta block alone
    is not the contract."""
    from sklearn.linear_model import LogisticRegression
    if not isinstance(clf, LogisticRegression):
        return False
    if clf.solver != cf.META_SOLVER:
        return False
    if not hasattr(clf, "l1_ratio") or clf.l1_ratio != cf.META_L1_RATIO:
        return False
    if clf.C != cf.META_C or clf.max_iter != cf.META_MAX_ITER:
        return False
    if clf.class_weight != cf.META_CLASS_WEIGHT:
        return False
    if clf.random_state != cf.SEED:
        return False
    return True


def _bases_block_ok(spec):
    """The 'bases' block: one entry per pinned base model, each carrying
    the sha256 of that model's model.joblib AND of its spec.json as
    written when the auto-context was trained (64-hex strings). Both
    files determine the eight probability channels, as in E-20."""
    b = spec.get("bases")
    if not isinstance(b, dict) or set(b) != {name for name, _ in BASES}:
        return False
    for name, _ in BASES:
        e = b[name]
        if not isinstance(e, dict):
            return False
        for key in ("model_sha256", "spec_sha256"):
            s = e.get(key)
            if not isinstance(s, str) or len(s) != 64:
                return False
            try:
                int(s, 16)
            except ValueError:
                return False
    return True


def _spec_ok(spec):
    return (spec.get("version") == AUTOCONTEXT_VERSION
            and spec.get("features_version") == pixel_features.FEATURES_VERSION
            and spec.get("classes") == list(META_CLASSES)
            and spec.get("n_channels") == N_CHANNELS
            and spec.get("channel_names") == list(CHANNEL_NAMES)
            and _context_block_ok(spec)
            and _meta_block_ok(spec)
            and _bases_block_ok(spec))


def _base_models_ok(spec):
    """The guard the item asks for: the on-disk base models must be
    BYTE-IDENTICAL to the ones the auto-context was built from - both
    files that determine the eight probability channels: the classifier
    (model.joblib) and the spec (for the DINO base, the PCA
    mean/components, review E-20-1 F2). A retrained or swapped base
    makes the auto-context refused and the report falls back."""
    for name, _ in BASES:
        entry = spec["bases"][name]
        for key, fname in (("model_sha256", "model.joblib"),
                           ("spec_sha256", "spec.json")):
            want = entry[key]
            p = os.path.join(models_base(), name, fname)
            if not os.path.exists(p) or cf.sha256_file(p) != want.lower():
                return False
    return True


def spec_block(bases, oof, nested_cross_strip, train_px, train_class_counts,
               image, display):
    """The full spec.json of one fitted auto-context model (the
    trainer's side): the unchanged frozen meta recipe, the fixed
    context layout, the pinned base digests (each base's model.joblib
    AND spec.json), the out-of-fold provenance and the nested
    cross-strip validation table - the only numbers the trainer may
    compute, all on train strips."""
    return {
        "version": AUTOCONTEXT_VERSION,
        "features_version": pixel_features.FEATURES_VERSION,
        "classes": list(META_CLASSES),
        "n_channels": N_CHANNELS,
        "channel_names": list(CHANNEL_NAMES),
        "context": context_block(),
        "meta": cf.meta_spec_block(),
        "bases": bases,
        "oof": oof,
        "nested_cross_strip": nested_cross_strip,
        "train_px": int(train_px),
        "train_class_counts": {str(k): int(v) for k, v in train_class_counts.items()},
        "image": image,
        "display": [int(v) for v in display],
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


def status():
    """Cheap availability check (no model loading, no torch import).

    Available means the spec is a compatible object AND model.joblib
    exists AND the pinned base model files (model.joblib and spec.json)
    are byte-identical on disk (loadability and the frozen meta recipe
    of the meta are checked by autocontext_load)."""
    info = {"available": False, "reason": None, "dir": autocontext_model_dir(),
            "version": AUTOCONTEXT_VERSION, "n_channels": N_CHANNELS}
    if not os.path.exists(_spec_path()):
        info["reason"] = f"spec not found: {_spec_path()}"
        return info
    if not os.path.exists(_model_path()):
        info["reason"] = f"model file not found: {_model_path()}"
        return info
    spec = _read_spec(_spec_path())
    if spec is None:
        info["reason"] = f"spec is not a readable object: {_spec_path()}"
        return info
    if not _spec_ok(spec):
        info["reason"] = "spec is stale or incomplete (version/context/meta/bases)"
        return info
    if not _base_models_ok(spec):
        info["reason"] = ("a pinned base model or spec is absent or no "
                          "longer byte-identical (pixel-v1 / pixel-dino-v1)")
        return info
    info["available"] = True
    return info


def autocontext_load():
    """(meta classifier, spec) of the saved condition-autocontext-v1
    model, or None when it is absent, stale (version/recipe/context/
    channel mismatch), the pinned base models or specs changed, the
    model file is corrupt, the model file is not the frozen meta recipe
    itself (a re-tuned classifier dumped over model.joblib, review
    E-20-1 F1), or the meta was fitted on any other channel count: the
    caller then falls back to the default condition layer. The meta's
    own class order must be META_CLASSES, so the probability grid's
    columns keep their meaning at inference."""
    if not (os.path.exists(_spec_path()) and os.path.exists(_model_path())):
        return None
    spec = _read_spec(_spec_path())
    if spec is None or not _spec_ok(spec):
        return None
    if not _base_models_ok(spec):
        return None
    clf = _load_model_file(_model_path())
    if clf is None or not _meta_model_ok(clf):
        return None
    if getattr(clf, "n_features_in_", None) != N_CHANNELS:
        return None
    if list(np.asarray(clf.classes_).tolist()) != list(META_CLASSES):
        return None
    return clf, spec
