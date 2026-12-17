"""The saved pixel condition model (item E-9): load, predict, SLIC cleanup.

tools/train_pixel.py trains it on the two benchmark train strips
(x 0-300 and 600-900 of the 1200x1600 frame) and saves it under
FLACA_MODELS_DIR/pixel-v1/ as model.joblib (a sklearn classifier on the
flaca.pixel_features stack) plus spec.json (algorithm, SLIC size,
cross-strip validation table). The env var is read at call time so tests
and the lab can point it anywhere; without it the repo's models/ dir is
used, the flaca.smart pattern.

The daily report uses the model by default when its files are present
and compatible (item E-11, the planner-authorized flip of the validated
0.729 holdout run); --engine-condition / --engine-colour force the
engines for ablations. When load() returns None - missing, stale or
unreadable files - the engine takes over automatically, so the app and
the report work without the model. With both models present the report
also cleans the full-frame predict_proba grids with the frozen
persistence scales (flaca.topology, item E-13) before writing 02, 03
and the contract labels.
"""
import json
import os

import cv2
import joblib
import numpy as np

from . import pixel_features
from .regions import superpixels

PIXEL_VERSION = "pixel-v1"
ALGORITHMS = ("logreg", "hgb")
SLIC_SIZES = (0, 8, 16, 32)      # 0 = no superpixel cleanup
MAX_PX_PER_FIT = 200_000         # the item's stratified cap, per fit
SEED = 42
CONDITION_CLASSES = (1, 2, 3, 4)

# the scorer's contract condition classes, as the learned model predicts them
CONTRACT_NAMES = {1: "intact paint", 2: "paint loss", 3: "stain/deposit", 4: "not mural"}
CONTRACT_COLORS = {1: (40, 40, 40), 2: (255, 200, 0), 3: (120, 0, 160), 4: (128, 128, 128)}

# --------------------------------------------------------------------------------------
# The colour layer (item E-10): the mural's own palette, on intact paint only
# --------------------------------------------------------------------------------------

COLOUR_VERSION = "pixel-colour-v1"
COLOUR_CLASSES = (1, 2, 3, 4, 5)        # the draft's paint ids, kept as-is (stable)
# the scorer's seven colour classes: we may only predict 1..5 (and 0), so the
# truth's 6 (gray / not-mural) and 7 (not paint) score IoU 0 by construction
SCORER_COLOUR_CLASSES = (1, 2, 3, 4, 5, 6, 7)
INTACT_CONDITION = 1                    # the condition id the colour layer paints on

# ONE consistent palette: the ids' display colours for 02_colors.png and the
# legend. The paint ids use the train draft's own colours (classes.json), so
# the map a person sees matches the label semantics the scorer reads; 0 takes
# the draft's not-paint colour.
COLOUR_NAMES = {1: "darker blue", 2: "lighter blue", 3: "turquoise",
                4: "light brown", 5: "dark brown / red"}
COLOUR_RGB = {1: (31, 58, 147), 2: (127, 179, 230), 3: (23, 190, 207),
              4: (224, 176, 96), 5: (140, 45, 45)}
COLOUR_NOT_PAINT_RGB = (255, 245, 220)   # 0: not paint (plaster, stains, not mural)


# --------------------------------------------------------------------------------------
# Shared file helpers: a corrupt file counts as absent, not a crash (item E-11:
# the unflagged report's default depends on these loaders)
# --------------------------------------------------------------------------------------

def _read_spec(path):
    """spec.json as a dict, or None when the file is missing, is not
    JSON, or is valid JSON that is not an object (null, an array, a
    scalar): a half-written or otherwise unusable spec counts as
    absent, so the report falls back to the engine instead of raising
    AttributeError on spec.get (review E-11-1 F1)."""
    try:
        with open(path) as f:
            spec = json.load(f)
    except (OSError, ValueError):
        return None
    return spec if isinstance(spec, dict) else None


def _load_model_file(path):
    """model.joblib as a classifier, or None when the file is corrupt
    or unreadable: a torn-off joblib archive counts as absent (item
    E-11). status() uses the same check, so 'available' really means
    'loadable' (review E-11-1 F2)."""
    try:
        return joblib.load(path)
    except Exception:
        return None


def _spec_metadata_ok(spec):
    """The metadata the report renders from a spec: an allowed
    algorithm and a valid SLIC size (review E-11-2 F1: an object spec
    missing 'algorithm' used to pass validation and KeyError the
    unflagged report). A missing or wrongly typed value counts as
    absent, so the engine fallback takes over."""
    return spec.get("algorithm") in ALGORITHMS and spec.get("slic_size") in SLIC_SIZES


def colour_model_dir():
    """Where the colour model lives: $FLACA_MODELS_DIR/pixel-colour-v1 (or the
    repo's models/ dir). Separate from the condition model: the two layers are
    trained, selected and versioned independently."""
    base = os.environ.get("FLACA_MODELS_DIR") or os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
    return os.path.join(base, COLOUR_VERSION)


def _colour_spec_path():
    return os.path.join(colour_model_dir(), "spec.json")


def _colour_model_path():
    return os.path.join(colour_model_dir(), "model.joblib")


def _colour_spec_ok(spec):
    return (spec.get("version") == COLOUR_VERSION
            and spec.get("features_version") == pixel_features.FEATURES_VERSION
            and spec.get("n_features") == pixel_features.N_FEATURES
            and spec.get("feature_names") == list(pixel_features.FEATURE_NAMES)
            and spec.get("classes") == list(COLOUR_CLASSES)
            and _spec_metadata_ok(spec))


def colour_status():
    """For the UI and the report: is the colour model present and
    loadable? Available means spec.json is a compatible object AND
    model.joblib actually loads: a corrupt spec (bad JSON or a valid
    non-object), an incomplete spec (missing algorithm or a bad SLIC
    size) or a corrupt model file counts as absent, so the report
    falls back to the engine, not crash (items E-11/E-13)."""
    if not (os.path.exists(_colour_spec_path()) and os.path.exists(_colour_model_path())):
        return {"available": False, "dir": colour_model_dir()}
    spec = _read_spec(_colour_spec_path())
    if spec is None:
        return {"available": False, "dir": colour_model_dir()}
    available = _colour_spec_ok(spec) and _load_model_file(_colour_model_path()) is not None
    return {"available": bool(available),
            "algorithm": spec.get("algorithm"),
            "slic_size": spec.get("slic_size"),
            "dir": colour_model_dir()}


def colour_load():
    """(classifier, spec) of the saved colour model, or None when it is
    absent, stale (version/feature mismatch or incomplete metadata) or
    unreadable (corrupt spec or model file): the caller then falls
    back to the engine's colour classes."""
    if not (os.path.exists(_colour_spec_path()) and os.path.exists(_colour_model_path())):
        return None
    spec = _read_spec(_colour_spec_path())
    if spec is None or not _colour_spec_ok(spec):
        return None
    clf = _load_model_file(_colour_model_path())
    if clf is None:
        return None
    return clf, spec


def model_dir():
    """Where the model lives: $FLACA_MODELS_DIR/pixel-v1 (or the repo's
    models/ dir). The env var is read on every call so it can be
    pointed elsewhere in tests and in the lab."""
    base = os.environ.get("FLACA_MODELS_DIR") or os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
    return os.path.join(base, PIXEL_VERSION)


def _spec_path():
    return os.path.join(model_dir(), "spec.json")


def _model_path():
    return os.path.join(model_dir(), "model.joblib")


def _spec_ok(spec):
    return (spec.get("version") == PIXEL_VERSION
            and spec.get("features_version") == pixel_features.FEATURES_VERSION
            and spec.get("n_features") == pixel_features.N_FEATURES
            and spec.get("feature_names") == list(pixel_features.FEATURE_NAMES)
            and _spec_metadata_ok(spec))


def status():
    """For the UI and the report: is the model present and loadable?

    Available means spec.json is a compatible object (including the
    algorithm / SLIC size metadata the report renders) AND
    model.joblib actually loads: a corrupt spec (bad JSON or a valid
    non-object), an incomplete spec or a corrupt model file counts as
    absent, so the report falls back to the engine, not crash
    (items E-11/E-13)."""
    if not (os.path.exists(_spec_path()) and os.path.exists(_model_path())):
        return {"available": False, "dir": model_dir()}
    spec = _read_spec(_spec_path())
    if spec is None:
        return {"available": False, "dir": model_dir()}
    available = _spec_ok(spec) and _load_model_file(_model_path()) is not None
    return {"available": bool(available),
            "algorithm": spec.get("algorithm"),
            "slic_size": spec.get("slic_size"),
            "dir": model_dir()}


def load():
    """(classifier, spec) of the saved model, or None when it is absent,
    stale (version/feature mismatch or incomplete metadata) or
    unreadable (corrupt spec or model file): the caller then falls
    back to the engine."""
    if not (os.path.exists(_spec_path()) and os.path.exists(_model_path())):
        return None
    spec = _read_spec(_spec_path())
    if spec is None or not _spec_ok(spec):
        return None
    clf = _load_model_file(_model_path())
    if clf is None:
        return None
    return clf, spec


# --------------------------------------------------------------------------------------
# Prediction
# --------------------------------------------------------------------------------------

def predict_rows(clf, feats, row_chunk=128):
    """Predict the (H, W, F) feature stack in row chunks -> (H, W) int32.

    The chunked predict is exact (each row is classified on its own
    features); it keeps the temporary buffers small so 1200x1600 frames
    stay far below the session memory budget, memmap or not."""
    feats = np.asarray(feats)
    h, w, f = feats.shape
    out = np.empty((h, w), np.int32)
    for r0 in range(0, h, row_chunk):
        r1 = min(h, r0 + row_chunk)
        out[r0:r1] = clf.predict(np.ascontiguousarray(feats[r0:r1].reshape(-1, f))).reshape(r1 - r0, w)
    return out


def predict_colour(clf, feats, intact, row_chunk=128):
    """Predict the palette ids (1..5) on the intact paint pixels only.

    intact: (h, w) bool, the adopted condition result's intact (1) pixels.
    The contract (item E-10) writes colour 0 on loss, stains and
    not-mural, so the colour model is only asked about the pixels the
    condition model calls intact paint; rows without intact pixels are
    skipped entirely, so the model never pays for the rest of the frame.
    Returns an (h, w) int32 grid, 0 off `intact`."""
    feats = np.asarray(feats)
    h, w, f = feats.shape
    intact = np.asarray(intact, bool).reshape(h, w)
    out = np.zeros((h, w), np.int32)
    for r0 in range(0, h, row_chunk):
        r1 = min(h, r0 + row_chunk)
        sub = intact[r0:r1]
        if not sub.any():
            continue
        X = np.ascontiguousarray(feats[r0:r1][sub])
        out[r0:r1][sub] = clf.predict(X)
    return out


def predict_proba_rows(clf, feats, classes, row_chunk=128):
    """Row-chunked predict_proba as an (H, W, C) float32 grid.

    Column i of the grid is the model's probability of classes[i]; the
    caller passes the model's own class order (clf.classes_), so the
    grid's columns are the predict_proba columns as-is. The persistence
    cleanup (flaca.topology, item E-13) needs the probabilities, not the
    argmax, so that a pixel whose class was pruned can be reassigned to
    the best remaining class. The chunked path is exact, as in
    predict_rows."""
    feats = np.asarray(feats)
    h, w, f = feats.shape
    classes = np.asarray(classes)
    if list(np.asarray(clf.classes_).tolist()) != [int(c) for c in classes]:
        raise ValueError("classes must be the model's own class order")
    out = np.zeros((h, w, len(classes)), np.float32)
    for r0 in range(0, h, row_chunk):
        r1 = min(h, r0 + row_chunk)
        p = clf.predict_proba(np.ascontiguousarray(feats[r0:r1].reshape(-1, f)))
        out[r0:r1] = p.reshape(r1 - r0, w, -1)
    return out


# --------------------------------------------------------------------------------------
# Superpixel (SLIC) majority-vote cleanup
# --------------------------------------------------------------------------------------

def slic_labels(sp, labels, h, w, valid=None):
    """Majority vote of the label map inside every SLIC superpixel.

    sp: superpixel ids at some (reduced) resolution, as returned by
    flaca.regions.superpixels. labels: (h*w,) int, 0 = no prediction.
    valid: optional (h*w,) bool of the pixels that have a prediction;
    without it every nonzero label counts. Each superpixel takes the
    majority of its counting pixels, ties to the smaller id (argmax of
    the vote counts), so the result is deterministic. Pixels without a
    prediction stay 0."""
    lab = np.asarray(labels, np.int32).ravel()
    spf = cv2.resize(np.asarray(sp, np.int32), (w, h), interpolation=cv2.INTER_NEAREST).ravel()
    n_sp = int(np.asarray(sp).max()) + 1
    k = int(lab.max()) + 1
    if valid is None:
        valid = lab > 0
    idx = np.flatnonzero(np.asarray(valid).ravel())
    votes = np.bincount(spf[idx] * k + lab[idx], minlength=n_sp * k).reshape(n_sp, k)
    winner = votes.argmax(axis=1)
    out = lab.copy()
    out[idx] = winner[spf[idx]]
    return out


def slic_cleanup(labels, rgb, size, valid=None):
    """slic_labels on the photo's own SLIC superpixels (about `size` px
    each, flaca.regions.superpixels, compactness 10). size 0/None: the
    labels come back unchanged."""
    labels = np.asarray(labels)
    if not size:
        return labels
    sp, _scale = superpixels(rgb, int(size))
    h, w = labels.shape
    return slic_labels(sp, labels, h, w, valid).reshape(h, w)


# --------------------------------------------------------------------------------------
# Cross-strip validation helpers
# --------------------------------------------------------------------------------------

def train_strips(h, w, split=None, mid_x=None):
    """(left, right) bool masks of the two train strips.

    The column of a flat (row-major) index is x = flat_index % width, and
    the strips are split at mid_x. split: the benchmark's split.png
    (1 = train); without it every pixel counts. When mid_x is None it is
    the middle of the largest gap in the split's train columns (the
    benchmark: between x 300 and 600, so mid 450), falling back to the
    benchmark's 450 when no split is given. This is the fix of the E-8
    job: the left/right split must be on x, not on the row index."""
    xx = (np.arange(h * w) % w).reshape(h, w)
    if split is None:
        m = mid_x if mid_x is not None else 450
        return xx < m, xx >= m
    if mid_x is None:
        cols = np.where((np.asarray(split) == 1).any(axis=0))[0]
        if cols.size >= 2:
            gaps = np.diff(cols)
            i = int(np.argmax(gaps))
            if gaps[i] > 1:
                mid_x = int(np.ceil((cols[i] + cols[i + 1]) / 2))
        if mid_x is None:
            mid_x = w // 2
    tr = (np.asarray(split) == 1)
    return tr & (xx < mid_x), tr & (xx >= mid_x)


def stratified_subsample(y, n, seed=SEED):
    """Row indices: at most n, proportional per class, deterministic.
    A class keeps all of its rows when its proportional share is below
    what the rounding gives it."""
    y = np.asarray(y).ravel()
    total = y.shape[0]
    if total <= n:
        return np.arange(total)
    rng = np.random.default_rng(seed)
    by_class = {int(c): np.flatnonzero(y == c) for c in np.unique(y)}
    alloc = {c: max(1, int(round(n * idx.size / total))) for c, idx in by_class.items()}
    # trim the largest allocations down to exactly n
    order = sorted(alloc, key=lambda c: (-alloc[c], -by_class[c].size))
    i = 0
    while sum(alloc.values()) > n:
        c = order[i % len(order)]
        if alloc[c] > 1:
            alloc[c] -= 1
        i += 1
    out = []
    for c, idx in by_class.items():
        take = min(alloc[c], idx.size)
        out.append(idx if take == idx.size else idx[rng.choice(idx.size, take, replace=False)])
    return np.sort(np.concatenate(out))


def training_mask(y):
    """Row mask of the trainable pixels: the nonzero condition labels.

    The contract's 0 (unknown, mask edges) is not a class the model may
    learn (item E-9: train on the nonzero labels). Learning it makes
    'ambiguous' a class of its own: on the benchmark the fitted model
    then predicted 0 on 15 % of the frame, including the stucco-lost
    strips the truth labels as not-mural (4), and every such 0 pixel
    costs its truth class in the scorer's mIoU."""
    return np.asarray(y) > 0


def colour_training_mask(cond, colour):
    """Row mask of the trainable colour pixels (item E-10): intact paint
    (condition 1) whose draft colour is a paint id 1..5.

    The scene-region ids 6 (gray / not-mural) and 7 (not paint) never
    become paint ids, and neither does the contract's 0 (unknown, mask
    edges): training on them would teach the model to call plaster or
    stucco a pigment, which the contract forbids (colour 0 there)."""
    cond = np.asarray(cond).ravel()
    colour = np.asarray(colour).ravel()
    return (cond == INTACT_CONDITION) & (colour >= 1) & (colour <= 5)


def iou_per_class(pred, truth, classes=CONDITION_CLASSES):
    """Per-class IoU, evaluated only on the pixels where truth is nonzero
    (the scorer's contract: 0 = ignore). Returns {class: IoU} plus 'mIoU'."""
    pred = np.asarray(pred).ravel()
    truth = np.asarray(truth).ravel()
    valid = truth > 0
    out = {}
    for c in classes:
        p = (pred == c) & valid
        t = (truth == c) & valid
        union = int(p.sum() + t.sum() - (p & t).sum())
        out[int(c)] = float((p & t).sum()) / union if union else 0.0
    out["mIoU"] = float(np.mean([out[c] for c in classes]))
    return out


def validation_iou(pred, truth, valid, classes=CONDITION_CLASSES):
    """Per-class IoU of the cross-strip folds, on the validating strip only.

    valid: bool mask over the flat frame, True on the held-out strip's
    pixels. The model was fit on the other strip, so scoring it there too
    (the full-frame iou_per_class on a prediction map that is 0 off the
    held-out strip) drags every fold toward the fit strip's guaranteed
    errors: an oracle held-out prediction would score ~0.5 instead of 1.0.
    The item's protocol is one direction = the held-out strip only."""
    valid = np.asarray(valid).ravel().astype(bool)
    return iou_per_class(np.asarray(pred).ravel()[valid],
                         np.asarray(truth).ravel()[valid], classes)


# --------------------------------------------------------------------------------------
# The two candidate algorithms (fixed recipes, item E-9)
# --------------------------------------------------------------------------------------

def fit_model(algo, X, y):
    """Fit one of the two candidate algorithms on X (n, F) / y (n,) and
    return the fitted estimator. logreg: StandardScaler + multinomial
    logistic regression (class-weight balanced, the classes are
    unbalanced). hgb: a small HistGradientBoostingClassifier (31 leaves,
    300 iterations, seed 42; single-threaded by construction of the
    class)."""
    if algo == "logreg":
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        clf = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced"))
    elif algo == "hgb":
        from sklearn.ensemble import HistGradientBoostingClassifier
        clf = HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.08, max_leaf_nodes=31,
            min_samples_leaf=200, l2_regularization=1.0, random_state=SEED)
    else:
        raise ValueError(f"unknown algorithm {algo!r}")
    return clf.fit(X, y)
